//! TiKV RawKV + PD gRPC client (`TikvIo`) implementing `crate::Core::KeyValueIO`
//! and multi-chunk posting operations, ported from `ExtraTiKVController.h`.

use crate::Core::SPANN::kvproto::{
    errorpb,
    kvrpcpb,
    metapb,
    pdpb::{self, pd_client::PdClient},
    tikvpb::{self, tikv_client::TikvClient},
};
use crate::Core::SPANN::posting_count_cache::{PostingCountCache, DEFAULT_POSTING_COUNT_CACHE_CAPACITY};
use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use crate::Core::{CasResult, ErrorCode, KeyValueIO, SizeType, SptagResult};
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::runtime::{Builder as RuntimeBuilder, Handle, Runtime};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tonic::transport::{Channel, Endpoint};
use tonic::Request;

const MAX_GRPC_MESSAGE_SIZE: usize = 64 * 1024 * 1024; // 64 MiB
const MAX_DEADLINE_CAP: Duration = Duration::from_secs(60);
const DEFAULT_SCAN_PAGE_LIMIT: u32 = 1024;
const DEFAULT_MAX_RETRIES: usize = 10;
const DEFAULT_MAX_CAS_CONFLICTS: usize = 64;
const DEFAULT_CHANNELS_PER_STORE: usize = 32;
const DEFAULT_BATCH_STREAMS_PER_STORE: usize = 4;
const MAX_BATCH_COMMANDS_PER_FRAME: usize = 128;

enum BatchStreamOutcome {
    Responses(Vec<Option<tikvpb::batch_commands_response::Response>>),
    Unsupported,
    TransportError,
}

struct PendingBatchCall {
    slots: Mutex<Vec<Option<tikvpb::batch_commands_response::Response>>>,
    remaining: AtomicUsize,
    reply_tx: Mutex<Option<tokio::sync::oneshot::Sender<BatchStreamOutcome>>>,
}

impl PendingBatchCall {
    fn fail(&self, outcome: BatchStreamOutcome) {
        if let Some(tx) = self.reply_tx.lock().take() {
            let _ = tx.send(outcome);
        }
    }
}

struct BatchSubmission {
    reqs: Vec<tikvpb::batch_commands_request::Request>,
    call: Arc<PendingBatchCall>,
}

struct BatchStreamSlot {
    client: TikvClient<Channel>,
    unsupported: Arc<AtomicBool>,
    sender: Mutex<Option<tokio::sync::mpsc::UnboundedSender<BatchSubmission>>>,
}

impl BatchStreamSlot {
    fn new(client: TikvClient<Channel>, unsupported: Arc<AtomicBool>) -> Arc<Self> {
        Arc::new(Self {
            client,
            unsupported,
            sender: Mutex::new(None),
        })
    }

    async fn submit(
        self: &Arc<Self>,
        reqs: Vec<tikvpb::batch_commands_request::Request>,
        deadline: Duration,
    ) -> BatchStreamOutcome {
        if reqs.is_empty() {
            return BatchStreamOutcome::Responses(Vec::new());
        }
        if self.unsupported.load(Ordering::Acquire) {
            return BatchStreamOutcome::Unsupported;
        }
        let n = reqs.len();
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        let call = Arc::new(PendingBatchCall {
            slots: Mutex::new(vec![None; n]),
            remaining: AtomicUsize::new(n),
            reply_tx: Mutex::new(Some(reply_tx)),
        });

        let mut sub_opt = Some(BatchSubmission {
            reqs,
            call: Arc::clone(&call),
        });
        {
            let mut guard = self.sender.lock();
            if let Some(ref tx) = *guard {
                match tx.send(sub_opt.take().unwrap()) {
                    Ok(()) => {}
                    Err(closed) => {
                        sub_opt = Some(closed.0);
                        *guard = None;
                    }
                }
            }
            if let Some(sub) = sub_opt.take() {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                let _ = tx.send(sub);
                *guard = Some(tx);
                let slot_ref = Arc::clone(self);
                tokio::spawn(async move {
                    slot_ref.run_stream_loop(rx).await;
                });
            }
        }

        match tokio::time::timeout(deadline, reply_rx).await {
            Ok(Ok(outcome)) => outcome,
            _ => BatchStreamOutcome::TransportError,
        }
    }

    async fn run_stream_loop(
        self: Arc<Self>,
        rx: tokio::sync::mpsc::UnboundedReceiver<BatchSubmission>,
    ) {
        let rx_shared = Arc::new(tokio::sync::Mutex::new(rx));
        let rx_writer = Arc::clone(&rx_shared);
        let (wire_tx, wire_rx) =
            tokio::sync::mpsc::unbounded_channel::<tikvpb::BatchCommandsRequest>();
        let inflight: Arc<DashMap<u64, (Arc<PendingBatchCall>, usize)>> = Arc::new(DashMap::new());
        let inflight_writer = Arc::clone(&inflight);
        let slot_writer = Arc::clone(&self);

        // Spawn writer BEFORE awaiting `client.batch_commands(...)`: TiKV's `grpcio` server
        // coalesces initial response HEADERS with the first `BatchCommandsResponse`, so the
        // client must transmit the first `BatchCommandsRequest` DATA frame without waiting
        // for response HEADERS first.
        let writer_task = tokio::spawn(async move {
            let mut rx_guard = rx_writer.lock().await;
            let mut next_req_id: u64 = 1;
            while let Some(first) = rx_guard.recv().await {
                let mut subs = vec![first];
                let mut total_cmds = subs[0].reqs.len();
                while total_cmds < MAX_BATCH_COMMANDS_PER_FRAME {
                    match rx_guard.try_recv() {
                        Ok(more) => {
                            total_cmds += more.reqs.len();
                            subs.push(more);
                        }
                        Err(_) => break,
                    }
                }

                let mut frame_reqs =
                    Vec::with_capacity(total_cmds.min(MAX_BATCH_COMMANDS_PER_FRAME));
                let mut frame_ids =
                    Vec::with_capacity(total_cmds.min(MAX_BATCH_COMMANDS_PER_FRAME));

                for sub in subs {
                    for (sub_idx, cmd_req) in sub.reqs.into_iter().enumerate() {
                        let rid = next_req_id;
                        next_req_id = next_req_id.wrapping_add(1).max(1);
                        inflight_writer.insert(rid, (Arc::clone(&sub.call), sub_idx));
                        frame_reqs.push(cmd_req);
                        frame_ids.push(rid);

                        if frame_reqs.len() >= MAX_BATCH_COMMANDS_PER_FRAME {
                            let msg = tikvpb::BatchCommandsRequest {
                                requests: std::mem::take(&mut frame_reqs),
                                request_ids: std::mem::take(&mut frame_ids),
                                client_send_time_ns: 0,
                            };
                            if wire_tx.send(msg).is_err() {
                                *slot_writer.sender.lock() = None;
                                return;
                            }
                        }
                    }
                }

                if !frame_reqs.is_empty() {
                    let msg = tikvpb::BatchCommandsRequest {
                        requests: frame_reqs,
                        request_ids: frame_ids,
                        client_send_time_ns: 0,
                    };
                    if wire_tx.send(msg).is_err() {
                        *slot_writer.sender.lock() = None;
                        return;
                    }
                }
            }
        });

        let drain_all = |make_outcome: fn() -> BatchStreamOutcome| {
            let inflight_ref = Arc::clone(&inflight);
            let rx_ref = Arc::clone(&rx_shared);
            async move {
                let orphaned: Vec<Arc<PendingBatchCall>> =
                    inflight_ref.iter().map(|e| Arc::clone(&e.value().0)).collect();
                inflight_ref.clear();
                for call in orphaned {
                    call.fail(make_outcome());
                }
                let mut rx_g = rx_ref.lock().await;
                while let Ok(sub) = rx_g.try_recv() {
                    sub.call.fail(make_outcome());
                }
            }
        };

        let mut client = self.client.clone();
        let connect_res = tokio::time::timeout(
            Duration::from_secs(5),
            client.batch_commands(Request::new(
                tokio_stream::wrappers::UnboundedReceiverStream::new(wire_rx),
            )),
        )
        .await;

        let mut inbound = match connect_res {
            Ok(Ok(resp)) => resp.into_inner(),
            Ok(Err(status)) if status.code() == tonic::Code::Unimplemented => {
                self.unsupported.store(true, Ordering::Release);
                *self.sender.lock() = None;
                writer_task.abort();
                let _ = writer_task.await;
                drain_all(|| BatchStreamOutcome::Unsupported).await;
                return;
            }
            _ => {
                *self.sender.lock() = None;
                writer_task.abort();
                let _ = writer_task.await;
                drain_all(|| BatchStreamOutcome::TransportError).await;
                return;
            }
        };

        let mut exit_unsupported = false;
        loop {
            match inbound.message().await {
                Ok(Some(batch_resp)) => {
                    for (rid, resp_msg) in batch_resp
                        .request_ids
                        .into_iter()
                        .zip(batch_resp.responses.into_iter())
                    {
                        if let Some((_, (call, slot_idx))) = inflight.remove(&rid) {
                            call.slots.lock()[slot_idx] = Some(resp_msg);
                            if call.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let out = std::mem::take(&mut *call.slots.lock());
                                if let Some(tx) = call.reply_tx.lock().take() {
                                    let _ = tx.send(BatchStreamOutcome::Responses(out));
                                }
                            }
                        }
                    }
                    if batch_resp.graceful_reconnect {
                        *self.sender.lock() = None;
                        if inflight.is_empty() {
                            break;
                        }
                    }
                }
                Ok(None) => break,
                Err(status) => {
                    if status.code() == tonic::Code::Unimplemented {
                        self.unsupported.store(true, Ordering::Release);
                        exit_unsupported = true;
                    }
                    break;
                }
            }
        }

        *self.sender.lock() = None;
        writer_task.abort();
        let _ = writer_task.await;
        if exit_unsupported {
            drain_all(|| BatchStreamOutcome::Unsupported).await;
        } else {
            drain_all(|| BatchStreamOutcome::TransportError).await;
        }
    }
}

/// Configuration for [`TikvIo`].
#[derive(Debug, Clone)]
pub struct TikvIoConfig {
    /// Comma-separated PD addresses (e.g. `"127.0.0.1:2379,127.0.0.1:2380"`).
    pub pd_addresses: String,
    /// Namespace prefix prepended as `{key_prefix}_{raw_key}` to all TiKV keys.
    pub key_prefix: String,
    /// Store postings as append-only multi-chunk ranges + count metadata key.
    pub use_multi_chunk_posting: bool,
    /// Capacity of [`PostingCountCache`] when `use_multi_chunk_posting` is enabled.
    pub posting_count_cache_capacity: usize,
    /// Maximum concurrent in-flight TiKV data-plane RPCs (`0` = unbounded).
    pub async_rpc_max_inflight: usize,
    /// Optional maximum posting byte length enforced by `put`/`merge`/`merge_with_cas`
    /// (`ErrorCode::PostingOverFlow` when exceeded).
    pub posting_size_limit: Option<usize>,
    /// Number of lazy gRPC HTTP/2 channels pooled per TiKV store.
    pub channels_per_store: usize,
    /// Optional worker thread count for the internal multi-threaded Tokio runtime.
    pub worker_threads: Option<usize>,
    /// Maximum region/transport retry attempts per operation.
    pub max_retries: usize,
    /// Maximum CAS conflict retries in `merge_with_cas`.
    pub max_cas_conflicts: usize,
    /// Base retry backoff in milliseconds (capped at 2000ms).
    pub retry_base_backoff_ms: u64,
}

impl Default for TikvIoConfig {
    fn default() -> Self {
        Self {
            pd_addresses: "127.0.0.1:2379".to_string(),
            key_prefix: String::new(),
            use_multi_chunk_posting: false,
            posting_count_cache_capacity: DEFAULT_POSTING_COUNT_CACHE_CAPACITY,
            async_rpc_max_inflight: 0,
            posting_size_limit: None,
            channels_per_store: DEFAULT_CHANNELS_PER_STORE,
            worker_threads: None,
            max_retries: DEFAULT_MAX_RETRIES,
            max_cas_conflicts: DEFAULT_MAX_CAS_CONFLICTS,
            retry_base_backoff_ms: 20,
        }
    }
}

/// Cached routing metadata for a single TiKV region `[start_key, end_key)`.
#[derive(Debug, Clone)]
pub struct RegionInfo {
    pub region_id: u64,
    pub start_key: Vec<u8>,
    pub end_key: Vec<u8>,
    pub region_epoch: Option<metapb::RegionEpoch>,
    pub leader_peer: Option<metapb::Peer>,
    pub store_id: u64,
    pub leader_addr: String,
}

impl RegionInfo {
    #[inline]
    pub fn to_context(&self) -> kvrpcpb::Context {
        kvrpcpb::Context {
            region_id: self.region_id,
            region_epoch: self.region_epoch.clone(),
            peer: self.leader_peer.clone(),
            ..Default::default()
        }
    }
}

#[inline]
fn less_than_end(key: &[u8], end_key: &[u8]) -> bool {
    end_key.is_empty() || key < end_key
}

#[inline]
fn key_in_range(key: &[u8], start_key: &[u8], end_key: &[u8]) -> bool {
    (start_key.is_empty() || key >= start_key) && less_than_end(key, end_key)
}

#[inline]
fn ranges_overlap(a_start: &[u8], a_end: &[u8], b_start: &[u8], b_end: &[u8]) -> bool {
    less_than_end(a_start, b_end) && less_than_end(b_start, a_end)
}

#[inline]
fn normalize_addr(addr: &str) -> String {
    let trimmed = addr.trim();
    if let Some(rest) = trimmed.strip_prefix("http://") {
        rest.trim_end_matches('/').to_string()
    } else if let Some(rest) = trimmed.strip_prefix("https://") {
        rest.trim_end_matches('/').to_string()
    } else {
        trimmed.trim_end_matches('/').to_string()
    }
}

#[inline]
fn to_endpoint_uri(addr: &str) -> String {
    let trimmed = addr.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

#[inline]
fn effective_timeout(timeout: Duration) -> Duration {
    if timeout.is_zero() {
        MAX_DEADLINE_CAP
    } else {
        timeout.min(MAX_DEADLINE_CAP)
    }
}

/// Sorted `start_key -> RegionInfo` routing cache with O(log N) lookup and range invalidation.
pub struct RegionCache {
    regions: RwLock<BTreeMap<Vec<u8>, RegionInfo>>,
}

impl Default for RegionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RegionCache {
    pub fn new() -> Self {
        Self {
            regions: RwLock::new(BTreeMap::new()),
        }
    }

    pub fn find_for_key(&self, key: &[u8]) -> Option<RegionInfo> {
        let guard = self.regions.read();
        let (_, info) = guard
            .range::<[u8], _>((std::ops::Bound::Unbounded, std::ops::Bound::Included(key)))
            .next_back()?;
        if key_in_range(key, &info.start_key, &info.end_key) {
            Some(info.clone())
        } else {
            None
        }
    }

    pub fn upsert(&self, info: RegionInfo) {
        let mut guard = self.regions.write();
        let overlapping: Vec<Vec<u8>> = guard
            .iter()
            .filter(|(_, existing)| {
                existing.region_id == info.region_id
                    || ranges_overlap(
                        &existing.start_key,
                        &existing.end_key,
                        &info.start_key,
                        &info.end_key,
                    )
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in overlapping {
            guard.remove(&k);
        }
        guard.insert(info.start_key.clone(), info);
    }

    pub fn invalidate_key(&self, key: &[u8]) {
        let mut guard = self.regions.write();
        let target = guard
            .range(..=key.to_vec())
            .next_back()
            .and_then(|(k, info)| {
                if key_in_range(key, &info.start_key, &info.end_key) {
                    Some(k.clone())
                } else {
                    None
                }
            });
        if let Some(k) = target {
            guard.remove(&k);
        }
    }

    pub fn invalidate_region_id(&self, region_id: u64) {
        if region_id == 0 {
            return;
        }
        let mut guard = self.regions.write();
        guard.retain(|_, info| info.region_id != region_id);
    }

    /// Updates the cached region leader in-place when `NotLeader` carries a valid new leader hint.
    /// Returns `true` if updated to a new store, or `false` (and invalidates) if stale/unchanged.
    pub fn update_leader_hint(
        &self,
        key: &[u8],
        region_id: u64,
        new_leader: metapb::Peer,
        new_addr: String,
    ) -> bool {
        let mut guard = self.regions.write();
        let target_start = if region_id != 0 {
            guard
                .iter()
                .find(|(_, r)| r.region_id == region_id)
                .map(|(k, _)| k.clone())
        } else {
            None
        }
        .or_else(|| {
            guard
                .range(..=key.to_vec())
                .next_back()
                .and_then(|(k, info)| {
                    if key_in_range(key, &info.start_key, &info.end_key) {
                        Some(k.clone())
                    } else {
                        None
                    }
                })
        });

        let Some(start_key) = target_start else {
            return false;
        };

        if let Some(entry) = guard.get_mut(&start_key) {
            if entry.store_id != new_leader.store_id || entry.leader_addr != new_addr {
                entry.store_id = new_leader.store_id;
                entry.leader_peer = Some(new_leader);
                entry.leader_addr = new_addr;
                return true;
            }
        }
        guard.remove(&start_key);
        false
    }

    pub fn any_leader_addr(&self) -> Option<String> {
        let guard = self.regions.read();
        guard
            .values()
            .find(|r| !r.leader_addr.is_empty())
            .map(|r| r.leader_addr.clone())
    }

    pub fn len(&self) -> usize {
        self.regions.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.regions.read().is_empty()
    }

    pub fn clear(&self) {
        self.regions.write().clear();
    }
}

struct StoreChannelPool {
    clients: Vec<TikvClient<Channel>>,
    batch_streams: Vec<Arc<BatchStreamSlot>>,
    batch_unsupported: Arc<AtomicBool>,
    next: AtomicUsize,
    next_stream: AtomicUsize,
}

impl StoreChannelPool {
    fn new(addr: &str, pool_size: usize) -> SptagResult<Self> {
        let uri = to_endpoint_uri(addr);
        let count = pool_size.max(1);
        let mut clients = Vec::with_capacity(count);
        for _ in 0..count {
            let endpoint = Endpoint::from_shared(uri.clone())
                .map_err(|_| ErrorCode::SocketFailedResolveEndPoint)?
                .connect_timeout(Duration::from_secs(5))
                .initial_stream_window_size(Some(16 * 1024 * 1024))
                .initial_connection_window_size(Some(64 * 1024 * 1024))
                .http2_adaptive_window(true)
                .tcp_nodelay(true);
            let channel = endpoint.connect_lazy();
            let client = TikvClient::new(channel)
                .max_decoding_message_size(MAX_GRPC_MESSAGE_SIZE)
                .max_encoding_message_size(MAX_GRPC_MESSAGE_SIZE);
            clients.push(client);
        }
        let batch_unsupported = Arc::new(AtomicBool::new(false));
        let stream_count = count.clamp(1, DEFAULT_BATCH_STREAMS_PER_STORE);
        let mut batch_streams = Vec::with_capacity(stream_count);
        for i in 0..stream_count {
            batch_streams.push(BatchStreamSlot::new(
                clients[i % clients.len()].clone(),
                Arc::clone(&batch_unsupported),
            ));
        }
        Ok(Self {
            clients,
            batch_streams,
            batch_unsupported,
            next: AtomicUsize::new(0),
            next_stream: AtomicUsize::new(0),
        })
    }

    #[inline]
    fn next_client(&self) -> TikvClient<Channel> {
        let idx = self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        self.clients[idx].clone()
    }

    #[inline]
    fn next_batch_stream(&self) -> Option<Arc<BatchStreamSlot>> {
        if self.batch_unsupported.load(Ordering::Acquire) || self.batch_streams.is_empty() {
            return None;
        }
        let idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % self.batch_streams.len();
        Some(Arc::clone(&self.batch_streams[idx]))
    }
}

/// Cache mapping `store_id -> store_address -> lazy gRPC Channel pool`.
pub struct StoreChannelCache {
    channels_per_store: usize,
    store_addrs: DashMap<u64, String>,
    pools: DashMap<String, Arc<StoreChannelPool>>,
}

impl StoreChannelCache {
    pub fn new(channels_per_store: usize) -> Self {
        Self {
            channels_per_store: channels_per_store.max(1),
            store_addrs: DashMap::new(),
            pools: DashMap::new(),
        }
    }

    pub fn get_store_addr(&self, store_id: u64) -> Option<String> {
        self.store_addrs.get(&store_id).map(|v| v.value().clone())
    }

    pub fn insert_store_addr(&self, store_id: u64, addr: String) {
        self.store_addrs.insert(store_id, addr);
    }

    pub fn any_store_addr(&self) -> Option<String> {
        self.store_addrs
            .iter()
            .find(|entry| !entry.value().is_empty())
            .map(|entry| entry.value().clone())
    }

    fn get_or_create_pool(&self, addr: &str) -> SptagResult<Arc<StoreChannelPool>> {
        let norm = normalize_addr(addr);
        if norm.is_empty() {
            return Err(ErrorCode::SocketFailedResolveEndPoint);
        }
        if let Some(pool) = self.pools.get(&norm) {
            return Ok(Arc::clone(pool.value()));
        }
        let pool = Arc::new(StoreChannelPool::new(&norm, self.channels_per_store)?);
        let entry = self.pools.entry(norm).or_insert(pool);
        Ok(Arc::clone(entry.value()))
    }

    pub fn get_or_create_client(&self, addr: &str) -> SptagResult<TikvClient<Channel>> {
        Ok(self.get_or_create_pool(addr)?.next_client())
    }

    pub fn invalidate_store(&self, store_id: u64) {
        if let Some((_, addr)) = self.store_addrs.remove(&store_id) {
            self.pools.remove(&addr);
        }
    }

    pub fn invalidate_addr(&self, addr: &str) {
        let norm = normalize_addr(addr);
        self.pools.remove(&norm);
    }

    pub fn clear(&self) {
        self.store_addrs.clear();
        self.pools.clear();
    }
}

struct InflightGuard<'a> {
    _permit: Option<OwnedSemaphorePermit>,
    inflight_counter: &'a AtomicUsize,
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.inflight_counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct CoreState {
    config: TikvIoConfig,
    pd_addresses: Vec<String>,
    cluster_id: AtomicU64,
    pd_leader_addr: RwLock<String>,
    pd_client: AsyncMutex<Option<PdClient<Channel>>>,
    region_cache: RegionCache,
    store_cache: StoreChannelCache,
    rpc_semaphore: Option<Arc<Semaphore>>,
    inflight_rpcs: AtomicUsize,
    max_observed_inflight_rpcs: AtomicUsize,
    total_rpcs: AtomicU64,
    region_error_retries: AtomicU64,
    posting_size_limit: AtomicUsize, // 0 = unlimited
    chunk_seq: AtomicU64,
    available: AtomicBool,
}

impl CoreState {
    async fn connect_pd_client(addr: &str) -> SptagResult<PdClient<Channel>> {
        let endpoint = Endpoint::from_shared(to_endpoint_uri(addr))
            .map_err(|_| ErrorCode::SocketFailedResolveEndPoint)?
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(5))
            .tcp_nodelay(true);
        let channel = endpoint
            .connect()
            .await
            .map_err(|_| ErrorCode::SocketFailedConnectToEndPoint)?;
        Ok(PdClient::new(channel)
            .max_decoding_message_size(MAX_GRPC_MESSAGE_SIZE)
            .max_encoding_message_size(MAX_GRPC_MESSAGE_SIZE))
    }

    async fn reconnect_pd(&self) -> SptagResult<PdClient<Channel>> {
        let mut guard = self.pd_client.lock().await;
        for pd_addr in &self.pd_addresses {
            let Ok(mut candidate) = Self::connect_pd_client(pd_addr).await else {
                continue;
            };

            let mut req = Request::new(pdpb::GetMembersRequest {
                header: Some(pdpb::RequestHeader {
                    cluster_id: self.cluster_id.load(Ordering::Acquire),
                    sender_id: 0,
                }),
            });
            req.set_timeout(Duration::from_secs(5));

            let Ok(resp) = candidate.get_members(req).await else {
                continue;
            };
            let members_resp = resp.into_inner();
            if let Some(ref hdr) = members_resp.header {
                if let Some(ref err) = hdr.error {
                    if err.r#type != pdpb::ErrorType::Ok as i32 {
                        continue;
                    }
                }
                if hdr.cluster_id != 0 {
                    self.cluster_id.store(hdr.cluster_id, Ordering::Release);
                }
            }

            if let Some(leader) = members_resp.leader {
                if let Some(first_url) = leader.client_urls.first() {
                    let leader_norm = normalize_addr(first_url);
                    if !leader_norm.is_empty() {
                        if leader_norm == normalize_addr(pd_addr) {
                            *self.pd_leader_addr.write() = leader_norm;
                            *guard = Some(candidate.clone());
                            return Ok(candidate);
                        }
                        if let Ok(leader_client) = Self::connect_pd_client(&leader_norm).await {
                            *self.pd_leader_addr.write() = leader_norm;
                            *guard = Some(leader_client.clone());
                            return Ok(leader_client);
                        }
                    }
                }
            }

            // Leader field absent or unreachable directly; use the responsive PD member.
            *self.pd_leader_addr.write() = normalize_addr(pd_addr);
            *guard = Some(candidate.clone());
            return Ok(candidate);
        }

        *guard = None;
        Err(ErrorCode::SocketFailedConnectToEndPoint)
    }

    async fn get_pd_client(&self) -> SptagResult<PdClient<Channel>> {
        {
            let guard = self.pd_client.lock().await;
            if let Some(ref client) = *guard {
                return Ok(client.clone());
            }
        }
        self.reconnect_pd().await
    }

    async fn invalidate_pd_client(&self) {
        let mut guard = self.pd_client.lock().await;
        *guard = None;
    }

    async fn resolve_store_address(&self, store_id: u64) -> SptagResult<String> {
        if store_id == 0 {
            return Err(ErrorCode::Fail);
        }
        if let Some(cached) = self.store_cache.get_store_addr(store_id) {
            return Ok(cached);
        }

        for attempt in 0..3 {
            let Ok(mut pd) = self.get_pd_client().await else {
                tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
                continue;
            };

            let mut req = Request::new(pdpb::GetStoreRequest {
                header: Some(pdpb::RequestHeader {
                    cluster_id: self.cluster_id.load(Ordering::Acquire),
                    sender_id: 0,
                }),
                store_id,
            });
            req.set_timeout(Duration::from_secs(5));

            match pd.get_store(req).await {
                Ok(resp) => {
                    let inner = resp.into_inner();
                    if let Some(ref hdr) = inner.header {
                        if let Some(ref err) = hdr.error {
                            if err.r#type != pdpb::ErrorType::Ok as i32 {
                                self.invalidate_pd_client().await;
                                tokio::time::sleep(Duration::from_millis(50 * (1 << attempt)))
                                    .await;
                                continue;
                            }
                        }
                    }
                    if let Some(store) = inner.store {
                        if store.state == metapb::StoreState::Tombstone as i32 {
                            return Err(ErrorCode::Fail);
                        }
                        let addr = normalize_addr(&store.address);
                        if !addr.is_empty() {
                            self.store_cache.insert_store_addr(store_id, addr.clone());
                            return Ok(addr);
                        }
                    }
                }
                Err(_) => {
                    self.invalidate_pd_client().await;
                }
            }
            tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
        }

        Err(ErrorCode::Fail)
    }

    async fn fetch_region_from_pd(&self, key: &[u8]) -> SptagResult<RegionInfo> {
        for attempt in 0..5 {
            let Ok(mut pd) = self.get_pd_client().await else {
                tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
                continue;
            };

            let mut req = Request::new(pdpb::GetRegionRequest {
                header: Some(pdpb::RequestHeader {
                    cluster_id: self.cluster_id.load(Ordering::Acquire),
                    sender_id: 0,
                }),
                region_key: key.to_vec(),
            });
            req.set_timeout(Duration::from_secs(5));

            match pd.get_region(req).await {
                Ok(resp) => {
                    let inner = resp.into_inner();
                    if let Some(ref hdr) = inner.header {
                        if let Some(ref err) = hdr.error {
                            if err.r#type != pdpb::ErrorType::Ok as i32 {
                                self.invalidate_pd_client().await;
                                tokio::time::sleep(Duration::from_millis(50 * (1 << attempt)))
                                    .await;
                                continue;
                            }
                        }
                    }

                    let Some(region) = inner.region else {
                        tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
                        continue;
                    };

                    let leader_peer = inner.leader.or_else(|| region.peers.first().cloned());
                    let Some(leader) = leader_peer else {
                        tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
                        continue;
                    };

                    let Ok(leader_addr) = self.resolve_store_address(leader.store_id).await else {
                        tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
                        continue;
                    };

                    let info = RegionInfo {
                        region_id: region.id,
                        start_key: region.start_key,
                        end_key: region.end_key,
                        region_epoch: region.region_epoch,
                        store_id: leader.store_id,
                        leader_peer: Some(leader),
                        leader_addr,
                    };
                    self.region_cache.upsert(info.clone());
                    return Ok(info);
                }
                Err(_) => {
                    self.invalidate_pd_client().await;
                    tokio::time::sleep(Duration::from_millis(50 * (1 << attempt))).await;
                }
            }
        }

        Err(ErrorCode::Fail)
    }

    async fn resolve_region(&self, key: &[u8]) -> SptagResult<RegionInfo> {
        if let Some(mut cached) = self.region_cache.find_for_key(key) {
            if cached.leader_addr.is_empty() && cached.store_id != 0 {
                cached.leader_addr = self.resolve_store_address(cached.store_id).await?;
                self.region_cache.upsert(cached.clone());
            }
            if !cached.leader_addr.is_empty() {
                return Ok(cached);
            }
        }
        self.fetch_region_from_pd(key).await
    }

    async fn client_and_context_for_key(
        &self,
        key: &[u8],
    ) -> SptagResult<(TikvClient<Channel>, kvrpcpb::Context, RegionInfo)> {
        match self.resolve_region(key).await {
            Ok(region) => {
                let client = self.store_cache.get_or_create_client(&region.leader_addr)?;
                let ctx = region.to_context();
                Ok((client, ctx, region))
            }
            Err(_) => {
                // Fallback to any known TiKV store address matching C++ GetAnyStoreAddress().
                let fallback_addr = if let Some(addr) = self.store_cache.any_store_addr() {
                    addr
                } else if let Ok(first_region) = self.fetch_region_from_pd(b"").await {
                    first_region.leader_addr
                } else if let Some(addr) = self.region_cache.any_leader_addr() {
                    addr
                } else {
                    return Err(ErrorCode::Fail);
                };
                let client = self.store_cache.get_or_create_client(&fallback_addr)?;
                let dummy = RegionInfo {
                    region_id: 0,
                    start_key: Vec::new(),
                    end_key: Vec::new(),
                    region_epoch: None,
                    leader_peer: None,
                    store_id: 0,
                    leader_addr: fallback_addr,
                };
                Ok((client, kvrpcpb::Context::default(), dummy))
            }
        }
    }

    async fn acquire_inflight_guard(&self) -> SptagResult<InflightGuard<'_>> {
        if !self.available.load(Ordering::Acquire) {
            return Err(ErrorCode::Fail);
        }
        let permit = match &self.rpc_semaphore {
            Some(sem) => Some(sem.clone().acquire_owned().await.map_err(|_| ErrorCode::Fail)?),
            None => None,
        };
        let cur = self.inflight_rpcs.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_observed_inflight_rpcs
            .fetch_max(cur, Ordering::Relaxed);
        self.total_rpcs.fetch_add(1, Ordering::Relaxed);
        Ok(InflightGuard {
            _permit: permit,
            inflight_counter: &self.inflight_rpcs,
        })
    }

    async fn retry_backoff(&self, attempt: usize) {
        let base = self.config.retry_base_backoff_ms.max(1);
        let ms = (base.saturating_mul((attempt as u64) + 1)).min(2_000);
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }

    async fn handle_region_error(&self, key: &[u8], err: &errorpb::Error, attempt: usize) {
        self.region_error_retries.fetch_add(1, Ordering::Relaxed);

        if let Some(ref not_leader) = err.not_leader {
            if let Some(ref peer) = not_leader.leader {
                if peer.store_id != 0 {
                    if let Ok(addr) = self.resolve_store_address(peer.store_id).await {
                        if self.region_cache.update_leader_hint(
                            key,
                            not_leader.region_id,
                            peer.clone(),
                            addr,
                        ) {
                            return;
                        }
                    }
                }
            }
            self.region_cache.invalidate_region_id(not_leader.region_id);
            self.region_cache.invalidate_key(key);
            self.retry_backoff(attempt).await;
            return;
        }

        if let Some(ref busy) = err.server_is_busy {
            let wait_ms = if busy.backoff_ms > 0 {
                busy.backoff_ms.clamp(5, 1_000)
            } else {
                self.config.retry_base_backoff_ms.max(5)
            };
            tokio::time::sleep(Duration::from_millis(wait_ms)).await;
            return;
        }

        if let Some(ref store_mismatch) = err.store_not_match {
            self.store_cache
                .invalidate_store(store_mismatch.request_store_id);
        }
        if let Some(ref rnf) = err.region_not_found {
            self.region_cache.invalidate_region_id(rnf.region_id);
        }
        if let Some(ref knir) = err.key_not_in_region {
            self.region_cache.invalidate_region_id(knir.region_id);
            if !knir.key.is_empty() {
                self.region_cache.invalidate_key(&knir.key);
            }
        }

        // Covers epoch_not_match, stale_command, key_not_in_region, and generic region errors.
        self.region_cache.invalidate_key(key);
        self.retry_backoff(attempt).await;
    }

    async fn handle_transport_error(&self, key: &[u8], addr: &str, attempt: usize) {
        self.region_cache.invalidate_key(key);
        if !addr.is_empty() {
            self.store_cache.invalidate_addr(addr);
        }
        self.retry_backoff(attempt).await;
    }

    #[inline]
    fn check_posting_limit(&self, byte_len: usize) -> SptagResult<()> {
        let limit = self.posting_size_limit.load(Ordering::Acquire);
        if limit > 0 && byte_len > limit {
            return Err(ErrorCode::PostingOverFlow);
        }
        Ok(())
    }

    #[inline]
    fn next_chunk_suffix(&self) -> [u8; 8] {
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        let mut cur = self.chunk_seq.load(Ordering::Relaxed);
        loop {
            let next = cur.max(now_ns).wrapping_add(1);
            match self
                .chunk_seq
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return next.to_be_bytes(),
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn make_prefixed_key(&self, raw_key: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.config.key_prefix.len() + 1 + raw_key.len());
        out.extend_from_slice(self.config.key_prefix.as_bytes());
        out.push(b'_');
        out.extend_from_slice(raw_key);
        out
    }

    #[inline]
    fn make_posting_key(&self, key: SizeType) -> Vec<u8> {
        self.make_prefixed_key(&key.to_le_bytes())
    }

    #[inline]
    fn make_chunk_key(&self, head_id: SizeType, suffix: &[u8]) -> Vec<u8> {
        let id_bytes = head_id.to_le_bytes();
        let mut out =
            Vec::with_capacity(self.config.key_prefix.len() + 1 + id_bytes.len() + 1 + suffix.len());
        out.extend_from_slice(self.config.key_prefix.as_bytes());
        out.push(b'_');
        out.extend_from_slice(&id_bytes);
        out.push(0x00);
        out.extend_from_slice(suffix);
        out
    }

    #[inline]
    fn make_chunk_end_key(&self, head_id: SizeType) -> Vec<u8> {
        let id_bytes = head_id.to_le_bytes();
        let mut out = Vec::with_capacity(self.config.key_prefix.len() + 1 + id_bytes.len() + 1);
        out.extend_from_slice(self.config.key_prefix.as_bytes());
        out.push(b'_');
        out.extend_from_slice(&id_bytes);
        out.push(0x01);
        out
    }

    #[inline]
    fn make_count_key(&self, head_id: SizeType) -> Vec<u8> {
        let id_bytes = head_id.to_le_bytes();
        let mut out = Vec::with_capacity(self.config.key_prefix.len() + 1 + id_bytes.len() + 1);
        out.extend_from_slice(self.config.key_prefix.as_bytes());
        out.push(b'_');
        out.extend_from_slice(&id_bytes);
        out.push(0x02);
        out
    }

    #[inline]
    fn strip_prefix<'a>(&self, prefixed_key: &'a [u8]) -> &'a [u8] {
        let prefix_len = self.config.key_prefix.len() + 1;
        if prefixed_key.len() >= prefix_len {
            &prefixed_key[prefix_len..]
        } else {
            &[]
        }
    }

    // ---- Low-level async RawKV operations with region retry ----

    async fn raw_get_prefixed(
        &self,
        prefixed_key: &[u8],
        timeout: Duration,
    ) -> SptagResult<Option<Vec<u8>>> {
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);

        for attempt in 0..=max_retries {
            let (mut client, context, region) = match self
                .client_and_context_for_key(prefixed_key)
                .await
            {
                Ok(v) => v,
                Err(_) if attempt < max_retries => {
                    self.retry_backoff(attempt).await;
                    continue;
                }
                Err(e) => return Err(e),
            };

            let _guard = self.acquire_inflight_guard().await?;
            let mut req = Request::new(kvrpcpb::RawGetRequest {
                context: Some(context),
                key: prefixed_key.to_vec(),
                cf: String::new(),
            });
            req.set_timeout(deadline);

            let rpc_res = tokio::time::timeout(deadline, client.raw_get(req)).await;
            drop(_guard);

            match rpc_res {
                Ok(Ok(resp)) => {
                    let inner = resp.into_inner();
                    if let Some(ref reg_err) = inner.region_error {
                        if attempt >= max_retries {
                            return Err(ErrorCode::Fail);
                        }
                        self.handle_region_error(prefixed_key, reg_err, attempt)
                            .await;
                        continue;
                    }
                    if !inner.error.is_empty() {
                        return Err(ErrorCode::Fail);
                    }
                    if inner.not_found {
                        return Ok(None);
                    }
                    return Ok(Some(inner.value));
                }
                _ => {
                    if attempt >= max_retries {
                        return Err(ErrorCode::Fail);
                    }
                    self.handle_transport_error(prefixed_key, &region.leader_addr, attempt)
                        .await;
                }
            }
        }

        Err(ErrorCode::Fail)
    }

    async fn raw_put_prefixed(
        &self,
        prefixed_key: &[u8],
        value: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);

        for attempt in 0..=max_retries {
            let (mut client, context, region) = match self
                .client_and_context_for_key(prefixed_key)
                .await
            {
                Ok(v) => v,
                Err(_) if attempt < max_retries => {
                    self.retry_backoff(attempt).await;
                    continue;
                }
                Err(e) => return Err(e),
            };

            let _guard = self.acquire_inflight_guard().await?;
            let mut req = Request::new(kvrpcpb::RawPutRequest {
                context: Some(context),
                key: prefixed_key.to_vec(),
                value: value.to_vec(),
                cf: String::new(),
                ttl: 0,
                for_cas: false,
            });
            req.set_timeout(deadline);

            let rpc_res = tokio::time::timeout(deadline, client.raw_put(req)).await;
            drop(_guard);

            match rpc_res {
                Ok(Ok(resp)) => {
                    let inner = resp.into_inner();
                    if let Some(ref reg_err) = inner.region_error {
                        if attempt >= max_retries {
                            return Err(ErrorCode::Fail);
                        }
                        self.handle_region_error(prefixed_key, reg_err, attempt)
                            .await;
                        continue;
                    }
                    if !inner.error.is_empty() {
                        return Err(ErrorCode::Fail);
                    }
                    return Ok(());
                }
                _ => {
                    if attempt >= max_retries {
                        return Err(ErrorCode::Fail);
                    }
                    self.handle_transport_error(prefixed_key, &region.leader_addr, attempt)
                        .await;
                }
            }
        }

        Err(ErrorCode::Fail)
    }

    async fn raw_delete_prefixed(
        &self,
        prefixed_key: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);

        for attempt in 0..=max_retries {
            let (mut client, context, region) = match self
                .client_and_context_for_key(prefixed_key)
                .await
            {
                Ok(v) => v,
                Err(_) if attempt < max_retries => {
                    self.retry_backoff(attempt).await;
                    continue;
                }
                Err(e) => return Err(e),
            };

            let _guard = self.acquire_inflight_guard().await?;
            let mut req = Request::new(kvrpcpb::RawDeleteRequest {
                context: Some(context),
                key: prefixed_key.to_vec(),
                cf: String::new(),
                for_cas: false,
            });
            req.set_timeout(deadline);

            let rpc_res = tokio::time::timeout(deadline, client.raw_delete(req)).await;
            drop(_guard);

            match rpc_res {
                Ok(Ok(resp)) => {
                    let inner = resp.into_inner();
                    if let Some(ref reg_err) = inner.region_error {
                        if attempt >= max_retries {
                            return Err(ErrorCode::Fail);
                        }
                        self.handle_region_error(prefixed_key, reg_err, attempt)
                            .await;
                        continue;
                    }
                    if !inner.error.is_empty() {
                        return Err(ErrorCode::Fail);
                    }
                    return Ok(());
                }
                _ => {
                    if attempt >= max_retries {
                        return Err(ErrorCode::Fail);
                    }
                    self.handle_transport_error(prefixed_key, &region.leader_addr, attempt)
                        .await;
                }
            }
        }

        Err(ErrorCode::Fail)
    }

    async fn raw_delete_range_prefixed(
        &self,
        start_key: &[u8],
        end_key: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        if !end_key.is_empty() && start_key >= end_key {
            return Ok(());
        }
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);
        let mut cursor = start_key.to_vec();

        while end_key.is_empty() || cursor.as_slice() < end_key {
            let mut step_done = false;
            for attempt in 0..=max_retries {
                let (mut client, context, region) = match self
                    .client_and_context_for_key(&cursor)
                    .await
                {
                    Ok(v) => v,
                    Err(_) if attempt < max_retries => {
                        self.retry_backoff(attempt).await;
                        continue;
                    }
                    Err(e) => return Err(e),
                };

                let req_end = if !region.end_key.is_empty()
                    && (end_key.is_empty() || region.end_key.as_slice() < end_key)
                {
                    region.end_key.clone()
                } else {
                    end_key.to_vec()
                };

                let _guard = self.acquire_inflight_guard().await?;
                let mut req = Request::new(kvrpcpb::RawDeleteRangeRequest {
                    context: Some(context),
                    start_key: cursor.clone(),
                    end_key: req_end.clone(),
                    cf: String::new(),
                });
                req.set_timeout(deadline);

                let rpc_res = tokio::time::timeout(deadline, client.raw_delete_range(req)).await;
                drop(_guard);

                match rpc_res {
                    Ok(Ok(resp)) => {
                        let inner = resp.into_inner();
                        if let Some(ref reg_err) = inner.region_error {
                            if attempt >= max_retries {
                                return Err(ErrorCode::Fail);
                            }
                            self.handle_region_error(&cursor, reg_err, attempt).await;
                            continue;
                        }
                        if !inner.error.is_empty() {
                            return Err(ErrorCode::Fail);
                        }
                        if req_end.is_empty() || (!end_key.is_empty() && req_end.as_slice() >= end_key)
                        {
                            return Ok(());
                        }
                        cursor = req_end;
                        step_done = true;
                        break;
                    }
                    _ => {
                        if attempt >= max_retries {
                            return Err(ErrorCode::Fail);
                        }
                        self.handle_transport_error(&cursor, &region.leader_addr, attempt)
                            .await;
                    }
                }
            }
            if !step_done {
                return Err(ErrorCode::Fail);
            }
        }

        Ok(())
    }

    async fn raw_cas_prefixed(
        &self,
        prefixed_key: &[u8],
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);

        for attempt in 0..=max_retries {
            let (mut client, context, region) = match self
                .client_and_context_for_key(prefixed_key)
                .await
            {
                Ok(v) => v,
                Err(_) if attempt < max_retries => {
                    self.retry_backoff(attempt).await;
                    continue;
                }
                Err(e) => return Err(e),
            };

            let _guard = self.acquire_inflight_guard().await?;
            let mut req = Request::new(kvrpcpb::RawCasRequest {
                context: Some(context),
                key: prefixed_key.to_vec(),
                value: value.to_vec(),
                previous_not_exist,
                previous_value: if previous_not_exist {
                    Vec::new()
                } else {
                    previous_value.to_vec()
                },
                cf: String::new(),
                ttl: 0,
                delete: false,
            });
            req.set_timeout(deadline);

            let rpc_res =
                tokio::time::timeout(deadline, client.raw_compare_and_swap(req)).await;
            drop(_guard);

            match rpc_res {
                Ok(Ok(resp)) => {
                    let inner = resp.into_inner();
                    if let Some(ref reg_err) = inner.region_error {
                        if attempt >= max_retries {
                            return Err(ErrorCode::Fail);
                        }
                        self.handle_region_error(prefixed_key, reg_err, attempt)
                            .await;
                        continue;
                    }
                    if !inner.error.is_empty() {
                        return Err(ErrorCode::Fail);
                    }
                    return Ok(CasResult {
                        swapped: inner.succeed,
                        actual_not_exist: inner.previous_not_exist,
                        actual_value: inner.previous_value,
                    });
                }
                _ => {
                    if attempt >= max_retries {
                        return Err(ErrorCode::Fail);
                    }
                    self.handle_transport_error(prefixed_key, &region.leader_addr, attempt)
                        .await;
                }
            }
        }

        Err(ErrorCode::Fail)
    }

    /// Scans `[start_key, end_key)` across regions and pages up to `max_results` (`0` = unlimited).
    async fn split_prefixed_keys_raw(
        &self,
        mut split_keys: Vec<Vec<u8>>,
        timeout: Duration,
    ) -> SptagResult<usize> {
        split_keys.retain(|k| !k.is_empty());
        split_keys.sort_unstable();
        split_keys.dedup();
        if split_keys.is_empty() {
            return Ok(0);
        }

        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(2);
        let mut pending = split_keys;
        let mut total_regions = 0usize;

        for attempt in 0..=max_retries {
            if pending.is_empty() {
                break;
            }
            let mut groups: std::collections::BTreeMap<u64, (RegionInfo, Vec<Vec<u8>>)> =
                std::collections::BTreeMap::new();
            let mut unresolved = Vec::new();
            for key in &pending {
                match self.resolve_region(key).await {
                    Ok(reg) => {
                        // If `key` is already an exact `start_key` of a region, no split needed for it!
                        if reg.start_key == *key {
                            continue;
                        }
                        groups
                            .entry(reg.region_id)
                            .or_insert_with(|| (reg, Vec::new()))
                            .1
                            .push(key.clone());
                    }
                    Err(_) => unresolved.push(key.clone()),
                }
            }
            if groups.is_empty() && unresolved.is_empty() {
                break;
            }

            let mut retry_keys = unresolved;
            for (_rid, (reg, rkeys)) in groups {
                let Ok(mut client) = self.store_cache.get_or_create_client(&reg.leader_addr) else {
                    retry_keys.extend(rkeys);
                    continue;
                };
                let mut req = Request::new(kvrpcpb::SplitRegionRequest {
                    context: Some(reg.to_context()),
                    split_key: Vec::new(),
                    split_keys: rkeys.clone(),
                    is_raw_kv: true,
                });
                req.set_timeout(deadline);
                match tokio::time::timeout(deadline, client.split_region(req)).await {
                    Ok(Ok(resp)) => {
                        let inner = resp.into_inner();
                        if let Some(ref reg_err) = inner.region_error {
                            self.handle_region_error(&rkeys[0], reg_err, attempt).await;
                            retry_keys.extend(rkeys);
                        } else {
                            total_regions += inner.regions.len().max(2);
                            for k in &rkeys {
                                self.region_cache.invalidate_key(k);
                            }
                        }
                    }
                    Ok(Err(status)) if status.code() == tonic::Code::Unimplemented => {
                        // Single-region lightweight mock server without SplitRegion support: no-op.
                        return Ok(1);
                    }
                    _ => {
                        self.handle_transport_error(&rkeys[0], &reg.leader_addr, attempt)
                            .await;
                        retry_keys.extend(rkeys);
                    }
                }
            }

            pending = retry_keys;
            if !pending.is_empty() {
                if attempt >= max_retries {
                    return Err(ErrorCode::Fail);
                }
                self.retry_backoff(attempt).await;
            }
        }

        Ok(total_regions.max(1))
    }

    async fn raw_scan_prefixed(
        &self,
        start_key: &[u8],
        end_key: &[u8],
        max_results: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<(Vec<u8>, Vec<u8>)>> {
        if !end_key.is_empty() && start_key >= end_key {
            return Ok(Vec::new());
        }
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);
        let mut cursor = start_key.to_vec();
        let mut out = Vec::new();

        while end_key.is_empty() || cursor.as_slice() < end_key {
            if max_results > 0 && out.len() >= max_results {
                break;
            }
            let remaining = if max_results > 0 {
                (max_results - out.len()).min(DEFAULT_SCAN_PAGE_LIMIT as usize) as u32
            } else {
                DEFAULT_SCAN_PAGE_LIMIT
            };

            let mut page_ok = false;
            for attempt in 0..=max_retries {
                let (mut client, context, region) = match self
                    .client_and_context_for_key(&cursor)
                    .await
                {
                    Ok(v) => v,
                    Err(_) if attempt < max_retries => {
                        self.retry_backoff(attempt).await;
                        continue;
                    }
                    Err(e) => return Err(e),
                };

                let req_end = if !region.end_key.is_empty()
                    && (end_key.is_empty() || region.end_key.as_slice() < end_key)
                {
                    region.end_key.clone()
                } else {
                    end_key.to_vec()
                };

                let _guard = self.acquire_inflight_guard().await?;
                let mut req = Request::new(kvrpcpb::RawScanRequest {
                    context: Some(context),
                    start_key: cursor.clone(),
                    end_key: req_end.clone(),
                    limit: remaining,
                    key_only: false,
                    cf: String::new(),
                    reverse: false,
                });
                req.set_timeout(deadline);

                let rpc_res = tokio::time::timeout(deadline, client.raw_scan(req)).await;
                drop(_guard);

                match rpc_res {
                    Ok(Ok(resp)) => {
                        let inner = resp.into_inner();
                        if let Some(ref reg_err) = inner.region_error {
                            if attempt >= max_retries {
                                return Err(ErrorCode::Fail);
                            }
                            self.handle_region_error(&cursor, reg_err, attempt).await;
                            continue;
                        }

                        let mut pair_err_seen = false;
                        for kv in &inner.kvs {
                            if let Some(ref perr) = kv.error {
                                pair_err_seen = true;
                                self.handle_region_error(&kv.key, perr, attempt).await;
                                break;
                            }
                        }
                        if pair_err_seen {
                            if attempt >= max_retries {
                                return Err(ErrorCode::Fail);
                            }
                            continue;
                        }

                        let page_count = inner.kvs.len();
                        let mut last_key = None;
                        for kv in inner.kvs {
                            last_key = Some(kv.key.clone());
                            out.push((kv.key, kv.value));
                        }

                        if max_results > 0 && out.len() >= max_results {
                            return Ok(out);
                        }

                        if page_count >= remaining as usize {
                            if let Some(mut lk) = last_key {
                                lk.push(0x00);
                                cursor = lk;
                                page_ok = true;
                                break;
                            }
                        }

                        // Exhausted this region slice; advance to next region if any.
                        if req_end.is_empty() || (!end_key.is_empty() && req_end.as_slice() >= end_key)
                        {
                            return Ok(out);
                        }
                        cursor = req_end;
                        page_ok = true;
                        break;
                    }
                    _ => {
                        if attempt >= max_retries {
                            return Err(ErrorCode::Fail);
                        }
                        self.handle_transport_error(&cursor, &region.leader_addr, attempt)
                            .await;
                    }
                }
            }

            if !page_ok {
                return Err(ErrorCode::Fail);
            }
        }

        Ok(out)
    }

    // ---- Region-grouped parallel batch fanout ----

    async fn group_keys_by_region(
        &self,
        prefixed_keys: &[Vec<u8>],
    ) -> Vec<(RegionInfo, Vec<(usize, Vec<u8>)>)> {
        let mut groups: HashMap<(u64, u64), (RegionInfo, Vec<(usize, Vec<u8>)>)> = HashMap::new();
        let mut misses: Vec<usize> = Vec::new();

        {
            let guard = self.region_cache.regions.read();
            if !guard.is_empty() {
                for (idx, pkey) in prefixed_keys.iter().enumerate() {
                    if let Some((_, info)) = guard
                        .range::<[u8], _>((
                            std::ops::Bound::Unbounded,
                            std::ops::Bound::Included(pkey.as_slice()),
                        ))
                        .next_back()
                    {
                        if !info.leader_addr.is_empty()
                            && key_in_range(pkey, &info.start_key, &info.end_key)
                        {
                            let gkey = (info.region_id, info.store_id);
                            let entry = groups
                                .entry(gkey)
                                .or_insert_with(|| (info.clone(), Vec::new()));
                            entry.1.push((idx, pkey.clone()));
                            continue;
                        }
                    }
                    misses.push(idx);
                }
            } else {
                misses.extend(0..prefixed_keys.len());
            }
        }

        for idx in misses {
            let pkey = &prefixed_keys[idx];
            let region = match self.resolve_region(pkey).await {
                Ok(r) => r,
                Err(_) => {
                    let addr = self
                        .store_cache
                        .any_store_addr()
                        .or_else(|| self.region_cache.any_leader_addr())
                        .unwrap_or_default();
                    RegionInfo {
                        region_id: 0,
                        start_key: Vec::new(),
                        end_key: Vec::new(),
                        region_epoch: None,
                        leader_peer: None,
                        store_id: 0,
                        leader_addr: addr,
                    }
                }
            };
            let gkey = (region.region_id, region.store_id);
            let entry = groups
                .entry(gkey)
                .or_insert_with(|| (region, Vec::new()));
            entry.1.push((idx, pkey.clone()));
        }

        groups.into_values().collect()
    }

    async fn multi_get_prefixed_with_status(
        self: &Arc<Self>,
        prefixed_keys: &[Vec<u8>],
        timeout: Duration,
    ) -> (Vec<Option<Vec<u8>>>, Vec<bool>) {
        let n = prefixed_keys.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }

        let groups = self.group_keys_by_region(prefixed_keys).await;
        let deadline = effective_timeout(timeout);

        let mut values: Vec<Option<Vec<u8>>> = vec![None; n];
        let mut ok_flags = vec![false; n];
        let mut fallback_items = Vec::new();
        let mut unary_groups: Vec<(RegionInfo, Vec<(usize, Vec<u8>)>)> = Vec::new();

        if self.rpc_semaphore.is_none() {
            let mut by_store: HashMap<String, Vec<(RegionInfo, Vec<(usize, Vec<u8>)>)>> =
                HashMap::new();
            for (region, items) in groups {
                if !region.leader_addr.is_empty() {
                    if let Ok(pool) = self.store_cache.get_or_create_pool(&region.leader_addr) {
                        if pool.next_batch_stream().is_some() {
                            by_store
                                .entry(region.leader_addr.clone())
                                .or_default()
                                .push((region, items));
                            continue;
                        }
                    }
                }
                unary_groups.push((region, items));
            }

            if !by_store.is_empty() {
                let mut stream_set = JoinSet::new();
                for (store_addr, store_groups) in by_store {
                    let state = Arc::clone(self);
                    stream_set.spawn(async move {
                        let Ok(pool) = state.store_cache.get_or_create_pool(&store_addr) else {
                            return (store_addr, store_groups, BatchStreamOutcome::TransportError);
                        };
                        let Some(stream_slot) = pool.next_batch_stream() else {
                            return (store_addr, store_groups, BatchStreamOutcome::Unsupported);
                        };
                        let Ok(guard) = state.acquire_inflight_guard().await else {
                            return (store_addr, store_groups, BatchStreamOutcome::TransportError);
                        };
                        let mut cmd_reqs = Vec::with_capacity(store_groups.len());
                        for (region, items) in &store_groups {
                            let mut unique_keys = Vec::with_capacity(items.len());
                            let mut seen = HashMap::<Vec<u8>, ()>::with_capacity(items.len());
                            for (_, k) in items {
                                if !seen.contains_key(k) {
                                    seen.insert(k.clone(), ());
                                    unique_keys.push(k.clone());
                                }
                            }
                            cmd_reqs.push(tikvpb::batch_commands_request::Request {
                                cmd: Some(
                                    tikvpb::batch_commands_request::request::Cmd::RawBatchGet(
                                        kvrpcpb::RawBatchGetRequest {
                                            context: Some(region.to_context()),
                                            keys: unique_keys,
                                            cf: String::new(),
                                        },
                                    ),
                                ),
                            });
                        }
                        let outcome = stream_slot.submit(cmd_reqs, deadline).await;
                        drop(guard);
                        (store_addr, store_groups, outcome)
                    });
                }

                while let Some(joined) = stream_set.join_next().await {
                    let Ok((store_addr, store_groups, outcome)) = joined else {
                        continue;
                    };
                    match outcome {
                        BatchStreamOutcome::Unsupported => {
                            unary_groups.extend(store_groups);
                        }
                        BatchStreamOutcome::TransportError => {
                            if let Some((_, items)) = store_groups.first() {
                                if let Some((_, first_key)) = items.first() {
                                    self.handle_transport_error(first_key, &store_addr, 0).await;
                                }
                            }
                            for (_, items) in store_groups {
                                fallback_items.extend(items);
                            }
                        }
                        BatchStreamOutcome::Responses(resps) => {
                            for ((_, items), resp_opt) in store_groups.into_iter().zip(resps) {
                                let Some(tikvpb::batch_commands_response::Response {
                                    cmd:
                                        Some(
                                            tikvpb::batch_commands_response::response::Cmd::RawBatchGet(
                                                inner,
                                            ),
                                        ),
                                }) = resp_opt
                                else {
                                    fallback_items.extend(items);
                                    continue;
                                };
                                if let Some(ref reg_err) = inner.region_error {
                                    if let Some((_, first_key)) = items.first() {
                                        self.handle_region_error(first_key, reg_err, 0).await;
                                    }
                                    for (_, k) in &items {
                                        self.region_cache.invalidate_key(k);
                                    }
                                    fallback_items.extend(items);
                                    continue;
                                }
                                let mut result_map = HashMap::with_capacity(inner.pairs.len());
                                let mut has_pair_err = false;
                                for pair in inner.pairs {
                                    if let Some(ref perr) = pair.error {
                                        has_pair_err = true;
                                        self.handle_region_error(&pair.key, perr, 0).await;
                                        continue;
                                    }
                                    result_map.insert(pair.key, pair.value);
                                }
                                if has_pair_err {
                                    fallback_items.extend(items);
                                } else {
                                    for (orig_idx, pkey) in items {
                                        values[orig_idx] = result_map.get(&pkey).cloned();
                                        ok_flags[orig_idx] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            unary_groups = groups;
        }

        if !unary_groups.is_empty() {
            let mut join_set = JoinSet::new();
            for (region, items) in unary_groups {
                let state = Arc::clone(self);
                join_set.spawn(async move {
                    let mut unique_keys = Vec::with_capacity(items.len());
                    let mut seen = HashMap::<Vec<u8>, ()>::with_capacity(items.len());
                    for (_, k) in &items {
                        if !seen.contains_key(k) {
                            seen.insert(k.clone(), ());
                            unique_keys.push(k.clone());
                        }
                    }

                    let Ok(mut client) = state.store_cache.get_or_create_client(&region.leader_addr)
                    else {
                        return (items, None);
                    };
                    let Ok(guard) = state.acquire_inflight_guard().await else {
                        return (items, None);
                    };

                    let mut req = Request::new(kvrpcpb::RawBatchGetRequest {
                        context: Some(region.to_context()),
                        keys: unique_keys,
                        cf: String::new(),
                    });
                    req.set_timeout(deadline);

                    let rpc_res = tokio::time::timeout(deadline, client.raw_batch_get(req)).await;
                    drop(guard);

                    match rpc_res {
                        Ok(Ok(resp)) => {
                            let inner = resp.into_inner();
                            if let Some(ref reg_err) = inner.region_error {
                                if let Some((_, first_key)) = items.first() {
                                    state.handle_region_error(first_key, reg_err, 0).await;
                                }
                                for (_, k) in &items {
                                    state.region_cache.invalidate_key(k);
                                }
                                return (items, None);
                            }

                            let mut result_map = HashMap::with_capacity(inner.pairs.len());
                            let mut has_pair_err = false;
                            for pair in inner.pairs {
                                if let Some(ref perr) = pair.error {
                                    has_pair_err = true;
                                    state.handle_region_error(&pair.key, perr, 0).await;
                                    continue;
                                }
                                result_map.insert(pair.key, pair.value);
                            }
                            if has_pair_err {
                                return (items, None);
                            }
                            (items, Some(result_map))
                        }
                        _ => {
                            if let Some((_, first_key)) = items.first() {
                                state
                                    .handle_transport_error(first_key, &region.leader_addr, 0)
                                    .await;
                            }
                            (items, None)
                        }
                    }
                });
            }

            while let Some(res) = join_set.join_next().await {
                if let Ok((items, maybe_map)) = res {
                    if let Some(map) = maybe_map {
                        for (orig_idx, pkey) in items {
                            values[orig_idx] = map.get(&pkey).cloned();
                            ok_flags[orig_idx] = true;
                        }
                    } else {
                        fallback_items.extend(items);
                    }
                }
            }
        }

        if !fallback_items.is_empty() {
            let mut fb_set = JoinSet::new();
            for (orig_idx, pkey) in fallback_items {
                let state = Arc::clone(self);
                fb_set.spawn(async move {
                    let res = state.raw_get_prefixed(&pkey, timeout).await;
                    (orig_idx, res)
                });
            }
            while let Some(res) = fb_set.join_next().await {
                if let Ok((orig_idx, Ok(val))) = res {
                    values[orig_idx] = val;
                    ok_flags[orig_idx] = true;
                }
            }
        }

        (values, ok_flags)
    }

    async fn multi_put_prefixed_with_status(
        self: &Arc<Self>,
        prefixed_keys: &[Vec<u8>],
        values: &[Vec<u8>],
        timeout: Duration,
    ) -> Vec<bool> {
        let n = prefixed_keys.len();
        if n == 0 {
            return Vec::new();
        }

        let groups = self.group_keys_by_region(prefixed_keys).await;
        let deadline = effective_timeout(timeout);

        let mut ok_flags = vec![false; n];
        let mut fallback_items = Vec::new();
        let mut unary_groups: Vec<(RegionInfo, Vec<(usize, Vec<u8>)>)> = Vec::new();

        if self.rpc_semaphore.is_none() {
            let mut by_store: HashMap<String, Vec<(RegionInfo, Vec<(usize, Vec<u8>)>)>> =
                HashMap::new();
            for (region, items) in groups {
                if !region.leader_addr.is_empty() {
                    if let Ok(pool) = self.store_cache.get_or_create_pool(&region.leader_addr) {
                        if pool.next_batch_stream().is_some() {
                            by_store
                                .entry(region.leader_addr.clone())
                                .or_default()
                                .push((region, items));
                            continue;
                        }
                    }
                }
                unary_groups.push((region, items));
            }

            if !by_store.is_empty() {
                let mut stream_set = JoinSet::new();
                for (store_addr, store_groups) in by_store {
                    let state = Arc::clone(self);
                    let mut cmd_reqs = Vec::with_capacity(store_groups.len());
                    for (region, items) in &store_groups {
                        let pairs: Vec<kvrpcpb::KvPair> = items
                            .iter()
                            .map(|(idx, pkey)| kvrpcpb::KvPair {
                                error: None,
                                key: pkey.clone(),
                                value: values[*idx].clone(),
                            })
                            .collect();
                        cmd_reqs.push(tikvpb::batch_commands_request::Request {
                            cmd: Some(tikvpb::batch_commands_request::request::Cmd::RawBatchPut(
                                kvrpcpb::RawBatchPutRequest {
                                    context: Some(region.to_context()),
                                    pairs,
                                    cf: String::new(),
                                    ttl: 0,
                                    for_cas: false,
                                },
                            )),
                        });
                    }
                    stream_set.spawn(async move {
                        let Ok(pool) = state.store_cache.get_or_create_pool(&store_addr) else {
                            return (store_addr, store_groups, BatchStreamOutcome::TransportError);
                        };
                        let Some(stream_slot) = pool.next_batch_stream() else {
                            return (store_addr, store_groups, BatchStreamOutcome::Unsupported);
                        };
                        let Ok(guard) = state.acquire_inflight_guard().await else {
                            return (store_addr, store_groups, BatchStreamOutcome::TransportError);
                        };
                        let outcome = stream_slot.submit(cmd_reqs, deadline).await;
                        drop(guard);
                        (store_addr, store_groups, outcome)
                    });
                }

                while let Some(joined) = stream_set.join_next().await {
                    let Ok((store_addr, store_groups, outcome)) = joined else {
                        continue;
                    };
                    match outcome {
                        BatchStreamOutcome::Unsupported => {
                            unary_groups.extend(store_groups);
                        }
                        BatchStreamOutcome::TransportError => {
                            if let Some((_, items)) = store_groups.first() {
                                if let Some((_, first_key)) = items.first() {
                                    self.handle_transport_error(first_key, &store_addr, 0).await;
                                }
                            }
                            for (_, items) in store_groups {
                                fallback_items.extend(items);
                            }
                        }
                        BatchStreamOutcome::Responses(resps) => {
                            for ((_, items), resp_opt) in store_groups.into_iter().zip(resps) {
                                let Some(tikvpb::batch_commands_response::Response {
                                    cmd:
                                        Some(
                                            tikvpb::batch_commands_response::response::Cmd::RawBatchPut(
                                                inner,
                                            ),
                                        ),
                                }) = resp_opt
                                else {
                                    fallback_items.extend(items);
                                    continue;
                                };
                                if let Some(ref reg_err) = inner.region_error {
                                    if let Some((_, first_key)) = items.first() {
                                        self.handle_region_error(first_key, reg_err, 0).await;
                                    }
                                    for (_, k) in &items {
                                        self.region_cache.invalidate_key(k);
                                    }
                                    fallback_items.extend(items);
                                } else if !inner.error.is_empty() {
                                    fallback_items.extend(items);
                                } else {
                                    for (orig_idx, _) in items {
                                        ok_flags[orig_idx] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            unary_groups = groups;
        }

        if !unary_groups.is_empty() {
            let mut join_set = JoinSet::new();
            for (region, items) in unary_groups {
                let state = Arc::clone(self);
                let pairs: Vec<kvrpcpb::KvPair> = items
                    .iter()
                    .map(|(idx, pkey)| kvrpcpb::KvPair {
                        error: None,
                        key: pkey.clone(),
                        value: values[*idx].clone(),
                    })
                    .collect();

                join_set.spawn(async move {
                    let Ok(mut client) = state.store_cache.get_or_create_client(&region.leader_addr)
                    else {
                        return (items, false);
                    };
                    let Ok(guard) = state.acquire_inflight_guard().await else {
                        return (items, false);
                    };

                    let mut req = Request::new(kvrpcpb::RawBatchPutRequest {
                        context: Some(region.to_context()),
                        pairs,
                        cf: String::new(),
                        ttl: 0,
                        for_cas: false,
                    });
                    req.set_timeout(deadline);

                    let rpc_res = tokio::time::timeout(deadline, client.raw_batch_put(req)).await;
                    drop(guard);

                    match rpc_res {
                        Ok(Ok(resp)) => {
                            let inner = resp.into_inner();
                            if let Some(ref reg_err) = inner.region_error {
                                if let Some((_, first_key)) = items.first() {
                                    state.handle_region_error(first_key, reg_err, 0).await;
                                }
                                for (_, k) in &items {
                                    state.region_cache.invalidate_key(k);
                                }
                                return (items, false);
                            }
                            if !inner.error.is_empty() {
                                return (items, false);
                            }
                            (items, true)
                        }
                        _ => {
                            if let Some((_, first_key)) = items.first() {
                                state
                                    .handle_transport_error(first_key, &region.leader_addr, 0)
                                    .await;
                            }
                            (items, false)
                        }
                    }
                });
            }

            while let Some(res) = join_set.join_next().await {
                if let Ok((items, ok)) = res {
                    if ok {
                        for (orig_idx, _) in items {
                            ok_flags[orig_idx] = true;
                        }
                    } else {
                        fallback_items.extend(items);
                    }
                }
            }
        }

        if !fallback_items.is_empty() {
            let mut fb_set = JoinSet::new();
            for (orig_idx, pkey) in fallback_items {
                let state = Arc::clone(self);
                let val = values[orig_idx].clone();
                fb_set.spawn(async move {
                    let ok = state.raw_put_prefixed(&pkey, &val, timeout).await.is_ok();
                    (orig_idx, ok)
                });
            }
            while let Some(res) = fb_set.join_next().await {
                if let Ok((orig_idx, ok)) = res {
                    ok_flags[orig_idx] = ok;
                }
            }
        }

        ok_flags
    }

    async fn multi_delete_prefixed(
        self: &Arc<Self>,
        prefixed_keys: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<()> {
        if prefixed_keys.is_empty() {
            return Ok(());
        }

        let groups = self.group_keys_by_region(prefixed_keys).await;
        let deadline = effective_timeout(timeout);
        let mut join_set = JoinSet::new();

        for (region, items) in groups {
            let state = Arc::clone(self);
            join_set.spawn(async move {
                let keys_vec: Vec<Vec<u8>> = items.iter().map(|(_, k)| k.clone()).collect();
                if let Ok(mut client) = state.store_cache.get_or_create_client(&region.leader_addr)
                {
                    if let Ok(guard) = state.acquire_inflight_guard().await {
                        let mut req = Request::new(kvrpcpb::RawBatchDeleteRequest {
                            context: Some(region.to_context()),
                            keys: keys_vec,
                            cf: String::new(),
                        });
                        req.set_timeout(deadline);
                        let rpc_res =
                            tokio::time::timeout(deadline, client.raw_batch_delete(req)).await;
                        drop(guard);

                        if let Ok(Ok(resp)) = rpc_res {
                            let inner = resp.into_inner();
                            if inner.region_error.is_none() && inner.error.is_empty() {
                                return Ok(());
                            }
                            if let Some(ref reg_err) = inner.region_error {
                                if let Some((_, first_key)) = items.first() {
                                    state.handle_region_error(first_key, reg_err, 0).await;
                                }
                            }
                        }
                    }
                }

                for (_, pkey) in items {
                    state.region_cache.invalidate_key(&pkey);
                    state.raw_delete_prefixed(&pkey, timeout).await?;
                }
                Ok::<(), ErrorCode>(())
            });
        }

        let mut first_err = Ok(());
        while let Some(res) = join_set.join_next().await {
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) if first_err.is_ok() => first_err = Err(e),
                Err(_) if first_err.is_ok() => first_err = Err(ErrorCode::Fail),
                _ => {}
            }
        }
        first_err
    }

    async fn multi_cas_prefixed(
        self: &Arc<Self>,
        prefixed_keys: Vec<Vec<u8>>,
        values: &[Vec<u8>],
        previous_not_exist: &[bool],
        previous_values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        let n = prefixed_keys.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 {
            return Ok(vec![
                self.raw_cas_prefixed(
                    &prefixed_keys[0],
                    &values[0],
                    previous_not_exist[0],
                    &previous_values[0],
                    timeout,
                )
                .await?,
            ]);
        }

        let mut join_set = JoinSet::new();
        for (idx, pkey) in prefixed_keys.into_iter().enumerate() {
            let state = Arc::clone(self);
            let val = values[idx].clone();
            let not_exist = previous_not_exist[idx];
            let prev = if not_exist {
                Vec::new()
            } else {
                previous_values[idx].clone()
            };
            join_set.spawn(async move {
                let res = state
                    .raw_cas_prefixed(&pkey, &val, not_exist, &prev, timeout)
                    .await?;
                Ok::<(usize, CasResult), ErrorCode>((idx, res))
            });
        }

        let mut out: Vec<Option<CasResult>> = vec![None; n];
        let mut first_err = Ok(());
        while let Some(res) = join_set.join_next().await {
            match res {
                Ok(Ok((idx, cas))) => out[idx] = Some(cas),
                Ok(Err(e)) if first_err.is_ok() => first_err = Err(e),
                Err(_) if first_err.is_ok() => first_err = Err(ErrorCode::Fail),
                _ => {}
            }
        }
        first_err?;
        out.into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(ErrorCode::Fail)
    }

    // ---- Multi-Chunk Posting async helpers ----

    async fn put_chunk_and_count_async(
        &self,
        chunk_key: Vec<u8>,
        chunk_value: &[u8],
        count_key: Vec<u8>,
        new_count: i32,
        allow_split_fallback: bool,
        timeout: Duration,
    ) -> SptagResult<()> {
        let count_bytes = new_count.to_le_bytes();
        let deadline = effective_timeout(timeout);
        let max_retries = self.config.max_retries.max(1);

        for attempt in 0..=max_retries {
            let chunk_region = self.resolve_region(&chunk_key).await;
            let count_region = self.resolve_region(&count_key).await;

            match (chunk_region, count_region) {
                (Ok(r1), Ok(r2)) if r1.region_id == r2.region_id && r1.store_id == r2.store_id => {
                    if let Ok(mut client) = self.store_cache.get_or_create_client(&r1.leader_addr) {
                        let _guard = self.acquire_inflight_guard().await?;
                        let mut req = Request::new(kvrpcpb::RawBatchPutRequest {
                            context: Some(r1.to_context()),
                            pairs: vec![
                                kvrpcpb::KvPair {
                                    error: None,
                                    key: chunk_key.clone(),
                                    value: chunk_value.to_vec(),
                                },
                                kvrpcpb::KvPair {
                                    error: None,
                                    key: count_key.clone(),
                                    value: count_bytes.to_vec(),
                                },
                            ],
                            cf: String::new(),
                            ttl: 0,
                            for_cas: false,
                        });
                        req.set_timeout(deadline);
                        let rpc_res =
                            tokio::time::timeout(deadline, client.raw_batch_put(req)).await;
                        drop(_guard);

                        match rpc_res {
                            Ok(Ok(resp)) => {
                                let inner = resp.into_inner();
                                if let Some(ref reg_err) = inner.region_error {
                                    self.handle_region_error(&chunk_key, reg_err, attempt).await;
                                    self.region_cache.invalidate_key(&count_key);
                                    if allow_split_fallback {
                                        break;
                                    }
                                    if attempt >= max_retries {
                                        return Err(ErrorCode::Fail);
                                    }
                                    continue;
                                }
                                if !inner.error.is_empty() {
                                    return Err(ErrorCode::Fail);
                                }
                                return Ok(());
                            }
                            _ => {
                                self.handle_transport_error(&chunk_key, &r1.leader_addr, attempt)
                                    .await;
                                self.region_cache.invalidate_key(&count_key);
                                if allow_split_fallback {
                                    break;
                                }
                                if attempt >= max_retries {
                                    return Err(ErrorCode::Fail);
                                }
                            }
                        }
                    } else if allow_split_fallback {
                        break;
                    } else if attempt >= max_retries {
                        return Err(ErrorCode::Fail);
                    }
                }
                (Ok(_), Ok(_)) => {
                    // chunk_key and count_key span distinct regions after a split; write each with retry.
                    break;
                }
                _ => {
                    if attempt >= max_retries {
                        return Err(ErrorCode::Fail);
                    }
                    self.retry_backoff(attempt).await;
                }
            }
        }

        self.raw_put_prefixed(&chunk_key, chunk_value, timeout)
            .await?;
        self.raw_put_prefixed(&count_key, &count_bytes, timeout)
            .await?;
        Ok(())
    }

    async fn scan_posting_async(
        &self,
        head_id: SizeType,
        timeout: Duration,
    ) -> SptagResult<Option<(Vec<u8>, usize)>> {
        let start_key = self.make_chunk_key(head_id, &[]);
        let end_key = self.make_chunk_end_key(head_id);
        let kvs = self.raw_scan_prefixed(&start_key, &end_key, 0, timeout).await?;
        if kvs.is_empty() {
            return Ok(None);
        }
        let chunk_count = kvs.len();
        let total_bytes: usize = kvs.iter().map(|(_, v)| v.len()).sum();
        let mut concat = Vec::with_capacity(total_bytes);
        for (_, v) in kvs {
            concat.extend_from_slice(&v);
        }
        Ok(Some((concat, chunk_count)))
    }
}

/// Synchronous `KeyValueIO` implementation backed by TiKV RawKV + PD gRPC.
///
/// Owns an internal multi-threaded Tokio runtime (and optional `tokio::sync::Semaphore`
/// bounding concurrent in-flight RPCs when `async_rpc_max_inflight > 0`).
pub struct TikvIo {
    runtime: Mutex<Option<Runtime>>,
    rt_handle: Handle,
    core: Arc<CoreState>,
    posting_count_cache: Option<PostingCountCache>,
    scan_cursor_state: Mutex<(Vec<(SizeType, Vec<u8>)>, usize)>,
}

impl TikvIo {
    /// Creates a new `TikvIo` matching the C++ `TiKVIO` constructor parameters.
    pub fn new(
        pd_addresses: &str,
        key_prefix: &str,
        use_multi_chunk_posting: bool,
        posting_count_cache_capacity: usize,
        async_rpc_max_inflight: usize,
    ) -> SptagResult<Self> {
        Self::from_config(TikvIoConfig {
            pd_addresses: pd_addresses.to_string(),
            key_prefix: key_prefix.to_string(),
            use_multi_chunk_posting,
            posting_count_cache_capacity,
            async_rpc_max_inflight,
            ..TikvIoConfig::default()
        })
    }

    /// Creates a `TikvIo` from [`TikvIoConfig`], connecting to PD and discovering `cluster_id` + leader.
    pub fn from_config(config: TikvIoConfig) -> SptagResult<Self> {
        let pd_addresses: Vec<String> = config
            .pd_addresses
            .split(',')
            .map(normalize_addr)
            .filter(|s| !s.is_empty())
            .collect();
        if pd_addresses.is_empty() {
            return Err(ErrorCode::LackOfInputs);
        }

        let mut rt_builder = RuntimeBuilder::new_multi_thread();
        if let Some(workers) = config.worker_threads {
            rt_builder.worker_threads(workers.max(1));
        }
        let runtime = rt_builder
            .enable_all()
            .thread_name("sptag-tikv-io")
            .build()
            .map_err(|_| ErrorCode::Fail)?;
        let rt_handle = runtime.handle().clone();

        let rpc_semaphore = if config.async_rpc_max_inflight > 0 {
            Some(Arc::new(Semaphore::new(config.async_rpc_max_inflight)))
        } else {
            None
        };

        let posting_count_cache = if config.use_multi_chunk_posting {
            Some(PostingCountCache::new(
                config.posting_count_cache_capacity.max(1),
            ))
        } else {
            None
        };

        let posting_limit = config.posting_size_limit.unwrap_or(0);
        let channels_per_store = config.channels_per_store.max(1);

        let core = Arc::new(CoreState {
            config,
            pd_addresses,
            cluster_id: AtomicU64::new(0),
            pd_leader_addr: RwLock::new(String::new()),
            pd_client: AsyncMutex::new(None),
            region_cache: RegionCache::new(),
            store_cache: StoreChannelCache::new(channels_per_store),
            rpc_semaphore,
            inflight_rpcs: AtomicUsize::new(0),
            max_observed_inflight_rpcs: AtomicUsize::new(0),
            total_rpcs: AtomicU64::new(0),
            region_error_retries: AtomicU64::new(0),
            posting_size_limit: AtomicUsize::new(posting_limit),
            chunk_seq: AtomicU64::new(0),
            available: AtomicBool::new(false),
        });

        let io = Self {
            runtime: Mutex::new(Some(runtime)),
            rt_handle,
            core,
            posting_count_cache,
            scan_cursor_state: Mutex::new((Vec::new(), 0)),
        };

        // Connect to PD and discover cluster_id + leader.
        io.block_on(async { io.core.reconnect_pd().await })?;
        io.core.available.store(true, Ordering::Release);
        Ok(io)
    }

    /// Builder-style setter for `posting_size_limit` in bytes (`0` disables limit).
    pub fn with_posting_size_limit(self, limit_bytes: usize) -> Self {
        self.core
            .posting_size_limit
            .store(limit_bytes, Ordering::Release);
        self
    }

    pub fn set_posting_size_limit(&self, limit_bytes: Option<usize>) {
        self.core
            .posting_size_limit
            .store(limit_bytes.unwrap_or(0), Ordering::Release);
    }

    #[inline]
    pub fn cluster_id(&self) -> u64 {
        self.core.cluster_id.load(Ordering::Acquire)
    }

    #[inline]
    pub fn pd_leader_address(&self) -> String {
        self.core.pd_leader_addr.read().clone()
    }

    #[inline]
    pub fn key_prefix(&self) -> &str {
        &self.core.config.key_prefix
    }

    #[inline]
    pub fn use_multi_chunk_posting(&self) -> bool {
        self.core.config.use_multi_chunk_posting
    }

    #[inline]
    pub fn region_cache(&self) -> &RegionCache {
        &self.core.region_cache
    }

    #[inline]
    pub fn posting_count_cache(&self) -> Option<&PostingCountCache> {
        self.posting_count_cache.as_ref()
    }

    #[inline]
    pub fn max_observed_inflight_rpcs(&self) -> usize {
        self.core.max_observed_inflight_rpcs.load(Ordering::Acquire)
    }

    #[inline]
    pub fn total_rpcs(&self) -> u64 {
        self.core.total_rpcs.load(Ordering::Acquire)
    }

    #[inline]
    pub fn region_error_retries(&self) -> u64 {
        self.core.region_error_retries.load(Ordering::Acquire)
    }

    pub fn reset_rpc_stats(&self) {
        self.core
            .max_observed_inflight_rpcs
            .store(0, Ordering::Release);
        self.core.total_rpcs.store(0, Ordering::Release);
        self.core.region_error_retries.store(0, Ordering::Release);
    }

    /// Executes an async future on `TikvIo`'s internal multi-threaded runtime safely,
    /// whether called from a synchronous OS thread or from within an existing Tokio runtime.
    fn block_on<F>(&self, fut: F) -> F::Output
    where
        F: Future + Send,
        F::Output: Send,
    {
        if Handle::try_current().is_ok() {
            let handle = &self.rt_handle;
            std::thread::scope(|s| {
                s.spawn(|| handle.block_on(fut))
                    .join()
                    .expect("sptag-tikv runtime task panicked")
            })
        } else {
            self.rt_handle.block_on(fut)
        }
    }

    // ---- Key formatting helpers ----

    #[inline]
    pub fn make_prefixed_key(&self, raw_key: &[u8]) -> Vec<u8> {
        self.core.make_prefixed_key(raw_key)
    }

    #[inline]
    pub fn make_posting_key(&self, key: SizeType) -> Vec<u8> {
        self.core.make_posting_key(key)
    }

    #[inline]
    pub fn make_chunk_key(&self, head_id: SizeType, suffix: &[u8]) -> Vec<u8> {
        self.core.make_chunk_key(head_id, suffix)
    }

    #[inline]
    pub fn make_chunk_end_key(&self, head_id: SizeType) -> Vec<u8> {
        self.core.make_chunk_end_key(head_id)
    }

    #[inline]
    pub fn make_count_key(&self, head_id: SizeType) -> Vec<u8> {
        self.core.make_count_key(head_id)
    }

    /// Pre-splits the RawKV hash-sharded keyspace (`{prefix}_s/00/ .. {prefix}_s/ff/`) into
    /// `num_regions` evenly spaced RawKV regions (`is_raw_kv = true`, power of two in `2..=256`),
    /// avoiding PD `0xFF` memcomparable key-encoding mismatches on RawKV clusters.
    pub fn split_sharded_regions(
        &self,
        num_regions: usize,
        timeout: Duration,
    ) -> SptagResult<usize> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if num_regions <= 1 {
            return Ok(1);
        }
        if num_regions > 256 || !num_regions.is_power_of_two() {
            return Err(ErrorCode::Undefined);
        }
        let step = 256 / num_regions;
        let mut boundaries = Vec::with_capacity(num_regions + 1);
        boundaries.push(self.core.make_prefixed_key(b"s/00/"));
        for b in (step..256).step_by(step) {
            boundaries.push(self.core.make_prefixed_key(format!("s/{b:02x}/").as_bytes()));
        }
        boundaries.push(self.core.make_prefixed_key(b"s/fg/"));
        self.block_on(self.core.split_prefixed_keys_raw(boundaries, timeout))
    }

    // ---- Explicit batch & range operations ----

    /// Region-grouped parallel `RawBatchGet` returning `(values, ok_flags)` per key.
    pub fn multi_get_with_status(
        &self,
        keys: &[String],
        timeout: Duration,
    ) -> SptagResult<(Vec<Option<Vec<u8>>>, Vec<bool>)> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let prefixed: Vec<Vec<u8>> = keys
            .iter()
            .map(|k| self.core.make_prefixed_key(k.as_bytes()))
            .collect();
        Ok(self.block_on(self.core.multi_get_prefixed_with_status(&prefixed, timeout)))
    }

    /// Region-grouped parallel `RawBatchPut` returning per-key `ok_flags`.
    pub fn multi_put_with_status(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<bool>> {
        if keys.len() != values.len() {
            return Err(ErrorCode::Undefined);
        }
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let prefixed: Vec<Vec<u8>> = keys
            .iter()
            .map(|k| self.core.make_prefixed_key(k.as_bytes()))
            .collect();
        Ok(self.block_on(
            self.core
                .multi_put_prefixed_with_status(&prefixed, values, timeout),
        ))
    }

    /// Region-grouped parallel `RawBatchPut` for integer posting keys.
    pub fn multi_put(
        &self,
        keys: &[SizeType],
        values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<()> {
        if keys.len() != values.len() {
            return Err(ErrorCode::Undefined);
        }
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok(());
        }
        for v in values {
            self.core.check_posting_limit(v.len())?;
        }
        if self.core.config.use_multi_chunk_posting {
            for (&k, v) in keys.iter().zip(values.iter()) {
                self.put(k, v, timeout)?;
            }
            return Ok(());
        }
        let prefixed: Vec<Vec<u8>> = keys.iter().map(|&k| self.core.make_posting_key(k)).collect();
        let ok_flags = self.block_on(
            self.core
                .multi_put_prefixed_with_status(&prefixed, values, timeout),
        );
        if ok_flags.into_iter().all(|ok| ok) {
            Ok(())
        } else {
            Err(ErrorCode::Fail)
        }
    }

    /// Region-grouped parallel `RawBatchDelete` for string keys.
    pub fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok(());
        }
        let prefixed: Vec<Vec<u8>> = keys
            .iter()
            .map(|k| self.core.make_prefixed_key(k.as_bytes()))
            .collect();
        self.block_on(self.core.multi_delete_prefixed(&prefixed, timeout))
    }

    /// Scans `[start_key, end_key)` (unprefixed caller keys; `key_prefix` is applied automatically),
    /// returning `(unprefixed_key, value)` pairs in lexicographical order.
    pub fn raw_scan(
        &self,
        start_key: &[u8],
        end_key: &[u8],
        limit: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<(Vec<u8>, Vec<u8>)>> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let p_start = self.core.make_prefixed_key(start_key);
        let p_end = if end_key.is_empty() {
            let mut e = Vec::with_capacity(self.core.config.key_prefix.len() + 1);
            e.extend_from_slice(self.core.config.key_prefix.as_bytes());
            e.push(b'_' + 1);
            e
        } else {
            self.core.make_prefixed_key(end_key)
        };
        let raw_kvs = self.block_on(self.core.raw_scan_prefixed(&p_start, &p_end, limit, timeout))?;
        Ok(raw_kvs
            .into_iter()
            .map(|(k, v)| (self.core.strip_prefix(&k).to_vec(), v))
            .collect())
    }

    /// Deletes `[start_key, end_key)` (unprefixed caller keys; `key_prefix` is applied automatically).
    pub fn raw_delete_range(
        &self,
        start_key: &[u8],
        end_key: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let p_start = self.core.make_prefixed_key(start_key);
        let p_end = self.core.make_prefixed_key(end_key);
        self.block_on(self.core.raw_delete_range_prefixed(&p_start, &p_end, timeout))
    }

    // ---- Multi-Chunk Posting APIs ----

    pub fn put_base_chunk(
        &self,
        head_id: SizeType,
        value: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        let key = self.core.make_chunk_key(head_id, &[]);
        self.block_on(self.core.raw_put_prefixed(&key, value, timeout))
    }

    pub fn put_chunk(
        &self,
        head_id: SizeType,
        value: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        let suffix = self.core.next_chunk_suffix();
        let key = self.core.make_chunk_key(head_id, &suffix);
        self.block_on(self.core.raw_put_prefixed(&key, value, timeout))
    }

    pub fn put_base_chunk_and_count(
        &self,
        head_id: SizeType,
        value: &[u8],
        new_count: i32,
        timeout: Duration,
    ) -> SptagResult<()> {
        let chunk_key = self.core.make_chunk_key(head_id, &[]);
        let count_key = self.core.make_count_key(head_id);
        self.block_on(self.core.put_chunk_and_count_async(
            chunk_key,
            value,
            count_key,
            new_count,
            false,
            timeout,
        ))
    }

    pub fn put_chunk_and_count(
        &self,
        head_id: SizeType,
        chunk_value: &[u8],
        new_count: i32,
        timeout: Duration,
    ) -> SptagResult<()> {
        let suffix = self.core.next_chunk_suffix();
        let chunk_key = self.core.make_chunk_key(head_id, &suffix);
        let count_key = self.core.make_count_key(head_id);
        self.block_on(self.core.put_chunk_and_count_async(
            chunk_key,
            chunk_value,
            count_key,
            new_count,
            true,
            timeout,
        ))
    }

    /// Scans all chunks of `head_id` in lexicographical order, returning `Some((concatenated_bytes, chunk_count))`
    /// or `None` if no chunks exist.
    pub fn scan_posting(
        &self,
        head_id: SizeType,
        timeout: Duration,
    ) -> SptagResult<Option<(Vec<u8>, usize)>> {
        self.block_on(self.core.scan_posting_async(head_id, timeout))
    }

    /// Parallel multi-posting scan for `use_multi_chunk_posting`.
    pub fn multi_scan_postings(
        &self,
        head_ids: &[SizeType],
        timeout: Duration,
    ) -> SptagResult<Vec<Option<Vec<u8>>>> {
        if head_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.block_on(async {
            let mut join_set = JoinSet::new();
            for (idx, &head_id) in head_ids.iter().enumerate() {
                let state = Arc::clone(&self.core);
                join_set.spawn(async move {
                    let res = state.scan_posting_async(head_id, timeout).await;
                    (idx, res)
                });
            }
            let mut out = vec![None; head_ids.len()];
            let mut first_err = Ok(());
            while let Some(res) = join_set.join_next().await {
                match res {
                    Ok((idx, Ok(Some((bytes, _))))) => out[idx] = Some(bytes),
                    Ok((_, Ok(None))) => {}
                    Ok((_, Err(e))) if first_err.is_ok() => first_err = Err(e),
                    Err(_) if first_err.is_ok() => first_err = Err(ErrorCode::Fail),
                    _ => {}
                }
            }
            first_err.map(|()| out)
        })
    }

    pub fn delete_posting(&self, head_id: SizeType, timeout: Duration) -> SptagResult<()> {
        let start_key = self.core.make_chunk_key(head_id, &[]);
        let end_key = self.core.make_chunk_end_key(head_id);
        self.block_on(
            self.core
                .raw_delete_range_prefixed(&start_key, &end_key, timeout),
        )
    }

    pub fn get_posting_count(&self, head_id: SizeType, timeout: Duration) -> SptagResult<i32> {
        let key = self.core.make_count_key(head_id);
        match self.block_on(self.core.raw_get_prefixed(&key, timeout))? {
            Some(bytes) if bytes.len() >= 4 => {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(&bytes[..4]);
                Ok(i32::from_le_bytes(arr))
            }
            _ => Ok(0),
        }
    }

    pub fn batch_get_posting_counts(
        &self,
        head_ids: &[SizeType],
        timeout: Duration,
    ) -> SptagResult<Vec<i32>> {
        if head_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut counts = vec![0i32; head_ids.len()];
        let mut miss_indices = Vec::new();
        let mut miss_keys = Vec::new();

        for (i, &hid) in head_ids.iter().enumerate() {
            if let Some(ref cache) = self.posting_count_cache {
                if let Some(c) = cache.get(hid) {
                    counts[i] = c;
                    continue;
                }
            }
            miss_indices.push(i);
            miss_keys.push(self.core.make_count_key(hid));
        }

        if !miss_keys.is_empty() {
            let (vals, ok_flags) =
                self.block_on(self.core.multi_get_prefixed_with_status(&miss_keys, timeout));
            for (m_idx, &orig_idx) in miss_indices.iter().enumerate() {
                if !ok_flags[m_idx] {
                    return Err(ErrorCode::Fail);
                }
                let count = match &vals[m_idx] {
                    Some(b) if b.len() >= 4 => {
                        let mut arr = [0u8; 4];
                        arr.copy_from_slice(&b[..4]);
                        i32::from_le_bytes(arr)
                    }
                    Some(_) => return Err(ErrorCode::PostingSizeError),
                    None => 0,
                };
                counts[orig_idx] = count;
                if let Some(ref cache) = self.posting_count_cache {
                    cache.put(head_ids[orig_idx], count);
                }
            }
        }

        Ok(counts)
    }

    pub fn set_posting_count(
        &self,
        head_id: SizeType,
        count: i32,
        timeout: Duration,
    ) -> SptagResult<()> {
        let key = self.core.make_count_key(head_id);
        self.block_on(self.core.raw_put_prefixed(&key, &count.to_le_bytes(), timeout))
    }

    pub fn delete_posting_count(&self, head_id: SizeType, timeout: Duration) -> SptagResult<()> {
        let key = self.core.make_count_key(head_id);
        self.block_on(self.core.raw_delete_prefixed(&key, timeout))
    }
}

impl KeyValueIO for TikvIo {
    fn shut_down(&self) {
        let was_available = self.core.available.swap(false, Ordering::AcqRel);
        if was_available {
            self.core.region_cache.clear();
            self.core.store_cache.clear();
            if let Some(ref cache) = self.posting_count_cache {
                cache.clear();
            }
        }
        if let Some(rt) = self.runtime.lock().take() {
            rt.shutdown_background();
        }
    }

    fn available(&self) -> bool {
        self.core.available.load(Ordering::Acquire)
    }

    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let prefixed = self.core.make_prefixed_key(key.as_bytes());
        self.block_on(self.core.raw_get_prefixed(&prefixed, timeout))
    }

    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if self.core.config.use_multi_chunk_posting {
            return Ok(self.scan_posting(key, timeout)?.map(|(bytes, _)| bytes));
        }
        let prefixed = self.core.make_posting_key(key);
        self.block_on(self.core.raw_get_prefixed(&prefixed, timeout))
    }

    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if self.core.config.use_multi_chunk_posting {
            return self.multi_scan_postings(keys, timeout);
        }
        let prefixed: Vec<Vec<u8>> = keys.iter().map(|&k| self.core.make_posting_key(k)).collect();
        let (values, ok_flags) =
            self.block_on(self.core.multi_get_prefixed_with_status(&prefixed, timeout));
        if ok_flags.into_iter().all(|ok| ok) {
            Ok(values)
        } else {
            Err(ErrorCode::Fail)
        }
    }

    fn multi_get_str(
        &self,
        keys: &[String],
        timeout: Duration,
    ) -> SptagResult<Vec<Option<Vec<u8>>>> {
        let (values, ok_flags) = self.multi_get_with_status(keys, timeout)?;
        if ok_flags.into_iter().all(|ok| ok) {
            Ok(values)
        } else {
            Err(ErrorCode::Fail)
        }
    }

    fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let prefixed = self.core.make_prefixed_key(key.as_bytes());
        self.block_on(self.core.raw_put_prefixed(&prefixed, value, timeout))
    }

    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        self.core.check_posting_limit(value.len())?;

        if self.core.config.use_multi_chunk_posting {
            let _ = self.delete_posting(key, timeout);
            let count = value.len() as i32;
            self.put_base_chunk_and_count(key, value, count, timeout)?;
            if let Some(ref cache) = self.posting_count_cache {
                cache.put(key, count);
            }
            return Ok(());
        }

        let prefixed = self.core.make_posting_key(key);
        self.block_on(self.core.raw_put_prefixed(&prefixed, value, timeout))
    }

    fn multi_put(
        &self,
        keys: &[SizeType],
        values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<()> {
        TikvIo::multi_put(self, keys, values, timeout)
    }

    fn multi_put_str(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<bool>> {
        self.multi_put_with_status(keys, values, timeout)
    }

    fn compare_and_swap(
        &self,
        key: &str,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let prefixed = self.core.make_prefixed_key(key.as_bytes());
        self.block_on(self.core.raw_cas_prefixed(
            &prefixed,
            value,
            previous_not_exist,
            previous_value,
            timeout,
        ))
    }

    fn multi_compare_and_swap(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        previous_not_exist: &[bool],
        previous_values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        if keys.len() != values.len()
            || keys.len() != previous_not_exist.len()
            || keys.len() != previous_values.len()
        {
            return Err(ErrorCode::Undefined);
        }
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let prefixed: Vec<Vec<u8>> = keys
            .iter()
            .map(|k| self.core.make_prefixed_key(k.as_bytes()))
            .collect();
        self.block_on(self.core.multi_cas_prefixed(
            prefixed,
            values,
            previous_not_exist,
            previous_values,
            timeout,
        ))
    }

    fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        if !self.available() || value.is_empty() {
            return Err(ErrorCode::Fail);
        }

        if self.core.config.use_multi_chunk_posting {
            let current_count = if let Some(ref cache) = self.posting_count_cache {
                match cache.get(key) {
                    Some(c) => c,
                    None => {
                        let c = self
                            .get_posting_count(key, timeout)
                            .map_err(|_| ErrorCode::PostingSizeError)?;
                        cache.put(key, c);
                        c
                    }
                }
            } else {
                self.get_posting_count(key, timeout)
                    .map_err(|_| ErrorCode::PostingSizeError)?
            };

            let new_len = (current_count.max(0) as usize) + value.len();
            self.core.check_posting_limit(new_len)?;
            self.put_chunk_and_count(key, value, new_len as i32, timeout)?;
            if let Some(ref cache) = self.posting_count_cache {
                cache.put(key, new_len as i32);
            }
            return Ok(new_len);
        }

        let prefixed = self.core.make_posting_key(key);
        self.block_on(async {
            let mut full = self
                .core
                .raw_get_prefixed(&prefixed, timeout)
                .await?
                .unwrap_or_default();
            let new_len = full.len() + value.len();
            self.core.check_posting_limit(new_len)?;
            full.extend_from_slice(value);
            self.core.raw_put_prefixed(&prefixed, &full, timeout).await?;
            Ok(new_len)
        })
    }

    fn merge_with_cas(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        if !self.available() || value.is_empty() {
            return Err(ErrorCode::Fail);
        }
        if self.core.config.use_multi_chunk_posting {
            return Err(ErrorCode::Undefined);
        }

        let prefixed = self.core.make_posting_key(key);
        let max_conflicts = self.core.config.max_cas_conflicts.max(16);

        self.block_on(async {
            let initial = self.core.raw_get_prefixed(&prefixed, timeout).await?;
            let (mut expected_not_exist, mut expected_val) = match initial {
                Some(v) => (false, v),
                None => (true, Vec::new()),
            };

            for conflict in 0..max_conflicts {
                let merged_len = expected_val.len() + value.len();
                self.core.check_posting_limit(merged_len)?;

                let mut merged = Vec::with_capacity(merged_len);
                merged.extend_from_slice(&expected_val);
                merged.extend_from_slice(value);

                let cas_res = self
                    .core
                    .raw_cas_prefixed(
                        &prefixed,
                        &merged,
                        expected_not_exist,
                        &expected_val,
                        timeout,
                    )
                    .await?;

                if cas_res.swapped {
                    return Ok(merged_len);
                }

                expected_not_exist = cas_res.actual_not_exist;
                expected_val = if cas_res.actual_not_exist {
                    Vec::new()
                } else {
                    cas_res.actual_value
                };

                if conflict >= 4 {
                    tokio::task::yield_now().await;
                }
            }

            Err(ErrorCode::KeyConflict)
        })
    }

    fn multi_merge(
        &self,
        keys: &[SizeType],
        values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<usize>> {
        if keys.len() != values.len() {
            return Err(ErrorCode::Undefined);
        }
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        for v in values {
            if v.is_empty() {
                return Err(ErrorCode::Fail);
            }
        }

        if self.core.config.use_multi_chunk_posting {
            let counts = self.batch_get_posting_counts(keys, timeout)?;
            let mut new_sizes = Vec::with_capacity(keys.len());
            for (&c, v) in counts.iter().zip(values.iter()) {
                let sz = (c.max(0) as usize) + v.len();
                self.core.check_posting_limit(sz)?;
                new_sizes.push(sz);
            }

            self.block_on(async {
                let mut join_set = JoinSet::new();
                for i in 0..keys.len() {
                    let state = Arc::clone(&self.core);
                    let hid = keys[i];
                    let val = values[i].clone();
                    let new_cnt = new_sizes[i] as i32;
                    join_set.spawn(async move {
                        let suffix = state.next_chunk_suffix();
                        let chunk_key = state.make_chunk_key(hid, &suffix);
                        let count_key = state.make_count_key(hid);
                        let res = state
                            .put_chunk_and_count_async(
                                chunk_key, &val, count_key, new_cnt, true, timeout,
                            )
                            .await;
                        (i, res)
                    });
                }

                let mut first_err = Ok(());
                while let Some(res) = join_set.join_next().await {
                    match res {
                        Ok((idx, Ok(()))) => {
                            if let Some(ref cache) = self.posting_count_cache {
                                cache.put(keys[idx], new_sizes[idx] as i32);
                            }
                        }
                        Ok((_, Err(e))) if first_err.is_ok() => first_err = Err(e),
                        Err(_) if first_err.is_ok() => first_err = Err(ErrorCode::Fail),
                        _ => {}
                    }
                }
                first_err
            })?;

            return Ok(new_sizes);
        }

        // Single-key mode: region-grouped MultiGetWithStatus + MultiPutWithStatus + fallback Merge.
        let prefixed: Vec<Vec<u8>> = keys.iter().map(|&k| self.core.make_posting_key(k)).collect();
        let (existing_vals, get_ok) =
            self.block_on(self.core.multi_get_prefixed_with_status(&prefixed, timeout));

        let mut sizes = vec![0usize; keys.len()];
        let mut put_prefixed_keys = Vec::with_capacity(keys.len());
        let mut put_values = Vec::with_capacity(keys.len());
        let mut put_slot_for_idx = vec![None::<usize>; keys.len()];

        for i in 0..keys.len() {
            if !get_ok[i] {
                continue;
            }
            let mut merged = existing_vals[i].clone().unwrap_or_default();
            let new_len = merged.len() + values[i].len();
            self.core.check_posting_limit(new_len)?;
            merged.extend_from_slice(&values[i]);
            sizes[i] = new_len;
            put_slot_for_idx[i] = Some(put_prefixed_keys.len());
            put_prefixed_keys.push(prefixed[i].clone());
            put_values.push(merged);
        }

        let put_ok = if !put_prefixed_keys.is_empty() {
            self.block_on(self.core.multi_put_prefixed_with_status(
                &put_prefixed_keys,
                &put_values,
                timeout,
            ))
        } else {
            Vec::new()
        };

        let mut first_err = Ok(());
        for i in 0..keys.len() {
            let ok = put_slot_for_idx[i]
                .and_then(|slot| put_ok.get(slot).copied())
                .unwrap_or(false);
            if !ok {
                match self.merge(keys[i], &values[i], timeout) {
                    Ok(sz) => sizes[i] = sz,
                    Err(e) if first_err.is_ok() => first_err = Err(e),
                    Err(_) => {}
                }
            }
        }

        first_err.map(|()| sizes)
    }

    fn delete(&self, key: SizeType) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let default_timeout = Duration::from_secs(10);
        if self.core.config.use_multi_chunk_posting {
            let _ = self.delete_posting_count(key, default_timeout);
            if let Some(ref cache) = self.posting_count_cache {
                cache.remove(key);
            }
            return self.delete_posting(key, default_timeout);
        }
        let prefixed = self.core.make_posting_key(key);
        self.block_on(self.core.raw_delete_prefixed(&prefixed, default_timeout))
    }

    fn delete_str(&self, key: &str, timeout: Duration) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let prefixed = self.core.make_prefixed_key(key.as_bytes());
        self.block_on(self.core.raw_delete_prefixed(&prefixed, timeout))
    }

    fn compare_and_swap_posting(
        &self,
        key: SizeType,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        if self.core.config.use_multi_chunk_posting {
            return Err(ErrorCode::Undefined);
        }
        self.core.check_posting_limit(value.len())?;
        let prefixed = self.core.make_posting_key(key);
        self.block_on(self.core.raw_cas_prefixed(
            &prefixed,
            value,
            previous_not_exist,
            previous_value,
            timeout,
        ))
    }

    fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
        TikvIo::multi_delete_str(self, keys, timeout)
    }

    fn scan_prefix(
        &self,
        prefix: &str,
        limit: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<(String, Vec<u8>)>> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let mut end = prefix.as_bytes().to_vec();
        let mut incremented = false;
        for b in end.iter_mut().rev() {
            if *b < 0xFF {
                *b += 1;
                incremented = true;
                break;
            }
            *b = 0;
        }
        let end_slice: &[u8] = if incremented { &end } else { &[] };
        let kvs = self.raw_scan(prefix.as_bytes(), end_slice, limit, timeout)?;
        let mut out = Vec::with_capacity(kvs.len());
        for (k, v) in kvs {
            if let Ok(s) = String::from_utf8(k) {
                if s.starts_with(prefix) {
                    out.push((s, v));
                }
            }
        }
        Ok(out)
    }

    fn delete_range(&self, start: SizeType, end: SizeType) -> SptagResult<()> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let p_start = self.core.make_posting_key(start);
        let p_end = self.core.make_posting_key(end);
        self.block_on(
            self.core
                .raw_delete_range_prefixed(&p_start, &p_end, Duration::from_secs(10)),
        )
    }

    fn start_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        if !self.available() {
            return Err(ErrorCode::Fail);
        }
        let mut p_start = Vec::with_capacity(self.core.config.key_prefix.len() + 1);
        p_start.extend_from_slice(self.core.config.key_prefix.as_bytes());
        p_start.push(b'_');
        let mut p_end = Vec::with_capacity(self.core.config.key_prefix.len() + 2);
        p_end.extend_from_slice(self.core.config.key_prefix.as_bytes());
        p_end.push(b'_');
        p_end.push(0xFF);

        let raw_kvs = self.block_on(self.core.raw_scan_prefixed(
            &p_start,
            &p_end,
            4096,
            Duration::from_secs(30),
        ))?;

        let key_len = std::mem::size_of::<SizeType>();
        let mut parsed = Vec::with_capacity(raw_kvs.len());
        for (k, v) in raw_kvs {
            let raw = self.core.strip_prefix(&k);
            if raw.len() == key_len {
                let mut buf = [0u8; std::mem::size_of::<SizeType>()];
                buf.copy_from_slice(raw);
                let id = SizeType::from_le_bytes(buf);
                parsed.push((id, v));
            }
        }

        let mut guard = self.scan_cursor_state.lock();
        if parsed.is_empty() {
            *guard = (Vec::new(), 0);
            return Ok(None);
        }
        let first = parsed[0].clone();
        *guard = (parsed, 1);
        Ok(Some(first))
    }

    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        let mut guard = self.scan_cursor_state.lock();
        let idx = guard.1;
        if idx >= guard.0.len() {
            return Ok(None);
        }
        let item = guard.0[idx].clone();
        guard.1 = idx + 1;
        Ok(Some(item))
    }
}

impl Drop for TikvIo {
    fn drop(&mut self) {
        self.shut_down();
    }
}
