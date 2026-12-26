//! Node-to-node RPC mechanics (`RemotePostingOps`) for distributed SPFresh:
//! - Single-item & fenced `RemoteAppend` (including structural `ReplacePosting`/`DeletePosting`)
//! - Chunked `BatchRemoteAppend` with receiver-side `BatchAppendWAL` and apply-complete ACK
//! - `HeadSync` broadcast / owner delegation with retry backlog
//! - `RemoteLock` lease acquisition / release
//! - Cross-node `BatchRemoteMerge` hints

use crate::Core::SPANN::Distributed::batch_append_wal::BatchAppendWAL;
use crate::Core::SPANN::Distributed::dispatch_coordinator::PeerNetwork;
use crate::Core::SPANN::Distributed::distributed_protocol::{
    BatchRemoteAppendRequest, BatchRemoteAppendResponse, BatchRemoteMergeRequest, HeadSyncEntry,
    RemoteAppendRequest, RemoteAppendResponse, RemoteAppendStatus, RemoteLockOp, RemoteLockRequest,
    RemoteLockResponse, RemoteLockStatus, RemoteMergeRequest,
};
use crate::Core::{ErrorCode, JobThreadPool, SizeType, SptagResult};
use crate::Socket::{
    ConnectionID, Packet, PacketHeader, PacketProcessStatus, PacketType, ResourceID,
    INVALID_CONNECTION_ID,
};
use parking_lot::{Mutex, RwLock};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub type AppendCallback =
    Arc<dyn Fn(SizeType, Option<Vec<u8>>, i32, &[u8], u64) -> SptagResult<()> + Send + Sync>;
pub type BatchAppendCallback =
    Arc<dyn Fn(&[RemoteAppendRequest]) -> (u32, u32) + Send + Sync>;
pub type HeadSyncCallback = Arc<dyn Fn(&HeadSyncEntry) + Send + Sync>;
pub type RemoteLockCallback = Arc<dyn Fn(SizeType, bool, u64) -> u64 + Send + Sync>;
pub type FenceValidator = Arc<dyn Fn(SizeType, u64) -> bool + Send + Sync>;
pub type MergeCallback = Arc<dyn Fn(SizeType) + Send + Sync>;

#[derive(Default, Clone)]
struct LayerCallbacks {
    owner_tag: usize,
    append: Option<AppendCallback>,
    batch_append: Option<BatchAppendCallback>,
    head_sync: Option<HeadSyncCallback>,
    remote_lock: Option<RemoteLockCallback>,
    fence_validator: Option<FenceValidator>,
    merge: Option<MergeCallback>,
}

struct PendingPromise {
    notify: Box<dyn FnOnce(SptagResult<()>) + Send + 'static>,
    expected_batch_count: Option<u32>,
}

struct PendingLockPromise {
    tx: mpsc::Sender<u64>,
}

pub struct RemotePostingOps {
    net: RwLock<Option<Weak<dyn PeerNetwork>>>,
    layers: RwLock<Vec<LayerCallbacks>>,
    batch_wal: RwLock<Option<Arc<BatchAppendWAL>>>,
    wal_admission: RwLock<()>,
    grant_epoch: AtomicU32,

    rpc_chunk_size: AtomicI32,
    rpc_retry: AtomicI32,
    rpc_timeout_sec: AtomicI32,

    next_resource_id: AtomicU32,
    next_wal_batch_id: AtomicU64,
    wal_pending_items: AtomicUsize,
    wal_pending_cap: AtomicUsize,
    has_pending_local_wal: AtomicBool,
    recv_pool: JobThreadPool,

    pending_responses: Mutex<HashMap<ResourceID, PendingPromise>>,
    pending_locks: Mutex<HashMap<ResourceID, PendingLockPromise>>,

    headsync_backlog: Arc<Mutex<VecDeque<(i32, Vec<HeadSyncEntry>)>>>,
    retry_stop: Arc<AtomicBool>,
    retry_thread: Mutex<Option<JoinHandle<()>>>,

    pub headsync_sent_entries: AtomicU64,
    pub headsync_recv_entries: AtomicU64,
    pub merge_sent_hints: AtomicU64,
    pub merge_recv_hints: AtomicU64,
}

impl RemotePostingOps {
    pub fn new() -> Arc<Self> {
        let pool_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(4, 16))
            .unwrap_or(8);
        let ops = Arc::new(Self {
            net: RwLock::new(None),
            layers: RwLock::new(Vec::new()),
            batch_wal: RwLock::new(None),
            wal_admission: RwLock::new(()),
            grant_epoch: AtomicU32::new(0),
            rpc_chunk_size: AtomicI32::new(4096),
            rpc_retry: AtomicI32::new(3),
            rpc_timeout_sec: AtomicI32::new(30),
            next_resource_id: AtomicU32::new(1),
            next_wal_batch_id: AtomicU64::new(rand::random::<u64>().max(1)),
            wal_pending_items: AtomicUsize::new(0),
            wal_pending_cap: AtomicUsize::new(262_144),
            has_pending_local_wal: AtomicBool::new(false),
            recv_pool: JobThreadPool::new(pool_threads),
            pending_responses: Mutex::new(HashMap::new()),
            pending_locks: Mutex::new(HashMap::new()),
            headsync_backlog: Arc::new(Mutex::new(VecDeque::new())),
            retry_stop: Arc::new(AtomicBool::new(false)),
            retry_thread: Mutex::new(None),
            headsync_sent_entries: AtomicU64::new(0),
            headsync_recv_entries: AtomicU64::new(0),
            merge_sent_hints: AtomicU64::new(0),
            merge_recv_hints: AtomicU64::new(0),
        });
        ops.start_headsync_retry_thread();
        ops
    }

    fn start_headsync_retry_thread(self: &Arc<Self>) {
        let weak_ops = Arc::downgrade(self);
        let stop = Arc::clone(&self.retry_stop);
        let handle = thread::Builder::new()
            .name("sptag-hs-retry".to_string())
            .spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(200));
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    if let Some(ops) = weak_ops.upgrade() {
                        ops.drain_headsync_backlog(64);
                    } else {
                        break;
                    }
                }
            })
            .ok();
        *self.retry_thread.lock() = handle;
    }

    pub fn shutdown(&self) {
        self.retry_stop.store(true, Ordering::Release);
        if let Some(h) = self.retry_thread.lock().take() {
            let _ = h.join();
        }
        self.recv_pool.shutdown();
    }

    pub fn set_network(&self, net: Weak<dyn PeerNetwork>) {
        *self.net.write() = Some(net);
    }

    #[inline]
    fn net(&self) -> Option<Arc<dyn PeerNetwork>> {
        self.net.read().as_ref().and_then(|w| w.upgrade())
    }

    pub fn set_grant_epoch(&self, epoch: u32) {
        self.grant_epoch.store(epoch, Ordering::Release);
    }

    pub fn grant_epoch(&self) -> u32 {
        self.grant_epoch.load(Ordering::Acquire)
    }

    fn at_grant(&self, batch: &BatchRemoteAppendRequest) -> bool {
        let epoch = self.grant_epoch();
        batch.items.iter().all(|r| r.grant_epoch == epoch)
    }

    pub fn set_rpc_chunk_size(&self, v: i32) {
        if v > 0 {
            self.rpc_chunk_size.store(v, Ordering::Relaxed);
        }
    }

    pub fn set_rpc_retry(&self, v: i32) {
        if v > 0 {
            self.rpc_retry.store(v, Ordering::Relaxed);
        }
    }

    pub fn set_rpc_timeout_sec(&self, v: i32) {
        if v > 0 {
            self.rpc_timeout_sec.store(v, Ordering::Relaxed);
        }
    }

    pub fn rpc_chunk_size(&self) -> usize {
        self.rpc_chunk_size.load(Ordering::Relaxed).max(1) as usize
    }

    pub fn rpc_retry(&self) -> usize {
        self.rpc_retry.load(Ordering::Relaxed).max(1) as usize
    }

    pub fn rpc_timeout(&self) -> Duration {
        Duration::from_secs(self.rpc_timeout_sec.load(Ordering::Relaxed).max(1) as u64)
    }

    pub fn set_batch_append_wal(&self, wal: Option<Arc<BatchAppendWAL>>) {
        let has_wal = wal.is_some();
        *self.batch_wal.write() = wal;
        self.has_pending_local_wal.store(has_wal, Ordering::Release);
    }

    pub fn has_pending_local_wal(&self) -> bool {
        self.has_pending_local_wal.load(Ordering::Acquire)
    }

    pub fn batch_append_wal(&self) -> Option<Arc<BatchAppendWAL>> {
        self.batch_wal.read().clone()
    }

    pub fn set_wal_pending_items_cap(&self, cap: usize) {
        self.wal_pending_cap.store(cap.max(1), Ordering::Relaxed);
    }

    pub fn wal_pending_items(&self) -> usize {
        self.wal_pending_items.load(Ordering::Acquire)
    }

    fn ensure_layer<'a>(layers: &'a mut Vec<LayerCallbacks>, layer: usize) -> &'a mut LayerCallbacks {
        if layers.len() <= layer {
            layers.resize_with(layer + 1, LayerCallbacks::default);
        }
        &mut layers[layer]
    }

    pub fn claim_callback_ownership(&self, layer: usize, owner_tag: usize) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).owner_tag = owner_tag;
    }

    pub fn clear_callbacks_if_owner(&self, layer: usize, owner_tag: usize) -> bool {
        let mut g = self.layers.write();
        if let Some(slot) = g.get_mut(layer) {
            if slot.owner_tag == owner_tag {
                *slot = LayerCallbacks::default();
                return true;
            }
        }
        false
    }

    pub fn clear_all_callbacks(&self) {
        self.layers.write().clear();
    }

    pub fn set_append_callback(&self, layer: usize, cb: AppendCallback) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).append = Some(cb);
    }

    pub fn set_batch_append_callback(&self, layer: usize, cb: BatchAppendCallback) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).batch_append = Some(cb);
    }

    pub fn set_head_sync_callback(&self, layer: usize, cb: HeadSyncCallback) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).head_sync = Some(cb);
    }

    pub fn set_remote_lock_callback(&self, layer: usize, cb: RemoteLockCallback) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).remote_lock = Some(cb);
    }

    pub fn set_fence_validator(&self, layer: usize, cb: FenceValidator) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).fence_validator = Some(cb);
    }

    pub fn set_merge_callback(&self, layer: usize, cb: MergeCallback) {
        let mut g = self.layers.write();
        Self::ensure_layer(&mut g, layer).merge = Some(cb);
    }

    fn alloc_res_id(&self) -> ResourceID {
        loop {
            let id = self.next_resource_id.fetch_add(1, Ordering::Relaxed);
            if id != 0 {
                return id;
            }
        }
    }

    // ---- Outbound RPCs ----

    pub fn send_remote_append(
        &self,
        target_node: i32,
        layer: i32,
        head_id: SizeType,
        head_vec: Option<&[u8]>,
        append_num: i32,
        append_posting: &[u8],
        fencing_token: u64,
    ) -> SptagResult<()> {
        let Some(net) = self.net() else {
            return Err(ErrorCode::Fail);
        };
        let req = RemoteAppendRequest {
            head_id,
            head_vec: head_vec.unwrap_or(&[]).to_vec(),
            append_num,
            append_posting: append_posting.to_vec(),
            layer,
            fencing_token,
            grant_epoch: self.grant_epoch(),
        };
        let body = req.encode();
        let retries = self.rpc_retry();
        let timeout = self.rpc_timeout();

        for attempt in 0..retries {
            let conn_id = net.get_peer_connection(target_node);
            if conn_id == INVALID_CONNECTION_ID {
                if attempt + 1 < retries {
                    thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                }
                continue;
            }
            let res_id = self.alloc_res_id();
            let (tx, rx) = mpsc::channel();
            self.pending_responses.lock().insert(
                res_id,
                PendingPromise {
                    notify: Box::new(move |r| {
                        let _ = tx.send(r);
                    }),
                    expected_batch_count: None,
                },
            );

            let pkt = Packet {
                header: PacketHeader::new(
                    PacketType::AppendRequest,
                    PacketProcessStatus::Ok,
                    body.len() as u32,
                    INVALID_CONNECTION_ID,
                    res_id,
                ),
                body: body.clone(),
            };
            net.send_packet(conn_id, pkt, None);

            match rx.recv_timeout(timeout) {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(e)) => {
                    // Explicit application rejection (e.g. expired fencing token) must not blindly retry.
                    if fencing_token != 0 || append_num < 0 {
                        return Err(e);
                    }
                }
                Err(_) => {
                    self.pending_responses.lock().remove(&res_id);
                    net.invalidate_peer_connection(target_node);
                }
            }
        }
        Err(ErrorCode::Fail)
    }

    /// Sends `items` in chunks, removing confirmed chunks from `items` so retries
    /// preserve only unconfirmed items.
    pub fn send_batch_remote_append(
        &self,
        target_node: i32,
        items: &mut Vec<RemoteAppendRequest>,
    ) -> SptagResult<()> {
        if items.is_empty() {
            return Ok(());
        }
        let Some(net) = self.net() else {
            return Err(ErrorCode::Fail);
        };
        let cur_epoch = self.grant_epoch();
        for item in items.iter_mut() {
            if item.grant_epoch == 0 {
                item.grant_epoch = cur_epoch;
            }
            if item.grant_epoch != cur_epoch {
                return Err(ErrorCode::KeyConflict);
            }
        }

        let chunk_sz = self.rpc_chunk_size();
        let retries = self.rpc_retry();
        let timeout = self.rpc_timeout();

        while !items.is_empty() {
            let take_n = chunk_sz.min(items.len());
            let batch_req = BatchRemoteAppendRequest {
                items: items[..take_n].to_vec(),
            };
            let expected = batch_req.items.len() as u32;
            let body = batch_req.encode();

            let mut chunk_ok = false;
            for attempt in 0..retries {
                let conn_id = net.get_peer_connection(target_node);
                if conn_id == INVALID_CONNECTION_ID {
                    if attempt + 1 < retries {
                        thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                    }
                    continue;
                }
                let res_id = self.alloc_res_id();
                let (tx, rx) = mpsc::channel();
                self.pending_responses.lock().insert(
                    res_id,
                    PendingPromise {
                        notify: Box::new(move |r| {
                            let _ = tx.send(r);
                        }),
                        expected_batch_count: Some(expected),
                    },
                );

                let pkt = Packet {
                    header: PacketHeader::new(
                        PacketType::BatchAppendRequest,
                        PacketProcessStatus::Ok,
                        body.len() as u32,
                        INVALID_CONNECTION_ID,
                        res_id,
                    ),
                    body: body.clone(),
                };
                net.send_packet(conn_id, pkt, None);

                match rx.recv_timeout(timeout) {
                    Ok(Ok(())) => {
                        chunk_ok = true;
                        break;
                    }
                    Ok(Err(_)) => {
                        if attempt + 1 < retries {
                            thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                        }
                    }
                    Err(_) => {
                        self.pending_responses.lock().remove(&res_id);
                        net.invalidate_peer_connection(target_node);
                        if attempt + 1 < retries {
                            thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                        }
                    }
                }
            }

            if !chunk_ok {
                return Err(ErrorCode::Fail);
            }
            items.drain(..take_n);
        }

        Ok(())
    }

    /// Pipelines chunked `BatchRemoteAppendRequest` across up to 1,000+ target peers concurrently
    /// on a single completion channel without spawning per-peer OS threads; confirmed chunks are
    /// drained from `targets` in place while unconfirmed chunks remain for retry.
    pub fn send_multi_batch_remote_append(
        &self,
        targets: &mut BTreeMap<i32, Vec<RemoteAppendRequest>>,
    ) -> SptagResult<()> {
        let mut active_nodes: Vec<i32> = targets
            .iter()
            .filter_map(|(&node, v)| (!v.is_empty()).then_some(node))
            .collect();
        if active_nodes.is_empty() {
            return Ok(());
        }
        if active_nodes.len() == 1 {
            let n = active_nodes[0];
            return self.send_batch_remote_append(n, targets.get_mut(&n).unwrap());
        }
        let Some(net) = self.net() else {
            return Err(ErrorCode::Fail);
        };
        let cur_epoch = self.grant_epoch();
        for node in &active_nodes {
            for item in targets.get_mut(node).unwrap().iter_mut() {
                if item.grant_epoch == 0 {
                    item.grant_epoch = cur_epoch;
                }
                if item.grant_epoch != cur_epoch {
                    return Err(ErrorCode::KeyConflict);
                }
            }
        }

        let chunk_sz = self.rpc_chunk_size();
        let retries = self.rpc_retry();
        let timeout = self.rpc_timeout();

        while !active_nodes.is_empty() {
            let mut failed_nodes: Vec<i32> = Vec::new();
            let mut remaining_for_attempt = active_nodes.clone();

            for attempt in 0..retries {
                if remaining_for_attempt.is_empty() {
                    break;
                }
                // Dial any disconnected peers in parallel using at most 16 helper threads.
                let mut need_dial = Vec::new();
                let mut conn_map: HashMap<i32, ConnectionID> =
                    HashMap::with_capacity(remaining_for_attempt.len());
                for &node in &remaining_for_attempt {
                    let cid = net.existing_peer_connection(node);
                    if cid != INVALID_CONNECTION_ID {
                        conn_map.insert(node, cid);
                    } else {
                        need_dial.push(node);
                    }
                }
                if !need_dial.is_empty() {
                    let dial_workers = need_dial.len().min(16);
                    if dial_workers <= 1 {
                        for node in need_dial {
                            let cid = net.get_peer_connection(node);
                            if cid != INVALID_CONNECTION_ID {
                                conn_map.insert(node, cid);
                            }
                        }
                    } else {
                        let q = Mutex::new(need_dial.into_iter().collect::<VecDeque<_>>());
                        let out = Mutex::new(Vec::new());
                        let net_ref = &net;
                        thread::scope(|s| {
                            for _ in 0..dial_workers {
                                s.spawn(|| loop {
                                    let Some(node) = q.lock().pop_front() else {
                                        break;
                                    };
                                    let cid = net_ref.get_peer_connection(node);
                                    if cid != INVALID_CONNECTION_ID {
                                        out.lock().push((node, cid));
                                    }
                                });
                            }
                        });
                        for (node, cid) in out.into_inner() {
                            conn_map.insert(node, cid);
                        }
                    }
                }

                let (tx, rx) = mpsc::channel::<(i32, SptagResult<()>)>();
                let mut sent_meta: HashMap<i32, (ResourceID, usize)> = HashMap::new();
                let mut next_attempt_nodes: Vec<i32> = Vec::new();

                for &node in &remaining_for_attempt {
                    let Some(&cid) = conn_map.get(&node) else {
                        next_attempt_nodes.push(node);
                        continue;
                    };
                    let items = targets.get(&node).unwrap();
                    let take_n = chunk_sz.min(items.len());
                    let batch_req = BatchRemoteAppendRequest {
                        items: items[..take_n].to_vec(),
                    };
                    let expected = batch_req.items.len() as u32;
                    let body = batch_req.encode();
                    let res_id = self.alloc_res_id();
                    let tx_c = tx.clone();
                    self.pending_responses.lock().insert(
                        res_id,
                        PendingPromise {
                            notify: Box::new(move |r| {
                                let _ = tx_c.send((node, r));
                            }),
                            expected_batch_count: Some(expected),
                        },
                    );
                    let pkt = Packet {
                        header: PacketHeader::new(
                            PacketType::BatchAppendRequest,
                            PacketProcessStatus::Ok,
                            body.len() as u32,
                            INVALID_CONNECTION_ID,
                            res_id,
                        ),
                        body,
                    };
                    net.send_packet(cid, pkt, None);
                    sent_meta.insert(node, (res_id, take_n));
                }
                drop(tx);

                let deadline = Instant::now() + timeout;
                let mut pending_replies = sent_meta.len();
                while pending_replies > 0 {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    match rx.recv_timeout(deadline - now) {
                        Ok((node, Ok(()))) => {
                            if let Some((_, take_n)) = sent_meta.remove(&node) {
                                targets.get_mut(&node).unwrap().drain(..take_n);
                            }
                            pending_replies -= 1;
                        }
                        Ok((node, Err(_))) => {
                            sent_meta.remove(&node);
                            next_attempt_nodes.push(node);
                            pending_replies -= 1;
                        }
                        Err(_) => break,
                    }
                }

                // Clean up any timed-out promises in `sent_meta`
                if !sent_meta.is_empty() {
                    let mut pg = self.pending_responses.lock();
                    for (node, (res_id, _)) in sent_meta {
                        pg.remove(&res_id);
                        net.invalidate_peer_connection(node);
                        next_attempt_nodes.push(node);
                    }
                }

                remaining_for_attempt = next_attempt_nodes;
                if !remaining_for_attempt.is_empty() && attempt + 1 < retries {
                    thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                }
            }

            if !remaining_for_attempt.is_empty() {
                failed_nodes.extend(remaining_for_attempt);
                return Err(ErrorCode::Fail);
            }
            let _ = failed_nodes;
            active_nodes.retain(|&node| !targets.get(&node).unwrap().is_empty());
        }

        Ok(())
    }

    pub fn send_remote_lock(
        &self,
        target_node: i32,
        layer: i32,
        head_id: SizeType,
        lock: bool,
        token: u64,
    ) -> u64 {
        let Some(net) = self.net() else {
            return 0;
        };
        let req = RemoteLockRequest {
            op: if lock {
                RemoteLockOp::Lock
            } else {
                RemoteLockOp::Unlock
            },
            head_id,
            layer,
            token,
            grant_epoch: self.grant_epoch(),
        };
        let body = req.encode();
        let conn_id = net.get_peer_connection(target_node);
        if conn_id == INVALID_CONNECTION_ID {
            return 0;
        }
        let res_id = self.alloc_res_id();
        let (tx, rx) = mpsc::channel();
        self.pending_locks
            .lock()
            .insert(res_id, PendingLockPromise { tx });

        let pkt = Packet {
            header: PacketHeader::new(
                PacketType::RemoteLockRequest,
                PacketProcessStatus::Ok,
                body.len() as u32,
                INVALID_CONNECTION_ID,
                res_id,
            ),
            body,
        };
        net.send_packet(conn_id, pkt, None);

        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(val) => val,
            Err(_) => {
                self.pending_locks.lock().remove(&res_id);
                net.invalidate_peer_connection(target_node);
                0
            }
        }
    }

    pub fn broadcast_head_sync(&self, entries: &[HeadSyncEntry]) {
        if entries.is_empty() {
            return;
        }
        let Some(net) = self.net() else {
            return;
        };
        let local = net.local_node_index();
        let num_nodes = net.num_nodes();
        let large_cluster = num_nodes > 64;
        for node_idx in 1..num_nodes {
            if node_idx == local {
                continue;
            }
            if large_cluster && net.existing_peer_connection(node_idx) == INVALID_CONNECTION_ID {
                // At 100..1000+ node scale, peers without an active data connection reconcile
                // durable `HeadSyncLog` shards directly from TiKV without full-mesh socket fanout.
                continue;
            }
            self.send_one_head_sync(node_idx, entries.to_vec(), false);
        }
    }

    pub fn send_one_head_sync(
        &self,
        node_index: i32,
        entries: Vec<HeadSyncEntry>,
        is_retry: bool,
    ) {
        if entries.is_empty() {
            return;
        }
        let Some(net) = self.net() else {
            return;
        };
        let Some(body) = HeadSyncEntry::encode_batch(&entries) else {
            return;
        };
        let conn_id = net.try_get_peer_connection(node_index);
        if conn_id == INVALID_CONNECTION_ID {
            if !is_retry {
                let mut q = self.headsync_backlog.lock();
                if q.len() < 4096 {
                    q.push_back((node_index, entries));
                }
            }
            return;
        }
        let count = entries.len() as u64;
        let backlog = Arc::clone(&self.headsync_backlog);
        let pkt = Packet {
            header: PacketHeader::new(
                PacketType::HeadSyncRequest,
                PacketProcessStatus::Ok,
                body.len() as u32,
                INVALID_CONNECTION_ID,
                0,
            ),
            body,
        };
        net.send_packet(
            conn_id,
            pkt,
            Some(Box::new(move |ok| {
                if !ok && !is_retry {
                    let mut q = backlog.lock();
                    if q.len() < 4096 {
                        q.push_back((node_index, entries));
                    }
                }
            })),
        );
        self.headsync_sent_entries.fetch_add(count, Ordering::Relaxed);
    }

    pub fn drain_headsync_backlog(&self, max_batch: usize) -> usize {
        let mut drained = 0usize;
        while drained < max_batch {
            let Some((node_idx, entries)) = self.headsync_backlog.lock().pop_front() else {
                break;
            };
            self.send_one_head_sync(node_idx, entries, true);
            drained += 1;
        }
        drained
    }

    pub fn headsync_backlog_len(&self) -> usize {
        self.headsync_backlog.lock().len()
    }

    pub fn send_batch_remote_merge(&self, target_node: i32, items: Vec<RemoteMergeRequest>) {
        if items.is_empty() {
            return;
        }
        let Some(net) = self.net() else {
            return;
        };
        let conn_id = net.get_peer_connection(target_node);
        if conn_id == INVALID_CONNECTION_ID {
            return;
        }
        let count = items.len() as u64;
        let req = BatchRemoteMergeRequest { items };
        let body = req.encode();
        let pkt = Packet {
            header: PacketHeader::new(
                PacketType::MergeRequest,
                PacketProcessStatus::Ok,
                body.len() as u32,
                INVALID_CONNECTION_ID,
                0,
            ),
            body,
        };
        net.send_packet(conn_id, pkt, None);
        self.merge_sent_hints.fetch_add(count, Ordering::Relaxed);
    }

    // ---- Crash Recovery ----

    pub fn recover_pending_batches(self: &Arc<Self>) -> SptagResult<()> {
        let Some(wal) = self.batch_append_wal() else {
            return Ok(());
        };
        // Do not replay a live receiver between its WAL put and ACK. Release
        // before callbacks, which may route to other receivers synchronously.
        let entries = {
            let Some(_idle) = self.wal_admission.try_write() else {
                return Err(ErrorCode::KeyConflict);
            };
            wal.scan()?
        };
        let mut pending = false;
        for (batch_id, blob) in entries {
            let batch_req = BatchRemoteAppendRequest::decode(&blob).ok_or(ErrorCode::DiskIOFail)?;
            if wal.epoch() != self.grant_epoch() || !self.at_grant(&batch_req) {
                return Err(ErrorCode::KeyConflict);
            }
            let total = batch_req.items.len();
            if total == 0 {
                return Err(ErrorCode::DiskIOFail);
            }
            self.wal_pending_items.fetch_add(total, Ordering::Relaxed);
            let (succ, fail) = self.apply_batch_items(&batch_req);
            self.wal_pending_items.fetch_sub(total, Ordering::Relaxed);
            if fail != 0 || succ as usize != total || !wal.delete(batch_id) {
                pending = true;
            }
        }
        if pending {
            self.has_pending_local_wal.store(true, Ordering::Release);
            Err(ErrorCode::DiskIOFail)
        } else {
            self.has_pending_local_wal.store(false, Ordering::Release);
            Ok(())
        }
    }

    // ---- Inbound Packet Handlers ----

    pub fn handle_append_request(self: &Arc<Self>, conn_id: ConnectionID, packet: Packet) {
        let res_id = packet.header.resource_id;
        let send_reply = |status: RemoteAppendStatus| {
            if let Some(net) = self.net() {
                let resp = RemoteAppendResponse { status };
                let body = resp.encode();
                let pkt = Packet {
                    header: PacketHeader::new(
                        PacketType::AppendResponse,
                        PacketProcessStatus::Ok,
                        body.len() as u32,
                        packet.header.connection_id,
                        res_id,
                    ),
                    body,
                };
                net.send_server_packet(conn_id, pkt, None);
            }
        };

        let Some(req) = RemoteAppendRequest::decode_exact(&packet.body) else {
            send_reply(RemoteAppendStatus::Failed);
            return;
        };
        if req.grant_epoch != self.grant_epoch() || req.layer < 0 {
            send_reply(RemoteAppendStatus::Failed);
            return;
        }
        let layer = req.layer as usize;
        let (append_cb, fence_cb) = {
            let g = self.layers.read();
            if req.grant_epoch != self.grant_epoch() {
                drop(g);
                send_reply(RemoteAppendStatus::Failed);
                return;
            }
            match g.get(layer) {
                Some(slot) => (slot.append.clone(), slot.fence_validator.clone()),
                None => (None, None),
            }
        };
        if req.fencing_token != 0 {
            if let Some(fv) = fence_cb {
                if !fv(req.head_id, req.fencing_token) {
                    send_reply(RemoteAppendStatus::Failed);
                    return;
                }
            }
        }
        let Some(cb) = append_cb else {
            send_reply(RemoteAppendStatus::Failed);
            return;
        };
        let hvec = if req.head_vec.is_empty() {
            None
        } else {
            Some(req.head_vec)
        };
        let status = match cb(
            req.head_id,
            hvec,
            req.append_num,
            &req.append_posting,
            req.fencing_token,
        ) {
            Ok(()) => RemoteAppendStatus::Success,
            Err(_) => RemoteAppendStatus::Failed,
        };
        send_reply(status);
    }

    pub fn handle_batch_append_request(self: &Arc<Self>, conn_id: ConnectionID, packet: Packet) {
        let res_id = packet.header.resource_id;
        let req_conn_hdr = packet.header.connection_id;
        let Some(batch_req) = BatchRemoteAppendRequest::decode(&packet.body) else {
            self.send_batch_append_response(conn_id, req_conn_hdr, res_id, 0, 1);
            return;
        };
        if !self.at_grant(&batch_req) {
            let n = batch_req.items.len().max(1) as u32;
            self.send_batch_append_response(conn_id, req_conn_hdr, res_id, 0, n);
            return;
        }

        let ops = Arc::clone(self);
        let total = batch_req.items.len();
        let cap = self.wal_pending_cap.load(Ordering::Relaxed);
        if total == 0 || self.wal_pending_items.try_update(
            Ordering::AcqRel, Ordering::Acquire,
            |n| n.checked_add(total).filter(|&next| next <= cap),
        ).is_err() {
            self.send_batch_append_response(conn_id, req_conn_hdr, res_id, 0, total.max(1) as u32);
            return;
        }
        self.recv_pool.spawn(move || {
            let (succ, fail) = ops.apply_logged_batch(&batch_req, &packet.body);
            ops.wal_pending_items.fetch_sub(total, Ordering::AcqRel);
            ops.send_batch_append_response(conn_id, req_conn_hdr, res_id, succ, fail);
        });
    }

    fn apply_logged_batch(&self, batch: &BatchRemoteAppendRequest, raw: &[u8]) -> (u32, u32) {
        let _active = self.wal_admission.read();
        let rejected = (0, batch.items.len().max(1) as u32);
        let Some(wal) = self.batch_append_wal() else {
            return if self.grant_epoch() == 0 && self.at_grant(batch) {
                self.apply_batch_items(batch)
            } else {
                rejected
            };
        };
        let bid = self.next_wal_batch_id.fetch_add(1, Ordering::Relaxed);
        if wal.epoch() != self.grant_epoch() || !self.at_grant(batch)
            || !wal.put(bid, raw) || !self.at_grant(batch)
        {
            return rejected;
        }
        let (succ, fail) = self.apply_batch_items(batch);
        if fail != 0 || succ as usize != batch.items.len() {
            self.has_pending_local_wal.store(true, Ordering::Release);
        } else if !wal.delete(bid) {
            self.has_pending_local_wal.store(true, Ordering::Release);
            tracing::warn!(bid, "receiver WAL cleanup unconfirmed");
            return rejected;
        }
        (succ, fail)
    }

    fn apply_batch_items(&self, batch_req: &BatchRemoteAppendRequest) -> (u32, u32) {
        if batch_req.items.is_empty() {
            return (0, 0);
        }
        let mut by_layer: HashMap<usize, Vec<RemoteAppendRequest>> = HashMap::new();
        let mut total_succ = 0u32;
        let mut total_fail = 0u32;

        for item in &batch_req.items {
            if item.layer < 0 {
                total_fail += 1;
                continue;
            }
            by_layer
                .entry(item.layer as usize)
                .or_default()
                .push(item.clone());
        }

        for (layer, group) in by_layer {
            let (batch_cb, single_cb) = {
                let g = self.layers.read();
                match g.get(layer) {
                    Some(slot) => (slot.batch_append.clone(), slot.append.clone()),
                    None => (None, None),
                }
            };
            if let Some(bcb) = batch_cb {
                let (s, f) = bcb(&group);
                total_succ += s;
                total_fail += f;
            } else if let Some(scb) = single_cb {
                for req in group {
                    if req.fencing_token != 0 || req.append_num <= 0 {
                        total_fail += 1;
                        continue;
                    }
                    let hvec = if req.head_vec.is_empty() {
                        None
                    } else {
                        Some(req.head_vec)
                    };
                    if scb(req.head_id, hvec, req.append_num, &req.append_posting, 0).is_ok() {
                        total_succ += 1;
                    } else {
                        total_fail += 1;
                    }
                }
            } else {
                total_fail += group.len() as u32;
            }
        }

        (total_succ, total_fail)
    }

    fn send_batch_append_response(
        &self,
        conn_id: ConnectionID,
        req_conn_hdr: ConnectionID,
        res_id: ResourceID,
        success_count: u32,
        fail_count: u32,
    ) {
        let Some(net) = self.net() else {
            return;
        };
        let resp = BatchRemoteAppendResponse {
            success_count,
            fail_count,
        };
        let body = resp.encode();
        let pkt = Packet {
            header: PacketHeader::new(
                PacketType::BatchAppendResponse,
                PacketProcessStatus::Ok,
                body.len() as u32,
                req_conn_hdr,
                res_id,
            ),
            body,
        };
        net.send_server_packet(conn_id, pkt, None);
    }

    pub fn handle_append_response(&self, _conn_id: ConnectionID, packet: Packet) {
        let res_id = packet.header.resource_id;
        let Some(p) = self.pending_responses.lock().remove(&res_id) else {
            return;
        };
        if p.expected_batch_count.is_some()
            || packet.header.process_status != PacketProcessStatus::Ok
        {
            (p.notify)(Err(ErrorCode::Fail));
            return;
        }
        match RemoteAppendResponse::decode(&packet.body) {
            Some(resp) if resp.status == RemoteAppendStatus::Success => {
                (p.notify)(Ok(()));
            }
            _ => {
                (p.notify)(Err(ErrorCode::Fail));
            }
        }
    }

    pub fn handle_batch_append_response(&self, _conn_id: ConnectionID, packet: Packet) {
        let res_id = packet.header.resource_id;
        let Some(p) = self.pending_responses.lock().remove(&res_id) else {
            return;
        };
        let Some(expected) = p.expected_batch_count else {
            (p.notify)(Err(ErrorCode::Fail));
            return;
        };
        if packet.header.process_status != PacketProcessStatus::Ok {
            (p.notify)(Err(ErrorCode::Fail));
            return;
        }
        match BatchRemoteAppendResponse::decode(&packet.body) {
            Some(resp) if expected > 0 && resp.fail_count == 0 && resp.success_count == expected => {
                (p.notify)(Ok(()));
            }
            _ => {
                (p.notify)(Err(ErrorCode::Fail));
            }
        }
    }

    pub fn handle_head_sync_request(&self, _conn_id: ConnectionID, packet: Packet) {
        let Some(entries) = HeadSyncEntry::decode_batch(&packet.body) else {
            return;
        };
        for entry in entries {
            if entry.layer < 0 {
                continue;
            }
            self.headsync_recv_entries.fetch_add(1, Ordering::Relaxed);
            let cb = self
                .layers
                .read()
                .get(entry.layer as usize)
                .and_then(|s| s.head_sync.clone());
            if let Some(f) = cb {
                f(&entry);
            }
        }
    }

    pub fn handle_remote_lock_request(&self, conn_id: ConnectionID, packet: Packet) {
        let res_id = packet.header.resource_id;
        let send_reply = |status: RemoteLockStatus, token: u64| {
            if let Some(net) = self.net() {
                let resp = RemoteLockResponse { status, token };
                let body = resp.encode();
                let pkt = Packet {
                    header: PacketHeader::new(
                        PacketType::RemoteLockResponse,
                        PacketProcessStatus::Ok,
                        body.len() as u32,
                        packet.header.connection_id,
                        res_id,
                    ),
                    body,
                };
                net.send_server_packet(conn_id, pkt, None);
            }
        };

        let Some(req) = RemoteLockRequest::decode(&packet.body) else {
            send_reply(RemoteLockStatus::Denied, 0);
            return;
        };
        if req.layer < 0 || req.grant_epoch != self.grant_epoch() {
            send_reply(RemoteLockStatus::Denied, 0);
            return;
        }
        let cb = {
            let layers = self.layers.read();
            layers.get(req.layer as usize)
                .filter(|_| req.grant_epoch == self.grant_epoch())
                .and_then(|s| s.remote_lock.clone())
        };
        let Some(f) = cb else {
            send_reply(RemoteLockStatus::Denied, 0);
            return;
        };
        let is_lock = req.op == RemoteLockOp::Lock;
        let out_tok = f(req.head_id, is_lock, req.token);
        if out_tok != 0 {
            send_reply(RemoteLockStatus::Granted, if is_lock { out_tok } else { 1 });
        } else {
            send_reply(RemoteLockStatus::Denied, 0);
        }
    }

    pub fn handle_remote_lock_response(&self, _conn_id: ConnectionID, packet: Packet) {
        let res_id = packet.header.resource_id;
        let Some(p) = self.pending_locks.lock().remove(&res_id) else {
            return;
        };
        if packet.header.process_status != PacketProcessStatus::Ok {
            let _ = p.tx.send(0);
            return;
        }
        match RemoteLockResponse::decode(&packet.body) {
            Some(resp) if resp.status == RemoteLockStatus::Granted => {
                let _ = p.tx.send(resp.token.max(1));
            }
            _ => {
                let _ = p.tx.send(0);
            }
        }
    }

    pub fn handle_merge_request(&self, _conn_id: ConnectionID, packet: Packet) {
        let Some(batch) = BatchRemoteMergeRequest::decode(&packet.body) else {
            return;
        };
        for item in batch.items {
            if item.layer < 0 {
                continue;
            }
            self.merge_recv_hints.fetch_add(1, Ordering::Relaxed);
            let cb = self
                .layers
                .read()
                .get(item.layer as usize)
                .and_then(|s| s.merge.clone());
            if let Some(f) = cb {
                f(item.head_id);
            }
        }
    }
}

impl Drop for RemotePostingOps {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Core::SPANN::Distributed::{FaultAction, FaultController, FaultRule, FaultStorage};
    use crate::Core::SPANN::MemoryKV;

    #[test]
    fn wal_failure_prevents_apply_and_partial_apply_retains_the_batch() {
        let ctrl = FaultController::new();
        let db = FaultStorage::new(Arc::new(MemoryKV::new()), ctrl.clone());
        let wal = Arc::new(BatchAppendWAL::new(db, 0, 1));
        let ops = RemotePostingOps::new();
        ops.set_grant_epoch(1);
        ops.set_batch_append_wal(Some(wal.clone()));
        let applied = Arc::new(AtomicUsize::new(0));
        let counter = applied.clone();
        ops.set_batch_append_callback(
            0,
            Arc::new(move |_| {
                counter.fetch_add(1, Ordering::SeqCst);
                (1, 1)
            }),
        );
        let batch = BatchRemoteAppendRequest {
            items: [7, 8]
                .map(|head_id| RemoteAppendRequest {
                    head_id,
                    head_vec: vec![],
                    append_num: 1,
                    append_posting: vec![4],
                    layer: 0,
                    fencing_token: 0,
                    grant_epoch: 1,
                })
                .to_vec(),
        };
        let raw = batch.encode();
        ctrl.arm(FaultRule::one_shot(
            "storage.cas.before",
            -1,
            1,
            FaultAction::Fail,
        ));
        assert_eq!(ops.apply_logged_batch(&batch, &raw), (0, 2));
        assert_eq!(applied.load(Ordering::SeqCst), 0);
        assert!(ctrl.events().iter().any(|e| e.injected));
        assert_eq!(ops.apply_logged_batch(&batch, &raw), (1, 1));
        assert_eq!(wal.scan().unwrap()[0].1, raw);
        ops.set_batch_append_callback(0, Arc::new(|_| (1, 0)));
        assert!(ops.recover_pending_batches().is_err());
        assert_eq!(wal.scan().unwrap()[0].1, raw);
        ops.set_batch_append_callback(0, Arc::new(|_| (2, 0)));
        ops.recover_pending_batches().unwrap();
        assert!(wal.scan().unwrap().is_empty());
        ops.shutdown();
    }
}
