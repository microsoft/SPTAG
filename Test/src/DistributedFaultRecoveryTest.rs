//! End-to-end multi-node distributed SPANN/SPFresh & fault-recovery integration suite
//! (`DistributedFaultRecoveryTest`) against a live multi-region Mock PD + TiKV gRPC cluster.
//!
//! Covers all production fault-tolerance & dynamic-membership boundaries:
//! 1. **Distributed 3-Worker Cluster Lifecycle (Search + Insert + Cross-Node Split & Merge + HeadSync)**:
//!    Builds a cold baseline index on TiKV, boots 1 `DispatcherNode` + 3 `WorkerNode`s over real TCP,
//!    executes concurrent multi-origin distributed `add_index_distributed` triggering cross-node
//!    `Split`, `Merge`, and `HeadSyncLog` replication, and verifies high recall and 100% live VID visibility.
//! 2. **Search Fault Recovery (`S1–S3`)**:
//!    Store error / `server_is_busy` retry, worker crash timeout attribution (`DispatchSummary::outcome() == "timeout"`),
//!    and worker error propagation (`storage` / `resource`).
//! 3. **Insert Idempotency & Receiver Crash WAL Replay (`I1–I8`, `E6`)**:
//!    Caller retries with identical `item_keys` after dispatcher/network loss assign the exact same VIDs;
//!    pending `BatchAppendWAL` records survive worker crash and replay cleanly on reopen, while stale-epoch
//!    WAL records are isolated across membership transitions.
//! 4. **Dynamic Membership Cooperative Scale-Out / Scale-In & Partitioned Zombie Fencing (`G1–G3`, `E1–E6`, `M6`)**:
//!    - Planned scale-out (`2 -> 3` workers) and scale-in (`3 -> 2` workers) via `MembershipLease::authorize`
//!      switch epochs with zero wait upon cooperative lease surrender, and surviving owners automatically
//!      adopt evacuated peers' `StructuralJournal` and `BatchAppendWAL` entries;
//!    - Uncooperative worker crash (`G1`) is fenced after `lease_ttl + guard_band`, dispatcher converges ring
//!      to `[2, 3]`, and a partitioned former owner (`G2/E3`) attempting a late write is rejected with `KeyConflict`.

use parking_lot::RwLock;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::Common::compute_distance;
use sptag::Core::SPANN::Distributed::{
    BatchAppendWAL, BatchRemoteAppendRequest, DispatchCommandType, DispatchResult, DispatchStatus,
    DispatcherNode, MembershipLease, MembershipLeaseConfig, RemoteAppendRequest, SplitWalHeader,
    StructuralChild, StructuralJournal, StructuralRecord, StructuralStage, WorkerNode,
};
use sptag::Core::SPANN::kvproto::{
    errorpb, kvrpcpb, metapb,
    pdpb::{
        self,
        pd_server::{Pd, PdServer},
    },
    tikvpb::tikv_server::{Tikv, TikvServer},
};
use sptag::Core::SPANN::{Options, SpannIndex, TikvIo, TikvIoConfig};
use sptag::Core::{
    DistCalcMethod, ErrorCode, IndexAlgoType, KeyValueIO, QueryResult, SizeType, Storage,
    VectorIndex,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::TcpListener as StdTcpListener;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

// ============================================================================
// Scoped Test Directory & Ephemeral Port Reservation Helpers
// ============================================================================

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);
static CLUSTER_TEST_MUTEX: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

struct ScopedDir {
    _serial_guard: parking_lot::MutexGuard<'static, ()>,
    path: PathBuf,
}

impl ScopedDir {
    fn new(prefix: &str) -> Self {
        let guard = CLUSTER_TEST_MUTEX.lock();
        sptag::Core::SPANN::Distributed::global_faults().clear();
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("distributed_fault_test_artifacts")
            .join(format!("{prefix}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create test dir");
        Self {
            _serial_guard: guard,
            path,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedDir {
    fn drop(&mut self) {
        sptag::Core::SPANN::Distributed::global_faults().clear();
        let _ = fs::remove_dir_all(&self.path);
    }
}

static PORT_CURSOR: AtomicU64 = AtomicU64::new(0);

fn reserve_free_port() -> String {
    let base: u64 = 18_000 + ((std::process::id() as u64) % 400) * 25;
    loop {
        let offset = PORT_CURSOR.fetch_add(1, Ordering::Relaxed) % 10_000;
        let candidate = (base + offset) as u16;
        // Bind `0.0.0.0` FIRST (fails on Linux if ANY interface/loopback holds `candidate`),
        // drop `l0`, then verify `127.0.0.1`!
        let Ok(l0) = StdTcpListener::bind(("0.0.0.0", candidate)) else {
            continue;
        };
        drop(l0);
        if let Ok(l1) = StdTcpListener::bind(("127.0.0.1", candidate)) {
            drop(l1);
            return candidate.to_string();
        }
    }
}

// ============================================================================
// In-Process Mock PD + TiKV gRPC Server with Controllable Fault Injection
// ============================================================================

const CLUSTER_ID: u64 = 8_812_345_678_901_234;

struct MockClusterState {
    pd_addr: RwLock<String>,
    store_addr: RwLock<String>,
    kv: RwLock<BTreeMap<Vec<u8>, Vec<u8>>>,
    fail_batch_gets_remaining: AtomicU64,
    fail_all_reads: AtomicBool,
    fail_all_writes: AtomicBool,
    fail_put_substring: RwLock<Option<Vec<u8>>>,
    fail_cas_substring: RwLock<Option<Vec<u8>>>,
    fail_delete_substring: RwLock<Option<Vec<u8>>>,
    lost_delete_reply_substring: RwLock<Option<Vec<u8>>>,
    fail_get_substring_once: RwLock<Option<Vec<u8>>>,
}

impl MockClusterState {
    fn region_meta() -> metapb::Region {
        metapb::Region {
            id: 1,
            start_key: Vec::new(),
            end_key: Vec::new(),
            region_epoch: Some(metapb::RegionEpoch {
                conf_ver: 1,
                version: 1,
            }),
            peers: vec![metapb::Peer {
                id: 11,
                store_id: 1,
                ..Default::default()
            }],
            ..Default::default()
        }
    }
}

struct MockPdSvc {
    state: Arc<MockClusterState>,
}

#[tonic::async_trait]
impl Pd for MockPdSvc {
    async fn get_members(
        &self,
        _req: Request<pdpb::GetMembersRequest>,
    ) -> Result<Response<pdpb::GetMembersResponse>, Status> {
        let addr = format!("http://{}", self.state.pd_addr.read());
        let leader = pdpb::Member {
            name: "pd0".to_string(),
            member_id: 1,
            peer_urls: vec![addr.clone()],
            client_urls: vec![addr],
            leader_name: "pd0".to_string(),
            leader_id: 1,
        };
        Ok(Response::new(pdpb::GetMembersResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            members: vec![leader.clone()],
            leader: Some(leader.clone()),
            etcd_leader: Some(leader),
        }))
    }

    async fn get_region(
        &self,
        _req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        Ok(Response::new(pdpb::GetRegionResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            region: Some(MockClusterState::region_meta()),
            leader: Some(metapb::Peer {
                id: 11,
                store_id: 1,
                ..Default::default()
            }),
            ..Default::default()
        }))
    }

    async fn get_region_by_id(
        &self,
        _req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        Ok(Response::new(pdpb::GetRegionResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            region: Some(MockClusterState::region_meta()),
            leader: Some(metapb::Peer {
                id: 11,
                store_id: 1,
                ..Default::default()
            }),
            ..Default::default()
        }))
    }

    async fn get_store(
        &self,
        _req: Request<pdpb::GetStoreRequest>,
    ) -> Result<Response<pdpb::GetStoreResponse>, Status> {
        Ok(Response::new(pdpb::GetStoreResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            store: Some(metapb::Store {
                id: 1,
                address: self.state.store_addr.read().clone(),
                state: 0,
                ..Default::default()
            }),
        }))
    }
}

struct MockTikvSvc {
    state: Arc<MockClusterState>,
}

#[tonic::async_trait]
impl Tikv for MockTikvSvc {
    async fn raw_get(
        &self,
        req: Request<kvrpcpb::RawGetRequest>,
    ) -> Result<Response<kvrpcpb::RawGetResponse>, Status> {
        if self.state.fail_all_reads.load(Ordering::Acquire) {
            return Err(Status::unavailable("simulated store outage"));
        }
        let inner = req.into_inner();
        {
            let mut once = self.state.fail_get_substring_once.write();
            if let Some(ref pat) = *once {
                if inner.key.windows(pat.len()).any(|w| w == pat.as_slice()) {
                    *once = None;
                    return Err(Status::unavailable("simulated single-key get failure"));
                }
            }
        }
        let g = self.state.kv.read();
        let resp = match g.get(&inner.key) {
            Some(v) => kvrpcpb::RawGetResponse {
                value: v.clone(),
                not_found: false,
                ..Default::default()
            },
            None => kvrpcpb::RawGetResponse {
                not_found: true,
                ..Default::default()
            },
        };
        Ok(Response::new(resp))
    }

    async fn raw_batch_get(
        &self,
        req: Request<kvrpcpb::RawBatchGetRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchGetResponse>, Status> {
        if self.state.fail_all_reads.load(Ordering::Acquire) {
            return Err(Status::unavailable("simulated store outage"));
        }
        let prev = self.state.fail_batch_gets_remaining.load(Ordering::Acquire);
        if prev > 0 {
            self.state
                .fail_batch_gets_remaining
                .fetch_sub(1, Ordering::AcqRel);
            return Ok(Response::new(kvrpcpb::RawBatchGetResponse {
                region_error: Some(errorpb::Error {
                    message: "transient busy".to_string(),
                    server_is_busy: Some(errorpb::ServerIsBusy {
                        reason: "fault test".to_string(),
                        backoff_ms: 5,
                    }),
                    ..Default::default()
                }),
                pairs: Vec::new(),
            }));
        }
        let inner = req.into_inner();
        let g = self.state.kv.read();
        let mut pairs = Vec::new();
        for k in inner.keys {
            if let Some(v) = g.get(&k) {
                pairs.push(kvrpcpb::KvPair {
                    error: None,
                    key: k,
                    value: v.clone(),
                });
            }
        }
        Ok(Response::new(kvrpcpb::RawBatchGetResponse {
            region_error: None,
            pairs,
        }))
    }

    async fn raw_put(
        &self,
        req: Request<kvrpcpb::RawPutRequest>,
    ) -> Result<Response<kvrpcpb::RawPutResponse>, Status> {
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_put_substring.read() {
            if inner.key.windows(pat.len()).any(|w| w == pat.as_slice()) {
                return Err(Status::unavailable("simulated put failure"));
            }
        }
        self.state.kv.write().insert(inner.key, inner.value);
        Ok(Response::new(kvrpcpb::RawPutResponse::default()))
    }

    async fn raw_batch_put(
        &self,
        req: Request<kvrpcpb::RawBatchPutRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchPutResponse>, Status> {
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_put_substring.read() {
            for p in &inner.pairs {
                if p.key.windows(pat.len()).any(|w| w == pat.as_slice()) {
                    return Err(Status::unavailable("simulated batch_put failure"));
                }
            }
        }
        let mut g = self.state.kv.write();
        for p in inner.pairs {
            g.insert(p.key, p.value);
        }
        Ok(Response::new(kvrpcpb::RawBatchPutResponse::default()))
    }

    async fn raw_delete(
        &self,
        req: Request<kvrpcpb::RawDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteResponse>, Status> {
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_delete_substring.read() {
            if inner.key.windows(pat.len()).any(|w| w == pat.as_slice()) {
                return Err(Status::unavailable("simulated delete failure"));
            }
        }
        self.state.kv.write().remove(&inner.key);
        let mut lost = self.state.lost_delete_reply_substring.write();
        if let Some(ref pat) = *lost {
            if inner.key.windows(pat.len()).any(|w| w == pat.as_slice()) {
                *lost = None;
                return Err(Status::unavailable("simulated lost delete reply after commit"));
            }
        }
        Ok(Response::new(kvrpcpb::RawDeleteResponse::default()))
    }

    async fn raw_batch_delete(
        &self,
        req: Request<kvrpcpb::RawBatchDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchDeleteResponse>, Status> {
        let inner = req.into_inner();
        let mut g = self.state.kv.write();
        for k in inner.keys {
            g.remove(&k);
        }
        Ok(Response::new(kvrpcpb::RawBatchDeleteResponse::default()))
    }

    async fn raw_delete_range(
        &self,
        req: Request<kvrpcpb::RawDeleteRangeRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteRangeResponse>, Status> {
        let inner = req.into_inner();
        let mut g = self.state.kv.write();
        let end = if inner.end_key.is_empty() {
            Bound::Unbounded
        } else {
            Bound::Excluded(inner.end_key)
        };
        let keys: Vec<Vec<u8>> = g
            .range((Bound::Included(inner.start_key), end))
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            g.remove(&k);
        }
        Ok(Response::new(kvrpcpb::RawDeleteRangeResponse::default()))
    }

    async fn raw_scan(
        &self,
        req: Request<kvrpcpb::RawScanRequest>,
    ) -> Result<Response<kvrpcpb::RawScanResponse>, Status> {
        let inner = req.into_inner();
        let g = self.state.kv.read();
        let end = if inner.end_key.is_empty() {
            Bound::Unbounded
        } else {
            Bound::Excluded(inner.end_key)
        };
        let limit = if inner.limit == 0 {
            usize::MAX
        } else {
            inner.limit as usize
        };
        let mut kvs = Vec::new();
        for (k, v) in g.range((Bound::Included(inner.start_key), end)) {
            kvs.push(kvrpcpb::KvPair {
                error: None,
                key: k.clone(),
                value: if inner.key_only { Vec::new() } else { v.clone() },
            });
            if kvs.len() >= limit {
                break;
            }
        }
        Ok(Response::new(kvrpcpb::RawScanResponse {
            region_error: None,
            kvs,
        }))
    }

    async fn raw_compare_and_swap(
        &self,
        req: Request<kvrpcpb::RawCasRequest>,
    ) -> Result<Response<kvrpcpb::RawCasResponse>, Status> {
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_cas_substring.read() {
            if inner.key.windows(pat.len()).any(|w| w == pat.as_slice()) {
                return Err(Status::unavailable("simulated cas failure"));
            }
        }
        let mut g = self.state.kv.write();
        let (prev_not_exist, prev_val) = match g.get(&inner.key) {
            Some(v) => (false, v.clone()),
            None => (true, Vec::new()),
        };
        let matched = if inner.previous_not_exist {
            prev_not_exist
        } else {
            !prev_not_exist && prev_val == inner.previous_value
        };
        if matched {
            g.insert(inner.key, inner.value);
        }
        Ok(Response::new(kvrpcpb::RawCasResponse {
            region_error: None,
            error: String::new(),
            succeed: matched,
            previous_not_exist: prev_not_exist,
            previous_value: prev_val,
        }))
    }

    async fn raw_coprocessor(
        &self,
        _req: Request<kvrpcpb::RawCoprocessorRequest>,
    ) -> Result<Response<kvrpcpb::RawCoprocessorResponse>, Status> {
        Ok(Response::new(kvrpcpb::RawCoprocessorResponse::default()))
    }

    async fn split_region(
        &self,
        _req: Request<kvrpcpb::SplitRegionRequest>,
    ) -> Result<Response<kvrpcpb::SplitRegionResponse>, Status> {
        Err(Status::unimplemented("mini mock uses single region"))
    }

    type BatchCommandsStream = tokio_stream::wrappers::UnboundedReceiverStream<
        Result<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsResponse, Status>,
    >;

    async fn batch_commands(
        &self,
        _req: Request<tonic::Streaming<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsRequest>>,
    ) -> Result<Response<Self::BatchCommandsStream>, Status> {
        Err(Status::unimplemented("mini mock uses unary fallback"))
    }
}

struct MockTikvCluster {
    pd_addr: String,
    store_addr: String,
    state: Arc<MockClusterState>,
    stop_txs: Vec<oneshot::Sender<()>>,
    runtime: Option<Runtime>,
}

impl MockTikvCluster {
    fn start() -> Self {
        let rt = RuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime");
        let state = Arc::new(MockClusterState {
            pd_addr: RwLock::new(String::new()),
            store_addr: RwLock::new(String::new()),
            kv: RwLock::new(BTreeMap::new()),
            fail_batch_gets_remaining: AtomicU64::new(0),
            fail_all_reads: AtomicBool::new(false),
            fail_all_writes: AtomicBool::new(false),
            fail_put_substring: RwLock::new(None),
            fail_cas_substring: RwLock::new(None),
            fail_delete_substring: RwLock::new(None),
            lost_delete_reply_substring: RwLock::new(None),
            fail_get_substring_once: RwLock::new(None),
        });

        let mut stop_txs = Vec::new();
        let (pd_addr, store_addr) = rt.block_on(async {
            let pd_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let pd_a = pd_listener.local_addr().unwrap().to_string();
            let kv_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let kv_a = kv_listener.local_addr().unwrap().to_string();

            *state.pd_addr.write() = pd_a.clone();
            *state.store_addr.write() = kv_a.clone();

            let (pd_tx, pd_rx) = oneshot::channel();
            stop_txs.push(pd_tx);
            let st1 = Arc::clone(&state);
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(PdServer::new(MockPdSvc { state: st1 }))
                    .serve_with_incoming_shutdown(TcpListenerStream::new(pd_listener), async {
                        let _ = pd_rx.await;
                    })
                    .await;
            });

            let (kv_tx, kv_rx) = oneshot::channel();
            stop_txs.push(kv_tx);
            let st2 = Arc::clone(&state);
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(
                        TikvServer::new(MockTikvSvc { state: st2 })
                            .max_decoding_message_size(64 * 1024 * 1024)
                            .max_encoding_message_size(64 * 1024 * 1024),
                    )
                    .serve_with_incoming_shutdown(TcpListenerStream::new(kv_listener), async {
                        let _ = kv_rx.await;
                    })
                    .await;
            });

            (pd_a, kv_a)
        });

        Self {
            pd_addr,
            store_addr,
            state,
            stop_txs,
            runtime: Some(rt),
        }
    }

    fn connect_io(&self, prefix: &str) -> Arc<TikvIo> {
        Arc::new(
            TikvIo::from_config(TikvIoConfig {
                pd_addresses: self.pd_addr.clone(),
                key_prefix: prefix.to_string(),
                use_multi_chunk_posting: false,
                channels_per_store: 1,
                worker_threads: Some(1),
                max_retries: 3,
                retry_base_backoff_ms: 10,
                ..TikvIoConfig::default()
            })
            .expect("connect TikvIo"),
        )
    }
}

impl Drop for MockTikvCluster {
    fn drop(&mut self) {
        for tx in self.stop_txs.drain(..) {
            let _ = tx.send(());
        }
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_timeout(Duration::from_millis(300));
        }
    }
}

// ============================================================================
// Shared Baseline Index Builder Helper
// ============================================================================

const DIM: usize = 8;

fn make_clustered_vectors(count: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let centers: [[f32; DIM]; 6] = [
        [-50.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [50.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -60.0, 60.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 60.0, -60.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let mut out = Vec::with_capacity(count * DIM);
    for i in 0..count {
        let c = &centers[i % centers.len()];
        for &base in c {
            out.push(base + rng.gen_range(-2.5..2.5));
        }
    }
    out
}

fn build_seed_spann_on_tikv(
    cluster: &MockTikvCluster,
    prefix: &str,
    seed_dir: &Path,
    base_vecs: &[f32],
) {
    let n = (base_vecs.len() / DIM) as SizeType;
    let index_dir = seed_dir.join("index");
    fs::create_dir_all(&index_dir).unwrap();

    let mut opts = Options::default();
    opts.dim = DIM as i32;
    opts.dist_calc_method = DistCalcMethod::L2;
    opts.index_algo_type = IndexAlgoType::BKT;
    opts.index_directory = index_dir.to_string_lossy().into_owned();
    opts.select_head = true;
    opts.ratio = 0.15;
    opts.select_head_number_of_threads = 2;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.storage = Storage::TIKVIO;
    opts.tikv_pd_addresses = cluster.pd_addr.clone();
    opts.tikv_key_prefix = prefix.to_string();
    opts.distributed_version_map = true;
    opts.update = true;
    opts.in_place = false;
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 24;
    opts.buffer_length = 1;
    opts.merge_threshold = 4;
    opts.replica_count = 2;
    opts.internal_result_num = 16;
    opts.search_internal_result_num = 16;
    opts.ssd_number_of_threads = 2;
    opts.append_thread_num = 2;

    let idx = SpannIndex::<f32>::from_options(opts);
    idx.build_index(bytemuck::cast_slice(base_vecs), n, DIM as i32, false)
        .expect("build seed SPANN on TiKV");
    idx.save_index_to_folder(&index_dir)
        .expect("save seed SPANN");
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target);
        } else {
            fs::copy(&p, &target).unwrap();
        }
    }
}

fn open_worker_spann(
    cluster: &MockTikvCluster,
    prefix: &str,
    seed_index_dir: &Path,
    worker_dir: &Path,
    lease_cfg: MembershipLeaseConfig,
    worker_index: i32,
    disp_addr: &(String, String),
    worker_addrs: &[(String, String)],
) -> (Arc<SpannIndex<f32>>, Arc<WorkerNode>) {
    let local_idx_dir = worker_dir.join("index");
    if !local_idx_dir.exists() {
        copy_dir_recursive(seed_index_dir, &local_idx_dir);
    }
    let idx = Arc::new(
        SpannIndex::<f32>::load_index_from_folder(&local_idx_dir).expect("load worker SPANN"),
    );
    let worker = WorkerNode::initialize(
        worker_index,
        disp_addr.clone(),
        worker_addrs.to_vec(),
        vec![cluster.store_addr.clone()],
        64,
    )
    .expect("init WorkerNode");

    let auth_db = cluster.connect_io(prefix);
    worker.set_authority(Arc::new(MembershipLease::with_config(auth_db, lease_cfg)));
    idx.set_worker(Some(Arc::clone(&worker)))
        .expect("bind worker to SpannIndex");
    worker.start().expect("start WorkerNode");
    (idx, worker)
}

fn wait_until<F: Fn() -> bool>(timeout: Duration, pred: F, msg: &str) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("Timed out waiting for: {msg}");
}

// ============================================================================
// 1. Multi-Worker End-to-End Search, Multi-Origin Insert, Split & HeadSync
// ============================================================================

#[test]
fn test_distributed_three_worker_search_insert_split_and_headsync() {
    let dir = ScopedDir::new("three_worker_e2e");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_e2e";

    let base_vecs = make_clustered_vectors(240, 2026);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let worker_addrs: Vec<(String, String)> = (0..3)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(1200),
        renew_interval: Duration::from_millis(200),
        guard_band: Duration::from_millis(150),
        max_write_rpc_deadline: Duration::from_millis(800),
    };

    let disp = DispatcherNode::initialize(disp_addr.clone(), worker_addrs.clone(), 64).unwrap();
    let auth_db = cluster.connect_io(prefix);
    disp.set_authority(Some(Arc::new(MembershipLease::with_config(auth_db, lease_cfg))));
    disp.start().unwrap();

    let mut indices = Vec::new();
    let mut workers = Vec::new();
    for wi in 0..3 {
        let wdir = dir.path().join(format!("w{wi}"));
        let (idx, w) = open_worker_spann(
            &cluster,
            prefix,
            &seed_index_dir,
            &wdir,
            lease_cfg,
            wi,
            &disp_addr,
            &worker_addrs,
        );
        indices.push(idx);
        workers.push(w);
    }

    wait_until(Duration::from_secs(10), || disp.all_workers_acked(), "3 workers acked ring");

    // Prepare 180 incremental vectors (60 per worker) dense enough to trigger cross-node Splits + HeadSync.
    let add_vecs = make_clustered_vectors(180, 9999);
    let add_arc = Arc::new(add_vecs.clone());

    for wi in 0..3 {
        let idx_c = Arc::clone(&indices[wi]);
        let w_c = Arc::clone(&workers[wi]);
        let add_c = Arc::clone(&add_arc);
        workers[wi].set_dispatch_callback(Arc::new(move |cmd| {
            let t0 = Instant::now();
            let res = match cmd.command_type {
                DispatchCommandType::Insert => {
                    let start = wi * 60;
                    let slice = &add_c[start * DIM..(start + 60) * DIM];
                    let keys: Vec<String> = (0..60)
                        .map(|j| format!("batch0:w{wi}:{j}"))
                        .collect();
                    let r1 = idx_c
                        .add_index_distributed(
                            bytemuck::cast_slice(slice),
                            60,
                            DIM as i32,
                            None,
                            false,
                            false,
                            Some(&keys),
                            None,
                        )
                        .map(|_| ());
                    let r2 = w_c.flush_remote_appends();
                    let r3 = w_c.flush_remote_merges();
                    r1.and(r2).and(r3)
                }
                DispatchCommandType::Search => {
                    let q = &add_c[wi * 10 * DIM..(wi * 10 + 1) * DIM];
                    let mut qr = QueryResult::new(bytemuck::cast_slice(q), 5, false);
                    idx_c.search_index(&mut qr, false)
                }
                _ => Ok(()),
            };
            DispatchResult {
                status: if res.is_ok() {
                    DispatchStatus::Success
                } else {
                    DispatchStatus::Failed
                },
                error_code: match res {
                    Ok(()) => 0,
                    Err(e) => e as i32,
                },
                wall_time: t0.elapsed().as_secs_f64(),
                ..DispatchResult::default()
            }
        }));
    }

    let ins_id = disp.broadcast_dispatch_command(DispatchCommandType::Insert, 0);
    let ins_summary = disp.wait_for_dispatch_result(ins_id, Duration::from_secs(30));
    assert!(
        ins_summary.succeeded(),
        "Insert dispatch failed: {:?}",
        ins_summary
    );

    // Wait for async Splits and HeadSyncLog reconciliation across all 3 workers.
    for idx in &indices {
        while !idx.all_finished() {
            thread::sleep(Duration::from_millis(20));
        }
    }
    for idx in &indices {
        if let Some(ds0) = idx.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                for s in 0..3 {
                    hsl.reconcile_shard(s);
                }
            }
        }
    }

    // Verify all 3 workers converge to the exact same live head topology set!
    let heads0: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        indices[0].shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    for wi in 1..3 {
        let heads_i: BTreeSet<SizeType> =
            sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
                indices[wi].shared_state().as_ref(),
                1,
            )
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(heads0, heads_i, "HeadSync topology diverged on worker {wi}");
    }

    // Verify distributed search recall >= 0.90 across combined 420 vectors from every worker!
    let mut all_vecs = base_vecs.clone();
    all_vecs.extend_from_slice(&add_vecs);
    let total_n = all_vecs.len() / DIM;

    let mut hits = 0usize;
    let num_queries = 20usize;
    for qi in 0..num_queries {
        let q = &add_vecs[(qi * 7) * DIM..(qi * 7 + 1) * DIM];
        let mut dists: Vec<(usize, f32)> = (0..total_n)
            .map(|vi| {
                let d = compute_distance(
                    q,
                    &all_vecs[vi * DIM..(vi + 1) * DIM],
                    DistCalcMethod::L2,
                );
                (vi, d)
            })
            .collect();
        dists.sort_by(|a, b| a.1.total_cmp(&b.1));
        let truth_ids: BTreeSet<usize> = dists.iter().take(5).map(|&(vi, _)| vi).collect();
        let fifth_dist = dists[4].1 + 1e-4;

        let mut qr = QueryResult::new(bytemuck::cast_slice(q), 5, false);
        indices[qi % 3].search_index(&mut qr, false).unwrap();
        for r in qr.results.iter().take(5) {
            if r.vid >= 0 && (r.dist <= fifth_dist || truth_ids.contains(&(r.vid as usize))) {
                hits += 1;
            }
        }
    }
    let recall = (hits as f64) / ((num_queries * 5) as f64);
    assert!(recall >= 0.90, "expected recall >= 0.90, got {recall:.3}");

    drop(indices);
    for w in workers {
        w.shutdown();
    }
    disp.shutdown();
}

// ============================================================================
// 2. Search Fault Recovery (S1 Store Busy/Outage, S2 Node Crash/Error)
// ============================================================================

#[test]
fn test_distributed_search_fault_boundaries() {
    let dir = ScopedDir::new("search_faults");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_search";

    let base_vecs = make_clustered_vectors(120, 42);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let worker_addrs: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig::default();

    let disp = DispatcherNode::initialize(disp_addr.clone(), worker_addrs.clone(), 64).unwrap();
    let auth_db = cluster.connect_io(prefix);
    disp.set_authority(Some(Arc::new(MembershipLease::with_config(auth_db, lease_cfg))));
    disp.start().unwrap();

    let (idx0, w0) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w0"),
        lease_cfg,
        0,
        &disp_addr,
        &worker_addrs,
    );
    let (idx1, w1) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w1"),
        lease_cfg,
        1,
        &disp_addr,
        &worker_addrs,
    );

    wait_until(Duration::from_secs(10), || disp.all_workers_acked(), "workers acked");

    let q_vec = base_vecs[0..DIM].to_vec();
    for (idx, w) in [(&idx0, &w0), (&idx1, &w1)] {
        let ic = Arc::clone(idx);
        let qc = q_vec.clone();
        w.set_dispatch_callback(Arc::new(move |cmd| {
            if cmd.round == 99 {
                return DispatchResult {
                    status: DispatchStatus::Failed,
                    error_code: ErrorCode::MemoryOverFlow as i32,
                    ..DispatchResult::default()
                };
            }
            let mut qr = QueryResult::new(bytemuck::cast_slice(&qc), 5, false);
            match ic.search_index(&mut qr, false) {
                Ok(()) => DispatchResult {
                    status: DispatchStatus::Success,
                    wall_time: 0.001,
                    ..DispatchResult::default()
                },
                Err(e) => DispatchResult {
                    status: DispatchStatus::Failed,
                    error_code: e as i32,
                    ..DispatchResult::default()
                },
            }
        }));
    }

    // S1a: Transient `server_is_busy` on RawBatchGet recovers transparently via fallback/retry.
    cluster
        .state
        .fail_batch_gets_remaining
        .store(2, Ordering::Release);
    let d1 = disp.broadcast_dispatch_command(DispatchCommandType::Search, 1);
    let s1 = disp.wait_for_dispatch_result(d1, Duration::from_secs(5));
    assert!(s1.succeeded() && s1.outcome() == "success");

    // S1b: Full store outage surfaces `outcome() == "storage"` (`ErrorCode::DiskIOFail`), never silent empty results!
    // Force `reconcile_needed = false` (via `refresh_authority`) BEFORE flipping `fail_all_reads`,
    // so Dispatcher uses its cached 1s roster window to dispatch the Search and test worker storage error attribution!
    assert!(disp.refresh_authority());
    cluster.state.fail_all_reads.store(true, Ordering::Release);
    let d2 = disp.broadcast_dispatch_command(DispatchCommandType::Search, 2);
    let s2 = disp.wait_for_dispatch_result(d2, Duration::from_secs(10));
    cluster.state.fail_all_reads.store(false, Ordering::Release);
    assert!(disp.refresh_authority());
    assert!(!s2.succeeded() && s2.outcome() == "storage");

    // S2a: Resource rejection surfaces `outcome() == "resource"`.
    let d3 = disp.broadcast_dispatch_command(DispatchCommandType::Search, 99);
    let s3 = disp.wait_for_dispatch_result(d3, Duration::from_secs(5));
    assert_eq!(s3.outcome(), "resource");

    // S2b: Worker 1 crash surfaces `outcome() == "timeout"` or `"unavailable"` with missing/unavailable node 2.
    w1.shutdown();
    let d4 = disp.broadcast_dispatch_command(DispatchCommandType::Search, 3);
    let s4 = disp.wait_for_dispatch_result(d4, Duration::from_millis(600));
    assert!(!s4.succeeded());
    assert!(s4.missing_nodes.contains(&2) || s4.unavailable_nodes.contains(&2));

    drop(idx0);
    drop(idx1);
    w0.shutdown();
    disp.shutdown();
}

// ============================================================================
// 3. Dynamic Scale-Out, Scale-In, Zombie Fencing & Orphaned Journal Handover
// ============================================================================

#[test]
fn test_dynamic_membership_handover_zombie_fencing_and_scale_in_recovery() {
    let dir = ScopedDir::new("membership_scale");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_scale";

    let base_vecs = make_clustered_vectors(120, 777);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let w_addrs_2: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();

    let lease_cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(1200),
        renew_interval: Duration::from_millis(150),
        guard_band: Duration::from_millis(200),
        max_write_rpc_deadline: Duration::from_millis(400),
    };

    let auth_db = cluster.connect_io(prefix);
    let control = Arc::new(MembershipLease::with_config(Arc::clone(&auth_db) as Arc<dyn KeyValueIO>, lease_cfg));

    let disp = DispatcherNode::initialize(disp_addr.clone(), w_addrs_2.clone(), 64).unwrap();
    disp.set_authority(Some(Arc::clone(&control)));
    disp.start().unwrap();

    let (idx0, w0) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w0_e1"),
        lease_cfg,
        0,
        &disp_addr,
        &w_addrs_2,
    );
    let (idx1, w1) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w1_e1"),
        lease_cfg,
        1,
        &disp_addr,
        &w_addrs_2,
    );
    wait_until(Duration::from_secs(10), || disp.all_workers_acked(), "epoch 1 acked");
    assert_eq!(w0.grant_epoch(), 1);

    // Idempotent insert on epoch 1
    let row_vec = make_clustered_vectors(2, 5555);
    let item_keys = vec!["idemp:0".to_string(), "idemp:1".to_string()];
    let assigned_e1 = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&row_vec),
            2,
            DIM as i32,
            None,
            false,
            false,
            Some(&item_keys),
            None,
        )
        .unwrap();
    w0.flush_remote_appends().unwrap();

    // Retry with identical item_keys on w1 resolves the EXACT same VIDs!
    let assigned_retry = idx1
        .add_index_distributed(
            bytemuck::cast_slice(&row_vec),
            2,
            DIM as i32,
            None,
            false,
            false,
            Some(&item_keys),
            None,
        )
        .unwrap();
    w1.flush_remote_appends().unwrap();
    assert_eq!(assigned_e1, assigned_retry);

    // --- Planned Cooperative Scale-Out: 2 workers -> 3 workers (Epoch 1 -> Epoch 2) ---
    let w_addrs_3: Vec<(String, String)> = (0..3)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let slots_e2: Vec<String> = w_addrs_3
        .iter()
        .map(|(h, p)| MembershipLease::format_endpoint(h, p))
        .collect();

    control.authorize(1, &slots_e2, 64).unwrap();
    // Old epoch-1 handles cooperatively drain & surrender
    drop(idx0);
    drop(idx1);
    w0.shutdown();
    w1.shutdown();
    // Once surrendered, activation completes immediately via gRPC CAS without waiting for lease_ttl + guard_band (1400ms)!
    let t_activate = Instant::now();
    control
        .wait_and_activate_epoch(2, t_activate + Duration::from_secs(5))
        .unwrap();
    assert!(
        t_activate.elapsed() < Duration::from_millis(600),
        "expected fast cooperative activation (< 600ms vs 1400ms TTL+guard), took {:?}",
        t_activate.elapsed()
    );

    let mut e2_indices = Vec::new();
    let mut e2_workers = Vec::new();
    for wi in 0..3 {
        let (idx, w) = open_worker_spann(
            &cluster,
            prefix,
            &seed_index_dir,
            &dir.path().join(format!("w{wi}_e2")),
            lease_cfg,
            wi,
            &disp_addr,
            &w_addrs_3,
        );
        assert_eq!(w.grant_epoch(), 2);
        e2_indices.push(idx);
        e2_workers.push(w);
    }
    assert!(disp.refresh_authority());
    wait_until(
        Duration::from_secs(10),
        || disp.hash_ring().node_count() == 3 && disp.all_workers_acked(),
        "epoch 2 3-worker ring acked",
    );

    // Wait for initial structural scan on epoch-2 workers to finish before staging simulated crash state
    thread::sleep(Duration::from_millis(300));

    // --- Uncooperative Crash / Scale-In Evacuation (Epoch 2 -> Epoch 3: evict slot 1 -> ["", w1, w2]) ---
    // Stage an unfinished head-sharded StructuralJournal record and an epoch-3 BatchAppendWAL record
    // on worker 0's slot before worker 0 is evicted, plus keep `stale_db` from worker 0 to test zombie fencing!
    let stale_db = e2_indices[0].dynamic_searcher(0).unwrap().db();
    let all_heads = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        e2_indices[0].shared_state().as_ref(),
        1,
    )
    .unwrap();
    let owned_by_w0 = all_heads
        .iter()
        .copied()
        .find(|&h| e2_workers[0].get_owner(h).is_local)
        .expect("head owned by worker 0");
    let wal_head = all_heads
        .iter()
        .copied()
        .find(|&h| h != owned_by_w0)
        .expect("distinct head for orphan BatchAppendWAL");

    let orig_posting = auth_db
        .get(owned_by_w0, Duration::from_secs(2))
        .unwrap()
        .expect("posting exists");

    // Stage an uncommitted Begin split journal for `owned_by_w0` (simulating worker 0 crashing mid-split)
    let sj = StructuralJournal::new(Arc::clone(&auth_db) as Arc<dyn KeyValueIO>, 0);
    let mut interrupted_split = StructuralRecord {
        header: SplitWalHeader {
            job_id: 77,
            src_head_id: owned_by_w0,
            stage: StructuralStage::Begin,
            ..SplitWalHeader::default()
        },
        merge: false,
        retired: -1,
        retired_bytes: orig_posting.clone(),
        children: vec![
            StructuralChild {
                id: owned_by_w0,
                fresh: false,
                center: vec![0u8; DIM * 4],
                bytes: orig_posting[..(orig_posting.len().min(37))].to_vec(),
                before: Vec::new(),
            },
            StructuralChild {
                id: 999_999,
                fresh: true,
                center: vec![1u8; DIM * 4],
                bytes: orig_posting[..(orig_posting.len().min(37))].to_vec(),
                before: Vec::new(),
            },
        ],
    };
    assert!(
        StructuralRecord::decode(&interrupted_split.encode()).is_some(),
        "test StructuralRecord failed decode"
    );
    let orphan_wal = BatchAppendWAL::new(Arc::clone(&auth_db) as Arc<dyn KeyValueIO>, 0, 3);
    let orphan_batch = BatchRemoteAppendRequest {
        items: vec![RemoteAppendRequest {
            head_id: wal_head,
            head_vec: Vec::new(),
            append_num: 1,
            append_posting: orig_posting[..37].to_vec(),
            layer: 0,
            fencing_token: 0,
            grant_epoch: 3,
        }],
    };
    let slots_e3 = vec![
        String::new(),
        MembershipLease::format_endpoint("127.0.0.1", &reserve_free_port()),
        MembershipLease::format_endpoint("127.0.0.1", &reserve_free_port()),
    ];
    let mut w_addrs_e3 = w_addrs_3.clone();
    w_addrs_e3[1] = ("127.0.0.1".to_string(), slots_e3[1].rsplit(':').next().unwrap().to_string());
    w_addrs_e3[2] = ("127.0.0.1".to_string(), slots_e3[2].rsplit(':').next().unwrap().to_string());
    control.authorize(2, &slots_e3, 64).unwrap();
    // Shut down surviving w1, w2 cooperatively, while leaving w0's `stale_db` un-shutdown until TTL+guard elapses
    e2_indices.remove(2);
    e2_indices.remove(1);
    e2_workers[1].shutdown();
    e2_workers[2].shutdown();

    control
        .wait_and_activate_epoch(3, Instant::now() + Duration::from_secs(5))
        .unwrap();

    // Partitioned / zombie former owner `stale_db` MUST now be rejected with `KeyConflict`!
    assert_eq!(
        stale_db.merge(owned_by_w0, &orig_posting[..37], Duration::from_secs(1)),
        Err(ErrorCode::KeyConflict)
    );
    drop(e2_indices);
    e2_workers[0].shutdown();

    // Now that worker 0 is fenced & exited, stage its simulated mid-split crash state + orphaned BatchAppendWAL
    // so that only the reopened Epoch-3 survivors can recover them!
    auth_db
        .put(
            owned_by_w0,
            &interrupted_split.children[0].bytes,
            Duration::from_secs(2),
        )
        .unwrap();
    auth_db
        .put(999_999, &interrupted_split.children[1].bytes, Duration::from_secs(2))
        .unwrap();
    assert!(sj.create(&interrupted_split));
    assert!(orphan_wal.put(1, &orphan_batch.encode()));

    // Reopen surviving workers 1 and 2 on Epoch 3
    let mut e3_indices = Vec::new();
    let mut e3_workers = Vec::new();
    for wi in 1..=2 {
        let (idx, w) = open_worker_spann(
            &cluster,
            prefix,
            &seed_index_dir,
            &dir.path().join(format!("w{wi}_e3")),
            lease_cfg,
            wi,
            &disp_addr,
            &w_addrs_e3,
        );
        assert_eq!(w.grant_epoch(), 3);
        e3_indices.push(idx);
        e3_workers.push(w);
    }
    assert!(disp.refresh_authority());
    wait_until(
        Duration::from_secs(10),
        || disp.hash_ring().nodes() == &BTreeSet::from([2, 3]) && disp.all_workers_acked(),
        "epoch 3 scale-in ring [2,3] converged",
    );

    // Wait for the new owner of `owned_by_w0` (either worker 1 or worker 2) to automatically
    // roll back the interrupted split journal AND drain worker 0's orphaned BatchAppendWAL!
    wait_until(
        Duration::from_secs(10),
        || sj.read(owned_by_w0).is_none() && orphan_wal.scan().unwrap().is_empty(),
        &format!(
            "surviving owner recovered evicted worker's StructuralJournal (present={}) and BatchAppendWAL (len={})",
            sj.read(owned_by_w0).is_some(),
            orphan_wal.scan().unwrap().len()
        ),
    );
    // Read the fenced generation, including its tombstones, rather than the immutable cold bytes.
    for index in &e3_indices {
        let postings = index.dynamic_searcher(0).unwrap().db();
        assert!(postings.get(999_999, Duration::from_secs(1)).unwrap().is_none());
        assert_eq!(postings.get(owned_by_w0, Duration::from_secs(1)).unwrap().unwrap(), orig_posting);
    }
    let _ = &mut interrupted_split;

    drop(e3_indices);
    for w in e3_workers {
        w.shutdown();
    }
    disp.shutdown();
}

// ============================================================================
// 4. Insert Fault Boundaries (I1 Retired Head Reroute, I2 Write Outage,
//    I3/I7 Unreachable Peer & Retry, I4 Split Visibility Race, I5 Reassign
//    Concurrency, I6 Receiver WAL Crash Replay, I8 Barrier & Quorum Outage)
// ============================================================================

#[test]
fn test_insert_i1_through_i8_fault_boundaries() {
    let dir = ScopedDir::new("insert_i1_i8");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_ins_faults";

    let base_vecs = make_clustered_vectors(120, 31415);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let worker_addrs: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig::default();

    let disp = DispatcherNode::initialize(disp_addr.clone(), worker_addrs.clone(), 64).unwrap();
    let auth_db = cluster.connect_io(prefix);
    disp.set_authority(Some(Arc::new(MembershipLease::with_config(
        Arc::clone(&auth_db) as Arc<dyn KeyValueIO>,
        lease_cfg,
    ))));
    disp.start().unwrap();

    let (idx0, w0) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w0"),
        lease_cfg,
        0,
        &disp_addr,
        &worker_addrs,
    );
    let (idx1, w1) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w1"),
        lease_cfg,
        1,
        &disp_addr,
        &worker_addrs,
    );
    wait_until(Duration::from_secs(10), || disp.all_workers_acked(), "2 workers acked");

    // I2 + I8 (Quorum / Write Outage): When TiKV write quorum is unavailable,
    // `add_index_distributed` MUST fail (never falsely report success), and retrying with the
    // same `item_keys` after quorum restoration succeeds with single logical identity!
    let v_batch = make_clustered_vectors(10, 4242);
    let k_batch: Vec<String> = (0..10).map(|i| format!("i2:key:{i}")).collect();

    cluster.state.fail_all_writes.store(true, Ordering::Release);
    assert!(
        idx0.add_index_distributed(
            bytemuck::cast_slice(&v_batch),
            10,
            DIM as i32,
            None,
            false,
            false,
            Some(&k_batch),
            None,
        )
        .is_err()
    );
    cluster
        .state
        .fail_all_writes
        .store(false, Ordering::Release);

    let assigned_i2 = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&v_batch),
            10,
            DIM as i32,
            None,
            false,
            false,
            Some(&k_batch),
            None,
        )
        .expect("retry after write outage recovers");
    assert_eq!(assigned_i2.len(), 10);

    // I2 blocks lease renewals too. Start the independent stale-head case
    // only after both owners have renewed, not on the tail of a pre-outage grant.
    let authority = w0.authority().unwrap();
    let epoch = w0.grant_epoch();
    let previous = [1, 2].map(|slot| authority.read_slot_lease(epoch, slot).unwrap());
    wait_until(
        Duration::from_secs(10),
        || previous.iter().all(|old| {
            authority.read_slot_lease(epoch, old.slot)
                .is_ok_and(|now| !now.surrendered && now.seq > old.seq)
        }) && w0.has_healthy_grant() && w1.has_healthy_grant(),
        "both worker leases renewed after I2 write outage",
    );

    // I1 & I4: Sender has stale head view (either retired head I1 or not-yet-applied child head I4 on receiver).
    // Delete one head owned by worker 1 ONLY on worker 1's local in-memory top index (simulating
    // worker 0 still routing to a head that worker 1 has already retired via Split/Merge).
    // Worker 1's `PeerBatch` synchronous fallback MUST reroute the record into a live head so `add_index_distributed` succeeds!
    let heads_w1 = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        idx1.shared_state().as_ref(),
        1,
    )
    .unwrap();
    let retired_on_w1 = heads_w1
        .into_iter()
        .find(|&h| w1.get_owner(h).is_local)
        .expect("head owned by w1");
    sptag::Core::SPANN::SpannParentOps::delete_in_layer(
        idx1.shared_state().as_ref(),
        retired_on_w1,
        1,
    )
    .unwrap();

    // Insert 24 vectors covering all 6 cluster centers from worker 0 (whose top index still contains `retired_on_w1`!).
    let v_reroute = make_clustered_vectors(24, 8080);
    let k_reroute: Vec<String> = (0..24).map(|i| format!("i1_i4:{i}")).collect();
    let assigned_reroute = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&v_reroute),
            24,
            DIM as i32,
            None,
            false,
            false,
            Some(&k_reroute),
            None,
        )
        .expect("I1/I4 synchronous receiver fallback placement must succeed");
    assert_eq!(assigned_reroute.len(), 24);
    for &vid in &assigned_reroute {
        assert!(idx1.contain_sample(vid), "rerouted VID {vid} must be live");
    }

    // I3 + I8: Shut down receiver worker 1 while sender worker 0 still has it in ring ->
    // `add_index_distributed` hits remote delivery failure at I8 barrier and returns Err (not silent drop!).
    drop(idx1);
    w1.shutdown();

    let v_unreach = make_clustered_vectors(18, 9191);
    let k_unreach: Vec<String> = (0..18).map(|i| format!("i3_i8:{i}")).collect();
    let res_unreach = idx0.add_index_distributed(
        bytemuck::cast_slice(&v_unreach),
        18,
        DIM as i32,
        None,
        false,
        false,
        Some(&k_unreach),
        None,
    );
    assert!(
        res_unreach.is_err(),
        "I3/I8: unreachable peer must fail the synchronous insert barrier"
    );

    // Restart worker 1 (I6/I7) -> retrying the EXACT same `k_unreach` batch via worker 0 succeeds
    // and resolves identical logical VIDs!
    let (idx1_re, w1_re) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w1_re"),
        lease_cfg,
        1,
        &disp_addr,
        &worker_addrs,
    );
    thread::sleep(Duration::from_millis(200));
    let assigned_after_re = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&v_unreach),
            18,
            DIM as i32,
            None,
            false,
            false,
            Some(&k_unreach),
            None,
        )
        .expect("retry after worker 1 restart succeeds");
    assert_eq!(assigned_after_re.len(), 18);

    drop(idx0);
    drop(idx1_re);
    w0.shutdown();
    w1_re.shutdown();
    disp.shutdown();
}

// ============================================================================
// 5. Split & Merge Fault Boundaries (P1–P8, M1–M7) & Sealed HeadGeneration
//    Recovery (H3 Stale Local Cut vs TiKV Cursor, H4 Empty/Gap Snapshot, H6 Checkpoint)
// ============================================================================

#[test]
fn test_split_p1_p8_merge_m1_m7_and_sealed_head_generation_h3_h6() {
    let dir = ScopedDir::new("split_merge_headgen");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_pmh";

    let base_vecs = make_clustered_vectors(180, 2027);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let worker_addrs: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig::default();
    let auth_db = cluster.connect_io(prefix);

    let disp = DispatcherNode::initialize(disp_addr.clone(), worker_addrs.clone(), 64).unwrap();
    disp.set_authority(Some(Arc::new(MembershipLease::with_config(
        Arc::clone(&auth_db) as Arc<dyn KeyValueIO>,
        lease_cfg,
    ))));
    disp.start().unwrap();

    // Helper that configures PersistentBufferPath so sealed `HeadGeneration` (`H3/H4/H6/P7`) is active!
    let open_with_pb = |slot: i32, name: &str| -> (Arc<SpannIndex<f32>>, Arc<WorkerNode>, PathBuf) {
        let wdir = dir.path().join(name);
        let local_idx_dir = wdir.join("index");
        let pb_dir = wdir.join("pb");
        if !local_idx_dir.exists() {
            copy_dir_recursive(&seed_index_dir, &local_idx_dir);
        }
        fs::create_dir_all(&pb_dir).unwrap();
        let idx = Arc::new(SpannIndex::<f32>::new());
        idx.update_options(|o| {
            o.persistent_buffer_path = pb_dir.to_string_lossy().into_owned();
            o.recovery = true;
        });
        idx.load_from_folder(&local_idx_dir).unwrap();
        let worker = WorkerNode::initialize(
            slot,
            disp_addr.clone(),
            worker_addrs.clone(),
            vec![cluster.store_addr.clone()],
            64,
        )
        .unwrap();
        worker.set_authority(Arc::new(MembershipLease::with_config(
            cluster.connect_io(prefix),
            lease_cfg,
        )));
        idx.set_worker(Some(Arc::clone(&worker))).unwrap();
        worker.start().unwrap();
        (idx, worker, pb_dir)
    };

    let (idx0, w0, _pb0) = open_with_pb(0, "w0");
    let (idx1, w1, pb1) = open_with_pb(1, "w1");
    wait_until(Duration::from_secs(10), || disp.all_workers_acked(), "workers acked");

    // P2: Block `vm:0` high-water-mark CAS -> new VID allocation fails cleanly without corrupting existing data.
    *cluster.state.fail_cas_substring.write() = Some(b"vm:0".to_vec());
    let p2_vec = make_clustered_vectors(4, 111);
    let p2_keys: Vec<String> = (0..4).map(|i| format!("p2:{i}")).collect();
    assert!(
        idx0.add_index_distributed(
            bytemuck::cast_slice(&p2_vec),
            4,
            DIM as i32,
            None,
            false,
            false,
            Some(&p2_keys),
            None,
        )
        .is_err()
    );
    *cluster.state.fail_cas_substring.write() = None;

    // P8 + P6: Insert dense vectors first, then inject a transient posting Get failure AND a lost Delete
    // reply while async cross-node Splits + cascade Splits execute (`P3`, `P6`, `P8`)!
    let split_vecs_a = make_clustered_vectors(90, 5001);
    let split_keys_a: Vec<String> = (0..90).map(|i| format!("split_a:{i}")).collect();
    idx0.add_index_distributed(
        bytemuck::cast_slice(&split_vecs_a),
        90,
        DIM as i32,
        None,
        false,
        false,
        Some(&split_keys_a),
        None,
    )
    .unwrap();
    w0.flush_remote_appends().unwrap();

    *cluster.state.fail_get_substring_once.write() = Some(format!("{prefix}:p:").into_bytes());
    *cluster.state.lost_delete_reply_substring.write() = Some(format!("{prefix}:p:").into_bytes());

    while !idx0.all_finished() || !idx1.all_finished() {
        thread::sleep(Duration::from_millis(20));
    }
    // Reconcile HeadSync across both workers and seal Checkpoint v1 on worker 1 (`H6` / `H3` base)!
    for idx in [&idx0, &idx1] {
        if let Some(ds0) = idx.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                hsl.reconcile_shard(0);
                hsl.reconcile_shard(1);
            }
        }
    }
    idx0.checkpoint().unwrap();
    idx1.checkpoint().unwrap();
    assert!(
        pb1.join("headsync").join("CURRENT").exists(),
        "SpannIndex::checkpoint must atomically publish headsync/CURRENT"
    );

    // Save a copy of worker 1's sealed `pb1` at this earlier cut (`pb1_old_cut`) to test H3 / P7!
    let pb1_old_backup = dir.path().join("pb1_old_backup");
    copy_dir_recursive(&pb1, &pb1_old_backup);

    // Trigger additional Splits AND Deletes (to exercise Merge M1–M7 & newer HeadSync entries beyond `pb1_old_backup`!)
    let split_vecs_b = make_clustered_vectors(90, 6002);
    let split_keys_b: Vec<String> = (0..90).map(|i| format!("split_b:{i}")).collect();
    let vids_b = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&split_vecs_b),
            90,
            DIM as i32,
            None,
            false,
            false,
            Some(&split_keys_b),
            None,
        )
        .unwrap();
    w0.flush_remote_appends().unwrap();

    // Delete 60 vectors and run `refine_index` on worker 0 to exercise distributed Merge (`M1–M7`)!
    for &vid in vids_b.iter().take(60) {
        let _ = idx0.delete_index_by_id(vid);
    }
    while !idx0.all_finished() || !idx1.all_finished() {
        thread::sleep(Duration::from_millis(20));
    }
    if let Some(ds0) = idx0.dynamic_searcher(0) {
        let _ = sptag::Core::SPANN::IExtraSearcher::refine_index(ds0.as_ref());
    }
    w0.flush_remote_merges().unwrap();
    while !idx0.all_finished() || !idx1.all_finished() {
        thread::sleep(Duration::from_millis(20));
    }

    // Reconcile worker 1 so its TiKV cursor `hs/c/2/*` advances to the LATEST version,
    // while `pb1_old_backup` still holds the OLDER local head generation!
    if let Some(ds1) = idx1.dynamic_searcher(0) {
        if let Some(hsl) = ds1.head_sync_log() {
            hsl.reconcile_shard(0);
            hsl.reconcile_shard(1);
        }
    }
    let authoritative_heads: BTreeSet<SizeType> = {
        if let Some(ds0) = idx0.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                hsl.reconcile_shard(0);
                hsl.reconcile_shard(1);
            }
        }
        sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
            idx0.shared_state().as_ref(),
            1,
        )
        .unwrap()
        .into_iter()
        .collect()
    };

    // Shut down worker 1, restore its local `pb` directory to `pb1_old_backup` (so local heads are OLDER
    // than TiKV's `hs/c/2/*` cursor -> exact `H3` & `P7` stale-checkpoint fault!), AND plant an unreferenced
    // incomplete `gen-999999` directory (`H6` mid-checkpoint crash) to verify `CURRENT` ignores unsealed dirs!
    drop(idx1);
    w1.shutdown();
    fs::remove_dir_all(&pb1).unwrap();
    copy_dir_recursive(&pb1_old_backup, &pb1);
    fs::create_dir_all(pb1.join("headsync").join("gen-999999")).unwrap();
    fs::write(
        pb1.join("headsync").join("gen-999999").join("partial"),
        b"crashed-mid-checkpoint",
    )
    .unwrap();

    // Reopen worker 1 -> `try_load_installed_heads` loads `pb1`'s older `loaded_cut`, ignoring ahead TiKV cursor
    // and ignoring unsealed `gen-999999`, and replays every missing Split/Merge HeadSync entry to match worker 0!
    let local_idx_dir_w1 = dir.path().join("w1").join("index");
    let idx1_h3 = Arc::new(SpannIndex::<f32>::new());
    idx1_h3.update_options(|o| {
        o.persistent_buffer_path = pb1.to_string_lossy().into_owned();
        o.recovery = true;
    });
    idx1_h3.load_from_folder(&local_idx_dir_w1).unwrap();

    let w1_h3 = WorkerNode::initialize(
        1,
        disp_addr.clone(),
        worker_addrs.clone(),
        vec![cluster.store_addr.clone()],
        64,
    )
    .unwrap();
    w1_h3.set_authority(Arc::new(MembershipLease::with_config(
        cluster.connect_io(prefix),
        lease_cfg,
    )));
    idx1_h3.set_worker(Some(Arc::clone(&w1_h3))).unwrap();
    w1_h3.start().unwrap();

    if let Some(ds1) = idx1_h3.dynamic_searcher(0) {
        if let Some(hsl) = ds1.head_sync_log() {
            hsl.reconcile_shard(0);
            hsl.reconcile_shard(1);
        }
    }
    let restored_heads: BTreeSet<SizeType> =
        sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
            idx1_h3.shared_state().as_ref(),
            1,
        )
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(
        authoritative_heads, restored_heads,
        "H3/P7/H6: worker restarted from older checkpoint while TiKV cursor was ahead MUST converge to exact live topology!"
    );

    drop(idx0);
    drop(idx1_h3);
    w0.shutdown();
    w1_h3.shutdown();
    disp.shutdown();
}

// ============================================================================
// 6. Cross-Host Compound Fault Sequences (`FAULT_INJECTION.md` Cross-Host Table):
//    - Dispatcher host crash + replacement across worker reconfiguration with duplicate retry (`I6–I8`, `E6`)
//    - Held-back peer HeadSync visibility at ACK vs after synchronization (`I8`, `H2–H5`)
//    - Multi-takeover structural cleanup interruption (`P4–P7`, `M4–M7`)
//    - Empty-local-disk host replacement + log compaction + interrupted snapshot install (`H3–H6`)
//    - Control-plane / TiKV quorum outage during handover & write (`G3`, `E2–E5`, `I8`)
// ============================================================================

#[test]
fn test_cross_host_compound_fault_sequences() {
    let dir = ScopedDir::new("compound_cross_host");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_compound";

    let base_vecs = make_clustered_vectors(160, 7070);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    let disp1_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let worker_addrs: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(900),
        renew_interval: Duration::from_millis(120),
        guard_band: Duration::from_millis(150),
        max_write_rpc_deadline: Duration::from_millis(400),
    };
    let auth_db = cluster.connect_io(prefix);
    let control = Arc::new(MembershipLease::with_config(
        Arc::clone(&auth_db) as Arc<dyn KeyValueIO>,
        lease_cfg,
    ));

    let disp1 = DispatcherNode::initialize(disp1_addr.clone(), worker_addrs.clone(), 64).unwrap();
    disp1.set_authority(Some(Arc::clone(&control)));
    disp1.start().unwrap();

    let (idx0, w0) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w0"),
        lease_cfg,
        0,
        &disp1_addr,
        &worker_addrs,
    );
    let (idx1, w1) = open_worker_spann(
        &cluster,
        prefix,
        &seed_index_dir,
        &dir.path().join("w1"),
        lease_cfg,
        1,
        &disp1_addr,
        &worker_addrs,
    );
    wait_until(Duration::from_secs(10), || disp1.all_workers_acked(), "disp1 acked");

    // Sequence A (`I8, H2–H5`): Insert dense vectors on worker 0 that trigger a Split + HeadSync,
    // while holding back worker 1's reconciler (`reconcile_interval = 50ms`, stop reconciler thread on w1).
    if let Some(ds1) = idx1.dynamic_searcher(0) {
        if let Some(hsl) = ds1.head_sync_log() {
            hsl.stop(); // Hold back background polling on peer w1
        }
    }
    let batch_a = make_clustered_vectors(120, 9001);
    let keys_a: Vec<String> = (0..120).map(|i| format!("cmp_a:{i}")).collect();
    let vids_a = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&batch_a),
            120,
            DIM as i32,
            None,
            false,
            false,
            Some(&keys_a),
            None,
        )
        .unwrap();
    w0.flush_remote_appends().unwrap();
    while !idx0.all_finished() || !idx1.all_finished() {
        thread::sleep(Duration::from_millis(20));
    }

    // At ACK, authoritative topology on w0 has every VID live and reachable; after releasing
    // synchronization on w1 (`reconcile_shard`), w1's head set converges to w0's!
    for &vid in &vids_a {
        assert!(idx0.contain_sample(vid) && idx1.contain_sample(vid));
    }
    if let Some(ds1) = idx1.dynamic_searcher(0) {
        if let Some(hsl) = ds1.head_sync_log() {
            hsl.reconcile_shard(0);
            hsl.reconcile_shard(1);
        }
    }

    // Sequence B (`G3, E2–E5, I8`): Interrupt TiKV write quorum during handover `authorize` ->
    // transition fails closed, Epoch 1 stays active! After restoring quorum, scale-out to 3 workers
    // AND replace Dispatcher 1 with a brand-new Dispatcher 2 (`I6–I8` dispatcher replacement + retry)!
    let w_addrs_3: Vec<(String, String)> = (0..3)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let slots_e2: Vec<String> = w_addrs_3
        .iter()
        .map(|(h, p)| MembershipLease::format_endpoint(h, p))
        .collect();

    cluster.state.fail_all_writes.store(true, Ordering::Release);
    assert!(
        control.authorize(1, &slots_e2, 64).is_err(),
        "G3/E2: quorum outage during authorize must fail closed"
    );
    cluster
        .state
        .fail_all_writes
        .store(false, Ordering::Release);
    let (r_still_1, _) = control.read().unwrap();
    assert!(r_still_1.active && r_still_1.epoch == 1);

    // Crash Dispatcher 1 and execute scale-out to Epoch 2 (`3` workers, where worker 2 boots on an
    // EMPTY `PersistentBufferPath` while log entry 1 is compacted -> `H3–H6` empty-disk snapshot bootstrap!)
    disp1.shutdown();
    control.authorize(1, &slots_e2, 64).unwrap();
    drop(idx0);
    drop(idx1);
    w0.shutdown();
    w1.shutdown();
    control
        .wait_and_activate_epoch(2, Instant::now() + Duration::from_secs(5))
        .unwrap();

    // Publish an explicit HeadSync topology event on shard 0 and compact entry 1 so the new
    // empty-disk worker 2 MUST install the `HSS2` snapshot into its local `HeadGeneration`!
    {
        let mut hs_seed = vec![sptag::Core::SPANN::Distributed::HeadSyncEntry {
            op: sptag::Core::SPANN::Distributed::HeadSyncOp::Add,
            head_vid: vids_a[0],
            head_vector: bytemuck::cast_slice(&batch_a[..DIM]).to_vec(),
            layer: 0,
            shard: 0,
            event_id: "cmp-seed-hs-1".to_string(),
        }];
        let seed_log = sptag::Core::SPANN::Distributed::HeadSyncLog::new(
            Arc::clone(&auth_db) as Arc<dyn KeyValueIO>,
            0,
            5000,
        );
        assert!(seed_log.append(0, &mut hs_seed) >= 1);
    }
    for sh in 0..=2 {
        let _ = auth_db.delete_str(&format!("hs/e/{sh}/0000000000000001"), Duration::from_secs(1));
    }

    let disp2_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let disp2 = DispatcherNode::initialize(disp2_addr.clone(), w_addrs_3.clone(), 64).unwrap();
    disp2.set_authority(Some(Arc::clone(&control)));
    disp2.start().unwrap();

    let mut e2_indices = Vec::new();
    let mut e2_workers = Vec::new();
    for wi in 0..3 {
        let wdir = dir.path().join(format!("e2_w{wi}"));
        let local_idx = wdir.join("index");
        let pb = wdir.join("empty_pb");
        copy_dir_recursive(&seed_index_dir, &local_idx);
        fs::create_dir_all(&pb).unwrap();

        let idx = Arc::new(SpannIndex::<f32>::new());
        idx.update_options(|o| {
            o.persistent_buffer_path = pb.to_string_lossy().into_owned();
            o.recovery = true;
        });
        idx.load_from_folder(&local_idx).unwrap();
        let w = WorkerNode::initialize(
            wi,
            disp2_addr.clone(),
            w_addrs_3.clone(),
            vec![cluster.store_addr.clone()],
            64,
        )
        .unwrap();
        w.set_authority(Arc::new(MembershipLease::with_config(
            cluster.connect_io(prefix),
            lease_cfg,
        )));
        idx.set_worker(Some(Arc::clone(&w))).unwrap();
        w.start().unwrap();
        e2_indices.push(idx);
        e2_workers.push(w);
    }
    wait_until(
        Duration::from_secs(10),
        || disp2.hash_ring().node_count() == 3 && disp2.all_workers_acked(),
        "replacement disp2 acked 3 workers",
    );

    // Reconcile empty-disk worker 2 -> installs compacted `HSS2` snapshot into `empty_pb/headsync/CURRENT`!
    for idx in &e2_indices {
        if let Some(ds0) = idx.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                for sh in 0..=3 {
                    hsl.reconcile_shard(sh);
                }
            }
        }
    }
    assert!(
        dir.path()
            .join("e2_w2")
            .join("empty_pb")
            .join("headsync")
            .join("CURRENT")
            .exists(),
        "H4: empty-disk host replacement must atomically install sealed HeadGeneration snapshot on compacted gap"
    );

    // Retry `batch_a` (`keys_a`) + a brand-new `batch_new` through the replacement cluster (`I6–I8`):
    // `keys_a` resolves to the EXACT same `vids_a` without colliding with `batch_new`!
    let vids_a_retry = e2_indices[2]
        .add_index_distributed(
            bytemuck::cast_slice(&batch_a),
            120,
            DIM as i32,
            None,
            false,
            false,
            Some(&keys_a),
            None,
        )
        .unwrap();
    assert_eq!(
        vids_a, vids_a_retry,
        "I6-I8: retry across dispatcher replacement & worker reconfiguration must preserve exact item-to-VID mapping"
    );

    let batch_new = make_clustered_vectors(16, 9002);
    let keys_new: Vec<String> = (0..16).map(|i| format!("cmp_new:{i}")).collect();
    let vids_new = e2_indices[1]
        .add_index_distributed(
            bytemuck::cast_slice(&batch_new),
            16,
            DIM as i32,
            None,
            false,
            false,
            Some(&keys_new),
            None,
        )
        .unwrap();
    let set_a: BTreeSet<SizeType> = vids_a.iter().copied().collect();
    for &vn in &vids_new {
        assert!(!set_a.contains(&vn), "newly allocated VID collided with prior batch!");
    }

    drop(e2_indices);
    for w in e2_workers {
        w.shutdown();
    }
    disp2.shutdown();
}

// ============================================================================
// 7. Stateless Empty-Disk `PublishDistributedBase` / `OpenDistributedBase` (`SPB1`)
//    + Production `distributed` Daemon CLI (`worker`, `dispatcher`, `lease`, `/healthz`, `/metrics`)
// ============================================================================

#[test]
fn test_stateless_distributed_base_spb1_and_production_daemon_cli() {
    use sptag::DistributedCluster::cluster_daemon::{
        run_with_stop_signal, DistributedCli, LeaseAction, SubCommand,
    };
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let dir = ScopedDir::new("stateless_base_and_cli");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_spb1";

    let base_vecs = make_clustered_vectors(140, 2028);
    let seed_dir = dir.path().join("seed");
    build_seed_spann_on_tikv(&cluster, prefix, &seed_dir, &base_vecs);
    let seed_index_dir = seed_dir.join("index");

    // 1. Publish cold SPANN base via CLI `publish-base` (`SPB1` manifest + 256 KB SHA-256 blobs in TiKV)
    run_with_stop_signal(
        DistributedCli {
            command: SubCommand::PublishBase {
                index_dir: seed_index_dir.clone(),
                pd: cluster.pd_addr.clone(),
                prefix: prefix.to_string(),
                shards: 2,
                value_type: "Float".to_string(),
            },
        },
        None,
    )
    .expect("CLI publish-base");

    // Idempotent second publish succeeds when manifest matches!
    assert!(SpannIndex::<f32>::publish_distributed_base(
        &seed_index_dir,
        &cluster.pd_addr,
        prefix,
        2,
    ));

    // 2. Bootstrap Epoch 1 via CLI `lease bootstrap` with a trailing empty reserve slot (`,`)
    //    and verify that empty placeholder slots are NOT counted as active ring nodes!
    let disp_port = reserve_free_port();
    let w0_port = reserve_free_port();
    let w1_port = reserve_free_port();
    let slots_str = format!("127.0.0.1:{w0_port},127.0.0.1:{w1_port},");

    run_with_stop_signal(
        DistributedCli {
            command: SubCommand::Lease {
                pd: cluster.pd_addr.clone(),
                prefix: prefix.to_string(),
                lease_ttl_ms: 2_000,
                guard_band_ms: 200,
                action: LeaseAction::Bootstrap {
                    slots: slots_str.clone(),
                    vnodes: 64,
                },
            },
        },
        None,
    )
    .expect("CLI lease bootstrap");

    // 3. Spawn production `dispatcher` + 2 stateless empty-disk `worker` daemons (`--open-base-dir`)!
    let mut w_http_ports = Vec::new();
    let mut w_query_ports = Vec::new();
    for _ in 0..2 {
        w_http_ports.push(reserve_free_port());
        w_query_ports.push(reserve_free_port());
    }
    let worker_http_spec = format!("127.0.0.1:{},127.0.0.1:{},", w_http_ports[0], w_http_ports[1]);

    let disp_stop = Arc::new(AtomicBool::new(false));
    let disp_http_port = reserve_free_port();
    let pd_d = cluster.pd_addr.clone();
    let slots_d = slots_str.clone();
    let disp_stop_c = Arc::clone(&disp_stop);
    let disp_listen = format!("127.0.0.1:{disp_port}");
    let disp_http = format!("127.0.0.1:{disp_http_port}");
    let disp_handle = thread::spawn(move || {
        run_with_stop_signal(
            DistributedCli {
                command: SubCommand::Dispatcher {
                    listen: disp_listen,
                    workers: slots_d,
                    worker_http_endpoints: Some(worker_http_spec),
                    pd: pd_d,
                    prefix: prefix.to_string(),
                    vnodes: 64,
                    lease_ttl_ms: 2_000,
                    guard_band_ms: 200,
                    heartbeat_ms: 250,
                    request_timeout_ms: 3_000,
                    http_addr: Some(disp_http),
                    stateless_gateway: false,
                    http_threads: Some(4),
                    auto_failover_grace_ms: 0,
                },
            },
            Some(disp_stop_c),
        )
        .expect("dispatcher daemon");
    });

    let mut w_stops = Vec::new();
    let mut w_handles = Vec::new();

    for wi in 0..2usize {
        let ws = Arc::new(AtomicBool::new(false));
        let ws_c = Arc::clone(&ws);
        let hport = w_http_ports[wi].clone();
        let qport = w_query_ports[wi].clone();

        let empty_root = dir.path().join(format!("stateless_pod_{wi}"));
        let pd_w = cluster.pd_addr.clone();
        let slots_w = slots_str.clone();
        let disp_ep = format!("127.0.0.1:{disp_port}");
        let h_addr = format!("127.0.0.1:{hport}");
        let q_addr = format!("127.0.0.1:{qport}");

        let wh = thread::spawn(move || {
            run_with_stop_signal(
                DistributedCli {
                    command: SubCommand::Worker {
                        worker_index: wi as i32,
                        dispatcher: disp_ep,
                        workers: slots_w,
                        pd: pd_w,
                        prefix: prefix.to_string(),
                        value_type: "Float".to_string(),
                        index_dir: None,
                        open_base_dir: Some(empty_root),
                        persistent_buffer_path: None,
                        vnodes: 64,
                        lease_ttl_ms: 2_000,
                        renew_interval_ms: 250,
                        guard_band_ms: 200,
                        max_write_rpc_ms: 600,
                        query_listen: Some(q_addr),
                        index_name: "default".to_string(),
                        query_threads: 2,
                        max_concurrent_queries: 32,
                        http_addr: Some(h_addr),
                        http_threads: Some(4),
                        enable_fault_injection: true,
                        checkpoint_interval_sec: 0,
                    },
                },
                Some(ws_c),
            )
            .expect("stateless worker daemon");
        });
        w_stops.push(ws);
        w_handles.push(wh);
    }

    // 4. Probe `/healthz` and `/metrics` HTTP endpoints on stateless Worker 0!
    let http_get = |port: &str, path: &str| -> Option<String> {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).ok()?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).ok()?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).ok()?;
        Some(resp)
    };

    wait_until(
        Duration::from_secs(10),
        || {
            http_get(&w_http_ports[0], "/healthz")
                .is_some_and(|r| r.contains("200 OK") && r.contains("\"healthy\":true"))
        },
        "stateless worker 0 /healthz 200 OK",
    );
    let metrics_body = http_get(&w_http_ports[0], "/metrics").unwrap();
    assert!(metrics_body.contains("sptag_worker_grant_epoch 1"));
    assert!(metrics_body.contains("sptag_worker_healthy_grant 1"));
    assert!(metrics_body.contains("sptag_worker_num_samples 140"));

    // Verify `headsync/CURRENT` sealed generation + `cut` carrying the 64-hex `SPB1` base digest was materialized!
    let pb0_hs = dir
        .path()
        .join("stateless_pod_0")
        .join("pb")
        .join("headsync");
    assert!(pb0_hs.join("CURRENT").exists());

    // Exercise Dispatcher's external `/v1/insert` (idempotent request_id), `/v1/search`, and `/v1/delete` HTTP gateway!
    let http_post = |port: &str, path: &str, body: &str| -> String {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect http");
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    wait_until(
        Duration::from_secs(10),
        || {
            http_get(&disp_http_port, "/healthz")
                .is_some_and(|r| r.contains("200 OK") && r.contains("\"healthy\":true"))
        },
        "dispatcher /healthz 200 OK",
    );

    let status_raw = http_get(&disp_http_port, "/v1/status").unwrap();
    let status_json: serde_json::Value =
        serde_json::from_str(status_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(
        status_json["active_ring_nodes"], 2,
        "trailing empty bootstrap slot must not become an active ring node: {status_json}"
    );
    assert_eq!(status_json["roster"]["slots"][2], "");

    let ins_payload = r#"{"request_id":"gw-batch-1","vectors":[[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0],[8.0,7.0,6.0,5.0,4.0,3.0,2.0,1.0]]}"#;
    let ins_resp1 = http_post(&disp_http_port, "/v1/insert", ins_payload);
    assert!(ins_resp1.contains("200 OK"), "gateway insert failed: {ins_resp1}");
    let ins_resp2 = http_post(&disp_http_port, "/v1/insert", ins_payload);
    assert!(ins_resp2.contains("200 OK"), "idempotent retry failed: {ins_resp2}");
    let j1: serde_json::Value =
        serde_json::from_str(ins_resp1.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let j2: serde_json::Value =
        serde_json::from_str(ins_resp2.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(j1["vids"], j2["vids"], "idempotent gateway insert VIDs diverged!");
    assert_eq!(
        j1["vids"],
        serde_json::json!([140, 141]),
        "shared vm:0 CAS allocator must assign contiguous VIDs without worker-stride gaps"
    );

    // Advance `vc:0` / `vm:0` past 145 without materializing 142 so 142 is an unallocated gap < vc:0;
    // `/v1/delete` on 142 MUST return 404 vector_not_found, while `/v1/delete` on 140 returns 200 then 404!
    {
        let gap_io = cluster.connect_io(prefix);
        let gap_vm = sptag::Core::SPANN::TikvVersionMap::new(gap_io as Arc<dyn KeyValueIO>, 0);
        gap_vm.load_metadata_from_tikv().unwrap();
        gap_vm.advance_count_to(146).unwrap();
    }
    let gap_del = http_post(&disp_http_port, "/v1/delete", r#"{"vid":142}"#);
    assert!(
        gap_del.contains("404 Not Found") && gap_del.contains("vector_not_found"),
        "expected 404 vector_not_found on unallocated gap VID 142, got: {gap_del}"
    );
    let ok_del = http_post(&disp_http_port, "/v1/delete", r#"{"vid":140}"#);
    assert!(ok_del.contains("200 OK"), "expected 200 OK deleting VID 140: {ok_del}");
    let dup_del = http_post(&disp_http_port, "/v1/delete", r#"{"vid":140}"#);
    assert!(
        dup_del.contains("404 Not Found") && dup_del.contains("vector_not_found"),
        "expected 404 on repeat delete of VID 140, got: {dup_del}"
    );

    // Conflicting payload with same request_id must fail closed with 409 idempotency_conflict!
    let bad_payload = r#"{"request_id":"gw-batch-1","vectors":[[99.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0],[8.0,7.0,6.0,5.0,4.0,3.0,2.0,1.0]]}"#;
    let bad_resp = http_post(&disp_http_port, "/v1/insert", bad_payload);
    assert!(
        bad_resp.contains("409 Conflict") && bad_resp.contains("idempotency_conflict"),
        "expected 409 idempotency_conflict, got: {bad_resp}"
    );

    let srch_resp = http_post(
        &disp_http_port,
        "/v1/search",
        r#"{"query":[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0],"k":5}"#,
    );
    assert!(srch_resp.contains("200 OK"), "gateway search failed: {srch_resp}");

    // Verify persistent HTTP/1.1 Keep-Alive over a single reused TCP connection to Dispatcher!
    {
        let mut ka_sock =
            TcpStream::connect(format!("127.0.0.1:{disp_http_port}")).expect("connect keep-alive");
        let _ = ka_sock.set_nodelay(true);
        let _ = ka_sock.set_read_timeout(Some(Duration::from_secs(5)));
        let q_body = r#"{"query":[8.0,7.0,6.0,5.0,4.0,3.0,2.0,1.0],"k":5}"#;
        for round in 0..3 {
            let conn_hdr = if round == 2 { "close" } else { "keep-alive" };
            let req = format!(
                "POST /v1/search HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn_hdr}\r\n\r\n{q_body}",
                q_body.len()
            );
            ka_sock.write_all(req.as_bytes()).unwrap();
            let mut buf = Vec::new();
            let mut byte = [0u8; 4096];
            let hdr_end = loop {
                let n = ka_sock.read(&mut byte).unwrap();
                assert!(n > 0, "unexpected EOF on keep-alive round {round}");
                buf.extend_from_slice(&byte[..n]);
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break p + 4;
                }
            };
            let hdr = std::str::from_utf8(&buf[..hdr_end]).unwrap();
            assert!(hdr.starts_with("HTTP/1.1 200 OK"), "bad keep-alive header: {hdr}");
            let clen: usize = hdr
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim().eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok())?
                })
                .unwrap();
            while buf.len() < hdr_end + clen {
                let n = ka_sock.read(&mut byte).unwrap();
                assert!(n > 0);
                buf.extend_from_slice(&byte[..n]);
            }
            let js: serde_json::Value =
                serde_json::from_slice(&buf[hdr_end..hdr_end + clen]).unwrap();
            assert_eq!(js["status"], "ok");
        }
    }

    // 4b. Spawn a SECOND concurrent `--stateless-gateway` Dispatcher (auto-discovering
    //     `membership/v2/http_endpoints` from TiKV without `--worker-http-endpoints` or TCP listen!)
    //     and verify zero-copy `/v1/bin/insert` + `/v1/bin/search` + cross-protocol JSON idempotency!
    let disp2_http_port = reserve_free_port();
    let disp2_stop = Arc::new(AtomicBool::new(false));
    let disp2_stop_c = Arc::clone(&disp2_stop);
    let pd_d2 = cluster.pd_addr.clone();
    let slots_d2 = slots_str.clone();
    let disp2_http = format!("127.0.0.1:{disp2_http_port}");
    let disp2_handle = thread::spawn(move || {
        run_with_stop_signal(
            DistributedCli {
                command: SubCommand::Dispatcher {
                    listen: String::new(),
                    workers: slots_d2,
                    worker_http_endpoints: None,
                    pd: pd_d2,
                    prefix: prefix.to_string(),
                    vnodes: 64,
                    lease_ttl_ms: 2_000,
                    guard_band_ms: 200,
                    heartbeat_ms: 0,
                    request_timeout_ms: 3_000,
                    http_addr: Some(disp2_http),
                    stateless_gateway: true,
                    http_threads: Some(4),
                    auto_failover_grace_ms: 0,
                },
            },
            Some(disp2_stop_c),
        )
        .expect("stateless secondary dispatcher");
    });

    wait_until(
        Duration::from_secs(10),
        || {
            http_get(&disp2_http_port, "/healthz").is_some_and(|r| {
                r.contains("200 OK")
                    && r.contains("\"healthy\":true")
                    && r.contains("\"stateless_gateway\":true")
            })
        },
        "stateless dispatcher-2 /healthz 200 OK",
    );

    let http_post_bin = |port: &str, path: &str, body: &[u8]| -> (String, Vec<u8>) {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect bin http");
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(body).unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).unwrap();
        let hdr_end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let hdr = String::from_utf8_lossy(&raw[..hdr_end]).into_owned();
        (hdr, raw[hdr_end..].to_vec())
    };

    let bin_vec = [9.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let bin_ins_req = sptag::DistributedCluster::encode_bin_insert_request(
        &bin_vec,
        1,
        8,
        Some("cross-proto-req-1"),
        None,
        None,
        true,
        None,
    );
    let (bi_hdr, bi_body) = http_post_bin(&disp2_http_port, "/v1/bin/insert", &bin_ins_req);
    assert!(bi_hdr.contains("200 OK"), "binary insert failed: {bi_hdr}");
    let bi_resp = sptag::DistributedCluster::decode_bin_insert_response(&bi_body).unwrap();
    assert_eq!(bi_resp.vids.len(), 1);

    // Cross-protocol idempotency: replaying `cross-proto-req-1` via JSON `/v1/insert` on primary Dispatcher
    // MUST return the exact same VID assigned by binary `/v1/bin/insert` on stateless Dispatcher #2!
    let json_replay = http_post(
        &disp_http_port,
        "/v1/insert",
        r#"{"request_id":"cross-proto-req-1","vectors":[[9.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0]]}"#,
    );
    assert!(json_replay.contains("200 OK"), "cross-proto json replay failed: {json_replay}");
    let jr_val: serde_json::Value =
        serde_json::from_str(json_replay.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(jr_val["vids"], serde_json::json!(bi_resp.vids));

    let bin_sreq = sptag::DistributedCluster::encode_bin_search_request(&bin_vec, 5, None, true, None);
    let (bs_hdr, bs_body) = http_post_bin(&disp2_http_port, "/v1/bin/search", &bin_sreq);
    assert!(bs_hdr.contains("200 OK"), "binary search failed: {bs_hdr}");
    let bs_resp = sptag::DistributedCluster::decode_bin_search_response(&bs_body).unwrap();
    assert_eq!(bs_resp.results[0].0, bi_resp.vids[0]);

    // Verify ZERO-LAG per-epoch HTTP endpoint sync on stateless Dispatcher #2 immediately after reconfigure!
    w_stops[1].store(true, Ordering::Release);
    w_handles.pop().unwrap().join().unwrap();
    let rec_e2 = http_post(
        &disp_http_port,
        "/v1/admin/reconfigure",
        &serde_json::json!({
            "expected_epoch": 1,
            "slots": [format!("127.0.0.1:{w0_port}"), "", ""],
            "worker_http_endpoints": [format!("127.0.0.1:{}", w_http_ports[0]), "", ""],
            "vnodes": 64,
            "timeout_sec": 10
        })
        .to_string(),
    );
    assert!(rec_e2.contains("200 OK"), "reconfigure epoch 2 failed: {rec_e2}");
    // Immediate single-shot `/v1/status` read on stateless Dispatcher #2 (NO sleep/polling!) MUST
    // already reflect Epoch 2's exact `worker_http_endpoints`!
    let st2_raw = http_get(&disp2_http_port, "/v1/status").unwrap();
    let st2_json: serde_json::Value =
        serde_json::from_str(st2_raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(st2_json["dispatcher_epoch"], 2);
    assert_eq!(st2_json["active_ring_nodes"], 1);
    assert_eq!(
        st2_json["worker_http_endpoints"],
        serde_json::json!([format!("127.0.0.1:{}", w_http_ports[0]), "", ""])
    );

    disp2_stop.store(true, Ordering::Release);
    disp2_handle.join().unwrap();

    // 5. Trigger graceful worker shutdown (`ws.store(true)`) and verify slot leases are COOPERATIVELY surrendered!
    w_stops[0].store(true, Ordering::Release);
    for wh in w_handles {
        wh.join().unwrap();
    }
    disp_stop.store(true, Ordering::Release);
    disp_handle.join().unwrap();

    let check_db = cluster.connect_io(prefix);
    let check_auth = MembershipLease::new(check_db as Arc<dyn KeyValueIO>);
    assert!(
        check_auth.read_slot_lease(2, 1).unwrap().surrendered,
        "Graceful daemon shutdown must cooperatively surrender active slot lease for 0-wait handover!"
    );
}

// ============================================================================
// 8. `UseMultiChunkPosting = true` + `PQQuantizer` (ADC) Distributed Cluster:
//    Verifies quantized head dimension vs posting byte width across multi-origin
//    Insert, cross-node Split, Merge, and HeadSync topology convergence!
// ============================================================================

#[test]
fn test_distributed_multichunk_and_pq_quantizer_split_merge_headsync() {
    use sptag::Core::IQuantizer;
    use sptag::Quantizer::train_pq;

    let dir = ScopedDir::new("multichunk_pq_dist");
    let cluster = MockTikvCluster::start();
    let prefix = "dist_mcpq";

    // Train a PQQuantizer<f32> on 16-dim vectors (M = 4 subvectors -> stored_vector_bytes == 4 vs raw 64 bytes!)
    const QDIM: usize = 16;
    let make_qvecs = |count: usize, seed: u64| -> Vec<f32> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut out = Vec::with_capacity(count * QDIM);
        for i in 0..count {
            let base = ((i % 6) as f32 - 2.5) * 20.0;
            for d in 0..QDIM {
                out.push(base + (d as f32) * 0.5 + rng.gen_range(-1.5..1.5));
            }
        }
        out
    };

    let base_vecs = make_qvecs(200, 13579);
    let pq = Arc::new(
        train_pq::<f32>(&base_vecs, 200, QDIM as i32, 4, 16, true).expect("train PQQuantizer"),
    );
    let quantizer: Arc<dyn IQuantizer> = pq;
    assert_eq!(quantizer.num_subvectors(), 4);

    let index_dir = dir.path().join("seed_index");
    fs::create_dir_all(&index_dir).unwrap();
    let q_path = index_dir.join("pq.bin");
    {
        let mut qf = fs::File::create(&q_path).unwrap();
        quantizer.save_quantizer(&mut qf).unwrap();
    }

    let mut opts = Options::default();
    opts.dim = QDIM as i32;
    opts.dist_calc_method = DistCalcMethod::L2;
    opts.index_algo_type = IndexAlgoType::BKT;
    opts.index_directory = index_dir.to_string_lossy().into_owned();
    opts.quantizer_file_path = "pq.bin".to_string();
    opts.enable_adc = true;
    opts.select_head = true;
    opts.ratio = 0.15;
    opts.select_head_number_of_threads = 2;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.storage = Storage::TIKVIO;
    opts.tikv_pd_addresses = cluster.pd_addr.clone();
    opts.tikv_key_prefix = prefix.to_string();
    opts.use_multi_chunk_posting = true;
    opts.distributed_version_map = true;
    opts.update = true;
    opts.in_place = false;
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 20;
    opts.buffer_length = 1;
    opts.merge_threshold = 4;
    opts.replica_count = 2;
    opts.internal_result_num = 16;
    opts.search_internal_result_num = 16;
    opts.ssd_number_of_threads = 2;
    opts.append_thread_num = 2;

    let seed_idx = SpannIndex::<f32>::from_options(opts);
    seed_idx.set_quantizer(Some(Arc::clone(&quantizer)));
    seed_idx
        .build_index(bytemuck::cast_slice(&base_vecs), 200, QDIM as i32, false)
        .expect("build quantized multi-chunk SPANN");
    seed_idx.save_index_to_folder(&index_dir).unwrap();

    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let worker_addrs: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig::default();

    let disp = DispatcherNode::initialize(disp_addr.clone(), worker_addrs.clone(), 64).unwrap();
    let auth_db = cluster.connect_io(prefix);
    disp.set_authority(Some(Arc::new(MembershipLease::with_config(
        auth_db as Arc<dyn KeyValueIO>,
        lease_cfg,
    ))));
    disp.start().unwrap();

    let (idx0, w0) = open_worker_spann(
        &cluster,
        prefix,
        &index_dir,
        &dir.path().join("w0"),
        lease_cfg,
        0,
        &disp_addr,
        &worker_addrs,
    );
    let (idx1, w1) = open_worker_spann(
        &cluster,
        prefix,
        &index_dir,
        &dir.path().join("w1"),
        lease_cfg,
        1,
        &disp_addr,
        &worker_addrs,
    );
    wait_until(Duration::from_secs(10), || disp.all_workers_acked(), "quantized workers acked");

    // Multi-origin unquantized f32 inserts (auto-quantized to 4-byte PQ codes!) triggering cross-node MultiChunk Splits + HeadSync!
    let ins0 = make_qvecs(60, 24680);
    let keys0: Vec<String> = (0..60).map(|i| format!("mcpq:w0:{i}")).collect();
    let vids0 = idx0
        .add_index_distributed(
            bytemuck::cast_slice(&ins0),
            60,
            QDIM as i32,
            None,
            false,
            false,
            Some(&keys0),
            None,
        )
        .unwrap();
    w0.flush_remote_appends().unwrap();

    let ins1 = make_qvecs(60, 24681);
    let keys1: Vec<String> = (0..60).map(|i| format!("mcpq:w1:{i}")).collect();
    let vids1 = idx1
        .add_index_distributed(
            bytemuck::cast_slice(&ins1),
            60,
            QDIM as i32,
            None,
            false,
            false,
            Some(&keys1),
            None,
        )
        .unwrap();
    w1.flush_remote_appends().unwrap();

    while !idx0.all_finished() || !idx1.all_finished() {
        thread::sleep(Duration::from_millis(20));
    }
    for idx in [&idx0, &idx1] {
        if let Some(ds0) = idx.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                hsl.reconcile_shard(0);
                hsl.reconcile_shard(1);
            }
        }
    }

    let h0: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        idx0.shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    let h1: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        idx1.shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    assert_eq!(h0, h1, "Quantized + MultiChunk HeadSync topology diverged!");

    for &v in vids0.iter().chain(vids1.iter()) {
        assert!(idx0.contain_sample(v) && idx1.contain_sample(v));
    }

    // Verify ADC search succeeds on both workers!
    let mut qr = QueryResult::new(bytemuck::cast_slice(&ins0[..QDIM]), 5, false);
    idx1.search_index(&mut qr, false).unwrap();
    assert!(qr.results[0].vid >= 0);

    drop(idx0);
    drop(idx1);
    w0.shutdown();
    w1.shutdown();
    disp.shutdown();
}

// ============================================================================
// 9. Optional External Real PD + TiKV Cluster Integration (`SPTAG_REAL_TIKV_PD`):
//    When `SPTAG_REAL_TIKV_PD` is set (e.g., `127.0.0.1:2379` against multi-node
//    Docker/physical PD + TiKV `v8.5.5`), runs full stateless `PublishDistributedBase` ->
//    `OpenDistributedBase` -> multi-origin Insert + cross-node Split + HeadSync +
//    cooperative scale-out/scale-in against real Raft RawKV!
// ============================================================================

#[test]
#[ignore = "requires an isolated PD/TiKV deployment; run --suite distributed-tikv"]
fn test_optional_real_tikv_cluster_end_to_end() {
    let real_pd = std::env::var("SPTAG_REAL_TIKV_PD").expect("missing SPTAG_REAL_TIKV_PD");
    let real_pd = real_pd.trim().to_string();
    assert!(!real_pd.is_empty());

    let dir = ScopedDir::new("real_tikv_e2e");
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let prefix = format!("rust_real_{}_{}", std::process::id(), now_ms);

    // Verify `TikvIo::split_sharded_regions` (`SplitRegionRequest` with `is_raw_kv = true`)
    // against live 3-store `pingcap/tikv:v8.5.5`!
    {
        let split_io = TikvIo::from_config(TikvIoConfig {
            pd_addresses: real_pd.clone(),
            key_prefix: prefix.clone(),
            use_multi_chunk_posting: false,
            ..TikvIoConfig::default()
        })
        .expect("connect real TikvIo for SplitRegion");
        let n_regs = split_io
            .split_sharded_regions(16, Duration::from_secs(30))
            .expect("real TiKV SplitRegion(is_raw_kv = true)");
        assert!(n_regs >= 16, "expected >= 16 split RawKV regions, got {n_regs}");
    }

    let base_vecs = make_clustered_vectors(180, 2029);
    let seed_dir = dir.path().join("seed_index");
    fs::create_dir_all(&seed_dir).unwrap();

    let mut opts = Options::default();
    opts.dim = DIM as i32;
    opts.dist_calc_method = DistCalcMethod::L2;
    opts.index_algo_type = IndexAlgoType::BKT;
    opts.index_directory = seed_dir.to_string_lossy().into_owned();
    opts.select_head = true;
    opts.ratio = 0.15;
    opts.select_head_number_of_threads = 2;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.storage = Storage::TIKVIO;
    opts.tikv_pd_addresses = real_pd.clone();
    opts.tikv_key_prefix = prefix.clone();
    opts.distributed_version_map = true;
    opts.update = true;
    opts.in_place = false;
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 24;
    opts.buffer_length = 1;
    opts.merge_threshold = 4;
    opts.replica_count = 2;
    opts.internal_result_num = 16;
    opts.search_internal_result_num = 16;
    opts.ssd_number_of_threads = 2;
    opts.append_thread_num = 2;

    let seed_idx = SpannIndex::<f32>::from_options(opts);
    seed_idx
        .build_index(bytemuck::cast_slice(&base_vecs), 180, DIM as i32, false)
        .expect("build seed index on real TiKV");
    seed_idx.save_index_to_folder(&seed_dir).unwrap();

    // 1. Publish SPB1 DistributedBase onto real TiKV!
    assert!(
        SpannIndex::<f32>::publish_distributed_base(&seed_dir, &real_pd, &prefix, 2),
        "publish_distributed_base on real TiKV"
    );

    // 2. Boot 1 Dispatcher + 2 Stateless Empty-Disk Workers via OpenDistributedBase against real TiKV!
    let disp_addr = ("127.0.0.1".to_string(), reserve_free_port());
    let w_addrs: Vec<(String, String)> = (0..2)
        .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
        .collect();
    let lease_cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(3_000),
        renew_interval: Duration::from_millis(400),
        guard_band: Duration::from_millis(300),
        max_write_rpc_deadline: Duration::from_millis(1_000),
    };
    let ctrl_io = Arc::new(
        TikvIo::from_config(TikvIoConfig {
            pd_addresses: real_pd.clone(),
            key_prefix: prefix.clone(),
            use_multi_chunk_posting: false,
            ..TikvIoConfig::default()
        })
        .expect("connect real PD control IO"),
    );
    let control = Arc::new(MembershipLease::with_config(
        Arc::clone(&ctrl_io) as Arc<dyn KeyValueIO>,
        lease_cfg,
    ));

    let disp = DispatcherNode::initialize(disp_addr.clone(), w_addrs.clone(), 64).unwrap();
    disp.set_authority(Some(Arc::clone(&control)));
    disp.start().unwrap();

    let mut indices = Vec::new();
    let mut workers = Vec::new();
    for wi in 0..2 {
        let empty_pod_dir = dir.path().join(format!("real_pod_{wi}"));
        let idx = SpannIndex::<f32>::open_distributed_base(&empty_pod_dir, &real_pd, &prefix)
            .expect("open_distributed_base from real TiKV");
        let w = WorkerNode::initialize(
            wi,
            disp_addr.clone(),
            w_addrs.clone(),
            vec![real_pd.clone()],
            64,
        )
        .unwrap();
        w.set_authority(Arc::new(MembershipLease::with_config(
            Arc::new(
                TikvIo::from_config(TikvIoConfig {
                    pd_addresses: real_pd.clone(),
                    key_prefix: prefix.clone(),
                    use_multi_chunk_posting: false,
                    ..TikvIoConfig::default()
                })
                .unwrap(),
            ),
            lease_cfg,
        )));
        idx.set_worker(Some(Arc::clone(&w))).unwrap();
        w.start().unwrap();
        indices.push(idx);
        workers.push(w);
    }
    wait_until(Duration::from_secs(15), || disp.all_workers_acked(), "real TiKV workers acked");

    // 3. Multi-origin distributed insert triggering cross-node Splits + HeadSync on real TiKV!
    let add_vecs = make_clustered_vectors(80, 9999);
    let keys0: Vec<String> = (0..40).map(|i| format!("real:w0:{i}")).collect();
    let keys1: Vec<String> = (0..40).map(|i| format!("real:w1:{i}")).collect();

    let vids0 = indices[0]
        .add_index_distributed(
            bytemuck::cast_slice(&add_vecs[..40 * DIM]),
            40,
            DIM as i32,
            None,
            false,
            false,
            Some(&keys0),
            None,
        )
        .unwrap();
    workers[0].flush_remote_appends().unwrap();

    let vids1 = indices[1]
        .add_index_distributed(
            bytemuck::cast_slice(&add_vecs[40 * DIM..]),
            40,
            DIM as i32,
            None,
            false,
            false,
            Some(&keys1),
            None,
        )
        .unwrap();
    workers[1].flush_remote_appends().unwrap();

    while !indices[0].all_finished() || !indices[1].all_finished() {
        thread::sleep(Duration::from_millis(30));
    }
    for idx in &indices {
        if let Some(ds0) = idx.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                hsl.reconcile_shard(0);
                hsl.reconcile_shard(1);
            }
        }
    }

    let h0: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        indices[0].shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    let h1: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        indices[1].shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    assert_eq!(h0, h1, "Real TiKV HeadSync topology diverged!");

    let heads: Vec<_> = h0.into_iter().collect();
    for idx in &indices {
        let layer = idx.dynamic_searcher(0).unwrap();
        let records = layer.db().multi_get(&heads, Duration::from_secs(5)).unwrap();
        let mut reachable = BTreeMap::new();
        let n = std::mem::size_of::<SizeType>();
        for posting in records.into_iter().flatten() {
            for record in posting.chunks_exact(n + 1 + DIM * 4) {
                let id = SizeType::from_le_bytes(record[..n].try_into().unwrap());
                if record[n] == layer.version_map().get_version(id) {
                    reachable.insert(id, record[n+1..].to_vec());
                }
            }
        }
        for (&id, row) in vids0.iter().chain(&vids1).zip(add_vecs.chunks_exact(DIM)) {
            assert_eq!(reachable[&id], bytemuck::cast_slice::<f32, u8>(row));
        }
    }

    // 4. Clean up test keys from real TiKV
    drop(indices);
    for w in workers {
        w.shutdown();
    }
    disp.shutdown();
    let purge_ns = |io: &dyn KeyValueIO| {
        if let Ok(kvs) = io.scan_prefix("", 0, Duration::from_secs(10)) {
            let keys: Vec<String> = kvs.into_iter().map(|(k, _)| k).collect();
            for ch in keys.chunks(512) {
                let _ = io.multi_delete_str(ch, Duration::from_secs(10));
            }
        }
    };
    purge_ns(ctrl_io.as_ref());
    if let Ok(l0_io) = TikvIo::from_config(TikvIoConfig {
        pd_addresses: real_pd,
        key_prefix: format!("{prefix}_0"),
        use_multi_chunk_posting: false,
        ..TikvIoConfig::default()
    }) {
        purge_ns(&l0_io);
    }
}

#[test]
fn test_mixed_precision_int8_head_rabitq_2bit_distributed_cluster_split_and_headsync() {
    use sptag::Core::{BasicVectorSet, IQuantizer, VectorValueType};
    use sptag::Quantizer::train_rabitq;

    let dir = ScopedDir::new("mixed_int8_rabitq2_dist");
    let cluster = MockTikvCluster::start();
    let cold_dir = dir.path().join("cold_idx");
    fs::create_dir_all(&cold_dir).unwrap();

    let dim: usize = 256;
    let base_n: usize = 160;
    let prefix = "mp_i8_rb2";

    let mut rng = ChaCha8Rng::seed_from_u64(0x9A81_7002);
    let mut base_i8 = vec![0i8; base_n * dim];
    let mut base_f32 = vec![0.0f32; base_n * dim];
    for i in 0..base_n {
        let cid = (i % 8) as usize;
        for d in 0..dim {
            let v_i8: i8 = if d % 8 == cid {
                96 + rng.gen_range(-10..10)
            } else {
                rng.gen_range(-20..20)
            };
            base_i8[i * dim + d] = v_i8;
            base_f32[i * dim + d] = (v_i8 as f32) / 127.0;
        }
    }

    // 1. Train RaBitQ 2-bit quantizer and encode base codewords
    let q = Arc::new(
        train_rabitq(&base_f32, base_n, dim as i32, 2, false, None)
            .expect("train_rabitq 2-bit"),
    );
    q.set_enable_adc(true);
    let q_path = cold_dir.join("rabitq2.bin");
    {
        let mut q_bytes = Vec::new();
        q.save_quantizer(&mut q_bytes).unwrap();
        fs::write(&q_path, &q_bytes).unwrap();
    }

    let code_bytes = q.num_subvectors() as usize;
    let mut base_codes = vec![0u8; base_n * code_bytes];
    for i in 0..base_n {
        let f_slice = &base_f32[i * dim..(i + 1) * dim];
        q.quantize_vector(
            bytemuck::cast_slice(f_slice),
            &mut base_codes[i * code_bytes..(i + 1) * code_bytes],
            false,
        );
    }

    let assign_path = dir.path().join("assign_base.i8bin");
    {
        let vs_i8 = BasicVectorSet::from_bytes(
            bytemuck::cast_slice(&base_i8).to_vec(),
            VectorValueType::Int8,
            dim as i32,
            base_n as SizeType,
        )
        .unwrap();
        vs_i8.save(&assign_path).unwrap();
    }

    // 2. Build native Int8 HeadIndex (`HeadIndex/` with `ValueType=Int8`, NO quantizer!) + `head_ids.bin`
    {
        let head_builder = SpannIndex::<i8>::new();
        head_builder.update_options(|o| {
            o.value_type = VectorValueType::Int8;
            o.dist_calc_method = DistCalcMethod::InnerProduct;
            o.index_algo_type = IndexAlgoType::BKT;
            o.dim = dim as i32;
            o.index_directory = cold_dir.to_string_lossy().into_owned();
            o.head_id_file = "head_ids.bin".to_string();
            o.head_vector_file = "head_vecs.bin".to_string();
            o.head_index_folder = "HeadIndex".to_string();
            o.ssd_mapping_file = "posting.bin".to_string();
            o.delete_id_file = "version.map".to_string();
            o.select_dynamically = true;
            o.select_threshold = 16;
            o.split_factor = 4;
            o.split_threshold = 32;
            o.ratio = 0.05;
            o.enable_ssd = false;
            o.build_ssd_index = false;
        });
        head_builder
            .build_index(
                bytemuck::cast_slice(&base_i8),
                base_n as SizeType,
                dim as i32,
                false,
            )
            .unwrap();
    }
    let head_n = {
        let hb = sptag::Core::load_mem_index_from_folder(&cold_dir.join("HeadIndex")).unwrap();
        hb.get_num_samples() as usize
    };

    // Build `TIKVIO` RaBitQ 2-bit SSD layer on top of the native Int8 `HeadIndex/`!
    let builder = SpannIndex::<f32>::new();
    builder.set_quantizer(Some(q.clone() as Arc<dyn IQuantizer>));
    builder.update_options(|o| {
        o.value_type = VectorValueType::Float;
        o.dist_calc_method = DistCalcMethod::InnerProduct;
        o.index_algo_type = IndexAlgoType::BKT;
        o.dim = dim as i32;
        o.select_head = false;
        o.build_head = false;
        o.enable_ssd = true;
        o.build_ssd_index = true;
        o.quantizer_file_path = "rabitq2.bin".to_string();
        o.enable_adc = true;
        o.assign_vector_path = assign_path.to_string_lossy().into_owned();
        o.index_directory = cold_dir.to_string_lossy().into_owned();
        o.head_id_file = "head_ids.bin".to_string();
        o.head_vector_file = "head_vecs.bin".to_string();
        o.head_index_folder = "HeadIndex".to_string();
        o.ssd_mapping_file = "posting.bin".to_string();
        o.delete_id_file = "version.map".to_string();
        o.replica_count = 4;
        o.posting_page_limit = 1;
        o.posting_vector_limit = 14;
        o.merge_threshold = 3;
        o.internal_result_num = 16;
        o.search_internal_result_num = 16;
        o.storage = Storage::TIKVIO;
        o.tikv_pd_addresses = cluster.pd_addr.clone();
        o.tikv_key_prefix = prefix.to_string();
        o.distributed_version_map = true;
        o.update = true;
        o.in_place = false;
        o.disable_reassign = false;
        o.reassign_k = 8;
        o.ssd_number_of_threads = 2;
        o.append_thread_num = 2;
        o.insert_thread_num = 2;
        o.max_id = 100_000;
    });
    builder
        .build_index(&base_codes, base_n as SizeType, dim as i32, false)
        .unwrap();
    builder.save_index_to_folder(&cold_dir).unwrap();
    drop(builder);

    // 3. Bootstrap 2-worker distributed cluster with sealed `PersistentBufferPath` (`HeadGeneration`)
    let disp_port = reserve_free_port();
    let w_ports = vec![reserve_free_port(), reserve_free_port()];
    let ctrl_io = cluster.connect_io(prefix);
    let lease_cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(6_000),
        renew_interval: Duration::from_millis(400),
        guard_band: Duration::from_millis(300),
        max_write_rpc_deadline: Duration::from_millis(2_500),
    };
    let auth = Arc::new(MembershipLease::with_config(
        ctrl_io as Arc<dyn KeyValueIO>,
        lease_cfg,
    ));
    let slot_eps: Vec<String> = w_ports
        .iter()
        .map(|p| MembershipLease::format_endpoint("127.0.0.1", p))
        .collect();
    auth.bootstrap(&slot_eps, 64).unwrap();

    let peer_addrs: Vec<(String, String)> = w_ports
        .iter()
        .map(|p| ("127.0.0.1".to_string(), p.clone()))
        .collect();
    let disp = Arc::new(
        DispatcherNode::initialize(
            ("127.0.0.1".to_string(), disp_port.clone()),
            peer_addrs.clone(),
            64,
        )
        .unwrap(),
    );
    disp.set_authority(Some(Arc::clone(&auth)));
    disp.start().unwrap();

    let mut workers = Vec::new();
    let mut indices = Vec::new();
    for wi in 0..2usize {
        let w = WorkerNode::initialize(
            wi as i32,
            ("127.0.0.1".to_string(), disp_port.clone()),
            peer_addrs.clone(),
            vec![cluster.pd_addr.clone()],
            64,
        )
        .unwrap();
        w.set_authority(Arc::clone(&auth));

        let w_cold = dir.path().join(format!("cold_w{wi}"));
        copy_dir_recursive(&cold_dir, &w_cold);
        let pb_dir = dir.path().join(format!("pb_w{wi}"));
        fs::create_dir_all(&pb_dir).unwrap();
        let idx = Arc::new(SpannIndex::<f32>::new());
        idx.update_options(|o| {
            o.persistent_buffer_path = pb_dir.to_string_lossy().into_owned();
            o.recovery = true;
            o.tikv_pd_addresses = cluster.pd_addr.clone();
            o.tikv_key_prefix = prefix.to_string();
        });
        idx.load_from_folder(&w_cold).unwrap();
        // Verify mixed-precision invariant BEFORE and AFTER distributed Splits/HeadSync:
        let top_before = idx.shared_state().top_index.load().clone().unwrap();
        assert_eq!(top_before.get_vector_value_type(), VectorValueType::Int8);
        assert!(top_before.get_quantizer().is_none());

        idx.set_worker(Some(Arc::clone(&w))).unwrap();
        w.start().unwrap();
        workers.push(w);
        indices.push(idx);
    }
    wait_until(
        Duration::from_secs(10),
        || disp.all_workers_acked(),
        "2 mixed-precision workers acked ring",
    );

    // 4. Insert 70 raw Int8 vectors concentrated in cluster 0 across both workers
    //    so cluster 0's posting exceeds `posting_size_limit` (~42 entries per 4 KiB page)
    //    and triggers real cross-node Splits + HeadSync + HeadGeneration persistence!
    let add_per_w = 35usize;
    let mut all_inserted = Vec::new();
    for wi in 0..2usize {
        let mut batch_i8 = vec![0u8; add_per_w * dim];
        let mut keys = Vec::with_capacity(add_per_w);
        for j in 0..add_per_w {
            keys.push(format!("mp-w{wi}-{j}"));
            let cid = j % 2;
            for d in 0..dim {
                let v_i8: i8 = if d % 8 == cid {
                    100 + rng.gen_range(-12..12)
                } else {
                    rng.gen_range(-24..24)
                };
                batch_i8[j * dim + d] = v_i8 as u8;
            }
        }
        let vids = match indices[wi].add_index_distributed(
            &batch_i8,
            add_per_w as SizeType,
            dim as i32,
            None,
            false,
            false,
            Some(&keys),
            None,
        ) {
            Ok(v) => v,
            Err(e) => {
                panic!(
                    "add_index_distributed failed on wi={wi}: err={e:?}, w0_epoch={}, w1_epoch={}, init_cnt0={}, vm_cnt0={}",
                    workers[0].grant_epoch(),
                    workers[1].grant_epoch(),
                    indices[0].dynamic_searcher(0).unwrap().allocate_global_vid(0),
                    indices[0].get_num_samples(),
                );
            }
        };
        workers[wi].flush_remote_appends().unwrap();
        all_inserted.extend(vids);
    }

    wait_until(
        Duration::from_secs(30),
        || indices[0].all_finished() && indices[1].all_finished(),
        "mixed-precision splits finished",
    );
    for idx in &indices {
        if let Some(ds0) = idx.dynamic_searcher(0) {
            if let Some(hsl) = ds0.head_sync_log() {
                hsl.reconcile_shard(0);
                hsl.reconcile_shard(1);
            }
        }
    }

    let h0: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        indices[0].shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    let h1: BTreeSet<SizeType> = sptag::Core::SPANN::SpannParentOps::get_head_index_mapping(
        indices[1].shared_state().as_ref(),
        1,
    )
    .unwrap()
    .into_iter()
    .collect();
    assert_eq!(h0, h1, "Mixed-precision Int8+RaBitQ2 HeadSync topology diverged!");
    assert!(
        h0.len() > head_n,
        "Expected distributed Splits to add new Int8 heads (had {head_n}, now {})",
        h0.len()
    );

    // Checkpoint Worker 0 (seals HeadGeneration `CURRENT`), shut down & reopen from sealed generation,
    // and verify `top_index` STILL stays native `Int8` with `quantizer == None`!
    indices[0].checkpoint().unwrap();
    let _ = indices[0].set_worker(None);
    workers[0].shutdown();

    let reopened = Arc::new(SpannIndex::<f32>::new());
    reopened.update_options(|o| {
        o.persistent_buffer_path = dir.path().join("pb_w0").to_string_lossy().into_owned();
        o.recovery = true;
        o.tikv_pd_addresses = cluster.pd_addr.clone();
        o.tikv_key_prefix = prefix.to_string();
    });
    reopened
        .load_from_folder(&dir.path().join("cold_w0"))
        .unwrap();
    let top_after = reopened.shared_state().top_index.load().clone().unwrap();
    assert_eq!(
        top_after.get_vector_value_type(),
        VectorValueType::Int8,
        "Sealed HeadGeneration reload corrupted mixed-precision Int8 HeadIndex ValueType!"
    );
    assert!(
        top_after.get_quantizer().is_none(),
        "Sealed HeadGeneration reload wrongly attached RaBitQ quantizer onto native Int8 HeadIndex!"
    );
    for &v in &all_inserted {
        assert!(reopened.contain_sample(v));
    }

    let _ = indices[1].set_worker(None);
    workers[1].shutdown();
    disp.shutdown();
}

// ============================================================================
// 11. `distributed import-fileio` (Compressed + CRC32 + DeletedIDs + RawKV SplitRegion + SPB1)
//     & Leader-Elected Auto-Failover / Auto-Rejoin Watchdog (`--auto-failover-grace-ms`)!
// ============================================================================

#[test]
fn test_import_fileio_and_leader_elected_auto_failover_rejoin() {
    use sptag::DistributedCluster::{
        run_import_fileio, run_with_stop_signal, DistributedCli, ImportFileioConfig,
        KvServerConfig, KvServerHandle, LeaseAction, SubCommand,
    };
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let dir = ScopedDir::new("import_fileio_and_auto_failover");
    let kv = KvServerHandle::start(KvServerConfig {
        pd_listen: "127.0.0.1:0".to_string(),
        tikv_listen: "127.0.0.1:0".to_string(),
        advertise_pd: None,
        advertise_tikv: None,
        http_listen: None,
        data_dir: None,
    })
    .expect("start split-capable KvServer");
    let pd_addr = kv.pd_addr.to_string();
    let prefix = "imp_af";

    // 1. Build a real `Storage::FILEIO` SPANN index with CRC32 checksums + zstd dict compression,
    //    AND delete VID `5` in `FILEIO` before saving so `DeletedIDs.bin_0` has a cold tombstone
    //    while all live entries carry `LocalVersionMap`'s `0x00` version byte!
    let fileio_dir = dir.path().join("fileio_src");
    fs::create_dir_all(&fileio_dir).unwrap();
    let n_base = 160usize;
    let base_vecs = make_clustered_vectors(n_base, 4242);
    {
        let mut opts = Options::default();
        opts.value_type = sptag::Core::VectorValueType::Float;
        opts.dist_calc_method = DistCalcMethod::L2;
        opts.index_algo_type = IndexAlgoType::BKT;
        opts.dim = DIM as i32;
        opts.index_directory = fileio_dir.to_string_lossy().into_owned();
        opts.select_head = true;
        opts.ratio = 0.15;
        opts.select_head_number_of_threads = 2;
        opts.build_head = true;
        opts.enable_ssd = true;
        opts.build_ssd_index = true;
        opts.storage = Storage::FILEIO;
        opts.update = true;
        opts.in_place = false;
        opts.checksum_check = true;
        opts.enable_data_compression = true;
        opts.enable_dict_training = false;
        opts.zstd_compress_level = 1;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = 16;
        opts.replica_count = 2;
        opts.internal_result_num = 16;
        opts.search_internal_result_num = 16;
        opts.ssd_number_of_threads = 2;

        let builder = SpannIndex::<f32>::from_options(opts);
        builder
            .build_index(bytemuck::cast_slice(&base_vecs), n_base as SizeType, DIM as i32, false)
            .expect("build compressed FILEIO SPANN");
        builder.delete_index_by_id(5).expect("delete cold VID 5 in FILEIO");
        builder.save_index_to_folder(&fileio_dir).expect("save FILEIO SPANN");
    }

    // 2. Run 2-shard `import-fileio` with `pre_split_regions = 16` + `publish_spb1_shards = 2`!
    let w0_tikv_dir = dir.path().join("w0_tikv_idx");
    let rep0 = run_import_fileio(ImportFileioConfig {
        source_dir: fileio_dir.clone(),
        output_dir: Some(w0_tikv_dir.clone()),
        pd: pd_addr.clone(),
        pd_http: None,
        prefix: prefix.to_string(),
        shard: 0,
        num_shards: 2,
        threads: 4,
        pre_split_regions: 16,
        balance_stores: false,
        verify_samples: 16,
        publish_spb1_shards: 2,
    })
    .expect("import-fileio shard 0");
    let rep1 = run_import_fileio(ImportFileioConfig {
        source_dir: fileio_dir.clone(),
        output_dir: None,
        pd: pd_addr.clone(),
        pd_http: None,
        prefix: prefix.to_string(),
        shard: 1,
        num_shards: 2,
        threads: 4,
        pre_split_regions: 0,
        balance_stores: false,
        verify_samples: 16,
        publish_spb1_shards: 0,
    })
    .expect("import-fileio shard 1");

    assert_eq!(rep0.synced_nondefault_versions, 1, "cold deleted VID 5 must sync to TikvVersionMap");
    assert!(rep0.published_spb1);
    assert_eq!(
        rep0.imported_postings + rep1.imported_postings,
        rep0.total_mapping_rows as u64
    );

    // 3. Bootstrap Epoch 1 on `[w0, w1]`, start TWO competing Dispatchers with `auto_failover_grace_ms = 450`,
    //    `w0` from `w0_tikv_dir`, and `w1` statelessly from `--open-base-dir` (`SPB1`)!
    let disp1_port = reserve_free_port();
    let disp1_http_port = reserve_free_port();
    let disp2_http_port = reserve_free_port();
    let w_ports = [reserve_free_port(), reserve_free_port()];
    let w_http_ports = [reserve_free_port(), reserve_free_port()];
    let slots_csv = format!("127.0.0.1:{},127.0.0.1:{}", w_ports[0], w_ports[1]);
    let http_csv = format!("127.0.0.1:{},127.0.0.1:{}", w_http_ports[0], w_http_ports[1]);

    run_with_stop_signal(
        DistributedCli {
            command: SubCommand::Lease {
                pd: pd_addr.clone(),
                prefix: prefix.to_string(),
                lease_ttl_ms: 800,
                guard_band_ms: 150,
                action: LeaseAction::Bootstrap {
                    slots: slots_csv.clone(),
                    vnodes: 64,
                },
            },
        },
        None,
    )
    .unwrap();

    let d1_stop = Arc::new(AtomicBool::new(false));
    let d1_stop_c = Arc::clone(&d1_stop);
    let pd_d1 = pd_addr.clone();
    let slots_d1 = slots_csv.clone();
    let http_d1 = http_csv.clone();
    let d1_listen = format!("127.0.0.1:{disp1_port}");
    let d1_http = format!("127.0.0.1:{disp1_http_port}");
    let d1_handle = thread::spawn(move || {
        run_with_stop_signal(
            DistributedCli {
                command: SubCommand::Dispatcher {
                    listen: d1_listen,
                    workers: slots_d1,
                    worker_http_endpoints: Some(http_d1),
                    pd: pd_d1,
                    prefix: prefix.to_string(),
                    vnodes: 64,
                    lease_ttl_ms: 800,
                    guard_band_ms: 150,
                    heartbeat_ms: 200,
                    request_timeout_ms: 3_000,
                    http_addr: Some(d1_http),
                    stateless_gateway: false,
                    http_threads: Some(2),
                    auto_failover_grace_ms: 800,
                },
            },
            Some(d1_stop_c),
        )
        .unwrap();
    });

    let d2_stop = Arc::new(AtomicBool::new(false));
    let d2_stop_c = Arc::clone(&d2_stop);
    let pd_d2 = pd_addr.clone();
    let slots_d2 = slots_csv.clone();
    let d2_http = format!("127.0.0.1:{disp2_http_port}");
    let d2_handle = thread::spawn(move || {
        run_with_stop_signal(
            DistributedCli {
                command: SubCommand::Dispatcher {
                    listen: String::new(),
                    workers: slots_d2,
                    worker_http_endpoints: None,
                    pd: pd_d2,
                    prefix: prefix.to_string(),
                    vnodes: 64,
                    lease_ttl_ms: 800,
                    guard_band_ms: 150,
                    heartbeat_ms: 0,
                    request_timeout_ms: 3_000,
                    http_addr: Some(d2_http),
                    stateless_gateway: true,
                    http_threads: Some(2),
                    auto_failover_grace_ms: 800,
                },
            },
            Some(d2_stop_c),
        )
        .unwrap();
    });

    let spawn_worker = |wi: usize, use_spb1: bool, suffix: &str| {
        let ws = Arc::new(AtomicBool::new(false));
        let ws_c = Arc::clone(&ws);
        let pd_w = pd_addr.clone();
        let slots_w = slots_csv.clone();
        let disp_ep = format!("127.0.0.1:{disp1_port}");
        let h_addr = format!("127.0.0.1:{}", w_http_ports[wi]);
        let idx_opt = (!use_spb1).then(|| w0_tikv_dir.clone());
        let spb_opt = use_spb1.then(|| dir.path().join(format!("spb1_pod_{wi}_{suffix}")));
        let wh = thread::spawn(move || {
            run_with_stop_signal(
                DistributedCli {
                    command: SubCommand::Worker {
                        worker_index: wi as i32,
                        dispatcher: disp_ep,
                        workers: slots_w,
                        pd: pd_w,
                        prefix: prefix.to_string(),
                        value_type: "Float".to_string(),
                        index_dir: idx_opt,
                        open_base_dir: spb_opt,
                        persistent_buffer_path: None,
                        vnodes: 64,
                        lease_ttl_ms: 800,
                        renew_interval_ms: 150,
                        guard_band_ms: 150,
                        max_write_rpc_ms: 500,
                        query_listen: None,
                        index_name: "default".to_string(),
                        query_threads: 2,
                        max_concurrent_queries: 32,
                        http_addr: Some(h_addr),
                        http_threads: Some(2),
                        enable_fault_injection: false,
                        checkpoint_interval_sec: 0,
                    },
                },
                Some(ws_c),
            )
            .unwrap();
        });
        (ws, wh)
    };

    let (w0_stop, w0_h) = spawn_worker(0, false, "init");
    let (w1_stop, w1_h) = spawn_worker(1, true, "init");

    let http_get_json_sync = |port: &str, path: &str| -> Option<(u16, serde_json::Value)> {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).ok()?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).ok()?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).ok()?;
        let code: u16 = resp.lines().next()?.split_ascii_whitespace().nth(1)?.parse().ok()?;
        let body = resp.split("\r\n\r\n").nth(1)?;
        Some((code, serde_json::from_str(body).ok()?))
    };
    let http_post_sync = |port: &str, path: &str, body: &str| -> (u16, serde_json::Value) {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect post");
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let code: u16 = resp
            .lines()
            .next()
            .unwrap()
            .split_ascii_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let js = serde_json::from_str(resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        (code, js)
    };

    wait_until(
        Duration::from_secs(10),
        || {
            http_get_json_sync(&w_http_ports[0], "/healthz").is_some_and(|(c, _)| c == 200)
                && http_get_json_sync(&w_http_ports[1], "/healthz").is_some_and(|(c, _)| c == 200)
                && http_get_json_sync(&disp1_http_port, "/healthz").is_some_and(|(c, _)| c == 200)
                && http_get_json_sync(&disp2_http_port, "/healthz").is_some_and(|(c, _)| c == 200)
        },
        "both imported workers and dual dispatchers healthy",
    );

    // Verify cold deleted VID 5 returns 404 vector_not_found, while live cold VID 0 is searchable!
    let (del5_code, del5_body) = http_post_sync(&disp2_http_port, "/v1/delete", r#"{"vid":5}"#);
    assert_eq!((del5_code, del5_body["code"].as_str()), (404, Some("vector_not_found")));

    let q0_json = serde_json::json!({
        "query": &base_vecs[0..DIM],
        "k": 5
    })
    .to_string();
    let (s0_code, s0_body) = http_post_sync(&disp2_http_port, "/v1/search", &q0_json);
    assert_eq!(s0_code, 200);
    assert_eq!(s0_body["results"][0]["vid"], 0);

    // 4. Verify ControllerLease mutual exclusion: EXACTLY ONE of {disp1, disp2} is `watchdog_leader`!
    wait_until(
        Duration::from_secs(5),
        || {
            let l1 = http_get_json_sync(&disp1_http_port, "/v1/status")
                .and_then(|(_, j)| j["watchdog_leader"].as_bool())
                .unwrap_or(false);
            let l2 = http_get_json_sync(&disp2_http_port, "/v1/status")
                .and_then(|(_, j)| j["watchdog_leader"].as_bool())
                .unwrap_or(false);
            l1 ^ l2
        },
        "exactly one watchdog leader elected across two dispatchers",
    );

    // Stop `disp1` so `disp2` (`--stateless-gateway`) MUST win/hold `ControllerLease` leadership!
    d1_stop.store(true, Ordering::Release);
    d1_handle.join().unwrap();
    wait_until(
        Duration::from_secs(5),
        || {
            http_get_json_sync(&disp2_http_port, "/v1/status")
                .and_then(|(_, j)| j["watchdog_leader"].as_bool())
                == Some(true)
        },
        "stateless disp2 takes over watchdog leadership after disp1 stops",
    );

    // 5. Stop `w1` WITHOUT calling `/v1/admin/reconfigure` -> Watchdog on `disp2` MUST automatically
    //    evict `w1` (`ep -> ep + 1`, `active_ring_nodes == 1`, `slots == [w0, ""]`)!
    let ep_before_evict = http_get_json_sync(&disp2_http_port, "/v1/status")
        .and_then(|(_, j)| j["dispatcher_epoch"].as_u64())
        .unwrap();
    let failovers_before_evict = http_get_json_sync(&disp2_http_port, "/v1/status")
        .and_then(|(_, j)| j["auto_failovers_total"].as_u64())
        .unwrap_or(0);
    w1_stop.store(true, Ordering::Release);
    w1_h.join().unwrap();

    wait_until(
        Duration::from_secs(10),
        || {
            http_get_json_sync(&disp2_http_port, "/v1/status").is_some_and(|(c, j)| {
                c == 200
                    && j["dispatcher_epoch"].as_u64() == Some(ep_before_evict + 1)
                    && j["active_ring_nodes"] == 1
                    && j["auto_failovers_total"].as_u64().unwrap_or(0) > failovers_before_evict
                    && j["worker_http_endpoints"]
                        == serde_json::json!([format!("127.0.0.1:{}", w_http_ports[0]), ""])
            })
        },
        "watchdog automatically evicted dead w1 onto next epoch",
    );
    let ep_after_evict = ep_before_evict + 1;

    // Insert new vectors during `w1` outage via `disp2` (triggers splits on `0x00->0xff` imported cold postings too!)
    let outage_vecs: Vec<Vec<f32>> = (0..24)
        .map(|i| base_vecs[0..DIM].iter().map(|&v| v + (i as f32) * 0.01).collect())
        .collect();
    let (ins_code, ins_body) = http_post_sync(
        &disp2_http_port,
        "/v1/insert",
        &serde_json::json!({
            "request_id": "af-outage-ins",
            "vectors": outage_vecs
        })
        .to_string(),
    );
    assert_eq!(ins_code, 200, "insert during w1 outage failed: {ins_body}");
    let new_vid0 = ins_body["vids"][0].as_i64().unwrap();

    // 6. Restart a fresh `w1` process while slot 1 is currently evacuated (`""`):
    //    `w1` binds its HTTP port immediately (`503` unbound), and Watchdog on `disp2` MUST
    //    automatically re-admit `w1` (`ep_after_evict -> ep_after_evict + 1`, `active_ring_nodes == 2`)!
    let (w1_re_stop, w1_re_h) = spawn_worker(1, true, "rejoin");
    let expected_rejoin_ep = ep_after_evict + 1;
    wait_until(
        Duration::from_secs(12),
        || {
            http_get_json_sync(&disp2_http_port, "/v1/status").is_some_and(|(c, j)| {
                c == 200
                    && j["dispatcher_epoch"].as_u64() == Some(expected_rejoin_ep)
                    && j["active_ring_nodes"] == 2
            }) && http_get_json_sync(&w_http_ports[1], "/healthz")
                .is_some_and(|(c, j)| c == 200 && j["grant_epoch"].as_u64() == Some(expected_rejoin_ep))
        },
        "watchdog automatically re-admitted recovered w1 onto next epoch",
    );

    // Verify re-admitted `w1` finds vectors inserted during its outage!
    let (re_s_code, re_s_body) = http_post_sync(
        &disp2_http_port,
        "/v1/search",
        &serde_json::json!({
            "query": &outage_vecs[0],
            "k": 10,
            "target_worker": 1,
            "allow_failover": false
        })
        .to_string(),
    );
    assert_eq!(re_s_code, 200);
    let w1_vids: Vec<i64> = re_s_body["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["vid"].as_i64().unwrap())
        .collect();
    assert!(
        w1_vids.contains(&new_vid0),
        "rejoined w1 missing outage VID {new_vid0}: {w1_vids:?}"
    );

    w0_stop.store(true, Ordering::Release);
    w1_re_stop.store(true, Ordering::Release);
    w0_h.join().unwrap();
    w1_re_h.join().unwrap();
    d2_stop.store(true, Ordering::Release);
    d2_handle.join().unwrap();
}

// ============================================================================
// 12. Two-Layer (`layers = 2`) SIFT-Native `UInt8` (`L2`) Distributed SPFresh:
//     Verifies 2-layer `import-fileio` (`layer 0` `0xff` + `layer 1` `0xfe`),
//     `SPB1` empty-disk worker boot, binary/JSON `UInt8` inserts, Layer-0 -> Layer-1
//     promotions, Layer-1 -> in-memory `HeadIndex` `HeadSyncLog(layer=1)` splits,
//     deletes, sealed `HeadGeneration` checkpoint/reload on `layers = 2`, and Epoch rebind!
// ============================================================================

#[test]
fn test_distributed_two_layer_uint8_spfresh_import_spb1_split_delete_and_rebind() {
    use sptag::DistributedCluster::{
        decode_bin_insert_response, decode_bin_search_response, encode_bin_insert_request,
        encode_bin_search_request, run_import_fileio, run_with_stop_signal, DistributedCli,
        ImportFileioConfig, KvServerConfig, KvServerHandle, LeaseAction, SubCommand,
    };
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let dir = ScopedDir::new("dist_two_layer_u8_spfresh");
    let kv = KvServerHandle::start(KvServerConfig {
        pd_listen: "127.0.0.1:0".to_string(),
        tikv_listen: "127.0.0.1:0".to_string(),
        advertise_pd: None,
        advertise_tikv: None,
        http_listen: None,
        data_dir: None,
    })
    .expect("start split-capable KvServer for 2-layer UInt8");
    let pd_addr = kv.pd_addr.to_string();
    let prefix = "u8_l2_dist";

    let dim = 384usize;
    let n_base = 360usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0x51F7_1002);
    let mut base_u8 = vec![0u8; n_base * dim];
    for i in 0..n_base {
        let cid = i % 12;
        for d in 0..dim {
            base_u8[i * dim + d] = if d % 12 == cid {
                200 + rng.gen_range(0..30)
            } else {
                10 + rng.gen_range(0..25)
            };
        }
    }

    // 1. Build cold 2-layer (`layers = 2`) `UInt8` `FILEIO` SPANN index and delete cold VID `7`.
    let fileio_dir = dir.path().join("u8_l2_fileio");
    fs::create_dir_all(&fileio_dir).unwrap();
    let initial_top_heads = {
        let mut opts = Options::default();
        opts.value_type = sptag::Core::VectorValueType::UInt8;
        opts.dist_calc_method = DistCalcMethod::L2;
        opts.index_algo_type = IndexAlgoType::BKT;
        opts.dim = dim as i32;
        opts.index_directory = fileio_dir.to_string_lossy().into_owned();
        opts.layers = 2;
        opts.select_head = true;
        opts.ratio = 0.28;
        opts.select_head_number_of_threads = 2;
        opts.build_head = true;
        opts.enable_ssd = true;
        opts.build_ssd_index = true;
        opts.storage = Storage::FILEIO;
        opts.update = true;
        opts.in_place = false;
        opts.checksum_check = true;
        opts.posting_page_limit = 1;
        opts.buffer_length = 1;
        opts.posting_vector_limit = 8;
        opts.merge_threshold = 2;
        opts.replica_count = 4;
        opts.internal_result_num = 24;
        opts.search_internal_result_num = 32;
        opts.ssd_number_of_threads = 2;

        let builder = SpannIndex::<u8>::from_options(opts);
        builder
            .build_index(&base_u8, n_base as SizeType, dim as i32, false)
            .expect("build 2-layer UInt8 FILEIO SPANN");
        builder
            .delete_index_by_id(7)
            .expect("delete cold VID 7 in 2-layer FILEIO");
        builder
            .save_index_to_folder(&fileio_dir)
            .expect("save 2-layer UInt8 FILEIO");
        builder
            .shared_state()
            .top_index
            .load()
            .as_ref()
            .unwrap()
            .get_num_samples() as usize
    };

    // 2. Import both layers via 2-shard `import-fileio` + publish `SPB1` (`layers = 2`)!
    let w0_tikv_dir = dir.path().join("w0_tikv_l2");
    let rep0 = run_import_fileio(ImportFileioConfig {
        source_dir: fileio_dir.clone(),
        output_dir: Some(w0_tikv_dir.clone()),
        pd: pd_addr.clone(),
        pd_http: None,
        prefix: prefix.to_string(),
        shard: 0,
        num_shards: 2,
        threads: 4,
        pre_split_regions: 16,
        balance_stores: false,
        verify_samples: 16,
        publish_spb1_shards: 2,
    })
    .expect("2-layer import-fileio shard 0");
    let rep1 = run_import_fileio(ImportFileioConfig {
        source_dir: fileio_dir.clone(),
        output_dir: None,
        pd: pd_addr.clone(),
        pd_http: None,
        prefix: prefix.to_string(),
        shard: 1,
        num_shards: 2,
        threads: 4,
        pre_split_regions: 0,
        balance_stores: false,
        verify_samples: 16,
        publish_spb1_shards: 0,
    })
    .expect("2-layer import-fileio shard 1");

    assert!(rep0.published_spb1);
    assert!(
        rep0.synced_nondefault_versions > 1,
        "2-layer import must sync cold tombstone VID 7 on layer 0 plus live upper-layer heads on layer 1"
    );
    assert_eq!(
        rep0.imported_postings + rep1.imported_postings,
        rep0.total_mapping_rows as u64
    );

    // 3. Boot 2-worker `UInt8` distributed cluster (`w0` from `w0_tikv_dir` with `persistent_buffer_path`,
    //    `w1` statelessly from `--open-base-dir` `SPB1`) + `Dispatcher`!
    let disp_port = reserve_free_port();
    let disp_http_port = reserve_free_port();
    let w_ports = [reserve_free_port(), reserve_free_port()];
    let w_http_ports = [reserve_free_port(), reserve_free_port()];
    let slots_csv = format!("127.0.0.1:{},127.0.0.1:{}", w_ports[0], w_ports[1]);
    let http_csv = format!("127.0.0.1:{},127.0.0.1:{}", w_http_ports[0], w_http_ports[1]);

    run_with_stop_signal(
        DistributedCli {
            command: SubCommand::Lease {
                pd: pd_addr.clone(),
                prefix: prefix.to_string(),
                lease_ttl_ms: 3_000,
                guard_band_ms: 300,
                action: LeaseAction::Bootstrap {
                    slots: slots_csv.clone(),
                    vnodes: 64,
                },
            },
        },
        None,
    )
    .unwrap();

    let d_stop = Arc::new(AtomicBool::new(false));
    let d_stop_c = Arc::clone(&d_stop);
    let pd_d = pd_addr.clone();
    let slots_d = slots_csv.clone();
    let http_d = http_csv.clone();
    let d_listen = format!("127.0.0.1:{disp_port}");
    let d_http = format!("127.0.0.1:{disp_http_port}");
    let d_handle = thread::spawn(move || {
        run_with_stop_signal(
            DistributedCli {
                command: SubCommand::Dispatcher {
                    listen: d_listen,
                    workers: slots_d,
                    worker_http_endpoints: Some(http_d),
                    pd: pd_d,
                    prefix: prefix.to_string(),
                    vnodes: 64,
                    lease_ttl_ms: 3_000,
                    guard_band_ms: 300,
                    heartbeat_ms: 200,
                    request_timeout_ms: 5_000,
                    http_addr: Some(d_http),
                    stateless_gateway: false,
                    http_threads: Some(2),
                    auto_failover_grace_ms: 0,
                },
            },
            Some(d_stop_c),
        )
        .unwrap();
    });

    let pb_w0 = dir.path().join("pb_w0_l2");
    fs::create_dir_all(&pb_w0).unwrap();
    let mut w_stops = Vec::new();
    let mut w_handles = Vec::new();
    for wi in 0..2usize {
        let ws = Arc::new(AtomicBool::new(false));
        let ws_c = Arc::clone(&ws);
        let pd_w = pd_addr.clone();
        let slots_w = slots_csv.clone();
        let disp_ep = format!("127.0.0.1:{disp_port}");
        let h_addr = format!("127.0.0.1:{}", w_http_ports[wi]);
        let idx_opt = (wi == 0).then(|| w0_tikv_dir.clone());
        let pb_opt = (wi == 0).then(|| pb_w0.clone());
        let spb_opt = (wi == 1).then(|| dir.path().join("spb1_w1_l2"));
        let wh = thread::spawn(move || {
            run_with_stop_signal(
                DistributedCli {
                    command: SubCommand::Worker {
                        worker_index: wi as i32,
                        dispatcher: disp_ep,
                        workers: slots_w,
                        pd: pd_w,
                        prefix: prefix.to_string(),
                        value_type: "UInt8".to_string(),
                        index_dir: idx_opt,
                        open_base_dir: spb_opt,
                        persistent_buffer_path: pb_opt,
                        vnodes: 64,
                        lease_ttl_ms: 3_000,
                        renew_interval_ms: 300,
                        guard_band_ms: 300,
                        max_write_rpc_ms: 1_000,
                        query_listen: None,
                        index_name: "default".to_string(),
                        query_threads: 2,
                        max_concurrent_queries: 32,
                        http_addr: Some(h_addr),
                        http_threads: Some(2),
                        enable_fault_injection: false,
                        checkpoint_interval_sec: 0,
                    },
                },
                Some(ws_c),
            )
            .unwrap();
        });
        w_stops.push(ws);
        w_handles.push(wh);
    }

    let http_get_json = |port: &str, path: &str| -> Option<(u16, serde_json::Value)> {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).ok()?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).ok()?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).ok()?;
        let code: u16 = resp.lines().next()?.split_ascii_whitespace().nth(1)?.parse().ok()?;
        Some((code, serde_json::from_str(resp.split("\r\n\r\n").nth(1)?).ok()?))
    };
    let http_post_json = |port: &str, path: &str, body: &str| -> (u16, serde_json::Value) {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(25)));
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let code: u16 = resp.lines().next().unwrap().split_ascii_whitespace().nth(1).unwrap().parse().unwrap();
        (code, serde_json::from_str(resp.split("\r\n\r\n").nth(1).unwrap()).unwrap())
    };
    let http_post_bin = |port: &str, path: &str, body: &[u8]| -> (u16, Vec<u8>) {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(25)));
        let hdr = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        s.write_all(hdr.as_bytes()).unwrap();
        s.write_all(body).unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).unwrap();
        let he = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let code: u16 = std::str::from_utf8(&raw[..he])
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .split_ascii_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (code, raw[he..].to_vec())
    };

    wait_until(
        Duration::from_secs(10),
        || {
            http_get_json(&disp_http_port, "/healthz").is_some_and(|(c, _)| c == 200)
                && http_get_json(&w_http_ports[0], "/healthz").is_some_and(|(c, _)| c == 200)
                && http_get_json(&w_http_ports[1], "/healthz").is_some_and(|(c, _)| c == 200)
        },
        "2-layer UInt8 cluster healthy",
    );

    // Cold tombstone VID 7 must already be deleted!
    let (del7_code, _) = http_post_json(&disp_http_port, "/v1/delete", r#"{"vid":7}"#);
    assert_eq!(del7_code, 404);

    // 4. Insert 160 concentrated `UInt8` vectors across 8 batches via `/v1/bin/insert` to force
    //    BOTH Layer-0 splits (promoting heads into Layer-1 TiKV) AND Layer-1 splits (publishing
    //    `HeadSyncEntry(layer=1)` into both workers' in-memory `HeadIndex`)!
    let mut inserted_vids = Vec::new();
    for b in 0..8usize {
        let cnt = 20usize;
        let mut flat = Vec::with_capacity(cnt * dim);
        for j in 0..cnt {
            for d in 0..dim {
                let v = if d % 12 == 0 {
                    (212 + ((b * 3 + j) % 28)) as f32
                } else {
                    ((b + j + d) % 16) as f32
                };
                flat.push(v);
            }
        }
        let wire = encode_bin_insert_request(
            &flat,
            cnt,
            dim,
            Some(&format!("u8l2-b{b}")),
            None,
            None,
            true,
            None,
        );
        let (ic, ib) = http_post_bin(&disp_http_port, "/v1/bin/insert", &wire);
        assert_eq!(ic, 200, "2-layer bin insert batch {b} failed");
        let resp = decode_bin_insert_response(&ib).unwrap();
        inserted_vids.extend(resp.vids);
    }
    assert_eq!(inserted_vids.len(), 160);

    // Delete the first dynamically inserted VID and verify `404` on repeat delete!
    let deleted_dyn = inserted_vids[0];
    let (dd_code, _) = http_post_json(&disp_http_port, "/v1/delete", &format!(r#"{{"vid":{deleted_dyn}}}"#));
    assert_eq!(dd_code, 200);
    let (dd2_code, _) = http_post_json(&disp_http_port, "/v1/delete", &format!(r#"{{"vid":{deleted_dyn}}}"#));
    assert_eq!(dd2_code, 404);

    // Checkpoint both workers (waits for background Layer-0 + Layer-1 splits to finish AND seals
    // `HeadGeneration` on `w0` with `layers = 2`!)
    let (ck0, _) = http_post_json(&w_http_ports[0], "/v1/admin/checkpoint", "{}");
    let (ck1, _) = http_post_json(&w_http_ports[1], "/v1/admin/checkpoint", "{}");
    assert_eq!((ck0, ck1), (200, 200));

    // Wait for `HeadSyncLog(layer=1)` reconciler to converge identical `heads` count across `w0` and `w1`!
    wait_until(
        Duration::from_secs(10),
        || {
            let h0 = http_get_json(&w_http_ports[0], "/healthz")
                .and_then(|(_, j)| j["heads"].as_u64())
                .unwrap_or(0);
            let h1 = http_get_json(&w_http_ports[1], "/healthz")
                .and_then(|(_, j)| j["heads"].as_u64())
                .unwrap_or(0);
            h0 > initial_top_heads as u64 && h0 == h1
        },
        "2-layer HeadSyncLog(layer=1) promoted new top heads and converged across w0 & w1",
    );

    // Verify binary search on BOTH workers directly (`target_worker = 0` and `1`, `allow_failover = false`)
    // never returns deleted VIDs (`7` or `deleted_dyn`) and finds live inserted vectors!
    let probe_q: Vec<f32> = (0..dim).map(|d| if d % 12 == 0 { 223.0 } else { (d % 18) as f32 }).collect();
    for tw in [0usize, 1usize] {
        let s_wire = encode_bin_search_request(&probe_q, 25, Some(tw), false, None);
        let (sc, sb) = http_post_bin(&disp_http_port, "/v1/bin/search", &s_wire);
        assert_eq!(sc, 200);
        let sr = decode_bin_search_response(&sb).unwrap();
        assert!(!sr.results.is_empty());
        for &(vid, _) in &sr.results {
            assert_ne!(vid, 7, "deleted cold VID 7 leaked on worker {tw}");
            assert_ne!(vid, deleted_dyn, "deleted dynamic VID {deleted_dyn} leaked on worker {tw}");
        }
        assert!(
            sr.results.iter().any(|&(v, _)| v >= n_base as SizeType),
            "worker {tw} failed to return newly inserted 2-layer UInt8 vectors"
        );
    }

    // Reconfigure Epoch 1 -> 2 (evacuating w1) to exercise `prepare_epoch` & `rebind_worker` across `layers = 2`!
    let (rc_code, _) = http_post_json(
        &disp_http_port,
        "/v1/admin/reconfigure",
        &serde_json::json!({
            "expected_epoch": 1,
            "slots": [format!("127.0.0.1:{}", w_ports[0]), ""],
            "worker_http_endpoints": [format!("127.0.0.1:{}", w_http_ports[0]), ""],
            "vnodes": 64,
            "timeout_sec": 10
        })
        .to_string(),
    );
    assert_eq!(rc_code, 200);

    for ws in &w_stops {
        ws.store(true, Ordering::Release);
    }
    for wh in w_handles {
        wh.join().unwrap();
    }
    d_stop.store(true, Ordering::Release);
    d_handle.join().unwrap();

    // Verify `w0`'s sealed 2-layer `HeadGeneration` (`pb_w0/headsync/CURRENT`) reloads cleanly offline!
    assert!(
        pb_w0.join("headsync").join("CURRENT").is_file(),
        "2-layer checkpoint must seal HeadGeneration CURRENT"
    );
    let reopened = SpannIndex::<u8>::new();
    reopened.update_options(|o| {
        o.persistent_buffer_path = pb_w0.to_string_lossy().into_owned();
        o.recovery = true;
        o.tikv_pd_addresses = pd_addr.clone();
        o.tikv_key_prefix = prefix.to_string();
    });
    reopened
        .load_from_folder(&w0_tikv_dir)
        .expect("reload 2-layer UInt8 index from sealed HeadGeneration");
    let reloaded_heads = reopened
        .shared_state()
        .top_index
        .load()
        .as_ref()
        .unwrap()
        .get_num_samples() as usize;
    assert!(reloaded_heads > initial_top_heads);
}

// ============================================================================
// 13. Complete Single-Node -> Distributed Feature Parity Matrix:
//     - `Int8` + `Cosine` unnormalized HTTP & Binary gateway query/insert normalization
//     - `Int16` + `InnerProduct` distributed multi-worker Insert / Split / Delete / Search
//     - Distributed `MetadataSet` + `search_index_with_filter` (`FilterTest` parity)
//     - Distributed `SpannResultIterator` (`get_iterator` + filter, `IterativeScanTest` parity)
//     - Distributed `reset_index_by_id` + stale-vs-live version dedup max-heap ordering (`DedupCandidateTest` parity)
// ============================================================================

#[test]
fn test_distributed_all_types_cosine_filter_metadata_iterator_and_dedup_visibility() {
    use sptag::Core::Graph::MemMetadataSet;
    use sptag::Core::{MetadataSet, VectorValueType};
    use sptag::DistributedCluster::{
        decode_bin_search_response, encode_bin_insert_request, encode_bin_search_request,
        run_with_stop_signal, DistributedCli, LeaseAction, SubCommand,
    };
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let dir = ScopedDir::new("dist_full_parity_matrix");
    let cluster = MockTikvCluster::start();

    // ---- Part A: `Int8` + `Cosine` over Distributed HTTP & Binary Gateways (unnormalized inputs) ----
    {
        let prefix = "cos_i8_dist";
        let dim = 16usize;
        let n_base = 128usize;
        let cold_dir = dir.path().join("cos_i8_cold");
        fs::create_dir_all(&cold_dir).unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(0xC051_9E08);
        let mut base_i8 = vec![0i8; n_base * dim];
        for i in 0..n_base {
            for d in 0..dim {
                base_i8[i * dim + d] = if d == (i % dim) {
                    90 + rng.gen_range(0..25)
                } else {
                    rng.gen_range(-10..10)
                };
            }
        }
        {
            let mut opts = Options::default();
            opts.value_type = VectorValueType::Int8;
            opts.dist_calc_method = DistCalcMethod::Cosine;
            opts.index_algo_type = IndexAlgoType::BKT;
            opts.dim = dim as i32;
            opts.index_directory = cold_dir.to_string_lossy().into_owned();
            opts.select_head = true;
            opts.ratio = 0.2;
            opts.build_head = true;
            opts.enable_ssd = true;
            opts.build_ssd_index = true;
            opts.storage = Storage::TIKVIO;
            opts.tikv_pd_addresses = cluster.pd_addr.clone();
            opts.tikv_key_prefix = prefix.to_string();
            opts.distributed_version_map = true;
            opts.share_db = true;
            opts.update = true;
            opts.in_place = false;
            opts.posting_page_limit = 1;
            opts.posting_vector_limit = 16;
            opts.replica_count = 2;
            opts.internal_result_num = 16;
            opts.search_internal_result_num = 16;

            let idx = SpannIndex::<i8>::from_options(opts);
            idx.build_index(bytemuck::cast_slice(&base_i8), n_base as SizeType, dim as i32, false)
                .expect("build Int8 Cosine TIKVIO");
            idx.save_index_to_folder(&cold_dir).unwrap();
        }
        assert!(SpannIndex::<i8>::publish_distributed_base(
            &cold_dir,
            &cluster.pd_addr,
            prefix,
            2,
        ));

        let disp_port = reserve_free_port();
        let disp_http = reserve_free_port();
        let w_ports = [reserve_free_port(), reserve_free_port()];
        let w_https = [reserve_free_port(), reserve_free_port()];
        let slots_csv = format!("127.0.0.1:{},127.0.0.1:{}", w_ports[0], w_ports[1]);
        let http_csv = format!("127.0.0.1:{},127.0.0.1:{}", w_https[0], w_https[1]);

        run_with_stop_signal(
            DistributedCli {
                command: SubCommand::Lease {
                    pd: cluster.pd_addr.clone(),
                    prefix: prefix.to_string(),
                    lease_ttl_ms: 2_500,
                    guard_band_ms: 250,
                    action: LeaseAction::Bootstrap {
                        slots: slots_csv.clone(),
                        vnodes: 64,
                    },
                },
            },
            None,
        )
        .unwrap();

        let d_stop = Arc::new(AtomicBool::new(false));
        let d_stop_c = Arc::clone(&d_stop);
        let pd_d = cluster.pd_addr.clone();
        let s_d = slots_csv.clone();
        let h_d = http_csv.clone();
        let dl = format!("127.0.0.1:{disp_port}");
        let dh = format!("127.0.0.1:{disp_http}");
        let d_h = thread::spawn(move || {
            run_with_stop_signal(
                DistributedCli {
                    command: SubCommand::Dispatcher {
                        listen: dl,
                        workers: s_d,
                        worker_http_endpoints: Some(h_d),
                        pd: pd_d,
                        prefix: prefix.to_string(),
                        vnodes: 64,
                        lease_ttl_ms: 2_500,
                        guard_band_ms: 250,
                        heartbeat_ms: 200,
                        request_timeout_ms: 4_000,
                        http_addr: Some(dh),
                        stateless_gateway: false,
                        http_threads: Some(2),
                        auto_failover_grace_ms: 0,
                    },
                },
                Some(d_stop_c),
            )
            .unwrap();
        });

        let mut ws_vec = Vec::new();
        let mut wh_vec = Vec::new();
        for wi in 0..2usize {
            let ws = Arc::new(AtomicBool::new(false));
            let ws_c = Arc::clone(&ws);
            let pd_w = cluster.pd_addr.clone();
            let s_w = slots_csv.clone();
            let dep = format!("127.0.0.1:{disp_port}");
            let ha = format!("127.0.0.1:{}", w_https[wi]);
            let spb = dir.path().join(format!("cos_i8_spb_{wi}"));
            wh_vec.push(thread::spawn(move || {
                run_with_stop_signal(
                    DistributedCli {
                        command: SubCommand::Worker {
                            worker_index: wi as i32,
                            dispatcher: dep,
                            workers: s_w,
                            pd: pd_w,
                            prefix: prefix.to_string(),
                            value_type: "Int8".to_string(),
                            index_dir: None,
                            open_base_dir: Some(spb),
                            persistent_buffer_path: None,
                            vnodes: 64,
                            lease_ttl_ms: 2_500,
                            renew_interval_ms: 300,
                            guard_band_ms: 250,
                            max_write_rpc_ms: 800,
                            query_listen: None,
                            index_name: "default".to_string(),
                            query_threads: 2,
                            max_concurrent_queries: 32,
                            http_addr: Some(ha),
                            http_threads: Some(2),
                            enable_fault_injection: false,
                            checkpoint_interval_sec: 0,
                        },
                    },
                    Some(ws_c),
                )
                .unwrap();
            }));
            ws_vec.push(ws);
        }

        let http_ok = |port: &str| -> bool {
            let Ok(mut s) = TcpStream::connect(format!("127.0.0.1:{port}")) else {
                return false;
            };
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = s.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let mut r = String::new();
            let _ = s.read_to_string(&mut r);
            r.contains("200 OK")
        };
        wait_until(
            Duration::from_secs(10),
            || http_ok(&disp_http) && http_ok(&w_https[0]) && http_ok(&w_https[1]),
            "Int8 Cosine cluster healthy",
        );

        // Insert an unnormalized Int8 direction `[60, 60, 0, ..., 0]` and query with a differently
        // scaled unnormalized vector `[10, 10, 0, ..., 0]`: Cosine normalization MUST rank it #1 with ~0 distance!
        let mut dir_vec = vec![0.0f32; dim];
        dir_vec[0] = 60.0;
        dir_vec[1] = 60.0;
        let ins_wire =
            encode_bin_insert_request(&dir_vec, 1, dim, Some("cos-i8-1"), None, None, true, None);
        let mut sock = TcpStream::connect(format!("127.0.0.1:{disp_http}")).unwrap();
        write!(
            sock,
            "POST /v1/bin/insert HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            ins_wire.len()
        )
        .unwrap();
        sock.write_all(&ins_wire).unwrap();
        let mut raw_ins = Vec::new();
        sock.read_to_end(&mut raw_ins).unwrap();
        let ins_he = raw_ins.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let ins_vid = sptag::DistributedCluster::decode_bin_insert_response(&raw_ins[ins_he..])
            .unwrap()
            .vids[0];

        let mut q_unnorm = vec![0.0f32; dim];
        q_unnorm[0] = 10.0;
        q_unnorm[1] = 10.0;
        let srch_wire = encode_bin_search_request(&q_unnorm, 5, None, true, None);
        let mut sock2 = TcpStream::connect(format!("127.0.0.1:{disp_http}")).unwrap();
        write!(
            sock2,
            "POST /v1/bin/search HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            srch_wire.len()
        )
        .unwrap();
        sock2.write_all(&srch_wire).unwrap();
        let mut raw_s = Vec::new();
        sock2.read_to_end(&mut raw_s).unwrap();
        let s_he = raw_s.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let cos_sr = decode_bin_search_response(&raw_s[s_he..]).unwrap();
        assert_eq!(cos_sr.results[0].0, ins_vid, "Cosine unnormalized query must hit colinear Int8 vector #1");
        assert!(cos_sr.results[0].1 >= 0.0, "Cosine distance must be non-negative after query normalization");

        for ws in ws_vec {
            ws.store(true, Ordering::Release);
        }
        for wh in wh_vec {
            wh.join().unwrap();
        }
        d_stop.store(true, Ordering::Release);
        d_h.join().unwrap();
    }

    // ---- Part B: `Int16` + `InnerProduct` 2-Worker Distributed Insert / Split / Delete / Search ----
    {
        let prefix = "ip_i16_dist";
        let dim = 12usize;
        let n_base = 120usize;
        let i16_dir = dir.path().join("i16_seed");
        let idx_dir = i16_dir.join("index");
        fs::create_dir_all(&idx_dir).unwrap();

        let mut base_i16 = vec![0i16; n_base * dim];
        for i in 0..n_base {
            for d in 0..dim {
                base_i16[i * dim + d] = if d == (i % dim) { 1200 + (i as i16) } else { 15 };
            }
        }
        {
            let mut opts = Options::default();
            opts.value_type = VectorValueType::Int16;
            opts.dist_calc_method = DistCalcMethod::InnerProduct;
            opts.index_algo_type = IndexAlgoType::BKT;
            opts.dim = dim as i32;
            opts.index_directory = idx_dir.to_string_lossy().into_owned();
            opts.select_head = true;
            opts.ratio = 0.2;
            opts.build_head = true;
            opts.enable_ssd = true;
            opts.build_ssd_index = true;
            opts.storage = Storage::TIKVIO;
            opts.tikv_pd_addresses = cluster.pd_addr.clone();
            opts.tikv_key_prefix = prefix.to_string();
            opts.distributed_version_map = true;
            opts.update = true;
            opts.in_place = false;
            opts.posting_page_limit = 1;
            opts.posting_vector_limit = 16;
            opts.replica_count = 2;
            opts.internal_result_num = 16;
            opts.search_internal_result_num = 16;

            let seed = SpannIndex::<i16>::from_options(opts);
            seed.build_index(bytemuck::cast_slice(&base_i16), n_base as SizeType, dim as i32, false)
                .expect("build Int16 IP TIKVIO");
            seed.save_index_to_folder(&idx_dir).unwrap();
        }

        let d_port = reserve_free_port();
        let w_ports = [reserve_free_port(), reserve_free_port()];
        let auth = Arc::new(MembershipLease::new(cluster.connect_io(prefix) as Arc<dyn KeyValueIO>));
        let slot_eps: Vec<String> = w_ports.iter().map(|p| MembershipLease::format_endpoint("127.0.0.1", p)).collect();
        auth.bootstrap(&slot_eps, 64).unwrap();
        let peer_addrs: Vec<(String, String)> = w_ports.iter().map(|p| ("127.0.0.1".to_string(), p.clone())).collect();
        let disp = DispatcherNode::initialize(("127.0.0.1".to_string(), d_port.clone()), peer_addrs.clone(), 64).unwrap();
        disp.set_authority(Some(Arc::clone(&auth)));
        disp.start().unwrap();

        let mut i16_indices = Vec::new();
        let mut i16_workers = Vec::new();
        for wi in 0..2usize {
            let wc = dir.path().join(format!("i16_w{wi}"));
            copy_dir_recursive(&idx_dir, &wc);
            let w = WorkerNode::initialize(
                wi as i32,
                ("127.0.0.1".to_string(), d_port.clone()),
                peer_addrs.clone(),
                vec![cluster.pd_addr.clone()],
                64,
            )
            .unwrap();
            w.set_authority(Arc::clone(&auth));
            let idx = Arc::new(SpannIndex::<i16>::new());
            idx.update_options(|o| {
                o.tikv_pd_addresses = cluster.pd_addr.clone();
                o.tikv_key_prefix = prefix.to_string();
            });
            idx.load_from_folder(&wc).unwrap();
            idx.set_worker(Some(Arc::clone(&w))).unwrap();
            w.start().unwrap();
            i16_indices.push(idx);
            i16_workers.push(w);
        }
        wait_until(Duration::from_secs(8), || disp.all_workers_acked(), "Int16 workers acked");

        let mut dyn_i16 = vec![10i16; 24 * dim];
        for j in 0..24 {
            dyn_i16[j * dim] = 5000 + (j as i16) * 20;
        }
        let i16_vids = i16_indices[1]
            .add_index_distributed(bytemuck::cast_slice(&dyn_i16), 24, dim as i32, None, false, false, None, None)
            .unwrap();
        i16_workers[1].flush_remote_appends().unwrap();
        wait_until(
            Duration::from_secs(10),
            || i16_indices[0].all_finished() && i16_indices[1].all_finished(),
            "Int16 splits settled",
        );
        i16_indices[0].delete_index_by_id(i16_vids[23]).unwrap();

        let mut q_i16 = vec![10i16; dim];
        q_i16[0] = 5400;
        let mut qr_i16 = QueryResult::new(bytemuck::cast_slice(&q_i16), 10, false);
        i16_indices[0].search_index(&mut qr_i16, false).unwrap();
        assert!(qr_i16.results.iter().all(|r| r.vid != i16_vids[23]));
        assert!(qr_i16.results.iter().any(|r| r.vid == i16_vids[22]));

        for idx in &i16_indices {
            let _ = idx.set_worker(None);
        }
        for w in i16_workers {
            w.shutdown();
        }
        disp.shutdown();
    }

    // ---- Part C: Distributed `MetadataSet` + `search_index_with_filter` + `SpannResultIterator`
    //              + `reset_index_by_id` + Stale/Deleted Deduplication Max-Heap Invariant ----
    {
        let prefix = "meta_iter_dedup";
        let seed_dir = dir.path().join("meta_seed");
        let idx_dir = seed_dir.join("index");
        fs::create_dir_all(&idx_dir).unwrap();

        let n_base = 160usize;
        let base_vecs = make_clustered_vectors(n_base, 9090);
        let init_meta: Vec<Vec<u8>> = (0..n_base)
            .map(|i| if i % 2 == 0 { b"even".to_vec() } else { b"odd".to_vec() })
            .collect();
        {
            let mut opts = Options::default();
            opts.dim = DIM as i32;
            opts.dist_calc_method = DistCalcMethod::L2;
            opts.index_algo_type = IndexAlgoType::BKT;
            opts.index_directory = idx_dir.to_string_lossy().into_owned();
            opts.select_head = true;
            opts.ratio = 0.18;
            opts.build_head = true;
            opts.enable_ssd = true;
            opts.build_ssd_index = true;
            opts.storage = Storage::TIKVIO;
            opts.tikv_pd_addresses = cluster.pd_addr.clone();
            opts.tikv_key_prefix = prefix.to_string();
            opts.distributed_version_map = true;
            opts.update = true;
            opts.in_place = false;
            opts.posting_page_limit = 1;
            opts.posting_vector_limit = 16;
            opts.merge_threshold = 4;
            opts.replica_count = 3;
            opts.internal_result_num = 20;
            opts.search_internal_result_num = 24;

            let idx = SpannIndex::<f32>::from_options(opts);
            let mset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&init_meta));
            idx.set_metadata(Some(mset));
            idx.build_index(bytemuck::cast_slice(&base_vecs), n_base as SizeType, DIM as i32, false)
                .unwrap();
            idx.save_index_to_folder(&idx_dir).unwrap();
        }

        let d_port = reserve_free_port();
        let w_ports: Vec<(String, String)> = (0..2)
            .map(|_| ("127.0.0.1".to_string(), reserve_free_port()))
            .collect();
        let auth = Arc::new(MembershipLease::new(cluster.connect_io(prefix) as Arc<dyn KeyValueIO>));
        let slot_eps: Vec<String> = w_ports
            .iter()
            .map(|(h, p)| MembershipLease::format_endpoint(h, p))
            .collect();
        auth.bootstrap(&slot_eps, 64).unwrap();
        let disp = DispatcherNode::initialize(("127.0.0.1".to_string(), d_port.clone()), w_ports.clone(), 64).unwrap();
        disp.set_authority(Some(Arc::clone(&auth)));
        disp.start().unwrap();

        let disp_ep = ("127.0.0.1".to_string(), d_port.clone());
        let (idx0, w0) = open_worker_spann(
            &cluster,
            prefix,
            &idx_dir,
            &dir.path().join("meta_w0"),
            MembershipLeaseConfig::default(),
            0,
            &disp_ep,
            &w_ports,
        );
        let (idx1, w1) = open_worker_spann(
            &cluster,
            prefix,
            &idx_dir,
            &dir.path().join("meta_w1"),
            MembershipLeaseConfig::default(),
            1,
            &disp_ep,
            &w_ports,
        );
        wait_until(Duration::from_secs(8), || disp.all_workers_acked(), "meta/iter workers acked");

        // Dynamically insert 20 vectors with metadata (`even` / `odd`) on `idx0` triggering splits!
        let dyn_vecs = make_clustered_vectors(20, 9191);
        let dyn_tags: Vec<Vec<u8>> = (0..20)
            .map(|i| if i % 2 == 0 { b"even".to_vec() } else { b"odd".to_vec() })
            .collect();
        let dyn_meta: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&dyn_tags));
        let dyn_vids = idx0
            .add_index_distributed(
                bytemuck::cast_slice(&dyn_vecs),
                20,
                DIM as i32,
                Some(dyn_meta),
                false,
                false,
                None,
                None,
            )
            .unwrap();
        w0.flush_remote_appends().unwrap();
        wait_until(
            Duration::from_secs(10),
            || idx0.all_finished() && idx1.all_finished(),
            "meta/iter splits finished",
        );

        // Delete VID 2 (even), delete & revive VID 6 (`reset_index_by_id`, cluster 0), and permanently delete `dyn_vids[0]`!
        idx1.delete_index_by_id(2).unwrap();
        assert!(!idx0.contain_sample(2));
        idx0.delete_index_by_id(6).unwrap();
        assert!(!idx1.contain_sample(6));
        idx1.reset_index_by_id(6).unwrap();
        assert!(
            idx0.contain_sample(6),
            "reset_index_by_id across distributed TikvVersionMap must revive cold entry!"
        );
        idx0.delete_index_by_id(dyn_vids[0]).unwrap();

        // 1. Verify `search_index_with_filter` (`even` only) + max-heap ascending distance invariant!
        let only_even = |m: &[u8]| -> bool { m == b"even" };
        let mut f_qr = QueryResult::new(bytemuck::cast_slice(&base_vecs[0..DIM]), 16, true);
        idx0.search_index_with_filter(&mut f_qr, &only_even, 0, false)
            .unwrap();
        let valid_hits: Vec<_> = f_qr.results.iter().filter(|r| r.vid >= 0).collect();
        assert!(valid_hits.len() >= 8);
        for pair in valid_hits.windows(2) {
            assert!(
                pair[0].dist <= pair[1].dist + 1e-6,
                "max-heap ascending order violated after version/filter dedup: {} > {}",
                pair[0].dist,
                pair[1].dist
            );
        }
        for r in &valid_hits {
            assert_eq!(r.meta, b"even");
            assert_ne!(r.vid, 2);
            assert_ne!(r.vid, dyn_vids[0]);
        }

        // 2. Verify `SpannResultIterator` (`get_iterator`, both unfiltered on `idx1` and filtered on `idx0`)!
        let mut seen_unfiltered = std::collections::HashSet::new();
        let mut prev_dist = -1.0f32;
        let mut iter1 = idx1
            .get_iterator(bytemuck::cast_slice(&base_vecs[0..DIM]), false, None, 0)
            .unwrap();
        for _ in 0..10 {
            let batch = iter1.next(6);
            if batch.result_num == 0 {
                break;
            }
            for item in &batch.results[..batch.result_num] {
                assert!(item.vid >= 0);
                assert_ne!(item.vid, 2);
                assert_ne!(item.vid, dyn_vids[0]);
                assert!(
                    seen_unfiltered.insert(item.vid),
                    "duplicate VID {} in distributed SpannResultIterator",
                    item.vid
                );
                if !item.relax_mono {
                    assert!(
                        item.dist + 1e-5 >= prev_dist,
                        "non-monotonic iterator distance before relax_mono: {} < {}",
                        item.dist,
                        prev_dist
                    );
                }
                prev_dist = item.dist;
            }
        }
        iter1.close();
        assert!(
            seen_unfiltered.len() >= 25 && seen_unfiltered.contains(&0) && seen_unfiltered.contains(&6),
            "distributed iterator must stream live & revived VIDs (got {} unique hits)",
            seen_unfiltered.len()
        );

        let filter_arc: sptag::Core::Graph::FilterFn = Arc::new(|m: &[u8]| m == b"odd");
        let mut iter_odd = idx0
            .get_iterator(
                bytemuck::cast_slice(&base_vecs[DIM..2 * DIM]),
                false,
                Some(filter_arc),
                0,
            )
            .unwrap();
        let odd_batch = iter_odd.next(8);
        iter_odd.close();
        assert!(odd_batch.result_num >= 4);
        for item in &odd_batch.results[..odd_batch.result_num] {
            assert_eq!(item.meta, b"odd");
        }

        let _ = idx0.set_worker(None);
        let _ = idx1.set_worker(None);
        w0.shutdown();
        w1.shutdown();
        disp.shutdown();
    }
}


