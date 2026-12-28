//! Standalone `kvproto`-compatible PD + TiKV RawKV gRPC server (`distributed kv-server`)
//! with optional local disk snapshot persistence and HTTP fault-injection control API.
//!
//! Enables hermetic, reproducible multi-container distributed clusters (`kv-store`, `dispatcher`,
//! `worker-0..N`) speaking 100% real `tonic` PD/TiKV gRPC wire protocol over Docker bridge networks,
//! with controllable storage/quorum/region-busy fault injection (`POST /v1/fault/configure`).

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::net::SocketAddr;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

use crate::Core::SPANN::kvproto::{
    errorpb, kvrpcpb, metapb,
    pdpb::{
        self,
        pd_server::{Pd, PdServer},
    },
    tikvpb::tikv_server::{Tikv, TikvServer},
};

const CLUSTER_ID: u64 = 8_812_345_678_901_234;
const SNAPSHOT_MAGIC: &[u8; 4] = b"SPKV";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvFaultConfig {
    #[serde(default)]
    pub pd_quorum_lost: bool,
    #[serde(default)]
    pub fail_all_reads: bool,
    #[serde(default)]
    pub fail_all_writes: bool,
    #[serde(default)]
    pub server_is_busy_count: u64,
    #[serde(default)]
    pub delay_ms: u64,
    #[serde(default)]
    pub fail_get_substring: Option<String>,
    #[serde(default)]
    pub fail_put_substring: Option<String>,
    #[serde(default)]
    pub fail_cas_substring: Option<String>,
    #[serde(default)]
    pub fail_delete_substring: Option<String>,
    #[serde(default)]
    pub lost_cas_reply_once_substring: Option<String>,
    #[serde(default)]
    pub lost_delete_reply_once_substring: Option<String>,
}

#[derive(Debug, Clone)]
pub struct KvServerConfig {
    pub pd_listen: String,
    pub tikv_listen: String,
    pub advertise_pd: Option<String>,
    pub advertise_tikv: Option<String>,
    pub http_listen: Option<String>,
    pub data_dir: Option<PathBuf>,
}

pub struct SharedKvState {
    advertise_pd: RwLock<String>,
    advertise_tikv: RwLock<String>,
    kv: RwLock<BTreeMap<Vec<u8>, Vec<u8>>>,
    regions: RwLock<Vec<metapb::Region>>,
    next_region_id: AtomicU64,
    data_dir: Option<PathBuf>,
    pd_quorum_lost: AtomicBool,
    fail_all_reads: AtomicBool,
    fail_all_writes: AtomicBool,
    server_is_busy_remaining: AtomicU64,
    delay_ms: AtomicU64,
    fail_get_substring: RwLock<Option<Vec<u8>>>,
    fail_put_substring: RwLock<Option<Vec<u8>>>,
    fail_cas_substring: RwLock<Option<Vec<u8>>>,
    fail_delete_substring: RwLock<Option<Vec<u8>>>,
    lost_cas_reply_once: RwLock<Option<Vec<u8>>>,
    lost_delete_reply_once: RwLock<Option<Vec<u8>>>,
    total_gets: AtomicU64,
    total_puts: AtomicU64,
    total_cas: AtomicU64,
    total_deletes: AtomicU64,
    injected_faults: AtomicU64,
}

impl SharedKvState {
    fn new(advertise_pd: String, advertise_tikv: String, data_dir: Option<PathBuf>) -> Arc<Self> {
        let mut initial_kv = BTreeMap::new();
        if let Some(ref dir) = data_dir {
            let snap = dir.join("kv.snap");
            if snap.is_file() {
                if let Some(loaded) = Self::load_snapshot(&snap) {
                    initial_kv = loaded;
                }
            }
        }
        Arc::new(Self {
            advertise_pd: RwLock::new(advertise_pd),
            advertise_tikv: RwLock::new(advertise_tikv),
            kv: RwLock::new(initial_kv),
            regions: RwLock::new(vec![Self::region_meta()]),
            next_region_id: AtomicU64::new(2),
            data_dir,
            pd_quorum_lost: AtomicBool::new(false),
            fail_all_reads: AtomicBool::new(false),
            fail_all_writes: AtomicBool::new(false),
            server_is_busy_remaining: AtomicU64::new(0),
            delay_ms: AtomicU64::new(0),
            fail_get_substring: RwLock::new(None),
            fail_put_substring: RwLock::new(None),
            fail_cas_substring: RwLock::new(None),
            fail_delete_substring: RwLock::new(None),
            lost_cas_reply_once: RwLock::new(None),
            lost_delete_reply_once: RwLock::new(None),
            total_gets: AtomicU64::new(0),
            total_puts: AtomicU64::new(0),
            total_cas: AtomicU64::new(0),
            total_deletes: AtomicU64::new(0),
            injected_faults: AtomicU64::new(0),
        })
    }

    fn load_snapshot(path: &Path) -> Option<BTreeMap<Vec<u8>, Vec<u8>>> {
        let mut r = BufReader::new(File::open(path).ok()?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).ok()?;
        if &magic != SNAPSHOT_MAGIC {
            return None;
        }
        let count = r.read_u64::<LittleEndian>().ok()? as usize;
        let mut map = BTreeMap::new();
        for _ in 0..count {
            let klen = r.read_u32::<LittleEndian>().ok()? as usize;
            let mut k = vec![0u8; klen];
            r.read_exact(&mut k).ok()?;
            let vlen = r.read_u32::<LittleEndian>().ok()? as usize;
            let mut v = vec![0u8; vlen];
            r.read_exact(&mut v).ok()?;
            map.insert(k, v);
        }
        Some(map)
    }

    pub fn flush_snapshot(&self) -> Result<(), String> {
        let Some(ref dir) = self.data_dir else {
            return Ok(());
        };
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let tmp = dir.join("kv.snap.tmp");
        let dst = dir.join("kv.snap");
        {
            let g = self.kv.read();
            let mut w = BufWriter::new(File::create(&tmp).map_err(|e| e.to_string())?);
            w.write_all(SNAPSHOT_MAGIC).map_err(|e| e.to_string())?;
            w.write_u64::<LittleEndian>(g.len() as u64)
                .map_err(|e| e.to_string())?;
            for (k, v) in g.iter() {
                w.write_u32::<LittleEndian>(k.len() as u32)
                    .map_err(|e| e.to_string())?;
                w.write_all(k).map_err(|e| e.to_string())?;
                w.write_u32::<LittleEndian>(v.len() as u32)
                    .map_err(|e| e.to_string())?;
                w.write_all(v).map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
            let _ = w.get_ref().sync_all();
        }
        fs::rename(&tmp, &dst).map_err(|e| e.to_string())
    }

    pub fn apply_fault_config(&self, cfg: KvFaultConfig) {
        self.pd_quorum_lost
            .store(cfg.pd_quorum_lost, Ordering::Release);
        self.fail_all_reads
            .store(cfg.fail_all_reads, Ordering::Release);
        self.fail_all_writes
            .store(cfg.fail_all_writes, Ordering::Release);
        self.server_is_busy_remaining
            .store(cfg.server_is_busy_count, Ordering::Release);
        self.delay_ms.store(cfg.delay_ms, Ordering::Release);
        *self.fail_get_substring.write() = cfg.fail_get_substring.map(|s| s.into_bytes());
        *self.fail_put_substring.write() = cfg.fail_put_substring.map(|s| s.into_bytes());
        *self.fail_cas_substring.write() = cfg.fail_cas_substring.map(|s| s.into_bytes());
        *self.fail_delete_substring.write() = cfg.fail_delete_substring.map(|s| s.into_bytes());
        *self.lost_cas_reply_once.write() =
            cfg.lost_cas_reply_once_substring.map(|s| s.into_bytes());
        *self.lost_delete_reply_once.write() =
            cfg.lost_delete_reply_once_substring.map(|s| s.into_bytes());
    }

    pub fn clear_faults(&self) {
        self.apply_fault_config(KvFaultConfig::default());
    }

    pub fn stats_json(&self) -> serde_json::Value {
        serde_json::json!({
            "role": "kv-server",
            "keys": self.kv.read().len(),
            "pd_addr": *self.advertise_pd.read(),
            "tikv_addr": *self.advertise_tikv.read(),
            "pd_quorum_lost": self.pd_quorum_lost.load(Ordering::Acquire),
            "fail_all_reads": self.fail_all_reads.load(Ordering::Acquire),
            "fail_all_writes": self.fail_all_writes.load(Ordering::Acquire),
            "server_is_busy_remaining": self.server_is_busy_remaining.load(Ordering::Acquire),
            "delay_ms": self.delay_ms.load(Ordering::Acquire),
            "total_gets": self.total_gets.load(Ordering::Relaxed),
            "total_puts": self.total_puts.load(Ordering::Relaxed),
            "total_cas": self.total_cas.load(Ordering::Relaxed),
            "total_deletes": self.total_deletes.load(Ordering::Relaxed),
            "injected_faults": self.injected_faults.load(Ordering::Relaxed),
        })
    }

    async fn maybe_delay(&self) {
        let ms = self.delay_ms.load(Ordering::Acquire);
        if ms > 0 {
            tokio::time::sleep(Duration::from_millis(ms)).await;
        }
    }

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
    fn region_for_key(&self, key: &[u8]) -> metapb::Region {
        let g = self.regions.read();
        for r in g.iter() {
            let ge_start = r.start_key.is_empty() || key >= r.start_key.as_slice();
            let lt_end = r.end_key.is_empty() || key < r.end_key.as_slice();
            if ge_start && lt_end {
                return r.clone();
            }
        }
        Self::region_meta()
    }
}

struct PdService {
    state: Arc<SharedKvState>,
}

#[tonic::async_trait]
impl Pd for PdService {
    async fn get_members(
        &self,
        _req: Request<pdpb::GetMembersRequest>,
    ) -> Result<Response<pdpb::GetMembersResponse>, Status> {
        self.state.maybe_delay().await;
        if self.state.pd_quorum_lost.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated PD quorum loss"));
        }
        let addr = format!("http://{}", self.state.advertise_pd.read());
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
        req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        self.state.maybe_delay().await;
        if self.state.pd_quorum_lost.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated PD quorum loss"));
        }
        let inner = req.into_inner();
        let region = self.state.region_for_key(&inner.region_key);
        Ok(Response::new(pdpb::GetRegionResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            region: Some(region),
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
        self.state.maybe_delay().await;
        if self.state.pd_quorum_lost.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated PD quorum loss"));
        }
        Ok(Response::new(pdpb::GetRegionResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            region: Some(SharedKvState::region_meta()),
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
        self.state.maybe_delay().await;
        if self.state.pd_quorum_lost.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated PD quorum loss"));
        }
        Ok(Response::new(pdpb::GetStoreResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: CLUSTER_ID,
                error: None,
            }),
            store: Some(metapb::Store {
                id: 1,
                address: self.state.advertise_tikv.read().clone(),
                state: 0,
                ..Default::default()
            }),
        }))
    }
}

#[derive(Clone)]
struct TikvService {
    state: Arc<SharedKvState>,
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[tonic::async_trait]
impl Tikv for TikvService {
    async fn raw_get(
        &self,
        req: Request<kvrpcpb::RawGetRequest>,
    ) -> Result<Response<kvrpcpb::RawGetResponse>, Status> {
        self.state.maybe_delay().await;
        self.state.total_gets.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_reads.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated store read outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_get_substring.read() {
            if contains_subslice(&inner.key, pat) {
                self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                return Err(Status::unavailable("simulated key get failure"));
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
        self.state.maybe_delay().await;
        self.state.total_gets.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_reads.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated store read outage"));
        }
        let mut cur_busy = self.state.server_is_busy_remaining.load(Ordering::Acquire);
        while cur_busy > 0 {
            match self.state.server_is_busy_remaining.compare_exchange_weak(
                cur_busy,
                cur_busy - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                    return Ok(Response::new(kvrpcpb::RawBatchGetResponse {
                        region_error: Some(errorpb::Error {
                            message: "server is busy".to_string(),
                            server_is_busy: Some(errorpb::ServerIsBusy {
                                reason: "injected server_is_busy".to_string(),
                                backoff_ms: 5,
                            }),
                            ..Default::default()
                        }),
                        pairs: Vec::new(),
                    }));
                }
                Err(actual) => cur_busy = actual,
            }
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_get_substring.read() {
            for k in &inner.keys {
                if contains_subslice(k, pat) {
                    self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                    return Err(Status::unavailable("simulated batch_get failure"));
                }
            }
        }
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
        self.state.maybe_delay().await;
        self.state.total_puts.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_put_substring.read() {
            if contains_subslice(&inner.key, pat) {
                self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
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
        self.state.maybe_delay().await;
        self.state.total_puts.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_put_substring.read() {
            for p in &inner.pairs {
                if contains_subslice(&p.key, pat) {
                    self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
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
        self.state.maybe_delay().await;
        self.state.total_deletes.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_delete_substring.read() {
            if contains_subslice(&inner.key, pat) {
                self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                return Err(Status::unavailable("simulated delete failure"));
            }
        }
        self.state.kv.write().remove(&inner.key);
        let mut lost = self.state.lost_delete_reply_once.write();
        if let Some(ref pat) = *lost {
            if contains_subslice(&inner.key, pat) {
                *lost = None;
                self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                return Err(Status::unavailable("simulated lost delete reply after commit"));
            }
        }
        Ok(Response::new(kvrpcpb::RawDeleteResponse::default()))
    }

    async fn raw_batch_delete(
        &self,
        req: Request<kvrpcpb::RawBatchDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchDeleteResponse>, Status> {
        self.state.maybe_delay().await;
        self.state.total_deletes.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_delete_substring.read() {
            for k in &inner.keys {
                if contains_subslice(k, pat) {
                    self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                    return Err(Status::unavailable("simulated batch_delete failure"));
                }
            }
        }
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
        self.state.maybe_delay().await;
        self.state.total_deletes.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated write quorum outage"));
        }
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
        self.state.maybe_delay().await;
        self.state.total_gets.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_reads.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated store read outage"));
        }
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
        self.state.maybe_delay().await;
        self.state.total_cas.fetch_add(1, Ordering::Relaxed);
        if self.state.fail_all_writes.load(Ordering::Acquire) {
            self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
            return Err(Status::unavailable("simulated write quorum outage"));
        }
        let inner = req.into_inner();
        if let Some(ref pat) = *self.state.fail_cas_substring.read() {
            if contains_subslice(&inner.key, pat) {
                self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                return Err(Status::unavailable("simulated cas failure"));
            }
        }
        let (matched, prev_not_exist, prev_val) = {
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
                g.insert(inner.key.clone(), inner.value);
            }
            (matched, prev_not_exist, prev_val)
        };

        if matched {
            let mut lost = self.state.lost_cas_reply_once.write();
            if let Some(ref pat) = *lost {
                if contains_subslice(&inner.key, pat) {
                    *lost = None;
                    self.state.injected_faults.fetch_add(1, Ordering::Relaxed);
                    return Err(Status::unavailable("simulated lost CAS reply after commit"));
                }
            }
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
        Err(Status::unimplemented("raw_coprocessor not supported"))
    }

    async fn split_region(
        &self,
        req: Request<kvrpcpb::SplitRegionRequest>,
    ) -> Result<Response<kvrpcpb::SplitRegionResponse>, Status> {
        self.state.maybe_delay().await;
        let inner = req.into_inner();
        let mut keys = inner.split_keys;
        if keys.is_empty() && !inner.split_key.is_empty() {
            keys.push(inner.split_key);
        }
        keys.retain(|k| !k.is_empty());
        keys.sort_unstable();
        keys.dedup();
        if keys.is_empty() {
            return Ok(Response::new(kvrpcpb::SplitRegionResponse::default()));
        }

        let mut g = self.state.regions.write();
        let mut created = Vec::new();
        for sk in keys {
            let Some(pos) = g.iter().position(|r| {
                (r.start_key.is_empty() || sk.as_slice() > r.start_key.as_slice())
                    && (r.end_key.is_empty() || sk.as_slice() < r.end_key.as_slice())
            }) else {
                continue;
            };
            let orig = g[pos].clone();
            let next_ver = orig
                .region_epoch
                .as_ref()
                .map_or(1, |e| e.version.saturating_add(1));
            let left = metapb::Region {
                id: self.state.next_region_id.fetch_add(1, Ordering::Relaxed),
                start_key: orig.start_key.clone(),
                end_key: sk.clone(),
                region_epoch: Some(metapb::RegionEpoch {
                    conf_ver: 1,
                    version: next_ver,
                }),
                peers: orig.peers.clone(),
                ..Default::default()
            };
            let right = metapb::Region {
                id: orig.id,
                start_key: sk,
                end_key: orig.end_key,
                region_epoch: Some(metapb::RegionEpoch {
                    conf_ver: 1,
                    version: next_ver,
                }),
                peers: orig.peers,
                ..Default::default()
            };
            g[pos] = left.clone();
            g.insert(pos + 1, right.clone());
            created = vec![left, right];
        }
        let regions_snap = if created.is_empty() {
            g.clone()
        } else {
            g.clone()
        };
        Ok(Response::new(kvrpcpb::SplitRegionResponse {
            region_error: None,
            left: created.first().cloned(),
            right: created.get(1).cloned(),
            regions: regions_snap,
        }))
    }

    type BatchCommandsStream = tokio_stream::wrappers::UnboundedReceiverStream<
        Result<crate::Core::SPANN::kvproto::tikvpb::BatchCommandsResponse, Status>,
    >;

    async fn batch_commands(
        &self,
        req: Request<tonic::Streaming<crate::Core::SPANN::kvproto::tikvpb::BatchCommandsRequest>>,
    ) -> Result<Response<Self::BatchCommandsStream>, Status> {
        use crate::Core::SPANN::kvproto::tikvpb::{
            batch_commands_request::request::Cmd as ReqCmd,
            batch_commands_response::{response::Cmd as RespCmd, Response as SubResp},
            BatchCommandsEmptyResponse, BatchCommandsResponse,
        };
        let mut stream = req.into_inner();
        let svc = self.clone();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok(Some(batch_req)) = stream.message().await {
                let mut responses = Vec::with_capacity(batch_req.requests.len());
                let mut out_ids = Vec::with_capacity(batch_req.request_ids.len());
                for (sub_req, req_id) in batch_req
                    .requests
                    .into_iter()
                    .zip(batch_req.request_ids.into_iter())
                {
                    let resp_cmd = match sub_req.cmd {
                        Some(ReqCmd::RawGet(r)) => match svc.raw_get(Request::new(r)).await {
                            Ok(v) => Some(RespCmd::RawGet(v.into_inner())),
                            Err(st) => {
                                let _ = tx.send(Err(st));
                                return;
                            }
                        },
                        Some(ReqCmd::RawBatchGet(r)) => {
                            match svc.raw_batch_get(Request::new(r)).await {
                                Ok(v) => Some(RespCmd::RawBatchGet(v.into_inner())),
                                Err(st) => {
                                    let _ = tx.send(Err(st));
                                    return;
                                }
                            }
                        }
                        Some(ReqCmd::RawPut(r)) => match svc.raw_put(Request::new(r)).await {
                            Ok(v) => Some(RespCmd::RawPut(v.into_inner())),
                            Err(st) => {
                                let _ = tx.send(Err(st));
                                return;
                            }
                        },
                        Some(ReqCmd::RawBatchPut(r)) => {
                            match svc.raw_batch_put(Request::new(r)).await {
                                Ok(v) => Some(RespCmd::RawBatchPut(v.into_inner())),
                                Err(st) => {
                                    let _ = tx.send(Err(st));
                                    return;
                                }
                            }
                        }
                        Some(ReqCmd::RawDelete(r)) => match svc.raw_delete(Request::new(r)).await {
                            Ok(v) => Some(RespCmd::RawDelete(v.into_inner())),
                            Err(st) => {
                                let _ = tx.send(Err(st));
                                return;
                            }
                        },
                        Some(ReqCmd::RawBatchDelete(r)) => {
                            match svc.raw_batch_delete(Request::new(r)).await {
                                Ok(v) => Some(RespCmd::RawBatchDelete(v.into_inner())),
                                Err(st) => {
                                    let _ = tx.send(Err(st));
                                    return;
                                }
                            }
                        }
                        Some(ReqCmd::RawScan(r)) => match svc.raw_scan(Request::new(r)).await {
                            Ok(v) => Some(RespCmd::RawScan(v.into_inner())),
                            Err(st) => {
                                let _ = tx.send(Err(st));
                                return;
                            }
                        },
                        Some(ReqCmd::RawDeleteRange(r)) => {
                            match svc.raw_delete_range(Request::new(r)).await {
                                Ok(v) => Some(RespCmd::RawDeleteRange(v.into_inner())),
                                Err(st) => {
                                    let _ = tx.send(Err(st));
                                    return;
                                }
                            }
                        }
                        Some(ReqCmd::Empty(e)) => Some(RespCmd::Empty(BatchCommandsEmptyResponse {
                            test_id: e.test_id,
                        })),
                        _ => None,
                    };
                    responses.push(SubResp { cmd: resp_cmd });
                    out_ids.push(req_id);
                }
                if tx
                    .send(Ok(BatchCommandsResponse {
                        responses,
                        request_ids: out_ids,
                        transport_layer_load: 0,
                        tikv_send_time_ns: 0,
                        graceful_reconnect: false,
                    }))
                    .is_err()
                {
                    break;
                }
            }
        });
        Ok(Response::new(
            tokio_stream::wrappers::UnboundedReceiverStream::new(rx),
        ))
    }
}

async fn read_http_request(
    stream: &mut tokio::net::TcpStream,
) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    while header_end.is_none() && buf.len() < 16 * 1024 * 1024 {
        let Ok(Ok(n)) = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut chunk)).await
        else {
            return None;
        };
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        header_end = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
    }
    let hdr_end = header_end?;
    let hdr_str = std::str::from_utf8(&buf[..hdr_end]).ok()?;
    let mut lines = hdr_str.lines();
    let req_line = lines.next()?;
    let mut rparts = req_line.split_ascii_whitespace();
    let method = rparts.next()?.to_ascii_uppercase();
    let path = rparts.next()?.to_string();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while buf.len() < hdr_end + content_len {
        let Ok(Ok(n)) = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk)).await
        else {
            return None;
        };
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body_end = (hdr_end + content_len).min(buf.len());
    Some((method, path, buf[hdr_end..body_end].to_vec()))
}

async fn write_http_json(
    stream: &mut tokio::net::TcpStream,
    status_line: &str,
    val: &serde_json::Value,
) {
    let body = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string()) + "\n";
    let resp = format!(
        "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.shutdown().await;
}

pub struct KvServerHandle {
    pub pd_addr: SocketAddr,
    pub tikv_addr: SocketAddr,
    pub http_addr: Option<SocketAddr>,
    pub state: Arc<SharedKvState>,
    stop_flag: Arc<AtomicBool>,
    pd_stop: Option<oneshot::Sender<()>>,
    tikv_stop: Option<oneshot::Sender<()>>,
    rt: Option<tokio::runtime::Runtime>,
}

impl KvServerHandle {
    pub fn start(cfg: KvServerConfig) -> Result<Self, String> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .map_err(|e| format!("Failed creating KV server runtime: {e}"))?;

        let state = SharedKvState::new(
            cfg.advertise_pd.clone().unwrap_or_else(|| cfg.pd_listen.clone()),
            cfg.advertise_tikv
                .clone()
                .unwrap_or_else(|| cfg.tikv_listen.clone()),
            cfg.data_dir.clone(),
        );

        let (pd_tx, pd_rx) = oneshot::channel();
        let (tikv_tx, tikv_rx) = oneshot::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));

        let (pd_addr, tikv_addr, http_addr) = rt.block_on(async {
            let pd_listener = TcpListener::bind(&cfg.pd_listen)
                .await
                .map_err(|e| format!("Failed binding PD listen '{}': {e}", cfg.pd_listen))?;
            let tikv_listener = TcpListener::bind(&cfg.tikv_listen)
                .await
                .map_err(|e| format!("Failed binding TiKV listen '{}': {e}", cfg.tikv_listen))?;
            let pd_local = pd_listener.local_addr().map_err(|e| e.to_string())?;
            let tikv_local = tikv_listener.local_addr().map_err(|e| e.to_string())?;

            if cfg.advertise_pd.is_none() {
                *state.advertise_pd.write() = pd_local.to_string();
            }
            if cfg.advertise_tikv.is_none() {
                *state.advertise_tikv.write() = tikv_local.to_string();
            }

            let st_pd = Arc::clone(&state);
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(
                        PdServer::new(PdService { state: st_pd })
                            .max_decoding_message_size(64 * 1024 * 1024)
                            .max_encoding_message_size(64 * 1024 * 1024),
                    )
                    .serve_with_incoming_shutdown(TcpListenerStream::new(pd_listener), async {
                        let _ = pd_rx.await;
                    })
                    .await;
            });

            let st_kv = Arc::clone(&state);
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(
                        TikvServer::new(TikvService { state: st_kv })
                            .max_decoding_message_size(64 * 1024 * 1024)
                            .max_encoding_message_size(64 * 1024 * 1024),
                    )
                    .serve_with_incoming_shutdown(TcpListenerStream::new(tikv_listener), async {
                        let _ = tikv_rx.await;
                    })
                    .await;
            });

            let mut bound_http = None;
            if let Some(ref hspec) = cfg.http_listen {
                let hlistener = TcpListener::bind(hspec)
                    .await
                    .map_err(|e| format!("Failed binding KV HTTP '{}': {e}", hspec))?;
                bound_http = Some(hlistener.local_addr().map_err(|e| e.to_string())?);
                let hstate = Arc::clone(&state);
                let hstop = Arc::clone(&stop_flag);
                tokio::spawn(async move {
                    while !hstop.load(Ordering::Acquire) {
                        let Ok(Ok((mut stream, _))) =
                            tokio::time::timeout(Duration::from_millis(100), hlistener.accept())
                                .await
                        else {
                            continue;
                        };
                        let st = Arc::clone(&hstate);
                        tokio::spawn(async move {
                            let Some((method, path, body)) = read_http_request(&mut stream).await
                            else {
                                return;
                            };
                            match (method.as_str(), path.as_str()) {
                                ("GET", "/healthz") | ("GET", "/") => {
                                    let healthy = !st.pd_quorum_lost.load(Ordering::Acquire)
                                        && !st.fail_all_reads.load(Ordering::Acquire)
                                        && !st.fail_all_writes.load(Ordering::Acquire);
                                    let code = if healthy {
                                        "HTTP/1.1 200 OK"
                                    } else {
                                        "HTTP/1.1 503 Service Unavailable"
                                    };
                                    write_http_json(
                                        &mut stream,
                                        code,
                                        &serde_json::json!({
                                            "role": "kv-server",
                                            "healthy": healthy,
                                            "keys": st.kv.read().len(),
                                        }),
                                    )
                                    .await;
                                }
                                ("GET", "/v1/stats") => {
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &st.stats_json(),
                                    )
                                    .await;
                                }
                                ("POST", "/v1/fault/configure") => {
                                    match serde_json::from_slice::<KvFaultConfig>(&body) {
                                        Ok(fcfg) => {
                                            st.apply_fault_config(fcfg);
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 200 OK",
                                                &serde_json::json!({"status": "ok"}),
                                            )
                                            .await;
                                        }
                                        Err(e) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 400 Bad Request",
                                                &serde_json::json!({"status": "error", "message": e.to_string()}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/fault/clear") => {
                                    st.clear_faults();
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &serde_json::json!({"status": "ok"}),
                                    )
                                    .await;
                                }
                                ("POST", "/v1/admin/flush") => match st.flush_snapshot() {
                                    Ok(()) => {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 200 OK",
                                            &serde_json::json!({"status": "ok"}),
                                        )
                                        .await;
                                    }
                                    Err(e) => {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 500 Internal Server Error",
                                            &serde_json::json!({"status": "error", "message": e}),
                                        )
                                        .await;
                                    }
                                },
                                _ => {
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 404 Not Found",
                                        &serde_json::json!({"status": "error", "code": "not_found"}),
                                    )
                                    .await;
                                }
                            }
                        });
                    }
                });
            }

            Ok::<_, String>((pd_local, tikv_local, bound_http))
        })?;

        Ok(Self {
            pd_addr,
            tikv_addr,
            http_addr,
            state,
            stop_flag,
            pd_stop: Some(pd_tx),
            tikv_stop: Some(tikv_tx),
            rt: Some(rt),
        })
    }

    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.state.flush_snapshot();
        if let Some(tx) = self.pd_stop.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = self.tikv_stop.take() {
            let _ = tx.send(());
        }
        if let Some(rt) = self.rt.take() {
            rt.shutdown_timeout(Duration::from_secs(2));
        }
    }
}

impl Drop for KvServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub fn run_kv_server(
    cfg: KvServerConfig,
    external_stop: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let mut handle = KvServerHandle::start(cfg)?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    rt.block_on(async {
        if let Some(ext) = external_stop {
            while !ext.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        } else {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{signal, SignalKind};
                let mut sigterm = signal(SignalKind::terminate()).expect("register SIGTERM");
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    });
    handle.shutdown();
    Ok(())
}
