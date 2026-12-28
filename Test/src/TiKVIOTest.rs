//! Comprehensive integration tests for `TikvIo` and `TikvVersionMap` against an
//! in-process multi-region Mock PD + 2-node Mock TiKV gRPC cluster.

use parking_lot::RwLock;
use sptag::Core::{
    ErrorCode, IVersionMap, KeyValueIO, SizeType, VersionReadPolicy, VERSION_DELETED, VERSION_UNINIT,
};
use sptag::Core::SPANN::kvproto::{
    errorpb,
    kvrpcpb,
    metapb,
    pdpb::{
        self,
        pd_server::{Pd, PdServer},
    },
    tikvpb::tikv_server::{Tikv, TikvServer},
};
use sptag::Core::SPANN::{TikvIo, TikvIoConfig, TikvVersionMap};
use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

const MOCK_CLUSTER_ID: u64 = 7_613_649_808_172_763_460;

#[inline]
fn less_than_end(key: &[u8], end_key: &[u8]) -> bool {
    end_key.is_empty() || key < end_key
}

#[inline]
fn key_in_range(key: &[u8], start_key: &[u8], end_key: &[u8]) -> bool {
    (start_key.is_empty() || key >= start_key) && less_than_end(key, end_key)
}

#[derive(Debug, Clone)]
struct RegionMeta {
    id: u64,
    start_key: Vec<u8>,
    end_key: Vec<u8>,
    epoch: metapb::RegionEpoch,
    peers: Vec<metapb::Peer>,
    leader_store_id: u64,
}

impl RegionMeta {
    fn to_proto(&self) -> metapb::Region {
        metapb::Region {
            id: self.id,
            start_key: self.start_key.clone(),
            end_key: self.end_key.clone(),
            region_epoch: Some(self.epoch.clone()),
            peers: self.peers.clone(),
            encryption_meta: Vec::new(),
            is_in_flashback: false,
        }
    }

    fn leader_peer(&self) -> Option<metapb::Peer> {
        self.peers
            .iter()
            .find(|p| p.store_id == self.leader_store_id)
            .cloned()
    }
}

#[derive(Default)]
pub struct StoreStats {
    pub raw_get: AtomicU64,
    pub raw_batch_get: AtomicU64,
    pub raw_put: AtomicU64,
    pub raw_batch_put: AtomicU64,
    pub raw_delete: AtomicU64,
    pub raw_batch_delete: AtomicU64,
    pub raw_delete_range: AtomicU64,
    pub raw_cas: AtomicU64,
    pub raw_scan: AtomicU64,
    pub region_errors: AtomicU64,
}

struct FaultState {
    not_leader_once: HashMap<u64, (usize, bool)>, // region_id -> (remaining, include_leader_hint)
    epoch_mismatch_once: HashMap<u64, usize>,     // region_id -> remaining
    server_busy_remaining: usize,
    server_busy_backoff_ms: u64,
}

impl Default for FaultState {
    fn default() -> Self {
        Self {
            not_leader_once: HashMap::new(),
            epoch_mismatch_once: HashMap::new(),
            server_busy_remaining: 0,
            server_busy_backoff_ms: 10,
        }
    }
}

struct SharedClusterState {
    pd_urls: RwLock<Vec<String>>,
    pd_leader_idx: AtomicUsize,
    stores: RwLock<HashMap<u64, String>>,
    regions: RwLock<Vec<RegionMeta>>,
    kv_data: RwLock<BTreeMap<Vec<u8>, Vec<u8>>>,
    faults: RwLock<FaultState>,
    suppress_not_leader_hint: AtomicBool,
    rpc_delay_ms: AtomicU64,
    current_inflight: AtomicUsize,
    peak_inflight: AtomicUsize,
    store_stats: HashMap<u64, Arc<StoreStats>>,
}

struct ServerInflightGuard<'a>(&'a SharedClusterState);

impl<'a> ServerInflightGuard<'a> {
    fn enter(state: &'a SharedClusterState) -> Self {
        let cur = state.current_inflight.fetch_add(1, Ordering::AcqRel) + 1;
        state.peak_inflight.fetch_max(cur, Ordering::Relaxed);
        Self(state)
    }
}

impl Drop for ServerInflightGuard<'_> {
    fn drop(&mut self) {
        self.0.current_inflight.fetch_sub(1, Ordering::AcqRel);
    }
}

impl SharedClusterState {
    fn find_region_by_key(&self, key: &[u8]) -> Option<RegionMeta> {
        let regions = self.regions.read();
        regions
            .iter()
            .find(|r| key_in_range(key, &r.start_key, &r.end_key))
            .cloned()
    }

    fn check_request(
        &self,
        store_id: u64,
        ctx: Option<&kvrpcpb::Context>,
        keys: &[&[u8]],
    ) -> Result<RegionMeta, errorpb::Error> {
        // 1. Check injected faults first.
        {
            let mut faults = self.faults.write();
            if faults.server_busy_remaining > 0 {
                faults.server_busy_remaining -= 1;
                let backoff = faults.server_busy_backoff_ms;
                return Err(errorpb::Error {
                    message: "injected server is busy".to_string(),
                    server_is_busy: Some(errorpb::ServerIsBusy {
                        reason: "mock throttle".to_string(),
                        backoff_ms: backoff,
                    }),
                    ..Default::default()
                });
            }

            if let Some(c) = ctx {
                if let Some((rem, with_hint)) = faults.not_leader_once.get_mut(&c.region_id) {
                    if *rem > 0 {
                        *rem -= 1;
                        let hint = if *with_hint {
                            drop(faults);
                            self.regions
                                .read()
                                .iter()
                                .find(|r| r.id == c.region_id)
                                .and_then(|r| r.leader_peer())
                        } else {
                            None
                        };
                        return Err(errorpb::Error {
                            message: "injected not leader".to_string(),
                            not_leader: Some(errorpb::NotLeader {
                                region_id: c.region_id,
                                leader: hint,
                            }),
                            ..Default::default()
                        });
                    }
                }

                if let Some(rem) = faults.epoch_mismatch_once.get_mut(&c.region_id) {
                    if *rem > 0 {
                        *rem -= 1;
                        drop(faults);
                        let cur_regs: Vec<metapb::Region> = self
                            .regions
                            .read()
                            .iter()
                            .filter(|r| r.id == c.region_id)
                            .map(|r| r.to_proto())
                            .collect();
                        return Err(errorpb::Error {
                            message: "injected epoch not match".to_string(),
                            epoch_not_match: Some(errorpb::EpochNotMatch {
                                current_regions: cur_regs,
                            }),
                            ..Default::default()
                        });
                    }
                }
            }
        }

        // 2. Validate region Context against authoritative cluster metadata.
        let Some(c) = ctx else {
            return Err(errorpb::Error {
                message: "missing context".to_string(),
                region_not_found: Some(errorpb::RegionNotFound { region_id: 0 }),
                ..Default::default()
            });
        };

        if let Some(ref peer) = c.peer {
            if peer.store_id != 0 && peer.store_id != store_id {
                return Err(errorpb::Error {
                    message: "store not match".to_string(),
                    store_not_match: Some(errorpb::StoreNotMatch {
                        request_store_id: peer.store_id,
                        actual_store_id: store_id,
                    }),
                    ..Default::default()
                });
            }
        }

        let regions = self.regions.read();
        let Some(region) = regions.iter().find(|r| r.id == c.region_id).cloned() else {
            return Err(errorpb::Error {
                message: format!("region {} not found", c.region_id),
                region_not_found: Some(errorpb::RegionNotFound {
                    region_id: c.region_id,
                }),
                ..Default::default()
            });
        };
        drop(regions);

        if region.leader_store_id != store_id {
            let hint = if self.suppress_not_leader_hint.load(Ordering::Acquire) {
                None
            } else {
                region.leader_peer()
            };
            return Err(errorpb::Error {
                message: format!(
                    "store {} is not leader of region {}",
                    store_id, region.id
                ),
                not_leader: Some(errorpb::NotLeader {
                    region_id: region.id,
                    leader: hint,
                }),
                ..Default::default()
            });
        }

        match &c.region_epoch {
            Some(ep)
                if ep.conf_ver == region.epoch.conf_ver && ep.version == region.epoch.version => {}
            _ => {
                return Err(errorpb::Error {
                    message: "epoch not match".to_string(),
                    epoch_not_match: Some(errorpb::EpochNotMatch {
                        current_regions: vec![region.to_proto()],
                    }),
                    ..Default::default()
                });
            }
        }

        for &k in keys {
            if !key_in_range(k, &region.start_key, &region.end_key) {
                return Err(errorpb::Error {
                    message: "key not in region".to_string(),
                    key_not_in_region: Some(errorpb::KeyNotInRegion {
                        key: k.to_vec(),
                        region_id: region.id,
                        start_key: region.start_key.clone(),
                        end_key: region.end_key.clone(),
                    }),
                    ..Default::default()
                });
            }
        }

        Ok(region)
    }
}

#[derive(Clone)]
struct MockPdService {
    state: Arc<SharedClusterState>,
}

#[tonic::async_trait]
impl Pd for MockPdService {
    async fn get_members(
        &self,
        _request: Request<pdpb::GetMembersRequest>,
    ) -> Result<Response<pdpb::GetMembersResponse>, Status> {
        let urls = self.state.pd_urls.read().clone();
        let leader_idx = self
            .state
            .pd_leader_idx
            .load(Ordering::Acquire)
            .min(urls.len().saturating_sub(1));

        let members: Vec<pdpb::Member> = urls
            .iter()
            .enumerate()
            .map(|(i, url)| pdpb::Member {
                name: format!("pd-{}", i + 1),
                member_id: (i as u64) + 1,
                peer_urls: vec![url.clone()],
                client_urls: vec![url.clone()],
                leader_name: format!("pd-{}", leader_idx + 1),
                leader_id: (leader_idx as u64) + 1,
            })
            .collect();

        let leader = members.get(leader_idx).cloned();
        Ok(Response::new(pdpb::GetMembersResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: MOCK_CLUSTER_ID,
                error: None,
            }),
            members,
            leader: leader.clone(),
            etcd_leader: leader,
        }))
    }

    async fn get_region(
        &self,
        request: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        let key = &request.get_ref().region_key;
        if let Some(region) = self.state.find_region_by_key(key) {
            Ok(Response::new(pdpb::GetRegionResponse {
                header: Some(pdpb::ResponseHeader {
                    cluster_id: MOCK_CLUSTER_ID,
                    error: None,
                }),
                region: Some(region.to_proto()),
                leader: region.leader_peer(),
                down_peers: Vec::new(),
                pending_peers: Vec::new(),
            }))
        } else {
            Ok(Response::new(pdpb::GetRegionResponse {
                header: Some(pdpb::ResponseHeader {
                    cluster_id: MOCK_CLUSTER_ID,
                    error: Some(pdpb::Error {
                        r#type: pdpb::ErrorType::RegionNotFound as i32,
                        message: "region not found".to_string(),
                    }),
                }),
                region: None,
                leader: None,
                down_peers: Vec::new(),
                pending_peers: Vec::new(),
            }))
        }
    }

    async fn get_region_by_id(
        &self,
        request: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        self.get_region(request).await
    }

    async fn get_store(
        &self,
        request: Request<pdpb::GetStoreRequest>,
    ) -> Result<Response<pdpb::GetStoreResponse>, Status> {
        let store_id = request.get_ref().store_id;
        let addr = self
            .state
            .stores
            .read()
            .get(&store_id)
            .cloned()
            .unwrap_or_default();
        if addr.is_empty() {
            return Err(Status::not_found(format!("store {store_id} not found")));
        }
        Ok(Response::new(pdpb::GetStoreResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: MOCK_CLUSTER_ID,
                error: None,
            }),
            store: Some(metapb::Store {
                id: store_id,
                address: addr,
                state: metapb::StoreState::Up as i32,
                ..Default::default()
            }),
        }))
    }
}

#[derive(Clone)]
struct MockTikvService {
    store_id: u64,
    state: Arc<SharedClusterState>,
    stats: Arc<StoreStats>,
}

impl MockTikvService {
    async fn maybe_delay(&self) {
        let delay = self.state.rpc_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
    }
}

#[tonic::async_trait]
impl Tikv for MockTikvService {
    async fn raw_get(
        &self,
        request: Request<kvrpcpb::RawGetRequest>,
    ) -> Result<Response<kvrpcpb::RawGetResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_get.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &[&req.key])
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: Some(reg_err),
                ..Default::default()
            }));
        }

        let kv = self.state.kv_data.read();
        match kv.get(&req.key) {
            Some(val) => Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: None,
                error: String::new(),
                value: val.clone(),
                not_found: false,
            })),
            None => Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: None,
                error: String::new(),
                value: Vec::new(),
                not_found: true,
            })),
        }
    }

    async fn raw_batch_get(
        &self,
        request: Request<kvrpcpb::RawBatchGetRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchGetResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_batch_get.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        let key_refs: Vec<&[u8]> = req.keys.iter().map(|k| k.as_slice()).collect();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &key_refs)
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawBatchGetResponse {
                region_error: Some(reg_err),
                pairs: Vec::new(),
            }));
        }

        let kv = self.state.kv_data.read();
        let mut pairs = Vec::new();
        for key in req.keys {
            if let Some(val) = kv.get(&key) {
                pairs.push(kvrpcpb::KvPair {
                    error: None,
                    key,
                    value: val.clone(),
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
        request: Request<kvrpcpb::RawPutRequest>,
    ) -> Result<Response<kvrpcpb::RawPutResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_put.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &[&req.key])
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawPutResponse {
                region_error: Some(reg_err),
                error: String::new(),
            }));
        }

        self.state.kv_data.write().insert(req.key, req.value);
        Ok(Response::new(kvrpcpb::RawPutResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_batch_put(
        &self,
        request: Request<kvrpcpb::RawBatchPutRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchPutResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_batch_put.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        let key_refs: Vec<&[u8]> = req.pairs.iter().map(|p| p.key.as_slice()).collect();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &key_refs)
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawBatchPutResponse {
                region_error: Some(reg_err),
                error: String::new(),
            }));
        }

        let mut kv = self.state.kv_data.write();
        for pair in req.pairs {
            kv.insert(pair.key, pair.value);
        }
        Ok(Response::new(kvrpcpb::RawBatchPutResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_delete(
        &self,
        request: Request<kvrpcpb::RawDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_delete.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &[&req.key])
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawDeleteResponse {
                region_error: Some(reg_err),
                error: String::new(),
            }));
        }

        self.state.kv_data.write().remove(&req.key);
        Ok(Response::new(kvrpcpb::RawDeleteResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_batch_delete(
        &self,
        request: Request<kvrpcpb::RawBatchDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchDeleteResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_batch_delete.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        let key_refs: Vec<&[u8]> = req.keys.iter().map(|k| k.as_slice()).collect();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &key_refs)
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawBatchDeleteResponse {
                region_error: Some(reg_err),
                error: String::new(),
            }));
        }

        let mut kv = self.state.kv_data.write();
        for key in req.keys {
            kv.remove(&key);
        }
        Ok(Response::new(kvrpcpb::RawBatchDeleteResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_delete_range(
        &self,
        request: Request<kvrpcpb::RawDeleteRangeRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteRangeResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_delete_range.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        let region = match self.state.check_request(
            self.store_id,
            req.context.as_ref(),
            &[&req.start_key],
        ) {
            Ok(r) => r,
            Err(reg_err) => {
                self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
                return Ok(Response::new(kvrpcpb::RawDeleteRangeResponse {
                    region_error: Some(reg_err),
                    error: String::new(),
                }));
            }
        };

        let lower = req.start_key.as_slice().max(region.start_key.as_slice()).to_vec();
        let upper_vec = match (req.end_key.is_empty(), region.end_key.is_empty()) {
            (true, true) => None,
            (true, false) => Some(region.end_key.clone()),
            (false, true) => Some(req.end_key.clone()),
            (false, false) => Some(req.end_key.min(region.end_key)),
        };

        let mut kv = self.state.kv_data.write();
        let to_remove: Vec<Vec<u8>> = match upper_vec {
            Some(ref upper) if lower >= *upper => Vec::new(),
            Some(upper) => kv
                .range((Bound::Included(lower), Bound::Excluded(upper)))
                .map(|(k, _)| k.clone())
                .collect(),
            None => kv
                .range((Bound::Included(lower), Bound::Unbounded))
                .map(|(k, _)| k.clone())
                .collect(),
        };
        for k in to_remove {
            kv.remove(&k);
        }

        Ok(Response::new(kvrpcpb::RawDeleteRangeResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_compare_and_swap(
        &self,
        request: Request<kvrpcpb::RawCasRequest>,
    ) -> Result<Response<kvrpcpb::RawCasResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_cas.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        if let Err(reg_err) =
            self.state
                .check_request(self.store_id, req.context.as_ref(), &[&req.key])
        {
            self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(Response::new(kvrpcpb::RawCasResponse {
                region_error: Some(reg_err),
                ..Default::default()
            }));
        }

        let mut kv = self.state.kv_data.write();
        let existing = kv.get(&req.key).cloned();
        let (actual_not_exist, actual_val) = match &existing {
            Some(v) => (false, v.clone()),
            None => (true, Vec::new()),
        };

        let matched = if req.previous_not_exist {
            existing.is_none()
        } else {
            existing.as_deref() == Some(req.previous_value.as_slice())
        };

        if matched {
            if req.delete {
                kv.remove(&req.key);
            } else {
                kv.insert(req.key, req.value);
            }
        }

        Ok(Response::new(kvrpcpb::RawCasResponse {
            region_error: None,
            error: String::new(),
            succeed: matched,
            previous_not_exist: actual_not_exist,
            previous_value: actual_val,
        }))
    }

    async fn raw_scan(
        &self,
        request: Request<kvrpcpb::RawScanRequest>,
    ) -> Result<Response<kvrpcpb::RawScanResponse>, Status> {
        let _guard = ServerInflightGuard::enter(&self.state);
        self.stats.raw_scan.fetch_add(1, Ordering::Relaxed);
        self.maybe_delay().await;

        let req = request.into_inner();
        let region = match self.state.check_request(
            self.store_id,
            req.context.as_ref(),
            &[&req.start_key],
        ) {
            Ok(r) => r,
            Err(reg_err) => {
                self.stats.region_errors.fetch_add(1, Ordering::Relaxed);
                return Ok(Response::new(kvrpcpb::RawScanResponse {
                    region_error: Some(reg_err),
                    kvs: Vec::new(),
                }));
            }
        };

        let lower = req.start_key.as_slice().max(region.start_key.as_slice()).to_vec();
        let upper_vec = match (req.end_key.is_empty(), region.end_key.is_empty()) {
            (true, true) => None,
            (true, false) => Some(region.end_key.clone()),
            (false, true) => Some(req.end_key.clone()),
            (false, false) => Some(req.end_key.min(region.end_key)),
        };

        let limit = if req.limit == 0 {
            usize::MAX
        } else {
            req.limit as usize
        };

        let kv = self.state.kv_data.read();
        let mut kvs = Vec::new();
        match upper_vec {
            Some(ref upper) if lower >= *upper => {}
            Some(upper) => {
                for (k, v) in kv
                    .range((Bound::Included(lower), Bound::Excluded(upper)))
                    .take(limit)
                {
                    kvs.push(kvrpcpb::KvPair {
                        error: None,
                        key: k.clone(),
                        value: if req.key_only { Vec::new() } else { v.clone() },
                    });
                }
            }
            None => {
                for (k, v) in kv
                    .range((Bound::Included(lower), Bound::Unbounded))
                    .take(limit)
                {
                    kvs.push(kvrpcpb::KvPair {
                        error: None,
                        key: k.clone(),
                        value: if req.key_only { Vec::new() } else { v.clone() },
                    });
                }
            }
        }

        Ok(Response::new(kvrpcpb::RawScanResponse {
            region_error: None,
            kvs,
        }))
    }

    async fn raw_coprocessor(
        &self,
        _request: Request<kvrpcpb::RawCoprocessorRequest>,
    ) -> Result<Response<kvrpcpb::RawCoprocessorResponse>, Status> {
        Err(Status::unimplemented("raw_coprocessor not used"))
    }

    async fn split_region(
        &self,
        _request: Request<kvrpcpb::SplitRegionRequest>,
    ) -> Result<Response<kvrpcpb::SplitRegionResponse>, Status> {
        Err(Status::unimplemented("split_region not used in static 3-region mock"))
    }

    type BatchCommandsStream = tokio_stream::wrappers::UnboundedReceiverStream<
        Result<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsResponse, Status>,
    >;

    async fn batch_commands(
        &self,
        request: Request<
            tonic::Streaming<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsRequest>,
        >,
    ) -> Result<Response<Self::BatchCommandsStream>, Status> {
        use sptag::Core::SPANN::kvproto::tikvpb::{
            batch_commands_request::request::Cmd as ReqCmd,
            batch_commands_response::{response::Cmd as RespCmd, Response as SubResp},
            BatchCommandsEmptyResponse, BatchCommandsResponse,
        };
        let mut stream = request.into_inner();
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

pub struct MockCluster {
    runtime: Option<Runtime>,
    shutdown_txs: Vec<oneshot::Sender<()>>,
    state: Arc<SharedClusterState>,
    pub pd1_addr: String,
    pub pd2_addr: String,
    pub store1_addr: String,
    pub store2_addr: String,
}

impl MockCluster {
    /// Starts a 2-PD + 2-TiKV-Store cluster with custom pre-split region boundaries.
    pub fn start_with_splits(first_leader_store_id: u64, splits: &[(&[u8], u64)]) -> Self {
        let runtime = RuntimeBuilder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .thread_name("mock-tikv-cluster")
            .build()
            .expect("build mock cluster runtime");

        let mut regions = Vec::with_capacity(splits.len() + 1);
        let mut cur_start = Vec::new();
        let mut cur_leader = first_leader_store_id;

        for (i, &(split_key, next_leader)) in splits.iter().enumerate() {
            let rid = 101 + (i as u64);
            let peer_base = 1000 + (i as u64) * 10;
            regions.push(RegionMeta {
                id: rid,
                start_key: cur_start,
                end_key: split_key.to_vec(),
                epoch: metapb::RegionEpoch {
                    conf_ver: 1,
                    version: 1,
                },
                peers: vec![
                    metapb::Peer {
                        id: peer_base + 1,
                        store_id: 1,
                        role: metapb::PeerRole::Voter as i32,
                        is_witness: false,
                    },
                    metapb::Peer {
                        id: peer_base + 2,
                        store_id: 2,
                        role: metapb::PeerRole::Voter as i32,
                        is_witness: false,
                    },
                ],
                leader_store_id: cur_leader,
            });
            cur_start = split_key.to_vec();
            cur_leader = next_leader;
        }

        let last_idx = splits.len() as u64;
        let peer_base = 1000 + last_idx * 10;
        regions.push(RegionMeta {
            id: 101 + last_idx,
            start_key: cur_start,
            end_key: Vec::new(),
            epoch: metapb::RegionEpoch {
                conf_ver: 1,
                version: 1,
            },
            peers: vec![
                metapb::Peer {
                    id: peer_base + 1,
                    store_id: 1,
                    role: metapb::PeerRole::Voter as i32,
                    is_witness: false,
                },
                metapb::Peer {
                    id: peer_base + 2,
                    store_id: 2,
                    role: metapb::PeerRole::Voter as i32,
                    is_witness: false,
                },
            ],
            leader_store_id: cur_leader,
        });

        let mut store_stats = HashMap::new();
        store_stats.insert(1, Arc::new(StoreStats::default()));
        store_stats.insert(2, Arc::new(StoreStats::default()));

        let state = Arc::new(SharedClusterState {
            pd_urls: RwLock::new(Vec::new()),
            pd_leader_idx: AtomicUsize::new(1), // pd-2 is leader so pd-1 redirects to pd-2!
            stores: RwLock::new(HashMap::new()),
            regions: RwLock::new(regions),
            kv_data: RwLock::new(BTreeMap::new()),
            faults: RwLock::new(FaultState::default()),
            suppress_not_leader_hint: AtomicBool::new(false),
            rpc_delay_ms: AtomicU64::new(0),
            current_inflight: AtomicUsize::new(0),
            peak_inflight: AtomicUsize::new(0),
            store_stats,
        });

        let (pd1_addr, pd2_addr, store1_addr, store2_addr, shutdown_txs) = {
            let init_fut = async {
                let mut txs = Vec::new();

                let pd1_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let pd1_addr = pd1_listener.local_addr().unwrap().to_string();
                let pd2_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let pd2_addr = pd2_listener.local_addr().unwrap().to_string();

                let s1_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let store1_addr = s1_listener.local_addr().unwrap().to_string();
                let s2_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let store2_addr = s2_listener.local_addr().unwrap().to_string();

                {
                    let mut urls = state.pd_urls.write();
                    urls.push(format!("http://{pd1_addr}"));
                    urls.push(format!("http://{pd2_addr}"));
                }
                {
                    let mut stores = state.stores.write();
                    stores.insert(1, store1_addr.clone());
                    stores.insert(2, store2_addr.clone());
                }

                for listener in [pd1_listener, pd2_listener] {
                    let (tx, rx) = oneshot::channel::<()>();
                    txs.push(tx);
                    let svc = MockPdService {
                        state: Arc::clone(&state),
                    };
                    tokio::spawn(async move {
                        let _ = Server::builder()
                            .add_service(
                                PdServer::new(svc)
                                    .max_decoding_message_size(64 * 1024 * 1024)
                                    .max_encoding_message_size(64 * 1024 * 1024),
                            )
                            .serve_with_incoming_shutdown(
                                TcpListenerStream::new(listener),
                                async {
                                    let _ = rx.await;
                                },
                            )
                            .await;
                    });
                }

                for (store_id, listener) in [(1u64, s1_listener), (2u64, s2_listener)] {
                    let (tx, rx) = oneshot::channel::<()>();
                    txs.push(tx);
                    let stats = Arc::clone(&state.store_stats[&store_id]);
                    let svc = MockTikvService {
                        store_id,
                        state: Arc::clone(&state),
                        stats,
                    };
                    tokio::spawn(async move {
                        let _ = Server::builder()
                            .add_service(
                                TikvServer::new(svc)
                                    .max_decoding_message_size(64 * 1024 * 1024)
                                    .max_encoding_message_size(64 * 1024 * 1024),
                            )
                            .serve_with_incoming_shutdown(
                                TcpListenerStream::new(listener),
                                async {
                                    let _ = rx.await;
                                },
                            )
                            .await;
                    });
                }

                (pd1_addr, pd2_addr, store1_addr, store2_addr, txs)
            };

            if tokio::runtime::Handle::try_current().is_ok() {
                let handle = runtime.handle().clone();
                std::thread::scope(|s| s.spawn(|| handle.block_on(init_fut)).join().unwrap())
            } else {
                runtime.block_on(init_fut)
            }
        };

        Self {
            runtime: Some(runtime),
            shutdown_txs,
            state,
            pd1_addr,
            pd2_addr,
            store1_addr,
            store2_addr,
        }
    }

    /// Starts a 2-region cluster pre-split at `"pfx_v:0:0000000050"` across Store 1 and Store 2:
    /// - Region 101: `["", "pfx_v:0:0000000050")` -> Store 1
    /// - Region 102: `["pfx_v:0:0000000050", "")` -> Store 2
    pub fn start_two_regions() -> Self {
        Self::start_with_splits(1, &[(b"pfx_v:0:0000000050", 2)])
    }

    pub fn pd_addresses(&self) -> String {
        format!("{}, {}", self.pd1_addr, self.pd2_addr)
    }

    pub fn store_stats(&self, store_id: u64) -> &StoreStats {
        &self.state.store_stats[&store_id]
    }

    pub fn transfer_leader(&self, region_id: u64, new_leader_store_id: u64) {
        let mut regions = self.state.regions.write();
        if let Some(r) = regions.iter_mut().find(|r| r.id == region_id) {
            r.leader_store_id = new_leader_store_id;
        }
    }

    pub fn set_suppress_not_leader_hint(&self, suppress: bool) {
        self.state
            .suppress_not_leader_hint
            .store(suppress, Ordering::Release);
    }

    pub fn bump_region_epoch(&self, region_id: u64) {
        let mut regions = self.state.regions.write();
        if let Some(r) = regions.iter_mut().find(|r| r.id == region_id) {
            r.epoch.version += 1;
        }
    }

    pub fn inject_not_leader(&self, region_id: u64, count: usize, with_hint: bool) {
        self.state
            .faults
            .write()
            .not_leader_once
            .insert(region_id, (count, with_hint));
    }

    pub fn inject_epoch_not_match(&self, region_id: u64, count: usize) {
        self.state
            .faults
            .write()
            .epoch_mismatch_once
            .insert(region_id, count);
    }

    pub fn inject_server_busy(&self, count: usize, backoff_ms: u64) {
        let mut f = self.state.faults.write();
        f.server_busy_remaining = count;
        f.server_busy_backoff_ms = backoff_ms;
    }

    pub fn set_rpc_delay_ms(&self, delay_ms: u64) {
        self.state.rpc_delay_ms.store(delay_ms, Ordering::Release);
    }

    pub fn reset_peak_inflight(&self) {
        self.state.peak_inflight.store(0, Ordering::Release);
    }

    pub fn peak_inflight(&self) -> usize {
        self.state.peak_inflight.load(Ordering::Acquire)
    }

    /// Shuts down PD-2 (index 1) and promotes PD-1 (index 0) to PD leader.
    pub fn kill_pd2_and_promote_pd1(&mut self) {
        self.state.pd_leader_idx.store(0, Ordering::Release);
        if self.shutdown_txs.len() >= 2 {
            // shutdown_txs[0] is pd1, shutdown_txs[1] is pd2
            let pd2_tx = self.shutdown_txs.remove(1);
            let _ = pd2_tx.send(());
        }
    }
}

impl Drop for MockCluster {
    fn drop(&mut self) {
        for tx in self.shutdown_txs.drain(..) {
            let _ = tx.send(());
        }
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_background();
        }
    }
}

#[test]
fn test_pd_leader_discovery_and_single_key_crud_scan_delete_range() {
    let cluster = MockCluster::start_two_regions();
    let io = TikvIo::new(&cluster.pd_addresses(), "pfx", false, 1024, 0).expect("connect TikvIo");

    assert_eq!(io.cluster_id(), MOCK_CLUSTER_ID);
    assert_eq!(io.pd_leader_address(), cluster.pd2_addr);
    assert!(io.available());

    let timeout = Duration::from_secs(5);

    // Missing key returns Ok(None), NOT an error.
    assert_eq!(io.get_str("missing_key", timeout).unwrap(), None);
    assert_eq!(io.get(42, timeout).unwrap(), None);

    // String CRUD across Region 101 ("v:0:0000000010") and Region 102 ("v:0:0000000080").
    io.put_str("v:0:0000000010", b"alpha", timeout).unwrap();
    io.put_str("v:0:0000000080", b"omega", timeout).unwrap();
    assert_eq!(
        io.get_str("v:0:0000000010", timeout).unwrap(),
        Some(b"alpha".to_vec())
    );
    assert_eq!(
        io.get_str("v:0:0000000080", timeout).unwrap(),
        Some(b"omega".to_vec())
    );
    assert!(cluster.store_stats(1).raw_put.load(Ordering::Relaxed) >= 1);
    assert!(cluster.store_stats(2).raw_put.load(Ordering::Relaxed) >= 1);

    // Cross-region RawScan over ["v:0:0000000000", "v:0:0000000100").
    let scanned = io
        .raw_scan(b"v:0:0000000000", b"v:0:0000000100", 100, timeout)
        .unwrap();
    assert_eq!(
        scanned,
        vec![
            (b"v:0:0000000010".to_vec(), b"alpha".to_vec()),
            (b"v:0:0000000080".to_vec(), b"omega".to_vec()),
        ]
    );

    // Delete single string key & cross-region delete_range.
    io.delete_str("v:0:0000000010", timeout).unwrap();
    assert_eq!(io.get_str("v:0:0000000010", timeout).unwrap(), None);

    io.put_str("v:0:0000000020", b"two", timeout).unwrap();
    io.put_str("v:0:0000000060", b"six", timeout).unwrap();
    io.raw_delete_range(b"v:0:0000000000", b"v:0:0000000090", timeout)
        .unwrap();
    assert_eq!(io.get_str("v:0:0000000020", timeout).unwrap(), None);
    assert_eq!(io.get_str("v:0:0000000060", timeout).unwrap(), None);
    assert_eq!(io.get_str("v:0:0000000080", timeout).unwrap(), None);

    // Integer posting keys + start_to_scan / next_to_scan.
    for id in [0 as SizeType, 1, 2, 3] {
        io.put(id, format!("posting-{id}").as_bytes(), timeout)
            .unwrap();
    }
    let mut iter_items = Vec::new();
    if let Some(first) = io.start_to_scan().unwrap() {
        iter_items.push(first);
        while let Some(next) = io.next_to_scan().unwrap() {
            iter_items.push(next);
        }
    }
    assert_eq!(iter_items.len(), 4);

    io.delete(2).unwrap();
    assert_eq!(io.get(2, timeout).unwrap(), None);

    io.delete_range(0, 3).unwrap();
    assert_eq!(io.get(0, timeout).unwrap(), None);
    assert_eq!(io.get(1, timeout).unwrap(), None);
    assert_eq!(
        io.get(3, timeout).unwrap(),
        Some(b"posting-3".to_vec())
    );
}

#[test]
fn test_cross_region_multi_get_multi_put_and_multi_merge() {
    // Split posting binary keys AND string keys across Store 1 and Store 2:
    // For integer key 50 (i32 LE = [50, 0, 0, 0]): prefixed key is b"pfx_\x32\x00\x00\x00".
    let mut posting_split = b"pfx_".to_vec();
    posting_split.extend_from_slice(&(50 as SizeType).to_le_bytes());

    let cluster = MockCluster::start_with_splits(
        1,
        &[
            (&posting_split, 2),
            (b"pfx_v:0:0000000000", 1),
            (b"pfx_v:0:0000000050", 2),
        ],
    );
    let io = TikvIo::new(&cluster.pd_addresses(), "pfx", false, 1024, 0).unwrap();
    let timeout = Duration::from_secs(5);

    // 1. Cross-region multi_put_with_status & multi_get_with_status on 100 string keys.
    let str_keys: Vec<String> = (0..100).map(|i| format!("v:0:{i:010}")).collect();
    let str_vals: Vec<Vec<u8>> = (0..100).map(|i| vec![(i ^ 0x5a) as u8; 16]).collect();

    let put_ok = io
        .multi_put_with_status(&str_keys, &str_vals, timeout)
        .unwrap();
    assert!(put_ok.iter().all(|&ok| ok));
    assert!(cluster.store_stats(1).raw_batch_put.load(Ordering::Relaxed) >= 1);
    assert!(cluster.store_stats(2).raw_batch_put.load(Ordering::Relaxed) >= 1);

    // Query all 100 keys + missing keys + duplicate keys in one batch.
    let mut query_keys = str_keys.clone();
    query_keys.push("v:0:0000000999".to_string()); // missing in Region 2
    query_keys.push("v:0:0000000005".to_string()); // duplicate in Region 1

    let (got_vals, get_ok) = io.multi_get_with_status(&query_keys, timeout).unwrap();
    assert!(get_ok.iter().all(|&ok| ok));
    for i in 0..100 {
        assert_eq!(got_vals[i].as_ref(), Some(&str_vals[i]));
    }
    assert_eq!(got_vals[100], None);
    assert_eq!(got_vals[101].as_ref(), Some(&str_vals[5]));
    assert!(cluster.store_stats(1).raw_batch_get.load(Ordering::Relaxed) >= 1);
    assert!(cluster.store_stats(2).raw_batch_get.load(Ordering::Relaxed) >= 1);

    // 2. Cross-region integer posting multi_put, multi_merge, multi_get.
    let int_keys: Vec<SizeType> = vec![1, 10, 25, 50, 75, 90];
    let base_postings: Vec<Vec<u8>> = int_keys
        .iter()
        .map(|&k| format!("base-{k}:").into_bytes())
        .collect();
    io.multi_put(&int_keys, &base_postings, timeout).unwrap();

    let delta_postings: Vec<Vec<u8>> = int_keys
        .iter()
        .map(|&k| format!("delta-{k}").into_bytes())
        .collect();
    let merged_sizes = io.multi_merge(&int_keys, &delta_postings, timeout).unwrap();
    let fetched = io.multi_get(&int_keys, timeout).unwrap();

    for (i, &k) in int_keys.iter().enumerate() {
        let expected = format!("base-{k}:delta-{k}").into_bytes();
        assert_eq!(merged_sizes[i], expected.len());
        assert_eq!(fetched[i].as_ref(), Some(&expected));
    }
}

#[test]
fn test_not_leader_and_epoch_not_match_failover() {
    let cluster = MockCluster::start_two_regions();
    let io = TikvIo::new(&cluster.pd_addresses(), "pfx", false, 1024, 0).unwrap();
    let timeout = Duration::from_secs(5);

    // Warm up RegionCache for Region 101 (Store 1) and Region 102 (Store 2).
    io.put_str("v:0:0000000010", b"v10", timeout).unwrap();
    io.put_str("v:0:0000000070", b"v70", timeout).unwrap();
    assert_eq!(io.region_cache().len(), 2);

    // 1. Real leader transfer of Region 101 from Store 1 -> Store 2 (WITH leader hint in NotLeader).
    cluster.transfer_leader(101, 2);
    assert_eq!(
        io.get_str("v:0:0000000010", timeout).unwrap(),
        Some(b"v10".to_vec())
    );
    assert!(io.region_error_retries() >= 1);

    // 2. Real leader transfer of Region 101 back to Store 1 WITHOUT leader hint (forces PD GetRegion).
    let retries_before = io.region_error_retries();
    cluster.set_suppress_not_leader_hint(true);
    cluster.transfer_leader(101, 1);
    io.put_str("v:0:0000000010", b"v10_updated", timeout)
        .unwrap();
    assert!(io.region_error_retries() > retries_before);
    cluster.set_suppress_not_leader_hint(false);

    // 3. Real EpochNotMatch when Region 102 bumps its RegionEpoch.version!
    let retries_before_epoch = io.region_error_retries();
    cluster.bump_region_epoch(102);
    assert_eq!(
        io.get_str("v:0:0000000070", timeout).unwrap(),
        Some(b"v70".to_vec())
    );
    assert!(io.region_error_retries() > retries_before_epoch);

    // 4. Injected transient NotLeader + EpochNotMatch + ServerIsBusy during batch MultiGet & CAS!
    cluster.inject_not_leader(101, 1, true);
    cluster.inject_epoch_not_match(102, 1);
    let batch_keys = vec!["v:0:0000000010".to_string(), "v:0:0000000070".to_string()];
    let batch_res = io.multi_get_str(&batch_keys, timeout).unwrap();
    assert_eq!(batch_res[0], Some(b"v10_updated".to_vec()));
    assert_eq!(batch_res[1], Some(b"v70".to_vec()));

    cluster.inject_server_busy(2, 10);
    let cas_res = io
        .compare_and_swap("v:0:0000000070", b"v70_cas", false, b"v70", timeout)
        .unwrap();
    assert!(cas_res.swapped);
    assert_eq!(
        io.get_str("v:0:0000000070", timeout).unwrap(),
        Some(b"v70_cas".to_vec())
    );
}

#[test]
fn test_merge_with_cas_8_thread_contention_and_posting_overflow() {
    let cluster = MockCluster::start_two_regions();
    let io = Arc::new(TikvIo::new(&cluster.pd_addresses(), "pfx", false, 1024, 0).unwrap());
    let timeout = Duration::from_secs(10);

    // 1. 8 threads contending on the SAME posting key with distinct 8-byte records.
    let target_key: SizeType = 777;
    let num_threads = 8usize;
    let appends_per_thread = 15usize;
    let barrier = Arc::new(Barrier::new(num_threads));

    let mut handles = Vec::with_capacity(num_threads);
    for tid in 0..num_threads {
        let io_ref = Arc::clone(&io);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            for seq in 0..appends_per_thread {
                let mut record = [0u8; 8];
                record[..4].copy_from_slice(&(tid as u32).to_le_bytes());
                record[4..].copy_from_slice(&(seq as u32).to_le_bytes());
                let new_sz = io_ref.merge_with_cas(target_key, &record, timeout).unwrap();
                assert_eq!(new_sz % 8, 0);
            }
        }));
    }
    for h in handles {
        h.join().expect("merge_with_cas worker panicked");
    }

    let final_posting = io
        .get(target_key, timeout)
        .unwrap()
        .expect("posting must exist");
    let expected_records = num_threads * appends_per_thread;
    assert_eq!(final_posting.len(), expected_records * 8);

    let mut seen = std::collections::HashSet::new();
    for chunk in final_posting.chunks_exact(8) {
        let tid = u32::from_le_bytes(chunk[..4].try_into().unwrap()) as usize;
        let seq = u32::from_le_bytes(chunk[4..].try_into().unwrap()) as usize;
        assert!(tid < num_threads && seq < appends_per_thread);
        assert!(
            seen.insert((tid, seq)),
            "duplicate record ({tid}, {seq}) found"
        );
    }
    assert_eq!(seen.len(), expected_records);

    // 2. 8 threads appending IDENTICAL payloads concurrently (verifies zero false-idempotent lost appends).
    let same_payload_key: SizeType = 778;
    let barrier2 = Arc::new(Barrier::new(num_threads));
    let mut handles2 = Vec::with_capacity(num_threads);
    for _ in 0..num_threads {
        let io_ref = Arc::clone(&io);
        let bar = Arc::clone(&barrier2);
        handles2.push(std::thread::spawn(move || {
            bar.wait();
            for _ in 0..5 {
                io_ref
                    .merge_with_cas(same_payload_key, b"SAME", timeout)
                    .unwrap();
            }
        }));
    }
    for h in handles2 {
        h.join().unwrap();
    }
    let identical_res = io.get(same_payload_key, timeout).unwrap().unwrap();
    assert_eq!(identical_res.len(), num_threads * 5 * 4);

    // 3. Enforce posting_size_limit -> ErrorCode::PostingOverFlow on merge & merge_with_cas.
    io.set_posting_size_limit(Some(20));
    let overflow_key: SizeType = 779;
    assert_eq!(io.merge_with_cas(overflow_key, &[1u8; 12], timeout), Ok(12));
    assert_eq!(
        io.merge_with_cas(overflow_key, &[2u8; 12], timeout),
        Err(ErrorCode::PostingOverFlow)
    );
    assert_eq!(
        io.merge(overflow_key, &[3u8; 12], timeout),
        Err(ErrorCode::PostingOverFlow)
    );
    assert_eq!(io.get(overflow_key, timeout).unwrap().unwrap().len(), 12);
}

#[test]
fn test_multi_chunk_posting_append_paginated_scan_and_cross_region_split() {
    // Split RIGHT between head 5's chunk keys (pfx_<5_le>\x00...) and count key (pfx_<5_le>\x02)
    // to exercise cross-region chunk/count fallback as well as normal same-region BatchPut!
    let mut split_between_chunk_and_count = b"pfx_".to_vec();
    split_between_chunk_and_count.extend_from_slice(&(5 as SizeType).to_le_bytes());
    split_between_chunk_and_count.push(0x01);

    let cluster = MockCluster::start_with_splits(1, &[(&split_between_chunk_and_count, 2)]);
    let io = TikvIo::new(&cluster.pd_addresses(), "pfx", true, 4096, 0).unwrap();
    let timeout = Duration::from_secs(10);

    // 1. Base put + ordered multi-chunk merges on head 1 (same region) and head 5 (split chunk/count).
    for head_id in [1 as SizeType, 5 as SizeType] {
        io.put(head_id, b"BASE|", timeout).unwrap();
        assert_eq!(io.posting_count_cache().unwrap().get(head_id), Some(5));

        let s1 = io.merge(head_id, b"CHUNK1|", timeout).unwrap();
        let s2 = io.merge(head_id, b"CHUNK2", timeout).unwrap();
        assert_eq!(s1, 12);
        assert_eq!(s2, 18);
        assert_eq!(io.posting_count_cache().unwrap().get(head_id), Some(18));
        assert_eq!(io.get_posting_count(head_id, timeout).unwrap(), 18);

        let (scanned, chunk_cnt) = io.scan_posting(head_id, timeout).unwrap().unwrap();
        assert_eq!(chunk_cnt, 3);
        assert_eq!(scanned, b"BASE|CHUNK1|CHUNK2");
        assert_eq!(
            io.get(head_id, timeout).unwrap(),
            Some(b"BASE|CHUNK1|CHUNK2".to_vec())
        );
    }

    // 2. Multi-merge & MultiGet (MultiScanPostings) across multiple heads + missing head.
    let sizes = io
        .multi_merge(
            &[1, 5, 9],
            &[b"|M1".to_vec(), b"|M5".to_vec(), b"NEW9".to_vec()],
            timeout,
        )
        .unwrap();
    assert_eq!(sizes, vec![21, 21, 4]);

    let multi = io.multi_get(&[1, 5, 9, 404], timeout).unwrap();
    assert_eq!(multi[0], Some(b"BASE|CHUNK1|CHUNK2|M1".to_vec()));
    assert_eq!(multi[1], Some(b"BASE|CHUNK1|CHUNK2|M5".to_vec()));
    assert_eq!(multi[2], Some(b"NEW9".to_vec()));
    assert_eq!(multi[3], None);

    // 3. Paginated ScanPosting across > 1024 chunks (verifies cursor = last_key + \x00 loop).
    let big_head: SizeType = 42;
    io.put(big_head, &[0u8; 4], timeout).unwrap();
    for i in 1..=1060u16 {
        io.put_chunk(big_head, &i.to_le_bytes(), timeout).unwrap();
    }
    let (all_bytes, chunks_read) = io.scan_posting(big_head, timeout).unwrap().unwrap();
    assert_eq!(chunks_read, 1061);
    assert_eq!(all_bytes.len(), 4 + 1060 * 2);
    for i in 1..=1060u16 {
        let offset = 4 + ((i as usize - 1) * 2);
        let val = u16::from_le_bytes(all_bytes[offset..offset + 2].try_into().unwrap());
        assert_eq!(val, i);
    }

    // 4. Delete multi-chunk posting clears chunks, count key, and PostingCountCache.
    io.delete(1).unwrap();
    assert_eq!(io.posting_count_cache().unwrap().get(1), None);
    assert_eq!(io.get(1, timeout).unwrap(), None);
    assert_eq!(io.get_posting_count(1, timeout).unwrap(), 0);
}

#[test]
fn test_async_rpc_max_inflight_semaphore() {
    let cluster = MockCluster::start_two_regions();
    let max_inflight = 3usize;
    let io = Arc::new(
        TikvIo::from_config(TikvIoConfig {
            pd_addresses: cluster.pd_addresses(),
            key_prefix: "pfx".to_string(),
            async_rpc_max_inflight: max_inflight,
            worker_threads: Some(8),
            ..TikvIoConfig::default()
        })
        .unwrap(),
    );
    let timeout = Duration::from_secs(10);

    // Pre-warm RegionCache and StoreChannelCache before enabling latency measurement.
    io.put_str("v:0:0000000001", b"1", timeout).unwrap();
    io.put_str("v:0:0000000060", b"60", timeout).unwrap();

    cluster.set_rpc_delay_ms(30);
    cluster.reset_peak_inflight();
    io.reset_rpc_stats();

    let threads = 12usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);

    for t in 0..threads {
        let io_ref = Arc::clone(&io);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            let k1 = format!("v:0:{:010}", t);
            let k2 = format!("v:0:{:010}", 50 + t);
            io_ref.put_str(&k1, &[t as u8], timeout).unwrap();
            let res = io_ref.multi_get_str(&[k1, k2], timeout).unwrap();
            assert_eq!(res[0], Some(vec![t as u8]));
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let client_peak = io.max_observed_inflight_rpcs();
    let server_peak = cluster.peak_inflight();
    assert!(
        client_peak <= max_inflight,
        "client peak inflight {client_peak} exceeded limit {max_inflight}"
    );
    assert!(
        server_peak <= max_inflight,
        "server peak inflight {server_peak} exceeded limit {max_inflight}"
    );
    assert!(
        client_peak >= 2,
        "expected concurrent RPCs up to semaphore bound, observed {client_peak}"
    );
}

#[test]
fn test_tikv_version_map_layers_add_batch_cas_and_bbb454c() {
    let cluster = MockCluster::start_two_regions();
    let db: Arc<dyn KeyValueIO> =
        Arc::new(TikvIo::new(&cluster.pd_addresses(), "pfx", false, 1024, 0).unwrap());

    // ---- 1. Layer 0 initialization & commit bbb454c edge cases ----
    let vm0 = Arc::new(TikvVersionMap::new(Arc::clone(&db), 0));
    assert_eq!(vm0.default_version(), VERSION_UNINIT); // 0xff per commit bbb454c
    assert_eq!(vm0.layer_default_version(), VERSION_UNINIT);

    vm0.initialize(60, 1024, 1024, None).unwrap();
    assert_eq!(vm0.count(), 60);
    assert_eq!(vm0.get_delete_count(), 0);

    // Unmaterialized keys across Region 1 (< 50) and Region 2 (>= 50) are alive with 0xff!
    for vid in [0, 10, 49, 50, 59] {
        assert!(!vm0.deleted(vid));
        assert_eq!(vm0.get_version(vid), VERSION_UNINIT);
    }

    // Negative VIDs are always treated as deleted (0xfe) and rejected on mutations.
    assert!(vm0.deleted(-1));
    assert_eq!(vm0.get_version(-1), VERSION_DELETED);
    assert!(!vm0.delete(-1));
    assert_eq!(vm0.inc_version(-1, VERSION_UNINIT), None);

    // Dynamic VIDs >= initial_count (60) that were never materialized are absent (deleted=true, delete=false).
    assert!(vm0.deleted(75));
    assert_eq!(vm0.get_version(75), VERSION_DELETED);
    assert!(!vm0.delete(75));

    // Commit bbb454c edge case: first reassign of unmaterialized Layer 0 slot (0xff -> 0x00)
    // uses expected_old = 0xff and CAS previous_not_exist = true!
    assert_eq!(vm0.inc_version(10, VERSION_UNINIT), Some(0x00));
    assert_eq!(vm0.get_version(10), 0x00);
    assert_eq!(vm0.inc_version(10, 0x00), Some(0x01));

    // Version wrap-around modulo 0x80: 0x7f -> 0x00 (never enters 0x80..=0xff!).
    vm0.set_version(10, 0x7f);
    assert_eq!(vm0.inc_version(10, 0x7f), Some(0x00));
    assert_eq!(vm0.get_version(10), 0x00);

    // Delete & double-delete semantics.
    assert!(vm0.delete(15));
    assert!(!vm0.delete(15));
    assert!(vm0.deleted(15));
    assert_eq!(vm0.get_version(15), VERSION_DELETED);
    assert_eq!(vm0.inc_version(15, VERSION_UNINIT), None);
    assert_eq!(vm0.inc_version(15, 0x00), None);

    // Resetting deleted VID back to default_version() (0xff) revives it cleanly (commit bbb454c).
    vm0.set_version(15, vm0.default_version());
    assert!(!vm0.deleted(15));
    assert_eq!(vm0.get_version(15), VERSION_UNINIT);

    // ---- 2. Layer 1 initialization, GetContainedIDs, and revival ----
    let vm1 = TikvVersionMap::new(Arc::clone(&db), 1);
    assert_eq!(vm1.default_version(), VERSION_UNINIT);
    assert_eq!(vm1.layer_default_version(), VERSION_DELETED);

    vm1.initialize(80, 1024, 1024, Some(&[5, 25, 55, 75, 25, -3, 999]))
        .unwrap();
    assert_eq!(vm1.count(), 80);
    assert_eq!(vm1.approx_deleted_count(), 76);
    assert_eq!(vm1.get_contained_ids().unwrap(), vec![5, 25, 55, 75]);

    assert!(!vm1.deleted(5));
    assert_eq!(vm1.get_version(5), 0x00);
    assert!(vm1.deleted(6));
    assert_eq!(vm1.get_version(6), VERSION_DELETED);

    // Reviving a non-head VID on Layer 1 using vm1.default_version() must make it alive (0xff, NOT 0xfe!).
    vm1.set_version(6, vm1.default_version());
    assert!(!vm1.deleted(6));
    assert_eq!(vm1.get_version(6), VERSION_UNINIT);
    assert_eq!(vm1.get_contained_ids().unwrap(), vec![5, 6, 25, 55, 75]);

    // ---- 3. add_batch on Layer 0 and Layer 1 + persistence ----
    vm0.add_batch(10, false).unwrap(); // [60..70) alive (0xff)
    vm0.add_batch(5, true).unwrap();   // [70..75) materialized as deleted (0xfe)
    assert_eq!(vm0.count(), 75);
    assert!(!vm0.deleted(65));
    assert!(vm0.deleted(72));

    vm1.add_batch(10, true).unwrap();  // [80..90) deleted (0xfe by layer default)
    vm1.add_batch(5, false).unwrap();  // [90..95) materialized as alive (0x00)
    assert_eq!(vm1.count(), 95);
    assert!(vm1.deleted(85));
    assert!(!vm1.deleted(92));
    assert_eq!(vm1.get_version(92), 0x00);

    // Reload count metadata from vc:{layer} into fresh TikvVersionMap instances.
    let vm0_reloaded = TikvVersionMap::new(Arc::clone(&db), 0);
    vm0_reloaded
        .load_from_file(Path::new("unused_tikv"), 1024, 1024)
        .unwrap();
    assert_eq!(vm0_reloaded.count(), 75);

    // Materialized dynamic VIDs beyond a lagging peer's local `count()` are visible immediately,
    // while unallocated holes remain absent and non-deletable.
    vm0.set_version(76, VERSION_UNINIT);
    assert_eq!(vm0_reloaded.count(), 75);
    assert!(!vm0_reloaded.deleted(76));
    assert_eq!(vm0_reloaded.get_version(76), VERSION_UNINIT);
    assert!(vm0_reloaded.deleted(77));
    assert!(!vm0_reloaded.delete(77));
    assert!(vm0_reloaded.delete(76));
    assert!(!vm0_reloaded.delete(76));

    // ---- 4. Cross-region batch_get_versions ----
    vm0.delete(52);
    let batch = vm0.batch_get_versions(&[-1, 0, 10, 52, 65, 72], VersionReadPolicy::UseCache);
    assert_eq!(
        batch,
        vec![
            VERSION_DELETED, // -1 invalid
            VERSION_UNINIT,  // 0 missing -> layer 0 default (0xff)
            0x00,            // 10 wrapped to 0x00
            VERSION_DELETED, // 52 deleted in Region 2
            VERSION_UNINIT,  // 65 added alive
            VERSION_DELETED, // 72 add_batch(deleted=true)
        ]
    );

    // ---- 5. Concurrent inc_version CAS conflict + idempotent already-at-target ----
    vm0.set_version(42, 0x04);
    // Sequential idempotent check & stale check:
    assert_eq!(vm0.inc_version(42, 0x04), Some(0x05));
    assert_eq!(vm0.inc_version(42, 0x04), Some(0x05)); // already at target 0x05 -> idempotent Some(0x05)!
    assert_eq!(vm0.inc_version(42, 0x03), None);       // stale expected_old -> None!

    // 8 threads racing simultaneously on expected_old = 0x05 -> ALL 8 must return Some(0x06),
    // and stored version must be 0x06 (single logical transition!).
    let threads = 8usize;
    let bar = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let vm_ref = Arc::clone(&vm0);
        let b = Arc::clone(&bar);
        handles.push(std::thread::spawn(move || {
            b.wait();
            vm_ref.inc_version(42, 0x05)
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), Some(0x06));
    }
    assert_eq!(vm0.get_version(42), 0x06);

    // 8 threads racing with expected_old = 0xff (unconditional CAS loop): 8 * 10 = 80 increments!
    vm0.set_version(43, 0x00);
    let bar2 = Arc::new(Barrier::new(threads));
    let mut handles2 = Vec::with_capacity(threads);
    for _ in 0..threads {
        let vm_ref = Arc::clone(&vm0);
        let b = Arc::clone(&bar2);
        handles2.push(std::thread::spawn(move || {
            b.wait();
            for _ in 0..10 {
                assert!(vm_ref.inc_version(43, VERSION_UNINIT).is_some());
            }
        }));
    }
    for h in handles2 {
        h.join().unwrap();
    }
    assert_eq!(vm0.get_version(43), 80u8 & 0x7f);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_tikv_io_usable_inside_async_tokio_context() {
    let cluster = MockCluster::start_two_regions();
    let io = TikvIo::new(&cluster.pd_addresses(), "pfx", false, 256, 4).unwrap();
    let timeout = Duration::from_secs(5);

    io.put_str("async_ctx_key", b"hello_from_tokio_test", timeout)
        .unwrap();
    assert_eq!(
        io.get_str("async_ctx_key", timeout).unwrap(),
        Some(b"hello_from_tokio_test".to_vec())
    );
}

#[test]
fn test_pd_leader_failover_reconnect_and_multi_delete_and_delete_all() {
    let mut cluster = MockCluster::start_two_regions();
    let io = Arc::new(TikvIo::new(&cluster.pd_addresses(), "pfx", false, 256, 0).unwrap());
    let timeout = Duration::from_secs(5);

    assert_eq!(io.pd_leader_address(), cluster.pd2_addr);

    // Kill PD-2 and promote PD-1, then clear RegionCache so GetRegion must talk to PD again.
    cluster.kill_pd2_and_promote_pd1();
    io.region_cache().clear();

    io.put_str("v:0:0000000012", b"after_pd_failover_1", timeout)
        .unwrap();
    io.put_str("v:0:0000000072", b"after_pd_failover_2", timeout)
        .unwrap();
    assert_eq!(io.pd_leader_address(), cluster.pd1_addr);

    // Cross-region multi_delete_str.
    io.multi_delete_str(
        &[
            "v:0:0000000012".to_string(),
            "v:0:0000000072".to_string(),
        ],
        timeout,
    )
    .unwrap();
    assert_eq!(io.get_str("v:0:0000000012", timeout).unwrap(), None);
    assert_eq!(io.get_str("v:0:0000000072", timeout).unwrap(), None);

    // TikvVersionMap::delete_all across regions.
    let db: Arc<dyn KeyValueIO> = io;
    let vm = TikvVersionMap::new(db, 0);
    vm.initialize(70, 1024, 1024, None).unwrap();
    assert_eq!(vm.get_contained_ids().unwrap().len(), 70);
    vm.delete_all();
    assert!(vm.get_contained_ids().unwrap().is_empty());
}

#[test]
fn test_fileio_build_initializes_local_versions_with_tikv_enabled() {
    use sptag::Core::Common::LocalVersionMap;
    use sptag::Core::SPANN::{load_any_index, SpannIndex};
    use sptag::Core::{IVersionMap, QueryResult, VectorIndex};

    for layers in [1i32, 2] {
        let dir = tempfile::tempdir().unwrap();
        let index = SpannIndex::<u8>::new();
        index
            .set_parameter("IndexDirectory", &dir.path().to_string_lossy(), Some("Base"))
            .unwrap();
        index
            .set_parameter("DistCalcMethod", "L2", Some("Base"))
            .unwrap();
        index
            .set_parameter("IndexAlgoType", "BKT", Some("Base"))
            .unwrap();
        index
            .set_parameter("isExecute", "true", Some("SelectHead"))
            .unwrap();
        index
            .set_parameter("SelectHeadType", "Random", Some("SelectHead"))
            .unwrap();
        index
            .set_parameter("Ratio", "0.5", Some("SelectHead"))
            .unwrap();
        index
            .set_parameter("NumberOfThreads", "1", Some("SelectHead"))
            .unwrap();
        index
            .set_parameter("isExecute", "true", Some("BuildHead"))
            .unwrap();
        index
            .set_parameter("NumberOfThreads", "1", Some("BuildHead"))
            .unwrap();
        index
            .set_parameter("NeighborhoodSize", "8", Some("BuildHead"))
            .unwrap();
        index
            .set_parameter("RefineIterations", "1", Some("BuildHead"))
            .unwrap();
        index
            .set_parameter("isExecute", "true", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("BuildSsdIndex", "true", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("Storage", "FILEIO", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("Layers", &layers.to_string(), Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("NumberOfThreads", "1", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("SearchThreadNum", "1", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("AppendThreadNum", "1", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("StartFileSizeGB", "1", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("Update", "true", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("AsyncMergeInSearch", "false", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("ExcludeHead", "false", Some("BuildSSDIndex"))
            .unwrap();
        index
            .set_parameter("ReplicaCount", "2", Some("BuildSSDIndex"))
            .unwrap();

        let mut vectors = vec![0u8; 128];
        for i in 0..64usize {
            vectors[2 * i] = i as u8;
            vectors[2 * i + 1] = (2 * i) as u8;
        }
        index.build_index(&vectors, 64, 2, false).unwrap();
        assert_eq!(index.get_num_samples(), 64);

        for i in 0..64usize {
            let mut qr = QueryResult::new(&vectors[2 * i..2 * i + 2], 1, false);
            index.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, i as SizeType);
            assert_eq!(qr.results[0].dist, 0.0);
        }

        index.save_index_to_folder(dir.path()).unwrap();
        for layer in 0..(layers as usize) {
            let vm = LocalVersionMap::new();
            let vm_path = dir.path().join(format!("DeletedIDs.bin_{layer}"));
            vm.load_from_file(&vm_path, 32, 1024).unwrap();
            let mut actual = vm.get_contained_ids().unwrap();
            actual.sort_unstable();
            assert!(!actual.is_empty());
            for &vid in &actual {
                assert_eq!(vm.get_version(vid), VERSION_UNINIT);
            }
            if layer > 0 {
                assert!(actual.len() < 64);
            }
        }
        drop(index);

        let reloaded = load_any_index(dir.path()).unwrap();
        assert_eq!(reloaded.get_num_samples(), 64);
        for i in 0..64usize {
            let mut qr = QueryResult::new(&vectors[2 * i..2 * i + 2], 1, false);
            reloaded.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, i as SizeType);
            assert_eq!(qr.results[0].dist, 0.0);
        }
    }
}
