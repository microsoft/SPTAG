//! `SharedIndexState<T>` implementing `SpannParentOps` and preserving Phase 1 lock ordering.
//! Owned by Wave 2 `w2-spann-dynamic`.

use crate::Core::SPANN::id_meta_allocator::IdMetaAllocator;
use crate::Core::SPANN::extra_dynamic_searcher::ExtraDynamicSearcher;
use crate::Core::SPANN::head_generation::{
    install_head_snapshot as hg_install_snapshot, persist_head_suffix as hg_persist_suffix,
    HeadGenTracker,
};
use crate::Core::SPANN::options::Options;
use crate::Core::SPANN::stats::SearchStats;
use crate::Core::SPANN::iextra_searcher::{IExtraSearcher, SpannParentOps};
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use crate::Core::{
    BasicResult, BasicVectorSet, Dataset, DimensionType, DistCalcMethod, ErrorCode, IQuantizer,
    KeyValueIO, MetadataSet, QueryResult, ReadMostly, SizeType, SptagResult, Storage, VectorElement, VectorIndex, VectorValueType, VersionReadPolicy, WorkSpacePool,
    PAGE_SIZE, PAGE_SIZE_EX,
};
use crate::Core::Graph::{prepare_query_quantized_target, query_add_point, query_sort_result};
use crate::Core::SPANN::{FileIO, FileIOOptions, MemoryKV};
use crate::Core::Common::compute_distance_bytes;
use crate::Core::SPANN::{TikvIo, TikvIoConfig};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Weak};
use std::time::Instant;

/// Shared state owned by `SpannIndex<T>` and exposed to `IExtraSearcher` layers via `WeakParentOps<T>`.
///
/// Phase-2 Lock Hierarchy:
/// 1. `checkpoint_lock`: `AddIndex` acquires `.read()`, `Checkpoint` acquires `.write()` after `all_finished()`.
/// 2. `allocator.add_lock` (`m_dataAddLock`): acquired inside `AddIndex` to allocate `[begin, end)` VIDs + metadata,
///    released BEFORE posting search/append; acquired BEFORE `data_delete_lock.write()` in `RefineIndex`.
/// 3. `data_delete_lock` (`m_dataDeleteLock`): `.read()` in `DeleteIndex`/`ResetIndex`, `.write()` in `RefineIndex`.
/// 4. `top_local_to_global_write_lock`: writer-only `Mutex` serializing `top_local_to_global_id` + `top_global_to_local_id`
///    mutations; readers access `top_local_to_global_id` (`Dataset<SizeType>`) lock-free.
/// 5. `options`, `quantizer`, `metadata`, `top_index`, `extra_searchers`, `dynamic_searchers`: `ReadMostly`
///    lock-free atomic snapshots (`0` reader `LOCK XADD`s across NUMA sockets).
pub struct SharedIndexState<T: VectorElement> {
    pub checkpoint_lock: RwLock<()>,
    pub allocator: IdMetaAllocator,
    pub data_delete_lock: RwLock<()>,
    pub top_local_to_global_write_lock: Mutex<()>,

    pub options: Arc<ReadMostly<Options>>,
    pub top_parameters: RwLock<Vec<(String, String)>>,
    pub quantizer: Arc<ReadMostly<Option<Arc<dyn IQuantizer>>>>,
    pub metadata: ReadMostly<Option<Arc<dyn MetadataSet>>>,
    pub meta_to_vec: RwLock<Option<HashMap<Vec<u8>, SizeType>>>,

    pub top_index: Arc<ReadMostly<Option<Arc<dyn VectorIndex>>>>,
    pub numa_top_replicas: ReadMostly<Vec<Arc<dyn VectorIndex>>>,
    pub top_local_to_global_id: Dataset<SizeType>,
    pub top_global_to_local_id: DashMap<SizeType, SizeType>,

    pub shared_db: RwLock<Option<Arc<dyn KeyValueIO>>>,
    pub extra_searchers: ReadMostly<Vec<Arc<dyn IExtraSearcher>>>,
    pub dynamic_searchers: ReadMostly<Vec<Option<Arc<ExtraDynamicSearcher<T>>>>>,
    pub head_gen: Mutex<HeadGenTracker>,
    pub workspace_pool: WorkSpacePool<ExtraWorkSpace>,
    pub ready: AtomicBool,

    _marker: PhantomData<T>,
}

/// Non-owning `SpannParentOps` adapter breaking any `Arc` cycle between `SharedIndexState<T>`
/// (which holds `Vec<Arc<dyn IExtraSearcher>>`) and child `IExtraSearcher` instances, while
/// sharing cycle-free `options`, `quantizer`, and `top_index` directly so hot-path distance and
/// configuration reads execute zero `Weak::upgrade()` atomic RMWs.
pub struct WeakParentOps<T: VectorElement> {
    weak: Weak<SharedIndexState<T>>,
    options: Arc<ReadMostly<Options>>,
    quantizer: Arc<ReadMostly<Option<Arc<dyn IQuantizer>>>>,
    top_index: Arc<ReadMostly<Option<Arc<dyn VectorIndex>>>>,
}

impl<T: VectorElement> WeakParentOps<T> {
    pub fn new(state: &Arc<SharedIndexState<T>>) -> Arc<dyn SpannParentOps> {
        Arc::new(Self {
            weak: Arc::downgrade(state),
            options: Arc::clone(&state.options),
            quantizer: Arc::clone(&state.quantizer),
            top_index: Arc::clone(&state.top_index),
        })
    }

    #[inline]
    fn upgrade(&self) -> Option<Arc<SharedIndexState<T>>> {
        self.weak.upgrade()
    }
}

impl<T: VectorElement> Default for SharedIndexState<T> {
    fn default() -> Self {
        let mut opts = Options::default();
        opts.value_type = T::VALUE_TYPE;
        Self::new(opts)
    }
}

impl<T: VectorElement> SharedIndexState<T> {
    pub fn new(mut opts: Options) -> Self {
        opts.value_type = T::VALUE_TYPE;
        let vec_sz = opts.vector_size.max(0);
        let top_l2g = Dataset::new();
        top_l2g.set_name("TopLocalToGlobalID");

        Self {
            checkpoint_lock: RwLock::new(()),
            allocator: IdMetaAllocator::with_vector_size(vec_sz),
            data_delete_lock: RwLock::new(()),
            top_local_to_global_write_lock: Mutex::new(()),
            options: Arc::new(ReadMostly::new(opts)),
            top_parameters: RwLock::new(Vec::new()),
            quantizer: Arc::new(ReadMostly::new(None)),
            metadata: ReadMostly::new(None),
            meta_to_vec: RwLock::new(None),
            top_index: Arc::new(ReadMostly::new(None)),
            numa_top_replicas: ReadMostly::new(Vec::new()),
            top_local_to_global_id: top_l2g,
            top_global_to_local_id: DashMap::new(),
            shared_db: RwLock::new(None),
            extra_searchers: ReadMostly::new(Vec::new()),
            dynamic_searchers: ReadMostly::new(Vec::new()),
            head_gen: Mutex::new(HeadGenTracker::default()),
            workspace_pool: WorkSpacePool::with_factory(0, ExtraWorkSpace::default),
            ready: AtomicBool::new(false),
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn parent_handle(self: &Arc<Self>) -> Arc<dyn SpannParentOps> {
        WeakParentOps::new(self)
    }

    #[inline]
    pub fn base_square(&self) -> i32 {
        let method = self.options.read().dist_calc_method;
        if method != DistCalcMethod::L2 {
            let b = self
                .quantizer
                .read()
                .as_ref()
                .map(|q| q.get_base())
                .unwrap_or_else(T::base_value);
            b * b
        } else {
            1
        }
    }

    pub fn accurate_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let method = self.options.read().dist_calc_method;
        if method == DistCalcMethod::L2 {
            return self.compute_distance(p_x, p_y);
        }
        let base_sq = self.base_square() as f32;
        let xy = base_sq - self.compute_distance(p_x, p_y);
        if method == DistCalcMethod::InnerProduct {
            return 1.0 - xy;
        }
        let xx = (base_sq - self.compute_distance(p_x, p_x)).max(1e-12);
        let yy = (base_sq - self.compute_distance(p_y, p_y)).max(1e-12);
        1.0 - xy / (xx.sqrt() * yy.sqrt())
    }

    pub fn rent_extra_workspace(&self) -> ExtraWorkSpace {
        match self.workspace_pool.try_rent() {
            Some(mut ws) => {
                self.init_workspace(&mut ws, true);
                ws
            }
            None => {
                let mut ws = ExtraWorkSpace::default();
                self.init_workspace(&mut ws, false);
                ws
            }
        }
    }

    pub fn return_extra_workspace(&self, mut ws: ExtraWorkSpace) {
        ws.filter_func = None;
        self.workspace_pool.return_workspace(ws);
    }

    /// Lock-free mapping from `top_index` local VID to global VID (`Dataset<SizeType>` uses atomic Acquire loads).
    #[inline]
    pub fn map_top_local_to_global(&self, local_vid: SizeType) -> Option<SizeType> {
        if local_vid < 0 {
            return None;
        }
        self.top_local_to_global_id
            .with_row(local_vid, |r| r[0])
    }

    /// Rebuilds `top_global_to_local_id` from `top_local_to_global_id` under writer lock.
    pub fn rebuild_top_global_to_local(&self, count: SizeType) {
        use rayon::prelude::*;
        let _wg = self.top_local_to_global_write_lock.lock();
        self.top_global_to_local_id.clear();
        let rows = count.min(self.top_local_to_global_id.rows());
        if rows >= 65_536 {
            (0..rows).into_par_iter().for_each(|i| {
                if let Some(gid) = self.top_local_to_global_id.with_row(i, |r| r[0]) {
                    if gid >= 0 {
                        self.top_global_to_local_id.insert(gid, i);
                    }
                }
            });
        } else {
            for i in 0..rows {
                if let Some(gid) = self.top_local_to_global_id.with_row(i, |r| r[0]) {
                    if gid >= 0 {
                        self.top_global_to_local_id.insert(gid, i);
                    }
                }
            }
        }
    }

    /// Adjusts `posting_page_limit` & `search_posting_page_limit` to fit `posting_vector_limit`
    /// before opening `FileIO` or constructing `ExtraDynamicSearcher`.
    pub fn ensure_posting_page_limits(&self) -> (usize, usize) {
        let stored_vec_bytes = self.stored_vector_bytes();
        let vec_info_size = std::mem::size_of::<SizeType>() + 1 + stored_vec_bytes.max(1);
        self.options.update(|opts| {
            let min_pages = ((opts.posting_vector_limit.max(1) as usize) * vec_info_size)
                .div_ceil(PAGE_SIZE) as i32;
            if opts.posting_page_limit < min_pages {
                opts.posting_page_limit = min_pages;
            }
            if opts.search_posting_page_limit < opts.posting_page_limit {
                opts.search_posting_page_limit = opts.posting_page_limit;
            }
            (
                opts.posting_page_limit.max(1) as usize,
                opts.search_posting_page_limit.max(1) as usize,
            )
        })
    }

    /// Exact port of `SPANNIndex::SearchDiskIndex` (`SPANNIndex.cpp`).
    pub fn search_disk_index_internal(
        &self,
        query: &mut QueryResult,
        mut stats: Option<&mut SearchStats>,
        to_layer: usize,
        ws_opt: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        let searchers: &[Arc<dyn IExtraSearcher>] = self.extra_searchers.load();
        if searchers.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }
        if to_layer >= searchers.len() {
            return Ok(());
        }

        let g = self.options.load();
        let internal_num = g.search_internal_result_num.max(1) as usize;
        let storage = g.storage;
        let quantizer = self.quantizer.load();

        let mut owned_ws: Option<ExtraWorkSpace> = None;
        let ex_ws: &mut ExtraWorkSpace = match ws_opt {
            Some(existing) => existing,
            None => {
                let mut rented = self.rent_extra_workspace();
                rented.version_read_policy = VersionReadPolicy::BypassCacheNoFill;
                owned_ws = Some(rented);
                owned_ws.as_mut().unwrap()
            }
        };

        let result_cap = internal_num.max(query.result_num);
        let mut local_results = QueryResult::new(&query.target, result_cap, query.with_meta);
        local_results.quantized_target = query.quantized_target.clone();
        if let Some(ref q) = quantizer {
            prepare_query_quantized_target(&mut local_results, q);
        }

        let mut head_candidates: Vec<BasicResult> = Vec::with_capacity(internal_num);
        let mut j = 0usize;
        for res in &query.results {
            if res.vid == -1 {
                break;
            }
            if j < internal_num {
                local_results.results[j] = res.clone();
                head_candidates.push(res.clone());
                j += 1;
            }
        }
        query.reset();

        for layer in (to_layer..searchers.len()).rev() {
            let searcher = &searchers[layer];
            let is_target_layer = layer == to_layer;

            let setup_start = Instant::now();
            ex_ws.deduper.clear();
            ex_ws.posting_ids.clear();

            for i in 0..internal_num.min(local_results.results.len()) {
                let vid = local_results.results[i].vid;
                if vid != -1 {
                    ex_ws.posting_ids.push(vid);
                }
            }
            let setup_latency_ms = setup_start.elapsed().as_secs_f64() * 1000.0;

            local_results.reset();
            ex_ws.pending_head_candidates.clear();
            ex_ws.prefetched_head_versions.clear();
            if is_target_layer && storage == Storage::TIKVIO && !head_candidates.is_empty() {
                ex_ws
                    .pending_head_candidates
                    .extend_from_slice(&head_candidates);
            }
            let step_res = searcher.search_index(
                ex_ws,
                &mut local_results,
                stats.as_deref_mut(),
                None,
                None,
                is_target_layer,
            );
            ex_ws.pending_head_candidates.clear();
            if let Err(err) = step_res {
                if let Some(rented) = owned_ws {
                    self.return_extra_workspace(rented);
                }
                return Err(err);
            }
            if !is_target_layer && result_cap > internal_num {
                query_sort_result(&mut local_results);
            }

            if let Some(st) = stats.as_deref_mut() {
                st.ex_set_up_latency += setup_latency_ms;
                if SearchStats::is_valid_breakdown_layer(layer) {
                    st.layer_setup_latency[layer] += setup_latency_ms;
                }
            }
        }

        // Re-insert head candidates that are still alive in `to_layer` only if not already
        // evaluated inside `to_layer` postings (`ex_ws.deduper`), eliminating a 2 MB per-query `OptHashPosVector` alloc!
        if !head_candidates.is_empty() {
            let cap_n = result_cap.min(local_results.results.len());
            if storage == Storage::STATIC {
                for head in &head_candidates {
                    let worst = local_results.results.first().map(|r| r.dist).unwrap_or(f32::MAX);
                    if head.dist <= worst
                        && !ex_ws.deduper.check_and_set(head.vid)
                        && !local_results.results[..cap_n].iter().any(|r| r.vid == head.vid)
                    {
                        query_add_point(&mut local_results, head.vid, head.dist);
                    }
                }
            } else {
                let worst = local_results.results.first().map(|r| r.dist).unwrap_or(f32::MAX);
                let mut unchecked_heads: Vec<BasicResult> = Vec::new();
                for head in &head_candidates {
                    if head.dist <= worst
                        && !ex_ws.deduper.check_and_set(head.vid)
                        && !local_results.results[..cap_n].iter().any(|r| r.vid == head.vid)
                    {
                        unchecked_heads.push(head.clone());
                    }
                }
                if !unchecked_heads.is_empty() {
                    if storage == Storage::TIKVIO {
                        let mut missing_heads: Vec<BasicResult> = Vec::new();
                        for head in unchecked_heads {
                            if let Some(&(_, ver)) = ex_ws
                                .prefetched_head_versions
                                .iter()
                                .find(|&&(id, _)| id == head.vid)
                            {
                                if ver != crate::Core::VERSION_DELETED {
                                    query_add_point(&mut local_results, head.vid, head.dist);
                                }
                            } else {
                                missing_heads.push(head);
                            }
                        }
                        if !missing_heads.is_empty() {
                            let head_ids: Vec<SizeType> =
                                missing_heads.iter().map(|h| h.vid).collect();
                            let dynamic = self
                                .dynamic_searchers
                                .load()
                                .get(to_layer)
                                .and_then(Option::as_ref)
                                .ok_or(ErrorCode::EmptyIndex)?;
                            let alive_flags =
                                dynamic.try_contain_samples(&head_ids, ex_ws.version_read_policy)?;
                            for (head, &alive) in missing_heads.iter().zip(alive_flags.iter()) {
                                if alive != 0 {
                                    query_add_point(&mut local_results, head.vid, head.dist);
                                }
                            }
                        }
                    } else {
                        let head_ids: Vec<SizeType> =
                            unchecked_heads.iter().map(|h| h.vid).collect();
                        let alive_flags =
                            searchers[to_layer].contain_samples(&head_ids, ex_ws.version_read_policy);
                        for (head, &alive) in unchecked_heads.iter().zip(alive_flags.iter()) {
                            if alive != 0 {
                                query_add_point(&mut local_results, head.vid, head.dist);
                            }
                        }
                    }
                }
                ex_ws.prefetched_head_versions.clear();
            }
        }

        if let Some(rented) = owned_ws {
            self.return_extra_workspace(rented);
        }

        for i in 0..result_cap.min(local_results.results.len()) {
            let res = &local_results.results[i];
            if res.vid == -1 {
                continue;
            }
            query_add_point(query, res.vid, res.dist);
        }
        query_sort_result(query);
        Ok(())
    }

    /// Returns the socket-local `HeadIndex` replica for the calling CPU when multi-socket NUMA
    /// replication is active, falling back to `top_index`.
    #[inline]
    pub fn current_numa_top(&self) -> Option<&dyn VectorIndex> {
        let reps = self.numa_top_replicas.load();
        if reps.len() > 1 {
            let idx = crate::Core::Common::numa_utils::NumaTopology::get()
                .current_node_idx()
                .min(reps.len() - 1);
            return Some(reps[idx].as_ref());
        }
        self.top_index.load().as_deref()
    }

    /// Builds one socket-local `HeadIndex` replica per online NUMA node (`MPOL_PREFERRED` + `MADV_HUGEPAGE`)
    /// when multi-socket topology, multi-node CPU affinity, and ample free system memory are detected.
    pub fn refresh_numa_top_replicas(&self) {
        let Some(primary) = self.top_index.load().clone() else {
            self.numa_top_replicas.store(Vec::new());
            return;
        };
        let topo = crate::Core::Common::numa_utils::NumaTopology::get();
        let multi_socket_allowed = {
            #[cfg(target_os = "linux")]
            {
                let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                if unsafe {
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask)
                } == 0
                {
                    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
                    let active_nodes = topo
                        .nodes()
                        .iter()
                        .filter(|n| {
                            n.cpus
                                .iter()
                                .any(|&c| c < max_cpus && unsafe { libc::CPU_ISSET(c, &mask) })
                        })
                        .count();
                    active_nodes >= 2
                } else {
                    topo.is_multi_node()
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                topo.is_multi_node()
            }
        };
        let mem_bytes = primary.estimated_memory_bytes();
        if !topo.is_multi_node()
            || !multi_socket_allowed
            || mem_bytes < 16 * 1024 * 1024
            || !crate::Core::Common::numa_utils::should_replicate_head_across_numa(
                mem_bytes,
                topo.num_nodes(),
                8usize << 30,
            )
        {
            self.numa_top_replicas.store(Vec::new());
            return;
        }
        let n_nodes = topo.num_nodes();
        let mut built: Vec<Option<Arc<dyn VectorIndex>>> = vec![None; n_nodes];
        std::thread::scope(|s| {
            for (ni, slot) in built.iter_mut().enumerate() {
                let src = Arc::clone(&primary);
                s.spawn(move || {
                    let _ = topo.pin_current_thread_to_node(ni);
                    let os_nid = topo.node_id_at(ni);
                    *slot = src.clone_for_numa_node(os_nid);
                });
            }
        });
        if built.iter().all(|r| r.is_some()) {
            let reps: Vec<Arc<dyn VectorIndex>> = built.into_iter().map(|r| r.unwrap()).collect();
            self.top_index.store(Some(Arc::clone(&reps[0])));
            self.numa_top_replicas.store(reps);
        } else {
            self.numa_top_replicas.store(Vec::new());
        }
    }

    /// Exact port of `SPANNIndex::SearchHeadIndex` (`SPANNIndex.cpp`).
    pub fn search_head_index_internal(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws_opt: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        self.search_head_index_internal_mc(query, to_layer, ws_opt, 0)
    }

    pub fn search_head_index_internal_mc(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws_opt: Option<&mut ExtraWorkSpace>,
        max_check_override: i32,
    ) -> SptagResult<()> {
        let top = self.current_numa_top().ok_or(ErrorCode::EmptyIndex)?;
        let opts_load = self.options.load();
        let num_extra_layers = self.extra_searchers.load().len();
        let need_qt = to_layer < num_extra_layers;
        let internal_num = if need_qt {
            opts_load.search_internal_result_num.max(1) as usize
        } else {
            query.result_num.max(1)
        };
        let head_beam = if max_check_override > 0 && !need_qt {
            internal_num
        } else {
            internal_num.max(opts_load.head_search_beam.max(0) as usize)
        };
        let mixed_scale = opts_load.mixed_query_scale;
        let quantizer = self.quantizer.load();

        let search_top_ref = |qr: &mut QueryResult,
                              quantizer: &Option<Arc<dyn IQuantizer>>,
                              head_beam: usize,
                              mixed_scale: f32,
                              need_qt: bool|
         -> SptagResult<()> {
            search_top_index_mixed_mc(
                top,
                qr,
                quantizer,
                head_beam,
                mixed_scale,
                0.0,
                need_qt,
                max_check_override,
            )
        };
        if query.result_num >= internal_num {
            search_top_ref(query, &quantizer, head_beam, mixed_scale, need_qt)?;
            {
                let n = query.result_num.min(query.results.len());
                for res in &mut query.results[..n] {
                    if res.vid == -1 {
                        break;
                    }
                    res.vid = self
                        .top_local_to_global_id
                        .with_row(res.vid, |r| r[0])
                        .unwrap_or(-1);
                }
            }
            if need_qt {
                self.search_disk_index_internal(query, None, to_layer, ws_opt)?;
            }
        } else {
            let mut internal_qr = QueryResult::new(&query.target, internal_num, query.with_meta);
            internal_qr.quantized_target = query.quantized_target.clone();
            search_top_ref(
                &mut internal_qr,
                &quantizer,
                head_beam,
                mixed_scale,
                need_qt,
            )?;
            {
                for res in &mut internal_qr.results[..internal_num] {
                    if res.vid == -1 {
                        break;
                    }
                    res.vid = self
                        .top_local_to_global_id
                        .with_row(res.vid, |r| r[0])
                        .unwrap_or(-1);
                }
            }
            if need_qt {
                self.search_disk_index_internal(&mut internal_qr, None, to_layer, ws_opt)?;
            }
            let copy_n = query
                .result_num
                .min(query.results.len())
                .min(internal_qr.results.len());
            query.results[..copy_n].clone_from_slice(&internal_qr.results[..copy_n]);
        }
        Ok(())
    }
}

/// Searches `top` (`HeadIndex`), transparently handling mixed-precision SPANN where `top` is
/// unquantized (`Int8` or `Float`) while lower SSD posting layers use a `RaBitQ` quantizer.
pub(crate) fn search_top_index_mixed(
    top: &dyn VectorIndex,
    query: &mut QueryResult,
    quantizer: &Option<Arc<dyn IQuantizer>>,
    head_beam: usize,
    mixed_query_scale: f32,
    query_rng_factor: f32,
    need_quantized_target: bool,
) -> SptagResult<()> {
    search_top_index_mixed_mc(
        top,
        query,
        quantizer,
        head_beam,
        mixed_query_scale,
        query_rng_factor,
        need_quantized_target,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_top_index_mixed_mc(
    top: &dyn VectorIndex,
    query: &mut QueryResult,
    quantizer: &Option<Arc<dyn IQuantizer>>,
    head_beam: usize,
    mixed_query_scale: f32,
    query_rng_factor: f32,
    need_quantized_target: bool,
    max_check_override: i32,
) -> SptagResult<()> {
    let run_top_search = |qr: &mut QueryResult| -> SptagResult<()> {
        if max_check_override > 0 {
            top.search_index_with_max_check(qr, max_check_override, false)
        } else {
            top.search_index(qr, false)
        }
    };
    let eff_beam = if query_rng_factor > 0.0 {
        head_beam.max(query.result_num.saturating_mul(2))
    } else {
        head_beam
    };
    let dim = top.get_feature_dim().max(0) as usize;
    if top.get_quantizer().is_none() && top.get_vector_value_type() == VectorValueType::Int8 && dim > 0 {
        if query.target.len() == dim * std::mem::size_of::<f32>() {
            let f_slice: &[f32] = bytemuck::cast_slice(&query.target);
            let is_l2 = top.get_dist_calc_method() == DistCalcMethod::L2;
            let scale = if !is_l2 && mixed_query_scale > 0.0 {
                mixed_query_scale
            } else {
                127.0
            };
            let mut stack_i8 = [0i8; 1024];
            let mut heap_i8: Vec<i8>;
            let i8_slice: &mut [i8] = if dim <= 1024 {
                &mut stack_i8[..dim]
            } else {
                heap_i8 = vec![0i8; dim];
                &mut heap_i8[..]
            };
            for i in 0..dim {
                i8_slice[i] = (f_slice[i] * scale).round().clamp(-128.0, 127.0) as i8;
            }
            let beam = query.result_num.max(eff_beam);
            let mut i8_qr = QueryResult::new(bytemuck::cast_slice(i8_slice), beam, false);
            run_top_search(&mut i8_qr)?;
            let copy_n = query
                .result_num
                .min(query.results.len())
                .min(i8_qr.results.len());
            if query_rng_factor > 0.0 && beam > copy_n {
                top.diversify_candidates(&mut i8_qr.results, copy_n, query_rng_factor);
            }
            let ip_denom = scale * 127.0;
            let has_q = quantizer.is_some();
            let prior_qt = query.quantized_target.take();
            query.reset();
            query.quantized_target = prior_qt;
            for i in 0..copy_n {
                let mut r = i8_qr.results[i].clone();
                if r.vid != -1 && has_q {
                    if is_l2 || (scale - 127.0).abs() <= f32::EPSILON {
                        r.dist /= 16129.0;
                    } else {
                        r.dist = 1.0 - (16129.0 - r.dist) / ip_denom;
                    }
                }
                query.results[i] = r;
            }
            if need_quantized_target && query.quantized_target.is_none() {
                if let Some(ref q) = quantizer {
                    prepare_query_quantized_target(query, q);
                }
            }
            return Ok(());
        } else if query.target.len() == dim {
            let beam = query.result_num.max(eff_beam);
            let has_q = quantizer.is_some();
            if beam <= query.result_num && !query.with_meta {
                let prior_qt = query.quantized_target.take();
                run_top_search(query)?;
                query.quantized_target = prior_qt;
                if has_q {
                    let n = query.result_num.min(query.results.len());
                    for r in &mut query.results[..n] {
                        if r.vid == -1 {
                            break;
                        }
                        r.dist /= 16129.0;
                    }
                }
            } else {
                let mut i8_qr = QueryResult::new(&query.target, beam, false);
                run_top_search(&mut i8_qr)?;
                let copy_n = query
                    .result_num
                    .min(query.results.len())
                    .min(i8_qr.results.len());
                if query_rng_factor > 0.0 && beam > copy_n {
                    top.diversify_candidates(&mut i8_qr.results, copy_n, query_rng_factor);
                }
                let prior_qt = query.quantized_target.take();
                query.reset();
                query.quantized_target = prior_qt;
                for i in 0..copy_n {
                    let mut r = i8_qr.results[i].clone();
                    if r.vid != -1 && has_q {
                        r.dist /= 16129.0;
                    }
                    query.results[i] = r;
                }
            }
            if need_quantized_target && query.quantized_target.is_none() {
                if let Some(ref q) = quantizer {
                    let mut stack_f = [0.0_f32; 1024];
                    let mut heap_f: Vec<f32>;
                    let f_tmp: &mut [f32] = if dim <= 1024 {
                        &mut stack_f[..dim]
                    } else {
                        heap_f = vec![0.0_f32; dim];
                        &mut heap_f[..]
                    };
                    for (dst, &src) in f_tmp.iter_mut().zip(query.target.iter()) {
                        *dst = ((src as i8) as f32) / 127.0;
                    }
                    let mut tmp_qr = QueryResult::new(bytemuck::cast_slice(f_tmp), 1, false);
                    prepare_query_quantized_target(&mut tmp_qr, q);
                    query.quantized_target = tmp_qr.quantized_target;
                }
            }
            return Ok(());
        }
    }

    if top.get_quantizer().is_none() && query.target.is_empty() {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    if (need_quantized_target || top.get_quantizer().is_some()) && !query.target.is_empty() {
        if let Some(ref q) = quantizer {
            prepare_query_quantized_target(query, q);
        }
    }
    if query.result_num < eff_beam {
        let mut beam_qr = QueryResult::new(&query.target, eff_beam, false);
        if top.get_quantizer().is_some() {
            beam_qr.quantized_target = query.quantized_target.clone();
        }
        run_top_search(&mut beam_qr)?;
        let copy_n = query
            .result_num
            .min(query.results.len())
            .min(beam_qr.results.len());
        if query_rng_factor > 0.0 && eff_beam > copy_n {
            top.diversify_candidates(&mut beam_qr.results, copy_n, query_rng_factor);
        }
        query.results[..copy_n].clone_from_slice(&beam_qr.results[..copy_n]);
        if query.quantized_target.is_none() {
            query.quantized_target = beam_qr.quantized_target;
        }
        Ok(())
    } else if top.get_quantizer().is_none() && query.quantized_target.is_some() {
        let saved_qt = query.quantized_target.take();
        let res = run_top_search(query);
        query.quantized_target = saved_qt;
        res
    } else {
        run_top_search(query)
    }
}

impl<T: VectorElement> SpannParentOps for SharedIndexState<T> {
    #[inline]
    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let g = self.options.load();
        let method = g.dist_calc_method;
        let dim = g.dim.max(0) as usize;
        if let Some(q) = self.quantizer.load().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance(p_x, p_y),
                _ => q.cosine_distance(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    #[inline]
    fn compute_stored_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let g = self.options.load();
        let method = g.dist_calc_method;
        let dim = g.dim.max(0) as usize;
        if let Some(q) = self.quantizer.load().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance_sdc(p_x, p_y),
                _ => q.cosine_distance_sdc(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    #[inline]
    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.quantizer.load().clone()
    }

    #[inline]
    fn quantizer_ref(&self) -> Option<&Arc<dyn IQuantizer>> {
        self.quantizer.load().as_ref()
    }

    #[inline]
    fn options_ref(&self) -> &Options {
        self.options.load()
    }

    #[inline]
    fn dist_calc_method(&self) -> DistCalcMethod {
        self.options.load().dist_calc_method
    }

    #[inline]
    fn value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    #[inline]
    fn feature_dim(&self) -> DimensionType {
        if let Some(top) = self.top_index.load().as_ref() {
            let d = top.get_feature_dim();
            if d > 0 {
                return d;
            }
        }
        self.options.load().dim
    }

    #[inline]
    fn stored_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.load().as_ref() {
            q.num_subvectors().max(1) as usize
        } else {
            let dim = self.options.load().dim.max(0) as usize;
            dim * std::mem::size_of::<T>()
        }
    }

    #[inline]
    fn raw_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.load().as_ref() {
            q.reconstruct_size()
        } else {
            let dim = self.options.load().dim.max(0) as usize;
            dim * std::mem::size_of::<T>()
        }
    }

    #[inline]
    fn data_block_size(&self) -> SizeType {
        self.options.load().dataset_rows_in_block.max(1024)
    }

    #[inline]
    fn data_capacity(&self) -> SizeType {
        self.options.load().dataset_capacity
    }

    fn get_metadata_bytes(&self, vid: SizeType) -> Option<Vec<u8>> {
        self.metadata.load().as_ref()?.get_metadata(vid)
    }

    fn init_workspace(&self, ws: &mut ExtraWorkSpace, clear: bool) {
        let g = self.options.read();
        let block_io = g.storage != Storage::STATIC;
        let max_pages = (g.posting_page_limit.max(g.search_posting_page_limit) + g.buffer_length)
            .max(1) as usize;
        let max_page_bytes = max_pages << PAGE_SIZE_EX;
        if clear {
            ws.clear(
                g.search_internal_result_num.max(1) as usize,
                max_page_bytes,
                block_io,
                g.enable_data_compression,
            );
        } else {
            let (dedup_mc, dedup_exp) = if self.quantizer.load().is_some() {
                (2048, 2)
            } else {
                (g.max_check.max(16), g.hash_exp)
            };
            ws.initialize(
                dedup_mc,
                dedup_exp,
                g.search_internal_result_num.max(g.reassign_k).max(1) as usize,
                max_page_bytes,
                block_io,
                g.enable_data_compression,
            );
        }
    }

    fn prepare_db(&self, layer: usize) -> SptagResult<Arc<dyn KeyValueIO>> {
        let (posting_page_limit, search_posting_page_limit) = self.ensure_posting_page_limits();
        let opts = self.options.read().clone();

        match opts.storage {
            Storage::FILEIO | Storage::SPDKIO => {
                if opts.index_directory == ":memory:" || opts.ssd_mapping_file == ":memory:" {
                    return Ok(Arc::new(MemoryKV::new()));
                }

                let blocks_per_gb = 1i64 << (30 - PAGE_SIZE_EX);
                let max_blocks = (opts.max_file_size.max(1) as i64) * blocks_per_gb;
                let vec_info_size =
                    std::mem::size_of::<SizeType>() + 1 + self.stored_vector_bytes().max(1);
                let est_bytes = (opts.vector_size.max(64) as usize)
                    .saturating_mul(opts.replica_count.max(1) as usize)
                    .saturating_mul(vec_info_size);
                let raw_est_blocks = ((est_bytes / PAGE_SIZE) as i64).max(256);
                let cfg_start_blocks = (opts.start_file_size.max(1) as i64) * blocks_per_gb;
                let cfg_growth_blocks = (opts.growth_file_size.max(1) as i64) * blocks_per_gb;
                let (start_blocks, growth_blocks) = if opts.vector_size >= 100_000 {
                    (
                        raw_est_blocks.max(cfg_start_blocks).min(max_blocks),
                        cfg_growth_blocks.max(65_536).min(max_blocks),
                    )
                } else {
                    (
                        raw_est_blocks.min(cfg_start_blocks).min(max_blocks).max(64),
                        raw_est_blocks.clamp(1024, 65_536).min(max_blocks),
                    )
                };

                let mut fio_opts = FileIOOptions::new(&opts.index_directory)
                    .with_mapping_file(&opts.ssd_mapping_file)
                    .with_layer(layer)
                    .with_page_limits(posting_page_limit, opts.buffer_length.max(1) as usize)
                    .with_block_pool(start_blocks, growth_blocks, max_blocks)
                    .with_disable_checkpoint(opts.disable_checkpoint);
                fio_opts.search_posting_page_limit = search_posting_page_limit;
                fio_opts.spdk_batch_size = opts.spdk_batch_size.max(1) as usize;
                let cpp_aio_contexts = opts
                    .io_threads
                    .max(
                        2 * opts.search_thread_num.max(opts.ssd_number_of_threads)
                            + (opts.layers + 1)
                                * (opts.insert_thread_num
                                    + opts.reassign_thread_num
                                    + opts.append_thread_num),
                    )
                    .clamp(64, 256) as usize;
                fio_opts.aio_context_count = cpp_aio_contexts;
                fio_opts.growth_threshold = opts.grow_threshold;
                fio_opts.enable_checksum = opts.checksum_check;
                fio_opts.checksum_in_multiget = opts.checksum_in_read;
                fio_opts.enable_compression = opts.enable_data_compression;
                fio_opts.use_dict = opts.enable_dict_training;

                if opts.cache_size > 0 {
                    fio_opts = fio_opts.with_cache(
                        (opts.cache_size as usize) << 30,
                        opts.cache_shards.max(1) as usize,
                    );
                }
                if opts.recovery && !opts.persistent_buffer_path.is_empty() {
                    fio_opts = fio_opts.with_recovery(&opts.persistent_buffer_path);
                } else if !opts.persistent_buffer_path.is_empty() {
                    fio_opts.persistent_buffer_path =
                        Some(PathBuf::from(&opts.persistent_buffer_path));
                }

                Ok(Arc::new(FileIO::open(fio_opts)?))
            }
            Storage::ROCKSDBIO => {
                if opts.index_directory == ":memory:"
                    || opts.kv_file == ":memory:"
                    || opts.index_directory.is_empty()
                {
                    if opts.recovery && !opts.persistent_buffer_path.is_empty() {
                        if let Ok(kv) = MemoryKV::load_checkpoint(&opts.persistent_buffer_path) {
                            return Ok(Arc::new(kv));
                        }
                    }
                    return Ok(Arc::new(MemoryKV::new()));
                }

                let mut fio_opts = FileIOOptions::new(&opts.index_directory)
                    .with_mapping_file(&opts.kv_file)
                    .with_layer(layer)
                    .with_page_limits(posting_page_limit, opts.buffer_length.max(1) as usize)
                    .with_block_pool(512, 2048, 1 << 22)
                    .with_disable_checkpoint(opts.disable_checkpoint);
                fio_opts.search_posting_page_limit = search_posting_page_limit;
                fio_opts.spdk_batch_size = opts.spdk_batch_size.max(1) as usize;
                if opts.recovery && !opts.persistent_buffer_path.is_empty() {
                    fio_opts = fio_opts.with_recovery(&opts.persistent_buffer_path);
                }
                Ok(Arc::new(FileIO::open(fio_opts)?))
            }
            Storage::TIKVIO => {
                if opts.tikv_pd_addresses == ":memory:" || opts.tikv_pd_addresses.trim().is_empty()
                {
                    return Ok(Arc::new(MemoryKV::new()));
                }
                let prefix = if opts.share_db {
                    opts.tikv_key_prefix.clone()
                } else {
                    format!("{}_{}", opts.tikv_key_prefix, layer)
                };
                let cfg = TikvIoConfig {
                    pd_addresses: opts.tikv_pd_addresses.clone(),
                    key_prefix: prefix,
                    use_multi_chunk_posting: opts.use_multi_chunk_posting,
                    posting_count_cache_capacity: opts.posting_count_cache_capacity.max(1) as usize,
                    async_rpc_max_inflight: opts.async_rpc_max_inflight.max(0) as usize,
                    ..TikvIoConfig::default()
                };
                Ok(Arc::new(TikvIo::from_config(cfg)?))
            }
            Storage::STATIC | Storage::Undefined => Err(ErrorCode::Undefined),
        }
    }

    fn top_index(&self) -> Option<Arc<dyn VectorIndex>> {
        self.top_index.read().clone()
    }

    fn set_top_index(&self, idx: Option<Arc<dyn VectorIndex>>) {
        self.top_index.store(idx);
    }

    fn extra_layer_count(&self) -> usize {
        self.extra_searchers.load().len()
    }

    fn get_top_sample_bytes(
        &self,
        local_or_global_vid: SizeType,
        by_global_id: bool,
    ) -> Option<Vec<u8>> {
        let local_id = if by_global_id {
            *self.top_global_to_local_id.get(&local_or_global_vid)?
        } else {
            local_or_global_vid
        };
        if local_id < 0 {
            return None;
        }
        let top_guard = self.top_index.load();
        top_guard.as_ref()?.get_sample_bytes(local_id)
    }

    fn contain_sample_in_layer(&self, vid: SizeType, layer: usize) -> bool {
        if vid < 0 {
            return false;
        }
        let searchers = self.extra_searchers.load();
        if layer < searchers.len() {
            return searchers[layer].contain_sample(vid);
        }

        let Some(local_id) = self.top_global_to_local_id.get(&vid).map(|v| *v) else {
            return false;
        };
        self.top_index
            .load()
            .as_ref()
            .is_some_and(|top| top.contain_sample(local_id))
    }

    fn get_head_index_mapping(&self, to_layer: usize) -> SptagResult<Vec<SizeType>> {
        let searcher_opt = self.extra_searchers.read().get(to_layer).cloned();
        if let Some(searcher) = searcher_opt {
            return searcher.get_contained_ids();
        }

        let top = self
            .top_index
            .load()
            .as_ref()
            .ok_or(ErrorCode::EmptyIndex)?;
        let rows = self.top_local_to_global_id.rows();
        let mut gids = Vec::with_capacity(rows.max(0) as usize);
        for i in 0..rows {
            if top.contain_sample(i) {
                if let Some(gid) = self.top_local_to_global_id.with_row(i, |r| r[0]) {
                    gids.push(gid);
                }
            }
        }
        Ok(gids)
    }

    fn snapshot_top_local_to_global_slots(&self) -> Vec<SizeType> {
        let _wg = self.top_local_to_global_write_lock.lock();
        let rows = self.top_local_to_global_id.rows();
        let mut slots = Vec::with_capacity(rows.max(0) as usize);
        for i in 0..rows {
            slots.push(
                self.top_local_to_global_id
                    .with_row(i, |r| r[0])
                    .unwrap_or(-1),
            );
        }
        slots
    }

    fn replace_top_local_to_global_slots(&self, new_slots: &[SizeType]) {
        let _wg = self.top_local_to_global_write_lock.lock();
        let opts = self.options.read();
        self.top_local_to_global_id.initialize(
            new_slots.len() as SizeType,
            1,
            opts.dataset_rows_in_block,
            opts.dataset_capacity,
            Some(new_slots),
        );
        self.top_global_to_local_id.clear();
        for (i, &gid) in new_slots.iter().enumerate() {
            if gid >= 0 {
                self.top_global_to_local_id.insert(gid, i as SizeType);
            }
        }
    }

    fn add_head_index(
        &self,
        vector_bytes: &[u8],
        vid: SizeType,
        _version: u8,
        dim: DimensionType,
        to_layer: usize,
        ws: &mut ExtraWorkSpace,
    ) -> SptagResult<()> {
        if let Some(searcher) = self.extra_searchers.load().get(to_layer) {
            let (vt, vdim) = if let Some(q) = self.quantizer.load().as_ref() {
                (VectorValueType::UInt8, q.num_subvectors())
            } else {
                (T::VALUE_TYPE, dim)
            };
            let vs = BasicVectorSet::from_bytes(vector_bytes.to_vec(), vt, vdim, 1)?;
            return searcher.add_index(ws, &vs, vid, false);
        }

        let top = self
            .top_index
            .load()
            .as_ref()
            .cloned()
            .ok_or(ErrorCode::EmptyIndex)?;

        let converted_buf: Vec<u8>;
        let (head_bytes, stored_dim): (&[u8], DimensionType) = if top.get_quantizer().is_some() {
            let sub = self
                .quantizer
                .load()
                .as_ref()
                .map(|q| q.num_subvectors())
                .unwrap_or(dim);
            let expected_bytes = sub.max(1) as usize;
            if vector_bytes.len() != expected_bytes {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            (vector_bytes, sub)
        } else if let Some(q) = self.quantizer.load().as_ref() {
            let feat_dim = top.get_feature_dim().max(dim).max(1) as usize;
            let elem_sz = match top.get_vector_value_type() {
                VectorValueType::Float => 4usize,
                VectorValueType::Int16 => 2usize,
                VectorValueType::Int8 | VectorValueType::UInt8 => 1usize,
                VectorValueType::Undefined => 0usize,
            };
            let expected_raw_bytes = feat_dim * elem_sz;
            if vector_bytes.len() == q.num_subvectors().max(1) as usize {
                let mut rec_f32 = vec![0.0_f32; feat_dim];
                q.reconstruct_vector(vector_bytes, bytemuck::cast_slice_mut(&mut rec_f32));
                converted_buf = match top.get_vector_value_type() {
                    VectorValueType::Int8 => {
                        let v: Vec<i8> = rec_f32
                            .iter()
                            .map(|&x| (x * 127.0).round().clamp(-128.0, 127.0) as i8)
                            .collect();
                        bytemuck::cast_slice(&v).to_vec()
                    }
                    VectorValueType::Int16 => {
                        let v: Vec<i16> = rec_f32
                            .iter()
                            .map(|&x| x.round().clamp(-32768.0, 32767.0) as i16)
                            .collect();
                        bytemuck::cast_slice(&v).to_vec()
                    }
                    VectorValueType::UInt8 => rec_f32
                        .iter()
                        .map(|&x| x.round().clamp(0.0, 255.0) as u8)
                        .collect(),
                    _ => bytemuck::cast_slice(&rec_f32).to_vec(),
                };
                (&converted_buf, feat_dim as DimensionType)
            } else if expected_raw_bytes > 0 && vector_bytes.len() == expected_raw_bytes {
                (vector_bytes, feat_dim as DimensionType)
            } else {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
        } else {
            let expected_bytes = self.stored_vector_bytes();
            if expected_bytes > 0 && vector_bytes.len() != expected_bytes {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            (vector_bytes, dim)
        };
        let (begin, end, replica_ranges) = {
            let _wg = self.top_local_to_global_write_lock.lock();
            if let Some(local_id) = self.top_global_to_local_id.get(&vid).map(|v| *v) {
                if !top.contain_sample(local_id) {
                    top.reset_index_by_id(local_id)?;
                    let reps = self.numa_top_replicas.load();
                    for rep in reps.iter().skip(1) {
                        let _ = rep.reset_index_by_id(local_id);
                    }
                }
                return Ok(());
            }
            let (b, e) = top.add_index_id(head_bytes, 1, stored_dim)?;
            let mut rep_ranges: Vec<(Arc<dyn VectorIndex>, SizeType, SizeType)> = Vec::new();
            let mut desync = false;
            {
                let reps = self.numa_top_replicas.load();
                for rep in reps.iter().skip(1) {
                    match rep.add_index_id(head_bytes, 1, stored_dim) {
                        Ok((rb, re)) if rb == b && re == e => {
                            rep_ranges.push((Arc::clone(rep), rb, re));
                        }
                        _ => {
                            desync = true;
                            break;
                        }
                    }
                }
            }
            if desync {
                self.numa_top_replicas.store(Vec::new());
                rep_ranges.clear();
            }
            let cur_rows = self.top_local_to_global_id.rows();
            if cur_rows == 0 {
                let blk = self.data_block_size();
                let cap = self.data_capacity();
                self.top_local_to_global_id
                    .initialize(0, 1, blk, cap, None);
            }
            let cur_rows = self.top_local_to_global_id.rows();
            if b >= cur_rows {
                let needed = b - cur_rows + 1;
                self.top_local_to_global_id.add_batch(needed, None)?;
            }
            self.top_local_to_global_id.set_row(b, &[vid])?;
            self.top_global_to_local_id.insert(vid, b);
            (b, e, rep_ranges)
        };
        top.add_index_idx(begin, end)?;
        for (rep, rb, re) in replica_ranges {
            if rep.add_index_idx(rb, re).is_err() {
                self.numa_top_replicas.store(Vec::new());
                break;
            }
        }
        Ok(())
    }

    fn delete_in_layer(&self, vid: SizeType, layer: usize) -> SptagResult<()> {
        let _dg = self.data_delete_lock.read();
        if let Some(searcher) = self.extra_searchers.load().get(layer) {
            return searcher.delete_index(vid);
        }

        let Some(local_id) = self.top_global_to_local_id.get(&vid).map(|v| *v) else {
            return Err(ErrorCode::VectorNotFound);
        };
        let top = self
            .top_index
            .load()
            .as_ref()
            .ok_or(ErrorCode::EmptyIndex)?;
        let res = top.delete_index_by_id(local_id);
        let reps = self.numa_top_replicas.load();
        for rep in reps.iter().skip(1) {
            let _ = rep.delete_index_by_id(local_id);
        }
        res
    }

    fn has_disk_layer(&self, layer: usize) -> bool {
        layer < self.extra_searchers.load().len()
    }

    fn search_head_index(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        self.search_head_index_internal(query, to_layer, ws)
    }

    fn search_head_index_with_max_check(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
        max_check: i32,
    ) -> SptagResult<()> {
        self.search_head_index_internal_mc(query, to_layer, ws, max_check)
    }

    fn loaded_head_cut(&self) -> crate::Core::SPANN::Distributed::HeadSyncCursors {
        self.head_gen.lock().loaded_cut.clone()
    }

    fn install_head_snapshot(
        &self,
        entries: &[crate::Core::SPANN::Distributed::VersionedHeadSyncEntry],
        cut: &crate::Core::SPANN::Distributed::HeadSyncCursors,
        _version: u64,
        checkpoint_only: bool,
    ) -> bool {
        let mut hg = self.head_gen.lock();
        let opts = self.options.read().clone();
        let Some(cur_top) = self.top_index.load().clone() else {
            return false;
        };
        let cur_l2g = self.snapshot_top_local_to_global_slots();
        let quantizer = self.quantizer.load().clone();
        let stored_dim = if let Some(ref q) = quantizer {
            q.num_subvectors()
        } else {
            opts.dim
        };
        let stored_bytes = self.stored_vector_bytes();
        let Some((staged_top, new_l2g)) = hg_install_snapshot(
            &opts,
            &cur_top,
            &cur_l2g,
            &mut hg,
            entries,
            cut,
            stored_dim,
            stored_bytes,
            checkpoint_only,
            quantizer.as_ref(),
        ) else {
            return false;
        };
        if !checkpoint_only {
            self.replace_top_local_to_global_slots(&new_l2g);
            self.numa_top_replicas.store(Vec::new());
            self.top_index.store(Some(staged_top));
        }
        true
    }

    fn persist_head_suffix(
        &self,
        entries: &[crate::Core::SPANN::Distributed::VersionedHeadSyncEntry],
        count: usize,
    ) -> bool {
        let mut hg = self.head_gen.lock();
        hg_persist_suffix(&mut hg, entries, count)
    }
}

impl<T: VectorElement> SpannParentOps for WeakParentOps<T> {
    #[inline]
    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let g = self.options.load();
        let method = g.dist_calc_method;
        let dim = g.dim.max(0) as usize;
        if let Some(q) = self.quantizer.load().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance(p_x, p_y),
                _ => q.cosine_distance(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    #[inline]
    fn compute_stored_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let g = self.options.load();
        let method = g.dist_calc_method;
        let dim = g.dim.max(0) as usize;
        if let Some(q) = self.quantizer.load().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance_sdc(p_x, p_y),
                _ => q.cosine_distance_sdc(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    #[inline]
    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.quantizer.load().clone()
    }

    #[inline]
    fn quantizer_ref(&self) -> Option<&Arc<dyn IQuantizer>> {
        self.quantizer.load().as_ref()
    }

    #[inline]
    fn options_ref(&self) -> &Options {
        self.options.load()
    }

    #[inline]
    fn dist_calc_method(&self) -> DistCalcMethod {
        self.options.load().dist_calc_method
    }

    #[inline]
    fn value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    #[inline]
    fn feature_dim(&self) -> DimensionType {
        if let Some(top) = self.top_index.load().as_ref() {
            let d = top.get_feature_dim();
            if d > 0 {
                return d;
            }
        }
        self.options.load().dim
    }

    #[inline]
    fn stored_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.load().as_ref() {
            q.num_subvectors().max(1) as usize
        } else {
            let dim = self.options.load().dim.max(0) as usize;
            dim * std::mem::size_of::<T>()
        }
    }

    #[inline]
    fn raw_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.load().as_ref() {
            q.reconstruct_size()
        } else {
            let dim = self.options.load().dim.max(0) as usize;
            dim * std::mem::size_of::<T>()
        }
    }

    #[inline]
    fn data_block_size(&self) -> SizeType {
        self.options.load().dataset_rows_in_block.max(1024)
    }

    #[inline]
    fn data_capacity(&self) -> SizeType {
        self.options.load().dataset_capacity
    }

    fn get_metadata_bytes(&self, vid: SizeType) -> Option<Vec<u8>> {
        self.upgrade()?.get_metadata_bytes(vid)
    }

    fn init_workspace(&self, ws: &mut ExtraWorkSpace, clear: bool) {
        let g = self.options.load();
        let block_io = g.storage != Storage::STATIC;
        let max_pages = (g.posting_page_limit.max(g.search_posting_page_limit) + g.buffer_length)
            .max(1) as usize;
        let max_page_bytes = max_pages << PAGE_SIZE_EX;
        if clear {
            ws.clear(
                g.search_internal_result_num.max(1) as usize,
                max_page_bytes,
                block_io,
                g.enable_data_compression,
            );
        } else {
            let (dedup_mc, dedup_exp) = if self.quantizer.load().is_some() {
                (2048, 2)
            } else {
                (g.max_check.max(16), g.hash_exp)
            };
            ws.initialize(
                dedup_mc,
                dedup_exp,
                g.search_internal_result_num.max(g.reassign_k).max(1) as usize,
                max_page_bytes,
                block_io,
                g.enable_data_compression,
            );
        }
    }

    fn prepare_db(&self, layer: usize) -> SptagResult<Arc<dyn KeyValueIO>> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .prepare_db(layer)
    }

    #[inline]
    fn top_index(&self) -> Option<Arc<dyn VectorIndex>> {
        self.top_index.load().clone()
    }

    fn set_top_index(&self, idx: Option<Arc<dyn VectorIndex>>) {
        self.top_index.store(idx);
    }

    fn extra_layer_count(&self) -> usize {
        self.upgrade()
            .map(|s| s.extra_layer_count())
            .unwrap_or(1)
    }

    fn get_top_sample_bytes(
        &self,
        local_or_global_vid: SizeType,
        by_global_id: bool,
    ) -> Option<Vec<u8>> {
        self.upgrade()?
            .get_top_sample_bytes(local_or_global_vid, by_global_id)
    }

    fn contain_sample_in_layer(&self, vid: SizeType, layer: usize) -> bool {
        self.upgrade()
            .is_some_and(|s| s.contain_sample_in_layer(vid, layer))
    }

    fn get_head_index_mapping(&self, to_layer: usize) -> SptagResult<Vec<SizeType>> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .get_head_index_mapping(to_layer)
    }

    fn snapshot_top_local_to_global_slots(&self) -> Vec<SizeType> {
        self.upgrade()
            .map(|s| s.snapshot_top_local_to_global_slots())
            .unwrap_or_default()
    }

    fn replace_top_local_to_global_slots(&self, new_slots: &[SizeType]) {
        if let Some(s) = self.upgrade() {
            s.replace_top_local_to_global_slots(new_slots);
        }
    }

    fn add_head_index(
        &self,
        vector_bytes: &[u8],
        vid: SizeType,
        version: u8,
        dim: DimensionType,
        to_layer: usize,
        ws: &mut ExtraWorkSpace,
    ) -> SptagResult<()> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .add_head_index(vector_bytes, vid, version, dim, to_layer, ws)
    }

    fn delete_in_layer(&self, vid: SizeType, layer: usize) -> SptagResult<()> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .delete_in_layer(vid, layer)
    }

    fn has_disk_layer(&self, layer: usize) -> bool {
        self.upgrade()
            .is_some_and(|s| s.has_disk_layer(layer))
    }

    fn search_head_index(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .search_head_index(query, to_layer, ws)
    }

    fn search_head_index_with_max_check(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
        max_check: i32,
    ) -> SptagResult<()> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .search_head_index_with_max_check(query, to_layer, ws, max_check)
    }

    fn loaded_head_cut(&self) -> crate::Core::SPANN::Distributed::HeadSyncCursors {
        self.upgrade()
            .map(|s| s.loaded_head_cut())
            .unwrap_or_default()
    }

    fn install_head_snapshot(
        &self,
        entries: &[crate::Core::SPANN::Distributed::VersionedHeadSyncEntry],
        cut: &crate::Core::SPANN::Distributed::HeadSyncCursors,
        version: u64,
        checkpoint_only: bool,
    ) -> bool {
        self.upgrade().is_some_and(|s| {
            s.install_head_snapshot(entries, cut, version, checkpoint_only)
        })
    }

    fn persist_head_suffix(
        &self,
        entries: &[crate::Core::SPANN::Distributed::VersionedHeadSyncEntry],
        count: usize,
    ) -> bool {
        self.upgrade()
            .is_some_and(|s| s.persist_head_suffix(entries, count))
    }
}
