//! `SharedIndexState<T>` implementing `SpannParentOps` and preserving Phase 1 lock ordering.
//! Owned by Wave 2 `w2-spann-dynamic`.

use crate::Core::SPANN::id_meta_allocator::IdMetaAllocator;
use crate::Core::SPANN::extra_dynamic_searcher::ExtraDynamicSearcher;
use crate::Core::SPANN::options::Options;
use crate::Core::SPANN::stats::SearchStats;
use crate::Core::SPANN::iextra_searcher::{IExtraSearcher, SpannParentOps};
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use dashmap::DashMap;
use parking_lot::RwLock;
use crate::Core::{
    BasicResult, BasicVectorSet, Dataset, DimensionType, DistCalcMethod, ErrorCode, IQuantizer,
    KeyValueIO, MetadataSet, OptHashPosVector, QueryResult, SizeType, SptagResult, Storage,
    VectorElement, VectorIndex, VectorValueType, VersionReadPolicy, WorkSpacePool, PAGE_SIZE,
    PAGE_SIZE_EX,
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
/// Lock hierarchy (1:1 with `AnnService/inc/Core/SPANN/Index.h` & `SPANNIndex.cpp`):
/// 1. `checkpoint_lock`: `AddIndex` acquires `.read()`, `Checkpoint` acquires `.write()` after `all_finished()`.
/// 2. `allocator.add_lock` (`m_dataAddLock`): acquired inside `AddIndex` to allocate `[begin, end)` VIDs + metadata,
///    released BEFORE posting search/append; acquired BEFORE `data_delete_lock.write()` in `RefineIndex`.
/// 3. `data_delete_lock` (`m_dataDeleteLock`): `.read()` in `DeleteIndex`/`ResetIndex`, `.write()` in `RefineIndex`.
/// 4. `top_local_to_global_lock` (`m_topLocalToGlobalIDLock`): protects `top_local_to_global_id` + `top_global_to_local_id`.
pub struct SharedIndexState<T: VectorElement> {
    pub checkpoint_lock: RwLock<()>,
    pub allocator: IdMetaAllocator,
    pub data_delete_lock: RwLock<()>,
    pub top_local_to_global_lock: RwLock<()>,

    pub options: RwLock<Options>,
    pub top_parameters: RwLock<Vec<(String, String)>>,
    pub quantizer: RwLock<Option<Arc<dyn IQuantizer>>>,
    pub metadata: RwLock<Option<Arc<dyn MetadataSet>>>,
    pub meta_to_vec: RwLock<Option<HashMap<Vec<u8>, SizeType>>>,

    pub top_index: RwLock<Option<Arc<dyn VectorIndex>>>,
    pub top_local_to_global_id: Dataset<SizeType>,
    pub top_global_to_local_id: DashMap<SizeType, SizeType>,

    pub shared_db: RwLock<Option<Arc<dyn KeyValueIO>>>,
    pub extra_searchers: RwLock<Vec<Arc<dyn IExtraSearcher>>>,
    pub dynamic_searchers: RwLock<Vec<Option<Arc<ExtraDynamicSearcher<T>>>>>,
    pub workspace_pool: WorkSpacePool<ExtraWorkSpace>,
    pub ready: AtomicBool,

    _marker: PhantomData<T>,
}

/// Non-owning `SpannParentOps` adapter breaking any `Arc` cycle between `SharedIndexState<T>`
/// (which holds `Vec<Arc<dyn IExtraSearcher>>`) and child `IExtraSearcher` instances.
pub struct WeakParentOps<T: VectorElement> {
    weak: Weak<SharedIndexState<T>>,
}

impl<T: VectorElement> WeakParentOps<T> {
    pub fn new(state: &Arc<SharedIndexState<T>>) -> Arc<dyn SpannParentOps> {
        Arc::new(Self {
            weak: Arc::downgrade(state),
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
            top_local_to_global_lock: RwLock::new(()),
            options: RwLock::new(opts),
            top_parameters: RwLock::new(Vec::new()),
            quantizer: RwLock::new(None),
            metadata: RwLock::new(None),
            meta_to_vec: RwLock::new(None),
            top_index: RwLock::new(None),
            top_local_to_global_id: top_l2g,
            top_global_to_local_id: DashMap::new(),
            shared_db: RwLock::new(None),
            extra_searchers: RwLock::new(Vec::new()),
            dynamic_searchers: RwLock::new(Vec::new()),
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
        if self.workspace_pool.available() > 0 {
            let mut ws = self.workspace_pool.rent();
            self.init_workspace(&mut ws, true);
            ws
        } else {
            let mut ws = ExtraWorkSpace::default();
            self.init_workspace(&mut ws, false);
            ws
        }
    }

    pub fn return_extra_workspace(&self, mut ws: ExtraWorkSpace) {
        ws.filter_func = None;
        self.workspace_pool.return_workspace(ws);
    }

    /// Maps a `top_index` local VID to global VID under `top_local_to_global_lock.read()`.
    pub fn map_top_local_to_global(&self, local_vid: SizeType) -> Option<SizeType> {
        if local_vid < 0 {
            return None;
        }
        let _rg = self.top_local_to_global_lock.read();
        self.top_local_to_global_id
            .with_row(local_vid, |r| r[0])
    }

    /// Rebuilds `top_global_to_local_id` from `top_local_to_global_id` under write lock.
    pub fn rebuild_top_global_to_local(&self, count: SizeType) {
        let _wg = self.top_local_to_global_lock.write();
        self.top_global_to_local_id.clear();
        let rows = count.min(self.top_local_to_global_id.rows());
        for i in 0..rows {
            if let Some(gid) = self.top_local_to_global_id.with_row(i, |r| r[0]) {
                if gid >= 0 {
                    self.top_global_to_local_id.insert(gid, i);
                }
            }
        }
    }

    /// Adjusts `posting_page_limit` & `search_posting_page_limit` to fit `posting_vector_limit`
    /// before opening `FileIO` or constructing `ExtraDynamicSearcher`.
    pub fn ensure_posting_page_limits(&self) -> (usize, usize) {
        let stored_vec_bytes = self.stored_vector_bytes();
        let vec_info_size = std::mem::size_of::<SizeType>() + 1 + stored_vec_bytes.max(1);
        let mut opts = self.options.write();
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
    }

    /// Exact port of `SPANNIndex::SearchDiskIndex` (`SPANNIndex.cpp`).
    pub fn search_disk_index_internal(
        &self,
        query: &mut QueryResult,
        mut stats: Option<&mut SearchStats>,
        to_layer: usize,
        ws_opt: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        let searchers: Vec<Arc<dyn IExtraSearcher>> = self.extra_searchers.read().clone();
        if searchers.is_empty() {
            return Err(ErrorCode::EmptyIndex);
        }
        if to_layer >= searchers.len() {
            return Ok(());
        }

        let (max_check, hash_exp, internal_num, storage) = {
            let g = self.options.read();
            (
                g.max_check.max(16),
                g.hash_exp.max(0) as usize,
                g.search_internal_result_num.max(1) as usize,
                g.storage,
            )
        };
        let quantizer = self.quantizer.read().clone();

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

        let mut result_dedup = OptHashPosVector::with_init(max_check as SizeType, hash_exp);
        let mut local_results = QueryResult::new(&query.target, internal_num, query.with_meta);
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
            let step_res = searcher.search_index(
                ex_ws,
                &mut local_results,
                stats.as_deref_mut(),
                None,
                None,
                is_target_layer,
            );
            if let Err(err) = step_res {
                if let Some(rented) = owned_ws {
                    self.return_extra_workspace(rented);
                }
                return Err(err);
            }

            if let Some(st) = stats.as_deref_mut() {
                st.ex_set_up_latency += setup_latency_ms;
                if SearchStats::is_valid_breakdown_layer(layer) {
                    st.layer_setup_latency[layer] += setup_latency_ms;
                }
            }
        }

        // Re-insert head candidates that are still alive in `to_layer` (prevents returning
        // deleted base VIDs that still serve as routing centroids in an upper head layer).
        if !head_candidates.is_empty() {
            if storage == Storage::STATIC {
                for head in &head_candidates {
                    query_add_point(&mut local_results, head.vid, head.dist);
                }
            } else {
                let head_ids: Vec<SizeType> = head_candidates.iter().map(|h| h.vid).collect();
                let alive_flags =
                    searchers[to_layer].contain_samples(&head_ids, ex_ws.version_read_policy);
                for (head, &alive) in head_candidates.iter().zip(alive_flags.iter()) {
                    if alive != 0 {
                        query_add_point(&mut local_results, head.vid, head.dist);
                    }
                }
            }
        }

        if let Some(rented) = owned_ws {
            self.return_extra_workspace(rented);
        }

        for i in 0..internal_num.min(local_results.results.len()) {
            let res = &local_results.results[i];
            if res.vid == -1 {
                continue;
            }
            if result_dedup.check_and_set(res.vid) {
                continue;
            }
            query_add_point(query, res.vid, res.dist);
        }
        query_sort_result(query);
        Ok(())
    }

    /// Exact port of `SPANNIndex::SearchHeadIndex` (`SPANNIndex.cpp`).
    pub fn search_head_index_internal(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws_opt: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        let top = self
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;
        let internal_num = self.options.read().search_internal_result_num.max(1) as usize;
        let quantizer = self.quantizer.read().clone();
        let num_extra_layers = self.extra_searchers.read().len();

        if query.result_num >= internal_num {
            if let Some(ref q) = quantizer {
                prepare_query_quantized_target(query, q);
            }
            top.search_index(query, false)?;
            {
                let _rg = self.top_local_to_global_lock.read();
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
            if to_layer < num_extra_layers {
                self.search_disk_index_internal(query, None, to_layer, ws_opt)?;
            }
        } else {
            let mut internal_qr = QueryResult::new(&query.target, internal_num, query.with_meta);
            internal_qr.quantized_target = query.quantized_target.clone();
            if let Some(ref q) = quantizer {
                prepare_query_quantized_target(&mut internal_qr, q);
            }
            top.search_index(&mut internal_qr, false)?;
            {
                let _rg = self.top_local_to_global_lock.read();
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
            if to_layer < num_extra_layers {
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

impl<T: VectorElement> SpannParentOps for SharedIndexState<T> {
    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let (method, dim) = {
            let g = self.options.read();
            (g.dist_calc_method, g.dim.max(0) as usize)
        };
        if let Some(q) = self.quantizer.read().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance(p_x, p_y),
                _ => q.cosine_distance(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    fn compute_stored_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let (method, dim) = {
            let g = self.options.read();
            (g.dist_calc_method, g.dim.max(0) as usize)
        };
        if let Some(q) = self.quantizer.read().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance_sdc(p_x, p_y),
                _ => q.cosine_distance_sdc(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.quantizer.read().clone()
    }

    fn dist_calc_method(&self) -> DistCalcMethod {
        self.options.read().dist_calc_method
    }

    fn value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    fn feature_dim(&self) -> DimensionType {
        if let Some(top) = self.top_index.read().as_ref() {
            let d = top.get_feature_dim();
            if d > 0 {
                return d;
            }
        }
        self.options.read().dim
    }

    fn stored_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.read().as_ref() {
            q.num_subvectors().max(1) as usize
        } else {
            let dim = self.options.read().dim.max(0) as usize;
            dim * std::mem::size_of::<T>()
        }
    }

    fn raw_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.read().as_ref() {
            q.reconstruct_size()
        } else {
            let dim = self.options.read().dim.max(0) as usize;
            dim * std::mem::size_of::<T>()
        }
    }

    fn data_block_size(&self) -> SizeType {
        self.options.read().dataset_rows_in_block.max(1024)
    }

    fn data_capacity(&self) -> SizeType {
        self.options.read().dataset_capacity
    }

    fn get_options_snapshot(&self) -> Options {
        self.options.read().clone()
    }

    fn get_metadata_bytes(&self, vid: SizeType) -> Option<Vec<u8>> {
        self.metadata.read().as_ref()?.get_metadata(vid)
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
            ws.initialize(
                g.max_check.max(16),
                g.hash_exp,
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
        let top = self.top_index.read().clone()?;
        top.get_sample_bytes(local_id)
    }

    fn contain_sample_in_layer(&self, vid: SizeType, layer: usize) -> bool {
        if vid < 0 {
            return false;
        }
        let searchers = self.extra_searchers.read();
        if layer < searchers.len() {
            return searchers[layer].contain_sample(vid);
        }
        drop(searchers);

        let Some(local_id) = self.top_global_to_local_id.get(&vid).map(|v| *v) else {
            return false;
        };
        self.top_index
            .read()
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
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;
        let _rg = self.top_local_to_global_lock.read();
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

    fn add_head_index(
        &self,
        vector_bytes: &[u8],
        vid: SizeType,
        _version: u8,
        dim: DimensionType,
        to_layer: usize,
        ws: &mut ExtraWorkSpace,
    ) -> SptagResult<()> {
        let searcher_opt = self.extra_searchers.read().get(to_layer).cloned();
        if let Some(searcher) = searcher_opt {
            let (vt, vdim) = if let Some(q) = self.quantizer.read().as_ref() {
                (VectorValueType::UInt8, q.num_subvectors())
            } else {
                (T::VALUE_TYPE, dim)
            };
            let vs = BasicVectorSet::from_bytes(vector_bytes.to_vec(), vt, vdim, 1)?;
            return searcher.add_index(ws, &vs, vid, false);
        }

        let top = self
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;

        if let Some(local_id) = self.top_global_to_local_id.get(&vid).map(|v| *v) {
            let _ = top.reset_index_by_id(local_id);
            return Ok(());
        }

        let stored_dim = if let Some(q) = self.quantizer.read().as_ref() {
            q.num_subvectors()
        } else {
            dim
        };
        let (begin, end) = top.add_index_id(vector_bytes, 1, stored_dim)?;
        {
            let _wg = self.top_local_to_global_lock.write();
            let cur_rows = self.top_local_to_global_id.rows();
            if cur_rows == 0 {
                let blk = self.data_block_size();
                let cap = self.data_capacity();
                self.top_local_to_global_id
                    .initialize(0, 1, blk, cap, None);
            }
            let cur_rows = self.top_local_to_global_id.rows();
            if begin >= cur_rows {
                let needed = begin - cur_rows + 1;
                self.top_local_to_global_id.add_batch(needed, None)?;
            }
            self.top_local_to_global_id.set_row(begin, &[vid])?;
            self.top_global_to_local_id.insert(vid, begin);
        }
        top.add_index_idx(begin, end)
    }

    fn delete_in_layer(&self, vid: SizeType, layer: usize) -> SptagResult<()> {
        let _dg = self.data_delete_lock.read();
        let searcher_opt = self.extra_searchers.read().get(layer).cloned();
        if let Some(searcher) = searcher_opt {
            return searcher.delete_index(vid);
        }

        let Some(local_id) = self.top_global_to_local_id.get(&vid).map(|v| *v) else {
            return Err(ErrorCode::VectorNotFound);
        };
        let top = self
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;
        top.delete_index_by_id(local_id)
    }

    fn search_head_index(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        self.search_head_index_internal(query, to_layer, ws)
    }
}

impl<T: VectorElement> SpannParentOps for WeakParentOps<T> {
    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.upgrade()
            .map_or(0.0, |s| s.compute_distance(p_x, p_y))
    }

    fn compute_stored_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.upgrade()
            .map_or(0.0, |s| s.compute_stored_distance(p_x, p_y))
    }

    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.upgrade().and_then(|s| s.quantizer())
    }

    fn dist_calc_method(&self) -> DistCalcMethod {
        self.upgrade()
            .map_or(DistCalcMethod::Undefined, |s| s.dist_calc_method())
    }

    fn value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    fn feature_dim(&self) -> DimensionType {
        self.upgrade().map_or(-1, |s| s.feature_dim())
    }

    fn stored_vector_bytes(&self) -> usize {
        self.upgrade().map_or(0, |s| s.stored_vector_bytes())
    }

    fn raw_vector_bytes(&self) -> usize {
        self.upgrade().map_or(0, |s| s.raw_vector_bytes())
    }

    fn data_block_size(&self) -> SizeType {
        self.upgrade().map_or(1024 * 1024, |s| s.data_block_size())
    }

    fn data_capacity(&self) -> SizeType {
        self.upgrade()
            .map_or(crate::Core::MAX_SIZE, |s| s.data_capacity())
    }

    fn get_options_snapshot(&self) -> Options {
        self.upgrade()
            .map(|s| s.get_options_snapshot())
            .unwrap_or_default()
    }

    fn get_metadata_bytes(&self, vid: SizeType) -> Option<Vec<u8>> {
        self.upgrade()?.get_metadata_bytes(vid)
    }

    fn init_workspace(&self, ws: &mut ExtraWorkSpace, clear: bool) {
        if let Some(s) = self.upgrade() {
            s.init_workspace(ws, clear);
        }
    }

    fn prepare_db(&self, layer: usize) -> SptagResult<Arc<dyn KeyValueIO>> {
        self.upgrade()
            .ok_or(ErrorCode::EmptyIndex)?
            .prepare_db(layer)
    }

    fn top_index(&self) -> Option<Arc<dyn VectorIndex>> {
        self.upgrade()?.top_index()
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
}

