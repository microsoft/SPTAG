use crate::Core::Common::bktree::BKTree;
use crate::Core::Common::neighborhood_graph::{GraphIndexContext, NeighborhoodGraph};
use crate::Core::index_ini::IniReader;
use crate::Core::result_iterator::{
    register_iterative_backend, unregister_iterative_backend, IterativeSearchBackend,
    ResultIterator, INTERNAL_ITER_ID_PARAM,
};
use crate::Core::Common::labelset::{InvalidIDBehavior, LabelSet};
use crate::Core::mem_metadata::MemMetadataSet;
use crate::Core::Common::workspace::{
    normalize_slice_exact, prepare_query_quantized_target, query_add_point, query_sort_result,
    results_add_point, results_worst_dist, FilterFn, NodeDistPair, WorkSpace, WorkSpacePool,
};
use parking_lot::{Mutex, RwLock};
use crate::Core::{
    Dataset, DimensionType, DistCalcMethod, ErrorCode, IQuantizer, IndexAlgoType, MetadataSet,
    QueryResult, ReadMostly, SizeType, SptagResult, VectorElement, VectorIndex, VectorValueType,
    MAX_DIST, MAX_SIZE,
};
use crate::Quantizer::load_quantizer;
use crate::Core::Common::compute_distance;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone)]
struct BktParams {
    bkt_filename: String,
    graph_filename: String,
    data_points_filename: String,
    delete_data_points_filename: String,
    metadata_file: String,
    metadata_index_file: String,
    quantizer_file: String,

    add_count_for_rebuild: SizeType,
    delete_percentage_for_refine: f32,
    number_of_threads: i32,
    rebuild_threads: i32,
    dist_calc_method: DistCalcMethod,
    max_check: i32,
    threshold_no_better_propagation: i32,
    num_initial_dynamic_pivots: i32,
    num_other_dynamic_pivots: i32,
    hash_table_exp: i32,
    data_block_size: SizeType,
    data_capacity: SizeType,
    meta_record_size: i32,
    max_dist_ratio: f32,
}

impl Default for BktParams {
    fn default() -> Self {
        Self {
            bkt_filename: "tree.bin".to_string(),
            graph_filename: "graph.bin".to_string(),
            data_points_filename: "vectors.bin".to_string(),
            delete_data_points_filename: "deletes.bin".to_string(),
            metadata_file: "metadata.bin".to_string(),
            metadata_index_file: "metadataIndex.bin".to_string(),
            quantizer_file: "quantizer.bin".to_string(),
            add_count_for_rebuild: 1000,
            delete_percentage_for_refine: 0.4,
            number_of_threads: 1,
            rebuild_threads: 1,
            dist_calc_method: DistCalcMethod::Cosine,
            max_check: 8192,
            threshold_no_better_propagation: 3,
            num_initial_dynamic_pivots: 50,
            num_other_dynamic_pivots: 4,
            hash_table_exp: 2,
            data_block_size: 1024 * 1024,
            data_capacity: MAX_SIZE,
            meta_record_size: 10,
            max_dist_ratio: -1.0,
        }
    }
}

pub(crate) struct BktInner<T: VectorElement> {
    samples: Arc<Dataset<T>>,
    trees: Arc<ReadMostly<BKTree>>,
    graph: Arc<NeighborhoodGraph>,
    deleted_id: LabelSet,

    /// Write/refine serialization: `m_data_add_lock` -> `m_data_delete_lock`.
    /// Read-only searches read lock-free atomic snapshots (`samples`, `trees`, `graph`, `deleted_id`, `params`).
    m_data_add_lock: Mutex<()>,
    m_data_delete_lock: RwLock<()>,

    params: ReadMostly<BktParams>,
    dist_method_atomic: std::sync::atomic::AtomicU8,
    has_quantizer: AtomicBool,
    quantizer_fast: std::sync::atomic::AtomicPtr<Arc<dyn IQuantizer>>,
    quantizer_retired: Mutex<Vec<Box<Arc<dyn IQuantizer>>>>,
    quantizer: RwLock<Option<Arc<dyn IQuantizer>>>,
    metadata: ReadMostly<Option<Arc<dyn MetadataSet>>>,
    meta_to_vec: RwLock<Option<HashMap<Vec<u8>, SizeType>>>,
    workspace_pool: WorkSpacePool,
    ready: AtomicBool,
    rebuild_running: Arc<AtomicBool>,
    rebuild_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl<T: VectorElement> BktInner<T> {
    fn new() -> Self {
        let samples = Dataset::new();
        samples.set_name("Vector");
        let mut tree = BKTree::new();
        tree.balance_factor = 100.0;
        tree.parallel_build = true;
        let graph = NeighborhoodGraph::default();
        graph.config.update(|c| c.max_check_for_refine_graph = 8192);

        Self {
            samples: Arc::new(samples),
            trees: Arc::new(ReadMostly::new(tree)),
            graph: Arc::new(graph),
            deleted_id: LabelSet::new(),
            m_data_add_lock: Mutex::new(()),
            m_data_delete_lock: RwLock::new(()),
            params: ReadMostly::new(BktParams::default()),
            dist_method_atomic: std::sync::atomic::AtomicU8::new(DistCalcMethod::Cosine as u8),
            has_quantizer: AtomicBool::new(false),
            quantizer_fast: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            quantizer_retired: Mutex::new(Vec::new()),
            quantizer: RwLock::new(None),
            metadata: ReadMostly::new(None),
            meta_to_vec: RwLock::new(None),
            workspace_pool: WorkSpacePool::new(),
            ready: AtomicBool::new(false),
            rebuild_running: Arc::new(AtomicBool::new(false)),
            rebuild_handle: Mutex::new(None),
        }
    }

    #[inline]
    fn base_value(&self) -> i32 {
        self.fast_quantizer()
            .map(|q| q.get_base())
            .unwrap_or_else(T::base_value)
    }

    #[inline]
    fn fast_dist_method(&self) -> DistCalcMethod {
        match self.dist_method_atomic.load(Ordering::Relaxed) {
            x if x == DistCalcMethod::L2 as u8 => DistCalcMethod::L2,
            x if x == DistCalcMethod::InnerProduct as u8 => DistCalcMethod::InnerProduct,
            _ => DistCalcMethod::Cosine,
        }
    }

    #[inline]
    fn fast_quantizer(&self) -> Option<&Arc<dyn IQuantizer>> {
        let p = self.quantizer_fast.load(Ordering::Acquire);
        if p.is_null() {
            None
        } else {
            Some(unsafe { &*p })
        }
    }

    fn set_quantizer_internal(&self, quantizer: Option<Arc<dyn IQuantizer>>) {
        let new_ptr = match &quantizer {
            Some(q) => Box::into_raw(Box::new(q.clone())),
            None => std::ptr::null_mut(),
        };
        let old_ptr = self.quantizer_fast.swap(new_ptr, Ordering::AcqRel);
        if !old_ptr.is_null() {
            unsafe {
                self.quantizer_retired.lock().push(Box::from_raw(old_ptr));
            }
        }
        self.has_quantizer
            .store(quantizer.is_some(), Ordering::Release);
        *self.quantizer.write() = quantizer;
    }

    #[inline]
    fn compute_dist_slices(&self, query_or_x: &[u8], stored_y: &[T]) -> f32 {
        let method = self.fast_dist_method();
        if let Some(q) = self.fast_quantizer() {
            let yb = bytemuck::cast_slice(stored_y);
            return match method {
                DistCalcMethod::L2 => q.l2_distance(query_or_x, yb),
                _ => q.cosine_distance(query_or_x, yb),
            };
        }
        let xs: &[T] = bytemuck::cast_slice(query_or_x);
        compute_distance(xs, stored_y, method)
    }

    fn encode_input_vectors(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<(Vec<T>, DimensionType, bool)> {
        if vector_num <= 0 || dimension <= 0 || data.is_empty() {
            return Err(ErrorCode::EmptyData);
        }
        let n = vector_num as usize;
        let dim_u = dimension as usize;
        let method = self.params.read().dist_calc_method;

        if let Some(q) = self.quantizer.read().clone() {
            let sub_dim = q.num_subvectors();
            let sub_u = sub_dim.max(1) as usize;
            let rec_sz = q.reconstruct_size();
            let code_bytes = n * sub_u * std::mem::size_of::<T>();
            let raw_bytes = n * rec_sz;
            if dimension == q.reconstruct_dim() && raw_bytes != code_bytes && data.len() == raw_bytes
            {
                let mut raw_copy = data[..raw_bytes].to_vec();
                if method == DistCalcMethod::Cosine && !normalized {
                    let base = q.get_base();
                    match q.reconstruct_type() {
                        VectorValueType::Float => {
                            for chunk in bytemuck::cast_slice_mut::<u8, f32>(&mut raw_copy)
                                .chunks_mut(dim_u)
                            {
                                normalize_slice_exact(chunk, base);
                            }
                        }
                        VectorValueType::Int8 => {
                            for chunk in
                                bytemuck::cast_slice_mut::<u8, i8>(&mut raw_copy).chunks_mut(dim_u)
                            {
                                normalize_slice_exact(chunk, base);
                            }
                        }
                        VectorValueType::UInt8 => {
                            for chunk in
                                bytemuck::cast_slice_mut::<u8, u8>(&mut raw_copy).chunks_mut(dim_u)
                            {
                                normalize_slice_exact(chunk, base);
                            }
                        }
                        VectorValueType::Int16 => {
                            for chunk in bytemuck::cast_slice_mut::<u8, i16>(&mut raw_copy)
                                .chunks_mut(dim_u)
                            {
                                normalize_slice_exact(chunk, base);
                            }
                        }
                        VectorValueType::Undefined => {}
                    }
                }
                let mut codes = vec![0u8; n * sub_u];
                for i in 0..n {
                    q.quantize_vector(
                        &raw_copy[i * rec_sz..(i + 1) * rec_sz],
                        &mut codes[i * sub_u..(i + 1) * sub_u],
                        false,
                    );
                }
                if codes.len() != code_bytes {
                    return Err(ErrorCode::DimensionSizeMismatch);
                }
                let typed: Vec<T> = bytemuck::cast_slice(&codes).to_vec();
                return Ok((typed, sub_dim, true));
            } else if dimension == sub_dim && data.len() >= code_bytes {
                let elems = n * sub_u;
                let src: &[T] = &bytemuck::cast_slice(&data[..code_bytes])[..elems];
                return Ok((src.to_vec(), sub_dim, true));
            } else if dimension == q.reconstruct_dim() && data.len() >= raw_bytes {
                let mut codes = vec![0u8; n * sub_u];
                for i in 0..n {
                    q.quantize_vector(
                        &data[i * rec_sz..(i + 1) * rec_sz],
                        &mut codes[i * sub_u..(i + 1) * sub_u],
                        false,
                    );
                }
                let typed: Vec<T> = bytemuck::cast_slice(&codes).to_vec();
                return Ok((typed, sub_dim, true));
            }
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        let needed_bytes = n * dim_u * std::mem::size_of::<T>();
        if data.len() < needed_bytes {
            return Err(ErrorCode::LackOfInputs);
        }
        let elems = n * dim_u;
        let mut vecs: Vec<T> = bytemuck::cast_slice(&data[..needed_bytes])[..elems].to_vec();
        if method == DistCalcMethod::Cosine && !normalized {
            let base = T::base_value();
            for row in vecs.chunks_mut(dim_u) {
                normalize_slice_exact(row, base);
            }
            return Ok((vecs, dimension, true));
        }
        Ok((vecs, dimension, normalized))
    }

    fn build_meta_mapping_unlocked(&self, check_deleted: bool) {
        let Some(meta) = self.metadata.read().clone() else {
            return;
        };
        let mut map = HashMap::new();
        let cnt = meta.count();
        for i in 0..cnt {
            if !check_deleted || !self.deleted_id.contains(i) {
                if let Some(bytes) = meta.get_metadata(i) {
                    map.insert(bytes, i);
                }
            }
        }
        *self.meta_to_vec.write() = Some(map);
    }

    fn update_meta_mapping_unlocked(&self, meta_bytes: Vec<u8>, vid: SizeType) {
        if let Some(map) = self.meta_to_vec.write().as_mut() {
            if let Some(old_id) = map.insert(meta_bytes, vid) {
                self.deleted_id.insert(old_id);
            }
        }
    }

    fn maybe_trigger_tree_rebuild(&self, end: SizeType) {
        let (add_count_for_rebuild, dist_method) = {
            let p = self.params.read();
            (p.add_count_for_rebuild, p.dist_calc_method)
        };
        if add_count_for_rebuild <= 0 {
            return;
        }
        let size_per_tree = self.trees.read().size_per_tree();
        let min_rebuild_delta = add_count_for_rebuild.max(size_per_tree / 20);
        if end - size_per_tree < min_rebuild_delta {
            return;
        }
        if self
            .rebuild_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let samples = self.samples.clone();
        let trees = self.trees.clone();
        let graph = self.graph.clone();
        let running_flag = self.rebuild_running.clone();
        let host_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let configured_rebuild = self.params.read().rebuild_threads.max(1) as usize;
        let rebuild_threads = configured_rebuild.min(host_cpus).max(1);
        let mut new_trees = trees.read().clone_config();

        let handle = std::thread::spawn(move || {
            new_trees.build_trees(
                &samples,
                dist_method,
                rebuild_threads,
                None,
                None,
                rebuild_threads > 1,
                None,
            );
            {
                let nb_last = graph.neighborhood_size() - 1;
                for (&k, _) in trees.load().sample_map() {
                    if k < 0 {
                        let rep = -1 - k;
                        if rep >= 0 && rep < graph.rows() {
                            graph.update(rep, nb_last, -1);
                        }
                    }
                }
                let sample_map_pairs: Vec<(SizeType, SizeType)> = new_trees
                    .sample_map()
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                trees.store(new_trees);
                for (k, v) in sample_map_pairs {
                    if k < 0 {
                        let rep = -1 - k;
                        if rep >= 0 && rep < graph.rows() {
                            graph.update(rep, nb_last, -2 - v);
                        }
                    }
                }
            }
            running_flag.store(false, Ordering::Release);
        });

        let mut h_guard = self.rebuild_handle.lock();
        if let Some(prev) = h_guard.take() {
            if prev.is_finished() {
                let _ = prev.join();
            }
        }
        *h_guard = Some(handle);
    }

    fn join_pending_rebuild(&self) {
        if let Some(handle) = self.rebuild_handle.lock().take() {
            let _ = handle.join();
        }
    }

    fn build_index_unlocked(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<()> {
        let (vecs, stored_dim, _) =
            self.encode_input_vectors(data, vector_num, dimension, normalized)?;
        let (block_size, capacity, num_threads, dist_method) = {
            let p = self.params.read();
            (
                p.data_block_size,
                p.data_capacity,
                p.number_of_threads.max(1) as usize,
                p.dist_calc_method,
            )
        };
        self.graph
            .config
            .update(|c| c.thread_num = num_threads as i32);

        self.samples
            .initialize(vector_num, stored_dim, block_size, capacity, Some(&vecs));
        drop(vecs);
        self.deleted_id.initialize(
            vector_num,
            block_size,
            capacity,
            InvalidIDBehavior::AlwaysContains,
        );

        let sample_map = {
            let mut next_tree = self.trees.load().clone_config();
            next_tree.quantizer = self.quantizer.read().clone();
            next_tree.build_trees(
                &self.samples,
                dist_method,
                num_threads,
                None,
                None,
                false,
                None,
            );
            let sm = next_tree.sample_map().clone();
            self.trees.store(next_tree);
            sm
        };

        self.graph.build_graph(self, Some(&sample_map));
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    fn rent_ws(&self, batch: usize, filter: Option<FilterFn>, max_check: i32) -> Box<WorkSpace> {
        let (cfg_max_check, hash_exp) = {
            let p = self.params.read();
            (p.max_check, p.hash_table_exp)
        };
        let refine_mc = self.graph.config.read().max_check_for_refine_graph;
        let init_mc = cfg_max_check.max(refine_mc);
        let eff_mc = if max_check > 0 {
            max_check
        } else {
            cfg_max_check
        };
        self.workspace_pool
            .rent(init_mc, hash_exp, eff_mc, batch.max(1), filter)
    }

    fn search_internal(
        &self,
        query: &mut QueryResult,
        space: &mut WorkSpace,
        search_deleted: bool,
        search_duplicated: bool,
        filter_fn: Option<&dyn Fn(&[u8]) -> bool>,
    ) {
        let q_ref = self.fast_quantizer();
        if let Some(qr) = q_ref {
            prepare_query_quantized_target(query, qr);
        }

        let QueryResult {
            ref target,
            ref quantized_target,
            ref mut results,
            result_num,
            ..
        } = *query;
        let eval_bytes: &[u8] = quantized_target.as_deref().unwrap_or(target);

        let p = self.params.load();
        let num_init_pivots = p.num_initial_dynamic_pivots;
        let num_other_pivots = p.num_other_dynamic_pivots;
        let max_dist_ratio = p.max_dist_ratio;
        let method = p.dist_calc_method;

        let check_deleted = self.deleted_id.count() > 0 && !search_deleted;
        let meta_opt = if filter_fn.is_some() {
            self.metadata.load().as_ref()
        } else {
            None
        };

        let passes_filter = |vid: SizeType| -> bool {
            let Some(f) = filter_fn else {
                return true;
            };
            if let Some(m) = meta_opt {
                let bytes = m.get_metadata(vid).unwrap_or_default();
                f(&bytes)
            } else {
                f(&[])
            }
        };

        let is_live = |vid: SizeType| -> bool {
            if check_deleted {
                !self.deleted_id.contains(vid)
            } else {
                true
            }
        };

        let fast_fn = crate::Core::Common::select_distance_fn::<T>(method);
        let eval_typed: &[T] = if q_ref.is_none() {
            bytemuck::cast_slice(eval_bytes)
        } else {
            &[]
        };
        let dist_fn = |stored_row: &[T]| -> f32 {
            if let Some(q) = q_ref {
                let yb = bytemuck::cast_slice(stored_row);
                match method {
                    DistCalcMethod::L2 => q.l2_distance(eval_bytes, yb),
                    _ => q.cosine_distance(eval_bytes, yb),
                }
            } else {
                fast_fn(eval_typed, stored_row)
            }
        };

        let samples_view = self.samples.fast_view();
        let graph_view = self.graph.dataset().fast_view();
        let nb_size = (self.graph.neighborhood_size().max(1) as usize).min(graph_view.cols());
        if nb_size == 0 {
            query_sort_result(query);
            return;
        }
        let check_pos = nb_size - 1;
        let total_samples = samples_view.total_rows();
        let raw_dist_fn = crate::Core::Common::select_distance_bytes_fn(T::VALUE_TYPE, method);
        let eval_ptr = eval_bytes.as_ptr();
        let feat_dim = samples_view.cols();
        let row_byte_len = feat_dim * std::mem::size_of::<T>();
        let vnni_q256 = if q_ref.is_none()
            && T::VALUE_TYPE == VectorValueType::Int8
            && feat_dim == 256
            && matches!(method, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct)
        {
            crate::Core::Common::PreparedCosineI8Query256::from_i8_bytes(eval_bytes)
        } else {
            None
        };

        let tree_guard = self.trees.load();
        tree_guard.init_search_trees_fast(&samples_view, &dist_fn, space);
        tree_guard.search_trees_fast(&samples_view, &dist_fn, space, num_init_pivots);

        let mut best_accepted_dist = MAX_DIST;

        while let Some(gnode) = space.ng_queue.pop() {
            let tmp_node = gnode.node;
            if tmp_node < 0 || tmp_node >= total_samples {
                continue;
            }
            let Some(node_base_ptr) = graph_view.row_base_ptr(tmp_node) else {
                continue;
            };

            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch(node_base_ptr as *const i8, _MM_HINT_T0);
                if nb_size > 16 {
                    _mm_prefetch((node_base_ptr as *const i8).add(64), _MM_HINT_T0);
                }
            }

            if max_dist_ratio > 0.0 && best_accepted_dist < MAX_DIST {
                let limit = best_accepted_dist * max_dist_ratio;
                if limit > 0.1 && gnode.distance > limit {
                    query_sort_result(query);
                    return;
                }
            }

            if gnode.distance <= results_worst_dist(results) {
                let check_node = unsafe {
                    crate::Core::Common::DatasetFastView::load_at_unchecked(
                        node_base_ptr,
                        check_pos,
                    )
                };
                if check_node < -1 {
                    let latest_trees = self.trees.load();
                    let tnode_idx = (-2 - check_node) as usize;
                    if tnode_idx < latest_trees.nodes().len() {
                        let tnode = latest_trees[tnode_idx];
                        let dup_start = -tnode.child_start;
                        let dup_end = tnode.child_end;
                        let mut stop_dup = false;

                        if is_live(tmp_node) && passes_filter(tmp_node) {
                            if gnode.distance < best_accepted_dist {
                                best_accepted_dist = gnode.distance;
                            }
                            let added =
                                results_add_point(results, result_num, tmp_node, gnode.distance);
                            if !search_duplicated || !added {
                                stop_dup = true;
                            }
                        }

                        if !stop_dup && dup_start > 0 {
                            for idx in dup_start..dup_end {
                                if (idx as usize) >= latest_trees.nodes().len() {
                                    break;
                                }
                                let cand_id = latest_trees[idx as usize].centerid;
                                if cand_id < 0 {
                                    break;
                                }
                                if is_live(cand_id) && passes_filter(cand_id) {
                                    if gnode.distance < best_accepted_dist {
                                        best_accepted_dist = gnode.distance;
                                    }
                                    let added = results_add_point(
                                        results,
                                        result_num,
                                        cand_id,
                                        gnode.distance,
                                    );
                                    if !search_duplicated || !added {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else if is_live(tmp_node) && passes_filter(tmp_node) {
                    if gnode.distance < best_accepted_dist {
                        best_accepted_dist = gnode.distance;
                    }
                    results_add_point(results, result_num, tmp_node, gnode.distance);
                }
            } else if is_live(tmp_node) {
                if gnode.distance > space.results.worst()
                    || space.number_of_checked_leaves > space.max_check
                {
                    query_sort_result(query);
                    return;
                }
            }

            if let Some(q) = q_ref {
                let mut unvisited: [(SizeType, *const u8); 64] = [(0, std::ptr::null()); 64];
                let mut u_len = 0usize;
                for col in 0..=check_pos {
                    let nn_index = unsafe {
                        crate::Core::Common::DatasetFastView::load_at_unchecked(node_base_ptr, col)
                    };
                    if nn_index < 0 {
                        break;
                    }
                    if nn_index >= total_samples || space.check_and_set(nn_index) {
                        continue;
                    }
                    if let Some(yb_ptr) = samples_view.row_raw_const(nn_index) {
                        let p_u8 = yb_ptr as *const u8;
                        if u_len < 64 {
                            if u_len < 6 {
                                unsafe {
                                    crate::Core::Common::DatasetFastView::<T>::prefetch_ptr_lines(
                                        p_u8,
                                        row_byte_len,
                                    );
                                }
                            }
                            unvisited[u_len] = (nn_index, p_u8);
                            u_len += 1;
                        } else {
                            let yb = unsafe { std::slice::from_raw_parts(p_u8, row_byte_len) };
                            let distance2leaf = match method {
                                DistCalcMethod::L2 => q.l2_distance(eval_bytes, yb),
                                _ => q.cosine_distance(eval_bytes, yb),
                            };
                            space.number_of_checked_leaves += 1;
                            if space.results.insert(distance2leaf) {
                                space
                                    .ng_queue
                                    .insert(NodeDistPair::new(nn_index, distance2leaf));
                            }
                        }
                    }
                }
                for idx in 0..u_len {
                    if idx + 6 < u_len {
                        unsafe {
                            crate::Core::Common::DatasetFastView::<T>::prefetch_ptr_lines(
                                unvisited[idx + 6].1,
                                row_byte_len,
                            );
                        }
                    }
                    let (nn_index, p_u8) = unvisited[idx];
                    let yb = unsafe { std::slice::from_raw_parts(p_u8, row_byte_len) };
                    let distance2leaf = match method {
                        DistCalcMethod::L2 => q.l2_distance(eval_bytes, yb),
                        _ => q.cosine_distance(eval_bytes, yb),
                    };
                    space.number_of_checked_leaves += 1;
                    if space.results.insert(distance2leaf) {
                        space
                            .ng_queue
                            .insert(NodeDistPair::new(nn_index, distance2leaf));
                    }
                }
            } else {
                let mut unvisited: [(SizeType, *const u8); 64] = [(0, std::ptr::null()); 64];
                let mut u_len = 0usize;
                for col in 0..=check_pos {
                    let nn_index = unsafe {
                        crate::Core::Common::DatasetFastView::load_at_unchecked(node_base_ptr, col)
                    };
                    if nn_index < 0 {
                        break;
                    }
                    if nn_index >= total_samples || space.check_and_set(nn_index) {
                        continue;
                    }
                    if let Some(row_ptr) = samples_view.row_raw_const(nn_index) {
                        let p_u8 = row_ptr as *const u8;
                        if u_len < 64 {
                            if u_len < 6 {
                                unsafe {
                                    crate::Core::Common::DatasetFastView::<T>::prefetch_ptr_lines(
                                        p_u8,
                                        row_byte_len,
                                    );
                                }
                            }
                            unvisited[u_len] = (nn_index, p_u8);
                            u_len += 1;
                        } else {
                            #[cfg(target_arch = "x86_64")]
                            let distance2leaf = if let Some(ref vq) = vnni_q256 {
                                unsafe { vq.score_row_ptr(p_u8) }
                            } else {
                                unsafe { raw_dist_fn(eval_ptr, p_u8, feat_dim) }
                            };
                            #[cfg(not(target_arch = "x86_64"))]
                            let distance2leaf = unsafe { raw_dist_fn(eval_ptr, p_u8, feat_dim) };
                            space.number_of_checked_leaves += 1;
                            if space.results.insert(distance2leaf) {
                                space
                                    .ng_queue
                                    .insert(NodeDistPair::new(nn_index, distance2leaf));
                            }
                        }
                    }
                }
                for idx in 0..u_len {
                    if idx + 6 < u_len {
                        unsafe {
                            crate::Core::Common::DatasetFastView::<T>::prefetch_ptr_lines(
                                unvisited[idx + 6].1,
                                row_byte_len,
                            );
                        }
                    }
                    let (nn_index, p_u8) = unvisited[idx];
                    #[cfg(target_arch = "x86_64")]
                    let distance2leaf = if let Some(ref vq) = vnni_q256 {
                        unsafe { vq.score_row_ptr(p_u8) }
                    } else {
                        unsafe { raw_dist_fn(eval_ptr, p_u8, feat_dim) }
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let distance2leaf = unsafe { raw_dist_fn(eval_ptr, p_u8, feat_dim) };
                    space.number_of_checked_leaves += 1;
                    if space.results.insert(distance2leaf) {
                        space
                            .ng_queue
                            .insert(NodeDistPair::new(nn_index, distance2leaf));
                    }
                }
            }

            if space.ng_queue.top().distance > space.spt_queue.top().distance {
                let next_limit = num_other_pivots + space.number_of_checked_leaves;
                tree_guard.search_trees_fast(&samples_view, &dist_fn, space, next_limit);
            }
        }

        query_sort_result(query);
    }

    fn search_iterative_internal(
        &self,
        query: &mut QueryResult,
        space: &mut WorkSpace,
        is_first: bool,
        batch: usize,
        search_deleted: bool,
    ) -> usize {
        if let Some(q) = self.quantizer.read().as_ref() {
            prepare_query_quantized_target(query, q);
        }

        let eval_bytes: Vec<u8> = query
            .quantized_target
            .as_ref()
            .cloned()
            .unwrap_or_else(|| query.target.clone());

        let (num_init_pivots, num_other_pivots) = {
            let p = self.params.read();
            (p.num_initial_dynamic_pivots, p.num_other_dynamic_pivots)
        };

        let check_deleted = self.deleted_id.count() > 0 && !search_deleted;
        let filter_arc = space.filter_func.clone();
        let meta_opt = if filter_arc.is_some() {
            self.metadata.read().clone()
        } else {
            None
        };

        let passes_filter = |vid: SizeType| -> bool {
            let Some(f) = &filter_arc else {
                return true;
            };
            if let Some(m) = &meta_opt {
                let bytes = m.get_metadata(vid).unwrap_or_default();
                f(&bytes)
            } else {
                f(&[])
            }
        };

        let is_live = |vid: SizeType| -> bool {
            if check_deleted {
                !self.deleted_id.contains(vid)
            } else {
                true
            }
        };

        let dist_fn = |stored_row: &[T]| -> f32 { self.compute_dist_slices(&eval_bytes, stored_row) };

        let tree_guard = self.trees.read();
        if is_first {
            tree_guard.init_search_trees(&self.samples, &dist_fn, space);
            tree_guard.search_trees(&self.samples, &dist_fn, space, num_init_pivots);
        }

        let mut count = 0usize;
        let nb_size = self.graph.neighborhood_size().max(1) as usize;
        let check_pos = nb_size - 1;
        let mut neighbor_buf = vec![-1 as SizeType; nb_size];
        let total_samples = self.samples.rows();

        while let Some(gnode) = space.ng_queue.pop() {
            let tmp_node = gnode.node;
            if tmp_node < 0 || tmp_node >= total_samples {
                continue;
            }
            if !self.graph.read_neighbors(tmp_node, &mut neighbor_buf) {
                continue;
            }
            for &future_node in &neighbor_buf[..=check_pos] {
                if future_node < 0 {
                    break;
                }
                if future_node < total_samples {
                    self.samples.prefetch_row(future_node);
                }
            }

            if is_live(tmp_node) {
                if passes_filter(tmp_node) {
                    query_add_point(query, tmp_node, gnode.distance);
                    count += 1;
                }
                if gnode.distance > space.results.worst()
                    || space.number_of_checked_leaves > space.max_check
                {
                    space.relaxed_mono = true;
                }
            }

            let check_node = neighbor_buf[check_pos];
            if check_node < -1 {
                let latest_trees = self.trees.load();
                let tnode_idx = (-2 - check_node) as usize;
                if tnode_idx < latest_trees.nodes().len() {
                    let tnode = latest_trees[tnode_idx];
                    let mut i = -tnode.child_start;
                    while i > 0 && i < tnode.child_end {
                        if (i as usize) >= latest_trees.nodes().len() {
                            break;
                        }
                        let dup_id = latest_trees[i as usize].centerid;
                        if dup_id >= 0 && is_live(dup_id) && !space.check_and_set(dup_id) {
                            space.ng_queue.insert(NodeDistPair::new(dup_id, gnode.distance));
                        }
                        i += 1;
                    }
                }
            }

            for &nn_index in &neighbor_buf[..=check_pos] {
                if nn_index < 0 {
                    break;
                }
                if nn_index >= total_samples {
                    continue;
                }
                if space.check_and_set(nn_index) {
                    continue;
                }
                if let Some(distance2leaf) = self.samples.with_row(nn_index, &dist_fn) {
                    space.number_of_checked_leaves += 1;
                    space
                        .ng_queue
                        .insert(NodeDistPair::new(nn_index, distance2leaf));
                    space.results.insert(distance2leaf);
                }
            }

            if space.ng_queue.top().distance > space.spt_queue.top().distance {
                let next_limit = num_other_pivots + space.number_of_checked_leaves;
                tree_guard.search_trees(&self.samples, &dist_fn, space, next_limit);
            }

            if count >= batch {
                break;
            }
        }

        query_sort_result(query);
        count
    }

    fn populate_metadata(&self, query: &mut QueryResult, limit: usize) {
        if !query.with_meta {
            return;
        }
        let Some(meta) = self.metadata.read().clone() else {
            return;
        };
        let n = limit.min(query.results.len());
        for item in &mut query.results[..n] {
            if item.vid >= 0 {
                item.meta = meta.get_metadata(item.vid).unwrap_or_default();
            } else {
                item.meta.clear();
            }
        }
    }

    fn compute_refine_plan(&self) -> (SizeType, Vec<SizeType>, Vec<SizeType>) {
        let old_r = self.samples.rows();
        let mut new_r = old_r;
        let mut indices = Vec::with_capacity(old_r.max(0) as usize);
        let mut reverse_indices = vec![-1 as SizeType; old_r.max(0) as usize];

        let mut i: SizeType = 0;
        while i < new_r {
            if !self.deleted_id.contains(i) {
                indices.push(i);
                reverse_indices[i as usize] = i;
            } else {
                while new_r > i && self.deleted_id.contains(new_r - 1) {
                    reverse_indices[(new_r - 1) as usize] = -1;
                    new_r -= 1;
                }
                if new_r == i {
                    break;
                }
                let src = new_r - 1;
                indices.push(src);
                reverse_indices[src as usize] = i;
                new_r -= 1;
            }
            i += 1;
        }
        (new_r, indices, reverse_indices)
    }

    fn write_config_ini(&self, writer: &mut dyn Write) -> SptagResult<()> {
        if let Some(exp) = self.workspace_pool.peek_hash_exp() {
            self.params.update(|p| p.hash_table_exp = exp);
        }
        let p = self.params.read().clone();
        let has_meta = self.metadata.read().is_some();
        let has_meta_map = self.meta_to_vec.read().is_some();
        let has_quant = self.quantizer.read().is_some();

        if has_meta {
            writeln!(writer, "[MetaData]")?;
            writeln!(writer, "MetaDataFilePath={}", p.metadata_file)?;
            writeln!(writer, "MetaDataIndexPath={}", p.metadata_index_file)?;
            if has_meta_map {
                writeln!(writer, "MetaDataToVectorIndex=true")?;
            }
            writeln!(writer)?;
        }

        if has_quant {
            writeln!(writer, "[Quantizer]")?;
            writeln!(writer, "QuantizerFilePath={}", p.quantizer_file)?;
            writeln!(writer)?;
        }

        writeln!(writer, "[Index]")?;
        writeln!(writer, "IndexAlgoType=BKT")?;
        writeln!(writer, "ValueType={}", format_value_type(T::VALUE_TYPE))?;
        writeln!(writer)?;

        for &key in BKT_PARAM_KEYS {
            writeln!(writer, "{}={}", key, self.get_param_str(key))?;
        }
        writeln!(writer)?;
        Ok(())
    }

    fn get_param_str(&self, param: &str) -> String {
        let p = self.params.read();
        let t = self.trees.read();
        let g = self.graph.config.read();
        match param.trim().to_ascii_lowercase().as_str() {
            "treefilepath" => p.bkt_filename.clone(),
            "graphfilepath" => p.graph_filename.clone(),
            "vectorfilepath" => p.data_points_filename.clone(),
            "deletevectorfilepath" => p.delete_data_points_filename.clone(),
            "metadatafilepath" => p.metadata_file.clone(),
            "metadataindexpath" => p.metadata_index_file.clone(),
            "quantizerfilepath" => p.quantizer_file.clone(),
            "enablebfs" => t.bfs.to_string(),
            "bktnumber" => t.tree_number.to_string(),
            "bktkmeansk" => t.bkt_kmeans_k.to_string(),
            "bktleafsize" => t.bkt_leaf_size.to_string(),
            "samples" => t.samples.to_string(),
            "bktlambdafactor" => t.balance_factor.to_string(),
            "parallelbktbuild" => t.parallel_build.to_string(),
            "tptnumber" => g.tpt_number.to_string(),
            "tptleafsize" => g.tpt_leaf_size.to_string(),
            "numtopdimensiontptreesplit" | "numtopdimensiontptsplit" => {
                g.num_top_dimension_tpt_split.to_string()
            }
            "neighborhoodsize" => self.graph.neighborhood_size().to_string(),
            "graphneighborhoodscale" => g.neighborhood_scale.to_string(),
            "graphcefscale" => g.cef_scale.to_string(),
            "refineiterations" => g.refine_iter.to_string(),
            "enablerebuild" => g.rebuild.to_string(),
            "cef" => g.cef.to_string(),
            "addcef" => g.add_cef.to_string(),
            "maxcheckforrefinegraph" => g.max_check_for_refine_graph.to_string(),
            "rngfactor" => g.rng_factor.to_string(),
            "gpugraphtype" => g.gpu_graph_type.to_string(),
            "gpurefinesteps" => g.gpu_refine_steps.to_string(),
            "gpurefinedepth" => g.gpu_refine_depth.to_string(),
            "gpuleafsize" => g.gpu_leaf_size.to_string(),
            "headnumgpus" => g.head_num_gpus.to_string(),
            "tptbalancefactor" => g.tpt_balance_factor.to_string(),
            "paralleltptbuild" => g.tpt_parallel_build.to_string(),
            "numberofthreads" => p.number_of_threads.to_string(),
            "rebuildthreads" => p.rebuild_threads.to_string(),
            "distcalcmethod" => format_dist_method(p.dist_calc_method).to_string(),
            "deletepercentageforrefine" => p.delete_percentage_for_refine.to_string(),
            "addcountforrebuild" => p.add_count_for_rebuild.to_string(),
            "maxcheck" => p.max_check.to_string(),
            "thresholdofnumberofcontinuousnobetterpropagation" => {
                p.threshold_no_better_propagation.to_string()
            }
            "numberofinitialdynamicpivots" => p.num_initial_dynamic_pivots.to_string(),
            "numberofotherdynamicpivots" => p.num_other_dynamic_pivots.to_string(),
            "hashtableexponent" => p.hash_table_exp.to_string(),
            "datablocksize" => p.data_block_size.to_string(),
            "datacapacity" => p.data_capacity.to_string(),
            "metarecordsize" => p.meta_record_size.to_string(),
            "maxdistratio" => p.max_dist_ratio.to_string(),
            "indexalgotype" => "BKT".to_string(),
            "valuetype" => format_value_type(T::VALUE_TYPE).to_string(),
            _ => String::new(),
        }
    }

    fn set_param_str(&self, param: &str, value: &str) -> SptagResult<()> {
        let v = value.trim();
        match param.trim().to_ascii_lowercase().as_str() {
            "treefilepath" => self.params.update(|p| p.bkt_filename = v.to_string()),
            "graphfilepath" => self.params.update(|p| p.graph_filename = v.to_string()),
            "vectorfilepath" => self.params.update(|p| p.data_points_filename = v.to_string()),
            "deletevectorfilepath" => {
                self.params
                    .update(|p| p.delete_data_points_filename = v.to_string())
            }
            "metadatafilepath" => self.params.update(|p| p.metadata_file = v.to_string()),
            "metadataindexpath" => self.params.update(|p| p.metadata_index_file = v.to_string()),
            "quantizerfilepath" => self.params.update(|p| p.quantizer_file = v.to_string()),
            "enablebfs" => {
                if let Ok(x) = v.parse() {
                    self.trees.update(|t| t.bfs = x);
                }
            }
            "bktnumber" => {
                if let Ok(x) = v.parse() {
                    self.trees.update(|t| t.tree_number = x);
                }
            }
            "bktkmeansk" => {
                if let Ok(x) = v.parse() {
                    self.trees.update(|t| t.bkt_kmeans_k = x);
                }
            }
            "bktleafsize" => {
                if let Ok(x) = v.parse() {
                    self.trees.update(|t| t.bkt_leaf_size = x);
                }
            }
            "samples" => {
                if let Ok(x) = v.parse() {
                    self.trees.update(|t| t.samples = x);
                    self.graph.config.update(|c| c.samples = x);
                }
            }
            "bktlambdafactor" => {
                if let Ok(x) = v.parse() {
                    self.trees.update(|t| t.balance_factor = x);
                }
            }
            "parallelbktbuild" => {
                if let Ok(x) = parse_bool(v) {
                    self.trees.update(|t| t.parallel_build = x);
                }
            }
            "tptnumber" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.tpt_number = x);
                }
            }
            "tptleafsize" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.tpt_leaf_size = x);
                }
            }
            "numtopdimensiontptreesplit" | "numtopdimensiontptsplit" => {
                if let Ok(x) = v.parse() {
                    self.graph
                        .config
                        .update(|c| c.num_top_dimension_tpt_split = x);
                }
            }
            "neighborhoodsize" => {
                if let Ok(x) = v.parse() {
                    self.graph.set_neighborhood_size(x);
                }
            }
            "graphneighborhoodscale" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.neighborhood_scale = x);
                }
            }
            "graphcefscale" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.cef_scale = x);
                }
            }
            "refineiterations" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.refine_iter = x);
                }
            }
            "enablerebuild" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.rebuild = x);
                }
            }
            "cef" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.cef = x);
                }
            }
            "addcef" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.add_cef = x);
                }
            }
            "maxcheckforrefinegraph" => {
                if let Ok(x) = v.parse() {
                    self.graph
                        .config
                        .update(|c| c.max_check_for_refine_graph = x);
                }
            }
            "rngfactor" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.rng_factor = x);
                }
            }
            "gpugraphtype" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.gpu_graph_type = x);
                }
            }
            "gpurefinesteps" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.gpu_refine_steps = x);
                }
            }
            "gpurefinedepth" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.gpu_refine_depth = x);
                }
            }
            "gpuleafsize" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.gpu_leaf_size = x);
                }
            }
            "headnumgpus" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.head_num_gpus = x);
                }
            }
            "tptbalancefactor" => {
                if let Ok(x) = v.parse() {
                    self.graph.config.update(|c| c.tpt_balance_factor = x);
                }
            }
            "paralleltptbuild" => {
                if let Ok(x) = parse_bool(v) {
                    self.graph.config.update(|c| c.tpt_parallel_build = x);
                }
            }
            "numberofthreads" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.number_of_threads = x);
                    self.graph.config.update(|c| c.thread_num = x);
                }
            }
            "rebuildthreads" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.rebuild_threads = x);
                }
            }
            "distcalcmethod" => {
                if let Ok(m) = DistCalcMethod::from_str(v) {
                    self.params.update(|p| p.dist_calc_method = m);
                    self.dist_method_atomic.store(m as u8, Ordering::Release);
                }
            }
            "deletepercentageforrefine" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.delete_percentage_for_refine = x);
                }
            }
            "addcountforrebuild" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.add_count_for_rebuild = x);
                }
            }
            "maxcheck" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.max_check = x);
                }
            }
            "thresholdofnumberofcontinuousnobetterpropagation" => {
                if let Ok(x) = v.parse() {
                    self.params
                        .update(|p| p.threshold_no_better_propagation = x);
                }
            }
            "numberofinitialdynamicpivots" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.num_initial_dynamic_pivots = x);
                }
            }
            "numberofotherdynamicpivots" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.num_other_dynamic_pivots = x);
                }
            }
            "hashtableexponent" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.hash_table_exp = x);
                }
            }
            "datablocksize" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.data_block_size = x);
                }
            }
            "datacapacity" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.data_capacity = x);
                }
            }
            "metarecordsize" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.meta_record_size = x);
                }
            }
            "maxdistratio" => {
                if let Ok(x) = v.parse() {
                    self.params.update(|p| p.max_dist_ratio = x);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl<T: VectorElement> Drop for BktInner<T> {
    fn drop(&mut self) {
        self.join_pending_rebuild();
        let p = self
            .quantizer_fast
            .swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            unsafe {
                drop(Box::from_raw(p));
            }
        }
    }
}

impl<T: VectorElement> GraphIndexContext<T> for BktInner<T> {
    #[inline]
    fn samples(&self) -> &Dataset<T> {
        &self.samples
    }

    #[inline]
    fn data_block_size(&self) -> SizeType {
        self.params.read().data_block_size
    }

    #[inline]
    fn data_capacity(&self) -> SizeType {
        self.params.read().data_capacity
    }

    #[inline]
    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.quantizer.read().clone()
    }

    #[inline]
    fn needs_raw_query_target(&self) -> bool {
        false
    }

    #[inline]
    fn dist_between_stored(&self, x: &[T], y: &[T]) -> f32 {
        let method = self.fast_dist_method();
        if let Some(q) = self.fast_quantizer() {
            let xb = bytemuck::cast_slice(x);
            let yb = bytemuck::cast_slice(y);
            return match method {
                DistCalcMethod::L2 => q.l2_distance_sdc(xb, yb),
                _ => q.cosine_distance_sdc(xb, yb),
            };
        }
        compute_distance(x, y, method)
    }

    #[inline]
    fn dist_from_prepared_query(&self, prepared_x: &[u8], stored_y: &[T]) -> f32 {
        let method = self.fast_dist_method();
        if let Some(q) = self.fast_quantizer() {
            let yb = bytemuck::cast_slice(stored_y);
            return match method {
                DistCalcMethod::L2 => q.l2_distance(prepared_x, yb),
                _ => q.cosine_distance(prepared_x, yb),
            };
        }
        compute_distance(bytemuck::cast_slice(prepared_x), stored_y, method)
    }

    fn refine_search(&self, query: &mut QueryResult, search_deleted: bool) {
        let refine_mc = self.graph.config.read().max_check_for_refine_graph;
        let mut ws = self.rent_ws(query.result_num, None, refine_mc);
        self.search_internal(query, &mut ws, search_deleted, false, None);
        self.workspace_pool.release(ws);
    }
}

impl<T: VectorElement> IterativeSearchBackend for BktInner<T> {
    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn rent_workspace(
        &self,
        batch: usize,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Box<WorkSpace> {
        self.rent_ws(batch, filter, max_check)
    }

    fn return_workspace(&self, ws: Box<WorkSpace>) {
        self.workspace_pool.release(ws);
    }

    fn search_iterative_next(
        &self,
        query: &mut QueryResult,
        ws: &mut WorkSpace,
        batch: usize,
        is_first: bool,
        search_deleted: bool,
    ) -> SptagResult<usize> {
        if !self.ready.load(Ordering::Acquire) {
            return Err(ErrorCode::EmptyIndex);
        }
        if is_first {
            ws.reset_result(ws.max_check, batch);
        }
        let count = self.search_iterative_internal(query, ws, is_first, batch, search_deleted);
        self.populate_metadata(query, count);
        Ok(count)
    }
}

const BKT_PARAM_KEYS: &[&str] = &[
    "TreeFilePath",
    "GraphFilePath",
    "VectorFilePath",
    "DeleteVectorFilePath",
    "EnableBfs",
    "BKTNumber",
    "BKTKmeansK",
    "BKTLeafSize",
    "Samples",
    "BKTLambdaFactor",
    "ParallelBKTBuild",
    "TPTNumber",
    "TPTLeafSize",
    "NumTopDimensionTpTreeSplit",
    "NeighborhoodSize",
    "GraphNeighborhoodScale",
    "GraphCEFScale",
    "RefineIterations",
    "EnableRebuild",
    "CEF",
    "AddCEF",
    "MaxCheckForRefineGraph",
    "RNGFactor",
    "GPUGraphType",
    "GPURefineSteps",
    "GPURefineDepth",
    "GPULeafSize",
    "HeadNumGPUs",
    "TPTBalanceFactor",
    "ParallelTPTBuild",
    "NumberOfThreads",
    "DistCalcMethod",
    "DeletePercentageForRefine",
    "AddCountForRebuild",
    "MaxCheck",
    "ThresholdOfNumberOfContinuousNoBetterPropagation",
    "NumberOfInitialDynamicPivots",
    "NumberOfOtherDynamicPivots",
    "HashTableExponent",
    "DataBlockSize",
    "DataCapacity",
    "MetaRecordSize",
];

fn format_dist_method(m: DistCalcMethod) -> &'static str {
    match m {
        DistCalcMethod::L2 => "L2",
        DistCalcMethod::Cosine => "Cosine",
        DistCalcMethod::InnerProduct => "InnerProduct",
        DistCalcMethod::Undefined => "Undefined",
    }
}

fn format_value_type(v: VectorValueType) -> &'static str {
    match v {
        VectorValueType::Int8 => "Int8",
        VectorValueType::UInt8 => "UInt8",
        VectorValueType::Int16 => "Int16",
        VectorValueType::Float => "Float",
        VectorValueType::Undefined => "Undefined",
    }
}

fn parse_bool(s: &str) -> Result<bool, ()> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(()),
    }
}

/// Complete in-memory BKT + RNG graph index matching `SPTAG::BKT::Index<T>`.
pub struct BktIndex<T: VectorElement> {
    inner: Arc<BktInner<T>>,
    iter_id: u64,
}

impl<T: VectorElement> Default for BktIndex<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: VectorElement> Drop for BktIndex<T> {
    fn drop(&mut self) {
        unregister_iterative_backend(self.iter_id);
    }
}

impl<T: VectorElement> BktIndex<T> {
    pub fn new() -> Self {
        let inner = Arc::new(BktInner::new());
        let weak: std::sync::Weak<dyn IterativeSearchBackend> =
            Arc::downgrade(&(inner.clone() as Arc<dyn IterativeSearchBackend>));
        let iter_id = register_iterative_backend(weak);
        Self { inner, iter_id }
    }

    pub fn create_instance(
        algo: IndexAlgoType,
        value_type: VectorValueType,
    ) -> Option<Arc<dyn VectorIndex>> {
        crate::Core::vector_index::create_mem_instance(algo, value_type)
    }

    #[inline]
    pub fn samples(&self) -> &Dataset<T> {
        &self.inner.samples
    }

    #[inline]
    pub fn trees(&self) -> &ReadMostly<BKTree> {
        &self.inner.trees
    }

    #[inline]
    pub fn graph(&self) -> &NeighborhoodGraph {
        &self.inner.graph
    }

    #[inline]
    pub fn deleted_ids(&self) -> &LabelSet {
        &self.inner.deleted_id
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        self.inner.ready.load(Ordering::Acquire)
    }

    pub fn build_index_typed(
        &self,
        data: &[T],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<()> {
        self.build_index(bytemuck::cast_slice(data), vector_num, dimension, normalized)
    }

    pub fn build_index_with_metadata(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<()> {
        self.inner.metadata.store(metadata);
        let res = VectorIndex::build_index(self, data, vector_num, dimension, normalized);
        if res.is_ok() && with_meta_index {
            self.inner.build_meta_mapping_unlocked(false);
        }
        res
    }

    pub fn build_meta_mapping(&self, check_deleted: bool) {
        let _del_guard = self.inner.m_data_delete_lock.read();
        self.inner.build_meta_mapping_unlocked(check_deleted);
    }

    pub fn has_meta_mapping(&self) -> bool {
        self.inner.meta_to_vec.read().is_some()
    }

    pub fn delete_index_by_meta(&self, meta: &[u8]) -> SptagResult<()> {
        let vid_opt = self
            .inner
            .meta_to_vec
            .read()
            .as_ref()
            .and_then(|m| m.get(meta).copied());
        if let Some(vid) = vid_opt {
            self.delete_index_by_id(vid)
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    pub fn add_index_id(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
    ) -> SptagResult<(SizeType, SizeType)> {
        VectorIndex::add_index_id(self, data, vector_num, dimension)
    }

    pub fn add_index_idx(&self, begin: SizeType, end: SizeType) -> SptagResult<()> {
        VectorIndex::add_index_idx(self, begin, end)
    }

    pub fn delete_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        VectorIndex::delete_index_by_id(self, id)
    }

    pub fn reset_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        VectorIndex::reset_index_by_id(self, id)
    }

    pub fn contain_sample(&self, idx: SizeType) -> bool {
        VectorIndex::contain_sample(self, idx)
    }

    pub fn refine_index(
        &self,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<Arc<dyn VectorIndex>> {
        VectorIndex::refine_index(self, old_to_new)
    }

    pub fn refine_index_typed(&self, old_to_new: Option<&mut Vec<SizeType>>) -> SptagResult<Self> {
        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();
        self.inner.join_pending_rebuild();

        let (new_r, indices, reverse_indices) = self.inner.compute_refine_plan();
        if new_r == 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        if let Some(out_map) = old_to_new {
            *out_map = reverse_indices.clone();
        }

        let refined = Self::new();
        let src_params = self.inner.params.read().clone();
        refined
            .inner
            .dist_method_atomic
            .store(src_params.dist_calc_method as u8, Ordering::Release);
        refined.inner.params.store(src_params);
        let src_q = self.inner.quantizer.read().clone();
        refined.inner.set_quantizer_internal(src_q);
        refined
            .inner
            .trees
            .store(self.inner.trees.read().clone_config());
        refined
            .inner
            .graph
            .config
            .store(self.inner.graph.config.read().clone());
        refined
            .inner
            .graph
            .set_neighborhood_size(self.inner.graph.neighborhood_size());

        let dim = self.inner.samples.cols();
        let (block_size, capacity, num_threads, dist_method) = {
            let p = refined.inner.params.read();
            (
                p.data_block_size,
                p.data_capacity,
                p.number_of_threads.max(1) as usize,
                p.dist_calc_method,
            )
        };
        let dim_u = dim.max(0) as usize;
        let mut flat_samples = vec![T::zeroed(); (new_r as usize) * dim_u];
        for (new_idx, &old_idx) in indices.iter().enumerate() {
            self.inner.samples.with_row(old_idx, |row| {
                flat_samples[new_idx * dim_u..(new_idx + 1) * dim_u].copy_from_slice(&row[..dim_u]);
            });
        }
        refined
            .inner
            .samples
            .initialize(new_r, dim, block_size, capacity, Some(&flat_samples));
        refined.inner.deleted_id.initialize(
            new_r,
            block_size,
            capacity,
            InvalidIDBehavior::AlwaysContains,
        );

        if let Some(meta) = self.inner.metadata.read().as_ref() {
            let new_meta = MemMetadataSet::refine_from(meta.as_ref(), &indices);
            refined.inner.metadata.store(Some(Arc::new(new_meta)));
        }

        let sample_map = {
            let mut new_tree = refined.inner.trees.read().clone_config();
            new_tree.quantizer = refined.inner.quantizer.read().clone();
            new_tree.build_trees(
                &refined.inner.samples,
                dist_method,
                num_threads,
                None,
                None,
                false,
                None,
            );
            let sm = new_tree.sample_map().clone();
            refined.inner.trees.store(new_tree);
            sm
        };

        self.inner.graph.refine_graph_subset(
            self.inner.as_ref(),
            &indices,
            &reverse_indices,
            &refined.inner.graph,
            Some(&sample_map),
        )?;

        if self.inner.meta_to_vec.read().is_some() {
            refined.inner.build_meta_mapping_unlocked(false);
        }
        refined.inner.ready.store(true, Ordering::Release);
        Ok(refined)
    }

    pub fn rent_workspace(
        &self,
        batch: usize,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Box<WorkSpace> {
        self.inner.rent_ws(batch, filter, max_check)
    }

    pub fn return_workspace(&self, ws: Box<WorkSpace>) {
        self.inner.workspace_pool.release(ws);
    }

    pub fn search_index_iterative_next(
        &self,
        query: &mut QueryResult,
        workspace: &mut WorkSpace,
        batch: usize,
        is_first: bool,
        search_deleted: bool,
    ) -> SptagResult<usize> {
        self.inner
            .search_iterative_next(query, workspace, batch, is_first, search_deleted)
    }

    pub fn search_index_iterative_from_nearest(
        &self,
        query: &mut QueryResult,
        space: &mut WorkSpace,
        is_first: bool,
        search_deleted: bool,
    ) -> bool {
        if !self.is_ready() {
            return false;
        }
        if is_first {
            let mc = self.inner.params.read().max_check;
            space.reset_result(mc, query.result_num);
            let f_clone = space.filter_func.clone();
            let f_ref: Option<&dyn Fn(&[u8]) -> bool> =
                f_clone.as_ref().map(|arc| arc.as_ref() as &dyn Fn(&[u8]) -> bool);
            self.inner
                .search_internal(query, space, search_deleted, true, f_ref);
            space.node_check_status.clear();
            for item in &query.results[..query.result_num.min(query.results.len())] {
                if item.vid >= 0 {
                    space.node_check_status.check_and_set(item.vid);
                }
            }
            let eval_bytes: Vec<u8> = query
                .quantized_target
                .as_ref()
                .cloned()
                .unwrap_or_else(|| query.target.clone());
            let nb_size = self.inner.graph.neighborhood_size().max(1) as usize;
            let mut nb_buf = vec![-1 as SizeType; nb_size];
            for item in &query.results[..query.result_num.min(query.results.len())] {
                if item.vid < 0 {
                    continue;
                }
                nb_buf.fill(-1);
                if !self.inner.graph.read_neighbors(item.vid, &mut nb_buf) {
                    continue;
                }
                for &nn_idx in &nb_buf {
                    if nn_idx < 0 {
                        break;
                    }
                    if space.check_and_set(nn_idx) {
                        continue;
                    }
                    if let Some(dist) = self
                        .inner
                        .samples
                        .with_row(nn_idx, |r| self.inner.compute_dist_slices(&eval_bytes, r))
                    {
                        space.ng_queue.insert(NodeDistPair::new(nn_idx, dist));
                    }
                }
            }
        } else {
            let batch = query.result_num.max(1);
            query.reset();
            self.inner
                .search_iterative_internal(query, space, false, batch, search_deleted);
        }

        if query.results.first().is_none_or(|r| r.vid < 0) {
            return false;
        }
        let n = query.result_num;
        self.inner.populate_metadata(query, n);
        true
    }

    pub fn get_iterator(
        &self,
        target: &[u8],
        search_deleted: bool,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Option<ResultIterator> {
        if !self.is_ready() {
            return None;
        }
        let backend: Arc<dyn IterativeSearchBackend> = self.inner.clone();
        Some(ResultIterator::new(
            backend,
            target,
            search_deleted,
            1,
            filter,
            max_check,
        ))
    }

    pub fn search_tree(&self, query: &mut QueryResult) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        if let Some(q) = self.inner.quantizer.read().as_ref() {
            prepare_query_quantized_target(query, q);
        }
        let eval_bytes: Vec<u8> = query
            .quantized_target
            .as_ref()
            .cloned()
            .unwrap_or_else(|| query.target.clone());
        let refine_mc = self.inner.graph.config.read().max_check_for_refine_graph;
        let init_pivots = self.inner.params.read().num_initial_dynamic_pivots;
        let mut ws = self.inner.rent_ws(query.result_num, None, refine_mc);
        let dist_fn =
            |stored_row: &[T]| -> f32 { self.inner.compute_dist_slices(&eval_bytes, stored_row) };
        {
            let tree_guard = self.inner.trees.read();
            tree_guard.init_search_trees(&self.inner.samples, &dist_fn, &mut ws);
            tree_guard.search_trees(&self.inner.samples, &dist_fn, &mut ws, init_pivots);
        }
        let cap = query.result_num.min(query.results.len());
        for slot in &mut query.results[..cap] {
            if let Some(cell) = ws.ng_queue.pop() {
                slot.vid = cell.node;
                slot.dist = cell.distance;
            } else {
                slot.vid = -1;
                slot.dist = MAX_DIST;
            }
        }
        self.inner.workspace_pool.release(ws);
        Ok(())
    }

    pub fn get_distance(&self, target: &[u8], idx: SizeType) -> f32 {
        self.inner
            .samples
            .with_row(idx, |row| self.inner.compute_dist_slices(target, row))
            .unwrap_or(MAX_DIST)
    }

    pub fn check(&self) -> SptagResult<()> {
        let total = self.inner.samples.rows();
        for i in 0..total {
            if !self.inner.deleted_id.contains(i) {
                let Some(row) = self.inner.samples.get_row(i) else {
                    return Err(ErrorCode::Fail);
                };
                let mut qr = QueryResult::new(bytemuck::cast_slice(&row), 1, false);
                self.search_index(&mut qr, false)?;
                if qr.results.first().is_none_or(|r| r.vid != i) {
                    return Err(ErrorCode::Fail);
                }
            }
        }
        Ok(())
    }

    pub fn save_index_to_folder(&self, folder: &Path) -> SptagResult<()> {
        VectorIndex::save_index_to_folder(self, folder)
    }

    pub fn load_index_from_folder(folder: &Path) -> SptagResult<Self> {
        let ini_path = folder.join("indexloader.ini");
        let ini = IniReader::load_from_file(&ini_path)?;

        let idx = Self::new();
        if ini.does_section_exist("MetaData") {
            if let Some(mf) = ini.get_parameter("MetaData", "MetaDataFilePath") {
                idx.inner.params.update(|p| p.metadata_file = mf.to_string());
            }
            if let Some(mif) = ini.get_parameter("MetaData", "MetaDataIndexPath") {
                idx.inner
                    .params
                    .update(|p| p.metadata_index_file = mif.to_string());
            }
        }
        if ini.does_section_exist("Quantizer") {
            if let Some(qf) = ini.get_parameter("Quantizer", "QuantizerFilePath") {
                idx.inner
                    .params
                    .update(|p| p.quantizer_file = qf.to_string());
            }
        }

        for (k, v) in ini.section_parameters("Index") {
            idx.inner.set_param_str(k, v)?;
        }

        let p = idx.inner.params.read().clone();
        let vec_path = folder.join(&p.data_points_filename);
        let tree_path = folder.join(&p.bkt_filename);
        let graph_path = folder.join(&p.graph_filename);
        let del_path = folder.join(&p.delete_data_points_filename);

        idx.inner
            .samples
            .load_from_file(&vec_path, p.data_block_size, p.data_capacity)?;
        {
            let mut loaded_tree = idx.inner.trees.read().clone_config();
            loaded_tree.load_trees_from_file(&tree_path)?;
            idx.inner.trees.store(loaded_tree);
        }
        idx.inner
            .graph
            .load_graph_from_file(&graph_path, p.data_block_size, p.data_capacity)?;

        if del_path.exists() {
            idx.inner.deleted_id.load_from_file(
                &del_path,
                p.data_block_size,
                p.data_capacity,
                InvalidIDBehavior::AlwaysContains,
            )?;
        } else {
            let alt_del = folder.join("deleteid.bin");
            if alt_del.exists() {
                idx.inner.deleted_id.load_from_file(
                    &alt_del,
                    p.data_block_size,
                    p.data_capacity,
                    InvalidIDBehavior::AlwaysContains,
                )?;
            } else {
                idx.inner.deleted_id.initialize(
                    idx.inner.samples.rows(),
                    p.data_block_size,
                    p.data_capacity,
                    InvalidIDBehavior::AlwaysContains,
                );
            }
        }

        if idx.inner.samples.rows() != idx.inner.graph.rows()
            || idx.inner.samples.rows() != idx.inner.deleted_id.rows()
        {
            return Err(ErrorCode::FailedParseValue);
        }

        if ini.does_section_exist("MetaData") {
            let meta_path = folder.join(&p.metadata_file);
            let meta_idx_path = folder.join(&p.metadata_index_file);
            let mem_meta = MemMetadataSet::load_from_files(&meta_path, &meta_idx_path)?;
            idx.inner.metadata.store(Some(Arc::new(mem_meta)));
            if ini
                .get_parameter("MetaData", "MetaDataToVectorIndex")
                .is_some_and(|v| v.eq_ignore_ascii_case("true"))
            {
                idx.inner.build_meta_mapping_unlocked(true);
            }
        }

        if ini.does_section_exist("Quantizer") {
            let q_path = folder.join(&p.quantizer_file);
            let q_file = File::open(&q_path).map_err(|_| ErrorCode::FailedOpenFile)?;
            let mut q_reader = BufReader::new(q_file);
            if let Some(q) = load_quantizer(&mut q_reader)? {
                idx.set_quantizer(Some(q));
            }
        }

        idx.inner.ready.store(true, Ordering::Release);
        Ok(idx)
    }
}

impl<T: VectorElement> VectorIndex for BktIndex<T> {
    fn build_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<()> {
        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();
        self.inner
            .build_index_unlocked(data, vector_num, dimension, normalized)
    }

    fn add_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<()> {
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }

        let (begin, end) = {
            let _add_guard = self.inner.m_data_add_lock.lock();
            let _del_guard = self.inner.m_data_delete_lock.read();

            let begin = self.inner.samples.rows();
            let end = begin + vector_num;

            if begin == 0 {
                if let Some(meta_in) = metadata {
                    let mem_meta = MemMetadataSet::new();
                    mem_meta.add_batch(meta_in.as_ref());
                    self.inner.metadata.store(Some(Arc::new(mem_meta)));
                }
                self.inner
                    .build_index_unlocked(data, vector_num, dimension, normalized)?;
                if with_meta_index && self.inner.metadata.read().is_some() {
                    self.inner.build_meta_mapping_unlocked(false);
                }
                return Ok(());
            }

            let (vecs, stored_dim, _) =
                self.inner
                    .encode_input_vectors(data, vector_num, dimension, normalized)?;
            if stored_dim != self.inner.samples.cols() {
                return Err(ErrorCode::DimensionSizeMismatch);
            }

            let capacity = self.inner.params.read().data_capacity;
            if begin > capacity - vector_num {
                return Err(ErrorCode::MemoryOverFlow);
            }

            self.inner.samples.add_batch(vector_num, Some(&vecs))?;
            self.inner.graph.add_batch(vector_num)?;
            self.inner.deleted_id.add_batch(vector_num)?;

            let current_meta = self.inner.metadata.read().clone();
            if let Some(cur_meta) = current_meta {
                if let Some(meta_in) = metadata {
                    cur_meta.add_batch(meta_in.as_ref());
                    if with_meta_index && self.inner.meta_to_vec.read().is_none() {
                        self.inner.build_meta_mapping_unlocked(true);
                    } else if self.inner.meta_to_vec.read().is_some() {
                        for i in begin..end {
                            if let Some(mbytes) = cur_meta.get_metadata(i) {
                                self.inner.update_meta_mapping_unlocked(mbytes, i);
                            }
                        }
                    }
                } else {
                    for _ in begin..end {
                        cur_meta.add(&[]);
                    }
                }
            } else if let Some(meta_in) = metadata {
                let mem_meta = MemMetadataSet::new();
                for _ in 0..begin {
                    mem_meta.add(&[]);
                }
                mem_meta.add_batch(meta_in.as_ref());
                let arc_meta: Arc<dyn MetadataSet> = Arc::new(mem_meta);
                self.inner.metadata.store(Some(arc_meta));
                if with_meta_index {
                    self.inner.build_meta_mapping_unlocked(true);
                }
            }

            (begin, end)
        };

        let _del_guard = self.inner.m_data_delete_lock.read();
        self.inner.maybe_trigger_tree_rebuild(end);
        let add_cef = self.inner.graph.config.read().add_cef.max(1) as usize;
        for node in begin..end {
            self.inner
                .graph
                .refine_node(self.inner.as_ref(), node, true, true, add_cef);
        }
        Ok(())
    }

    fn add_index_id(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
    ) -> SptagResult<(SizeType, SizeType)> {
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }
        let _add_guard = self.inner.m_data_add_lock.lock();
        let begin = self.inner.samples.rows();
        if begin == 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        let (vecs, stored_dim, _) =
            self.inner
                .encode_input_vectors(data, vector_num, dimension, true)?;
        if stored_dim != self.inner.samples.cols() {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let capacity = self.inner.params.read().data_capacity;
        if begin > capacity - vector_num {
            return Err(ErrorCode::MemoryOverFlow);
        }
        self.inner.samples.add_batch(vector_num, Some(&vecs))?;
        self.inner.graph.add_batch(vector_num)?;
        self.inner.deleted_id.add_batch(vector_num)?;
        Ok((begin, begin + vector_num))
    }

    fn add_index_idx(&self, begin: SizeType, end: SizeType) -> SptagResult<()> {
        let _del_guard = self.inner.m_data_delete_lock.read();
        self.inner.maybe_trigger_tree_rebuild(end);
        let add_cef = self.inner.graph.config.read().add_cef.max(1) as usize;
        for node in begin..end {
            self.inner
                .graph
                .refine_node(self.inner.as_ref(), node, true, true, add_cef);
        }
        Ok(())
    }

    fn delete_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        let _del_guard = self.inner.m_data_delete_lock.read();
        if self.inner.deleted_id.insert(id) {
            Ok(())
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    fn reset_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        let _del_guard = self.inner.m_data_delete_lock.read();
        if self.inner.deleted_id.reset(id) {
            Ok(())
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    fn delete_index_by_vectors(&self, vectors: &[u8], vector_num: SizeType) -> SptagResult<()> {
        if vector_num <= 0 {
            return Ok(());
        }
        let dim = self.get_feature_dim().max(1) as usize;
        let stride = if let Some(q) = self.inner.quantizer.read().as_ref() {
            if vectors.len() >= (vector_num as usize) * q.reconstruct_size() {
                q.reconstruct_size()
            } else {
                dim * std::mem::size_of::<T>()
            }
        } else {
            dim * std::mem::size_of::<T>()
        };
        if vectors.len() < (vector_num as usize) * stride {
            return Err(ErrorCode::LackOfInputs);
        }
        let cef = self.inner.graph.config.read().cef.max(1) as usize;
        for i in 0..(vector_num as usize) {
            let slice = &vectors[i * stride..(i + 1) * stride];
            let mut qr = QueryResult::new(slice, cef, false);
            self.search_index(&mut qr, false)?;
            for item in &qr.results {
                if item.vid >= 0 && item.dist < 1e-6 {
                    let _ = self.delete_index_by_id(item.vid);
                }
            }
        }
        Ok(())
    }

    fn search_index(&self, query: &mut QueryResult, search_deleted: bool) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        let mut ws = self.inner.rent_ws(query.result_num, None, 0);
        self.inner
            .search_internal(query, &mut ws, search_deleted, true, None);
        self.inner.workspace_pool.release(ws);
        let n = query.result_num;
        self.inner.populate_metadata(query, n);
        Ok(())
    }

    fn search_index_with_max_check(
        &self,
        query: &mut QueryResult,
        max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        let mut ws = self.inner.rent_ws(query.result_num, None, max_check);
        self.inner
            .search_internal(query, &mut ws, search_deleted, true, None);
        self.inner.workspace_pool.release(ws);
        let n = query.result_num;
        self.inner.populate_metadata(query, n);
        Ok(())
    }

    fn search_index_with_filter(
        &self,
        query: &mut QueryResult,
        filter: &dyn Fn(&[u8]) -> bool,
        max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        let mut ws = self.inner.rent_ws(query.result_num, None, max_check);
        self.inner
            .search_internal(query, &mut ws, search_deleted, true, Some(filter));
        self.inner.workspace_pool.release(ws);
        let n = query.result_num;
        self.inner.populate_metadata(query, n);
        Ok(())
    }

    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let method = self.inner.fast_dist_method();
        if let Some(q) = self.inner.fast_quantizer() {
            match method {
                DistCalcMethod::L2 => q.l2_distance(p_x, p_y),
                _ => q.cosine_distance(p_x, p_y),
            }
        } else {
            let xs: &[T] = bytemuck::cast_slice(p_x);
            let ys: &[T] = bytemuck::cast_slice(p_y);
            compute_distance(xs, ys, method)
        }
    }

    fn accurate_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let method = self.inner.fast_dist_method();
        if method == DistCalcMethod::L2 {
            return self.compute_distance(p_x, p_y);
        }
        let base = self.inner.base_value() as f32;
        let base_sq = base * base;
        let xy = base_sq - self.compute_distance(p_x, p_y);
        if method == DistCalcMethod::InnerProduct {
            return 1.0 - xy;
        }
        let xx = base_sq - self.compute_distance(p_x, p_x);
        let yy = base_sq - self.compute_distance(p_y, p_y);
        let denom = xx.max(0.0).sqrt() * yy.max(0.0).sqrt();
        if denom <= 1e-12 {
            1.0
        } else {
            1.0 - xy / denom
        }
    }

    fn get_sample_bytes(&self, idx: SizeType) -> Option<Vec<u8>> {
        self.inner
            .samples
            .with_row(idx, |row| bytemuck::cast_slice(row).to_vec())
    }

    fn raw_sample_ptr(&self, idx: SizeType) -> Option<(*const u8, usize)> {
        self.inner.samples.raw_row_bytes(idx)
    }

    fn estimated_memory_bytes(&self) -> usize {
        (self.inner.samples.buffer_size() + self.inner.graph.buffer_size()) as usize
    }

    fn create_search_workspace(
        &self,
        result_num: usize,
    ) -> Option<Box<crate::Core::Common::workspace::WorkSpace>> {
        let (cfg_max_check, hash_exp) = {
            let p = self.inner.params.load();
            (p.max_check, p.hash_table_exp)
        };
        let refine_mc = self.inner.graph.config.load().max_check_for_refine_graph;
        let init_mc = cfg_max_check.max(refine_mc);
        let mut ws = Box::new(WorkSpace::new());
        ws.initialize(init_mc, hash_exp);
        ws.reset(cfg_max_check, result_num.max(1));
        Some(ws)
    }

    fn search_with_workspace(
        &self,
        query: &mut QueryResult,
        ws: &mut crate::Core::Common::workspace::WorkSpace,
        search_deleted: bool,
    ) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        let cfg_max_check = self.inner.params.load().max_check;
        ws.reset(cfg_max_check, query.result_num.max(1));
        self.inner
            .search_internal(query, ws, search_deleted, true, None);
        if query.with_meta {
            let n = query.result_num;
            self.inner.populate_metadata(query, n);
        }
        Ok(())
    }

    fn clone_for_numa_node(&self, node_id: usize) -> Option<Arc<dyn VectorIndex>> {
        if !self.is_ready() {
            return None;
        }
        let src = &self.inner;
        let params_clone = src.params.load().clone();
        let method = src.fast_dist_method();
        let q_clone = src.fast_quantizer().cloned();
        let meta_clone = src.metadata.load().clone();
        let tree_clone = src.trees.load().clone();
        let samples_clone = Arc::new(src.samples.clone_for_numa_node(node_id));
        let graph_clone = Arc::new(src.graph.clone_for_numa_node(node_id));
        let del_clone = src.deleted_id.clone_snapshot();

        let new_inner = Arc::new(BktInner {
            samples: samples_clone,
            trees: Arc::new(ReadMostly::new(tree_clone)),
            graph: graph_clone,
            deleted_id: del_clone,
            m_data_add_lock: Mutex::new(()),
            m_data_delete_lock: RwLock::new(()),
            params: ReadMostly::new(params_clone),
            dist_method_atomic: std::sync::atomic::AtomicU8::new(method as u8),
            has_quantizer: AtomicBool::new(false),
            quantizer_fast: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            quantizer_retired: Mutex::new(Vec::new()),
            quantizer: RwLock::new(None),
            metadata: ReadMostly::new(meta_clone),
            meta_to_vec: RwLock::new(None),
            workspace_pool: WorkSpacePool::new(),
            ready: AtomicBool::new(true),
            rebuild_running: Arc::new(AtomicBool::new(false)),
            rebuild_handle: Mutex::new(None),
        });
        new_inner.set_quantizer_internal(q_clone);
        let weak: std::sync::Weak<dyn IterativeSearchBackend> =
            Arc::downgrade(&(new_inner.clone() as Arc<dyn IterativeSearchBackend>));
        let iter_id = register_iterative_backend(weak);
        Some(Arc::new(BktIndex {
            inner: new_inner,
            iter_id,
        }))
    }

    fn diversify_candidates(
        &self,
        candidates: &mut [crate::Core::BasicResult],
        target_count: usize,
        rng_factor: f32,
    ) {
        if rng_factor <= 0.0 || target_count == 0 || candidates.len() <= target_count {
            return;
        }
        if self.inner.fast_quantizer().is_some() {
            return;
        }
        let valid_len = candidates
            .iter()
            .position(|r| r.vid < 0)
            .unwrap_or(candidates.len());
        if valid_len <= target_count {
            return;
        }

        let samples_view = self.inner.samples.fast_view();
        let feat_dim = samples_view.cols();
        let row_bytes = feat_dim * std::mem::size_of::<T>();
        let method = self.inner.fast_dist_method();
        let raw_dist_fn = crate::Core::Common::select_distance_bytes_fn(T::VALUE_TYPE, method);

        let mut selected: Vec<crate::Core::BasicResult> = Vec::with_capacity(target_count);
        let mut selected_ptrs: Vec<*const u8> = Vec::with_capacity(target_count);
        let mut deferred: Vec<crate::Core::BasicResult> =
            Vec::with_capacity(valid_len - target_count);
        let protected_top = (target_count / 8).clamp(8, 32).min(target_count / 2);

        for i in 0..valid_len {
            if selected.len() >= target_count {
                break;
            }
            if i + 4 < valid_len {
                let pf_vid = candidates[i + 4].vid;
                if let Some(pf_ptr) = samples_view.row_raw_const(pf_vid) {
                    unsafe {
                        crate::Core::Common::DatasetFastView::<T>::prefetch_ptr_lines(
                            pf_ptr as *const u8,
                            row_bytes,
                        );
                    }
                }
            }
            let cand = &candidates[i];
            let Some(cand_ptr) = samples_view.row_raw_const(cand.vid) else {
                continue;
            };
            let cand_u8 = cand_ptr as *const u8;
            let mut keep = true;
            if selected.len() >= protected_top {
                for &prev_u8 in &selected_ptrs {
                    let nn_dist = unsafe { raw_dist_fn(cand_u8, prev_u8, feat_dim) };
                    if rng_factor * nn_dist <= cand.dist {
                        keep = false;
                        break;
                    }
                }
            }
            if keep {
                selected.push(cand.clone());
                selected_ptrs.push(cand_u8);
            } else {
                deferred.push(cand.clone());
            }
        }

        if selected.len() < target_count {
            let need = target_count - selected.len();
            selected.extend(deferred.into_iter().take(need));
        }
        for (dst, src) in candidates[..selected.len()].iter_mut().zip(selected.into_iter()) {
            *dst = src;
        }
    }

    fn contain_sample(&self, idx: SizeType) -> bool {
        idx >= 0 && idx < self.inner.deleted_id.rows() && !self.inner.deleted_id.contains(idx)
    }

    fn need_refine(&self) -> bool {
        let pct = self.inner.params.read().delete_percentage_for_refine;
        let threshold = ((self.get_num_samples() as f32) * pct) as usize;
        self.inner.deleted_id.count() > threshold
    }

    fn refine_index(
        &self,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<Arc<dyn VectorIndex>> {
        let refined = self.refine_index_typed(old_to_new)?;
        Ok(Arc::new(refined))
    }

    fn get_feature_dim(&self) -> DimensionType {
        self.inner.samples.cols()
    }

    fn get_num_samples(&self) -> SizeType {
        self.inner.samples.rows()
    }

    fn get_num_deleted(&self) -> SizeType {
        self.inner.deleted_id.count() as SizeType
    }

    fn get_dist_calc_method(&self) -> DistCalcMethod {
        self.inner.fast_dist_method()
    }

    fn get_index_algo_type(&self) -> IndexAlgoType {
        IndexAlgoType::BKT
    }

    fn get_vector_value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    fn get_parameter(&self, param: &str, _section: Option<&str>) -> String {
        if param == INTERNAL_ITER_ID_PARAM {
            return self.iter_id.to_string();
        }
        self.inner.get_param_str(param)
    }

    fn set_parameter(&self, param: &str, value: &str, _section: Option<&str>) -> SptagResult<()> {
        self.inner.set_param_str(param, value)
    }

    fn set_quantizer(&self, quantizer: Option<Arc<dyn IQuantizer>>) {
        self.inner.trees.update(|t| t.quantizer = quantizer.clone());
        self.inner.set_quantizer_internal(quantizer);
    }

    fn get_quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.inner.fast_quantizer().cloned()
    }

    fn set_metadata(&self, metadata: Option<Arc<dyn MetadataSet>>) {
        self.inner.metadata.store(metadata);
    }

    fn get_metadata(&self) -> Option<Arc<dyn MetadataSet>> {
        self.inner.metadata.read().clone()
    }

    fn save_index_to_folder(&self, folder: &Path) -> SptagResult<()> {
        self.save_index_to_folder_with_mapping(folder, None)
    }

    fn save_index_to_folder_with_mapping(
        &self,
        folder: &Path,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<()> {
        if !self.is_ready() || self.get_num_samples() - self.get_num_deleted() <= 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        if self.need_refine() {
            let refined = self.refine_index_typed(old_to_new)?;
            return refined.save_index_to_folder(folder);
        }
        if let Some(out) = old_to_new {
            out.clear();
        }

        fs::create_dir_all(folder).map_err(|_| ErrorCode::FailedCreateFile)?;

        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();
        self.inner.join_pending_rebuild();

        {
            let ini_file =
                File::create(folder.join("indexloader.ini")).map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut ini_writer = BufWriter::new(ini_file);
            self.inner.write_config_ini(&mut ini_writer)?;
            ini_writer.flush()?;
        }

        let p = self.inner.params.read().clone();
        self.inner
            .samples
            .save_to_file(&folder.join(&p.data_points_filename))?;
        self.inner
            .trees
            .read()
            .save_trees_to_file(&folder.join(&p.bkt_filename))?;
        self.inner
            .graph
            .save_graph_to_file(&folder.join(&p.graph_filename))?;
        self.inner
            .deleted_id
            .save_to_file(&folder.join(&p.delete_data_points_filename))?;

        if let Some(meta) = self.inner.metadata.read().as_ref() {
            meta.save_to_files(
                &folder.join(&p.metadata_file),
                &folder.join(&p.metadata_index_file),
            )?;
        }

        if let Some(q) = self.inner.quantizer.read().as_ref() {
            let qf =
                File::create(folder.join(&p.quantizer_file)).map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut qw = BufWriter::new(qf);
            q.save_quantizer(&mut qw)?;
            qw.flush()?;
        }

        Ok(())
    }
}
