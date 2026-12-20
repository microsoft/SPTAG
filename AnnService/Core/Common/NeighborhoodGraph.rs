use crate::Core::Common::workspace::{
    basic_result_less, make_query_from_stored_code, query_add_point, query_sort_result,
};
use byteorder::{LittleEndian, WriteBytesExt};
use parking_lot::Mutex;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    BasicResult, Dataset, DimensionType, ErrorCode, FineGrainedLock, IQuantizer, QueryResult,
    ReadMostly, SizeType, SptagResult, VectorElement, VectorIndex, VectorValueType, MAX_DIST,
    MAX_SIZE,
};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphType {
    RNG,
    NNG,
}

#[derive(Debug, Clone)]
pub struct GraphConfig {
    pub graph_type: GraphType,
    pub tpt_number: i32,
    pub tpt_leaf_size: i32,
    pub samples: i32,
    pub num_top_dimension_tpt_split: i32,
    pub neighborhood_scale: f32,
    pub cef_scale: f32,
    pub rng_factor: f32,
    pub refine_iter: i32,
    pub cef: i32,
    pub add_cef: i32,
    pub max_check_for_refine_graph: i32,
    pub gpu_graph_type: i32,
    pub gpu_refine_steps: i32,
    pub gpu_refine_depth: i32,
    pub gpu_leaf_size: i32,
    pub head_num_gpus: i32,
    pub tpt_balance_factor: i32,
    pub rebuild: i32,
    pub thread_num: i32,
    pub tpt_parallel_build: bool,
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            graph_type: GraphType::RNG,
            tpt_number: 32,
            tpt_leaf_size: 2000,
            samples: 1000,
            num_top_dimension_tpt_split: 5,
            neighborhood_scale: 2.0,
            cef_scale: 2.0,
            rng_factor: 1.0,
            refine_iter: 2,
            cef: 1000,
            add_cef: 500,
            max_check_for_refine_graph: 8192,
            gpu_graph_type: 2,
            gpu_refine_steps: 0,
            gpu_refine_depth: 30,
            gpu_leaf_size: 500,
            head_num_gpus: 1,
            tpt_balance_factor: 2,
            rebuild: 0,
            thread_num: 1,
            tpt_parallel_build: true,
        }
    }
}

/// Exact counterpart to `SPTAG::Edge` from `SearchResult.h` (used by `ApproximateRNG`).
#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub node: SizeType,
    pub distance: f32,
    pub tonode: SizeType,
}

impl Default for Edge {
    fn default() -> Self {
        Self {
            node: MAX_SIZE,
            distance: MAX_DIST,
            tonode: MAX_SIZE,
        }
    }
}

pub fn sort_selections(selections: &mut [Edge]) {
    use rayon::prelude::*;
    selections.par_sort_unstable_by(|a, b| {
        a.node
            .cmp(&b.node)
            .then_with(|| a.distance.total_cmp(&b.distance))
            .then_with(|| a.tonode.cmp(&b.tonode))
    });
}

/// Context trait implemented by `BktIndex<T>` and `KdtIndex<T>` for zero-overhead graph construction & refinement.
pub trait GraphIndexContext<T: VectorElement>: Sync {
    fn samples(&self) -> &Dataset<T>;
    fn data_block_size(&self) -> SizeType;
    fn data_capacity(&self) -> SizeType;
    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>>;
    fn needs_raw_query_target(&self) -> bool {
        true
    }
    fn dist_between_stored(&self, x: &[T], y: &[T]) -> f32;
    fn dist_from_prepared_query(&self, prepared_x: &[u8], stored_y: &[T]) -> f32 {
        self.dist_between_stored(bytemuck::cast_slice(prepared_x), stored_y)
    }
    fn refine_search(&self, query: &mut QueryResult, search_deleted: bool);
}

#[inline]
pub fn add_neighbor(
    idx: SizeType,
    dist: f32,
    neighbors: &mut [SizeType],
    dists: &mut [f32],
    size: usize,
) {
    if size == 0 {
        return;
    }
    let last = size - 1;
    if dist < dists[last] || (dist == dists[last] && idx < neighbors[last]) {
        let mut nb = 0usize;
        while nb <= last && neighbors[nb] != idx {
            nb += 1;
        }
        if nb > last {
            nb = last;
            while nb > 0
                && (dist < dists[nb - 1] || (dist == dists[nb - 1] && idx < neighbors[nb - 1]))
            {
                dists[nb] = dists[nb - 1];
                neighbors[nb] = neighbors[nb - 1];
                nb -= 1;
            }
            dists[nb] = dist;
            neighbors[nb] = idx;
        }
    }
}

/// Neighborhood graph (`RNG` / `NNG`) matching `SPTAG::COMMON::NeighborhoodGraph`,
/// `RelativeNeighborhoodGraph`, and `KNearestNeighborhoodGraph`.
pub struct NeighborhoodGraph {
    graph_data: Dataset<SizeType>,
    data_update_lock: FineGrainedLock,
    neighborhood_size: AtomicI32,
    pub config: ReadMostly<GraphConfig>,
}

impl Default for NeighborhoodGraph {
    fn default() -> Self {
        Self::new(GraphType::RNG)
    }
}

impl NeighborhoodGraph {
    pub fn new(graph_type: GraphType) -> Self {
        let ds = Dataset::new();
        ds.set_name(match graph_type {
            GraphType::RNG => "RNG",
            GraphType::NNG => "NNG",
        });
        let mut cfg = GraphConfig::default();
        cfg.graph_type = graph_type;
        Self {
            graph_data: ds,
            data_update_lock: FineGrainedLock::new(),
            neighborhood_size: AtomicI32::new(32),
            config: ReadMostly::new(cfg),
        }
    }

    pub fn create_instance(kind: &str) -> Option<Self> {
        match kind.trim().to_ascii_uppercase().as_str() {
            "RNG" => Some(Self::new(GraphType::RNG)),
            "NNG" => Some(Self::new(GraphType::NNG)),
            _ => None,
        }
    }

    pub fn clone_params(&self) -> Self {
        let cfg = self.config.read().clone();
        let ng = Self::new(cfg.graph_type);
        ng.set_neighborhood_size(self.neighborhood_size());
        ng.config.store(cfg);
        ng
    }

    pub fn clone_for_numa_node(&self, node_id: usize) -> Self {
        let cfg = self.config.read().clone();
        Self {
            graph_data: self.graph_data.clone_for_numa_node(node_id),
            data_update_lock: FineGrainedLock::new(),
            neighborhood_size: AtomicI32::new(self.neighborhood_size()),
            config: ReadMostly::new(cfg),
        }
    }

    #[inline]
    pub fn neighborhood_size(&self) -> DimensionType {
        self.neighborhood_size.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_neighborhood_size(&self, sz: DimensionType) {
        self.neighborhood_size.store(sz.max(1), Ordering::Release);
    }

    #[inline]
    pub fn rows(&self) -> SizeType {
        self.graph_data.rows()
    }

    #[inline]
    pub fn dataset(&self) -> &Dataset<SizeType> {
        &self.graph_data
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        let r = self.graph_data.rows().max(0) as u64;
        let c = self.neighborhood_size().max(0) as u64;
        (std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>()) as u64
            + r * c * (std::mem::size_of::<SizeType>() as u64)
    }

    #[inline]
    pub fn read_neighbors(&self, node: SizeType, dst: &mut [SizeType]) -> bool {
        self.graph_data.read_row_into(node, dst)
    }

    /// Prefetches the neighbor list cache lines for `node` into L1 (`_MM_HINT_T0`).
    #[inline]
    pub fn prefetch_node(&self, node: SizeType) {
        self.graph_data.prefetch_row(node);
    }

    pub fn update(&self, row: SizeType, col: DimensionType, val: SizeType) {
        let _guard = self.data_update_lock.get(row).lock();
        self.graph_data.with_row_mut(row, |r| {
            let c = col as usize;
            if c < r.len() {
                r[c] = val;
            }
        });
    }

    pub fn add_batch(&self, num: SizeType) -> SptagResult<()> {
        self.graph_data.add_batch(num, None)?;
        Ok(())
    }

    pub fn save_graph_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let r = self.graph_data.rows();
        let c = self.neighborhood_size();
        writer.write_all(&r.to_le_bytes())?;
        writer.write_i32::<LittleEndian>(c)?;

        let c_usize = c.max(0) as usize;
        let mut row_buf = vec![-1 as SizeType; c_usize];
        for i in 0..r {
            row_buf.fill(-1);
            let _ = self.graph_data.read_row_into(i, &mut row_buf);
            writer.write_all(bytemuck::cast_slice(&row_buf))?;
        }
        Ok(())
    }

    pub fn save_graph_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_graph_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_graph_from_reader(
        &self,
        reader: &mut dyn Read,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        self.graph_data
            .load_from_reader(reader, block_size, capacity)?;
        self.set_neighborhood_size(self.graph_data.cols());
        Ok(())
    }

    pub fn load_graph_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_graph_from_reader(&mut reader, block_size, capacity)
    }

    pub fn load_graph_from_bytes(
        &self,
        bytes: &[u8],
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        let mut cursor = Cursor::new(bytes);
        self.load_graph_from_reader(&mut cursor, block_size, capacity)
    }

    /// Exact RNG / NNG neighbor pruning using `dist_between_stored` (SDC when quantized, NEVER ADC).
    pub fn rebuild_neighbors<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        node: SizeType,
        nodes_out: &mut [SizeType],
        query_results: &[BasicResult],
        num_results: usize,
    ) {
        let nb_size = self.neighborhood_size().max(1) as usize;
        let out_cap = nb_size.min(nodes_out.len());
        let (graph_type, rng_factor) = {
            let g = self.config.read();
            (g.graph_type, g.rng_factor)
        };

        let mut count = 0usize;
        let samples = ctx.samples();
        let dim = samples.cols().max(0) as usize;
        let quantizer = ctx.quantizer();
        let mut cand_buf = vec![T::zeroed(); dim];
        let mut existing_prepared: Vec<Option<Vec<u8>>> = if quantizer.is_some() {
            Vec::with_capacity(out_cap)
        } else {
            Vec::new()
        };

        for item in query_results.iter().take(num_results) {
            if count >= out_cap {
                break;
            }
            if item.vid < 0 {
                break;
            }
            if item.vid == node {
                continue;
            }

            if graph_type == GraphType::RNG {
                let Some(()) = samples.with_row(item.vid, |r| cand_buf.copy_from_slice(&r[..dim]))
                else {
                    continue;
                };
                let mut good = true;
                for (slot_idx, &existing_vid) in nodes_out[..count].iter().enumerate() {
                    let dominated = if let Some(Some(ref prep)) = existing_prepared.get(slot_idx) {
                        rng_factor * ctx.dist_from_prepared_query(prep, &cand_buf) < item.dist
                    } else {
                        samples
                            .with_row(existing_vid, |existing_vec| {
                                rng_factor * ctx.dist_between_stored(existing_vec, &cand_buf)
                                    < item.dist
                            })
                            .unwrap_or(false)
                    };
                    if dominated {
                        good = false;
                        break;
                    }
                }
                if good {
                    if let Some(ref q) = quantizer {
                        existing_prepared
                            .push(q.prepare_stored_code_query(bytemuck::cast_slice(&cand_buf)));
                    }
                    nodes_out[count] = item.vid;
                    count += 1;
                }
            } else {
                nodes_out[count] = item.vid;
                count += 1;
            }
        }

        for slot in &mut nodes_out[count..out_cap] {
            *slot = -1;
        }
    }

    /// Per-node `FineGrainedLock`-protected neighbor insertion using `dist_between_stored` (SDC when quantized).
    pub fn insert_neighbors<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        node: SizeType,
        insert_node: SizeType,
        insert_dist: f32,
    ) {
        let samples = ctx.samples();
        let dim = samples.cols().max(0) as usize;
        let Some(node_vec) = samples.get_row(node) else {
            return;
        };
        let Some(insert_vec) = samples.get_row(insert_node) else {
            return;
        };
        if node_vec.len() < dim || insert_vec.len() < dim {
            return;
        }

        let nb_size = self.neighborhood_size().max(1) as usize;
        let graph_type = self.config.read().graph_type;

        let _node_guard = self.data_update_lock.get(node).lock();
        let Some(mut nodes) = self.graph_data.get_row(node) else {
            return;
        };
        if nodes.is_empty() {
            return;
        }
        let eff_nb_size = nb_size.min(nodes.len());

        if graph_type == GraphType::RNG {
            let check_nb_size = if nodes[eff_nb_size - 1] < -1 {
                eff_nb_size - 1
            } else {
                eff_nb_size
            };
            let mut tmp_vec = vec![T::zeroed(); dim];

            for k in 0..check_nb_size {
                let mut tmp_node = nodes[k];
                if tmp_node < 0 {
                    nodes[k] = insert_node;
                    break;
                }
                if tmp_node == insert_node {
                    break;
                }
                let loaded = samples
                    .with_row(tmp_node, |r| tmp_vec.copy_from_slice(&r[..dim]))
                    .is_some();
                if !loaded {
                    nodes[k] = insert_node;
                    break;
                }
                let tmp_dist = ctx.dist_between_stored(&tmp_vec, &node_vec);
                if tmp_dist > insert_dist || (insert_dist == tmp_dist && insert_node < tmp_node) {
                    nodes[k] = insert_node;
                    let mut kk = k + 1;
                    while kk < check_nb_size
                        && ctx.dist_between_stored(&tmp_vec, &node_vec)
                            <= ctx.dist_between_stored(&tmp_vec, &insert_vec)
                    {
                        std::mem::swap(&mut tmp_node, &mut nodes[kk]);
                        if tmp_node < 0 {
                            let _ = self.graph_data.set_row(node, &nodes);
                            return;
                        }
                        if samples
                            .with_row(tmp_node, |r| tmp_vec.copy_from_slice(&r[..dim]))
                            .is_none()
                        {
                            break;
                        }
                        kk += 1;
                    }
                    break;
                } else if ctx.dist_between_stored(&tmp_vec, &insert_vec) < insert_dist {
                    break;
                }
            }
        } else {
            for k in 0..eff_nb_size {
                let mut tmp_node = nodes[k];
                if tmp_node < -1 || tmp_node == insert_node {
                    break;
                }
                let should_insert = if tmp_node < 0 {
                    true
                } else {
                    let tmp_dist = samples
                        .with_row(tmp_node, |r| ctx.dist_between_stored(&node_vec, r))
                        .unwrap_or(MAX_DIST);
                    tmp_dist > insert_dist || (insert_dist == tmp_dist && insert_node < tmp_node)
                };
                if should_insert {
                    nodes[k] = insert_node;
                    let mut kk = k + 1;
                    while tmp_node >= 0 && kk < eff_nb_size && nodes[kk] >= -1 {
                        std::mem::swap(&mut tmp_node, &mut nodes[kk]);
                        kk += 1;
                    }
                    break;
                }
            }
        }

        let _ = self.graph_data.set_row(node, &nodes);
    }

    pub fn refine_node<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        node: SizeType,
        update_neighbors: bool,
        search_deleted: bool,
        cef: usize,
    ) {
        let Some(sample_row) = ctx.samples().get_row(node) else {
            return;
        };
        let mut query = if let Some(q) = ctx.quantizer() {
            make_query_from_stored_code(
                bytemuck::cast_slice(&sample_row),
                cef + 1,
                false,
                &q,
                ctx.needs_raw_query_target(),
            )
        } else {
            QueryResult::new(bytemuck::cast_slice(&sample_row), cef + 1, false)
        };

        ctx.refine_search(&mut query, search_deleted);

        {
            let _node_guard = self.data_update_lock.get(node).lock();
            if let Some(mut cur_row) = self.graph_data.get_row(node) {
                self.rebuild_neighbors(ctx, node, &mut cur_row, &query.results, cef + 1);
                let _ = self.graph_data.set_row(node, &cur_row);
            }
        }

        if update_neighbors {
            for item in query.results.iter().take(cef + 1) {
                if item.vid < 0 {
                    break;
                }
                if item.vid == node {
                    continue;
                }
                self.insert_neighbors(ctx, item.vid, node, item.dist);
            }
        }
    }

    fn partition_by_tptree<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        indices: &mut [SizeType],
        first: SizeType,
        last: SizeType,
        leaves: &mut Vec<(SizeType, SizeType)>,
        rng: &mut ChaCha8Rng,
    ) {
        if let Some(q) = ctx.quantizer() {
            match q.reconstruct_type() {
                VectorValueType::Int8 => {
                    self.partition_by_tptree_core::<T, i8>(ctx, Some(&q), indices, first, last, leaves, rng)
                }
                VectorValueType::UInt8 => {
                    self.partition_by_tptree_core::<T, u8>(ctx, Some(&q), indices, first, last, leaves, rng)
                }
                VectorValueType::Int16 => {
                    self.partition_by_tptree_core::<T, i16>(ctx, Some(&q), indices, first, last, leaves, rng)
                }
                VectorValueType::Float => {
                    self.partition_by_tptree_core::<T, f32>(ctx, Some(&q), indices, first, last, leaves, rng)
                }
                VectorValueType::Undefined => {}
            }
        } else {
            self.partition_by_tptree_core::<T, T>(ctx, None, indices, first, last, leaves, rng);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn partition_by_tptree_core<T: VectorElement, R: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        quantizer: Option<&Arc<dyn IQuantizer>>,
        indices: &mut [SizeType],
        first: SizeType,
        last: SizeType,
        leaves: &mut Vec<(SizeType, SizeType)>,
        rng: &mut ChaCha8Rng,
    ) {
        let (leaf_size, sample_limit, top_split) = {
            let g = self.config.read();
            (
                g.tpt_leaf_size.max(1) as SizeType,
                g.samples.max(1) as SizeType,
                g.num_top_dimension_tpt_split.max(1) as usize,
            )
        };

        if last - first <= leaf_size {
            leaves.push((first, last));
            return;
        }

        let samples = ctx.samples();
        let cols = quantizer
            .map(|q| q.reconstruct_dim())
            .unwrap_or_else(|| samples.cols())
            .max(1) as usize;
        let top_dims = top_split.min(cols);
        let end = (first + sample_limit).min(last);
        let count = (end - first + 1).max(1) as usize;

        let mut sampled_vecs: Vec<R> = if let Some(q) = quantizer {
            let elem_sz = std::mem::size_of::<R>().max(1);
            let per_vec = ((q.reconstruct_size() + elem_sz - 1) / elem_sz).max(cols);
            let mut buf = vec![R::zeroed(); count * per_vec];
            for idx_off in 0..count {
                let vid = indices[(first as usize) + idx_off];
                let dst = &mut buf[idx_off * per_vec..(idx_off + 1) * per_vec];
                samples.with_row(vid, |row| {
                    q.reconstruct_vector(bytemuck::cast_slice(row), bytemuck::cast_slice_mut(dst));
                });
            }
            if per_vec != cols {
                let mut compact = vec![R::zeroed(); count * cols];
                for idx_off in 0..count {
                    compact[idx_off * cols..(idx_off + 1) * cols]
                        .copy_from_slice(&buf[idx_off * per_vec..idx_off * per_vec + cols]);
                }
                compact
            } else {
                buf
            }
        } else {
            Vec::new()
        };

        let mut mean = vec![0.0_f32; cols];
        for idx_off in 0..count {
            if quantizer.is_some() {
                let v = &sampled_vecs[idx_off * cols..(idx_off + 1) * cols];
                for k in 0..cols {
                    mean[k] += v[k].to_f32();
                }
            } else {
                let vid = indices[(first as usize) + idx_off];
                samples.with_row(vid, |row| {
                    for k in 0..cols {
                        mean[k] += row[k].to_f32();
                    }
                });
            }
        }
        let mut variance: Vec<BasicResult> = (0..cols)
            .map(|j| {
                mean[j] /= count as f32;
                BasicResult::new(j as SizeType, 0.0)
            })
            .collect();

        for idx_off in 0..count {
            if quantizer.is_some() {
                let v = &sampled_vecs[idx_off * cols..(idx_off + 1) * cols];
                for k in 0..cols {
                    let d = v[k].to_f32() - mean[k];
                    variance[k].dist += d * d;
                }
            } else {
                let vid = indices[(first as usize) + idx_off];
                samples.with_row(vid, |row| {
                    for k in 0..cols {
                        let d = row[k].to_f32() - mean[k];
                        variance[k].dist += d * d;
                    }
                });
            }
        }

        variance.sort_by(|a, b| {
            if basic_result_less(a, b) {
                std::cmp::Ordering::Less
            } else if basic_result_less(b, a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });

        let mut dim_indices = vec![0usize; top_dims];
        let mut weight = vec![0.0_f32; top_dims];
        let mut best_weight = vec![0.0_f32; top_dims];
        let mut best_variance = variance[cols - 1].dist;
        for i in 0..top_dims {
            dim_indices[i] = variance[cols - 1 - i].vid as usize;
        }
        best_weight[0] = 1.0;
        let mut best_mean = mean[dim_indices[0]];

        let mut val_buf = vec![0.0_f32; count];
        for _ in 0..100 {
            let mut sum_weight = 0.0_f32;
            for w in &mut weight {
                *w = (rng.gen_range(0..10000) as f32) / 5000.0 - 1.0;
                sum_weight += *w * *w;
            }
            sum_weight = sum_weight.sqrt().max(1e-12);
            for w in &mut weight {
                *w /= sum_weight;
            }

            let mut proj_mean = 0.0_f32;
            for j in 0..count {
                let mut acc = 0.0_f32;
                if quantizer.is_some() {
                    let v = &sampled_vecs[j * cols..(j + 1) * cols];
                    for k in 0..top_dims {
                        acc += weight[k] * v[dim_indices[k]].to_f32();
                    }
                } else {
                    let vid = indices[(first as usize) + j];
                    samples.with_row(vid, |row| {
                        for k in 0..top_dims {
                            acc += weight[k] * row[dim_indices[k]].to_f32();
                        }
                    });
                }
                val_buf[j] = acc;
                proj_mean += acc;
            }
            proj_mean /= count as f32;
            let mut proj_var = 0.0_f32;
            for &v in &val_buf {
                let d = v - proj_mean;
                proj_var += d * d;
            }
            if proj_var > best_variance {
                best_variance = proj_var;
                best_mean = proj_mean;
                best_weight.copy_from_slice(&weight);
            }
        }
        sampled_vecs.clear();

        let mut rec_single: Vec<R> = if let Some(q) = quantizer {
            let elem_sz = std::mem::size_of::<R>().max(1);
            let n_elems = ((q.reconstruct_size() + elem_sz - 1) / elem_sz).max(cols);
            vec![R::zeroed(); n_elems]
        } else {
            Vec::new()
        };

        let mut i = first;
        let mut j = last;
        while i <= j {
            let vid = indices[i as usize];
            let mut val = 0.0_f32;
            samples.with_row(vid, |row| {
                if let Some(q) = quantizer {
                    q.reconstruct_vector(
                        bytemuck::cast_slice(row),
                        bytemuck::cast_slice_mut(&mut rec_single),
                    );
                    for k in 0..top_dims {
                        val += best_weight[k] * rec_single[dim_indices[k]].to_f32();
                    }
                } else {
                    for k in 0..top_dims {
                        val += best_weight[k] * row[dim_indices[k]].to_f32();
                    }
                }
            });
            if val < best_mean {
                i += 1;
            } else {
                indices.swap(i as usize, j as usize);
                j -= 1;
            }
        }
        if i == first || i == last + 1 {
            i = (first + last + 1) / 2;
        }
        let split_idx = i;

        self.partition_by_tptree_core::<T, R>(
            ctx,
            quantizer,
            indices,
            first,
            split_idx - 1,
            leaves,
            rng,
        );
        self.partition_by_tptree_core::<T, R>(
            ctx,
            quantizer,
            indices,
            split_idx,
            last,
            leaves,
            rng,
        );
    }

    fn build_init_knn_graph<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        idmap: Option<&HashMap<SizeType, SizeType>>,
        parallel_tpt: bool,
    ) {
        let graph_size = self.graph_data.rows();
        if graph_size <= 0 {
            return;
        }
        let nb_size = self.neighborhood_size().max(1) as usize;
        let (tpt_num, thread_num) = {
            let g = self.config.read();
            (g.tpt_number.max(1) as usize, g.thread_num.max(1) as usize)
        };

        let node_knn: Vec<Mutex<(Vec<SizeType>, Vec<f32>)>> = (0..graph_size as usize)
            .map(|_| Mutex::new((vec![-1; nb_size], vec![MAX_DIST; nb_size])))
            .collect();

        let samples = ctx.samples();
        let dim = samples.cols().max(0) as usize;

        if parallel_tpt {
            let tree_slots: Vec<Mutex<(Vec<SizeType>, Vec<(SizeType, SizeType)>)>> = (0..tpt_num)
                .map(|_| Mutex::new((Vec::new(), Vec::new())))
                .collect();
            let sent = AtomicUsize::new(0);
            let workers = thread_num.min(tpt_num).max(1);

            std::thread::scope(|s| {
                for _ in 0..workers {
                    let sent_ref = &sent;
                    let slots_ref = &tree_slots;
                    s.spawn(move || loop {
                        let t_idx = sent_ref.fetch_add(1, Ordering::Relaxed);
                        if t_idx >= tpt_num {
                            break;
                        }
                        let mut rng = ChaCha8Rng::seed_from_u64(
                            0xD1B5_4A32_D192_ED03u64
                                .wrapping_mul((t_idx as u64) + 1)
                                .wrapping_add(1337),
                        );
                        let mut t_indices: Vec<SizeType> = (0..graph_size).collect();
                        t_indices.shuffle(&mut rng);
                        let mut t_leaves = Vec::new();
                        self.partition_by_tptree(
                            ctx,
                            &mut t_indices,
                            0,
                            graph_size - 1,
                            &mut t_leaves,
                            &mut rng,
                        );
                        *slots_ref[t_idx].lock() = (t_indices, t_leaves);
                    });
                }
            });

            let mut all_indices = Vec::with_capacity(tpt_num);
            let mut all_tasks: Vec<(usize, SizeType, SizeType)> = Vec::new();
            for (t_idx, slot) in tree_slots.into_iter().enumerate() {
                let (t_indices, t_leaves) = slot.into_inner();
                for (start_idx, end_idx) in t_leaves {
                    all_tasks.push((t_idx, start_idx, end_idx));
                }
                all_indices.push(t_indices);
            }

            let total_tasks = all_tasks.len();
            let task_cursor = AtomicUsize::new(0);
            let leaf_workers = thread_num.min(total_tasks.max(1));

            std::thread::scope(|s| {
                for _ in 0..leaf_workers {
                    let cursor_ref = &task_cursor;
                    let tasks_ref = &all_tasks;
                    let indices_ref = &all_indices;
                    let knn_ref = &node_knn;
                    let q_opt = ctx.quantizer();
                    s.spawn(move || {
                        let mut buf_p1 = vec![T::zeroed(); dim];
                        loop {
                            let j = cursor_ref.fetch_add(1, Ordering::Relaxed);
                            if j >= total_tasks {
                                break;
                            }
                            let (tree_idx, start_index, end_index) = tasks_ref[j];
                            let tree_indices = &indices_ref[tree_idx];
                            for x in start_index..end_index {
                                let raw_p1 = tree_indices[x as usize];
                                if samples
                                    .with_row(raw_p1, |r| buf_p1.copy_from_slice(&r[..dim]))
                                    .is_none()
                                {
                                    continue;
                                }
                                let p1 = idmap
                                    .and_then(|m| m.get(&raw_p1).copied())
                                    .unwrap_or(raw_p1);
                                let prep_p1 = q_opt.as_ref().and_then(|q| {
                                    q.prepare_stored_code_query(bytemuck::cast_slice(&buf_p1))
                                });
                                for y in (x + 1)..=end_index {
                                    let raw_p2 = tree_indices[y as usize];
                                    let Some(dist) = samples.with_row(raw_p2, |r2| {
                                        if let Some(ref prep) = prep_p1 {
                                            ctx.dist_from_prepared_query(prep, r2)
                                        } else {
                                            ctx.dist_between_stored(&buf_p1, r2)
                                        }
                                    }) else {
                                        continue;
                                    };
                                    let p2 = idmap
                                        .and_then(|m| m.get(&raw_p2).copied())
                                        .unwrap_or(raw_p2);
                                    if p1 == p2 {
                                        continue;
                                    }
                                    {
                                        let mut g1 = knn_ref[p1 as usize].lock();
                                        let (n1, d1) = &mut *g1;
                                        add_neighbor(p2, dist, n1, d1, nb_size);
                                    }
                                    {
                                        let mut g2 = knn_ref[p2 as usize].lock();
                                        let (n2, d2) = &mut *g2;
                                        add_neighbor(p1, dist, n2, d2, nb_size);
                                    }
                                }
                            }
                        }
                    });
                }
            });
        } else {
            let mut rng = ChaCha8Rng::seed_from_u64(5489);
            let mut tpt_indices: Vec<SizeType> = vec![0; graph_size as usize];
            let mut tpt_leaves: Vec<(SizeType, SizeType)> = Vec::new();

            for _ in 0..tpt_num {
                for j in 0..graph_size {
                    tpt_indices[j as usize] = j;
                }
                tpt_indices.shuffle(&mut rng);
                tpt_leaves.clear();
                self.partition_by_tptree(
                    ctx,
                    &mut tpt_indices,
                    0,
                    graph_size - 1,
                    &mut tpt_leaves,
                    &mut rng,
                );

                let total_tasks = tpt_leaves.len();
                let task_cursor = AtomicUsize::new(0);
                let leaf_workers = thread_num.min(total_tasks.max(1));

                std::thread::scope(|s| {
                    for _ in 0..leaf_workers {
                        let cursor_ref = &task_cursor;
                        let leaves_ref = &tpt_leaves;
                        let indices_ref = &tpt_indices;
                        let knn_ref = &node_knn;
                        let q_opt = ctx.quantizer();
                        s.spawn(move || {
                            let mut buf_p1 = vec![T::zeroed(); dim];
                            loop {
                                let j = cursor_ref.fetch_add(1, Ordering::Relaxed);
                                if j >= total_tasks {
                                    break;
                                }
                                let (start_index, end_index) = leaves_ref[j];
                                for x in start_index..end_index {
                                    let raw_p1 = indices_ref[x as usize];
                                    if samples
                                        .with_row(raw_p1, |r| buf_p1.copy_from_slice(&r[..dim]))
                                        .is_none()
                                    {
                                        continue;
                                    }
                                    let p1 = idmap
                                        .and_then(|m| m.get(&raw_p1).copied())
                                        .unwrap_or(raw_p1);
                                    let prep_p1 = q_opt.as_ref().and_then(|q| {
                                        q.prepare_stored_code_query(bytemuck::cast_slice(&buf_p1))
                                    });
                                    for y in (x + 1)..=end_index {
                                        let raw_p2 = indices_ref[y as usize];
                                        let Some(dist) = samples.with_row(raw_p2, |r2| {
                                            if let Some(ref prep) = prep_p1 {
                                                ctx.dist_from_prepared_query(prep, r2)
                                            } else {
                                                ctx.dist_between_stored(&buf_p1, r2)
                                            }
                                        }) else {
                                            continue;
                                        };
                                        let p2 = idmap
                                            .and_then(|m| m.get(&raw_p2).copied())
                                            .unwrap_or(raw_p2);
                                        if p1 == p2 {
                                            continue;
                                        }
                                        {
                                            let mut g1 = knn_ref[p1 as usize].lock();
                                            let (n1, d1) = &mut *g1;
                                            add_neighbor(p2, dist, n1, d1, nb_size);
                                        }
                                        {
                                            let mut g2 = knn_ref[p2 as usize].lock();
                                            let (n2, d2) = &mut *g2;
                                            add_neighbor(p1, dist, n2, d2, nb_size);
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            }
        }

        for (node_idx, slot) in node_knn.into_iter().enumerate() {
            let (neighbors, _) = slot.into_inner();
            let _ = self.graph_data.set_row(node_idx as SizeType, &neighbors);
        }
    }

    pub fn build_graph<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        idmap: Option<&HashMap<SizeType, SizeType>>,
    ) {
        let graph_size = ctx.samples().rows();
        if graph_size <= 0 {
            return;
        }
        let (scale, rebuild, parallel_tpt) = {
            let g = self.config.read();
            (g.neighborhood_scale, g.rebuild, g.tpt_parallel_build)
        };
        let base_nb = self.neighborhood_size();
        let scaled_nb =
            (((base_nb as f32) * scale).ceil() as DimensionType) * (rebuild + 1).max(1);
        self.set_neighborhood_size(scaled_nb);
        self.graph_data.initialize(
            graph_size,
            scaled_nb,
            ctx.data_block_size(),
            ctx.data_capacity(),
            None,
        );

        if graph_size >= 1000 {
            self.build_init_knn_graph(ctx, idmap, parallel_tpt);
        }

        self.refine_graph_in_place(ctx);

        if rebuild != 0 {
            let half = (self.neighborhood_size() / 2).max(1);
            self.set_neighborhood_size(half);
            self.rebuild_graph_in_place();
        }

        // Compact underlying Dataset<SizeType> columns to the final m_iNeighborhoodSize
        let final_nb = self.neighborhood_size();
        if self.graph_data.cols() != final_nb {
            let fn_usize = final_nb as usize;
            let mut flat = vec![-1 as SizeType; (graph_size as usize) * fn_usize];
            for i in 0..graph_size {
                let start = (i as usize) * fn_usize;
                let _ = self
                    .graph_data
                    .read_row_into(i, &mut flat[start..start + fn_usize]);
            }
            self.graph_data.initialize(
                graph_size,
                final_nb,
                ctx.data_block_size(),
                ctx.data_capacity(),
                Some(&flat),
            );
        }

        if let Some(map) = idmap {
            for (&k, &v) in map {
                if k < 0 {
                    let rep_id = -1 - k;
                    if rep_id >= 0 && rep_id < graph_size {
                        self.update(rep_id, final_nb - 1, -2 - v);
                    }
                }
            }
        }
    }

    fn refine_graph_in_place<T: VectorElement>(&self, ctx: &dyn GraphIndexContext<T>) {
        let graph_size = self.graph_data.rows();
        let (refine_iter, cef, cef_scale, nb_scale, thread_num) = {
            let g = self.config.read();
            (
                g.refine_iter,
                g.cef.max(1) as usize,
                g.cef_scale,
                g.neighborhood_scale,
                g.thread_num.max(1) as usize,
            )
        };

        if refine_iter > 1 {
            let scaled_cef = (((cef as f32) * cef_scale) as usize).max(1);
            for _ in 0..(refine_iter - 1) {
                self.parallel_refine_pass(ctx, graph_size, scaled_cef, thread_num);
            }
        }

        let shrunk_nb = (((self.neighborhood_size() as f32) / nb_scale) as DimensionType).max(1);
        self.set_neighborhood_size(shrunk_nb);

        if refine_iter > 0 {
            self.parallel_refine_pass(ctx, graph_size, cef, thread_num);
        }
    }

    fn parallel_refine_pass<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        graph_size: SizeType,
        cef: usize,
        thread_num: usize,
    ) {
        let total = graph_size.max(0) as usize;
        if total == 0 {
            return;
        }
        let workers = thread_num.min(total).max(1);
        let sent = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..workers {
                let sent_ref = &sent;
                s.spawn(move || loop {
                    let i = sent_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    self.refine_node(ctx, i as SizeType, false, false, cef);
                });
            }
        });
    }

    fn rebuild_graph_in_place(&self) {
        let graph_size = self.graph_data.rows();
        if graph_size <= 0 {
            return;
        }
        let nb_size = self.neighborhood_size().max(1) as usize;
        let mut indegree = vec![0i32; graph_size as usize];

        let mut row_buf = vec![-1 as SizeType; nb_size];
        for i in 0..graph_size {
            if self.graph_data.read_row_into(i, &mut row_buf) {
                for &node in &row_buf {
                    if node >= 0 && (node as usize) < indegree.len() {
                        indegree[node as usize] += 1;
                    }
                }
            }
        }

        let rebuild_threshold = (nb_size / 2) as i32;
        let rebuild_start = nb_size / 2;

        for i in 0..graph_size {
            let Some(mut outnodes) = self.graph_data.get_row(i) else {
                continue;
            };
            let max_scan = (nb_size * 2).min(outnodes.len());
            let mut reserve = vec![false; max_scan];
            let mut total = 0usize;
            for j in rebuild_start..max_scan {
                let target = outnodes[j];
                if target >= 0
                    && (target as usize) < indegree.len()
                    && indegree[target as usize] < rebuild_threshold
                {
                    reserve[j] = true;
                    total += 1;
                }
            }
            for j in rebuild_start..max_scan {
                if total >= nb_size - rebuild_start {
                    break;
                }
                if !reserve[j] {
                    reserve[j] = true;
                    total += 1;
                }
            }
            let mut z = rebuild_start;
            for j in rebuild_start..nb_size.min(outnodes.len()) {
                while z < max_scan && !reserve[z] {
                    z += 1;
                }
                if z >= max_scan {
                    break;
                }
                let old_n = outnodes[j];
                if old_n >= 0 && (old_n as usize) < indegree.len() {
                    indegree[old_n as usize] -= 1;
                }
                let new_n = outnodes[z];
                if new_n >= 0 && (new_n as usize) < indegree.len() {
                    indegree[new_n as usize] += 1;
                }
                outnodes[j] = new_n;
                z += 1;
            }
            let _ = self.graph_data.set_row(i, &outnodes);
        }
    }

    pub fn refine_graph_subset<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        indices: &[SizeType],
        reverse_indices: &[SizeType],
        new_graph: &NeighborhoodGraph,
        idmap: Option<&HashMap<SizeType, SizeType>>,
    ) -> SptagResult<()> {
        let r = indices.len() as SizeType;
        let nb_size = self.neighborhood_size();
        new_graph.set_neighborhood_size(nb_size);
        new_graph.graph_data.initialize(
            r,
            nb_size,
            ctx.data_block_size(),
            ctx.data_capacity(),
            None,
        );

        let (cef, thread_num) = {
            let g = self.config.read();
            (g.cef.max(1) as usize, g.thread_num.max(1) as usize)
        };
        let total = indices.len();
        if total == 0 {
            return Ok(());
        }
        let workers = thread_num.min(total).max(1);
        let sent = AtomicUsize::new(0);
        let nb_usize = nb_size as usize;

        std::thread::scope(|s| {
            for _ in 0..workers {
                let sent_ref = &sent;
                s.spawn(move || loop {
                    let i = sent_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    let old_vid = indices[i];
                    let Some(sample_row) = ctx.samples().get_row(old_vid) else {
                        continue;
                    };
                    let mut query = if let Some(q) = ctx.quantizer() {
                        make_query_from_stored_code(
                            bytemuck::cast_slice(&sample_row),
                            cef + 1,
                            false,
                            &q,
                            ctx.needs_raw_query_target(),
                        )
                    } else {
                        QueryResult::new(bytemuck::cast_slice(&sample_row), cef + 1, false)
                    };

                    ctx.refine_search(&mut query, false);

                    let mut outnodes = vec![-1 as SizeType; nb_usize];
                    self.rebuild_neighbors(ctx, old_vid, &mut outnodes, &query.results, cef + 1);

                    for slot in &mut outnodes {
                        if *slot >= 0 && (*slot as usize) < reverse_indices.len() {
                            *slot = reverse_indices[*slot as usize];
                        }
                        if let Some(map) = idmap {
                            if let Some(&mapped) = map.get(slot) {
                                *slot = mapped;
                            }
                        }
                    }
                    if let Some(map) = idmap {
                        if let Some(&tree_node) = map.get(&(-1 - (i as SizeType))) {
                            outnodes[nb_usize - 1] = -2 - tree_node;
                        }
                    }
                    let _ = new_graph.graph_data.set_row(i as SizeType, &outnodes);
                });
            }
        });

        Ok(())
    }

    pub fn graph_accuracy_estimation<T: VectorElement>(
        &self,
        ctx: &dyn GraphIndexContext<T>,
        samples_count: SizeType,
        idmap: Option<&HashMap<SizeType, SizeType>>,
    ) -> f32 {
        let graph_size = self.graph_data.rows();
        if graph_size <= 0 || samples_count <= 0 {
            return 0.0;
        }
        let nb_size = self.neighborhood_size().max(1) as usize;
        let cef = self.config.read().cef.max(1) as usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let samples_ds = ctx.samples();
        let mut total_correct = 0usize;

        for _ in 0..samples_count {
            let x = rng.gen_range(0..graph_size);
            let Some(vx) = samples_ds.get_row(x) else {
                continue;
            };
            let mut query = QueryResult::new(&[], cef, false);
            for y in 0..graph_size {
                if idmap.is_some_and(|m| m.contains_key(&y)) {
                    continue;
                }
                if let Some(dist) = samples_ds.with_row(y, |vy| ctx.dist_between_stored(&vx, vy)) {
                    query_add_point(&mut query, y, dist);
                }
            }
            query_sort_result(&mut query);
            let mut exact_rng = vec![-1 as SizeType; nb_size];
            self.rebuild_neighbors(ctx, x, &mut exact_rng, &query.results, cef);

            let Some(actual) = self.graph_data.get_row(x) else {
                continue;
            };
            for j in 0..nb_size {
                if exact_rng[j] == -1 {
                    total_correct += nb_size - j;
                    break;
                }
                if actual.iter().take(nb_size).any(|&n| n == exact_rng[j]) {
                    total_correct += 1;
                }
            }
        }

        (total_correct as f32) / (samples_count as f32) / (nb_size as f32)
    }
}

/// Port of `VectorIndex::ApproximateRNG` using `compute_distance_between_stored_vectors` (SDC when quantized).
#[allow(clippy::too_many_arguments)]
pub fn approximate_rng(
    head_index: &dyn VectorIndex,
    full_vectors: &[u8],
    vector_count: SizeType,
    vector_stride_bytes: usize,
    except_ids: &HashSet<SizeType>,
    candidate_num: usize,
    selections: &mut [Edge],
    replica_count: usize,
    num_threads: usize,
    rng_factor: f32,
) {
    let backfill_env = std::env::var("SPTAG_RNG_BACKFILL")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    approximate_rng_with_options(
        head_index,
        full_vectors,
        vector_count,
        vector_stride_bytes,
        except_ids,
        candidate_num,
        selections,
        replica_count,
        num_threads,
        rng_factor,
        backfill_env,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn approximate_rng_with_options(
    head_index: &dyn VectorIndex,
    full_vectors: &[u8],
    vector_count: SizeType,
    vector_stride_bytes: usize,
    except_ids: &HashSet<SizeType>,
    candidate_num: usize,
    selections: &mut [Edge],
    replica_count: usize,
    num_threads: usize,
    rng_factor: f32,
    backfill_enabled: bool,
) {
    let total = vector_count.max(0) as usize;
    if total == 0 || replica_count == 0 || selections.len() < total * replica_count {
        return;
    }
    let workers = num_threads.max(1).min(total);
    let next_full_id = AtomicUsize::new(0);
    let quantizer = head_index.get_quantizer();
    let needs_raw = head_index.get_index_algo_type() == crate::Core::IndexAlgoType::KDT;
    let dist_method = head_index.get_dist_calc_method();
    let head_vt = head_index.get_vector_value_type();
    let head_feat_dim = head_index.get_feature_dim().max(0) as usize;
    let raw_dist_fn = crate::Core::Common::select_distance_bytes_fn(head_vt, dist_method);
    let use_vnni_256 = quantizer.is_none()
        && head_vt == VectorValueType::Int8
        && head_feat_dim == 256
        && dist_method != crate::Core::DistCalcMethod::L2;
    let sel_ptr_usize = selections.as_mut_ptr() as usize;

    // Build per-NUMA-socket local `HeadIndex` replicas when multi-socket & sufficient RAM is available,
    // eliminating 100% of cross-socket UPI reads across all `workers` build threads.
    let topo = crate::Core::Common::numa_utils::NumaTopology::get();
    let head_mem = head_index.estimated_memory_bytes();
    let numa_replicas: Vec<Arc<dyn VectorIndex>> = if topo.is_multi_node()
        && workers >= topo.num_nodes()
        && head_mem >= 16 * 1024 * 1024
        && crate::Core::Common::numa_utils::should_replicate_head_across_numa(
            head_mem,
            topo.num_nodes(),
            8usize << 30,
        ) {
        let n_nodes = topo.num_nodes();
        let mut built: Vec<Option<Arc<dyn VectorIndex>>> = vec![None; n_nodes];
        std::thread::scope(|rs| {
            for (ni, slot) in built.iter_mut().enumerate() {
                rs.spawn(move || {
                    let _ = topo.pin_current_thread_to_node(ni);
                    let os_nid = topo.node_id_at(ni);
                    *slot = head_index.clone_for_numa_node(os_nid);
                });
            }
        });
        if built.iter().all(|s| s.is_some()) {
            built.into_iter().map(|s| s.unwrap()).collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    const CHUNK_SIZE: usize = 256;

    std::thread::scope(|s| {
        for worker_idx in 0..workers {
            let next_ref = &next_full_id;
            let q_ref = quantizer.clone();
            let reps_ref = &numa_replicas;
            s.spawn(move || {
                let my_head: &dyn VectorIndex = if !reps_ref.is_empty() {
                    let node_idx = worker_idx % reps_ref.len();
                    let _ = topo.pin_current_thread_to_node(node_idx);
                    reps_ref[node_idx].as_ref()
                } else {
                    head_index
                };

                let mut ws_opt = my_head.create_search_workspace(candidate_num);
                let mut reusable_qr =
                    QueryResult::new(&vec![0u8; vector_stride_bytes.max(1)], candidate_num, false);
                let mut accepted_raw: Vec<(SizeType, f32, *const u8, bool)> =
                    Vec::with_capacity(replica_count);
                let mut accepted_owned: Vec<(SizeType, f32, Vec<u8>, bool)> =
                    Vec::with_capacity(replica_count);

                loop {
                    let chunk_start = next_ref.fetch_add(CHUNK_SIZE, Ordering::Relaxed);
                    if chunk_start >= total {
                        break;
                    }
                    let chunk_end = (chunk_start + CHUNK_SIZE).min(total);

                    for full_id in chunk_start..chunk_end {
                        if except_ids.contains(&(full_id as SizeType)) {
                            continue;
                        }
                        let raw_slice = &full_vectors
                            [full_id * vector_stride_bytes..(full_id + 1) * vector_stride_bytes];

                        if let Some(q) = &q_ref {
                            reusable_qr = make_query_from_stored_code(
                                raw_slice,
                                candidate_num,
                                false,
                                q,
                                needs_raw,
                            );
                        } else {
                            reusable_qr.target.resize(vector_stride_bytes, 0);
                            reusable_qr.target.copy_from_slice(raw_slice);
                            reusable_qr.quantized_target = None;
                            reusable_qr.result_num = candidate_num;
                            reusable_qr.with_meta = false;
                            reusable_qr.reset();
                        }

                        let search_ok = if let Some(ref mut ws) = ws_opt {
                            my_head
                                .search_with_workspace(&mut reusable_qr, ws, false)
                                .is_ok()
                        } else {
                            my_head.search_index(&mut reusable_qr, false).is_ok()
                        };
                        if !search_ok {
                            continue;
                        }

                        if q_ref.is_none() && head_feat_dim > 0 {
                            accepted_raw.clear();
                            let cand_len = candidate_num.min(reusable_qr.results.len());
                            for ci in 0..cand_len {
                                if accepted_raw.len() >= replica_count {
                                    break;
                                }
                                let cand = &reusable_qr.results[ci];
                                if cand.vid == -1 {
                                    break;
                                }
                                if ci + 4 < cand_len {
                                    let pf_vid = reusable_qr.results[ci + 4].vid;
                                    if pf_vid >= 0 {
                                        if let Some((pf_ptr, pf_bytes)) =
                                            my_head.raw_sample_ptr(pf_vid)
                                        {
                                            unsafe {
                                                crate::Core::Common::DatasetFastView::<u8>::prefetch_ptr_lines(
                                                    pf_ptr,
                                                    pf_bytes,
                                                );
                                            }
                                        }
                                    }
                                }
                                let Some((cand_ptr, cand_bytes)) = my_head.raw_sample_ptr(cand.vid)
                                else {
                                    continue;
                                };
                                let is_self = cand_bytes == raw_slice.len()
                                    && unsafe {
                                        std::slice::from_raw_parts(cand_ptr, cand_bytes)
                                            == raw_slice
                                    };
                                let mut ok = true;
                                if !accepted_raw.is_empty() && !is_self {
                                    #[cfg(target_arch = "x86_64")]
                                    let vnni_prep = if use_vnni_256 && accepted_raw.len() >= 2 {
                                        let cand_slice = unsafe {
                                            std::slice::from_raw_parts(cand_ptr, cand_bytes)
                                        };
                                        crate::Core::Common::PreparedCosineI8Query256::from_i8_bytes(
                                            cand_slice,
                                        )
                                    } else {
                                        None
                                    };
                                    for &(_, _, prev_ptr, prev_is_self) in &accepted_raw {
                                        if prev_is_self {
                                            continue;
                                        }
                                        #[cfg(target_arch = "x86_64")]
                                        let nn_dist = if let Some(ref prep) = vnni_prep {
                                            unsafe { prep.score_row_ptr(prev_ptr) }
                                        } else {
                                            unsafe { raw_dist_fn(cand_ptr, prev_ptr, head_feat_dim) }
                                        };
                                        #[cfg(not(target_arch = "x86_64"))]
                                        let nn_dist = unsafe {
                                            raw_dist_fn(cand_ptr, prev_ptr, head_feat_dim)
                                        };
                                        let _ = use_vnni_256;
                                        if rng_factor * nn_dist < cand.dist {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok {
                                    accepted_raw.push((cand.vid, cand.dist, cand_ptr, is_self));
                                }
                            }

                            if backfill_enabled && accepted_raw.len() < replica_count {
                                for cand in reusable_qr.results.iter().take(candidate_num) {
                                    if accepted_raw.len() >= replica_count || cand.vid == -1 {
                                        break;
                                    }
                                    if accepted_raw.iter().all(|&(v, _, _, _)| v != cand.vid) {
                                        accepted_raw.push((
                                            cand.vid,
                                            cand.dist,
                                            std::ptr::null(),
                                            false,
                                        ));
                                    }
                                }
                            }

                            unsafe {
                                let base = (sel_ptr_usize as *mut Edge).add(full_id * replica_count);
                                for (r_idx, &(vid, dist, _, _)) in accepted_raw.iter().enumerate() {
                                    (*base.add(r_idx)).node = vid;
                                    (*base.add(r_idx)).distance = dist;
                                }
                            }
                            continue;
                        }

                        accepted_owned.clear();
                        for cand in reusable_qr.results.iter().take(candidate_num) {
                            if accepted_owned.len() >= replica_count || cand.vid == -1 {
                                break;
                            }
                            let Some(cand_stored) = my_head.get_sample_bytes(cand.vid) else {
                                continue;
                            };
                            let is_self = cand_stored.as_slice() == raw_slice;
                            let mut ok = true;
                            if !accepted_owned.is_empty() && !is_self {
                                let cand_prep = if accepted_owned.len() >= 2 {
                                    q_ref
                                        .as_ref()
                                        .and_then(|q| q.prepare_stored_code_query(&cand_stored))
                                } else {
                                    None
                                };
                                for (_, _, prev_stored, prev_is_self) in &accepted_owned {
                                    if *prev_is_self {
                                        continue;
                                    }
                                    let nn_dist = match (&q_ref, &cand_prep) {
                                        (Some(q), Some(prep)) => match dist_method {
                                            crate::Core::DistCalcMethod::L2 => {
                                                q.l2_distance(prep, prev_stored)
                                            }
                                            _ => q.cosine_distance(prep, prev_stored),
                                        },
                                        _ => my_head.compute_distance_between_stored_vectors(
                                            &cand_stored,
                                            prev_stored,
                                        ),
                                    };
                                    if rng_factor * nn_dist < cand.dist {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                accepted_owned.push((cand.vid, cand.dist, cand_stored, is_self));
                            }
                        }

                        if backfill_enabled && accepted_owned.len() < replica_count {
                            for cand in reusable_qr.results.iter().take(candidate_num) {
                                if accepted_owned.len() >= replica_count || cand.vid == -1 {
                                    break;
                                }
                                if accepted_owned.iter().all(|&(v, _, _, _)| v != cand.vid) {
                                    accepted_owned.push((cand.vid, cand.dist, Vec::new(), false));
                                }
                            }
                        }

                        unsafe {
                            let base = (sel_ptr_usize as *mut Edge).add(full_id * replica_count);
                            for (r_idx, &(vid, dist, _, _)) in accepted_owned.iter().enumerate() {
                                (*base.add(r_idx)).node = vid;
                                (*base.add(r_idx)).distance = dist;
                            }
                        }
                    }
                }
            });
        }
    });
}
