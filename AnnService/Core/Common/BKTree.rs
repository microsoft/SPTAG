use crate::Core::Common::common_utils::{dynamic_factor_select, kmeans_clustering, KmeansArgs};
use crate::Core::Common::workspace::{Heap, NodeDistPair, WorkSpace};
use bytemuck::{Pod, Zeroable};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    AbortOperation, Dataset, DistCalcMethod, ErrorCode, IQuantizer, SizeType, SptagResult,
    VectorElement, MAX_DIST,
};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::ops::{Index, IndexMut};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Exact C-layout counterpart to `SPTAG::COMMON::BKTNode`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct BKTNode {
    pub centerid: SizeType,
    pub child_start: SizeType,
    pub child_end: SizeType,
}

impl Default for BKTNode {
    #[inline]
    fn default() -> Self {
        Self::new(-1)
    }
}

impl BKTNode {
    #[inline]
    pub const fn new(cid: SizeType) -> Self {
        Self {
            centerid: cid,
            child_start: -1,
            child_end: -1,
        }
    }
}

#[derive(Clone, Copy)]
struct BktStackItem {
    index: SizeType,
    first: SizeType,
    last: SizeType,
    debug: bool,
}

/// Balanced K-Means Tree matching `SPTAG::COMMON::BKTree`.
/// Publicly exposed for `sptag-spann` (`SelectHead` and `BktIndex`).
pub struct BKTree {
    tree_start: Vec<SizeType>,
    tree_roots: Vec<BKTNode>,
    sample_center_map: HashMap<SizeType, SizeType>,

    pub tree_number: i32,
    pub bkt_kmeans_k: i32,
    pub bkt_leaf_size: i32,
    pub samples: i32,
    pub bfs: i32,
    pub balance_factor: f32,
    pub quantizer: Option<Arc<dyn IQuantizer>>,
    pub parallel_build: bool,
}

impl Default for BKTree {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for BKTree {
    fn clone(&self) -> Self {
        Self {
            tree_start: self.tree_start.clone(),
            tree_roots: self.tree_roots.clone(),
            sample_center_map: self.sample_center_map.clone(),
            tree_number: self.tree_number,
            bkt_kmeans_k: self.bkt_kmeans_k,
            bkt_leaf_size: self.bkt_leaf_size,
            samples: self.samples,
            bfs: self.bfs,
            balance_factor: self.balance_factor,
            quantizer: self.quantizer.clone(),
            parallel_build: self.parallel_build,
        }
    }
}

impl Index<usize> for BKTree {
    type Output = BKTNode;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.tree_roots[index]
    }
}

impl IndexMut<usize> for BKTree {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.tree_roots[index]
    }
}

impl BKTree {
    pub fn new() -> Self {
        Self {
            tree_start: Vec::new(),
            tree_roots: Vec::new(),
            sample_center_map: HashMap::new(),
            tree_number: 1,
            bkt_kmeans_k: 32,
            bkt_leaf_size: 8,
            samples: 1000,
            bfs: 0,
            balance_factor: -1.0,
            quantizer: None,
            parallel_build: false,
        }
    }

    /// Creates an empty `BKTree` copying only build parameters (like C++ copy constructor).
    pub fn clone_config(&self) -> Self {
        Self {
            tree_start: Vec::new(),
            tree_roots: Vec::new(),
            sample_center_map: HashMap::new(),
            tree_number: self.tree_number,
            bkt_kmeans_k: self.bkt_kmeans_k,
            bkt_leaf_size: self.bkt_leaf_size,
            samples: self.samples,
            bfs: 0,
            balance_factor: self.balance_factor,
            quantizer: self.quantizer.clone(),
            parallel_build: self.parallel_build,
        }
    }

    #[inline]
    pub fn node(&self, index: SizeType) -> &BKTNode {
        &self.tree_roots[index as usize]
    }

    #[inline]
    pub fn nodes(&self) -> &[BKTNode] {
        &self.tree_roots
    }

    #[inline]
    pub fn tree_starts(&self) -> &[SizeType] {
        &self.tree_start
    }

    #[inline]
    pub fn size(&self) -> SizeType {
        self.tree_roots.len() as SizeType
    }

    #[inline]
    pub fn size_per_tree(&self) -> SizeType {
        match self.tree_start.last() {
            Some(&last_start) => (self.tree_roots.len() as SizeType) - last_start,
            None => 0,
        }
    }

    #[inline]
    pub fn sample_map(&self) -> &HashMap<SizeType, SizeType> {
        &self.sample_center_map
    }

    pub fn swap_tree(&mut self, other: &mut BKTree) {
        std::mem::swap(&mut self.tree_roots, &mut other.tree_roots);
        std::mem::swap(&mut self.tree_start, &mut other.tree_start);
        std::mem::swap(&mut self.sample_center_map, &mut other.sample_center_map);
    }

    pub fn build_trees<T: VectorElement>(
        &mut self,
        data: &Dataset<T>,
        dist_method: DistCalcMethod,
        num_threads: usize,
        indices: Option<&[SizeType]>,
        reverse_indices: Option<&[SizeType]>,
        dynamic_k: bool,
        abort: Option<&dyn AbortOperation>,
    ) {
        self.tree_start.clear();
        self.tree_roots.clear();
        self.sample_center_map.clear();

        if self.parallel_build {
            self.build_trees_parallel(
                data,
                dist_method,
                num_threads,
                indices,
                reverse_indices,
                dynamic_k,
                abort,
            );
            return;
        }

        let mut local_indices: Vec<SizeType> = match indices {
            Some(src) => src.to_vec(),
            None => (0..data.rows()).collect(),
        };
        let n_total = local_indices.len() as SizeType;
        if n_total == 0 {
            return;
        }

        let kmeans_k = self.bkt_kmeans_k.max(2) as usize;
        let leaf_size = self.bkt_leaf_size.max(1) as SizeType;
        let mut args = KmeansArgs::<T>::new(
            kmeans_k,
            data.cols(),
            n_total,
            num_threads.max(1),
            dist_method,
            self.quantizer.clone(),
        );

        if self.balance_factor < 0.0 {
            self.balance_factor = dynamic_factor_select(
                data,
                &mut local_indices,
                0,
                n_total,
                &mut args,
                self.samples,
            );
        }

        let map_id = |idx: SizeType| -> SizeType {
            match reverse_indices {
                Some(rev) => rev[idx as usize],
                None => idx,
            }
        };

        let mut rng = ChaCha8Rng::seed_from_u64(5489);
        let mut stack: Vec<BktStackItem> = Vec::new();

        for tree_idx in 0..self.tree_number.max(1) {
            local_indices.shuffle(&mut rng);

            let start_pos = self.tree_roots.len() as SizeType;
            self.tree_start.push(start_pos);
            self.tree_roots.push(BKTNode::new(n_total));

            stack.push(BktStackItem {
                index: self.tree_start[tree_idx as usize],
                first: 0,
                last: n_total,
                debug: true,
            });

            while let Some(mut item) = stack.pop() {
                if abort.is_some_and(|a| a.should_abort()) {
                    return;
                }
                let child_start = self.tree_roots.len() as SizeType;
                self.tree_roots[item.index as usize].child_start = child_start;

                if item.last - item.first <= leaf_size {
                    for j in item.first..item.last {
                        let cid = map_id(local_indices[j as usize]);
                        self.tree_roots.push(BKTNode::new(cid));
                    }
                } else {
                    if dynamic_k {
                        let dk = (((item.last - item.first) / leaf_size + 1) as usize)
                            .min(kmeans_k)
                            .max(2);
                        args.dk = dk;
                    } else {
                        args.dk = kmeans_k;
                    }

                    let num_clusters = kmeans_clustering(
                        data,
                        &mut local_indices,
                        item.first,
                        item.last,
                        &mut args,
                        self.samples,
                        self.balance_factor,
                        item.debug,
                        abort,
                    );

                    if num_clusters <= 1 {
                        let end = (item.last + 1).min(n_total);
                        if dist_method == DistCalcMethod::L2
                            && are_all_identical(data, &local_indices[item.first as usize..end as usize])
                        {
                            local_indices[item.first as usize..end as usize].sort_unstable();
                            let rep = map_id(local_indices[item.first as usize]);
                            self.tree_roots[item.index as usize].centerid = rep;
                            self.tree_roots[item.index as usize].child_start =
                                -self.tree_roots[item.index as usize].child_start;
                            for j in (item.first + 1)..end {
                                let cid = map_id(local_indices[j as usize]);
                                self.tree_roots.push(BKTNode::new(cid));
                                self.sample_center_map.insert(cid, rep);
                            }
                            self.sample_center_map.insert(-1 - rep, item.index);
                        } else {
                            for j in item.first..item.last {
                                let cid = map_id(local_indices[j as usize]);
                                self.tree_roots.push(BKTNode::new(cid));
                            }
                        }
                    } else {
                        let mut max_count: SizeType = 0;
                        for k in 0..kmeans_k {
                            if args.counts[k] > max_count {
                                max_count = args.counts[k];
                            }
                        }
                        for k in 0..kmeans_k {
                            let cnt = args.counts[k];
                            if cnt == 0 {
                                continue;
                            }
                            let cid = map_id(local_indices[(item.first + cnt - 1) as usize]);
                            self.tree_roots.push(BKTNode::new(cid));
                            if cnt > 1 {
                                stack.push(BktStackItem {
                                    index: (self.tree_roots.len() - 1) as SizeType,
                                    first: item.first,
                                    last: item.first + cnt - 1,
                                    debug: item.debug && (cnt == max_count),
                                });
                            }
                            item.first += cnt;
                        }
                    }
                }
                self.tree_roots[item.index as usize].child_end = self.tree_roots.len() as SizeType;
            }
            self.tree_roots.push(BKTNode::new(-1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_trees_parallel<T: VectorElement>(
        &mut self,
        data: &Dataset<T>,
        dist_method: DistCalcMethod,
        num_threads: usize,
        indices: Option<&[SizeType]>,
        reverse_indices: Option<&[SizeType]>,
        dynamic_k: bool,
        abort: Option<&dyn AbortOperation>,
    ) {
        #[derive(Default)]
        struct ParallelNodeResult {
            parent_index: SizeType,
            first: SizeType,
            slice_end: SizeType,
            updated_slice: Vec<SizeType>,
            child_centers: Vec<SizeType>,
            child_counts: Vec<SizeType>,
            is_leaf: bool,
            single_cluster: bool,
            single_cluster_center: SizeType,
        }

        let mut local_indices: Vec<SizeType> = match indices {
            Some(src) => src.to_vec(),
            None => (0..data.rows()).collect(),
        };
        let n_total = local_indices.len() as SizeType;
        if n_total == 0 {
            return;
        }

        let num_threads = num_threads.max(1);
        let kmeans_k = self.bkt_kmeans_k.max(2) as usize;
        let leaf_size = self.bkt_leaf_size.max(1) as SizeType;

        if self.balance_factor < 0.0 {
            let mut shared_args = KmeansArgs::<T>::new(
                kmeans_k,
                data.cols(),
                n_total,
                num_threads,
                dist_method,
                self.quantizer.clone(),
            );
            self.balance_factor = dynamic_factor_select(
                data,
                &mut local_indices,
                0,
                n_total,
                &mut shared_args,
                self.samples,
            );
        }

        let map_id = |idx: SizeType| -> SizeType {
            match reverse_indices {
                Some(rev) => rev[idx as usize],
                None => idx,
            }
        };

        let mut rng = ChaCha8Rng::seed_from_u64(5489);

        for tree_idx in 0..self.tree_number.max(1) {
            local_indices.shuffle(&mut rng);

            let start_pos = self.tree_roots.len() as SizeType;
            self.tree_start.push(start_pos);
            self.tree_roots.push(BKTNode::new(n_total));

            let mut current_level = vec![BktStackItem {
                index: self.tree_start[tree_idx as usize],
                first: 0,
                last: n_total,
                debug: true,
            }];
            let mut next_level: Vec<BktStackItem> = Vec::new();

            while !current_level.empty_slice_check() {
                if abort.is_some_and(|a| a.should_abort()) {
                    return;
                }
                let level_size = current_level.len();
                let results: Vec<ParallelNodeResult> =
                    (0..level_size).map(|_| ParallelNodeResult::default()).collect();

                let outer_threads = num_threads.min(level_size).max(1);
                let threads_per_node = (num_threads / level_size).max(1);
                let next_idx = AtomicUsize::new(0);
                let indices_ref = &local_indices;
                let samples = self.samples;
                let balance_factor = self.balance_factor;
                let quantizer = self.quantizer.clone();

                let results_mutex: Vec<parking_lot::Mutex<ParallelNodeResult>> = results
                    .into_iter()
                    .map(parking_lot::Mutex::new)
                    .collect();

                std::thread::scope(|s| {
                    for _ in 0..outer_threads {
                        let q_clone = quantizer.clone();
                        let results_ref = &results_mutex;
                        let cur_ref = &current_level;
                        let next_ref = &next_idx;
                        s.spawn(move || loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= level_size {
                                break;
                            }
                            let item = cur_ref[idx];
                            let slice_end = (item.last + 1).min(n_total);
                            let mut sub_slice =
                                indices_ref[item.first as usize..slice_end as usize].to_vec();
                            let active_len = (item.last - item.first) as SizeType;

                            let mut res = ParallelNodeResult {
                                parent_index: item.index,
                                first: item.first,
                                slice_end,
                                updated_slice: Vec::new(),
                                child_centers: Vec::new(),
                                child_counts: Vec::new(),
                                is_leaf: false,
                                single_cluster: false,
                                single_cluster_center: -1,
                            };

                            if active_len <= leaf_size {
                                res.is_leaf = true;
                                for &raw_id in &sub_slice[..active_len as usize] {
                                    res.child_centers.push(map_id(raw_id));
                                }
                            } else {
                                let mut local_args = KmeansArgs::<T>::new(
                                    kmeans_k,
                                    data.cols(),
                                    active_len,
                                    threads_per_node,
                                    dist_method,
                                    q_clone.clone(),
                                );
                                if dynamic_k {
                                    local_args.dk = (((active_len / leaf_size + 1) as usize)
                                        .min(kmeans_k))
                                    .max(2);
                                }
                                let num_clusters = kmeans_clustering(
                                    data,
                                    &mut sub_slice[..active_len as usize],
                                    0,
                                    active_len,
                                    &mut local_args,
                                    samples,
                                    balance_factor,
                                    false,
                                    abort,
                                );
                                if num_clusters <= 1 {
                                    if dist_method == DistCalcMethod::L2
                                        && are_all_identical(data, &sub_slice)
                                    {
                                        res.single_cluster = true;
                                        sub_slice.sort_unstable();
                                        res.single_cluster_center = map_id(sub_slice[0]);
                                        for &raw_id in &sub_slice[1..] {
                                            res.child_centers.push(map_id(raw_id));
                                        }
                                        res.updated_slice = sub_slice;
                                    } else {
                                        res.is_leaf = true;
                                        for &raw_id in &sub_slice[..active_len as usize] {
                                            res.child_centers.push(map_id(raw_id));
                                        }
                                    }
                                } else {
                                    let mut pos = 0usize;
                                    for k in 0..kmeans_k {
                                        let cnt = local_args.counts[k];
                                        if cnt == 0 {
                                            continue;
                                        }
                                        let cnt_u = cnt as usize;
                                        let cid = map_id(sub_slice[pos + cnt_u - 1]);
                                        res.child_centers.push(cid);
                                        res.child_counts.push(cnt);
                                        pos += cnt_u;
                                    }
                                    res.updated_slice = sub_slice;
                                }
                            }
                            *results_ref[idx].lock() = res;
                        });
                    }
                });

                next_level.clear();
                for res_mutex in results_mutex {
                    let res = res_mutex.into_inner();
                    if !res.updated_slice.is_empty() {
                        local_indices[res.first as usize..res.slice_end as usize]
                            .copy_from_slice(&res.updated_slice);
                    }
                    let child_start = self.tree_roots.len() as SizeType;
                    self.tree_roots[res.parent_index as usize].child_start = child_start;

                    if res.is_leaf {
                        for cid in res.child_centers {
                            self.tree_roots.push(BKTNode::new(cid));
                        }
                    } else if res.single_cluster {
                        self.tree_roots[res.parent_index as usize].centerid =
                            res.single_cluster_center;
                        self.tree_roots[res.parent_index as usize].child_start =
                            -self.tree_roots[res.parent_index as usize].child_start;
                        for cid in res.child_centers {
                            self.tree_roots.push(BKTNode::new(cid));
                            self.sample_center_map
                                .insert(cid, res.single_cluster_center);
                        }
                        self.sample_center_map
                            .insert(-1 - res.single_cluster_center, res.parent_index);
                    } else {
                        let mut pos = res.first;
                        for (c_idx, &center_cid) in res.child_centers.iter().enumerate() {
                            let node_idx = self.tree_roots.len() as SizeType;
                            self.tree_roots.push(BKTNode::new(center_cid));
                            let cnt = res.child_counts[c_idx];
                            if cnt > 1 {
                                next_level.push(BktStackItem {
                                    index: node_idx,
                                    first: pos,
                                    last: pos + cnt - 1,
                                    debug: false,
                                });
                            }
                            pos += cnt;
                        }
                    }
                    self.tree_roots[res.parent_index as usize].child_end =
                        self.tree_roots.len() as SizeType;
                }

                std::mem::swap(&mut current_level, &mut next_level);
            }

            self.tree_roots.push(BKTNode::new(-1));
        }
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        (std::mem::size_of::<i32>()
            + std::mem::size_of::<SizeType>() * (self.tree_number.max(0) as usize)
            + std::mem::size_of::<SizeType>()
            + std::mem::size_of::<BKTNode>() * self.tree_roots.len()) as u64
    }

    pub fn save_trees_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_i32::<LittleEndian>(self.tree_number)?;
        writer.write_all(bytemuck::cast_slice(
            &self.tree_start[..self.tree_number.max(0) as usize],
        ))?;
        let node_size = self.tree_roots.len() as SizeType;
        writer.write_all(&node_size.to_le_bytes())?;
        writer.write_all(bytemuck::cast_slice(&self.tree_roots))?;
        Ok(())
    }

    pub fn save_trees_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_trees_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_trees_from_reader(&mut self, reader: &mut dyn Read) -> SptagResult<()> {
        let tree_num = reader.read_i32::<LittleEndian>()?;
        if tree_num < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        self.tree_number = tree_num;
        self.tree_start.resize(tree_num as usize, 0);
        reader.read_exact(bytemuck::cast_slice_mut(&mut self.tree_start))?;

        let mut ns_bytes = [0u8; std::mem::size_of::<SizeType>()];
        reader.read_exact(&mut ns_bytes)?;
        let node_size = SizeType::from_le_bytes(ns_bytes);
        if node_size < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        self.tree_roots.resize(node_size as usize, BKTNode::default());
        reader.read_exact(bytemuck::cast_slice_mut(&mut self.tree_roots))?;
        if let Some(last) = self.tree_roots.last() {
            if last.centerid != -1 {
                self.tree_roots.push(BKTNode::new(-1));
            }
        }
        Ok(())
    }

    pub fn load_trees_from_file(&mut self, path: &Path) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_trees_from_reader(&mut reader)
    }

    pub fn load_trees_from_bytes(&mut self, bytes: &[u8]) -> SptagResult<()> {
        let mut cursor = Cursor::new(bytes);
        self.load_trees_from_reader(&mut cursor)
    }

    pub fn init_search_trees_fast<T: VectorElement, F>(
        &self,
        data: &crate::Core::Common::DatasetFastView<'_, T>,
        compute_dist: &F,
        space: &mut WorkSpace,
    ) where
        F: Fn(&[T]) -> f32,
    {
        if self.tree_roots.is_empty() {
            return;
        }
        let n_trees = (self.tree_number.max(0) as usize).min(self.tree_start.len());
        for i in 0..n_trees {
            let root_idx = self.tree_start[i];
            let node = self.tree_roots[root_idx as usize];
            if node.child_start < 0 {
                if let Some(d) = data.with_row(node.centerid, compute_dist) {
                    space.spt_queue.insert(NodeDistPair::new(root_idx, d));
                }
            } else if self.bfs > 0 {
                const FACTOR_Q: f32 = 1.1;
                const MAX_BFS_NODES: usize = 100;
                space.curr_bspt_queue.resize(MAX_BFS_NODES);
                space.next_bspt_queue.resize(MAX_BFS_NODES);
                space.curr_bspt_queue.top_mut().distance = 1e9;

                for begin in node.child_start..node.child_end {
                    data.prefetch_row(self.tree_roots[begin as usize].centerid);
                }
                for begin in node.child_start..node.child_end {
                    let index = self.tree_roots[begin as usize].centerid;
                    if let Some(dist) = data.with_row(index, compute_dist) {
                        if dist <= FACTOR_Q * space.curr_bspt_queue.top().distance
                            && space.curr_bspt_queue.size() < MAX_BFS_NODES
                        {
                            space.curr_bspt_queue.insert(NodeDistPair::new(begin, dist));
                        } else {
                            space.spt_queue.insert(NodeDistPair::new(begin, dist));
                        }
                    }
                }

                for _level in 1..=self.bfs {
                    space.next_bspt_queue.top_mut().distance = 1e9;
                    while let Some(tmp) = space.curr_bspt_queue.pop() {
                        let tnode = self.tree_roots[tmp.node as usize];
                        if tnode.child_start < 0 {
                            space.spt_queue.insert(tmp);
                        } else {
                            if !space.check_and_set(tnode.centerid) {
                                space
                                    .ng_queue
                                    .insert(NodeDistPair::new(tnode.centerid, tmp.distance));
                            }
                            for begin in tnode.child_start..tnode.child_end {
                                data.prefetch_row(self.tree_roots[begin as usize].centerid);
                            }
                            for begin in tnode.child_start..tnode.child_end {
                                let index = self.tree_roots[begin as usize].centerid;
                                if let Some(dist) = data.with_row(index, compute_dist) {
                                    if dist <= FACTOR_Q * space.next_bspt_queue.top().distance
                                        && space.next_bspt_queue.size() < MAX_BFS_NODES
                                    {
                                        space.next_bspt_queue.insert(NodeDistPair::new(begin, dist));
                                    } else {
                                        space.spt_queue.insert(NodeDistPair::new(begin, dist));
                                    }
                                }
                            }
                        }
                    }
                    let HeapSwap(a, b) = HeapSwap(
                        std::mem::take(&mut space.curr_bspt_queue),
                        std::mem::take(&mut space.next_bspt_queue),
                    );
                    space.curr_bspt_queue = b;
                    space.next_bspt_queue = a;
                }

                while let Some(item) = space.curr_bspt_queue.pop() {
                    space.spt_queue.insert(item);
                }
            } else {
                for begin in node.child_start..node.child_end {
                    data.prefetch_row(self.tree_roots[begin as usize].centerid);
                }
                for begin in node.child_start..node.child_end {
                    let index = self.tree_roots[begin as usize].centerid;
                    if let Some(dist) = data.with_row(index, compute_dist) {
                        space.spt_queue.insert(NodeDistPair::new(begin, dist));
                    }
                }
            }
        }
    }

    pub fn search_trees_fast<T: VectorElement, F>(
        &self,
        data: &crate::Core::Common::DatasetFastView<'_, T>,
        compute_dist: &F,
        space: &mut WorkSpace,
        limits: i32,
    ) where
        F: Fn(&[T]) -> f32,
    {
        let roots = self.tree_roots.as_slice();
        while let Some(bcell) = space.spt_queue.pop() {
            let tnode = unsafe { *roots.get_unchecked(bcell.node as usize) };
            if tnode.child_start < 0 {
                if !space.check_and_set(tnode.centerid) {
                    space.number_of_checked_leaves += 1;
                    space
                        .ng_queue
                        .insert(NodeDistPair::new(tnode.centerid, bcell.distance));
                }
                if space.number_of_checked_leaves >= limits {
                    break;
                }
            } else {
                if !space.check_and_set(tnode.centerid) {
                    space
                        .ng_queue
                        .insert(NodeDistPair::new(tnode.centerid, bcell.distance));
                }
                for begin in tnode.child_start..tnode.child_end {
                    let index = unsafe { roots.get_unchecked(begin as usize).centerid };
                    data.prefetch_row(index);
                }
                for begin in tnode.child_start..tnode.child_end {
                    let index = unsafe { roots.get_unchecked(begin as usize).centerid };
                    if let Some(dist) = data.with_row(index, compute_dist) {
                        space.spt_queue.insert(NodeDistPair::new(begin, dist));
                    }
                }
            }
        }
    }

    pub fn init_search_trees<T: VectorElement, F>(
        &self,
        data: &Dataset<T>,
        compute_dist: &F,
        space: &mut WorkSpace,
    ) where
        F: Fn(&[T]) -> f32,
    {
        let fast = data.fast_view();
        self.init_search_trees_fast(&fast, compute_dist, space);
    }

    pub fn search_trees<T: VectorElement, F>(
        &self,
        data: &Dataset<T>,
        compute_dist: &F,
        space: &mut WorkSpace,
        limits: i32,
    ) where
        F: Fn(&[T]) -> f32,
    {
        let fast = data.fast_view();
        self.search_trees_fast(&fast, compute_dist, space, limits);
    }

    pub fn get_priority_id<T: VectorElement, F>(
        &self,
        data: &Dataset<T>,
        query_id: SizeType,
        compute_pair_dist: F,
    ) -> Vec<u8>
    where
        F: Fn(&[T], &[T]) -> f32,
    {
        let mut ret = Vec::new();
        let Some(query_vec) = data.get_row(query_id) else {
            return ret;
        };
        let n_trees = (self.tree_number.max(0) as usize).min(self.tree_start.len());
        for i in 0..n_trees {
            let mut node = &self.tree_roots[self.tree_start[i] as usize];
            while node.child_start > 0 {
                let mut min_dist = MAX_DIST;
                let mut min_idx: SizeType = node.child_start;
                for begin in node.child_start..node.child_end {
                    let cid = self.tree_roots[begin as usize].centerid;
                    if let Some(dist) = data.with_row(cid, |row| compute_pair_dist(&query_vec, row))
                    {
                        if dist < min_dist {
                            min_dist = dist;
                            min_idx = begin;
                        }
                    }
                }
                ret.push((min_idx - node.child_start) as u8);
                node = &self.tree_roots[min_idx as usize];
            }
        }
        ret
    }
}

struct HeapSwap(Heap<NodeDistPair>, Heap<NodeDistPair>);

trait EmptyCheck {
    fn empty_slice_check(&self) -> bool;
}

impl<T> EmptyCheck for Vec<T> {
    #[inline]
    fn empty_slice_check(&self) -> bool {
        self.is_empty()
    }
}

fn are_all_identical<T: VectorElement>(data: &Dataset<T>, ids: &[SizeType]) -> bool {
    let Some(&first_id) = ids.first() else {
        return true;
    };
    let Some(v0) = data.get_row(first_id) else {
        return false;
    };
    ids[1..].iter().all(|&id| {
        data.with_row(id, |v| crate::Core::Common::compute_l2_distance(&v0, v) <= 1e-6)
            .unwrap_or(false)
    })
}
