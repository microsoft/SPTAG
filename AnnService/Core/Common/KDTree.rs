use crate::Core::Common::workspace::{NodeDistPair, WorkSpace};
use bytemuck::{Pod, Zeroable};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    AbortOperation, Dataset, DimensionType, ErrorCode, IQuantizer, SizeType, SptagResult,
    VectorElement, VectorValueType,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::ops::{Index, IndexMut};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Exact C-layout counterpart to `SPTAG::COMMON::KDTNode`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct KDTNode {
    pub left: SizeType,
    pub right: SizeType,
    pub split_dim: DimensionType,
    pub split_value: f32,
}

/// Randomized KD-Tree forest matching `SPTAG::COMMON::KDTree`.
pub struct KDTree {
    tree_start: Vec<SizeType>,
    tree_roots: Vec<KDTNode>,

    pub tree_number: i32,
    pub num_top_dimension_kdt_split: i32,
    pub samples: i32,
    pub is_old_version: bool,
    pub quantizer: Option<Arc<dyn IQuantizer>>,
}

impl Default for KDTree {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for KDTree {
    fn clone(&self) -> Self {
        Self {
            tree_start: self.tree_start.clone(),
            tree_roots: self.tree_roots.clone(),
            tree_number: self.tree_number,
            num_top_dimension_kdt_split: self.num_top_dimension_kdt_split,
            samples: self.samples,
            is_old_version: self.is_old_version,
            quantizer: self.quantizer.clone(),
        }
    }
}

impl Index<usize> for KDTree {
    type Output = KDTNode;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.tree_roots[index]
    }
}

impl IndexMut<usize> for KDTree {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.tree_roots[index]
    }
}

impl KDTree {
    pub fn new() -> Self {
        Self {
            tree_start: Vec::new(),
            tree_roots: Vec::new(),
            tree_number: 2,
            num_top_dimension_kdt_split: 5,
            samples: 1000,
            is_old_version: false,
            quantizer: None,
        }
    }

    pub fn clone_config(&self) -> Self {
        Self {
            tree_start: Vec::new(),
            tree_roots: Vec::new(),
            tree_number: self.tree_number,
            num_top_dimension_kdt_split: self.num_top_dimension_kdt_split,
            samples: self.samples,
            is_old_version: self.is_old_version,
            quantizer: self.quantizer.clone(),
        }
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
    pub fn nodes(&self) -> &[KDTNode] {
        &self.tree_roots
    }

    #[inline]
    pub fn tree_starts(&self) -> &[SizeType] {
        &self.tree_start
    }

    pub fn remap_leaves(&mut self, mapping: &[SizeType]) {
        for node in &mut self.tree_roots {
            if node.left < 0 {
                let old_id = (-node.left - 1) as usize;
                if old_id < mapping.len() {
                    node.left = -mapping[old_id] - 1;
                }
            }
            if node.right < 0 {
                let old_id = (-node.right - 1) as usize;
                if old_id < mapping.len() {
                    node.right = -mapping[old_id] - 1;
                }
            }
        }
    }

    pub fn build_trees<T: VectorElement>(
        &mut self,
        data: &Dataset<T>,
        num_threads: usize,
        indices: Option<&[SizeType]>,
        abort: Option<&dyn AbortOperation>,
    ) {
        if let Some(q) = self.quantizer.clone() {
            match q.reconstruct_type() {
                VectorValueType::Int8 => {
                    self.build_trees_core::<T, i8>(data, num_threads, indices, abort)
                }
                VectorValueType::UInt8 => {
                    self.build_trees_core::<T, u8>(data, num_threads, indices, abort)
                }
                VectorValueType::Int16 => {
                    self.build_trees_core::<T, i16>(data, num_threads, indices, abort)
                }
                VectorValueType::Float => {
                    self.build_trees_core::<T, f32>(data, num_threads, indices, abort)
                }
                VectorValueType::Undefined => {}
            }
        } else {
            self.build_trees_core::<T, T>(data, num_threads, indices, abort);
        }
    }

    fn build_trees_core<T: VectorElement, R: VectorElement>(
        &mut self,
        data: &Dataset<T>,
        num_threads: usize,
        indices: Option<&[SizeType]>,
        abort: Option<&dyn AbortOperation>,
    ) {
        let local_indices: Vec<SizeType> = match indices {
            Some(src) => src.to_vec(),
            None => (0..data.rows()).collect(),
        };
        let n = local_indices.len();
        let num_trees = self.tree_number.max(1) as usize;
        if n == 0 {
            self.tree_roots.clear();
            self.tree_start.clear();
            return;
        }

        self.tree_roots.clear();
        self.tree_roots.resize(num_trees * n, KDTNode::default());
        self.tree_start.clear();
        for i in 0..num_trees {
            self.tree_start.push((i * n) as SizeType);
        }

        let tree_chunks: Vec<parking_lot::Mutex<&mut [KDTNode]>> = self
            .tree_roots
            .chunks_mut(n)
            .map(parking_lot::Mutex::new)
            .collect();

        let sent = AtomicUsize::new(0);
        let worker_count = num_threads.max(1).min(num_trees);
        let top_dim = self.num_top_dimension_kdt_split.max(1) as usize;
        let samples = self.samples.max(1) as SizeType;
        let quantizer = self.quantizer.clone();

        std::thread::scope(|s| {
            for _ in 0..worker_count {
                let sent_ref = &sent;
                let chunks_ref = &tree_chunks;
                let base_indices = &local_indices;
                let q_ref = quantizer.clone();
                s.spawn(move || loop {
                    let tree_i = sent_ref.fetch_add(1, Ordering::Relaxed);
                    if tree_i >= num_trees {
                        break;
                    }
                    if abort.is_some_and(|a| a.should_abort()) {
                        continue;
                    }
                    let mut rng = ChaCha8Rng::seed_from_u64(
                        0x9E37_79B9_7F4A_7C15u64
                            .wrapping_mul((tree_i as u64) + 1)
                            .wrapping_add(5489),
                    );
                    let mut pindices = base_indices.clone();
                    pindices.shuffle(&mut rng);

                    let tree_offset = (tree_i * n) as SizeType;
                    let mut tree_size = tree_offset;
                    let mut slice_guard = chunks_ref[tree_i].lock();
                    Self::divide_tree::<T, R>(
                        data,
                        q_ref.as_ref(),
                        samples,
                        top_dim,
                        &mut pindices,
                        0,
                        (n - 1) as SizeType,
                        tree_offset,
                        tree_offset,
                        &mut tree_size,
                        &mut slice_guard,
                        &mut rng,
                        abort,
                    );
                });
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn divide_tree<T: VectorElement, R: VectorElement>(
        data: &Dataset<T>,
        quantizer: Option<&Arc<dyn IQuantizer>>,
        samples: SizeType,
        top_dim: usize,
        indices: &mut [SizeType],
        first: SizeType,
        last: SizeType,
        tree_offset: SizeType,
        index: SizeType,
        tree_size: &mut SizeType,
        tree_slice: &mut [KDTNode],
        rng: &mut ChaCha8Rng,
        abort: Option<&dyn AbortOperation>,
    ) {
        if abort.is_some_and(|a| a.should_abort()) {
            return;
        }
        let local_slot = (index - tree_offset) as usize;
        let node = Self::choose_division::<T, R>(
            data,
            quantizer,
            samples,
            top_dim,
            indices,
            first,
            last,
            rng,
        );
        tree_slice[local_slot] = node;

        let split_i =
            Self::subdivide::<T, R>(data, quantizer, &node, indices, first, last);

        if split_i - 1 <= first {
            tree_slice[local_slot].left = -indices[first as usize] - 1;
        } else {
            *tree_size += 1;
            let left_idx = *tree_size;
            tree_slice[local_slot].left = left_idx;
            Self::divide_tree::<T, R>(
                data,
                quantizer,
                samples,
                top_dim,
                indices,
                first,
                split_i - 1,
                tree_offset,
                left_idx,
                tree_size,
                tree_slice,
                rng,
                abort,
            );
        }

        if last == split_i {
            tree_slice[local_slot].right = -indices[last as usize] - 1;
        } else {
            *tree_size += 1;
            let right_idx = *tree_size;
            tree_slice[local_slot].right = right_idx;
            Self::divide_tree::<T, R>(
                data,
                quantizer,
                samples,
                top_dim,
                indices,
                split_i,
                last,
                tree_offset,
                right_idx,
                tree_size,
                tree_slice,
                rng,
                abort,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_division<T: VectorElement, R: VectorElement>(
        data: &Dataset<T>,
        quantizer: Option<&Arc<dyn IQuantizer>>,
        samples: SizeType,
        top_dim: usize,
        indices: &[SizeType],
        first: SizeType,
        last: SizeType,
        rng: &mut ChaCha8Rng,
    ) -> KDTNode {
        let cols = quantizer
            .map(|q| q.reconstruct_dim())
            .unwrap_or_else(|| data.cols())
            .max(1) as usize;
        let mut v_holder: Vec<R> = if let Some(q) = quantizer {
            let elem_sz = std::mem::size_of::<R>().max(1);
            let n_elems = (q.reconstruct_size() + elem_sz - 1) / elem_sz;
            vec![R::zeroed(); n_elems.max(cols)]
        } else {
            Vec::new()
        };

        let mut mean_values = vec![0.0_f32; cols];
        let mut variance_values = vec![0.0_f32; cols];
        let end = (first + samples).min(last);
        let count = (end - first + 1).max(1) as f32;

        for j in first..=end {
            data.with_row(indices[j as usize], |row| {
                if let Some(q) = quantizer {
                    q.reconstruct_vector(
                        bytemuck::cast_slice(row),
                        bytemuck::cast_slice_mut(&mut v_holder),
                    );
                    for k in 0..cols {
                        mean_values[k] += v_holder[k].to_f32();
                    }
                } else {
                    for k in 0..cols {
                        mean_values[k] += row[k].to_f32();
                    }
                }
            });
        }
        for m in &mut mean_values {
            *m /= count;
        }

        for j in first..=end {
            data.with_row(indices[j as usize], |row| {
                if let Some(q) = quantizer {
                    q.reconstruct_vector(
                        bytemuck::cast_slice(row),
                        bytemuck::cast_slice_mut(&mut v_holder),
                    );
                    for k in 0..cols {
                        let d = v_holder[k].to_f32() - mean_values[k];
                        variance_values[k] += d * d;
                    }
                } else {
                    for k in 0..cols {
                        let d = row[k].to_f32() - mean_values[k];
                        variance_values[k] += d * d;
                    }
                }
            });
        }

        let split_dim = Self::select_division_dimension(&variance_values, top_dim, rng);
        let split_value = mean_values[split_dim as usize];
        KDTNode {
            left: -1,
            right: -1,
            split_dim,
            split_value,
        }
    }

    fn select_division_dimension(
        variance_values: &[f32],
        top_dim: usize,
        rng: &mut ChaCha8Rng,
    ) -> DimensionType {
        let cap = top_dim.max(1).min(variance_values.len());
        if cap == 0 {
            return 0;
        }
        let mut topind = vec![0 as DimensionType; cap];
        let mut num = 0usize;
        for (i, &var_i) in variance_values.iter().enumerate() {
            if num < cap || var_i > variance_values[topind[num - 1] as usize] {
                if num < cap {
                    topind[num] = i as DimensionType;
                    num += 1;
                } else {
                    topind[num - 1] = i as DimensionType;
                }
                let mut j = num - 1;
                while j > 0
                    && variance_values[topind[j] as usize]
                        > variance_values[topind[j - 1] as usize]
                {
                    topind.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        topind[rng.gen_range(0..num)]
    }

    fn subdivide<T: VectorElement, R: VectorElement>(
        data: &Dataset<T>,
        quantizer: Option<&Arc<dyn IQuantizer>>,
        node: &KDTNode,
        indices: &mut [SizeType],
        first: SizeType,
        last: SizeType,
    ) -> SizeType {
        let mut i = first;
        let mut j = last;
        let split_dim = node.split_dim as usize;
        let mut v_holder: Vec<R> = if let Some(q) = quantizer {
            let elem_sz = std::mem::size_of::<R>().max(1);
            let n_elems = (q.reconstruct_size() + elem_sz - 1) / elem_sz;
            vec![R::zeroed(); n_elems.max(split_dim + 1)]
        } else {
            Vec::new()
        };

        while i <= j {
            let ind = indices[i as usize];
            let val = data
                .with_row(ind, |row| {
                    if let Some(q) = quantizer {
                        q.reconstruct_vector(
                            bytemuck::cast_slice(row),
                            bytemuck::cast_slice_mut(&mut v_holder),
                        );
                        v_holder[split_dim].to_f32()
                    } else {
                        row[split_dim].to_f32()
                    }
                })
                .unwrap_or(0.0);

            if val < node.split_value {
                i += 1;
            } else {
                indices.swap(i as usize, j as usize);
                j -= 1;
            }
        }
        if i == first || i == last + 1 {
            i = (first + last + 1) / 2;
        }
        i
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        (std::mem::size_of::<i32>()
            + std::mem::size_of::<SizeType>() * (self.tree_number.max(0) as usize)
            + std::mem::size_of::<SizeType>()
            + std::mem::size_of::<KDTNode>() * self.tree_roots.len()) as u64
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
        if self.is_old_version {
            let tree_num = reader.read_i32::<LittleEndian>()?;
            if tree_num < 0 {
                return Err(ErrorCode::FailedParseValue);
            }
            self.tree_number = tree_num;
            self.tree_start.clear();
            self.tree_roots.clear();
            let mut total_nodes: SizeType = 0;
            for _ in 0..tree_num {
                self.tree_start.push(total_nodes);
                let i_node_size = reader.read_i32::<LittleEndian>()?;
                if i_node_size < 0 {
                    return Err(ErrorCode::FailedParseValue);
                }
                for _ in 0..i_node_size {
                    let left = reader.read_i32::<LittleEndian>()? as SizeType;
                    let right = reader.read_i32::<LittleEndian>()? as SizeType;
                    let split_dim = reader.read_i16::<LittleEndian>()? as DimensionType;
                    let _pad = reader.read_i16::<LittleEndian>()?;
                    let split_value = reader.read_f32::<LittleEndian>()?;
                    self.tree_roots.push(KDTNode {
                        left: left + total_nodes,
                        right: right + total_nodes,
                        split_dim,
                        split_value,
                    });
                }
                total_nodes += i_node_size as SizeType;
            }
            return Ok(());
        }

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
        self.tree_roots.resize(node_size as usize, KDTNode::default());
        reader.read_exact(bytemuck::cast_slice_mut(&mut self.tree_roots))?;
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

    pub fn init_search_trees<T: VectorElement, Q: VectorElement, F>(
        &self,
        data: &Dataset<T>,
        query_target: &[Q],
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
            self.kdt_search(
                data,
                query_target,
                compute_dist,
                space,
                self.tree_start[i],
                0.0,
            );
        }
    }

    pub fn search_trees<T: VectorElement, Q: VectorElement, F>(
        &self,
        data: &Dataset<T>,
        query_target: &[Q],
        compute_dist: &F,
        space: &mut WorkSpace,
        limits: i32,
    ) where
        F: Fn(&[T]) -> f32,
    {
        while space.number_of_checked_leaves < limits {
            let Some(tcell) = space.spt_queue.pop() else {
                break;
            };
            self.kdt_search(
                data,
                query_target,
                compute_dist,
                space,
                tcell.node,
                tcell.distance,
            );
        }
    }

    fn kdt_search<T: VectorElement, Q: VectorElement, F>(
        &self,
        data: &Dataset<T>,
        query_target: &[Q],
        compute_dist: &F,
        space: &mut WorkSpace,
        mut node: SizeType,
        dist_bound: f32,
    ) where
        F: Fn(&[T]) -> f32,
    {
        while node >= 0 {
            let tnode = self.tree_roots[node as usize];
            let q_val = query_target
                .get(tnode.split_dim as usize)
                .map(|v| v.to_f32())
                .unwrap_or(0.0);
            let diff = q_val - tnode.split_value;
            let next_bound = dist_bound + diff * diff;
            let (best_child, other_child) = if diff < 0.0 {
                (tnode.left, tnode.right)
            } else {
                (tnode.right, tnode.left)
            };
            space
                .spt_queue
                .insert(NodeDistPair::new(other_child, next_bound));
            node = best_child;
        }

        let index = -node - 1;
        if index < 0 || index >= data.rows() {
            return;
        }
        if space.check_and_set(index) {
            return;
        }
        if let Some(dist) = data.with_row(index, compute_dist) {
            space.number_of_tree_checked_leaves += 1;
            space.number_of_checked_leaves += 1;
            space.ng_queue.insert(NodeDistPair::new(index, dist));
        }
    }
}
