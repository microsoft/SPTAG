use crate::Core::Common::dataset::Dataset;
use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Core::vector_index::AbortOperation;
use crate::Core::common_data_structure::{BasicResult, QueryResult, SizeType, MAX_DIST, MAX_SIZE};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crossbeam_queue::SegQueue;
use parking_lot::{Condvar, Mutex};
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::thread::JoinHandle;

#[inline]
fn write_size_type(writer: &mut dyn Write, val: SizeType) -> SptagResult<()> {
    #[cfg(not(feature = "large-vid"))]
    writer.write_i32::<LittleEndian>(val)?;
    #[cfg(feature = "large-vid")]
    writer.write_i64::<LittleEndian>(val)?;
    Ok(())
}

#[inline]
fn read_size_type(reader: &mut dyn Read) -> SptagResult<SizeType> {
    #[cfg(not(feature = "large-vid"))]
    let v = reader.read_i32::<LittleEndian>()?;
    #[cfg(feature = "large-vid")]
    let v = reader.read_i64::<LittleEndian>()?;
    Ok(v)
}

/// Search queue entry matching `SPTAG::NodeDistPair` (`SearchResult.h`),
/// with deterministic tie-breaking on `(distance, node)`.
#[derive(Debug, Clone, Copy)]
pub struct NodeDistPair {
    pub node: SizeType,
    pub distance: f32,
}

impl Default for NodeDistPair {
    fn default() -> Self {
        Self {
            node: -1,
            distance: MAX_DIST,
        }
    }
}

impl NodeDistPair {
    #[inline]
    pub const fn new(node: SizeType, distance: f32) -> Self {
        Self { node, distance }
    }
}

impl PartialEq for NodeDistPair {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits() && self.node == other.node
    }
}

impl Eq for NodeDistPair {}

impl PartialOrd for NodeDistPair {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NodeDistPair {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.node.cmp(&other.node))
    }
}

/// Graph edge matching `SPTAG::Edge` (`SearchResult.h`).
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

impl PartialEq for Edge {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
            && self.distance.to_bits() == other.distance.to_bits()
            && self.tonode == other.tonode
    }
}

impl Eq for Edge {}

impl PartialOrd for Edge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Edge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.node
            .cmp(&other.node)
            .then_with(|| self.distance.total_cmp(&other.distance))
            .then_with(|| self.tonode.cmp(&other.tonode))
    }
}

/// 1-based binary min-heap matching `SPTAG::COMMON::Heap<T>` (`Heap.h`).
///
/// - When constructed via `MinHeap::with_capacity(size)` or `resize(size)`, behaves as a
///   bounded capacity `size` min-heap matching C++ (`insert` evicts the largest element on
///   `lastlevel..=length` if `value` is smaller).
/// - When constructed via `MinHeap::new()` without `resize`, grows dynamically.
#[derive(Debug, Clone)]
pub struct MinHeap<T: Ord + Clone + Default> {
    heap: Vec<T>,
    max_len: Option<usize>,
    count: usize,
    last_level: usize,
}

pub type Heap<T> = MinHeap<T>;

impl<T: Ord + Clone + Default> Default for MinHeap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Clone + Default> MinHeap<T> {
    pub fn new() -> Self {
        Self {
            heap: vec![T::default()],
            max_len: None,
            count: 0,
            last_level: 0,
        }
    }

    pub fn with_capacity(size: usize) -> Self {
        let mut h = Self::new();
        h.resize(size);
        h
    }

    pub fn resize(&mut self, size: usize) {
        self.max_len = Some(size);
        self.heap.clear();
        self.heap.resize(size + 1, T::default());
        self.count = 0;
        self.last_level = if size == 0 {
            0
        } else {
            1usize << size.ilog2()
        };
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn capacity(&self) -> Option<usize> {
        self.max_len
    }

    pub fn clear(&mut self, size: usize) {
        let cur_cap = self.max_len.unwrap_or(0);
        if size > cur_cap || self.max_len.is_none() {
            self.resize(size);
        }
        self.count = 0;
    }

    pub fn clear_all(&mut self) {
        self.count = 0;
    }

    #[inline]
    pub fn top(&self) -> Option<&T> {
        if self.count == 0 {
            None
        } else {
            Some(&self.heap[1])
        }
    }

    pub fn insert(&mut self, value: T) {
        let loc = match self.max_len {
            Some(0) => return,
            Some(length) if self.count == length => {
                let mut maxi = self.last_level;
                for i in (self.last_level + 1)..=length {
                    if self.heap[maxi] < self.heap[i] {
                        maxi = i;
                    }
                }
                if value > self.heap[maxi] {
                    return;
                }
                maxi
            }
            Some(_) => {
                self.count += 1;
                self.count
            }
            None => {
                self.count += 1;
                if self.count >= self.heap.len() {
                    self.heap.push(T::default());
                }
                self.count
            }
        };

        let mut cur = loc;
        let mut par = cur >> 1;
        while par > 0 && value < self.heap[par] {
            self.heap[cur] = self.heap[par].clone();
            cur = par;
            par >>= 1;
        }
        self.heap[cur] = value;
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        let out = self.heap[1].clone();
        self.heap.swap(1, self.count);
        self.count -= 1;
        self.heapify();
        Some(out)
    }

    fn heapify(&mut self) {
        let mut parent = 1usize;
        let mut next = 2usize;
        while next < self.count {
            if self.heap[next] > self.heap[next + 1] {
                next += 1;
            }
            if self.heap[next] < self.heap[parent] {
                self.heap.swap(parent, next);
                parent = next;
                next <<= 1;
            } else {
                return;
            }
        }
        if next == self.count && self.heap[next] < self.heap[parent] {
            self.heap.swap(parent, next);
        }
    }
}

/// 1-based binary max-heap (`top()` returns the maximum element).
///
/// - When constructed via `MaxHeap::with_capacity(size)` or `resize(size)`, acts as a bounded
///   top-K tracker keeping the `size` smallest elements (`top()` is the worst/largest of top-K,
///   replaced whenever a strictly smaller `value < top()` is inserted).
/// - When constructed via `MaxHeap::new()`, acts as a growable max-heap.
#[derive(Debug, Clone)]
pub struct MaxHeap<T: Ord + Clone + Default> {
    heap: Vec<T>,
    max_len: Option<usize>,
    count: usize,
}

impl<T: Ord + Clone + Default> Default for MaxHeap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Clone + Default> MaxHeap<T> {
    pub fn new() -> Self {
        Self {
            heap: vec![T::default()],
            max_len: None,
            count: 0,
        }
    }

    pub fn with_capacity(size: usize) -> Self {
        let mut h = Self::new();
        h.resize(size);
        h
    }

    pub fn resize(&mut self, size: usize) {
        self.max_len = Some(size);
        self.heap.clear();
        self.heap.resize(size + 1, T::default());
        self.count = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn clear(&mut self, size: usize) {
        let cur_cap = self.max_len.unwrap_or(0);
        if size > cur_cap || self.max_len.is_none() {
            self.resize(size);
        }
        self.count = 0;
    }

    pub fn clear_all(&mut self) {
        self.count = 0;
    }

    #[inline]
    pub fn top(&self) -> Option<&T> {
        if self.count == 0 {
            None
        } else {
            Some(&self.heap[1])
        }
    }

    pub fn insert(&mut self, value: T) -> bool {
        match self.max_len {
            Some(0) => false,
            Some(limit) if self.count == limit => {
                if value < self.heap[1] {
                    self.heap[1] = value;
                    self.sift_down();
                    true
                } else {
                    false
                }
            }
            Some(_) => {
                self.count += 1;
                self.sift_up(self.count, value);
                true
            }
            None => {
                self.count += 1;
                if self.count >= self.heap.len() {
                    self.heap.push(T::default());
                }
                self.sift_up(self.count, value);
                true
            }
        }
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        let out = self.heap[1].clone();
        self.heap.swap(1, self.count);
        self.count -= 1;
        self.sift_down();
        Some(out)
    }

    fn sift_up(&mut self, mut cur: usize, value: T) {
        let mut par = cur >> 1;
        while par > 0 && value > self.heap[par] {
            self.heap[cur] = self.heap[par].clone();
            cur = par;
            par >>= 1;
        }
        self.heap[cur] = value;
    }

    fn sift_down(&mut self) {
        let mut parent = 1usize;
        let mut next = 2usize;
        while next < self.count {
            if self.heap[next] < self.heap[next + 1] {
                next += 1;
            }
            if self.heap[next] > self.heap[parent] {
                self.heap.swap(parent, next);
                parent = next;
                next <<= 1;
            } else {
                return;
            }
        }
        if next == self.count && self.heap[next] > self.heap[parent] {
            self.heap.swap(parent, next);
        }
    }
}

/// Top-K distance priority queue matching `SPTAG::COMMON::DistPriorityQueue` (`WorkSpace.h`).
#[derive(Debug, Clone, Default)]
pub struct DistPriorityQueue {
    size: usize,
    data: Vec<f32>,
    length: usize,
    count: usize,
}

impl DistPriorityQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_size(size: usize) -> Self {
        let mut q = Self::new();
        q.resize(size);
        q
    }

    pub fn resize(&mut self, size: usize) {
        let eff = size.max(1);
        self.size = eff;
        self.data.clear();
        self.data.resize(eff + 1, 0.0);
        self.data[1] = MAX_DIST;
        self.length = 1;
        self.count = eff;
    }

    pub fn clear(&mut self, count: usize) {
        let eff = count.max(1);
        if eff > self.size || self.data.len() <= eff {
            self.size = eff;
            self.data.resize(eff + 1, 0.0);
        }
        self.data[1] = MAX_DIST;
        self.length = 1;
        self.count = eff;
    }

    pub fn insert(&mut self, dist: f32) -> bool {
        if self.data.len() < 2 {
            self.resize(1);
        }
        if dist > self.data[1] {
            return false;
        }
        if self.length == self.count {
            self.data[1] = dist;
            let mut parent = 1usize;
            let mut next = 2usize;
            while next < self.length {
                if self.data[next] < self.data[next + 1] {
                    next += 1;
                }
                if self.data[next] > self.data[parent] {
                    self.data.swap(parent, next);
                    parent = next;
                    next <<= 1;
                } else {
                    break;
                }
            }
            if next == self.length && self.data[next] > self.data[parent] {
                self.data.swap(parent, next);
            }
        } else {
            self.length += 1;
            let mut next = self.length;
            let mut parent = next >> 1;
            while parent > 0 && dist > self.data[parent] {
                self.data[next] = self.data[parent];
                next = parent;
                parent >>= 1;
            }
            self.data[next] = dist;
        }
        true
    }

    #[inline]
    pub fn worst(&self) -> f32 {
        self.data.get(1).copied().unwrap_or(MAX_DIST)
    }
}

#[inline]
fn basic_result_less(lhs: &BasicResult, rhs: &BasicResult) -> bool {
    lhs.dist < rhs.dist || (lhs.dist == rhs.dist && lhs.vid < rhs.vid)
}

fn heapify_results(results: &mut [BasicResult], count: usize) {
    if count <= 1 {
        return;
    }
    let mut parent = 0usize;
    let mut next = 1usize;
    let max_idx = count - 1;
    while next < max_idx {
        if basic_result_less(&results[next], &results[next + 1]) {
            next += 1;
        }
        if basic_result_less(&results[parent], &results[next]) {
            results.swap(next, parent);
            parent = next;
            next = (parent << 1) + 1;
        } else {
            return;
        }
    }
    if next == max_idx && basic_result_less(&results[parent], &results[next]) {
        results.swap(parent, next);
    }
}

/// Inserts `(index, dist)` into `query` using the exact 0-based max-heap layout of
/// `SPTAG::COMMON::QueryResultSet::AddPoint` (`QueryResultSet.h`).
pub fn add_point_to_query_result(query: &mut QueryResult, index: SizeType, dist: f32) -> bool {
    if query.results.is_empty() {
        return false;
    }
    if dist < query.results[0].dist
        || (dist == query.results[0].dist && index < query.results[0].vid)
    {
        query.results[0].vid = index;
        query.results[0].dist = dist;
        let k = query.result_num.min(query.results.len());
        heapify_results(&mut query.results, k);
        return true;
    }
    false
}

/// Sorts `query.results[..result_num]` in ascending `(dist, vid)` order matching `QueryResultSet::SortResult`.
pub fn sort_query_result(query: &mut QueryResult) {
    let k = query.result_num.min(query.results.len());
    for i in (0..k).rev() {
        query.results.swap(0, i);
        heapify_results(&mut query.results, i);
    }
}

/// Standalone top-K collector matching `SPTAG::COMMON::QueryResultSet`.
#[derive(Debug, Clone)]
pub struct TopKResultSet {
    results: Vec<BasicResult>,
}

impl TopKResultSet {
    pub fn new(k: usize) -> Self {
        Self {
            results: vec![BasicResult::default(); k],
        }
    }

    #[inline]
    pub fn worst_dist(&self) -> f32 {
        self.results.first().map(|r| r.dist).unwrap_or(MAX_DIST)
    }

    pub fn add_point(&mut self, index: SizeType, dist: f32) -> bool {
        if self.results.is_empty() {
            return false;
        }
        if dist < self.results[0].dist
            || (dist == self.results[0].dist && index < self.results[0].vid)
        {
            self.results[0].vid = index;
            self.results[0].dist = dist;
            let k = self.results.len();
            heapify_results(&mut self.results, k);
            return true;
        }
        false
    }

    pub fn sort_result(&mut self) {
        let k = self.results.len();
        for i in (0..k).rev() {
            self.results.swap(0, i);
            heapify_results(&mut self.results, i);
        }
    }

    pub fn into_sorted_vec(mut self) -> Vec<BasicResult> {
        self.sort_result();
        self.results
    }
}

/// Two-tier open-addressed visited set matching `SPTAG::COMMON::OptHashPosVector` (`WorkSpace.h`),
/// enhanced with a 16-bit generation counter so `clear()` is O(1) until `u16::MAX` wraparound.
#[derive(Debug, Clone)]
pub struct OptHashPosVector {
    second_hash: bool,
    m_hash_exp: usize,
    pool_size: usize,
    hash_table: Vec<SizeType>,
    slot_gens: Vec<u16>,
    current_gen: u16,
}

impl Default for OptHashPosVector {
    fn default() -> Self {
        let mut v = Self {
            second_hash: false,
            m_hash_exp: 2,
            pool_size: 8191,
            hash_table: Vec::new(),
            slot_gens: Vec::new(),
            current_gen: 1,
        };
        let total = (v.pool_size + 1) * 2;
        v.hash_table.resize(total, 0);
        v.slot_gens.resize(total, 0);
        v
    }
}

impl OptHashPosVector {
    const MAX_LOOP: usize = 8;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_init(size: SizeType, hash_exp: usize) -> Self {
        let mut v = Self::new();
        v.init(size, hash_exp);
        v
    }

    #[inline]
    pub fn hash_func(idx: u64, pool_size: usize) -> usize {
        let mixed = idx
            .wrapping_mul(99991)
            .wrapping_add(idx.rotate_left(2))
            .wrapping_add(101);
        (mixed as usize) & pool_size
    }

    #[inline]
    pub fn hash_func2(index: usize, pool_size: usize, loop_idx: usize) -> usize {
        (index + loop_idx) & pool_size
    }

    pub fn init(&mut self, mut size: SizeType, exp: usize) {
        let mut ex = 0usize;
        while size > 0 {
            ex += 1;
            size >>= 1;
        }
        self.second_hash = false;
        self.m_hash_exp = exp;
        self.pool_size = (1usize << (ex + exp)) - 1;
        let total_slots = (self.pool_size + 1) * 2;
        self.hash_table.clear();
        self.hash_table.resize(total_slots, 0);
        self.slot_gens.clear();
        self.slot_gens.resize(total_slots, 0);
        self.current_gen = 1;
    }

    /// O(1) generation-bump clear (falls back to zeroing `slot_gens` only once every 65,535 clears).
    #[inline]
    pub fn clear(&mut self) {
        self.second_hash = false;
        if self.current_gen == u16::MAX {
            self.slot_gens.fill(0);
            self.current_gen = 1;
        } else {
            self.current_gen += 1;
        }
    }

    #[inline]
    pub fn hash_table_exponent(&self) -> usize {
        self.m_hash_exp
    }

    #[inline]
    pub fn pool_size(&self) -> usize {
        self.pool_size
    }

    #[inline]
    pub fn uses_second_block(&self) -> bool {
        self.second_hash
    }

    #[inline]
    pub fn generation(&self) -> u16 {
        self.current_gen
    }

    #[inline]
    pub fn max_check(&self) -> usize {
        let bits = (self.pool_size + 1).ilog2() as usize;
        1usize << bits.saturating_sub(self.m_hash_exp)
    }

    /// Marks `idx` as visited and returns **`true` if `idx` was ALREADY visited**
    /// or **`false` on first visit**, matching `OptHashPosVector::CheckAndSet` in `WorkSpace.h`!
    #[inline]
    pub fn check_and_set(&mut self, idx: SizeType) -> bool {
        let stored_val = idx + 1;
        self.check_and_set_inner(true, stored_val) == 0
    }

    pub fn double_size(&mut self) {
        let old_pool_size = self.pool_size;
        let old_gen = self.current_gen;
        let old_total = (old_pool_size + 1) * 2;
        let live_entries: Vec<SizeType> = (0..old_total)
            .filter_map(|i| {
                if self.slot_gens[i] == old_gen && self.hash_table[i] != 0 {
                    Some(self.hash_table[i])
                } else {
                    None
                }
            })
            .collect();

        let new_pool_size = ((old_pool_size + 1) << 1) - 1;
        let new_total = (new_pool_size + 1) * 2;
        self.m_hash_exp += 1;
        self.pool_size = new_pool_size;
        self.second_hash = false;
        self.hash_table.clear();
        self.hash_table.resize(new_total, 0);
        self.slot_gens.clear();
        self.slot_gens.resize(new_total, 0);
        self.current_gen = 1;

        for val in live_entries {
            let _ = self.check_and_set_inner(true, val);
        }
    }

    fn check_and_set_inner(&mut self, is_first_table: bool, stored_val: SizeType) -> i32 {
        let pool_size = self.pool_size;
        let base_offset = if is_first_table { 0 } else { pool_size + 1 };
        let gen = self.current_gen;

        let mut index = Self::hash_func(stored_val as u64, pool_size);
        for loop_idx in 0..Self::MAX_LOOP {
            let slot = base_offset + index;
            if self.slot_gens[slot] != gen {
                self.slot_gens[slot] = gen;
                self.hash_table[slot] = stored_val;
                return 1;
            }
            if self.hash_table[slot] == stored_val {
                return 0;
            }
            index = Self::hash_func2(index, pool_size, loop_idx);
        }

        if is_first_table {
            self.second_hash = true;
            return self.check_and_set_inner(false, stored_val);
        }

        self.double_size();
        self.check_and_set_inner(true, stored_val)
    }
}

/// Per-query search scratchpad matching `SPTAG::COMMON::WorkSpace` (`WorkSpace.h`).
#[derive(Clone)]
pub struct WorkSpace {
    pub node_check_status: OptHashPosVector,
    pub num_of_continuous_no_better_propagation: i32,
    pub continuous_limit: i32,
    pub number_of_tree_checked_leaves: i32,
    pub number_of_checked_leaves: i32,
    pub max_check: i32,
    pub relaxed_mono: bool,
    pub ng_queue: MinHeap<NodeDistPair>,
    pub spt_queue: MinHeap<NodeDistPair>,
    pub curr_bspt_queue: MinHeap<NodeDistPair>,
    pub next_bspt_queue: MinHeap<NodeDistPair>,
    pub results: DistPriorityQueue,
}

impl Default for WorkSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkSpace {
    pub fn new() -> Self {
        Self {
            node_check_status: OptHashPosVector::new(),
            num_of_continuous_no_better_propagation: 0,
            continuous_limit: 128,
            number_of_tree_checked_leaves: 0,
            number_of_checked_leaves: 0,
            max_check: 8192,
            relaxed_mono: false,
            ng_queue: MinHeap::new(),
            spt_queue: MinHeap::new(),
            curr_bspt_queue: MinHeap::new(),
            next_bspt_queue: MinHeap::new(),
            results: DistPriorityQueue::new(),
        }
    }

    pub fn with_config(max_check: i32, hash_exp: usize) -> Self {
        let mut ws = Self::new();
        ws.initialize(max_check, hash_exp);
        ws
    }

    pub fn initialize(&mut self, max_check: i32, hash_exp: usize) {
        let mc = max_check.max(1) as usize;
        self.node_check_status.init(max_check.max(1) as SizeType, hash_exp);
        self.spt_queue.resize(mc * 10);
        self.ng_queue.resize(mc * 30);
        self.results.resize((mc / 16).max(1));

        self.num_of_continuous_no_better_propagation = 0;
        self.number_of_tree_checked_leaves = 0;
        self.number_of_checked_leaves = 0;
        self.max_check = max_check;
        self.relaxed_mono = false;
    }

    pub fn reset(&mut self, max_check: i32, result_num: usize) {
        let mc = max_check.max(1) as usize;
        self.node_check_status.clear();
        self.spt_queue.clear(mc * 10);
        self.ng_queue.clear(mc * 30);
        self.results.clear((mc / 16).max(result_num).max(1));

        self.num_of_continuous_no_better_propagation = 0;
        self.number_of_tree_checked_leaves = 0;
        self.number_of_checked_leaves = 0;
        self.max_check = max_check;
        self.relaxed_mono = false;
    }

    pub fn reset_result(&mut self, max_check: i32, result_num: usize) {
        let mc = max_check.max(1) as usize;
        self.results.clear((mc / 16).max(result_num).max(1));
        self.num_of_continuous_no_better_propagation = 0;
        self.number_of_tree_checked_leaves = 0;
        self.number_of_checked_leaves = 0;
    }

    #[inline]
    pub fn check_and_set(&mut self, idx: SizeType) -> bool {
        self.node_check_status.check_and_set(idx)
    }

    #[inline]
    pub fn hash_table_exponent(&self) -> usize {
        self.node_check_status.hash_table_exponent()
    }
}

/// Lock-free object pool matching `SPTAG::COMMON::WorkSpacePool<T>` (`WorkSpacePool.h`),
/// backed by `crossbeam_queue::SegQueue`.
pub struct WorkSpacePool<T = WorkSpace> {
    queue: SegQueue<T>,
    factory: Box<dyn Fn() -> T + Send + Sync>,
}

impl WorkSpacePool<WorkSpace> {
    pub fn new_workspace_pool(initial_size: usize, max_check: i32, hash_exp: usize) -> Self {
        Self::with_factory(initial_size, move || WorkSpace::with_config(max_check, hash_exp))
    }
}

impl<T> WorkSpacePool<T> {
    pub fn with_factory(initial_size: usize, factory: impl Fn() -> T + Send + Sync + 'static) -> Self {
        let queue = SegQueue::new();
        for _ in 0..initial_size {
            queue.push(factory());
        }
        Self {
            queue,
            factory: Box::new(factory),
        }
    }

    /// Rents an instance from the pool, allocating a fresh one via `factory` if empty.
    #[inline]
    pub fn rent(&self) -> T {
        self.queue.pop().unwrap_or_else(|| (self.factory)())
    }

    /// Attempts to pop a pooled workspace without calling `factory` when empty.
    #[inline]
    pub fn try_rent(&self) -> Option<T> {
        self.queue.pop()
    }

    /// Returns a rented workspace back to the lock-free pool (`WorkSpacePool::Return`).
    #[inline]
    pub fn return_workspace(&self, ws: T) {
        self.queue.push(ws);
    }

    #[inline]
    pub fn available(&self) -> usize {
        self.queue.len()
    }
}

impl<T: Clone + Send + Sync + 'static> WorkSpacePool<T> {
    pub fn from_prototype(initial_size: usize, prototype: T) -> Self {
        Self::with_factory(initial_size, move || prototype.clone())
    }
}

/// Behavior when an out-of-range ID is queried on `LabelSet` (`LabelSet.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InvalidIDBehavior {
    #[default]
    Passthrough,
    AlwaysContains,
    AlwaysNotContains,
}

/// Deleted/labeled vector bitmap matching `SPTAG::COMMON::LabelSet` (`LabelSet.h`).
///
/// Binary layout: `[deleted: SizeType (LE)][Dataset<i8> binary payload]`.
pub struct LabelSet {
    inserted: AtomicI64,
    data: Dataset<i8>,
    invalid_behavior: Mutex<InvalidIDBehavior>,
}

impl Default for LabelSet {
    fn default() -> Self {
        Self::new()
    }
}

impl LabelSet {
    pub fn new() -> Self {
        let data = Dataset::new();
        data.set_name("DeleteID");
        data.set_default_byte(0xff); // -1i8
        Self {
            inserted: AtomicI64::new(0),
            data,
            invalid_behavior: Mutex::new(InvalidIDBehavior::Passthrough),
        }
    }

    pub fn initialize(
        &self,
        size: SizeType,
        block_size: SizeType,
        capacity: SizeType,
        invalid_behavior: InvalidIDBehavior,
    ) {
        *self.invalid_behavior.lock() = invalid_behavior;
        self.inserted.store(0, AtomicOrdering::SeqCst);
        self.data.initialize(size, 1, block_size, capacity, None);
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.inserted.load(AtomicOrdering::SeqCst).max(0) as usize
    }

    #[inline]
    pub fn rows(&self) -> SizeType {
        self.data.rows()
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        self.data.buffer_size() + (std::mem::size_of::<SizeType>() as u64)
    }

    fn out_of_range_result(&self) -> bool {
        match *self.invalid_behavior.lock() {
            InvalidIDBehavior::AlwaysContains => true,
            InvalidIDBehavior::AlwaysNotContains | InvalidIDBehavior::Passthrough => false,
        }
    }

    pub fn contains(&self, key: SizeType) -> bool {
        if key < 0 || key >= self.rows() {
            return self.out_of_range_result();
        }
        self.data
            .get_elem(key, 0)
            .map(|v| v == 1)
            .unwrap_or_else(|| self.out_of_range_result())
    }

    pub fn insert(&self, key: SizeType) -> bool {
        if key < 0 || key >= self.rows() {
            return self.out_of_range_result();
        }
        self.data
            .with_row_mut(key, |r| {
                let old = r[0];
                r[0] = 1;
                if old == 1 {
                    false
                } else {
                    self.inserted.fetch_add(1, AtomicOrdering::SeqCst);
                    true
                }
            })
            .unwrap_or_else(|| self.out_of_range_result())
    }

    pub fn reset(&self, key: SizeType) -> bool {
        if key < 0 || key >= self.rows() {
            return self.out_of_range_result();
        }
        self.data
            .with_row_mut(key, |r| {
                let old = r[0];
                r[0] = -1;
                if old == -1 {
                    false
                } else {
                    self.inserted.fetch_sub(1, AtomicOrdering::SeqCst);
                    true
                }
            })
            .unwrap_or_else(|| self.out_of_range_result())
    }

    pub fn add_batch(&self, num: SizeType) -> SptagResult<SizeType> {
        self.data.add_batch(num, None)
    }

    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let deleted = self.inserted.load(AtomicOrdering::SeqCst) as SizeType;
        write_size_type(writer, deleted)?;
        self.data.save_to_writer(writer)
    }

    pub fn save_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_from_reader(
        &self,
        reader: &mut dyn Read,
        block_size: SizeType,
        capacity: SizeType,
        invalid_behavior: InvalidIDBehavior,
    ) -> SptagResult<()> {
        *self.invalid_behavior.lock() = invalid_behavior;
        let deleted = read_size_type(reader)?;
        self.inserted.store(deleted as i64, AtomicOrdering::SeqCst);
        self.data.load_from_reader(reader, block_size, capacity)
    }

    pub fn load_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
        invalid_behavior: InvalidIDBehavior,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_from_reader(&mut reader, block_size, capacity, invalid_behavior)
    }
}

/// Per-head posting list size tracker matching `SPTAG::COMMON::PostingSizeRecord` (`PostingSizeRecord.h`).
///
/// Binary layout matches `Dataset<i32>`: `[R: SizeType (LE)][C: DimensionType = 1 (LE)][R * i32 (LE)]`.
pub struct PostingSizeRecord {
    data: Dataset<i32>,
}

impl Default for PostingSizeRecord {
    fn default() -> Self {
        Self::new()
    }
}

impl PostingSizeRecord {
    pub fn new() -> Self {
        let data = Dataset::new();
        data.set_name("PostingSizeRecord");
        data.set_default_byte(0);
        Self { data }
    }

    pub fn initialize(&self, size: SizeType, block_size: SizeType, capacity: SizeType) {
        self.data.initialize(size, 1, block_size, capacity, None);
    }

    #[inline]
    pub fn get_size(&self, head_id: SizeType) -> Option<i32> {
        self.data.get_elem(head_id, 0)
    }

    pub fn update_size(&self, head_id: SizeType, new_size: i32) -> bool {
        self.data
            .with_row_mut(head_id, |r| {
                r[0] = new_size;
                true
            })
            .unwrap_or(false)
    }

    pub fn inc_size(&self, head_id: SizeType, append_num: i32) -> Option<i32> {
        self.data.with_row_mut(head_id, |r| {
            r[0] = r[0].saturating_add(append_num);
            r[0]
        })
    }

    #[inline]
    pub fn get_posting_num(&self) -> SizeType {
        self.data.rows()
    }

    pub fn add_batch(&self, num: SizeType) -> SptagResult<SizeType> {
        self.data.add_batch(num, None)
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        self.data.buffer_size() + (std::mem::size_of::<SizeType>() as u64)
    }

    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        self.data.save_to_writer(writer)
    }

    pub fn save_to_file(&self, path: &Path) -> SptagResult<()> {
        self.data.save_to_file(path)
    }

    pub fn load_from_reader(
        &self,
        reader: &mut dyn Read,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        self.data.load_from_reader(reader, block_size, capacity)
    }

    pub fn load_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        self.data.load_from_file(path, block_size, capacity)
    }
}

/// Atomic abort flag matching `SPTAG::Helper::ThreadPool::Abort`.
#[derive(Debug, Default)]
pub struct ThreadAbort {
    stopped: AtomicBool,
}

impl ThreadAbort {
    pub const fn new(initial: bool) -> Self {
        Self {
            stopped: AtomicBool::new(initial),
        }
    }

    #[inline]
    pub fn set_abort(&self, status: bool) {
        self.stopped.store(status, AtomicOrdering::SeqCst);
    }
}

impl AbortOperation for ThreadAbort {
    #[inline]
    fn should_abort(&self) -> bool {
        self.stopped.load(AtomicOrdering::SeqCst)
    }
}

/// Executable background task matching `SPTAG::Helper::ThreadPool::Job`.
pub trait Job: Send + 'static {
    fn exec(self: Box<Self>, abort: &dyn AbortOperation);
}

impl<F> Job for F
where
    F: FnOnce(&dyn AbortOperation) + Send + 'static,
{
    fn exec(self: Box<Self>, abort: &dyn AbortOperation) {
        (*self)(abort);
    }
}

struct PoolShared {
    queue: Mutex<VecDeque<Box<dyn Job>>>,
    cond: Condvar,
    done_cond: Condvar,
    running_jobs: AtomicU32,
    shutting_down: AtomicBool,
    abort: ThreadAbort,
}

/// Background worker pool matching `SPTAG::Helper::ThreadPool` (`ThreadPool.h`).
pub struct JobThreadPool {
    shared: Arc<PoolShared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Default for JobThreadPool {
    fn default() -> Self {
        Self::uninitialized()
    }
}

impl JobThreadPool {
    pub fn uninitialized() -> Self {
        Self {
            shared: Arc::new(PoolShared {
                queue: Mutex::new(VecDeque::new()),
                cond: Condvar::new(),
                done_cond: Condvar::new(),
                running_jobs: AtomicU32::new(0),
                shutting_down: AtomicBool::new(false),
                abort: ThreadAbort::new(true),
            }),
            threads: Mutex::new(Vec::new()),
        }
    }

    pub fn new(num_threads: usize) -> Self {
        let pool = Self::uninitialized();
        pool.init(num_threads);
        pool
    }

    pub fn init(&self, num_threads: usize) {
        self.shutdown();
        self.shared
            .shutting_down
            .store(false, AtomicOrdering::SeqCst);
        self.shared.abort.set_abort(false);

        let count = num_threads.max(1);
        let mut handles = self.threads.lock();
        handles.reserve(count);

        for _ in 0..count {
            let shared = Arc::clone(&self.shared);
            handles.push(std::thread::spawn(move || loop {
                let job_opt = {
                    let mut q = shared.queue.lock();
                    while q.is_empty()
                        && !shared.shutting_down.load(AtomicOrdering::SeqCst)
                        && !shared.abort.should_abort()
                    {
                        shared.cond.wait(&mut q);
                    }
                    if shared.abort.should_abort() {
                        None
                    } else if let Some(j) = q.pop_front() {
                        shared.running_jobs.fetch_add(1, AtomicOrdering::SeqCst);
                        Some(j)
                    } else {
                        None
                    }
                };

                let Some(job) = job_opt else {
                    break;
                };

                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    job.exec(&shared.abort);
                }));

                {
                    let q = shared.queue.lock();
                    let prev = shared.running_jobs.fetch_sub(1, AtomicOrdering::SeqCst);
                    if prev == 1 && (q.is_empty() || shared.abort.should_abort()) {
                        shared.done_cond.notify_all();
                    }
                }
            }));
        }
    }

    /// Appends a job closure to the back of the queue (`ThreadPool::add`).
    pub fn push_job(&self, f: impl FnOnce(&dyn AbortOperation) + Send + 'static) {
        self.add_job(f);
    }

    /// Pushes a high-priority job closure to the front of the queue (`ThreadPool::addfront`).
    pub fn push_job_front(&self, f: impl FnOnce(&dyn AbortOperation) + Send + 'static) {
        self.add_job_front(f);
    }

    /// Appends any `Job` implementor to the back of the queue.
    pub fn add_job(&self, job: impl Job) {
        {
            let mut q = self.shared.queue.lock();
            if self.shared.shutting_down.load(AtomicOrdering::SeqCst) {
                return;
            }
            q.push_back(Box::new(job));
        }
        self.shared.cond.notify_one();
    }

    /// Pushes any `Job` implementor to the front of the queue.
    pub fn add_job_front(&self, job: impl Job) {
        {
            let mut q = self.shared.queue.lock();
            if self.shared.shutting_down.load(AtomicOrdering::SeqCst) {
                return;
            }
            q.push_front(Box::new(job));
        }
        self.shared.cond.notify_one();
    }

    /// Convenience helper to enqueue a parameterless closure.
    pub fn spawn(&self, f: impl FnOnce() + Send + 'static) {
        self.push_job(move |_abort: &dyn AbortOperation| f());
    }

    /// Pending queued job count (`ThreadPool::jobsize`).
    #[inline]
    pub fn job_count(&self) -> usize {
        self.shared.queue.lock().len()
    }

    /// Number of currently executing jobs (`ThreadPool::runningJobs`).
    #[inline]
    pub fn running_jobs(&self) -> u32 {
        self.shared.running_jobs.load(AtomicOrdering::SeqCst)
    }

    /// True when both queued and running job counts are zero (`ThreadPool::allClear`).
    #[inline]
    pub fn all_clear(&self) -> bool {
        let q = self.shared.queue.lock();
        q.is_empty() && self.shared.running_jobs.load(AtomicOrdering::SeqCst) == 0
    }

    /// Blocks until all queued and running jobs complete.
    pub fn wait_all_clear(&self) {
        let mut q = self.shared.queue.lock();
        while !q.is_empty() && !self.shared.abort.should_abort() {
            self.shared.done_cond.wait(&mut q);
        }
        while self.shared.running_jobs.load(AtomicOrdering::SeqCst) > 0 {
            self.shared.done_cond.wait(&mut q);
        }
    }

    /// Signals immediate abort to queued and in-flight jobs.
    pub fn abort(&self) {
        self.shared.abort.set_abort(true);
        self.shared
            .shutting_down
            .store(true, AtomicOrdering::SeqCst);
        self.shared.cond.notify_all();
        self.shared.done_cond.notify_all();
    }

    /// Gracefully drains remaining queued jobs (unless `abort()` was called) and joins all workers.
    pub fn shutdown(&self) {
        self.shared
            .shutting_down
            .store(true, AtomicOrdering::SeqCst);
        self.shared.cond.notify_all();

        let mut handles = self.threads.lock();
        for h in handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for JobThreadPool {
    fn drop(&mut self) {
        self.abort();
        self.shutdown();
    }
}
