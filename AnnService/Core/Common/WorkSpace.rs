use crossbeam_queue::SegQueue;
use crate::Core::{BasicResult, IQuantizer, QueryResult, SizeType, VectorElement, MAX_DIST};
use std::sync::Arc;

/// Exact counterpart to `SPTAG::NodeDistPair`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeDistPair {
    pub node: SizeType,
    pub distance: f32,
}

impl Default for NodeDistPair {
    #[inline]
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

impl PartialOrd for NodeDistPair {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}

/// 1-based bounded min-heap matching `SPTAG::COMMON::Heap<T>`.
/// Preserves exact C++ `Top()` sentinel behavior (`heap[0] == T::default()` when empty)
/// and leaf-level eviction when `count == length`.
#[derive(Debug, Clone)]
pub struct Heap<T: Default + Copy + PartialOrd> {
    heap: Vec<T>,
    length: usize,
    count: usize,
    lastlevel: usize,
}

impl<T: Default + Copy + PartialOrd> Default for Heap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Default + Copy + PartialOrd> Heap<T> {
    pub fn new() -> Self {
        Self {
            heap: vec![T::default()],
            length: 0,
            count: 0,
            lastlevel: 0,
        }
    }

    pub fn with_capacity(size: usize) -> Self {
        let mut h = Self::new();
        h.resize(size);
        h
    }

    pub fn resize(&mut self, size: usize) {
        let sz = size.max(1);
        self.length = sz;
        self.heap.clear();
        self.heap.resize(sz + 1, T::default());
        self.count = 0;
        self.lastlevel = 1usize << ((sz as f32).log2().floor() as usize);
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn clear(&mut self, size: usize) {
        if size > self.length || self.length == 0 {
            self.resize(size.max(1));
        } else {
            self.heap[0] = T::default();
            self.count = 0;
        }
    }

    #[inline]
    pub fn top(&self) -> &T {
        let idx = usize::from(self.count != 0);
        unsafe { self.heap.get_unchecked(idx) }
    }

    #[inline]
    pub fn top_mut(&mut self) -> &mut T {
        let idx = usize::from(self.count != 0);
        unsafe { self.heap.get_unchecked_mut(idx) }
    }

    #[inline]
    pub fn insert(&mut self, value: T) {
        if self.length == 0 {
            self.resize(16);
        }
        unsafe {
            let h = self.heap.as_mut_ptr();
            let mut loc: usize;
            if self.count == self.length {
                let mut maxi = self.lastlevel;
                let mut i = self.lastlevel + 1;
                let len = self.length;
                while i <= len {
                    if *h.add(maxi) < *h.add(i) {
                        maxi = i;
                    }
                    i += 1;
                }
                if value > *h.add(maxi) {
                    return;
                }
                loc = maxi;
            } else {
                self.count += 1;
                loc = self.count;
            }

            let mut par = loc >> 1;
            while par > 0 && value < *h.add(par) {
                *h.add(loc) = *h.add(par);
                loc = par;
                par >>= 1;
            }
            *h.add(loc) = value;
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        unsafe {
            let h = self.heap.as_mut_ptr();
            let out = *h.add(1);
            *h.add(1) = *h.add(self.count);
            self.count -= 1;
            self.heapify();
            Some(out)
        }
    }

    #[inline]
    fn heapify(&mut self) {
        let cnt = self.count;
        if cnt <= 1 {
            return;
        }
        unsafe {
            let h = self.heap.as_mut_ptr();
            let mut parent = 1usize;
            let mut next = 2usize;
            while next < cnt {
                if *h.add(next) > *h.add(next + 1) {
                    next += 1;
                }
                if *h.add(next) < *h.add(parent) {
                    std::ptr::swap(h.add(parent), h.add(next));
                    parent = next;
                    next <<= 1;
                } else {
                    return;
                }
            }
            if next == cnt && *h.add(next) < *h.add(parent) {
                std::ptr::swap(h.add(parent), h.add(next));
            }
        }
    }
}

/// Bounded max-heap of top distances matching `SPTAG::COMMON::DistPriorityQueue`.
#[derive(Debug, Clone)]
pub struct DistPriorityQueue {
    size: usize,
    data: Vec<f32>,
    length: usize,
    count: usize,
}

impl Default for DistPriorityQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl DistPriorityQueue {
    pub fn new() -> Self {
        Self {
            size: 0,
            data: vec![MAX_DIST, MAX_DIST],
            length: 1,
            count: 0,
        }
    }

    pub fn resize(&mut self, size: usize) {
        let sz = size.max(1);
        self.size = sz;
        self.data.clear();
        self.data.resize(sz + 1, MAX_DIST);
        self.data[1] = MAX_DIST;
        self.length = 1;
        self.count = sz;
    }

    pub fn clear(&mut self, count: usize) {
        let cnt = count.max(1);
        if cnt > self.size {
            self.size = cnt;
            self.data.resize(cnt + 1, MAX_DIST);
        }
        self.data[1] = MAX_DIST;
        self.length = 1;
        self.count = cnt;
    }

    #[inline]
    pub fn insert(&mut self, dist: f32) -> bool {
        unsafe {
            let d = self.data.as_mut_ptr();
            if dist > *d.add(1) {
                return false;
            }
            if self.length == self.count {
                *d.add(1) = dist;
                let len = self.length;
                let mut parent = 1usize;
                let mut next = 2usize;
                while next < len {
                    if *d.add(next) < *d.add(next + 1) {
                        next += 1;
                    }
                    if *d.add(next) > *d.add(parent) {
                        std::ptr::swap(d.add(parent), d.add(next));
                        parent = next;
                        next <<= 1;
                    } else {
                        return true;
                    }
                }
                if next == len && *d.add(next) > *d.add(parent) {
                    std::ptr::swap(d.add(parent), d.add(next));
                }
            } else {
                self.length += 1;
                let mut next = self.length;
                let mut parent = next >> 1;
                while parent > 0 && dist > *d.add(parent) {
                    *d.add(next) = *d.add(parent);
                    next = parent;
                    parent >>= 1;
                }
                *d.add(next) = dist;
            }
            true
        }
    }

    #[inline]
    pub fn worst(&self) -> f32 {
        unsafe { *self.data.get_unchecked(1) }
    }
}

#[cfg(feature = "large-vid")]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct HashSlot {
    val: SizeType,
    epoch: u32,
    _pad: u32,
}

/// 2-block open-addressing candidate deduplication hash table matching `SPTAG::COMMON::OptHashPosVector`.
/// Co-locates `epoch` (`u32`) and `idx` (`SizeType`) in a single cache-line-local word/slot
/// and advises Linux THP (`MADV_HUGEPAGE`) on multi-megabyte tables so random probes take at most
/// 1 cache miss and 0 `4 KiB` STLB page-table walks.
#[derive(Debug, Clone)]
pub struct OptHashPosVector {
    second_hash: bool,
    exp: i32,
    pool_size: u64,
    epoch: u32,
    #[cfg(not(feature = "large-vid"))]
    entries: Vec<u64>,
    #[cfg(feature = "large-vid")]
    entries: Vec<HashSlot>,
}

impl Default for OptHashPosVector {
    fn default() -> Self {
        Self::new()
    }
}

impl OptHashPosVector {
    const MAX_LOOP: usize = 8;

    pub fn new() -> Self {
        let mut s = Self {
            second_hash: false,
            exp: 2,
            pool_size: 8191,
            epoch: 1,
            entries: Vec::new(),
        };
        s.init(2048, 2);
        s
    }

    #[inline]
    pub fn hash_func(idx: u64, pool_size: u64) -> u64 {
        (idx.wrapping_mul(99991)
            .wrapping_add(idx.rotate_left(2))
            .wrapping_add(101))
            & pool_size
    }

    #[inline]
    fn hash_func2(idx: u64, pool_size: u64, loop_idx: usize) -> u64 {
        (idx.wrapping_add(loop_idx as u64)) & pool_size
    }

    pub fn init(&mut self, mut size: SizeType, exp: i32) {
        let mut ex = 0u32;
        while size != 0 {
            ex += 1;
            size >>= 1;
        }
        let shift = (ex as i32 + exp).max(3) as u32;
        self.second_hash = false;
        self.exp = exp;
        self.pool_size = (1u64 << shift) - 1;
        let total = ((self.pool_size + 1) as usize) * 2;
        #[cfg(not(feature = "large-vid"))]
        {
            let new_entries = vec![0u64; total];
            crate::Core::Common::dataset::advise_hugepage_bytes(bytemuck::cast_slice(&new_entries));
            self.entries = new_entries;
        }
        #[cfg(feature = "large-vid")]
        {
            let new_entries = vec![HashSlot::default(); total];
            let byte_slice = unsafe {
                std::slice::from_raw_parts(
                    new_entries.as_ptr() as *const u8,
                    new_entries.len() * std::mem::size_of::<HashSlot>(),
                )
            };
            crate::Core::Common::dataset::advise_hugepage_bytes(byte_slice);
            self.entries = new_entries;
        }
        self.epoch = 1;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.second_hash = false;
        if self.epoch == u32::MAX {
            #[cfg(not(feature = "large-vid"))]
            self.entries.fill(0);
            #[cfg(feature = "large-vid")]
            self.entries.fill(HashSlot::default());
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    #[inline]
    pub fn hash_table_exponent(&self) -> i32 {
        self.exp
    }

    #[inline]
    pub fn pool_size(&self) -> u64 {
        self.pool_size
    }

    #[inline]
    pub fn uses_second_block(&self) -> bool {
        self.second_hash
    }

    #[inline]
    pub fn bucket(&self, id: SizeType) -> u64 {
        Self::hash_func((id + 1) as u64, self.pool_size)
    }

    #[inline]
    pub fn max_check(&self) -> i32 {
        let bits = ((self.pool_size + 1) as f64).log2() as i32 - self.exp;
        1i32 << bits.max(0)
    }

    /// Returns `true` if `idx` was ALREADY present, or `false` if newly inserted.
    #[inline]
    pub fn check_and_set(&mut self, idx: SizeType) -> bool {
        self.check_and_set_inner(true, idx + 1) == 0
    }

    fn double_size(&mut self) {
        let new_pool_size = ((self.pool_size + 1) << 1) - 1;
        let new_total = ((new_pool_size + 1) as usize) * 2;
        let old_epoch = self.epoch;
        #[cfg(not(feature = "large-vid"))]
        let old_entries = {
            let new_entries = vec![0u64; new_total];
            crate::Core::Common::dataset::advise_hugepage_bytes(bytemuck::cast_slice(&new_entries));
            std::mem::replace(&mut self.entries, new_entries)
        };
        #[cfg(feature = "large-vid")]
        let old_entries = {
            let new_entries = vec![HashSlot::default(); new_total];
            let byte_slice = unsafe {
                std::slice::from_raw_parts(
                    new_entries.as_ptr() as *const u8,
                    new_entries.len() * std::mem::size_of::<HashSlot>(),
                )
            };
            crate::Core::Common::dataset::advise_hugepage_bytes(byte_slice);
            std::mem::replace(&mut self.entries, new_entries)
        };
        self.second_hash = false;
        self.exp += 1;
        self.pool_size = new_pool_size;
        self.epoch = 1;
        #[cfg(not(feature = "large-vid"))]
        for raw in old_entries {
            let ep = (raw >> 32) as u32;
            let val = (raw as u32) as SizeType;
            if ep == old_epoch && val != 0 {
                self.check_and_set_inner(true, val);
            }
        }
        #[cfg(feature = "large-vid")]
        for slot in old_entries {
            if slot.epoch == old_epoch && slot.val != 0 {
                self.check_and_set_inner(true, slot.val);
            }
        }
    }

    #[inline]
    fn check_and_set_inner(&mut self, is_first_table: bool, idx: SizeType) -> i32 {
        let mask = self.pool_size;
        let offset = if is_first_table {
            0usize
        } else {
            (mask + 1) as usize
        };
        let cur_epoch = self.epoch;
        let mut index = Self::hash_func(idx as u64, mask);
        #[cfg(not(feature = "large-vid"))]
        unsafe {
            let epoch_u64 = cur_epoch as u64;
            let packed_target = (epoch_u64 << 32) | (idx as u32 as u64);
            let tbl = self.entries.as_mut_ptr();
            for loop_idx in 0..Self::MAX_LOOP {
                let slot_ptr = tbl.add(offset + (index as usize));
                let raw = *slot_ptr;
                if raw == packed_target {
                    return 0;
                }
                if (raw >> 32) != epoch_u64 {
                    *slot_ptr = packed_target;
                    return 1;
                }
                index = Self::hash_func2(index, mask, loop_idx);
            }
        }
        #[cfg(feature = "large-vid")]
        unsafe {
            let tbl = self.entries.as_mut_ptr();
            for loop_idx in 0..Self::MAX_LOOP {
                let slot_ptr = tbl.add(offset + (index as usize));
                if (*slot_ptr).epoch != cur_epoch {
                    (*slot_ptr).epoch = cur_epoch;
                    (*slot_ptr).val = idx;
                    return 1;
                }
                if (*slot_ptr).val == idx {
                    return 0;
                }
                index = Self::hash_func2(index, mask, loop_idx);
            }
        }

        if is_first_table {
            self.second_hash = true;
            return self.check_and_set_inner(false, idx);
        }

        self.double_size();
        self.check_and_set_inner(true, idx)
    }
}

pub type FilterFn = Arc<dyn Fn(&[u8]) -> bool + Send + Sync>;

/// Per-query search state matching `SPTAG::COMMON::WorkSpace`.
pub struct WorkSpace {
    pub node_check_status: OptHashPosVector,
    pub num_of_continuous_no_better_propagation: i32,
    pub continuous_limit: i32,
    pub number_of_tree_checked_leaves: i32,
    pub number_of_checked_leaves: i32,
    pub max_check: i32,
    pub relaxed_mono: bool,
    pub ng_queue: Heap<NodeDistPair>,
    pub spt_queue: Heap<NodeDistPair>,
    pub curr_bspt_queue: Heap<NodeDistPair>,
    pub next_bspt_queue: Heap<NodeDistPair>,
    pub results: DistPriorityQueue,
    pub filter_func: Option<FilterFn>,
}

impl Default for WorkSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkSpace {
    pub fn new() -> Self {
        let mut ws = Self {
            node_check_status: OptHashPosVector::new(),
            num_of_continuous_no_better_propagation: 0,
            continuous_limit: 128,
            number_of_tree_checked_leaves: 0,
            number_of_checked_leaves: 0,
            max_check: 8192,
            relaxed_mono: false,
            ng_queue: Heap::new(),
            spt_queue: Heap::new(),
            curr_bspt_queue: Heap::new(),
            next_bspt_queue: Heap::new(),
            results: DistPriorityQueue::new(),
            filter_func: None,
        };
        ws.initialize(8192, 2);
        ws
    }

    pub fn initialize(&mut self, max_check: i32, hash_exp: i32) {
        let mc = max_check.max(16) as usize;
        self.node_check_status.init(max_check.max(16) as SizeType, hash_exp);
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
        self.filter_func = None;
    }

    pub fn reset_result(&mut self, max_check: i32, result_num: usize) {
        let mc = max_check.max(0) as usize;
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
    pub fn hash_table_exponent(&self) -> i32 {
        self.node_check_status.hash_table_exponent()
    }
}

/// Thread-safe reusable workspace pool matching `SPTAG::COMMON::SharedPoolWorkSpaceFactory`,
/// backed by lock-free `SegQueue` so 32+ search threads never contend on a global `Mutex`.
#[derive(Default)]
pub struct WorkSpacePool {
    pool: SegQueue<Box<WorkSpace>>,
    last_hash_exp: std::sync::atomic::AtomicI32,
}

impl WorkSpacePool {
    pub fn new() -> Self {
        Self {
            pool: SegQueue::new(),
            last_hash_exp: std::sync::atomic::AtomicI32::new(-1),
        }
    }

    pub fn rent(
        &self,
        init_max_check: i32,
        hash_exp: i32,
        effective_max_check: i32,
        batch: usize,
        filter: Option<FilterFn>,
    ) -> Box<WorkSpace> {
        let mut ws = self.pool.pop().unwrap_or_else(|| {
            let mut w = Box::new(WorkSpace::new());
            w.initialize(init_max_check, hash_exp);
            w
        });
        ws.reset(effective_max_check, batch);
        ws.filter_func = filter;
        ws
    }

    pub fn release(&self, mut ws: Box<WorkSpace>) {
        self.last_hash_exp
            .store(ws.hash_table_exponent(), std::sync::atomic::Ordering::Release);
        ws.filter_func = None;
        self.pool.push(ws);
    }

    pub fn peek_hash_exp(&self) -> Option<i32> {
        let v = self
            .last_hash_exp
            .load(std::sync::atomic::Ordering::Acquire);
        (v >= 0).then_some(v)
    }
}

#[inline]
pub fn basic_result_less(lhs: &BasicResult, rhs: &BasicResult) -> bool {
    lhs.dist < rhs.dist || (lhs.dist == rhs.dist && lhs.vid < rhs.vid)
}

#[inline]
pub fn results_worst_dist(results: &[BasicResult]) -> f32 {
    results.first().map(|r| r.dist).unwrap_or(MAX_DIST)
}

#[inline]
pub fn results_add_point(
    results: &mut [BasicResult],
    result_num: usize,
    index: SizeType,
    dist: f32,
) -> bool {
    let n = result_num.min(results.len());
    if n == 0 {
        return false;
    }
    if dist < results[0].dist || (dist == results[0].dist && index < results[0].vid) {
        results[0].vid = index;
        results[0].dist = dist;
        query_heapify(results, n);
        return true;
    }
    false
}

#[inline]
pub fn query_worst_dist(query: &QueryResult) -> f32 {
    results_worst_dist(&query.results)
}

#[inline]
pub fn query_add_point(query: &mut QueryResult, index: SizeType, dist: f32) -> bool {
    results_add_point(&mut query.results, query.result_num, index, dist)
}

#[inline]
pub fn query_sort_result(query: &mut QueryResult) {
    let n = query.result_num.min(query.results.len());
    for i in (0..n).rev() {
        query.results.swap(0, i);
        query_heapify(&mut query.results, i);
    }
}

fn query_heapify(results: &mut [BasicResult], count: usize) {
    if count <= 1 {
        return;
    }
    let mut parent = 0usize;
    let mut next = 1usize;
    let maxidx = count - 1;
    while next < maxidx {
        if basic_result_less(&results[next], &results[next + 1]) {
            next += 1;
        }
        if basic_result_less(&results[parent], &results[next]) {
            results.swap(next, parent);
            parent = next;
            next = (parent << 1) + 1;
        } else {
            break;
        }
    }
    if next == maxidx && basic_result_less(&results[parent], &results[next]) {
        results.swap(parent, next);
    }
}

pub fn prepare_query_quantized_target(query: &mut QueryResult, quantizer: &Arc<dyn IQuantizer>) {
    let need_quantize = match &query.quantized_target {
        Some(buf) => !quantizer.is_valid_query_target_len(buf.len()),
        None => true,
    };
    if need_quantize {
        let qsize = quantizer.quantize_size();
        let mut buf = vec![0u8; qsize];
        quantizer.quantize_vector(&query.target, &mut buf, quantizer.get_enable_adc());
        query.quantized_target = Some(buf);
    }
}

/// Builds a `QueryResult` from a stored quantized codeword `stored_code`.
/// When `needs_raw_target` is false (e.g. `BKTIndex`), skips `reconstruct_vector` (`O(D^2)` rotation)
/// whenever the quantizer supports `prepare_stored_code_query`.
pub fn make_query_from_stored_code(
    stored_code: &[u8],
    result_num: usize,
    with_meta: bool,
    quantizer: &Arc<dyn IQuantizer>,
    needs_raw_target: bool,
) -> QueryResult {
    if let Some(qbuf) = quantizer.prepare_stored_code_query(stored_code) {
        let mut qr = if needs_raw_target {
            let mut rec = vec![0u8; quantizer.reconstruct_size()];
            quantizer.reconstruct_vector(stored_code, &mut rec);
            QueryResult::new(&rec, result_num, with_meta)
        } else {
            QueryResult::new(&[], result_num, with_meta)
        };
        qr.quantized_target = Some(qbuf);
        qr
    } else {
        let mut rec = vec![0u8; quantizer.reconstruct_size()];
        quantizer.reconstruct_vector(stored_code, &mut rec);
        let mut qr = QueryResult::new(&rec, result_num, with_meta);
        prepare_query_quantized_target(&mut qr, quantizer);
        qr
    }
}

/// Exact counterpart to C++ `COMMON::Utils::Normalize<T>` in `CommonUtils.h`:
/// Uses C-cast truncation toward zero for integer element types so `||arr||_2 <= base`
/// holds strictly and `base * base - dot(x, y)` is never negative.
pub fn normalize_slice_exact<T: VectorElement>(arr: &mut [T], base: i32) {
    let col = arr.len();
    if col == 0 {
        return;
    }
    let mut vec_len_sq = 0.0_f64;
    for v in arr.iter() {
        let fv = v.to_f32() as f64;
        vec_len_sq += fv * fv;
    }
    let vec_len = vec_len_sq.sqrt();
    let base_f = base as f64;
    let is_float = T::VALUE_TYPE == crate::Core::VectorValueType::Float;
    if vec_len < 1e-6 {
        let raw = (1.0 / (col as f64).sqrt()) * base_f;
        let val = if is_float {
            T::from_f32(raw as f32)
        } else {
            T::from_f32(raw.trunc() as f32)
        };
        arr.fill(val);
    } else {
        for v in arr.iter_mut() {
            let scaled = (v.to_f32() as f64) / vec_len * base_f;
            *v = if is_float {
                T::from_f32(scaled as f32)
            } else {
                T::from_f32(scaled.trunc() as f32)
            };
        }
    }
}
