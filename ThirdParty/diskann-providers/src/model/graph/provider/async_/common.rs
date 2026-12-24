/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    cell::{RefCell, UnsafeCell},
    mem,
    num::NonZeroUsize,
    ops::Deref,
    slice,
    sync::Arc,
};

use crate::storage::{StorageReadProvider, StorageWriteProvider};
use arc_swap::Guard;
use diskann::{ANNError, ANNResult, always_escalate, utils::IntoUsize};
use diskann_utils::future::AsyncFriendly;
use diskann_vector::distance::Metric;

use crate::{
    model::graph::provider::async_::{TableDeleteProviderAsync, postprocess},
    storage::{AsyncIndexMetadata, AsyncQuantLoadContext, LoadWith, SaveWith},
};

/// Represents a range of start points for an index.
/// The range includes `start` and excludes `end`.
/// `start` is the first valid point, and `end - 1` is the last valid point.
pub struct StartPoints {
    start: u32,
    end: u32,
}

impl StartPoints {
    pub fn new(valid_points: u32, frozen_points: NonZeroUsize) -> ANNResult<Self> {
        Ok(Self {
            start: valid_points,
            end: match valid_points.checked_add(frozen_points.get() as u32) {
                Some(end) => end,
                None => {
                    return Err(ANNError::log_index_error(
                        "Sum of valid points and frozen points exceeds u32::MAX",
                    ));
                }
            },
        })
    }

    pub fn range(&self) -> std::ops::Range<u32> {
        self.start..self.end
    }

    pub fn len(&self) -> usize {
        (self.end - self.start).into_usize()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    pub fn end(&self) -> u32 {
        self.end
    }
}

pub struct VectorGuard<T> {
    inner: Guard<Arc<Vec<T>>>,
}

impl<T> VectorGuard<T> {
    pub(crate) fn from_guard(guard: Guard<Arc<Vec<T>>>) -> Self {
        Self { inner: guard }
    }
}

impl<T> Deref for VectorGuard<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.inner.deref()
    }
}

/// Memory-backed vector storage that aligns vectors to cache lines.
///
/// This stores vectors in a one giant allocation and guarantees that
/// each vector starts on a cache-aligned boundary (64 byte aligned).
/// To achieve this, vectors may not be densely packed into the underlying
/// buffer.
pub struct AlignedMemoryVectorStore<T: Copy + Clone + Default> {
    store: UnsafeCell<Vec<T>>,
    max_vectors: usize,
    start_index: usize,
    dim: usize,
    padded_vector_dim: usize,
    last_elems: usize,
    current_capacity: std::sync::atomic::AtomicUsize, // Track actually allocated vectors
    resize_lock: std::sync::Mutex<()>,                // Protect resize operations
}

thread_local! {
    static MEMORY_ALLOC_LABEL: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub struct MemoryAllocLabelGuard {
    prev: Option<String>,
}

impl Drop for MemoryAllocLabelGuard {
    fn drop(&mut self) {
        MEMORY_ALLOC_LABEL.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

pub fn set_memory_alloc_label(label: impl Into<String>) -> MemoryAllocLabelGuard {
    let label = label.into();
    let prev = MEMORY_ALLOC_LABEL.with(|cell| cell.replace(Some(label)));
    MemoryAllocLabelGuard { prev }
}

fn current_memory_alloc_label() -> Option<String> {
    MEMORY_ALLOC_LABEL.with(|cell| cell.borrow().clone())
}

unsafe impl<T: Copy + Clone + Default + Sync> Sync for AlignedMemoryVectorStore<T> {}

unsafe impl<T: Copy + Clone + Default + Send> Send for AlignedMemoryVectorStore<T> {}

impl<T: Copy + Clone + Default> AlignedMemoryVectorStore<T> {
    pub fn with_capacity(max_vectors: usize, dim: usize) -> Self {
        let elem_size = mem::size_of::<T>();
        assert!(64 % elem_size == 0);
        let vector_size = elem_size * dim;
        let extra_size = vector_size % 64;
        let padded_vector_dim = if extra_size == 0 {
            // vectors will be naturally aligned when packed
            dim
        } else {
            let padding_needed_size = 64 - extra_size;
            assert!(padding_needed_size.is_multiple_of(elem_size));
            let extra_elems = padding_needed_size / elem_size;
            dim + extra_elems
        };

        assert!((padded_vector_dim * elem_size).is_multiple_of(64));

        // Our allocation may start unaligned, so we will offset the first vector to ensure
        // correct alignment. This means we need some extra elements at the end to compensate.
        let last_elems: usize = 64 / elem_size - 1;

        // LAZY ALLOCATION: Start with reasonable initial capacity and grow on-demand
        // Strategy:
        // - Very large indexes (>500K): start with 64K to avoid too many reallocations
        // - Medium indexes (10K-500K): start with 16K
        // - Small indexes (<10K): start with actual capacity
        let initial_capacity = if max_vectors > 500_000 {
            std::cmp::min(max_vectors, 65_536) // 64K initial for large indexes
        } else if max_vectors > 10_000 {
            std::cmp::min(max_vectors, 16_384) // 16K initial for medium indexes
        } else {
            max_vectors // Full capacity for small indexes
        };
        let count = initial_capacity * padded_vector_dim + last_elems;
        let bytes_allocated = count * elem_size;
        let label = current_memory_alloc_label().unwrap_or_else(|| "unknown".to_string());
        tracing::debug!(
            label,
            max_vectors,
            dim,
            initial_capacity,
            bytes_allocated,
            "[MEMORY_ALLOC] AlignedMemoryVectorStore::with_capacity: {}/{} ({:.1}%), {:.2} MB",
            initial_capacity,
            max_vectors,
            (initial_capacity as f64 / max_vectors.max(1) as f64 * 100.0),
            bytes_allocated as f64 / 1_048_576.0
        );
        let mut store: UnsafeCell<Vec<T>> = UnsafeCell::new(vec![T::default(); count]);

        let start_index = store.get_mut().as_ptr().align_offset(64);

        Self {
            store,
            max_vectors,
            start_index,
            dim,
            padded_vector_dim,
            last_elems,
            current_capacity: std::sync::atomic::AtomicUsize::new(initial_capacity),
            resize_lock: std::sync::Mutex::new(()),
        }
    }

    /// Ensure capacity for a given vector index, growing if necessary
    unsafe fn ensure_capacity(&self, index: usize) {
        let current = self
            .current_capacity
            .load(std::sync::atomic::Ordering::Acquire);
        if index < current {
            return; // Already have capacity
        }

        // Need to grow - acquire lock to prevent concurrent resize
        #[allow(clippy::unwrap_used)]
        let _lock = self.resize_lock.lock().unwrap();

        // Re-check capacity after acquiring lock (another thread may have grown)
        let current = self
            .current_capacity
            .load(std::sync::atomic::Ordering::Acquire);
        if index < current {
            return; // Another thread already grew
        }

        // Calculate new capacity
        let new_capacity = std::cmp::min(self.max_vectors, std::cmp::max(current * 2, index + 1));

        if new_capacity <= current {
            // No growth needed (already at max or beyond)
            return;
        }

        // Grow the vector (protected by lock)
        let new_count = new_capacity * self.padded_vector_dim + self.last_elems;
        let old_count = current * self.padded_vector_dim + self.last_elems;
        let elem_size = std::mem::size_of::<T>();
        let new_bytes = new_count * elem_size;
        let old_bytes = old_count * elem_size;
        let delta_bytes = new_bytes - old_bytes;

        let label = current_memory_alloc_label().unwrap_or_else(|| "unknown".to_string());
        tracing::debug!(
            label,
            current,
            new_capacity,
            index,
            delta_bytes,
            "[MEMORY_GROW] AlignedMemoryVectorStore::ensure_capacity: growing {}/{} ({:.1}%), +{:.2} MB, total {:.2} MB",
            new_capacity,
            self.max_vectors,
            (new_capacity as f64 / self.max_vectors.max(1) as f64 * 100.0),
            delta_bytes as f64 / 1_048_576.0,
            new_bytes as f64 / 1_048_576.0
        );

        let vec = unsafe { &mut *self.store.get() };
        if new_capacity == self.max_vectors && new_count > vec.len() {
            vec.reserve_exact(new_count - vec.len());
        }
        vec.resize(new_count, T::default());

        // Update capacity atomically
        self.current_capacity
            .store(new_capacity, std::sync::atomic::Ordering::Release);
    }

    pub fn max_vectors(&self) -> usize {
        self.max_vectors
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn ensure_full_capacity(&self) {
        if self.max_vectors == 0 {
            return;
        }

        // SAFETY: This only grows internal storage; no aliasing occurs here.
        unsafe { self.ensure_capacity(self.max_vectors - 1) };
    }

    /// Ensure capacity is allocated up to (and including) `index`.
    ///
    /// This must be called during single-threaded setup before concurrent
    /// `get_slice` calls are made for the given index range. It is safe to
    /// call from the write path (insert) before handing off to concurrent reads.
    pub fn ensure_capacity_for(&self, index: usize) {
        // SAFETY: This only grows internal storage. Must be called before
        // concurrent reads to the newly-allocated region.
        unsafe { self.ensure_capacity(index) };
    }

    /// Return a vector as a slice.
    ///
    /// # Safety
    ///
    /// This function will not read out of bounds, but it may observe a torn read if reading a vector at the same time
    /// as it is being written. It is up to the caller to deal with torn reads, but it is expected that clients wanting maximum
    /// performance will be okay with that tradeoff.
    ///
    /// Note that as vector elements are plain data, the impact of memory races is limited.
    ///
    /// The caller must ensure that capacity has been allocated for `index` before calling this
    /// function concurrently. Call `ensure_full_capacity()` or `ensure_capacity_for(index)` during
    /// single-threaded setup. Calling this on an index beyond the current capacity is undefined
    /// behavior (the underlying `Vec` buffer may not cover it).
    #[inline(always)]
    pub unsafe fn get_slice(&self, index: usize) -> &[T] {
        // Check bounds - caller must ensure index is valid
        // This is kept as assert to maintain unsafe contract
        assert!(
            index < self.max_vectors,
            "index ({}) exceeded max_vectors ({})",
            index,
            self.max_vectors
        );

        let index = index * self.padded_vector_dim + self.start_index;

        // SAFETY: Constructing a slice to the inside of the allocation. We know this is
        // valid memory because the allocation is sized so that all vectors fit, and we know
        // that the `index < max_vectors`.
        let buf = unsafe { (*self.store.get()).as_ptr() };

        // SAFETY: See comment above.
        unsafe { slice::from_raw_parts(buf.add(index), self.dim) }
    }

    /// Return a vector as a mutable slice.
    ///
    /// # Safety
    ///
    /// This function will not synchronize access, but the memory is guaranteed to be valid. Callers must synchronize
    /// themselves if they require consistency.
    ///
    /// This method will lazily grow the underlying storage if `index` exceeds the current capacity.
    /// It must NOT be called concurrently with `get_slice` on indices beyond the current capacity,
    /// as the resize may reallocate the backing buffer. Concurrent access to already-allocated
    /// indices (below current capacity) is safe for torn-read-tolerant workloads.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_mut_slice(&self, index: usize) -> &mut [T] {
        assert!(
            index < self.max_vectors,
            "index ({}) exceeded max_vectors ({})",
            index,
            self.max_vectors
        );

        // Lazy grow on write path only — never called from concurrent read path
        unsafe {
            self.ensure_capacity(index);
        }

        let index = index * self.padded_vector_dim + self.start_index;

        // SAFETY: Constructing a mutable slice to the inside of the allocation. We know
        // this is valid memory because the allocation is sized so that all vectors fit,
        // and we know that the `index < max_vectors`.
        unsafe {
            let buf = (*self.store.get()).as_mut_ptr();
            slice::from_raw_parts_mut(buf.add(index), self.dim)
        }
    }
}

/// Prefetch cache line level.
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub enum PrefetchCacheLineLevel {
    /// 4 cache lines
    CacheLine4,
    /// 8 cache lines
    #[default]
    CacheLine8,
    /// 16 cache lines
    CacheLine16,
    /// prefetch all cache lines
    All,
}

//////////////////////////////////////////////////////////
// Common data structure and traits for async providers //
//////////////////////////////////////////////////////////

/// A helper trait to set element in the Async index.
pub trait SetElementHelper<T> {
    /// Set an element in the index.
    fn set_element(&self, index: &u32, element: &[T]) -> ANNResult<()>;
}

/// A helper trait to select the quant vector store.
///
/// This is also implemented for [`NoStore`], which explicitly disables deletion
/// related functionality.
pub trait CreateVectorStore {
    /// The type of the created vector store.
    type Target: VectorStore;

    /// Create a quant provider capable of tracking `max_points`.
    fn create(
        self,
        max_points: usize,
        metric: Metric,
        prefetch_lookahead: Option<usize>,
    ) -> Self::Target;
}

/// A helper trait to select the delete provider.
///
/// This is also implemented for [`NoDeletes`], which explicitly disables deletion
/// related functionality.
pub trait CreateDeleteProvider {
    /// The type of the created delete provider.
    type Target;

    /// Create a delete provider capable of tracking `total_points` number of deletes
    /// (or disabling deletion check all together).
    ///
    /// NOTE: The value `total_points` consists of the sum of `max_points` and
    /// `frozen_points`.
    fn create(self, total_points: usize) -> Self::Target;
}

pub trait VectorStore: AsyncFriendly {
    /// Total number of vectors in the store.
    fn total(&self) -> usize;

    /// Return the number of vector reads for a vector store.
    fn count_for_get_vector(&self) -> usize;
}

/// A tag type indicating that a method fails via panic instead of returning an error.
///
/// This is an enum with no alternatives, so is impossible to construct. Therefore, we know
/// that there can never be an actual value with this type.
///
#[derive(Debug)]
pub enum Panics {}

impl std::fmt::Display for Panics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "panics")
    }
}

impl std::error::Error for Panics {}
impl From<Panics> for ANNError {
    #[cold]
    fn from(_: Panics) -> ANNError {
        ANNError::log_async_error("unreachable")
    }
}

always_escalate!(Panics);

/// A tag type used to indicate that no store should be used.
///
/// Typically this would be for full precision only or quant only setups.
#[derive(Debug, Clone, Copy)]
pub struct NoStore;

impl CreateVectorStore for NoStore {
    type Target = NoStore;
    fn create(
        self,
        _max_points: usize,
        _metric: Metric,
        _prefetch_lookahead: Option<usize>,
    ) -> Self::Target {
        self
    }
}

impl VectorStore for NoStore {
    fn total(&self) -> usize {
        0
    }

    fn count_for_get_vector(&self) -> usize {
        0
    }
}

impl LoadWith<AsyncQuantLoadContext> for NoStore {
    type Error = ANNError;
    async fn load_with<P>(_: &P, _: &AsyncQuantLoadContext) -> ANNResult<Self>
    where
        P: StorageReadProvider,
    {
        Ok(Self)
    }
}

impl SaveWith<AsyncIndexMetadata> for NoStore {
    type Ok = usize;
    type Error = ANNError;
    async fn save_with<P>(&self, _provider: &P, _auxiliary: &AsyncIndexMetadata) -> ANNResult<usize>
    where
        P: StorageWriteProvider,
    {
        Ok(0)
    }
}

impl<T> SetElementHelper<T> for NoStore {
    fn set_element(&self, _index: &u32, _element: &[T]) -> ANNResult<()> {
        Ok(())
    }
}

/// A tag type to indicate that no deletes are allowed for this provider.
///
/// This effectively disables deletion support at compile-time.
#[derive(Debug, Clone, Copy)]
pub struct NoDeletes;

impl postprocess::DeletionCheck for NoDeletes {
    /// Always mark IDs as not deleted.
    ///
    /// We rely on constant propagation and dead-code elimination to optimize call-sites
    /// accordingly.
    #[inline(always)]
    fn deletion_check(&self, _: u32) -> bool {
        false
    }
}

impl CreateDeleteProvider for NoDeletes {
    type Target = Self;
    fn create(self, _: usize) -> Self {
        Self
    }
}

/// A tag type used to indicate that the `TableDeleteProviderAsync` should be used.
#[derive(Debug, Clone, Copy)]
pub struct TableBasedDeletes;

impl CreateDeleteProvider for TableBasedDeletes {
    type Target = TableDeleteProviderAsync;
    fn create(self, total_points: usize) -> Self::Target {
        TableDeleteProviderAsync::new(total_points)
    }
}

/// Operates entirely in full precision.
///
/// All indexing and search operations use the uncompressed full-precision vectors.
#[derive(Debug, Clone, Copy)]
pub struct FullPrecision;

/// Operates entirely in the quantized space.
///
/// All indexing and search operations use quantized vectors.
/// If full-precision vectors are available, they are only used for the final reranking step.
#[derive(Debug, Clone, Copy)]
pub struct Quantized;

/// Operates primarily in the quantized space with selective use of full precision.
///
/// # Search
/// Search is performed in the quantized space. Full-precision vectors are used only
/// to rerank the final candidate set.
///
/// # Insert and Prune
/// During insert operations, the search step uses quantized vectors.
/// Pruning then combines quantized vectors with a limited number of full-precision vectors.
///
/// The number of full-precision vectors used in pruning can be configured with
/// the `max_fp_vecs_per_prune` option when constructing a `BfTreeProvider`.
#[derive(Debug, Clone, Copy)]
pub struct Hybrid {
    /// Maximum number of full-precision vectors to use during pruning.
    /// This field is ignored during search, where full-precision vectors are never used.
    /// `None` defaults to use all full-precision vectors.
    pub max_fp_vecs_per_prune: Option<usize>,
}

impl Hybrid {
    /// Create a new `Hybrid` strategy with the specified maximum number of full-precision vectors
    /// to use during pruning.
    ///
    /// If `max_fp_vecs_per_prune` is `None`, use all full-precision vectors.
    pub fn new(max_fp_vecs_per_prune: Option<usize>) -> Self {
        Self {
            max_fp_vecs_per_prune,
        }
    }
}

/// Internal variant of above strategy types to avoid start point filtering.
#[derive(Debug)]
pub struct Internal<T>(pub T);

#[cfg(test)]
pub struct TestCallCount {
    count: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl TestCallCount {
    pub fn new() -> Self {
        TestCallCount {
            count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn enabled() -> bool {
        true
    }

    pub fn increment(&self) {
        self.count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get(&self) -> usize {
        self.count.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(not(test))]
pub struct TestCallCount {}

#[cfg(not(test))]
impl TestCallCount {
    pub fn new() -> Self {
        TestCallCount {}
    }

    pub fn enabled() -> bool {
        false
    }

    pub fn increment(&self) {}

    pub fn get(&self) -> usize {
        0
    }
}

impl Default for TestCallCount {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;

    #[test]
    fn new_creates_correct_range() {
        // valid_points of ten with five frozen points gives range 10..15
        let sp = StartPoints::new(10, NonZeroUsize::new(5).unwrap())
            .expect("should construct without overflow");
        let r = sp.range().collect::<Vec<_>>();
        assert_eq!(r, vec![10, 11, 12, 13, 14]);
        assert_eq!(sp.end(), 15);
    }

    #[test]
    fn new_returns_error_on_overflow() {
        // valid_points at u32::MAX plus one frozen point must overflow
        let max = u32::MAX;
        let res = StartPoints::new(max, NonZeroUsize::new(1).unwrap());
        assert!(res.is_err(), "expected an error when sum exceeds u32::MAX");
        if let Err(err) = res {
            let msg = err.to_string();
            assert!(
                msg.contains("Sum of valid points and frozen points exceeds u32::MAX"),
                "unexpected error message: {}",
                msg
            );
        }
    }
}
