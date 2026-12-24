/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The [`ObjectPool<C>`] class is a thread-safe queue that allows concurrent access and is
//! used for reusing allocated objects.
//!
//! # How this works
//!
//! The Pool struct can contain objects for which there is at least one implemention of the
//! [`AsPooled`] or [`TryAsPooled`] trait.
//!
//! The [`AsPooled`] trait is used for types that can be pooled (i.e, created or modified)
//! without supporting failures, while the [`TryAsPooled`] trait is used for types that can
//! where creation or modification is fallible.

use hashbrown::HashSet;
use std::{
    cell::{Cell, UnsafeCell},
    marker::PhantomData,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::{
    collections::VecDeque,
    hash::{BuildHasher, Hash},
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex},
};

/// A thread-safe queue that allows concurrent access and is used for pooling items.
#[derive(Debug)]
pub struct ObjectPool<T> {
    /// Queue of stored object.
    queue: Mutex<VecDeque<T>>,

    /// Maximum capacity of the pool. If pool is over maximum capacity, newly items will not
    /// be pushed back to the pool.
    capacity: Option<usize>,
}

impl<T> ObjectPool<T> {
    /// Create an object pool consisting of `initial_size` object initialized using
    /// [`AsPooled::create`].
    ///
    /// The argument `capacity` can be provided to place an upper bound on the number of
    /// objects in the pool. If `initial_size > capacity`, the pool will be created with
    /// excess items.
    pub fn new<A>(args: A, initial_size: usize, capacity: Option<usize>) -> Self
    where
        T: AsPooled<A>,
        A: Clone,
    {
        let queue = (0..initial_size).map(|_| T::create(args.clone())).collect();

        Self {
            queue: Mutex::new(queue),
            capacity,
        }
    }

    /// Create an object pool consisting of `initial_size` object initialized using
    /// [`TryAsPooled::try_create`].
    ///
    /// The argument `capacity` can be provided to place an upper bound on the number of
    /// objects in the pool. If `initial_size > capacity`, the pool will be created with
    /// excess items.
    pub fn try_new<A>(
        args: A,
        initial_size: usize,
        capacity: Option<usize>,
    ) -> Result<Self, T::Error>
    where
        T: TryAsPooled<A>,
        A: Clone,
    {
        let queue = (0..initial_size)
            .map(|_| T::try_create(args.clone()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            queue: Mutex::new(queue),
            capacity,
        })
    }

    /// Try to retrieve an object from the pool. If the pool is non-empty, then invoke
    /// [`TryAsPooled::try_reset`] on the object with the given arguments. Otherwise, invoke
    /// [`TryAsPooled::try_create`] to create a new object.
    ///
    /// If `try_reset` fails, the potentially modified object will not be returned to the
    /// queue and will instead be dropped.
    pub fn try_get_ref<A>(&self, args: A) -> Result<PooledRef<'_, T>, T::Error>
    where
        T: TryAsPooled<A>,
    {
        let item = self.try_get_or_create(args)?;
        Ok(PooledRef {
            item: ManuallyDrop::new(item),
            parent: self,
        })
    }

    /// Try to retrieve an object from the pool. If the pool is non-empty, then invoke
    /// [`AsPooled::reset`] on the object with the given arguments. Otherwise, invoke
    /// [`AsPooled::create`] to create a new object.
    ///
    /// Unlike [`ObjectPool::try_get_ref`], this interface should be infallible.
    ///
    /// If `reset` panics, the potentially modified object will not be returned to the
    /// queue and will instead be dropped.
    pub fn get_ref<A>(&self, args: A) -> PooledRef<'_, T>
    where
        T: AsPooled<A>,
    {
        let item = self.get_or_create(args);
        PooledRef {
            item: ManuallyDrop::new(item),
            parent: self,
        }
    }

    /// Try to retrieve an object from the pool. If the pool is non-empty, then invoke
    /// [`TryAsPooled::try_reset`] on the object with the given arguments. Otherwise, invoke
    /// [`TryAsPooled::create`] to create a new object.
    ///
    /// If `try_reset` fails, the potentially modified object will not be returned to the
    /// queue and will instead be dropped.
    pub fn try_get<A>(self: &Arc<Self>, args: A) -> Result<PooledArc<T>, T::Error>
    where
        T: TryAsPooled<A>,
    {
        let item = self.try_get_or_create(args)?;
        Ok(PooledArc {
            item: ManuallyDrop::new(item),
            parent: self.clone(),
        })
    }

    /// Try to retrieve an object from the pool. If the pool is non-empty, then invoke
    /// [`AsPooled::reset`] on the object with the given arguments. Otherwise, invoke
    /// [`AsPooled::create`] to create a new object.
    ///
    /// Unlike [`ObjectPool::try_get`], this interface should be infallible.
    ///
    /// If `reset` panics, the potentially modified object will not be returned to the
    /// queue and will instead be dropped.
    pub fn get<A>(self: &Arc<Self>, args: A) -> PooledArc<T>
    where
        T: AsPooled<A>,
    {
        let item = self.get_or_create(args);
        PooledArc {
            item: ManuallyDrop::new(item),
            parent: self.clone(),
        }
    }

    /// Return the number of items currently in the queue.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Return whether or not the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    //-----------------//
    // Private Methods //
    //-----------------//

    fn try_get_or_create<A>(&self, args: A) -> Result<T, T::Error>
    where
        T: TryAsPooled<A>,
    {
        // Important: This needs to be on its own line instead of in the `if let` because
        // the latter will extend the lifetime of the lock so it is held when `try_reset`
        // or `try_create` is called.
        let maybe = self.lock().pop_front();
        if let Some(mut item) = maybe {
            item.try_reset(args)?;
            Ok(item)
        } else {
            T::try_create(args)
        }
    }

    fn get_or_create<A>(&self, args: A) -> T
    where
        T: AsPooled<A>,
    {
        // Important: This needs to be on its own line instead of in the `if let` because the
        // latter will extend the lifetime of the lock so it is held when `reset` or
        // `create` is called.
        let maybe = self.lock().pop_front();
        if let Some(mut item) = maybe {
            item.reset(args);
            item
        } else {
            T::create(args)
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<T>> {
        match self.queue.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                // We trust the implementation of `VecDeque` to keep itself in a consistent
                // state regardless of panics.
                //
                // We endeavor to only call non-panicking methods while holding the lock
                // anyways.
                //
                // In particular, this means that implementations of `AsPooled` and
                // `TryAsPooled` are allowed to panic, and we cannot call the associated
                // methods while holding the lock.
                self.queue.clear_poison();
                poisoned.into_inner()
            }
        }
    }
}

/// Attempt to retrieve a pooled object from an [`ObjectPool`], creating a new one if the
/// queue is empty.
///
/// The goal of this trait is to reset an existing object if available such that it is
/// indistinguishable semantically from a newly created object, allowing user code to be
/// agnostic of the provenance of the created object.
pub trait TryAsPooled<A>
where
    Self: Sized,
{
    /// Any error that can occur during creation or reset.
    type Error;

    /// Create an instance of `Self` from the argument types.
    fn try_create(args: A) -> Result<Self, Self::Error>;

    /// Reset an existing object so it behaves semantically identical to an object
    /// constructed using [`try_create`].
    ///
    /// This is often trickier to achieve than first anticipated.
    ///
    /// Note that it's up to the user to decide what "semantically identical" means. For
    /// pooled objects like hash tables, the underlying capacity is not necessarily part of
    /// the identity of an object - but there are contexts where it matters.
    fn try_reset(&mut self, args: A) -> Result<(), Self::Error>;
}

/// Retrieve a pooled object from an [`ObjectPool`], creating a new one if the queue is empty.
///
/// The goal of this trait is to reset an existing object if available such that it is
/// indistinguishable semantically from a newly created object, allowing user code to be
/// agnostic of the provenance of the created object.
pub trait AsPooled<A> {
    /// Create an instance of `Self` from the argument types.
    fn create(args: A) -> Self;

    /// Reset an existing object so it behaves semantically identical to an object
    /// constructed using [`create`].
    ///
    /// This is often trickier to achieve than first anticipated.
    ///
    /// Note that it's up to the user to decide what "semantically identical" means. For
    /// pooled objects like hash tables, the underlying capacity is not necessarily part of
    /// the identity of an object - but there are contexts where it matters.
    fn reset(&mut self, args: A);
}

/// An [`AsPooled`] initializer for `Vec<T>`.
///
/// Creates or modifies an existing array to be the specified length, without specifying
/// the contents of the returned array.
///
/// This lack of specification means that existing `Vec`s that are modified to be the
/// configured length will contain values from a previous run.
#[derive(Debug, Clone, Copy)]
pub struct Undef {
    pub len: usize,
}

impl Undef {
    /// Construct a new [`Defaulted`].
    pub fn new(len: usize) -> Self {
        Self { len }
    }
}

impl<T> AsPooled<Undef> for Vec<T>
where
    T: Default + Clone,
{
    fn create(undef: Undef) -> Self {
        vec![T::default(); undef.len]
    }

    fn reset(&mut self, undef: Undef) {
        self.resize(undef.len, T::default())
    }
}

impl<T> AsPooled<usize> for Vec<T> {
    fn create(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    fn reset(&mut self, capacity: usize) {
        self.clear();
        if self.capacity() < capacity {
            self.reserve(capacity);
        }
    }
}

impl<T, S> AsPooled<usize> for HashSet<T, S>
where
    T: Eq + Hash,
    S: BuildHasher + Default,
{
    fn create(capacity: usize) -> Self {
        HashSet::with_capacity_and_hasher(capacity, S::default())
    }

    fn reset(&mut self, capacity: usize) {
        self.clear();
        if self.capacity() < capacity {
            self.reserve(capacity);
        }
    }
}

/// [`PooledRef<'a, T>`] is a pooled object wrapper with a **reference** to its parent pool.
///
/// When dropped, the contained object will be returned to the pool if there is space.
#[derive(Debug)]
pub struct PooledRef<'a, T> {
    item: ManuallyDrop<T>,
    parent: &'a ObjectPool<T>,
}

impl<T> Drop for PooledRef<'_, T> {
    fn drop(&mut self) {
        let mut guard = self.parent.lock();
        if guard.len() < self.parent.capacity.unwrap_or(usize::MAX) {
            // SAFETY: We do not access self.item again after this.
            guard.push_back(unsafe { ManuallyDrop::take(&mut self.item) });
        } else {
            // NOTE: The implementation of `T::drop` could panic. Release the lock first.
            std::mem::drop(guard);

            // SAFETY: We do not access self.item again after this.
            unsafe { ManuallyDrop::drop(&mut self.item) };
        }
    }
}

impl<T> Deref for PooledRef<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.item
    }
}

impl<T> DerefMut for PooledRef<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.item
    }
}

/// [`PooledArc<T>`] is a pooled object wrapper with an **Arc** to its parent pool.
///
/// When dropped, the contained object will be returned to the pool if there is space.
///
/// Unlike [`PooledRef`], this object is `'static` (it `T: 'static`).
#[derive(Debug)]
pub struct PooledArc<T> {
    item: ManuallyDrop<T>,
    parent: Arc<ObjectPool<T>>,
}

impl<T> Drop for PooledArc<T> {
    fn drop(&mut self) {
        let mut guard = self.parent.lock();
        if guard.len() < self.parent.capacity.unwrap_or(usize::MAX) {
            // SAFETY: We do not access self.item again after this.
            guard.push_back(unsafe { ManuallyDrop::take(&mut self.item) });
        } else {
            // NOTE: The implementation of `T::drop` could panic. Release the lock first.
            std::mem::drop(guard);

            // SAFETY: We do not access self.item again after this.
            unsafe { ManuallyDrop::drop(&mut self.item) };
        }
    }
}

impl<T> Deref for PooledArc<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.item
    }
}

impl<T> DerefMut for PooledArc<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.item
    }
}

/// [`PoolOption<T>`] is an enum that can be either a non-pooled item or a pooled item.
/// This is used to allow the user to choose between using a pooled item or opt out of pooling.
#[derive(Debug)]
pub enum PoolOption<T> {
    NonPooled(T),
    Pooled(PooledArc<T>),
}

impl<T> PoolOption<T> {
    pub fn non_pooled(item: T) -> Self {
        PoolOption::NonPooled(item)
    }

    pub fn try_non_pooled_create<A>(args: A) -> Result<Self, T::Error>
    where
        T: TryAsPooled<A>,
    {
        Ok(PoolOption::NonPooled(T::try_create(args)?))
    }

    pub fn non_pooled_create<A>(args: A) -> Self
    where
        T: AsPooled<A>,
    {
        PoolOption::NonPooled(T::create(args))
    }

    pub fn pooled<A>(pool: &Arc<ObjectPool<T>>, args: A) -> Self
    where
        T: AsPooled<A>,
    {
        PoolOption::Pooled(pool.get(args))
    }

    pub fn try_pooled<A>(pool: &Arc<ObjectPool<T>>, args: A) -> Result<Self, T::Error>
    where
        T: TryAsPooled<A>,
    {
        Ok(PoolOption::Pooled(pool.try_get(args)?))
    }

    pub fn is_pooled(&self) -> bool {
        matches!(self, PoolOption::Pooled(_))
    }

    pub fn is_non_pooled(&self) -> bool {
        matches!(self, PoolOption::NonPooled(_))
    }
}

impl<T> Deref for PoolOption<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        match self {
            PoolOption::NonPooled(item) => item,
            PoolOption::Pooled(item) => item,
        }
    }
}

impl<T> DerefMut for PoolOption<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            PoolOption::NonPooled(item) => item,
            PoolOption::Pooled(item) => item,
        }
    }
}

///////////
// Tests //
///////////
// ─────────────────────────────────────────────────────────────────────────────
// ThreadSpecificPool — flat array + thread_local index
// ─────────────────────────────────────────────────────────────────────────────
//
// # Motivation
//
// DiskANN's insert / search / delete hot paths allocate several large temporary
// objects on every call (SearchScratch, AdjacencyList, prune::Scratch, etc.).
// Profiling showed that repeated heap alloc+dealloc of these objects was a
// measurable cost — particularly the hash-set inside SearchScratch and the
// inner Vec inside AdjacencyList.
//
// A naive `Mutex<VecDeque<T>>` object pool eliminates the alloc cost but
// introduces lock contention when concurrent threads hammer the same Mutex.
// ThreadSpecificPool solves both problems: each thread owns a dedicated slot
// in a pre-allocated flat array, so the common-path acquire/release is a
// single TLS read + array index — zero synchronization.
//
// # Architecture
//
//  ┌──────────────────────────────────────────────────────────┐
//  │                  ThreadSpecificPool                      │
//  │                                                          │
//  │  slots (Box<[ThreadSlot<T>]>):                           │
//  │  ┌─────┬─────┬─────┬─────┬ ─ ─ ┬─────┬─────┬─────┐     │
//  │  │ T0  │ T1  │ T2  │ ... │     │ T0' │ T1' │ ... │     │
//  │  │ L0  │ L0  │ L0  │     │     │ L1  │ L1  │     │     │
//  │  └─────┴─────┴─────┴─────┴ ─ ─ ┴─────┴─────┴─────┘     │
//  │  |<──── stride ────>|          |<──── stride ────>|     │
//  │  |<── nesting level 0 ──>|    |<── nesting level 1 ──>| │
//  │                                                          │
//  │  overflow: Mutex<VecDeque<T>>  (for excess threads)      │
//  └──────────────────────────────────────────────────────────┘
//
// Thread T_i accesses slot[i] for its primary object, and slot[i + stride]
// for a nested (re-entrant) acquire of the same pool. Only the owning thread
// ever touches its slots' `obj`, so no locking is needed for the object data.
// The `in_use` flag is an `AtomicBool` with `load(Acquire)`/`store(Release)`
// — **no CAS** (`compare_exchange`). This is necessary because
// `ThreadSpecificRef` is `Send` and DiskANN holds guards across `.await`
// points; an async executor may migrate the task to a different OS thread,
// so `Drop` can run on a thread other than the one that called `get_ref`.
// On x86 (the primary platform), Acquire loads and Release stores compile to
// plain `mov` instructions — same cost as non-atomic access.
//
// # Usage in DiskANNIndex
//
// | Pool field             | Type                          | Nesting | Scenario                                                      |
// |------------------------|-------------------------------|---------|---------------------------------------------------------------|
// | `scratch_pool`         | `SearchScratch<I>`            | 1       | Holds visited-set, priority queue, beam buffer for search.    |
// | `prune_scratch_pool`   | `prune::Scratch<I>`           | 1       | Occlusion factor vec + neighbor output for robust_prune.      |
// | `adjacency_list_pool`  | `AdjacencyList<I>`            | 2       | Temp neighbor list. Nesting: insert holds one, then           |
// |                        |                               |         | add_edge_and_prune acquires a second on the same thread.      |
// | `neighbor_vec_pool`    | `Vec<Neighbor<I>>`            | 1       | Neighbor expansion buffer in iterate_to_fixed_point.          |
// | `id_set_pool`          | `HashSet<I>`                  | 1       | Dedup set in twohop candidate generation and consolidation.   |
// | `id_vec_pool`          | `Vec<I>`                      | 1       | Temp ID collection in twohop, multi-delete, consolidation.    |
//
// # When NOT to pool
//
// Objects that contain borrowed data (e.g., `HashMap<I, &'a V>`) cannot
// outlive their function scope and are not poolable. Small stack-friendly
// allocations (< 256 bytes) are also better left as plain locals — the pool
// indirection outweighs the allocation cost.
//
// ─────────────────────────────────────────────────────────────────────────────

/// Global monotonic counter assigning each thread a unique integer index.
///
/// Indices are never reused. Each new thread that calls [`thread_index()`] gets
/// the next value. In DiskANN's typical usage, a fixed-size thread pool
/// (e.g., 12 threads) is created once, so indices stay in `0..12` for the
/// lifetime of the process.
static NEXT_THREAD_INDEX: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Cached per-thread index (`usize::MAX` means "not yet assigned").
    /// Set once on first pool access via [`thread_index()`]; never changes.
    static THREAD_INDEX: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Return the calling thread's unique index (0, 1, 2, …).
///
/// Assigned lazily on first call; cached in `thread_local!` for all subsequent
/// calls. The only atomic operation is the one-time `fetch_add` on
/// [`NEXT_THREAD_INDEX`]; after that every call is a plain `Cell::get()`.
#[inline]
fn thread_index() -> usize {
    THREAD_INDEX.with(|idx| {
        let i = idx.get();
        if i != usize::MAX {
            return i;
        }
        let new_idx = NEXT_THREAD_INDEX.fetch_add(1, Ordering::Relaxed);
        idx.set(new_idx);
        new_idx
    })
}

/// Per-thread slot holding a lazily-initialised pooled object.
///
/// Each slot lives in a flat array indexed by the owning thread's unique id.
/// Only the owning thread ever reads or writes a slot's `obj` field.
///
/// # `in_use` flag
///
/// The flag distinguishes "slot is currently lent out" from "slot is available".
/// This is only needed for **nesting** (same pool acquired twice on one call
/// stack). For non-nesting pools, the flag is still toggled for consistency but
/// the check always succeeds on the first try.
///
/// The flag is an `AtomicBool` (not a plain `bool`) because `ThreadSpecificRef`
/// is `Send` and DiskANN holds pool guards across `.await` points. An async
/// executor may migrate the task to a different OS thread, so `Drop` can run
/// on a different thread from `get_ref`. Using `AtomicBool` with
/// `load(Acquire)` / `store(_, Release)` avoids a data race while remaining
struct ThreadSlot<T> {
    /// The cached object. `None` means the slot has not been initialised yet
    /// (first access will call `T::create()`).
    obj: UnsafeCell<Option<T>>,
    /// Ownership flag. `true` = a live `ThreadSpecificRef` exists for this
    /// slot. Uses `Acquire`/`Release` ordering so that mutations to `obj`
    /// performed on a migrated async task are visible to the next acquirer.
    in_use: AtomicBool,
}

// SAFETY: Each slot is exclusively accessed by the thread whose index maps to
// it (for `obj`). The `in_use` AtomicBool is safe for cross-thread access
// when a `ThreadSpecificRef` is migrated to another thread by an async
// executor — the Acquire/Release ordering ensures visibility of writes to
// `obj` across the thread boundary.
unsafe impl<T: Send> Send for ThreadSlot<T> {}
unsafe impl<T: Send> Sync for ThreadSlot<T> {}

/// Lock-free, thread-specific object pool using a flat pre-allocated slot array.
///
/// # Design
///
/// Each thread is assigned a unique integer index (via a global atomic counter,
/// cached in `thread_local!`). The pool holds a fixed-size array of
/// `stride × nesting_depth` slots. Thread `i` owns slots at indices
/// `i`, `i + stride`, `i + 2*stride`, …
///
/// Since each slot is exclusively owned by one thread, acquire and return
/// use plain atomic `load`/`store` — **no CAS** (`compare_exchange`)
/// on the fast path.
///
/// # Slot layout
///
/// For a pool with `capacity = 4` (4 threads) and `nesting_depth = 2`:
///
/// ```text
///  index:  0    1    2    3    4    5    6    7
///          T0   T1   T2   T3   T0'  T1'  T2'  T3'
///          ←── level 0 ──→    ←── level 1 ──→
///                   stride = 4
/// ```
///
/// Thread 1 acquires slot 1 (level 0). If it re-entrantly acquires the same
/// pool, it gets slot 5 (level 1). If all levels are exhausted, it falls
/// through to the `overflow` Mutex.
///
/// # Overflow safety
///
/// The slot array is **fixed-size** (allocated once at construction, never
/// grown). This means:
/// - References held by live `ThreadSpecificRef` values never dangle.
/// - No reallocation race: readers and writers never contend on the array
///   pointer.
/// - Threads with index ≥ `stride` (more threads than expected) use the
///   `overflow: Mutex<VecDeque<T>>` fallback. The overflow queue is bounded
///   by `capacity` to prevent unbounded memory growth.
///
/// # Contention profile
///
/// | Path | Operations | Sync cost |
/// |---|---|---|
/// | Known thread, slot free | 1 × TLS read + 1 × array index + 1 × atomic load+store (no CAS) | **zero** (plain `mov` on x86) |
/// | Nested access (with nesting slots) | 1 × TLS read + N × (index + atomic load+store) | **zero** (plain `mov` on x86) |
/// | Excess threads / deep nesting | 1 × Mutex lock on overflow | Mutex |
pub struct ThreadSpecificPool<T> {
    /// Pre-allocated flat array of slots. Layout: `nesting_depth` groups of
    /// `stride` slots each. Thread `i` owns slots `i`, `i + stride`, etc.
    /// This `Box<[…]>` is never reallocated — all `ThreadSpecificRef` values
    /// borrow from it safely.
    slots: Box<[ThreadSlot<T>]>,
    /// Number of base slots (= expected thread count). Equals the number of
    /// slots per nesting level. Nested levels start at offsets `stride`,
    /// `2*stride`, etc.
    stride: usize,
    /// Fallback queue for threads whose index exceeds `stride` (rare). Also
    /// used when all nesting levels are exhausted. Bounded by `capacity`.
    overflow: Mutex<VecDeque<T>>,
    /// Maximum number of objects to keep in the overflow queue. `None` means
    /// unbounded (not recommended).
    capacity: Option<usize>,
}

impl<T: Send> std::fmt::Debug for ThreadSpecificPool<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadSpecificPool")
            .field("num_slots", &self.slots.len())
            .field("stride", &self.stride)
            .field("capacity", &self.capacity)
            .finish()
    }
}

/// Lock the overflow queue, clearing poison if a previous holder panicked.
///
/// The `VecDeque` stays internally consistent across panics (we only call
/// `pop_front` / `push_back`), so recovering from poison is safe.
fn lock_overflow<T>(m: &Mutex<VecDeque<T>>) -> std::sync::MutexGuard<'_, VecDeque<T>> {
    match m.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            m.clear_poison();
            poisoned.into_inner()
        }
    }
}

impl<T: Send> ThreadSpecificPool<T> {
    /// Create a pool with one slot per expected thread (nesting depth = 1).
    ///
    /// Use this for pools where no function ever acquires the same pool twice
    /// on one call stack (the common case for `scratch_pool`, `prune_scratch_pool`,
    /// `neighbor_vec_pool`, `id_set_pool`, `id_vec_pool`).
    ///
    /// `capacity` is both the number of thread-dedicated slots **and** the
    /// upper bound on the overflow queue size. Pass `Some(num_threads)`.
    pub fn new(capacity: Option<usize>) -> Self {
        Self::with_nesting(capacity, 1)
    }

    /// Create a pool with `nesting_depth` slots per thread.
    ///
    /// Use `nesting_depth > 1` when the same pool can be acquired multiple
    /// times on the same call stack. In DiskANN, only `adjacency_list_pool`
    /// needs this (depth 2), because:
    ///
    /// - `insert()` acquires `adjacency_list_scratch()` → `new_neighbors`
    /// - then calls `add_edge_and_prune()`, which acquires its own
    ///   `adjacency_list_scratch()` → `adj_list`
    ///
    /// Both references are alive simultaneously, so two slots per thread are
    /// required. The pool allocates `capacity × nesting_depth` total slots.
    pub fn with_nesting(capacity: Option<usize>, nesting_depth: usize) -> Self {
        let stride = capacity.unwrap_or(16);
        let total_slots = stride * nesting_depth;
        let mut slots = Vec::with_capacity(total_slots);
        for _ in 0..total_slots {
            slots.push(ThreadSlot {
                obj: UnsafeCell::new(None),
                in_use: AtomicBool::new(false),
            });
        }
        Self {
            slots: slots.into_boxed_slice(),
            stride,
            overflow: Mutex::new(VecDeque::new()),
            capacity,
        }
    }

    /// Acquire a pooled object for the calling thread.
    ///
    /// Returns a scoped [`ThreadSpecificRef`] that derefs to `&T` / `&mut T`.
    /// When the ref is dropped, the object stays in its slot (or returns to
    /// the overflow queue) — ready for the next call without re-allocation.
    ///
    /// # Fast path (common — zero synchronization)
    ///
    /// 1. Read the thread's cached index from `thread_local!` (~1 ns).
    /// 2. Index into the pre-allocated slot array.
    /// 3. Read the `in_use` flag (plain `bool`, not atomic).
    /// 4. If free: mark in-use, call `reset()` on the cached object (or
    ///    `create()` on first access), return ref.
    ///
    /// # Nesting path (pools with `nesting_depth > 1`)
    ///
    /// If the primary slot is already held (re-entrant call on the same
    /// thread), tries the next nesting level at `idx + stride`,
    /// `idx + 2*stride`, etc. Each check is still a plain `bool` read —
    /// no atomics.
    ///
    /// # Overflow path (rare — uses Mutex)
    ///
    /// If all nesting levels are exhausted **or** the thread's index exceeds
    /// the slot array (more threads than `capacity`), falls through to a
    /// shared `Mutex<VecDeque<T>>`. This is correct but slower; in practice
    /// it only triggers if thread count exceeds the hint passed at
    /// construction.
    #[inline]
    pub fn get_ref<A>(&self, args: A) -> ThreadSpecificRef<'_, T>
    where
        T: AsPooled<A>,
        A: Clone,
    {
        let idx = thread_index();

        // ── Excess-thread guard ──────────────────────────────────────────────
        // Thread indices >= stride belong to threads that were NOT anticipated
        // at pool construction time. Their primary slot `idx` would collide
        // with another thread's nesting slot `(idx - stride) + stride == idx`.
        // Redirect them immediately to the overflow Mutex — no slot-array
        // access, no collision, no CAS needed.
        if idx >= self.stride {
            let mut obj = lock_overflow(&self.overflow)
                .pop_front()
                .unwrap_or_else(|| T::create(args.clone()));
            obj.reset(args);
            return ThreadSpecificRef {
                inner: TsrInner::Overflow {
                    obj: ManuallyDrop::new(obj),
                    overflow: &self.overflow,
                    capacity: self.capacity,
                },
                _phantom: PhantomData,
            };
        }

        // ── Try each nesting level for this thread ───────────────────────────
        let mut slot_idx = idx;
        while slot_idx < self.slots.len() {
            let slot = &self.slots[slot_idx];
            // Atomic load (Acquire) — pairs with the Release store in Drop.
            // On x86 this compiles to a plain `mov` (no fence, no CAS).
            // The Acquire ordering ensures that if another thread (via async
            // task migration) stored `false` + wrote to `obj`, we see both.
            if !slot.in_use.load(Ordering::Acquire) {
                slot.in_use.store(true, Ordering::Relaxed);
                // SAFETY: `in_use` was false → no other reference exists.
                // The Acquire load above synchronises with any prior Release
                // store, so all writes to `obj` by a previous holder are
                // visible.
                let obj_ref = unsafe { &mut *slot.obj.get() };
                if let Some(obj) = obj_ref {
                    obj.reset(args);
                } else {
                    *obj_ref = Some(T::create(args));
                }
                return ThreadSpecificRef {
                    inner: TsrInner::Slot(slot),
                    _phantom: PhantomData,
                };
            }
            slot_idx += self.stride;
        }

        // ── Overflow path (rare) ─────────────────────────────────────────────
        let mut obj = lock_overflow(&self.overflow)
            .pop_front()
            .unwrap_or_else(|| T::create(args.clone()));
        obj.reset(args);
        ThreadSpecificRef {
            inner: TsrInner::Overflow {
                obj: ManuallyDrop::new(obj),
                overflow: &self.overflow,
                capacity: self.capacity,
            },
            _phantom: PhantomData,
        }
    }
}

/// Internal dispatch for [`ThreadSpecificRef`].
///
/// Separates the fast path (slot — zero-cost release) from the rare path
/// (overflow — Mutex on release). The `Drop` impl matches on this enum.
enum TsrInner<'a, T> {
    /// Common: object lives in the thread's dedicated slot.  The reference
    /// borrows from the pool's `Box<[ThreadSlot<T>]>`, so no heap
    /// indirection or ref-counting is involved.
    Slot(&'a ThreadSlot<T>),
    /// Rare: object was taken from the shared overflow `VecDeque`.  On drop
    /// the object is pushed back (if the queue hasn't reached `capacity`).
    Overflow {
        obj: ManuallyDrop<T>,
        overflow: &'a Mutex<VecDeque<T>>,
        capacity: Option<usize>,
    },
}

/// Scoped RAII guard to a pooled object from [`ThreadSpecificPool`].
///
/// Implements `Deref<Target = T>` and `DerefMut`, so callers use it like
/// `&mut T`. When dropped:
///
/// - **Slot ref** (common): sets `in_use = false` via an atomic `Release`
///   store (~1 ns, plain `mov` on x86). The object stays in its slot for
///   reuse.
/// - **Overflow ref** (rare): pushes the object back to the shared
///   `VecDeque` under a Mutex lock.
pub struct ThreadSpecificRef<'a, T: Send> {
    inner: TsrInner<'a, T>,
    _phantom: PhantomData<&'a T>,
}

impl<T: Send + std::fmt::Debug> std::fmt::Debug for ThreadSpecificRef<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            TsrInner::Slot(slot) => {
                // SAFETY: in_use is true (sole accessor) and slot was initialised in get_ref.
                let obj = unsafe { (*slot.obj.get()).as_ref().unwrap_unchecked() };
                f.debug_tuple("ThreadSpecificRef::Slot").field(obj).finish()
            }
            TsrInner::Overflow { obj, .. } => f
                .debug_tuple("ThreadSpecificRef::Overflow")
                .field(&**obj)
                .finish(),
        }
    }
}

impl<T: Send> Deref for ThreadSpecificRef<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        match &self.inner {
            TsrInner::Slot(slot) => {
                // SAFETY: in_use is true (sole accessor) and slot was initialised in get_ref.
                unsafe { (*slot.obj.get()).as_ref().unwrap_unchecked() }
            }
            TsrInner::Overflow { obj, .. } => obj,
        }
    }
}

impl<T: Send> DerefMut for ThreadSpecificRef<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        match &mut self.inner {
            TsrInner::Slot(slot) => {
                // SAFETY: in_use is true (sole accessor) and slot was initialised in get_ref.
                unsafe { (*slot.obj.get()).as_mut().unwrap_unchecked() }
            }
            TsrInner::Overflow { obj, .. } => obj,
        }
    }
}

impl<T: Send> Drop for ThreadSpecificRef<'_, T> {
    fn drop(&mut self) {
        match &mut self.inner {
            TsrInner::Slot(slot) => {
                // Release store — pairs with the Acquire load in get_ref.
                // Ensures all writes to `obj` during this ref's lifetime are
                // visible to the next acquirer (which may be on a different
                // OS thread if the async executor migrated the task).
                slot.in_use.store(false, Ordering::Release);
            }
            TsrInner::Overflow {
                obj,
                overflow,
                capacity,
            } => {
                // SAFETY: ManuallyDrop::take used exactly once here.
                let val = unsafe { ManuallyDrop::take(obj) };
                let mut guard = lock_overflow(overflow);
                if capacity.is_none_or(|cap| guard.len() < cap) {
                    guard.push_back(val);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct TestItem {
        value: Box<u32>,
        panic_on_drop: bool,
    }

    impl TestItem {
        fn new(value: u32) -> Self {
            Self {
                value: Box::new(value),
                panic_on_drop: false,
            }
        }
    }

    impl AsPooled<u32> for TestItem {
        fn create(value: u32) -> Self {
            TestItem::new(value)
        }

        fn reset(&mut self, value: u32) {
            *self.value = value;
            self.panic_on_drop = false;
        }
    }

    impl TryAsPooled<i32> for TestItem {
        type Error = ();

        fn try_create(value: i32) -> Result<Self, Self::Error> {
            match value.try_into() {
                Ok(v) => Ok(TestItem::new(v)),
                Err(_) => Err(()),
            }
        }

        fn try_reset(&mut self, value: i32) -> Result<(), Self::Error> {
            match value.try_into() {
                Ok(v) => {
                    *self.value = v;
                    self.panic_on_drop = false;
                    Ok(())
                }
                Err(_) => Err(()),
            }
        }
    }

    impl Drop for TestItem {
        fn drop(&mut self) {
            if self.panic_on_drop {
                panic!("panicking on drop");
            }
        }
    }

    // A struct that panics on API calls to ensure we avoid Mutex poisoning.
    struct TestPanic;

    impl AsPooled<TestPanic> for TestItem {
        fn create(_: TestPanic) -> Self {
            panic!("panicking on create")
        }

        fn reset(&mut self, _: TestPanic) {
            panic!("panicking on reset")
        }
    }

    impl TryAsPooled<TestPanic> for TestItem {
        type Error = ();

        fn try_create(_: TestPanic) -> Result<Self, Self::Error> {
            panic!("panicking on try_create")
        }

        fn try_reset(&mut self, _: TestPanic) -> Result<(), Self::Error> {
            panic!("panicking on try_reset")
        }
    }

    #[test]
    fn test_pool_basic_tests() {
        let pool = ObjectPool::<TestItem>::new(42, 2, None);
        assert_eq!(pool.len(), 2);

        let item1 = pool.get_ref(100);
        assert_eq!(*item1.value, 100);
        assert_eq!(pool.len(), 1);

        let item2 = pool.get_ref(200);
        assert_eq!(*item2.value, 200);
        assert_eq!(pool.len(), 0);

        let item = pool.get_ref(300);
        assert_eq!(*item.value, 300);
        assert_eq!(pool.len(), 0);
        {
            let item = pool.get_ref(400);
            assert_eq!(*item.value, 400);
            assert_eq!(pool.len(), 0);
        }
        assert_eq!(pool.len(), 1); // Pooled item is pushed back to the pool
        {
            let item_a = pool.get_ref(500);
            assert_eq!(*item_a.value, 500);
            assert_eq!(pool.len(), 0); // new item not yet returned to pool
            let item_b = pool.get_ref(600);
            assert_eq!(*item_b.value, 600);
            assert_eq!(pool.len(), 0); // another new item not yet returned to pool
        }
        assert_eq!(pool.len(), 2); // Both Pooled items are pushed back to the pool

        let pool = ObjectPool::<TestItem>::new(42, 1, None);
        let item = pool.get_ref(100);
        assert_eq!(*item.value, 100);
    }

    #[test]
    fn test_pool_basic_tests_with_try() {
        // Create a pool with negative initial size to test error case
        let pool_result = ObjectPool::<TestItem>::try_new(-1, 2, Some(100));
        assert!(
            pool_result.is_err(),
            "Pool creation should fail with negative args"
        );

        let pool = ObjectPool::<TestItem>::try_new(42, 2, None).unwrap();
        assert_eq!(pool.len(), 2);
        let item1 = pool.try_get_ref(100).unwrap();
        assert_eq!(*item1.value, 100);
        assert_eq!(pool.len(), 1);
        let item2 = pool.try_get_ref(200).unwrap();
        assert_eq!(*item2.value, 200);
        assert_eq!(pool.len(), 0);
        let item = pool.try_get_ref(300).unwrap();
        assert_eq!(*item.value, 300);
        assert_eq!(pool.len(), 0);
        {
            let item = pool.try_get_ref(400).unwrap();
            assert_eq!(*item.value, 400);
            assert_eq!(pool.len(), 0);
        }
        assert_eq!(pool.len(), 1); // Pooled item is pushed back to the pool
        {
            let item_a = pool.try_get_ref(500).unwrap();
            assert_eq!(*item_a.value, 500);
            assert_eq!(pool.len(), 0); // new item not yet returned to pool
            let item_b = pool.try_get_ref(600).unwrap();
            assert_eq!(*item_b.value, 600);
            assert_eq!(pool.len(), 0); // another new item not yet returned to pool
        }
        assert_eq!(pool.len(), 2); // Both Pooled items are pushed back to the pool

        let pool = ObjectPool::<TestItem>::try_new(42, 1, Some(100)).unwrap();
        let item = pool.try_get_ref(100).unwrap();
        assert_eq!(*item.value, 100);
    }

    #[test]
    fn test_pool_with_arc() {
        let pool = &Arc::new(ObjectPool::<TestItem>::new(42, 1, None));
        let item = pool.get(100);
        assert_eq!(*item.value, 100);
        assert_eq!(pool.len(), 0);

        let item = pool.get(200);
        assert_eq!(*item.value, 200);
        assert_eq!(pool.len(), 0);
        {
            let item = pool.get(400);
            assert_eq!(*item.value, 400);
            assert_eq!(pool.len(), 0);
        }
        assert_eq!(pool.len(), 1); // Pooled item is pushed back to the pool
        let item = pool.try_get_ref(400).unwrap();
        assert_eq!(*item.value, 400);
        assert_eq!(pool.len(), 0); // new item not yet returned to pool
        let item = pool.try_get(500).unwrap();
        assert_eq!(*item.value, 500);
    }

    #[test]
    fn test_pool_max_capacity_ref() {
        let pool = ObjectPool::<TestItem>::new(42, 1, Some(1));
        assert_eq!(pool.len(), 1);
        assert!(!pool.is_empty());
        assert_eq!(pool.len(), pool.capacity.unwrap()); // size is at max_capacity
        {
            let item = pool.get_ref(100);
            assert_eq!(pool.len(), 0); // item is removed from the pool
            assert!(pool.is_empty());
            assert!(pool.len() < pool.capacity.unwrap()); // size is less than max_capacity
            assert_eq!(*item.value, 100);
        }
        assert_eq!(pool.len(), 1); // item is pushed back to the pool
        assert_eq!(pool.len(), pool.capacity.unwrap()); // size is at max_capacity
        {
            let item1 = pool.get_ref(100);
            assert_eq!(pool.len(), 0); // item is not pushed back to the pool
            let item2 = pool.get_ref(200);
            assert_eq!(pool.len(), 0); // item is not pushed back to the pool
            let item3 = pool.get_ref(300);
            assert_eq!(pool.len(), 0); // item is not pushed back to the pool
            assert!(*item1.value == 100 && *item2.value == 200 && *item3.value == 300);
            // all items are alive
        }
        assert_eq!(pool.len(), pool.capacity.unwrap()); // max_capacity is not exceeded
        assert_eq!(pool.len(), 1); // at most max_capacity items are in the pool
    }

    #[test]
    fn test_pool_max_capacity_pooled_item() {
        let pool = &Arc::new(ObjectPool::<TestItem>::new(42, 1, Some(1)));
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.len(), pool.capacity.unwrap()); // size is at max_capacity
        {
            let item = pool.get(100);
            assert_eq!(pool.len(), 0); // item is removed from the pool
            assert!(pool.len() < pool.capacity.unwrap()); // size is less than max_capacity
            assert_eq!(*item.value, 100);
        }
        assert_eq!(pool.len(), 1); // item is pushed back to the pool
        assert_eq!(pool.len(), pool.capacity.unwrap()); // size is at max_capacity
        {
            let item1 = pool.get(100);
            assert_eq!(pool.len(), 0); // item is not pushed back to the pool
            let item2 = pool.get(200);
            assert_eq!(pool.len(), 0); // item is not pushed back to the pool
            let item3 = pool.get(300);
            assert_eq!(pool.len(), 0); // item is not pushed back to the pool
            assert!(*item1.value == 100 && *item2.value == 200 && *item3.value == 300);
            // all items are alive
        }
        assert_eq!(pool.len(), pool.capacity.unwrap()); // max_capacity is not exceeded
        assert_eq!(pool.len(), 1); // at most max_capacity items are in the pool
    }

    #[test]
    fn test_pool_options() {
        // Test non_pooled and non_pooled_create
        let item = PoolOption::non_pooled(TestItem::new(42));
        assert_eq!(*item.value, 42);
        assert!(item.is_non_pooled());
        assert!(!item.is_pooled());

        let item = PoolOption::<TestItem>::non_pooled_create(100);
        assert_eq!(*item.value, 100);
        assert!(item.is_non_pooled());

        // Test pooled
        let pool = Arc::new(ObjectPool::<TestItem>::new(42, 1, None));
        let item = PoolOption::pooled(&pool, 100);
        assert_eq!(*item.value, 100);
        assert!(item.is_pooled());
        assert!(!item.is_non_pooled());

        // Test try_pooled and try_non_pooled_create
        let item = PoolOption::try_pooled(&pool, 100).unwrap();
        assert_eq!(*item.value, 100);
        assert!(item.is_pooled());
        let item = PoolOption::<TestItem>::try_non_pooled_create(200).unwrap();
        assert_eq!(*item.value, 200);
        assert!(item.is_non_pooled());
        assert!(!item.is_pooled());
        let item_result = PoolOption::<TestItem>::try_non_pooled_create(-200);
        assert!(
            item_result.is_err(),
            "Creating non-pooled item with negative args should fail"
        );
    }

    #[test]
    fn test_pool_ref_deref_mut() {
        // Test PooledRef deref and deref_mut
        let pool = ObjectPool::<TestItem>::new(42, 1, None);
        let item = pool.get_ref(100);

        assert_eq!(*item.value, 100);
        let mut item = pool.get_ref(100);
        *item.value = 200;
        assert_eq!(*item.value, 200);

        let item_ref: &TestItem = &item;
        assert_eq!(*item_ref.value, 200);

        let item_ref_mut: &mut TestItem = &mut item;
        assert_eq!(*item_ref_mut.value, 200);

        *item_ref_mut.value = 300;
        assert_eq!(*item_ref_mut.value, 300);

        // Test PooledArc deref and deref_mut
        let pool = &Arc::new(ObjectPool::<TestItem>::new(42, 1, None));
        let mut item = pool.get_ref(100);
        assert_eq!(*item.value, 100);

        *item.value = 200;
        assert_eq!(*item.value, 200);

        // Test PoolOption deref and deref_mut for both pooled and non-pooled items
        let pool = Arc::new(ObjectPool::<TestItem>::new(42, 1, None));
        let mut item = PoolOption::pooled(&pool, 100);
        assert_eq!(*item.value, 100);

        *item.value = 200;
        assert_eq!(*item.value, 200);

        let mut item = PoolOption::non_pooled(TestItem::new(42));
        assert_eq!(*item.value, 42);

        *item.value = 100;
        assert_eq!(*item.value, 100);
    }

    //------------------//
    // Panic Resiliance //
    //------------------//

    // Here - we test that panics during:
    //
    // * Object Creation
    // * Object Modification
    // * Object destruction (when the queue is full)
    //
    // Do not poison the central mutex.
    //
    // The goal is to test code around anything that locks the mutex to ensure it only
    // invokes non-panicking code, and any code that can potentially panic is run outside
    // of the lock.

    // Check that the panicking payload is castable to a `&'static str` and that it
    // contains `msg`.
    fn check_error(err: &dyn std::any::Any, contains: &str) {
        match err.downcast_ref::<&'static str>() {
            Some(msg) => assert!(
                msg.contains(contains),
                "failed: message \"{}\" does not contain \"{}\"",
                msg,
                contains
            ),
            None => panic!("incorrect downcast type"),
        }
    }

    #[test]
    fn test_panic_during_create() {
        let pool = ObjectPool::<TestItem>::new(0u32, 0, Some(1));

        // Panic during `create`.
        let err = std::panic::catch_unwind(|| {
            let _ = pool.get_ref(TestPanic);
        })
        .unwrap_err();

        check_error(&*err, "panicking on create");

        assert!(
            !pool.queue.is_poisoned(),
            "lock should be released while calling trait implementations"
        );

        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn test_panic_during_try_create() {
        let pool = ObjectPool::<TestItem>::new(0u32, 0, Some(1));

        // Panic during `try_create`.
        let err = std::panic::catch_unwind(|| {
            let _ = pool.try_get_ref(TestPanic);
        })
        .unwrap_err();

        check_error(&*err, "panicking on try_create");

        assert!(
            !pool.queue.is_poisoned(),
            "lock should be released while calling trait implementations"
        );

        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn test_panic_during_reset() {
        let pool = ObjectPool::<TestItem>::new(0u32, 0, Some(1));

        // Append a new item into the pool so it is full.
        let _ = pool.get_ref(0u32);
        assert_eq!(pool.len(), 1);

        let err = std::panic::catch_unwind(|| {
            let _ = pool.get_ref(TestPanic);
        })
        .unwrap_err();

        check_error(&*err, "panicking on reset");

        assert!(
            !pool.queue.is_poisoned(),
            "lock should be released while calling trait implementations"
        );

        assert_eq!(
            pool.len(),
            0,
            "we should not return a potentially torn object to the pool"
        );
    }

    #[test]
    fn test_panic_during_try_reset() {
        let pool = ObjectPool::<TestItem>::new(0u32, 0, Some(1));

        // Append a new item into the pool so it is full.
        let _ = pool.get_ref(0u32);
        assert_eq!(pool.len(), 1);

        let err = std::panic::catch_unwind(|| {
            let _ = pool.try_get_ref(TestPanic);
        })
        .unwrap_err();

        check_error(&*err, "panicking on try_reset");

        assert!(
            !pool.queue.is_poisoned(),
            "lock should be released while calling trait implementations"
        );

        assert_eq!(
            pool.len(),
            0,
            "we should not return a potentially torn object to the pool"
        );
    }

    // Panic on full drop - `ref` interface.
    #[test]
    fn test_panic_during_drop_ref() {
        let pool = ObjectPool::<TestItem>::new(0u32, 0, Some(1));

        // This sequence ensures that when we try to put the object behind `a` back
        // into the queue that it is dropped since the queue is full.
        let mut a = pool.get_ref(0u32);
        let _ = pool.get_ref(1u32);
        assert_eq!(pool.len(), 1);

        a.panic_on_drop = true;
        let err = std::panic::catch_unwind(move || std::mem::drop(a)).unwrap_err();
        check_error(&*err, "panicking on drop");

        assert!(
            !pool.queue.is_poisoned(),
            "lock should be released while calling object drop"
        );
        assert_eq!(pool.len(), 1);
    }

    // Panic on full drop - `Arc` interface.
    #[test]
    fn test_panic_during_drop_arc() {
        let pool = Arc::new(ObjectPool::<TestItem>::new(0u32, 0, Some(1)));

        // This sequence ensures that when we try to put the object behind `a` back
        // into the queue that it is dropped since the queue is full.
        let mut a = pool.get(0u32);
        let _ = pool.get(1u32);
        assert_eq!(pool.len(), 1);

        a.panic_on_drop = true;
        let err = std::panic::catch_unwind(move || std::mem::drop(a)).unwrap_err();
        check_error(&*err, "panicking on drop");

        assert!(
            !pool.queue.is_poisoned(),
            "lock should be released while calling object drop"
        );
        assert_eq!(pool.len(), 1);
    }

    // This test uses private member access to induce a poisoned state in the mutex.
    #[test]
    fn test_panic_recovery() {
        let pool = ObjectPool::<TestItem>::new(0u32, 1, Some(1));

        let err = std::panic::catch_unwind(|| {
            let _guard = pool.queue.lock();
            panic!("yeet");
        })
        .unwrap_err();

        check_error(&*err, "yeet");

        assert!(pool.queue.is_poisoned());

        let _ = pool.get_ref(1u32);
        assert!(!pool.queue.is_poisoned(), "poison should be cleared");
    }

    //-------//
    // Undef //
    //-------//

    #[test]
    fn test_undef() {
        let mut x: Vec<f32> = Vec::<f32>::create(Undef::new(10));
        assert_eq!(x.len(), 10);

        x.reset(Undef::new(0));
        assert_eq!(x.len(), 0);

        x.reset(Undef::new(20));
        assert_eq!(x.len(), 20);
    }

    // ─────────────────────────────────────────────────────────────────────
    // ThreadSpecificPool tests (all run across 5 parallel threads)
    // ─────────────────────────────────────────────────────────────────────

    const TSP_TEST_THREADS: usize = 5;

    /// Return a capacity large enough to give every thread (including those
    /// from the test harness and other tests that already incremented
    /// `NEXT_THREAD_INDEX`) a dedicated slot.
    fn tsp_safe_capacity() -> usize {
        NEXT_THREAD_INDEX.load(Ordering::Relaxed) + TSP_TEST_THREADS * 4
    }

    /// Helper: run `f` on `TSP_TEST_THREADS` parallel threads, each receiving
    /// a shared reference to `pool`. Panics from any thread are propagated.
    fn run_parallel<T: Send + Sync>(
        pool: &ThreadSpecificPool<T>,
        f: impl Fn(&ThreadSpecificPool<T>) + Send + Sync,
    ) {
        std::thread::scope(|s| {
            for _ in 0..TSP_TEST_THREADS {
                s.spawn(|| f(pool));
            }
        });
    }

    /// 1) Non-nested: each thread's dedicated slot has `in_use` transition
    ///    true→false cleanly across repeated acquire-release cycles.
    #[test]
    fn test_tsp_non_nested_in_use_flag() {
        let pool = ThreadSpecificPool::<TestItem>::new(Some(tsp_safe_capacity()));
        let accesses = std::sync::atomic::AtomicU64::new(0);
        let start = std::time::Instant::now();

        run_parallel(&pool, |pool| {
            let idx = thread_index();

            // First acquire: slot is created, in_use becomes true.
            {
                accesses.fetch_add(1, Ordering::Relaxed);
                let item = pool.get_ref(42u32);
                assert_eq!(*item.value, 42);
                if idx < pool.slots.len() {
                    assert!(pool.slots[idx].in_use.load(Ordering::Relaxed));
                }
            }
            // After drop, in_use must be false.
            if idx < pool.slots.len() {
                assert!(!pool.slots[idx].in_use.load(Ordering::Relaxed));
            }

            // Second acquire reuses the same slot (reset path, not create).
            {
                accesses.fetch_add(1, Ordering::Relaxed);
                let item = pool.get_ref(99u32);
                assert_eq!(*item.value, 99);
                if idx < pool.slots.len() {
                    assert!(pool.slots[idx].in_use.load(Ordering::Relaxed));
                }
            }
            if idx < pool.slots.len() {
                assert!(!pool.slots[idx].in_use.load(Ordering::Relaxed));
            }
        });
        let elapsed = start.elapsed();
        let total = accesses.load(Ordering::Relaxed);
        println!(
            "[test_tsp_non_nested_in_use_flag] threads={TSP_TEST_THREADS}, \
             accesses={total}, elapsed={elapsed:?}, \
             throughput={:.0} ops/sec",
            total as f64 / elapsed.as_secs_f64()
        );
    }

    /// 2) Nested acquire on each thread uses stride-offset slots. With
    ///    nesting_depth=2, primary slot is at `idx`, nested at `idx + stride`.
    #[test]
    fn test_tsp_nested_stride_offset() {
        let cap = tsp_safe_capacity();
        let pool = ThreadSpecificPool::<TestItem>::with_nesting(Some(cap), 2);
        let stride = pool.stride;
        let accesses = std::sync::atomic::AtomicU64::new(0);
        let start = std::time::Instant::now();

        run_parallel(&pool, |pool| {
            let idx = thread_index();
            if idx >= stride {
                // Thread index exceeds base slots — skip slot-level assertions
                // (this thread uses overflow). Still verify values are correct.
                accesses.fetch_add(2, Ordering::Relaxed);
                let outer = pool.get_ref(10u32);
                assert_eq!(*outer.value, 10);
                let inner = pool.get_ref(20u32);
                assert_eq!(*inner.value, 20);
                return;
            }

            accesses.fetch_add(2, Ordering::Relaxed);
            // Primary acquire → slot[idx].
            let outer = pool.get_ref(10u32);
            assert_eq!(*outer.value, 10);
            assert!(pool.slots[idx].in_use.load(Ordering::Relaxed));

            // Nested acquire → slot[idx + stride].
            let inner = pool.get_ref(20u32);
            assert_eq!(*inner.value, 20);
            assert!(pool.slots[idx + stride].in_use.load(Ordering::Relaxed));

            // Both slots are in_use simultaneously.
            assert!(pool.slots[idx].in_use.load(Ordering::Relaxed));
            assert!(pool.slots[idx + stride].in_use.load(Ordering::Relaxed));

            // Drop inner first → nested slot freed.
            drop(inner);
            assert!(!pool.slots[idx + stride].in_use.load(Ordering::Relaxed));
            assert!(pool.slots[idx].in_use.load(Ordering::Relaxed));

            // Drop outer → primary slot freed.
            drop(outer);
            assert!(!pool.slots[idx].in_use.load(Ordering::Relaxed));
        });
        let elapsed = start.elapsed();
        let total = accesses.load(Ordering::Relaxed);
        println!(
            "[test_tsp_nested_stride_offset] threads={TSP_TEST_THREADS}, \
             accesses={total}, elapsed={elapsed:?}, \
             throughput={:.0} ops/sec",
            total as f64 / elapsed.as_secs_f64()
        );
    }

    /// 3) Overflow fallback: with a tiny pool, excess threads are forced
    ///    through the Mutex-guarded overflow path.
    #[test]
    fn test_tsp_overflow_fallback() {
        // Only 1 slot — most of the 5 threads will use overflow.
        let pool = ThreadSpecificPool::<TestItem>::new(Some(1));
        let accesses = std::sync::atomic::AtomicU64::new(0);
        let start = std::time::Instant::now();

        run_parallel(&pool, |pool| {
            accesses.fetch_add(2, Ordering::Relaxed);
            // Each thread acquires twice while holding the first ref.
            let first = pool.get_ref(100u32);
            assert_eq!(*first.value, 100);

            // Second acquire while first is held — for threads whose index
            // fits in the slot, this overflows because nesting_depth=1. For
            // excess threads, both go through overflow.
            let second = pool.get_ref(200u32);
            assert_eq!(*second.value, 200);

            drop(second);
            drop(first);
        });

        let elapsed = start.elapsed();
        let total = accesses.load(Ordering::Relaxed);
        println!(
            "[test_tsp_overflow_fallback] threads={TSP_TEST_THREADS}, \
             accesses={total}, elapsed={elapsed:?}, \
             throughput={:.0} ops/sec",
            total as f64 / elapsed.as_secs_f64()
        );

        // After all threads finish, some objects should be in overflow.
        // (Exact count depends on how many threads exceeded stride=1.)
        // Just verify nothing panicked and pool is usable.
        let item = pool.get_ref(999u32);
        assert_eq!(*item.value, 999);
    }

    /// 3b) Overflow capacity bound: excess objects beyond `capacity` are
    ///     dropped, not accumulated, even under parallel pressure.
    #[test]
    fn test_tsp_overflow_capacity_bound() {
        // capacity=Some(2) → overflow queue holds at most 2 items.
        let pool = ThreadSpecificPool::<TestItem>::new(Some(2));
        let accesses = std::sync::atomic::AtomicU64::new(0);
        let start = std::time::Instant::now();

        run_parallel(&pool, |pool| {
            accesses.fetch_add(3, Ordering::Relaxed);
            // Each thread acquires 3 refs (holding the first to force overflow
            // for the others), then drops them.
            let hold = pool.get_ref(1u32);
            let a = pool.get_ref(2u32);
            let b = pool.get_ref(3u32);
            drop(a);
            drop(b);
            drop(hold);
        });

        let elapsed = start.elapsed();
        let total = accesses.load(Ordering::Relaxed);
        println!(
            "[test_tsp_overflow_capacity_bound] threads={TSP_TEST_THREADS}, \
             accesses={total}, elapsed={elapsed:?}, \
             throughput={:.0} ops/sec",
            total as f64 / elapsed.as_secs_f64()
        );

        // Overflow queue should not exceed capacity.
        assert!(lock_overflow(&pool.overflow).len() <= pool.capacity.unwrap_or(usize::MAX));
    }

    /// 4) Throughput: 5 threads each doing 100k acquire/release cycles.
    ///    Threads with a slot index that fits never touch the overflow path.
    #[test]
    fn test_tsp_multi_thread_throughput() {
        let pool = ThreadSpecificPool::<TestItem>::new(Some(tsp_safe_capacity()));
        let iterations = 100_000u32;
        let accesses = std::sync::atomic::AtomicU64::new(0);

        let start = std::time::Instant::now();
        run_parallel(&pool, |pool| {
            for i in 0..iterations {
                accesses.fetch_add(1, Ordering::Relaxed);
                let item = pool.get_ref(i);
                // Use the item to prevent optimisation.
                assert_eq!(*item.value, i);
            }
        });
        let elapsed = start.elapsed();
        let total = accesses.load(Ordering::Relaxed);
        println!(
            "[test_tsp_multi_thread_throughput] threads={TSP_TEST_THREADS}, \
             accesses={total}, elapsed={elapsed:?}, \
             throughput={:.0} ops/sec",
            total as f64 / elapsed.as_secs_f64()
        );

        // 5 threads × 100k iterations should complete well under 5 seconds.
        assert!(
            elapsed.as_secs() < 5,
            "throughput too slow: {elapsed:?} for {TSP_TEST_THREADS} threads × {iterations} iterations"
        );
    }

    /// 5) Nesting-collision prevention: with stride < thread count and
    ///    nesting_depth=2, excess threads (idx >= stride) must NOT use the
    ///    slot array — their primary slot index would collide with an
    ///    in-stride thread's nesting slot. Verifies no aliased `&mut T`.
    #[test]
    fn test_tsp_excess_thread_nesting_collision_prevention() {
        // thread_index() uses a global monotonic counter shared across all
        // tests running in parallel. We can't predict indices by reading
        // NEXT_THREAD_INDEX — other tests' threads may bump it concurrently.
        //
        // Strategy: spawn threads first so they each call thread_index() and
        // register their actual indices. Then construct the pool with a
        // stride that puts the first 3 indices in-slot and the rest in
        // overflow. Finally let all threads hammer the pool concurrently.
        let in_slot_count = 3;
        let excess_count = 3;
        let num_threads = in_slot_count + excess_count;
        let iterations: u32 = 1_000_000;

        let indices = Mutex::new(Vec::with_capacity(num_threads));
        let registered = std::sync::Barrier::new(num_threads + 1); // +1 for main
        let pool_ready = std::sync::Barrier::new(num_threads + 1);
        let pool_cell: std::sync::OnceLock<ThreadSpecificPool<TestItem>> =
            std::sync::OnceLock::new();
        let slot_accesses = std::sync::atomic::AtomicU64::new(0);
        let overflow_accesses = std::sync::atomic::AtomicU64::new(0);

        let start = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..num_threads {
                s.spawn(|| {
                    // Phase 1: register this thread's index.
                    let idx = thread_index();
                    indices.lock().unwrap().push(idx);
                    registered.wait();

                    // Phase 2: wait for main to construct the pool.
                    pool_ready.wait();
                    let pool = pool_cell.get().unwrap();
                    let uses_slot = idx < pool.stride;
                    let counter = if uses_slot {
                        &slot_accesses
                    } else {
                        &overflow_accesses
                    };

                    for i in 0..iterations {
                        // Acquire primary ref.
                        let outer = pool.get_ref(i);
                        assert_eq!(*outer.value, i);

                        // Acquire nested ref (same pool, re-entrant).
                        let inner = pool.get_ref(i.wrapping_add(1));
                        assert_eq!(*inner.value, i.wrapping_add(1));

                        // Verify both refs are distinct objects (no aliasing).
                        let outer_ptr: *const TestItem = &*outer;
                        let inner_ptr: *const TestItem = &*inner;
                        assert_ne!(
                            outer_ptr, inner_ptr,
                            "thread {idx} iter {i}: outer and inner must be distinct"
                        );

                        // Verify values weren't corrupted by another thread.
                        assert_eq!(*outer.value, i);
                        assert_eq!(*inner.value, i.wrapping_add(1));

                        counter.fetch_add(2, Ordering::Relaxed);

                        drop(inner);
                        drop(outer);
                    }
                });
            }

            // Main: wait for all threads to register, then build pool.
            registered.wait();

            let mut sorted = indices.lock().unwrap().clone();
            sorted.sort();
            // stride = one past the in_slot_count-th smallest index, so
            // exactly in_slot_count threads have idx < stride.
            let stride = sorted[in_slot_count - 1] + 1;
            pool_cell
                .set(ThreadSpecificPool::with_nesting(Some(stride), 2))
                .ok();

            // Release all threads to hammer the pool concurrently.
            pool_ready.wait();
        });
        let elapsed = start.elapsed();

        let slot_total = slot_accesses.load(Ordering::Relaxed);
        let overflow_total = overflow_accesses.load(Ordering::Relaxed);
        let total = slot_total + overflow_total;
        let expected_per_thread = iterations as u64 * 2; // 2 accesses per iteration
        println!(
            "[test_tsp_excess_thread_nesting_collision_prevention] \
             threads={num_threads} (slot={in_slot_count}, overflow={excess_count}), \
             accesses={total} (slot={slot_total}, overflow={overflow_total}), \
             elapsed={elapsed:?}, \
             throughput={:.0} ops/sec",
            total as f64 / elapsed.as_secs_f64()
        );

        // Verify that we actually exercised both code paths with expected counts.
        assert_eq!(
            slot_total,
            in_slot_count as u64 * expected_per_thread,
            "expected {} slot accesses",
            in_slot_count as u64 * expected_per_thread
        );
        assert_eq!(
            overflow_total,
            excess_count as u64 * expected_per_thread,
            "expected {} overflow accesses",
            excess_count as u64 * expected_per_thread
        );
    }
}
