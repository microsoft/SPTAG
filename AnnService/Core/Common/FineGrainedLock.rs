use crate::Core::common_data_structure::SizeType;
use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::OnceLock;

const FG_LOCK_MASK: usize = 4095;
const FG_LOCK_LEN: usize = FG_LOCK_MASK + 1;

const RW_STRIPE_MASK: usize = 65535;
const RW_STRIPE_LEN: usize = RW_STRIPE_MASK + 1;

/// 64-byte cache-line padded wrapper preventing false sharing across adjacent lock stripes.
#[repr(align(64))]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self(val)
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[inline]
pub fn hash_vid_slot(idx: SizeType) -> usize {
    let mut x = (idx as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as usize
}

/// Cache-line padded striped mutex pool (lazy-allocated so read-only `Dataset` instances pay 0 bytes).
pub struct FineGrainedLock {
    locks: OnceLock<Box<[CachePadded<Mutex<()>>]>>,
}

impl Default for FineGrainedLock {
    fn default() -> Self {
        Self::new()
    }
}

impl FineGrainedLock {
    pub const fn new() -> Self {
        Self {
            locks: OnceLock::new(),
        }
    }

    #[inline]
    fn stripes(&self) -> &[CachePadded<Mutex<()>>] {
        self.locks.get_or_init(|| {
            let mut v = Vec::with_capacity(FG_LOCK_LEN);
            for _ in 0..FG_LOCK_LEN {
                v.push(CachePadded::new(Mutex::new(())));
            }
            v.into_boxed_slice()
        })
    }

    #[inline]
    pub fn get(&self, idx: SizeType) -> &Mutex<()> {
        &self.stripes()[hash_vid_slot(idx) & FG_LOCK_MASK].0
    }

    #[inline]
    pub fn lock(&self, idx: SizeType) -> MutexGuard<'_, ()> {
        self.get(idx).lock()
    }
}

/// Cache-line padded 65,536-stripe `RwLock` array eliminating per-key `Mutex<HashMap>` + `Arc` contention
/// and providing canonical ascending stripe multi-locking for deadlock-free `Split`/`Merge`/`BatchAppend`.
pub struct FineGrainedRWLock {
    stripes: OnceLock<Box<[CachePadded<RwLock<()>>]>>,
}

impl Default for FineGrainedRWLock {
    fn default() -> Self {
        Self::new()
    }
}

impl FineGrainedRWLock {
    pub const BUCKET_COUNT: usize = RW_STRIPE_LEN;

    #[inline]
    pub fn bucket_index(idx: SizeType) -> usize {
        Self::slot_of(idx)
    }

    pub const fn new() -> Self {
        Self {
            stripes: OnceLock::new(),
        }
    }

    #[inline]
    fn pool(&self) -> &[CachePadded<RwLock<()>>] {
        self.stripes.get_or_init(|| {
            let mut v = Vec::with_capacity(RW_STRIPE_LEN);
            for _ in 0..RW_STRIPE_LEN {
                v.push(CachePadded::new(RwLock::new(())));
            }
            v.into_boxed_slice()
        })
    }

    #[inline]
    pub fn slot_of(idx: SizeType) -> usize {
        hash_vid_slot(idx) & RW_STRIPE_MASK
    }

    #[inline]
    pub fn get(&self, idx: SizeType) -> &RwLock<()> {
        &self.pool()[Self::slot_of(idx)].0
    }

    #[inline]
    pub fn read(&self, idx: SizeType) -> RwLockReadGuard<'_, ()> {
        self.get(idx).read()
    }

    #[inline]
    pub fn write(&self, idx: SizeType) -> RwLockWriteGuard<'_, ()> {
        self.get(idx).write()
    }

    #[inline]
    pub fn try_write(&self, idx: SizeType) -> Option<RwLockWriteGuard<'_, ()>> {
        self.get(idx).try_write()
    }

    #[inline]
    pub fn write_slot(&self, slot: usize) -> RwLockWriteGuard<'_, ()> {
        self.pool()[slot & RW_STRIPE_MASK].0.write()
    }

    #[inline]
    pub fn try_write_slot(&self, slot: usize) -> Option<RwLockWriteGuard<'_, ()>> {
        self.pool()[slot & RW_STRIPE_MASK].0.try_write()
    }

    /// Acquires exclusive write guards for all `ids` in strictly ascending deduplicated stripe order.
    /// Guarantees zero self-deadlock on stripe collisions and zero lock-order inversion across threads.
    pub fn write_many_ordered(&self, ids: &[SizeType]) -> Vec<RwLockWriteGuard<'_, ()>> {
        if ids.is_empty() {
            return Vec::new();
        }
        let pool = self.pool();
        let mut slots: Vec<usize> = ids.iter().map(|&id| Self::slot_of(id)).collect();
        slots.sort_unstable();
        slots.dedup();
        let mut guards = Vec::with_capacity(slots.len());
        for s in slots {
            guards.push(pool[s].0.write());
        }
        guards
    }
}

struct RetiredRaw<T>(*mut T);

// SAFETY: `RetiredRaw<T>` owns a heap allocation created via `Box::into_raw` and is only freed in `Drop`.
unsafe impl<T: Send> Send for RetiredRaw<T> {}

/// Lock-free read-mostly snapshot container (`0` reader atomic RMWs; single `Acquire` pointer load).
///
/// Old snapshots remain pinned as raw pointers until `ReadMostly<T>` itself drops (`&mut self`),
/// making `&self -> &T` borrows 100% sound under concurrent writers, Stacked Borrows, and ASAN.
pub struct ReadMostly<T> {
    ptr: AtomicPtr<T>,
    retired: Mutex<Vec<RetiredRaw<T>>>,
}

unsafe impl<T: Send + Sync> Send for ReadMostly<T> {}
unsafe impl<T: Send + Sync> Sync for ReadMostly<T> {}

impl<T: Default> Default for ReadMostly<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> ReadMostly<T> {
    pub fn new(initial: T) -> Self {
        let raw = Box::into_raw(Box::new(initial));
        Self {
            ptr: AtomicPtr::new(raw),
            retired: Mutex::new(Vec::new()),
        }
    }

    /// Lock-free `Acquire` load returning `&T` valid for `&self` lifetime (zero atomic RMW).
    #[inline]
    pub fn load(&self) -> &T {
        let p = self.ptr.load(Ordering::Acquire);
        debug_assert!(!p.is_null());
        unsafe { &*p }
    }

    /// Drop-in zero-lock alias for `load(&self)`.
    #[inline]
    pub fn read(&self) -> &T {
        self.load()
    }

    /// Publishes `new_val` atomically under the writer mutex, retiring the previous snapshot safely.
    pub fn store(&self, new_val: T) {
        let new_raw = Box::into_raw(Box::new(new_val));
        let mut guard = self.retired.lock();
        let old_raw = self.ptr.swap(new_raw, Ordering::AcqRel);
        if !old_raw.is_null() {
            guard.push(RetiredRaw(old_raw));
        }
    }

    /// Serializes a read-clone-modify-publish update under the writer mutex.
    pub fn update<R>(&self, f: impl FnOnce(&mut T) -> R) -> R
    where
        T: Clone,
    {
        let mut guard = self.retired.lock();
        let cur_ptr = self.ptr.load(Ordering::Acquire);
        let mut next_val = unsafe { (*cur_ptr).clone() };
        let out = f(&mut next_val);
        let new_raw = Box::into_raw(Box::new(next_val));
        let old_raw = self.ptr.swap(new_raw, Ordering::AcqRel);
        if !old_raw.is_null() {
            guard.push(RetiredRaw(old_raw));
        }
        out
    }

    /// Exclusive mutable access when `&mut self` is held.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        let p = *self.ptr.get_mut();
        unsafe { &mut *p }
    }
}

impl<T> Drop for ReadMostly<T> {
    fn drop(&mut self) {
        let cur = *self.ptr.get_mut();
        if !cur.is_null() {
            unsafe {
                drop(Box::from_raw(cur));
            }
        }
        for RetiredRaw(old) in self.retired.get_mut().drain(..) {
            if !old.is_null() {
                unsafe {
                    drop(Box::from_raw(old));
                }
            }
        }
    }
}
