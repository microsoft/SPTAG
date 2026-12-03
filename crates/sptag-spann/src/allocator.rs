//! Phase 1 `IdMetaAllocator` seam isolating `m_dataAddLock`, `m_vectorSize`, and metadata allocation.
//! Owned by Wave 2 `w2-spann-dynamic`.

use parking_lot::{Mutex, MutexGuard};
use sptag_common::{ErrorCode, MetadataSet, SizeType, SptagResult};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Isolates `m_dataAddLock`, `m_vectorSize`, metadata `add_batch`, and layer capacity expansion
/// so `AddIndex` holds `add_lock` only for contiguous `[begin, end)` VID allocation before releasing it.
pub struct IdMetaAllocator {
    pub add_lock: Mutex<()>,
    vector_size: AtomicI64,

    pub add_index_diag_calls: AtomicU64,
    pub add_index_diag_vectors: AtomicU64,
    pub add_index_lock_wait_us: AtomicU64,
    pub add_index_lock_hold_us: AtomicU64,
    pub add_index_add_capacity_layer0_us: AtomicU64,
    pub add_index_add_capacity_upper_us: AtomicU64,
    pub add_index_metadata_us: AtomicU64,
    pub add_index_lock_wait_max_us: AtomicU64,
    pub add_index_lock_hold_max_us: AtomicU64,
}

impl Default for IdMetaAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl IdMetaAllocator {
    pub fn new() -> Self {
        Self {
            add_lock: Mutex::new(()),
            vector_size: AtomicI64::new(0),
            add_index_diag_calls: AtomicU64::new(0),
            add_index_diag_vectors: AtomicU64::new(0),
            add_index_lock_wait_us: AtomicU64::new(0),
            add_index_lock_hold_us: AtomicU64::new(0),
            add_index_add_capacity_layer0_us: AtomicU64::new(0),
            add_index_add_capacity_upper_us: AtomicU64::new(0),
            add_index_metadata_us: AtomicU64::new(0),
            add_index_lock_wait_max_us: AtomicU64::new(0),
            add_index_lock_hold_max_us: AtomicU64::new(0),
        }
    }

    pub fn with_vector_size(size: SizeType) -> Self {
        let alloc = Self::new();
        alloc.set_vector_size(size);
        alloc
    }

    #[inline]
    pub fn vector_size(&self) -> SizeType {
        self.vector_size.load(Ordering::Acquire) as SizeType
    }

    #[inline]
    pub fn set_vector_size(&self, size: SizeType) {
        self.vector_size.store(size.max(0) as i64, Ordering::Release);
    }

    /// Ensures `vector_size >= min_size` (used when replaying WAL entries during recovery).
    pub fn bump_vector_size_at_least(&self, min_size: SizeType) {
        let target = min_size.max(0) as i64;
        let mut cur = self.vector_size.load(Ordering::Acquire);
        while cur < target {
            match self.vector_size.compare_exchange_weak(
                cur,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Acquires `m_dataAddLock` (used by `RefineIndex` before acquiring `m_dataDeleteLock.write()`).
    #[inline]
    pub fn lock_add(&self) -> MutexGuard<'_, ()> {
        self.add_lock.lock()
    }

    #[inline]
    fn update_max(target: &AtomicU64, value: u64) {
        let mut cur = target.load(Ordering::Relaxed);
        while cur < value {
            match target.compare_exchange_weak(cur, value, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically allocates `[begin, end)` VIDs under `add_lock`, appends metadata, invokes
    /// `on_allocated(begin, end)` while still under `add_lock`, and releases `add_lock` before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_batch(
        &self,
        vector_num: SizeType,
        capacity: SizeType,
        index_metadata: Option<&Arc<dyn MetadataSet>>,
        input_metadata: Option<&Arc<dyn MetadataSet>>,
        meta_to_vec: Option<&mut HashMap<Vec<u8>, SizeType>>,
        on_allocated: impl FnOnce(SizeType, SizeType) -> SptagResult<(u64, u64)>,
    ) -> SptagResult<(SizeType, SizeType)> {
        if vector_num <= 0 {
            return Err(ErrorCode::EmptyData);
        }

        let wait_start = Instant::now();
        let _guard = self.add_lock.lock();
        let lock_acquired = Instant::now();
        let wait_us = lock_acquired.duration_since(wait_start).as_micros() as u64;

        let begin = self.vector_size();
        if begin <= 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        let max_cap = if capacity <= 0 { SizeType::MAX } else { capacity };
        if begin > max_cap - vector_num {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let end = begin + vector_num;

        let meta_start = Instant::now();
        if let Some(target_meta) = index_metadata {
            if let Some(src_meta) = input_metadata {
                target_meta.add_batch(src_meta.as_ref());
                if let Some(mapping) = meta_to_vec {
                    for vid in begin..end {
                        if let Some(m) = target_meta.get_metadata(vid) {
                            mapping.insert(m, vid);
                        }
                    }
                }
            } else {
                for _ in begin..end {
                    target_meta.add(&[]);
                }
            }
        }
        let meta_us = meta_start.elapsed().as_micros() as u64;

        let (cap_l0_us, cap_upper_us) = on_allocated(begin, end)?;
        self.set_vector_size(end);

        let hold_us = lock_acquired.elapsed().as_micros() as u64;
        drop(_guard);

        Self::update_max(&self.add_index_lock_wait_max_us, wait_us);
        Self::update_max(&self.add_index_lock_hold_max_us, hold_us);
        self.add_index_diag_vectors
            .fetch_add(vector_num as u64, Ordering::Relaxed);
        self.add_index_lock_wait_us
            .fetch_add(wait_us, Ordering::Relaxed);
        self.add_index_lock_hold_us
            .fetch_add(hold_us, Ordering::Relaxed);
        self.add_index_add_capacity_layer0_us
            .fetch_add(cap_l0_us, Ordering::Relaxed);
        self.add_index_add_capacity_upper_us
            .fetch_add(cap_upper_us, Ordering::Relaxed);
        self.add_index_metadata_us
            .fetch_add(meta_us, Ordering::Relaxed);
        self.add_index_diag_calls.fetch_add(1, Ordering::Relaxed);

        Ok((begin, end))
    }
}

