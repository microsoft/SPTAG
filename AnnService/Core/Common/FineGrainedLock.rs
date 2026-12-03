use crate::Core::common_data_structure::SizeType;
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::sync::Arc;

const POOL_MASK: usize = 32767;
const POOL_LEN: usize = POOL_MASK + 1;

#[inline]
pub fn hash_vid_slot(idx: SizeType) -> usize {
    let key = idx as u64;
    let mixed = key
        .wrapping_mul(99991)
        .wrapping_add(key.rotate_left(2))
        .wrapping_add(101);
    (mixed as usize) & POOL_MASK
}

/// Exact counterpart to `SPTAG::COMMON::FineGrainedLock` (32,768 striped mutexes).
pub struct FineGrainedLock {
    locks: Box<[Mutex<()>]>,
}

impl Default for FineGrainedLock {
    fn default() -> Self {
        Self::new()
    }
}

impl FineGrainedLock {
    pub fn new() -> Self {
        let mut v = Vec::with_capacity(POOL_LEN);
        for _ in 0..POOL_LEN {
            v.push(Mutex::new(()));
        }
        Self {
            locks: v.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn get(&self, idx: SizeType) -> &Mutex<()> {
        &self.locks[hash_vid_slot(idx)]
    }
}

struct RwBucket {
    locks: Mutex<HashMap<SizeType, Arc<RwLock<()>>>>,
}

/// Exact counterpart to `SPTAG::COMMON::FineGrainedRWLock` (per-key `RwLock` sharded across 32,768 buckets).
pub struct FineGrainedRWLock {
    buckets: Box<[RwBucket]>,
}

impl Default for FineGrainedRWLock {
    fn default() -> Self {
        Self::new()
    }
}

impl FineGrainedRWLock {
    pub fn new() -> Self {
        let mut v = Vec::with_capacity(POOL_LEN);
        for _ in 0..POOL_LEN {
            v.push(RwBucket {
                locks: Mutex::new(HashMap::new()),
            });
        }
        Self {
            buckets: v.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn get(&self, idx: SizeType) -> Arc<RwLock<()>> {
        let b = &self.buckets[hash_vid_slot(idx)];
        let mut map = b.locks.lock();
        map.entry(idx)
            .or_insert_with(|| Arc::new(RwLock::new(())))
            .clone()
    }
}
