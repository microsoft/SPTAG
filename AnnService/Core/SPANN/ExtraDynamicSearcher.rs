//! SPFresh dynamic posting searcher (`ExtraDynamicSearcher<T>`): Split, Merge, Append, Reassign, GC, WAL, TiKV.
//! Owned by Wave 2 `w2-spann-dynamic`.

use crate::Core::SPANN::options::Options;
use crate::Core::SPANN::extra_static_searcher::ExtraStaticSearcher;
use crate::Core::SPANN::stats::{IndexStats, SearchStats};
use crate::Core::SPANN::iextra_searcher::{IExtraSearcher, SpannParentOps};
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use dashmap::DashMap;
use parking_lot::{Condvar, Mutex, RwLock, RwLockWriteGuard};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    AbortOperation, BasicResult, BasicVectorSet, Dataset, ErrorCode, FineGrainedRWLock,
    IVersionMap, JobThreadPool, KeyValueIO, PostingSizeRecord, QueryResult, SizeType, SptagResult,
    Storage, VectorElement, VectorIndex, VectorSetReader, VectorValueType, VersionReadPolicy,
    EPSILON, MAX_SIZE, PAGE_SIZE, VERSION_DELETED, VERSION_MASK, VERSION_UNINIT,
};
use crate::Core::Common::workspace::results_add_point;
use crate::Core::Graph::{
    kmeans_clustering, make_query_from_stored_code, query_add_point,
    query_sort_result, sort_selections, Edge, KmeansArgs,
};
use crate::Core::SPANN::Distributed::{
    hit_fault, resolve_insert_vids_with_coalescer, BatchAppendWAL, HeadSyncEntry, HeadSyncLog,
    HeadSyncOp, InsertDelivery, RemoteAppendRequest, RemoteLeaseGuard, RemoteLeaseTable,
    SplitWalHeader, StructuralChild, StructuralJournal, StructuralRecord, StructuralStage,
    VersionedHeadSyncEntry, VmReservationCoalescer, WorkerNode,
};
use crate::Core::SPANN::{FileIO, FileIOOptions, LocalVersionMap, MemoryKV, PersistentBuffer};
use crate::Core::SPANN::TikvVersionMap;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_IO_TIMEOUT: Duration = Duration::from_secs(60);
const VID_BYTES: usize = std::mem::size_of::<SizeType>();
const META_BYTES: usize = VID_BYTES + 1;

#[inline]
fn serialize_entry(dst: &mut [u8], vid: SizeType, version: u8, vec_bytes: &[u8]) {
    dst[..VID_BYTES].copy_from_slice(&vid.to_le_bytes());
    dst[VID_BYTES] = version;
    let n = vec_bytes.len().min(dst.len().saturating_sub(META_BYTES));
    dst[META_BYTES..META_BYTES + n].copy_from_slice(&vec_bytes[..n]);
}

#[inline]
fn parse_entry(entry: &[u8], vec_data_size: usize) -> (SizeType, u8, &[u8]) {
    let mut id_buf = [0u8; VID_BYTES];
    id_buf.copy_from_slice(&entry[..VID_BYTES]);
    let vid = SizeType::from_le_bytes(id_buf);
    let ver = entry[VID_BYTES];
    let vec_slice = &entry[META_BYTES..META_BYTES + vec_data_size];
    (vid, ver, vec_slice)
}

#[inline]
fn posting_contains_head(posting: &[u8], head_id: SizeType, vec_info_size: usize) -> bool {
    if vec_info_size == 0 {
        return false;
    }
    for chunk in posting.chunks_exact(vec_info_size) {
        let mut id_buf = [0u8; VID_BYTES];
        id_buf.copy_from_slice(&chunk[..VID_BYTES]);
        if SizeType::from_le_bytes(id_buf) == head_id {
            return true;
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn scan_posting_fast_ip_avx512(
    posting_slice: &[u8],
    vector_num: usize,
    vec_info_size: usize,
    vec_data_size: usize,
    fast_q: &crate::Core::Common::FastIpQuery256,
    lcb_scale: f32,
    local_vm_opt: Option<&LocalVersionMap>,
    version_map: &dyn IVersionMap,
    version_read_policy: VersionReadPolicy,
    need_stale_count: bool,
    deduper: &mut crate::Core::OptHashPosVector,
    results: &mut [BasicResult],
    result_num: usize,
    real_num: &mut i32,
    list_elements: &mut i32,
) {
    use std::arch::x86_64::*;

    let zhi0 = _mm512_loadu_si512(fast_q.hi_planes[0].as_ptr() as *const __m512i);
    let zhi1 = _mm512_loadu_si512(fast_q.hi_planes[1].as_ptr() as *const __m512i);
    let zhi2 = _mm512_loadu_si512(fast_q.hi_planes[2].as_ptr() as *const __m512i);
    let zhi3 = _mm512_loadu_si512(fast_q.hi_planes[3].as_ptr() as *const __m512i);
    let zlo0 = _mm512_loadu_si512(fast_q.lo_planes[0].as_ptr() as *const __m512i);
    let zlo1 = _mm512_loadu_si512(fast_q.lo_planes[1].as_ptr() as *const __m512i);
    let zlo2 = _mm512_loadu_si512(fast_q.lo_planes[2].as_ptr() as *const __m512i);
    let zlo3 = _mm512_loadu_si512(fast_q.lo_planes[3].as_ptr() as *const __m512i);
    let ones16 = _mm512_set1_epi16(1);
    let m03 = _mm512_set1_epi8(0x03);
    let m0f = _mm512_set1_epi8(0x0F);

    let inv_scale = fast_q.inv_scale;
    let k1_scaled = fast_q.k1_scaled;
    let neg_c_dot = fast_q.neg_centroid_dot;
    let pb = fast_q.packed_bytes;
    let is_2bit = fast_q.bits == 2;
    let base_ptr = posting_slice.as_ptr();

    let heap_len = result_num.min(results.len());
    if heap_len == 0 {
        return;
    }

    for ci in 0..vector_num {
        if ci + 2 < vector_num {
            let pf = base_ptr.add((ci + 2) * vec_info_size) as *const i8;
            _mm_prefetch(pf, _MM_HINT_T0);
            if vec_info_size > 64 {
                _mm_prefetch(pf.add(64), _MM_HINT_T0);
            }
        }

        let chunk = &posting_slice[ci * vec_info_size..(ci + 1) * vec_info_size];
        let (vid, entry_ver, vec_bytes) = parse_entry(chunk, vec_data_size);
        if vid < 0 {
            *real_num -= 1;
            *list_elements -= 1;
            continue;
        }

        if need_stale_count {
            let cur_ver = match local_vm_opt {
                Some(lvm) => lvm.fast_get_version(vid),
                None => version_map.get_version_with_policy(vid, version_read_policy),
            };
            if cur_ver == VERSION_DELETED {
                *real_num -= 1;
                *list_elements -= 1;
                continue;
            }
            if cur_ver != entry_ver {
                *real_num -= 1;
            }
            if deduper.check_and_set(vid) {
                *list_elements -= 1;
                continue;
            }
        }

        let c_ptr = vec_bytes.as_ptr();
        let (c0, c1, c2, c3) = if is_2bit {
            let zc = _mm512_loadu_si512(c_ptr as *const __m512i);
            (
                _mm512_and_si512(zc, m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 2), m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 4), m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 6), m03),
            )
        } else {
            let zc0 = _mm512_loadu_si512(c_ptr as *const __m512i);
            let zc1 = _mm512_loadu_si512(c_ptr.add(64) as *const __m512i);
            (
                _mm512_and_si512(zc0, m0f),
                _mm512_and_si512(_mm512_srli_epi16(zc0, 4), m0f),
                _mm512_and_si512(zc1, m0f),
                _mm512_and_si512(_mm512_srli_epi16(zc1, 4), m0f),
            )
        };

        let hi16 = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c0, zhi0),
                _mm512_maddubs_epi16(c1, zhi1),
            ),
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c2, zhi2),
                _mm512_maddubs_epi16(c3, zhi3),
            ),
        );
        let lo16 = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c0, zlo0),
                _mm512_maddubs_epi16(c1, zlo1),
            ),
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c2, zlo2),
                _mm512_maddubs_epi16(c3, zlo3),
            ),
        );
        let hi32 = _mm512_madd_epi16(hi16, ones16);
        let lo32 = _mm512_madd_epi16(lo16, ones16);
        let tot32 = _mm512_add_epi32(_mm512_slli_epi32(hi32, 7), lo32);
        let ip = (_mm512_reduce_add_epi32(tot32) as f32) * inv_scale;

        let f_rescale = f32::from_bits((c_ptr.add(pb + 4) as *const u32).read_unaligned().to_le());
        let ip_add = f32::from_bits((c_ptr.add(pb + 20) as *const u32).read_unaligned().to_le());
        let mut dist = ip_add + neg_c_dot + (0.5_f32 * f_rescale) * (ip + k1_scaled);
        if lcb_scale != 0.0 {
            let f_error = f32::from_bits((c_ptr.add(pb + 8) as *const u32).read_unaligned().to_le());
            dist -= lcb_scale * f_error;
        }

        if !need_stale_count {
            let worst = results[0].dist;
            if dist > worst || (dist == worst && vid >= results[0].vid) {
                continue;
            }
            let cur_ver = match local_vm_opt {
                Some(lvm) => lvm.fast_get_version(vid),
                None => version_map.get_version_with_policy(vid, version_read_policy),
            };
            if cur_ver == VERSION_DELETED {
                *real_num -= 1;
                *list_elements -= 1;
                continue;
            }
            if deduper.check_and_set(vid) {
                *list_elements -= 1;
                continue;
            }
        }

        let _ = results_add_point(results, heap_len, vid, dist);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn scan_posting_fast_ip_tikv_avx512(
    posting_slice: &[u8],
    vector_num: usize,
    vec_info_size: usize,
    vec_data_size: usize,
    fast_q: &crate::Core::Common::FastIpQuery256,
    lcb_scale: f32,
    defer_dedup: bool,
    check_vm: bool,
    deduper: &mut crate::Core::OptHashPosVector,
    tikv_candidates: &mut Vec<(SizeType, Option<u8>, f32)>,
    results: &mut [BasicResult],
    result_num: usize,
    real_num: &mut i32,
    list_elements: &mut i32,
) {
    use std::arch::x86_64::*;

    let zhi0 = _mm512_loadu_si512(fast_q.hi_planes[0].as_ptr() as *const __m512i);
    let zhi1 = _mm512_loadu_si512(fast_q.hi_planes[1].as_ptr() as *const __m512i);
    let zhi2 = _mm512_loadu_si512(fast_q.hi_planes[2].as_ptr() as *const __m512i);
    let zhi3 = _mm512_loadu_si512(fast_q.hi_planes[3].as_ptr() as *const __m512i);
    let zlo0 = _mm512_loadu_si512(fast_q.lo_planes[0].as_ptr() as *const __m512i);
    let zlo1 = _mm512_loadu_si512(fast_q.lo_planes[1].as_ptr() as *const __m512i);
    let zlo2 = _mm512_loadu_si512(fast_q.lo_planes[2].as_ptr() as *const __m512i);
    let zlo3 = _mm512_loadu_si512(fast_q.lo_planes[3].as_ptr() as *const __m512i);
    let ones16 = _mm512_set1_epi16(1);
    let m03 = _mm512_set1_epi8(0x03);
    let m0f = _mm512_set1_epi8(0x0F);

    let inv_scale = fast_q.inv_scale;
    let k1_scaled = fast_q.k1_scaled;
    let neg_c_dot = fast_q.neg_centroid_dot;
    let pb = fast_q.packed_bytes;
    let is_2bit = fast_q.bits == 2;
    let base_ptr = posting_slice.as_ptr();
    let heap_len = result_num.min(results.len());

    for ci in 0..vector_num {
        if ci + 2 < vector_num {
            let pf = base_ptr.add((ci + 2) * vec_info_size) as *const i8;
            _mm_prefetch(pf, _MM_HINT_T0);
            if vec_info_size > 64 {
                _mm_prefetch(pf.add(64), _MM_HINT_T0);
            }
        }

        let chunk = &posting_slice[ci * vec_info_size..(ci + 1) * vec_info_size];
        let (vid, entry_ver, vec_bytes) = parse_entry(chunk, vec_data_size);
        if vid < 0 {
            *real_num -= 1;
            *list_elements -= 1;
            continue;
        }
        if !defer_dedup && deduper.check_and_set(vid) {
            *list_elements -= 1;
            continue;
        }

        let c_ptr = vec_bytes.as_ptr();
        let (c0, c1, c2, c3) = if is_2bit {
            let zc = _mm512_loadu_si512(c_ptr as *const __m512i);
            (
                _mm512_and_si512(zc, m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 2), m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 4), m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 6), m03),
            )
        } else {
            let zc0 = _mm512_loadu_si512(c_ptr as *const __m512i);
            let zc1 = _mm512_loadu_si512(c_ptr.add(64) as *const __m512i);
            (
                _mm512_and_si512(zc0, m0f),
                _mm512_and_si512(_mm512_srli_epi16(zc0, 4), m0f),
                _mm512_and_si512(zc1, m0f),
                _mm512_and_si512(_mm512_srli_epi16(zc1, 4), m0f),
            )
        };

        let hi16 = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c0, zhi0),
                _mm512_maddubs_epi16(c1, zhi1),
            ),
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c2, zhi2),
                _mm512_maddubs_epi16(c3, zhi3),
            ),
        );
        let lo16 = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c0, zlo0),
                _mm512_maddubs_epi16(c1, zlo1),
            ),
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c2, zlo2),
                _mm512_maddubs_epi16(c3, zlo3),
            ),
        );
        let hi32 = _mm512_madd_epi16(hi16, ones16);
        let lo32 = _mm512_madd_epi16(lo16, ones16);
        let tot32 = _mm512_add_epi32(_mm512_slli_epi32(hi32, 7), lo32);
        let ip = (_mm512_reduce_add_epi32(tot32) as f32) * inv_scale;

        let f_rescale = f32::from_bits((c_ptr.add(pb + 4) as *const u32).read_unaligned().to_le());
        let ip_add = f32::from_bits((c_ptr.add(pb + 20) as *const u32).read_unaligned().to_le());
        let mut dist = ip_add + neg_c_dot + (0.5_f32 * f_rescale) * (ip + k1_scaled);
        if lcb_scale != 0.0 {
            let f_error = f32::from_bits((c_ptr.add(pb + 8) as *const u32).read_unaligned().to_le());
            dist -= lcb_scale * f_error;
        }

        if check_vm {
            tikv_candidates.push((vid, Some(entry_ver), dist));
        } else if heap_len > 0 {
            let _ = results_add_point(results, heap_len, vid, dist);
        }
    }
}

struct AppendBatchWaiter {
    pairs: Mutex<Vec<(SizeType, Vec<u8>)>>,
    disable_split: bool,
    done: Mutex<Option<bool>>, // Some(true) = committed in combined wave, Some(false) = fallback to individual
    cv: Condvar,
}

impl AppendBatchWaiter {
    fn finish(&self, committed: bool) {
        *self.done.lock() = Some(committed);
        self.cv.notify_all();
    }
}

struct LocalAppendCoalescerState {
    active_committers: usize,
    waiters: std::collections::VecDeque<Arc<AppendBatchWaiter>>,
}

struct LocalAppendCoalescer {
    state: Mutex<LocalAppendCoalescerState>,
}

impl LocalAppendCoalescer {
    const MAX_INFLIGHT_COMMITTERS: usize = 6;
    const MAX_COMBINED_HEADS: usize = 2560;

    fn new() -> Self {
        Self {
            state: Mutex::new(LocalAppendCoalescerState {
                active_committers: 0,
                waiters: std::collections::VecDeque::new(),
            }),
        }
    }
}

struct DynamicSearcherInner<T: VectorElement> {
    layer: usize,
    parent: Arc<dyn SpannParentOps>,
    baseline_db: Arc<dyn KeyValueIO>,
    db_slot: RwLock<Arc<dyn KeyValueIO>>,
    // Keep a mutation on one binding, including nested append -> split calls.
    binding: RwLock<()>,
    version_map: Arc<dyn IVersionMap>,
    tikv_vm: Option<Arc<TikvVersionMap>>,
    local_version_map: Option<Arc<LocalVersionMap>>,
    is_distributed_vm: bool,
    vm_coalescer: VmReservationCoalescer,
    local_append_coalescer: LocalAppendCoalescer,
    worker: RwLock<Option<Arc<WorkerNode>>>,
    remote_lease_table: Arc<RemoteLeaseTable>,
    head_sync_log: RwLock<Option<Arc<HeadSyncLog>>>,
    topology_shards: AtomicI32,
    structural_journal: RwLock<Option<Arc<StructuralJournal>>>,
    structural_stop: Arc<AtomicBool>,
    structural_scan: Arc<AtomicBool>,
    structural_thread: Mutex<Option<JoinHandle<()>>>,
    routed_remote_heads: AtomicU64,
    posting_sizes: PostingSizeRecord,
    head_vectors: DashMap<SizeType, Vec<u8>>,
    head_vectors_cached: AtomicUsize,
    rw_locks: FineGrainedRWLock,
    stats: IndexStats,
    wal: RwLock<Option<Arc<PersistentBuffer>>>,

    split_list: DashMap<SizeType, i32>,
    active_splits: DashMap<SizeType, ()>,
    split_jobs_in_flight: AtomicUsize,
    total_split_submitted: AtomicUsize,
    total_split_completed: AtomicUsize,
    total_split_time_us: AtomicU64,
    max_split_time_us: AtomicU64,

    merge_list: DashMap<SizeType, bool>,
    merge_jobs_in_flight: AtomicUsize,
    total_merge_submitted: AtomicUsize,
    total_merge_completed: AtomicUsize,

    append_jobs_in_flight: AtomicUsize,
    total_append_submitted: AtomicUsize,
    total_append_completed: AtomicUsize,
    total_append_count: AtomicUsize,
    pending_appends: DashMap<SizeType, Vec<u8>>,
    bg_ws_pool: crossbeam_queue::SegQueue<ExtraWorkSpace>,

    reassign_jobs_in_flight: AtomicUsize,
    total_reassign_submitted: AtomicUsize,
    total_reassign_completed: AtomicUsize,

    pool_initialized: Mutex<bool>,
    split_pool: JobThreadPool,
    reassign_pool: JobThreadPool,
    use_separate_reassign_pool: AtomicBool,

    vector_data_size: AtomicUsize,
    vector_info_size: AtomicUsize,
    posting_size_limit: AtomicUsize,
    buffer_size_limit: AtomicUsize,
    merge_threshold: AtomicI32,
    hard_latency_limit_us: AtomicU64,
    async_status: AtomicU8,

    /// Callback invoked on WAL replay to advance parent `IdMetaAllocator` if needed.
    max_replayed_vid: AtomicI32,
    _marker: PhantomData<T>,
}

/// Rust port of `SPTAG::SPANN::ExtraDynamicSearcher<ValueType>`.
pub struct ExtraDynamicSearcher<T: VectorElement> {
    inner: Arc<DynamicSearcherInner<T>>,
}

impl<T: VectorElement> Drop for ExtraDynamicSearcher<T> {
    fn drop(&mut self) {
        self.inner.shutdown_workers();
    }
}

pub(crate) enum BuildVectorSource {
    #[cfg(target_os = "linux")]
    Mmap {
        ptr: *mut libc::c_void,
        map_len: usize,
        header_len: usize,
        count: SizeType,
        dim: crate::Core::DimensionType,
        vt: VectorValueType,
        per_vec_bytes: usize,
    },
    Owned(BasicVectorSet),
}

unsafe impl Send for BuildVectorSource {}
unsafe impl Sync for BuildVectorSource {}

impl Drop for BuildVectorSource {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let BuildVectorSource::Mmap { ptr, map_len, .. } = *self {
            if !ptr.is_null() && map_len > 0 {
                unsafe {
                    let _ = libc::munmap(ptr, map_len);
                }
            }
        }
    }
}

impl BuildVectorSource {
    #[cfg(target_os = "linux")]
    pub(crate) fn try_mmap_default(
        path: &Path,
        expected_vt: VectorValueType,
        expected_dim: crate::Core::DimensionType,
    ) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(path).ok()?;
        let file_len = f.metadata().ok()?.len() as usize;
        let header_len =
            std::mem::size_of::<SizeType>() + std::mem::size_of::<crate::Core::DimensionType>();
        if file_len < header_len {
            return None;
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return None;
        }
        unsafe {
            let _ = libc::madvise(ptr, file_len, libc::MADV_SEQUENTIAL);
        }
        let hdr = unsafe { std::slice::from_raw_parts(ptr as *const u8, header_len) };
        let count = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as SizeType;
        let dim = i32::from_le_bytes([
            hdr[header_len - 4],
            hdr[header_len - 3],
            hdr[header_len - 2],
            hdr[header_len - 1],
        ]);
        if count <= 0 || dim <= 0 || (expected_dim > 0 && dim != expected_dim) {
            unsafe {
                let _ = libc::munmap(ptr, file_len);
            }
            return None;
        }
        let per_vec_bytes = (dim as usize) * expected_vt.element_size();
        let needed = header_len.checked_add((count as usize).checked_mul(per_vec_bytes)?)?;
        if file_len < needed {
            unsafe {
                let _ = libc::munmap(ptr, file_len);
            }
            return None;
        }
        Some(BuildVectorSource::Mmap {
            ptr,
            map_len: file_len,
            header_len,
            count,
            dim,
            vt: expected_vt,
            per_vec_bytes,
        })
    }

    #[inline]
    pub(crate) fn count(&self) -> SizeType {
        match self {
            #[cfg(target_os = "linux")]
            BuildVectorSource::Mmap { count, .. } => *count,
            BuildVectorSource::Owned(vs) => vs.count(),
        }
    }

    #[inline]
    pub(crate) fn dimension(&self) -> crate::Core::DimensionType {
        match self {
            #[cfg(target_os = "linux")]
            BuildVectorSource::Mmap { dim, .. } => *dim,
            BuildVectorSource::Owned(vs) => vs.dimension(),
        }
    }

    #[inline]
    pub(crate) fn value_type(&self) -> VectorValueType {
        match self {
            #[cfg(target_os = "linux")]
            BuildVectorSource::Mmap { vt, .. } => *vt,
            BuildVectorSource::Owned(vs) => vs.value_type(),
        }
    }

    #[inline]
    pub(crate) fn per_vector_data_size(&self) -> usize {
        match self {
            #[cfg(target_os = "linux")]
            BuildVectorSource::Mmap { per_vec_bytes, .. } => *per_vec_bytes,
            BuildVectorSource::Owned(vs) => vs.per_vector_data_size(),
        }
    }

    #[inline]
    pub(crate) fn data(&self) -> &[u8] {
        match self {
            #[cfg(target_os = "linux")]
            BuildVectorSource::Mmap {
                ptr,
                header_len,
                count,
                per_vec_bytes,
                ..
            } => unsafe {
                std::slice::from_raw_parts(
                    (*ptr as *const u8).add(*header_len),
                    (*count as usize) * (*per_vec_bytes),
                )
            },
            BuildVectorSource::Owned(vs) => vs.data(),
        }
    }

    #[inline]
    fn get_vector(&self, idx: SizeType) -> Option<&[u8]> {
        if idx < 0 || idx >= self.count() {
            return None;
        }
        let pvb = self.per_vector_data_size();
        let s = (idx as usize) * pvb;
        Some(&self.data()[s..s + pvb])
    }
}

impl<T: VectorElement> ExtraDynamicSearcher<T> {
    pub fn new(
        opts: &mut Options,
        layer: usize,
        parent: Arc<dyn SpannParentOps>,
        db: Option<Arc<dyn KeyValueIO>>,
    ) -> SptagResult<Self> {
        let vec_data_size = {
            let s = parent.stored_vector_bytes();
            if s > 0 {
                s
            } else {
                (opts.dim.max(1) as usize) * std::mem::size_of::<T>()
            }
        };
        let vec_info_size = META_BYTES + vec_data_size;
        let min_pages = ((opts.posting_vector_limit.max(1) as usize) * vec_info_size)
            .div_ceil(PAGE_SIZE) as i32;
        if opts.posting_page_limit < min_pages {
            opts.posting_page_limit = min_pages;
        }
        opts.search_posting_page_limit = opts.posting_page_limit;

        let posting_size_limit =
            ((opts.posting_page_limit.max(1) as usize) * PAGE_SIZE / vec_info_size).max(2);
        let buffer_size_limit =
            ((opts.buffer_length.max(1) as usize) * PAGE_SIZE / vec_info_size).max(1);

        let resolved_db = match db {
            Some(d) => d,
            None => parent.prepare_db(layer)?,
        };

        let (version_map, tikv_vm, local_version_map, is_distributed_vm): (
            Arc<dyn IVersionMap>,
            Option<Arc<TikvVersionMap>>,
            Option<Arc<LocalVersionMap>>,
            bool,
        ) = if opts.storage == Storage::TIKVIO && opts.distributed_version_map {
            let tvm = Arc::new(TikvVersionMap::with_sharding(
                Arc::clone(&resolved_db),
                layer as i32,
                opts.tikv_hash_shard_keys,
            ));
            (Arc::clone(&tvm) as Arc<dyn IVersionMap>, Some(tvm), None, true)
        } else {
            let lvm = Arc::new(LocalVersionMap::new());
            let vm_dyn: Arc<dyn IVersionMap> = Arc::clone(&lvm) as Arc<dyn IVersionMap>;
            (vm_dyn, None, Some(lvm), false)
        };

        let latency_us = ((opts.latency_limit.max(1.0) * 1000.0) as u64).max(1000);
        let remote_ttl = opts.remote_lock_ttl_ms.max(100);

        let inner = Arc::new(DynamicSearcherInner {
            layer,
            parent,
            baseline_db: Arc::clone(&resolved_db),
            db_slot: RwLock::new(resolved_db),
            binding: RwLock::new(()),
            version_map,
            tikv_vm,
            local_version_map,
            is_distributed_vm,
            vm_coalescer: VmReservationCoalescer::new(),
            local_append_coalescer: LocalAppendCoalescer::new(),
            worker: RwLock::new(None),
            remote_lease_table: Arc::new(RemoteLeaseTable::new(
                FineGrainedRWLock::BUCKET_COUNT,
                remote_ttl,
            )),
            head_sync_log: RwLock::new(None),
            topology_shards: AtomicI32::new(1),
            structural_journal: RwLock::new(None),
            structural_stop: Arc::new(AtomicBool::new(false)),
            structural_scan: Arc::new(AtomicBool::new(true)),
            structural_thread: Mutex::new(None),
            routed_remote_heads: AtomicU64::new(0),
            posting_sizes: PostingSizeRecord::new(),
            head_vectors: DashMap::new(),
            head_vectors_cached: AtomicUsize::new(0),
            rw_locks: FineGrainedRWLock::new(),
            stats: IndexStats::default(),
            wal: RwLock::new(None),
            split_list: DashMap::new(),
            active_splits: DashMap::new(),
            split_jobs_in_flight: AtomicUsize::new(0),
            total_split_submitted: AtomicUsize::new(0),
            total_split_completed: AtomicUsize::new(0),
            total_split_time_us: AtomicU64::new(0),
            max_split_time_us: AtomicU64::new(0),
            merge_list: DashMap::new(),
            merge_jobs_in_flight: AtomicUsize::new(0),
            total_merge_submitted: AtomicUsize::new(0),
            total_merge_completed: AtomicUsize::new(0),
            append_jobs_in_flight: AtomicUsize::new(0),
            total_append_submitted: AtomicUsize::new(0),
            total_append_completed: AtomicUsize::new(0),
            total_append_count: AtomicUsize::new(0),
            pending_appends: DashMap::new(),
            bg_ws_pool: crossbeam_queue::SegQueue::new(),
            reassign_jobs_in_flight: AtomicUsize::new(0),
            total_reassign_submitted: AtomicUsize::new(0),
            total_reassign_completed: AtomicUsize::new(0),
            pool_initialized: Mutex::new(false),
            split_pool: JobThreadPool::uninitialized(),
            reassign_pool: JobThreadPool::uninitialized(),
            use_separate_reassign_pool: AtomicBool::new(false),
            vector_data_size: AtomicUsize::new(vec_data_size),
            vector_info_size: AtomicUsize::new(vec_info_size),
            posting_size_limit: AtomicUsize::new(posting_size_limit),
            buffer_size_limit: AtomicUsize::new(buffer_size_limit),
            merge_threshold: AtomicI32::new(opts.merge_threshold),
            hard_latency_limit_us: AtomicU64::new(latency_us),
            async_status: AtomicU8::new(0),
            max_replayed_vid: AtomicI32::new(-1),
            _marker: PhantomData,
        });

        if opts.update {
            inner.ensure_workers(opts.append_thread_num, opts.reassign_thread_num);
        }

        Ok(Self { inner })
    }

    pub fn layer(&self) -> usize {
        self.inner.layer
    }

    pub fn db(&self) -> Arc<dyn KeyValueIO> {
        self.inner.db()
    }

    pub fn baseline_db(&self) -> &Arc<dyn KeyValueIO> {
        &self.inner.baseline_db
    }

    pub fn worker(&self) -> Option<Arc<WorkerNode>> {
        self.inner.worker.read().clone()
    }

    pub fn remote_lease_table(&self) -> &Arc<RemoteLeaseTable> {
        &self.inner.remote_lease_table
    }

    pub fn head_sync_log(&self) -> Option<Arc<HeadSyncLog>> {
        self.inner.head_sync_log.read().clone()
    }

    pub(crate) fn prepare_head_cut(&self, log: &HeadSyncLog, slots: i32) -> SptagResult<()> {
        let count = log.partition_count(slots)?;
        let shards = log.shard_extent(count)?;
        let (cut, entries) = log.read_base_cut(shards).ok_or(ErrorCode::DiskIOFail)?;
        if let Some(current) = self.head_sync_log() {
            return current.catch_up();
        }
        if cut.values().any(|&v| v > 0) {
            let opts = self.inner.parent.get_options_snapshot();
            let installed = if opts.persistent_buffer_path.is_empty() || opts.persistent_buffer_path == ":memory:" {
                entries.iter().all(|ve| self.inner.apply_head_sync_entry(&ve.entry))
            } else {
                self.inner.parent.install_head_snapshot(&entries, &cut, 0, false)
            };
            if !installed {
                return Err(ErrorCode::DiskIOFail);
            }
        }
        Ok(())
    }

    pub fn set_worker(&self, router: Option<Arc<WorkerNode>>) -> SptagResult<()> {
        self.inner.set_worker(router)
    }

    pub fn allocate_global_vid(&self, local_vid: SizeType) -> SizeType {
        self.inner.allocate_global_vid(local_vid)
    }

    pub fn parent(&self) -> &Arc<dyn SpannParentOps> {
        &self.inner.parent
    }

    pub fn stats(&self) -> &IndexStats {
        &self.inner.stats
    }

    pub fn version_map(&self) -> &Arc<dyn IVersionMap> {
        &self.inner.version_map
    }

    pub(crate) fn try_contain_samples(
        &self,
        ids: &[SizeType],
        policy: VersionReadPolicy,
    ) -> SptagResult<Vec<u8>> {
        let mut contains = vec![0u8; ids.len()];
        let limit = if let Some(vm) = &self.inner.tikv_vm {
            let count = vm.count();
            if ids.iter().any(|&id| id >= count) {
                vm.durable_count()?
            } else {
                count
            }
        } else {
            SizeType::MAX
        };
        let mut valid_ids = Vec::with_capacity(ids.len());
        let mut valid_indices = Vec::with_capacity(ids.len());
        for (i, &id) in ids.iter().enumerate() {
            if id >= 0 && id < limit {
                valid_ids.push(id);
                valid_indices.push(i);
            }
        }
        let versions = self.inner.checked_versions(&valid_ids, policy)?;
        for (idx, ver) in valid_indices.into_iter().zip(versions) {
            contains[idx] = u8::from(ver != VERSION_DELETED);
        }
        Ok(contains)
    }

    pub fn posting_size_limit(&self) -> usize {
        self.inner.posting_size_limit.load(Ordering::Acquire)
    }

    pub fn max_replayed_vid(&self) -> i32 {
        self.inner.max_replayed_vid.load(Ordering::Acquire)
    }

    pub fn max_known_vid(&self) -> i32 {
        let mut mx = self.inner.max_replayed_vid.load(Ordering::Acquire);
        if let Some(ref vm) = self.inner.tikv_vm {
            mx = mx.max(vm.max_vid());
        }
        mx
    }

    pub fn refresh_distributed_metadata(&self) -> SptagResult<()> {
        if let Some(ref vm) = self.inner.tikv_vm {
            vm.load_metadata_from_tikv()?;
        }
        Ok(())
    }

    pub fn split(
        &self,
        ws: &mut ExtraWorkSpace,
        head_id: SizeType,
        require_lock: bool,
    ) -> SptagResult<()> {
        self.inner.split(ws, head_id, require_lock)
    }

    pub fn merge_postings(&self, ws: &mut ExtraWorkSpace, head_id: SizeType) -> SptagResult<()> {
        self.inner.merge_postings(ws, head_id)
    }

    pub fn split_async(&self, head_id: SizeType, posting_size: i32) {
        self.inner.split_async(head_id, posting_size);
    }

    pub fn merge_async(&self, head_id: SizeType) {
        self.inner.merge_async(head_id);
    }

    pub fn maintenance_result(&self) -> SptagResult<()> {
        if self.inner.async_status.load(Ordering::Acquire) == 0 {
            Ok(())
        } else {
            Err(ErrorCode::DiskIOFail)
        }
    }
}

impl<T: VectorElement> DynamicSearcherInner<T> {
    #[inline]
    fn db(&self) -> Arc<dyn KeyValueIO> {
        Arc::clone(&*self.db_slot.read())
    }

    /// Writes `next_bytes` to posting `id`, using atomic single-key `compare_and_swap_posting`
    /// against `expected_opt` (`None` = must not exist yet, `Some(prev)` = must equal `prev`)
    /// whenever the active storage backend supports posting CAS (`TikvIo`, `MemoryKV`, `FaultStorage`).
    /// Prevents a paused/zombie former owner (`docker pause` / `SIGSTOP`) from overwriting a
    /// new owner's committed posting mutations after lease takeover.
    fn put_expected_posting(
        &self,
        id: SizeType,
        expected_opt: Option<&[u8]>,
        next_bytes: &[u8],
        timeout: Duration,
    ) -> SptagResult<()> {
        let cur_db = self.db();
        let db_k = self.db_key(id);
        let (absent, prev) = match expected_opt {
            Some(p) => (false, p),
            None => (true, &[][..]),
        };
        match cur_db.compare_and_swap_posting(db_k, next_bytes, absent, prev, timeout) {
            Ok(cas) => {
                if cas.swapped || (!cas.actual_not_exist && cas.actual_value.as_slice() == next_bytes) {
                    Ok(())
                } else {
                    Err(ErrorCode::KeyConflict)
                }
            }
            Err(ErrorCode::Undefined) if self.worker.read().is_none() => cur_db.put(db_k, next_bytes, timeout),
            Err(e) => Err(e),
        }
    }

    #[inline]
    fn vec_data_size(&self) -> usize {
        self.vector_data_size.load(Ordering::Acquire)
    }

    #[inline]
    fn vec_info_size(&self) -> usize {
        self.vector_info_size.load(Ordering::Acquire)
    }

    #[inline]
    fn posting_limit(&self) -> usize {
        self.posting_size_limit.load(Ordering::Acquire)
    }

    #[inline]
    fn buffer_limit(&self) -> usize {
        self.buffer_size_limit.load(Ordering::Acquire)
    }

    #[inline]
    fn io_timeout(&self) -> Duration {
        let opts = self.parent.options_ref();
        if opts.io_timeout > 0 {
            Duration::from_secs(opts.io_timeout as u64)
        } else {
            MAX_IO_TIMEOUT
        }
    }

    #[inline]
    fn db_key(&self, posting_id: SizeType) -> SizeType {
        let opts = self.parent.options_ref();
        if !opts.share_db || self.layer == 0 {
            return posting_id;
        }
        let layers_cap = opts.layers.max(1) as i64;
        let max_id_safe = (opts.max_id.max(1) as i64).min((SizeType::MAX as i64) / layers_cap);
        ((max_id_safe * (self.layer as i64)) + (posting_id as i64)) as SizeType
    }

    #[inline]
    fn db_keys(&self, posting_ids: &[SizeType]) -> Vec<SizeType> {
        let opts = self.parent.options_ref();
        if !opts.share_db || self.layer == 0 {
            return posting_ids.to_vec();
        }
        let layers_cap = opts.layers.max(1) as i64;
        let max_id_safe = (opts.max_id.max(1) as i64).min((SizeType::MAX as i64) / layers_cap);
        let offset = max_id_safe * (self.layer as i64);
        posting_ids
            .iter()
            .map(|&pid| (offset + (pid as i64)) as SizeType)
            .collect()
    }

    fn refresh_limits_from_options(&self, opts: &mut Options) {
        let vec_data_size = {
            let s = self.parent.stored_vector_bytes();
            if s > 0 {
                s
            } else {
                (opts.dim.max(1) as usize) * std::mem::size_of::<T>()
            }
        };
        let vec_info_size = META_BYTES + vec_data_size;
        let min_pages = ((opts.posting_vector_limit.max(1) as usize) * vec_info_size)
            .div_ceil(PAGE_SIZE) as i32;
        if opts.posting_page_limit < min_pages {
            opts.posting_page_limit = min_pages;
        }
        opts.search_posting_page_limit = opts.posting_page_limit;

        let posting_limit =
            ((opts.posting_page_limit.max(1) as usize) * PAGE_SIZE / vec_info_size).max(2);
        let buffer_limit =
            ((opts.buffer_length.max(1) as usize) * PAGE_SIZE / vec_info_size).max(1);

        self.vector_data_size.store(vec_data_size, Ordering::Release);
        self.vector_info_size.store(vec_info_size, Ordering::Release);
        self.posting_size_limit
            .store(posting_limit, Ordering::Release);
        self.buffer_size_limit
            .store(buffer_limit, Ordering::Release);
        self.merge_threshold
            .store(opts.merge_threshold, Ordering::Release);
        let latency_us = ((opts.latency_limit.max(1.0) * 1000.0) as u64).max(1000);
        self.hard_latency_limit_us
            .store(latency_us, Ordering::Release);
    }

    fn ensure_workers(&self, append_threads: i32, reassign_threads: i32) {
        let mut init_guard = self.pool_initialized.lock();
        if *init_guard {
            return;
        }
        let n_append = append_threads.max(1) as usize;
        self.split_pool.init(n_append);
        if reassign_threads > 0 {
            self.reassign_pool.init(reassign_threads as usize);
            self.use_separate_reassign_pool
                .store(true, Ordering::Release);
        } else {
            self.use_separate_reassign_pool
                .store(false, Ordering::Release);
        }
        *init_guard = true;
    }

    fn ensure_workers_from_parent(&self) {
        if *self.pool_initialized.lock() {
            return;
        }
        let opts = self.parent.options_ref();
        self.ensure_workers(opts.append_thread_num, opts.reassign_thread_num);
    }

    fn stop_structural_recovery(&self) {
        self.structural_stop.store(true, Ordering::Release);
        if let Some(h) = self.structural_thread.lock().take() {
            let _ = h.join();
        }
    }

    fn shutdown_workers(&self) {
        self.stop_structural_recovery();
        if let Some(hs) = self.head_sync_log.write().take() {
            hs.stop();
        }
        if let Some(w) = self.worker.write().take() {
            let owner_tag = (self as *const Self) as usize;
            w.clear_callbacks_if_owner(self.layer, owner_tag);
            if self.layer == 0 {
                w.set_batch_append_wal(None);
            }
        }
        *self.structural_journal.write() = None;
        {
            let prev_db = std::mem::replace(
                &mut *self.db_slot.write(),
                Arc::clone(&self.baseline_db),
            );
            if !Arc::ptr_eq(&prev_db, &self.baseline_db) {
                prev_db.shut_down();
            }
        }
        let mut init_guard = self.pool_initialized.lock();
        if *init_guard {
            self.split_pool.abort();
            self.split_pool.shutdown();
            if self.use_separate_reassign_pool.load(Ordering::Acquire) {
                self.reassign_pool.abort();
                self.reassign_pool.shutdown();
            }
            *init_guard = false;
        }
        if let Some(wal) = self.wal.write().take() {
            let _ = wal.stop_pb();
        }
    }

    #[inline]
    fn initial_global_count(&self) -> SizeType {
        if let Some(ref tvm) = self.tikv_vm {
            tvm.initial_count()
        } else {
            self.parent.options_ref().vector_size.max(0)
        }
    }

    pub(crate) fn allocate_global_vid(&self, local_vid: SizeType) -> SizeType {
        let Some(w) = self.worker.read().clone() else {
            return local_vid;
        };
        if !w.is_enabled() {
            return local_vid;
        }
        let base = self.initial_global_count();
        if local_vid < base {
            return local_vid;
        }
        let num_workers = w.num_worker_nodes().max(1);
        let worker_idx = w.worker_node_index().max(0);
        base + (local_vid - base) * num_workers + worker_idx
    }

    #[inline]
    fn is_remote_owned_head(&self, head_id: SizeType) -> Option<i32> {
        let w = self.worker.read().clone()?;
        if !w.is_enabled() {
            return None;
        }
        let target = w.get_owner(head_id);
        if target.is_local || target.node_index < 0 {
            None
        } else {
            Some(target.node_index)
        }
    }

    fn enqueue_remote_append(
        &self,
        node_index: i32,
        head_id: SizeType,
        append_num: i32,
        posting: Vec<u8>,
        head_vec_bytes: Option<Vec<u8>>,
        delivery: Option<&InsertDelivery>,
    ) {
        let Some(w) = self.worker.read().clone() else {
            return;
        };
        let req = RemoteAppendRequest {
            head_id,
            head_vec: head_vec_bytes.unwrap_or_default(),
            append_num,
            append_posting: posting,
            layer: self.layer as i32,
            fencing_token: 0,
            grant_epoch: w.grant_epoch(),
        };
        if let Some(d) = delivery {
            d.add(node_index, req);
        } else {
            w.queue_remote_append(node_index, req);
        }
    }

    fn apply_head_sync_entry(&self, entry: &HeadSyncEntry) -> bool {
        if hit_fault("worker.headsync.apply.before", entry.head_vid as i64).is_some() {
            return false;
        }
        let mut ws = self.rent_bg_ws();
        let ok = match entry.op {
            HeadSyncOp::Add => {
                if entry.head_vector.len() != self.vec_data_size() {
                    self.return_bg_ws(ws);
                    return false;
                }
                let Ok(ver) = self.checked_version(entry.head_vid) else {
                    self.return_bg_ws(ws);
                    return false;
                };
                self.head_vectors
                    .insert(entry.head_vid, entry.head_vector.clone());
                let dim = self.parent.feature_dim();
                self.parent
                    .add_head_index(
                        &entry.head_vector,
                        entry.head_vid,
                        ver,
                        dim,
                        self.layer + 1,
                        &mut ws,
                    )
                    .is_ok()
            }
            HeadSyncOp::Delete => {
                self.head_vectors.remove(&entry.head_vid);
                if !self
                    .parent
                    .contain_sample_in_layer(entry.head_vid, self.layer + 1)
                {
                    self.return_bg_ws(ws);
                    return true;
                }
                self.parent
                    .delete_in_layer(entry.head_vid, self.layer + 1)
                    .is_ok()
            }
        };
        self.return_bg_ws(ws);
        ok
    }

    fn publish_head_sync(&self, entries: &mut [HeadSyncEntry]) -> bool {
        if entries.is_empty() {
            return true;
        }
        let Some(w) = self.worker.read().clone() else {
            return false;
        };
        let hs_log = self.head_sync_log.read().clone();
        let vec_data_size = self.vec_data_size();

        let mut batches: BTreeMap<i32, Vec<HeadSyncEntry>> = BTreeMap::new();
        for entry in entries.iter_mut() {
            if entry.head_vid < 0 || (entry.op == HeadSyncOp::Add && entry.head_vector.len() != vec_data_size) {
                return false;
            }
            HeadSyncLog::ensure_event_id(entry);
            entry.shard = self.topology_shard(entry.head_vid);
            batches.entry(entry.shard).or_default().push(entry.clone());
        }

        for (shard, mut batch) in batches {
            if let Some(ref log) = hs_log {
                if log.append(shard, &mut batch) == 0 || log.catch_up_shard(shard).is_err() {
                    return false;
                }
            }
            w.broadcast_head_sync(&batch);
        }
        true
    }

    fn topology_shard(&self, head: SizeType) -> i32 {
        (head % self.topology_shards.load(Ordering::Acquire) as SizeType) as i32
    }

    fn handle_head_sync_packet(&self, entry: &HeadSyncEntry) {
        let Some(w) = self.worker.read().clone() else {
            return;
        };
        if entry.shard < 0 {
            if self.is_remote_owned_head(entry.head_vid).is_some() {
                return;
            }
            if self.head_sync_log.read().is_none() && !self.apply_head_sync_entry(entry) {
                return;
            }
            let mut to_pub = vec![entry.clone()];
            let _ = self.publish_head_sync(&mut to_pub);
            return;
        }

        if let Some(ref log) = *self.head_sync_log.read() {
            log.reconcile_shard(entry.shard);
        } else if entry.shard != w.worker_node_index() {
            let _ = self.apply_head_sync_entry(entry);
        }
    }

    fn structural_read(&self, id: SizeType) -> Option<Option<Vec<u8>>> {
        let use_mc = self.parent.options_ref().use_multi_chunk_posting;
        match self.db().get(self.db_key(id), self.io_timeout()) {
            Ok(None) => Some(None),
            Ok(Some(bytes)) if bytes.is_empty() && use_mc => Some(None),
            Ok(Some(bytes)) => Some(Some(bytes)),
            Err(ErrorCode::KeyNotFound) => Some(None),
            Err(_) => None,
        }
    }

    fn remote_structural_mutation(
        &self,
        id: SizeType,
        expected: &[u8],
        next: &[u8],
        token: u64,
    ) -> SptagResult<()> {
        if token == 0 {
            return Err(ErrorCode::Fail);
        }
        let Some(owner) = self.is_remote_owned_head(id) else {
            return Err(ErrorCode::Fail);
        };
        let Some(w) = self.worker.read().clone() else {
            return Err(ErrorCode::Fail);
        };
        let op_code = if next.is_empty() {
            RemoteAppendRequest::DELETE_POSTING
        } else {
            RemoteAppendRequest::REPLACE_POSTING
        };
        w.send_fenced_remote_append(
            owner,
            self.layer as i32,
            id,
            Some(expected),
            op_code,
            next,
            token,
        )
    }

    fn remove_structural_posting<F>(&self, id: SizeType, expected: &[u8], token_fn: &F) -> bool
    where
        F: Fn(SizeType) -> u64,
    {
        for _ in 0..3 {
            let Some(cur_opt) = self.structural_read(id) else {
                return false;
            };
            let Some(current) = cur_opt else {
                return true;
            };
            if current.as_slice() != expected {
                return false;
            }
            let rc = if self.is_remote_owned_head(id).is_some() {
                self.remote_structural_mutation(id, expected, &[], token_fn(id))
            } else {
                self.put_expected_posting(id, Some(expected), &[], self.io_timeout())
            };
            if rc.is_ok() {
                return true;
            }
        }
        false
    }

    fn structural_topology(&self, r: &StructuralRecord, id: SizeType, center: &[u8]) -> bool {
        let Some(ref journal) = *self.structural_journal.read() else {
            return false;
        };
        let entry = HeadSyncEntry {
            op: if center.is_empty() {
                HeadSyncOp::Delete
            } else {
                HeadSyncOp::Add
            },
            head_vid: id,
            head_vector: center.to_vec(),
            layer: self.layer as i32,
            shard: -1,
            event_id: format!(
                "{}/{}/{}/{}",
                journal.key(r.header.src_head_id),
                r.header.job_id,
                id,
                if center.is_empty() { "D" } else { "A" }
            ),
        };
        let log = self.head_sync_log.read().clone();
        if let Some(hs_log) = log.filter(|_| !self.parent.has_disk_layer(self.layer + 1)) {
            let owner_shard = self.topology_shard(id);
            if hs_log.published(owner_shard, entry.clone()) {
                return hs_log.catch_up_shard(owner_shard).is_ok();
            }
            let mut entries = [entry];
            return self.publish_head_sync(&mut entries);
        }
        if self.parent.contain_sample_in_layer(id, self.layer + 1) != (!center.is_empty())
            && !self.apply_head_sync_entry(&entry)
        {
            return false;
        }
        if self.parent.has_disk_layer(self.layer + 1) {
            return true;
        }
        let mut entries = [entry];
        self.publish_head_sync(&mut entries)
    }

    fn finish_structural<F>(&self, r: &StructuralRecord, token_fn: F) -> bool
    where
        F: Fn(SizeType) -> u64,
    {
        let Some(journal) = self.structural_journal.read().clone() else {
            return false;
        };
        let timeout = self.io_timeout();
        journal.finish(
            r,
            |id| self.structural_read(id),
            |id, expected, bytes| {
                if self.is_remote_owned_head(id).is_some() {
                    self.remote_structural_mutation(id, expected, bytes, token_fn(id))
                        .is_ok()
                } else {
                    let exp_opt = (!expected.is_empty()).then_some(expected);
                    self.put_expected_posting(id, exp_opt, bytes, timeout)
                        .is_ok()
                }
            },
            |id, expected| self.remove_structural_posting(id, expected, &token_fn),
            |id, center| self.structural_topology(r, id, center),
        )
    }

    pub(crate) fn recover_structural(&self) -> bool {
        let Some(journal) = self.structural_journal.read().clone() else {
            return true;
        };
        let Some(w) = self.worker.read().clone() else {
            return true;
        };
        let Some(jobs) = journal.list() else {
            return false;
        };
        let vec_data_size = self.vec_data_size();
        let mut done = true;

        for (key_str, val_bytes) in jobs {
            let Some(r) = StructuralRecord::decode(&val_bytes) else {
                done = false;
                continue;
            };
            if journal.key(r.header.src_head_id) != key_str
                || (!r.merge && r.children.iter().any(|c| c.center.len() != vec_data_size))
            {
                done = false;
                continue;
            }
            if self.is_remote_owned_head(r.header.src_head_id).is_some() {
                continue;
            }

            let mut target_ids = vec![r.header.src_head_id];
            if r.retired >= 0 {
                target_ids.push(r.retired);
            }
            for c in &r.children {
                target_ids.push(c.id);
            }
            target_ids.sort_unstable();
            target_ids.dedup();

            let mut buckets = BTreeSet::new();
            let mut local_slots = BTreeSet::new();
            let mut remote_guards: Vec<RemoteLeaseGuard<'_, WorkerNode>> = Vec::new();
            let mut locked = true;

            for &id in &target_ids {
                if id < 0 {
                    continue;
                }
                let owner = w.get_owner(id);
                let bucket = FineGrainedRWLock::bucket_index(id);
                if !buckets.insert((owner.node_index, bucket)) {
                    continue;
                }
                if !owner.is_local {
                    let mut rg = RemoteLeaseGuard::new();
                    if !rg.acquire(w.as_ref(), owner.node_index, self.layer as i32, id) {
                        locked = false;
                        break;
                    }
                    remote_guards.push(rg);
                } else {
                    local_slots.insert(bucket);
                }
            }

            if !locked {
                done = false;
                continue;
            }

            let mut guards = Vec::with_capacity(local_slots.len());
            for &bkt in &local_slots {
                match self.rw_locks.try_write_slot(bkt) {
                    Some(g) if !self.remote_lease_table.is_locked(bkt) => guards.push(g),
                    _ => {
                        locked = false;
                        break;
                    }
                }
            }
            if !locked {
                done = false;
                continue;
            }

            let token_fn = |id: SizeType| -> u64 {
                let owner = w.get_owner(id);
                let bkt = FineGrainedRWLock::bucket_index(id);
                for rg in &remote_guards {
                    if rg.node_index == owner.node_index
                        && FineGrainedRWLock::bucket_index(rg.vid) == bkt
                    {
                        return rg.token;
                    }
                }
                0
            };

            match journal.read(r.header.src_head_id) {
                Some(now) if now == val_bytes => {
                    if !self.finish_structural(&r, token_fn) {
                        done = false;
                    }
                }
                _ => {
                    done = false;
                }
            }
        }

        done
    }

    pub(crate) fn set_worker(self: &Arc<Self>, router: Option<Arc<WorkerNode>>) -> SptagResult<()> {
        self.stop_structural_recovery();
        let binding = self.binding.write();
        let old_log = self.head_sync_log.write().take();
        if let Some(old_hs) = old_log {
            old_hs.stop();
        }
        let old_worker = self.worker.write().take();
        if let Some(prev_w) = old_worker {
            let owner_tag = (Arc::as_ptr(self)) as usize;
            prev_w.clear_callbacks_if_owner(self.layer, owner_tag);
            if self.layer == 0 {
                prev_w.set_batch_append_wal(None);
            }
        }
        *self.structural_journal.write() = None;
        // Keep the revoked handle installed until the replacement is ready.
        // Falling through to the cold backend would bypass all posting fences.
        let prev_db = self.db();
        if !Arc::ptr_eq(&prev_db, &self.baseline_db) {
            prev_db.shut_down();
        }
        self.vm_coalescer.clear_cached_block();
        let Some(w) = router else {
            self.vm_coalescer.set_min_block_size(0);
            return Ok(());
        };
        let n_workers = w.num_worker_nodes();
        self.vm_coalescer.set_min_block_size(if n_workers >= 64 {
            4096
        } else if n_workers > 4 {
            1024
        } else {
            0
        });

        let opts = self.parent.get_options_snapshot();
        self.remote_lease_table
            .set_ttl_ms(opts.remote_lock_ttl_ms.max(100));
        w.set_rpc_chunk_size(opts.remote_append_chunk_size);
        w.set_rpc_retry(opts.remote_append_retry);
        w.set_rpc_timeout_sec(opts.remote_append_timeout_sec);

        if w.is_enabled() && opts.storage == Storage::TIKVIO {
            let legacy_split = self.baseline_db.scan_prefix(
                &format!("wal/split/{}/", self.layer),
                1,
                Duration::from_secs(5),
            )?;
            if !legacy_split.is_empty() {
                return Err(ErrorCode::KeyConflict);
            }
            let leased_db = w.bind_layer(Arc::clone(&self.baseline_db), self.db_key(0), self.layer)?;
            *self.db_slot.write() = leased_db;
        }

        if self.layer == 0 {
            let bwal = Arc::new(BatchAppendWAL::new(
                Arc::clone(&self.baseline_db),
                w.worker_node_index(),
                w.grant_epoch(),
            ));
            w.set_batch_append_wal(Some(bwal));
        }

        if !self.parent.has_disk_layer(self.layer + 1) {
            let hs_log = Arc::new(HeadSyncLog::new(
                Arc::clone(&self.baseline_db),
                w.worker_node_index(),
                500,
            ));
            *self.head_sync_log.write() = Some(Arc::clone(&hs_log));
        }

        if w.is_enabled() && opts.storage == Storage::TIKVIO {
            if !self.remote_lease_table.start_incarnation(
                self.baseline_db.as_ref(),
                self.layer as i32,
                w.worker_node_index(),
            ) {
                return Err(ErrorCode::DiskIOFail);
            }
            *self.structural_journal.write() = Some(Arc::new(StructuralJournal::new(
                Arc::clone(&self.baseline_db),
                self.layer,
            )));
        }

        *self.worker.write() = Some(Arc::clone(&w));
        let owner_tag = (Arc::as_ptr(self)) as usize;
        w.claim_callback_ownership(self.layer, owner_tag);

        // 1. Append callback (regular + fenced child promotion + structural Replace/Delete)
        {
            let me = Arc::clone(self);
            let bound = self.db();
            w.set_append_callback(
                self.layer,
                Arc::new(move |head_id, head_vec, append_num, append_posting, fencing_token| {
                    let _binding = me.binding.read_recursive();
                    if !Arc::ptr_eq(&bound, &me.db()) || !bound.available() {
                        return Err(ErrorCode::KeyConflict);
                    }
                    let append_granted = || -> SptagResult<()> {
                        if append_num < 0 {
                            let expected = head_vec.as_deref().unwrap_or(&[]);
                            if fencing_token == 0 || expected.is_empty() {
                                return Err(ErrorCode::Fail);
                            }
                            let _wg = me.rw_locks.write(head_id);
                            let remove = append_num == RemoteAppendRequest::DELETE_POSTING;
                            let Some(cur_opt) = me.structural_read(head_id) else {
                                return Err(ErrorCode::DiskIOFail);
                            };
                            let Some(current) = cur_opt else {
                                return if remove { Ok(()) } else { Err(ErrorCode::Fail) };
                            };
                            if !remove && current.as_slice() == append_posting {
                                return Ok(());
                            }
                            if current.as_slice() != expected {
                                return Err(ErrorCode::Fail);
                            }
                            if remove {
                                return me.put_expected_posting(head_id, Some(expected), &[], me.io_timeout());
                            }
                            if append_num != RemoteAppendRequest::REPLACE_POSTING
                                || append_posting.is_empty()
                            {
                                return Err(ErrorCode::Fail);
                            }
                            return me.put_expected_posting(
                                head_id,
                                Some(expected),
                                append_posting,
                                me.io_timeout(),
                            );
                        }

                        if fencing_token != 0 && me.structural_journal.read().is_some() {
                            // Prepare child bytes only. The journal decision owns publication.
                            let _wg = me.rw_locks.write(head_id);
                            let prev = me.structural_read(head_id).ok_or(ErrorCode::DiskIOFail)?;
                            if prev.as_deref().is_some_and(|v| v.ends_with(append_posting)) {
                                return Ok(());
                            }
                            let mut next = prev.clone().unwrap_or_default();
                            next.extend_from_slice(append_posting);
                            return me.put_expected_posting(head_id, prev.as_deref(), &next, me.io_timeout());
                        }
                        let mut ws = me.rent_bg_ws();
                        let mut was_missing =
                            !me.parent.contain_sample_in_layer(head_id, me.layer + 1);
                        if was_missing && fencing_token == 0 && head_vec.is_none() {
                            if let Some(hs) = me.head_sync_log.read().clone() {
                                let _ = hs.catch_up();
                            }
                            was_missing =
                                !me.parent.contain_sample_in_layer(head_id, me.layer + 1);
                        }
                        if was_missing {
                            if fencing_token == 0 && head_vec.is_none() {
                                // `I1` / `I4` head miss on non-fenced single-record reroute:
                                // synchronously place into live heads via `batch_append_ex`!
                                let mut map = HashMap::with_capacity(1);
                                map.insert(head_id, append_posting.to_vec());
                                let reroute_res = me.batch_append_ex(
                                    &mut ws,
                                    &map,
                                    "PeerBatch",
                                    false,
                                    None,
                                );
                                me.return_bg_ws(ws);
                                return reroute_res;
                            }
                            let Some(ref hv) = head_vec else {
                                me.return_bg_ws(ws);
                                return Err(ErrorCode::Fail);
                            };
                            if fencing_token == 0 || hv.is_empty() {
                                me.return_bg_ws(ws);
                                return Err(ErrorCode::Fail);
                            }
                            me.head_vectors.insert(head_id, hv.clone());
                            let dim = me.parent.feature_dim();
                            let ver = me.checked_version(head_id)?;
                            if let Err(e) = me
                                .parent
                                .add_head_index(hv, head_id, ver, dim, me.layer + 1, &mut ws)
                            {
                                me.return_bg_ws(ws);
                                return Err(e);
                            }
                        }
                        let res = me.append_with_flags(
                            &mut ws,
                            head_id,
                            append_num.max(0) as usize,
                            append_posting,
                            0,
                            false,
                            fencing_token != 0,
                            true,
                        );
                        me.return_bg_ws(ws);
                        res
                    };

                    if fencing_token == 0 {
                        return append_granted();
                    }
                    if me.is_remote_owned_head(head_id).is_some() {
                        return Err(ErrorCode::Fail);
                    }
                    me.remote_lease_table.while_granted(
                        FineGrainedRWLock::bucket_index(head_id),
                        fencing_token,
                        append_granted,
                    )
                }),
            );
        }

        // 2. Batched peer append callback
        {
            let me = Arc::clone(self);
            let bound = self.db();
            let epoch = w.grant_epoch();
            w.set_batch_append_callback(
                self.layer,
                Arc::new(move |items| {
                    let _binding = me.binding.read_recursive();
                    if !Arc::ptr_eq(&bound, &me.db()) || !bound.available()
                        || items.iter().any(|item| item.grant_epoch != epoch)
                    {
                        return (0, items.len() as u32);
                    }
                    let vec_info_size = me.vec_info_size();
                    let mut head_appends: HashMap<SizeType, Vec<u8>> = HashMap::new();
                    let mut valid_count = 0u32;
                    let mut fail_count = 0u32;

                    for req in items {
                        if req.fencing_token != 0
                            || req.append_num <= 0
                            || vec_info_size == 0
                            || req.append_posting.len() != (req.append_num as usize) * vec_info_size
                        {
                            fail_count += 1;
                            continue;
                        }
                        head_appends
                            .entry(req.head_id)
                            .or_default()
                            .extend_from_slice(&req.append_posting);
                        valid_count += 1;
                    }

                    if head_appends.is_empty() {
                        return (0, fail_count);
                    }

                    let mut ws = me.rent_bg_ws();
                    let out = match me.batch_append_ex(&mut ws, &head_appends, "PeerBatch", false, None) {
                        Ok(()) => (valid_count, fail_count),
                        Err(_) => (0, valid_count + fail_count),
                    };
                    me.return_bg_ws(ws);
                    out
                }),
            );
        }

        // 3. HeadSync callback + background reconciler
        {
            let me = Arc::clone(self);
            w.set_head_sync_callback(
                self.layer,
                Arc::new(move |entry| {
                    me.handle_head_sync_packet(entry);
                }),
            );
        }

        if let Some(ref hs_log) = *self.head_sync_log.read() {
            // A head's events must stay on one ordered log when the owner moves.
            let num_shards = hs_log.partition_count(w.num_worker_nodes().max(1))?;
            self.topology_shards.store(num_shards, Ordering::Release);
            let parent_cut = self.parent.loaded_head_cut();
            let mut shards: BTreeSet<i32> = (0..hs_log.shard_extent(num_shards)?).collect();
            shards.extend(parent_cut.keys().copied());
            let shards: Vec<_> = shards.into_iter().collect();
            let has_local_gen_dir = opts.storage == Storage::TIKVIO
                && !opts.persistent_buffer_path.is_empty()
                && opts.persistent_buffer_path != ":memory:";
            let mut loaded_cut = BTreeMap::new();
            for &s in &shards {
                // A remote acknowledgement represents a previous process, not the
                // BKT on this disk. Only a paired local cut permits skipping entries.
                let v = parent_cut.get(&s).copied().unwrap_or(0);
                loaded_cut.insert(s, v);
            }

            let me_apply = Arc::clone(self);
            let apply_fn = Arc::new(move |ve: &VersionedHeadSyncEntry| -> bool {
                me_apply.apply_head_sync_entry(&ve.entry)
            });

            let install_opt: Option<crate::Core::SPANN::Distributed::HeadSyncInstallFn> =
                if has_local_gen_dir {
                    let parent = Arc::clone(&self.parent);
                    Some(Arc::new(move |entries, cut, ver| {
                        parent.install_head_snapshot(entries, cut, ver, false)
                    }))
                } else {
                    let me = Arc::clone(self);
                    Some(Arc::new(move |entries, _, _| {
                        entries.iter().all(|ve| me.apply_head_sync_entry(&ve.entry))
                    }))
                };

            let persist_opt: Option<crate::Core::SPANN::Distributed::HeadSyncPersistFn> =
                if has_local_gen_dir {
                    let parent = Arc::clone(&self.parent);
                    Some(Arc::new(move |entries, count| {
                        parent.persist_head_suffix(entries, count)
                    }))
                } else {
                    None
                };

            hs_log.start_reconciler(
                shards,
                apply_fn,
                install_opt,
                loaded_cut,
                persist_opt,
                opts.storage == Storage::TIKVIO,
            )?;
            hs_log.catch_up()?;
        }

        // 4. RemoteLock & FenceValidator callbacks
        {
            let me = Arc::clone(self);
            let bound = self.db();
            w.set_remote_lock_callback(
                self.layer,
                Arc::new(move |head_id, is_lock, token| {
                    let Some(_binding) = me.binding.try_read_recursive() else {
                        return 0;
                    };
                    if !Arc::ptr_eq(&bound, &me.db()) || me.is_remote_owned_head(head_id).is_some() || !bound.available() {
                        return 0;
                    }
                    let bkt = FineGrainedRWLock::bucket_index(head_id);
                    if is_lock {
                        let Some(_stripe) = me.rw_locks.try_write(head_id) else {
                            return 0;
                        };
                        me.remote_lease_table.try_acquire(bkt)
                    } else {
                        u64::from(me.remote_lease_table.release(bkt, token))
                    }
                }),
            );
        }
        {
            let me = Arc::clone(self);
            w.set_fence_validator(
                self.layer,
                Arc::new(move |head_id, token| {
                    me.remote_lease_table
                        .validate(FineGrainedRWLock::bucket_index(head_id), token)
                }),
            );
        }

        // 5. Cross-node Merge hint callback
        {
            let me = Arc::clone(self);
            w.set_merge_callback(
                self.layer,
                Arc::new(move |head_id| {
                    if me.is_remote_owned_head(head_id).is_none() {
                        me.merge_async(head_id);
                    }
                }),
            );
        }

        // 6. Replay pending receiver BatchAppendWAL (including scale-in orphaned shards)
        drop(binding);
        let init_ring_sig = (w.grant_epoch(), w.hash_ring().nodes().clone());
        let init_evac_clean = init_ring_sig.1.len() > 0 && self.recover_receiver_wal(&w);

        // 7. Start head-sharded StructuralJournal background scanner
        if self.structural_journal.read().is_some() {
            self.structural_scan.store(true, Ordering::Release);
            self.structural_stop.store(false, Ordering::Release);
            let me = Arc::clone(self);
            let stop = Arc::clone(&self.structural_stop);
            let scan = Arc::clone(&self.structural_scan);
            let mut last_clean_evac: Option<(u32, std::collections::BTreeSet<i32>)> =
                init_evac_clean.then_some(init_ring_sig);
            let handle = thread::Builder::new()
                .name(format!("sptag-sj-{}", w.worker_node_index()))
                .spawn(move || {
                    let mut next_retry = Instant::now() + Duration::from_secs(2);
                    while !stop.load(Ordering::Acquire) {
                        let ring = w.hash_ring();
                        let has_ring = ring.node_count() > 0 && w.has_healthy_grant();
                        if has_ring {
                            let cur_epoch = w.grant_epoch();
                            let ring_changed = last_clean_evac
                                .as_ref()
                                .is_none_or(|(ep, nodes)| *ep != cur_epoch || nodes != ring.nodes());
                            let need_local = me.layer == 0 && w.has_pending_local_wal();
                            if ring_changed || (need_local && Instant::now() >= next_retry) {
                                if ring_changed {
                                    let sig = (cur_epoch, ring.nodes().clone());
                                    if me.recover_receiver_wal(&w) {
                                        last_clean_evac = Some(sig);
                                    } else {
                                        last_clean_evac = None;
                                        next_retry = Instant::now() + Duration::from_secs(2);
                                    }
                                } else if need_local {
                                    if let Err(e) = w.recover_pending_batch_append_wal() {
                                        tracing::warn!(?e, "receiver WAL replay deferred");
                                    }
                                    next_retry = Instant::now() + Duration::from_secs(2);
                                }
                            }
                        }
                        if has_ring && scan.swap(false, Ordering::AcqRel) && !me.recover_structural()
                        {
                            scan.store(true, Ordering::Release);
                        }
                        thread::sleep(Duration::from_millis(200));
                    }
                })
                .map_err(|_| ErrorCode::Fail)?;
            *self.structural_thread.lock() = Some(handle);
        }

        Ok(())
    }

    fn recover_receiver_wal(self: &Arc<Self>, w: &WorkerNode) -> bool {
        let mut local_ok = true;
        if self.layer == 0 && w.has_pending_local_wal() {
            if let Err(e) = w.recover_pending_batch_append_wal() {
                tracing::warn!(?e, "receiver WAL replay deferred");
                local_ok = false;
            }
        }
        match self.recover_evacuated_peer_batch_wal(w) {
            Ok(evac_clean) => local_ok && evac_clean,
            Err(e) => {
                tracing::warn!(?e, "evacuated receiver WAL replay deferred");
                false
            }
        }
    }

    fn recover_evacuated_peer_batch_wal(self: &Arc<Self>, w: &WorkerNode) -> SptagResult<bool> {
        let Some(wal) = w.batch_append_wal() else {
            return Err(ErrorCode::KeyConflict);
        };
        let all_entries = wal.scan_cluster_epoch()?;
        let ring = w.hash_ring();
        let my_worker_idx = w.worker_node_index();
        let my_epoch = w.grant_epoch();
        let mut all_clean = true;

        for (entry_epoch, recv_worker_idx, batch_id, mut cur_blob) in all_entries {
            if entry_epoch == my_epoch && recv_worker_idx == my_worker_idx {
                continue;
            }
            if entry_epoch == my_epoch {
                let recv_node_slot = recv_worker_idx + w.num_dispatch_nodes();
                if ring.has_node(recv_node_slot) {
                    continue;
                }
            }

            let first_req = crate::Core::SPANN::Distributed::BatchRemoteAppendRequest::decode(&cur_blob)
                .ok_or(ErrorCode::DiskIOFail)?;
            let mut local_appends: HashMap<SizeType, Vec<u8>> = HashMap::new();
            let mut handled_heads: HashSet<SizeType> = HashSet::new();
            for item in &first_req.items {
                if item.layer as usize != self.layer {
                    continue;
                }
                if item.append_num <= 0 || item.fencing_token != 0 || item.head_id < 0
                    || (item.append_num as usize).checked_mul(self.vec_info_size()) != Some(item.append_posting.len())
                {
                    return Err(ErrorCode::DiskIOFail);
                }
                if self.is_remote_owned_head(item.head_id).is_none() {
                    local_appends
                        .entry(item.head_id)
                        .or_default()
                        .extend_from_slice(&item.append_posting);
                    handled_heads.insert(item.head_id);
                }
            }
            if local_appends.is_empty() {
                continue;
            }

            let mut ws = self.rent_bg_ws();
            let result = self.batch_append_ex(&mut ws, &local_appends, "PeerBatch", false, None);
            self.return_bg_ws(ws);
            if let Err(e) = result {
                tracing::warn!(?e, batch_id, "evacuated batch retained for retry");
                all_clean = false;
                continue;
            }

            for attempt in 0..8 {
                let decoded = crate::Core::SPANN::Distributed::BatchRemoteAppendRequest::decode(&cur_blob)
                    .ok_or(ErrorCode::DiskIOFail)?;
                let remaining: Vec<RemoteAppendRequest> = decoded
                    .items
                    .into_iter()
                    .filter(|it| {
                        !(it.layer as usize == self.layer
                            && it.append_num > 0
                            && handled_heads.contains(&it.head_id))
                    })
                    .collect();

                if remaining.is_empty() {
                    if !wal.delete_for_epoch_node(entry_epoch, recv_worker_idx, batch_id) {
                        return Err(ErrorCode::DiskIOFail);
                    }
                    break;
                }
                let updated = crate::Core::SPANN::Distributed::BatchRemoteAppendRequest {
                    items: remaining,
                }
                .encode();
                match wal.cas_update_for_epoch_node(
                    entry_epoch,
                    recv_worker_idx,
                    batch_id,
                    &cur_blob,
                    &updated,
                ) {
                    Ok(cas) if cas.swapped || cas.actual_not_exist => break,
                    Ok(_) if attempt == 7 => return Err(ErrorCode::KeyConflict),
                    Ok(cas) => {
                        cur_blob = cas.actual_value;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(all_clean)
    }

    #[inline]
    fn checked_version(&self, vid: SizeType) -> SptagResult<u8> {
        match &self.tikv_vm {
            Some(vm) if vid >= vm.count() && vid >= vm.durable_count()? => {
                Err(ErrorCode::KeyOverFlow)
            }
            Some(vm) => vm.try_get_version(vid),
            None => Ok(self.version_map.get_version(vid)),
        }
    }

    #[inline]
    fn is_live_entry(&self, vid: SizeType, ver: u8) -> SptagResult<bool> {
        let current = self.checked_version(vid)?;
        Ok(current != VERSION_DELETED && current == ver)
    }

    fn checked_versions(&self, vids: &[SizeType], policy: VersionReadPolicy) -> SptagResult<Vec<u8>> {
        if let Some(vm) = &self.tikv_vm {
            if vids.iter().any(|&vid| vid < 0 || vid >= vm.count()) {
                let count = vm.durable_count()?;
                if vids.iter().any(|&vid| vid < 0 || vid >= count) {
                    return Err(ErrorCode::KeyOverFlow);
                }
            }
            vm.try_batch_get_versions(vids)
        } else {
            Ok(self.version_map.batch_get_versions(vids, policy))
        }
    }

    /// An out-of-range record is corruption, not garbage. Validate the whole
    /// snapshot against durable metadata before compacting or publishing it.
    fn validate_maintenance_posting(&self, head: SizeType, posting: &[u8]) -> SptagResult<()> {
        let Some(vm) = &self.tikv_vm else {
            return Ok(());
        };
        let stride = self.vec_info_size();
        let limit = vm.durable_count()?.min(self.parent.options_ref().max_id);
        if posting.len() % stride != 0 || head < 0 || head >= limit {
            return Err(ErrorCode::DiskIOFail);
        }
        for entry in posting.chunks_exact(stride) {
            let (vid, ver, _) = parse_entry(entry, self.vec_data_size());
            if vid < 0 || vid >= limit
                || (ver > VERSION_MASK && ver != VERSION_DELETED && ver != VERSION_UNINIT)
            {
                return Err(ErrorCode::DiskIOFail);
            }
        }
        Ok(())
    }

    fn should_check_version_map_in_search(&self, check_version_map: bool) -> bool {
        let opts = self.parent.options_ref();
        if !(opts.storage == Storage::TIKVIO
            && opts.distributed_version_map
            && opts.search_check_version_map_only_layer0)
        {
            return true;
        }
        self.layer == 0 || check_version_map
    }

    /// Resolves stored vector bytes for head `head_vid` in `self.layer + 1`
    /// using cached `head_vectors`, `top_index`, or posting centroid fallback.
    fn get_head_stored_vector(&self, head_vid: SizeType) -> Option<Vec<u8>> {
        if head_vid < 0 {
            return None;
        }
        if let Some(cached) = self.head_vectors.get(&head_vid) {
            return Some(cached.value().clone());
        }
        let vec_data_size = self.vec_data_size();
        let top_vec_opt = self.parent.get_top_sample_bytes(head_vid, true);
        let top_same_repr = self.parent.quantizer_ref().is_none()
            || self
                .parent
                .top_index()
                .is_some_and(|top| top.get_quantizer().is_some());
        const MAX_CACHED_HEAD_VECTORS: usize = 2_500_000;
        if top_same_repr {
            if let Some(ref top_vec) = top_vec_opt {
                if top_vec.len() == vec_data_size {
                    if self.head_vectors_cached.load(Ordering::Relaxed) < MAX_CACHED_HEAD_VECTORS
                        && self.head_vectors.insert(head_vid, top_vec.clone()).is_none()
                    {
                        self.head_vectors_cached.fetch_add(1, Ordering::Relaxed);
                    }
                    return Some(top_vec.clone());
                }
            }
        }
        if let (Some(top_vec), Some(q)) = (top_vec_opt, self.parent.quantizer_ref()) {
            let feat_dim = self.parent.feature_dim().max(1) as usize;
            let mut stack_f = [0.0_f32; 1024];
            let mut heap_f: Vec<f32>;
            let f_opt: Option<&[f32]> = if top_vec.len() == feat_dim {
                let f_dst: &mut [f32] = if feat_dim <= 1024 {
                    &mut stack_f[..feat_dim]
                } else {
                    heap_f = vec![0.0_f32; feat_dim];
                    &mut heap_f[..]
                };
                for (dst, &b) in f_dst.iter_mut().zip(top_vec.iter()) {
                    *dst = ((b as i8) as f32) / 127.0;
                }
                Some(f_dst)
            } else if top_vec.len() == feat_dim * std::mem::size_of::<f32>() {
                Some(bytemuck::cast_slice(&top_vec))
            } else {
                None
            };
            if let Some(f_slice) = f_opt {
                let mut code = vec![0u8; vec_data_size];
                q.quantize_vector(bytemuck::cast_slice(f_slice), &mut code, false);
                if self.head_vectors_cached.load(Ordering::Relaxed) < MAX_CACHED_HEAD_VECTORS
                    && self.head_vectors.insert(head_vid, code.clone()).is_none()
                {
                    self.head_vectors_cached.fetch_add(1, Ordering::Relaxed);
                }
                return Some(code);
            }
        }
        if let Some(posting) = self
            .db()
            .get(self.db_key(head_vid), self.io_timeout())
            .ok()
            .flatten()
        {
            let vec_info_size = self.vec_info_size();
            for chunk in posting.chunks_exact(vec_info_size) {
                let (vid, _, vec_slice) = parse_entry(chunk, vec_data_size);
                if vid == head_vid {
                    let owned = vec_slice.to_vec();
                    self.head_vectors.insert(head_vid, owned.clone());
                    return Some(owned);
                }
            }
        }
        None
    }

    fn make_upper_layer_query(&self, stored_vec: &[u8], count: usize) -> QueryResult {
        let opts = self.parent.options_ref();
        let unquantized_top = self
            .parent
            .top_index()
            .is_some_and(|top| top.get_quantizer().is_none());
        let needs_raw = opts.index_algo_type == crate::Core::IndexAlgoType::KDT || unquantized_top;
        if let Some(q) = self.parent.quantizer_ref() {
            make_query_from_stored_code(stored_vec, count, false, q, needs_raw)
        } else {
            QueryResult::new(stored_vec, count, false)
        }
    }

    fn delete_posting_ignore_missing(&self, head_id: SizeType) -> SptagResult<()> {
        match self.db().delete(self.db_key(head_id)) {
            Ok(()) | Err(ErrorCode::KeyNotFound) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Selects up to `opts.replica_count` RNG heads in `self.layer + 1` for `stored_query_vec`.
    /// Returns `(is_need_reassign, selected_heads)` where `is_need_reassign` is `false` if `check_head_id`
    /// is already among the selected RNG heads.
    fn rng_selection(
        &self,
        ws: &mut ExtraWorkSpace,
        stored_query_vec: &[u8],
        check_head_id: SizeType,
    ) -> SptagResult<(bool, Vec<BasicResult>)> {
        self.rng_selection_with_raw(ws, stored_query_vec, None, check_head_id)
    }

    fn rng_selection_with_raw(
        &self,
        ws: &mut ExtraWorkSpace,
        stored_query_vec: &[u8],
        raw_assign_vec: Option<&[u8]>,
        check_head_id: SizeType,
    ) -> SptagResult<(bool, Vec<BasicResult>)> {
        let opts = self.parent.options_ref();
        let max_replicas = opts.replica_count.max(1) as usize;
        let is_bg_reassign = check_head_id >= 0 && raw_assign_vec.is_none();
        let is_fg_insert = check_head_id < 0;
        let cand_num = if is_bg_reassign && max_replicas >= 8 {
            (opts.internal_result_num.max(1) as usize)
                .min(64)
                .max(max_replicas)
        } else if is_fg_insert && opts.insert_internal_result_num > 0 {
            (opts.insert_internal_result_num as usize).max(max_replicas)
        } else if is_fg_insert && opts.internal_result_num > 64 {
            (max_replicas.saturating_mul(4))
                .max(64)
                .min(opts.internal_result_num as usize)
        } else {
            opts.internal_result_num.max(1) as usize
        };
        let mc_override = if is_bg_reassign && max_replicas >= 8 {
            opts.max_check.min(1024)
        } else if is_fg_insert && opts.insert_max_check > 0 {
            opts.insert_max_check
        } else if is_fg_insert && opts.max_check > 8192 {
            4096
        } else {
            0
        };
        let rng_factor = opts.rng_factor;

        let dist_method = opts.dist_calc_method;
        let q_opt = self.parent.quantizer_ref();
        let direct_top_i8 = self.layer + 1 >= self.parent.extra_layer_count()
            && q_opt.is_some()
            && self.parent.top_index().is_some_and(|top| {
                top.get_quantizer().is_none()
                    && top.get_vector_value_type() == VectorValueType::Int8
            });

        let mut qr = match raw_assign_vec {
            Some(raw_v) if direct_top_i8 => QueryResult::new(raw_v, cand_num, false),
            _ => self.make_upper_layer_query(stored_query_vec, cand_num),
        };

        self.parent
            .search_head_index_with_max_check(&mut qr, self.layer + 1, Some(ws), mc_override)?;

        let mut selections: Vec<BasicResult> = Vec::with_capacity(max_replicas);
        let mut selected_vecs: Vec<Vec<u8>> = Vec::with_capacity(max_replicas);

        if direct_top_i8 {
            let feat_dim = self.parent.feature_dim().max(1) as usize;
            let raw_dist_fn =
                crate::Core::Common::select_distance_bytes_fn(VectorValueType::Int8, dist_method);
            for cand in qr.results.iter().take(cand_num) {
                if selections.len() >= max_replicas || cand.vid == -1 {
                    break;
                }
                let cand_i8_opt = self.parent.get_top_sample_bytes(cand.vid, true);
                let mut rng_accepted = true;
                if let Some(ref cand_i8) = cand_i8_opt {
                    if cand_i8.len() == feat_dim {
                        for prev_i8 in &selected_vecs {
                            let nn_dist = unsafe {
                                raw_dist_fn(cand_i8.as_ptr(), prev_i8.as_ptr(), feat_dim)
                            } / 16129.0;
                            if rng_factor * nn_dist <= cand.dist {
                                rng_accepted = false;
                                break;
                            }
                        }
                    }
                }
                if !rng_accepted {
                    continue;
                }
                if cand.vid == check_head_id {
                    return Ok((false, selections));
                }
                selections.push(cand.clone());
                if let Some(cv) = cand_i8_opt {
                    selected_vecs.push(cv);
                }
            }
            return Ok((true, selections));
        }

        for cand in qr.results.iter().take(cand_num) {
            if selections.len() >= max_replicas || cand.vid == -1 {
                break;
            }
            let cand_vec_opt = self.get_head_stored_vector(cand.vid);
            let mut rng_accepted = true;
            if let Some(ref cand_vec) = cand_vec_opt {
                if !selected_vecs.is_empty() {
                    let cand_prep = if selected_vecs.len() >= 2 {
                        q_opt
                            .as_ref()
                            .and_then(|q| q.prepare_stored_code_query(cand_vec))
                    } else {
                        None
                    };
                    for prev_vec in &selected_vecs {
                        let nn_dist = match (&q_opt, &cand_prep) {
                            (Some(q), Some(prep)) => match dist_method {
                                crate::Core::DistCalcMethod::L2 => q.l2_distance(prep, prev_vec),
                                _ => q.cosine_distance(prep, prev_vec),
                            },
                            _ => self.parent.compute_stored_distance(cand_vec, prev_vec),
                        };
                        if rng_factor * nn_dist <= cand.dist {
                            rng_accepted = false;
                            break;
                        }
                    }
                }
            }
            if !rng_accepted {
                continue;
            }
            if cand.vid == check_head_id {
                return Ok((false, selections));
            }
            selections.push(cand.clone());
            if let Some(cv) = cand_vec_opt {
                selected_vecs.push(cv);
            }
        }

        Ok((true, selections))
    }

    fn split_async(self: &Arc<Self>, head_id: SizeType, posting_size: i32) {
        if let Some(mut existing) = self.split_list.get_mut(&head_id) {
            if *existing < posting_size {
                *existing = posting_size;
            }
            return;
        }
        if self.split_list.insert(head_id, posting_size).is_some() {
            return;
        }

        self.ensure_workers_from_parent();
        self.split_jobs_in_flight.fetch_add(1, Ordering::SeqCst);
        self.total_split_submitted.fetch_add(1, Ordering::Relaxed);

        let me = Arc::clone(self);
        self.split_pool.push_job(move |abort: &dyn AbortOperation| {
            if !abort.should_abort() {
                let mut ws = me.rent_bg_ws();
                let start = Instant::now();
                let mut split_res = Err(ErrorCode::Fail);
                for attempt in 0..3 {
                    split_res = me.split(&mut ws, head_id, true);
                    if !matches!(split_res, Err(ErrorCode::DiskIOFail)) {
                        break;
                    }
                    if attempt < 2 {
                        std::thread::sleep(Duration::from_millis(5 * (attempt + 1)));
                    }
                }
                if let Err(err) = split_res {
                    me.async_status.store(err as u8, Ordering::Relaxed);
                }
                me.return_bg_ws(ws);
                let elapsed_us = start.elapsed().as_micros() as u64;
                me.total_split_time_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
                let mut prev = me.max_split_time_us.load(Ordering::Relaxed);
                while elapsed_us > prev {
                    match me.max_split_time_us.compare_exchange_weak(
                        prev,
                        elapsed_us,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(actual) => prev = actual,
                    }
                }
            } else {
                me.split_list.remove(&head_id);
            }
            me.total_split_completed.fetch_add(1, Ordering::Relaxed);
            me.split_jobs_in_flight.fetch_sub(1, Ordering::SeqCst);
        });
    }

    #[inline]
    fn rent_bg_ws(&self) -> ExtraWorkSpace {
        if let Some(mut ws) = self.bg_ws_pool.pop() {
            self.parent.init_workspace(&mut ws, true);
            ws
        } else {
            let mut ws = ExtraWorkSpace::default();
            self.parent.init_workspace(&mut ws, false);
            ws
        }
    }

    #[inline]
    fn return_bg_ws(&self, mut ws: ExtraWorkSpace) {
        ws.filter_func = None;
        if self.bg_ws_pool.len() < 128 {
            self.bg_ws_pool.push(ws);
        }
    }

    fn enqueue_merge_job(self: &Arc<Self>, head_id: SizeType) {
        self.ensure_workers_from_parent();
        self.merge_jobs_in_flight.fetch_add(1, Ordering::SeqCst);
        self.total_merge_submitted.fetch_add(1, Ordering::Relaxed);

        let me = Arc::clone(self);
        self.split_pool.push_job(move |abort: &dyn AbortOperation| {
            if !abort.should_abort() {
                let mut ws = me.rent_bg_ws();
                if let Err(err) = me.merge_postings(&mut ws, head_id) {
                    me.merge_list.remove(&head_id);
                    me.async_status.store(err as u8, Ordering::Relaxed);
                }
                me.return_bg_ws(ws);
            } else {
                me.merge_list.remove(&head_id);
            }
            me.total_merge_completed.fetch_add(1, Ordering::Relaxed);
            me.merge_jobs_in_flight.fetch_sub(1, Ordering::SeqCst);
        });
    }

    fn merge_async(self: &Arc<Self>, head_id: SizeType) {
        if let Some(owner_node) = self.is_remote_owned_head(head_id) {
            if let Some(w) = self.worker.read().clone() {
                w.queue_remote_merge(owner_node, self.layer as i32, head_id);
            }
            return;
        }
        if self.merge_list.contains_key(&head_id) {
            return;
        }
        if self.merge_list.insert(head_id, true).is_some() {
            return;
        }
        self.enqueue_merge_job(head_id);
    }

    fn append_async(self: &Arc<Self>, head_id: SizeType, posting_bytes: Vec<u8>, urgent: bool) {
        if posting_bytes.is_empty() {
            return;
        }
        {
            use dashmap::mapref::entry::Entry;
            match self.pending_appends.entry(head_id) {
                Entry::Occupied(mut occ) => {
                    occ.get_mut().extend_from_slice(&posting_bytes);
                    return;
                }
                Entry::Vacant(vac) => {
                    vac.insert(posting_bytes);
                }
            }
        }
        self.ensure_workers_from_parent();
        self.append_jobs_in_flight.fetch_add(1, Ordering::SeqCst);
        self.total_append_submitted.fetch_add(1, Ordering::Relaxed);

        let me = Arc::clone(self);
        let job = move |abort: &dyn AbortOperation| {
            if !abort.should_abort() {
                if let Some((_, coalesced)) = me.pending_appends.remove(&head_id) {
                    let mut ws = me.rent_bg_ws();
                    let vec_info_size = me.vec_info_size();
                    let append_num = coalesced.len() / vec_info_size;
                    if append_num > 0 {
                        if let Err(err) =
                            me.append(&mut ws, head_id, append_num, &coalesced, 0, false)
                        {
                            me.async_status.store(err as u8, Ordering::Relaxed);
                        }
                    }
                    me.return_bg_ws(ws);
                }
            } else {
                me.pending_appends.remove(&head_id);
            }
            me.total_append_completed.fetch_add(1, Ordering::Relaxed);
            me.append_jobs_in_flight.fetch_sub(1, Ordering::SeqCst);
        };

        if urgent {
            self.split_pool.push_job_front(job);
        } else {
            self.split_pool.push_job(job);
        }
    }

    fn reassign_async(
        self: &Arc<Self>,
        vector_info: Vec<u8>,
        head_prev: SizeType,
        urgent: bool,
    ) {
        if vector_info.len() < self.vec_info_size() {
            return;
        }
        self.ensure_workers_from_parent();
        self.reassign_jobs_in_flight.fetch_add(1, Ordering::SeqCst);
        self.total_reassign_submitted
            .fetch_add(1, Ordering::Relaxed);

        let me = Arc::clone(self);
        let job = move |abort: &dyn AbortOperation| {
            if !abort.should_abort() {
                let mut ws = me.rent_bg_ws();
                let rs_start = Instant::now();
                if let Err(err) = me.reassign(&mut ws, vector_info, head_prev) {
                    me.async_status.store(err as u8, Ordering::Relaxed);
                }
                me.return_bg_ws(ws);
                let rs_us = rs_start.elapsed().as_micros() as u64;
                IndexStats::hist_add(&me.stats.reassign_job_latency_us, rs_us);
                me.stats
                    .reassign_job_latency_total_us
                    .fetch_add(rs_us, Ordering::Relaxed);
                me.stats
                    .reassign_job_sample_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            me.total_reassign_completed.fetch_add(1, Ordering::Relaxed);
            me.reassign_jobs_in_flight.fetch_sub(1, Ordering::SeqCst);
        };

        let target_pool = if self.use_separate_reassign_pool.load(Ordering::Acquire) {
            &self.reassign_pool
        } else {
            &self.split_pool
        };
        if urgent {
            target_pool.push_job_front(job);
        } else {
            target_pool.push_job(job);
        }
    }

    /// Appends `append_posting` (`append_num` serialized vector entries) to posting `head_id`.
    /// Handles head-miss reassignment, single-key TiKV `merge_with_cas`, multi-chunk `merge`,
    /// `FileIO` `merge`, safe RMW fallback (aborting on `get` error without overwriting!), and
    /// `ErrorCode::PostingOverFlow` split + retry.
    fn append(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_id: SizeType,
        append_num: usize,
        append_posting: &[u8],
        reassign_threshold: usize,
        disable_split: bool,
    ) -> SptagResult<()> {
        self.append_with_flags(
            ws,
            head_id,
            append_num,
            append_posting,
            reassign_threshold,
            disable_split,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_with_flags(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_id: SizeType,
        mut append_num: usize,
        mut append_posting: &[u8],
        reassign_threshold: usize,
        disable_split: bool,
        skip_remote_bucket_wait: bool,
        require_local_live_head: bool,
    ) -> SptagResult<()> {
        let _binding = self.binding.read_recursive();
        let vec_info_size = self.vec_info_size();
        let vec_data_size = self.vec_data_size();
        if append_posting.is_empty() || append_num == 0 {
            return Ok(());
        }

        if let Some(owner_node) = self.is_remote_owned_head(head_id) {
            if require_local_live_head {
                return Err(ErrorCode::Fail);
            }
            self.enqueue_remote_append(
                owner_node,
                head_id,
                append_num as i32,
                append_posting.to_vec(),
                None,
                None,
            );
            self.routed_remote_heads.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        let opts = self.parent.options_ref();
        let storage = opts.storage;
        let use_multi_chunk = opts.use_multi_chunk_posting;
        let timeout = self.io_timeout();
        let posting_limit = self.posting_limit();
        let buffer_limit = self.buffer_limit();
        let mut overflow_retries = 0usize;
        let wait_deadline = Instant::now() + timeout;

        loop {
            if !skip_remote_bucket_wait {
                let bkt = FineGrainedRWLock::bucket_index(head_id);
                while self.remote_lease_table.is_locked(bkt) {
                    if Instant::now() >= wait_deadline {
                        return Err(ErrorCode::KeyConflict);
                    }
                    thread::sleep(Duration::from_millis(2));
                }
            }

            if !self.parent.contain_sample_in_layer(head_id, self.layer + 1) {
                if require_local_live_head || self.worker.read().is_some() {
                    return Err(ErrorCode::KeyConflict);
                }
                for entry in append_posting.chunks_exact(vec_info_size) {
                    let (vid, ver, _) = parse_entry(entry, vec_data_size);
                    if vid >= 0 && self.is_live_entry(vid, ver)? {
                        self.stats.head_miss.fetch_add(1, Ordering::Relaxed);
                        self.reassign_async(entry.to_vec(), head_id, true);
                    }
                }
                return Ok(());
            }

            let lock_wait_start = Instant::now();
            let write_guard = self.rw_locks.write(head_id);
            if !skip_remote_bucket_wait
                && self.remote_lease_table.is_locked(FineGrainedRWLock::slot_of(head_id))
            {
                drop(write_guard);
                continue;
            }
            let lock_wait_us = lock_wait_start.elapsed().as_micros() as u64;
            IndexStats::hist_add(&self.stats.append_lock_wait_us, lock_wait_us);
            self.stats
                .append_lock_wait_total_us
                .fetch_add(lock_wait_us, Ordering::Relaxed);

            if !self.parent.contain_sample_in_layer(head_id, self.layer + 1) {
                drop(write_guard);
                continue;
            }

            let cur_db = self.db();
            let db_k = self.db_key(head_id);
            let io_start = Instant::now();
            let merge_res = if storage == Storage::TIKVIO && !use_multi_chunk {
                cur_db.merge_with_cas(db_k, append_posting, timeout)
            } else {
                match cur_db.merge(db_k, append_posting, timeout) {
                    Err(ErrorCode::Undefined) => {
                        // Explicit RMW fallback: NEVER overwrite on real Get error!
                        let get_start = Instant::now();
                        let existing = match cur_db.get(db_k, timeout) {
                            Ok(opt_val) => opt_val.unwrap_or_default(),
                            Err(err) => {
                                self.stats.append_get_fail.fetch_add(1, Ordering::Relaxed);
                                return Err(err);
                            }
                        };
                        let get_us = get_start.elapsed().as_micros() as u64;
                        IndexStats::hist_add(&self.stats.append_get_us, get_us);
                        self.stats
                            .append_get_total_us
                            .fetch_add(get_us, Ordering::Relaxed);
                        let pre_len = existing.len() as u64;
                        IndexStats::hist_add(&self.stats.append_pre_bytes, pre_len);
                        self.stats
                            .append_pre_bytes_total
                            .fetch_add(pre_len, Ordering::Relaxed);

                        let mut combined = Vec::with_capacity(existing.len() + append_posting.len());
                        combined.extend_from_slice(&existing);
                        combined.extend_from_slice(append_posting);

                        let put_start = Instant::now();
                        cur_db.put(db_k, &combined, timeout)?;
                        let put_us = put_start.elapsed().as_micros() as u64;
                        IndexStats::hist_add(&self.stats.append_put_us, put_us);
                        self.stats
                            .append_put_total_us
                            .fetch_add(put_us, Ordering::Relaxed);
                        Ok(combined.len())
                    }
                    other => other,
                }
            };

            let posting_bytes = match merge_res {
                Ok(sz) => {
                    let io_us = io_start.elapsed().as_micros() as u64;
                    if storage == Storage::TIKVIO && use_multi_chunk {
                        IndexStats::hist_add(&self.stats.mc_append_us, io_us);
                        self.stats
                            .mc_append_total_us
                            .fetch_add(io_us, Ordering::Relaxed);
                        self.stats
                            .mc_append_sample_count
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    sz
                }
                Err(ErrorCode::PostingOverFlow) => {
                    self.stats
                        .append_triggered_split
                        .fetch_add(1, Ordering::Relaxed);
                    overflow_retries += 1;
                    if overflow_retries > 8 {
                        if self.is_distributed_vm {
                            return Err(ErrorCode::PostingOverFlow);
                        }
                        drop(write_guard);
                        for entry in append_posting.chunks_exact(vec_info_size) {
                            self.reassign_async(entry.to_vec(), head_id, true);
                        }
                        return Ok(());
                    }

                    // Fill remaining buffer/page capacity if possible before synchronous split under held lock.
                    let existing_bytes = cur_db
                        .get(db_k, timeout)
                        .ok()
                        .flatten()
                        .map_or(0, |b| b.len());
                    let existing_vecs = existing_bytes / vec_info_size;
                    let max_vecs = posting_limit + buffer_limit;
                    let mut filled = 0usize;
                    for cap_vecs in [max_vecs, posting_limit] {
                        let cand_fill = cap_vecs.saturating_sub(existing_vecs).min(append_num);
                        if cand_fill == 0 {
                            continue;
                        }
                        let sub_bytes = &append_posting[..cand_fill * vec_info_size];
                        let sub_ok =
                            if storage == Storage::TIKVIO && !use_multi_chunk {
                                cur_db.merge_with_cas(db_k, sub_bytes, timeout).is_ok()
                            } else {
                                cur_db.merge(db_k, sub_bytes, timeout).is_ok()
                            };
                        if sub_ok {
                            filled = cand_fill;
                            break;
                        }
                    }
                    if filled > 0 {
                        append_posting = &append_posting[filled * vec_info_size..];
                        append_num -= filled;
                    }

                    self.split_internal(ws, head_id, false, Some(write_guard), filled == 0)?;
                    if append_num == 0 || append_posting.is_empty() {
                        return Ok(());
                    }
                    continue;
                }
                Err(err) => return Err(err),
            };

            drop(write_guard);

            IndexStats::hist_add(&self.stats.append_posting_bytes, posting_bytes as u64);
            self.stats
                .append_posting_bytes_total
                .fetch_add(posting_bytes as u64, Ordering::Relaxed);
            self.stats
                .append_rmw_sample_count
                .fetch_add(1, Ordering::Relaxed);

            let posting_vecs = posting_bytes / vec_info_size;
            if posting_vecs * 5 >= posting_limit * 4 {
                self.stats
                    .append_near_threshold
                    .fetch_add(1, Ordering::Relaxed);
            }

            if !disable_split && posting_vecs > posting_limit + reassign_threshold {
                self.stats
                    .append_triggered_split
                    .fetch_add(1, Ordering::Relaxed);
                if reassign_threshold == 0 {
                    self.split_async(head_id, posting_vecs as i32);
                } else {
                    self.split(ws, head_id, true)?;
                }
            }

            if reassign_threshold == 0 {
                self.total_append_count.fetch_add(1, Ordering::Relaxed);
                self.stats.append_task_num.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
    }

    /// Region/key-ordered batch append for `Storage::TIKVIO` matching `BatchAppend` in `ExtraDynamicSearcher.h`.
    fn batch_append(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_appends: &HashMap<SizeType, Vec<u8>>,
        disable_split: bool,
    ) -> SptagResult<()> {
        self.batch_append_ex(ws, head_appends, "Internal", disable_split, None)
    }

    fn batch_append_ex(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_appends: &HashMap<SizeType, Vec<u8>>,
        caller: &str,
        disable_split: bool,
        delivery: Option<&InsertDelivery>,
    ) -> SptagResult<()> {
        if head_appends.is_empty() {
            return Ok(());
        }
        let _binding = self.binding.read_recursive();
        let vec_info_size = self.vec_info_size();
        let vec_data_size = self.vec_data_size();
        let posting_limit = self.posting_limit();
        let timeout = self.io_timeout();
        let peer_batch = caller == "PeerBatch";
        let sync_head_miss = peer_batch || caller == "AddIndex";

        let mut sorted_head_ids: Vec<SizeType> = head_appends
            .iter()
            .filter_map(|(&hid, payload)| (!payload.is_empty()).then_some(hid))
            .collect();
        if sorted_head_ids.is_empty() {
            return Ok(());
        }
        sorted_head_ids.sort_unstable();

        let mut local_ids: Vec<SizeType> = Vec::with_capacity(sorted_head_ids.len());
        for &hid in &sorted_head_ids {
            let Some(payload) = head_appends.get(&hid) else {
                continue;
            };
            if let Some(owner_node) = self.is_remote_owned_head(hid) {
                if peer_batch {
                    return Err(ErrorCode::Fail);
                }
                let total_rec = (payload.len() / vec_info_size) as i32;
                // Non-fenced remote batch appends (`fencing_token == 0`) never inspect `head_vec`
                // on the receiver; skip sender-side vector retrieval/RaBitQ quantization & wire bytes.
                self.enqueue_remote_append(
                    owner_node,
                    hid,
                    total_rec,
                    payload.clone(),
                    None,
                    delivery,
                );
                self.routed_remote_heads.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            local_ids.push(hid);
        }

        let worker_for_overlap = delivery
            .filter(|d| d.pending() > 0)
            .and_then(|_| self.worker.read().clone().filter(|w| w.is_enabled()));

        if local_ids.is_empty() {
            if let (Some(deliv), Some(w_ref)) = (delivery, worker_for_overlap.as_ref()) {
                return deliv.flush(w_ref.as_ref());
            }
            return Ok(());
        }

        let local_write = |ws_ref: &mut ExtraWorkSpace| -> SptagResult<Vec<SizeType>> {
            // Acquire write locks in canonical ascending deduplicated stripe order (deadlock-free & collision-safe).
            let deadline = Instant::now() + timeout;
            let guards = loop {
                let guards = self.rw_locks.write_many_ordered(&local_ids);
                if !local_ids
                    .iter()
                    .any(|&hid| self.remote_lease_table.is_locked(FineGrainedRWLock::slot_of(hid)))
                {
                    break guards;
                }
                drop(guards);
                if Instant::now() >= deadline {
                    return Err(ErrorCode::KeyConflict);
                }
                thread::sleep(Duration::from_millis(2));
            };

            let mut keys: Vec<SizeType> = Vec::with_capacity(local_ids.len());
            let mut values: Vec<Vec<u8>> = Vec::with_capacity(local_ids.len());
            let mut missed_entries: Vec<(SizeType, Vec<u8>)> = Vec::new();
            let mut missing_sync_heads: Vec<SizeType> = Vec::new();

            for &hid in &local_ids {
                let Some(payload) = head_appends.get(&hid) else {
                    continue;
                };
                if !self.parent.contain_sample_in_layer(hid, self.layer + 1) {
                    if caller == "Reassign" {
                        return Err(ErrorCode::VectorNotFound);
                    }
                    if sync_head_miss {
                        missing_sync_heads.push(hid);
                        continue;
                    }
                    for entry in payload.chunks_exact(vec_info_size) {
                        let (vid, ver, _) = parse_entry(entry, vec_data_size);
                        if vid >= 0 && self.is_live_entry(vid, ver)? {
                            self.stats.head_miss.fetch_add(1, Ordering::Relaxed);
                            missed_entries.push((hid, entry.to_vec()));
                        }
                    }
                    continue;
                }
                keys.push(hid);
                values.push(payload.clone());
            }

            if !keys.is_empty() {
                let db_ks = self.db_keys(&keys);
                let merge_outcome = if self.worker.read().is_some() {
                    if vec_info_size == 0 {
                        return Err(ErrorCode::DiskIOFail);
                    }
                    self.db()
                        .multi_merge_dedup(&db_ks, &values, vec_info_size, timeout)
                } else {
                    self.db().multi_merge(&db_ks, &values, timeout)
                };
                drop(guards);

                for (hid, entry) in missed_entries {
                    self.reassign_async(entry, hid, true);
                }

                match merge_outcome {
                    Ok(posting_sizes) => {
                        for (&hid, &pbytes) in keys.iter().zip(posting_sizes.iter()) {
                            IndexStats::hist_add(&self.stats.append_posting_bytes, pbytes as u64);
                            self.stats
                                .append_posting_bytes_total
                                .fetch_add(pbytes as u64, Ordering::Relaxed);
                            self.stats
                                .append_rmw_sample_count
                                .fetch_add(1, Ordering::Relaxed);
                            let pvecs = pbytes / vec_info_size;
                            if pvecs > posting_limit && !disable_split {
                                self.stats
                                    .append_triggered_split
                                    .fetch_add(1, Ordering::Relaxed);
                                self.split_async(hid, pvecs as i32);
                            }
                            self.total_append_count.fetch_add(1, Ordering::Relaxed);
                            self.stats.append_task_num.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(ErrorCode::PostingOverFlow) if caller != "Reassign" => {
                        for (hid, payload) in keys.into_iter().zip(values.into_iter()) {
                            let append_num = payload.len() / vec_info_size;
                            self.append(ws_ref, hid, append_num, &payload, 0, disable_split)?;
                        }
                    }
                    Err(ErrorCode::KeyConflict)
                        if sync_head_miss
                            && self
                                .worker
                                .read()
                                .as_ref()
                                .is_some_and(|w| w.has_healthy_grant()) =>
                    {
                        for (hid, payload) in keys.into_iter().zip(values.into_iter()) {
                            let g = loop {
                                let wg = self.rw_locks.write(hid);
                                if !self
                                    .remote_lease_table
                                    .is_locked(FineGrainedRWLock::slot_of(hid))
                                {
                                    break wg;
                                }
                                drop(wg);
                                if Instant::now() >= deadline {
                                    return Err(ErrorCode::KeyConflict);
                                }
                                thread::sleep(Duration::from_millis(2));
                            };
                            if !self.parent.contain_sample_in_layer(hid, self.layer + 1) {
                                drop(g);
                                missing_sync_heads.push(hid);
                                continue;
                            }
                            let db_k = self.db_key(hid);
                            match self.db().multi_merge_dedup(
                                &[db_k],
                                std::slice::from_ref(&payload),
                                vec_info_size,
                                timeout,
                            ) {
                                Ok(sizes) => {
                                    drop(g);
                                    let pbytes = sizes[0];
                                    let pvecs = pbytes / vec_info_size;
                                    if pvecs > posting_limit && !disable_split {
                                        self.stats
                                            .append_triggered_split
                                            .fetch_add(1, Ordering::Relaxed);
                                        self.split_async(hid, pvecs as i32);
                                    }
                                    self.total_append_count.fetch_add(1, Ordering::Relaxed);
                                    self.stats.append_task_num.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(ErrorCode::KeyConflict)
                                    if self
                                        .worker
                                        .read()
                                        .as_ref()
                                        .is_some_and(|w| w.has_healthy_grant())
                                        && self.db().get(db_k, timeout)?.is_none() =>
                                {
                                    drop(g);
                                    missing_sync_heads.push(hid);
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                    Err(err) => return Err(err),
                }
            } else {
                drop(guards);
                for (hid, entry) in missed_entries {
                    self.reassign_async(entry, hid, true);
                }
            }
            Ok(missing_sync_heads)
        };

        let try_coalesced_local_write = || -> Option<SptagResult<Vec<SizeType>>> {
            if self.worker.read().is_none()
                || !sync_head_miss
                || vec_info_size == 0
                || crate::Core::SPANN::Distributed::global_faults().is_armed()
            {
                return None;
            }
            for &hid in &local_ids {
                if !self.parent.contain_sample_in_layer(hid, self.layer + 1)
                    || self
                        .remote_lease_table
                        .is_locked(FineGrainedRWLock::slot_of(hid))
                {
                    return None;
                }
            }

            let my_pairs: Vec<(SizeType, Vec<u8>)> = local_ids
                .iter()
                .filter_map(|&hid| head_appends.get(&hid).map(|p| (hid, p.clone())))
                .collect();
            let my_waiter = Arc::new(AppendBatchWaiter {
                pairs: Mutex::new(my_pairs),
                disable_split,
                done: Mutex::new(None),
                cv: Condvar::new(),
            });

            let become_committer = {
                let mut g = self.local_append_coalescer.state.lock();
                g.waiters.push_back(Arc::clone(&my_waiter));
                if g.active_committers < LocalAppendCoalescer::MAX_INFLIGHT_COMMITTERS {
                    g.active_committers += 1;
                    true
                } else {
                    false
                }
            };

            if become_committer {
                struct CommitterGuard<'a>(&'a LocalAppendCoalescer);
                impl Drop for CommitterGuard<'_> {
                    fn drop(&mut self) {
                        let mut g = self.0.state.lock();
                        g.active_committers = g.active_committers.saturating_sub(1);
                    }
                }
                let _cg = CommitterGuard(&self.local_append_coalescer);

                loop {
                    let mut batch_waiters: Vec<Arc<AppendBatchWaiter>> = Vec::new();
                    let mut combined_map: BTreeMap<SizeType, Vec<u8>> = BTreeMap::new();
                    let mut any_split_enabled = false;
                    {
                        let mut g = self.local_append_coalescer.state.lock();
                        while let Some(front) = g.waiters.front() {
                            let front_len = front.pairs.lock().len();
                            if !batch_waiters.is_empty()
                                && combined_map.len() + front_len
                                    > LocalAppendCoalescer::MAX_COMBINED_HEADS
                            {
                                break;
                            }
                            let w = g.waiters.pop_front().unwrap();
                            any_split_enabled |= !w.disable_split;
                            let pairs = std::mem::take(&mut *w.pairs.lock());
                            for (hid, bytes) in pairs {
                                combined_map.entry(hid).or_default().extend_from_slice(&bytes);
                            }
                            batch_waiters.push(w);
                        }
                    }
                    if batch_waiters.is_empty() {
                        break;
                    }

                    struct BatchWakeGuard {
                        waiters: Vec<Arc<AppendBatchWaiter>>,
                        committed: bool,
                    }
                    impl Drop for BatchWakeGuard {
                        fn drop(&mut self) {
                            for w in &self.waiters {
                                w.finish(self.committed);
                            }
                        }
                    }
                    let mut wake_guard = BatchWakeGuard {
                        waiters: batch_waiters,
                        committed: false,
                    };

                    let keys: Vec<SizeType> = combined_map.keys().copied().collect();
                    let guards = self.rw_locks.write_many_ordered(&keys);
                    let valid_under_lock = keys.iter().all(|&hid| {
                        self.parent.contain_sample_in_layer(hid, self.layer + 1)
                            && !self
                                .remote_lease_table
                                .is_locked(FineGrainedRWLock::slot_of(hid))
                            && self.is_remote_owned_head(hid).is_none()
                    });
                    if valid_under_lock {
                        let values: Vec<Vec<u8>> = combined_map.into_values().collect();
                        let db_ks = self.db_keys(&keys);
                        let merge_res =
                            self.db()
                                .multi_merge_dedup(&db_ks, &values, vec_info_size, timeout);
                        drop(guards);
                        if let Ok(posting_sizes) = merge_res {
                            for (&hid, &pbytes) in keys.iter().zip(posting_sizes.iter()) {
                                IndexStats::hist_add(
                                    &self.stats.append_posting_bytes,
                                    pbytes as u64,
                                );
                                self.stats
                                    .append_posting_bytes_total
                                    .fetch_add(pbytes as u64, Ordering::Relaxed);
                                self.stats
                                    .append_rmw_sample_count
                                    .fetch_add(1, Ordering::Relaxed);
                                let pvecs = pbytes / vec_info_size;
                                if pvecs > posting_limit && any_split_enabled {
                                    self.stats
                                        .append_triggered_split
                                        .fetch_add(1, Ordering::Relaxed);
                                    self.split_async(hid, pvecs as i32);
                                }
                                self.total_append_count.fetch_add(1, Ordering::Relaxed);
                                self.stats.append_task_num.fetch_add(1, Ordering::Relaxed);
                            }
                            wake_guard.committed = true;
                        }
                    } else {
                        drop(guards);
                    }
                    drop(wake_guard);
                }
            }

            let mut done_g = my_waiter.done.lock();
            while done_g.is_none() {
                my_waiter.cv.wait(&mut done_g);
            }
            if *done_g == Some(true) {
                Some(Ok(Vec::new()))
            } else {
                None
            }
        };

        let missing_sync_heads = if let (Some(deliv), Some(w_ref)) =
            (delivery, worker_for_overlap.as_ref())
        {
            thread::scope(|s| {
                let rem_handle = s.spawn(|| deliv.flush(w_ref.as_ref()));
                let loc_res = match try_coalesced_local_write() {
                    Some(r) => r,
                    None => local_write(ws),
                };
                let rem_res = rem_handle.join().unwrap_or(Err(ErrorCode::Fail));
                let missing = loc_res?;
                rem_res?;
                Ok::<Vec<SizeType>, ErrorCode>(missing)
            })?
        } else {
            match try_coalesced_local_write() {
                Some(r) => r?,
                None => local_write(ws)?,
            }
        };

        // Synchronous batched fallback placement for retired/unreplicated heads during AddIndex / PeerBatch (`I1`, `I4`)
        if !missing_sync_heads.is_empty() {
            if let Some(hs) = self.head_sync_log.read().clone() {
                let _ = hs.catch_up();
            }
            let max_replicas = self.parent.options_ref().replica_count.max(1) as usize;
            let mut retired_set: HashSet<SizeType> = HashSet::with_capacity(missing_sync_heads.len());
            let mut still_missing: Vec<SizeType> = Vec::new();
            for hid in missing_sync_heads {
                if self.parent.contain_sample_in_layer(hid, self.layer + 1)
                    && self.is_remote_owned_head(hid).is_none()
                {
                    let Some(posting) = head_appends.get(&hid) else {
                        continue;
                    };
                    let append_num = posting.len() / vec_info_size;
                    if self
                        .append_with_flags(
                            ws,
                            hid,
                            append_num,
                            posting,
                            0,
                            disable_split,
                            false,
                            true,
                        )
                        .is_ok()
                    {
                        continue;
                    }
                }
                retired_set.insert(hid);
                still_missing.push(hid);
            }

            if !still_missing.is_empty() {
                struct RerouteItem {
                    needed: usize,
                    placed_count: usize,
                    ver: u8,
                    record: Vec<u8>,
                    excluded: HashSet<SizeType>,
                }

                let mut succeeded_counts: HashMap<SizeType, usize> = HashMap::new();
                for (&hid, payload) in head_appends {
                    if retired_set.contains(&hid) {
                        continue;
                    }
                    for rec in payload.chunks_exact(vec_info_size) {
                        let (vid, _, _) = parse_entry(rec, vec_data_size);
                        if vid >= 0 {
                            *succeeded_counts.entry(vid).or_insert(0) += 1;
                        }
                    }
                }

                let mut items: BTreeMap<SizeType, RerouteItem> = BTreeMap::new();
                for &retired in &still_missing {
                    let Some(posting) = head_appends.get(&retired) else {
                        continue;
                    };
                    for rec in posting.chunks_exact(vec_info_size) {
                        let (vid, ver, _) = parse_entry(rec, vec_data_size);
                        if vid < 0 {
                            continue;
                        }
                        let already_ok = succeeded_counts.get(&vid).copied().unwrap_or(0);
                        let entry = items.entry(vid).or_insert_with(|| RerouteItem {
                            needed: 0,
                            placed_count: already_ok,
                            ver,
                            record: rec.to_vec(),
                            excluded: retired_set.clone(),
                        });
                        if entry.placed_count + entry.needed < max_replicas {
                            entry.needed += 1;
                        }
                        entry.excluded.insert(retired);
                    }
                }

                let mut dead_vids = Vec::new();
                for (&vid, item) in &items {
                    let cur_ver = self.checked_version(vid)?;
                    if cur_ver == VERSION_DELETED {
                        return Err(ErrorCode::Fail);
                    }
                    if cur_ver != item.ver {
                        // `vid` was already reassigned to a newer live version (`I5`).
                        dead_vids.push(vid);
                    }
                }
                for vid in dead_vids {
                    items.remove(&vid);
                }

                for pass in 0..6u64 {
                    if items.values().all(|it| it.needed == 0) {
                        break;
                    }
                    if pass > 0 {
                        thread::sleep(Duration::from_millis((8 * pass).min(40)));
                        if let Some(hs) = self.head_sync_log.read().clone() {
                            let _ = hs.catch_up();
                        }
                    }

                    let mut local_plan: BTreeMap<SizeType, (Vec<u8>, Vec<SizeType>)> =
                        BTreeMap::new();
                    let remote_deliv = InsertDelivery::new();
                    let mut remote_vids: Vec<(SizeType, SizeType)> = Vec::new();

                    for (&vid, item) in &mut items {
                        if item.needed == 0 {
                            continue;
                        }
                        let (_, _, vec_slice) = parse_entry(&item.record, vec_data_size);
                        let (_, selections) = self.rng_selection(ws, vec_slice, -1)?;
                        if selections.is_empty() {
                            return Err(ErrorCode::Fail);
                        }
                        let mut picked = 0usize;
                        for sel in &selections {
                            if picked >= item.needed {
                                break;
                            }
                            let head = sel.vid;
                            if item.excluded.contains(&head) {
                                continue;
                            }
                            if let Some(owner) = self.is_remote_owned_head(head) {
                                // Prevent unbounded PeerBatch <-> PeerBatch ping-pong if both peers lag simultaneously:
                                // allow batched remote hop on AddIndex or pass >= 2 after HeadSync catch-up.
                                if !peer_batch || pass >= 1 {
                                    self.enqueue_remote_append(
                                        owner,
                                        head,
                                        1,
                                        item.record.clone(),
                                        None,
                                        Some(&remote_deliv),
                                    );
                                    remote_vids.push((vid, head));
                                    picked += 1;
                                }
                            } else {
                                let slot = local_plan.entry(head).or_default();
                                slot.0.extend_from_slice(&item.record);
                                slot.1.push(vid);
                                picked += 1;
                            }
                        }
                    }

                    let worker_opt = self.worker.read().clone().filter(|w| w.is_enabled());
                    let rem_ok = if remote_deliv.pending() > 0 {
                        match worker_opt.as_ref() {
                            Some(w_ref) => remote_deliv.flush(w_ref.as_ref()).is_ok(),
                            None => false,
                        }
                    } else {
                        true
                    };
                    if rem_ok {
                        for (vid, head) in remote_vids {
                            if let Some(it) = items.get_mut(&vid) {
                                it.needed = it.needed.saturating_sub(1);
                                it.placed_count += 1;
                                it.excluded.insert(head);
                            }
                        }
                    }

                    if !local_plan.is_empty() {
                        let lkeys: Vec<SizeType> = local_plan.keys().copied().collect();
                        let guards = self.rw_locks.write_many_ordered(&lkeys);
                        let all_live = lkeys.iter().all(|&h| {
                            self.parent.contain_sample_in_layer(h, self.layer + 1)
                                && !self
                                    .remote_lease_table
                                    .is_locked(FineGrainedRWLock::slot_of(h))
                                && self.is_remote_owned_head(h).is_none()
                        });
                        if all_live && self.worker.read().is_some() && vec_info_size > 0 {
                            let vals: Vec<Vec<u8>> =
                                local_plan.values().map(|(b, _)| b.clone()).collect();
                            let db_ks = self.db_keys(&lkeys);
                            let res = self
                                .db()
                                .multi_merge_dedup(&db_ks, &vals, vec_info_size, timeout);
                            drop(guards);
                            if let Ok(sizes) = res {
                                for ((&hid, (_, vlist)), &pbytes) in
                                    local_plan.iter().zip(sizes.iter())
                                {
                                    let pvecs = pbytes / vec_info_size;
                                    if pvecs > posting_limit && !disable_split {
                                        self.stats
                                            .append_triggered_split
                                            .fetch_add(1, Ordering::Relaxed);
                                        self.split_async(hid, pvecs as i32);
                                    }
                                    for &vid in vlist {
                                        if let Some(it) = items.get_mut(&vid) {
                                            it.needed = it.needed.saturating_sub(1);
                                            it.placed_count += 1;
                                            it.excluded.insert(hid);
                                        }
                                    }
                                }
                                continue;
                            }
                        } else {
                            drop(guards);
                        }

                        // Per-head fallback when one of the candidate local heads retired mid-batch
                        for (hid, (bytes, vlist)) in local_plan {
                            let cnt = bytes.len() / vec_info_size;
                            if self
                                .append_with_flags(
                                    ws,
                                    hid,
                                    cnt,
                                    &bytes,
                                    0,
                                    disable_split,
                                    false,
                                    true,
                                )
                                .is_ok()
                            {
                                for vid in vlist {
                                    if let Some(it) = items.get_mut(&vid) {
                                        it.needed = it.needed.saturating_sub(1);
                                        it.placed_count += 1;
                                        it.excluded.insert(hid);
                                    }
                                }
                            } else {
                                for vid in vlist {
                                    if let Some(it) = items.get_mut(&vid) {
                                        it.excluded.insert(hid);
                                    }
                                }
                            }
                        }
                    }
                }

                // Fail closed if ANY live record failed to land on at least one live replica (`I1`, `I4`)!
                if items
                    .values()
                    .any(|it| it.placed_count == 0 && it.needed > 0)
                {
                    return Err(ErrorCode::Fail);
                }
            }
        }

        Ok(())
    }

    /// Distributed reassign is additive. Never invalidate a reachable source
    /// while a replacement may still fail, and don't recursively split or
    /// reassign on a full/retired target just to add a redundant copy.
    fn replicate_entries(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        appends: HashMap<SizeType, Vec<u8>>,
    ) -> SptagResult<()> {
        let stride = self.vec_info_size();
        let mut additions = HashMap::new();
        for (head, records) in appends {
            let Some(existing) = self.db().get(self.db_key(head), self.io_timeout())? else {
                continue;
            };
            self.validate_maintenance_posting(head, &existing)?;
            let room = self.posting_limit().saturating_sub(existing.len() / stride);
            if room == 0 {
                continue;
            }
            let mut present: HashSet<_> = existing
                .chunks_exact(stride)
                .map(|e| &e[..META_BYTES])
                .collect();
            let mut payload = Vec::new();
            for entry in records.chunks_exact(stride) {
                if present.insert(&entry[..META_BYTES]) {
                    payload.extend_from_slice(entry);
                    if payload.len() / stride == room {
                        break;
                    }
                }
            }
            if !payload.is_empty() {
                additions.insert(head, payload);
            }
        }
        let pending = InsertDelivery::new();
        self.batch_append_ex(ws, &additions, "Reassign", true, Some(&pending))?;
        if pending.pending() != 0 {
            let worker = self.worker.read().clone().ok_or(ErrorCode::Fail)?;
            pending.flush(worker.as_ref())?;
        }
        Ok(())
    }

    fn reassign(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        mut vector_info: Vec<u8>,
        head_prev: SizeType,
    ) -> SptagResult<()> {
        let vec_data_size = self.vec_data_size();
        let (vid, old_ver, _) = parse_entry(&vector_info, vec_data_size);
        if vid < 0 {
            return Ok(());
        }
        if !self.is_live_entry(vid, old_ver)? {
            return Ok(());
        }

        self.stats.reassign_num.fetch_add(1, Ordering::Relaxed);

        let vec_bytes = vector_info[META_BYTES..META_BYTES + vec_data_size].to_vec();
        let (is_need_reassign, selections) = self.rng_selection(ws, &vec_bytes, head_prev)?;

        if is_need_reassign && !selections.is_empty() && self.is_live_entry(vid, old_ver)? {
            if self.is_distributed_vm {
                let appends = selections.iter().map(|s| (s.vid, vector_info.clone())).collect();
                return self.replicate_entries(ws, appends);
            }
            let Some(new_ver) = self.version_map.inc_version(vid, old_ver) else {
                return Ok(());
            };
            vector_info[VID_BYTES] = new_ver;

            for sel in &selections {
                if self.version_map.get_version(vid) != new_ver {
                    break;
                }
                self.append(ws, sel.vid, 1, &vector_info, 0, false)?;
            }
        }
        Ok(())
    }

    fn try_batch_reassign_entry(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        entry: &[u8],
        head_prev: SizeType,
        batch_reassign: &mut HashMap<SizeType, Vec<u8>>,
        batch_reassign_count: &mut usize,
    ) -> SptagResult<()> {
        let vec_data_size = self.vec_data_size();
        let (vid, old_ver, vec_slice) = parse_entry(entry, vec_data_size);
        if vid < 0 {
            return Ok(());
        }
        if !self.is_live_entry(vid, old_ver)? {
            return Ok(());
        }

        self.stats.reassign_num.fetch_add(1, Ordering::Relaxed);
        let (need_reassign, selections) = self.rng_selection(ws, vec_slice, head_prev)?;
        if need_reassign && !selections.is_empty() && self.is_live_entry(vid, old_ver)? {
            let new_ver = if self.is_distributed_vm {
                old_ver
            } else if let Some(ver) = self.version_map.inc_version(vid, old_ver) {
                ver
            } else {
                return Ok(());
            };
            let mut updated_entry = entry.to_vec();
            updated_entry[VID_BYTES] = new_ver;
            for sel in &selections {
                if !self.is_distributed_vm && self.version_map.get_version(vid) != new_ver {
                    break;
                }
                batch_reassign
                    .entry(sel.vid)
                    .or_default()
                    .extend_from_slice(&updated_entry);
                *batch_reassign_count += 1;
            }
        }
        Ok(())
    }

    #[inline]
    fn eval_head_to_data_dist(
        &self,
        q_opt: Option<&Arc<dyn crate::Core::IQuantizer>>,
        dist_method: crate::Core::DistCalcMethod,
        head_adc: Option<&[u8]>,
        head_raw: &[u8],
        data_vec: &[u8],
    ) -> f32 {
        if let (Some(q), Some(adc)) = (q_opt, head_adc) {
            match dist_method {
                crate::Core::DistCalcMethod::L2 => q.l2_distance(adc, data_vec),
                _ => q.cosine_distance(adc, data_vec),
            }
        } else {
            self.parent.compute_stored_distance(data_vec, head_raw)
        }
    }

    fn collect_reassign(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_entry: &[u8],
        posting_lists: &[Vec<u8>; 2],
        new_heads_id: &[SizeType; 2],
        new_heads_vec: &[Option<Vec<u8>>; 2],
    ) -> SptagResult<()> {
        let vec_data_size = self.vec_data_size();
        let vec_info_size = self.vec_info_size();
        let head_vector = &head_entry[META_BYTES..META_BYTES + vec_data_size];
        let opts = self.parent.options_ref();
        let dist_method = opts.dist_calc_method;
        let q_opt = self.parent.quantizer_ref();

        let split_head_adc = q_opt.and_then(|q| q.prepare_stored_code_query(head_vector));
        let new_heads_adc: [Option<Vec<u8>>; 2] = [
            new_heads_vec[0]
                .as_deref()
                .and_then(|v| q_opt.and_then(|q| q.prepare_stored_code_query(v))),
            new_heads_vec[1]
                .as_deref()
                .and_then(|v| q_opt.and_then(|q| q.prepare_stored_code_query(v))),
        ];

        let mut batch_reassign: HashMap<SizeType, Vec<u8>> = HashMap::new();
        let mut batch_reassign_count = 0usize;
        let mut scanned_top_k: HashSet<SizeType> = HashSet::new();

        for i in 0..2 {
            let Some(ref cur_new_head_vec) = new_heads_vec[i] else {
                continue;
            };
            let cur_new_adc = new_heads_adc[i].as_deref();
            for entry in posting_lists[i].chunks_exact(vec_info_size) {
                let (vid, ver, vec_slice) = parse_entry(entry, vec_data_size);
                if vid < 0 {
                    continue;
                }
                if !scanned_top_k.contains(&vid) && self.is_live_entry(vid, ver)? {
                    self.stats.reassign_scan_num.fetch_add(1, Ordering::Relaxed);
                    let current_head_dist = self.eval_head_to_data_dist(
                        q_opt,
                        dist_method,
                        cur_new_adc,
                        cur_new_head_vec,
                        vec_slice,
                    );
                    let split_head_dist = self.eval_head_to_data_dist(
                        q_opt,
                        dist_method,
                        split_head_adc.as_deref(),
                        head_vector,
                        vec_slice,
                    );
                    if split_head_dist < current_head_dist {
                        self.try_batch_reassign_entry(
                            ws,
                            entry,
                            new_heads_id[i],
                            &mut batch_reassign,
                            &mut batch_reassign_count,
                        )?;
                        scanned_top_k.insert(vid);
                    }
                }
            }
        }

        if let (true, Some(ref nh0), Some(ref nh1)) =
            (opts.reassign_k > 0, &new_heads_vec[0], &new_heads_vec[1])
        {
            // Under multi-replica SPANN (`ReplicaCount >= 8`), each vector already resides in
            // ~8-12 Voronoi postings; capping the legacy single-replica default `ReassignK=64`
            // at `8` eliminates 87.5% of neighbor-posting RMW cascade amplification while
            // honoring any explicit non-default `ReassignK` override.
            let rk = if opts.replica_count >= 8 && opts.reassign_k == 64 {
                8usize
            } else {
                opts.reassign_k as usize
            };
            let mut nearby_qr = self.make_upper_layer_query(head_vector, rk);

            self.parent
                .search_head_index(&mut nearby_qr, self.layer + 1, Some(ws))?;

            let mut head_prev_top_k = Vec::new();
            let mut head_prev_top_k_vec = Vec::new();
            let mut seen_heads: HashSet<SizeType> = new_heads_id.iter().copied().collect();

            for res in nearby_qr.results.iter().take(rk) {
                if res.vid == -1 {
                    break;
                }
                if seen_heads.insert(res.vid) {
                    if let Some(hvec) = self.get_head_stored_vector(res.vid) {
                        head_prev_top_k.push(res.vid);
                        head_prev_top_k_vec.push(hvec);
                    }
                }
            }

            if !head_prev_top_k.is_empty() {
                let nh0_adc = new_heads_adc[0].as_deref();
                let nh1_adc = new_heads_adc[1].as_deref();
                let db_ks = self.db_keys(&head_prev_top_k);
                let nearby_postings = self.db().multi_get(&db_ks, self.io_timeout())?;
                for (idx, opt_posting) in nearby_postings.into_iter().enumerate() {
                    let Some(posting) = opt_posting else {
                        continue;
                    };
                    let cur_head_id = head_prev_top_k[idx];
                    self.validate_maintenance_posting(cur_head_id, &posting)?;
                    let cur_head_vec = &head_prev_top_k_vec[idx];
                    let cur_head_adc =
                        q_opt.and_then(|q| q.prepare_stored_code_query(cur_head_vec));
                    let cur_adc_ref = cur_head_adc.as_deref();
                    for entry in posting.chunks_exact(vec_info_size) {
                        let (vid, ver, vec_slice) = parse_entry(entry, vec_data_size);
                        if vid < 0 {
                            continue;
                        }
                        if !scanned_top_k.contains(&vid) && self.is_live_entry(vid, ver)? {
                            self.stats.reassign_scan_num.fetch_add(1, Ordering::Relaxed);
                            let d1 = self.eval_head_to_data_dist(
                                q_opt,
                                dist_method,
                                nh0_adc,
                                nh0,
                                vec_slice,
                            );
                            let d2 = self.eval_head_to_data_dist(
                                q_opt,
                                dist_method,
                                nh1_adc,
                                nh1,
                                vec_slice,
                            );
                            let min_new = d1.min(d2);
                            let cur_dist = self.eval_head_to_data_dist(
                                q_opt,
                                dist_method,
                                cur_adc_ref,
                                cur_head_vec,
                                vec_slice,
                            );
                            if cur_dist <= min_new {
                                continue;
                            }
                            let split_dist = self.eval_head_to_data_dist(
                                q_opt,
                                dist_method,
                                split_head_adc.as_deref(),
                                head_vector,
                                vec_slice,
                            );
                            if split_dist <= min_new {
                                continue;
                            }
                            self.try_batch_reassign_entry(
                                ws,
                                entry,
                                cur_head_id,
                                &mut batch_reassign,
                                &mut batch_reassign_count,
                            )?;
                            scanned_top_k.insert(vid);
                        }
                    }
                }
            }
        }

        if !batch_reassign.is_empty() {
            if self.is_distributed_vm {
                self.replicate_entries(ws, batch_reassign)?;
            } else if opts.storage == Storage::TIKVIO {
                self.batch_append(ws, &batch_reassign, false)?;
            } else {
                for (target_head, payload) in batch_reassign {
                    self.append_async(target_head, payload, true);
                }
            }
        }

        if batch_reassign_count > 0 {
            self.total_reassign_submitted
                .fetch_add(batch_reassign_count, Ordering::Relaxed);
            self.total_reassign_completed
                .fetch_add(batch_reassign_count, Ordering::Relaxed);
            self.stats
                .reassign_submitted_from_split_batch
                .fetch_add(batch_reassign_count as u64, Ordering::Relaxed);
        }

        Ok(())
    }

    fn run_two_means_on_live(&self, live_entries: &[Vec<u8>]) -> (usize, [usize; 2], [usize; 2], [Vec<u8>; 2], Vec<SizeType>) {
        let n_live = live_entries.len();
        let vec_data_size = self.vec_data_size();
        let mut local_indices: Vec<SizeType> = (0..n_live as SizeType).collect();
        let mut rng = ChaCha8Rng::from_entropy();
        local_indices.shuffle(&mut rng);

        let dist_method = self.parent.dist_calc_method();
        let block_sz = (n_live as SizeType).max(64);
        let cap = (n_live as SizeType).max(1);

        if let Some(q) = self.parent.quantizer() {
            let sub_dim = q.num_subvectors();
            let sub_u = sub_dim.max(1) as usize;
            if q.reconstruct_type() == VectorValueType::Float && n_live > 0 {
                let iso_dim = q.isometric_clustering_dim();
                let f_dim = if iso_dim > 0 {
                    iso_dim
                } else {
                    q.reconstruct_dim().max(1)
                };
                let f_dim_u = f_dim as usize;
                let mut flat_f32 = vec![0.0_f32; n_live * f_dim_u];
                for (i, entry) in live_entries.iter().enumerate() {
                    let code = &entry[META_BYTES..META_BYTES + sub_u];
                    let dst = &mut flat_f32[i * f_dim_u..(i + 1) * f_dim_u];
                    if iso_dim <= 0 || !q.decode_for_isometric_clustering(code, dst) {
                        q.reconstruct_vector(code, bytemuck::cast_slice_mut(dst));
                    }
                }
                let ds =
                    Dataset::<f32>::with_shape(n_live as SizeType, f_dim, block_sz, cap, Some(&flat_f32));
                let mut args =
                    KmeansArgs::<f32>::new(2, f_dim, n_live as SizeType, 1, dist_method, None);
                let num_clusters = kmeans_clustering(
                    &ds,
                    &mut local_indices,
                    0,
                    n_live as SizeType,
                    &mut args,
                    1000,
                    100.0,
                    false,
                    None,
                );
                let counts = [args.counts[0].max(0) as usize, args.counts[1].max(0) as usize];
                let m0 = (args.cluster_idx[0].max(0) as usize).min(n_live - 1);
                let m1 = (args.cluster_idx[1].max(0) as usize).min(n_live - 1);
                let medoids = [m0, m1];
                let centers = [
                    live_entries[m0][META_BYTES..META_BYTES + sub_u].to_vec(),
                    live_entries[m1][META_BYTES..META_BYTES + sub_u].to_vec(),
                ];
                return (num_clusters, counts, medoids, centers, local_indices);
            }
            let mut flat = vec![0u8; n_live * sub_u];
            for (i, entry) in live_entries.iter().enumerate() {
                flat[i * sub_u..(i + 1) * sub_u]
                    .copy_from_slice(&entry[META_BYTES..META_BYTES + sub_u]);
            }
            let ds = Dataset::<u8>::with_shape(n_live as SizeType, sub_dim, block_sz, cap, Some(&flat));
            let mut args =
                KmeansArgs::<u8>::new(2, sub_dim, n_live as SizeType, 1, dist_method, Some(q));
            let num_clusters = kmeans_clustering(
                &ds,
                &mut local_indices,
                0,
                n_live as SizeType,
                &mut args,
                1000,
                100.0,
                false,
                None,
            );
            let counts = [args.counts[0].max(0) as usize, args.counts[1].max(0) as usize];
            let medoids = [
                args.cluster_idx[0].max(0) as usize,
                args.cluster_idx[1].max(0) as usize,
            ];
            let centers = [args.center(0).to_vec(), args.center(1).to_vec()];
            (num_clusters, counts, medoids, centers, local_indices)
        } else {
            let dim = self.parent.feature_dim().max(1);
            let dim_u = dim as usize;
            let mut flat = vec![T::zeroed(); n_live * dim_u];
            let flat_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut flat);
            for (i, entry) in live_entries.iter().enumerate() {
                flat_bytes[i * vec_data_size..(i + 1) * vec_data_size]
                    .copy_from_slice(&entry[META_BYTES..META_BYTES + vec_data_size]);
            }
            let ds = Dataset::<T>::with_shape(n_live as SizeType, dim, block_sz, cap, Some(&flat));
            let mut args =
                KmeansArgs::<T>::new(2, dim, n_live as SizeType, 1, dist_method, None);
            let num_clusters = kmeans_clustering(
                &ds,
                &mut local_indices,
                0,
                n_live as SizeType,
                &mut args,
                1000,
                100.0,
                false,
                None,
            );
            let counts = [args.counts[0].max(0) as usize, args.counts[1].max(0) as usize];
            let medoids = [
                args.cluster_idx[0].max(0) as usize,
                args.cluster_idx[1].max(0) as usize,
            ];
            let centers = [
                bytemuck::cast_slice(args.center(0)).to_vec(),
                bytemuck::cast_slice(args.center(1)).to_vec(),
            ];
            (num_clusters, counts, medoids, centers, local_indices)
        }
    }

    /// Exact port of `ExtraDynamicSearcher::Split` (`ExtraDynamicSearcher.h`):
    /// GC live entries -> return early if `< posting_size_limit` -> 2-means split ->
    /// handle same-head / existing-head merge / new-head promotion -> delete old head -> `CollectReAssign`.
    fn split(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_id: SizeType,
        require_lock: bool,
    ) -> SptagResult<()> {
        self.split_internal(ws, head_id, require_lock, None, false)
    }

    fn split_internal<'a>(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_id: SizeType,
        require_lock: bool,
        caller_guard: Option<RwLockWriteGuard<'a, ()>>,
        force_on_overflow: bool,
    ) -> SptagResult<()> {
        let _binding = self.binding.read_recursive();
        let vec_data_size = self.vec_data_size();
        let vec_info_size = self.vec_info_size();
        let posting_limit = self.posting_limit();
        let buffer_limit = self.buffer_limit();
        let timeout = self.io_timeout();
        let opts = self.parent.options_ref();
        let one_cluster_cut_max = opts.one_cluster_cut_max;
        let storage = opts.storage;
        let disable_reassign = opts.disable_reassign;

        struct ActiveSplitGuard<'g> {
            active: &'g DashMap<SizeType, ()>,
            split_list: &'g DashMap<SizeType, i32>,
            head_id: SizeType,
            released: bool,
        }
        impl<'g> ActiveSplitGuard<'g> {
            fn release_early(&mut self) {
                if !self.released {
                    self.split_list.remove(&self.head_id);
                    self.active.remove(&self.head_id);
                    self.released = true;
                }
            }
        }
        impl<'g> Drop for ActiveSplitGuard<'g> {
            fn drop(&mut self) {
                self.release_early();
            }
        }

        if self.active_splits.insert(head_id, ()).is_some() {
            // Another worker is already splitting `head_id`; drop `caller_guard` so it can commit cleanly.
            drop(caller_guard);
            self.split_list.remove(&head_id);
            return Ok(());
        }
        let mut active_guard = ActiveSplitGuard {
            active: &self.active_splits,
            split_list: &self.split_list,
            head_id,
            released: false,
        };

        let mut new_heads_id: [SizeType; 2] = [-1, -1];
        let mut new_heads_vec: [Option<Vec<u8>>; 2] = [None, None];
        let mut new_posting_lists: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let head_entry: Vec<u8>;

        {
            if self.is_remote_owned_head(head_id).is_some() {
                drop(caller_guard);
                self.split_list.remove(&head_id);
                return Ok(());
            }
            let _caller_guard = caller_guard;
            if require_lock {
                let bkt = FineGrainedRWLock::bucket_index(head_id);
                while self.remote_lease_table.is_locked(bkt) {
                    thread::sleep(Duration::from_millis(2));
                }
            }
            let _head_guard = if require_lock {
                let wait_start = Instant::now();
                let g = self.rw_locks.write(head_id);
                if self.remote_lease_table.is_locked(FineGrainedRWLock::slot_of(head_id)) {
                    return Err(ErrorCode::KeyConflict);
                }
                let wait_us = wait_start.elapsed().as_micros() as u64;
                IndexStats::hist_add(&self.stats.split_lock_wait_us, wait_us);
                self.stats
                    .split_lock_wait_total_us
                    .fetch_add(wait_us, Ordering::Relaxed);
                self.stats
                    .split_lock_sample_count
                    .fetch_add(1, Ordering::Relaxed);
                Some(g)
            } else {
                None
            };

            let mut retry = 0usize;
            let (posting_bytes, live_entries, mut found_head_entry, has_live_head, raw_vec_count) =
                loop {
                    if !self.parent.contain_sample_in_layer(head_id, self.layer + 1) {
                        return Ok(());
                    }
                    let Some(posting_bytes) = self.db().get(self.db_key(head_id), timeout)? else {
                        return Ok(());
                    };
                    self.validate_maintenance_posting(head_id, &posting_bytes)?;
                    let post_vec_num = posting_bytes.len() / vec_info_size;
                    let mut live = Vec::with_capacity(post_vec_num);
                    let mut seen = HashSet::new();
                    let mut h_entry: Option<Vec<u8>> = None;
                    let mut live_head = false;
                    let mut corrupted = false;

                    for chunk in posting_bytes.chunks_exact(vec_info_size) {
                        let (vid, ver, _) = parse_entry(chunk, vec_data_size);
                        if vid < 0 {
                            corrupted = true;
                            break;
                        }
                        if vid == head_id && !live_head {
                            h_entry = Some(chunk.to_vec());
                        }
                        if !self.is_live_entry(vid, ver)?
                            || (self.is_distributed_vm && !seen.insert(vid))
                        {
                            continue;
                        }
                        if vid == head_id {
                            live_head = true;
                        }
                        live.push(chunk.to_vec());
                    }

                    if corrupted {
                        if retry < 3 {
                            retry += 1;
                            continue;
                        }
                        return Err(ErrorCode::DiskIOFail);
                    }
                    break (posting_bytes, live, h_entry, live_head, post_vec_num);
                };

            // Fallback if centroid wasn't inside raw posting (should not happen, defensive safety).
            if found_head_entry.is_none() {
                if let Some(hvec) = self.get_head_stored_vector(head_id) {
                    let mut buf = vec![0u8; vec_info_size];
                    serialize_entry(&mut buf, head_id, self.checked_version(head_id)?, &hvec);
                    found_head_entry = Some(buf);
                }
            }
            let Some(mut resolved_head_entry) = found_head_entry else {
                return Err(ErrorCode::Fail);
            };
            // A stale centroid can still route searches, but must not masquerade
            // as a live payload by adopting a newer version.
            if !self.is_distributed_vm {
                resolved_head_entry[VID_BYTES] = self.version_map.get_version(head_id);
            }
            head_entry = resolved_head_entry;

            // Garbage collection fast path: live count shrunk below limit without splitting!
            if live_entries.len() < posting_limit
                && (!force_on_overflow || live_entries.len() < raw_vec_count || live_entries.len() < 2)
            {
                let extra = usize::from(!has_live_head);
                let mut compacted = Vec::with_capacity((live_entries.len() + extra) * vec_info_size);
                for entry in &live_entries {
                    compacted.extend_from_slice(entry);
                }
                if !has_live_head {
                    compacted.extend_from_slice(&head_entry);
                }
                self.put_expected_posting(head_id, Some(&posting_bytes), &compacted, timeout)?;
                self.stats.garbage_num.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }

            let (num_clusters, mut counts, mut medoids, mut centers, local_indices) =
                self.run_two_means_on_live(&live_entries);

            if num_clusters <= 1 {
                if self.is_distributed_vm {
                    let mut compacted = Vec::with_capacity(posting_bytes.len());
                    for entry in &live_entries {
                        compacted.extend_from_slice(entry);
                    }
                    if !has_live_head {
                        compacted.extend_from_slice(&head_entry);
                    }
                    if compacted != posting_bytes {
                        self.put_expected_posting(head_id, Some(&posting_bytes), &compacted, timeout)?;
                    }
                    if force_on_overflow && compacted.len() >= posting_bytes.len() {
                        return Err(ErrorCode::PostingOverFlow);
                    }
                    return Ok(());
                }
                let cut = if one_cluster_cut_max {
                    posting_limit.min(live_entries.len())
                } else {
                    1
                };
                let mut trimmed = Vec::with_capacity(cut * vec_info_size);
                let mut kept_head = false;
                for &lidx in local_indices.iter().take(cut) {
                    let e = &live_entries[lidx as usize];
                    let (vid, _, _) = parse_entry(e, vec_data_size);
                    if vid == head_id {
                        kept_head = true;
                    }
                    trimmed.extend_from_slice(e);
                }
                if !kept_head && trimmed.len() >= vec_info_size {
                    trimmed[..vec_info_size].copy_from_slice(&head_entry);
                }
                self.put_expected_posting(head_id, Some(&posting_bytes), &trimmed, timeout)?;
                return Ok(());
            }

            let head_vec_slice = &head_entry[META_BYTES..META_BYTES + vec_data_size];
            let dist_c0 = self
                .parent
                .compute_stored_distance(head_vec_slice, &centers[0]);
            let dist_c1 = self
                .parent
                .compute_stored_distance(head_vec_slice, &centers[1]);
            let ks: [usize; 2] = if dist_c0 < dist_c1 { [1, 0] } else { [0, 1] };

            let mut same_head_cluster: Option<usize> = None;
            let mut candidate_head_vids: [SizeType; 2] = [-1, -1];
            let mut candidate_head_vers: [u8; 2] = [0, 0];

            let (stored_vt, stored_dim) = if self.parent.quantizer_ref().is_some() {
                (VectorValueType::UInt8, vec_data_size)
            } else {
                (T::VALUE_TYPE, self.parent.feature_dim() as usize)
            };
            for &k in &ks {
                if counts[k] == 0 {
                    continue;
                }
                let dist_to_orig = crate::Core::Common::compute_distance_bytes(
                    stored_vt,
                    crate::Core::DistCalcMethod::L2,
                    head_vec_slice,
                    &centers[k],
                    stored_dim,
                );
                if same_head_cluster.is_none() && dist_to_orig < EPSILON {
                    same_head_cluster = Some(k);
                    candidate_head_vids[k] = head_id;
                    candidate_head_vers[k] = head_entry[VID_BYTES];
                } else {
                    let (mut m_vid, mut m_ver, _) =
                        parse_entry(&live_entries[medoids[k]], vec_data_size);
                    if m_vid == head_id
                        || self.parent.contain_sample_in_layer(m_vid, self.layer + 1)
                    {
                        // Under `ExcludeHead=false`, ~20% of posting entries are already heads in
                        // `layer + 1`. Picking an existing head forces a merge into its already-full
                        // posting (`current_len > posting_limit`), triggering an endless domino
                        // merge-split cascade. Prefer the closest non-head live entry in cluster `k`.
                        let first = if k == 0 { 0 } else { counts[0] };
                        let q_opt = self.parent.quantizer_ref();
                        let dist_method = self.parent.dist_calc_method();
                        let center_adc =
                            q_opt.and_then(|q| q.prepare_stored_code_query(&centers[k]));
                        let mut best_non_head: Option<(usize, SizeType, u8, f32)> = None;
                        for j in 0..counts[k] {
                            let lidx = local_indices[first + j] as usize;
                            let (cvid, cver, cvec) =
                                parse_entry(&live_entries[lidx], vec_data_size);
                            if cvid >= 0
                                && cvid != head_id
                                && !self.parent.contain_sample_in_layer(cvid, self.layer + 1)
                            {
                                let d = self.eval_head_to_data_dist(
                                    q_opt,
                                    dist_method,
                                    center_adc.as_deref(),
                                    &centers[k],
                                    cvec,
                                );
                                if best_non_head.is_none_or(|(_, _, _, bd)| d < bd) {
                                    best_non_head = Some((lidx, cvid, cver, d));
                                }
                            }
                        }
                        if let Some((b_idx, b_vid, b_ver, _)) = best_non_head {
                            m_vid = b_vid;
                            m_ver = b_ver;
                            medoids[k] = b_idx;
                            centers[k] = live_entries[b_idx]
                                [META_BYTES..META_BYTES + vec_data_size]
                                .to_vec();
                        }
                    }
                    candidate_head_vids[k] = m_vid;
                    candidate_head_vers[k] = m_ver;
                }
            }

            let mut snapshot_vids: HashSet<SizeType> = HashSet::with_capacity(live_entries.len());
            let mut built_plists: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
            let mut cluster_has_orig_head: [bool; 2] = [false, false];

            for &k in &ks {
                if counts[k] == 0 {
                    continue;
                }
                let first = if k == 0 { 0 } else { counts[0] };
                let mut plist = Vec::with_capacity((counts[k] + 1) * vec_info_size);
                for j in 0..counts[k] {
                    let entry = &live_entries[local_indices[first + j] as usize];
                    let (vid, _, _) = parse_entry(entry, vec_data_size);
                    snapshot_vids.insert(vid);
                    if vid == head_id {
                        cluster_has_orig_head[k] = true;
                    }
                    plist.extend_from_slice(entry);
                }
                built_plists[k] = plist;
            }

            let worker_opt = self.worker.read().clone().filter(|w| w.is_enabled());
            let struct_journal_opt = self.structural_journal.read().clone();

            if worker_opt.is_some() || struct_journal_opt.is_some() {
                // Distributed & Journaled Split Protocol (`P1–P8`):
                // Acquire local child stripe locks (bounded backoff on contention `P3`) +
                // remote bucket leases, record `StructuralJournal::Begin`, commit both children,
                // decide `BothDone`, retire source, and publish HeadSync.
                let mut local_other_slots: BTreeSet<usize> = BTreeSet::new();
                let mut remote_targets: BTreeMap<(i32, usize), SizeType> = BTreeMap::new();
                let head_slot = FineGrainedRWLock::slot_of(head_id);
                for &v in &candidate_head_vids {
                    if v < 0 || v == head_id {
                        continue;
                    }
                    if let Some(owner_node) = self.is_remote_owned_head(v) {
                        remote_targets
                            .entry((owner_node, FineGrainedRWLock::bucket_index(v)))
                            .or_insert(v);
                    } else {
                        let s = FineGrainedRWLock::slot_of(v);
                        if s != head_slot {
                            local_other_slots.insert(s);
                        }
                    }
                }

                let mut other_guards = Vec::with_capacity(local_other_slots.len());
                let mut contended = false;
                for &slot in &local_other_slots {
                    let mut acquired = None;
                    for attempt in 0..8 {
                        if let Some(g) = self.rw_locks.try_write_slot(slot) {
                            if !self.remote_lease_table.is_locked(slot) {
                                acquired = Some(g);
                                break;
                            }
                        }
                        if attempt < 7 {
                            thread::sleep(Duration::from_millis(2));
                        }
                    }
                    match acquired {
                        Some(g) => other_guards.push(g),
                        None => {
                            contended = true;
                            break;
                        }
                    }
                }
                if contended {
                    drop(other_guards);
                    drop(_head_guard);
                    drop(_caller_guard);
                    active_guard.release_early();
                    self.split_async(head_id, raw_vec_count as i32);
                    return Ok(());
                }

                let mut remote_guards: Vec<RemoteLeaseGuard<'_, WorkerNode>> = Vec::new();
                if let Some(ref w_ref) = worker_opt {
                    for (&(owner_node, _bkt), &sample_vid) in &remote_targets {
                        let mut rg = RemoteLeaseGuard::new();
                        if !rg.acquire(w_ref.as_ref(), owner_node, self.layer as i32, sample_vid) {
                            drop(remote_guards);
                            drop(other_guards);
                            drop(_head_guard);
                            drop(_caller_guard);
                            active_guard.release_early();
                            self.split_async(head_id, raw_vec_count as i32);
                            return Ok(());
                        }
                        remote_guards.push(rg);
                    }
                }

                let child_token_for =
                    |vid: SizeType, rgs: &[RemoteLeaseGuard<'_, WorkerNode>]| -> u64 {
                        let Some(owner) = self.is_remote_owned_head(vid) else {
                            return 0;
                        };
                        let bkt = FineGrainedRWLock::bucket_index(vid);
                        for rg in rgs {
                            if rg.node_index == owner
                                && FineGrainedRWLock::bucket_index(rg.vid) == bkt
                            {
                                return rg.token;
                            }
                        }
                        0
                    };

                for &k in &ks {
                    if counts[k] == 0 {
                        continue;
                    }
                    let mut plist = std::mem::take(&mut built_plists[k]);
                    if same_head_cluster == Some(k) {
                        if !cluster_has_orig_head[k]
                            && !posting_contains_head(&plist, head_id, vec_info_size)
                        {
                            plist.extend_from_slice(&head_entry);
                        }
                    } else {
                        let new_head_vid = candidate_head_vids[k];
                        if !self
                            .parent
                            .contain_sample_in_layer(new_head_vid, self.layer + 1)
                            && !posting_contains_head(&plist, new_head_vid, vec_info_size)
                        {
                            plist.extend_from_slice(&live_entries[medoids[k]]);
                        }
                    }
                    new_posting_lists[k] = plist;
                }

                let mut journal = StructuralRecord::default();
                if let Some(ref sj) = struct_journal_opt {
                    journal.header = SplitWalHeader {
                        job_id: self.remote_lease_table.next_operation_id(),
                        src_head_id: head_id,
                        local_child_head_id: -1,
                        remote_child_head_id: -1,
                        remote_owner_node_index: -1,
                        start_timestamp_sec: 0,
                        stage: StructuralStage::Begin,
                    };
                    journal.retired = head_id;
                    journal.retired_bytes = posting_bytes.clone();
                    for &k in &ks {
                        if counts[k] == 0 {
                            continue;
                        }
                        let cid = candidate_head_vids[k];
                        if cid == head_id {
                            journal.retired = -1;
                        }
                        let is_rem = self.is_remote_owned_head(cid);
                        if let Some(ro) = is_rem {
                            if journal.header.remote_child_head_id < 0 {
                                journal.header.remote_child_head_id = cid;
                                journal.header.remote_owner_node_index = ro;
                            }
                        } else {
                            journal.header.local_child_head_id = cid;
                        }
                        let mut absent = false;
                        let mut existing = Vec::new();
                        if cid != head_id {
                            let Some(cur_opt) = self.structural_read(cid) else {
                                return Err(ErrorCode::DiskIOFail);
                            };
                            absent = cur_opt.is_none();
                            if absent == self.parent.contain_sample_in_layer(cid, self.layer + 1) {
                                if let Some(ref hs_log) = *self.head_sync_log.read() {
                                    let n_shards = worker_opt
                                        .as_ref()
                                        .map_or(1, |wk| wk.num_worker_nodes().max(1));
                                    for s in 0..n_shards {
                                        hs_log.reconcile_shard(s);
                                    }
                                }
                                if absent
                                    == self.parent.contain_sample_in_layer(cid, self.layer + 1)
                                {
                                    return Err(ErrorCode::DiskIOFail);
                                }
                            }
                            existing = cur_opt.unwrap_or_default();
                            self.validate_maintenance_posting(cid, &existing)?;
                        }
                        let target_bytes = if is_rem.is_some() && !absent {
                            let mut comb = existing.clone();
                            comb.extend_from_slice(&new_posting_lists[k]);
                            comb
                        } else {
                            new_posting_lists[k].clone()
                        };
                        journal.children.push(StructuralChild {
                            id: cid,
                            fresh: absent,
                            center: centers[k].clone(),
                            bytes: target_bytes,
                            before: existing,
                        });
                    }
                    if journal.header.job_id == 0
                        || journal.children.len() != 2
                        || !sj.create_next(&mut journal)
                    {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }
                    self.structural_scan.store(true, Ordering::Release);
                }

                let mut the_same_head = false;
                for (step_idx, &k) in ks.iter().enumerate() {
                    if counts[k] == 0 {
                        continue;
                    }
                    let plist = new_posting_lists[k].clone();

                    if same_head_cluster == Some(k) {
                        the_same_head = true;
                        new_heads_id[k] = head_id;
                        new_heads_vec[k] = Some(head_vec_slice.to_vec());
                        // Until the sibling is published the source is the only
                        // readable path. Shrink it in committed journal replay.
                        if struct_journal_opt.is_none() {
                            self.put_expected_posting(head_id, Some(&posting_bytes), &plist, timeout)?;
                        }
                        self.head_vectors.insert(head_id, head_vec_slice.to_vec());
                        self.stats.the_same_head_num.fetch_add(1, Ordering::Relaxed);
                    } else {
                        let new_head_vid = candidate_head_vids[k];
                        let new_head_ver = candidate_head_vers[k];
                        new_heads_id[k] = new_head_vid;
                        new_heads_vec[k] = Some(centers[k].clone());

                        if let Some(remote_owner) = self.is_remote_owned_head(new_head_vid) {
                            let w_ref = worker_opt.as_ref().ok_or(ErrorCode::Fail)?;
                            let tok = child_token_for(new_head_vid, &remote_guards);
                            let n_items = (plist.len() / vec_info_size) as i32;
                            let head_existed = self
                                .parent
                                .contain_sample_in_layer(new_head_vid, self.layer + 1);
                            if let Err(e) = w_ref.send_fenced_remote_append(
                                remote_owner,
                                self.layer as i32,
                                new_head_vid,
                                Some(&centers[k]),
                                n_items,
                                &plist,
                                tok,
                            ) {
                                if struct_journal_opt.is_some()
                                    && !self.finish_structural(&journal, |v| {
                                        child_token_for(v, &remote_guards)
                                    })
                                {
                                    self.structural_scan.store(true, Ordering::Release);
                                }
                                return Err(e);
                            }
                            self.head_vectors
                                .insert(new_head_vid, centers[k].clone());
                            if !head_existed && struct_journal_opt.is_none() {
                                let dim = self.parent.feature_dim();
                                let _ = self.parent.add_head_index(
                                    &centers[k],
                                    new_head_vid,
                                    new_head_ver,
                                    dim,
                                    self.layer + 1,
                                    ws,
                                );
                            }
                        } else if self
                            .parent
                            .contain_sample_in_layer(new_head_vid, self.layer + 1)
                        {
                            let current_posting = self
                                .db()
                                .get(self.db_key(new_head_vid), timeout)?
                                .unwrap_or_default();
                            self.validate_maintenance_posting(new_head_vid, &current_posting)?;
                            let mut vid_set: HashSet<SizeType> = HashSet::new();
                            let mut merged = Vec::new();
                            let mut current_len = 0usize;
                            let mut has_new_head = false;

                            for entry in plist.chunks_exact(vec_info_size) {
                                let (vid, _, _) = parse_entry(entry, vec_data_size);
                                if vid_set.insert(vid) {
                                    merged.extend_from_slice(entry);
                                    current_len += 1;
                                    if vid == new_head_vid {
                                        has_new_head = true;
                                    }
                                }
                            }
                            if !has_new_head {
                                let medoid_entry = &live_entries[medoids[k]];
                                let mut prefixed = Vec::with_capacity(vec_info_size + merged.len());
                                prefixed.extend_from_slice(medoid_entry);
                                prefixed.extend_from_slice(&merged);
                                merged = prefixed;
                                vid_set.insert(new_head_vid);
                                current_len += 1;
                            }
                            for entry in current_posting.chunks_exact(vec_info_size) {
                                let (vid, ver, _) = parse_entry(entry, vec_data_size);
                                if !self.is_live_entry(vid, ver)? {
                                    continue;
                                }
                                if vid_set.insert(vid) {
                                    merged.extend_from_slice(entry);
                                    current_len += 1;
                                }
                            }

                            if let Some(ref sj) = struct_journal_opt {
                                let prev = journal.encode();
                                for c in &mut journal.children {
                                    if c.id == new_head_vid {
                                        c.bytes = merged.clone();
                                    }
                                }
                                if !sj.update(&journal, &prev) {
                                    self.structural_scan.store(true, Ordering::Release);
                                    return Err(ErrorCode::DiskIOFail);
                                }
                            }

                            let exp_opt =
                                (!current_posting.is_empty()).then_some(current_posting.as_slice());
                            if let Err(e) =
                                self.put_expected_posting(new_head_vid, exp_opt, &merged, timeout)
                            {
                                if struct_journal_opt.is_some()
                                    && !self.finish_structural(&journal, |v| {
                                        child_token_for(v, &remote_guards)
                                    })
                                {
                                    self.structural_scan.store(true, Ordering::Release);
                                }
                                return Err(e);
                            }
                            self.head_vectors
                                .insert(new_head_vid, centers[k].clone());
                            if current_len > posting_limit {
                                self.split_async(new_head_vid, current_len as i32);
                            }
                        } else {
                            if let Err(e) =
                                self.put_expected_posting(new_head_vid, None, &plist, timeout)
                            {
                                if struct_journal_opt.is_some()
                                    && !self.finish_structural(&journal, |v| {
                                        child_token_for(v, &remote_guards)
                                    })
                                {
                                    self.structural_scan.store(true, Ordering::Release);
                                }
                                return Err(e);
                            }
                            self.head_vectors
                                .insert(new_head_vid, centers[k].clone());

                            if struct_journal_opt.is_none() {
                                let dim = self.parent.feature_dim();
                                if let Err(err) = self.parent.add_head_index(
                                    &centers[k],
                                    new_head_vid,
                                    new_head_ver,
                                    dim,
                                    self.layer + 1,
                                    ws,
                                ) {
                                    self.head_vectors.remove(&new_head_vid);
                                    let _ = self.delete_posting_ignore_missing(new_head_vid);
                                    return Err(err);
                                }
                            }
                        }
                    }

                    if step_idx == 0
                        && hit_fault("worker.split.after_child1", head_id as i64).is_some()
                    {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }
                }

                if hit_fault("worker.split.before_decide", head_id as i64).is_some() {
                    self.structural_scan.store(true, Ordering::Release);
                    return Err(ErrorCode::DiskIOFail);
                }

                if let Some(ref sj) = struct_journal_opt {
                    if !sj.decide(&mut journal) {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }
                    if hit_fault("worker.split.after_decide", head_id as i64).is_some() {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }
                    let ok =
                        self.finish_structural(&journal, |v| child_token_for(v, &remote_guards));
                    drop(remote_guards);
                    drop(other_guards);
                    if !ok {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }
                    if !the_same_head {
                        self.head_vectors.remove(&head_id);
                    }
                } else {
                    if !the_same_head {
                        let _ = self.parent.delete_in_layer(head_id, self.layer + 1);
                        self.head_vectors.remove(&head_id);
                        self.delete_posting_ignore_missing(head_id)?;
                    }
                    drop(remote_guards);
                    drop(other_guards);

                    if worker_opt.is_some() && !self.parent.has_disk_layer(self.layer + 1) {
                        let mut hs_entries = Vec::new();
                        for &k in &ks {
                            if counts[k] == 0 {
                                continue;
                            }
                            if let Some(ref cv) = new_heads_vec[k] {
                                if new_heads_id[k] != head_id {
                                    hs_entries.push(HeadSyncEntry {
                                        op: HeadSyncOp::Add,
                                        head_vid: new_heads_id[k],
                                        head_vector: cv.clone(),
                                        layer: self.layer as i32,
                                        shard: -1,
                                        event_id: String::new(),
                                    });
                                }
                            }
                        }
                        if !the_same_head {
                            hs_entries.push(HeadSyncEntry {
                                op: HeadSyncOp::Delete,
                                head_vid: head_id,
                                head_vector: Vec::new(),
                                layer: self.layer as i32,
                                shard: -1,
                                event_id: String::new(),
                            });
                        }
                        let _ = self.publish_head_sync(&mut hs_entries);
                    }
                }

                drop(_head_guard);
                drop(_caller_guard);
                active_guard.release_early();

                for k in 0..2 {
                    if counts[k] > posting_limit
                        && new_heads_id[k] >= 0
                        && new_heads_id[k] != head_id
                        && self.is_remote_owned_head(new_heads_id[k]).is_none()
                    {
                        self.split_async(new_heads_id[k], counts[k] as i32);
                    }
                }
            } else {
                // Phase-2 Single-Node Lock-Free Pre-Publish Fast Path:
                // 1. Release Layer-L `head_id` lock BEFORE calling upper-layer `parent.add_head_index`
                //    so Layer-L posting locks NEVER nest inside Layer-(L+1) locks (`m_data_add_lock` / upper postings).
                // 2. Pre-write any brand-new child posting under its single stripe lock, then publish the new head
                //    into `layer + 1` with ZERO Layer-L locks held (preserving zero visibility gap!).
                // 3. Acquire `{head_id, candidate_head_vids}` in canonical ascending stripe order (`write_many_ordered`
                //    — 0 `try_write` sleep-retry loops, 100% deadlock-free), forward any delta entries appended to
                //    `head_id` during the unlocked window, and atomically commit/retire `head_id`.
                drop(_head_guard);
                drop(_caller_guard);

                let mut pre_created: [bool; 2] = [false, false];
                let dim = self.parent.feature_dim();
                for &k in &ks {
                    if counts[k] == 0 || same_head_cluster == Some(k) {
                        continue;
                    }
                    let new_head_vid = candidate_head_vids[k];
                    let new_head_ver = candidate_head_vers[k];
                    if new_head_vid < 0 || new_head_vid == head_id {
                        continue;
                    }

                    let should_publish = {
                        let _new_g = self.rw_locks.write(new_head_vid);
                        if !self
                            .parent
                            .contain_sample_in_layer(new_head_vid, self.layer + 1)
                        {
                            if !posting_contains_head(&built_plists[k], new_head_vid, vec_info_size)
                            {
                                let mut medoid_copy = live_entries[medoids[k]].clone();
                                if !self.is_distributed_vm {
                                    medoid_copy[VID_BYTES] = self.version_map.get_version(new_head_vid);
                                }
                                let mut prefixed =
                                    Vec::with_capacity(vec_info_size + built_plists[k].len());
                                prefixed.extend_from_slice(&medoid_copy);
                                prefixed.extend_from_slice(&built_plists[k]);
                                built_plists[k] = prefixed;
                            }
                            let max_allowed = posting_limit + buffer_limit;
                            if built_plists[k].len() / vec_info_size > max_allowed
                                && storage == Storage::FILEIO
                            {
                                built_plists[k].truncate(max_allowed * vec_info_size);
                            }
                            self.db()
                                .put(self.db_key(new_head_vid), &built_plists[k], timeout)?;
                            self.head_vectors
                                .insert(new_head_vid, centers[k].clone());
                            true
                        } else {
                            false
                        }
                    };

                    if should_publish {
                        if let Err(err) = self.parent.add_head_index(
                            &centers[k],
                            new_head_vid,
                            new_head_ver,
                            dim,
                            self.layer + 1,
                            ws,
                        ) {
                            {
                                let _cleanup_g = self.rw_locks.write(new_head_vid);
                                self.head_vectors.remove(&new_head_vid);
                                let _ = self.delete_posting_ignore_missing(new_head_vid);
                            }
                            for prev_k in 0..2 {
                                if pre_created[prev_k] {
                                    let prev_vid = candidate_head_vids[prev_k];
                                    let _ = self.parent.delete_in_layer(prev_vid, self.layer + 1);
                                    let _cleanup_prev = self.rw_locks.write(prev_vid);
                                    self.head_vectors.remove(&prev_vid);
                                    let _ = self.delete_posting_ignore_missing(prev_vid);
                                }
                            }
                            return Err(err);
                        }
                        pre_created[k] = true;
                    }
                }

                let mut commit_vids: Vec<SizeType> = Vec::with_capacity(3);
                commit_vids.push(head_id);
                for &v in &candidate_head_vids {
                    if v >= 0 && v != head_id {
                        commit_vids.push(v);
                    }
                }
                let _commit_guards = self.rw_locks.write_many_ordered(&commit_vids);

                if !self.parent.contain_sample_in_layer(head_id, self.layer + 1) {
                    return Ok(());
                }

                // Capture any live entries appended to `head_id` while `head_id` was unlocked during `add_head_index`.
                let mut delta_entries: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
                if let Some(latest_bytes) = self.db().get(self.db_key(head_id), timeout)? {
                    self.validate_maintenance_posting(head_id, &latest_bytes)?;
                    for chunk in latest_bytes.chunks_exact(vec_info_size) {
                        let (vid, ver, vec_slice) = parse_entry(chunk, vec_data_size);
                        if vid < 0
                            || snapshot_vids.contains(&vid)
                            || !self.is_live_entry(vid, ver)?
                        {
                            continue;
                        }
                        snapshot_vids.insert(vid);
                        let best_k = match (counts[0] > 0, counts[1] > 0) {
                            (true, true) => {
                                let d0 =
                                    self.parent.compute_stored_distance(vec_slice, &centers[0]);
                                let d1 =
                                    self.parent.compute_stored_distance(vec_slice, &centers[1]);
                                if d0 <= d1 { 0 } else { 1 }
                            }
                            (true, false) => 0,
                            _ => 1,
                        };
                        delta_entries[best_k].extend_from_slice(chunk);
                        counts[best_k] += 1;
                    }
                }

                let mut the_same_head = false;
                for &k in &ks {
                    if counts[k] == 0 {
                        continue;
                    }
                    if !delta_entries[k].is_empty() {
                        built_plists[k].extend_from_slice(&delta_entries[k]);
                    }

                    if same_head_cluster == Some(k) {
                        the_same_head = true;
                        new_heads_id[k] = head_id;
                        new_heads_vec[k] = Some(head_vec_slice.to_vec());
                        if !cluster_has_orig_head[k]
                            && !posting_contains_head(&built_plists[k], head_id, vec_info_size)
                        {
                            let mut h_copy = head_entry.clone();
                            if !self.is_distributed_vm {
                                h_copy[VID_BYTES] = self.version_map.get_version(head_id);
                            }
                            let mut prefixed =
                                Vec::with_capacity(vec_info_size + built_plists[k].len());
                            prefixed.extend_from_slice(&h_copy);
                            prefixed.extend_from_slice(&built_plists[k]);
                            built_plists[k] = prefixed;
                        }
                        let max_allowed = posting_limit + buffer_limit;
                        if built_plists[k].len() / vec_info_size > max_allowed
                            && storage == Storage::FILEIO
                        {
                            if !posting_contains_head(
                                &built_plists[k][..max_allowed * vec_info_size],
                                head_id,
                                vec_info_size,
                            ) {
                                let mut h_copy = head_entry.clone();
                                h_copy[VID_BYTES] = self.version_map.get_version(head_id);
                                built_plists[k][..vec_info_size].copy_from_slice(&h_copy);
                            }
                            built_plists[k].truncate(max_allowed * vec_info_size);
                        }
                        counts[k] = built_plists[k].len() / vec_info_size;
                        self.db()
                            .put(self.db_key(head_id), &built_plists[k], timeout)?;
                        self.head_vectors.insert(head_id, head_vec_slice.to_vec());
                        self.stats.the_same_head_num.fetch_add(1, Ordering::Relaxed);
                        new_posting_lists[k] = std::mem::take(&mut built_plists[k]);
                    } else if pre_created[k] {
                        let new_head_vid = candidate_head_vids[k];
                        new_heads_id[k] = new_head_vid;
                        new_heads_vec[k] = Some(centers[k].clone());

                        if !self
                            .parent
                            .contain_sample_in_layer(new_head_vid, self.layer + 1)
                        {
                            for entry in delta_entries[k].chunks_exact(vec_info_size) {
                                self.reassign_async(entry.to_vec(), head_id, true);
                            }
                            counts[k] = 0;
                            new_posting_lists[k] = std::mem::take(&mut built_plists[k]);
                            continue;
                        }

                        let cur_new = self
                            .db()
                            .get(self.db_key(new_head_vid), timeout)?
                            .unwrap_or_default();
                        self.validate_maintenance_posting(new_head_vid, &cur_new)?;
                        if !delta_entries[k].is_empty() || cur_new.len() != built_plists[k].len() {
                            let mut vid_set: HashSet<SizeType> = HashSet::new();
                            let mut merged = Vec::with_capacity(
                                vec_info_size + cur_new.len() + delta_entries[k].len(),
                            );
                            let mut has_new_head = false;

                            for entry in cur_new.chunks_exact(vec_info_size) {
                                let (vid, ver, _) = parse_entry(entry, vec_data_size);
                                if vid >= 0
                                    && self.is_live_entry(vid, ver)?
                                    && vid_set.insert(vid)
                                {
                                    if vid == new_head_vid {
                                        has_new_head = true;
                                    }
                                    merged.extend_from_slice(entry);
                                }
                            }
                            for entry in delta_entries[k].chunks_exact(vec_info_size) {
                                let (vid, _, _) = parse_entry(entry, vec_data_size);
                                if vid_set.insert(vid) {
                                    if vid == new_head_vid {
                                        has_new_head = true;
                                    }
                                    merged.extend_from_slice(entry);
                                }
                            }
                            if !has_new_head {
                                let mut medoid_copy = live_entries[medoids[k]].clone();
                                if !self.is_distributed_vm {
                                    medoid_copy[VID_BYTES] = self.version_map.get_version(new_head_vid);
                                }
                                let mut prefixed = Vec::with_capacity(vec_info_size + merged.len());
                                prefixed.extend_from_slice(&medoid_copy);
                                prefixed.extend_from_slice(&merged);
                                merged = prefixed;
                            }
                            let max_allowed = posting_limit + buffer_limit;
                            let mut cur_len = merged.len() / vec_info_size;
                            if cur_len > max_allowed && storage == Storage::FILEIO {
                                if !posting_contains_head(
                                    &merged[..max_allowed * vec_info_size],
                                    new_head_vid,
                                    vec_info_size,
                                ) {
                                    let mut medoid_copy = live_entries[medoids[k]].clone();
                                    medoid_copy[VID_BYTES] =
                                        self.version_map.get_version(new_head_vid);
                                    merged[..vec_info_size].copy_from_slice(&medoid_copy);
                                }
                                merged.truncate(max_allowed * vec_info_size);
                                cur_len = max_allowed;
                            }
                            self.db().put(self.db_key(new_head_vid), &merged, timeout)?;
                            counts[k] = cur_len;
                        }
                        new_posting_lists[k] = std::mem::take(&mut built_plists[k]);
                    } else {
                        // Existing head merge path
                        let new_head_vid = candidate_head_vids[k];
                        new_heads_id[k] = new_head_vid;
                        new_heads_vec[k] = Some(centers[k].clone());

                        let current_posting = self
                            .db()
                            .get(self.db_key(new_head_vid), timeout)?
                            .unwrap_or_default();
                        self.validate_maintenance_posting(new_head_vid, &current_posting)?;
                        let mut vid_set: HashSet<SizeType> = HashSet::new();
                        let mut merged = Vec::new();
                        let mut current_len = 0usize;
                        let mut has_new_head = false;

                        for entry in built_plists[k].chunks_exact(vec_info_size) {
                            let (vid, _, _) = parse_entry(entry, vec_data_size);
                            if vid_set.insert(vid) {
                                merged.extend_from_slice(entry);
                                current_len += 1;
                                if vid == new_head_vid {
                                    has_new_head = true;
                                }
                            }
                        }

                        if !has_new_head {
                            let medoid_entry = &live_entries[medoids[k]];
                            let mut prefixed = Vec::with_capacity(vec_info_size + merged.len());
                            prefixed.extend_from_slice(medoid_entry);
                            prefixed.extend_from_slice(&merged);
                            merged = prefixed;
                            vid_set.insert(new_head_vid);
                            current_len += 1;
                        }

                        for entry in current_posting.chunks_exact(vec_info_size) {
                            let (vid, ver, _) = parse_entry(entry, vec_data_size);
                            if !self.is_live_entry(vid, ver)? {
                                continue;
                            }
                            if vid_set.insert(vid) {
                                merged.extend_from_slice(entry);
                                current_len += 1;
                            }
                        }

                        let max_allowed = posting_limit + buffer_limit;
                        if current_len > max_allowed && storage == Storage::FILEIO {
                            merged.truncate(max_allowed * vec_info_size);
                            current_len = max_allowed;
                        }

                        self.db().put(self.db_key(new_head_vid), &merged, timeout)?;
                        self.head_vectors
                            .insert(new_head_vid, centers[k].clone());
                        if current_len > posting_limit {
                            self.split_async(new_head_vid, current_len as i32);
                        }
                        new_posting_lists[k] = std::mem::take(&mut built_plists[k]);
                    }
                }

                if !the_same_head {
                    let _ = self.parent.delete_in_layer(head_id, self.layer + 1);
                    self.head_vectors.remove(&head_id);
                    self.delete_posting_ignore_missing(head_id)?;
                }

                drop(_commit_guards);
                active_guard.release_early();

                for k in 0..2 {
                    if counts[k] > posting_limit
                        && new_heads_id[k] >= 0
                        && new_heads_id[k] != head_id
                    {
                        self.split_async(new_heads_id[k], counts[k] as i32);
                    }
                }
            }
        }

        self.stats.split_num.fetch_add(1, Ordering::Relaxed);

        let mixed_multi_replica = opts.replica_count >= 4
            && self.parent.quantizer_ref().is_some()
            && self.layer + 1 >= self.parent.extra_layer_count()
            && self
                .parent
                .top_index()
                .is_some_and(|top| top.get_quantizer().is_none());

        if !disable_reassign && !mixed_multi_replica {
            self.collect_reassign(
                ws,
                &head_entry,
                &new_posting_lists,
                &new_heads_id,
                &new_heads_vec,
            )?;
        }

        Ok(())
    }

    /// Exact port of `ExtraDynamicSearcher::MergePostings` (`ExtraDynamicSearcher.h`).
    fn merge_postings(
        self: &Arc<Self>,
        ws: &mut ExtraWorkSpace,
        head_id: SizeType,
    ) -> SptagResult<()> {
        let _binding = self.binding.read_recursive();
        let vec_data_size = self.vec_data_size();
        let vec_info_size = self.vec_info_size();
        let posting_limit = self.posting_limit();
        let merge_thresh = self.merge_threshold.load(Ordering::Acquire).max(0) as usize;
        let timeout = self.io_timeout();
        let opts = self.parent.options_ref();
        let cand_num = opts.internal_result_num.max(2) as usize;
        let disable_reassign = opts.disable_reassign;

        if self.is_remote_owned_head(head_id).is_some() {
            self.merge_list.remove(&head_id);
            return Ok(());
        }
        let slot_h = FineGrainedRWLock::slot_of(head_id);
        while self.remote_lease_table.is_locked(slot_h) {
            thread::sleep(Duration::from_millis(2));
        }
        let mut head_guard = self.rw_locks.write_slot(slot_h);
        if self.remote_lease_table.is_locked(slot_h) {
            drop(head_guard);
            self.enqueue_merge_job(head_id);
            return Ok(());
        }

        if !self.parent.contain_sample_in_layer(head_id, self.layer + 1) {
            self.merge_list.remove(&head_id);
            return Ok(());
        }
        if !self.merge_list.contains_key(&head_id) {
            return Ok(());
        }

        let load_head_live = |me: &Self| -> SptagResult<Option<(Vec<u8>, HashSet<SizeType>, Vec<u8>, usize, Vec<u8>)>> {
            let Some(current_posting) = me.db().get(me.db_key(head_id), timeout)? else {
                return Ok(None);
            };
            me.validate_maintenance_posting(head_id, &current_posting)?;
            let mut vset: HashSet<SizeType> = HashSet::new();
            let mut mposting = Vec::with_capacity(current_posting.len());
            let mut clen = 0usize;
            let mut hentry_opt: Option<Vec<u8>> = None;

            for entry in current_posting.chunks_exact(vec_info_size) {
                let (vid, ver, _) = parse_entry(entry, vec_data_size);
                if vid == head_id && !vset.contains(&vid) {
                    hentry_opt = Some(entry.to_vec());
                }
                if !me.is_live_entry(vid, ver)? {
                    continue;
                }
                if vset.insert(vid) {
                    mposting.extend_from_slice(entry);
                    clen += 1;
                }
            }

            if hentry_opt.is_none() {
                if let Some(hvec) = me.get_head_stored_vector(head_id) {
                    let mut buf = vec![0u8; vec_info_size];
                    serialize_entry(&mut buf, head_id, me.checked_version(head_id)?, &hvec);
                    hentry_opt = Some(buf);
                }
            }
            let Some(mut hentry) = hentry_opt else {
                return Err(ErrorCode::Fail);
            };
            if !me.is_distributed_vm {
                hentry[VID_BYTES] = me.version_map.get_version(head_id);
            }
            Ok(Some((current_posting, vset, mposting, clen, hentry)))
        };

        let (mut current_posting, mut vid_set, mut merged_posting, mut current_len, mut head_entry) =
            match load_head_live(self) {
                Ok(Some(state)) => state,
                Ok(None) => {
                    self.merge_list.remove(&head_id);
                    return Ok(());
                }
                Err(err) => {
                    self.merge_list.remove(&head_id);
                    return Err(err);
                }
            };

        if current_len > merge_thresh {
            if !vid_set.contains(&head_id) {
                merged_posting.extend_from_slice(&head_entry);
            }
            self.put_expected_posting(head_id, Some(&current_posting), &merged_posting, timeout)?;
            self.merge_list.remove(&head_id);
            return Ok(());
        }

        // Release `head_guard` while searching upper-layer head index so Layer-L lock never nests in Layer-(L+1)!
        drop(head_guard);

        let head_vec_slice = &head_entry[META_BYTES..META_BYTES + vec_data_size];
        let mut qr = self.make_upper_layer_query(head_vec_slice, cand_num);
        self.parent
            .search_head_index(&mut qr, self.layer + 1, Some(ws))?;

        while self.remote_lease_table.is_locked(slot_h) {
            thread::sleep(Duration::from_millis(2));
        }
        head_guard = self.rw_locks.write_slot(slot_h);
        if self.remote_lease_table.is_locked(slot_h) {
            drop(head_guard);
            self.enqueue_merge_job(head_id);
            return Ok(());
        }
        if !self.parent.contain_sample_in_layer(head_id, self.layer + 1)
            || !self.merge_list.contains_key(&head_id)
        {
            self.merge_list.remove(&head_id);
            return Ok(());
        }
        match load_head_live(self) {
            Ok(Some((cpost, vset, mposting, clen, hentry))) => {
                current_posting = cpost;
                vid_set = vset;
                merged_posting = mposting;
                current_len = clen;
                head_entry = hentry;
            }
            Ok(None) => {
                self.merge_list.remove(&head_id);
                return Ok(());
            }
            Err(err) => {
                self.merge_list.remove(&head_id);
                return Err(err);
            }
        }
        if current_len > merge_thresh {
            if !vid_set.contains(&head_id) {
                merged_posting.extend_from_slice(&head_entry);
            }
            self.put_expected_posting(head_id, Some(&current_posting), &merged_posting, timeout)?;
            self.merge_list.remove(&head_id);
            return Ok(());
        }

        let worker_opt = self.worker.read().clone().filter(|w| w.is_enabled());
        let struct_journal_opt = self.structural_journal.read().clone();
        let mut base_merged_bytes = merged_posting.len();

        for cand in qr.results.iter().take(cand_num) {
            let cand_vid = cand.vid;
            if cand_vid < 0 || cand_vid == head_id {
                continue;
            }
            let slot_c = FineGrainedRWLock::slot_of(cand_vid);
            if worker_opt.is_some() && slot_c == slot_h {
                continue;
            }

            let remote_cand_owner = self.is_remote_owned_head(cand_vid);
            let mut remote_lease = RemoteLeaseGuard::new();
            let another_guard = if let Some(ro) = remote_cand_owner {
                let Some(ref w_ref) = worker_opt else {
                    continue;
                };
                if !remote_lease.acquire(w_ref.as_ref(), ro, self.layer as i32, cand_vid) {
                    drop(head_guard);
                    std::thread::sleep(Duration::from_millis(2));
                    self.enqueue_merge_job(head_id);
                    return Ok(());
                }
                None
            } else if worker_opt.is_some() || struct_journal_opt.is_some() {
                let Some(g_c) = self.rw_locks.try_write_slot(slot_c) else {
                    drop(head_guard);
                    std::thread::sleep(Duration::from_millis(2));
                    self.enqueue_merge_job(head_id);
                    return Ok(());
                };
                if self.remote_lease_table.is_locked(slot_c) {
                    continue;
                }
                Some(g_c)
            } else if slot_c == slot_h {
                None
            } else if slot_c > slot_h {
                Some(self.rw_locks.write_slot(slot_c))
            } else if let Some(g_c) = self.rw_locks.try_write_slot(slot_c) {
                Some(g_c)
            } else {
                drop(head_guard);
                let g_c = self.rw_locks.write_slot(slot_c);
                head_guard = self.rw_locks.write_slot(slot_h);
                if !self.parent.contain_sample_in_layer(head_id, self.layer + 1)
                    || !self.merge_list.contains_key(&head_id)
                {
                    drop(g_c);
                    self.merge_list.remove(&head_id);
                    return Ok(());
                }
                match load_head_live(self) {
                    Ok(Some((cpost, vset, mposting, clen, hentry))) => {
                        current_posting = cpost;
                        vid_set = vset;
                        merged_posting = mposting;
                        current_len = clen;
                        head_entry = hentry;
                        base_merged_bytes = merged_posting.len();
                    }
                    Ok(None) => {
                        drop(g_c);
                        self.merge_list.remove(&head_id);
                        return Ok(());
                    }
                    Err(err) => {
                        drop(g_c);
                        self.merge_list.remove(&head_id);
                        return Err(err);
                    }
                }
                if current_len > merge_thresh {
                    drop(g_c);
                    if !vid_set.contains(&head_id) {
                        merged_posting.extend_from_slice(&head_entry);
                    }
                    self.put_expected_posting(
                        head_id,
                        Some(&current_posting),
                        &merged_posting,
                        timeout,
                    )?;
                    self.merge_list.remove(&head_id);
                    return Ok(());
                }
                Some(g_c)
            };

            if !self.parent.contain_sample_in_layer(cand_vid, self.layer + 1) {
                continue;
            }
            let Some(next_posting) = self.db().get(self.db_key(cand_vid), timeout)? else {
                continue;
            };
            self.validate_maintenance_posting(cand_vid, &next_posting)?;

            merged_posting.truncate(base_merged_bytes);
            let mut next_vid_set: HashSet<SizeType> = HashSet::new();
            let mut dedup_len = 0usize;
            let mut next_len = 0usize;
            let mut cand_head_entry_opt: Option<Vec<u8>> = None;
            let mut next_live_entries: Vec<Vec<u8>> = Vec::new();

            for entry in next_posting.chunks_exact(vec_info_size) {
                let (vid, ver, _) = parse_entry(entry, vec_data_size);
                if vid == cand_vid && !next_vid_set.contains(&vid) {
                    cand_head_entry_opt = Some(entry.to_vec());
                }
                if !self.is_live_entry(vid, ver)? {
                    continue;
                }
                next_live_entries.push(entry.to_vec());
                if !vid_set.contains(&vid) && next_vid_set.insert(vid) {
                    merged_posting.extend_from_slice(entry);
                    dedup_len += 1;
                }
                next_len += 1;
            }

            if cand_head_entry_opt.is_none() {
                if let Some(cvec) = self.get_head_stored_vector(cand_vid) {
                    let mut buf = vec![0u8; vec_info_size];
                    serialize_entry(
                        &mut buf,
                        cand_vid,
                        self.checked_version(cand_vid)?,
                        &cvec,
                    );
                    cand_head_entry_opt = Some(buf);
                }
            }
            let Some(mut cand_head_entry) = cand_head_entry_opt else {
                continue;
            };
            if !self.is_distributed_vm {
                cand_head_entry[VID_BYTES] = self.version_map.get_version(cand_vid);
            }

            if current_len + dedup_len >= posting_limit {
                merged_posting.truncate(base_merged_bytes);
                continue;
            }

            let mut journal = StructuralRecord::default();
            let (surviving_head_id, surviving_head_entry, deleted_head_entry, deleted_live_entries) =
                if current_len >= next_len {
                    if !vid_set.contains(&head_id) && !next_vid_set.contains(&head_id) {
                        merged_posting.extend_from_slice(&head_entry);
                    }
                    if let Some(ref sj) = struct_journal_opt {
                        journal.merge = true;
                        journal.header = SplitWalHeader {
                            job_id: self.remote_lease_table.next_operation_id(),
                            src_head_id: head_id,
                            ..SplitWalHeader::default()
                        };
                        journal.retired = cand_vid;
                        journal.retired_bytes = next_posting.clone();
                        journal.children.push(StructuralChild {
                            id: head_id,
                            fresh: false,
                            center: Vec::new(),
                            bytes: merged_posting.clone(),
                            before: Vec::new(),
                        });
                        if journal.header.job_id == 0 || !sj.create_next(&mut journal) {
                            self.structural_scan.store(true, Ordering::Release);
                            return Err(ErrorCode::DiskIOFail);
                        }
                        self.structural_scan.store(true, Ordering::Release);
                    }

                    self.put_expected_posting(
                        head_id,
                        Some(&current_posting),
                        &merged_posting,
                        timeout,
                    )?;

                    if hit_fault("worker.merge.before_loser_delete", head_id as i64).is_some() {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }

                    if let Some(ref sj) = struct_journal_opt {
                        if !sj.decide(&mut journal) {
                            self.structural_scan.store(true, Ordering::Release);
                            return Err(ErrorCode::DiskIOFail);
                        }
                        let rem_tok = remote_lease.token;
                        if !self.finish_structural(&journal, |id| {
                            if id == cand_vid { rem_tok } else { 0 }
                        }) {
                            self.structural_scan.store(true, Ordering::Release);
                            return Err(ErrorCode::DiskIOFail);
                        }
                        self.head_vectors.remove(&cand_vid);
                    } else {
                        let _ = self.parent.delete_in_layer(cand_vid, self.layer + 1);
                        self.head_vectors.remove(&cand_vid);
                        if remote_cand_owner.is_some() {
                            self.remote_structural_mutation(
                                cand_vid,
                                &next_posting,
                                &[],
                                remote_lease.token,
                            )?;
                        } else {
                            self.delete_posting_ignore_missing(cand_vid)?;
                        }
                        if worker_opt.is_some() && !self.parent.has_disk_layer(self.layer + 1) {
                            let mut hs = [HeadSyncEntry {
                                op: HeadSyncOp::Delete,
                                head_vid: cand_vid,
                                head_vector: Vec::new(),
                                layer: self.layer as i32,
                                shard: -1,
                                event_id: String::new(),
                            }];
                            let _ = self.publish_head_sync(&mut hs);
                        }
                    }
                    (head_id, head_entry, cand_head_entry, next_live_entries)
                } else {
                    if !vid_set.contains(&cand_vid) && !next_vid_set.contains(&cand_vid) {
                        merged_posting.extend_from_slice(&cand_head_entry);
                    }
                    if let Some(ref sj) = struct_journal_opt {
                        journal.merge = true;
                        journal.header = SplitWalHeader {
                            job_id: self.remote_lease_table.next_operation_id(),
                            src_head_id: head_id,
                            ..SplitWalHeader::default()
                        };
                        journal.retired = head_id;
                        journal.retired_bytes = current_posting.clone();
                        journal.children.push(StructuralChild {
                            id: cand_vid,
                            fresh: false,
                            center: Vec::new(),
                            bytes: merged_posting.clone(),
                            before: Vec::new(),
                        });
                        if journal.header.job_id == 0 || !sj.create_next(&mut journal) {
                            self.structural_scan.store(true, Ordering::Release);
                            return Err(ErrorCode::DiskIOFail);
                        }
                        self.structural_scan.store(true, Ordering::Release);
                    }

                    if remote_cand_owner.is_some() {
                        self.remote_structural_mutation(
                            cand_vid,
                            &next_posting,
                            &merged_posting,
                            remote_lease.token,
                        )?;
                    } else {
                        self.put_expected_posting(
                            cand_vid,
                            Some(&next_posting),
                            &merged_posting,
                            timeout,
                        )?;
                    }

                    if hit_fault("worker.merge.before_loser_delete", head_id as i64).is_some() {
                        self.structural_scan.store(true, Ordering::Release);
                        return Err(ErrorCode::DiskIOFail);
                    }

                    if let Some(ref sj) = struct_journal_opt {
                        if !sj.decide(&mut journal) {
                            self.structural_scan.store(true, Ordering::Release);
                            return Err(ErrorCode::DiskIOFail);
                        }
                        let rem_tok = remote_lease.token;
                        if !self.finish_structural(&journal, |id| {
                            if id == cand_vid { rem_tok } else { 0 }
                        }) {
                            self.structural_scan.store(true, Ordering::Release);
                            return Err(ErrorCode::DiskIOFail);
                        }
                        self.head_vectors.remove(&head_id);
                    } else {
                        let _ = self.parent.delete_in_layer(head_id, self.layer + 1);
                        self.head_vectors.remove(&head_id);
                        self.delete_posting_ignore_missing(head_id)?;
                        if worker_opt.is_some() && !self.parent.has_disk_layer(self.layer + 1) {
                            let mut hs = [HeadSyncEntry {
                                op: HeadSyncOp::Delete,
                                head_vid: head_id,
                                head_vector: Vec::new(),
                                layer: self.layer as i32,
                                shard: -1,
                                event_id: String::new(),
                            }];
                            let _ = self.publish_head_sync(&mut hs);
                        }
                    }
                    let cur_live: Vec<Vec<u8>> = merged_posting[..base_merged_bytes]
                        .chunks_exact(vec_info_size)
                        .map(|c| c.to_vec())
                        .collect();
                    (cand_vid, cand_head_entry, head_entry, cur_live)
                };

            drop(another_guard);
            drop(remote_lease);
            drop(head_guard);

            if !disable_reassign {
                let deleted_head_vec = &deleted_head_entry[META_BYTES..META_BYTES + vec_data_size];
                let surviving_head_vec =
                    &surviving_head_entry[META_BYTES..META_BYTES + vec_data_size];
                for entry in deleted_live_entries {
                    let (vid, ver, vec_slice) = parse_entry(&entry, vec_data_size);
                    if !self.is_live_entry(vid, ver)? {
                        continue;
                    }
                    let origin_dist = self
                        .parent
                        .compute_stored_distance(deleted_head_vec, vec_slice);
                    let current_dist = self
                        .parent
                        .compute_stored_distance(surviving_head_vec, vec_slice);
                    if current_dist > origin_dist {
                        self.stats
                            .reassign_submitted_from_merge
                            .fetch_add(1, Ordering::Relaxed);
                        self.reassign_async(entry, surviving_head_id, false);
                    }
                }
            }

            self.merge_list.remove(&head_id);
            self.merge_list.remove(&cand_vid);
            if current_len + dedup_len <= merge_thresh {
                self.merge_async(surviving_head_id);
            }
            self.stats.merge_num.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        // No merge partner fit under `posting_limit`: write back GC'd posting and finish.
        merged_posting.truncate(base_merged_bytes);
        if !vid_set.contains(&head_id) {
            merged_posting.extend_from_slice(&head_entry);
        }
        self.put_expected_posting(head_id, Some(&current_posting), &merged_posting, timeout)?;
        self.merge_list.remove(&head_id);
        Ok(())
    }

    fn init_wal_if_enabled(&self, opts: &Options) -> SptagResult<()> {
        if !opts.enable_wal || opts.persistent_buffer_path.is_empty() {
            return Ok(());
        }
        if self.wal.read().is_some() {
            return Ok(());
        }
        if opts.persistent_buffer_path == ":memory:" {
            let wal_db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
            *self.wal.write() = Some(Arc::new(PersistentBuffer::new(wal_db)));
            return Ok(());
        }

        let wal_dir = Path::new(&opts.persistent_buffer_path).join(format!("WAL_{}", self.layer));
        fs::create_dir_all(&wal_dir).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut fio_opts = FileIOOptions::new(&wal_dir)
            .with_mapping_file("wal")
            .with_layer(self.layer)
            .with_page_limits(4, 2)
            .with_block_pool(64, 256, 1 << 20)
            .with_disable_checkpoint(true);
        fio_opts.recovery = false;
        let wal_db: Arc<dyn KeyValueIO> = Arc::new(FileIO::open(fio_opts)?);
        *self.wal.write() = Some(Arc::new(PersistentBuffer::new(wal_db)));
        Ok(())
    }
}

impl<T: VectorElement> IExtraSearcher for ExtraDynamicSearcher<T> {
    fn available(&self) -> bool {
        self.inner.db().available()
    }

    fn load_index(&self, opts: &mut Options) -> bool {
        self.inner.refresh_limits_from_options(opts);
        let base_dir = if opts.recovery && !opts.persistent_buffer_path.is_empty() {
            Path::new(&opts.persistent_buffer_path)
        } else {
            Path::new(&opts.index_directory)
        };
        let vm_path = base_dir.join(format!("{}_{}", opts.delete_id_file, self.inner.layer));

        if opts.storage == Storage::ROCKSDBIO || opts.storage == Storage::TIKVIO || opts.recovery {
            if self
                .inner
                .version_map
                .load_from_file(&vm_path, opts.dataset_rows_in_block, opts.dataset_capacity)
                .is_err()
                && (self.inner.is_distributed_vm || vm_path.exists())
            {
                return false;
            }
        } else if opts.storage == Storage::FILEIO || opts.storage == Storage::SPDKIO {
            let static_file =
                Path::new(&opts.index_directory).join(format!("{}_{}", opts.ssd_index, self.inner.layer));
            if static_file.exists() {
                // Static-to-dynamic posting migration path
                self.inner.version_map.delete_all();
                let static_searcher =
                    ExtraStaticSearcher::<T>::new(self.inner.layer, Arc::clone(&self.inner.parent));
                if !static_searcher.load_index(opts) {
                    return false;
                }
                let Ok(all_posting_ids) =
                    self.inner.parent.get_head_index_mapping(self.inner.layer + 1)
                else {
                    return false;
                };
                let vec_info_size = self.inner.vec_info_size();
                let static_entry_size = vec_info_size - 1;
                let posting_limit = self.inner.posting_limit();
                let def_ver = self.inner.version_map.default_version();
                let mut ws = ExtraWorkSpace::default();
                self.inner.parent.init_workspace(&mut ws, false);

                for &pid in &all_posting_ids {
                    let mut temp_posting = Vec::new();
                    if static_searcher
                        .get_write_posting(Some(&mut ws), pid, &mut temp_posting, false)
                        .is_err()
                    {
                        return false;
                    }
                    let vec_num = (temp_posting.len() / static_entry_size).min(posting_limit);
                    let mut new_posting = vec![0u8; vec_num * vec_info_size];
                    for j in 0..vec_num {
                        let src = &temp_posting[j * static_entry_size..(j + 1) * static_entry_size];
                        let mut id_buf = [0u8; VID_BYTES];
                        id_buf.copy_from_slice(&src[..VID_BYTES]);
                        let vid = SizeType::from_le_bytes(id_buf);
                        self.inner.version_map.set_version(vid, def_ver);
                        serialize_entry(
                            &mut new_posting[j * vec_info_size..(j + 1) * vec_info_size],
                            vid,
                            def_ver,
                            &src[VID_BYTES..],
                        );
                    }
                    if self
                        .get_write_posting(Some(&mut ws), pid, &mut new_posting, true)
                        .is_err()
                    {
                        return false;
                    }
                }
            } else if vm_path.exists()
                && self
                    .inner
                    .version_map
                    .load_from_file(&vm_path, opts.dataset_rows_in_block, opts.dataset_capacity)
                    .is_err()
            {
                return false;
            }
        }

        if opts.update {
            self.inner
                .ensure_workers(opts.append_thread_num, opts.reassign_thread_num);
            if self.inner.init_wal_if_enabled(opts).is_err() {
                return false;
            }
        }

        if opts.recovery && opts.enable_wal {
            // Temporarily detach `self.inner.wal` during replay so replayed `add_index` / `delete`
            // mutations do NOT re-append to and overwrite unread WAL records!
            let wal_opt = self.inner.wal.write().take();
            if let Some(wal) = wal_opt {
                let Ok(mut cur_rec) = wal.start_to_scan() else {
                    *self.inner.wal.write() = Some(wal);
                    return false;
                };
                if cur_rec.is_some() {
                    let mut ws = ExtraWorkSpace::default();
                    self.inner.parent.init_workspace(&mut ws, false);
                    let vec_info_size = self.inner.vec_info_size();
                    let vec_data_size = self.inner.vec_data_size();
                    let (vt, vdim) = if let Some(q) = self.inner.parent.quantizer() {
                        (VectorValueType::UInt8, q.num_subvectors())
                    } else {
                        (T::VALUE_TYPE, opts.dim)
                    };

                    while let Some(assignment) = cur_rec {
                        if assignment.len() >= VID_BYTES {
                            let mut id_buf = [0u8; VID_BYTES];
                            id_buf.copy_from_slice(&assignment[..VID_BYTES]);
                            let vid = SizeType::from_le_bytes(id_buf);
                            if assignment.len() == vec_info_size {
                                let vec_bytes =
                                    assignment[META_BYTES..META_BYTES + vec_data_size].to_vec();
                                let replay = BasicVectorSet::from_bytes(vec_bytes, vt, vdim, 1)
                                    .and_then(|vs| self.add_index(&mut ws, &vs, vid, false));
                                if replay.is_err() {
                                    *self.inner.wal.write() = Some(wal);
                                    return false;
                                }
                                self.inner.max_replayed_vid.fetch_max(vid as i32, Ordering::AcqRel);
                            } else if let Some(vm) = &self.inner.tikv_vm {
                                if assignment.len() != VID_BYTES
                                    || !matches!(vm.try_delete_with(vid, || Ok(())), Ok(()) | Err(ErrorCode::VectorNotFound))
                                {
                                    *self.inner.wal.write() = Some(wal);
                                    return false;
                                }
                            } else {
                                self.inner.version_map.delete(vid);
                            }
                        }
                        match wal.next_to_scan() {
                            Ok(next) => cur_rec = next,
                            Err(_) => {
                                *self.inner.wal.write() = Some(wal);
                                return false;
                            }
                        }
                    }

                    while !self.all_finished() {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
                *self.inner.wal.write() = Some(wal);
            }
        }

        true
    }

    fn search_index(
        &self,
        ws: &mut ExtraWorkSpace,
        query_results: &mut QueryResult,
        mut stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        mut found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
        check_version_map: bool,
    ) -> SptagResult<()> {
        if let Some(st) = stats.as_deref_mut() {
            st.ex_set_up_latency = 0.0;
        }
        if ws.posting_ids.is_empty() {
            return Ok(());
        }

        let layer_start = Instant::now();
        let opts = self.inner.parent.options_ref();
        let is_tikv = opts.storage == Storage::TIKVIO;
        let check_vm = self.inner.should_check_version_map_in_search(check_version_map);
        let vec_info_size = self.inner.vec_info_size();
        let vec_data_size = self.inner.vec_data_size();
        let merge_thresh = self.inner.merge_threshold.load(Ordering::Acquire);

        let posting_list_count = ws.posting_ids.len();
        if ws.page_buffers.len() < posting_list_count {
            ws.page_buffers.resize_with(posting_list_count, Vec::new);
        }

        let db_ks = self.inner.db_keys(&ws.posting_ids);
        let io_timeout = self.inner.io_timeout();

        let QueryResult {
            ref target,
            ref quantized_target,
            ref mut results,
            result_num,
            ..
        } = *query_results;
        let eval_target: &[u8] = quantized_target.as_deref().unwrap_or(target);
        let q_opt = self.inner.parent.quantizer_ref();
        let dist_method = opts.dist_calc_method;
        let feat_dim = opts.dim.max(0) as usize;
        let raw_dist_fn = crate::Core::Common::select_distance_bytes_fn(T::VALUE_TYPE, dist_method);
        let eval_target_ptr = eval_target.as_ptr();
        let local_vm_opt = self.inner.local_version_map.as_deref();
        let need_stale_count = opts.async_merge_in_search && !opts.in_place;

        let fast_ip_opt: Option<crate::Core::Common::FastIpQuery256> =
            if dist_method != crate::Core::DistCalcMethod::L2 {
                q_opt
                    .and_then(|q| q.rabitq_global_ip_adc_params())
                    .and_then(|(pdim, bits)| {
                        crate::Core::Common::FastIpQuery256::from_adc_buffer(
                            eval_target,
                            pdim,
                            bits,
                        )
                    })
            } else {
                None
            };

        let lcb_scale: f32 = if opts.rabitq_lcb_weight != 0.0 {
            fast_ip_opt
                .as_ref()
                .map_or(0.0, |fq| 0.5_f32 * opts.rabitq_lcb_weight * fq.q_norm)
        } else {
            0.0
        };

        let mut disk_read: i32 = 0;
        let mut disk_io: i32 = 0;
        let mut list_elements: i32 = 0;
        let mut comp_us: f64 = 0.0;
        let mut vm_us: f64 = 0.0;
        let mut vm_check_count: i32 = 0;

        // The local VM has deletion-only search semantics. Only a distributed
        // VM requires keeping multiple payload versions until the batch read.
        let defer_dedup = is_tikv && check_vm && self.inner.tikv_vm.is_some();

        // Split borrow `ws` so `page_buffers`, `posting_lengths`, `posting_ids`, `deduper`,
        // `tikv_candidates`, and `iterator_layer_states` coexist with zero per-query heap allocations!
        let ExtraWorkSpace {
            ref posting_ids,
            ref mut page_buffers,
            ref mut posting_lengths,
            ref mut deduper,
            active_iterator_layer,
            ref mut iterator_layer_states,
            ref mut tikv_candidates,
            ref pending_head_candidates,
            ref mut prefetched_head_versions,
            version_read_policy,
            ..
        } = *ws;
        tikv_candidates.clear();
        prefetched_head_versions.clear();

        let mut active_deduper_opt = active_iterator_layer
            .and_then(|idx| iterator_layer_states.get_mut(idx))
            .map(|st| &mut st.deduper);

        let read_us = self
            .inner
            .db()
            .multi_get_streaming(
                &db_ks,
                page_buffers,
                posting_lengths,
                io_timeout,
                &mut |pi, posting_slice| {
                    let cur_posting_id = posting_ids[pi];
                    let vector_num = posting_slice.len() / vec_info_size;

                    disk_io += posting_slice.len().div_ceil(PAGE_SIZE) as i32;
                    disk_read += posting_slice.len() as i32;

                    let mut real_num = vector_num as i32;
                    list_elements += vector_num as i32;

                    let comp_start = Instant::now();
                    let dedup_ref: &mut crate::Core::OptHashPosVector =
                        match active_deduper_opt.as_deref_mut() {
                            Some(d) => d,
                            None => deduper,
                        };

                    #[cfg(target_arch = "x86_64")]
                    if let Some(ref fast_q) = fast_ip_opt {
                        if is_tikv {
                            unsafe {
                                scan_posting_fast_ip_tikv_avx512(
                                    posting_slice,
                                    vector_num,
                                    vec_info_size,
                                    vec_data_size,
                                    fast_q,
                                    lcb_scale,
                                    defer_dedup,
                                    check_vm,
                                    dedup_ref,
                                    tikv_candidates,
                                    results,
                                    result_num,
                                    &mut real_num,
                                    &mut list_elements,
                                );
                            }
                        } else {
                            unsafe {
                                scan_posting_fast_ip_avx512(
                                    posting_slice,
                                    vector_num,
                                    vec_info_size,
                                    vec_data_size,
                                    fast_q,
                                    lcb_scale,
                                    local_vm_opt,
                                    &*self.inner.version_map,
                                    version_read_policy,
                                    need_stale_count,
                                    dedup_ref,
                                    results,
                                    result_num,
                                    &mut real_num,
                                    &mut list_elements,
                                );
                            }
                        }
                    } else {
                        for ci in 0..vector_num {
                            #[cfg(target_arch = "x86_64")]
                            if ci + 2 < vector_num {
                                unsafe {
                                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                                    let pf = posting_slice.as_ptr().add((ci + 2) * vec_info_size)
                                        as *const i8;
                                    _mm_prefetch(pf, _MM_HINT_T0);
                                    if vec_info_size > 64 {
                                        _mm_prefetch(pf.add(64), _MM_HINT_T0);
                                    }
                                }
                            }

                            let chunk = &posting_slice[ci * vec_info_size..(ci + 1) * vec_info_size];
                            let (vid, entry_ver, vec_bytes) = parse_entry(chunk, vec_data_size);
                            if vid < 0 {
                                real_num -= 1;
                                list_elements -= 1;
                                continue;
                            }

                            if !is_tikv {
                                let cur_ver = match local_vm_opt {
                                    Some(lvm) => lvm.fast_get_version(vid),
                                    None => self
                                        .inner
                                        .version_map
                                        .get_version_with_policy(vid, version_read_policy),
                                };
                                if cur_ver == VERSION_DELETED {
                                    real_num -= 1;
                                    list_elements -= 1;
                                    continue;
                                }
                                if need_stale_count && cur_ver != entry_ver {
                                    real_num -= 1;
                                }
                            }

                            if !defer_dedup && dedup_ref.check_and_set(vid) {
                                list_elements -= 1;
                                continue;
                            }

                            let dist = if let Some(ref q) = q_opt {
                                match dist_method {
                                    crate::Core::DistCalcMethod::L2 => {
                                        q.l2_distance(eval_target, vec_bytes)
                                    }
                                    _ => q.cosine_distance(eval_target, vec_bytes),
                                }
                            } else {
                                unsafe { raw_dist_fn(eval_target_ptr, vec_bytes.as_ptr(), feat_dim) }
                            };
                            if is_tikv && check_vm {
                                tikv_candidates.push((vid, Some(entry_ver), dist));
                            } else {
                                results_add_point(results, result_num, vid, dist);
                            }
                        }
                    }

                    #[cfg(not(target_arch = "x86_64"))]
                    for ci in 0..vector_num {
                        let chunk = &posting_slice[ci * vec_info_size..(ci + 1) * vec_info_size];
                        let (vid, entry_ver, vec_bytes) = parse_entry(chunk, vec_data_size);
                        if vid < 0 {
                            real_num -= 1;
                            list_elements -= 1;
                            continue;
                        }
                        if !is_tikv {
                            let cur_ver = match local_vm_opt {
                                Some(lvm) => lvm.fast_get_version(vid),
                                None => self
                                    .inner
                                    .version_map
                                    .get_version_with_policy(vid, version_read_policy),
                            };
                            if cur_ver == VERSION_DELETED {
                                real_num -= 1;
                                list_elements -= 1;
                                continue;
                            }
                            if need_stale_count && cur_ver != entry_ver {
                                real_num -= 1;
                            }
                        }
                        if !defer_dedup && dedup_ref.check_and_set(vid) {
                            list_elements -= 1;
                            continue;
                        }
                        let dist = if let Some(ref q) = q_opt {
                            match dist_method {
                                crate::Core::DistCalcMethod::L2 => {
                                    q.l2_distance(eval_target, vec_bytes)
                                }
                                _ => q.cosine_distance(eval_target, vec_bytes),
                            }
                        } else {
                            unsafe { raw_dist_fn(eval_target_ptr, vec_bytes.as_ptr(), feat_dim) }
                        };
                        if is_tikv && check_vm {
                            tikv_candidates.push((vid, Some(entry_ver), dist));
                        } else {
                            results_add_point(results, result_num, vid, dist);
                        }
                    }

                    comp_us += comp_start.elapsed().as_secs_f64() * 1_000_000.0;

                    if need_stale_count && real_num <= merge_thresh {
                        self.inner.merge_async(cur_posting_id);
                    }

                    if let (Some(truth_set), Some(found_map)) = (truth, found.as_deref_mut()) {
                        for chunk in posting_slice.chunks_exact(vec_info_size) {
                            let (vid, _, _) = parse_entry(chunk, vec_data_size);
                            if truth_set.contains(&vid) {
                                found_map.entry(cur_posting_id).or_default().insert(vid);
                            }
                        }
                    }
                },
            )
            .map_err(|_| ErrorCode::DiskIOFail)?;

        // Validate before deduplication: a closer, stale copy must not suppress
        // a current payload in another posting. Pre-existing heap entries have
        // no posting version, so only their liveness can be checked here.
        if is_tikv && check_vm {
            let fetch_count = result_num.min(results.len());
            for res in &results[..fetch_count] {
                if res.vid >= 0 {
                    tikv_candidates.push((res.vid, None, res.dist));
                }
            }
            let cmp_cand = |a: &(SizeType, Option<u8>, f32), b: &(SizeType, Option<u8>, f32)| {
                a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0))
            };
            let dedup = active_deduper_opt.unwrap_or(deduper);
            let mut accepted = HashSet::with_capacity(fetch_count);
            let mut live = Vec::with_capacity(fetch_count);
            let window_step = (fetch_count * 2).max(32);
            let mut cursor = 0usize;
            let mut head_prefetched = pending_head_candidates.is_empty();
            while cursor < tikv_candidates.len() && live.len() < fetch_count {
                let rem = &mut tikv_candidates[cursor..];
                let wlen = rem.len().min(window_step);
                let has_more = rem.len() > wlen;
                if has_more {
                    rem.select_nth_unstable_by(wlen - 1, cmp_cand);
                }
                let window = &mut rem[..wlen];
                window.sort_unstable_by(cmp_cand);
                let head_cutoff = if has_more {
                    window.last().map(|c| c.2).unwrap_or(f32::MAX)
                } else {
                    f32::MAX
                };
                for batch in window.chunks(fetch_count.max(16)) {
                    if live.len() == fetch_count {
                        break;
                    }
                    let mut candidate_vids: Vec<_> = batch.iter().map(|c| c.0).collect();
                    let batch_n = candidate_vids.len();
                    if !head_prefetched {
                        let known_limit = self
                            .inner
                            .tikv_vm
                            .as_ref()
                            .map_or(SizeType::MAX, |vm| vm.count());
                        for h in pending_head_candidates {
                            if h.vid >= 0 && h.vid < known_limit && h.dist <= head_cutoff {
                                candidate_vids.push(h.vid);
                            }
                        }
                        head_prefetched = true;
                    }
                    let vm_start = Instant::now();
                    let versions = self.inner.checked_versions(&candidate_vids, version_read_policy)?;
                    vm_us += vm_start.elapsed().as_secs_f64() * 1_000_000.0;
                    vm_check_count += candidate_vids.len() as i32;
                    for (&hvid, &hver) in candidate_vids[batch_n..].iter().zip(&versions[batch_n..]) {
                        prefetched_head_versions.push((hvid, hver));
                    }
                    for (&(vid, entry_ver, dist), &current) in batch.iter().zip(&versions[..batch_n]) {
                        if current == VERSION_DELETED
                            || (defer_dedup
                                && entry_ver.is_some_and(|v| v != current || dedup.check_and_set(vid)))
                            || !accepted.insert(vid)
                        {
                            continue;
                        }
                        live.push((vid, dist));
                        if live.len() == fetch_count {
                            break;
                        }
                    }
                }
                cursor += wlen;
            }
            if !head_prefetched {
                let known_limit = self
                    .inner
                    .tikv_vm
                    .as_ref()
                    .map_or(SizeType::MAX, |vm| vm.count());
                let extra_vids: Vec<_> = pending_head_candidates
                    .iter()
                    .filter(|h| h.vid >= 0 && h.vid < known_limit)
                    .map(|h| h.vid)
                    .collect();
                if !extra_vids.is_empty() {
                    let vm_start = Instant::now();
                    let versions = self.inner.checked_versions(&extra_vids, version_read_policy)?;
                    vm_us += vm_start.elapsed().as_secs_f64() * 1_000_000.0;
                    vm_check_count += extra_vids.len() as i32;
                    for (hvid, hver) in extra_vids.into_iter().zip(versions) {
                        prefetched_head_versions.push((hvid, hver));
                    }
                }
            }
            query_results.reset();
            for (vid, dist) in live {
                query_add_point(query_results, vid, dist);
            }
        }

        let layer_total_ms = layer_start.elapsed().as_secs_f64() * 1000.0;
        if let Some(st) = stats {
            let comp_ms = comp_us / 1000.0;
            let read_ms = read_us / 1000.0;
            let vm_ms = vm_us / 1000.0;
            let disk_kb = disk_read / 1024;
            st.comp_latency += comp_ms;
            st.disk_read_latency += read_ms;
            st.version_map_latency += vm_ms;
            st.total_list_elements_count += list_elements;
            st.disk_io_count += disk_io;
            st.disk_access_count += disk_kb;
            if SearchStats::is_valid_breakdown_layer(self.inner.layer) {
                let l = self.inner.layer;
                st.layer_posting_read_latency[l] += read_ms;
                st.layer_comp_latency[l] += comp_ms;
                st.layer_version_map_latency[l] += vm_ms;
                st.layer_total_latency[l] += layer_total_ms;
                st.layer_posting_count[l] += posting_list_count as i32;
                st.layer_list_elements_count[l] += list_elements;
                st.layer_version_check_count[l] += vm_check_count;
                st.layer_disk_access_count[l] += disk_kb;
            }
        }

        Ok(())
    }

    fn search_index_iterative_scan(
        &self,
        ws: &mut ExtraWorkSpace,
        query_results: &QueryResult,
        out_results: &mut Vec<BasicResult>,
        check_version_map: bool,
    ) -> SptagResult<()> {
        if ws.posting_ids.is_empty() {
            return Ok(());
        }

        let opts = self.inner.parent.options_ref();
        let is_tikv = opts.storage == Storage::TIKVIO;
        let check_vm = self.inner.should_check_version_map_in_search(check_version_map);
        let vec_info_size = self.inner.vec_info_size();
        let vec_data_size = self.inner.vec_data_size();
        let max_id = opts.max_id.max(1);

        let db_ks = self.inner.db_keys(&ws.posting_ids);
        let postings = self
            .inner
            .db()
            .multi_get(&db_ks, self.inner.io_timeout())
            .map_err(|_| ErrorCode::DiskIOFail)?;

        let eval_target = query_results
            .quantized_target
            .as_deref()
            .unwrap_or(&query_results.target);
        let q_opt = self.inner.parent.quantizer_ref();
        let dist_method = opts.dist_calc_method;
        let feat_dim = opts.dim.max(0) as usize;
        let eval_dist = |px: &[u8], py: &[u8]| -> f32 {
            if let Some(ref q) = q_opt {
                match dist_method {
                    crate::Core::DistCalcMethod::L2 => q.l2_distance(px, py),
                    _ => q.cosine_distance(px, py),
                }
            } else {
                crate::Core::Common::compute_distance_bytes(
                    T::VALUE_TYPE,
                    dist_method,
                    px,
                    py,
                    feat_dim,
                )
            }
        };

        let mut versions = if is_tikv && check_vm {
            let vids: Vec<_> = postings
                .iter()
                .flatten()
                .flat_map(|posting| posting.chunks_exact(vec_info_size))
                .map(|chunk| parse_entry(chunk, vec_data_size).0)
                .collect();
            self.inner
                .checked_versions(&vids, ws.version_read_policy)?
                .into_iter()
        } else {
            Vec::new().into_iter()
        };

        for posting_opt in postings {
            let Some(posting_bytes) = posting_opt else {
                continue;
            };
            for chunk in posting_bytes.chunks_exact(vec_info_size) {
                let (vid, entry_ver, vec_bytes) = parse_entry(chunk, vec_data_size);
                if vid < 0 || vid >= max_id {
                    return Err(ErrorCode::KeyOverFlow);
                }
                if is_tikv && check_vm {
                    let current = versions.next().ok_or(ErrorCode::DiskIOFail)?;
                    if self.inner.tikv_vm.is_none() {
                        if ws.check_and_set(vid) || current == VERSION_DELETED {
                            continue;
                        }
                    } else if current == VERSION_DELETED || current != entry_ver || ws.check_and_set(vid) {
                        continue;
                    }
                } else if (!is_tikv && self.inner.version_map.deleted_with_policy(vid, ws.version_read_policy))
                    || ws.check_and_set(vid)
                {
                    continue;
                }

                let dist = eval_dist(eval_target, vec_bytes);
                out_results.push(BasicResult::new(vid, dist));
            }
        }

        Ok(())
    }

    fn search_iterative_next(
        &self,
        ws: &mut ExtraWorkSpace,
        head_results: &QueryResult,
        query_results: &mut QueryResult,
    ) -> SptagResult<()> {
        if ws.pi == 0 && ws.offset == 0 && ws.ri == 0 {
            self.search_index_without_parsing(ws)?;
        }
        self.search_next_in_posting(ws, head_results, query_results)
    }

    fn search_index_without_parsing(&self, ws: &mut ExtraWorkSpace) -> SptagResult<()> {
        if ws.posting_ids.is_empty() {
            return Ok(());
        }
        let db_ks = self.inner.db_keys(&ws.posting_ids);
        let mut last_err = ErrorCode::Undefined;
        for _ in 0..2 {
            match self.inner.db().multi_get(&db_ks, self.inner.io_timeout()) {
                Ok(postings) => {
                    if ws.page_buffers.len() < postings.len() {
                        ws.page_buffers.resize_with(postings.len(), Vec::new);
                    }
                    for (i, p_opt) in postings.into_iter().enumerate() {
                        ws.page_buffers[i] = p_opt.unwrap_or_default();
                    }
                    return Ok(());
                }
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn search_next_in_posting(
        &self,
        ws: &mut ExtraWorkSpace,
        head_results: &QueryResult,
        query_results: &mut QueryResult,
    ) -> SptagResult<()> {
        let vec_info_size = self.inner.vec_info_size();
        let vec_data_size = self.inner.vec_data_size();
        let eval_target_buf: Vec<u8> = query_results
            .quantized_target
            .clone()
            .unwrap_or_else(|| query_results.target.clone());
        let eval_target: &[u8] = &eval_target_buf;
        let q_opt = self.inner.parent.quantizer();
        let dist_method = self.inner.parent.dist_calc_method();
        let feat_dim = self.inner.parent.feature_dim().max(0) as usize;
        let eval_dist = |px: &[u8], py: &[u8]| -> f32 {
            if let Some(ref q) = q_opt {
                match dist_method {
                    crate::Core::DistCalcMethod::L2 => q.l2_distance(px, py),
                    _ => q.cosine_distance(px, py),
                }
            } else {
                crate::Core::Common::compute_distance_bytes(
                    T::VALUE_TYPE,
                    dist_method,
                    px,
                    py,
                    feat_dim,
                )
            }
        };

        let mut found_result = false;

        while !found_result && ws.pi < ws.posting_ids.len() {
            if let Some(head) = head_results.results.get(ws.ri) {
                if head.vid != -1 && ws.ri <= ws.pi {
                    let live = self.inner.checked_version(head.vid)? != VERSION_DELETED;
                    ws.ri += 1;
                    if live && !ws.check_and_set(head.vid) {
                        let passes = match &ws.filter_func {
                            Some(f) => {
                                let m = self
                                    .inner
                                    .parent
                                    .get_metadata_bytes(head.vid)
                                    .unwrap_or_default();
                                f(&m)
                            }
                            None => true,
                        };
                        if passes {
                            query_add_point(query_results, head.vid, head.dist);
                            found_result = true;
                        }
                    }
                    continue;
                }
            }

            let vec_num = ws
                .page_buffers
                .get(ws.pi)
                .map_or(0, |b| b.len() / vec_info_size);
            while ws.offset < vec_num {
                let idx = ws.offset;
                let (vid, ver, dist) = {
                    let buf = &ws.page_buffers[ws.pi];
                    let chunk = &buf[idx * vec_info_size..(idx + 1) * vec_info_size];
                    let (vid, ver, vec_bytes) = parse_entry(chunk, vec_data_size);
                    if vid < 0 {
                        return Err(ErrorCode::KeyOverFlow);
                    }
                    let d = eval_dist(eval_target, vec_bytes);
                    (vid, ver, d)
                };
                let current = self.inner.checked_version(vid)?;
                ws.offset += 1;
                if current == VERSION_DELETED || (self.inner.is_distributed_vm && current != ver) {
                    continue;
                }
                if ws.check_and_set(vid) {
                    continue;
                }
                if let Some(ref f) = ws.filter_func {
                    let m = self
                        .inner
                        .parent
                        .get_metadata_bytes(vid)
                        .unwrap_or_default();
                    if !f(&m) {
                        continue;
                    }
                }
                query_add_point(query_results, vid, dist);
                found_result = true;
                break;
            }
            if ws.offset >= vec_num {
                ws.pi += 1;
                ws.offset = 0;
            }
        }

        while !found_result {
            let Some(head) = head_results.results.get(ws.ri) else {
                break;
            };
            if head.vid == -1 {
                break;
            }
            let live = self.inner.checked_version(head.vid)? != VERSION_DELETED;
            ws.ri += 1;
            if live && !ws.check_and_set(head.vid) {
                let passes = match &ws.filter_func {
                    Some(f) => {
                        let m = self
                            .inner
                            .parent
                            .get_metadata_bytes(head.vid)
                            .unwrap_or_default();
                        f(&m)
                    }
                    None => true,
                };
                if passes {
                    query_add_point(query_results, head.vid, head.dist);
                    found_result = true;
                }
            }
        }

        if found_result {
            query_sort_result(query_results);
            Ok(())
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    fn build_index(
        &self,
        reader: &dyn VectorSetReader,
        mut head_index: Arc<dyn VectorIndex>,
        opts: &mut Options,
        head_local_to_global: &[SizeType],
        head_global_to_local: &DashMap<SizeType, SizeType>,
        local_to_global: &[SizeType],
        upper_bound: SizeType,
    ) -> bool {
        if opts.head_id_file.is_empty() {
            return false;
        }
        if self.inner.layer > 0 && local_to_global.is_empty() {
            return false;
        }

        let need_inplace_norm = opts.dist_calc_method == crate::Core::DistCalcMethod::Cosine
            && !reader.is_normalized()
            && head_index.get_quantizer().is_none();
        let all_vectors: BuildVectorSource = {
            #[cfg(target_os = "linux")]
            let mmap_opt = if !need_inplace_norm && self.inner.layer == 0 {
                if let Some(rpath) = reader.default_file_path() {
                    let (exp_vt, exp_dim) = if let Some(q) = self
                        .inner
                        .parent
                        .quantizer_ref()
                        .cloned()
                        .or_else(|| head_index.get_quantizer())
                    {
                        (VectorValueType::UInt8, q.num_subvectors())
                    } else {
                        (T::VALUE_TYPE, opts.dim)
                    };
                    BuildVectorSource::try_mmap_default(rpath, exp_vt, exp_dim)
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(not(target_os = "linux"))]
            let mmap_opt: Option<BuildVectorSource> = None;

            if let Some(m) = mmap_opt {
                m
            } else {
                let Ok(mut vs) = reader.get_all_vectors() else {
                    return false;
                };
                if need_inplace_norm {
                    vs.normalize(opts.ssd_number_of_threads.max(1) as usize);
                }
                BuildVectorSource::Owned(vs)
            }
        };
        let mut full_count = all_vectors.count();
        if upper_bound > 0 && upper_bound < full_count {
            full_count = upper_bound;
        }
        if full_count <= 0 {
            return false;
        }

        let per_vec_bytes = all_vectors.per_vector_data_size();
        self.inner
            .vector_data_size
            .store(per_vec_bytes, Ordering::Release);
        self.inner
            .vector_info_size
            .store(META_BYTES + per_vec_bytes, Ordering::Release);
        self.inner.refresh_limits_from_options(opts);

        let replica_cap = opts.replica_count.max(1) as usize;
        let candidate_num = opts.internal_result_num.max(1) as usize;
        let num_threads = opts.ssd_number_of_threads.max(1) as usize;
        let head_count = head_index.get_num_samples().max(0) as usize;
        if head_count == 0 || head_local_to_global.len() < head_count {
            return false;
        }

        let total_edges = (full_count as usize) * replica_cap;
        let mut selections = vec![Edge::default(); total_edges];
        let batches = opts.batches.max(1) as SizeType;
        let batch_size = (full_count + batches - 1) / batches;
        let empty_except: HashSet<SizeType> = HashSet::new();

        let mut replica_counts = vec![0i32; full_count as usize];
        let mut posting_list_sizes = vec![0usize; head_count];

        let mixed_unquantized_head = head_index.get_quantizer().is_none()
            && head_index.get_vector_value_type() != all_vectors.value_type();
        let assign_override_src: Option<BuildVectorSource> = if mixed_unquantized_head {
            let assign_path_opt = if !opts.assign_vector_path.is_empty() {
                Some(opts.assign_vector_path.clone())
            } else {
                std::env::var("SPTAG_ASSIGN_VECTOR_PATH").ok()
            };
            if let Some(p) = assign_path_opt {
                let path = Path::new(&p);
                let h_vt = head_index.get_vector_value_type();
                let h_dim = head_index.get_feature_dim();
                let loaded_opt = {
                    #[cfg(target_os = "linux")]
                    {
                        BuildVectorSource::try_mmap_default(path, h_vt, h_dim).or_else(|| {
                            BasicVectorSet::load(path, h_vt)
                                .ok()
                                .map(BuildVectorSource::Owned)
                        })
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        BasicVectorSet::load(path, h_vt)
                            .ok()
                            .map(BuildVectorSource::Owned)
                    }
                };
                let Some(src) = loaded_opt else {
                    return false;
                };
                if src.dimension() != h_dim {
                    return false;
                }
                if local_to_global.is_empty() {
                    if src.count() < full_count {
                        return false;
                    }
                } else if local_to_global
                    .iter()
                    .take(full_count as usize)
                    .any(|&gid| gid < 0 || gid >= src.count())
                {
                    return false;
                }
                Some(src)
            } else {
                None
            }
        } else {
            None
        };
        if mixed_unquantized_head
            && assign_override_src.is_none()
            && self.inner.parent.quantizer_ref().is_none()
        {
            return false;
        }
        let use_rng_backfill = opts.rng_backfill
            || std::env::var("SPTAG_RNG_BACKFILL")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);

        for b in 0..batches {
            let start = b * batch_size;
            let end = (start + batch_size).min(full_count);
            if end <= start {
                break;
            }
            let b_count = end - start;
            let edge_start = (start as usize) * replica_cap;
            let edge_end = (end as usize) * replica_cap;

            let mut batch_buf: Vec<u8> = Vec::new();
            let (batch_bytes, batch_stride): (&[u8], usize) =
                if let Some(ref src) = assign_override_src {
                    let stride = src.per_vector_data_size();
                    if local_to_global.is_empty() {
                        (
                            &src.data()[(start as usize) * stride..(end as usize) * stride],
                            stride,
                        )
                    } else {
                        batch_buf.reserve((b_count as usize) * stride);
                        for local_j in start..end {
                            let gid = local_to_global[local_j as usize];
                            let Some(row) = src.get_vector(gid) else {
                                return false;
                            };
                            batch_buf.extend_from_slice(row);
                        }
                        (&batch_buf, stride)
                    }
                } else if mixed_unquantized_head {
                    let Some(q) = self.inner.parent.quantizer_ref() else {
                        return false;
                    };
                    let feat_dim = head_index.get_feature_dim().max(1) as usize;
                    let h_vt = head_index.get_vector_value_type();
                    let stride = match h_vt {
                        VectorValueType::Int8 | VectorValueType::UInt8 => feat_dim,
                        VectorValueType::Int16 => feat_dim * 2,
                        _ => feat_dim * 4,
                    };
                    batch_buf.reserve((b_count as usize) * stride);
                    let mut rec_f32 = vec![0.0_f32; feat_dim];
                    for local_j in start..end {
                        let Some(code_slice) = all_vectors.get_vector(local_j) else {
                            return false;
                        };
                        q.reconstruct_vector(code_slice, bytemuck::cast_slice_mut(&mut rec_f32));
                        match h_vt {
                            VectorValueType::Int8 => {
                                for &v in &rec_f32 {
                                    batch_buf.push(
                                        ((v * 127.0).round().clamp(-128.0, 127.0) as i8) as u8,
                                    );
                                }
                            }
                            VectorValueType::UInt8 => {
                                for &v in &rec_f32 {
                                    batch_buf.push((v * 255.0).round().clamp(0.0, 255.0) as u8);
                                }
                            }
                            VectorValueType::Int16 => {
                                for &v in &rec_f32 {
                                    let iv = (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                                    batch_buf.extend_from_slice(&iv.to_le_bytes());
                                }
                            }
                            _ => {
                                batch_buf.extend_from_slice(bytemuck::cast_slice(&rec_f32));
                            }
                        }
                    }
                    (&batch_buf, stride)
                } else {
                    let stride = all_vectors.per_vector_data_size();
                    (
                        &all_vectors.data()[(start as usize) * stride..(end as usize) * stride],
                        stride,
                    )
                };

            crate::Core::Common::neighborhood_graph::approximate_rng_with_options(
                head_index.as_ref(),
                batch_bytes,
                b_count,
                batch_stride,
                &empty_except,
                candidate_num,
                &mut selections[edge_start..edge_end],
                replica_cap,
                num_threads,
                opts.rng_factor,
                use_rng_backfill,
            );

            for local_j in start..end {
                let ju = local_j as usize;
                let base_off = ju * replica_cap;
                for r in 0..replica_cap {
                    let node = selections[base_off + r].node;
                    if node == MAX_SIZE || node < 0 || (node as usize) >= head_count {
                        break;
                    }
                    posting_list_sizes[node as usize] += 1;
                    selections[base_off + r].tonode = local_j;
                    replica_counts[ju] += 1;
                }
            }
        }

        sort_selections(&mut selections);

        let posting_limit = self.inner.posting_limit();
        let buffer_limit = self.inner.buffer_limit();
        let relax_limit = posting_limit + buffer_limit;
        // Use an 80% B-tree-style bulk-load fill factor when `Update=true && AllowZeroReplica=true`
        // (and `posting_limit` when `Update=true`) so freshly built dynamic postings retain
        // genuine in-page + `BufferLength` headroom instead of triggering a Day-1 split avalanche.
        let build_cap_limit = if opts.update && opts.allow_zero_replica {
            ((posting_limit * 4) / 5).max(2)
        } else if opts.update {
            posting_limit
        } else {
            relax_limit
        };

        // Single linear pass to precompute `head_offsets[0..=head_count]`, eliminating
        // `head_count` binary searches (`partition_point`) across multi-30GB `selections`.
        let mut head_offsets = vec![0usize; head_count + 1];
        {
            let mut cur_e = 0usize;
            let n_sel = selections.len();
            for h in 0..head_count {
                let h_node = h as SizeType;
                while cur_e < n_sel && selections[cur_e].node < h_node {
                    cur_e += 1;
                }
                head_offsets[h] = cur_e;
            }
            head_offsets[head_count] = n_sel;
        }

        let mut zero_replica_set: BTreeSet<SizeType> = BTreeSet::new();
        for local_j in 0..(full_count as usize) {
            if replica_counts[local_j] == 0 {
                zero_replica_set.insert(local_j as SizeType);
            }
        }

        for i in 0..head_count {
            if posting_list_sizes[i] <= build_cap_limit {
                continue;
            }
            let head_node = i as SizeType;
            let select_idx = head_offsets[i];
            for drop_off in build_cap_limit..posting_list_sizes[i] {
                if let Some(edge) = selections.get(select_idx + drop_off) {
                    if edge.node == head_node
                        && edge.tonode >= 0
                        && (edge.tonode as usize) < replica_counts.len()
                    {
                        let t = edge.tonode as usize;
                        replica_counts[t] -= 1;
                        if replica_counts[t] <= 0 {
                            zero_replica_set.insert(edge.tonode);
                        }
                    }
                }
            }
            posting_list_sizes[i] = build_cap_limit;
        }

        // Initialize VersionMap (`bbb454c` semantics: 0xff alive on layer 0, 0xfe default deleted on layer > 0)
        if self.inner.is_distributed_vm {
            let max_gid = if !local_to_global.is_empty() {
                local_to_global
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(opts.vector_size - 1)
                    + 1
            } else {
                opts.vector_size.max(full_count)
            };
            let gids_opt = if self.inner.layer > 0 {
                Some(local_to_global)
            } else {
                None
            };
            if self
                .inner
                .version_map
                .initialize(
                    max_gid,
                    opts.dataset_rows_in_block,
                    opts.dataset_capacity,
                    gids_opt,
                )
                .is_err()
            {
                return false;
            }
        } else {
            let def_ver = self.inner.version_map.default_version();
            if !local_to_global.is_empty() {
                for &gid in local_to_global {
                    if self.inner.version_map.deleted(gid) {
                        self.inner.version_map.set_version(gid, def_ver);
                    }
                }
            } else {
                let target_n = opts.vector_size.max(full_count);
                for vid in 0..target_n {
                    if self.inner.version_map.deleted(vid) {
                        self.inner.version_map.set_version(vid, def_ver);
                    }
                }
            }
        }

        // Map `head_local_to_global` through `local_to_global` when `layer > 0`
        let mut head_to_global: Vec<SizeType> = Vec::with_capacity(head_count);
        if !local_to_global.is_empty() {
            head_global_to_local.clear();
            for (i, &local_hid) in head_local_to_global.iter().take(head_count).enumerate() {
                if local_hid < 0 || (local_hid as usize) >= local_to_global.len() {
                    return false;
                }
                let gid = local_to_global[local_hid as usize];
                head_to_global.push(gid);
                head_global_to_local.entry(gid).or_insert(i as SizeType);
            }
        } else {
            head_to_global.extend_from_slice(&head_local_to_global[..head_count]);
        }

        self.inner.posting_sizes.initialize(
            head_count as SizeType,
            opts.dataset_rows_in_block,
            opts.dataset_capacity,
        );
        self.inner.head_vectors.clear();

        // Write down all postings in parallel across `num_threads` workers
        let vec_info_size = self.inner.vec_info_size();
        let next_head = AtomicUsize::new(0);
        let write_failed = AtomicBool::new(false);
        let evicted_zero: Mutex<Vec<SizeType>> = Mutex::new(Vec::new());
        let timeout = self.inner.io_timeout();
        let workers = num_threads.min(head_count).max(1);
        let all_unique_heads = {
            let mut tmp = head_to_global.clone();
            tmp.sort_unstable();
            tmp.dedup();
            tmp.len() == head_count
        };
        let use_cas_init =
            opts.storage == Storage::TIKVIO && !opts.use_multi_chunk_posting && !all_unique_heads;
        let is_dist_vm = self.inner.is_distributed_vm;
        let init_dist_ver = if self.inner.layer == 0 {
            self.inner.version_map.default_version()
        } else {
            0u8
        };
        let batch_stride: usize = if !use_cas_init && opts.storage == Storage::TIKVIO {
            64
        } else {
            1
        };
        let claim_stride: usize = batch_stride.max(64);
        let head_offsets_ref = &head_offsets;

        std::thread::scope(|s| {
            for _ in 0..workers {
                let next_ref = &next_head;
                let failed_ref = &write_failed;
                let selections_ref = &selections;
                let p_sizes_ref = &posting_list_sizes;
                let h2g_ref = &head_to_global;
                let all_vecs_ref = &all_vectors;
                let head_idx_ref = &head_index;
                let evicted_ref = &evicted_zero;
                s.spawn(move || {
                    let mut batch_keys = Vec::with_capacity(batch_stride);
                    let mut batch_vals: Vec<Vec<u8>> = Vec::with_capacity(batch_stride);

                    loop {
                        if failed_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let base_idx = next_ref.fetch_add(claim_stride, Ordering::Relaxed);
                        if base_idx >= head_count {
                            break;
                        }
                        let end_idx = (base_idx + claim_stride).min(head_count);
                        batch_keys.clear();
                        batch_vals.clear();

                        for index in base_idx..end_idx {
                            let head_node = index as SizeType;
                            let posting_id = h2g_ref[index];
                            if posting_id < 0 {
                                self.inner.posting_sizes.update_size(head_node, 0);
                                continue;
                            }
                            let count = p_sizes_ref[index];
                            let select_idx = head_offsets_ref[index];

                            let mut posting_bytes = vec![0u8; count * vec_info_size];
                            let mut has_head = false;
                            let mut last_local_id: SizeType = -1;

                            for j in 0..count {
                                let edge = &selections_ref[select_idx + j];
                                if edge.node != head_node {
                                    failed_ref.store(true, Ordering::Release);
                                    return;
                                }
                                let local_id = edge.tonode;
                                if !local_to_global.is_empty()
                                    && (local_id < 0 || (local_id as usize) >= local_to_global.len())
                                {
                                    failed_ref.store(true, Ordering::Release);
                                    return;
                                }
                                let full_id = if !local_to_global.is_empty() {
                                    local_to_global[local_id as usize]
                                } else {
                                    local_id
                                };
                                if full_id == posting_id {
                                    has_head = true;
                                }
                                last_local_id = local_id;
                                let ver = if is_dist_vm {
                                    init_dist_ver
                                } else {
                                    self.inner.version_map.get_version(full_id)
                                };
                                let Some(vec_slice) = all_vecs_ref.get_vector(local_id) else {
                                    failed_ref.store(true, Ordering::Release);
                                    return;
                                };
                                serialize_entry(
                                    &mut posting_bytes[j * vec_info_size..(j + 1) * vec_info_size],
                                    full_id,
                                    ver,
                                    vec_slice,
                                );
                            }

                            let head_local_row = head_local_to_global
                                .get(index)
                                .copied()
                                .unwrap_or(-1);
                            let head_stored_vec: Vec<u8> = if head_local_row >= 0 {
                                if let Some(s) = all_vecs_ref.get_vector(head_local_row) {
                                    s.to_vec()
                                } else if let Some(hs) = head_idx_ref.get_sample_bytes(head_node) {
                                    hs
                                } else {
                                    failed_ref.store(true, Ordering::Release);
                                    return;
                                }
                            } else if let Some(hs) = head_idx_ref.get_sample_bytes(head_node) {
                                hs
                            } else {
                                failed_ref.store(true, Ordering::Release);
                                return;
                            };
                            if head_stored_vec.len() != per_vec_bytes {
                                failed_ref.store(true, Ordering::Release);
                                return;
                            }
                            if head_count <= 2_000_000 {
                                self.inner
                                    .head_vectors
                                    .insert(posting_id, head_stored_vec.clone());
                            }

                            let mut final_count = count;
                            if !has_head {
                                let head_ver = if is_dist_vm {
                                    init_dist_ver
                                } else {
                                    self.inner.version_map.get_version(posting_id)
                                };
                                if final_count < relax_limit {
                                    posting_bytes.resize((final_count + 1) * vec_info_size, 0);
                                    serialize_entry(
                                        &mut posting_bytes[final_count * vec_info_size
                                            ..(final_count + 1) * vec_info_size],
                                        posting_id,
                                        head_ver,
                                        &head_stored_vec,
                                    );
                                    final_count += 1;
                                } else if final_count > 0 {
                                    if last_local_id >= 0 {
                                        evicted_ref.lock().push(last_local_id);
                                    }
                                    serialize_entry(
                                        &mut posting_bytes[(final_count - 1) * vec_info_size
                                            ..final_count * vec_info_size],
                                        posting_id,
                                        head_ver,
                                        &head_stored_vec,
                                    );
                                }
                            }

                            self.inner
                                .posting_sizes
                                .update_size(head_node, final_count as i32);

                            let db_k = self.inner.db_key(posting_id);
                            if batch_stride > 1 {
                                batch_keys.push(db_k);
                                batch_vals.push(posting_bytes);
                            } else {
                                let write_res = if use_cas_init {
                                    self.inner
                                        .baseline_db
                                        .merge_with_cas(db_k, &posting_bytes, timeout)
                                        .map(|_| ())
                                } else {
                                    self.inner.baseline_db.put(db_k, &posting_bytes, timeout)
                                };
                                if write_res.is_err() {
                                    failed_ref.store(true, Ordering::Release);
                                    return;
                                }
                            }
                        }

                        if batch_stride > 1 && !batch_keys.is_empty() {
                            if self
                                .inner
                                .baseline_db
                                .multi_put(&batch_keys, &batch_vals, timeout)
                                .is_err()
                            {
                                failed_ref.store(true, Ordering::Release);
                                return;
                            }
                        }
                    }
                });
            }
        });

        if write_failed.load(Ordering::Acquire) {
            return false;
        }

        for evicted_local in evicted_zero.into_inner() {
            let idx = evicted_local as usize;
            if idx < replica_counts.len() {
                replica_counts[idx] -= 1;
                if replica_counts[idx] <= 0 {
                    zero_replica_set.insert(evicted_local);
                }
            }
        }
        drop(selections);
        drop(posting_list_sizes);
        drop(replica_counts);

        // Persist `head_to_global` to `head_id_file` (especially critical for multi-layer mapping!)
        let index_dir = Path::new(&opts.index_directory);
        if !opts.index_directory.is_empty() && opts.index_directory != ":memory:" {
            let _ = fs::create_dir_all(index_dir);
            let head_id_ds = Dataset::<SizeType>::with_shape(
                head_to_global.len() as SizeType,
                1,
                opts.dataset_rows_in_block,
                opts.dataset_capacity,
                Some(&head_to_global),
            );
            if head_id_ds
                .save_to_file(&index_dir.join(&opts.head_id_file))
                .is_err()
            {
                return false;
            }
        }

        // Refill zero-replica vectors when `opts.update && !opts.allow_zero_replica`
        if opts.update && !opts.allow_zero_replica && !zero_replica_set.is_empty() {
            self.inner
                .ensure_workers(opts.append_thread_num, opts.reassign_thread_num);
            let disable_split =
                opts.storage == Storage::TIKVIO && !opts.global_id_path.is_empty();
            let zero_vids: Vec<SizeType> = zero_replica_set.into_iter().collect();
            let refill_workers = (opts.append_thread_num.max(1) as usize)
                .min(zero_vids.len())
                .max(1);
            let next_zero = AtomicUsize::new(0);
            let refill_failed = AtomicBool::new(false);
            let vt = all_vectors.value_type();
            let vdim = all_vectors.dimension();
            let all_vecs_ref = &all_vectors;
            let zero_vids_ref = &zero_vids;

            std::thread::scope(|s| {
                for _ in 0..refill_workers {
                    let next_ref = &next_zero;
                    let fail_ref = &refill_failed;
                    s.spawn(move || {
                        let mut ws = ExtraWorkSpace::default();
                        self.inner.parent.init_workspace(&mut ws, false);
                        loop {
                            if fail_ref.load(Ordering::Acquire) {
                                break;
                            }
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= zero_vids_ref.len() {
                                break;
                            }
                            let local_id = zero_vids_ref[idx];
                            let global_id = if !local_to_global.is_empty() {
                                local_to_global[local_id as usize]
                            } else {
                                local_id
                            };
                            let Some(vec_slice) = all_vecs_ref.get_vector(local_id) else {
                                fail_ref.store(true, Ordering::Release);
                                break;
                            };
                            let Ok(single_vs) =
                                BasicVectorSet::from_bytes(vec_slice.to_vec(), vt, vdim, 1)
                            else {
                                fail_ref.store(true, Ordering::Release);
                                break;
                            };
                            if self
                                .add_index(&mut ws, &single_vs, global_id, disable_split)
                                .is_err()
                            {
                                fail_ref.store(true, Ordering::Release);
                                break;
                            }
                        }
                    });
                }
            });

            if refill_failed.load(Ordering::Acquire) {
                return false;
            }

            while !self.all_finished() {
                std::thread::sleep(Duration::from_millis(10));
            }

            if opts.storage == Storage::FILEIO && !opts.global_id_path.is_empty() {
                let _ = self.refine_index();
            }

            // Snapshot full uncompacted `top_local_to_global_id` slots (`len == HeadIndex::GetNumSamples()`,
            // including `-1` for deleted slots), save `HeadIndex` (capturing `head_old_to_new` if refined),
            // and keep `top_local_to_global_id` + `head_id_file` + `head_vector_file` 1:1 aligned with `HeadIndex`!
            let cur_slots = self.inner.parent.snapshot_top_local_to_global_slots();
            let mut head_old_to_new: Vec<SizeType> = Vec::new();

            if !opts.index_directory.is_empty() && opts.index_directory != ":memory:" {
                let head_folder = index_dir.join(&opts.head_index_folder);
                if head_index
                    .save_index_to_folder_with_mapping(&head_folder, Some(&mut head_old_to_new))
                    .is_err()
                {
                    return false;
                }
                if !head_old_to_new.is_empty() {
                    if let Ok(reloaded_head) = crate::Core::load_mem_index_from_folder(&head_folder)
                    {
                        if reloaded_head.get_vector_value_type() == VectorValueType::UInt8 {
                            if let Some(q) = self.inner.parent.quantizer() {
                                reloaded_head.set_quantizer(Some(q));
                            }
                        }
                        let _ = reloaded_head.set_parameter(
                            "NumberOfThreads",
                            &opts.ssd_number_of_threads.to_string(),
                            None,
                        );
                        let _ = reloaded_head.set_parameter(
                            "MaxCheck",
                            &opts.max_check.to_string(),
                            None,
                        );
                        let _ = reloaded_head.set_parameter(
                            "HashTableExponent",
                            &opts.hash_exp.to_string(),
                            None,
                        );
                        head_index = reloaded_head;
                        self.inner.parent.set_top_index(Some(Arc::clone(&head_index)));
                    }
                }
            }

            let aligned_slots: Vec<SizeType> = if !head_old_to_new.is_empty() {
                let new_len = head_index.get_num_samples().max(0) as usize;
                let mut remapped = vec![-1 as SizeType; new_len];
                for (old_i, &gid) in cur_slots.iter().enumerate() {
                    if let Some(&new_i) = head_old_to_new.get(old_i) {
                        if new_i >= 0 && (new_i as usize) < remapped.len() {
                            remapped[new_i as usize] = gid;
                        }
                    }
                }
                self.inner.parent.replace_top_local_to_global_slots(&remapped);
                remapped
            } else {
                cur_slots
            };

            if !opts.index_directory.is_empty() && opts.index_directory != ":memory:" {
                let ds = Dataset::<SizeType>::with_shape(
                    aligned_slots.len() as SizeType,
                    1,
                    opts.dataset_rows_in_block,
                    opts.dataset_capacity,
                    Some(&aligned_slots),
                );
                if ds.save_to_file(&index_dir.join(&opts.head_id_file)).is_err() {
                    return false;
                }

                let head_vec_param = head_index.get_parameter("VectorFilePath", None);
                let head_vec_name = if head_vec_param.is_empty() {
                    "vectors.bin".to_string()
                } else {
                    head_vec_param
                };
                let saved_head_vecs = index_dir
                    .join(&opts.head_index_folder)
                    .join(&head_vec_name);
                if saved_head_vecs.exists() {
                    let _ = fs::copy(&saved_head_vecs, index_dir.join(&opts.head_vector_file));
                }
            }
        }

        if !opts.index_directory.is_empty() && opts.index_directory != ":memory:" {
            let vm_file = index_dir.join(format!("{}_{}", opts.delete_id_file, self.inner.layer));
            if self.inner.version_map.save_to_file(&vm_file).is_err() {
                return false;
            }
            let ssd_info = index_dir.join(format!("{}_{}", opts.ssd_info_file, self.inner.layer));
            let _ = self.inner.posting_sizes.save_to_file(&ssd_info);
            if opts.storage == Storage::FILEIO {
                let _ = self.inner.db().checkpoint(&opts.index_directory);
            }
        } else if self.inner.is_distributed_vm
            && self.inner.version_map.save_to_file(Path::new("")).is_err()
        {
            return false;
        }

        true
    }

    fn refine_index(&self) -> SptagResult<()> {
        let _binding = self.inner.binding.read_recursive();
        let vec_info_size = self.inner.vec_info_size();
        let vec_data_size = self.inner.vec_data_size();
        let merge_thresh = self.inner.merge_threshold.load(Ordering::Acquire).max(0) as usize;
        let timeout = self.inner.io_timeout();
        let def_ver = self.inner.version_map.default_version();

        for iteration in 0..2 {
            while !self.all_finished() {
                std::thread::sleep(Duration::from_millis(10));
            }

            let global_ids = self
                .inner
                .parent
                .get_head_index_mapping(self.inner.layer + 1)?;
            let mut to_merge: Vec<SizeType> = Vec::new();

            for &gid in &global_ids {
                if self.inner.is_remote_owned_head(gid).is_some() {
                    continue;
                }
                let lock_arc = self.inner.rw_locks.get(gid);
                let _wg = lock_arc.write();
                if self.inner.remote_lease_table.is_locked(FineGrainedRWLock::slot_of(gid)) {
                    return Err(ErrorCode::KeyConflict);
                }
                let Some(posting) = self.inner.db().get(self.inner.db_key(gid), timeout)? else {
                    continue;
                };
                self.inner.validate_maintenance_posting(gid, &posting)?;

                let mut compacted = Vec::with_capacity(posting.len());
                let mut vec_count = 0usize;
                let mut head_vec_opt: Option<Vec<u8>> = None;
                let mut head_ver = def_ver;
                let mut has_head = false;

                for chunk in posting.chunks_exact(vec_info_size) {
                    let (vid, ver, vec_slice) = parse_entry(chunk, vec_data_size);
                    if vid == gid {
                        head_vec_opt = Some(vec_slice.to_vec());
                        if self.inner.is_distributed_vm {
                            head_ver = ver;
                        }
                    }
                    if !self.inner.is_live_entry(vid, ver)? {
                        continue;
                    }
                    if vid == gid {
                        has_head = true;
                    }
                    compacted.extend_from_slice(chunk);
                    if !self.inner.is_distributed_vm {
                        compacted[vec_count * vec_info_size + VID_BYTES] = def_ver;
                    }
                    vec_count += 1;
                }

                if head_vec_opt.is_none() {
                    head_vec_opt = self.inner.get_head_stored_vector(gid);
                    if self.inner.is_distributed_vm {
                        head_ver = self.inner.checked_version(gid)?;
                    }
                }
                if !has_head {
                    if let Some(ref hvec) = head_vec_opt {
                        let mut h_entry = vec![0u8; vec_info_size];
                        serialize_entry(&mut h_entry, gid, head_ver, hvec);
                        compacted.extend_from_slice(&h_entry);
                        vec_count += 1;
                    }
                }

                if vec_count <= merge_thresh {
                    to_merge.push(gid);
                }
                self.inner.put_expected_posting(
                    gid,
                    Some(&posting),
                    &compacted,
                    timeout,
                )?;
            }

            // A distributed refinement cannot renumber other owners' postings.
            if !self.inner.is_distributed_vm {
                let contained = self.inner.version_map.get_contained_ids()?;
                for id in contained {
                    if !self.inner.version_map.deleted(id) {
                        self.inner.version_map.set_version(id, def_ver);
                    }
                }
            }

            if !to_merge.is_empty() && iteration == 0 {
                for gid in to_merge {
                    self.inner.merge_async(gid);
                }
            }
        }

        let opts = self.inner.parent.get_options_snapshot();
        if !opts.index_directory.is_empty() && opts.index_directory != ":memory:" {
            self.checkpoint(&opts.index_directory)?;
        }
        Ok(())
    }

    fn add_index(
        &self,
        ws: &mut ExtraWorkSpace,
        vector_set: &BasicVectorSet,
        begin: SizeType,
        disable_split: bool,
    ) -> SptagResult<()> {
        self.add_index_with_assign(ws, vector_set, None, begin, disable_split)
    }

    fn add_index_with_assign(
        &self,
        ws: &mut ExtraWorkSpace,
        vector_set: &BasicVectorSet,
        assign_vectors: Option<&BasicVectorSet>,
        begin: SizeType,
        disable_split: bool,
    ) -> SptagResult<()> {
        self.add_index_distributed(
            ws,
            vector_set,
            assign_vectors,
            begin,
            disable_split,
            None,
            None,
        )
    }

    fn has_shared_insert_allocator(&self) -> bool {
        let opts = self.inner.parent.options_ref();
        self.inner.is_distributed_vm
            && opts.storage == Storage::TIKVIO
            && self
                .inner
                .worker
                .read()
                .as_ref()
                .is_some_and(|w| w.is_enabled())
    }

    fn resolve_insert_ids(
        &self,
        count: SizeType,
        keys: Option<&[String]>,
        data: &[u8],
        width: usize,
    ) -> SptagResult<Vec<SizeType>> {
        let max_id = self.inner.parent.options_ref().max_id;
        let (ids, observed_last) = resolve_insert_vids_with_coalescer(
            self.inner.baseline_db.as_ref(),
            self.inner.initial_global_count(),
            max_id,
            count,
            keys,
            data,
            width,
            1,
            0,
            Some(&self.inner.vm_coalescer),
        )?;
        if let (Some(tvm), Some(last)) = (&self.inner.tikv_vm, observed_last) {
            tvm.observe_max_vid(last);
        }
        Ok(ids)
    }

    fn add_index_distributed(
        &self,
        ws: &mut ExtraWorkSpace,
        vector_set: &BasicVectorSet,
        assign_vectors: Option<&BasicVectorSet>,
        begin: SizeType,
        disable_split: bool,
        ids: Option<&[SizeType]>,
        delivery: Option<&InsertDelivery>,
    ) -> SptagResult<()> {
        let count = vector_set.count();
        if count <= 0 {
            return Ok(());
        }

        let opts = self.inner.parent.options_ref();
        let worker_opt = self.inner.worker.read().clone().filter(|w| w.is_enabled());
        if delivery.is_none() && worker_opt.is_some() && opts.storage == Storage::TIKVIO {
            let pending = InsertDelivery::new();
            let local_res = self.add_index_distributed(
                ws,
                vector_set,
                assign_vectors,
                begin,
                disable_split,
                ids,
                Some(&pending),
            );
            let remote_res = pending.flush(worker_opt.as_ref().unwrap().as_ref());
            return local_res.and(remote_res);
        }

        let vid_stride = worker_opt
            .as_ref()
            .map_or(1 as SizeType, |w| w.num_worker_nodes().max(1));
        let vec_info_size = self.inner.vec_info_size();
        let def_ver = self.inner.version_map.default_version();

        let batch_vids: Vec<SizeType> = if let Some(slice) = ids {
            if slice.len() != count as usize || slice.iter().any(|&id| id < 0) {
                return Err(ErrorCode::KeyOverFlow);
            }
            slice.to_vec()
        } else {
            let mut out = Vec::with_capacity(count as usize);
            for v in 0..count {
                let vid = v
                    .checked_mul(vid_stride)
                    .and_then(|offset| begin.checked_add(offset))
                    .ok_or(ErrorCode::KeyOverFlow)?;
                out.push(vid);
            }
            out
        };

        // Publish the bound and materialize dynamic per-VID versions before any posting containing a new VID can be observed.
        let tikv_vers = if let Some(tvm) = &self.inner.tikv_vm {
            let max_assigned = batch_vids.iter().copied().max().unwrap_or(begin);
            if max_assigned < 0 || max_assigned >= opts.max_id {
                return Err(ErrorCode::KeyOverFlow);
            }
            tvm.advance_count_to(max_assigned + 1)?;
            Some(tvm.ensure_insert_versions(&batch_vids, def_ver, ids.is_some())?)
        } else {
            None
        };

        let wal_opt = if opts.enable_wal {
            self.inner.wal.read().clone()
        } else {
            None
        };

        let mut head_appends: HashMap<SizeType, Vec<u8>> = HashMap::new();
        let q_opt = self.inner.parent.quantizer_ref();

        if worker_opt.is_some() && count >= 4 && wal_opt.is_none() {
            use rayon::prelude::*;
            let vers_ref = tikv_vers.as_deref();
            let prepared: SptagResult<Vec<(Vec<u8>, Vec<BasicResult>)>> = (0..count)
                .into_par_iter()
                .map(|v| {
                    let vid = batch_vids[v as usize];
                    let ver = if let Some(vers) = vers_ref {
                        vers[v as usize]
                    } else {
                        def_ver
                    };
                    let raw_vec = vector_set
                        .get_vector(v)
                        .ok_or(ErrorCode::DimensionSizeMismatch)?;
                    let encoded_buf;
                    let stored_vec: &[u8] = if let Some(q) = q_opt {
                        let sub_u = q.num_subvectors().max(1) as usize;
                        if raw_vec.len() == sub_u {
                            raw_vec
                        } else {
                            let mut tmp = vec![0u8; sub_u];
                            q.quantize_vector(raw_vec, &mut tmp, false);
                            encoded_buf = tmp;
                            &encoded_buf
                        }
                    } else {
                        raw_vec
                    };
                    let assign_raw_opt = assign_vectors.and_then(|avs| avs.get_vector(v));
                    let mut local_ws = self.inner.rent_bg_ws();
                    let rng_res =
                        self.inner
                            .rng_selection_with_raw(&mut local_ws, stored_vec, assign_raw_opt, -1);
                    self.inner.return_bg_ws(local_ws);
                    let (_, selections) = rng_res?;
                    if selections.is_empty() {
                        return Err(ErrorCode::Fail);
                    }
                    let mut entry = vec![0u8; vec_info_size];
                    serialize_entry(&mut entry, vid, ver, stored_vec);
                    Ok((entry, selections))
                })
                .collect();

            for (entry, selections) in prepared? {
                for sel in &selections {
                    head_appends
                        .entry(sel.vid)
                        .or_default()
                        .extend_from_slice(&entry);
                }
            }
        } else {
            for v in 0..count {
                let vid = batch_vids[v as usize];
                let ver = if let Some(ref vers) = tikv_vers {
                    vers[v as usize]
                } else if ids.is_some() {
                    let cur_v = self.inner.version_map.get_version(vid);
                    if cur_v == VERSION_DELETED {
                        return Err(ErrorCode::Fail);
                    }
                    cur_v
                } else {
                    if self.inner.version_map.deleted(vid) {
                        self.inner.version_map.set_version(vid, def_ver);
                    }
                    self.inner.version_map.get_version(vid)
                };

                let raw_vec = vector_set
                    .get_vector(v)
                    .ok_or(ErrorCode::DimensionSizeMismatch)?;

                let encoded_buf;
                let stored_vec: &[u8] = if let Some(q) = q_opt {
                    let sub_u = q.num_subvectors().max(1) as usize;
                    if raw_vec.len() == sub_u {
                        raw_vec
                    } else {
                        let mut tmp = vec![0u8; sub_u];
                        q.quantize_vector(raw_vec, &mut tmp, false);
                        encoded_buf = tmp;
                        &encoded_buf
                    }
                } else {
                    raw_vec
                };

                let assign_raw_opt = assign_vectors.and_then(|avs| avs.get_vector(v));
                let (_, selections) =
                    self.inner
                        .rng_selection_with_raw(ws, stored_vec, assign_raw_opt, -1)?;
                if selections.is_empty() && (worker_opt.is_some() || !opts.allow_zero_replica) {
                    return Err(ErrorCode::Fail);
                }

                let mut entry = vec![0u8; vec_info_size];
                serialize_entry(&mut entry, vid, ver, stored_vec);

                if let Some(ref wal) = wal_opt {
                    wal.put_assignment(&entry)?;
                }

                for sel in &selections {
                    head_appends
                        .entry(sel.vid)
                        .or_default()
                        .extend_from_slice(&entry);
                }
            }
        }

        if let Some(ref wal) = wal_opt {
            wal.db().force_compaction();
        }

        if opts.storage == Storage::TIKVIO {
            return self
                .inner
                .batch_append_ex(ws, &head_appends, "AddIndex", disable_split, delivery);
        }

        for (head_id, posting_bytes) in head_appends {
            let append_num = posting_bytes.len() / vec_info_size;
            self.inner.append(
                ws,
                head_id,
                append_num,
                &posting_bytes,
                0,
                disable_split,
            )?;
        }
        Ok(())
    }

    fn delete_index(&self, id: SizeType) -> SptagResult<()> {
        let opts = self.inner.parent.options_ref();
        let log_delete = || {
            if opts.enable_wal {
                if let Some(wal) = self.inner.wal.read().clone() {
                    wal.put_assignment(&id.to_le_bytes())?;
                    wal.db().force_compaction();
                }
            }
            Ok(())
        };
        if let Some(vm) = &self.inner.tikv_vm {
            if id >= opts.max_id {
                return Err(ErrorCode::VectorNotFound);
            }
            return vm.try_delete_with(id, log_delete);
        }
        log_delete()?;
        if self.inner.version_map.delete(id) {
            Ok(())
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    fn reset_index(&self, id: SizeType) -> SptagResult<()> {
        let def_ver = self.inner.version_map.default_version();
        if let Some(vm) = &self.inner.tikv_vm {
            if id < 0 || id >= vm.durable_count()? || !vm.has_allocated_slot(id)? {
                return Err(ErrorCode::VectorNotFound);
            }
            return vm.try_set_version(id, def_ver);
        }
        self.inner.version_map.set_version(id, def_ver);
        Ok(())
    }

    fn get_num_samples(&self) -> SizeType {
        self.inner.version_map.count()
    }

    fn contain_sample(&self, idx: SizeType) -> bool {
        self.contain_sample_with_policy(idx, VersionReadPolicy::UseCache)
    }

    fn contain_sample_with_policy(&self, idx: SizeType, policy: VersionReadPolicy) -> bool {
        if idx < 0 {
            return false;
        }
        if self.inner.is_distributed_vm {
            return self.inner.checked_version(idx).is_ok_and(|v| v != VERSION_DELETED);
        }
        !self.inner.version_map.deleted_with_policy(idx, policy)
    }

    fn contain_samples(&self, ids: &[SizeType], policy: VersionReadPolicy) -> Vec<u8> {
        self.try_contain_samples(ids, policy)
            .unwrap_or_else(|_| vec![0; ids.len()])
    }

    fn get_num_deleted(&self) -> SizeType {
        self.inner.version_map.get_delete_count()
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        self.inner.version_map.get_contained_ids()
    }

    fn all_finished(&self) -> bool {
        if !*self.inner.pool_initialized.lock() {
            return true;
        }
        let split_clear = self.inner.split_pool.all_clear();
        let reassign_clear = if self.inner.use_separate_reassign_pool.load(Ordering::Acquire) {
            self.inner.reassign_pool.all_clear()
        } else {
            true
        };
        split_clear
            && reassign_clear
            && self.inner.split_jobs_in_flight.load(Ordering::SeqCst) == 0
            && self.inner.merge_jobs_in_flight.load(Ordering::SeqCst) == 0
            && self.inner.append_jobs_in_flight.load(Ordering::SeqCst) == 0
            && self.inner.reassign_jobs_in_flight.load(Ordering::SeqCst) == 0
    }

    fn force_compaction(&self) {
        self.inner.db().force_compaction();
    }

    fn get_num_blocks(&self) -> i64 {
        self.inner.db().get_num_blocks()
    }

    fn get_index_stats(&self, _finished_insert: i32, _cost: bool, reset: bool) {
        if reset {
            self.inner.stats.reset_counters();
        }
    }

    fn check_posting(
        &self,
        posting_id: SizeType,
        _visited: Option<&mut Vec<u8>>,
        _ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        if posting_id < 0 {
            return Err(ErrorCode::KeyOverFlow);
        }
        let Some(posting) = self
            .inner
            .db()
            .get(self.inner.db_key(posting_id), self.inner.io_timeout())?
        else {
            return Err(ErrorCode::KeyNotFound);
        };
        let vec_info_size = self.inner.vec_info_size();
        if posting.is_empty() || posting.len() % vec_info_size != 0 {
            return Err(ErrorCode::PostingSizeError);
        }
        if !posting_contains_head(&posting, posting_id, vec_info_size) {
            return Err(ErrorCode::Fail);
        }
        Ok(())
    }

    fn get_write_posting(
        &self,
        _ws: Option<&mut ExtraWorkSpace>,
        pid: SizeType,
        posting: &mut Vec<u8>,
        write: bool,
    ) -> SptagResult<()> {
        let db_k = self.inner.db_key(pid);
        let timeout = self.inner.io_timeout();
        if write {
            self.inner.db().put(db_k, posting, timeout)?;
            Ok(())
        } else {
            let data = self.inner.db().get(db_k, timeout)?.unwrap_or_default();
            *posting = data;
            Ok(())
        }
    }

    fn checkpoint(&self, prefix: &str) -> SptagResult<()> {
        while !self.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }
        self.inner.async_status.store(0, Ordering::Relaxed);

        let opts = self.inner.parent.options_ref();
        if !prefix.is_empty() && prefix != ":memory:" {
            let dir = Path::new(prefix);
            fs::create_dir_all(dir).map_err(|_| ErrorCode::FailedCreateFile)?;
            let vm_file = dir.join(format!("{}_{}", opts.delete_id_file, self.inner.layer));
            self.inner.version_map.save_to_file(&vm_file)?;
        } else if self.inner.is_distributed_vm {
            self.inner.version_map.save_to_file(Path::new(""))?;
        }

        if !opts.share_db {
            self.inner.db().checkpoint(prefix)?;
        }

        if opts.enable_wal {
            if let Some(wal) = self.inner.wal.read().clone() {
                wal.clear_previous_record()?;
                wal.db().force_compaction();
            }
        }
        Ok(())
    }

    fn checkpoint_heads(&self) -> SptagResult<()> {
        let Some(ref hs_log) = *self.inner.head_sync_log.read() else {
            return Ok(());
        };
        let parent = Arc::clone(&self.inner.parent);
        let save_fn: crate::Core::SPANN::Distributed::HeadSyncInstallFn =
            Arc::new(move |entries, cut, max_v| {
                parent.install_head_snapshot(entries, cut, max_v, false)
            });
        if hs_log.checkpoint_heads(&save_fn) {
            Ok(())
        } else {
            Err(ErrorCode::DiskIOFail)
        }
    }
}
