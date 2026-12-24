use crate::Core::index_ini::IniReader;
use crate::Core::mem_metadata::MemMetadataSet;
use crate::Core::result_iterator::{
    register_iterative_backend, unregister_iterative_backend, IterativeSearchBackend,
    INTERNAL_ITER_ID_PARAM,
};
use crate::Core::Common::labelset::{InvalidIDBehavior, LabelSet};
use crate::Core::Common::workspace::{
    normalize_slice_exact, prepare_query_quantized_target, query_add_point, query_sort_result,
    FilterFn, NodeDistPair, WorkSpace, WorkSpacePool,
};
use crate::Core::Common::compute_distance;
use crate::Core::{
    Dataset, DimensionType, DistCalcMethod, ErrorCode, IQuantizer, IndexAlgoType, MetadataSet,
    QueryResult, ReadMostly, SizeType, SptagResult, VectorElement, VectorIndex, VectorValueType,
    MAX_DIST, MAX_SIZE,
};
use crate::Quantizer::load_quantizer;

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use bytemuck::{Pod, Zeroable};
use diskann::{
    graph::{
        config::{self, IntraBatchCandidates, MaxDegree, PruneKind},
        search::Knn,
        AdjacencyList, DiskANNIndex, IdDistance, InplaceDeleteMethod,
    },
    provider::{DefaultContext, Delete, SetElement},
    utils::VectorRepr,
};
use diskann_providers::model::graph::provider::async_::{
    common::{FullPrecision, NoStore, TableBasedDeletes},
    inmem::{
        CreateFullPrecision, DefaultProviderParameters, FullPrecisionProvider, SetStartPoints,
    },
    SimpleNeighborProviderAsync, TableDeleteProviderAsync,
};
use diskann_vector::distance::Metric;
use parking_lot::{Condvar, Mutex, RwLock};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::future::Future;
use std::io::{BufReader, BufWriter, Read, Write};
use std::num::NonZeroUsize;
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU8, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

const VAMANA_GRAPH_MAGIC: &[u8; 8] = b"SPFVAM01";
const VAMANA_GRAPH_MAGIC_V2: &[u8; 8] = b"SPFVAM02";
const VAMANA_DEFAULT_LOCK_STRIPES: usize = 65536;

/// Sealed adapter mapping `spfresh-core`'s `VectorElement` (`i8`, `u8`, `i16`, `f32`)
/// onto `diskann`'s native SIMD `VectorRepr` (`i8`, `u8`, `f32`).
pub trait VamanaBackendElement: VectorElement {
    type Repr: VectorRepr + Pod + Zeroable + Default + Copy + Send + Sync + 'static;
    const ZERO_COPY: bool;

    fn as_repr_slice<'a>(src: &'a [Self], scratch: &'a mut Vec<Self::Repr>) -> &'a [Self::Repr];
    fn repr_from_f64(val: f64) -> Self::Repr;
}

impl VamanaBackendElement for i8 {
    type Repr = i8;
    const ZERO_COPY: bool = true;

    #[inline(always)]
    fn as_repr_slice<'a>(src: &'a [Self], _scratch: &'a mut Vec<Self::Repr>) -> &'a [Self::Repr] {
        src
    }

    #[inline(always)]
    fn repr_from_f64(val: f64) -> Self::Repr {
        val.round().clamp(-127.0, 127.0) as i8
    }
}

impl VamanaBackendElement for u8 {
    type Repr = u8;
    const ZERO_COPY: bool = true;

    #[inline(always)]
    fn as_repr_slice<'a>(src: &'a [Self], _scratch: &'a mut Vec<Self::Repr>) -> &'a [Self::Repr] {
        src
    }

    #[inline(always)]
    fn repr_from_f64(val: f64) -> Self::Repr {
        val.round().clamp(0.0, 255.0) as u8
    }
}

impl VamanaBackendElement for i16 {
    type Repr = f32;
    const ZERO_COPY: bool = false;

    #[inline]
    fn as_repr_slice<'a>(src: &'a [Self], scratch: &'a mut Vec<Self::Repr>) -> &'a [Self::Repr] {
        scratch.clear();
        scratch.extend(src.iter().map(|&x| x as f32));
        scratch.as_slice()
    }

    #[inline(always)]
    fn repr_from_f64(val: f64) -> Self::Repr {
        val as f32
    }
}

impl VamanaBackendElement for f32 {
    type Repr = f32;
    const ZERO_COPY: bool = true;

    #[inline(always)]
    fn as_repr_slice<'a>(src: &'a [Self], _scratch: &'a mut Vec<Self::Repr>) -> &'a [Self::Repr] {
        src
    }

    #[inline(always)]
    fn repr_from_f64(val: f64) -> Self::Repr {
        val as f32
    }
}

const NOOP_RAW_WAKER_VTABLE: RawWakerVTable = RawWakerVTable::new(
    |_| RawWaker::new(std::ptr::null(), &NOOP_RAW_WAKER_VTABLE),
    |_| {},
    |_| {},
    |_| {},
);

#[inline(always)]
fn noop_waker() -> Waker {
    // SAFETY: All vtable functions are stateless no-ops on a null data pointer.
    unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &NOOP_RAW_WAKER_VTABLE)) }
}

/// Zero-overhead synchronous executor for `DefaultProvider` futures (which complete immediately
/// via `std::future::ready`), with a safe condvar fallback that never conflicts with Tokio/Rayon.
#[inline]
fn poll_sync<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let fast_waker = noop_waker();
    let mut fast_ctx = Context::from_waker(&fast_waker);
    if let Poll::Ready(val) = fut.as_mut().poll(&mut fast_ctx) {
        return val;
    }

    struct ParkNotify {
        notified: Mutex<bool>,
        cv: Condvar,
    }
    impl std::task::Wake for ParkNotify {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            let mut g = self.notified.lock();
            *g = true;
            self.cv.notify_one();
        }
    }

    let notify = Arc::new(ParkNotify {
        notified: Mutex::new(false),
        cv: Condvar::new(),
    });
    let waker = Waker::from(Arc::clone(&notify));
    let mut ctx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(val) = fut.as_mut().poll(&mut ctx) {
            return val;
        }
        let mut g = notify.notified.lock();
        while !*g {
            notify.cv.wait(&mut g);
        }
        *g = false;
    }
}

#[inline]
fn to_diskann_metric(method: DistCalcMethod) -> Metric {
    match method {
        DistCalcMethod::L2 => Metric::L2,
        DistCalcMethod::InnerProduct => Metric::InnerProduct,
        DistCalcMethod::Cosine | DistCalcMethod::Undefined => Metric::Cosine,
    }
}

#[inline]
fn format_dist_method(m: DistCalcMethod) -> &'static str {
    match m {
        DistCalcMethod::L2 => "L2",
        DistCalcMethod::Cosine => "Cosine",
        DistCalcMethod::InnerProduct => "InnerProduct",
        DistCalcMethod::Undefined => "Undefined",
    }
}

#[inline]
fn format_value_type(vt: VectorValueType) -> &'static str {
    match vt {
        VectorValueType::Int8 => "Int8",
        VectorValueType::UInt8 => "UInt8",
        VectorValueType::Int16 => "Int16",
        VectorValueType::Float => "Float",
        VectorValueType::Undefined => "Undefined",
    }
}

fn parse_bool(s: &str) -> Result<bool, ErrorCode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(ErrorCode::FailedParseValue),
    }
}

#[derive(Clone)]
struct VamanaParams {
    graph_filename: String,
    data_points_filename: String,
    delete_data_points_filename: String,
    metadata_file: String,
    metadata_index_file: String,
    quantizer_file: String,

    vamana_max_degree: u32,
    vamana_build_l: u32,
    vamana_alpha: f32,
    vamana_slack: f32,
    vamana_search_l: i32,
    vamana_saturate_after_prune: bool,
    vamana_extra_capacity: SizeType,
    zero_copy_samples: bool,
    vamana_max_check_cap: bool,
    vamana_exact_ip_occlude: bool,
    vamana_striped_locks: bool,
    vamana_compact_load: bool,
    vamana_shuffle_build: bool,
    vamana_two_pass: bool,
    vamana_pass1_alpha: f32,
    vamana_pass1_l: u32,
    vamana_start_points: u32,
    vamana_prefetch_lookahead: u32,
    vamana_reuse_deleted_slots: bool,
    vamana_slot_reuse_cooldown: u32,
    vamana_auto_refine: bool,
    vamana_stabilize_start_point: bool,
    vamana_prune_dead_neighbors: bool,

    delete_percentage_for_refine: f32,
    number_of_threads: i32,
    dist_calc_method: DistCalcMethod,
    max_check: i32,
    hash_table_exp: i32,
    data_block_size: SizeType,
    data_capacity: SizeType,
    meta_record_size: i32,
    max_dist_ratio: f32,
}

impl Default for VamanaParams {
    fn default() -> Self {
        Self {
            graph_filename: "vamana_graph.bin".to_string(),
            data_points_filename: "vectors.bin".to_string(),
            delete_data_points_filename: "deletes.bin".to_string(),
            metadata_file: "metadata.bin".to_string(),
            metadata_index_file: "metadataIndex.bin".to_string(),
            quantizer_file: "quantizer.bin".to_string(),

            vamana_max_degree: 26,
            vamana_build_l: 128,
            vamana_alpha: 1.2,
            vamana_slack: 1.19,
            vamana_search_l: 0, // 0 = auto
            vamana_saturate_after_prune: false,
            vamana_extra_capacity: 0, // 0 = exact N_head capacity; < 0 = auto 12.5% headroom
            zero_copy_samples: true,
            vamana_max_check_cap: true,
            vamana_exact_ip_occlude: false,
            vamana_striped_locks: false,
            vamana_compact_load: false,
            vamana_shuffle_build: false,
            vamana_two_pass: false,
            vamana_pass1_alpha: 1.0,
            vamana_pass1_l: 0, // 0 = use vamana_build_l
            vamana_start_points: 1,
            vamana_prefetch_lookahead: 16,
            vamana_reuse_deleted_slots: true,
            vamana_slot_reuse_cooldown: 256,
            vamana_auto_refine: false,
            vamana_stabilize_start_point: false,
            vamana_prune_dead_neighbors: true,

            delete_percentage_for_refine: 0.4,
            number_of_threads: 4,
            dist_calc_method: DistCalcMethod::Cosine,
            max_check: 8192,
            hash_table_exp: 2,
            data_block_size: 1024 * 1024,
            data_capacity: MAX_SIZE,
            meta_record_size: 10,
            max_dist_ratio: -1.0,
        }
    }
}

const VAMANA_PARAM_KEYS: &[&str] = &[
    "GraphFilePath",
    "VectorFilePath",
    "DeleteVectorFilePath",
    "VamanaMaxDegree",
    "VamanaBuildL",
    "VamanaAlpha",
    "VamanaSlack",
    "VamanaSearchL",
    "VamanaSaturateAfterPrune",
    "VamanaExtraCapacity",
    "ZeroCopySamples",
    "VamanaMaxCheckCap",
    "VamanaExactIpOcclude",
    "VamanaStripedLocks",
    "VamanaCompactLoad",
    "VamanaShuffleBuild",
    "VamanaTwoPass",
    "VamanaPass1Alpha",
    "VamanaPass1L",
    "VamanaStartPoints",
    "VamanaPrefetchLookahead",
    "VamanaReuseDeletedSlots",
    "VamanaSlotReuseCooldown",
    "VamanaAutoRefine",
    "VamanaStabilizeStartPoint",
    "PruneDeadNeighbors",
    "NumberOfThreads",
    "DistCalcMethod",
    "DeletePercentageForRefine",
    "MaxCheck",
    "HashTableExponent",
    "DataBlockSize",
    "DataCapacity",
    "MetaRecordSize",
    "MaxDistRatio",
];

type VamanaProvider<R> =
    FullPrecisionProvider<R, NoStore, TableDeleteProviderAsync, DefaultContext>;

struct VamanaEngine<R: VectorRepr> {
    index: Arc<DiskANNIndex<VamanaProvider<R>>>,
    capacity: usize,
    dim: usize,
    max_slot_degree: usize,
    start_base_id: u32,
    num_start_points: usize,
    start_vectors: Vec<Vec<R>>,
    metric: Metric,
}

impl<R: VectorRepr + Pod + Zeroable + Default + Copy + Send + Sync + 'static> VamanaEngine<R> {
    #[inline(always)]
    fn is_start_id(&self, id: u32) -> bool {
        let base = self.start_base_id as usize;
        let idx = id as usize;
        idx >= base && idx < base + self.num_start_points
    }

    #[inline(always)]
    fn remap_start_nb(
        nb: u32,
        old_start_base: u32,
        num_start_points: usize,
        new_start_base: u32,
    ) -> u32 {
        let old_base = old_start_base as usize;
        let idx = nb as usize;
        if idx >= old_base && idx < old_base + num_start_points {
            new_start_base + (idx - old_base) as u32
        } else {
            nb
        }
    }

    fn build_diskann_config(
        metric: Metric,
        params: &VamanaParams,
        slack_override: Option<f32>,
        alpha_override: Option<f32>,
        l_override: Option<u32>,
        saturate_override: Option<bool>,
    ) -> SptagResult<(config::Config, usize)> {
        let pruned_degree = params.vamana_max_degree.max(4) as usize;
        let raw_slack = slack_override.unwrap_or(params.vamana_slack);
        let slack = if raw_slack.is_finite() && raw_slack >= 1.0 {
            raw_slack
        } else {
            1.19
        };
        let max_deg_val = ((pruned_degree as f32) * slack).floor() as usize;
        let max_deg_val = max_deg_val.max(pruned_degree);
        let raw_l = l_override.unwrap_or(params.vamana_build_l);
        let l_build = (raw_l as usize).max(pruned_degree).max(16);
        let raw_alpha = alpha_override.unwrap_or(params.vamana_alpha);
        let alpha = if raw_alpha.is_finite() && raw_alpha >= 1.0 {
            raw_alpha
        } else {
            1.2
        };
        let saturate = saturate_override.unwrap_or(params.vamana_saturate_after_prune);
        let prune_kind = PruneKind::from_metric_with_exact_ip(metric, params.vamana_exact_ip_occlude);

        let cfg = config::Builder::new_with(
            pruned_degree,
            MaxDegree::new(max_deg_val),
            l_build,
            prune_kind,
            |b| {
                b.alpha(alpha)
                    .saturate_after_prune(saturate)
                    .stabilize_start_point_adjacency(params.vamana_stabilize_start_point)
                    .intra_batch_candidates(IntraBatchCandidates::None);
            },
        )
        .build()
        .map_err(|_| ErrorCode::FailedParseValue)?;

        Ok((cfg, max_deg_val))
    }

    fn create_empty_ex(
        capacity: usize,
        dim: usize,
        metric: Metric,
        params: &VamanaParams,
        mut start_vectors: Vec<Vec<R>>,
        slack_override: Option<f32>,
        alpha_override: Option<f32>,
        l_override: Option<u32>,
        saturate_override: Option<bool>,
    ) -> SptagResult<Self> {
        let capacity = capacity.max(1);
        let dim = dim.max(1);
        if start_vectors.is_empty() {
            start_vectors.push(vec![R::default(); dim]);
        }
        let num_start_points = start_vectors.len();
        let frozen_nz = NonZeroUsize::new(num_start_points).ok_or(ErrorCode::FailedParseValue)?;

        let (cfg, max_deg_val) = Self::build_diskann_config(
            metric,
            params,
            slack_override,
            alpha_override,
            l_override,
            saturate_override,
        )?;

        let provider_params = DefaultProviderParameters {
            max_points: capacity,
            frozen_points: frozen_nz,
            metric,
            dim,
            prefetch_lookahead: Some(params.vamana_prefetch_lookahead as usize),
            prefetch_cache_line_level: None,
            max_degree: max_deg_val as u32,
        };
        let neighbor_provider = if params.vamana_striped_locks {
            SimpleNeighborProviderAsync::new_striped(
                capacity,
                num_start_points,
                max_deg_val as u32,
                1.0,
                VAMANA_DEFAULT_LOCK_STRIPES,
            )
        } else {
            SimpleNeighborProviderAsync::new(capacity, num_start_points, max_deg_val as u32, 1.0)
        };

        let provider = VamanaProvider::<R>::new_empty_with_neighbor_provider(
            provider_params,
            CreateFullPrecision::<R>::new(dim, None),
            NoStore,
            TableBasedDeletes,
            neighbor_provider,
        )
        .map_err(|_| ErrorCode::Fail)?;
        provider.base_vectors.ensure_full_capacity();

        provider
            .set_start_points(start_vectors.iter().map(|v| v.as_slice()))
            .map_err(|_| ErrorCode::Fail)?;

        let thread_hint = NonZeroUsize::new(params.number_of_threads.max(1) as usize);
        let index = Arc::new(DiskANNIndex::new(cfg, provider, thread_hint));

        Ok(Self {
            index,
            capacity,
            dim,
            max_slot_degree: max_deg_val,
            start_base_id: capacity as u32,
            num_start_points,
            start_vectors,
            metric,
        })
    }

    fn create_empty(
        capacity: usize,
        dim: usize,
        metric: Metric,
        params: &VamanaParams,
        start_vectors: Vec<Vec<R>>,
    ) -> SptagResult<Self> {
        Self::create_empty_ex(
            capacity,
            dim,
            metric,
            params,
            start_vectors,
            None,
            None,
            None,
            None,
        )
    }
}

pub(crate) struct VamanaInner<T: VamanaBackendElement> {
    samples: Dataset<T>,
    num_samples_atomic: AtomicI64,
    feature_dim_atomic: AtomicI32,
    deleted_id: LabelSet,
    dropped_adj_id: LabelSet,
    engine: RwLock<Option<Arc<VamanaEngine<T::Repr>>>>,

    params: ReadMostly<VamanaParams>,
    dist_method_atomic: AtomicU8,
    quantizer: ReadMostly<Option<Arc<dyn IQuantizer>>>,
    metadata: ReadMostly<Option<Arc<dyn MetadataSet>>>,
    meta_to_vec: RwLock<Option<Arc<HashMap<Vec<u8>, SizeType>>>>,

    workspace_pool: WorkSpacePool,
    free_slots: Mutex<VecDeque<SizeType>>,
    m_data_add_lock: Mutex<()>,
    m_data_delete_lock: RwLock<()>,
    ready: AtomicBool,
}

impl<T: VamanaBackendElement> VamanaInner<T> {
    fn new() -> Self {
        let default_params = VamanaParams::default();
        let init_dm = default_params.dist_calc_method as u8;
        Self {
            samples: Dataset::new(),
            num_samples_atomic: AtomicI64::new(0),
            feature_dim_atomic: AtomicI32::new(0),
            deleted_id: LabelSet::new(),
            dropped_adj_id: LabelSet::new(),
            engine: RwLock::new(None),
            params: ReadMostly::new(default_params),
            dist_method_atomic: AtomicU8::new(init_dm),
            quantizer: ReadMostly::new(None),
            metadata: ReadMostly::new(None),
            meta_to_vec: RwLock::new(None),
            workspace_pool: WorkSpacePool::new(),
            free_slots: Mutex::new(VecDeque::new()),
            m_data_add_lock: Mutex::new(()),
            m_data_delete_lock: RwLock::new(()),
            ready: AtomicBool::new(false),
        }
    }

    #[inline(always)]
    fn total_rows(&self) -> SizeType {
        let r = self.num_samples_atomic.load(Ordering::Acquire) as SizeType;
        if r > 0 {
            r
        } else {
            self.samples.rows()
        }
    }

    #[inline(always)]
    fn stored_cols(&self) -> DimensionType {
        let c = self.feature_dim_atomic.load(Ordering::Acquire);
        if c > 0 {
            c
        } else {
            self.samples.cols()
        }
    }

    #[inline(always)]
    fn can_use_zero_copy_samples(&self, params: &VamanaParams) -> bool {
        params.zero_copy_samples && T::ZERO_COPY && self.quantizer.read().is_none()
    }

    /// Reads stored row `idx` either from `self.samples` (when populated) or zero-copy
    /// directly from `VamanaEngine`'s 64-byte-aligned `base_vectors` (`ZeroCopySamples=true`).
    #[inline]
    fn with_stored_row<R>(&self, idx: SizeType, f: impl FnOnce(&[T]) -> R) -> Option<R> {
        let total = self.total_rows();
        if idx < 0 || idx >= total {
            return None;
        }
        if self.samples.rows() > idx {
            return self.samples.with_row(idx, f);
        }
        if T::ZERO_COPY {
            let guard = self.engine.read();
            if let Some(eng) = guard.as_ref() {
                let idx_u = idx as usize;
                if idx_u < eng.capacity {
                    // SAFETY: `base_vectors` is pre-allocated to full `eng.capacity` in `create_empty`,
                    // `idx_u < eng.capacity`, and `T::ZERO_COPY` guarantees `T` and `T::Repr` share
                    // identical size, alignment, and Pod bit layout.
                    let repr_slice: &[T::Repr] =
                        unsafe { eng.index.provider().base_vectors.get_vector_sync(idx_u) };
                    let t_slice: &[T] = bytemuck::cast_slice(&repr_slice[..eng.dim]);
                    return Some(f(t_slice));
                }
            }
        }
        None
    }

    fn save_vectors_to_file(&self, path: &Path) -> SptagResult<()> {
        if self.samples.rows() > 0 {
            return self.samples.save_to_file(path);
        }
        let total_rows = self.total_rows();
        let cols = self.stored_cols();
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        #[cfg(not(feature = "large-vid"))]
        writer.write_i32::<LittleEndian>(total_rows)?;
        #[cfg(feature = "large-vid")]
        writer.write_i64::<LittleEndian>(total_rows)?;
        writer.write_i32::<LittleEndian>(cols)?;

        let cols_u = cols.max(0) as usize;
        let zero_row = vec![T::zeroed(); cols_u];
        for r in 0..total_rows {
            if cols_u > 0 {
                let wrote = self
                    .with_stored_row(r, |row| {
                        writer.write_all(bytemuck::cast_slice(&row[..cols_u]))
                    })
                    .unwrap_or_else(|| writer.write_all(bytemuck::cast_slice(&zero_row)));
                wrote.map_err(|_| ErrorCode::DiskIOFail)?;
            }
        }
        writer.flush().map_err(|_| ErrorCode::DiskIOFail)?;
        Ok(())
    }

    #[inline(always)]
    fn fast_dist_method(&self) -> DistCalcMethod {
        match self.dist_method_atomic.load(Ordering::Relaxed) {
            0 => DistCalcMethod::L2,
            1 => DistCalcMethod::Cosine,
            2 => DistCalcMethod::InnerProduct,
            _ => DistCalcMethod::Undefined,
        }
    }

    fn base_value(&self) -> i32 {
        if let Some(q) = self.quantizer.read().as_ref() {
            q.get_base()
        } else {
            T::base_value()
        }
    }

    #[inline]
    fn compute_dist_slices(&self, query_bytes: &[u8], stored_row: &[T]) -> f32 {
        let method = self.fast_dist_method();
        if let Some(q) = self.quantizer.read().as_ref() {
            let stored_bytes: &[u8] = bytemuck::cast_slice(stored_row);
            match method {
                DistCalcMethod::L2 => q.l2_distance(query_bytes, stored_bytes),
                _ => q.cosine_distance(query_bytes, stored_bytes),
            }
        } else {
            let q_slice: &[T] = bytemuck::cast_slice(query_bytes);
            let n = q_slice.len().min(stored_row.len());
            compute_distance(&q_slice[..n], &stored_row[..n], method)
        }
    }

    #[inline]
    fn compute_effective_search_params(&self, requested_k: usize) -> (usize, Option<u32>) {
        let (cfg_l, mc, cap_on) = {
            let p = self.params.read();
            (p.vamana_search_l, p.max_check, p.vamana_max_check_cap)
        };
        let max_cmps = if cap_on && mc > 0 {
            Some(mc as u32)
        } else {
            None
        };
        let search_l = if cfg_l > 0 {
            (cfg_l as usize).max(requested_k).max(1)
        } else if cap_on && mc > 0 {
            (mc as usize / 7)
                .max(requested_k.saturating_add(32))
                .clamp(128, 1792)
                .max(requested_k)
                .max(1)
        } else {
            requested_k
                .saturating_mul(2)
                .clamp(128, 1536)
                .max(requested_k)
                .max(1)
        };
        (search_l, max_cmps)
    }

    fn compute_initial_capacity(n: usize, params: &VamanaParams) -> usize {
        let extra = if params.vamana_extra_capacity > 0 {
            params.vamana_extra_capacity as usize
        } else if params.vamana_extra_capacity == 0 {
            0
        } else if params.vamana_extra_capacity == -2 {
            // Dynamic-mode auto headroom: 6.25% (min 64 slots)
            (n / 16).max(64)
        } else {
            (n / 8).max(4096)
        };
        let max_cap = (params.data_capacity.max(1) as usize).max(n);
        n.saturating_add(extra).min(max_cap).max(n).max(1)
    }

    fn rebuild_free_slots_from_deleted(&self, rows: SizeType) {
        let reuse_on = self.params.read().vamana_reuse_deleted_slots;
        let mut q = self.free_slots.lock();
        q.clear();
        if !reuse_on || rows <= 0 {
            return;
        }
        for idx in 0..rows {
            if self.deleted_id.contains(idx) {
                q.push_back(idx);
            }
        }
    }

    /// Pops a deleted `local_id` slot from the FIFO free list when either:
    /// 1. `free_slots.len() > cooldown` (preserving an ABA grace window for lock-free readers), or
    /// 2. `cur_rows >= engine.capacity` (avoiding expensive `VamanaEngine` reallocation when spare
    ///    headroom is exhausted and at least one deleted slot is available).
    /// Caller must hold `m_data_add_lock`.
    fn try_pop_reusable_slot_unlocked(&self, cur_rows: SizeType) -> Option<SizeType> {
        let (reuse_on, cooldown) = {
            let p = self.params.read();
            (p.vamana_reuse_deleted_slots, p.vamana_slot_reuse_cooldown as usize)
        };
        if !reuse_on || cur_rows <= 0 {
            return None;
        }
        let eng_cap = self
            .engine
            .read()
            .as_ref()
            .map(|e| e.capacity)
            .unwrap_or(0);
        let at_capacity_limit = (cur_rows as usize) >= eng_cap;

        let mut q = self.free_slots.lock();
        while q.len() > cooldown || (at_capacity_limit && !q.is_empty()) {
            let Some(slot) = q.pop_front() else {
                break;
            };
            if slot >= 0 && slot < cur_rows && self.deleted_id.contains(slot) {
                return Some(slot);
            }
        }
        None
    }

    /// Writes `vec_row` into a recycled tombstone `slot` while keeping `provider`'s delete flag set
    /// until `add_index_idx` calls `provider.release(slot) + index.insert(slot)`.
    /// Caller must hold `m_data_add_lock`.
    fn populate_reused_slot_unlocked(&self, slot: SizeType, vec_row: &[T]) -> SptagResult<()> {
        let _del_guard = self.m_data_delete_lock.read();
        let Some(eng) = self.engine.read().clone() else {
            return Err(ErrorCode::EmptyIndex);
        };
        if slot < 0 || (slot as usize) >= eng.capacity || vec_row.len() < eng.dim {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let provider = eng.index.provider();
        let slot_u32 = slot as u32;
        let _ = poll_sync(provider.delete(&DefaultContext, &slot_u32));

        if self.samples.rows() > slot {
            self.samples.set_row(slot, &vec_row[..eng.dim])?;
        } else {
            let mut scratch = Vec::<T::Repr>::new();
            let repr = T::as_repr_slice(&vec_row[..eng.dim], &mut scratch);
            poll_sync(provider.set_element(&DefaultContext, &slot_u32, repr))
                .map_err(|_| ErrorCode::Fail)?;
        }
        let _ = self.dropped_adj_id.reset(slot);
        let _ = self.deleted_id.reset(slot);
        Ok(())
    }

    fn encode_input_vectors(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<(Vec<T>, DimensionType, bool)> {
        let vnum = vector_num as usize;
        let dim = dimension as usize;
        let method = self.params.read().dist_calc_method;

        if let Some(q) = self.quantizer.read().as_ref() {
            let qdim = q.num_subvectors() as usize;
            let raw_elem_bytes = q.reconstruct_size();
            if data.len() == vnum * qdim && T::VALUE_TYPE == VectorValueType::UInt8 {
                let slice: &[T] = bytemuck::cast_slice(data);
                return Ok((slice.to_vec(), qdim as DimensionType, true));
            }
            if data.len() < vnum * raw_elem_bytes {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            let mut encoded_u8 = vec![0u8; vnum * qdim];
            let mut row_buf = vec![0u8; raw_elem_bytes];
            for i in 0..vnum {
                let src = &data[i * raw_elem_bytes..(i + 1) * raw_elem_bytes];
                row_buf.copy_from_slice(src);
                if method == DistCalcMethod::Cosine && !normalized {
                    match q.reconstruct_type() {
                        VectorValueType::Float => {
                            normalize_slice_exact::<f32>(
                                bytemuck::cast_slice_mut(&mut row_buf),
                                q.get_base(),
                            );
                        }
                        VectorValueType::Int8 => {
                            normalize_slice_exact::<i8>(
                                bytemuck::cast_slice_mut(&mut row_buf),
                                q.get_base(),
                            );
                        }
                        VectorValueType::UInt8 => {
                            normalize_slice_exact::<u8>(
                                bytemuck::cast_slice_mut(&mut row_buf),
                                q.get_base(),
                            );
                        }
                        VectorValueType::Int16 => {
                            normalize_slice_exact::<i16>(
                                bytemuck::cast_slice_mut(&mut row_buf),
                                q.get_base(),
                            );
                        }
                        VectorValueType::Undefined => {}
                    }
                }
                q.quantize_vector(&row_buf, &mut encoded_u8[i * qdim..(i + 1) * qdim], false);
            }
            let out_t: Vec<T> = bytemuck::cast_slice(&encoded_u8).to_vec();
            return Ok((out_t, qdim as DimensionType, true));
        }

        let expected_bytes = vnum * dim * std::mem::size_of::<T>();
        if data.len() < expected_bytes {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let mut vecs: Vec<T> = bytemuck::cast_slice(&data[..expected_bytes]).to_vec();
        if method == DistCalcMethod::Cosine && !normalized {
            let base = self.base_value();
            for row in vecs.chunks_exact_mut(dim) {
                normalize_slice_exact::<T>(row, base);
            }
        }
        Ok((vecs, dimension, false))
    }

    /// Computes exact dataset medoid (row closest in squared L2 to the dataset centroid)
    /// to serve as the Vamana frozen start point (`start_id = capacity`).
    fn compute_medoid_repr_from_slice(
        &self,
        flat_rows: &[T],
        count: usize,
        dim: usize,
        num_threads: usize,
    ) -> Vec<T::Repr> {
        if count == 0 || dim == 0 || flat_rows.len() < count * dim {
            return vec![T::Repr::default(); dim.max(1)];
        }

        let compute_centroid_and_medoid = || -> usize {
            let centroid: Vec<f64> = if count >= 4096 && num_threads > 1 {
                (0..count)
                    .into_par_iter()
                    .fold(
                        || (vec![0.0_f64; dim], 0usize),
                        |(mut acc, mut cnt), idx| {
                            if !self.deleted_id.contains(idx as SizeType) {
                                let row = &flat_rows[idx * dim..(idx + 1) * dim];
                                for (a, &v) in acc.iter_mut().zip(row.iter()) {
                                    *a += v.to_f32() as f64;
                                }
                                cnt += 1;
                            }
                            (acc, cnt)
                        },
                    )
                    .reduce(
                        || (vec![0.0_f64; dim], 0usize),
                        |(mut a1, c1), (a2, c2)| {
                            for (x, y) in a1.iter_mut().zip(a2.iter()) {
                                *x += *y;
                            }
                            (a1, c1 + c2)
                        },
                    )
                    .0
            } else {
                let mut acc = vec![0.0_f64; dim];
                for idx in 0..count {
                    if !self.deleted_id.contains(idx as SizeType) {
                        let row = &flat_rows[idx * dim..(idx + 1) * dim];
                        for (a, &v) in acc.iter_mut().zip(row.iter()) {
                            *a += v.to_f32() as f64;
                        }
                    }
                }
                acc
            };

            let live_cnt = (0..count)
                .filter(|&i| !self.deleted_id.contains(i as SizeType))
                .count()
                .max(1) as f64;
            let mean: Vec<f64> = centroid.into_iter().map(|s| s / live_cnt).collect();

            if count >= 4096 && num_threads > 1 {
                (0..count)
                    .into_par_iter()
                    .filter(|&idx| !self.deleted_id.contains(idx as SizeType))
                    .map(|idx| {
                        let row = &flat_rows[idx * dim..(idx + 1) * dim];
                        let d2 = row
                            .iter()
                            .zip(mean.iter())
                            .map(|(&v, &m)| {
                                let diff = (v.to_f32() as f64) - m;
                                diff * diff
                            })
                            .sum::<f64>();
                        (idx, d2)
                    })
                    .reduce(
                        || (0usize, f64::INFINITY),
                        |best, cur| {
                            if cur.1 < best.1 || (cur.1 == best.1 && cur.0 < best.0) {
                                cur
                            } else {
                                best
                            }
                        },
                    )
                    .0
            } else {
                let mut best_idx = 0usize;
                let mut best_d2 = f64::INFINITY;
                for idx in 0..count {
                    if self.deleted_id.contains(idx as SizeType) {
                        continue;
                    }
                    let row = &flat_rows[idx * dim..(idx + 1) * dim];
                    let d2 = row
                        .iter()
                        .zip(mean.iter())
                        .map(|(&v, &m)| {
                            let diff = (v.to_f32() as f64) - m;
                            diff * diff
                        })
                        .sum::<f64>();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
                best_idx
            }
        };

        let medoid_idx = if num_threads > 1 && count >= 4096 {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
            {
                pool.install(compute_centroid_and_medoid)
            } else {
                compute_centroid_and_medoid()
            }
        } else {
            compute_centroid_and_medoid()
        };

        let mut scratch = Vec::new();
        let medoid_row = &flat_rows[medoid_idx * dim..(medoid_idx + 1) * dim];
        T::as_repr_slice(medoid_row, &mut scratch).to_vec()
    }

    /// Deterministically selects `k` diverse medoid start vectors via K-Means++ seeding
    /// followed by 12 parallel Lloyd iterations over up to 65,536 live sample vectors,
    /// snapping each centroid to its nearest distinct live vector.
    /// Falls back to exact `compute_medoid_repr_from_slice` when `k <= 1` (`v4` parity).
    fn compute_start_vectors_from_slice(
        &self,
        flat_rows: &[T],
        count: usize,
        dim: usize,
        num_threads: usize,
        requested_k: u32,
    ) -> Vec<Vec<T::Repr>> {
        if requested_k <= 1 || count == 0 || dim == 0 || flat_rows.len() < count * dim {
            return vec![self.compute_medoid_repr_from_slice(flat_rows, count, dim, num_threads)];
        }

        let live_indices: Vec<usize> = (0..count)
            .filter(|&i| !self.deleted_id.contains(i as SizeType))
            .collect();
        let k_eff = (requested_k as usize).min(live_indices.len()).max(1);
        if k_eff <= 1 {
            return vec![self.compute_medoid_repr_from_slice(flat_rows, count, dim, num_threads)];
        }

        const MAX_SUBSAMPLE: usize = 65_536;
        let mut rng = ChaCha8Rng::seed_from_u64(0x5641_4D5F_5354_5254);
        let sub_indices: Vec<usize> = if live_indices.len() <= MAX_SUBSAMPLE {
            live_indices
        } else {
            let mut perm = live_indices;
            let (chosen, _) = perm.partial_shuffle(&mut rng, MAX_SUBSAMPLE);
            let mut out = chosen.to_vec();
            out.sort_unstable();
            out
        };
        let n_sub = sub_indices.len();
        let k_eff = k_eff.min(n_sub);

        let mut sub_f32 = vec![0.0_f32; n_sub * dim];
        for (si, &orig_idx) in sub_indices.iter().enumerate() {
            let src = &flat_rows[orig_idx * dim..(orig_idx + 1) * dim];
            let dst = &mut sub_f32[si * dim..(si + 1) * dim];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v.to_f32();
            }
        }

        #[inline(always)]
        fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
            let mut acc = 0.0_f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = x - y;
                acc += d * d;
            }
            acc
        }

        let run_kmeans_medoids = move || -> Vec<usize> {
            let mut rng = rng;
            // 1. K-Means++ initialization
            let mut centers = vec![0.0_f32; k_eff * dim];
            let first = rng.gen_range(0..n_sub);
            centers[..dim].copy_from_slice(&sub_f32[first * dim..(first + 1) * dim]);

            let mut min_d2 = vec![f32::INFINITY; n_sub];
            for ci in 1..k_eff {
                let prev_c = &centers[(ci - 1) * dim..ci * dim];
                if n_sub >= 2048 && num_threads > 1 {
                    min_d2
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(si, md)| {
                            let d2 = l2_sq(&sub_f32[si * dim..(si + 1) * dim], prev_c);
                            if d2 < *md {
                                *md = d2;
                            }
                        });
                } else {
                    for (si, md) in min_d2.iter_mut().enumerate() {
                        let d2 = l2_sq(&sub_f32[si * dim..(si + 1) * dim], prev_c);
                        if d2 < *md {
                            *md = d2;
                        }
                    }
                }

                let total_w: f64 = min_d2.iter().map(|&d| (d.max(0.0)) as f64).sum();
                let picked = if total_w > 0.0 && total_w.is_finite() {
                    let target = rng.gen::<f64>() * total_w;
                    let mut acc = 0.0_f64;
                    let mut chosen = n_sub - 1;
                    for (si, &d) in min_d2.iter().enumerate() {
                        acc += (d.max(0.0)) as f64;
                        if acc >= target {
                            chosen = si;
                            break;
                        }
                    }
                    chosen
                } else {
                    rng.gen_range(0..n_sub)
                };
                centers[ci * dim..(ci + 1) * dim]
                    .copy_from_slice(&sub_f32[picked * dim..(picked + 1) * dim]);
            }

            // 2. 12 Lloyd iterations
            let mut assign = vec![0usize; n_sub];
            for _iter in 0..12 {
                if n_sub >= 1024 && num_threads > 1 {
                    assign
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(si, out_c)| {
                            let row = &sub_f32[si * dim..(si + 1) * dim];
                            let mut best_c = 0usize;
                            let mut best_d = f32::INFINITY;
                            for ci in 0..k_eff {
                                let d = l2_sq(row, &centers[ci * dim..(ci + 1) * dim]);
                                if d < best_d {
                                    best_d = d;
                                    best_c = ci;
                                }
                            }
                            *out_c = best_c;
                        });
                } else {
                    for (si, out_c) in assign.iter_mut().enumerate() {
                        let row = &sub_f32[si * dim..(si + 1) * dim];
                        let mut best_c = 0usize;
                        let mut best_d = f32::INFINITY;
                        for ci in 0..k_eff {
                            let d = l2_sq(row, &centers[ci * dim..(ci + 1) * dim]);
                            if d < best_d {
                                best_d = d;
                                best_c = ci;
                            }
                        }
                        *out_c = best_c;
                    }
                }

                let mut sums = vec![0.0_f64; k_eff * dim];
                let mut counts = vec![0usize; k_eff];
                for (si, &ci) in assign.iter().enumerate() {
                    counts[ci] += 1;
                    let row = &sub_f32[si * dim..(si + 1) * dim];
                    let dst = &mut sums[ci * dim..(ci + 1) * dim];
                    for (s, &v) in dst.iter_mut().zip(row.iter()) {
                        *s += v as f64;
                    }
                }
                for ci in 0..k_eff {
                    let dst = &mut centers[ci * dim..(ci + 1) * dim];
                    if counts[ci] > 0 {
                        let inv = 1.0_f64 / (counts[ci] as f64);
                        for (c, &s) in dst.iter_mut().zip(&sums[ci * dim..(ci + 1) * dim]) {
                            *c = (s * inv) as f32;
                        }
                    } else {
                        let pick = rng.gen_range(0..n_sub);
                        dst.copy_from_slice(&sub_f32[pick * dim..(pick + 1) * dim]);
                    }
                }
            }

            // 3. Snap each centroid to its nearest distinct live vector
            let mut chosen_orig = Vec::with_capacity(k_eff);
            let mut used_sub = HashSet::with_capacity(k_eff);
            for ci in 0..k_eff {
                let c_slice = &centers[ci * dim..(ci + 1) * dim];
                let mut best_si = 0usize;
                let mut best_d = f32::INFINITY;
                for si in 0..n_sub {
                    if used_sub.contains(&si) {
                        continue;
                    }
                    let d = l2_sq(&sub_f32[si * dim..(si + 1) * dim], c_slice);
                    if d < best_d {
                        best_d = d;
                        best_si = si;
                    }
                }
                used_sub.insert(best_si);
                chosen_orig.push(sub_indices[best_si]);
            }
            chosen_orig
        };

        let medoid_indices = if num_threads > 1 && n_sub >= 1024 {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
            {
                pool.install(run_kmeans_medoids)
            } else {
                run_kmeans_medoids()
            }
        } else {
            run_kmeans_medoids()
        };

        let mut scratch = Vec::new();
        medoid_indices
            .into_iter()
            .map(|idx| {
                let row = &flat_rows[idx * dim..(idx + 1) * dim];
                T::as_repr_slice(row, &mut scratch).to_vec()
            })
            .collect()
    }

    fn build_vamana_graph_from_slice(
        &self,
        flat_rows: &[T],
        count: usize,
        dim: usize,
    ) -> SptagResult<()> {
        if flat_rows.len() < count * dim {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let p = self.params.read().clone();
        let metric = to_diskann_metric(p.dist_calc_method);
        let num_threads = p.number_of_threads.max(1) as usize;
        let capacity = Self::compute_initial_capacity(count, &p);

        let start_vecs = self.compute_start_vectors_from_slice(
            flat_rows,
            count,
            dim,
            num_threads,
            p.vamana_start_points,
        );
        let pass1_l = if p.vamana_two_pass {
            Some(if p.vamana_pass1_l > 0 {
                p.vamana_pass1_l
            } else {
                p.vamana_build_l
            })
        } else {
            None
        };
        let pass1_alpha = if p.vamana_two_pass {
            Some(p.vamana_pass1_alpha.max(1.0))
        } else {
            None
        };
        let pass1_saturate = if p.vamana_two_pass {
            Some(false)
        } else {
            None
        };

        let mut engine = VamanaEngine::<T::Repr>::create_empty_ex(
            capacity,
            dim,
            metric,
            &p,
            start_vecs,
            None,
            pass1_alpha,
            pass1_l,
            pass1_saturate,
        )?;
        let provider = engine.index.provider();

        // Mark unallocated capacity slots and any pre-deleted slots as deleted before insert.
        for slot in count..capacity {
            let slot_u32 = slot as u32;
            let _ = poll_sync(provider.delete(&DefaultContext, &slot_u32));
        }
        for slot in 0..count {
            if self.deleted_id.contains(slot as SizeType) {
                let slot_u32 = slot as u32;
                let _ = poll_sync(provider.delete(&DefaultContext, &slot_u32));
            }
        }

        let mut order_pass1: Vec<usize> = (0..count)
            .filter(|&idx| !self.deleted_id.contains(idx as SizeType))
            .collect();
        if p.vamana_shuffle_build || p.vamana_two_pass {
            let mut rng = ChaCha8Rng::seed_from_u64(0x5641_4D41_4E41_0001);
            order_pass1.shuffle(&mut rng);
        }

        let build_failed = AtomicBool::new(false);
        let run_pass1 = |index_ref: &DiskANNIndex<VamanaProvider<T::Repr>>| {
            if num_threads > 1 && order_pass1.len() >= 64 {
                order_pass1.par_iter().for_each_init(
                    Vec::<T::Repr>::new,
                    |scratch, &idx| {
                        if build_failed.load(Ordering::Relaxed) {
                            return;
                        }
                        let id_u32 = idx as u32;
                        let row = &flat_rows[idx * dim..(idx + 1) * dim];
                        let repr = T::as_repr_slice(row, scratch);
                        let ok = poll_sync(index_ref.insert(
                            FullPrecision,
                            &DefaultContext,
                            &id_u32,
                            repr,
                        ))
                        .is_ok();
                        if !ok {
                            build_failed.store(true, Ordering::Release);
                        }
                    },
                );
            } else {
                let mut scratch = Vec::<T::Repr>::new();
                for &idx in &order_pass1 {
                    let id_u32 = idx as u32;
                    let row = &flat_rows[idx * dim..(idx + 1) * dim];
                    let repr = T::as_repr_slice(row, &mut scratch);
                    let ok = poll_sync(index_ref.insert(
                        FullPrecision,
                        &DefaultContext,
                        &id_u32,
                        repr,
                    ))
                    .is_ok();
                    if !ok {
                        build_failed.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        };

        let pool_opt = if num_threads > 1 && count >= 64 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .ok()
        } else {
            None
        };

        if let Some(ref pool) = pool_opt {
            pool.install(|| run_pass1(&engine.index));
        } else {
            run_pass1(&engine.index);
        }

        if build_failed.load(Ordering::Acquire) {
            return Err(ErrorCode::Fail);
        }

        // If Two-Pass is active, re-wrap the provider in the Pass-2 Config (`alpha = p.vamana_alpha`,
        // `l_build = p.vamana_build_l`, `saturate_after_prune = p.vamana_saturate_after_prune`) in O(1),
        // then run parallel `refine_node` across a fresh deterministic permutation!
        if p.vamana_two_pass {
            let (cfg_pass2, _) =
                VamanaEngine::<T::Repr>::build_diskann_config(metric, &p, None, None, None, None)?;
            let inner = Arc::into_inner(engine.index).ok_or(ErrorCode::Fail)?;
            let unwrapped_provider = inner.into_provider();
            let thread_hint = NonZeroUsize::new(num_threads);
            engine.index = Arc::new(DiskANNIndex::new(
                cfg_pass2,
                unwrapped_provider,
                thread_hint,
            ));

            let mut order_pass2 = order_pass1.clone();
            let mut rng2 = ChaCha8Rng::seed_from_u64(0x5641_4D41_4E41_0002);
            order_pass2.shuffle(&mut rng2);

            let pass2_l = (p.vamana_build_l as usize)
                .max(p.vamana_max_degree as usize)
                .max(16);
            let pass2_alpha = if p.vamana_alpha.is_finite() && p.vamana_alpha >= 1.0 {
                p.vamana_alpha
            } else {
                1.2
            };
            let pass2_sat = p.vamana_saturate_after_prune;

            let run_pass2 = |index_ref: &DiskANNIndex<VamanaProvider<T::Repr>>| {
                if num_threads > 1 && order_pass2.len() >= 64 {
                    order_pass2.par_iter().for_each_init(
                        Vec::<T::Repr>::new,
                        |scratch, &idx| {
                            if build_failed.load(Ordering::Relaxed) {
                                return;
                            }
                            let id_u32 = idx as u32;
                            let row = &flat_rows[idx * dim..(idx + 1) * dim];
                            let repr = T::as_repr_slice(row, scratch);
                            let ok = poll_sync(index_ref.refine_node(
                                FullPrecision,
                                &DefaultContext,
                                id_u32,
                                repr,
                                pass2_l,
                                pass2_alpha,
                                pass2_sat,
                                true,
                            ))
                            .is_ok();
                            if !ok {
                                build_failed.store(true, Ordering::Release);
                            }
                        },
                    );
                } else {
                    let mut scratch = Vec::<T::Repr>::new();
                    for &idx in &order_pass2 {
                        let id_u32 = idx as u32;
                        let row = &flat_rows[idx * dim..(idx + 1) * dim];
                        let repr = T::as_repr_slice(row, &mut scratch);
                        let ok = poll_sync(index_ref.refine_node(
                            FullPrecision,
                            &DefaultContext,
                            id_u32,
                            repr,
                            pass2_l,
                            pass2_alpha,
                            pass2_sat,
                            true,
                        ))
                        .is_ok();
                        if !ok {
                            build_failed.store(true, Ordering::Release);
                            break;
                        }
                    }
                }
            };

            if let Some(ref pool) = pool_opt {
                pool.install(|| run_pass2(&engine.index));
            } else {
                run_pass2(&engine.index);
            }

            if build_failed.load(Ordering::Acquire) {
                return Err(ErrorCode::Fail);
            }
        }

        // Refine frozen start-point outgoing hubs against the finished graph when multi-start,
        // two-pass, or start-point stabilization is enabled (`add_backedges = false` so live nodes
        // never accumulate virtual IDs).
        if count > 0
            && (engine.num_start_points > 1
                || p.vamana_two_pass
                || p.vamana_stabilize_start_point)
        {
            let hub_l = (p.vamana_build_l as usize)
                .max(p.vamana_max_degree as usize)
                .max(64);
            let hub_alpha = if p.vamana_alpha.is_finite() && p.vamana_alpha >= 1.0 {
                p.vamana_alpha
            } else {
                1.2
            };
            let hub_sat = p.vamana_saturate_after_prune;
            for m in 0..engine.num_start_points {
                let sid = engine.start_base_id + (m as u32);
                let svec = &engine.start_vectors[m];
                poll_sync(engine.index.refine_node(
                    FullPrecision,
                    &DefaultContext,
                    sid,
                    svec.as_slice(),
                    hub_l,
                    hub_alpha,
                    hub_sat,
                    false,
                ))
                .map_err(|_| ErrorCode::Fail)?;
            }
        }

        // Final parallel `prune_range` pass so slack-overflowed nodes (`> R`) are cleanly pruned
        // down to `<= R` (and saturated to `R` when `VamanaSaturateAfterPrune=true`).
        if p.vamana_saturate_after_prune || p.vamana_compact_load || p.vamana_two_pass {
            let prune_nodes = || {
                let chunk = 2048usize;
                let num_chunks = (count + chunk - 1) / chunk;
                if num_threads > 1 && num_chunks > 1 {
                    (0..num_chunks).into_par_iter().for_each(|ci| {
                        if build_failed.load(Ordering::Relaxed) {
                            return;
                        }
                        let s = (ci * chunk) as u32;
                        let e = ((ci + 1) * chunk).min(count) as u32;
                        if poll_sync(engine.index.prune_range(&FullPrecision, &DefaultContext, s..e))
                            .is_err()
                        {
                            build_failed.store(true, Ordering::Release);
                        }
                    });
                } else if count > 0 {
                    if poll_sync(engine.index.prune_range(
                        &FullPrecision,
                        &DefaultContext,
                        0..(count as u32),
                    ))
                    .is_err()
                    {
                        build_failed.store(true, Ordering::Release);
                    }
                }
                let sb = engine.start_base_id;
                let se = sb + (engine.num_start_points as u32);
                if poll_sync(engine.index.prune_range(&FullPrecision, &DefaultContext, sb..se))
                    .is_err()
                {
                    build_failed.store(true, Ordering::Release);
                }
            };

            if let Some(ref pool) = pool_opt {
                pool.install(prune_nodes);
            } else {
                prune_nodes();
            }

            if build_failed.load(Ordering::Acquire) {
                return Err(ErrorCode::Fail);
            }
        }

        *self.engine.write() = Some(Arc::new(engine));
        Ok(())
    }

    /// Grows `VamanaEngine` capacity in-place while preserving all live vectors, delete flags,
    /// start point, and graph adjacency lists (remapping `old_start_id -> new_start_id`).
    /// Caller must hold `m_data_add_lock` and MUST NOT hold `m_data_delete_lock`.
    fn ensure_capacity_unlocked(&self, required_rows: usize, prev_rows: usize) -> SptagResult<()> {
        let need_grow = {
            let guard = self.engine.read();
            match guard.as_ref() {
                Some(eng) => required_rows > eng.capacity,
                None => return Err(ErrorCode::EmptyIndex),
            }
        };
        if !need_grow {
            // Still ensure newly reserved `[prev_rows..required_rows)` remain marked deleted
            // until `add_index_idx` populates and inserts them!
            if let Some(eng) = self.engine.read().as_ref() {
                let provider = eng.index.provider();
                for slot in prev_rows..required_rows {
                    let slot_u32 = slot as u32;
                    let _ = poll_sync(provider.delete(&DefaultContext, &slot_u32));
                }
            }
            return Ok(());
        }

        // Serialize dynamic capacity rebuild against concurrent `add_index_idx`,
        // `delete_index_by_id`, and `reinsert_index_by_id` (which hold `m_data_delete_lock.read()`)
        // so no concurrent graph mutation is ever lost onto a discarded `old_eng`.
        // Lock hierarchy: `m_data_add_lock` (caller) -> `m_data_delete_lock.write()` -> `engine.write()`.
        let _del_write_guard = self.m_data_delete_lock.write();
        let mut write_guard = self.engine.write();
        let Some(old_eng) = write_guard.as_ref().cloned() else {
            return Err(ErrorCode::EmptyIndex);
        };
        if required_rows <= old_eng.capacity {
            let provider = old_eng.index.provider();
            for slot in prev_rows..required_rows {
                let slot_u32 = slot as u32;
                let _ = poll_sync(provider.delete(&DefaultContext, &slot_u32));
            }
            return Ok(());
        }

        let p = self.params.read().clone();
        let max_cap = (p.data_capacity.max(1) as usize).max(required_rows);
        if required_rows > max_cap {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let grown_cap = required_rows
            .max(old_eng.capacity.saturating_add((old_eng.capacity / 4).max(256)))
            .min(max_cap);

        Self::rebuild_engine_with_capacity_locked(
            &self.samples,
            &self.deleted_id,
            &mut write_guard,
            &old_eng,
            &p,
            grown_cap,
            prev_rows,
        )
    }

    fn rebuild_engine_with_capacity_locked(
        samples: &Dataset<T>,
        deleted_id: &LabelSet,
        write_guard: &mut Option<Arc<VamanaEngine<T::Repr>>>,
        old_eng: &Arc<VamanaEngine<T::Repr>>,
        p: &VamanaParams,
        grown_cap: usize,
        prev_rows: usize,
    ) -> SptagResult<()> {
        let dim = old_eng.dim;
        let new_eng = VamanaEngine::<T::Repr>::create_empty(
            grown_cap,
            dim,
            old_eng.metric,
            p,
            old_eng.start_vectors.clone(),
        )?;

        let old_provider = old_eng.index.provider();
        let old_neighbors = old_provider.neighbors();
        let new_provider = new_eng.index.provider();
        let new_neighbors = new_provider.neighbors();
        let old_start_base = old_eng.start_base_id;
        let num_sp = old_eng.num_start_points;
        let new_start_base = new_eng.start_base_id;
        let max_deg = new_eng.max_slot_degree.max(old_eng.max_slot_degree) + 4;

        let mut scratch = Vec::<T::Repr>::new();
        let mut adj = AdjacencyList::with_capacity(max_deg);
        let mut remapped = Vec::<u32>::with_capacity(max_deg);

        // Copy vectors & neighbor lists for `0..prev_rows`
        for idx in 0..prev_rows {
            let id_u32 = idx as u32;
            let set_ok = if samples.rows() > idx as SizeType {
                samples
                    .with_row(idx as SizeType, |row| {
                        let repr = T::as_repr_slice(&row[..dim], &mut scratch);
                        poll_sync(new_provider.set_element(&DefaultContext, &id_u32, repr)).is_ok()
                    })
                    .unwrap_or(false)
            } else if idx < old_eng.capacity {
                let repr_slice: &[T::Repr] =
                    unsafe { old_provider.base_vectors.get_vector_sync(idx) };
                poll_sync(new_provider.set_element(&DefaultContext, &id_u32, &repr_slice[..dim]))
                    .is_ok()
            } else {
                false
            };
            if !set_ok {
                return Err(ErrorCode::Fail);
            }

            let old_was_deleted = idx < old_eng.capacity
                && poll_sync(old_provider.status_by_internal_id(&DefaultContext, id_u32))
                    .map(|st| st.is_deleted())
                    .unwrap_or(false);

            if deleted_id.contains(idx as SizeType) || old_was_deleted {
                // Preserve `Deleted` provider status both for tombstoned slots (`deleted_id`)
                // and for slots reserved by an earlier `add_index_id` / recycled slot whose
                // `add_index_idx` (`provider.release + index.insert`) has not run yet!
                let _ = poll_sync(new_provider.delete(&DefaultContext, &id_u32));
            } else {
                old_neighbors
                    .get_neighbors_sync(idx, &mut adj)
                    .map_err(|_| ErrorCode::Fail)?;
                remapped.clear();
                remapped.extend(adj.iter().map(|&nb| {
                    VamanaEngine::<T::Repr>::remap_start_nb(
                        nb,
                        old_start_base,
                        num_sp,
                        new_start_base,
                    )
                }));
                if remapped.len() > new_eng.max_slot_degree {
                    remapped.truncate(new_eng.max_slot_degree);
                }
                new_neighbors
                    .set_neighbors_sync(idx, &remapped)
                    .map_err(|_| ErrorCode::Fail)?;
            }
        }

        // Copy frozen start-point outgoing neighbor lists (`old_start_base + m -> new_start_base + m`)
        for m in 0..num_sp {
            old_neighbors
                .get_neighbors_sync((old_start_base as usize) + m, &mut adj)
                .map_err(|_| ErrorCode::Fail)?;
            remapped.clear();
            remapped.extend(adj.iter().map(|&nb| {
                VamanaEngine::<T::Repr>::remap_start_nb(nb, old_start_base, num_sp, new_start_base)
            }));
            if remapped.len() > new_eng.max_slot_degree {
                remapped.truncate(new_eng.max_slot_degree);
            }
            new_neighbors
                .set_neighbors_sync((new_start_base as usize) + m, &remapped)
                .map_err(|_| ErrorCode::Fail)?;
        }

        // Mark `[prev_rows..grown_cap)` deleted until `add_index_idx` releases allocated slots
        for slot in prev_rows..grown_cap {
            let slot_u32 = slot as u32;
            let _ = poll_sync(new_provider.delete(&DefaultContext, &slot_u32));
        }

        *write_guard = Some(Arc::new(new_eng));
        Ok(())
    }

    fn build_index_unlocked(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<()> {
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }

        self.ready.store(false, Ordering::Release);
        self.free_slots.lock().clear();
        let p = self.params.read().clone();
        let (block_size, capacity, dist_method) =
            (p.data_block_size, p.data_capacity, p.dist_calc_method);
        self.dist_method_atomic
            .store(dist_method as u8, Ordering::Release);
        let use_zero_copy = self.can_use_zero_copy_samples(&p);

        self.deleted_id.initialize(
            vector_num,
            block_size,
            capacity,
            InvalidIDBehavior::AlwaysContains,
        );
        self.dropped_adj_id.initialize(
            vector_num,
            block_size,
            capacity,
            InvalidIDBehavior::AlwaysNotContains,
        );

        let expected_bytes =
            (vector_num as usize) * (dimension as usize) * std::mem::size_of::<T>();
        if use_zero_copy && (dist_method != DistCalcMethod::Cosine || normalized) {
            if data.len() < expected_bytes {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            if let Ok(borrowed_t) = bytemuck::try_cast_slice::<u8, T>(&data[..expected_bytes]) {
                self.samples.initialize(0, dimension, block_size, 0, None);
                self.num_samples_atomic
                    .store(vector_num as i64, Ordering::Release);
                self.feature_dim_atomic.store(dimension, Ordering::Release);
                self.build_vamana_graph_from_slice(
                    borrowed_t,
                    vector_num as usize,
                    dimension as usize,
                )?;
                self.ready.store(true, Ordering::Release);
                return Ok(());
            }
        }

        let (vecs, stored_dim, _) =
            self.encode_input_vectors(data, vector_num, dimension, normalized)?;
        self.num_samples_atomic
            .store(vector_num as i64, Ordering::Release);
        self.feature_dim_atomic.store(stored_dim, Ordering::Release);

        if use_zero_copy {
            self.samples.initialize(0, stored_dim, block_size, 0, None);
        } else {
            self.samples
                .initialize(vector_num, stored_dim, block_size, capacity, Some(&vecs));
        }
        self.build_vamana_graph_from_slice(&vecs, vector_num as usize, stored_dim as usize)?;

        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    fn rent_ws(&self, batch: usize, filter: Option<FilterFn>, max_check: i32) -> Box<WorkSpace> {
        let (cfg_mc, hash_exp) = {
            let p = self.params.read();
            (p.max_check, p.hash_table_exp)
        };
        let init_mc = cfg_mc.max(16);
        let effective_mc = if max_check > 0 { max_check } else { cfg_mc }.max(16);
        self.workspace_pool
            .rent(init_mc, hash_exp, effective_mc, batch.max(1), filter)
    }

    fn populate_metadata(&self, query: &mut QueryResult, limit: usize) {
        if !query.with_meta {
            return;
        }
        let Some(meta) = self.metadata.read().clone() else {
            return;
        };
        let n = limit.min(query.results.len());
        for item in &mut query.results[..n] {
            if item.vid >= 0 {
                item.meta = meta.get_metadata(item.vid).unwrap_or_default();
            } else {
                item.meta.clear();
            }
        }
    }

    fn build_meta_mapping_unlocked(&self, check_deleted: bool) {
        let Some(meta) = self.metadata.read().clone() else {
            return;
        };
        let cnt = meta.count();
        let mut map = HashMap::with_capacity(cnt.max(0) as usize);
        for i in 0..cnt {
            if check_deleted && self.deleted_id.contains(i) {
                continue;
            }
            if let Some(bytes) = meta.get_metadata(i) {
                if let Some(old_id) = map.insert(bytes, i) {
                    let _ = self.deleted_id.insert(old_id);
                    if let Some(eng) = self.engine.read().as_ref() {
                        let old_u32 = old_id as u32;
                        let _ = poll_sync(eng.index.provider().delete(&DefaultContext, &old_u32));
                    }
                }
            }
        }
        *self.meta_to_vec.write() = Some(Arc::new(map));
    }

    fn update_meta_mapping_unlocked(&self, meta_bytes: Vec<u8>, vid: SizeType) {
        let mut guard = self.meta_to_vec.write();
        let map_arc = guard.get_or_insert_with(|| Arc::new(HashMap::new()));
        let map_mut = Arc::make_mut(map_arc);
        if let Some(old_id) = map_mut.insert(meta_bytes, vid) {
            if old_id != vid {
                let _ = self.deleted_id.insert(old_id);
                if let Some(eng) = self.engine.read().as_ref() {
                    let old_u32 = old_id as u32;
                    let _ = poll_sync(eng.index.provider().delete(&DefaultContext, &old_u32));
                }
            }
        }
    }

    fn compute_refine_plan(&self) -> (SizeType, Vec<SizeType>, Vec<SizeType>) {
        let total = self.total_rows();
        let mut indices = Vec::with_capacity(total.max(0) as usize);
        let mut reverse = vec![-1 as SizeType; total.max(0) as usize];
        let mut new_r: SizeType = 0;
        for i in 0..total {
            if !self.deleted_id.contains(i) {
                indices.push(i);
                reverse[i as usize] = new_r;
                new_r += 1;
            } else {
                reverse[i as usize] = -1;
            }
        }
        (new_r, indices, reverse)
    }

    /// Fast native `DiskANNIndex::search` path used for standard unfiltered queries.
    fn search_fast(&self, query: &mut QueryResult) -> SptagResult<()> {
        let result_num = query.result_num;
        for slot in query.results.iter_mut().take(result_num) {
            slot.vid = -1;
            slot.dist = MAX_DIST;
        }
        if result_num == 0 {
            return Ok(());
        }

        let Some(eng) = self.engine.read().clone() else {
            return Err(ErrorCode::EmptyIndex);
        };
        let dim = eng.dim;
        let expected_bytes = dim * std::mem::size_of::<T>();
        if query.target.len() < expected_bytes {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        let q_slice_t: &[T] = bytemuck::cast_slice(&query.target[..expected_bytes]);
        let mut q_scratch = Vec::<T::Repr>::new();
        let q_repr = T::as_repr_slice(&q_slice_t[..dim], &mut q_scratch);

        let (search_l, max_cmps) = self.compute_effective_search_params(result_num);
        let knn = match Knn::new(result_num, search_l, None) {
            Ok(k) => k.with_max_cmps(max_cmps),
            Err(_) => return Err(ErrorCode::FailedParseValue),
        };

        const STACK_K: usize = 512;
        let mut stack_ids = [u32::MAX; STACK_K];
        let mut stack_dists = [MAX_DIST; STACK_K];
        let mut heap_ids: Vec<u32> = Vec::new();
        let mut heap_dists: Vec<f32> = Vec::new();
        let (out_ids, out_dists): (&mut [u32], &mut [f32]) = if result_num <= STACK_K {
            (&mut stack_ids[..result_num], &mut stack_dists[..result_num])
        } else {
            heap_ids = vec![u32::MAX; result_num];
            heap_dists = vec![MAX_DIST; result_num];
            (heap_ids.as_mut_slice(), heap_dists.as_mut_slice())
        };
        let stats = {
            let mut out_buf = IdDistance::new(out_ids, out_dists);
            poll_sync(eng.index.search(
                knn,
                &FullPrecision,
                &DefaultContext,
                q_repr,
                &mut out_buf,
            ))
            .map_err(|_| ErrorCode::Fail)?
        };
        let (out_ids, out_dists): (&[u32], &[f32]) = if result_num <= STACK_K {
            (&stack_ids[..result_num], &stack_dists[..result_num])
        } else {
            (heap_ids.as_slice(), heap_dists.as_slice())
        };
        query.visited_nodes = stats.cmps.min(i32::MAX as u32) as i32;

        let found = (stats.result_count as usize)
            .min(result_num)
            .min(query.results.len());
        let total_samples = self.total_rows();
        let method = self.fast_dist_method();
        let ip_off = if method == DistCalcMethod::InnerProduct {
            let b = self.base_value() as i64;
            (b * b) as f32
        } else {
            0.0
        };
        let max_dist_ratio = self.params.read().max_dist_ratio;

        let mut valid_count = 0usize;
        for i in 0..found {
            let vid = out_ids[i] as SizeType;
            if vid < 0 || vid >= total_samples {
                continue;
            }
            let dist = match method {
                DistCalcMethod::L2 => out_dists[i],
                DistCalcMethod::InnerProduct => ip_off + out_dists[i],
                DistCalcMethod::Cosine | DistCalcMethod::Undefined => self
                    .with_stored_row(vid, |row| {
                        compute_distance(&q_slice_t[..dim], &row[..dim], method)
                    })
                    .unwrap_or(out_dists[i]),
            };
            query.results[valid_count].vid = vid;
            query.results[valid_count].dist = dist;
            valid_count += 1;
        }

        // Re-sort when `Cosine` exact distance or identical distances require deterministic `(dist, vid)` tie-breaking
        query.results[..valid_count].sort_by(|a, b| {
            a.dist
                .total_cmp(&b.dist)
                .then_with(|| a.vid.cmp(&b.vid))
        });

        if max_dist_ratio > 0.0 && valid_count > 0 {
            let best = query.results[0].dist;
            let limit = best * max_dist_ratio;
            if limit > 0.1 {
                for slot in &mut query.results[..valid_count] {
                    if slot.dist > limit {
                        slot.vid = -1;
                        slot.dist = MAX_DIST;
                    }
                }
            }
        }

        Ok(())
    }

    /// Stateful / filtered / `search_deleted` / quantized graph traversal over `SimpleNeighborProviderAsync`.
    fn search_iterative_internal(
        &self,
        query: &mut QueryResult,
        space: &mut WorkSpace,
        is_first: bool,
        batch: usize,
        search_deleted: bool,
        borrowed_filter: Option<&dyn Fn(&[u8]) -> bool>,
    ) -> usize {
        let Some(eng) = self.engine.read().clone() else {
            return 0;
        };

        if let Some(q) = self.quantizer.read().as_ref() {
            prepare_query_quantized_target(query, q);
        }

        let eval_bytes: Vec<u8> = query
            .quantized_target
            .as_ref()
            .cloned()
            .unwrap_or_else(|| query.target.clone());

        let check_deleted = self.deleted_id.count() > 0 && !search_deleted;
        let skip_dropped_dead =
            check_deleted && self.params.read().vamana_prune_dead_neighbors;
        let filter_arc = space.filter_func.clone();
        let has_any_filter = borrowed_filter.is_some() || filter_arc.is_some();
        let meta_opt = if has_any_filter {
            self.metadata.read().clone()
        } else {
            None
        };

        let passes_filter = |vid: SizeType| -> bool {
            if let Some(bf) = borrowed_filter {
                let bytes = meta_opt
                    .as_ref()
                    .and_then(|m| m.get_metadata(vid))
                    .unwrap_or_default();
                if !bf(&bytes) {
                    return false;
                }
            }
            if let Some(f) = &filter_arc {
                let bytes = meta_opt
                    .as_ref()
                    .and_then(|m| m.get_metadata(vid))
                    .unwrap_or_default();
                if !f(&bytes) {
                    return false;
                }
            }
            true
        };

        let is_live = |vid: SizeType| -> bool {
            if check_deleted {
                !self.deleted_id.contains(vid)
            } else {
                true
            }
        };

        let dist_fn =
            |stored_row: &[T]| -> f32 { self.compute_dist_slices(&eval_bytes, stored_row) };

        let neighbors_provider = eng.index.provider().neighbors();
        let total_samples = self.total_rows();
        let start_base = eng.start_base_id as usize;
        let num_sp = eng.num_start_points;
        let mut adj = AdjacencyList::with_capacity(64);
        let use_provider_rows = self.samples.rows() == 0 && T::ZERO_COPY;
        let base_vecs = &eng.index.provider().base_vectors;
        let eng_dim = eng.dim;
        let eng_cap = eng.capacity;

        let enqueue_node = |space: &mut WorkSpace, vid: SizeType| {
            if vid < 0
                || vid >= total_samples
                || (skip_dropped_dead && self.dropped_adj_id.contains(vid))
                || space.check_and_set(vid)
            {
                return;
            }
            let d_opt = if use_provider_rows {
                let idx_u = vid as usize;
                if idx_u < eng_cap {
                    let repr_slice: &[T::Repr] = unsafe { base_vecs.get_vector_sync(idx_u) };
                    let t_slice: &[T] = bytemuck::cast_slice(&repr_slice[..eng_dim]);
                    Some(dist_fn(t_slice))
                } else {
                    None
                }
            } else {
                self.samples.with_row(vid, &dist_fn)
            };
            if let Some(d) = d_opt {
                space.number_of_checked_leaves += 1;
                let _ = space.results.insert(d);
                space.ng_queue.insert(NodeDistPair::new(vid, d));
            }
        };

        if is_first && total_samples > 0 {
            for m in 0..num_sp {
                let sid = start_base + m;
                if neighbors_provider.get_neighbors_sync(sid, &mut adj).is_ok() {
                    for &nb in adj.iter() {
                        if !eng.is_start_id(nb) {
                            enqueue_node(space, nb as SizeType);
                        }
                    }
                }
            }
            if space.ng_queue.empty() {
                enqueue_node(space, 0);
            }
        }

        let mut count = 0usize;
        while let Some(gnode) = space.ng_queue.pop() {
            let tmp_node = gnode.node;
            if tmp_node < 0 || tmp_node >= total_samples {
                continue;
            }

            if is_live(tmp_node) {
                if passes_filter(tmp_node) {
                    query_add_point(query, tmp_node, gnode.distance);
                    count += 1;
                }
                if space.number_of_checked_leaves > space.max_check {
                    space.relaxed_mono = true;
                }
            }

            if neighbors_provider
                .get_neighbors_sync(tmp_node as usize, &mut adj)
                .is_ok()
            {
                for &nb in adj.iter() {
                    if eng.is_start_id(nb) {
                        let mut start_adj = AdjacencyList::with_capacity(64);
                        if neighbors_provider
                            .get_neighbors_sync(nb as usize, &mut start_adj)
                            .is_ok()
                        {
                            for &snb in start_adj.iter() {
                                if !eng.is_start_id(snb) {
                                    enqueue_node(space, snb as SizeType);
                                }
                            }
                        }
                    } else {
                        enqueue_node(space, nb as SizeType);
                    }
                }
            }

            if count >= batch || space.number_of_checked_leaves > space.max_check * 4 {
                break;
            }
        }

        query_sort_result(query);
        count
    }

    fn write_config_ini(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let p = self.params.read().clone();
        if self.metadata.read().is_some() {
            writeln!(writer, "[MetaData]")?;
            writeln!(writer, "MetaDataFilePath={}", p.metadata_file)?;
            writeln!(writer, "MetaDataIndexPath={}", p.metadata_index_file)?;
            if self.meta_to_vec.read().is_some() {
                writeln!(writer, "MetaDataToVectorIndex=true")?;
            }
            writeln!(writer)?;
        }
        if let Some(q) = self.quantizer.read().as_ref() {
            writeln!(writer, "[Quantizer]")?;
            writeln!(writer, "QuantizerFilePath={}", p.quantizer_file)?;
            let qt_str = match q.quantizer_type() {
                crate::Core::QuantizerType::PQQuantizer => "PQQuantizer",
                crate::Core::QuantizerType::OPQQuantizer => "OPQQuantizer",
                crate::Core::QuantizerType::RaBitQQuantizer => "RaBitQQuantizer",
                _ => "None",
            };
            writeln!(writer, "QuantizerType={qt_str}")?;
            writeln!(writer)?;
        }
        writeln!(writer, "[Index]")?;
        writeln!(writer, "IndexAlgoType=Vamana")?;
        writeln!(writer, "ValueType={}", format_value_type(T::VALUE_TYPE))?;
        for &key in VAMANA_PARAM_KEYS {
            writeln!(writer, "{}={}", key, self.get_param_str(key))?;
        }
        writeln!(writer)?;
        Ok(())
    }

    fn save_graph_to_file(&self, path: &Path) -> SptagResult<()> {
        let Some(eng) = self.engine.read().clone() else {
            return Err(ErrorCode::EmptyIndex);
        };
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);

        let num_samples = self.total_rows().max(0) as u64;
        let dim = eng.dim as u32;
        let saved_start_base = eng.start_base_id;
        let num_sp = eng.num_start_points;
        let repr_elem_bytes = std::mem::size_of::<T::Repr>() as u32;

        if num_sp == 1 {
            // Preserve exact SPFVAM01 binary layout for single-start-point builds (`v4` parity).
            w.write_all(VAMANA_GRAPH_MAGIC)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u64::<LittleEndian>(num_samples)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(dim)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(saved_start_base)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(repr_elem_bytes)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        } else {
            w.write_all(VAMANA_GRAPH_MAGIC_V2)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u64::<LittleEndian>(num_samples)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(dim)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(saved_start_base)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(num_sp as u32)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            w.write_u32::<LittleEndian>(repr_elem_bytes)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }

        for m in 0..num_sp {
            let start_bytes: &[u8] = bytemuck::cast_slice(&eng.start_vectors[m]);
            w.write_all(start_bytes)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }

        let neighbors = eng.index.provider().neighbors();
        let mut adj = AdjacencyList::with_capacity(64);

        // Frozen start-point outgoing edges (`num_sp` lists)
        for m in 0..num_sp {
            neighbors
                .get_neighbors_sync((saved_start_base as usize) + m, &mut adj)
                .map_err(|_| ErrorCode::Fail)?;
            w.write_u32::<LittleEndian>(adj.len() as u32)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            for &nb in adj.iter() {
                w.write_u32::<LittleEndian>(nb)
                    .map_err(|_| ErrorCode::DiskIOFail)?;
            }
        }

        // Per-node outgoing edges for `0..num_samples`
        for idx in 0..(num_samples as usize) {
            if self.deleted_id.contains(idx as SizeType) {
                w.write_u32::<LittleEndian>(0)
                    .map_err(|_| ErrorCode::DiskIOFail)?;
            } else {
                neighbors
                    .get_neighbors_sync(idx, &mut adj)
                    .map_err(|_| ErrorCode::Fail)?;
                w.write_u32::<LittleEndian>(adj.len() as u32)
                    .map_err(|_| ErrorCode::DiskIOFail)?;
                for &nb in adj.iter() {
                    w.write_u32::<LittleEndian>(nb)
                        .map_err(|_| ErrorCode::DiskIOFail)?;
                }
            }
        }

        w.flush().map_err(|_| ErrorCode::DiskIOFail)?;
        Ok(())
    }

    fn load_graph_from_file(
        &self,
        path: &Path,
        mut streamed_vectors: Option<&mut dyn Read>,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        let is_v2 = if &magic == VAMANA_GRAPH_MAGIC {
            false
        } else if &magic == VAMANA_GRAPH_MAGIC_V2 {
            true
        } else {
            return Err(ErrorCode::FailedParseValue);
        };

        let num_samples = r
            .read_u64::<LittleEndian>()
            .map_err(|_| ErrorCode::DiskIOFail)? as usize;
        let dim = r
            .read_u32::<LittleEndian>()
            .map_err(|_| ErrorCode::DiskIOFail)? as usize;
        let saved_start_base = r
            .read_u32::<LittleEndian>()
            .map_err(|_| ErrorCode::DiskIOFail)?;
        let num_sp = if is_v2 {
            r.read_u32::<LittleEndian>()
                .map_err(|_| ErrorCode::DiskIOFail)? as usize
        } else {
            1usize
        };
        let repr_elem_bytes = r
            .read_u32::<LittleEndian>()
            .map_err(|_| ErrorCode::DiskIOFail)? as usize;

        if num_sp == 0
            || num_samples != self.total_rows().max(0) as usize
            || dim != self.stored_cols().max(0) as usize
            || repr_elem_bytes != std::mem::size_of::<T::Repr>()
        {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        let mut start_vecs = Vec::with_capacity(num_sp);
        for _ in 0..num_sp {
            let mut sv = vec![T::Repr::default(); dim];
            r.read_exact(bytemuck::cast_slice_mut(&mut sv))
                .map_err(|_| ErrorCode::DiskIOFail)?;
            start_vecs.push(sv);
        }

        let p = self.params.read().clone();
        let metric = to_diskann_metric(p.dist_calc_method);
        let capacity = Self::compute_initial_capacity(num_samples, &p);
        // When `VamanaCompactLoad=true` and static Serving (`VamanaExtraCapacity=0`), allocate
        // exact `slack = 1.0` (`max_degree = pruned_degree`), eliminating unused build slack slots!
        let slack_override = if p.vamana_compact_load && p.vamana_extra_capacity == 0 {
            Some(1.0)
        } else {
            None
        };
        let engine = VamanaEngine::<T::Repr>::create_empty_ex(
            capacity,
            dim,
            metric,
            &p,
            start_vecs,
            slack_override,
            None,
            None,
            None,
        )?;
        let provider = engine.index.provider();
        let neighbors = provider.neighbors();
        let max_slot_deg = engine.max_slot_degree;
        let new_start_base = engine.start_base_id;

        // Load frozen start-point outgoing edges (remapping `saved_start_base + m -> new_start_base + m`)
        let mut edge_buf = Vec::<u32>::with_capacity(max_slot_deg.max(64));
        for m in 0..num_sp {
            let start_deg = r
                .read_u32::<LittleEndian>()
                .map_err(|_| ErrorCode::DiskIOFail)? as usize;
            edge_buf.clear();
            for _ in 0..start_deg {
                let nb = r
                    .read_u32::<LittleEndian>()
                    .map_err(|_| ErrorCode::DiskIOFail)?;
                edge_buf.push(VamanaEngine::<T::Repr>::remap_start_nb(
                    nb,
                    saved_start_base,
                    num_sp,
                    new_start_base,
                ));
            }
            if edge_buf.len() > max_slot_deg {
                edge_buf.truncate(max_slot_deg);
            }
            neighbors
                .set_neighbors_sync((new_start_base as usize) + m, &edge_buf)
                .map_err(|_| ErrorCode::Fail)?;
        }

        // Populate `base_vectors`, delete flags, and outgoing edges for `0..num_samples`
        let mut scratch = Vec::<T::Repr>::new();
        let mut stream_row = vec![T::zeroed(); if streamed_vectors.is_some() { dim } else { 0 }];
        for idx in 0..num_samples {
            let id_u32 = idx as u32;
            let deg = r
                .read_u32::<LittleEndian>()
                .map_err(|_| ErrorCode::DiskIOFail)? as usize;
            edge_buf.clear();
            for _ in 0..deg {
                let nb = r
                    .read_u32::<LittleEndian>()
                    .map_err(|_| ErrorCode::DiskIOFail)?;
                edge_buf.push(VamanaEngine::<T::Repr>::remap_start_nb(
                    nb,
                    saved_start_base,
                    num_sp,
                    new_start_base,
                ));
            }
            if edge_buf.len() > max_slot_deg {
                edge_buf.truncate(max_slot_deg);
            }

            let ok = if let Some(vec_r) = streamed_vectors.as_deref_mut() {
                vec_r
                    .read_exact(bytemuck::cast_slice_mut(&mut stream_row))
                    .map_err(|_| ErrorCode::DiskIOFail)?;
                let repr = T::as_repr_slice(&stream_row, &mut scratch);
                poll_sync(provider.set_element(&DefaultContext, &id_u32, repr)).is_ok()
            } else {
                self.samples
                    .with_row(idx as SizeType, |row| {
                        let repr = T::as_repr_slice(&row[..dim], &mut scratch);
                        poll_sync(provider.set_element(&DefaultContext, &id_u32, repr)).is_ok()
                    })
                    .unwrap_or(false)
            };
            if !ok {
                return Err(ErrorCode::Fail);
            }

            if self.deleted_id.contains(idx as SizeType) {
                let _ = poll_sync(provider.delete(&DefaultContext, &id_u32));
            } else if !edge_buf.is_empty() {
                neighbors
                    .set_neighbors_sync(idx, &edge_buf)
                    .map_err(|_| ErrorCode::Fail)?;
            }
        }

        for slot in num_samples..capacity {
            let slot_u32 = slot as u32;
            let _ = poll_sync(provider.delete(&DefaultContext, &slot_u32));
        }

        *self.engine.write() = Some(Arc::new(engine));
        Ok(())
    }

    fn get_param_str(&self, param: &str) -> String {
        let p = self.params.read();
        match param.trim().to_ascii_lowercase().as_str() {
            "graphfilepath" => p.graph_filename.clone(),
            "vectorfilepath" => p.data_points_filename.clone(),
            "deletevectorfilepath" => p.delete_data_points_filename.clone(),
            "metadatafilepath" => p.metadata_file.clone(),
            "metadataindexpath" => p.metadata_index_file.clone(),
            "quantizerfilepath" => p.quantizer_file.clone(),
            "vamanamaxdegree" | "pruneddegree" => p.vamana_max_degree.to_string(),
            "vamanabuildl" | "lbuild" => p.vamana_build_l.to_string(),
            "vamanaalpha" => p.vamana_alpha.to_string(),
            "vamanaslack" => p.vamana_slack.to_string(),
            "vamanasearchl" | "searchvamanal" => p.vamana_search_l.to_string(),
            "vamanasaturateafterprune" => p.vamana_saturate_after_prune.to_string(),
            "vamanaextracapacity" => p.vamana_extra_capacity.to_string(),
            "zerocopysamples" => p.zero_copy_samples.to_string(),
            "vamanamaxcheckcap" => p.vamana_max_check_cap.to_string(),
            "vamanaexactipocclude" => p.vamana_exact_ip_occlude.to_string(),
            "vamanastripedlocks" => p.vamana_striped_locks.to_string(),
            "vamanacompactload" => p.vamana_compact_load.to_string(),
            "vamanashufflebuild" => p.vamana_shuffle_build.to_string(),
            "vamanatwopass" => p.vamana_two_pass.to_string(),
            "vamanapass1alpha" => p.vamana_pass1_alpha.to_string(),
            "vamanapass1l" => p.vamana_pass1_l.to_string(),
            "vamanastartpoints" => p.vamana_start_points.to_string(),
            "vamanaprefetchlookahead" => p.vamana_prefetch_lookahead.to_string(),
            "vamanareusedeletedslots" => p.vamana_reuse_deleted_slots.to_string(),
            "vamanaslotreusecooldown" => p.vamana_slot_reuse_cooldown.to_string(),
            "vamanaautorefine" => p.vamana_auto_refine.to_string(),
            "vamanastabilizestartpoint" => p.vamana_stabilize_start_point.to_string(),
            "prunedeadneighbors" | "vamanaprunedeadneighbors" => {
                p.vamana_prune_dead_neighbors.to_string()
            }
            "numberofthreads" => p.number_of_threads.to_string(),
            "distcalcmethod" => format_dist_method(p.dist_calc_method).to_string(),
            "deletepercentageforrefine" => p.delete_percentage_for_refine.to_string(),
            "maxcheck" => p.max_check.to_string(),
            "hashtableexponent" => p.hash_table_exp.to_string(),
            "datablocksize" => p.data_block_size.to_string(),
            "datacapacity" => p.data_capacity.to_string(),
            "metarecordsize" => p.meta_record_size.to_string(),
            "maxdistratio" => p.max_dist_ratio.to_string(),
            "indexalgotype" => "Vamana".to_string(),
            "valuetype" => format_value_type(T::VALUE_TYPE).to_string(),
            _ => String::new(),
        }
    }

    fn set_param_str(&self, param: &str, value: &str) -> SptagResult<()> {
        let v = value.trim();
        match param.trim().to_ascii_lowercase().as_str() {
            "graphfilepath" => self.params.update(|p| p.graph_filename = v.to_string()),
            "vectorfilepath" => self
                .params
                .update(|p| p.data_points_filename = v.to_string()),
            "deletevectorfilepath" => self
                .params
                .update(|p| p.delete_data_points_filename = v.to_string()),
            "metadatafilepath" => self.params.update(|p| p.metadata_file = v.to_string()),
            "metadataindexpath" => self
                .params
                .update(|p| p.metadata_index_file = v.to_string()),
            "quantizerfilepath" => self.params.update(|p| p.quantizer_file = v.to_string()),
            "vamanamaxdegree" | "pruneddegree" => {
                let x: u32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_max_degree = x.max(4));
            }
            "vamanabuildl" | "lbuild" => {
                let x: u32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_build_l = x.max(8));
            }
            "vamanaalpha" => {
                let x: f32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_alpha = x.max(1.0));
            }
            "vamanaslack" => {
                let x: f32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_slack = x.max(1.0));
            }
            "vamanasearchl" | "searchvamanal" => {
                let x: i32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_search_l = x.max(0));
            }
            "vamanasaturateafterprune" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_saturate_after_prune = b);
            }
            "vamanaextracapacity" => {
                let x: SizeType = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_extra_capacity = x.max(-2));
            }
            "zerocopysamples" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.zero_copy_samples = b);
            }
            "vamanamaxcheckcap" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_max_check_cap = b);
            }
            "vamanaexactipocclude" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_exact_ip_occlude = b);
            }
            "vamanastripedlocks" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_striped_locks = b);
            }
            "vamanacompactload" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_compact_load = b);
            }
            "vamanashufflebuild" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_shuffle_build = b);
            }
            "vamanatwopass" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_two_pass = b);
            }
            "vamanapass1alpha" => {
                let x: f32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_pass1_alpha = x.max(1.0));
            }
            "vamanapass1l" => {
                let x: u32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_pass1_l = x);
            }
            "vamanastartpoints" => {
                let x: u32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_start_points = x.clamp(1, 1024));
            }
            "vamanaprefetchlookahead" => {
                let x: u32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params
                    .update(|p| p.vamana_prefetch_lookahead = x.min(256));
            }
            "vamanareusedeletedslots" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_reuse_deleted_slots = b);
                if !b {
                    self.free_slots.lock().clear();
                }
            }
            "vamanaslotreusecooldown" => {
                let x: u32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.vamana_slot_reuse_cooldown = x);
            }
            "vamanaautorefine" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_auto_refine = b);
            }
            "prunedeadneighbors" | "vamanaprunedeadneighbors" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_prune_dead_neighbors = b);
            }
            "vamanastabilizestartpoint" | "stabilizestartpointadjacency" => {
                let b = parse_bool(v)?;
                self.params.update(|p| p.vamana_stabilize_start_point = b);
            }
            "__dynamicmodedefaults" | "vamanadynamicmode" => {
                if parse_bool(v)? {
                    self.params.update(|p| {
                        p.vamana_compact_load = false;
                        p.vamana_striped_locks = true;
                        if p.vamana_slack < 1.19 {
                            p.vamana_slack = 1.19;
                        }
                        if p.vamana_extra_capacity == 0 {
                            p.vamana_extra_capacity = -2;
                        }
                    });
                }
            }
            "numberofthreads" => {
                let x: i32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.number_of_threads = x.max(1));
            }
            "distcalcmethod" => {
                let dm = DistCalcMethod::from_str(v).map_err(|_| ErrorCode::FailedParseValue)?;
                self.dist_method_atomic.store(dm as u8, Ordering::Release);
                self.params.update(|p| p.dist_calc_method = dm);
            }
            "deletepercentageforrefine" => {
                let x: f32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.delete_percentage_for_refine = x);
            }
            "maxcheck" => {
                let x: i32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.max_check = x);
            }
            "hashtableexponent" => {
                let x: i32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.hash_table_exp = x);
            }
            "datablocksize" => {
                let x: SizeType = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.data_block_size = x);
            }
            "datacapacity" => {
                let x: SizeType = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.data_capacity = x);
            }
            "metarecordsize" => {
                let x: i32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.meta_record_size = x);
            }
            "maxdistratio" => {
                let x: f32 = v.parse().map_err(|_| ErrorCode::FailedParseValue)?;
                self.params.update(|p| p.max_dist_ratio = x);
            }
            // Accept shared `[BuildHead]` BKT keys (such as `CEF`, `NeighborhoodSize`, `TPTNumber`,
            // `RebuildThreadNum`, `UseLegacyBKTRebuild`, `AddCountForRebuild`, `ParallelBKTBuild`)
            // as harmless no-ops so existing INI templates and MT scripts work seamlessly!
            _ => {}
        }
        Ok(())
    }
}

impl<T: VamanaBackendElement> IterativeSearchBackend for VamanaInner<T> {
    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn rent_workspace(
        &self,
        batch: usize,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Box<WorkSpace> {
        self.rent_ws(batch, filter, max_check)
    }

    fn return_workspace(&self, ws: Box<WorkSpace>) {
        self.workspace_pool.release(ws);
    }

    fn search_iterative_next(
        &self,
        query: &mut QueryResult,
        ws: &mut WorkSpace,
        batch: usize,
        is_first: bool,
        search_deleted: bool,
    ) -> SptagResult<usize> {
        if !self.ready.load(Ordering::Acquire) {
            return Err(ErrorCode::EmptyIndex);
        }
        if is_first {
            ws.reset_result(ws.max_check, batch);
        }
        let count = self.search_iterative_internal(query, ws, is_first, batch, search_deleted, None);
        self.populate_metadata(query, count);
        Ok(count)
    }
}

/// In-memory Vamana graph head index (`IndexAlgoType::Vamana`) backed by `diskann::graph::DiskANNIndex`.
pub struct VamanaIndex<T: VamanaBackendElement> {
    inner: Arc<VamanaInner<T>>,
    iter_id: u64,
}

impl<T: VamanaBackendElement> Clone for VamanaIndex<T> {
    fn clone(&self) -> Self {
        let weak: std::sync::Weak<dyn IterativeSearchBackend> =
            Arc::downgrade(&(self.inner.clone() as Arc<dyn IterativeSearchBackend>));
        let iter_id = register_iterative_backend(weak);
        Self {
            inner: self.inner.clone(),
            iter_id,
        }
    }
}

impl<T: VamanaBackendElement> Drop for VamanaIndex<T> {
    fn drop(&mut self) {
        unregister_iterative_backend(self.iter_id);
    }
}

impl<T: VamanaBackendElement> Default for VamanaIndex<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: VamanaBackendElement> VamanaIndex<T> {
    pub fn new() -> Self {
        let inner = Arc::new(VamanaInner::<T>::new());
        let weak: std::sync::Weak<dyn IterativeSearchBackend> =
            Arc::downgrade(&(inner.clone() as Arc<dyn IterativeSearchBackend>));
        let iter_id = register_iterative_backend(weak);
        Self { inner, iter_id }
    }

    pub fn is_ready(&self) -> bool {
        self.inner.ready.load(Ordering::Acquire)
    }

    pub fn refine_index_typed(&self, old_to_new: Option<&mut Vec<SizeType>>) -> SptagResult<Self> {
        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();

        let (new_r, indices, reverse_indices) = self.inner.compute_refine_plan();
        if new_r == 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        if let Some(out_map) = old_to_new {
            *out_map = reverse_indices;
        }

        let refined = Self::new();
        let src_params = self.inner.params.read().clone();
        refined
            .inner
            .dist_method_atomic
            .store(src_params.dist_calc_method as u8, Ordering::Release);
        refined.inner.params.store(src_params);
        refined
            .inner
            .quantizer
            .store(self.inner.quantizer.read().clone());

        let dim = self.inner.stored_cols();
        let p_ref = refined.inner.params.read().clone();
        let (block_size, capacity) = (p_ref.data_block_size, p_ref.data_capacity);
        let dim_u = dim.max(0) as usize;
        let mut flat_samples = vec![T::zeroed(); (new_r as usize) * dim_u];
        for (new_idx, &old_idx) in indices.iter().enumerate() {
            self.inner.with_stored_row(old_idx, |row| {
                flat_samples[new_idx * dim_u..(new_idx + 1) * dim_u].copy_from_slice(&row[..dim_u]);
            });
        }
        refined
            .inner
            .num_samples_atomic
            .store(new_r as i64, Ordering::Release);
        refined.inner.feature_dim_atomic.store(dim, Ordering::Release);
        if !refined.inner.can_use_zero_copy_samples(&p_ref) {
            refined
                .inner
                .samples
                .initialize(new_r, dim, block_size, capacity, Some(&flat_samples));
        }
        refined.inner.deleted_id.initialize(
            new_r,
            block_size,
            capacity,
            InvalidIDBehavior::AlwaysContains,
        );
        refined.inner.dropped_adj_id.initialize(
            new_r,
            block_size,
            capacity,
            InvalidIDBehavior::AlwaysNotContains,
        );

        if let Some(meta) = self.inner.metadata.read().as_ref() {
            let new_meta = MemMetadataSet::refine_from(meta.as_ref(), &indices);
            refined.inner.metadata.store(Some(Arc::new(new_meta)));
            if self.inner.meta_to_vec.read().is_some() {
                refined.inner.build_meta_mapping_unlocked(false);
            }
        }

        refined
            .inner
            .build_vamana_graph_from_slice(&flat_samples, new_r as usize, dim_u)?;
        refined.inner.ready.store(true, Ordering::Release);
        Ok(refined)
    }

    pub fn load_index_from_folder(folder: &Path) -> SptagResult<Self> {
        Self::load_index_from_folder_with_overrides(folder, &[])
    }

    pub fn load_index_from_folder_with_overrides(
        folder: &Path,
        overrides: &[(&str, &str)],
    ) -> SptagResult<Self> {
        let ini_path = folder.join("indexloader.ini");
        let ini = IniReader::load_from_file(&ini_path)?;

        let idx = Self::new();
        if ini.does_section_exist("MetaData") {
            if let Some(mf) = ini.get_parameter("MetaData", "MetaDataFilePath") {
                idx.inner
                    .params
                    .update(|p| p.metadata_file = mf.to_string());
            }
            if let Some(mif) = ini.get_parameter("MetaData", "MetaDataIndexPath") {
                idx.inner
                    .params
                    .update(|p| p.metadata_index_file = mif.to_string());
            }
        }
        if ini.does_section_exist("Quantizer") {
            if let Some(qf) = ini.get_parameter("Quantizer", "QuantizerFilePath") {
                idx.inner
                    .params
                    .update(|p| p.quantizer_file = qf.to_string());
            }
        }

        for (k, v) in ini.section_parameters("Index") {
            idx.inner.set_param_str(k, v)?;
        }
        for &(k, v) in overrides {
            idx.inner.set_param_str(k, v)?;
        }

        let p = idx.inner.params.read().clone();
        idx.inner
            .dist_method_atomic
            .store(p.dist_calc_method as u8, Ordering::Release);

        let vec_path = folder.join(&p.data_points_filename);
        let graph_path = folder.join(&p.graph_filename);
        let del_path = folder.join(&p.delete_data_points_filename);

        let stream_zero_copy =
            !ini.does_section_exist("Quantizer") && T::ZERO_COPY && p.zero_copy_samples;

        let loaded_rows = if stream_zero_copy {
            let file = File::open(&vec_path).map_err(|_| ErrorCode::FailedOpenFile)?;
            let mut vec_reader = BufReader::with_capacity(4 << 20, file);
            #[cfg(not(feature = "large-vid"))]
            let rows = vec_reader
                .read_i32::<LittleEndian>()
                .map_err(|_| ErrorCode::DiskIOFail)?;
            #[cfg(feature = "large-vid")]
            let rows = vec_reader
                .read_i64::<LittleEndian>()
                .map_err(|_| ErrorCode::DiskIOFail)?;
            let cols = vec_reader
                .read_i32::<LittleEndian>()
                .map_err(|_| ErrorCode::DiskIOFail)?;
            if rows < 0 || cols <= 0 {
                return Err(ErrorCode::FailedParseValue);
            }
            idx.inner
                .num_samples_atomic
                .store(rows as i64, Ordering::Release);
            idx.inner.feature_dim_atomic.store(cols, Ordering::Release);

            if del_path.exists() {
                idx.inner.deleted_id.load_from_file(
                    &del_path,
                    p.data_block_size,
                    p.data_capacity,
                    InvalidIDBehavior::AlwaysContains,
                )?;
            } else {
                let alt_del = folder.join("deleteid.bin");
                if alt_del.exists() {
                    idx.inner.deleted_id.load_from_file(
                        &alt_del,
                        p.data_block_size,
                        p.data_capacity,
                        InvalidIDBehavior::AlwaysContains,
                    )?;
                } else {
                    idx.inner.deleted_id.initialize(
                        rows,
                        p.data_block_size,
                        p.data_capacity,
                        InvalidIDBehavior::AlwaysContains,
                    );
                }
            }
            if rows != idx.inner.deleted_id.rows() {
                return Err(ErrorCode::FailedParseValue);
            }
            idx.inner
                .load_graph_from_file(&graph_path, Some(&mut vec_reader))?;
            rows
        } else {
            idx.inner
                .samples
                .load_from_file(&vec_path, p.data_block_size, p.data_capacity)?;
            let rows = idx.inner.samples.rows();
            let cols = idx.inner.samples.cols();
            idx.inner
                .num_samples_atomic
                .store(rows as i64, Ordering::Release);
            idx.inner.feature_dim_atomic.store(cols, Ordering::Release);

            if del_path.exists() {
                idx.inner.deleted_id.load_from_file(
                    &del_path,
                    p.data_block_size,
                    p.data_capacity,
                    InvalidIDBehavior::AlwaysContains,
                )?;
            } else {
                let alt_del = folder.join("deleteid.bin");
                if alt_del.exists() {
                    idx.inner.deleted_id.load_from_file(
                        &alt_del,
                        p.data_block_size,
                        p.data_capacity,
                        InvalidIDBehavior::AlwaysContains,
                    )?;
                } else {
                    idx.inner.deleted_id.initialize(
                        rows,
                        p.data_block_size,
                        p.data_capacity,
                        InvalidIDBehavior::AlwaysContains,
                    );
                }
            }
            if rows != idx.inner.deleted_id.rows() {
                return Err(ErrorCode::FailedParseValue);
            }
            idx.inner.load_graph_from_file(&graph_path, None)?;
            rows
        };
        idx.inner.dropped_adj_id.initialize(
            loaded_rows,
            p.data_block_size,
            p.data_capacity,
            InvalidIDBehavior::AlwaysNotContains,
        );
        if idx.inner.deleted_id.count() > 0 {
            if let Some(eng) = idx.inner.engine.read().clone() {
                let np = eng.index.provider().neighbors();
                let mut tmp_adj = AdjacencyList::with_capacity(64);
                for i in 0..loaded_rows {
                    if idx.inner.deleted_id.contains(i)
                        && np.get_neighbors_sync(i as usize, &mut tmp_adj).is_ok()
                        && tmp_adj.is_empty()
                    {
                        let _ = idx.inner.dropped_adj_id.insert(i);
                    }
                }
            }
        }
        idx.inner.rebuild_free_slots_from_deleted(loaded_rows);

        if ini.does_section_exist("MetaData") {
            let meta_path = folder.join(&p.metadata_file);
            let meta_idx_path = folder.join(&p.metadata_index_file);
            let mem_meta = MemMetadataSet::load_from_files(&meta_path, &meta_idx_path)?;
            idx.inner.metadata.store(Some(Arc::new(mem_meta)));
            if ini
                .get_parameter("MetaData", "MetaDataToVectorIndex")
                .is_some_and(|v| v.eq_ignore_ascii_case("true"))
            {
                idx.inner.build_meta_mapping_unlocked(true);
            }
        }

        if ini.does_section_exist("Quantizer") {
            let q_path = folder.join(&p.quantizer_file);
            let q_file = File::open(&q_path).map_err(|_| ErrorCode::FailedOpenFile)?;
            let mut q_reader = BufReader::new(q_file);
            if let Some(q) = load_quantizer(&mut q_reader)? {
                idx.set_quantizer(Some(q));
            }
        }

        idx.inner.ready.store(true, Ordering::Release);
        Ok(idx)
    }

    /// Ensures dynamic-mode invariants (`VamanaCompactLoad=false`, `VamanaStripedLocks=true`,
    /// `VamanaSlack >= 1.19`, and non-zero initial headroom) are active. If an already-loaded
    /// engine was allocated with compact `slack=1.0` (`max_slot_degree <= vamana_max_degree`)
    /// or zero headroom with no free slots, upgrades the engine container in-place.
    pub fn prepare_for_dynamic_updates_typed(&self) -> SptagResult<()> {
        self.inner.set_param_str("VamanaDynamicMode", "true")?;
        if !self.is_ready() {
            return Ok(());
        }
        let cur_rows = self.inner.total_rows().max(0) as usize;
        let need_upgrade = {
            let p = self.inner.params.read();
            let guard = self.inner.engine.read();
            if let Some(eng) = guard.as_ref() {
                let pruned_deg = p.vamana_max_degree.max(4) as usize;
                let compact_deg = eng.max_slot_degree <= pruned_deg;
                let zero_headroom = eng.capacity <= cur_rows && self.inner.free_slots.lock().is_empty();
                compact_deg || zero_headroom
            } else {
                false
            }
        };
        if !need_upgrade {
            return Ok(());
        }

        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();
        let cur_rows = self.inner.total_rows().max(0) as usize;
        let p = self.inner.params.read().clone();
        let mut write_guard = self.inner.engine.write();
        let Some(old_eng) = write_guard.as_ref().cloned() else {
            return Ok(());
        };
        let pruned_deg = p.vamana_max_degree.max(4) as usize;
        let compact_deg = old_eng.max_slot_degree <= pruned_deg;
        let zero_headroom = old_eng.capacity <= cur_rows && self.inner.free_slots.lock().is_empty();
        if !compact_deg && !zero_headroom {
            return Ok(());
        }
        let target_cap = VamanaInner::<T>::compute_initial_capacity(cur_rows, &p).max(old_eng.capacity);
        VamanaInner::<T>::rebuild_engine_with_capacity_locked(
            &self.inner.samples,
            &self.inner.deleted_id,
            &mut write_guard,
            &old_eng,
            &p,
            target_cap,
            cur_rows,
        )
    }
}

impl<T: VamanaBackendElement> VectorIndex for VamanaIndex<T> {
    fn build_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<()> {
        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();
        self.inner
            .build_index_unlocked(data, vector_num, dimension, normalized)
    }

    fn add_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<()> {
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }

        let (begin, end) = {
            let _add_guard = self.inner.m_data_add_lock.lock();

            let begin = self.inner.total_rows();
            let end = begin + vector_num;

            if begin == 0 {
                let _del_guard = self.inner.m_data_delete_lock.write();
                if let Some(meta_in) = metadata {
                    let mem_meta = MemMetadataSet::new();
                    mem_meta.add_batch(meta_in.as_ref());
                    self.inner.metadata.store(Some(Arc::new(mem_meta)));
                }
                self.inner
                    .build_index_unlocked(data, vector_num, dimension, normalized)?;
                if with_meta_index && self.inner.metadata.read().is_some() {
                    self.inner.build_meta_mapping_unlocked(false);
                }
                return Ok(());
            }

            let (vecs, stored_dim, _) = self
                .inner
                .encode_input_vectors(data, vector_num, dimension, normalized)?;
            if stored_dim != self.inner.stored_cols() {
                return Err(ErrorCode::DimensionSizeMismatch);
            }

            if vector_num == 1 && metadata.is_none() && self.inner.metadata.read().is_none() {
                let reused_opt = {
                    let _del_guard = self.inner.m_data_delete_lock.read();
                    self.inner.try_pop_reusable_slot_unlocked(begin)
                };
                if let Some(reused_slot) = reused_opt {
                    let dim_u = stored_dim.max(0) as usize;
                    self.inner
                        .populate_reused_slot_unlocked(reused_slot, &vecs[..dim_u])?;
                    (reused_slot, reused_slot + 1)
                } else {
                    let capacity = self.inner.params.read().data_capacity;
                    if begin > capacity - vector_num {
                        return Err(ErrorCode::MemoryOverFlow);
                    }
                    let using_samples = self.inner.samples.rows() > 0;
                    if using_samples {
                        self.inner.samples.add_batch(vector_num, Some(&vecs))?;
                    }
                    self.inner.deleted_id.add_batch(vector_num)?;
                    self.inner.dropped_adj_id.add_batch(vector_num)?;
                    self.inner
                        .ensure_capacity_unlocked(end as usize, begin as usize)?;
                    if !using_samples {
                        let Some(eng) = self.inner.engine.read().clone() else {
                            return Err(ErrorCode::EmptyIndex);
                        };
                        let provider = eng.index.provider();
                        let dim_u = eng.dim;
                        let mut scratch = Vec::<T::Repr>::new();
                        for offset in 0..(vector_num as usize) {
                            let node_u32 = (begin as usize + offset) as u32;
                            let row = &vecs[offset * dim_u..(offset + 1) * dim_u];
                            let repr = T::as_repr_slice(row, &mut scratch);
                            poll_sync(provider.set_element(&DefaultContext, &node_u32, repr))
                                .map_err(|_| ErrorCode::Fail)?;
                        }
                    }
                    self.inner
                        .num_samples_atomic
                        .store(end as i64, Ordering::Release);
                    (begin, end)
                }
            } else {
                let capacity = self.inner.params.read().data_capacity;
                if begin > capacity - vector_num {
                    return Err(ErrorCode::MemoryOverFlow);
                }

                let using_samples = self.inner.samples.rows() > 0;
                if using_samples {
                    self.inner.samples.add_batch(vector_num, Some(&vecs))?;
                }
                self.inner.deleted_id.add_batch(vector_num)?;
                self.inner.dropped_adj_id.add_batch(vector_num)?;
                self.inner
                    .ensure_capacity_unlocked(end as usize, begin as usize)?;
                if !using_samples {
                    let Some(eng) = self.inner.engine.read().clone() else {
                        return Err(ErrorCode::EmptyIndex);
                    };
                    let provider = eng.index.provider();
                    let dim_u = eng.dim;
                    let mut scratch = Vec::<T::Repr>::new();
                    for offset in 0..(vector_num as usize) {
                        let node_u32 = (begin as usize + offset) as u32;
                        let row = &vecs[offset * dim_u..(offset + 1) * dim_u];
                        let repr = T::as_repr_slice(row, &mut scratch);
                        poll_sync(provider.set_element(&DefaultContext, &node_u32, repr))
                            .map_err(|_| ErrorCode::Fail)?;
                    }
                }
                self.inner
                    .num_samples_atomic
                    .store(end as i64, Ordering::Release);

                let current_meta = self.inner.metadata.read().clone();
                if let Some(cur_meta) = current_meta {
                    if let Some(meta_in) = metadata {
                        cur_meta.add_batch(meta_in.as_ref());
                        if with_meta_index && self.inner.meta_to_vec.read().is_none() {
                            self.inner.build_meta_mapping_unlocked(true);
                        } else if self.inner.meta_to_vec.read().is_some() {
                            for i in begin..end {
                                if let Some(mbytes) = cur_meta.get_metadata(i) {
                                    self.inner.update_meta_mapping_unlocked(mbytes, i);
                                }
                            }
                        }
                    } else {
                        for _ in begin..end {
                            cur_meta.add(&[]);
                        }
                    }
                } else if let Some(meta_in) = metadata {
                    let mem_meta = MemMetadataSet::new();
                    for _ in 0..begin {
                        mem_meta.add(&[]);
                    }
                    mem_meta.add_batch(meta_in.as_ref());
                    let arc_meta: Arc<dyn MetadataSet> = Arc::new(mem_meta);
                    self.inner.metadata.store(Some(arc_meta));
                    if with_meta_index {
                        self.inner.build_meta_mapping_unlocked(true);
                    }
                }

                (begin, end)
            }
        };

        self.add_index_idx(begin, end)
    }

    fn add_index_id(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
    ) -> SptagResult<(SizeType, SizeType)> {
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }
        let _add_guard = self.inner.m_data_add_lock.lock();
        let begin = self.inner.total_rows();
        if begin == 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        let (vecs, stored_dim, _) = self
            .inner
            .encode_input_vectors(data, vector_num, dimension, true)?;
        if stored_dim != self.inner.stored_cols() {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        if vector_num == 1 {
            if let Some(reused_slot) = self.inner.try_pop_reusable_slot_unlocked(begin) {
                let dim_u = stored_dim.max(0) as usize;
                self.inner
                    .populate_reused_slot_unlocked(reused_slot, &vecs[..dim_u])?;
                return Ok((reused_slot, reused_slot + 1));
            }
        }
        let capacity = self.inner.params.read().data_capacity;
        if begin > capacity - vector_num {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let end = begin + vector_num;
        let using_samples = self.inner.samples.rows() > 0;
        if using_samples {
            self.inner.samples.add_batch(vector_num, Some(&vecs))?;
        }
        self.inner.deleted_id.add_batch(vector_num)?;
        self.inner.dropped_adj_id.add_batch(vector_num)?;
        self.inner
            .ensure_capacity_unlocked(end as usize, begin as usize)?;
        if !using_samples {
            let Some(eng) = self.inner.engine.read().clone() else {
                return Err(ErrorCode::EmptyIndex);
            };
            let provider = eng.index.provider();
            let dim_u = eng.dim;
            let mut scratch = Vec::<T::Repr>::new();
            for offset in 0..(vector_num as usize) {
                let node_u32 = (begin as usize + offset) as u32;
                let row = &vecs[offset * dim_u..(offset + 1) * dim_u];
                let repr = T::as_repr_slice(row, &mut scratch);
                poll_sync(provider.set_element(&DefaultContext, &node_u32, repr))
                    .map_err(|_| ErrorCode::Fail)?;
            }
        }
        self.inner
            .num_samples_atomic
            .store(end as i64, Ordering::Release);
        Ok((begin, end))
    }

    fn add_index_idx(&self, begin: SizeType, end: SizeType) -> SptagResult<()> {
        if begin < 0 || end <= begin {
            return Ok(());
        }
        let _del_guard = self.inner.m_data_delete_lock.read();
        let Some(eng) = self.inner.engine.read().clone() else {
            return Err(ErrorCode::EmptyIndex);
        };
        let provider = eng.index.provider();
        let dim = eng.dim;
        let using_samples = self.inner.samples.rows() > 0;
        let mut scratch = Vec::<T::Repr>::new();
        let mut repr_copy = vec![T::Repr::default(); if using_samples { 0 } else { dim }];

        for node in begin..end {
            if self.inner.deleted_id.contains(node) {
                continue;
            }
            let node_u32 = node as u32;
            let ok = if using_samples {
                self.inner
                    .samples
                    .with_row(node, |row| {
                        let repr = T::as_repr_slice(&row[..dim], &mut scratch);
                        if poll_sync(provider.set_element(&DefaultContext, &node_u32, repr))
                            .is_err()
                        {
                            return false;
                        }
                        if poll_sync(provider.release(&DefaultContext, node_u32)).is_err() {
                            return false;
                        }
                        poll_sync(eng.index.insert(
                            FullPrecision,
                            &DefaultContext,
                            &node_u32,
                            repr,
                        ))
                        .is_ok()
                    })
                    .unwrap_or(false)
            } else if (node as usize) < eng.capacity {
                let stored: &[T::Repr] =
                    unsafe { provider.base_vectors.get_vector_sync(node as usize) };
                repr_copy.copy_from_slice(&stored[..dim]);
                if poll_sync(provider.release(&DefaultContext, node_u32)).is_err() {
                    false
                } else {
                    poll_sync(eng.index.insert(
                        FullPrecision,
                        &DefaultContext,
                        &node_u32,
                        &repr_copy,
                    ))
                    .is_ok()
                }
            } else {
                false
            };
            if !ok {
                return Err(ErrorCode::Fail);
            }
        }
        Ok(())
    }

    fn delete_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        let _del_guard = self.inner.m_data_delete_lock.read();
        if !self.inner.deleted_id.insert(id) {
            return Err(ErrorCode::VectorNotFound);
        }
        let prune_dead = self.inner.params.read().vamana_prune_dead_neighbors;
        if let Some(eng) = self.inner.engine.read().clone() {
            if (id as usize) < eng.capacity {
                let id_u32 = id as u32;
                let repaired = if prune_dead {
                    poll_sync(eng.index.inplace_delete(
                        FullPrecision,
                        &DefaultContext,
                        &id_u32,
                        4,
                        InplaceDeleteMethod::VisitedAndTopK {
                            k_value: 24,
                            l_value: 48,
                        },
                    ))
                    .is_ok()
                        || poll_sync(eng.index.inplace_delete(
                            FullPrecision,
                            &DefaultContext,
                            &id_u32,
                            3,
                            InplaceDeleteMethod::TwoHopAndOneHop,
                        ))
                        .is_ok()
                } else {
                    poll_sync(eng.index.inplace_delete(
                        FullPrecision,
                        &DefaultContext,
                        &id_u32,
                        3,
                        InplaceDeleteMethod::TwoHopAndOneHop,
                    ))
                    .is_ok()
                };
                if repaired {
                    let _ = self.inner.dropped_adj_id.insert(id);
                } else {
                    let _ = poll_sync(eng.index.provider().delete(&DefaultContext, &id_u32));
                }
            }
        }
        if self.inner.params.read().vamana_reuse_deleted_slots {
            self.inner.free_slots.lock().push_back(id);
        }
        Ok(())
    }

    fn reset_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        let _del_guard = self.inner.m_data_delete_lock.read();
        let _ = self.inner.dropped_adj_id.reset(id);
        if !self.inner.deleted_id.reset(id) {
            return Err(ErrorCode::VectorNotFound);
        }
        self.inner.free_slots.lock().retain(|&s| s != id);
        if let Some(eng) = self.inner.engine.read().clone() {
            if (id as usize) < eng.capacity {
                let id_u32 = id as u32;
                let provider = eng.index.provider();
                let dim = eng.dim;
                let ok = if self.inner.samples.rows() > id {
                    let mut scratch = Vec::<T::Repr>::new();
                    self.inner
                        .samples
                        .with_row(id, |row| {
                            let repr = T::as_repr_slice(&row[..dim], &mut scratch);
                            if poll_sync(provider.set_element(&DefaultContext, &id_u32, repr))
                                .is_err()
                            {
                                return false;
                            }
                            if poll_sync(provider.release(&DefaultContext, id_u32)).is_err() {
                                return false;
                            }
                            poll_sync(eng.index.insert(
                                FullPrecision,
                                &DefaultContext,
                                &id_u32,
                                repr,
                            ))
                            .is_ok()
                        })
                        .unwrap_or(false)
                } else {
                    let stored: &[T::Repr] =
                        unsafe { provider.base_vectors.get_vector_sync(id as usize) };
                    let repr_copy = stored[..dim].to_vec();
                    if poll_sync(provider.release(&DefaultContext, id_u32)).is_err() {
                        false
                    } else {
                        poll_sync(eng.index.insert(
                            FullPrecision,
                            &DefaultContext,
                            &id_u32,
                            &repr_copy,
                        ))
                        .is_ok()
                    }
                };
                if !ok {
                    return Err(ErrorCode::Fail);
                }
            }
        }
        Ok(())
    }

    fn delete_index_by_vectors(&self, vectors: &[u8], vector_num: SizeType) -> SptagResult<()> {
        if vector_num <= 0 {
            return Ok(());
        }
        let dim = self.get_feature_dim().max(1) as usize;
        let stride = if let Some(q) = self.inner.quantizer.read().as_ref() {
            if vectors.len() >= (vector_num as usize) * q.reconstruct_size() {
                q.reconstruct_size()
            } else {
                dim * std::mem::size_of::<T>()
            }
        } else {
            dim * std::mem::size_of::<T>()
        };
        if vectors.len() < (vector_num as usize) * stride {
            return Err(ErrorCode::LackOfInputs);
        }
        let k = (self.inner.params.read().vamana_build_l as usize).max(16);
        for i in 0..(vector_num as usize) {
            let slice = &vectors[i * stride..(i + 1) * stride];
            let mut qr = QueryResult::new(slice, k, false);
            self.search_index(&mut qr, false)?;
            for item in &qr.results {
                if item.vid >= 0 && item.dist < 1e-6 {
                    let _ = self.delete_index_by_id(item.vid);
                }
            }
        }
        Ok(())
    }

    fn search_index(&self, query: &mut QueryResult, search_deleted: bool) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        if !search_deleted && self.inner.quantizer.read().is_none() {
            self.inner.search_fast(query)?;
            let n = query.result_num;
            self.inner.populate_metadata(query, n);
            return Ok(());
        }

        let n = query.result_num;
        for slot in query.results.iter_mut().take(n) {
            slot.vid = -1;
            slot.dist = MAX_DIST;
        }
        let mut ws = self.inner.rent_ws(n.max(1), None, 0);
        ws.reset_result(ws.max_check, n.max(1));
        self.inner
            .search_iterative_internal(query, &mut ws, true, n.max(1), search_deleted, None);
        query.visited_nodes = ws.number_of_checked_leaves;
        self.inner.workspace_pool.release(ws);
        self.inner.populate_metadata(query, n);
        Ok(())
    }

    fn search_index_with_filter(
        &self,
        query: &mut QueryResult,
        filter: &dyn Fn(&[u8]) -> bool,
        max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()> {
        if !self.is_ready() {
            return Err(ErrorCode::EmptyIndex);
        }
        let n = query.result_num;
        for slot in query.results.iter_mut().take(n) {
            slot.vid = -1;
            slot.dist = MAX_DIST;
        }
        let mut ws = self.inner.rent_ws(n.max(1), None, max_check);
        ws.reset_result(ws.max_check, n.max(1));
        self.inner
            .search_iterative_internal(query, &mut ws, true, n.max(1), search_deleted, Some(filter));
        query.visited_nodes = ws.number_of_checked_leaves;
        self.inner.workspace_pool.release(ws);
        self.inner.populate_metadata(query, n);
        Ok(())
    }

    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let method = self.inner.params.read().dist_calc_method;
        if let Some(q) = self.inner.quantizer.read().as_ref() {
            match method {
                DistCalcMethod::L2 => q.l2_distance(p_x, p_y),
                _ => q.cosine_distance(p_x, p_y),
            }
        } else {
            let xs: &[T] = bytemuck::cast_slice(p_x);
            let ys: &[T] = bytemuck::cast_slice(p_y);
            compute_distance(xs, ys, method)
        }
    }

    fn accurate_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let method = self.inner.params.read().dist_calc_method;
        if method == DistCalcMethod::L2 {
            return self.compute_distance(p_x, p_y);
        }
        let b = self.inner.base_value() as i64;
        let base_sq = (b * b) as f32;
        let xy = base_sq - self.compute_distance(p_x, p_y);
        if method == DistCalcMethod::InnerProduct {
            return 1.0 - xy;
        }
        let xx = base_sq - self.compute_distance(p_x, p_x);
        let yy = base_sq - self.compute_distance(p_y, p_y);
        let denom = xx.max(0.0).sqrt() * yy.max(0.0).sqrt();
        if denom <= 1e-12 {
            1.0
        } else {
            1.0 - xy / denom
        }
    }

    fn get_sample_bytes(&self, idx: SizeType) -> Option<Vec<u8>> {
        self.inner
            .with_stored_row(idx, |row| bytemuck::cast_slice(row).to_vec())
    }

    fn contain_sample(&self, idx: SizeType) -> bool {
        idx >= 0 && idx < self.inner.deleted_id.rows() && !self.inner.deleted_id.contains(idx)
    }

    fn need_refine(&self) -> bool {
        let p = self.inner.params.read();
        if !p.vamana_auto_refine {
            return false;
        }
        let threshold = ((self.get_num_samples() as f32) * p.delete_percentage_for_refine) as usize;
        self.inner.deleted_id.count() > threshold
    }

    fn refine_index(
        &self,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<Arc<dyn VectorIndex>> {
        let refined = self.refine_index_typed(old_to_new)?;
        Ok(Arc::new(refined))
    }

    fn get_feature_dim(&self) -> DimensionType {
        self.inner.stored_cols()
    }

    fn get_num_samples(&self) -> SizeType {
        self.inner.total_rows()
    }

    fn get_num_deleted(&self) -> SizeType {
        self.inner.deleted_id.count() as SizeType
    }

    fn get_dist_calc_method(&self) -> DistCalcMethod {
        self.inner.params.read().dist_calc_method
    }

    fn get_index_algo_type(&self) -> IndexAlgoType {
        IndexAlgoType::Vamana
    }

    fn get_vector_value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    fn get_parameter(&self, param: &str, _section: Option<&str>) -> String {
        if param == INTERNAL_ITER_ID_PARAM {
            return self.iter_id.to_string();
        }
        self.inner.get_param_str(param)
    }

    fn set_parameter(&self, param: &str, value: &str, _section: Option<&str>) -> SptagResult<()> {
        self.inner.set_param_str(param, value)
    }

    fn set_quantizer(&self, quantizer: Option<Arc<dyn IQuantizer>>) {
        self.inner.quantizer.store(quantizer);
    }

    fn get_quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.inner.quantizer.read().clone()
    }

    fn set_metadata(&self, metadata: Option<Arc<dyn MetadataSet>>) {
        self.inner.metadata.store(metadata);
    }

    fn get_metadata(&self) -> Option<Arc<dyn MetadataSet>> {
        self.inner.metadata.read().clone()
    }

    fn supports_slot_reuse(&self) -> bool {
        self.inner.params.read().vamana_reuse_deleted_slots
    }

    fn save_index_to_folder(&self, folder: &Path) -> SptagResult<()> {
        self.save_index_to_folder_with_mapping(folder, None)
    }

    fn save_index_to_folder_with_mapping(
        &self,
        folder: &Path,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<()> {
        if !self.is_ready() || self.get_num_samples() - self.get_num_deleted() <= 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        if self.need_refine() {
            let refined = self.refine_index_typed(old_to_new)?;
            return refined.save_index_to_folder(folder);
        }
        if let Some(out) = old_to_new {
            out.clear();
        }

        fs::create_dir_all(folder).map_err(|_| ErrorCode::FailedCreateFile)?;

        let _add_guard = self.inner.m_data_add_lock.lock();
        let _del_guard = self.inner.m_data_delete_lock.write();

        {
            let ini_file = File::create(folder.join("indexloader.ini"))
                .map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut ini_writer = BufWriter::new(ini_file);
            self.inner.write_config_ini(&mut ini_writer)?;
            ini_writer.flush()?;
        }

        let p = self.inner.params.read().clone();
        self.inner
            .save_vectors_to_file(&folder.join(&p.data_points_filename))?;
        self.inner
            .save_graph_to_file(&folder.join(&p.graph_filename))?;
        self.inner
            .deleted_id
            .save_to_file(&folder.join(&p.delete_data_points_filename))?;

        if let Some(meta) = self.inner.metadata.read().as_ref() {
            meta.save_to_files(
                &folder.join(&p.metadata_file),
                &folder.join(&p.metadata_index_file),
            )?;
        }

        if let Some(q) = self.inner.quantizer.read().as_ref() {
            let qf = File::create(folder.join(&p.quantizer_file))
                .map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut qw = BufWriter::new(qf);
            q.save_quantizer(&mut qw)?;
            qw.flush()?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Core::load_mem_index_from_folder;

    #[test]
    fn test_vamana_index_all_types_and_metrics() {
        let dim = 16usize;
        let rows = 48usize;

        for method in [
            DistCalcMethod::L2,
            DistCalcMethod::InnerProduct,
            DistCalcMethod::Cosine,
        ] {
            let mut data = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                for d in 0..dim {
                    data.push((((r * 13 + d * 7) % 100) as i32 - 50) as i8);
                }
            }
            let target: [i8; 16] = [
                72, -65, 58, -41, 63, 49, -55, 68, -32, 44, -61, 53, 39, -47, 66, -50,
            ];
            data[17 * dim..18 * dim].copy_from_slice(&target);

            let idx = VamanaIndex::<i8>::new();
            let method_str = match method {
                DistCalcMethod::L2 => "L2",
                DistCalcMethod::InnerProduct => "InnerProduct",
                DistCalcMethod::Cosine => "Cosine",
                _ => unreachable!(),
            };
            idx.set_parameter("DistCalcMethod", method_str, None).unwrap();
            idx.set_parameter("VamanaMaxDegree", "24", None).unwrap();
            idx.set_parameter("VamanaBuildL", "64", None).unwrap();
            idx.set_parameter("NumberOfThreads", "2", None).unwrap();
            idx.build_index(
                bytemuck::cast_slice(&data),
                rows as SizeType,
                dim as DimensionType,
                method != DistCalcMethod::Cosine,
            )
            .unwrap();

            let mut qr = QueryResult::new(bytemuck::cast_slice(&target), 5, false);
            idx.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, 17, "i8 {:?} failed rank-0", method);

            if method == DistCalcMethod::InnerProduct {
                let expected = compute_distance(&target, &target, DistCalcMethod::InnerProduct);
                assert!(
                    (qr.results[0].dist - expected).abs() < 1e-3,
                    "IP distance mismatch: got {} vs {}",
                    qr.results[0].dist,
                    expected
                );
            } else if method == DistCalcMethod::L2 {
                assert!(qr.results[0].dist.abs() < 1e-4);
            }
        }

        // u8 L2
        {
            let mut data = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                for d in 0..dim {
                    data.push(((r * 17 + d * 11) % 200 + 10) as u8);
                }
            }
            let target = [230u8; 16];
            data[9 * dim..10 * dim].copy_from_slice(&target);
            let idx = VamanaIndex::<u8>::new();
            idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
            idx.build_index(&data, rows as SizeType, dim as DimensionType, true)
                .unwrap();
            let mut qr = QueryResult::new(&target, 4, false);
            idx.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, 9);
            assert!(qr.results[0].dist.abs() < 1e-4);
        }

        // i16 InnerProduct (lossless f32 Repr bridge)
        {
            let mut data = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                for d in 0..dim {
                    data.push((((r * 23 + d * 19) % 400) as i32 - 200) as i16);
                }
            }
            let target = [320i16; 16];
            data[21 * dim..22 * dim].copy_from_slice(&target);
            let idx = VamanaIndex::<i16>::new();
            idx.set_parameter("DistCalcMethod", "InnerProduct", None).unwrap();
            idx.build_index(
                bytemuck::cast_slice(&data),
                rows as SizeType,
                dim as DimensionType,
                true,
            )
            .unwrap();
            let mut qr = QueryResult::new(bytemuck::cast_slice(&target), 4, false);
            idx.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, 21);
            let expected = compute_distance(&target, &target, DistCalcMethod::InnerProduct);
            assert!((qr.results[0].dist - expected).abs() < 1.0);
        }

        // f32 Cosine
        {
            let mut data = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                for d in 0..dim {
                    data.push(((r * 31 + d * 7) % 100) as f32 - 50.0);
                }
            }
            let mut target = [0.0f32; 16];
            for d in 0..dim {
                target[d] = if d % 2 == 0 { 3.5 } else { -2.25 };
            }
            data[33 * dim..34 * dim].copy_from_slice(&target);
            let idx = VamanaIndex::<f32>::new();
            idx.set_parameter("DistCalcMethod", "Cosine", None).unwrap();
            idx.build_index(
                bytemuck::cast_slice(&data),
                rows as SizeType,
                dim as DimensionType,
                false,
            )
            .unwrap();
            let mut qr = QueryResult::new(bytemuck::cast_slice(&target), 4, false);
            idx.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, 33);
        }
    }

    #[test]
    fn test_vamana_index_save_load_delete_reset_refine_filter_and_iterator() {
        let tmp = tempfile::tempdir().unwrap();
        let save_dir = tmp.path().join("vamana_saved");

        let dim = 16usize;
        let rows = 80usize;
        let mut data = Vec::with_capacity(rows * dim);
        let meta_set = MemMetadataSet::new();
        for r in 0..rows {
            for d in 0..dim {
                data.push((((r * 19 + d * 11) % 120) as i32 - 60) as i8);
            }
            let tag = if r % 2 == 0 { b"even".as_slice() } else { b"odd".as_slice() };
            meta_set.add(tag);
        }
        let target: [i8; 16] = [
            80, -75, 70, -65, 60, -55, 50, -45, 40, -35, 30, -25, 20, -15, 10, -5,
        ];
        data[24 * dim..25 * dim].copy_from_slice(&target);

        let idx = VamanaIndex::<i8>::new();
        idx.set_parameter("DistCalcMethod", "InnerProduct", None).unwrap();
        idx.set_parameter("VamanaMaxDegree", "32", None).unwrap();
        idx.set_parameter("VamanaBuildL", "80", None).unwrap();
        idx.set_parameter("VamanaSearchL", "96", None).unwrap();
        idx.set_metadata(Some(Arc::new(meta_set)));
        idx.build_index(
            bytemuck::cast_slice(&data),
            rows as SizeType,
            dim as DimensionType,
            true,
        )
        .unwrap();

        idx.save_index_to_folder(&save_dir).unwrap();
        assert!(save_dir.join("vamana_graph.bin").exists());
        let loaded = load_mem_index_from_folder(&save_dir).unwrap();
        assert_eq!(loaded.get_index_algo_type(), IndexAlgoType::Vamana);

        let q_bytes: &[u8] = bytemuck::cast_slice(&target);
        let mut qr = QueryResult::new(q_bytes, 5, true);
        loaded.search_index(&mut qr, false).unwrap();
        assert_eq!(qr.results[0].vid, 24);
        assert_eq!(qr.results[0].meta, b"even");

        let mut qr_odd = QueryResult::new(q_bytes, 5, true);
        loaded
            .search_index_with_filter(&mut qr_odd, &|m| m == b"odd", 128, false)
            .unwrap();
        assert!(qr_odd.results.iter().filter(|r| r.vid >= 0).all(|r| r.vid % 2 == 1));

        let mut iter =
            crate::Core::ResultIterator::from_index(&loaded, q_bytes, false, None, 128).unwrap();
        let batch1 = iter.next_batch(4);
        assert!(!batch1.results.is_empty());
        assert_eq!(batch1.results[0].vid, 24);
        drop(iter);

        loaded.delete_index_by_id(24).unwrap();
        let mut qr_del = QueryResult::new(q_bytes, 5, false);
        loaded.search_index(&mut qr_del, false).unwrap();
        assert!(qr_del.results.iter().all(|r| r.vid != 24));

        loaded.reset_index_by_id(24).unwrap();
        let mut qr_res = QueryResult::new(q_bytes, 5, false);
        loaded.search_index(&mut qr_res, false).unwrap();
        assert_eq!(qr_res.results[0].vid, 24);

        loaded.delete_index_by_id(10).unwrap();
        let mut old_to_new = Vec::new();
        let refined = loaded.refine_index(Some(&mut old_to_new)).unwrap();
        assert_eq!(refined.get_num_samples(), (rows - 1) as SizeType);
        assert_eq!(old_to_new[10], -1);
        let mut qr_ref = QueryResult::new(q_bytes, 5, false);
        refined.search_index(&mut qr_ref, false).unwrap();
        assert_eq!(qr_ref.results[0].vid, old_to_new[24]);
    }

    #[test]
    fn test_vamana_index_add_index_id_and_capacity_growth() {
        let dim = 12usize;
        let init_rows = 20usize;
        let mut base = Vec::with_capacity(init_rows * dim);
        for r in 0..init_rows {
            for d in 0..dim {
                base.push((((r * 17 + d * 9) % 80) as i32 - 40) as i8);
            }
        }
        let base_target: [i8; 12] = [75, -70, 65, -60, 55, -50, 45, -40, 35, -30, 25, -20];
        base[5 * dim..6 * dim].copy_from_slice(&base_target);

        let idx = VamanaIndex::<i8>::new();
        idx.set_parameter("DistCalcMethod", "InnerProduct", None).unwrap();
        idx.set_parameter("VamanaExtraCapacity", "4", None).unwrap();
        idx.set_parameter("VamanaMaxDegree", "24", None).unwrap();
        idx.set_parameter("VamanaBuildL", "64", None).unwrap();
        idx.build_index(
            bytemuck::cast_slice(&base),
            init_rows as SizeType,
            dim as DimensionType,
            true,
        )
        .unwrap();

        let mut split_target = [0i8; 12];
        for b in 0..2 {
            let batch_n = 12usize;
            let mut batch = Vec::with_capacity(batch_n * dim);
            for r in 0..batch_n {
                for d in 0..dim {
                    let val = if b == 1 && r == batch_n - 1 {
                        let v = if d % 2 == 0 { -82i8 } else { 79i8 };
                        split_target[d] = v;
                        v
                    } else {
                        ((((b * 100 + r) * 13 + d * 7) % 70) as i32 - 35) as i8
                    };
                    batch.push(val);
                }
            }
            let (begin, end) = idx
                .add_index_id(
                    bytemuck::cast_slice(&batch),
                    batch_n as SizeType,
                    dim as DimensionType,
                )
                .unwrap();
            idx.add_index_idx(begin, end).unwrap();
        }

        assert_eq!(idx.get_num_samples(), (init_rows + 24) as SizeType);

        let mut qr_base = QueryResult::new(bytemuck::cast_slice(&base_target), 5, false);
        idx.search_index(&mut qr_base, false).unwrap();
        assert_eq!(qr_base.results[0].vid, 5);

        let mut qr_split = QueryResult::new(bytemuck::cast_slice(&split_target), 5, false);
        idx.search_index(&mut qr_split, false).unwrap();
        assert_eq!(qr_split.results[0].vid, 43);
    }

    #[test]
    fn test_vamana_zero_copy_compact_and_maxcheck_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let save_dir = tmp.path().join("vamana_v3_compact");

        let dim = 32usize;
        let rows = 512usize;
        let mut data = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for d in 0..dim {
                data.push((((r * 37 + d * 13 + (r / 7) * 5) % 180) as i32 - 90) as i8);
            }
        }
        let target: Vec<i8> = (0..dim)
            .map(|d| if d % 2 == 0 { 95i8 } else { -88i8 })
            .collect();
        data[137 * dim..138 * dim].copy_from_slice(&target);

        let idx = VamanaIndex::<i8>::new();
        idx.set_parameter("DistCalcMethod", "InnerProduct", None)
            .unwrap();
        idx.set_parameter("VamanaMaxDegree", "26", None).unwrap();
        idx.set_parameter("VamanaSlack", "1.19", None).unwrap();
        idx.set_parameter("ZeroCopySamples", "true", None).unwrap();
        idx.set_parameter("VamanaExtraCapacity", "0", None).unwrap();
        idx.set_parameter("VamanaMaxCheckCap", "true", None)
            .unwrap();
        idx.set_parameter("VamanaSearchL", "0", None).unwrap();
        idx.set_parameter("VamanaBuildL", "96", None).unwrap();
        idx.build_index(
            bytemuck::cast_slice(&data),
            rows as SizeType,
            dim as DimensionType,
            true,
        )
        .unwrap();

        // 1. Verify ZeroCopySamples=true drops duplicate Dataset<i8> & VamanaExtraCapacity=0 sets exact capacity
        assert_eq!(idx.inner.samples.rows(), 0, "samples Dataset must be empty");
        assert_eq!(idx.get_num_samples(), rows as SizeType);
        assert_eq!(idx.get_feature_dim(), dim as DimensionType);
        {
            let eng = idx.inner.engine.read().clone().unwrap();
            assert_eq!(eng.capacity, rows, "VamanaExtraCapacity=0 must allocate exact rows");
            let mut adj = AdjacencyList::with_capacity(64);
            for i in 0..rows {
                eng.index
                    .provider()
                    .neighbors()
                    .get_neighbors_sync(i, &mut adj)
                    .unwrap();
                assert!(
                    adj.len() <= 30,
                    "node {} degree {} exceeded floor(26*1.19)=30 (2-cache-line 128B limit)",
                    i,
                    adj.len()
                );
            }
        }

        // 2. Verify get_sample_bytes reads zero-copy from base_vectors
        let row137 = idx.get_sample_bytes(137).unwrap();
        assert_eq!(row137.as_slice(), bytemuck::cast_slice::<i8, u8>(&target));

        // 3. Verify MaxCheck cap controls visited_nodes monotonically when VamanaSearchL=0
        idx.set_parameter("MaxCheck", "80", None).unwrap();
        let mut qr_low = QueryResult::new(bytemuck::cast_slice(&target), 8, false);
        idx.search_index(&mut qr_low, false).unwrap();
        assert!(
            qr_low.visited_nodes >= 60 && qr_low.visited_nodes <= 125,
            "expected visited_nodes near MaxCheck=80, got {}",
            qr_low.visited_nodes
        );

        idx.set_parameter("MaxCheck", "220", None).unwrap();
        let mut qr_high = QueryResult::new(bytemuck::cast_slice(&target), 8, false);
        idx.search_index(&mut qr_high, false).unwrap();
        assert_eq!(qr_high.results[0].vid, 137);
        assert!(
            qr_high.visited_nodes > qr_low.visited_nodes && qr_high.visited_nodes <= 265,
            "expected visited_nodes near MaxCheck=220 (> {}), got {}",
            qr_low.visited_nodes,
            qr_high.visited_nodes
        );

        // 4. Verify save -> streaming zero-copy load preserves empty samples & search accuracy
        idx.save_index_to_folder(&save_dir).unwrap();
        let loaded = VamanaIndex::<i8>::load_index_from_folder(&save_dir).unwrap();
        assert_eq!(
            loaded.inner.samples.rows(),
            0,
            "loaded index must stream into base_vectors without allocating samples Dataset"
        );
        assert_eq!(loaded.get_num_samples(), rows as SizeType);
        loaded.set_parameter("MaxCheck", "256", None).unwrap();
        let mut qr_loaded = QueryResult::new(bytemuck::cast_slice(&target), 8, false);
        loaded.search_index(&mut qr_loaded, false).unwrap();
        assert_eq!(qr_loaded.results[0].vid, 137);

        // 5. Verify dynamic add_index_id + add_index_idx works seamlessly from VamanaExtraCapacity=0 + ZeroCopySamples=true
        let new_vec: Vec<i8> = (0..dim)
            .map(|d| if d % 2 == 0 { -96i8 } else { 91i8 })
            .collect();
        let (b, e) = loaded
            .add_index_id(bytemuck::cast_slice(&new_vec), 1, dim as DimensionType)
            .unwrap();
        loaded.add_index_idx(b, e).unwrap();
        assert_eq!(loaded.inner.samples.rows(), 0);
        assert_eq!(loaded.get_num_samples(), (rows + 1) as SizeType);
        let mut qr_added = QueryResult::new(bytemuck::cast_slice(&new_vec), 5, false);
        loaded.search_index(&mut qr_added, false).unwrap();
        assert_eq!(qr_added.results[0].vid, rows as SizeType);
    }

    #[test]
    fn test_vamana_v5_optimizations_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let save_dir = tmp.path().join("vamana_v5_opt");

        let dim = 32usize;
        let rows = 512usize;
        let mut data = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            let cluster = r % 8;
            for d in 0..dim {
                let center = if (d / 4) == cluster { 80i32 } else { -20i32 };
                let jitter = (((r * 29 + d * 17) % 23) as i32) - 11;
                data.push((center + jitter).clamp(-120, 120) as i8);
            }
        }
        let target: Vec<i8> = (0..dim)
            .map(|d| if d < 4 { 110i8 } else { -30i8 })
            .collect();
        data[251 * dim..252 * dim].copy_from_slice(&target);

        let idx = VamanaIndex::<i8>::new();
        idx.set_parameter("DistCalcMethod", "InnerProduct", None)
            .unwrap();
        idx.set_parameter("NumberOfThreads", "4", None).unwrap();
        idx.set_parameter("VamanaMaxDegree", "32", None).unwrap();
        idx.set_parameter("VamanaSlack", "1.30", None).unwrap();
        idx.set_parameter("VamanaSaturateAfterPrune", "true", None)
            .unwrap();
        idx.set_parameter("VamanaExactIpOcclude", "true", None)
            .unwrap();
        idx.set_parameter("VamanaStripedLocks", "true", None)
            .unwrap();
        idx.set_parameter("VamanaCompactLoad", "true", None)
            .unwrap();
        idx.set_parameter("VamanaShuffleBuild", "true", None)
            .unwrap();
        idx.set_parameter("VamanaTwoPass", "true", None).unwrap();
        idx.set_parameter("VamanaPass1Alpha", "1.0", None).unwrap();
        idx.set_parameter("VamanaPass1L", "96", None).unwrap();
        idx.set_parameter("VamanaBuildL", "128", None).unwrap();
        idx.set_parameter("VamanaStartPoints", "16", None).unwrap();
        idx.set_parameter("VamanaExtraCapacity", "0", None).unwrap();
        idx.set_parameter("ZeroCopySamples", "true", None).unwrap();
        idx.set_parameter("VamanaMaxCheckCap", "true", None)
            .unwrap();

        idx.build_index(
            bytemuck::cast_slice(&data),
            rows as SizeType,
            dim as DimensionType,
            true,
        )
        .unwrap();

        // 1. Verify multi-start points + final prune_range + degree saturation (`<= 32`, mostly saturated to `32`)
        {
            let eng = idx.inner.engine.read().clone().unwrap();
            assert_eq!(eng.num_start_points, 16);
            let mut adj = AdjacencyList::with_capacity(64);
            let mut saturated = 0usize;
            for i in 0..rows {
                eng.index
                    .provider()
                    .neighbors()
                    .get_neighbors_sync(i, &mut adj)
                    .unwrap();
                assert!(
                    adj.len() <= 32,
                    "node {} degree {} must be <= pruned_degree=32 after prune_range",
                    i,
                    adj.len()
                );
                if adj.len() == 32 {
                    saturated += 1;
                }
            }
            assert!(
                saturated * 2 >= rows,
                "expected majority of nodes saturated to 32, got {}/{}",
                saturated,
                rows
            );
            for m in 0..16 {
                eng.index
                    .provider()
                    .neighbors()
                    .get_neighbors_sync(eng.start_base_id as usize + m, &mut adj)
                    .unwrap();
                assert!(
                    !adj.is_empty() && adj.len() <= 32,
                    "frozen start hub {} degree={}",
                    m,
                    adj.len()
                );
            }
        }

        // 2. Verify SPFVAM02 save + compact Serving load (`max_degree_with_slack == 32`)
        idx.save_index_to_folder(&save_dir).unwrap();
        let mut magic = [0u8; 8];
        File::open(save_dir.join("vamana_graph.bin"))
            .unwrap()
            .read_exact(&mut magic)
            .unwrap();
        assert_eq!(&magic, b"SPFVAM02");

        let loaded = VamanaIndex::<i8>::load_index_from_folder(&save_dir).unwrap();
        {
            let eng = loaded.inner.engine.read().clone().unwrap();
            assert_eq!(eng.num_start_points, 16);
            assert_eq!(
                eng.max_slot_degree,
                32,
                "VamanaCompactLoad=true with VamanaExtraCapacity=0 must allocate exact max_degree=32"
            );
        }

        loaded.set_parameter("MaxCheck", "256", None).unwrap();
        let mut qr = QueryResult::new(bytemuck::cast_slice(&target), 8, false);
        loaded.search_index(&mut qr, false).unwrap();
        assert_eq!(qr.results[0].vid, 251);

        // Also test iterative filtered path over multi-start-point graph
        let mut qr_iter = QueryResult::new(bytemuck::cast_slice(&target), 8, false);
        loaded
            .search_index_with_filter(&mut qr_iter, &|_| true, 256, false)
            .unwrap();
        assert_eq!(qr_iter.results[0].vid, 251);

        // 3. Verify dynamic capacity growth remaps all 16 frozen start points cleanly
        let new_vec: Vec<i8> = (0..dim)
            .map(|d| if d >= 28 { 115i8 } else { -35i8 })
            .collect();
        let (b, e) = loaded
            .add_index_id(bytemuck::cast_slice(&new_vec), 1, dim as DimensionType)
            .unwrap();
        loaded.add_index_idx(b, e).unwrap();
        let mut qr_new = QueryResult::new(bytemuck::cast_slice(&new_vec), 5, false);
        loaded.search_index(&mut qr_new, false).unwrap();
        assert_eq!(qr_new.results[0].vid, rows as SizeType);
    }

    #[test]
    fn test_vamana_slot_reuse_cooldown_reload_and_dynamic_upgrade() {
        use crate::Core::vector_index::load_mem_index_with_vamana_options;

        let tmp = tempfile::tempdir().unwrap();
        let static_dir = tmp.path().join("vamana_static_compact");
        let churn_dir = tmp.path().join("vamana_churn_saved");

        let dim = 24usize;
        let rows = 640usize;
        let mut data = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for d in 0..dim {
                data.push((((r * 31 + d * 17 + (r / 9) * 7) % 160) as i32 - 80) as i8);
            }
        }

        let idx = VamanaIndex::<i8>::new();
        idx.set_parameter("DistCalcMethod", "L2", None)
            .unwrap();
        idx.set_parameter("VamanaMaxDegree", "20", None).unwrap();
        idx.set_parameter("VamanaBuildL", "80", None).unwrap();
        idx.set_parameter("VamanaSlack", "1.19", None).unwrap();
        idx.set_parameter("VamanaCompactLoad", "true", None)
            .unwrap();
        idx.set_parameter("VamanaExtraCapacity", "0", None).unwrap();
        idx.set_parameter("VamanaPrefetchLookahead", "16", None)
            .unwrap();
        idx.set_parameter("VamanaSlotReuseCooldown", "3", None)
            .unwrap();
        idx.build_index(
            bytemuck::cast_slice(&data),
            rows as SizeType,
            dim as DimensionType,
            true,
        )
        .unwrap();

        // 1. Verify `search_fast` works for both stack path (`K <= 512`) and heap fallback (`K = 600 > 512`)
        let q0 = &data[42 * dim..43 * dim];
        let mut qr_large_k = QueryResult::new(bytemuck::cast_slice(q0), 600, false);
        idx.set_parameter("VamanaMaxCheckCap", "false", None)
            .unwrap();
        idx.search_index(&mut qr_large_k, false).unwrap();
        assert_eq!(qr_large_k.results[0].vid, 42);
        assert!(qr_large_k.results[550].vid >= 0);

        // 2. Save static-compact index; static load keeps `max_slot_degree == 20, capacity == rows`
        idx.save_index_to_folder(&static_dir).unwrap();
        let static_loaded = VamanaIndex::<i8>::load_index_from_folder(&static_dir).unwrap();
        {
            let eng = static_loaded.inner.engine.read().clone().unwrap();
            assert_eq!(eng.capacity, rows);
            assert_eq!(eng.max_slot_degree, 20);
        }

        // 3. Dynamic-mode load overrides `CompactLoad=false`, `StripedLocks=true`, `Slack >= 1.19`, and `+6.25%` headroom
        let dyn_loaded = load_mem_index_with_vamana_options(
            &static_dir,
            &[("VamanaDynamicMode", "true")],
        )
        .unwrap();
        assert!(dyn_loaded.supports_slot_reuse());
        assert_eq!(
            dyn_loaded.get_parameter("VamanaCompactLoad", None),
            "false"
        );
        assert_eq!(
            dyn_loaded.get_parameter("VamanaStripedLocks", None),
            "true"
        );
        assert_eq!(
            dyn_loaded.get_parameter("VamanaPrefetchLookahead", None),
            "16"
        );

        // Also verify `prepare_for_dynamic_updates()` upgrades an already-loaded compact index in-place
        static_loaded.prepare_for_dynamic_updates_typed().unwrap();
        {
            let eng = static_loaded.inner.engine.read().clone().unwrap();
            assert!(
                eng.max_slot_degree > 20,
                "expected dynamic slack upgrade > 20, got {}",
                eng.max_slot_degree
            );
            assert!(
                eng.capacity >= rows + 64,
                "expected dynamic headroom >= {}, got {}",
                rows + 64,
                eng.capacity
            );
        }

        // 4. Delete 10 slots `[2, 5, 8, 11, 14, 17, 20, 23, 26, 29]`; with `cooldown=3`, adding 6 single vectors
        //    must FIFO-recycle `[2, 5, 8, 11, 14, 17]` with ZERO increase in `get_num_samples()`!
        let deleted_slots: Vec<SizeType> = (0..10).map(|i| (2 + i * 3) as SizeType).collect();
        for &s in &deleted_slots {
            dyn_loaded.delete_index_by_id(s).unwrap();
        }
        assert_eq!(dyn_loaded.get_num_deleted(), 10);
        assert!(
            !dyn_loaded.need_refine(),
            "VamanaAutoRefine=false must suppress tombstone-triggered full rebuild"
        );

        let mut reused_targets: Vec<(SizeType, Vec<i8>)> = Vec::new();
        for i in 0..6usize {
            let v: Vec<i8> = (0..dim)
                .map(|d| {
                    if d == i {
                        122i8
                    } else if d == i + 6 {
                        -118i8
                    } else {
                        ((i as i32 * 7 - d as i32 * 3) % 25) as i8
                    }
                })
                .collect();
            let (b, e) = dyn_loaded
                .add_index_id(bytemuck::cast_slice(&v), 1, dim as DimensionType)
                .unwrap();
            assert_eq!(e, b + 1);
            assert_eq!(
                b, deleted_slots[i],
                "expected FIFO reuse of deleted slot {}, got {}",
                deleted_slots[i], b
            );
            dyn_loaded.add_index_idx(b, e).unwrap();
            reused_targets.push((b, v));
        }

        assert_eq!(
            dyn_loaded.get_num_samples(),
            rows as SizeType,
            "slot reuse must keep total_rows strictly unchanged"
        );
        assert_eq!(dyn_loaded.get_num_deleted(), 4);

        for (slot, v) in &reused_targets {
            let mut qr = QueryResult::new(bytemuck::cast_slice(v), 5, false);
            dyn_loaded.search_index(&mut qr, false).unwrap();
            assert_eq!(qr.results[0].vid, *slot);
            for &rem_del in &deleted_slots[6..] {
                assert!(qr.results.iter().all(|r| r.vid != rem_del));
            }
        }

        // 5. Save with 4 remaining tombstones (`[20, 23, 26, 29]`) -> reload -> verify `deletes.bin` repopulates `free_slots`
        dyn_loaded.save_index_to_folder(&churn_dir).unwrap();
        let reloaded = load_mem_index_with_vamana_options(
            &churn_dir,
            &[
                ("VamanaDynamicMode", "true"),
                ("VamanaSlotReuseCooldown", "1"),
            ],
        )
        .unwrap();
        assert_eq!(reloaded.get_num_samples(), rows as SizeType);
        assert_eq!(reloaded.get_num_deleted(), 4);

        let post_reload_vec: Vec<i8> = (0..dim)
            .map(|d| if d >= dim - 3 { 125i8 } else { -15i8 })
            .collect();
        let (rb, re) = reloaded
            .add_index_id(
                bytemuck::cast_slice(&post_reload_vec),
                1,
                dim as DimensionType,
            )
            .unwrap();
        assert_eq!(
            rb, deleted_slots[6],
            "reloaded free_slots from deletes.bin must FIFO-pop slot 20, got {}",
            rb
        );
        reloaded.add_index_idx(rb, re).unwrap();
        let mut qr_re = QueryResult::new(bytemuck::cast_slice(&post_reload_vec), 5, false);
        reloaded.search_index(&mut qr_re, false).unwrap();
        assert_eq!(qr_re.results[0].vid, deleted_slots[6]);
    }

    #[test]
    fn test_concurrent_dynamic_capacity_growth_insert_delete_and_search() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let dim = 24usize;
        let base_rows = 96usize;
        let make_vec = move |seed: usize| -> Vec<i8> {
            (0..dim)
                .map(|d| {
                    let hot = if d == 0 {
                        ((seed & 0x7F) as i32) - 64
                    } else if d == 1 {
                        (((seed >> 7) & 0x7F) as i32) - 64
                    } else if d == 2 + (seed % (dim - 2)) {
                        114i32
                    } else if d == 2 + ((seed * 7 + 5) % (dim - 2)) {
                        -110i32
                    } else {
                        (((seed * 53 + d * 19 + (seed >> 3) * 29 + 11) % 43) as i32) - 21
                    };
                    hot.clamp(-126, 126) as i8
                })
                .collect()
        };

        let mut base_flat = Vec::with_capacity(base_rows * dim);
        for i in 0..base_rows {
            base_flat.extend_from_slice(&make_vec(i));
        }

        let idx = Arc::new(VamanaIndex::<i8>::new());
        idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
        idx.set_parameter("VamanaMaxDegree", "24", None).unwrap();
        idx.set_parameter("VamanaBuildL", "80", None).unwrap();
        idx.set_parameter("VamanaSearchL", "96", None).unwrap();
        idx.set_parameter("VamanaMaxCheckCap", "false", None).unwrap();
        idx.set_parameter("VamanaSlack", "1.25", None).unwrap();
        idx.set_parameter("VamanaStripedLocks", "true", None).unwrap();
        // Force repeated `rebuild_engine_with_capacity_locked` growths during concurrent `add_index`!
        idx.set_parameter("VamanaExtraCapacity", "2", None).unwrap();
        idx.set_parameter("VamanaReuseDeletedSlots", "false", None)
            .unwrap();
        idx.build_index(
            bytemuck::cast_slice(&base_flat),
            base_rows as SizeType,
            dim as DimensionType,
            true,
        )
        .unwrap();

        let stop_readers = Arc::new(AtomicBool::new(false));
        let mut add_handles = Vec::new();
        for tid in 0..4usize {
            let idx_a = Arc::clone(&idx);
            add_handles.push(std::thread::spawn(move || -> Vec<(SizeType, Vec<i8>)> {
                let mut added = Vec::with_capacity(16);
                for k in 0..16usize {
                    let seed = 1000 + tid * 100 + k;
                    let v = make_vec(seed);
                    let (b, e) = idx_a
                        .add_index_id(bytemuck::cast_slice(&v), 1, dim as DimensionType)
                        .unwrap();
                    assert_eq!(e, b + 1);
                    idx_a.add_index_idx(b, e).unwrap();
                    added.push((b, v));
                }
                added
            }));
        }

        let to_delete: Vec<SizeType> = (0..24).map(|i| (i * 3 + 1) as SizeType).collect();
        let mut del_handles = Vec::new();
        for chunk in to_delete.chunks(12) {
            let chunk_vec = chunk.to_vec();
            let idx_d = Arc::clone(&idx);
            del_handles.push(std::thread::spawn(move || {
                for s in chunk_vec {
                    idx_d.delete_index_by_id(s).unwrap();
                }
            }));
        }

        let mut reader_handles = Vec::new();
        for r in 0..2usize {
            let idx_r = Arc::clone(&idx);
            let stop_r = Arc::clone(&stop_readers);
            let qv = make_vec(r * 12);
            reader_handles.push(std::thread::spawn(move || {
                while !stop_r.load(Ordering::Relaxed) {
                    let mut qr = QueryResult::new(bytemuck::cast_slice(&qv), 8, false);
                    idx_r.search_index(&mut qr, false).unwrap();
                    assert!(qr.results[0].vid >= 0);
                }
            }));
        }

        let mut all_added = Vec::new();
        for h in add_handles {
            all_added.extend(h.join().unwrap());
        }
        for h in del_handles {
            h.join().unwrap();
        }
        stop_readers.store(true, Ordering::Release);
        for h in reader_handles {
            h.join().unwrap();
        }

        // 1. Every concurrently deleted VID must stay deleted (`contain_sample == false`) and never appear in search!
        for &del_id in &to_delete {
            assert!(
                !idx.contain_sample(del_id),
                "concurrent capacity rebuild lost delete on VID {del_id}!"
            );
        }

        // 2. Every concurrently added VID must be live and find itself (`vid == id, dist == 0`) with zero lost edges!
        let del_set: std::collections::HashSet<SizeType> = to_delete.iter().copied().collect();
        for (slot, v) in &all_added {
            assert!(
                idx.contain_sample(*slot),
                "newly added VID {slot} marked deleted across concurrent capacity growth!"
            );
            let mut qr = QueryResult::new(bytemuck::cast_slice(v), 10, false);
            idx.search_index(&mut qr, false).unwrap();
            for res in &qr.results {
                assert!(
                    !del_set.contains(&res.vid),
                    "deleted VID {} leaked into search results!",
                    res.vid
                );
            }
            assert_eq!(
                qr.results[0].vid, *slot,
                "concurrent capacity growth dropped in-flight graph edges for VID {slot}: top={:?}",
                qr.results.iter().take(3).map(|r| (r.vid, r.dist)).collect::<Vec<_>>()
            );
        }
    }
}
