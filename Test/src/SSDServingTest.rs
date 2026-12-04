use byteorder::{LittleEndian, ReadBytesExt};
use dashmap::DashMap;
use parking_lot::RwLock;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sptag::Core::{
    add_point_to_query_result, compute_scalar_distance, normalize_vector_slice, sort_query_result,
    BasicResult, BasicVectorSet, DistCalcMethod, DimensionType, ErrorCode, IQuantizer,
    IndexAlgoType, KeyValueIO, MemMetadataSet, MemoryVectorReader, MetadataSet, OptHashPosVector,
    QueryResult, ReadMostly, ReaderOptions, SizeType, SptagResult, TruthSet, VectorElement,
    VectorFileType, VectorIndex, VectorValueType, MAX_SIZE,
};
use sptag::Core::Graph::{prepare_query_quantized_target, BktIndex, KdtIndex};
use sptag::Quantizer::{train_kmeans_f32, train_pq, train_rabitq};
use sptag::Core::Common::compute_distance_bytes;
use sptag::Core::SPANN::{
    select_head_adjust_options, select_head_internal, ExtraStaticSearcher, ExtraWorkSpace,
    IExtraSearcher, Options, SearchStats, SpannParentOps,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

static NEXT_DIR_ID: AtomicUsize = AtomicUsize::new(0);

/// Workspace-local scratch directory under `<repo>/target/test_tmp/...` (never touches `/tmp`).
struct ScopedWorkDir {
    path: PathBuf,
}

impl ScopedWorkDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("test_tmp")
            .join(format!("w2_spann_static_{}_{}_{}", tag, pid, id));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create workspace-local test directory");
        Self { path: base }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn read_head_ids_file(path: &Path) -> Vec<SizeType> {
    let mut reader = BufReader::new(File::open(path).expect("open SPTAGHeadVectorIDs.bin"));
    let mut cnt_buf = [0u8; std::mem::size_of::<SizeType>()];
    reader.read_exact(&mut cnt_buf).unwrap();
    let count = SizeType::from_le_bytes(cnt_buf);
    let dim = reader.read_i32::<LittleEndian>().unwrap();
    assert_eq!(dim, 1);
    assert!(count >= 0);

    let mut ids = Vec::with_capacity(count as usize);
    for _ in 0..(count as usize) {
        let mut id_buf = [0u8; std::mem::size_of::<SizeType>()];
        reader.read_exact(&mut id_buf).unwrap();
        ids.push(SizeType::from_le_bytes(id_buf));
    }
    ids
}

/// Test `SpannParentOps` implementation backed by a real `BktIndex` or `KdtIndex` head index.
struct TestSpannParent<T: VectorElement> {
    options: ReadMostly<Options>,
    top_index: RwLock<Option<Arc<dyn VectorIndex>>>,
    quantizer: ReadMostly<Option<Arc<dyn IQuantizer>>>,
    metadata: RwLock<Option<Arc<dyn MetadataSet>>>,
    head_local_to_global: RwLock<Vec<SizeType>>,
    head_global_to_local: DashMap<SizeType, SizeType>,
    _marker: std::marker::PhantomData<T>,
}

impl<T: VectorElement> TestSpannParent<T> {
    fn new(opts: Options) -> Self {
        Self {
            options: ReadMostly::new(opts),
            top_index: RwLock::new(None),
            quantizer: ReadMostly::new(None),
            metadata: RwLock::new(None),
            head_local_to_global: RwLock::new(Vec::new()),
            head_global_to_local: DashMap::new(),
            _marker: std::marker::PhantomData,
        }
    }

    fn set_head(&self, head_index: Arc<dyn VectorIndex>, local_to_global: Vec<SizeType>) {
        self.head_global_to_local.clear();
        for (local, &global) in local_to_global.iter().enumerate() {
            self.head_global_to_local.insert(global, local as SizeType);
        }
        *self.head_local_to_global.write() = local_to_global;
        *self.top_index.write() = Some(head_index);
    }
}

impl<T: VectorElement> SpannParentOps for TestSpannParent<T> {
    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let (method, dim) = {
            let g = self.options.read();
            (g.dist_calc_method, g.dim.max(0) as usize)
        };
        if let Some(q) = self.quantizer.read().clone() {
            match method {
                DistCalcMethod::L2 => q.l2_distance(p_x, p_y),
                _ => q.cosine_distance(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    fn compute_stored_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let (method, dim) = {
            let g = self.options.read();
            (g.dist_calc_method, g.dim.max(0) as usize)
        };
        if let Some(q) = self.quantizer.read().clone() {
            match method {
                DistCalcMethod::L2 => q.l2_distance_sdc(p_x, p_y),
                _ => q.cosine_distance_sdc(p_x, p_y),
            }
        } else {
            compute_distance_bytes(T::VALUE_TYPE, method, p_x, p_y, dim)
        }
    }

    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.quantizer.read().clone()
    }

    fn quantizer_ref(&self) -> Option<&Arc<dyn IQuantizer>> {
        self.quantizer.load().as_ref()
    }

    fn options_ref(&self) -> &Options {
        self.options.load()
    }

    fn dist_calc_method(&self) -> DistCalcMethod {
        self.options.read().dist_calc_method
    }

    fn value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    fn feature_dim(&self) -> DimensionType {
        self.options.read().dim
    }

    fn stored_vector_bytes(&self) -> usize {
        if let Some(q) = self.quantizer.read().as_ref() {
            q.num_subvectors().max(0) as usize
        } else {
            (self.options.read().dim.max(0) as usize) * std::mem::size_of::<T>()
        }
    }

    fn raw_vector_bytes(&self) -> usize {
        (self.options.read().dim.max(0) as usize) * std::mem::size_of::<T>()
    }

    fn data_block_size(&self) -> SizeType {
        1024 * 1024
    }

    fn data_capacity(&self) -> SizeType {
        MAX_SIZE
    }

    fn get_options_snapshot(&self) -> Options {
        self.options.read().clone()
    }

    fn get_metadata_bytes(&self, vid: SizeType) -> Option<Vec<u8>> {
        self.metadata
            .read()
            .as_ref()
            .and_then(|m| m.get_metadata(vid))
    }

    fn init_workspace(&self, ws: &mut ExtraWorkSpace, clear: bool) {
        let g = self.options.read();
        let max_pages = g.posting_page_limit.max(g.search_posting_page_limit) + g.buffer_length;
        let max_page_bytes = (max_pages.max(1) as usize) * 4096;
        let internal_num = g.search_internal_result_num.max(1) as usize;
        if clear {
            ws.clear(internal_num, max_page_bytes, false, g.enable_data_compression);
        } else {
            ws.initialize(
                g.max_check,
                g.hash_exp,
                internal_num,
                max_page_bytes,
                false,
                g.enable_data_compression,
            );
        }
    }

    fn prepare_db(&self, _layer: usize) -> SptagResult<Arc<dyn KeyValueIO>> {
        Err(ErrorCode::Undefined)
    }

    fn top_index(&self) -> Option<Arc<dyn VectorIndex>> {
        self.top_index.read().clone()
    }

    fn get_top_sample_bytes(
        &self,
        local_or_global_vid: SizeType,
        by_global_id: bool,
    ) -> Option<Vec<u8>> {
        let top = self.top_index.read().clone()?;
        let local_id = if by_global_id {
            *self.head_global_to_local.get(&local_or_global_vid)?
        } else {
            local_or_global_vid
        };
        top.get_sample_bytes(local_id)
    }

    fn contain_sample_in_layer(&self, vid: SizeType, _layer: usize) -> bool {
        if let Some(local_id) = self.head_global_to_local.get(&vid) {
            if let Some(top) = self.top_index.read().as_ref() {
                return top.contain_sample(*local_id);
            }
        }
        false
    }

    fn get_head_index_mapping(&self, _to_layer: usize) -> SptagResult<Vec<SizeType>> {
        Ok(self.head_local_to_global.read().clone())
    }

    fn add_head_index(
        &self,
        _vector_bytes: &[u8],
        _vid: SizeType,
        _version: u8,
        _dim: DimensionType,
        _to_layer: usize,
        _ws: &mut ExtraWorkSpace,
    ) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn delete_in_layer(&self, _vid: SizeType, _layer: usize) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn search_head_index(
        &self,
        _query: &mut QueryResult,
        _to_layer: usize,
        _ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }
}

/// Generates clustered `f32` base + query datasets so nearest-neighbor structure is well-defined.
fn generate_clustered_f32(
    num_vectors: usize,
    num_queries: usize,
    dim: usize,
    seed: u64,
    normalize: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let num_clusters = 20usize;
    let mut centers = vec![0.0f32; num_clusters * dim];
    for v in &mut centers {
        *v = rng.gen_range(-5.0f32..5.0f32);
    }

    let mut base = vec![0.0f32; num_vectors * dim];
    for i in 0..num_vectors {
        let c = i % num_clusters;
        let row = &mut base[i * dim..(i + 1) * dim];
        for d in 0..dim {
            row[d] = centers[c * dim + d] + rng.gen_range(-0.6f32..0.6f32);
        }
        if normalize {
            normalize_vector_slice(row);
        }
    }

    let mut queries = vec![0.0f32; num_queries * dim];
    for q in 0..num_queries {
        let c = (q * 3) % num_clusters;
        let row = &mut queries[q * dim..(q + 1) * dim];
        for d in 0..dim {
            row[d] = centers[c * dim + d] + rng.gen_range(-0.5f32..0.5f32);
        }
        if normalize {
            normalize_vector_slice(row);
        }
    }

    (base, queries)
}

fn generate_clustered_i8(
    num_vectors: usize,
    num_queries: usize,
    dim: usize,
    seed: u64,
    normalize: bool,
) -> (Vec<i8>, Vec<i8>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let num_clusters = 16usize;
    let mut centers = vec![0i8; num_clusters * dim];
    for v in &mut centers {
        *v = rng.gen_range(-80i8..=80i8);
    }

    let mut base = vec![0i8; num_vectors * dim];
    for i in 0..num_vectors {
        let c = i % num_clusters;
        let row = &mut base[i * dim..(i + 1) * dim];
        for d in 0..dim {
            let jitter: i16 = rng.gen_range(-18i16..=18i16);
            row[d] = ((centers[c * dim + d] as i16) + jitter).clamp(-120, 120) as i8;
        }
        if normalize {
            normalize_vector_slice(row);
        }
    }

    let mut queries = vec![0i8; num_queries * dim];
    for q in 0..num_queries {
        let c = (q * 5) % num_clusters;
        let row = &mut queries[q * dim..(q + 1) * dim];
        for d in 0..dim {
            let jitter: i16 = rng.gen_range(-15i16..=15i16);
            row[d] = ((centers[c * dim + d] as i16) + jitter).clamp(-120, 120) as i8;
        }
        if normalize {
            normalize_vector_slice(row);
        }
    }

    (base, queries)
}

fn base_options<T: VectorElement>(
    index_dir: &Path,
    dim: DimensionType,
    method: DistCalcMethod,
) -> Options {
    let mut opts = Options::default();
    opts.value_type = T::VALUE_TYPE;
    opts.dist_calc_method = method;
    opts.dim = dim;
    opts.index_directory = index_dir.to_string_lossy().into_owned();
    opts.tmpdir = index_dir.to_string_lossy().into_owned();
    opts.select_head = true;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.ratio = 0.2;
    opts.bkt_kmeans_k = 8;
    opts.bkt_leaf_size = 6;
    opts.samples = 128;
    opts.select_threshold = 10;
    opts.split_factor = 6;
    opts.split_threshold = 24;
    opts.select_head_number_of_threads = 2;
    opts.ssd_number_of_threads = 2;
    opts.internal_result_num = 64;
    opts.search_internal_result_num = 48;
    opts.replica_count = 8;
    opts.posting_page_limit = 4;
    opts.search_posting_page_limit = 4;
    opts.posting_vector_limit = 128;
    opts.result_num = 10;
    opts
}

/// Builds a head index (`BKT` or `KDT`) from `SPTAGHeadVectors.bin` and loads `SPTAGHeadVectorIDs.bin`.
fn build_head_index_from_files<HeadT: VectorElement>(
    opts: &Options,
    algo: IndexAlgoType,
    quantizer: Option<Arc<dyn IQuantizer>>,
) -> (Arc<dyn VectorIndex>, Vec<SizeType>) {
    let index_dir = Path::new(&opts.index_directory);
    let head_vecs =
        BasicVectorSet::load(&index_dir.join(&opts.head_vector_file), HeadT::VALUE_TYPE)
            .expect("load SPTAGHeadVectors.bin");
    let head_ids = read_head_ids_file(&index_dir.join(&opts.head_id_file));
    assert_eq!(head_vecs.count() as usize, head_ids.len());

    let dist_str = match opts.dist_calc_method {
        DistCalcMethod::L2 => "L2",
        DistCalcMethod::Cosine => "Cosine",
        DistCalcMethod::InnerProduct => "InnerProduct",
        DistCalcMethod::Undefined => "L2",
    };

    let head_index: Arc<dyn VectorIndex> = match algo {
        IndexAlgoType::BKT => Arc::new(BktIndex::<HeadT>::new()),
        IndexAlgoType::KDT => Arc::new(KdtIndex::<HeadT>::new()),
        _ => panic!("unsupported head index algo"),
    };
    head_index
        .set_parameter("DistCalcMethod", dist_str, None)
        .unwrap();
    head_index
        .set_parameter("NumberOfThreads", "2", None)
        .unwrap();
    if let Some(q) = quantizer {
        head_index.set_quantizer(Some(q));
    }
    head_index
        .build_index(
            head_vecs.data(),
            head_vecs.count(),
            head_vecs.dimension(),
            true,
        )
        .expect("build head index");

    (head_index, head_ids)
}

/// Executes full SPANN two-stage search (`head_index` -> `ExtraStaticSearcher::search_index` + head merge).
#[allow(clippy::too_many_arguments)]
fn run_spann_search<T: VectorElement>(
    parent: &TestSpannParent<T>,
    searcher: &ExtraStaticSearcher<T>,
    ws: &mut ExtraWorkSpace,
    query_bytes: &[u8],
    k: usize,
    mut stats: Option<&mut SearchStats>,
    truth: Option<&BTreeSet<SizeType>>,
    found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
) -> QueryResult {
    let opts = parent.options.read().clone();
    let internal_num = opts.search_internal_result_num as usize;
    let top_index = parent.top_index().expect("top_index present");
    let head_map = parent.head_local_to_global.read();

    parent.init_workspace(ws, true);

    let mut head_qr = QueryResult::new(query_bytes, internal_num, false);
    if let Some(q) = parent.quantizer() {
        prepare_query_quantized_target(&mut head_qr, &q);
    }
    top_index
        .search_index(&mut head_qr, false)
        .expect("head search");

    ws.posting_ids.clear();
    let mut head_candidates = Vec::with_capacity(internal_num);
    for r in &head_qr.results {
        if r.vid < 0 {
            break;
        }
        let global_vid = head_map[r.vid as usize];
        ws.posting_ids.push(global_vid);
        head_candidates.push((global_vid, r.dist));
    }

    let mut local_results = QueryResult::new(query_bytes, internal_num, false);
    local_results.quantized_target = head_qr.quantized_target.clone();
    searcher
        .search_index(
            ws,
            &mut local_results,
            stats.as_deref_mut(),
            truth,
            found,
            true,
        )
        .expect("disk search_index");

    for (hvid, hdist) in head_candidates {
        add_point_to_query_result(&mut local_results, hvid, hdist);
    }

    let mut dedup = OptHashPosVector::with_init(opts.max_check, opts.hash_exp as usize);
    let mut final_qr = QueryResult::new(query_bytes, k, false);
    for r in &local_results.results {
        if r.vid < 0 {
            continue;
        }
        if dedup.check_and_set(r.vid) {
            continue;
        }
        add_point_to_query_result(&mut final_qr, r.vid, r.dist);
    }
    sort_query_result(&mut final_qr);
    final_qr
}

fn compute_mean_recall_at_k(results: &[QueryResult], truth: &TruthSet, k: usize) -> f32 {
    let truth_sets = truth.to_sets(k);
    let mut total_hits = 0usize;
    for (qr, tset) in results.iter().zip(truth_sets.iter()) {
        let mut seen = HashSet::new();
        for r in qr.results.iter().take(k) {
            if r.vid >= 0 && seen.insert(r.vid) && tset.contains(&r.vid) {
                total_hits += 1;
            }
        }
    }
    (total_hits as f32) / ((results.len() * k) as f32)
}

// ============================================================================
// 1. SelectHead Tests (`BKT` & `Random`, `f32` & `i8`, `L2` & `Cosine`)
// ============================================================================

#[test]
fn test_select_head_adjust_options_edge_cases() {
    let mut opts = Options::default();
    opts.head_vector_count = 25;
    opts.bkt_kmeans_k = 64;
    opts.select_threshold = 0;
    opts.split_threshold = 0;
    opts.split_factor = 0;

    select_head_adjust_options(&mut opts, 500);
    assert!((opts.ratio - 0.05).abs() < 1e-9);
    assert_eq!(opts.bkt_kmeans_k, 25);
    assert_eq!(opts.select_threshold, 20);
    assert_eq!(opts.split_threshold, 40);
    assert_eq!(opts.split_factor, 20);

    // Tiny ratio that would round to 0 heads gets bumped to at least 1 head
    let mut tiny = Options::default();
    tiny.head_vector_count = 0;
    tiny.ratio = 0.00001;
    tiny.bkt_kmeans_k = 32;
    select_head_adjust_options(&mut tiny, 100);
    assert_eq!((tiny.ratio * 100.0).round() as i32, 1);
    assert_eq!(tiny.bkt_kmeans_k, 1);
}

#[test]
fn test_select_head_bkt_and_random_f32_i8_binary_layout() {
    let work = ScopedWorkDir::new("select_head");
    let num_vectors = 400usize;
    let dim = 24usize;

    // 1A. f32 + L2 + BKT + save_bkt
    {
        let dir = work.path().join("f32_l2_bkt");
        let (base, _) = generate_clustered_f32(num_vectors, 4, dim, 101, false);
        let vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT),
            vs.clone(),
        );

        let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::L2);
        opts.select_type = "BKT".to_string();
        opts.ratio = 0.2;
        opts.save_bkt = true;
        opts.vector_path = dir.join("input_vecs.bin").to_string_lossy().into_owned();
        fs::create_dir_all(&dir).unwrap();

        let selected = select_head_internal::<f32>(&mut opts, &reader, None)
            .expect("select_head_internal f32 L2 BKT");
        assert!(!selected.is_empty());

        let actual_ratio = (selected.len() as f64) / (num_vectors as f64);
        assert!(
            (actual_ratio - 0.2).abs() <= 0.12,
            "BKT head ratio {actual_ratio:.3} should be close to target 0.20"
        );
        for w in selected.windows(2) {
            assert!(w[0] < w[1], "selected head IDs must be strictly sorted & deduplicated");
        }

        // Verify saved .bkt.*.bin exists
        let expected_bkt = format!(
            "{}.bkt.{}_{}_{}_{}_{}.bin",
            opts.vector_path,
            opts.bkt_kmeans_k,
            opts.bkt_leaf_size,
            opts.tree_number,
            opts.samples,
            opts.dist_calc_method as u8
        );
        assert!(Path::new(&expected_bkt).exists(), "saved BKT tree file must exist");

        // Verify exact C++ binary layout of SPTAGHeadVectors.bin & SPTAGHeadVectorIDs.bin
        let hv_path = dir.join(&opts.head_vector_file);
        let hid_path = dir.join(&opts.head_id_file);
        let header_bytes = std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>();
        let hv_meta = fs::metadata(&hv_path).unwrap();
        let hid_meta = fs::metadata(&hid_path).unwrap();
        assert_eq!(
            hv_meta.len() as usize,
            header_bytes + selected.len() * dim * std::mem::size_of::<f32>()
        );
        assert_eq!(
            hid_meta.len() as usize,
            header_bytes + selected.len() * std::mem::size_of::<SizeType>()
        );

        let mut hv_reader = BufReader::new(File::open(&hv_path).unwrap());
        let mut cnt_b = [0u8; std::mem::size_of::<SizeType>()];
        hv_reader.read_exact(&mut cnt_b).unwrap();
        let hv_count = SizeType::from_le_bytes(cnt_b);
        let hv_dim = hv_reader.read_i32::<LittleEndian>().unwrap();
        assert_eq!(hv_count as usize, selected.len());
        assert_eq!(hv_dim as usize, dim);

        let hid_loaded = read_head_ids_file(&hid_path);
        assert_eq!(hid_loaded, selected);

        let mut vec_buf = vec![0u8; dim * 4];
        for &expected_id in &selected {
            hv_reader.read_exact(&mut vec_buf).unwrap();
            assert_eq!(&vec_buf[..], vs.get_vector(expected_id).unwrap());
        }
    }

    // 1B. f32 + Cosine + Random (unnormalized input -> normalized in SPTAGHeadVectors.bin)
    {
        let dir = work.path().join("f32_cosine_random");
        let (base, _) = generate_clustered_f32(num_vectors, 4, dim, 202, false);
        let vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT)
                .with_normalized(false),
            vs,
        );

        let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::Cosine);
        opts.select_type = "Random".to_string();
        opts.ratio = 0.15;

        let selected = select_head_internal::<f32>(&mut opts, &reader, None)
            .expect("select_head_internal f32 Cosine Random");
        assert_eq!(selected.len(), (0.15 * num_vectors as f64).round() as usize);
        for w in selected.windows(2) {
            assert!(w[0] < w[1]);
        }

        let hv_loaded =
            BasicVectorSet::load(&dir.join(&opts.head_vector_file), VectorValueType::Float)
                .unwrap();
        assert_eq!(hv_loaded.count() as usize, selected.len());
        for i in 0..hv_loaded.count() {
            let v = hv_loaded.get_vector_typed::<f32>(i).unwrap();
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "Cosine head vector must be unit-normalized");
        }
    }

    // 1C. i8 + Cosine + BKT AND i8 + L2 + Random
    for (mode, method) in [("BKT", DistCalcMethod::Cosine), ("Random", DistCalcMethod::L2)] {
        let dir = work.path().join(format!("i8_{}_{:?}", mode, method));
        let (base, _) = generate_clustered_i8(num_vectors, 4, dim, 303, false);
        let vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Int8, dim as DimensionType, VectorFileType::DEFAULT)
                .with_normalized(false),
            vs,
        );

        let mut opts = base_options::<i8>(&dir, dim as DimensionType, method);
        opts.select_type = mode.to_string();
        opts.ratio = 0.2;

        let selected = select_head_internal::<i8>(&mut opts, &reader, None)
            .expect("select_head_internal i8");
        assert!(!selected.is_empty());
        if mode == "Random" {
            assert_eq!(selected.len(), 80);
        } else {
            let r = (selected.len() as f64) / (num_vectors as f64);
            assert!((r - 0.2).abs() <= 0.12, "i8 BKT ratio {r:.3}");
        }

        let hv_loaded =
            BasicVectorSet::load(&dir.join(&opts.head_vector_file), VectorValueType::Int8)
                .unwrap();
        assert_eq!(hv_loaded.count() as usize, selected.len());
        assert_eq!(hv_loaded.dimension() as usize, dim);
    }
}

// ============================================================================
// 2. Standard Raw Postings (BKT & KDT, L2 & Cosine, Multi-Batch & Multi-File)
// ============================================================================

#[test]
fn test_static_searcher_standard_raw_recall_and_stats() {
    let work = ScopedWorkDir::new("raw_standard");
    let num_vectors = 600usize;
    let num_queries = 40usize;
    let dim = 32usize;
    let k = 10usize;

    for (algo, method, batches, file_num) in [
        (IndexAlgoType::BKT, DistCalcMethod::L2, 1, 1),
        (IndexAlgoType::KDT, DistCalcMethod::Cosine, 2, 2),
    ] {
        let dir = work
            .path()
            .join(format!("raw_{:?}_{:?}_b{}_f{}", algo, method, batches, file_num));
        let is_cosine = method == DistCalcMethod::Cosine;
        let (base, queries) = generate_clustered_f32(num_vectors, num_queries, dim, 777, is_cosine);

        let base_vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
        let query_vs = BasicVectorSet::from_slice(&queries, dim as DimensionType).unwrap();
        let truth =
            TruthSet::generate_truth::<f32>(&query_vs, &base_vs, method, k, None, 2).unwrap();

        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT)
                .with_normalized(is_cosine),
            base_vs,
        );

        let mut opts = base_options::<f32>(&dir, dim as DimensionType, method);
        opts.index_algo_type = algo;
        opts.batches = batches;
        opts.ssd_index_file_num = file_num;
        opts.output_empty_replica_id = true;

        select_head_internal::<f32>(&mut opts, &reader, None).unwrap();
        let (head_index, head_ids) = build_head_index_from_files::<f32>(&opts, algo, None);

        let parent = Arc::new(TestSpannParent::<f32>::new(opts.clone()));
        parent.set_head(head_index.clone(), head_ids.clone());

        let builder = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(!builder.available());
        assert!(builder.build_index(
            &reader,
            head_index,
            &mut opts,
            &head_ids,
            &parent.head_global_to_local,
            &[],
            -1,
        ));
        if file_num > 1 {
            assert!(dir.join("SPTAGFullList.bin_0").exists());
            assert!(dir.join("SPTAGFullList.bin_0_1").exists());
        }

        // Load into a fresh ExtraStaticSearcher instance to verify full disk roundtrip
        parent.options.store(opts.clone());
        let searcher = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(searcher.load_index(&mut opts));
        assert!(searcher.available());
        assert_eq!(searcher.get_num_samples(), num_vectors as SizeType);

        let mut ws = ExtraWorkSpace::default();
        parent.init_workspace(&mut ws, false);

        let mut all_results = Vec::with_capacity(num_queries);
        let truth_sets = truth.to_sets(k);
        let mut total_stats = SearchStats::default();
        let mut found_debug: BTreeMap<SizeType, BTreeSet<SizeType>> = BTreeMap::new();

        for qi in 0..num_queries {
            let q_bytes = query_vs.get_vector(qi as SizeType).unwrap();
            let qr = if qi == 0 {
                run_spann_search(
                    &parent,
                    &searcher,
                    &mut ws,
                    q_bytes,
                    k,
                    Some(&mut total_stats),
                    Some(&truth_sets[0]),
                    Some(&mut found_debug),
                )
            } else {
                run_spann_search(
                    &parent,
                    &searcher,
                    &mut ws,
                    q_bytes,
                    k,
                    Some(&mut total_stats),
                    None,
                    None,
                )
            };
            all_results.push(qr);
        }

        let recall = compute_mean_recall_at_k(&all_results, &truth, k);
        assert!(
            recall >= 0.92,
            "{algo:?}/{method:?} Recall@10 = {recall:.4} (< 0.92)"
        );
        assert!(total_stats.ex_check > 0);
        assert_eq!(total_stats.ex_check, total_stats.total_list_elements_count);
        assert!(total_stats.disk_io_count > 0);
        assert!(total_stats.disk_access_count >= total_stats.disk_io_count);
        assert!(total_stats.layer_posting_count[0] > 0);
        assert!(
            !found_debug.is_empty(),
            "debug truth/found map should capture posting hits"
        );
    }
}

// ============================================================================
// 3. Delta Encoding & Posting List Rearrange (Individually & Combined)
// ============================================================================

#[test]
fn test_static_searcher_delta_encoding_and_rearrange() {
    let work = ScopedWorkDir::new("delta_rearrange");
    let num_vectors = 600usize;
    let num_queries = 40usize;
    let dim = 32usize;
    let k = 10usize;

    let (base, queries) = generate_clustered_f32(num_vectors, num_queries, dim, 4242, false);
    let base_vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
    let query_vs = BasicVectorSet::from_slice(&queries, dim as DimensionType).unwrap();
    let truth =
        TruthSet::generate_truth::<f32>(&query_vs, &base_vs, DistCalcMethod::L2, k, None, 2)
            .unwrap();

    for (enable_delta, enable_rearrange) in [(true, false), (false, true), (true, true)] {
        let dir = work
            .path()
            .join(format!("f32_delta_{}_rearr_{}", enable_delta, enable_rearrange));
        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT),
            base_vs.clone(),
        );

        let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::L2);
        opts.enable_delta_encoding = enable_delta;
        opts.enable_posting_list_rearrange = enable_rearrange;

        select_head_internal::<f32>(&mut opts, &reader, None).unwrap();
        let (head_index, head_ids) =
            build_head_index_from_files::<f32>(&opts, IndexAlgoType::BKT, None);

        let parent = Arc::new(TestSpannParent::<f32>::new(opts.clone()));
        parent.set_head(head_index.clone(), head_ids.clone());

        let builder = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(builder.build_index(
            &reader,
            head_index,
            &mut opts,
            &head_ids,
            &parent.head_global_to_local,
            &[],
            -1,
        ));

        parent.options.store(opts.clone());
        let searcher = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(searcher.load_index(&mut opts));

        let mut ws = ExtraWorkSpace::default();
        parent.init_workspace(&mut ws, false);

        let mut all_results = Vec::with_capacity(num_queries);
        for qi in 0..num_queries {
            let q_slice = query_vs.get_vector_typed::<f32>(qi as SizeType).unwrap();
            let q_bytes = query_vs.get_vector(qi as SizeType).unwrap();
            let qr = run_spann_search(&parent, &searcher, &mut ws, q_bytes, k, None, None, None);

            // Verify exact distance reconstruction for every returned result
            for r in qr.results.iter().take(k) {
                assert!(r.vid >= 0);
                let doc_slice = base_vs.get_vector_typed::<f32>(r.vid).unwrap();
                let exact = compute_scalar_distance(q_slice, doc_slice, DistCalcMethod::L2);
                assert!(
                    (r.dist - exact).abs() < 1e-3,
                    "delta={enable_delta} rearrange={enable_rearrange} vid={} reconstructed dist {} != exact {}",
                    r.vid,
                    r.dist,
                    exact
                );
            }
            all_results.push(qr);
        }

        let recall = compute_mean_recall_at_k(&all_results, &truth, k);
        assert!(
            recall >= 0.92,
            "delta={enable_delta} rearrange={enable_rearrange} Recall@10 = {recall:.4} (< 0.92)"
        );
    }

    // Also verify lossless wrapping integer delta encoding + rearrange on i8
    {
        let dir = work.path().join("i8_delta_rearrange");
        let (base_i8, queries_i8) = generate_clustered_i8(400, 20, dim, 5150, false);
        let base_i8_vs = BasicVectorSet::from_slice(&base_i8, dim as DimensionType).unwrap();
        let query_i8_vs = BasicVectorSet::from_slice(&queries_i8, dim as DimensionType).unwrap();
        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Int8, dim as DimensionType, VectorFileType::DEFAULT),
            base_i8_vs.clone(),
        );

        let mut opts = base_options::<i8>(&dir, dim as DimensionType, DistCalcMethod::L2);
        opts.enable_delta_encoding = true;
        opts.enable_posting_list_rearrange = true;

        select_head_internal::<i8>(&mut opts, &reader, None).unwrap();
        let (head_index, head_ids) =
            build_head_index_from_files::<i8>(&opts, IndexAlgoType::BKT, None);

        let parent = Arc::new(TestSpannParent::<i8>::new(opts.clone()));
        parent.set_head(head_index.clone(), head_ids.clone());

        let searcher = ExtraStaticSearcher::<i8>::new(0, parent.clone());
        assert!(searcher.build_index(
            &reader,
            head_index,
            &mut opts,
            &head_ids,
            &parent.head_global_to_local,
            &[],
            -1,
        ));
        parent.options.store(opts.clone());
        assert!(searcher.load_index(&mut opts));

        let mut ws = ExtraWorkSpace::default();
        parent.init_workspace(&mut ws, false);
        for qi in 0..20 {
            let q_slice = query_i8_vs.get_vector_typed::<i8>(qi as SizeType).unwrap();
            let q_bytes = query_i8_vs.get_vector(qi as SizeType).unwrap();
            let qr = run_spann_search(&parent, &searcher, &mut ws, q_bytes, k, None, None, None);
            for r in qr.results.iter().take(k) {
                let doc_slice = base_i8_vs.get_vector_typed::<i8>(r.vid).unwrap();
                let exact = compute_scalar_distance(q_slice, doc_slice, DistCalcMethod::L2);
                assert_eq!(r.dist, exact, "i8 wrapping delta reconstruction must be bit-exact");
            }
        }
    }
}

// ============================================================================
// 4. Zstd Data Compression + Dictionary Training
// ============================================================================

#[test]
fn test_static_searcher_zstd_compression_with_dict_training() {
    let work = ScopedWorkDir::new("zstd_dict");
    let num_vectors = 600usize;
    let num_queries = 40usize;
    let dim = 32usize;
    let k = 10usize;

    let (base, queries) = generate_clustered_f32(num_vectors, num_queries, dim, 8888, false);
    let base_vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
    let query_vs = BasicVectorSet::from_slice(&queries, dim as DimensionType).unwrap();
    let truth =
        TruthSet::generate_truth::<f32>(&query_vs, &base_vs, DistCalcMethod::L2, k, None, 2)
            .unwrap();

    for (use_dict, with_delta_rearrange) in [(true, false), (false, false), (true, true)] {
        let dir = work
            .path()
            .join(format!("zstd_dict_{}_dr_{}", use_dict, with_delta_rearrange));
        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT),
            base_vs.clone(),
        );

        let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::L2);
        opts.enable_data_compression = true;
        opts.enable_dict_training = use_dict;
        opts.zstd_compress_level = 3;
        opts.dict_buffer_capacity = 16 * 1024;
        opts.min_dict_training_buffer_size = 64 * 1024;
        opts.enable_delta_encoding = with_delta_rearrange;
        opts.enable_posting_list_rearrange = with_delta_rearrange;

        select_head_internal::<f32>(&mut opts, &reader, None).unwrap();
        let (head_index, head_ids) =
            build_head_index_from_files::<f32>(&opts, IndexAlgoType::BKT, None);

        let parent = Arc::new(TestSpannParent::<f32>::new(opts.clone()));
        parent.set_head(head_index.clone(), head_ids.clone());

        let builder = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(builder.build_index(
            &reader,
            head_index,
            &mut opts,
            &head_ids,
            &parent.head_global_to_local,
            &[],
            -1,
        ));
        assert!(dir.join("SPTAGFullList.bin_0").exists());

        parent.options.store(opts.clone());
        let searcher = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(searcher.load_index(&mut opts));

        // Verify `get_write_posting` decompresses a posting cleanly
        let mut raw_posting = Vec::new();
        searcher
            .get_write_posting(None, head_ids[0], &mut raw_posting, false)
            .expect("get_write_posting on compressed static index");
        assert_eq!(
            raw_posting.len() % (dim * 4 + std::mem::size_of::<SizeType>()),
            0
        );

        let mut ws = ExtraWorkSpace::default();
        parent.init_workspace(&mut ws, false);

        let mut all_results = Vec::with_capacity(num_queries);
        for qi in 0..num_queries {
            let q_bytes = query_vs.get_vector(qi as SizeType).unwrap();
            let qr = run_spann_search(&parent, &searcher, &mut ws, q_bytes, k, None, None, None);
            all_results.push(qr);
        }

        let recall = compute_mean_recall_at_k(&all_results, &truth, k);
        assert!(
            recall >= 0.92,
            "zstd(dict={use_dict}, dr={with_delta_rearrange}) Recall@10 = {recall:.4} (< 0.92)"
        );
    }
}

// ============================================================================
// 5. Quantized Postings (`PQQuantizer` & `RaBitQQuantizer`, ADC & SDC)
// ============================================================================

#[test]
fn test_static_searcher_pq_and_rabitq_quantized_adc_sdc() {
    let work = ScopedWorkDir::new("quantized");
    let num_vectors = 600usize;
    let num_queries = 30usize;
    let dim = 64usize; // multiple of 64 for RaBitQ and divisible by M=16 for PQ
    let k = 10usize;

    let (base, queries) = generate_clustered_f32(num_vectors, num_queries, dim, 9001, false);
    let base_vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
    let query_vs = BasicVectorSet::from_slice(&queries, dim as DimensionType).unwrap();
    let exact_truth =
        TruthSet::generate_truth::<f32>(&query_vs, &base_vs, DistCalcMethod::L2, k, None, 2)
            .unwrap();

    // 5A. PQQuantizer<f32> (M = 32 subvectors -> stored_vector_bytes == 32)
    {
        let dir = work.path().join("pq_f32");
        let pq = Arc::new(
            train_pq::<f32>(&base, num_vectors, dim as DimensionType, 32, 128, true)
                .expect("train PQ"),
        );
        let quantizer: Arc<dyn IQuantizer> = pq;
        assert_eq!(quantizer.num_subvectors(), 32);

        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT),
            base_vs.clone(),
        );
        let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::L2);
        opts.enable_adc = true;

        let parent = Arc::new(TestSpannParent::<f32>::new(opts.clone()));
        parent.quantizer.store(Some(quantizer.clone()));
        assert_eq!(
            parent.stored_vector_bytes(),
            quantizer.num_subvectors() as usize
        );

        let selected = select_head_internal::<u8>(&mut opts, &reader, Some(quantizer.clone()))
            .expect("select_head_internal quantized PQ");
        assert!(!selected.is_empty());

        let (head_index, head_ids) = build_head_index_from_files::<u8>(
            &opts,
            IndexAlgoType::BKT,
            Some(quantizer.clone()),
        );
        parent.set_head(head_index.clone(), head_ids.clone());

        let searcher = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(searcher.build_index(
            &reader,
            head_index,
            &mut opts,
            &head_ids,
            &parent.head_global_to_local,
            &[],
            -1,
        ));

        // Verify on-disk header stores quantized byte size (16 bytes / sizeof(f32) == 4)
        let mut hdr_reader = BufReader::new(File::open(dir.join("SPTAGFullList.bin_0")).unwrap());
        let mut skip_st = [0u8; std::mem::size_of::<SizeType>()];
        hdr_reader.read_exact(&mut skip_st).unwrap();
        hdr_reader.read_exact(&mut skip_st).unwrap();
        let file_data_dim = hdr_reader.read_i32::<LittleEndian>().unwrap();
        assert_eq!(
            (file_data_dim as usize) * std::mem::size_of::<f32>(),
            quantizer.num_subvectors() as usize
        );

        parent.options.store(opts.clone());
        assert!(searcher.load_index(&mut opts));

        let mut ws = ExtraWorkSpace::default();
        parent.init_workspace(&mut ws, false);

        // Pre-encode base codes for quantized ground-truth verification
        let sub_bytes = quantizer.num_subvectors() as usize;
        let mut encoded_base = vec![0u8; num_vectors * sub_bytes];
        for i in 0..num_vectors {
            quantizer.quantize_vector(
                base_vs.get_vector(i as SizeType).unwrap(),
                &mut encoded_base[i * sub_bytes..(i + 1) * sub_bytes],
                false,
            );
        }
        let base_codes_vs = BasicVectorSet::from_bytes(
            encoded_base,
            VectorValueType::UInt8,
            quantizer.num_subvectors(),
            num_vectors as SizeType,
        )
        .unwrap();

        let mut adc_raw_recall = 0.0f32;
        for adc_mode in [true, false] {
            quantizer.set_enable_adc(adc_mode);
            let q_truth = TruthSet::generate_truth::<f32>(
                &query_vs,
                &base_codes_vs,
                DistCalcMethod::L2,
                k,
                Some(quantizer.as_ref()),
                2,
            )
            .unwrap();

            let mut results = Vec::with_capacity(num_queries);
            for qi in 0..num_queries {
                let q_bytes = query_vs.get_vector(qi as SizeType).unwrap();
                results.push(run_spann_search(
                    &parent, &searcher, &mut ws, q_bytes, k, None, None, None,
                ));
            }
            let q_recall = compute_mean_recall_at_k(&results, &q_truth, k);
            let raw_recall = compute_mean_recall_at_k(&results, &exact_truth, k);
            assert!(
                q_recall >= 0.92,
                "PQ (adc={adc_mode}) quantized-truth Recall@10 = {q_recall:.4} (< 0.92)"
            );
            if adc_mode {
                adc_raw_recall = raw_recall;
                assert!(
                    raw_recall >= 0.75,
                    "PQ (adc=true) raw-truth Recall@10 = {raw_recall:.4}"
                );
            } else {
                assert!(
                    raw_recall >= 0.65 && adc_raw_recall >= raw_recall,
                    "PQ (adc=false) raw-truth Recall@10 = {raw_recall:.4} (adc={adc_raw_recall:.4})"
                );
            }
        }
    }

    // 5B. RaBitQQuantizer (local-centroid v4 model, stored_vector_bytes == num_subvectors())
    {
        let dir = work.path().join("rabitq_f32");
        let local_centers =
            train_kmeans_f32(&base, num_vectors, dim as DimensionType, 20, 25, 42)
                .expect("train RaBitQ local centroids");
        let rabitq = Arc::new(
            train_rabitq(
                &base,
                num_vectors,
                dim as DimensionType,
                8,
                false,
                Some(&local_centers),
            )
            .expect("train RaBitQ"),
        );
        let quantizer: Arc<dyn IQuantizer> = rabitq;
        assert_eq!(quantizer.num_subvectors(), 92); // 64*8/8 (64B) + 6*4 (24B) + 4B centroid_id = 92 bytes

        let reader = MemoryVectorReader::new(
            ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT),
            base_vs.clone(),
        );
        let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::L2);
        opts.enable_adc = true;

        let parent = Arc::new(TestSpannParent::<f32>::new(opts.clone()));
        parent.quantizer.store(Some(quantizer.clone()));
        assert_eq!(
            parent.stored_vector_bytes(),
            quantizer.num_subvectors() as usize
        );

        select_head_internal::<u8>(&mut opts, &reader, Some(quantizer.clone()))
            .expect("select_head_internal RaBitQ");
        let (head_index, head_ids) = build_head_index_from_files::<u8>(
            &opts,
            IndexAlgoType::BKT,
            Some(quantizer.clone()),
        );
        parent.set_head(head_index.clone(), head_ids.clone());

        let searcher = ExtraStaticSearcher::<f32>::new(0, parent.clone());
        assert!(searcher.build_index(
            &reader,
            head_index,
            &mut opts,
            &head_ids,
            &parent.head_global_to_local,
            &[],
            -1,
        ));
        parent.options.store(opts.clone());
        assert!(searcher.load_index(&mut opts));

        let sub_bytes = quantizer.num_subvectors() as usize;
        let mut encoded_base = vec![0u8; num_vectors * sub_bytes];
        for i in 0..num_vectors {
            quantizer.quantize_vector(
                base_vs.get_vector(i as SizeType).unwrap(),
                &mut encoded_base[i * sub_bytes..(i + 1) * sub_bytes],
                false,
            );
        }
        let base_codes_vs = BasicVectorSet::from_bytes(
            encoded_base,
            VectorValueType::UInt8,
            quantizer.num_subvectors(),
            num_vectors as SizeType,
        )
        .unwrap();

        let mut ws = ExtraWorkSpace::default();
        parent.init_workspace(&mut ws, false);

        for adc_mode in [true, false] {
            quantizer.set_enable_adc(adc_mode);
            let q_truth = TruthSet::generate_truth::<f32>(
                &query_vs,
                &base_codes_vs,
                DistCalcMethod::L2,
                k,
                Some(quantizer.as_ref()),
                2,
            )
            .unwrap();

            let mut results = Vec::with_capacity(num_queries);
            for qi in 0..num_queries {
                let q_bytes = query_vs.get_vector(qi as SizeType).unwrap();
                results.push(run_spann_search(
                    &parent, &searcher, &mut ws, q_bytes, k, None, None, None,
                ));
            }
            let q_recall = compute_mean_recall_at_k(&results, &q_truth, k);
            let raw_recall = compute_mean_recall_at_k(&results, &exact_truth, k);
            assert!(
                q_recall >= 0.92,
                "RaBitQ (adc={adc_mode}) quantized-truth Recall@10 = {q_recall:.4} (< 0.92)"
            );
            assert!(
                raw_recall >= 0.85,
                "RaBitQ (adc={adc_mode}) raw-truth Recall@10 = {raw_recall:.4} (< 0.85)"
            );
        }
    }
}

// ============================================================================
// 6. Iterative Search (`search_index_iterative_scan` & `search_iterative_next`),
//    Metadata Filtering (`ws.filter_func`), and `check_posting` Consistency
// ============================================================================

#[test]
fn test_static_searcher_iterative_search_filter_and_check_posting() {
    let work = ScopedWorkDir::new("iterative_check");
    let num_vectors = 400usize;
    let dim = 24usize;

    let (base, queries) = generate_clustered_f32(num_vectors, 8, dim, 6060, false);
    let base_vs = BasicVectorSet::from_slice(&base, dim as DimensionType).unwrap();
    let query_vs = BasicVectorSet::from_slice(&queries, dim as DimensionType).unwrap();

    let meta = Arc::new(MemMetadataSet::new());
    for i in 0..num_vectors {
        let tag = if i % 2 == 0 { b"even" as &[u8] } else { b"odd" as &[u8] };
        meta.add(tag);
    }

    let dir = work.path().join("idx");
    let reader = MemoryVectorReader::with_metadata(
        ReaderOptions::new(VectorValueType::Float, dim as DimensionType, VectorFileType::DEFAULT),
        base_vs,
        Some(meta.clone()),
    );

    let mut opts = base_options::<f32>(&dir, dim as DimensionType, DistCalcMethod::L2);
    opts.enable_data_compression = true;
    opts.enable_dict_training = true;
    opts.enable_delta_encoding = true;
    opts.enable_posting_list_rearrange = true;

    select_head_internal::<f32>(&mut opts, &reader, None).unwrap();
    let (head_index, head_ids) =
        build_head_index_from_files::<f32>(&opts, IndexAlgoType::BKT, None);

    let parent = Arc::new(TestSpannParent::<f32>::new(opts.clone()));
    *parent.metadata.write() = Some(meta);
    parent.set_head(head_index.clone(), head_ids.clone());

    let searcher = ExtraStaticSearcher::<f32>::new(0, parent.clone());
    assert!(searcher.build_index(
        &reader,
        head_index.clone(),
        &mut opts,
        &head_ids,
        &parent.head_global_to_local,
        &[],
        -1,
    ));
    parent.options.store(opts.clone());
    assert!(searcher.load_index(&mut opts));

    let mut ws = ExtraWorkSpace::default();
    parent.init_workspace(&mut ws, false);

    // 6A. `check_posting`: verify all global head IDs & local IDs pass, and invalid IDs fail
    let mut visited = vec![0u8; num_vectors];
    for (local_idx, &global_hid) in head_ids.iter().enumerate() {
        searcher
            .check_posting(global_hid, Some(&mut visited), Some(&mut ws))
            .expect("check_posting by global head ID");
        searcher
            .check_posting(local_idx as SizeType, None, None)
            .expect("check_posting by local head ID");
    }
    let non_head_visited = visited
        .iter()
        .enumerate()
        .filter(|(vid, &flag)| {
            flag == 1 && !parent.head_global_to_local.contains_key(&(*vid as SizeType))
        })
        .count();
    assert_eq!(
        non_head_visited,
        num_vectors - head_ids.len(),
        "every non-head vector must appear in at least one posting list"
    );
    assert_eq!(
        searcher.check_posting(-1, None, None),
        Err(ErrorCode::KeyOverFlow)
    );
    assert_eq!(
        searcher.check_posting(999_999, None, None),
        Err(ErrorCode::KeyOverFlow)
    );

    // Prepare head candidates for query 0
    let q_bytes = query_vs.get_vector(0).unwrap();
    let mut head_qr = QueryResult::new(q_bytes, 24, false);
    head_index.search_index(&mut head_qr, false).unwrap();
    for r in &mut head_qr.results {
        if r.vid >= 0 {
            r.vid = head_ids[r.vid as usize];
        }
    }

    // 6B. `search_index_iterative_scan` with `active_iterator_layer` + `with_meta`
    ws.reset_iterator_state(1, opts.max_check, opts.hash_exp);
    ws.active_iterator_layer = Some(0);
    ws.posting_ids = head_qr
        .results
        .iter()
        .filter(|r| r.vid >= 0)
        .map(|r| r.vid)
        .collect();
    let iter_query = QueryResult::new(q_bytes, 10, true);
    let mut scanned: Vec<BasicResult> = Vec::new();
    searcher
        .search_index_iterative_scan(&mut ws, &iter_query, &mut scanned, true)
        .expect("search_index_iterative_scan");
    assert!(!scanned.is_empty());

    let mut unique_vids = HashSet::new();
    for item in &scanned {
        assert!(item.vid >= 0 && (item.vid as usize) < num_vectors);
        assert!(
            unique_vids.insert(item.vid),
            "iterative_scan must deduplicate VIDs"
        );
        let expected_tag = if item.vid % 2 == 0 {
            b"even" as &[u8]
        } else {
            b"odd" as &[u8]
        };
        assert_eq!(item.meta.as_slice(), expected_tag);
    }

    // 6C. `search_iterative_next` (driving `search_index_without_parsing` + `search_next_in_posting`)
    //     with `ws.filter_func` keeping ONLY `"even"` metadata vectors!
    parent.init_workspace(&mut ws, true);
    ws.reset_iterator_state(1, opts.max_check, opts.hash_exp);
    ws.posting_ids.clear();
    ws.filter_func = Some(Arc::new(|meta_bytes: &[u8]| meta_bytes == b"even"));

    let mut yielded_even = Vec::new();
    loop {
        let mut step_qr = QueryResult::new(q_bytes, 1, false);
        match searcher.search_iterative_next(&mut ws, &head_qr, &mut step_qr) {
            Ok(()) => {
                let r = &step_qr.results[0];
                assert!(r.vid >= 0);
                assert_eq!(r.vid % 2, 0, "filter_func must allow only even VIDs");
                yielded_even.push(r.vid);
            }
            Err(ErrorCode::VectorNotFound) => break,
            Err(other) => panic!("unexpected iterative error: {other:?}"),
        }
    }
    assert!(
        yielded_even.len() >= 20,
        "iterative search with filter should yield filtered candidates from heads & postings"
    );
    let even_set: HashSet<SizeType> = yielded_even.iter().copied().collect();
    assert_eq!(
        even_set.len(),
        yielded_even.len(),
        "search_iterative_next must never yield duplicate VIDs"
    );
}
