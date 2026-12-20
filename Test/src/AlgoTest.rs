use byteorder::{LittleEndian, ReadBytesExt};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::{
    Dataset, DimensionType, DistCalcMethod, ErrorCode, IQuantizer, IndexAlgoType, MetadataSet,
    QuantizerType, QueryResult, SizeType, SptagResult, VectorElement, VectorIndex, VectorValueType,
};
use sptag::Core::Graph::{
    approximate_rng, create_instance, kmeans_clustering, load_index_from_folder,
    normalize_slice_exact, BKTNode, BKTree, BktIndex, Edge, GraphType, KDTNode, KDTree, KdtIndex,
    KmeansArgs, LabelSet, MemMetadataSet, NeighborhoodGraph,
};
use sptag::Core::Common::compute_distance;
use std::collections::HashSet;
use std::io::{Cursor, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tempfile::tempdir;

fn generate_clustered_dataset<T: VectorElement>(
    num_vectors: usize,
    num_queries: usize,
    dim: usize,
    method: DistCalcMethod,
    seed: u64,
) -> (Vec<T>, Vec<T>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let num_clusters = 16usize;
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in 0..num_clusters {
        for d in 0..dim {
            centers[c * dim + d] = match T::VALUE_TYPE {
                VectorValueType::UInt8 => {
                    // Give each cluster distinct directional subspace in positive orthant
                    if (c + d) % 3 == 0 {
                        rng.gen_range(130.0..240.0)
                    } else {
                        rng.gen_range(5.0..35.0)
                    }
                }
                VectorValueType::Int8 => rng.gen_range(-90.0..90.0),
                VectorValueType::Int16 => rng.gen_range(-10000.0..10000.0),
                _ => rng.gen_range(-10.0..10.0),
            };
        }
    }
    let spread = match T::VALUE_TYPE {
        VectorValueType::UInt8 => 14.0,
        VectorValueType::Int8 => 15.0,
        VectorValueType::Int16 => 1500.0,
        _ => 1.5,
    };

    let sample_point = |rng: &mut ChaCha8Rng| -> Vec<T> {
        let c = rng.gen_range(0..num_clusters);
        let mut raw = vec![0.0_f32; dim];
        for d in 0..dim {
            let noise: f32 = rng.gen_range(-spread..spread) + rng.gen_range(-spread..spread);
            raw[d] = centers[c * dim + d] + noise * 0.5;
        }
        raw.into_iter().map(T::from_f32).collect()
    };

    let mut base = Vec::with_capacity(num_vectors * dim);
    for _ in 0..num_vectors {
        base.extend(sample_point(&mut rng));
    }
    let mut queries = Vec::with_capacity(num_queries * dim);
    for _ in 0..num_queries {
        let mut q = sample_point(&mut rng);
        if method == DistCalcMethod::Cosine {
            normalize_slice_exact(&mut q, T::base_value());
        }
        queries.extend(q);
    }
    (base, queries)
}

fn brute_force_topk<T: VectorElement>(
    base: &[T],
    query: &[T],
    dim: usize,
    k: usize,
    method: DistCalcMethod,
) -> Vec<(SizeType, f32)> {
    let mut dists: Vec<(SizeType, f32)> = base
        .chunks_exact(dim)
        .enumerate()
        .map(|(vid, row)| (vid as SizeType, compute_distance(query, row, method)))
        .collect();
    dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    dists.truncate(k);
    dists
}

fn compute_recall_at_k<T: VectorElement>(
    index: &dyn VectorIndex,
    base: &[T],
    queries: &[T],
    dim: usize,
    k: usize,
    method: DistCalcMethod,
) -> f64 {
    let num_queries = queries.len() / dim;
    let mut hits = 0usize;
    let eps = 1e-3_f32;

    for q_idx in 0..num_queries {
        let q_slice = &queries[q_idx * dim..(q_idx + 1) * dim];
        let truth = brute_force_topk(base, q_slice, dim, k, method);
        let kth_truth_dist = truth.last().unwrap().1;
        let truth_ids: HashSet<SizeType> = truth.iter().map(|&(id, _)| id).collect();

        let mut qr = QueryResult::new(bytemuck::cast_slice(q_slice), k, false);
        index.search_index(&mut qr, false).unwrap();

        for r in &qr.results[..k] {
            if r.vid >= 0 && (truth_ids.contains(&r.vid) || r.dist <= kth_truth_dist + eps) {
                hits += 1;
            }
        }
    }
    (hits as f64) / ((num_queries * k) as f64)
}

// ============================================================================
// 1. Binary Layout & Low-Level Structure Tests (BKTree, KmeansArgs, KDTree, RNG/NNG, LabelSet)
// ============================================================================

#[test]
fn test_binary_layouts_and_kmeans_bktree_kdtree_public_api() {
    assert_eq!(
        std::mem::size_of::<BKTNode>(),
        3 * std::mem::size_of::<SizeType>()
    );
    assert_eq!(
        std::mem::size_of::<KDTNode>(),
        2 * std::mem::size_of::<SizeType>() + 8
    );

    // KmeansClustering + KmeansArgs public API (used by sptag-spann ExtraDynamicSearcher::Split)
    let dim = 8i32;
    let n = 64i32;
    let (vecs, _) =
        generate_clustered_dataset::<f32>(n as usize, 1, dim as usize, DistCalcMethod::L2, 7);
    let ds = Dataset::with_shape(n, dim, 64, 128, Some(&vecs));
    let mut local_indices: Vec<SizeType> = (0..n).collect();
    let mut kargs = KmeansArgs::<f32>::new(2, dim, n, 2, DistCalcMethod::L2, None);
    let num_clusters =
        kmeans_clustering(&ds, &mut local_indices, 0, n, &mut kargs, 100, 100.0, false, None);
    assert_eq!(num_clusters, 2);
    assert_eq!(kargs.counts[0] + kargs.counts[1], n);
    assert_eq!(
        local_indices[(kargs.counts[0] - 1) as usize],
        kargs.cluster_idx[0]
    );
    assert_eq!(local_indices[(n - 1) as usize], kargs.cluster_idx[1]);

    // BKTree exact C++ binary format check
    let mut bkt = BKTree::new();
    bkt.tree_number = 2;
    bkt.bkt_kmeans_k = 4;
    bkt.bkt_leaf_size = 4;
    bkt.build_trees(&ds, DistCalcMethod::L2, 2, None, None, true, None);
    assert!(bkt.size() > 0);

    let mut bkt_bytes = Vec::new();
    bkt.save_trees_to_writer(&mut bkt_bytes).unwrap();
    assert_eq!(bkt_bytes.len() as u64, bkt.buffer_size());

    let mut cursor = Cursor::new(&bkt_bytes);
    let saved_tree_num = cursor.read_i32::<LittleEndian>().unwrap();
    assert_eq!(saved_tree_num, 2);
    let s0 = cursor.read_i32::<LittleEndian>().unwrap();
    let s1 = cursor.read_i32::<LittleEndian>().unwrap();
    assert_eq!(s0, bkt.tree_starts()[0]);
    assert_eq!(s1, bkt.tree_starts()[1]);
    let node_cnt = cursor.read_i32::<LittleEndian>().unwrap();
    assert_eq!(node_cnt, bkt.size());

    let mut bkt_loaded = BKTree::new();
    bkt_loaded.load_trees_from_bytes(&bkt_bytes).unwrap();
    assert_eq!(bkt_loaded.nodes(), bkt.nodes());

    // KDTree exact C++ binary format check
    let mut kdt = KDTree::new();
    kdt.tree_number = 2;
    kdt.build_trees(&ds, 2, None, None);
    let mut kdt_bytes = Vec::new();
    kdt.save_trees_to_writer(&mut kdt_bytes).unwrap();
    assert_eq!(kdt_bytes.len() as u64, kdt.buffer_size());
    let mut kdt_loaded = KDTree::new();
    kdt_loaded.load_trees_from_bytes(&kdt_bytes).unwrap();
    assert_eq!(kdt_loaded.nodes(), kdt.nodes());

    // LabelSet exact C++ binary format check
    let ls = LabelSet::new();
    ls.initialize(10, 8, 32, sptag::Core::Graph::InvalidIDBehavior::AlwaysContains);
    assert!(ls.insert(3));
    assert!(!ls.insert(3));
    assert!(ls.insert(7));
    assert_eq!(ls.count(), 2);
    let mut ls_bytes = Vec::new();
    ls.save_to_writer(&mut ls_bytes).unwrap();
    assert_eq!(ls_bytes.len() as u64, ls.buffer_size());
    let ls2 = LabelSet::new();
    ls2.load_from_reader(
        &mut Cursor::new(&ls_bytes),
        8,
        32,
        sptag::Core::Graph::InvalidIDBehavior::AlwaysContains,
    )
    .unwrap();
    assert_eq!(ls2.count(), 2);
    assert!(ls2.contains(3));
    assert!(ls2.contains(7));
    assert!(!ls2.contains(2));
    assert!(ls2.reset(3));
    assert!(!ls2.contains(3));
    assert_eq!(ls2.count(), 1);

    // NeighborhoodGraph NNG & RNG creation
    let nng = NeighborhoodGraph::create_instance("NNG").unwrap();
    assert_eq!(nng.config.read().graph_type, GraphType::NNG);
    let rng_graph = NeighborhoodGraph::create_instance("RNG").unwrap();
    assert_eq!(rng_graph.config.read().graph_type, GraphType::RNG);
}

// ============================================================================
// 2. Recall@10 >= 0.95 Across f32, i8, u8, i16 x L2 & Cosine for BKT & KDT
// ============================================================================

fn run_recall_case<T: VectorElement>(algo: IndexAlgoType, method: DistCalcMethod, seed: u64) {
    let n = 1000usize;
    let q = 40usize;
    let dim = 32usize;
    let k = 10usize;
    let (base, queries) = generate_clustered_dataset::<T>(n, q, dim, method, seed);

    let index = create_instance(algo, T::VALUE_TYPE).unwrap();
    let method_str = match method {
        DistCalcMethod::L2 => "L2",
        _ => "Cosine",
    };
    index.set_parameter("DistCalcMethod", method_str, None).unwrap();
    index.set_parameter("NumberOfThreads", "4", None).unwrap();
    index.set_parameter("CEF", "250", None).unwrap();
    index.set_parameter("MaxCheckForRefineGraph", "2048", None).unwrap();
    if algo == IndexAlgoType::KDT {
        index.set_parameter("KDTNumber", "2", None).unwrap();
    }

    // Pass unnormalized base with normalized=false so Cosine auto-normalization is exercised
    index
        .build_index(
            bytemuck::cast_slice(&base),
            n as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();

    let mut truth_base = base;
    if method == DistCalcMethod::Cosine {
        for row in truth_base.chunks_mut(dim) {
            normalize_slice_exact(row, T::base_value());
        }
    }

    let recall = compute_recall_at_k(index.as_ref(), &truth_base, &queries, dim, k, method);
    assert!(
        recall >= 0.95,
        "Recall@10 too low for {:?} {:?} {:?}: {:.4}",
        algo,
        T::VALUE_TYPE,
        method,
        recall
    );
}

#[test]
fn test_bkt_recall_matrix_all_types_and_metrics() {
    run_recall_case::<u8>(IndexAlgoType::BKT, DistCalcMethod::Cosine, 106);
    run_recall_case::<f32>(IndexAlgoType::BKT, DistCalcMethod::L2, 101);
    run_recall_case::<f32>(IndexAlgoType::BKT, DistCalcMethod::Cosine, 102);
    run_recall_case::<i8>(IndexAlgoType::BKT, DistCalcMethod::L2, 103);
    run_recall_case::<i8>(IndexAlgoType::BKT, DistCalcMethod::Cosine, 104);
    run_recall_case::<u8>(IndexAlgoType::BKT, DistCalcMethod::L2, 105);
    run_recall_case::<i16>(IndexAlgoType::BKT, DistCalcMethod::L2, 107);
    run_recall_case::<i16>(IndexAlgoType::BKT, DistCalcMethod::Cosine, 108);
}

#[test]
fn test_kdt_recall_matrix_all_types_and_metrics() {
    run_recall_case::<f32>(IndexAlgoType::KDT, DistCalcMethod::L2, 201);
    run_recall_case::<f32>(IndexAlgoType::KDT, DistCalcMethod::Cosine, 202);
    run_recall_case::<i8>(IndexAlgoType::KDT, DistCalcMethod::L2, 203);
    run_recall_case::<i8>(IndexAlgoType::KDT, DistCalcMethod::Cosine, 204);
    run_recall_case::<u8>(IndexAlgoType::KDT, DistCalcMethod::L2, 205);
    run_recall_case::<u8>(IndexAlgoType::KDT, DistCalcMethod::Cosine, 206);
    run_recall_case::<i16>(IndexAlgoType::KDT, DistCalcMethod::L2, 207);
    run_recall_case::<i16>(IndexAlgoType::KDT, DistCalcMethod::Cosine, 208);
}

#[test]
fn test_sequential_tpt_and_bkt_build_and_bfs_options() {
    let n = 1100usize;
    let q = 25usize;
    let dim = 24usize;
    let (base, queries) = generate_clustered_dataset::<f32>(n, q, dim, DistCalcMethod::L2, 303);

    let bkt = BktIndex::<f32>::new();
    bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    bkt.set_parameter("NumberOfThreads", "4", None).unwrap();
    bkt.set_parameter("ParallelBKTBuild", "false", None).unwrap();
    bkt.set_parameter("ParallelTPTBuild", "false", None).unwrap();
    bkt.set_parameter("EnableBfs", "1", None).unwrap();
    bkt.set_parameter("EnableRebuild", "1", None).unwrap();
    bkt.build_index_typed(&base, n as SizeType, dim as DimensionType, false)
        .unwrap();

    let recall = compute_recall_at_k(&bkt, &base, &queries, dim, 10, DistCalcMethod::L2);
    assert!(
        recall >= 0.95,
        "Sequential TPT/BKT + BFS recall: {:.4}",
        recall
    );
}

// ============================================================================
// 3. Port of AlgoTest.cpp (Build, Save/Load, Duplicate Add, Vector Delete, MetaMapping, AddOneByOne)
// ============================================================================

fn run_algo_test_flow(algo: IndexAlgoType) {
    let tmp = tempdir().unwrap();
    let folder = tmp.path().join("testindices");

    let n = 500i32;
    let q = 3i32;
    let m = 10i32;
    let k = 3usize;

    let mut vec_data = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vec_data.push(i as f32);
        }
    }
    let mut query_data = Vec::with_capacity((q * m) as usize);
    for i in 0..q {
        for _ in 0..m {
            query_data.push((i * 2) as f32);
        }
    }
    let meta_entries: Vec<Vec<u8>> = (0..n).map(|i| i.to_string().into_bytes()).collect();
    let metaset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&meta_entries));

    // Phase 1: Build + Save + Load + Search
    let idx = create_instance(algo, VectorValueType::Float).unwrap();
    idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx.set_parameter("NumberOfThreads", "4", None).unwrap();
    idx.set_metadata(Some(metaset.clone()));
    idx.build_index(bytemuck::cast_slice(&vec_data), n, m, false)
        .unwrap();
    idx.save_index_to_folder(&folder).unwrap();

    assert!(folder.join("indexloader.ini").exists());
    assert!(folder.join("vectors.bin").exists());
    assert!(folder.join("tree.bin").exists());
    assert!(folder.join("graph.bin").exists());
    assert!(folder.join("deletes.bin").exists());
    assert!(folder.join("metadata.bin").exists());
    assert!(folder.join("metadataIndex.bin").exists());

    let check_truth = |loaded: &Arc<dyn VectorIndex>, expected_per_q: &[&[&str]]| {
        for qi in 0..(q as usize) {
            let qslice = &query_data[qi * (m as usize)..(qi + 1) * (m as usize)];
            let mut res = QueryResult::new(bytemuck::cast_slice(qslice), k, true);
            loaded.search_index(&mut res, false).unwrap();
            let got: HashSet<String> = res
                .results
                .iter()
                .take(k)
                .map(|r| String::from_utf8(r.meta.clone()).unwrap())
                .collect();
            for &exp in expected_per_q[qi] {
                assert!(
                    got.contains(exp),
                    "Algo {:?} q={} expected '{}' in {:?}",
                    algo,
                    qi,
                    exp,
                    got
                );
            }
        }
    };

    let loaded1 = load_index_from_folder(&folder).unwrap();
    check_truth(
        &loaded1,
        &[&["0", "1", "2"], &["2", "1", "3"], &["4", "3", "5"]],
    );

    // Phase 2: Add duplicate batch (without meta mapping) -> Save -> Load -> Search
    loaded1
        .add_index(
            bytemuck::cast_slice(&vec_data),
            n,
            m,
            Some(metaset.clone()),
            false,
            false,
        )
        .unwrap();
    loaded1.save_index_to_folder(&folder).unwrap();

    let loaded2 = load_index_from_folder(&folder).unwrap();
    check_truth(&loaded2, &[&["0", "1"], &["2", "1"], &["4", "3"]]);

    // Phase 3: Delete query vectors (0, 2, 4) -> Save -> Load -> Search
    loaded2
        .delete_index_by_vectors(bytemuck::cast_slice(&query_data), q)
        .unwrap();
    loaded2.save_index_to_folder(&folder).unwrap();

    let loaded3 = load_index_from_folder(&folder).unwrap();
    check_truth(&loaded3, &[&["1", "3"], &["1", "3"], &["3", "5"]]);

    // Phase 4: Build with MetaMapping (with_meta_index = true) + Add duplicate batch replaces old IDs
    let folder_mm = tmp.path().join("testindices_mm");
    let idx_mm = create_instance(algo, VectorValueType::Float).unwrap();
    idx_mm.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx_mm.set_parameter("NumberOfThreads", "4", None).unwrap();
    idx_mm
        .add_index(
            bytemuck::cast_slice(&vec_data),
            n,
            m,
            Some(metaset.clone()),
            true,
            false,
        )
        .unwrap();
    idx_mm.save_index_to_folder(&folder_mm).unwrap();

    let loaded_mm = load_index_from_folder(&folder_mm).unwrap();
    loaded_mm
        .add_index(
            bytemuck::cast_slice(&vec_data),
            n,
            m,
            Some(metaset.clone()),
            true,
            false,
        )
        .unwrap();
    assert!(loaded_mm.need_refine());
    loaded_mm.save_index_to_folder(&folder_mm).unwrap();

    let loaded_mm2 = load_index_from_folder(&folder_mm).unwrap();
    assert_eq!(loaded_mm2.get_num_samples(), n);
    check_truth(
        &loaded_mm2,
        &[&["0", "1", "2"], &["2", "1", "3"], &["4", "3", "5"]],
    );

    // Phase 5: AddOneByOne with low AddCountForRebuild to exercise background tree rebuild
    let folder_obo = tmp.path().join("testindices_obo");
    let idx_obo = create_instance(algo, VectorValueType::Float).unwrap();
    idx_obo.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx_obo
        .set_parameter("AddCountForRebuild", "60", None)
        .unwrap();
    let one_n = 180i32;
    for i in 0..one_n {
        let single_vec = &vec_data[(i * m) as usize..((i + 1) * m) as usize];
        let single_meta: Arc<dyn MetadataSet> =
            Arc::new(MemMetadataSet::from_entries([i.to_string().into_bytes()]));
        idx_obo
            .add_index(
                bytemuck::cast_slice(single_vec),
                1,
                m,
                Some(single_meta),
                true,
                false,
            )
            .unwrap();
    }
    idx_obo.save_index_to_folder(&folder_obo).unwrap();
    let loaded_obo = load_index_from_folder(&folder_obo).unwrap();
    check_truth(
        &loaded_obo,
        &[&["0", "1", "2"], &["2", "1", "3"], &["4", "3", "5"]],
    );
}

#[test]
fn test_algo_bkt_and_kdt() {
    run_algo_test_flow(IndexAlgoType::BKT);
    run_algo_test_flow(IndexAlgoType::KDT);
}

// ============================================================================
// 4. Two-Phase Head Insertion (add_index_id + add_index_idx), Reset, Refine old_to_new, MaxDistRatio
// ============================================================================

fn verify_two_phase_add_delete_reset_refine(algo: IndexAlgoType) {
    let dim = 16usize;
    let initial_n = 400usize;
    let extra_n = 100usize;
    let q_n = 25usize;
    let (all_vecs, queries) =
        generate_clustered_dataset::<f32>(initial_n + extra_n, q_n, dim, DistCalcMethod::L2, 555);

    let init_vecs = &all_vecs[..initial_n * dim];
    let extra_vecs = &all_vecs[initial_n * dim..];

    let index = create_instance(algo, VectorValueType::Float).unwrap();
    index.set_parameter("DistCalcMethod", "L2", None).unwrap();
    index.set_parameter("NumberOfThreads", "4", None).unwrap();
    index
        .build_index(
            bytemuck::cast_slice(init_vecs),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();

    let (begin, end) = index
        .add_index_id(
            bytemuck::cast_slice(extra_vecs),
            extra_n as SizeType,
            dim as DimensionType,
        )
        .unwrap();
    assert_eq!(begin, initial_n as SizeType);
    assert_eq!(end, (initial_n + extra_n) as SizeType);
    index.add_index_idx(begin, end).unwrap();
    assert_eq!(index.get_num_samples(), (initial_n + extra_n) as SizeType);

    let recall =
        compute_recall_at_k(index.as_ref(), &all_vecs, &queries, dim, 10, DistCalcMethod::L2);
    assert!(
        recall >= 0.95,
        "{:?} recall after two-phase add: {:.4}",
        algo,
        recall
    );

    let target_vid: SizeType = (initial_n + 17) as SizeType;
    assert!(index.contain_sample(target_vid));
    index.delete_index_by_id(target_vid).unwrap();
    assert!(!index.contain_sample(target_vid));
    assert_eq!(
        index.delete_index_by_id(target_vid),
        Err(ErrorCode::VectorNotFound)
    );

    let exact_vec = &all_vecs[(target_vid as usize) * dim..(target_vid as usize + 1) * dim];
    let mut qr = QueryResult::new(bytemuck::cast_slice(exact_vec), 5, false);
    index.search_index(&mut qr, false).unwrap();
    assert!(qr.results.iter().all(|r| r.vid != target_vid));

    index.reset_index_by_id(target_vid).unwrap();
    assert!(index.contain_sample(target_vid));
    qr.reset();
    index.search_index(&mut qr, false).unwrap();
    assert_eq!(qr.results[0].vid, target_vid);

    let total_n = initial_n + extra_n;
    let mut deleted_set = HashSet::new();
    for id in (0..total_n as SizeType).step_by(3) {
        index.delete_index_by_id(id).unwrap();
        deleted_set.insert(id);
    }

    let mut old_to_new = Vec::new();
    let refined = index.refine_index(Some(&mut old_to_new)).unwrap();
    let expected_live = total_n - deleted_set.len();
    assert_eq!(refined.get_num_samples(), expected_live as SizeType);
    assert_eq!(old_to_new.len(), total_n);

    let mut seen_new_ids = HashSet::new();
    for old_id in 0..(total_n as SizeType) {
        let mapped = old_to_new[old_id as usize];
        if deleted_set.contains(&old_id) {
            assert_eq!(mapped, -1);
        } else {
            assert!(mapped >= 0 && mapped < expected_live as SizeType);
            assert!(seen_new_ids.insert(mapped));
            assert_eq!(
                refined.get_sample_bytes(mapped),
                index.get_sample_bytes(old_id)
            );
        }
    }

    refined.set_parameter("MaxDistRatio", "1.5", None).unwrap();
    let mut qr_ratio = QueryResult::new(bytemuck::cast_slice(&queries[..dim]), 10, false);
    refined.search_index(&mut qr_ratio, false).unwrap();
    assert!(qr_ratio.results[0].vid >= 0);
}

#[test]
fn test_two_phase_add_delete_reset_and_refine_mapping() {
    verify_two_phase_add_delete_reset_refine(IndexAlgoType::BKT);
    verify_two_phase_add_delete_reset_refine(IndexAlgoType::KDT);
}

// ============================================================================
// 5. Quantizer Attachment: Strict ADC vs SDC Discipline Test
// ============================================================================

struct CheckedScalarQuantizer {
    dim: DimensionType,
    enable_adc: AtomicBool,
    pub invalid_adc_calls: AtomicUsize,
}

impl CheckedScalarQuantizer {
    const ADC_MAGIC: u32 = 0xADC0_BEEF;

    fn new(dim: DimensionType) -> Self {
        Self {
            dim,
            enable_adc: AtomicBool::new(true),
            invalid_adc_calls: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn decode_byte(b: u8) -> f32 {
        (b as f32 - 128.0) * 0.1
    }

    #[inline]
    fn encode_float(v: f32) -> u8 {
        ((v * 10.0).round() + 128.0).clamp(0.0, 255.0) as u8
    }
}

impl IQuantizer for CheckedScalarQuantizer {
    fn l2_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let d = self.dim as usize;
        let mut acc = 0.0_f32;
        for i in 0..d {
            let diff = Self::decode_byte(p_x[i]) - Self::decode_byte(p_y[i]);
            acc += diff * diff;
        }
        acc
    }

    fn l2_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        if self.get_enable_adc() {
            if p_query_or_code.len() != self.quantize_size() {
                self.invalid_adc_calls.fetch_add(1, Ordering::Relaxed);
                return self.l2_distance_sdc(p_query_or_code, p_stored_code);
            }
            let magic = u32::from_le_bytes(p_query_or_code[..4].try_into().unwrap());
            if magic != Self::ADC_MAGIC {
                self.invalid_adc_calls.fetch_add(1, Ordering::Relaxed);
            }
            let d = self.dim as usize;
            let q_floats: &[f32] = bytemuck::cast_slice(&p_query_or_code[4..4 + d * 4]);
            let mut acc = 0.0_f32;
            for i in 0..d {
                let diff = q_floats[i] - Self::decode_byte(p_stored_code[i]);
                acc += diff * diff;
            }
            acc
        } else {
            self.l2_distance_sdc(p_query_or_code, p_stored_code)
        }
    }

    fn cosine_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.l2_distance_sdc(p_x, p_y)
    }

    fn cosine_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        self.l2_distance(p_query_or_code, p_stored_code)
    }

    fn quantize_vector(&self, raw_vec: &[u8], vec_out: &mut [u8], adc: bool) {
        let d = self.dim as usize;
        let floats: &[f32] = bytemuck::cast_slice(&raw_vec[..d * 4]);
        if adc && self.get_enable_adc() {
            vec_out[..4].copy_from_slice(&Self::ADC_MAGIC.to_le_bytes());
            vec_out[4..4 + d * 4].copy_from_slice(&raw_vec[..d * 4]);
        } else {
            for i in 0..d {
                vec_out[i] = Self::encode_float(floats[i]);
            }
        }
    }

    fn quantize_size(&self) -> usize {
        if self.get_enable_adc() {
            4 + (self.dim as usize) * 4
        } else {
            self.dim as usize
        }
    }

    fn reconstruct_vector(&self, qvec: &[u8], vec_out: &mut [u8]) {
        let d = self.dim as usize;
        let out_f: &mut [f32] = bytemuck::cast_slice_mut(&mut vec_out[..d * 4]);
        for i in 0..d {
            out_f[i] = Self::decode_byte(qvec[i]);
        }
    }

    fn reconstruct_size(&self) -> usize {
        (self.dim as usize) * 4
    }

    fn reconstruct_dim(&self) -> DimensionType {
        self.dim
    }

    fn num_subvectors(&self) -> DimensionType {
        self.dim
    }

    fn buffer_size(&self) -> u64 {
        8
    }

    fn save_quantizer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_all(&self.dim.to_le_bytes())?;
        Ok(())
    }

    fn get_enable_adc(&self) -> bool {
        self.enable_adc.load(Ordering::Acquire)
    }

    fn set_enable_adc(&self, enable_adc: bool) {
        self.enable_adc.store(enable_adc, Ordering::Release);
    }

    fn quantizer_type(&self) -> QuantizerType {
        QuantizerType::PQQuantizer
    }

    fn reconstruct_type(&self) -> VectorValueType {
        VectorValueType::Float
    }

    fn get_base(&self) -> i32 {
        1
    }
}

#[test]
fn test_quantized_bkt_and_kdt_strict_sdc_vs_adc() {
    let dim = 8usize;
    let n = 200usize;
    let (raw_f32, _) = generate_clustered_dataset::<f32>(n + 20, 5, dim, DistCalcMethod::L2, 777);
    let build_raw = &raw_f32[..n * dim];
    let add_raw = &raw_f32[n * dim..];

    for algo in [IndexAlgoType::BKT, IndexAlgoType::KDT] {
        let quant = Arc::new(CheckedScalarQuantizer::new(dim as DimensionType));
        let quant_dyn: Arc<dyn IQuantizer> = quant.clone();

        let idx = create_instance(algo, VectorValueType::UInt8).unwrap();
        idx.set_quantizer(Some(quant_dyn.clone()));
        idx.set_quantizer_adc(true);
        idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
        idx.set_parameter("NeighborhoodSize", "8", None).unwrap();
        idx.set_parameter("TPTNumber", "2", None).unwrap();
        idx.set_parameter("MaxCheck", "256", None).unwrap();

        idx.build_index(
            bytemuck::cast_slice(build_raw),
            n as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();
        assert_eq!(quant.invalid_adc_calls.load(Ordering::Relaxed), 0);

        idx.add_index(
            bytemuck::cast_slice(add_raw),
            20,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .unwrap();
        assert_eq!(quant.invalid_adc_calls.load(Ordering::Relaxed), 0);

        for enable_adc in [true, false] {
            idx.set_quantizer_adc(enable_adc);
            let target_id = 42usize;
            let q_slice = &raw_f32[target_id * dim..(target_id + 1) * dim];
            let mut qr = QueryResult::new(bytemuck::cast_slice(q_slice), 8, false);
            idx.search_index(&mut qr, false).unwrap();
            assert!(
                qr.results.iter().any(|r| r.vid == target_id as SizeType),
                "Quantized {:?} (adc={}) did not find exact target",
                algo,
                enable_adc
            );
        }
        idx.set_quantizer_adc(true);

        let mut codes = vec![0u8; n * dim];
        for i in 0..n {
            quant.quantize_vector(
                bytemuck::cast_slice(&build_raw[i * dim..(i + 1) * dim]),
                &mut codes[i * dim..(i + 1) * dim],
                false,
            );
        }
        let mut selections = vec![Edge::default(); n * 4];
        approximate_rng(
            idx.as_ref(),
            &codes,
            n as SizeType,
            dim,
            &HashSet::new(),
            16,
            &mut selections,
            4,
            2,
            1.0,
        );
        assert_eq!(quant.invalid_adc_calls.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn test_pq_and_opq_inner_product_and_accurate_distance() {
    use sptag::Core::Common::{load_quantizer_from_bytes, OPQQuantizer, PQQuantizer};
    use sptag::Quantizer::{train_opq_with_options, train_pq_with_options, OPQTrainOptions, PQTrainOptions};

    let n = 64usize;
    let dim = 16usize;
    let m = 4i32;
    let ks = 16usize;
    let mut data = vec![0.0_f32; n * dim];
    for i in 0..n {
        let mut norm_sq = 0.0_f32;
        for d in 0..dim {
            let val = (((i * 13 + d * 7) % 29) as f32 - 14.0) / 14.0;
            data[i * dim + d] = val;
            norm_sq += val * val;
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-6);
        for d in 0..dim {
            data[i * dim + d] *= inv;
        }
    }

    // 1. PQ with InnerProduct: verify 1-byte DistCalcMethod persistence + ADC/SDC agreement
    let pq_opts = PQTrainOptions {
        max_iters: 15,
        training_samples: n,
        seed: 7,
        dist_calc_method: DistCalcMethod::InnerProduct,
    };
    let pq: PQQuantizer<f32> =
        train_pq_with_options(&data, n, dim as i32, m, ks, true, &pq_opts).unwrap();
    assert_eq!(pq.dist_calc_method(), DistCalcMethod::InnerProduct);

    let mut serialized = Vec::new();
    pq.save_quantizer(&mut serialized).unwrap();
    assert_eq!(serialized.len() as u64, pq.buffer_size());
    let loaded_pq = load_quantizer_from_bytes(&serialized).unwrap().unwrap();

    let mut code0 = vec![0u8; m as usize];
    let mut code1 = vec![0u8; m as usize];
    loaded_pq.set_enable_adc(false);
    loaded_pq.quantize_vector(bytemuck::cast_slice(&data[0..dim]), &mut code0, false);
    loaded_pq.quantize_vector(bytemuck::cast_slice(&data[dim..2 * dim]), &mut code1, false);
    let sdc_dist = loaded_pq.cosine_distance_sdc(&code0, &code1);

    let mut rec0 = vec![0.0_f32; dim];
    loaded_pq.reconstruct_vector(&code0, bytemuck::cast_slice_mut(&mut rec0));
    loaded_pq.set_enable_adc(true);
    let mut adc_q = vec![0u8; loaded_pq.quantize_size()];
    loaded_pq.quantize_vector(bytemuck::cast_slice(&rec0), &mut adc_q, true);
    let adc_dist = loaded_pq.cosine_distance(&adc_q, &code1);
    assert!(
        (adc_dist - sdc_dist).abs() < 1e-4,
        "PQ IP ADC ({adc_dist}) != SDC ({sdc_dist})"
    );

    // 2. OPQ with InnerProduct: verify binary roundtrip + ADC/SDC agreement
    let opq_opts = OPQTrainOptions {
        opq_iters: 4,
        kmeans_iters: 10,
        training_samples: n,
        seed: 11,
        dist_calc_method: DistCalcMethod::InnerProduct,
    };
    let opq: OPQQuantizer<f32> =
        train_opq_with_options(&data, n, dim as i32, m, ks, true, &opq_opts).unwrap();
    let mut opq_bytes = Vec::new();
    opq.save_quantizer(&mut opq_bytes).unwrap();
    assert_eq!(opq_bytes.len() as u64, opq.buffer_size());
    let loaded_opq = load_quantizer_from_bytes(&opq_bytes).unwrap().unwrap();
    loaded_opq.set_enable_adc(false);
    loaded_opq.quantize_vector(bytemuck::cast_slice(&data[0..dim]), &mut code0, false);
    loaded_opq.quantize_vector(bytemuck::cast_slice(&data[dim..2 * dim]), &mut code1, false);
    let opq_sdc = loaded_opq.cosine_distance_sdc(&code0, &code1);
    loaded_opq.reconstruct_vector(&code0, bytemuck::cast_slice_mut(&mut rec0));
    loaded_opq.set_enable_adc(true);
    let mut opq_adc_q = vec![0u8; loaded_opq.quantize_size()];
    loaded_opq.quantize_vector(bytemuck::cast_slice(&rec0), &mut opq_adc_q, true);
    let opq_adc = loaded_opq.cosine_distance(&opq_adc_q, &code1);
    assert!(
        (opq_adc - opq_sdc).abs() < 1e-4,
        "OPQ IP ADC ({opq_adc}) != SDC ({opq_sdc})"
    );

    // 3. BKT & KDT `accurate_distance` under InnerProduct returns `1 - <x, y>` without Cosine norm scaling
    let x = [0.5_f32, 0.5_f32, 0.0_f32, 0.0_f32]; // ||x||^2 = 0.5 != 1.0
    let y = [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]; // <x, y> = 0.5 -> IP distance = 0.5
    let bkt = BktIndex::<f32>::new();
    bkt.set_parameter("DistCalcMethod", "InnerProduct", None).unwrap();
    bkt.build_index(bytemuck::cast_slice(&data[..4 * 4]), 4, 4, false).unwrap();
    let acc_bkt = bkt.accurate_distance(bytemuck::cast_slice(&x), bytemuck::cast_slice(&y));
    assert!((acc_bkt - 0.5).abs() < 1e-5, "BKT IP accurate_distance={acc_bkt}");

    let kdt = KdtIndex::<f32>::new();
    kdt.set_parameter("DistCalcMethod", "InnerProduct", None).unwrap();
    kdt.build_index(bytemuck::cast_slice(&data[..4 * 4]), 4, 4, false).unwrap();
    let acc_kdt = kdt.accurate_distance(bytemuck::cast_slice(&x), bytemuck::cast_slice(&y));
    assert!((acc_kdt - 0.5).abs() < 1e-5, "KDT IP accurate_distance={acc_kdt}");
}

#[test]
fn test_numa_clone_workspace_and_256d_i8_approximate_rng() {
    use sptag::Core::Common::neighborhood_graph::approximate_rng_with_options;

    let dim = 256usize;
    let n_heads = 160usize;
    let n_base = 600usize;
    let mut all_i8 = vec![0i8; (n_heads + n_base) * dim];
    for i in 0..(n_heads + n_base) {
        for d in 0..dim {
            all_i8[i * dim + d] = ((((i * 31 + d * 17) % 241) as i32) - 120) as i8;
        }
    }
    let head_bytes: &[u8] = bytemuck::cast_slice(&all_i8[..n_heads * dim]);
    let base_bytes: &[u8] = bytemuck::cast_slice(&all_i8[n_heads * dim..]);

    for algo in [IndexAlgoType::BKT, IndexAlgoType::KDT] {
        let idx = create_instance(algo, VectorValueType::Int8).unwrap();
        idx.set_parameter("DistCalcMethod", "InnerProduct", None).unwrap();
        idx.set_parameter("NeighborhoodSize", "16", None).unwrap();
        idx.set_parameter("TPTNumber", "2", None).unwrap();
        idx.set_parameter("MaxCheck", "128", None).unwrap();
        idx.build_index(head_bytes, n_heads as SizeType, dim as DimensionType, false)
            .unwrap();

        let add_row = &base_bytes[..dim];
        idx.add_index(add_row, 1, dim as DimensionType, None, false, false)
            .unwrap();
        idx.delete_index_by_id(5).unwrap();

        // Verify raw_sample_ptr matches get_sample_bytes across base and incremental blocks
        for vid in [0 as SizeType, 7, (n_heads as SizeType)] {
            let owned = idx.get_sample_bytes(vid).unwrap();
            let (ptr, len) = idx.raw_sample_ptr(vid).unwrap();
            let raw_slice = unsafe { std::slice::from_raw_parts(ptr, len) };
            assert_eq!(raw_slice, owned.as_slice());
        }

        // Verify clone_for_numa_node + search_with_workspace produce bit-identical results
        let replica = idx.clone_for_numa_node(0).unwrap();
        assert_eq!(replica.get_num_samples(), idx.get_num_samples());
        assert!(!replica.contain_sample(5));

        let mut ws = replica.create_search_workspace(16).unwrap();
        for q_i in 0..16 {
            let q = &base_bytes[q_i * dim..(q_i + 1) * dim];
            let mut qr_orig = QueryResult::new(q, 16, false);
            let mut qr_rep = QueryResult::new(q, 16, false);
            idx.search_index(&mut qr_orig, false).unwrap();
            replica.search_with_workspace(&mut qr_rep, &mut ws, false).unwrap();
            for k in 0..16 {
                assert_eq!(qr_orig.results[k].vid, qr_rep.results[k].vid);
                assert_eq!(
                    qr_orig.results[k].dist.to_bits(),
                    qr_rep.results[k].dist.to_bits()
                );
            }
        }

        // Verify 256D Int8 VNNI + CHUNK=256 multi-threaded approximate_rng_with_options matches 1T
        for backfill in [false, true] {
            let mut sel_1t = vec![Edge::default(); n_base * 8];
            let mut sel_4t = vec![Edge::default(); n_base * 8];
            approximate_rng_with_options(
                idx.as_ref(),
                base_bytes,
                n_base as SizeType,
                dim,
                &HashSet::new(),
                32,
                &mut sel_1t,
                8,
                1,
                1.0,
                backfill,
            );
            approximate_rng_with_options(
                replica.as_ref(),
                base_bytes,
                n_base as SizeType,
                dim,
                &HashSet::new(),
                32,
                &mut sel_4t,
                8,
                4,
                1.0,
                backfill,
            );
            for (e1, e2) in sel_1t.iter().zip(sel_4t.iter()) {
                assert_eq!(e1.node, e2.node, "node mismatch (algo={algo:?}, backfill={backfill})");
                assert_eq!(
                    e1.distance.to_bits(),
                    e2.distance.to_bits(),
                    "dist mismatch (algo={algo:?}, backfill={backfill})"
                );
            }
        }
    }
}

