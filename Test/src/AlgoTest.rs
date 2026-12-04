use byteorder::{LittleEndian, ReadBytesExt};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::{
    BasicResult, Dataset, DimensionType, DistCalcMethod, ErrorCode, IQuantizer, IndexAlgoType,
    MetadataSet, QuantizerType, QueryResult, SizeType, SptagResult, VectorElement, VectorIndex,
    VectorValueType,
};
use sptag::Core::Graph::{
    approximate_rng, create_instance, kmeans_clustering, load_index_from_folder,
    normalize_slice_exact, query_add_point, query_sort_result, BKTNode, BKTree, BktIndex, Edge,
    GraphType, KDTNode, KDTree, KdtIndex, KmeansArgs, LabelSet, MemMetadataSet, MultiIndexScan,
    NeighborhoodGraph, OptHashPosVector,
};
use sptag::Core::Common::compute_distance;
use std::collections::HashSet;
use std::io::{Cursor, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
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

// ============================================================================
// 6. Port of FilterTest.cpp
// ============================================================================

#[test]
fn test_filtered_search_bkt_and_kdt() {
    let n = 600i32;
    let m = 10i32;
    let mut vecs = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs.push(i as f32);
        }
    }
    let meta_entries: Vec<Vec<u8>> = (0..n).map(|i| i.to_string().into_bytes()).collect();
    let metaset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&meta_entries));

    for algo in [IndexAlgoType::BKT, IndexAlgoType::KDT] {
        let idx = create_instance(algo, VectorValueType::Float).unwrap();
        idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
        idx.set_metadata(Some(metaset.clone()));
        idx.build_index(bytemuck::cast_slice(&vecs), n, m, false)
            .unwrap();

        let filter = |meta: &[u8]| -> bool { meta != b"2" && meta != b"0" };
        for q_val in [0i32, 2, 4] {
            let qvec = vec![q_val as f32; m as usize];
            let mut res = QueryResult::new(bytemuck::cast_slice(&qvec), 3, true);
            idx.search_index_with_filter(&mut res, &filter, 0, false)
                .unwrap();
            for r in &res.results {
                assert!(r.vid >= 0);
                assert_ne!(r.meta, b"0");
                assert_ne!(r.meta, b"2");
            }
        }
    }
}

// ============================================================================
// 7. Port of IterativeScanTest.cpp
// ============================================================================

#[test]
fn test_iterative_scan_monotonic_and_recall() {
    let n = 1500i32;
    let m = 10i32;
    let mut vecs = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs.push(i as f32);
        }
    }
    let meta_entries: Vec<Vec<u8>> = (0..n).map(|i| i.to_string().into_bytes()).collect();
    let metaset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&meta_entries));

    let bkt = BktIndex::<f32>::new();
    bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    bkt.set_parameter("NumberOfThreads", "4", None).unwrap();
    bkt.build_index_with_metadata(
        bytemuck::cast_slice(&vecs),
        n,
        m,
        Some(metaset),
        false,
        false,
    )
    .unwrap();
    bkt.set_parameter("MaxCheck", "5", None).unwrap();

    let q0 = vec![0.0_f32; m as usize];
    let mut iter = bkt
        .get_iterator(bytemuck::cast_slice(&q0), false, None, 0)
        .unwrap();
    let mut collected_meta = Vec::new();
    for _ in 0..2 {
        let batch_res = iter.next(5);
        assert_eq!(batch_res.result_num, 5);
        for item in &batch_res.results {
            assert!(item.relax_mono);
            collected_meta.push(String::from_utf8(item.meta.clone()).unwrap());
        }
    }
    iter.close();
    let expected: Vec<String> = (0..10).map(|i| i.to_string()).collect();
    assert_eq!(collected_meta, expected);

    let rn = 1200usize;
    let rq = 10usize;
    let rdim = 32usize;
    let rk = 10usize;
    let (rbase, rqueries) = generate_clustered_dataset::<i8>(rn, rq, rdim, DistCalcMethod::L2, 888);
    let rbkt = BktIndex::<i8>::new();
    rbkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    rbkt.set_parameter("NumberOfThreads", "4", None).unwrap();
    rbkt.set_parameter("CEF", "250", None).unwrap();
    rbkt.build_index_typed(&rbase, rn as SizeType, rdim as DimensionType, false)
        .unwrap();

    // Also verify KdtIndex direct inherent get_iterator
    let rkdt = KdtIndex::<i8>::new();
    rkdt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    rkdt.set_parameter("CEF", "250", None).unwrap();
    rkdt.build_index_typed(&rbase, rn as SizeType, rdim as DimensionType, false)
        .unwrap();
    let mut kdt_it = rkdt
        .get_iterator(bytemuck::cast_slice(&rqueries[..rdim]), false, None, 0)
        .unwrap();
    let kdt_batch = kdt_it.next(5);
    assert_eq!(kdt_batch.result_num, 5);
    for w in kdt_batch.results.windows(2) {
        assert!(w[0].dist <= w[1].dist + 1e-5);
    }
    kdt_it.close();

    // Port of IterativeScanTest.cpp TestIterativeScanRandom: scan until relax_mono == true
    let mut hits = 0usize;
    for qi in 0..rq {
        let qslice = &rqueries[qi * rdim..(qi + 1) * rdim];
        let truth = brute_force_topk(&rbase, qslice, rdim, rk, DistCalcMethod::L2);
        let truth_ids: HashSet<SizeType> = truth.iter().map(|&(id, _)| id).collect();

        let mut it = rbkt
            .get_iterator(bytemuck::cast_slice(qslice), false, None, 0)
            .unwrap();
        let mut iter_qr = QueryResult::new(bytemuck::cast_slice(qslice), rk, false);
        let mut relax_mono = false;
        while !relax_mono {
            let res = it.next(4);
            if res.result_num == 0 {
                break;
            }
            // Within every yielded batch, items are ordered by ascending distance
            for w in res.results.windows(2) {
                assert!(w[0].dist <= w[1].dist + 1e-5);
            }
            for item in &res.results {
                relax_mono = item.relax_mono;
                query_add_point(&mut iter_qr, item.vid, item.dist);
            }
        }
        it.close();
        query_sort_result(&mut iter_qr);
        for item in &iter_qr.results {
            if truth_ids.contains(&item.vid) {
                hits += 1;
            }
        }
    }
    let iter_recall = (hits as f64) / ((rq * rk) as f64);
    assert!(
        iter_recall >= 0.95,
        "Iterative scan recall: {:.4}",
        iter_recall
    );
}

// ============================================================================
// 8. Port of DedupCandidateTest.cpp
// ============================================================================

#[test]
fn test_dedup_hash_table_collisions_growth_and_visibility() {
    let mut dedup = OptHashPosVector::new();
    dedup.init(16, 1);

    for id in 0..500 {
        assert!(
            !dedup.check_and_set(id),
            "First insertion of {} must return false",
            id
        );
    }
    for id in 0..500 {
        assert!(
            dedup.check_and_set(id),
            "Duplicate check of {} must return true after table growth",
            id
        );
    }
    dedup.clear();
    assert!(!dedup.check_and_set(0));

    let dim = 8usize;
    let n = 64usize;
    let (vecs, _) = generate_clustered_dataset::<u8>(n, 1, dim, DistCalcMethod::L2, 919);
    let bkt = BktIndex::<u8>::new();
    bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    bkt.build_index_typed(&vecs, n as SizeType, dim as DimensionType, false)
        .unwrap();

    for seq in 0..120 {
        let id = (seq % 8) as SizeType;
        let live = (seq % 3) != 0;
        if live {
            let _ = bkt.reset_index_by_id(id);
        } else {
            let _ = bkt.delete_index_by_id(id);
        }

        let target = &vecs[(id as usize) * dim..(id as usize + 1) * dim];
        let mut qr = QueryResult::new(target, 4, false);
        bkt.search_index(&mut qr, false).unwrap();

        let mut seen = HashSet::new();
        for r in &qr.results {
            if r.vid >= 0 {
                assert!(seen.insert(r.vid), "Duplicate VID {} in SearchIndex", r.vid);
            }
        }
        if live {
            assert_eq!(qr.results[0].vid, id);
        } else {
            assert!(qr.results.iter().all(|r| r.vid != id));
        }

        let mut it = bkt.get_iterator(target, false, None, 0).unwrap();
        let batch = it.next(4);
        let mut iter_seen = HashSet::new();
        for r in &batch.results {
            assert!(
                iter_seen.insert(r.vid),
                "Duplicate VID {} in ResultIterator",
                r.vid
            );
            if !live {
                assert_ne!(r.vid, id);
            }
        }
    }
}

// ============================================================================
// 9. Port of MultiIndexScanTest.cpp
// ============================================================================

#[test]
fn test_multi_index_scan_rank_fn_and_weighted() {
    let n = 500i32;
    let m = 10i32;
    let k = 5usize;

    let mut vecs0 = Vec::with_capacity((n * m) as usize);
    let mut vecs1 = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs0.push(i as f32);
            vecs1.push((n - 1 - i) as f32);
        }
    }

    let idx0 = create_instance(IndexAlgoType::BKT, VectorValueType::Float).unwrap();
    idx0.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx0.build_index(bytemuck::cast_slice(&vecs0), n, m, false)
        .unwrap();

    let idx1 = create_instance(IndexAlgoType::KDT, VectorValueType::Float).unwrap();
    idx1.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx1.build_index(bytemuck::cast_slice(&vecs1), n, m, false)
        .unwrap();

    let q0: Vec<u8> = bytemuck::cast_slice(&vec![100.0_f32; m as usize]).to_vec();
    let q1: Vec<u8> = bytemuck::cast_slice(&vec![399.0_f32; m as usize]).to_vec();

    let rank_sum = Arc::new(|dists: &[f32]| -> f32 { dists.iter().sum() });
    let mut scan = MultiIndexScan::new(
        vec![idx0.clone(), idx1.clone()],
        vec![q0.clone(), q1.clone()],
        k,
        Some(rank_sum),
        false,
        20,
        200,
    );

    let mut out = Vec::new();
    let mut res = BasicResult::default();
    while scan.next_result(&mut res) {
        out.push(res.clone());
    }
    scan.close();

    assert_eq!(out.len(), k);
    assert_eq!(out[0].vid, 100);
    assert!(out[0].dist < 1e-5);
    for w in out.windows(2) {
        assert!(w[0].dist <= w[1].dist + 1e-5);
    }

    let mut wscan = MultiIndexScan::with_weights(
        vec![idx0, idx1],
        vec![q0, q1],
        vec![0.7, 0.3],
        k,
        false,
        20,
        200,
    );
    let wresults: Vec<BasicResult> = (&mut wscan).collect();
    assert_eq!(wresults.len(), k);
    assert_eq!(wresults[0].vid, 100);
}

// ============================================================================
// 10. Port of ConcurrentTest.cpp (Multi-Threaded Search + Insert + Delete + Save)
// ============================================================================

fn run_concurrent_stress(algo: IndexAlgoType) {
    let tmp = tempdir().unwrap();
    let save_dir = tmp.path().join("concurrent_save");

    let n = 300usize;
    let m = 12usize;
    let (vecs, _) = generate_clustered_dataset::<f32>(n, 10, m, DistCalcMethod::L2, 2026);
    let metas: Vec<Vec<u8>> = (0..n).map(|i| format!("k_{}", i).into_bytes()).collect();

    let init_count = 120usize;
    let init_meta: Arc<dyn MetadataSet> =
        Arc::new(MemMetadataSet::from_entries(&metas[..init_count]));

    let index = create_instance(algo, VectorValueType::Float).unwrap();
    index.set_parameter("DistCalcMethod", "L2", None).unwrap();
    index.set_parameter("NumberOfThreads", "4", None).unwrap();
    index.set_parameter("DataBlockSize", "64", None).unwrap();
    index.set_parameter("DataCapacity", "65536", None).unwrap();
    index
        .set_parameter("AddCountForRebuild", "80", None)
        .unwrap();
    index
        .add_index(
            bytemuck::cast_slice(&vecs[..init_count * m]),
            init_count as SizeType,
            m as DimensionType,
            Some(init_meta),
            true,
            false,
        )
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let vecs_arc = Arc::new(vecs);
    let metas_arc = Arc::new(metas);

    std::thread::scope(|s| {
        for tid in 0..2usize {
            let idx = index.clone();
            let stop_f = stop.clone();
            let v = vecs_arc.clone();
            let mt = metas_arc.clone();
            s.spawn(move || {
                let mut cursor = init_count + tid;
                while !stop_f.load(Ordering::Relaxed) {
                    let pos = cursor % n;
                    let slice = &v[pos * m..(pos + 1) * m];
                    let single_meta: Arc<dyn MetadataSet> =
                        Arc::new(MemMetadataSet::from_entries([mt[pos].clone()]));
                    let _ = idx.add_index(
                        bytemuck::cast_slice(slice),
                        1,
                        m as DimensionType,
                        Some(single_meta),
                        true,
                        false,
                    );
                    cursor = cursor.wrapping_add(2);
                }
            });
        }

        {
            let idx = index.clone();
            let stop_f = stop.clone();
            s.spawn(move || {
                let mut id: SizeType = 5;
                while !stop_f.load(Ordering::Relaxed) {
                    let cur_max = idx.get_num_samples();
                    if cur_max > 20 {
                        let target = id % (cur_max / 2).max(1);
                        let _ = idx.delete_index_by_id(target);
                        if id % 3 == 0 {
                            let _ = idx.reset_index_by_id(target);
                        }
                    }
                    id = id.wrapping_add(7);
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
        }

        for tid in 0..2usize {
            let idx = index.clone();
            let stop_f = stop.clone();
            let v = vecs_arc.clone();
            s.spawn(move || {
                let mut q_idx = tid * 13;
                while !stop_f.load(Ordering::Relaxed) {
                    let pos = q_idx % n;
                    let qslice = &v[pos * m..(pos + 1) * m];
                    let mut qr = QueryResult::new(bytemuck::cast_slice(qslice), 5, true);
                    assert_eq!(idx.search_index(&mut qr, false), Ok(()));
                    q_idx = q_idx.wrapping_add(1);
                }
            });
        }

        {
            let idx = index.clone();
            let stop_f = stop.clone();
            let dir = save_dir.clone();
            s.spawn(move || {
                while !stop_f.load(Ordering::Relaxed) {
                    let _ = idx.save_index_to_folder(&dir);
                    let _ = idx.refine_index(None);
                    std::thread::sleep(Duration::from_millis(40));
                }
            });
        }

        std::thread::sleep(Duration::from_millis(800));
        stop.store(true, Ordering::Release);
    });

    assert!(index.get_num_samples() >= init_count as SizeType);
    let final_dir = tmp.path().join("final_saved");
    index.save_index_to_folder(&final_dir).unwrap();
    let reloaded = load_index_from_folder(&final_dir).unwrap();
    assert!(reloaded.get_num_samples() > 0);
}

#[test]
fn test_concurrent_bkt_and_kdt() {
    run_concurrent_stress(IndexAlgoType::BKT);
    run_concurrent_stress(IndexAlgoType::KDT);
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
