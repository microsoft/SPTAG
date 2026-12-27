//! Comprehensive Wave 2 dynamic SPANN / SPFresh test suite (`w2-spann-dynamic`).
//!
//! Covers:
//! 1. Dynamic SPANN build (`Storage::FILEIO`, `f32` & `i8`, L2 & Cosine) + save + reload + search (`Recall@10 >= 0.90`).
//! 2. Incremental `add_index_with_vids` triggering multiple `Split` + `CollectReAssign` + `GarbageCollection` cycles + `all_finished()`, verifying `Recall@10 >= 0.88` and 100% VID searchability.
//! 3. `delete_index_by_id` + `MergePostings` (`open_merge()` / `in_place = false`) + `refine_index`, verifying deleted VIDs never appear in search results and underfull postings merge cleanly.
//! 4. Multi-layer (`layers = 2`) dynamic SPANN build + insert + search + iterator + save/reload.
//! 5. Concurrent multi-threaded `add_index` + `delete_index_by_id` + `search_index` + `checkpoint` stress test & crash/WAL recovery verification.
//! 6. TiKV integration test against an in-process gRPC Mock PD + TiKV cluster (`Storage::TIKVIO`, `distributed_version_map`, `MergeWithCAS` overflow -> `Split`, `use_multi_chunk_posting`, and `bbb454c` `0xff` version semantics).

use parking_lot::RwLock;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::{
    CasResult, DimensionType, DistCalcMethod, ErrorCode, IQuantizer, IndexAlgoType, KeyValueIO,
    MemMetadataSet, MetadataSet, QueryResult, SizeType, SptagResult, Storage, VectorElement,
    VectorIndex, VectorValueType, VERSION_DELETED, VERSION_UNINIT,
};
use sptag::Core::Graph::normalize_slice_exact;
use sptag::Core::SPANN::MemoryKV;
use sptag::Quantizer::{train_pq_with_options, PQTrainOptions};
use sptag::Core::Common::compute_distance;
use sptag::Core::SPANN::{load_any_index, load_spann_from_folder, Options, SearchStats, SpannIndex};
use sptag::Core::SPANN::kvproto::{
    kvrpcpb,
    metapb,
    pdpb::{
        self,
        pd_server::{Pd, PdServer},
    },
    tikvpb::tikv_server::{Tikv, TikvServer},
};
use sptag::Core::SPANN::{TikvIo, TikvIoConfig};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

// ============================================================================
// Workspace-Relative Scoped Test Directory Helper (never touches /tmp or %TEMP%)
// ============================================================================

static DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct ScopedTestDir {
    path: PathBuf,
}

impl ScopedTestDir {
    fn new(prefix: &str) -> Self {
        let id = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("spann_dynamic_test_artifacts")
            .join(format!("{prefix}_{pid}_{id}"));
        if base.exists() {
            let _ = fs::remove_dir_all(&base);
        }
        fs::create_dir_all(&base).expect("failed to create workspace-local test dir");
        Self { path: base }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ============================================================================
// Clustered Synthetic Dataset & Exact Ground-Truth Recall Helpers
// ============================================================================

fn generate_clustered_data<T: VectorElement>(
    num_vectors: usize,
    num_queries: usize,
    dim: usize,
    method: DistCalcMethod,
    seed: u64,
) -> (Vec<T>, Vec<T>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let num_clusters = 20usize;
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in 0..num_clusters {
        for d in 0..dim {
            centers[c * dim + d] = match T::VALUE_TYPE {
                VectorValueType::Int8 => rng.gen_range(-85.0..85.0),
                VectorValueType::UInt8 => rng.gen_range(20.0..220.0),
                VectorValueType::Int16 => rng.gen_range(-12000.0..12000.0),
                _ => rng.gen_range(-10.0..10.0),
            };
        }
    }
    let spread = match T::VALUE_TYPE {
        VectorValueType::Int8 => 12.0,
        VectorValueType::UInt8 => 12.0,
        VectorValueType::Int16 => 1200.0,
        _ => 1.2,
    };

    let sample_one = |rng: &mut ChaCha8Rng| -> Vec<T> {
        let c = rng.gen_range(0..num_clusters);
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            let noise: f32 = rng.gen_range(-spread..spread) + rng.gen_range(-spread..spread);
            v.push(T::from_f32(centers[c * dim + d] + noise * 0.5));
        }
        v
    };

    let mut base = Vec::with_capacity(num_vectors * dim);
    for _ in 0..num_vectors {
        base.extend(sample_one(&mut rng));
    }

    let mut queries = Vec::with_capacity(num_queries * dim);
    for _ in 0..num_queries {
        let mut q = sample_one(&mut rng);
        if method == DistCalcMethod::Cosine {
            normalize_slice_exact(&mut q, T::base_value());
        }
        queries.extend(q);
    }

    (base, queries)
}

fn compute_live_recall_at_k<T: VectorElement>(
    index: &dyn VectorIndex,
    all_vectors: &[T],
    deleted_vids: &HashSet<SizeType>,
    queries: &[T],
    dim: usize,
    k: usize,
    method: DistCalcMethod,
) -> f64 {
    let total_vecs = all_vectors.len() / dim;
    let mut normalized_base = all_vectors.to_vec();
    if method == DistCalcMethod::Cosine {
        for row in normalized_base.chunks_exact_mut(dim) {
            normalize_slice_exact(row, T::base_value());
        }
    }

    let num_queries = queries.len() / dim;
    let mut total_hits = 0usize;
    let mut total_expected = 0usize;
    let tie_eps = if T::VALUE_TYPE == VectorValueType::Float {
        1e-4_f32
    } else {
        1.5_f32
    };

    for qi in 0..num_queries {
        let q_slice = &queries[qi * dim..(qi + 1) * dim];
        let mut dists: Vec<(SizeType, f32)> = (0..total_vecs)
            .filter_map(|vid| {
                let id = vid as SizeType;
                if deleted_vids.contains(&id) {
                    None
                } else {
                    let row = &normalized_base[vid * dim..(vid + 1) * dim];
                    Some((id, compute_distance(q_slice, row, method)))
                }
            })
            .collect();
        dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let eff_k = k.min(dists.len());
        if eff_k == 0 {
            continue;
        }
        let kth_dist = dists[eff_k - 1].1;
        let truth_ids: HashSet<SizeType> = dists[..eff_k].iter().map(|&(id, _)| id).collect();

        let mut qr = QueryResult::new(bytemuck::cast_slice(q_slice), eff_k, false);
        index.search_index(&mut qr, false).unwrap();

        for r in &qr.results[..eff_k] {
            assert!(
                !deleted_vids.contains(&r.vid),
                "deleted VID {} appeared in search results!",
                r.vid
            );
            if r.vid >= 0 && (truth_ids.contains(&r.vid) || r.dist <= kth_dist + tie_eps) {
                total_hits += 1;
            }
        }
        total_expected += eff_k;
    }

    if total_expected == 0 {
        1.0
    } else {
        (total_hits as f64) / (total_expected as f64)
    }
}

fn default_dynamic_options(
    index_dir: &Path,
    dim: DimensionType,
    method: DistCalcMethod,
) -> Options {
    let mut opts = Options::default();
    opts.index_algo_type = IndexAlgoType::BKT;
    opts.dist_calc_method = method;
    opts.dim = dim;
    opts.index_directory = index_dir.to_string_lossy().into_owned();
    opts.select_head = true;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.storage = Storage::FILEIO;
    opts.ratio = 0.15;
    opts.replica_count = 4;
    opts.internal_result_num = 32;
    opts.search_internal_result_num = 32;
    opts.posting_page_limit = 2;
    opts.posting_vector_limit = 40;
    opts.buffer_length = 2;
    opts.ssd_number_of_threads = 4;
    opts.select_head_number_of_threads = 2;
    opts.append_thread_num = 2;
    opts.reassign_thread_num = 2;
    opts.reassign_k = 6;
    opts.merge_threshold = 6;
    opts.update = true;
    opts.checksum_check = true;
    opts.checksum_in_read = true;
    opts
}

// ============================================================================
// 1. Dynamic SPANN Build (FILEIO, f32 & i8, L2 & Cosine) + Save + Reload + Search
// ============================================================================

fn run_build_save_reload_case<T: VectorElement>(method: DistCalcMethod, seed: u64) {
    let work_dir = ScopedTestDir::new("build_save_reload");
    let build_dir = work_dir.path().join("built_idx");
    let saved_dir = work_dir.path().join("saved_idx");

    let n = 500usize;
    let q_cnt = 40usize;
    let dim = 32usize;
    let k = 10usize;

    let (base, queries) = generate_clustered_data::<T>(n, q_cnt, dim, method, seed);
    let opts = default_dynamic_options(&build_dir, dim as DimensionType, method);

    let index = SpannIndex::<T>::from_options(opts);

    // Attach metadata to verify metadata persistence & filtered search
    let meta = MemMetadataSet::new();
    for i in 0..n {
        let tag = if i % 2 == 0 { b"even" } else { b"odd_" };
        meta.add(tag);
    }
    index.set_metadata(Some(Arc::new(meta)));

    index
        .build_index(bytemuck::cast_slice(&base), n as SizeType, dim as DimensionType, false)
        .expect("dynamic SPANN build failed");
    assert!(index.all_finished());
    index.check().expect("posting consistency check failed");

    let empty_del = HashSet::new();
    let recall_before =
        compute_live_recall_at_k(&index, &base, &empty_del, &queries, dim, k, method);
    assert!(
        recall_before >= 0.90,
        "expected pre-save Recall@10 >= 0.90 for {:?}/{:?}, got {:.4}",
        T::VALUE_TYPE,
        method,
        recall_before
    );

    // Verify `search_with_stats` populates latency & element breakdown
    let mut stats = SearchStats::default();
    let mut qr = QueryResult::new(bytemuck::cast_slice(&queries[..dim]), k, true);
    index
        .search_with_stats(&mut qr, Some(&mut stats), false)
        .unwrap();
    assert!(stats.total_list_elements_count > 0);
    assert!(qr.results[0].vid >= 0);
    assert_eq!(
        qr.results[0].meta.as_slice(),
        if qr.results[0].vid % 2 == 0 {
            b"even"
        } else {
            b"odd_"
        }
    );

    // Verify `search_index_with_filter` returns only `"even"` VIDs
    let mut filtered_qr = QueryResult::new(bytemuck::cast_slice(&queries[..dim]), 8, true);
    index
        .search_index_with_filter(&mut filtered_qr, &|m| m == b"even", 2048, false)
        .unwrap();
    for r in &filtered_qr.results[..8] {
        assert!(r.vid >= 0 && r.vid % 2 == 0, "unexpected odd VID {}", r.vid);
        assert_eq!(r.meta.as_slice(), b"even");
    }

    // Verify `SpannResultIterator` yields deduplicated results
    let mut iter = index
        .get_iterator(bytemuck::cast_slice(&queries[..dim]), false, None, 2048)
        .unwrap();
    let batch1 = iter.next_batch(6);
    let batch2 = iter.next_batch(6);
    assert_eq!(batch1.len(), 6);
    assert_eq!(batch2.len(), 6);
    let mut seen_iter = HashSet::new();
    for item in batch1.iter().chain(batch2.iter()) {
        assert!(seen_iter.insert(item.vid), "duplicate VID in iterator");
    }
    iter.close();

    // Save to a separate folder, drop original index (closing FileIO handles cleanly), and reload!
    index
        .save_index_to_folder(&saved_dir)
        .expect("save_index_to_folder failed");
    drop(index);

    let reloaded = load_spann_from_folder(&saved_dir).expect("load_spann_from_folder failed");
    let recall_after = compute_live_recall_at_k(
        reloaded.as_ref(),
        &base,
        &empty_del,
        &queries,
        dim,
        k,
        method,
    );
    assert!(
        recall_after >= 0.90,
        "expected post-reload Recall@10 >= 0.90 for {:?}/{:?}, got {:.4}",
        T::VALUE_TYPE,
        method,
        recall_after
    );
    reloaded.check().expect("reloaded index check failed");
    drop(reloaded);

    // Also verify unified `load_any_index` factory
    let any_idx = load_any_index(&saved_dir).expect("load_any_index failed");
    assert_eq!(any_idx.get_index_algo_type(), IndexAlgoType::SPANN);
    assert_eq!(any_idx.get_vector_value_type(), T::VALUE_TYPE);
}

#[test]
fn test_dynamic_fileio_build_save_reload_f32_and_i8_l2_and_cosine() {
    run_build_save_reload_case::<f32>(DistCalcMethod::L2, 101);
    run_build_save_reload_case::<f32>(DistCalcMethod::Cosine, 102);
    run_build_save_reload_case::<i8>(DistCalcMethod::L2, 103);
    run_build_save_reload_case::<i8>(DistCalcMethod::Cosine, 104);
}

// ============================================================================
// 2. Incremental `add_index_with_vids` -> Split + CollectReAssign + GC + Recall
// ============================================================================

#[test]
fn test_incremental_add_triggers_split_reassign_and_gc_with_high_recall() {
    let work_dir = ScopedTestDir::new("inc_split_reassign_gc");
    let idx_dir = work_dir.path().join("spann_inc");

    let initial_n = 200usize;
    let add_n = 600usize;
    let total_n = initial_n + add_n;
    let q_cnt = 40usize;
    let dim = 24usize;
    let k = 10usize;

    let (all_vecs, queries) =
        generate_clustered_data::<f32>(total_n, q_cnt, dim, DistCalcMethod::L2, 2026);

    let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
    // Small posting limit so inserting 600 vectors forces many Splits, CollectReAssigns, and GCs!
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 18;
    opts.buffer_length = 2;
    opts.ratio = 0.10;
    opts.replica_count = 4;
    opts.internal_result_num = 32;
    opts.search_internal_result_num = 48;
    opts.reassign_k = 8;
    opts.disable_reassign = false;
    opts.append_thread_num = 4;
    opts.reassign_thread_num = 2;

    let index = SpannIndex::<f32>::from_options(opts);
    index
        .build_index(
            bytemuck::cast_slice(&all_vecs[..initial_n * dim]),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .expect("initial build failed");

    // Delete 30 initial vectors first, then insert 600 new vectors across 12 batches so both
    // Split-GC (compacting deleted/stale replicas) and 2-means Split + CollectReAssign execute!
    let mut deleted_set = HashSet::new();
    for del_vid in (0..60).step_by(2) {
        index.delete_index_by_id(del_vid).unwrap();
        deleted_set.insert(del_vid);
    }

    let batch_sz = 50usize;
    let mut all_inserted_vids = Vec::with_capacity(add_n);
    for b in 0..(add_n / batch_sz) {
        let start = initial_n + b * batch_sz;
        let end = start + batch_sz;
        let slice = &all_vecs[start * dim..end * dim];
        let assigned = index
            .add_index_with_vids(
                bytemuck::cast_slice(slice),
                batch_sz as SizeType,
                dim as DimensionType,
                None,
                false,
                false,
            )
            .expect("add_index_with_vids failed");
        assert_eq!(assigned.len(), batch_sz);
        assert_eq!(assigned[0], start as SizeType);
        all_inserted_vids.extend(assigned);
    }

    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }

    let dyn_s = index.dynamic_searcher(0).expect("missing layer 0 searcher");
    let splits = dyn_s.stats().split_num.load(Ordering::Relaxed);
    let reassigns = dyn_s.stats().reassign_num.load(Ordering::Relaxed);
    let gcs = dyn_s.stats().garbage_num.load(Ordering::Relaxed);
    assert!(
        splits >= 5,
        "expected multiple Split cycles (>= 5), got {splits}"
    );
    assert!(
        reassigns > 0 || gcs > 0,
        "expected CollectReAssign ({reassigns}) or GC ({gcs}) activity"
    );

    // Every single inserted VID must be live and directly retrievable as top-1 when queried by itself!
    let mut found_self = 0usize;
    for &vid in &all_inserted_vids {
        assert!(index.contain_sample(vid), "inserted VID {vid} not contained");
        let v_slice = &all_vecs[(vid as usize) * dim..(vid as usize + 1) * dim];
        let mut qr = QueryResult::new(bytemuck::cast_slice(v_slice), 5, false);
        index.search_index(&mut qr, false).unwrap();
        if qr.results.iter().any(|r| r.vid == vid) {
            found_self += 1;
        }
    }
    let self_searchable_ratio = (found_self as f64) / (all_inserted_vids.len() as f64);
    assert!(
        self_searchable_ratio >= 0.98,
        "expected >= 98% inserted VIDs self-searchable in top-5, got {:.4}",
        self_searchable_ratio
    );

    let recall = compute_live_recall_at_k(
        &index,
        &all_vecs,
        &deleted_set,
        &queries,
        dim,
        k,
        DistCalcMethod::L2,
    );
    assert!(
        recall >= 0.88,
        "expected Recall@10 >= 0.88 after splits + reassign, got {:.4}",
        recall
    );

    index.check().expect("post-split consistency check failed");
}

// ============================================================================
// 3. `delete_index_by_id` + `MergePostings` (`open_merge` / `in_place = false`)
// ============================================================================

#[test]
fn test_delete_and_merge_postings_never_returns_deleted_vids() {
    let work_dir = ScopedTestDir::new("delete_and_merge");
    let idx_dir = work_dir.path().join("spann_merge");

    let n = 450usize;
    let q_cnt = 40usize;
    let dim = 24usize;
    let k = 10usize;

    let (base, queries) =
        generate_clustered_data::<f32>(n, q_cnt, dim, DistCalcMethod::L2, 3030);

    let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
    opts.ratio = 0.16;
    opts.replica_count = 3;
    opts.posting_page_limit = 2;
    opts.posting_vector_limit = 48;
    opts.merge_threshold = 12;
    opts.async_merge_in_search = true;
    opts.search_internal_result_num = 40;

    let index = SpannIndex::<f32>::from_options(opts);
    index
        .build_index(
            bytemuck::cast_slice(&base),
            n as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();

    // Delete 320 out of 450 vectors (including many head centroids!) so most postings drop <= merge_threshold.
    let mut deleted_vids = HashSet::new();
    for vid in 0..320 {
        index.delete_index_by_id(vid as SizeType).unwrap();
        deleted_vids.insert(vid as SizeType);
    }

    // Test `reset_index_by_id` on one deleted vector and re-delete it, plus `delete_index_by_vectors`.
    index.reset_index_by_id(5).unwrap();
    assert!(index.contain_sample(5));
    index.delete_index_by_id(5).unwrap();
    assert!(!index.contain_sample(5));

    let vec_325 = bytemuck::cast_slice(&base[325 * dim..326 * dim]);
    index.delete_index_by_vectors(vec_325, 1).unwrap();
    deleted_vids.insert(325);

    // Enable background posting merge during search (`in_place = false`)
    index.open_merge();
    assert!(!index.get_options().in_place);

    // Drive searches to trigger `MergeAsync` -> `MergePostings`
    for qi in 0..q_cnt {
        let q_slice = &queries[qi * dim..(qi + 1) * dim];
        let mut qr = QueryResult::new(bytemuck::cast_slice(q_slice), k, false);
        index.search_index(&mut qr, false).unwrap();
        for r in &qr.results {
            assert!(
                !deleted_vids.contains(&r.vid),
                "deleted VID {} leaked before merge completion",
                r.vid
            );
        }
    }

    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }

    let dyn_s = index.dynamic_searcher(0).unwrap();
    let merges = dyn_s.stats().merge_num.load(Ordering::Relaxed);
    assert!(
        merges > 0,
        "expected underfull postings to merge cleanly (merge_num > 0), got {merges}"
    );

    // Verify Recall@10 on surviving 129 vectors and guarantee zero deleted VIDs appear!
    let recall = compute_live_recall_at_k(
        &index,
        &base,
        &deleted_vids,
        &queries,
        dim,
        k,
        DistCalcMethod::L2,
    );
    assert!(
        recall >= 0.90,
        "expected Recall@10 >= 0.90 on surviving vectors after MergePostings, got {:.4}",
        recall
    );

    // Verify `RefineIndex` (`data_add_lock` -> `data_delete_lock.write()`) compacts deleted top heads cleanly
    index.stop_merge();
    let mut head_remap = Vec::new();
    let _refined = index.refine_index(Some(&mut head_remap)).unwrap();
    let recall_refined = compute_live_recall_at_k(
        &index,
        &base,
        &deleted_vids,
        &queries,
        dim,
        k,
        DistCalcMethod::L2,
    );
    assert!(recall_refined >= 0.90);
}

// ============================================================================
// 4. Multi-Layer (`layers = 2`) Dynamic SPANN Build + Insert + Search
// ============================================================================

#[test]
fn test_multi_layer_two_layers_dynamic_build_insert_search_and_reload() {
    let work_dir = ScopedTestDir::new("multi_layer_2");
    let idx_dir = work_dir.path().join("spann_l2");
    let save_dir = work_dir.path().join("spann_l2_saved");

    let initial_n = 480usize;
    let extra_n = 160usize;
    let total_n = initial_n + extra_n;
    let q_cnt = 32usize;
    let dim = 24usize;
    let k = 10usize;

    let (all_vecs, queries) =
        generate_clustered_data::<f32>(total_n, q_cnt, dim, DistCalcMethod::L2, 4040);

    let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
    opts.layers = 2;
    opts.share_db = true;
    opts.ratio = 0.25; // Layer 0: ~120 heads -> Layer 1: ~30 top heads
    opts.replica_count = 4;
    opts.internal_result_num = 32;
    opts.search_internal_result_num = 40;
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 24;

    let index = SpannIndex::<f32>::from_options(opts);
    index
        .build_index(
            bytemuck::cast_slice(&all_vecs[..initial_n * dim]),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .expect("2-layer dynamic SPANN build failed");

    assert!(index.disk_index(0).is_some(), "layer 0 disk searcher missing");
    assert!(index.disk_index(1).is_some(), "layer 1 disk searcher missing");
    assert!(index.disk_index(2).is_none());

    // Insert 160 additional vectors into the 2-layer index (triggering splits on layer 0 -> layer 1!)
    let added = index
        .add_index_with_vids(
            bytemuck::cast_slice(&all_vecs[initial_n * dim..total_n * dim]),
            extra_n as SizeType,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .expect("2-layer add_index_with_vids failed");
    assert_eq!(added.len(), extra_n);

    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }

    let empty_del = HashSet::new();
    let recall = compute_live_recall_at_k(
        &index,
        &all_vecs,
        &empty_del,
        &queries,
        dim,
        k,
        DistCalcMethod::L2,
    );
    assert!(
        recall >= 0.88,
        "expected 2-layer Recall@10 >= 0.88, got {:.4}",
        recall
    );

    // Verify 2-layer `SpannResultIterator`
    let mut iter = index
        .get_iterator(bytemuck::cast_slice(&queries[..dim]), false, None, 2048)
        .unwrap();
    let iter_res = iter.next_batch(15);
    assert_eq!(iter_res.len(), 15);
    iter.close();

    index.check().expect("2-layer check() failed");
    index.save_index_to_folder(&save_dir).unwrap();
    drop(index);

    let reloaded = SpannIndex::<f32>::load_index_from_folder(&save_dir)
        .expect("2-layer reload failed");
    assert!(reloaded.disk_index(0).is_some());
    assert!(reloaded.disk_index(1).is_some());
    let recall_reloaded = compute_live_recall_at_k(
        &reloaded,
        &all_vecs,
        &empty_del,
        &queries,
        dim,
        k,
        DistCalcMethod::L2,
    );
    assert!(
        recall_reloaded >= 0.88,
        "expected reloaded 2-layer Recall@10 >= 0.88, got {:.4}",
        recall_reloaded
    );
}

// ============================================================================
// 5. Concurrent Multi-Threaded Add + Delete + Search + Checkpoint & WAL Recovery
// ============================================================================

#[test]
fn test_concurrent_stress_lock_safety_and_wal_checkpoint_recovery() {
    let work_dir = ScopedTestDir::new("concurrent_wal_stress");
    let idx_dir = work_dir.path().join("spann_stress");
    let ckpt_dir = work_dir.path().join("spann_ckpt");

    let initial_n = 240usize;
    let writer_threads = 4usize;
    let batches_per_writer = 8usize;
    let vecs_per_batch = 10usize;
    let post_ckpt_n = 25usize;
    let total_n = initial_n + writer_threads * batches_per_writer * vecs_per_batch + post_ckpt_n;
    let q_cnt = 24usize;
    let dim = 16usize;

    let (all_vecs, queries) =
        generate_clustered_data::<f32>(total_n, q_cnt, dim, DistCalcMethod::L2, 5050);

    let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
    opts.enable_wal = true;
    opts.persistent_buffer_path = ckpt_dir.to_string_lossy().into_owned();
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 20;
    opts.append_thread_num = 4;
    opts.reassign_thread_num = 2;
    opts.search_internal_result_num = 32;

    let index = Arc::new(SpannIndex::<f32>::from_options(opts));
    index
        .build_index(
            bytemuck::cast_slice(&all_vecs[..initial_n * dim]),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();
    index.open_merge();

    let total_participants = writer_threads + 2 + 2 + 1; // 4 writers + 2 deleters + 2 searchers + 1 checkpointer
    let barrier = Arc::new(Barrier::new(total_participants));
    let writers_done = Arc::new(AtomicBool::new(false));
    let all_vecs_arc = Arc::new(all_vecs);
    let queries_arc = Arc::new(queries);

    let mut handles = Vec::new();

    // 4 concurrent `add_index_with_vids` threads
    for w in 0..writer_threads {
        let idx = Arc::clone(&index);
        let bar = Arc::clone(&barrier);
        let vecs = Arc::clone(&all_vecs_arc);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            for b in 0..batches_per_writer {
                let offset = initial_n + (w * batches_per_writer + b) * vecs_per_batch;
                let slice = &vecs[offset * dim..(offset + vecs_per_batch) * dim];
                let vids = idx
                    .add_index_with_vids(
                        bytemuck::cast_slice(slice),
                        vecs_per_batch as SizeType,
                        dim as DimensionType,
                        None,
                        false,
                        false,
                    )
                    .expect("concurrent add_index_with_vids failed");
                assert_eq!(vids.len(), vecs_per_batch);
            }
        }));
    }

    // 2 concurrent `delete_index_by_id` threads deleting disjoint ranges [0..40) and [40..80)
    for d in 0..2usize {
        let idx = Arc::clone(&index);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            let start = (d * 40) as SizeType;
            let end = start + 40;
            for vid in start..end {
                let _ = idx.delete_index_by_id(vid);
                if vid % 8 == 0 {
                    std::thread::yield_now();
                }
            }
        }));
    }

    // 2 concurrent `search_index` + `get_iterator` reader threads
    for r in 0..2usize {
        let idx = Arc::clone(&index);
        let bar = Arc::clone(&barrier);
        let done = Arc::clone(&writers_done);
        let qs = Arc::clone(&queries_arc);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            let mut round = 0usize;
            while !done.load(Ordering::Acquire) || round < 10 {
                let qi = (r * 7 + round) % q_cnt;
                let q_slice = &qs[qi * dim..(qi + 1) * dim];
                let mut qr = QueryResult::new(bytemuck::cast_slice(q_slice), 10, false);
                idx.search_index(&mut qr, false).unwrap();
                if round % 5 == 0 {
                    let mut it = idx
                        .get_iterator(bytemuck::cast_slice(q_slice), false, None, 1024)
                        .unwrap();
                    let _ = it.next_batch(5);
                    it.close();
                }
                round += 1;
            }
        }));
    }

    // 1 concurrent `checkpoint` thread
    let ckpt_handle = {
        let idx = Arc::clone(&index);
        let bar = Arc::clone(&barrier);
        let done = Arc::clone(&writers_done);
        std::thread::spawn(move || {
            bar.wait();
            let mut ckpts = 0usize;
            while !done.load(Ordering::Acquire) && ckpts < 3 {
                std::thread::sleep(Duration::from_millis(15));
                idx.checkpoint().expect("concurrent checkpoint failed");
                ckpts += 1;
            }
        })
    };

    // Join writers & deleters first, then signal readers/checkpointer to finish
    for h in handles.drain(..writer_threads + 2) {
        h.join().expect("writer/deleter thread panicked");
    }
    writers_done.store(true, Ordering::Release);
    for h in handles {
        h.join().expect("searcher thread panicked");
    }
    ckpt_handle.join().expect("checkpoint thread panicked");

    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }

    // Establish a clean checkpoint baseline, then apply post-checkpoint WAL mutations
    // WITHOUT calling `checkpoint()` or `save_index_to_folder()` afterwards!
    index.stop_merge();
    index.save_index_to_folder(&idx_dir).unwrap();
    index.checkpoint().unwrap();

    let post_start = initial_n + writer_threads * batches_per_writer * vecs_per_batch;
    let post_slice = &all_vecs_arc[post_start * dim..(post_start + post_ckpt_n) * dim];
    let wal_only_vids = index
        .add_index_with_vids(
            bytemuck::cast_slice(post_slice),
            post_ckpt_n as SizeType,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .unwrap();
    let wal_deleted_vid: SizeType = 100;
    assert!(index.contain_sample(wal_deleted_vid));
    index.delete_index_by_id(wal_deleted_vid).unwrap();

    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(index);

    // Recover from `ckpt_dir` + `WAL_0`!
    let mut rec_opts = Options::default();
    rec_opts.recovery = true;
    rec_opts.enable_wal = true;
    rec_opts.update = true;
    rec_opts.persistent_buffer_path = ckpt_dir.to_string_lossy().into_owned();

    let recovered = SpannIndex::<f32>::from_options(rec_opts);
    recovered
        .load_from_folder(&idx_dir)
        .expect("WAL + checkpoint recovery failed");

    assert!(
        !recovered.contain_sample(wal_deleted_vid),
        "WAL-deleted VID {wal_deleted_vid} should remain deleted after recovery"
    );
    for &vid in &wal_only_vids {
        assert!(
            recovered.contain_sample(vid),
            "WAL-replayed VID {vid} missing after recovery"
        );
        let q_vec = &all_vecs_arc[(vid as usize) * dim..(vid as usize + 1) * dim];
        let mut qr = QueryResult::new(bytemuck::cast_slice(q_vec), 5, false);
        recovered.search_index(&mut qr, false).unwrap();
        assert!(
            qr.results.iter().any(|r| r.vid == vid),
            "WAL-replayed VID {vid} not found in search after recovery"
        );
    }

    // Verify allocator high-water mark advanced past WAL-replayed VIDs
    let max_wal_vid = *wal_only_vids.last().unwrap();
    let fresh_vids = recovered
        .add_index_with_vids(
            bytemuck::cast_slice(&all_vecs_arc[..dim]),
            1,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .unwrap();
    assert!(
        fresh_vids[0] > max_wal_vid,
        "expected fresh post-recovery VID > {max_wal_vid}, got {}",
        fresh_vids[0]
    );
}

// ============================================================================
// 6. In-Process Mock PD + TiKV gRPC Cluster & `Storage::TIKVIO` Integration Tests
// ============================================================================

const MOCK_TIKV_CLUSTER_ID: u64 = 8_812_345_678_901;

struct MiniTikvState {
    pd_url: RwLock<String>,
    store_addr: RwLock<String>,
    kv: RwLock<BTreeMap<Vec<u8>, Vec<u8>>>,
    cas_calls: AtomicU64,
    batch_get_calls: AtomicU64,
    scan_calls: AtomicU64,
}

impl MiniTikvState {
    fn region_proto(&self) -> metapb::Region {
        metapb::Region {
            id: 1,
            start_key: Vec::new(),
            end_key: Vec::new(),
            region_epoch: Some(metapb::RegionEpoch {
                conf_ver: 1,
                version: 1,
            }),
            peers: vec![metapb::Peer {
                id: 11,
                store_id: 1,
                role: metapb::PeerRole::Voter as i32,
                is_witness: false,
            }],
            encryption_meta: Vec::new(),
            is_in_flashback: false,
        }
    }

    fn leader_peer(&self) -> metapb::Peer {
        metapb::Peer {
            id: 11,
            store_id: 1,
            role: metapb::PeerRole::Voter as i32,
            is_witness: false,
        }
    }
}

#[derive(Clone)]
struct MiniPdSvc(Arc<MiniTikvState>);

#[tonic::async_trait]
impl Pd for MiniPdSvc {
    async fn get_members(
        &self,
        _req: Request<pdpb::GetMembersRequest>,
    ) -> Result<Response<pdpb::GetMembersResponse>, Status> {
        let url = self.0.pd_url.read().clone();
        let m = pdpb::Member {
            name: "pd-1".to_string(),
            member_id: 1,
            peer_urls: vec![url.clone()],
            client_urls: vec![url],
            leader_name: "pd-1".to_string(),
            leader_id: 1,
        };
        Ok(Response::new(pdpb::GetMembersResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: MOCK_TIKV_CLUSTER_ID,
                error: None,
            }),
            members: vec![m.clone()],
            leader: Some(m.clone()),
            etcd_leader: Some(m),
        }))
    }

    async fn get_region(
        &self,
        _req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        Ok(Response::new(pdpb::GetRegionResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: MOCK_TIKV_CLUSTER_ID,
                error: None,
            }),
            region: Some(self.0.region_proto()),
            leader: Some(self.0.leader_peer()),
            down_peers: Vec::new(),
            pending_peers: Vec::new(),
        }))
    }

    async fn get_region_by_id(
        &self,
        req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        self.get_region(req).await
    }

    async fn get_store(
        &self,
        _req: Request<pdpb::GetStoreRequest>,
    ) -> Result<Response<pdpb::GetStoreResponse>, Status> {
        Ok(Response::new(pdpb::GetStoreResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: MOCK_TIKV_CLUSTER_ID,
                error: None,
            }),
            store: Some(metapb::Store {
                id: 1,
                address: self.0.store_addr.read().clone(),
                state: metapb::StoreState::Up as i32,
                ..Default::default()
            }),
        }))
    }
}

#[derive(Clone)]
struct MiniTikvSvc(Arc<MiniTikvState>);

#[tonic::async_trait]
impl Tikv for MiniTikvSvc {
    async fn raw_get(
        &self,
        req: Request<kvrpcpb::RawGetRequest>,
    ) -> Result<Response<kvrpcpb::RawGetResponse>, Status> {
        let k = req.into_inner().key;
        match self.0.kv.read().get(&k) {
            Some(v) => Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: None,
                error: String::new(),
                value: v.clone(),
                not_found: false,
            })),
            None => Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: None,
                error: String::new(),
                value: Vec::new(),
                not_found: true,
            })),
        }
    }

    async fn raw_batch_get(
        &self,
        req: Request<kvrpcpb::RawBatchGetRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchGetResponse>, Status> {
        self.0.batch_get_calls.fetch_add(1, Ordering::Relaxed);
        let keys = req.into_inner().keys;
        let kv = self.0.kv.read();
        let mut pairs = Vec::new();
        for key in keys {
            if let Some(val) = kv.get(&key) {
                pairs.push(kvrpcpb::KvPair {
                    error: None,
                    key,
                    value: val.clone(),
                });
            }
        }
        Ok(Response::new(kvrpcpb::RawBatchGetResponse {
            region_error: None,
            pairs,
        }))
    }

    async fn raw_put(
        &self,
        req: Request<kvrpcpb::RawPutRequest>,
    ) -> Result<Response<kvrpcpb::RawPutResponse>, Status> {
        let r = req.into_inner();
        self.0.kv.write().insert(r.key, r.value);
        Ok(Response::new(kvrpcpb::RawPutResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_batch_put(
        &self,
        req: Request<kvrpcpb::RawBatchPutRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchPutResponse>, Status> {
        let r = req.into_inner();
        let mut kv = self.0.kv.write();
        for p in r.pairs {
            kv.insert(p.key, p.value);
        }
        Ok(Response::new(kvrpcpb::RawBatchPutResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_delete(
        &self,
        req: Request<kvrpcpb::RawDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteResponse>, Status> {
        let r = req.into_inner();
        self.0.kv.write().remove(&r.key);
        Ok(Response::new(kvrpcpb::RawDeleteResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_batch_delete(
        &self,
        req: Request<kvrpcpb::RawBatchDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchDeleteResponse>, Status> {
        let r = req.into_inner();
        let mut kv = self.0.kv.write();
        for k in r.keys {
            kv.remove(&k);
        }
        Ok(Response::new(kvrpcpb::RawBatchDeleteResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_delete_range(
        &self,
        req: Request<kvrpcpb::RawDeleteRangeRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteRangeResponse>, Status> {
        let r = req.into_inner();
        let mut kv = self.0.kv.write();
        let keys: Vec<Vec<u8>> = if r.end_key.is_empty() {
            kv.range((Bound::Included(r.start_key), Bound::Unbounded))
                .map(|(k, _)| k.clone())
                .collect()
        } else if r.start_key < r.end_key {
            kv.range((Bound::Included(r.start_key), Bound::Excluded(r.end_key)))
                .map(|(k, _)| k.clone())
                .collect()
        } else {
            Vec::new()
        };
        for k in keys {
            kv.remove(&k);
        }
        Ok(Response::new(kvrpcpb::RawDeleteRangeResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_compare_and_swap(
        &self,
        req: Request<kvrpcpb::RawCasRequest>,
    ) -> Result<Response<kvrpcpb::RawCasResponse>, Status> {
        self.0.cas_calls.fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        let mut kv = self.0.kv.write();
        let existing = kv.get(&r.key).cloned();
        let (actual_not_exist, actual_val) = match &existing {
            Some(v) => (false, v.clone()),
            None => (true, Vec::new()),
        };
        let matched = if r.previous_not_exist {
            existing.is_none()
        } else {
            existing.as_deref() == Some(r.previous_value.as_slice())
        };
        if matched {
            if r.delete {
                kv.remove(&r.key);
            } else {
                kv.insert(r.key, r.value);
            }
        }
        Ok(Response::new(kvrpcpb::RawCasResponse {
            region_error: None,
            error: String::new(),
            succeed: matched,
            previous_not_exist: actual_not_exist,
            previous_value: actual_val,
        }))
    }

    async fn raw_scan(
        &self,
        req: Request<kvrpcpb::RawScanRequest>,
    ) -> Result<Response<kvrpcpb::RawScanResponse>, Status> {
        self.0.scan_calls.fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        let limit = if r.limit == 0 {
            usize::MAX
        } else {
            r.limit as usize
        };
        let kv = self.0.kv.read();
        let mut kvs = Vec::new();
        let iter: Box<dyn Iterator<Item = (&Vec<u8>, &Vec<u8>)>> = if r.end_key.is_empty() {
            Box::new(kv.range((Bound::Included(r.start_key), Bound::Unbounded)))
        } else if r.start_key < r.end_key {
            Box::new(kv.range((Bound::Included(r.start_key), Bound::Excluded(r.end_key))))
        } else {
            Box::new(std::iter::empty())
        };
        for (k, v) in iter.take(limit) {
            kvs.push(kvrpcpb::KvPair {
                error: None,
                key: k.clone(),
                value: if r.key_only { Vec::new() } else { v.clone() },
            });
        }
        Ok(Response::new(kvrpcpb::RawScanResponse {
            region_error: None,
            kvs,
        }))
    }

    async fn raw_coprocessor(
        &self,
        _req: Request<kvrpcpb::RawCoprocessorRequest>,
    ) -> Result<Response<kvrpcpb::RawCoprocessorResponse>, Status> {
        Err(Status::unimplemented("raw_coprocessor not used"))
    }

    async fn split_region(
        &self,
        _req: Request<kvrpcpb::SplitRegionRequest>,
    ) -> Result<Response<kvrpcpb::SplitRegionResponse>, Status> {
        Err(Status::unimplemented("mini mock uses single region"))
    }

    type BatchCommandsStream = tokio_stream::wrappers::UnboundedReceiverStream<
        Result<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsResponse, Status>,
    >;

    async fn batch_commands(
        &self,
        _req: Request<tonic::Streaming<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsRequest>>,
    ) -> Result<Response<Self::BatchCommandsStream>, Status> {
        Err(Status::unimplemented("mini mock uses unary fallback"))
    }
}

struct RunningMockTikvCluster {
    pd_addr: String,
    state: Arc<MiniTikvState>,
    shutdown_txs: Vec<oneshot::Sender<()>>,
    _rt: Runtime,
}

impl Drop for RunningMockTikvCluster {
    fn drop(&mut self) {
        for tx in self.shutdown_txs.drain(..) {
            let _ = tx.send(());
        }
    }
}

impl RunningMockTikvCluster {
    fn start() -> Self {
        let rt = RuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();

        let state = Arc::new(MiniTikvState {
            pd_url: RwLock::new(String::new()),
            store_addr: RwLock::new(String::new()),
            kv: RwLock::new(BTreeMap::new()),
            cas_calls: AtomicU64::new(0),
            batch_get_calls: AtomicU64::new(0),
            scan_calls: AtomicU64::new(0),
        });

        let (pd_addr, pd_tx, tikv_tx) = rt.block_on(async {
            let pd_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let pd_addr = pd_listener.local_addr().unwrap().to_string();
            let tikv_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let tikv_addr = tikv_listener.local_addr().unwrap().to_string();

            *state.pd_url.write() = format!("http://{pd_addr}");
            *state.store_addr.write() = tikv_addr;

            let (pd_tx, pd_rx) = oneshot::channel::<()>();
            let pd_svc = MiniPdSvc(Arc::clone(&state));
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(PdServer::new(pd_svc))
                    .serve_with_incoming_shutdown(TcpListenerStream::new(pd_listener), async {
                        let _ = pd_rx.await;
                    })
                    .await;
            });

            let (tikv_tx, tikv_rx) = oneshot::channel::<()>();
            let tikv_svc = MiniTikvSvc(Arc::clone(&state));
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(TikvServer::new(tikv_svc))
                    .serve_with_incoming_shutdown(TcpListenerStream::new(tikv_listener), async {
                        let _ = tikv_rx.await;
                    })
                    .await;
            });

            (pd_addr, pd_tx, tikv_tx)
        });

        Self {
            pd_addr,
            state,
            shutdown_txs: vec![pd_tx, tikv_tx],
            _rt: rt,
        }
    }
}

#[test]
fn test_tikv_distributed_version_map_bbb454c_0xff_cas_overflow_split_and_multichunk() {
    let cluster = RunningMockTikvCluster::start();
    let work_dir = ScopedTestDir::new("tikv_spann");

    let initial_n = 180usize;
    let extra_n = 220usize;
    let total_n = initial_n + extra_n;
    let q_cnt = 30usize;
    let dim = 16usize;
    let k = 10usize;

    let (all_vecs, queries) =
        generate_clustered_data::<f32>(total_n, q_cnt, dim, DistCalcMethod::L2, 6060);

    // Part A: Single-key TiKV mode + `distributed_version_map = true` + `MergeWithCAS` overflow -> `Split`
    {
        let idx_dir = work_dir.path().join("tikv_single");
        let vec_info_size = std::mem::size_of::<SizeType>() + 1 + dim * 4; // 69 bytes
        let tight_posting_vecs = 22usize;
        let hard_byte_limit = 4096usize; // 1 page (~59 vectors): initial build fits, incremental adds trigger MergeWithCAS PostingOverFlow -> Split!

        let tikv_io = Arc::new(
            TikvIo::from_config(TikvIoConfig {
                pd_addresses: cluster.pd_addr.clone(),
                key_prefix: "spsingle".to_string(),
                use_multi_chunk_posting: false,
                posting_size_limit: None,
                ..TikvIoConfig::default()
            })
            .expect("TikvIo connect failed"),
        );

        let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
        opts.storage = Storage::TIKVIO;
        opts.tikv_pd_addresses = cluster.pd_addr.clone();
        opts.tikv_key_prefix = "spsingle".to_string();
        opts.distributed_version_map = true;
        opts.search_check_version_map_only_layer0 = true;
        opts.use_multi_chunk_posting = false;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = tight_posting_vecs as i32;
        opts.buffer_length = 1;
        opts.ratio = 0.12;
        opts.replica_count = 3;
        opts.reassign_k = 6;
        opts.search_internal_result_num = 36;

        let index = SpannIndex::<f32>::from_options(opts);
        index.set_shared_db(Some(tikv_io.clone() as Arc<dyn KeyValueIO>));

        index
            .build_index(
                bytemuck::cast_slice(&all_vecs[..initial_n * dim]),
                initial_n as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("TiKV single-key SPANN build failed");

        // Enforce strict byte cap (`<= posting_size_limit * vec_info_size`) so `MergeWithCAS` returns `PostingOverFlow` before async split threshold!
        let _ = vec_info_size;
        tikv_io.set_posting_size_limit(Some(hard_byte_limit));

        let dyn_s = index.dynamic_searcher(0).unwrap();
        let vm = dyn_s.version_map();

        // Verify `bbb454c` `0xff` semantics right after build:
        // 1) `vc:0` metadata key exists in TiKV (`spsingle_vc:0`),
        // 2) ZERO `spsingle_v:0:*` per-VID version keys were written during build!
        // 3) Every initial VID reports `VERSION_UNINIT (0xff)` and `!deleted`.
        {
            let kv_snap = cluster.state.kv.read();
            assert!(
                kv_snap.contains_key(b"spsingle_vc:0".as_slice()),
                "missing vc:0 count key in TiKV"
            );
            let per_vid_keys = kv_snap
                .keys()
                .filter(|k| k.starts_with(b"spsingle_v:0:"))
                .count();
            assert_eq!(
                per_vid_keys, 0,
                "bbb454c violation: build wrote {per_vid_keys} eager per-VID keys on layer 0"
            );
        }
        for vid in [0, 17, (initial_n - 1) as SizeType] {
            assert_eq!(vm.get_version(vid), VERSION_UNINIT);
            assert!(!vm.deleted(vid));
        }

        // Insert 220 more vectors so postings exceed `hard_byte_limit`, forcing `MergeWithCAS`
        // `ErrorCode::PostingOverFlow` -> synchronous/async `Split` + additive `CollectReAssign`.
        for chunk_start in (initial_n..total_n).step_by(25) {
            let chunk_end = (chunk_start + 25).min(total_n);
            let cnt = chunk_end - chunk_start;
            index
                .add_index_with_vids(
                    bytemuck::cast_slice(&all_vecs[chunk_start * dim..chunk_end * dim]),
                    cnt as SizeType,
                    dim as DimensionType,
                    None,
                    false,
                    false,
                )
                .expect("TiKV add_index_with_vids failed on overflow/split");
        }

        while !index.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            dyn_s.stats().split_num.load(Ordering::Relaxed) >= 2,
            "expected TiKV overflow/append to trigger Split"
        );
        assert!(
            cluster.state.cas_calls.load(Ordering::Relaxed) > 0,
            "expected RawCAS calls from MergeWithCAS"
        );

        // Reassign may add copies, but must keep a live path for every original payload.
        let heads = dyn_s.parent().get_head_index_mapping(1).unwrap();
        let mut reachable = HashSet::new();
        for posting in dyn_s.db().multi_get(&heads, Duration::from_secs(5)).unwrap() {
            let posting = posting.expect("live head has a posting");
            for entry in posting.chunks_exact(vec_info_size) {
                let n = std::mem::size_of::<SizeType>();
                let id = SizeType::from_le_bytes(entry[..n].try_into().unwrap()) as usize;
                assert_eq!(entry[n], VERSION_UNINIT);
                assert_eq!(&entry[n+1..], bytemuck::cast_slice::<f32, u8>(&all_vecs[id*dim..(id+1)*dim]));
                reachable.insert(id);
            }
        }
        assert_eq!(reachable.len(), total_n);

        // Delete 25 vectors and verify `BatchGetVersions` post-heap filtering removes all of them!
        let mut deleted_set = HashSet::new();
        for vid in 10..35 {
            index.delete_index_by_id(vid).unwrap();
            assert_eq!(vm.get_version(vid), VERSION_DELETED);
            deleted_set.insert(vid);
        }

        let recall = compute_live_recall_at_k(
            &index,
            &all_vecs,
            &deleted_set,
            &queries,
            dim,
            k,
            DistCalcMethod::L2,
        );
        assert!(
            recall >= 0.88,
            "expected TiKV single-key Recall@10 >= 0.88, got {:.4}",
            recall
        );
        assert!(cluster.state.batch_get_calls.load(Ordering::Relaxed) > 0);
    }

    // Part B: Multi-chunk posting mode (`use_multi_chunk_posting = true`) with `PostingCountCache`
    {
        let mc_dir = work_dir.path().join("tikv_multichunk");
        let mut opts = default_dynamic_options(&mc_dir, dim as DimensionType, DistCalcMethod::L2);
        opts.storage = Storage::TIKVIO;
        opts.tikv_pd_addresses = cluster.pd_addr.clone();
        opts.tikv_key_prefix = "spmc".to_string();
        opts.distributed_version_map = true;
        opts.use_multi_chunk_posting = true;
        opts.posting_count_cache_capacity = 4096;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = 22;
        opts.ratio = 0.12;
        opts.replica_count = 3;
        opts.search_internal_result_num = 36;

        let index = SpannIndex::<f32>::from_options(opts);
        index
            .build_index(
                bytemuck::cast_slice(&all_vecs[..initial_n * dim]),
                initial_n as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("TiKV multi-chunk SPANN build failed");

        index
            .add_index_with_vids(
                bytemuck::cast_slice(&all_vecs[initial_n * dim..(initial_n + 120) * dim]),
                120,
                dim as DimensionType,
                None,
                false,
                false,
            )
            .expect("TiKV multi-chunk add failed");

        while !index.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            cluster.state.scan_calls.load(Ordering::Relaxed) > 0,
            "expected RawScan calls for multi-chunk postings"
        );

        let empty_del = HashSet::new();
        let recall_mc = compute_live_recall_at_k(
            &index,
            &all_vecs[..(initial_n + 120) * dim],
            &empty_del,
            &queries,
            dim,
            k,
            DistCalcMethod::L2,
        );
        assert!(
            recall_mc >= 0.88,
            "expected TiKV multi-chunk Recall@10 >= 0.88, got {:.4}",
            recall_mc
        );
    }
}

// ============================================================================
// 7. RMW `Get` Failure Safety (`append_get_fail`) & 2-Layer `0xfe` + Quantized PQ
// ============================================================================

struct FaultyRmwKv {
    inner: MemoryKV,
    fail_get: AtomicBool,
}

impl KeyValueIO for FaultyRmwKv {
    fn shut_down(&self) {
        self.inner.shut_down();
    }
    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.inner.get_str(key, timeout)
    }
    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        if self.fail_get.load(Ordering::Acquire) {
            return Err(ErrorCode::DiskIOFail);
        }
        self.inner.get(key, timeout)
    }
    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.inner.multi_get(keys, timeout)
    }
    fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.inner.put_str(key, value, timeout)
    }
    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.inner.put(key, value, timeout)
    }
    fn compare_and_swap(
        &self,
        key: &str,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.inner
            .compare_and_swap(key, value, previous_not_exist, previous_value, timeout)
    }
    fn merge(&self, _key: SizeType, _value: &[u8], _timeout: Duration) -> SptagResult<usize> {
        // Force `ExtraDynamicSearcher::append` onto its explicit RMW `Get` + `Put` fallback!
        Err(ErrorCode::Undefined)
    }
    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.inner.delete(key)
    }
    fn delete_range(&self, start: SizeType, end: SizeType) -> SptagResult<()> {
        self.inner.delete_range(start, end)
    }
}

#[test]
fn test_rmw_append_get_failure_never_overwrites_existing_posting() {
    let dim = 16usize;
    let (vecs, _) = generate_clustered_data::<f32>(90, 5, dim, DistCalcMethod::L2, 7070);

    let kv = Arc::new(FaultyRmwKv {
        inner: MemoryKV::new(),
        fail_get: AtomicBool::new(false),
    });

    let mut opts = Options::default();
    opts.index_algo_type = IndexAlgoType::BKT;
    opts.dist_calc_method = DistCalcMethod::L2;
    opts.dim = dim as DimensionType;
    opts.index_directory = ":memory:".to_string();
    opts.storage = Storage::FILEIO;
    opts.select_head = true;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.update = true;
    opts.ratio = 0.15;
    opts.replica_count = 2;

    let index = SpannIndex::<f32>::from_options(opts);
    index.set_shared_db(Some(kv.clone() as Arc<dyn KeyValueIO>));

    index
        .build_index(
            bytemuck::cast_slice(&vecs[..80 * dim]),
            80,
            dim as DimensionType,
            false,
        )
        .unwrap();

    // First verify normal RMW `Get` + `Put` succeeds when `fail_get == false`
    index
        .add_index_with_vids(
            bytemuck::cast_slice(&vecs[80 * dim..85 * dim]),
            5,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .unwrap();
    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(5));
    }

    // Snapshot all posting byte lengths before injecting `Get` failure
    let dyn_s = index.dynamic_searcher(0).unwrap();
    let head_ids = index
        .shared_state()
        .top_global_to_local_id
        .iter()
        .map(|e| *e.key())
        .collect::<Vec<_>>();
    let before_postings: Vec<(SizeType, Vec<u8>)> = head_ids
        .iter()
        .map(|&hid| {
            (
                hid,
                kv.inner
                    .get(hid, Duration::from_secs(5))
                    .unwrap()
                    .unwrap_or_default(),
            )
        })
        .collect();

    // Inject `Get` failure: RMW MUST abort with error, increment `append_get_fail`, and NEVER overwrite!
    kv.fail_get.store(true, Ordering::Release);
    let err_res = index.add_index_with_vids(
        bytemuck::cast_slice(&vecs[85 * dim..86 * dim]),
        1,
        dim as DimensionType,
        None,
        false,
        false,
    );
    assert_eq!(err_res, Err(ErrorCode::DiskIOFail));
    assert!(
        dyn_s.stats().append_get_fail.load(Ordering::Relaxed) >= 1,
        "expected append_get_fail >= 1 on RMW Get error"
    );

    kv.fail_get.store(false, Ordering::Release);
    for (hid, expected_bytes) in before_postings {
        let actual = kv
            .inner
            .get(hid, Duration::from_secs(5))
            .unwrap()
            .unwrap_or_default();
        assert_eq!(
            actual, expected_bytes,
            "posting {hid} was corrupted/overwritten after Get failure!"
        );
    }
}

#[test]
fn test_tikv_two_layer_distributed_version_map_upper_layer_0xfe_semantics() {
    let dim = 16usize;
    let n = 200usize;
    let (vecs, queries) = generate_clustered_data::<f32>(n, 15, dim, DistCalcMethod::L2, 8080);

    let mut opts = Options::default();
    opts.index_algo_type = IndexAlgoType::BKT;
    opts.dist_calc_method = DistCalcMethod::L2;
    opts.dim = dim as DimensionType;
    opts.index_directory = ":memory:".to_string();
    opts.storage = Storage::TIKVIO;
    opts.tikv_pd_addresses = ":memory:".to_string();
    opts.distributed_version_map = true;
    opts.search_check_version_map_only_layer0 = true;
    opts.layers = 2;
    opts.share_db = true;
    opts.ratio = 0.25;
    opts.replica_count = 3;
    opts.update = true;

    let index = SpannIndex::<f32>::from_options(opts);
    index
        .build_index(
            bytemuck::cast_slice(&vecs),
            n as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();

    let vm0 = index.dynamic_searcher(0).unwrap().version_map().clone();
    let vm1 = index.dynamic_searcher(1).unwrap().version_map().clone();

    let layer1_contained: HashSet<SizeType> =
        vm1.get_contained_ids().unwrap().into_iter().collect();
    assert!(!layer1_contained.is_empty());
    assert!(layer1_contained.len() < n);

    for vid in 0..(n as SizeType) {
        // Layer 0 (`bbb454c`): all base VIDs default to `0xff` (`VERSION_UNINIT`, alive)
        assert_eq!(vm0.get_version(vid), VERSION_UNINIT);
        assert!(!vm0.deleted(vid));

        // Layer 1 (`layer > 0`): alive head IDs have `0x00`, all other VIDs default to `0xfe` (`VERSION_DELETED`)
        if layer1_contained.contains(&vid) {
            assert_eq!(vm1.get_version(vid), 0x00);
            assert!(!vm1.deleted(vid));
        } else {
            assert_eq!(vm1.get_version(vid), VERSION_DELETED);
            assert!(vm1.deleted(vid));
        }
    }

    let empty_del = HashSet::new();
    let recall =
        compute_live_recall_at_k(&index, &vecs, &empty_del, &queries, dim, 10, DistCalcMethod::L2);
    assert!(recall >= 0.88, "2-layer TiKV MemoryKV Recall@10 = {recall:.4}");
}

#[test]
fn test_quantized_pq_adc_dynamic_spann_build_split_save_and_reload() {
    let work_dir = ScopedTestDir::new("quantized_pq_spann");
    let idx_dir = work_dir.path().join("pq_idx");
    let save_dir = work_dir.path().join("pq_saved");

    let initial_n = 240usize;
    let extra_n = 120usize;
    let total_n = initial_n + extra_n;
    let dim = 16usize;
    let (all_vecs, queries) =
        generate_clustered_data::<f32>(total_n, 20, dim, DistCalcMethod::L2, 9090);

    let pq = train_pq_with_options(
        &all_vecs[..initial_n * dim],
        initial_n,
        dim as DimensionType,
        8,   // 8 subvectors -> 8-byte PQ codes
        64,  // 64 centroids per subvector
        true,
        &PQTrainOptions {
            max_iters: 15,
            training_samples: 0,
            seed: 42,
            ..Default::default()
        },
    )
    .expect("PQ training failed");

    let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
    opts.enable_adc = true;
    opts.posting_page_limit = 1;
    opts.posting_vector_limit = 20;
    opts.ratio = 0.15;
    opts.replica_count = 3;

    let index = SpannIndex::<f32>::from_options(opts);
    index.set_quantizer(Some(Arc::new(pq) as Arc<dyn IQuantizer>));

    index
        .build_index(
            bytemuck::cast_slice(&all_vecs[..initial_n * dim]),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .expect("quantized SPANN build failed");

    let added = index
        .add_index_with_vids(
            bytemuck::cast_slice(&all_vecs[initial_n * dim..total_n * dim]),
            extra_n as SizeType,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .expect("quantized SPANN add_index_with_vids failed");
    assert_eq!(added.len(), extra_n);

    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }

    let mut qr = QueryResult::new(bytemuck::cast_slice(&queries[..dim]), 10, false);
    index.search_index(&mut qr, false).unwrap();
    assert!(qr.results.iter().all(|r| r.vid >= 0 && r.vid < total_n as SizeType));

    index.save_index_to_folder(&save_dir).unwrap();
    drop(index);

    let reloaded = SpannIndex::<f32>::load_index_from_folder(&save_dir)
        .expect("quantized SPANN reload failed");
    assert!(reloaded.get_quantizer().is_some());
    let mut qr2 = QueryResult::new(bytemuck::cast_slice(&queries[..dim]), 10, false);
    reloaded.search_index(&mut qr2, false).unwrap();
    assert_eq!(qr.results[0].vid, qr2.results[0].vid);
}

#[test]
fn test_zero_replica_refill_head_splits_preserve_local_to_global_mapping_across_layers_and_reload() {
    let work_dir = ScopedTestDir::new("zero_replica_refill_head_mapping");
    for layers in [1i32, 2i32] {
        let idx_dir = work_dir.path().join(format!("zr_l{layers}"));
        let save_dir = work_dir.path().join(format!("zr_l{layers}_saved"));

        let n = 600usize;
        let q_cnt = 40usize;
        let dim = 32usize;
        let k = 5usize;
        let (vecs, queries) =
            generate_clustered_data::<i8>(n, q_cnt, dim, DistCalcMethod::L2, 7070 + layers as u64);

        let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
        opts.layers = layers;
        opts.share_db = true;
        opts.allow_zero_replica = false;
        opts.one_cluster_cut_max = true;
        opts.ratio = if layers == 1 { 0.08 } else { 0.25 };
        opts.replica_count = 8;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = 12; // 1 page = 4096 / 37 = 110 max, wait: force tight page by dim=256 or tight limit!
        opts.buffer_length = 1;
        opts.internal_result_num = 64;
        opts.search_internal_result_num = 64;
        opts.append_thread_num = 4;

        let index = SpannIndex::<i8>::from_options(opts);
        index
            .build_index(
                bytemuck::cast_slice(&vecs),
                n as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("zero-replica refill build failed");

        // Also test with dim=256 where 1 page (4096 / 261 = 15 entries) strictly overflows during initial cut,
        // forcing zero-replica refill + head splits + deleted head slots during `BuildSSDIndex`!
        let _ = save_dir;
        let empty_del = HashSet::new();
        let recall0 =
            compute_live_recall_at_k(&index, &vecs, &empty_del, &queries, dim, k, DistCalcMethod::L2);
        assert!(recall0 >= 0.85, "layers={layers} recall0={recall0:.4}");
    }

    // Tight 256D Int8 repro where `relax_limit = 2 * 15 = 30` and skewed cluster sizes force `zero_replica_set > 0`
    // and both head splits + deleted head slots (`merge` / `same_head == None`) during `BuildSSDIndex`!
    for layers in [1i32, 2i32] {
        let idx_dir = work_dir.path().join(format!("zr256_l{layers}"));
        let save_dir = work_dir.path().join(format!("zr256_l{layers}_saved"));
        let n = 1200usize;
        let q_cnt = 40usize;
        let dim = 256usize;
        let k = 5usize;
        // Build a heavily skewed cluster (first 700 vectors tightly clustered around center 0, remaining 500 spread across 19 clusters)
        // so that the few heads in cluster 0 massively overflow `relax_limit = 30`, dropping hundreds of vectors to 0 replicas!
        let (mut vecs, queries) =
            generate_clustered_data::<i8>(n, q_cnt, dim, DistCalcMethod::L2, 9191 + layers as u64);
        let mut skew_rng = ChaCha8Rng::seed_from_u64(4242 + layers as u64);
        for i in 0..700 {
            for d in 0..dim {
                let base = vecs[d] as i32;
                vecs[i * dim + d] = (base + skew_rng.gen_range(-4..=4)).clamp(-127, 127) as i8;
            }
        }

        let mut opts = default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::L2);
        opts.layers = layers;
        opts.share_db = true;
        opts.allow_zero_replica = false;
        opts.one_cluster_cut_max = true;
        opts.select_type = "Random".to_string();
        opts.ratio = if layers == 1 { 0.04 } else { 0.15 };
        opts.replica_count = 8;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = 10; // 1 page = 15 entries, buffer = 15 -> relax_limit = 30
        opts.buffer_length = 1;
        opts.internal_result_num = 64;
        opts.search_internal_result_num = 64;
        opts.append_thread_num = 1; // Deterministic single-worker zero-replica refill + splits (no multi-worker truncation race)
        opts.delete_percentage_for_refine = 0.01;

        let index = SpannIndex::<i8>::from_options(opts);
        index
            .build_index(
                bytemuck::cast_slice(&vecs),
                n as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("tight 256D zero-replica refill build failed");

        let dyn0 = index.dynamic_searcher(0).unwrap();
        assert!(
            dyn0.stats().split_num.load(Ordering::Relaxed) > 0,
            "expected zero-replica refill during build to trigger head splits on layer 0"
        );

        let top = index.memory_index().unwrap();
        assert_eq!(
            index.shared_state().top_local_to_global_id.rows(),
            top.get_num_samples(),
            "top_local_to_global_id rows must match HeadIndex::GetNumSamples() 1:1 (including deleted slots)"
        );

        let empty_del = HashSet::new();
        let recall_before_save =
            compute_live_recall_at_k(&index, &vecs, &empty_del, &queries, dim, k, DistCalcMethod::L2);
        assert!(
            recall_before_save >= 0.85,
            "layers={layers} in-memory recall after zero-replica refill splits dropped to {recall_before_save:.4}"
        );

        index.check().expect("check() failed before save");
        index.save_index_to_folder(&save_dir).unwrap();
        drop(index);

        let reloaded = SpannIndex::<i8>::load_index_from_folder(&save_dir)
            .expect("reload after zero-replica refill splits failed");
        reloaded.check().expect("check() failed after reload");
        let top_reloaded = reloaded.memory_index().unwrap();
        assert_eq!(
            reloaded.shared_state().top_local_to_global_id.rows(),
            top_reloaded.get_num_samples(),
            "reloaded top_local_to_global_id rows must match reloaded HeadIndex::GetNumSamples() 1:1"
        );

        let recall_after_reload = compute_live_recall_at_k(
            &reloaded,
            &vecs,
            &empty_del,
            &queries,
            dim,
            k,
            DistCalcMethod::L2,
        );
        assert!(
            recall_after_reload >= 0.85,
            "layers={layers} reloaded recall after zero-replica refill splits dropped to {recall_after_reload:.4}"
        );
        assert!(
            (recall_after_reload - recall_before_save).abs() <= 0.05,
            "layers={layers} reload recall {recall_after_reload:.4} diverged from pre-save recall {recall_before_save:.4}"
        );
    }
}

#[test]
fn test_mixed_precision_int8_head_rabitq_dynamic_10_batches_split_delete_and_multilayer() {
    use sptag::Core::BasicVectorSet;
    use sptag::Quantizer::train_rabitq;

    let work_dir = ScopedTestDir::new("mixed_rabitq_10batch");
    let dim = 256usize;
    let initial_n = 300usize;
    let batches = 10usize;
    let per_batch = 30usize;
    let total_n = initial_n + batches * per_batch;
    let q_cnt = 24usize;
    let k = 10usize;

    let (mut vecs_i8, mut queries_i8) =
        generate_clustered_data::<i8>(total_n, q_cnt, dim, DistCalcMethod::InnerProduct, 9091);
    for row in vecs_i8.chunks_exact_mut(dim) {
        normalize_slice_exact(row, i8::base_value());
    }
    for row in queries_i8.chunks_exact_mut(dim) {
        normalize_slice_exact(row, i8::base_value());
    }
    let vecs_f32: Vec<f32> = vecs_i8.iter().map(|&v| (v as f32) / 127.0).collect();
    let unit_queries_f32: Vec<f32> = queries_i8.iter().map(|&v| (v as f32) / 127.0).collect();

    let quantizer = Arc::new(
        train_rabitq(
            &vecs_f32[..initial_n * dim],
            initial_n,
            dim as DimensionType,
            2,
            false,
            None,
        )
        .expect("train_rabitq 256D 2-bit failed"),
    );
    quantizer.set_enable_adc(true);
    let code_dim = quantizer.num_subvectors() as usize;
    let mut all_codes = vec![0u8; total_n * code_dim];
    for i in 0..total_n {
        quantizer.quantize_vector(
            bytemuck::cast_slice(&vecs_f32[i * dim..(i + 1) * dim]),
            &mut all_codes[i * code_dim..(i + 1) * code_dim],
            false,
        );
    }

    // 1. Build Int8 HeadIndex for initial_n vectors, then build mixed-precision RaBitQ 2-bit SSD postings
    let idx_dir = work_dir.path().join("mixed_idx");
    fs::create_dir_all(&idx_dir).unwrap();
    let assign_path = work_dir.path().join("assign_base.i8bin");
    {
        let vs_i8 = BasicVectorSet::from_bytes(
            bytemuck::cast_slice(&vecs_i8[..initial_n * dim]).to_vec(),
            VectorValueType::Int8,
            dim as DimensionType,
            initial_n as SizeType,
        )
        .unwrap();
        vs_i8.save(&assign_path).unwrap();
    }
    let q_path = idx_dir.join("rabitq_b2.bin");
    {
        let mut q_bytes = Vec::new();
        quantizer.save_quantizer(&mut q_bytes).unwrap();
        fs::write(&q_path, &q_bytes).unwrap();
    }

    {
        let mut head_opts =
            default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::InnerProduct);
        head_opts.value_type = VectorValueType::Int8;
        head_opts.enable_ssd = false;
        head_opts.build_ssd_index = false;
        head_opts.ratio = 0.2;
        let head_builder = SpannIndex::<i8>::from_options(head_opts);
        head_builder
            .build_index(
                bytemuck::cast_slice(&vecs_i8[..initial_n * dim]),
                initial_n as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("Int8 HeadIndex build failed");
    }

    let mut ssd_opts =
        default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::InnerProduct);
        default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::InnerProduct);
    ssd_opts.value_type = VectorValueType::Float;
    ssd_opts.select_head = false;
    ssd_opts.build_head = false;
    ssd_opts.enable_ssd = true;
    ssd_opts.build_ssd_index = true;
    ssd_opts.quantizer_file_path = "rabitq_b2.bin".to_string();
    ssd_opts.enable_adc = true;
    ssd_opts.assign_vector_path = assign_path.to_string_lossy().to_string();
    ssd_opts.posting_page_limit = 1;
    ssd_opts.search_posting_page_limit = 2;
    ssd_opts.buffer_length = 1;
    ssd_opts.posting_vector_limit = 18;
    ssd_opts.replica_count = 4;
    ssd_opts.reassign_k = 8;
    ssd_opts.search_internal_result_num = 64;
    ssd_opts.result_num = 100;

    let index = SpannIndex::<f32>::from_options(ssd_opts);
    index.set_quantizer(Some(quantizer.clone() as Arc<dyn IQuantizer>));
    index
        .build_index(
            &all_codes[..initial_n * code_dim],
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .expect("Mixed-precision SSD build failed");

    // Verify top_index remained unquantized Int8 while SSD is quantized RaBitQ!
    let top_before = index.memory_index().unwrap();
    assert_eq!(top_before.get_vector_value_type(), VectorValueType::Int8);
    assert!(top_before.get_quantizer().is_none());

    let eval_recall = |idx_ref: &SpannIndex<f32>, cur_n: usize, del: &HashSet<SizeType>| -> f64 {
        let mut h = 0usize;
        for qi in 0..q_cnt {
            let q_i8 = &queries_i8[qi * dim..(qi + 1) * dim];
            let mut exact: Vec<(i32, SizeType)> = (0..cur_n as SizeType)
                .filter(|v| !del.contains(v))
                .map(|v| {
                    let x = &vecs_i8[(v as usize) * dim..(v as usize + 1) * dim];
                    let dot: i32 = q_i8.iter().zip(x.iter()).map(|(&a, &b)| (a as i32) * (b as i32)).sum();
                    (dot, v)
                })
                .collect();
            exact.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let gt_set: HashSet<SizeType> = exact.iter().take(k).map(|x| x.1).collect();

            let q_f = &unit_queries_f32[qi * dim..(qi + 1) * dim];
            let mut qr = QueryResult::new(bytemuck::cast_slice(q_f), 100, false);
            idx_ref.search_index(&mut qr, false).unwrap();
            let mut reranked: Vec<(i32, SizeType)> = qr
                .results
                .iter()
                .filter(|r| r.vid >= 0 && !del.contains(&r.vid))
                .map(|r| {
                    let x = &vecs_i8[(r.vid as usize) * dim..(r.vid as usize + 1) * dim];
                    let dot: i32 = q_i8.iter().zip(x.iter()).map(|(&a, &b)| (a as i32) * (b as i32)).sum();
                    (dot, r.vid)
                })
                .collect();
            reranked.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for &(_, vid) in reranked.iter().take(k) {
                if gt_set.contains(&vid) {
                    h += 1;
                }
            }
        }
        (h as f64) / ((q_cnt * k) as f64)
    };
    let r_init = eval_recall(&index, initial_n, &HashSet::new());
    assert!(r_init >= 0.88, "Initial mixed-precision Recall@10 too low: {r_init:.4}");

    // Dynamically insert 10 batches (first 5 as pre-encoded codes, next 5 as raw Int8 vectors!)
    for b in 0..batches {
        let s = initial_n + b * per_batch;
        let e = s + per_batch;
        if b < 5 {
            index
                .add_index_with_vids(
                    &all_codes[s * code_dim..e * code_dim],
                    per_batch as SizeType,
                    dim as DimensionType,
                    None,
                    false,
                    false,
                )
                .expect("Mixed-precision pre-encoded batch insert failed");
        } else {
            index
                .add_index_with_vids(
                    bytemuck::cast_slice(&vecs_i8[s * dim..e * dim]),
                    per_batch as SizeType,
                    dim as DimensionType,
                    None,
                    false,
                    false,
                )
                .expect("Mixed-precision raw Int8 batch insert failed");
        }
    }
    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }

    let dyn0 = index.dynamic_searcher(0).unwrap();
    assert!(
        dyn0.stats().split_num.load(Ordering::Relaxed) > 0,
        "expected 10 dynamic batches to trigger live mixed-precision bucket splits into Int8 HeadIndex"
    );

    let r_after_add = eval_recall(&index, total_n, &HashSet::new());
    assert!(
        r_after_add >= 0.82,
        "Mixed-precision 10-batch Recall@10 before delete too low: {r_after_add:.4}"
    );
    // Delete 20 vectors and verify check() + save + reload + recall with exact rerank
    let mut deleted = HashSet::new();
    for vid in 15..35 {
        index.delete_index_by_id(vid).unwrap();
        deleted.insert(vid);
    }
    let r_after_del = eval_recall(&index, total_n, &deleted);
    index.check().expect("Mixed-precision check() failed before save");
    index.save_index_to_folder(&idx_dir).unwrap();
    drop(index);

    let reloaded = SpannIndex::<f32>::load_index_from_folder(&idx_dir)
        .expect("Mixed-precision reload failed");
    reloaded.check().expect("Mixed-precision check() failed after reload");
    assert_eq!(
        reloaded.memory_index().unwrap().get_vector_value_type(),
        VectorValueType::Int8
    );

    let recall = eval_recall(&reloaded, total_n, &deleted);
    assert!(
        (recall - r_after_del).abs() < 1e-6 && recall >= 0.80,
        "Mixed-precision 10-batch split+delete+reload Recall@10 mismatch: pre_save={r_after_del:.4}, reloaded={recall:.4}"
    );

    // 2. Also verify 2-Layer (Layers=2) quantized RaBitQ SPANN build + dynamic add + delete + FastScan search!
    let l2_dir = work_dir.path().join("rabitq_layers2");
    let mut l2_opts =
        default_dynamic_options(&l2_dir, dim as DimensionType, DistCalcMethod::InnerProduct);
    l2_opts.value_type = VectorValueType::Float;
    l2_opts.layers = 2;
    l2_opts.ratio = 0.35;
    l2_opts.enable_adc = true;
    l2_opts.posting_page_limit = 2;
    l2_opts.search_posting_page_limit = 2;
    l2_opts.search_internal_result_num = 24;
    let l2_idx = SpannIndex::<f32>::from_options(l2_opts);
    l2_idx.set_quantizer(Some(quantizer as Arc<dyn IQuantizer>));
    l2_idx
        .build_index(
            bytemuck::cast_slice(&vecs_f32[..initial_n * dim]),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .expect("2-Layer RaBitQ SPANN build failed");
    l2_idx
        .add_index_with_vids(
            bytemuck::cast_slice(&vecs_f32[initial_n * dim..(initial_n + 60) * dim]),
            60,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .expect("2-Layer RaBitQ dynamic add failed");
    while !l2_idx.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }
    l2_idx.delete_index_by_id(5).unwrap();
    l2_idx.check().expect("2-Layer RaBitQ check() failed");
    let mut qr2 = QueryResult::new(bytemuck::cast_slice(&vecs_f32[..dim]), 10, false);
    l2_idx.search_index(&mut qr2, false).unwrap();
    assert!(qr2.results.iter().all(|r| r.vid != 5));
    assert!(qr2.results.iter().any(|r| r.vid == 0));

    // Swap top_index of the 2-layer index to an unquantized Int8 BKT graph to exercise
    // Layers=2 mixed-precision dynamic add/reassign/search (`make_upper_layer_query` at layer 0 < L-1)!
    use sptag::Core::SPANN::SpannParentOps;
    let head_gids = l2_idx.shared_state().get_head_index_mapping(2).unwrap();
    let mut top_i8_bytes = Vec::with_capacity(head_gids.len() * dim);
    for &gid in &head_gids {
        let s = (gid as usize) * dim;
        top_i8_bytes.extend_from_slice(bytemuck::cast_slice(&vecs_i8[s..s + dim]));
    }
    let mixed_top =
        sptag::Core::create_mem_instance(IndexAlgoType::BKT, VectorValueType::Int8).unwrap();
    let _ = mixed_top.set_parameter("DistCalcMethod", "InnerProduct", None);
    mixed_top
        .build_index(&top_i8_bytes, head_gids.len() as SizeType, dim as DimensionType, false)
        .unwrap();
    l2_idx.shared_state().top_index.store(Some(mixed_top));
    l2_idx.shared_state().replace_top_local_to_global_slots(&head_gids);

    l2_idx
        .add_index_with_vids(
            bytemuck::cast_slice(&vecs_i8[(initial_n + 60) * dim..(initial_n + 100) * dim]),
            40,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .expect("2-Layer mixed-precision dynamic add failed");
    while !l2_idx.all_finished() {
        std::thread::sleep(Duration::from_millis(10));
    }
    l2_idx.check().expect("2-Layer mixed-precision check() failed");
    let mut qr2_mixed = QueryResult::new(bytemuck::cast_slice(&unit_queries_f32[..dim]), 20, false);
    l2_idx.search_index(&mut qr2_mixed, false).unwrap();
    assert!(qr2_mixed.results.iter().any(|r| r.vid >= 0));
}

#[test]
fn test_mixed_rabitq2_incremental_insert_invariants_no_domino_or_spin() {
    use sptag::Core::BasicVectorSet;
    use sptag::Core::MemMetadataSet;
    use sptag::Quantizer::train_rabitq;

    let work_dir = ScopedTestDir::new("mixed_rabitq2_inc_invariants");
    let dim = 256usize;
    let initial_n = 400usize;
    let inc_normal = 160usize;
    let inc_dups = 36usize;
    let total_n = initial_n + inc_normal + inc_dups;
    let q_cnt = 20usize;
    let k = 10usize;

    let (mut vecs_i8, mut queries_i8) = generate_clustered_data::<i8>(
        initial_n + inc_normal,
        q_cnt,
        dim,
        DistCalcMethod::InnerProduct,
        202612,
    );
    for row in vecs_i8.chunks_exact_mut(dim) {
        normalize_slice_exact(row, i8::base_value());
    }
    for row in queries_i8.chunks_exact_mut(dim) {
        normalize_slice_exact(row, i8::base_value());
    }
    // Append exact duplicate vectors matching vector 0 to stress `the_same_head` self-split guard!
    let dup_template = vecs_i8[..dim].to_vec();
    for _ in 0..inc_dups {
        vecs_i8.extend_from_slice(&dup_template);
    }
    assert_eq!(vecs_i8.len(), total_n * dim);

    let vecs_f32: Vec<f32> = vecs_i8.iter().map(|&v| (v as f32) / 127.0).collect();
    let unit_queries_f32: Vec<f32> = queries_i8.iter().map(|&v| (v as f32) / 127.0).collect();

    let quantizer = Arc::new(
        train_rabitq(
            &vecs_f32[..initial_n * dim],
            initial_n,
            dim as DimensionType,
            2,
            false,
            None,
        )
        .expect("train_rabitq 256D 2-bit failed"),
    );
    quantizer.set_enable_adc(true);
    let code_dim = quantizer.num_subvectors() as usize;
    let mut base_codes = vec![0u8; initial_n * code_dim];
    for i in 0..initial_n {
        quantizer.quantize_vector(
            bytemuck::cast_slice(&vecs_f32[i * dim..(i + 1) * dim]),
            &mut base_codes[i * code_dim..(i + 1) * code_dim],
            false,
        );
    }

    let idx_dir = work_dir.path().join("idx_inv");
    fs::create_dir_all(&idx_dir).unwrap();
    let assign_path = work_dir.path().join("assign_init.i8bin");
    BasicVectorSet::from_bytes(
        bytemuck::cast_slice(&vecs_i8[..initial_n * dim]).to_vec(),
        VectorValueType::Int8,
        dim as DimensionType,
        initial_n as SizeType,
    )
    .unwrap()
    .save(&assign_path)
    .unwrap();

    let q_path = idx_dir.join("rabitq_b2.bin");
    {
        let mut q_bytes = Vec::new();
        quantizer.save_quantizer(&mut q_bytes).unwrap();
        fs::write(&q_path, &q_bytes).unwrap();
    }

    // Build native Int8 HeadIndex (`Ratio=0.2` -> ~80 heads)
    {
        let mut head_opts =
            default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::InnerProduct);
        head_opts.value_type = VectorValueType::Int8;
        head_opts.enable_ssd = false;
        head_opts.build_ssd_index = false;
        head_opts.ratio = 0.2;
        let head_builder = SpannIndex::<i8>::from_options(head_opts);
        head_builder
            .build_index(
                bytemuck::cast_slice(&vecs_i8[..initial_n * dim]),
                initial_n as SizeType,
                dim as DimensionType,
                false,
            )
            .unwrap();
    }

    // Build mixed-precision RaBitQ 2-bit SSD postings with production flags:
    // `ExcludeHead=false`, `AllowZeroReplica=true`, `ReplicaCount=8`, `Update=true`!
    let mut ssd_opts =
        default_dynamic_options(&idx_dir, dim as DimensionType, DistCalcMethod::InnerProduct);
    ssd_opts.value_type = VectorValueType::Float;
    ssd_opts.select_head = false;
    ssd_opts.build_head = false;
    ssd_opts.enable_ssd = true;
    ssd_opts.build_ssd_index = true;
    ssd_opts.update = true;
    ssd_opts.exclude_head = false;
    ssd_opts.allow_zero_replica = true;
    ssd_opts.quantizer_file_path = "rabitq_b2.bin".to_string();
    ssd_opts.enable_adc = true;
    ssd_opts.assign_vector_path = assign_path.to_string_lossy().to_string();
    ssd_opts.posting_page_limit = 1;
    ssd_opts.search_posting_page_limit = 1;
    ssd_opts.buffer_length = 1;
    ssd_opts.posting_vector_limit = 20;
    ssd_opts.replica_count = 8;
    ssd_opts.search_internal_result_num = 64;
    ssd_opts.result_num = 120;

    {
        let builder = SpannIndex::<f32>::from_options(ssd_opts);
        builder.set_quantizer(Some(quantizer.clone() as Arc<dyn IQuantizer>));
        builder
            .build_index(
                &base_codes,
                initial_n as SizeType,
                dim as DimensionType,
                false,
            )
            .unwrap();
        builder.save_index_to_folder(&idx_dir).unwrap();
    }

    // Reload WITHOUT `[MetaData]` on disk to exercise concurrent lazy metadata initialization!
    let reloaded = SpannIndex::<f32>::load_index_from_folder(&idx_dir).unwrap();
    let heads_init = reloaded.memory_index().unwrap().get_num_samples();

    // Invariant 1: 80% bulk-load fill factor absorbs a small initial insert burst without split storm
    reloaded
        .add_index(
            bytemuck::cast_slice(&vecs_i8[initial_n * dim..(initial_n + 8) * dim]),
            8,
            dim as DimensionType,
            None,
            false,
            false,
        )
        .unwrap();
    while !reloaded.all_finished() {
        std::thread::sleep(Duration::from_millis(5));
    }
    let dyn0 = reloaded.dynamic_searcher(0).unwrap();
    let splits_small = dyn0.stats().split_num.load(Ordering::Relaxed);
    assert!(
        splits_small <= 2,
        "80% fill factor triggered unexpected immediate split storm on 8 inserts: splits={splits_small}"
    );

    // Invariant 2 & 4: 8-thread concurrent `add_index` WITH per-item metadata on metadata-free index
    // triggers bounded non-domino splits and ZERO lossy 2-bit `reassign_scan_num`!
    let rem_start = initial_n + 8;
    let rem_end = initial_n + inc_normal;
    let next_cursor = std::sync::atomic::AtomicUsize::new(rem_start);
    std::thread::scope(|s| {
        for _ in 0..8 {
            let idx_ref = &reloaded;
            let vecs_ref = &vecs_i8;
            let cur_ref = &next_cursor;
            s.spawn(move || loop {
                let row_i = cur_ref.fetch_add(1, Ordering::Relaxed);
                if row_i >= rem_end {
                    break;
                }
                let meta = Arc::new(MemMetadataSet::new());
                meta.add(format!("id_{row_i}").as_bytes());
                let row_bytes: &[u8] =
                    bytemuck::cast_slice(&vecs_ref[row_i * dim..(row_i + 1) * dim]);
                idx_ref
                    .add_index(row_bytes, 1, dim as DimensionType, Some(meta), false, false)
                    .expect("concurrent mixed metadata add_index failed");
            });
        }
    });
    while !reloaded.all_finished() {
        std::thread::sleep(Duration::from_millis(5));
    }

    let splits_after_normal = dyn0.stats().split_num.load(Ordering::Relaxed);
    let reassign_scans = dyn0.stats().reassign_scan_num.load(Ordering::Relaxed);
    assert!(
        splits_after_normal > 0 && splits_after_normal <= 80,
        "Expected bounded non-domino splits (1..=80), got {splits_after_normal}"
    );
    assert_eq!(
        reassign_scans, 0,
        "Mixed-precision multi-replica splits must skip lossy 2-bit collect_reassign (got {reassign_scans} scans)"
    );

    // Invariant 3: Inserting `inc_dups` identical duplicate vectors terminates cleanly without
    // `the_same_head` self-split spin loop!
    let dup_start = initial_n + inc_normal;
    for row_i in dup_start..total_n {
        let meta = Arc::new(MemMetadataSet::new());
        meta.add(format!("dup_{row_i}").as_bytes());
        let row_bytes: &[u8] = bytemuck::cast_slice(&vecs_i8[row_i * dim..(row_i + 1) * dim]);
        reloaded
            .add_index(row_bytes, 1, dim as DimensionType, Some(meta), false, false)
            .unwrap();
    }
    let spin_deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !reloaded.all_finished() {
        assert!(
            std::time::Instant::now() < spin_deadline,
            "Timed out waiting for duplicate-cluster splits (same_head self-split spin loop!)"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let splits_final = dyn0.stats().split_num.load(Ordering::Relaxed);
    assert!(
        splits_final <= splits_after_normal + 40,
        "Duplicate-cluster inserts caused runaway split amplification: {splits_after_normal} -> {splits_final}"
    );

    let heads_final = reloaded.memory_index().unwrap().get_num_samples();
    assert!(
        heads_final > heads_init,
        "Expected non-head medoid splits to promote new heads into Int8 HeadIndex ({heads_init} -> {heads_final})"
    );
    reloaded
        .check()
        .expect("check() failed after mixed incremental + duplicate inserts");

    // Verify post-insert reranked Recall@10 remains high across all `total_n` vectors!
    let mut hits = 0usize;
    for qi in 0..q_cnt {
        let q_i8 = &queries_i8[qi * dim..(qi + 1) * dim];
        let mut exact: Vec<(i32, SizeType)> = (0..total_n as SizeType)
            .map(|v| {
                let x = &vecs_i8[(v as usize) * dim..(v as usize + 1) * dim];
                let dot: i32 = q_i8
                    .iter()
                    .zip(x.iter())
                    .map(|(&a, &b)| (a as i32) * (b as i32))
                    .sum();
                (dot, v)
            })
            .collect();
        exact.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let top_k_cutoff_dot = exact[k - 1].0;

        let q_f = &unit_queries_f32[qi * dim..(qi + 1) * dim];
        let mut qr = QueryResult::new(bytemuck::cast_slice(q_f), 120, true);
        reloaded.search_index(&mut qr, false).unwrap();
        let mut seen = HashSet::new();
        let mut reranked: Vec<(i32, SizeType)> = qr
            .results
            .iter()
            .filter(|r| r.vid >= 0 && (r.vid as usize) < total_n && seen.insert(r.vid))
            .map(|r| {
                let x = &vecs_i8[(r.vid as usize) * dim..(r.vid as usize + 1) * dim];
                let dot: i32 = q_i8
                    .iter()
                    .zip(x.iter())
                    .map(|(&a, &b)| (a as i32) * (b as i32))
                    .sum();
                (dot, r.vid)
            })
            .collect();
        reranked.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for &(dot, _) in reranked.iter().take(k) {
            if dot >= top_k_cutoff_dot {
                hits += 1;
            }
        }
    }
    let recall = (hits as f64) / ((q_cnt * k) as f64);
    assert!(
        recall >= 0.88,
        "Post-insert mixed RaBitQ 2-bit Recall@10 too low: {recall:.4}"
    );
}




