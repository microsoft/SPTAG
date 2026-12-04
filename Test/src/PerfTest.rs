use sptag::Helper::arguments_parser::{read_binary_query_results, IniOverride, SplitMix64};
use sptag::cli::{
    balanced_data_partition, index_builder, index_searcher, quantizer, spfresh, ssd_serving,
};
use sptag::Core::{
    add_point_to_query_result, sort_query_result, BasicVectorSet, Dataset, DimensionType,
    DistCalcMethod, ErrorCode, FileMetadataSet, IQuantizer, IndexAlgoType, MemMetadataSet,
    MetadataSet, QueryResult, QuantizerType, SizeType, SptagResult, TopKResultSet, VectorFileType,
    VectorIndex, VectorValueType,
};
use sptag::Core::Graph::BktIndex;
use sptag::Quantizer::load_quantizer_from_file;
use sptag::Core::SPANN::{IExtraSearcher, Options, SearchStats, SpannIndexOps};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

/// Workspace-local test directory guard inside `target/sptag_cli_test_runs/` (never `/tmp`).
struct ScopedTestDir {
    path: PathBuf,
}

impl ScopedTestDir {
    fn new(name: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let target_base = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or(&manifest_dir)
            .join("target")
            .join("sptag_cli_test_runs");
        let path = target_base.join(format!("{}_{}_{}", name, std::process::id(), id));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create workspace-local test dir");
        Self { path }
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

/// Generates clustered synthetic `f32` base + query datasets where nearest-neighbor structure
/// is well-conditioned for PQ, OPQ, RaBitQ, BKT, KDT, and partition tests.
fn generate_clustered_f32_data(
    num_base: usize,
    num_queries: usize,
    dim: usize,
    num_clusters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in 0..num_clusters {
        for d in 0..dim {
            centers[c * dim + d] = (rng.next_f32_unit() * 2.0 - 1.0) * 25.0;
        }
    }

    let mut base = vec![0.0_f32; num_base * dim];
    for i in 0..num_base {
        let c = i % num_clusters;
        for d in 0..dim {
            let noise = (rng.next_f32_unit() * 2.0 - 1.0) * 3.0;
            base[i * dim + d] = centers[c * dim + d] + noise;
        }
    }

    let mut queries = vec![0.0_f32; num_queries * dim];
    for q in 0..num_queries {
        let c = q % num_clusters;
        for d in 0..dim {
            let noise = (rng.next_f32_unit() * 2.0 - 1.0) * 2.5;
            queries[q * dim + d] = centers[c * dim + d] + noise;
        }
    }

    (base, queries)
}

// ============================================================================
// 1. Quantizer CLI / Lib Tests (PQ, OPQ, RaBitQ + Binary Subprocess)
// ============================================================================

#[test]
fn test_quantizer_pq_opq_and_rabitq_end_to_end() {
    let dir = ScopedTestDir::new("quantizer_all");
    let num_vecs = 192usize;
    let dim = 64usize;
    let (base_f32, _) = generate_clustered_f32_data(num_vecs, 8, dim, 12, 1001);

    let input_path = dir.path().join("raw_base.bin");
    let raw_vs = BasicVectorSet::from_slice(&base_f32, dim as DimensionType).unwrap();
    raw_vs.save(&input_path).unwrap();

    // 1A. Train PQQuantizer (M = 8 subvectors, Ks = 32)
    let pq_model_path = dir.path().join("pq_model.bin");
    let pq_codes_path = dir.path().join("pq_codes.bin");
    let pq_rec_path = dir.path().join("pq_rec.bin");
    let pq_full_path = dir.path().join("pq_full.bin");

    let pq_opts = quantizer::QuantizerOptions {
        input_value_type: VectorValueType::Float,
        dimension: dim as DimensionType,
        input_file_type: VectorFileType::DEFAULT,
        thread_num: 4,
        input_files: input_path.to_string_lossy().to_string(),
        output_file: pq_codes_path.to_string_lossy().to_string(),
        output_full_vec_file: pq_full_path.to_string_lossy().to_string(),
        output_reconstruct_vec_file: pq_rec_path.to_string_lossy().to_string(),
        output_quantizer_file: pq_model_path.to_string_lossy().to_string(),
        quantizer_type: QuantizerType::PQQuantizer,
        quantized_dim: 8,
        training_samples: 96, // exercises multi-batch streaming quantization (2 batches of 96)
        ks_per_subvector: 32,
        max_iters: 15,
        seed: 7,
        ..Default::default()
    };
    let pq_report = quantizer::run(&pq_opts).unwrap();
    assert_eq!(pq_report.vectors_processed, num_vecs as SizeType);
    assert_eq!(pq_report.quantized_dimension, 8);

    let loaded_pq = load_quantizer_from_file(&pq_model_path).unwrap().unwrap();
    assert_eq!(loaded_pq.quantizer_type(), QuantizerType::PQQuantizer);
    assert_eq!(loaded_pq.num_subvectors(), 8);
    assert_eq!(loaded_pq.reconstruct_dim(), dim as DimensionType);

    let pq_codes = BasicVectorSet::load(&pq_codes_path, VectorValueType::UInt8).unwrap();
    assert_eq!(pq_codes.count(), num_vecs as SizeType);
    assert_eq!(pq_codes.dimension(), 8);

    let pq_rec = BasicVectorSet::load(&pq_rec_path, VectorValueType::Float).unwrap();
    assert_eq!(pq_rec.count(), num_vecs as SizeType);
    assert_eq!(pq_rec.dimension(), dim as DimensionType);
    assert!(pq_rec.as_slice::<f32>().unwrap().iter().all(|v| v.is_finite()));

    let pq_full = BasicVectorSet::load(&pq_full_path, VectorValueType::Float).unwrap();
    assert_eq!(pq_full.data(), raw_vs.data());

    // 1B. Train OPQQuantizer via CLI argument parser (M = 8 subvectors, Ks = 32)
    let opq_model_path = dir.path().join("opq_model.bin");
    let opq_codes_path = dir.path().join("opq_codes.bin");
    let opq_rec_path = dir.path().join("opq_rec.bin");

    let opq_report = quantizer::run_cli([
        "quantizer",
        "-i",
        input_path.to_str().unwrap(),
        "-o",
        opq_codes_path.to_str().unwrap(),
        "-d",
        "64",
        "-v",
        "Float",
        "-f",
        "DEFAULT",
        "-qt",
        "OPQQuantizer",
        "-qd",
        "8",
        "-oq",
        opq_model_path.to_str().unwrap(),
        "-orv",
        opq_rec_path.to_str().unwrap(),
        "--ks",
        "32",
        "--max-iters",
        "10",
        "--opq-iters",
        "4",
        "-t",
        "4",
    ])
    .unwrap();
    assert_eq!(opq_report.vectors_processed, num_vecs as SizeType);
    let loaded_opq = load_quantizer_from_file(&opq_model_path).unwrap().unwrap();
    assert_eq!(loaded_opq.quantizer_type(), QuantizerType::OPQQuantizer);
    let opq_codes = BasicVectorSet::load(&opq_codes_path, VectorValueType::UInt8).unwrap();
    assert_eq!(opq_codes.count(), num_vecs as SizeType);
    assert_eq!(opq_codes.dimension(), 8);
    let opq_rec = BasicVectorSet::load(&opq_rec_path, VectorValueType::Float).unwrap();
    assert_eq!(opq_rec.count(), num_vecs as SizeType);

    // 1C. Train RaBitQQuantizer (4-bit) via compiled `quantizer` binary subprocess!
    let rabitq_model_path = dir.path().join("rabitq_model.bin");
    let rabitq_codes_path = dir.path().join("rabitq_codes.bin");
    let rabitq_rec_path = dir.path().join("rabitq_rec.bin");

    let status = Command::new(env!("CARGO_BIN_EXE_quantizer"))
        .args([
            "-i",
            input_path.to_str().unwrap(),
            "-o",
            rabitq_codes_path.to_str().unwrap(),
            "-d",
            "64",
            "-v",
            "Float",
            "-f",
            "DEFAULT",
            "-q",
            "RaBitQ",
            "-qd",
            "4",
            "-oq",
            rabitq_model_path.to_str().unwrap(),
            "-orv",
            rabitq_rec_path.to_str().unwrap(),
            "-t",
            "4",
        ])
        .status()
        .expect("spawn quantizer binary");
    assert!(status.success(), "quantizer binary failed for RaBitQ");

    let loaded_rbq = load_quantizer_from_file(&rabitq_model_path).unwrap().unwrap();
    assert_eq!(loaded_rbq.quantizer_type(), QuantizerType::RaBitQQuantizer);
    let expected_code_dim = (64 * 4 / 8) + 24; // 56 bytes (6 float factors in v5 IP-capable model)
    assert_eq!(loaded_rbq.num_subvectors(), expected_code_dim);

    let rbq_codes = BasicVectorSet::load(&rabitq_codes_path, VectorValueType::UInt8).unwrap();
    assert_eq!(rbq_codes.count(), num_vecs as SizeType);
    assert_eq!(rbq_codes.dimension(), expected_code_dim);

    let rbq_rec = BasicVectorSet::load(&rabitq_rec_path, VectorValueType::Float).unwrap();
    assert_eq!(rbq_rec.count(), num_vecs as SizeType);
    assert_eq!(rbq_rec.dimension(), dim as DimensionType);
}

// ============================================================================
// 2. IndexBuilder + IndexSearcher End-to-End (BKT & KDT, Unquantized & RaBitQAutoTune)
// ============================================================================

#[test]
fn test_index_builder_and_searcher_bkt_kdt_unquantized_and_metadata() {
    let dir = ScopedTestDir::new("builder_searcher_unquant");
    let num_base = 240usize;
    let num_queries = 24usize;
    let dim = 32usize;
    let (base_f32, query_f32) = generate_clustered_f32_data(num_base, num_queries, dim, 12, 2026);

    let base_path = dir.path().join("base.bin");
    let query_path = dir.path().join("query.bin");
    BasicVectorSet::from_slice(&base_f32, dim as DimensionType)
        .unwrap()
        .save(&base_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();

    // Create metadata files (`meta.bin`, `metaidx.bin`) tagging even/odd groups for filter tests.
    let meta_path = dir.path().join("meta.bin");
    let meta_idx_path = dir.path().join("metaidx.bin");
    let meta_set = MemMetadataSet::new();
    for i in 0..num_base {
        let tag = format!("doc_{}_grp_{}", i, if i % 2 == 0 { "even" } else { "odd" });
        meta_set.add(tag.as_bytes());
    }
    meta_set.save_to_files(&meta_path, &meta_idx_path).unwrap();
    let paired_input = format!(
        "{},{},{}",
        base_path.to_string_lossy(),
        meta_path.to_string_lossy(),
        meta_idx_path.to_string_lossy()
    );

    for algo in ["BKT", "KDT"] {
        let index_dir = dir.path().join(format!("idx_{algo}"));
        let truth_path = dir.path().join(format!("truth_{algo}.bin"));
        let bin_res_path = dir.path().join(format!("res_{algo}.bin"));
        let txt_res_path = dir.path().join(format!("res_{algo}.txt"));

        // Build index via `index_builder::run_cli` with `Section.Key=Value` overrides + metadata mapping
        let build_rep = index_builder::run_cli([
            "index_builder",
            "-d",
            "32",
            "-v",
            "Float",
            "--inputformat",
            "DEFAULT",
            "-i",
            &paired_input,
            "-o",
            index_dir.to_str().unwrap(),
            "-a",
            algo,
            "-t",
            "4",
            "-m",
            "Index.DistCalcMethod=L2",
            "Index.NeighborhoodSize=16",
            "Index.TPTNumber=4",
            "Index.RefineIterations=2",
        ])
        .unwrap();
        assert_eq!(build_rep.num_vectors, num_base as SizeType);
        assert!(index_dir.join("indexloader.ini").exists());

        // Search with truth generation (`-g`), MaxCheck sweep (`128#2048`), binary result output
        let search_rep = index_searcher::run_cli([
            "index_searcher",
            "-d",
            "32",
            "-v",
            "Float",
            "-f",
            "DEFAULT",
            "-i",
            query_path.to_str().unwrap(),
            "-x",
            index_dir.to_str().unwrap(),
            "-r",
            truth_path.to_str().unwrap(),
            "-g",
            "true",
            "-df",
            base_path.to_str().unwrap(),
            "-dft",
            "DEFAULT",
            "-k",
            "10",
            "-b",
            "10",
            "-t",
            "4",
            "-m",
            "128#2048",
            "-o",
            bin_res_path.to_str().unwrap(),
            "-of",
            "1",
        ])
        .unwrap();

        assert_eq!(search_rep.total_queries, num_queries);
        assert_eq!(search_rep.metrics_by_max_check.len(), 2);
        let high_mc = &search_rep.metrics_by_max_check[1];
        assert!(
            high_mc.recall_at_k >= 0.95,
            "{algo} unquantized Recall@10 = {} < 0.95",
            high_mc.recall_at_k
        );
        assert!(high_mc.qps > 0.0);
        assert!(high_mc.latency_ms.p99 >= high_mc.latency_ms.p50);
        assert!(truth_path.exists());

        let bin_rows = read_binary_query_results(&bin_res_path).unwrap();
        assert_eq!(bin_rows.len(), num_queries);
        assert_eq!(bin_rows[0].len(), 10);
        assert!(bin_rows[0][0].0 >= 0);

        // Also test metadata output (`--withmeta`) + metadata substring filter (`--filter grp_even`)
        let filtered_rep = index_searcher::run_cli([
            "index_searcher",
            "-d",
            "32",
            "-v",
            "Float",
            "-f",
            "DEFAULT",
            "-i",
            query_path.to_str().unwrap(),
            "-x",
            index_dir.to_str().unwrap(),
            "-k",
            "5",
            "-t",
            "2",
            "-a",
            "--filter",
            "grp_even",
            "-o",
            txt_res_path.to_str().unwrap(),
            "-of",
            "0",
        ])
        .unwrap();
        assert_eq!(filtered_rep.total_queries, num_queries);
        let txt_out = fs::read_to_string(&txt_res_path).unwrap();
        let lines: Vec<&str> = txt_out.lines().collect();
        assert_eq!(lines.len(), num_queries);
        for line in lines {
            assert!(
                !line.contains("grp_odd"),
                "Filtered search returned odd metadata line: {line}"
            );
            assert!(line.contains("grp_even"));
        }
    }
}

#[test]
fn test_index_builder_and_searcher_with_rabitq_autotune_bkt_and_kdt() {
    let dir = ScopedTestDir::new("builder_rabitq_autotune");
    let num_base = 240usize;
    let num_queries = 20usize;
    let dim = 64usize;
    let (base_f32, query_f32) = generate_clustered_f32_data(num_base, num_queries, dim, 12, 4242);

    let base_path = dir.path().join("base64.bin");
    let query_path = dir.path().join("query64.bin");
    BasicVectorSet::from_slice(&base_f32, dim as DimensionType)
        .unwrap()
        .save(&base_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();

    // Write builder INI with `[RaBitQAutoTune]` keys (`Enable`, `TargetRecall`, `MaxBytesBudget`,
    // `NumSamples`, `OversampleFactor`).
    let config_path = dir.path().join("autotune.ini");
    fs::write(
        &config_path,
        "\
[Index]
DistCalcMethod=L2
NeighborhoodSize=24
TPTNumber=4
RefineIterations=2
MaxCheck=2048

[RaBitQAutoTune]
Enable=true
TargetRecall=0.92
MaxBytesBudget=128
NumSamples=240
TestQueries=24
ResultCount=10
OversampleFactor=1
",
    )
    .unwrap();

    // Test both BKT (via compiled subprocess binaries!) and KDT (in-process library)
    for (algo, use_subprocess) in [("BKT", true), ("KDT", false)] {
        let index_dir = dir.path().join(format!("autotune_{algo}"));
        let truth_path = dir.path().join(format!("autotune_truth_{algo}.bin"));
        let res_path = dir.path().join(format!("autotune_res_{algo}.bin"));

        if use_subprocess {
            let b_status = Command::new(env!("CARGO_BIN_EXE_indexbuilder"))
                .args([
                    "-d",
                    "64",
                    "-v",
                    "Float",
                    "--inputformat",
                    "DEFAULT",
                    "-i",
                    base_path.to_str().unwrap(),
                    "-o",
                    index_dir.to_str().unwrap(),
                    "-a",
                    algo,
                    "-t",
                    "4",
                    "-c",
                    config_path.to_str().unwrap(),
                ])
                .status()
                .expect("spawn index_builder");
            assert!(b_status.success(), "index_builder subprocess failed");

            let s_status = Command::new(env!("CARGO_BIN_EXE_indexsearcher"))
                .args([
                    "-d",
                    "64",
                    "-v",
                    "Float",
                    "-f",
                    "DEFAULT",
                    "-i",
                    query_path.to_str().unwrap(),
                    "-x",
                    index_dir.to_str().unwrap(),
                    "-r",
                    truth_path.to_str().unwrap(),
                    "-g",
                    "-df",
                    base_path.to_str().unwrap(),
                    "-dft",
                    "DEFAULT",
                    "-k",
                    "10",
                    "-t",
                    "4",
                    "-m",
                    "2048",
                    "--adc",
                    "true",
                    "-o",
                    res_path.to_str().unwrap(),
                    "-of",
                    "1",
                ])
                .status()
                .expect("spawn index_searcher");
            assert!(s_status.success(), "index_searcher subprocess failed");
        } else {
            let build_rep = index_builder::run_cli([
                "index_builder",
                "-d",
                "64",
                "-v",
                "Float",
                "--inputformat",
                "DEFAULT",
                "-i",
                base_path.to_str().unwrap(),
                "-o",
                index_dir.to_str().unwrap(),
                "-a",
                algo,
                "-t",
                "4",
                "-c",
                config_path.to_str().unwrap(),
            ])
            .unwrap();
            assert!(build_rep.auto_tuned_bits.unwrap() >= 1);
            assert!(build_rep.auto_tuned_recall.unwrap() >= 0.92);
        }

        // Verify `auto_tuned_quantizer.bin` was saved and is a valid RaBitQQuantizer
        let auto_q_path = index_dir.join("auto_tuned_quantizer.bin");
        assert!(
            auto_q_path.exists(),
            "Expected auto_tuned_quantizer.bin in {:?}",
            index_dir
        );
        let loaded_q = load_quantizer_from_file(&auto_q_path).unwrap().unwrap();
        assert_eq!(loaded_q.quantizer_type(), QuantizerType::RaBitQQuantizer);
        assert!((loaded_q.num_subvectors() as usize) <= 128);

        // Run in-process `index_searcher` to inspect exact Recall@10 >= 0.90
        let search_rep = index_searcher::run(&index_searcher::SearcherOptions {
            input_value_type: VectorValueType::Float,
            dimension: dim as DimensionType,
            input_file_type: VectorFileType::DEFAULT,
            thread_num: 4,
            query_file: query_path.to_string_lossy().to_string(),
            index_folder: index_dir.to_string_lossy().to_string(),
            data_file: base_path.to_string_lossy().to_string(),
            data_file_type: VectorFileType::DEFAULT,
            truth_file: truth_path.to_string_lossy().to_string(),
            result_file: res_path.to_string_lossy().to_string(),
            max_check: "2048".to_string(),
            k: 10,
            gen_truth: true,
            enable_adc: Some(true),
            output_format: 1,
            ..Default::default()
        })
        .unwrap();

        let recall = search_rep.metrics_by_max_check[0].recall_at_k;
        assert!(
            recall >= 0.90,
            "{algo} RaBitQAutoTune Recall@10 = {recall} < 0.90"
        );
        let rows = read_binary_query_results(&res_path).unwrap();
        assert_eq!(rows.len(), num_queries);
        assert_eq!(rows[0].len(), 10);
    }
}

// ============================================================================
// 3. BalancedDataPartition Tests (3 Balanced Shards + Boundary Replicas + GID Mapping)
// ============================================================================

#[test]
fn test_balanced_data_partition_three_shards_with_boundary_replicas() {
    let dir = ScopedTestDir::new("balanced_partition_3shards");
    let num_vecs = 180usize;
    let dim = 24usize;
    let (base_f32, _) = generate_clustered_f32_data(num_vecs, 4, dim, 3, 999);

    let vec_path = dir.path().join("all_vectors.bin");
    let meta_path = dir.path().join("all_meta.bin");
    let meta_idx_path = dir.path().join("all_metaidx.bin");
    let out_dir = dir.path().join("shards");

    let orig_vs = BasicVectorSet::from_slice(&base_f32, dim as DimensionType).unwrap();
    orig_vs.save(&vec_path).unwrap();

    let orig_meta = MemMetadataSet::new();
    for i in 0..num_vecs {
        orig_meta.add(format!("vec-meta-{i}").as_bytes());
    }
    orig_meta.save_to_files(&meta_path, &meta_idx_path).unwrap();

    let paired_input = format!(
        "{},{},{}",
        vec_path.to_string_lossy(),
        meta_path.to_string_lossy(),
        meta_idx_path.to_string_lossy()
    );

    let report = balanced_data_partition::run_cli([
        "balanced_data_partition",
        "-i",
        &paired_input,
        "-d",
        "24",
        "-v",
        "Float",
        "-f",
        "DEFAULT",
        "-c",
        "3",
        "-a",
        "2",
        "--rng-factor",
        "1.0",
        "--vectorscale",
        "1.8",
        "-e",
        "42",
        "-t",
        "4",
        "-o",
        out_dir.to_str().unwrap(),
    ])
    .unwrap();

    assert_eq!(report.num_input_vectors, num_vecs as SizeType);
    assert_eq!(report.num_clusters, 3);
    assert_eq!(report.cluster_counts.len(), 3);
    assert_eq!(report.vector_shard_files.len(), 3);
    assert_eq!(report.gid_shard_files.len(), 3);

    // Every shard should be non-empty and reasonably balanced, and boundary replicas should make total > num_vecs.
    for (cid, &cnt) in report.cluster_counts.iter().enumerate() {
        assert!(
            (30..=140).contains(&(cnt as usize)),
            "Shard {cid} size {cnt} is not balanced"
        );
    }
    assert!(
        report.total_assignments > num_vecs,
        "Expected boundary replication to produce > {num_vecs} total assignments, got {}",
        report.total_assignments
    );

    // Verify all 3 shard vector files, global ID mappings, and metadata shards!
    let mut covered_global_ids = BTreeSet::new();
    let mut replicated_global_ids = 0usize;

    for cid in 0..3 {
        let shard_vs =
            BasicVectorSet::load(&report.vector_shard_files[cid], VectorValueType::Float).unwrap();
        assert_eq!(shard_vs.count(), report.cluster_counts[cid]);
        assert_eq!(shard_vs.dimension(), dim as DimensionType);

        let gid_ds = Dataset::<SizeType>::new();
        gid_ds
            .load_from_file(&report.gid_shard_files[cid], 1024, 1024)
            .unwrap();
        assert_eq!(gid_ds.rows(), shard_vs.count());
        assert_eq!(gid_ds.cols(), 1);

        let shard_meta = FileMetadataSet::open(
            &out_dir.join(format!("meta.bin.{cid}")),
            &out_dir.join(format!("metaindex.bin.{cid}")),
        )
        .unwrap();
        assert_eq!(shard_meta.count(), shard_vs.count());

        for local_idx in 0..shard_vs.count() {
            let gid = gid_ds.get_row(local_idx).unwrap()[0];
            assert!(gid >= 0 && (gid as usize) < num_vecs);
            assert_eq!(
                shard_vs.get_vector(local_idx).unwrap(),
                orig_vs.get_vector(gid).unwrap(),
                "Shard {cid} local row {local_idx} vector mismatch with global ID {gid}"
            );
            assert_eq!(
                shard_meta.get_metadata(local_idx).unwrap(),
                format!("vec-meta-{gid}").into_bytes()
            );
            if !covered_global_ids.insert(gid) {
                replicated_global_ids += 1;
            }
        }
    }

    // 100% ID mapping completeness!
    assert_eq!(covered_global_ids.len(), num_vecs);
    assert!(replicated_global_ids > 0);

    // Also test `LocalPartition` stage using the saved `labels.bin` via subprocess binary!
    let local_out_dir = dir.path().join("local_stage_shards");
    let labels_path = report.labels_path.as_ref().unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_balanceddatapartition"))
        .args([
            "-i",
            vec_path.to_str().unwrap(),
            "-d",
            "24",
            "-v",
            "Float",
            "-f",
            "DEFAULT",
            "-c",
            "3",
            "--stage",
            "LocalPartition",
            "--labels",
            labels_path.to_str().unwrap(),
            "-o",
            local_out_dir.to_str().unwrap(),
        ])
        .status()
        .expect("spawn balanced_data_partition");
    assert!(status.success());
    for cid in 0..3 {
        let local_vs = BasicVectorSet::load(
            &local_out_dir.join(format!("vectors.bin.0.{cid}")),
            VectorValueType::Float,
        )
        .unwrap();
        assert_eq!(local_vs.count(), report.cluster_counts[cid]);
    }
}

// ============================================================================
// 4. Mock `SpannIndexOps` + `ssd_serving` & `spfresh` Full Harness Verification
// ============================================================================

/// Lightweight in-memory `SpannIndexOps` implementation backed by a real `BktIndex<f32>` head
/// index + exact posting store so every `ssd_serving` and `spfresh` code path executes for real.
struct MockSpannIndex {
    options: RwLock<Options>,
    quantizer: RwLock<Option<Arc<dyn IQuantizer>>>,
    metadata: RwLock<Option<Arc<dyn MetadataSet>>>,
    head_index: Arc<BktIndex<f32>>,
    live_vectors: RwLock<BTreeMap<SizeType, Vec<f32>>>,
    head_to_postings: RwLock<BTreeMap<SizeType, BTreeSet<SizeType>>>,
    next_vid: AtomicI32,
    deleted_count: AtomicI32,
    checkpoints: AtomicUsize,
    compactions: AtomicUsize,
    merge_stopped: AtomicBool,
    pending_polls: AtomicUsize,
}

impl MockSpannIndex {
    fn new() -> Self {
        let opts = Options {
            value_type: VectorValueType::Float,
            dist_calc_method: DistCalcMethod::L2,
            ..Default::default()
        };
        Self {
            options: RwLock::new(opts),
            quantizer: RwLock::new(None),
            metadata: RwLock::new(None),
            head_index: Arc::new(BktIndex::<f32>::new()),
            live_vectors: RwLock::new(BTreeMap::new()),
            head_to_postings: RwLock::new(BTreeMap::new()),
            next_vid: AtomicI32::new(0),
            deleted_count: AtomicI32::new(0),
            checkpoints: AtomicUsize::new(0),
            compactions: AtomicUsize::new(0),
            merge_stopped: AtomicBool::new(false),
            pending_polls: AtomicUsize::new(0),
        }
    }

    fn seed_from_vector_set(&self, vs: &BasicVectorSet) -> SptagResult<()> {
        let dim = vs.dimension();
        let d_u = dim as usize;
        let count = vs.count();
        let slice = vs.as_slice::<f32>().ok_or(ErrorCode::FailedParseValue)?;

        // Select every 4th vector as a head vector and build a real `BktIndex<f32>`.
        let head_step = 4usize;
        let mut head_floats = Vec::new();
        let mut head_global_ids = Vec::new();
        for i in (0..(count as usize)).step_by(head_step) {
            head_floats.extend_from_slice(&slice[i * d_u..(i + 1) * d_u]);
            head_global_ids.push(i as SizeType);
        }
        let head_vs = BasicVectorSet::from_slice(&head_floats, dim)?;
        let _ = self
            .head_index
            .set_parameter("DistCalcMethod", "L2", None);
        let _ = self
            .head_index
            .set_parameter("NeighborhoodSize", "8", None);
        let _ = self.head_index.set_parameter("TPTNumber", "2", None);
        VectorIndex::build_index(
            self.head_index.as_ref(),
            head_vs.data(),
            head_vs.count(),
            dim,
            false,
        )?;

        let mut live = self.live_vectors.write().unwrap();
        let mut postings = self.head_to_postings.write().unwrap();
        live.clear();
        postings.clear();
        for i in 0..(count as usize) {
            let v = slice[i * d_u..(i + 1) * d_u].to_vec();
            let nearest_head = (i / head_step).min(head_global_ids.len().saturating_sub(1)) as SizeType;
            postings
                .entry(nearest_head)
                .or_default()
                .insert(i as SizeType);
            live.insert(i as SizeType, v);
        }
        #[allow(clippy::unnecessary_cast)]
        let cnt32 = count as i32;
        self.next_vid.store(cnt32, Ordering::Release);
        self.deleted_count.store(0, Ordering::Release);
        self.options.write().unwrap().dim = dim;
        Ok(())
    }
}

impl VectorIndex for MockSpannIndex {
    fn build_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        _normalized: bool,
    ) -> SptagResult<()> {
        let vs =
            BasicVectorSet::from_bytes(data.to_vec(), VectorValueType::Float, dimension, vector_num)?;
        self.seed_from_vector_set(&vs)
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
        self.add_index_with_vids(data, vector_num, dimension, metadata, with_meta_index, normalized)
            .map(|_| ())
    }

    fn delete_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        if self.live_vectors.write().unwrap().remove(&id).is_some() {
            self.deleted_count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        } else {
            Err(ErrorCode::VectorNotFound)
        }
    }

    fn delete_index_by_vectors(&self, _vectors: &[u8], _vector_num: SizeType) -> SptagResult<()> {
        Ok(())
    }

    fn search_index(&self, query: &mut QueryResult, search_deleted: bool) -> SptagResult<()> {
        self.search_with_stats(query, None, search_deleted)
    }

    fn search_index_with_filter(
        &self,
        query: &mut QueryResult,
        _filter: &dyn Fn(&[u8]) -> bool,
        _max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()> {
        self.search_with_stats(query, None, search_deleted)
    }

    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let dim = self.options.read().unwrap().dim;
        let method = self.options.read().unwrap().dist_calc_method;
        sptag::Helper::arguments_parser::compute_raw_bytes_distance(
            p_x,
            p_y,
            VectorValueType::Float,
            dim,
            method,
        )
    }

    fn accurate_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.compute_distance(p_x, p_y)
    }

    fn get_sample_bytes(&self, idx: SizeType) -> Option<Vec<u8>> {
        let live = self.live_vectors.read().unwrap();
        let row = live.get(&idx)?;
        let mut out = Vec::with_capacity(row.len() * 4);
        for &v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Some(out)
    }

    fn contain_sample(&self, idx: SizeType) -> bool {
        self.live_vectors.read().unwrap().contains_key(&idx)
    }

    fn need_refine(&self) -> bool {
        false
    }

    fn refine_index(&self, _old_to_new: Option<&mut Vec<SizeType>>) -> SptagResult<Arc<dyn VectorIndex>> {
        Err(ErrorCode::Undefined)
    }

    fn get_feature_dim(&self) -> DimensionType {
        self.options.read().unwrap().dim
    }

    fn get_num_samples(&self) -> SizeType {
        self.next_vid.load(Ordering::Acquire) as SizeType
    }

    fn get_num_deleted(&self) -> SizeType {
        self.deleted_count.load(Ordering::Acquire) as SizeType
    }

    fn get_dist_calc_method(&self) -> DistCalcMethod {
        self.options.read().unwrap().dist_calc_method
    }

    fn get_index_algo_type(&self) -> IndexAlgoType {
        IndexAlgoType::SPANN
    }

    fn get_vector_value_type(&self) -> VectorValueType {
        VectorValueType::Float
    }

    fn get_parameter(&self, param: &str, section: Option<&str>) -> String {
        self.options
            .read()
            .unwrap()
            .get_parameter(section.unwrap_or("BuildSSDIndex"), param)
    }

    fn set_parameter(&self, param: &str, value: &str, section: Option<&str>) -> SptagResult<()> {
        let mut guard = self.options.write().unwrap();
        if let Some(sec) = section {
            guard.set_parameter(sec, param, value)
        } else {
            for sec in ["Base", "SelectHead", "BuildHead", "BuildSSDIndex"] {
                let _ = guard.set_parameter(sec, param, value);
            }
            Ok(())
        }
    }

    fn set_quantizer(&self, quantizer: Option<Arc<dyn IQuantizer>>) {
        *self.quantizer.write().unwrap() = quantizer;
    }

    fn get_quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.quantizer.read().unwrap().clone()
    }

    fn set_metadata(&self, metadata: Option<Arc<dyn MetadataSet>>) {
        *self.metadata.write().unwrap() = metadata;
    }

    fn get_metadata(&self) -> Option<Arc<dyn MetadataSet>> {
        self.metadata.read().unwrap().clone()
    }

    fn save_index_to_folder(&self, folder: &Path) -> SptagResult<()> {
        fs::create_dir_all(folder).map_err(|_| ErrorCode::FailedCreateFile)?;
        fs::write(
            folder.join("indexloader.ini"),
            "[Index]\nIndexAlgoType=SPANN\nValueType=Float\n",
        )
        .map_err(|_| ErrorCode::FailedCreateFile)?;
        Ok(())
    }
}

impl SpannIndexOps for MockSpannIndex {
    fn get_options(&self) -> Options {
        self.options.read().unwrap().clone()
    }

    fn set_options(&self, opts: Options) {
        *self.options.write().unwrap() = opts;
    }

    fn build_index_from_options(&self, _normalized: bool) -> SptagResult<()> {
        let opts = self.get_options();
        let vp = if !opts.vector_path.is_empty() {
            opts.vector_path.clone()
        } else {
            opts.full_vector_path.clone()
        };
        if !vp.is_empty() && Path::new(&vp).exists() {
            let vs = BasicVectorSet::load(Path::new(&vp), VectorValueType::Float)?;
            self.seed_from_vector_set(&vs)?;
        }
        if !opts.index_directory.is_empty() {
            self.save_index_to_folder(Path::new(&opts.index_directory))?;
        }
        Ok(())
    }

    fn search_with_stats(
        &self,
        query: &mut QueryResult,
        stats: Option<&mut SearchStats>,
        _search_deleted: bool,
    ) -> SptagResult<()> {
        let opts = self.get_options();
        let dim = opts.dim.max(1) as usize;
        if query.target.len() < dim * 4 {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let mut q_floats = vec![0.0_f32; dim];
        for (i, slot) in q_floats.iter_mut().enumerate().take(dim) {
            let o = i * 4;
            *slot = f32::from_le_bytes([
                query.target[o],
                query.target[o + 1],
                query.target[o + 2],
                query.target[o + 3],
            ]);
        }

        let live = self.live_vectors.read().unwrap();
        let k = query.result_num.max(1);
        let mut topk = TopKResultSet::new(k);
        for (&vid, vec_f) in live.iter() {
            let mut dist = 0.0_f32;
            for (&a, &b) in q_floats.iter().zip(vec_f.iter()) {
                let d = a - b;
                dist += d * d;
            }
            topk.add_point(vid, dist);
        }
        let sorted = topk.into_sorted_vec();
        query.reset();
        for (i, item) in sorted.into_iter().enumerate().take(query.results.len()) {
            query.results[i] = item;
        }

        if let Some(st) = stats {
            let irn = opts.search_internal_result_num.max(1);
            st.total_list_elements_count = live.len() as i32;
            st.disk_io_count = irn;
            st.disk_access_count = irn * 4;
            st.ex_set_up_latency = 0.05;
            st.disk_read_latency = 0.25;
            st.version_map_latency = 0.04;
            st.comp_latency = 0.11;
            st.ex_latency = 0.45;
            st.total_search_latency = 0.60;
            st.total_latency = 0.60;
            // Populate multi-layer breakdown metrics across layers 0 and 1
            st.layer_posting_count[0] = irn / 2;
            st.layer_list_elements_count[0] = (live.len() / 2) as i32;
            st.layer_version_check_count[0] = (live.len() / 2) as i32;
            st.layer_disk_access_count[0] = irn * 2;
            st.layer_setup_latency[0] = 0.02;
            st.layer_posting_read_latency[0] = 0.15;
            st.layer_version_map_latency[0] = 0.02;
            st.layer_comp_latency[0] = 0.06;
            st.layer_total_latency[0] = 0.25;

            st.layer_posting_count[1] = irn - irn / 2;
            st.layer_list_elements_count[1] = (live.len() - live.len() / 2) as i32;
            st.layer_version_check_count[1] = (live.len() - live.len() / 2) as i32;
            st.layer_disk_access_count[1] = irn * 2;
            st.layer_setup_latency[1] = 0.03;
            st.layer_posting_read_latency[1] = 0.10;
            st.layer_version_map_latency[1] = 0.02;
            st.layer_comp_latency[1] = 0.05;
            st.layer_total_latency[1] = 0.20;
        }
        Ok(())
    }

    fn debug_search_disk_index(
        &self,
        query: &mut QueryResult,
        _sub_internal_result_num: i32,
        internal_result_num: i32,
        _stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        mut found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
    ) -> SptagResult<()> {
        let postings = self.head_to_postings.read().unwrap();
        let live = self.live_vectors.read().unwrap();
        let dim = self.options.read().unwrap().dim.max(1) as usize;
        let mut q_floats = vec![0.0_f32; dim];
        for (i, slot) in q_floats.iter_mut().enumerate().take(dim) {
            let o = i * 4;
            *slot = f32::from_le_bytes([
                query.target[o],
                query.target[o + 1],
                query.target[o + 2],
                query.target[o + 3],
            ]);
        }

        let head_ids: Vec<SizeType> = query
            .results
            .iter()
            .take(internal_result_num.max(1) as usize)
            .filter_map(|r| (r.vid >= 0).then_some(r.vid))
            .collect();

        query.reset();
        for hid in head_ids {
            if let Some(p_vids) = postings.get(&hid) {
                for &vid in p_vids {
                    if let Some(vec_f) = live.get(&vid) {
                        let mut dist = 0.0_f32;
                        for (&a, &b) in q_floats.iter().zip(vec_f.iter()) {
                            let d = a - b;
                            dist += d * d;
                        }
                        add_point_to_query_result(query, vid, dist);
                        if let (Some(tset), Some(fmap)) = (truth, found.as_deref_mut()) {
                            if tset.contains(&vid) {
                                fmap.entry(hid).or_default().insert(vid);
                            }
                        }
                    }
                }
            }
        }
        sort_query_result(query);
        Ok(())
    }

    fn add_index_with_vids(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        _metadata: Option<Arc<dyn MetadataSet>>,
        _with_meta_index: bool,
        _normalized: bool,
    ) -> SptagResult<Vec<SizeType>> {
        let vs =
            BasicVectorSet::from_bytes(data.to_vec(), VectorValueType::Float, dimension, vector_num)?;
        let slice = vs.as_slice::<f32>().ok_or(ErrorCode::FailedParseValue)?;
        let d_u = dimension as usize;
        let mut assigned = Vec::with_capacity(vector_num as usize);
        let mut live = self.live_vectors.write().unwrap();
        for i in 0..(vector_num as usize) {
            let vid = self.next_vid.fetch_add(1, Ordering::AcqRel) as SizeType;
            live.insert(vid, slice[i * d_u..(i + 1) * d_u].to_vec());
            assigned.push(vid);
        }
        // Exercise `all_finished()` polling once per batch
        self.pending_polls.store(1, Ordering::Release);
        Ok(assigned)
    }

    fn delete_index_in_layer(&self, id: SizeType, _layer: usize) -> SptagResult<()> {
        self.delete_index_by_id(id)
    }

    fn reset_index_in_layer(&self, _id: SizeType, _layer: usize) -> SptagResult<()> {
        Ok(())
    }

    fn all_finished(&self) -> bool {
        let prev = self.pending_polls.load(Ordering::Acquire);
        if prev > 0 {
            self.pending_polls.store(prev - 1, Ordering::Release);
            false
        } else {
            true
        }
    }

    fn get_db_stat(&self) {}

    fn force_compaction(&self) {
        self.compactions.fetch_add(1, Ordering::Relaxed);
    }

    fn stop_merge(&self) {
        self.merge_stopped.store(true, Ordering::Release);
    }

    fn open_merge(&self) {
        self.merge_stopped.store(false, Ordering::Release);
    }

    fn checkpoint(&self) -> SptagResult<()> {
        self.checkpoints.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn check(&self) -> SptagResult<()> {
        Ok(())
    }

    fn memory_index(&self) -> Option<Arc<dyn VectorIndex>> {
        Some(self.head_index.clone())
    }

    fn disk_index(&self, _layer: usize) -> Option<Arc<dyn IExtraSearcher>> {
        None
    }
}

#[test]
fn test_ssd_serving_boot_program_sweeps_layers_truth_and_recall_analysis() {
    let dir = ScopedTestDir::new("ssd_serving_pipeline");
    let num_base = 128usize;
    let num_queries = 16usize;
    let dim = 16usize;
    let (base_f32, query_f32) = generate_clustered_f32_data(num_base, num_queries, dim, 8, 7001);

    let vec_path = dir.path().join("ssd_base.bin");
    let warmup_path = dir.path().join("ssd_warmup.bin");
    let query_path = dir.path().join("ssd_query.bin");
    let truth_path = dir.path().join("ssd_truth.bin");
    let res_path = dir.path().join("ssd_res.bin");
    let idx_dir = dir.path().join("spann_idx");

    BasicVectorSet::from_slice(&base_f32, dim as DimensionType)
        .unwrap()
        .save(&vec_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32[..4 * dim], dim as DimensionType)
        .unwrap()
        .save(&warmup_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();

    // 1. Write `ssd_serving.ini` testing `[SearchSSDIndex]` -> `[BuildSSDIndex]` remapping,
    // `GenerateTruth=true`, warmup, `min/step/max_internal_result_num` sweep, `rerank`, and `RecallAnalysis`.
    let ini_path = dir.path().join("ssd_serving.ini");
    fs::write(
        &ini_path,
        format!(
            "\
[Base]
ValueType=Float
DistCalcMethod=L2
IndexAlgoType=BKT
Dim=16
VectorPath={}
VectorType=DEFAULT
QueryPath={}
QueryType=DEFAULT
WarmupPath={}
WarmupType=DEFAULT
TruthPath={}
TruthType=DEFAULT
GenerateTruth=true
IndexDirectory={}

[SelectHead]
isExecute=true

[BuildHead]
isExecute=true

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
PostingPageLimit=4
InternalResultNum=32
ReplicaCount=4

[SearchSSDIndex]
isExecute=true
BuildSsdIndex=false
PostingPageLimit=6
InternalResultNum=16
MinInternalResultNum=16
StepInternalResultNum=16
MaxInternalResultNum=48
SearchTimes=2
SearchThreadNum=2
ResultNum=10
TruthResultNum=8
Rerank=8
RecallAnalysis=true
SearchResult={}
",
            vec_path.to_string_lossy(),
            query_path.to_string_lossy(),
            warmup_path.to_string_lossy(),
            truth_path.to_string_lossy(),
            idx_dir.to_string_lossy(),
            res_path.to_string_lossy()
        ),
    )
    .unwrap();

    // Verify CLI argument + override parsing
    let (parsed_cfg, cli_overrides) = ssd_serving::parse_cli_args([
        "ssd_serving",
        ini_path.to_str().unwrap(),
        "BuildSSDIndex.SearchThreadNum=4",
    ])
    .unwrap();
    assert_eq!(parsed_cfg, ini_path);
    assert_eq!(
        cli_overrides,
        vec![IniOverride::new("BuildSSDIndex", "SearchThreadNum", "4")]
    );

    let mock = Arc::new(MockSpannIndex::new());
    let mock_for_build = mock.clone();
    let mock_for_load = mock.clone();

    let mut cfg_map = ssd_serving::ConfigMap::new();
    let report = ssd_serving::boot_program_with_hooks(
        false,
        &mut cfg_map,
        Some(&ini_path),
        &cli_overrides,
        VectorValueType::Undefined,
        DistCalcMethod::Undefined,
        None,
        None,
        move |_vt| Some(mock_for_build),
        move |_folder| Ok(mock_for_load),
    )
    .unwrap();

    // Verify `[SearchSSDIndex]` remapping kept `[BuildSSDIndex] BuildSsdIndex=true` and mapped
    // `PostingPageLimit` -> `SearchPostingPageLimit=6`!
    let opts_after = mock.get_options();
    assert!(opts_after.build_ssd_index);
    assert_eq!(opts_after.posting_page_limit, 4);
    assert_eq!(opts_after.search_posting_page_limit, 6);
    assert_eq!(opts_after.search_thread_num, 4);

    assert!(report.built_index);
    assert!(!report.loaded_index);
    assert!(report.generated_truth);
    assert!(truth_path.exists());

    let srep = report.search_report.expect("search_report present");
    assert!(srep.warmup_executed);
    assert_eq!(srep.warmup_queries, 4);
    assert_eq!(srep.num_queries, num_queries);
    assert_eq!(srep.result_num, 8); // rerank = 8
    assert_eq!(srep.sweeps.len(), 3); // 16, 32, 48
    assert_eq!(srep.sweeps[0].internal_result_num, 16);
    assert_eq!(srep.sweeps[1].internal_result_num, 32);
    assert_eq!(srep.sweeps[2].internal_result_num, 48);

    for sw in &srep.sweeps {
        assert!((sw.recall_at_k - 1.0).abs() < 1e-5);
        assert_eq!(sw.stats_summary.layers.len(), 2); // layers 0 and 1 active!
        assert_eq!(sw.stats_summary.layers[0].layer, 0);
        assert_eq!(sw.stats_summary.layers[1].layer, 1);
    }

    assert!(srep.recall_analysis.is_some());
    let bin_out = read_binary_query_results(&res_path).unwrap();
    assert_eq!(bin_out.len(), num_queries);
    assert_eq!(bin_out[0].len(), 8);

    // 2. Test `LoadIndex` search-only flow on `boot_program_with_hooks`!
    let load_only_ini = dir.path().join("ssd_load_only.ini");
    fs::write(
        &load_only_ini,
        format!(
            "\
[Base]
ValueType=Float
DistCalcMethod=L2
Dim=16
IndexDirectory={}
QueryPath={}
QueryType=DEFAULT
TruthPath={}
TruthType=DEFAULT

[SearchSSDIndex]
isExecute=true
InternalResultNum=24
ResultNum=8
",
            idx_dir.to_string_lossy(),
            query_path.to_string_lossy(),
            truth_path.to_string_lossy()
        ),
    )
    .unwrap();

    let mock_loaded = mock.clone();
    let mut load_map = ssd_serving::ConfigMap::new();
    let load_rep = ssd_serving::boot_program_with_hooks(
        false,
        &mut load_map,
        Some(&load_only_ini),
        &[],
        VectorValueType::Undefined,
        DistCalcMethod::Undefined,
        None,
        None,
        |_vt| panic!("factory should not be called in LoadIndex flow"),
        move |_folder| Ok(mock_loaded),
    )
    .unwrap();
    assert!(!load_rep.built_index);
    assert!(load_rep.loaded_index);
    assert!(load_rep.search_report.is_some());
}

#[test]
fn test_spfresh_helpers_and_all_update_modes_end_to_end() {
    let dir = ScopedTestDir::new("spfresh_all_modes");

    // 1. Verify `get_truth_file_name` formatting across all scale tiers
    assert_eq!(spfresh::get_truth_file_name("truth", 500), "truth-500");
    assert_eq!(spfresh::get_truth_file_name("truth", 25_000), "truth-25k");
    assert_eq!(spfresh::get_truth_file_name("truth", 2_000_000), "truth-2M");
    assert_eq!(
        spfresh::get_truth_file_name("truth", 1_250_000),
        "truth-1.25M"
    );
    assert_eq!(
        spfresh::get_truth_file_name("truth", 1_000_000_000),
        "truth-1B"
    );

    // Verify CLI argument + override parsing for `spfresh`
    let (store_arg, sp_overrides) = spfresh::parse_cli_args([
        "spfresh",
        dir.path().to_str().unwrap(),
        "BuildSSDIndex.InsertThreadNum=4",
    ])
    .unwrap();
    assert_eq!(store_arg, dir.path());
    assert_eq!(sp_overrides.len(), 1);

    // Prepare 160 vectors (initial 80 + 80 updates) and 12 queries
    let total_vecs = 160usize;
    let initial_vecs = 80usize;
    let num_queries = 12usize;
    let dim = 16usize;
    let (all_f32, query_f32) = generate_clustered_f32_data(total_vecs, num_queries, dim, 8, 8888);

    let full_vec_path = dir.path().join("full_vecs.bin");
    let query_path = dir.path().join("queries.bin");
    let full_vs = BasicVectorSet::from_slice(&all_f32, dim as DimensionType).unwrap();
    full_vs.save(&full_vec_path).unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();

    // 2. Test `InPlaceUpdate` via `update_test_on_index`:
    // 2 batches of `step = 20` (80 -> 100 -> 120), `insert_thread_num = 4`, `search_during_update = true`,
    // `min/step/max_internal_result_num` sweep, and dynamic ground-truth Recall@5 == 1.0!
    let mock_ip = Arc::new(MockSpannIndex::new());
    mock_ip
        .seed_from_vector_set(&full_vs.slice_range(0, initial_vecs as SizeType))
        .unwrap();
    {
        let mut opts = mock_ip.get_options();
        opts.update = true;
        opts.disable_checkpoint = false;
        opts.in_place = true;
        opts.out_of_place = false;
        opts.steady_state = false;
        opts.full_vector_path = full_vec_path.to_string_lossy().to_string();
        opts.query_path = query_path.to_string_lossy().to_string();
        opts.query_type = VectorFileType::DEFAULT;
        opts.vector_type = VectorFileType::DEFAULT;
        opts.step = 20;
        opts.end_vector_num = 120;
        opts.insert_thread_num = 4;
        opts.search_thread_num = 2;
        opts.search_during_update = true;
        opts.result_num = 5;
        opts.min_internal_result_num = 16;
        opts.step_internal_result_num = 16;
        opts.max_internal_result_num = 32;
        opts.cal_truth = true;
        mock_ip.set_options(opts);
    }
    let dyn_ip: Arc<dyn SpannIndexOps> = mock_ip.clone();
    let ip_rep = spfresh::update_test_on_index(&dyn_ip).unwrap();
    assert_eq!(ip_rep.mode, spfresh::SpfreshMode::InPlaceUpdate);
    assert_eq!(ip_rep.batches.len(), 2);
    assert_eq!(ip_rep.final_active_vectors, 120);
    assert!(mock_ip.checkpoints.load(Ordering::Relaxed) >= 2);
    for batch in &ip_rep.batches {
        assert_eq!(batch.inserted_count, 20);
        assert!(batch.checkpointed);
        assert!(!batch.during_update_searches.is_empty());
        assert_eq!(batch.post_batch_sweeps.len(), 2);
        for sw in &batch.post_batch_sweeps {
            assert!((sw.recall_at_k - 1.0).abs() < 1e-5);
        }
    }

    // 3. Test `OutOfPlaceUpdate` with concurrent `delete_qps = 10`!
    let mock_oop = Arc::new(MockSpannIndex::new());
    mock_oop
        .seed_from_vector_set(&full_vs.slice_range(0, initial_vecs as SizeType))
        .unwrap();
    {
        let mut opts = mock_oop.get_options();
        opts.update = true;
        opts.in_place = false;
        opts.out_of_place = true;
        opts.full_vector_path = full_vec_path.to_string_lossy().to_string();
        opts.query_path = query_path.to_string_lossy().to_string();
        opts.query_type = VectorFileType::DEFAULT;
        opts.vector_type = VectorFileType::DEFAULT;
        opts.step = 20;
        opts.end_vector_num = 120;
        opts.delete_qps = 10;
        opts.insert_thread_num = 2;
        opts.search_thread_num = 2;
        opts.result_num = 5;
        opts.cal_truth = true;
        mock_oop.set_options(opts);
    }
    let dyn_oop: Arc<dyn SpannIndexOps> = mock_oop.clone();
    let oop_rep = spfresh::update_test_on_index(&dyn_oop).unwrap();
    assert_eq!(oop_rep.mode, spfresh::SpfreshMode::OutOfPlaceUpdate);
    assert_eq!(oop_rep.batches.len(), 2);
    assert_eq!(oop_rep.final_active_vectors, 120 - 20); // 80 + 40 inserted - 20 deleted = 100
    assert!(mock_oop.compactions.load(Ordering::Relaxed) >= 3);
    for batch in &oop_rep.batches {
        assert_eq!(batch.deleted_count, 10);
        assert!(batch.delete_latency_us.is_some());
        assert!((batch.post_batch_sweeps[0].recall_at_k - 1.0).abs() < 1e-5);
    }

    // 4. Test `SteadyStateUpdate` (`days = 2`, trace files + mapping files + `load_update_vectors` path)!
    let trace_prefix = dir.path().join("trace_day_");
    let map_prefix = dir.path().join("map_day_");

    // Day 0: delete logical [0..10], insert logical [80..90]
    let del_day0: Vec<SizeType> = (0..10).collect();
    let ins_day0: Vec<SizeType> = (80..90).collect();
    spfresh::save_update_trace(
        &PathBuf::from(format!("{}0", trace_prefix.to_string_lossy())),
        &del_day0,
        &ins_day0,
    )
    .unwrap();
    // Day 1: delete logical [10..20], insert logical [90..100]
    let del_day1: Vec<SizeType> = (10..20).collect();
    let ins_day1: Vec<SizeType> = (90..100).collect();
    spfresh::save_update_trace(
        &PathBuf::from(format!("{}1", trace_prefix.to_string_lossy())),
        &del_day1,
        &ins_day1,
    )
    .unwrap();

    // Verify `load_update_vectors` directly on `full_vecs.bin`
    let probe_opts = Options {
        full_vector_path: full_vec_path.to_string_lossy().to_string(),
        value_type: VectorValueType::Float,
        ..Default::default()
    };
    let sought_vs = spfresh::load_update_vectors(&probe_opts, &ins_day0, 10).unwrap();
    assert_eq!(sought_vs.count(), 10);
    assert_eq!(sought_vs.get_vector(0), full_vs.get_vector(80));

    let mock_ss = Arc::new(MockSpannIndex::new());
    mock_ss
        .seed_from_vector_set(&full_vs.slice_range(0, initial_vecs as SizeType))
        .unwrap();
    {
        let mut opts = mock_ss.get_options();
        opts.update = true;
        opts.disable_checkpoint = false;
        opts.steady_state = true;
        opts.days = 2;
        opts.load_all_vectors = false;
        opts.full_vector_path = full_vec_path.to_string_lossy().to_string();
        opts.update_file_prefix = trace_prefix.to_string_lossy().to_string();
        opts.update_mapping_prefix = map_prefix.to_string_lossy().to_string();
        opts.query_path = query_path.to_string_lossy().to_string();
        opts.query_type = VectorFileType::DEFAULT;
        opts.vector_type = VectorFileType::DEFAULT;
        opts.insert_thread_num = 3;
        opts.search_thread_num = 2;
        opts.search_during_update = true;
        opts.delete_qps = 5000;
        opts.result_num = 5;
        opts.cal_truth = true;
        mock_ss.set_options(opts);
    }
    let dyn_ss: Arc<dyn SpannIndexOps> = mock_ss.clone();
    let ss_rep = spfresh::update_test_on_index(&dyn_ss).unwrap();
    assert_eq!(ss_rep.mode, spfresh::SpfreshMode::SteadyStateUpdate);
    assert_eq!(ss_rep.batches.len(), 2);
    assert_eq!(ss_rep.final_active_vectors, 80); // 80 - 10 + 10 - 10 + 10 = 80 steady state!
    for day_b in &ss_rep.batches {
        assert_eq!(day_b.inserted_count, 10);
        assert_eq!(day_b.deleted_count, 10);
        assert!(day_b.checkpointed);
        assert!((day_b.post_batch_sweeps[0].recall_at_k - 1.0).abs() < 1e-5);
    }
    let saved_map1 = spfresh::load_update_mapping(&PathBuf::from(format!(
        "{}1",
        map_prefix.to_string_lossy()
    )))
    .unwrap();
    assert!(saved_map1.len() >= 100);
    assert!(saved_map1[80] >= 80);

    // 5. Test `StressTest` (delete + re-insert trace) AND `Recovery`!
    let saved_map1_path = PathBuf::from(format!("{}1", map_prefix.to_string_lossy()));
    let stress_prefix = dir.path().join("stress_day_");
    let stress_ids: Vec<SizeType> = (20..32).collect();
    spfresh::save_update_trace_stress_test(
        &PathBuf::from(format!("{}0", stress_prefix.to_string_lossy())),
        &stress_ids,
    )
    .unwrap();
    {
        let mut opts = mock_ss.get_options();
        opts.days = 1;
        opts.stress_test = true;
        opts.update_file_prefix = stress_prefix.to_string_lossy().to_string();
        opts.update_mapping_prefix = saved_map1_path.to_string_lossy().to_string();
        mock_ss.set_options(opts);
    }
    let stress_rep = spfresh::stress_test(&dyn_ss).unwrap();
    assert_eq!(stress_rep.mode, spfresh::SpfreshMode::StressTest);
    assert_eq!(stress_rep.batches[0].inserted_count, 12);
    assert!((stress_rep.batches[0].post_batch_sweeps[0].recall_at_k - 1.0).abs() < 1e-5);

    // Recovery verification via `recovery_with_loader`
    let rec_store = dir.path().join("recovered_store");
    let dyn_rec = dyn_ss.clone();
    let rec_rep = spfresh::recovery_with_loader(
        &rec_store,
        &[IniOverride::new("BuildSSDIndex", "SearchTimes", "2")],
        move |_p| Ok(dyn_rec),
    )
    .unwrap();
    assert_eq!(rec_rep.mode, spfresh::SpfreshMode::Recovery);
    assert!(!rec_rep.initial_sweeps.is_empty());
}

#[test]
fn test_txt_metadata_pq_quantized_build_oversample_autotune_and_all_six_binaries_help() {
    let dir = ScopedTestDir::new("txt_pq_oversample_bins");

    // 1. Verify all 6 CLI binaries build & exit 0 on `--help`
    for bin_exe in [
        env!("CARGO_BIN_EXE_indexbuilder"),
        env!("CARGO_BIN_EXE_indexsearcher"),
        env!("CARGO_BIN_EXE_quantizer"),
        env!("CARGO_BIN_EXE_balanceddatapartition"),
        env!("CARGO_BIN_EXE_ssdserving"),
        env!("CARGO_BIN_EXE_spfresh"),
    ] {
        let status = Command::new(bin_exe)
            .arg("--help")
            .status()
            .expect("spawn binary --help");
        assert!(status.success(), "{bin_exe} --help failed");
    }

    // 2. TXT input with tab-separated metadata + custom comma delimiter
    let num_base = 200usize;
    let num_queries = 20usize;
    let dim = 64usize;
    let (base_f32, query_f32) = generate_clustered_f32_data(num_base, num_queries, dim, 10, 31415);

    let txt_base_path = dir.path().join("base.txt");
    let txt_query_path = dir.path().join("query.txt");
    {
        let mut s = String::new();
        for i in 0..num_base {
            s.push_str(&format!("meta_id_{i}\t"));
            for d in 0..dim {
                if d > 0 {
                    s.push(',');
                }
                s.push_str(&format!("{:.5}", base_f32[i * dim + d]));
            }
            s.push('\n');
        }
        fs::write(&txt_base_path, s).unwrap();
    }
    {
        let mut s = String::new();
        for q in 0..num_queries {
            s.push_str(&format!("q_{q}\t"));
            for d in 0..dim {
                if d > 0 {
                    s.push(',');
                }
                s.push_str(&format!("{:.5}", query_f32[q * dim + d]));
            }
            s.push('\n');
        }
        fs::write(&txt_query_path, s).unwrap();
    }

    // Build with `[RaBitQAutoTune]` + `OversampleFactor=2` from TXT with metadata!
    let idx_dir = dir.path().join("txt_autotune_kdt");
    let truth_path = dir.path().join("txt_truth.txt");
    let txt_out_path = dir.path().join("txt_search.out");

    let build_rep = index_builder::run_cli([
        "index_builder",
        "-d",
        "64",
        "-v",
        "Float",
        "--inputformat",
        "TXT",
        "--delimiter",
        ",",
        "-i",
        txt_base_path.to_str().unwrap(),
        "-o",
        idx_dir.to_str().unwrap(),
        "-a",
        "KDT",
        "-t",
        "4",
        "-m",
        "Index.NeighborhoodSize=24",
        "Index.TPTNumber=4",
        "Index.RefineIterations=2",
        "RaBitQAutoTune.Enable=true",
        "RaBitQAutoTune.TargetRecall=0.92",
        "RaBitQAutoTune.OversampleFactor=2",
        "RaBitQAutoTune.NumSamples=200",
        "RaBitQAutoTune.TestQueries=20",
    ])
    .unwrap();
    assert!(build_rep.auto_tuned_bits.is_some());

    let search_rep = index_searcher::run_cli([
        "index_searcher",
        "-d",
        "64",
        "-v",
        "Float",
        "-f",
        "TXT",
        "-dl",
        ",",
        "-i",
        txt_query_path.to_str().unwrap(),
        "-x",
        idx_dir.to_str().unwrap(),
        "-r",
        truth_path.to_str().unwrap(),
        "-g",
        "-df",
        txt_base_path.to_str().unwrap(),
        "-dft",
        "TXT",
        "-k",
        "10",
        "-a",
        "-o",
        txt_out_path.to_str().unwrap(),
    ])
    .unwrap();
    assert!(
        search_rep.metrics_by_max_check[0].recall_at_k >= 0.90,
        "got recall={}, bits={:?}",
        search_rep.metrics_by_max_check[0].recall_at_k,
        build_rep.auto_tuned_bits
    );
    let out_content = fs::read_to_string(&txt_out_path).unwrap();
    assert!(out_content.contains("q_0:"));
    assert!(out_content.contains("meta_id_"));

    // 3. Also test building BKT with an explicit pre-trained PQQuantizer (`-pq`) + ADC search!
    let pq_model_path = dir.path().join("explicit_pq.bin");
    let pq_codes_path = dir.path().join("explicit_pq_codes.bin");
    quantizer::run_cli([
        "quantizer",
        "-i",
        txt_base_path.to_str().unwrap(),
        "-o",
        pq_codes_path.to_str().unwrap(),
        "-d",
        "64",
        "-v",
        "Float",
        "-f",
        "TXT",
        "-dl",
        ",",
        "-qt",
        "PQ",
        "-qd",
        "16",
        "--ks",
        "256",
        "-oq",
        pq_model_path.to_str().unwrap(),
    ])
    .unwrap();

    let pq_idx_dir = dir.path().join("pq_bkt_idx");
    index_builder::run_cli([
        "index_builder",
        "-d",
        "16",
        "-v",
        "UInt8",
        "-f",
        "DEFAULT",
        "-i",
        pq_codes_path.to_str().unwrap(),
        "-o",
        pq_idx_dir.to_str().unwrap(),
        "-a",
        "BKT",
        "-pq",
        pq_model_path.to_str().unwrap(),
        "Index.DistCalcMethod=L2",
        "Index.NeighborhoodSize=24",
        "Index.TPTNumber=4",
        "Index.RefineIterations=2",
    ])
    .unwrap();

    let pq_search_rep = index_searcher::run_cli([
        "index_searcher",
        "-d",
        "64",
        "-v",
        "Float",
        "-f",
        "TXT",
        "-dl",
        ",",
        "-i",
        txt_query_path.to_str().unwrap(),
        "-x",
        pq_idx_dir.to_str().unwrap(),
        "-r",
        truth_path.to_str().unwrap(),
        "-k",
        "10",
        "-adc",
        "true",
    ])
    .unwrap();
    assert!(pq_search_rep.metrics_by_max_check[0].recall_at_k >= 0.85);
}
