//! Unified CI & SIFT benchmark harness binary (`SPTAGTest`) compatible with
//! `Tools/ci/discover_tests.py` (`--list_content`, `--run_test=<Selector>`) and
//! `Tools/ci/sift_eval_gate.py` (`--run_test=SPFreshTest/BenchmarkFromConfig`).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Map, Value};
use sptag::Core::Common::compute_distance;
use sptag::Core::Graph::MemMetadataSet;
use sptag::Core::SPANN::stats::SEARCH_LATENCY_BREAKDOWN_LAYERS;
use sptag::Core::SPANN::{SearchStats, SpannIndex, SpannParentOps};
use sptag::Core::{
    BasicVectorSet, DimensionType, DistCalcMethod, IQuantizer, IniReader, MetadataSet, QueryResult,
    SizeType, Storage, VectorElement, VectorIndex, VectorValueType,
};
use sptag::Quantizer::load_quantizer_from_file;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn find_repo_root() -> PathBuf {
    let compile_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if compile_root.join("Cargo.toml").is_file() {
        return compile_root;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("Cargo.toml").is_file() && ancestor.join("Test").join("src").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn discover_rust_test_suites(repo_root: &Path) -> Vec<(String, Vec<String>)> {
    let test_src = repo_root.join("Test").join("src");
    let mut suites = Vec::new();
    let Ok(entries) = fs::read_dir(&test_src) else {
        return suites;
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rs"))
        .collect();
    files.sort();

    for file in files {
        let Some(stem) = file.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(content) = fs::read_to_string(&file) else {
            continue;
        };
        let mut cases = Vec::new();
        let lines: Vec<&str> = content.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed == "#[test]" || trimmed.starts_with("#[tokio::test") {
                for look_ahead in lines.iter().skip(idx + 1).take(6) {
                    let lt = look_ahead.trim();
                    if let Some(rest) = lt.strip_prefix("fn ").or_else(|| lt.strip_prefix("async fn ")) {
                        if let Some(name) = rest.split('(').next() {
                            let clean = name.trim();
                            if !clean.is_empty() {
                                cases.push(clean.to_string());
                            }
                        }
                        break;
                    }
                }
            }
        }
        if !cases.is_empty() {
            suites.push((stem.to_string(), cases));
        }
    }
    suites
}

fn cmd_list_content() -> i32 {
    let root = find_repo_root();
    let suites = discover_rust_test_suites(&root);
    for (suite, cases) in suites {
        println!("{suite}*");
        for c in cases {
            println!("    {c}*");
        }
    }
    0
}

fn run_cargo_selectors(run_filter: &str) -> i32 {
    let root = find_repo_root();
    let selectors: Vec<&str> = run_filter.split(':').filter(|s| !s.is_empty()).collect();
    for sel in selectors {
        let mut parts = sel.splitn(2, '/');
        let suite = parts.next().unwrap_or("");
        let case_opt = parts.next();

        let mut cmd = Command::new("cargo");
        cmd.current_dir(&root)
            .arg("test")
            .arg("--release")
            .arg("--test")
            .arg(suite);
        if let Some(case_name) = case_opt {
            cmd.arg(case_name).arg("--").arg("--exact");
        }
        let status = match cmd.status() {
            Ok(st) => st,
            Err(err) => {
                eprintln!("Failed to run cargo test for {sel}: {err}");
                return 1;
            }
        };
        if !status.success() {
            return status.code().unwrap_or(1);
        }
    }
    0
}

// ============================================================================
// SPFreshTest/BenchmarkFromConfig Native Rust Implementation
// ============================================================================

#[derive(Clone, Copy, Default)]
struct StatSummary {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
}

fn summarize_values(vals: &[f64]) -> StatSummary {
    if vals.is_empty() {
        return StatSummary::default();
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    StatSummary {
        mean,
        p50: sorted[(n * 50 / 100).min(n - 1)],
        p95: sorted[(n * 95 / 100).min(n - 1)],
        p99: sorted[(n * 99 / 100).min(n - 1)],
    }
}

fn stat_summary_json(s: StatSummary) -> Value {
    json!({
        "mean": (s.mean * 10000.0).round() / 10000.0,
        "p50": (s.p50 * 10000.0).round() / 10000.0,
        "p95": (s.p95 * 10000.0).round() / 10000.0,
        "p99": (s.p99 * 10000.0).round() / 10000.0,
    })
}

fn evaluate_batch_recall(
    results: &[QueryResult],
    truth: &BasicVectorSet,
    top_k: usize,
    search_k: usize,
    batch: usize,
    total_batches: usize,
    id_only_match: bool,
) -> f64 {
    let queries = results.len();
    if queries == 0 || top_k == 0 {
        return 0.0;
    }
    let truth_dim = truth.dimension().max(1) as usize;
    let recall_k = top_k.min(truth_dim);
    let total_id_elems = (total_batches + 1) * queries * truth_dim;
    let id_bytes = total_id_elems * std::mem::size_of::<SizeType>();
    if truth.data().len() < id_bytes {
        return 0.0;
    }
    let id_slice: &[SizeType] = bytemuck::cast_slice(&truth.data()[..id_bytes]);
    let dist_slice_opt: Option<&[f32]> = if !id_only_match && truth.data().len() >= id_bytes * 2 {
        Some(bytemuck::cast_slice(&truth.data()[id_bytes..id_bytes * 2]))
    } else {
        None
    };

    let eps = 1e-4_f32;
    let mut hits = 0usize;
    let check_l = search_k.max(top_k);
    for (q_idx, qr) in results.iter().enumerate() {
        let row_start = (batch * queries + q_idx) * truth_dim;
        for j in 0..recall_k {
            let truth_vid = id_slice[row_start + j];
            let truth_dist = dist_slice_opt
                .map(|ds| ds[row_start + j])
                .unwrap_or(f32::MAX);
            for r in qr.results.iter().take(check_l) {
                if r.vid >= 0
                    && (r.vid == truth_vid
                        || (!id_only_match
                            && (truth_dist - r.dist).abs() <= eps * (truth_dist.abs() + eps)))
                {
                    hits += 1;
                    break;
                }
            }
        }
    }
    (hits as f64) / ((queries * recall_k) as f64)
}

fn generate_phase_truth<T: VectorElement>(
    all_vecs: &BasicVectorSet,
    queries: &BasicVectorSet,
    base_count: usize,
    insert_batch_size: usize,
    batches: usize,
    top_k: usize,
    dist_method: DistCalcMethod,
    threads: usize,
) -> Result<BasicVectorSet, String> {
    let q_count = queries.count() as usize;
    let dim = all_vecs.dimension() as usize;
    let all_slice = all_vecs
        .as_slice::<T>()
        .ok_or_else(|| "Vector type slice mismatch".to_string())?;
    let q_slice = queries
        .as_slice::<T>()
        .ok_or_else(|| "Query type slice mismatch".to_string())?;

    let per_phase = q_count * top_k;
    let total = (batches + 1) * per_phase;
    let mut ids = vec![-1i32; total];
    let mut dists = vec![f32::MAX; total];
    let mut heaps: Vec<Vec<(f32, i32)>> =
        (0..q_count).map(|_| vec![(f32::MAX, -1i32); top_k]).collect();

    let mut begin = 0usize;
    let worker_threads = threads.max(1);
    let chunk_sz = q_count.div_ceil(worker_threads).max(1);

    for phase in 0..=batches {
        let end = base_count + phase * insert_batch_size;
        let p_ids = &mut ids[phase * per_phase..(phase + 1) * per_phase];
        let p_dists = &mut dists[phase * per_phase..(phase + 1) * per_phase];

        std::thread::scope(|s| {
            for (c_idx, ((h_chunk, id_chunk), d_chunk)) in heaps
                .chunks_mut(chunk_sz)
                .zip(p_ids.chunks_mut(chunk_sz * top_k))
                .zip(p_dists.chunks_mut(chunk_sz * top_k))
                .enumerate()
            {
                let q_base = c_idx * chunk_sz;
                s.spawn(move || {
                    for (lq, heap) in h_chunk.iter_mut().enumerate() {
                        let q = q_base + lq;
                        let target = &q_slice[q * dim..(q + 1) * dim];
                        let mut worst = 0usize;
                        for idx in 1..top_k {
                            if heap[idx] > heap[worst] {
                                worst = idx;
                            }
                        }
                        for id in begin..end {
                            let d = compute_distance(
                                target,
                                &all_slice[id * dim..(id + 1) * dim],
                                dist_method,
                            );
                            let cand = (d, id as i32);
                            if cand < heap[worst] {
                                heap[worst] = cand;
                                worst = 0;
                                for idx in 1..top_k {
                                    if heap[idx] > heap[worst] {
                                        worst = idx;
                                    }
                                }
                            }
                        }
                        let mut sorted = heap.clone();
                        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                        for r in 0..top_k {
                            id_chunk[lq * top_k + r] = sorted[r].1;
                            d_chunk[lq * top_k + r] = sorted[r].0;
                        }
                    }
                });
            }
        });
        begin = end;
    }

    let id_bytes = total * 4;
    let dist_bytes = total * 4;
    let mut payload = Vec::with_capacity(id_bytes + dist_bytes);
    payload.extend_from_slice(bytemuck::cast_slice(&ids));
    payload.extend_from_slice(bytemuck::cast_slice(&dists));
    let truth_rows = (2 * total / top_k) as SizeType;
    BasicVectorSet::from_bytes(payload, VectorValueType::Float, top_k as i32, truth_rows)
        .map_err(|e| format!("Failed to build truth BasicVectorSet: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
fn benchmark_query_performance<T: VectorElement>(
    index: &SpannIndex<T>,
    queryset: &BasicVectorSet,
    truth_opt: Option<&BasicVectorSet>,
    top_k: usize,
    search_k: usize,
    num_threads: usize,
    num_queries: usize,
    batch_idx: usize,
    total_batches: usize,
    layers: usize,
    eval_recall: bool,
) -> Value {
    let q_count = num_queries.min(queryset.count().max(0) as usize);
    let mut results: Vec<QueryResult> = (0..q_count)
        .map(|i| QueryResult::new(queryset.get_vector(i as SizeType).unwrap(), search_k, false))
        .collect();
    let mut search_stats: Vec<SearchStats> = vec![SearchStats::default(); q_count];
    let mut latencies = vec![0.0_f64; q_count];

    let worker_count = num_threads.max(1).min(q_count.max(1));
    let chunk_sz = q_count.div_ceil(worker_count).max(1);

    let batch_start = Instant::now();
    std::thread::scope(|s| {
        for ((res_chunk, stat_chunk), lat_chunk) in results
            .chunks_mut(chunk_sz)
            .zip(search_stats.chunks_mut(chunk_sz))
            .zip(latencies.chunks_mut(chunk_sz))
        {
            s.spawn(move || {
                for ((qr, st), lat) in res_chunk
                    .iter_mut()
                    .zip(stat_chunk.iter_mut())
                    .zip(lat_chunk.iter_mut())
                {
                    let t1 = Instant::now();
                    let _ = index.search_with_stats(qr, Some(st), false);
                    *lat = t1.elapsed().as_secs_f64() * 1000.0;
                }
            });
        }
    });
    let batch_sec = batch_start.elapsed().as_secs_f64().max(1e-9);

    let mut sorted_lat = latencies.clone();
    sorted_lat.sort_by(|a, b| a.total_cmp(b));
    let n = sorted_lat.len().max(1);
    let min_lat = sorted_lat.first().copied().unwrap_or(0.0).max(1e-6);
    let max_lat = sorted_lat.last().copied().unwrap_or(min_lat).max(min_lat);
    let mut mean_lat = latencies.iter().sum::<f64>() / (n as f64);
    mean_lat = mean_lat.clamp(min_lat, max_lat);
    let p50 = sorted_lat[(n * 50 / 100).min(n - 1)].clamp(min_lat, max_lat);
    let p90 = sorted_lat[(n * 90 / 100).min(n - 1)].clamp(p50, max_lat);
    let p95 = sorted_lat[(n * 95 / 100).min(n - 1)].clamp(p90, max_lat);
    let p99 = sorted_lat[(n * 99 / 100).min(n - 1)].clamp(p95, max_lat);
    let qps = (q_count as f64) / batch_sec;

    let posting_read_summary = summarize_values(
        &search_stats
            .iter()
            .map(|s| s.disk_read_latency)
            .collect::<Vec<_>>(),
    );
    let version_map_summary = summarize_values(
        &search_stats
            .iter()
            .map(|s| s.version_map_latency)
            .collect::<Vec<_>>(),
    );
    let comp_summary = summarize_values(
        &search_stats
            .iter()
            .map(|s| s.comp_latency)
            .collect::<Vec<_>>(),
    );
    let setup_summary = summarize_values(
        &search_stats
            .iter()
            .map(|s| s.ex_set_up_latency)
            .collect::<Vec<_>>(),
    );

    let mut layers_obj = Map::new();
    let max_layers = layers.min(SEARCH_LATENCY_BREAKDOWN_LAYERS);
    for l in 0..max_layers {
        let lp_read = summarize_values(
            &search_stats
                .iter()
                .map(|s| s.layer_posting_read_latency[l])
                .collect::<Vec<_>>(),
        );
        let lp_vm = summarize_values(
            &search_stats
                .iter()
                .map(|s| s.layer_version_map_latency[l])
                .collect::<Vec<_>>(),
        );
        let lp_comp = summarize_values(
            &search_stats
                .iter()
                .map(|s| s.layer_comp_latency[l])
                .collect::<Vec<_>>(),
        );
        let lp_setup = summarize_values(
            &search_stats
                .iter()
                .map(|s| s.layer_setup_latency[l])
                .collect::<Vec<_>>(),
        );
        let lp_total = summarize_values(
            &search_stats
                .iter()
                .map(|s| s.layer_total_latency[l])
                .collect::<Vec<_>>(),
        );
        let posting_count_mean = search_stats
            .iter()
            .map(|s| s.layer_posting_count[l] as f64)
            .sum::<f64>()
            / (n as f64);
        let version_check_mean = search_stats
            .iter()
            .map(|s| s.layer_version_check_count[l] as f64)
            .sum::<f64>()
            / (n as f64);
        let list_elements_mean = search_stats
            .iter()
            .map(|s| s.layer_list_elements_count[l] as f64)
            .sum::<f64>()
            / (n as f64);

        layers_obj.insert(
            l.to_string(),
            json!({
                "postingReadMs": stat_summary_json(lp_read),
                "versionMapMs": stat_summary_json(lp_vm),
                "compMs": stat_summary_json(lp_comp),
                "setupMs": stat_summary_json(lp_setup),
                "totalMs": stat_summary_json(lp_total),
                "postingCountMean": posting_count_mean,
                "versionCheckCountMean": version_check_mean,
                "listElementsMean": list_elements_mean,
            }),
        );
    }

    let recall_val = if !eval_recall {
        Value::Null
    } else {
        match truth_opt {
            Some(truth) => {
                let id_only = index.get_quantizer().is_some();
                let r = evaluate_batch_recall(
                    &results,
                    truth,
                    top_k,
                    search_k,
                    batch_idx,
                    total_batches,
                    id_only,
                );
                json!({
                    "recallAtK": r,
                    "k": top_k,
                    "searchK": search_k,
                    "numQueries": q_count,
                })
            }
            None => Value::Null,
        }
    };

    json!({
        "numQueries": q_count,
        "meanLatency": mean_lat,
        "p50": p50,
        "p90": p90,
        "p95": p95,
        "p99": p99,
        "minLatency": min_lat,
        "maxLatency": max_lat,
        "qps": qps,
        "latencyBreakdown": {
            "postingReadMs": stat_summary_json(posting_read_summary),
            "versionMapMs": stat_summary_json(version_map_summary),
            "compMs": stat_summary_json(comp_summary),
            "setupMs": stat_summary_json(setup_summary),
            "layers": Value::Object(layers_obj),
        },
        "recall": recall_val,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("create_dir_all {:?}: {e}", dst))?;
    for entry in fs::read_dir(src).map_err(|e| format!("read_dir {:?}: {e}", src))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let ty = entry.file_type().map_err(|e| e.to_string())?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else {
            fs::copy(entry.path(), &dst_path)
                .map_err(|e| format!("copy {:?} -> {:?}: {e}", entry.path(), dst_path))?;
        }
    }
    Ok(())
}

fn log_checkpoint_layer_stats<T: VectorElement>(
    index: &SpannIndex<T>,
    layers: usize,
    current_batch: usize,
    total_batches: usize,
) {
    let state = index.shared_state();
    for layer in 0..=layers {
        let (samples, deleted) = if let Some(s) = index.disk_index(layer) {
            (s.get_num_samples(), s.get_num_deleted())
        } else if let Some(top) = index.memory_index() {
            (top.get_num_samples(), top.get_num_deleted())
        } else {
            (0, 0)
        };
        let mapping_sz = state
            .get_head_index_mapping(layer)
            .map(|v| v.len() as i64)
            .unwrap_or(-1);
        println!(
            "Checkpoint layer stats: batch {current_batch}/{total_batches} layer={layer} \
             samples={samples} deleted={deleted} headMapping={mapping_sz}"
        );
    }
}

fn load_or_generate_dataset<T: VectorElement>(
    vector_path: &str,
    query_path: &str,
    dim: DimensionType,
    total_vecs: usize,
    num_queries: usize,
) -> Result<(BasicVectorSet, BasicVectorSet), String> {
    let dim_u = dim as usize;
    if !vector_path.is_empty()
        && Path::new(vector_path).is_file()
        && !query_path.is_empty()
        && Path::new(query_path).is_file()
    {
        let all_vecs = BasicVectorSet::load_range(
            Path::new(vector_path),
            T::VALUE_TYPE,
            0,
            total_vecs as SizeType,
        )
        .map_err(|e| format!("Failed to load VectorPath {vector_path}: {e:?}"))?;
        let queries = BasicVectorSet::load_range(
            Path::new(query_path),
            T::VALUE_TYPE,
            0,
            num_queries as SizeType,
        )
        .map_err(|e| format!("Failed to load QueryPath {query_path}: {e:?}"))?;
        if (all_vecs.count() as usize) < total_vecs || (queries.count() as usize) < num_queries {
            return Err(format!(
                "Input dataset smaller than requested counts ({} < {} or {} < {})",
                all_vecs.count(),
                total_vecs,
                queries.count(),
                num_queries
            ));
        }
        return Ok((all_vecs, queries));
    }

    println!("Using random generation!");
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut base_elems = Vec::with_capacity(total_vecs * dim_u);
    for _ in 0..(total_vecs * dim_u) {
        base_elems.push(T::from_f32(rng.gen_range(0.0..127.0)));
    }
    let mut q_elems = Vec::with_capacity(num_queries * dim_u);
    for _ in 0..(num_queries * dim_u) {
        q_elems.push(T::from_f32(rng.gen_range(0.0..127.0)));
    }
    let all_vecs = BasicVectorSet::from_slice(&base_elems, dim)
        .map_err(|e| format!("Failed to build random vectors: {e:?}"))?;
    let queries = BasicVectorSet::from_slice(&q_elems, dim)
        .map_err(|e| format!("Failed to build random queries: {e:?}"))?;
    Ok((all_vecs, queries))
}

fn log_benchmark_search_summary(label: &str, res: &Value) {
    let recall_str = res
        .get("recall")
        .and_then(|r| r.get("recallAtK"))
        .and_then(|v| v.as_f64())
        .map(|v| format!("{v:.4}"))
        .unwrap_or_else(|| "n/a".to_string());
    let mean = res.get("meanLatency").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let p50 = res.get("p50").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let p95 = res.get("p95").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let p99 = res.get("p99").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let qps = res.get("qps").and_then(|v| v.as_f64()).unwrap_or(0.0);
    println!(
        "[Benchmark] {label}: Recall={recall_str} | Mean={mean:.2}ms P50={p50:.2}ms P95={p95:.2}ms P99={p99:.2}ms | QPS={qps:.1}"
    );
    let _ = std::io::stdout().flush();
}

fn write_benchmark_json_incremental(
    output_file: &str,
    config_json: &Value,
    build_seconds: f64,
    b0_r1: &Value,
    b0_r2: &Value,
    insert_batches_json: &Map<String, Value>,
) -> Result<(), String> {
    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let root_json = json!({
        "timestamp": format!("{unix_secs}"),
        "config": config_json,
        "results": {
            "build timeSeconds": build_seconds,
            "benchmark0_query_before_insert": b0_r1,
            "benchmark0b_query_before_insert_round2": b0_r2,
            "benchmark1_insert": Value::Object(insert_batches_json.clone()),
        }
    });

    let tmp_path = format!("{output_file}.tmp");
    {
        let mut out = BufWriter::new(
            File::create(&tmp_path)
                .map_err(|e| format!("Failed to create temp output JSON {tmp_path}: {e}"))?,
        );
        serde_json::to_writer_pretty(&mut out, &root_json).map_err(|e| e.to_string())?;
        writeln!(&mut out).map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
        if let Ok(inner) = out.into_inner() {
            let _ = inner.sync_all();
        }
    }
    if let Err(rename_err) = fs::rename(&tmp_path, output_file) {
        fs::copy(&tmp_path, output_file).map_err(|e| {
            format!("Failed to write output JSON {output_file} (rename err: {rename_err}): {e}")
        })?;
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

fn run_benchmark_typed<T: VectorElement>(
    ini: &IniReader,
    output_file: &str,
) -> Result<(), String> {
    let vector_path = ini.get_parameter::<String>("Benchmark", "VectorPath", String::new());
    let query_path = ini.get_parameter::<String>("Benchmark", "QueryPath", String::new());
    let truth_path = ini.get_parameter::<String>("Benchmark", "TruthPath", String::new());
    let index_path_str =
        ini.get_parameter::<String>("Benchmark", "IndexPath", "benchmark_index".to_string());
    let quantizer_path =
        ini.get_parameter::<String>("Benchmark", "QuantizerFilePath", String::new());
    let dimension = ini.get_parameter::<DimensionType>("Benchmark", "Dimension", 128);
    let base_vector_count = ini.get_parameter::<usize>("Benchmark", "BaseVectorCount", 8000);
    let insert_vector_count = ini.get_parameter::<usize>("Benchmark", "InsertVectorCount", 2000);
    let delete_vector_count = ini.get_parameter::<usize>("Benchmark", "DeleteVectorCount", 0);
    let batches = ini.get_parameter::<usize>("Benchmark", "BatchNum", 10).max(1);
    let top_k = ini.get_parameter::<usize>("Benchmark", "TopK", 5).max(1);
    let quantizer_opt: Option<Arc<dyn IQuantizer>> = if !quantizer_path.is_empty() {
        Some(
            load_quantizer_from_file(Path::new(&quantizer_path))
                .map_err(|e| format!("Failed to load QuantizerFilePath {quantizer_path}: {e:?}"))?
                .ok_or_else(|| format!("Empty quantizer in {quantizer_path}"))?,
        )
    } else {
        None
    };
    let default_search_k = if quantizer_opt.is_some() {
        top_k * 4
    } else {
        top_k
    };
    let search_k = ini
        .get_parameter::<usize>("Benchmark", "SearchK", default_search_k)
        .max(top_k);
    let vec_load_type = if quantizer_opt.is_some() {
        // Probe header cols: if equal to quantizer.num_subvectors(), VectorPath holds pre-encoded UInt8 codes!
        let mut is_encoded = false;
        if let Ok(mut f) = File::open(&vector_path) {
            use std::io::Read;
            let mut hdr = [0u8; 8];
            if f.read_exact(&mut hdr).is_ok() {
                let cols = i32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
                if let Some(ref q) = quantizer_opt {
                    if cols == q.num_subvectors() && cols != dimension {
                        is_encoded = true;
                    }
                }
            }
        }
        if is_encoded {
            VectorValueType::UInt8
        } else {
            T::VALUE_TYPE
        }
    } else {
        T::VALUE_TYPE
    };
    let default_threads = ini.get_parameter::<usize>("Benchmark", "NumThreads", 8);
    let num_search_threads =
        ini.get_parameter::<usize>("Benchmark", "NumSearchThreads", default_threads).max(1);
    let num_insert_threads =
        ini.get_parameter::<usize>("Benchmark", "NumInsertThreads", default_threads).max(1);
    let search_during_insert_threads =
        ini.get_parameter::<usize>("Benchmark", "SearchDuringInsertThreads", 0);
    let num_build_threads = ini.get_parameter::<usize>("Benchmark", "NumBuildThreads", 0);
    let max_build_threads = if num_build_threads > 0 {
        num_build_threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    };
    let num_queries = ini.get_parameter::<usize>("Benchmark", "NumQueries", 1000).max(1);
    let layers = ini.get_parameter::<usize>("Benchmark", "Layers", 1).max(1);
    let dist_str = ini.get_parameter::<String>("Benchmark", "DistMethod", "L2".to_string());
    let dist_method = DistCalcMethod::from_str(&dist_str).unwrap_or(DistCalcMethod::L2);
    let rebuild_full = ini.get_parameter::<bool>("Benchmark", "Rebuild", true);
    let rebuild_ssd_only =
        !rebuild_full && ini.get_parameter::<bool>("Benchmark", "RebuildSSDOnly", false);
    let rebuild = rebuild_full || rebuild_ssd_only;
    let resume = ini.get_parameter::<i32>("Benchmark", "Resume", -1);

    let insert_batch_size = insert_vector_count / batches;
    let total_vecs = base_vector_count + insert_vector_count;
    let want_truth = !truth_path.is_empty() && !truth_path.eq_ignore_ascii_case("none");
    let has_precomputed_truth = !want_truth || Path::new(&truth_path).is_file();
    let can_stream_slices = !vector_path.is_empty()
        && Path::new(&vector_path).is_file()
        && !query_path.is_empty()
        && Path::new(&query_path).is_file()
        && has_precomputed_truth;

    let (all_vecs_opt, queryset) = if can_stream_slices {
        let queries = BasicVectorSet::load_range(
            Path::new(&query_path),
            T::VALUE_TYPE,
            0,
            num_queries as SizeType,
        )
        .map_err(|e| format!("Failed to load QueryPath {query_path}: {e:?}"))?;
        if (queries.count() as usize) < num_queries {
            return Err(format!(
                "Query dataset smaller than requested count ({} < {})",
                queries.count(),
                num_queries
            ));
        }
        (None, queries)
    } else {
        let (all_vecs, queries) = load_or_generate_dataset::<T>(
            &vector_path,
            &query_path,
            dimension,
            total_vecs,
            num_queries,
        )?;
        (Some(all_vecs), queries)
    };

    let truth_opt: Option<BasicVectorSet> = if want_truth {
        if Path::new(&truth_path).is_file() {
            Some(
                BasicVectorSet::load(Path::new(&truth_path), VectorValueType::Float)
                    .map_err(|e| format!("Failed to load TruthPath {truth_path}: {e:?}"))?,
            )
        } else {
            let all_vecs = all_vecs_opt
                .as_ref()
                .ok_or_else(|| "Missing base vectors for truth generation".to_string())?;
            let generated = generate_phase_truth::<T>(
                all_vecs,
                &queryset,
                base_vector_count,
                insert_batch_size,
                batches,
                top_k,
                dist_method,
                max_build_threads,
            )?;
            let _ = generated.save(Path::new(&truth_path));
            Some(generated)
        }
    } else {
        None
    };

    let index_path = PathBuf::from(&index_path_str);
    let checkpoint_file = index_path.join("checkpoint.txt");

    let mut effective_resume = resume;
    if !rebuild && effective_resume < 0 && checkpoint_file.is_file() {
        if let Ok(txt) = fs::read_to_string(&checkpoint_file) {
            if let Ok(last_batch) = txt.trim().parse::<i32>() {
                let saved_dir = PathBuf::from(format!("{index_path_str}_{last_batch}"));
                if last_batch >= 0 && saved_dir.is_dir() {
                    effective_resume = last_batch;
                }
            }
        }
    }

    let existing_results = if !rebuild && Path::new(output_file).is_file() {
        fs::read_to_string(output_file)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.get("results").cloned())
    } else {
        None
    };

    let value_type_str = match T::VALUE_TYPE {
        VectorValueType::Float => "Float",
        VectorValueType::Int8 => "Int8",
        VectorValueType::UInt8 => "UInt8",
        VectorValueType::Int16 => "Int16",
        VectorValueType::Undefined => "Undefined",
    };

    let config_json = json!({
        "vectorPath": vector_path,
        "queryPath": query_path,
        "truthPath": truth_path,
        "indexPath": index_path_str,
        "quantizerPath": quantizer_path,
        "ValueType": value_type_str,
        "dimension": dimension,
        "baseVectorCount": base_vector_count,
        "insertVectorCount": insert_vector_count,
        "DeleteVectorCount": delete_vector_count,
        "BatchNum": batches,
        "topK": top_k,
        "numQueries": num_queries,
        "numSearchThreads": num_search_threads,
        "numInsertThreads": num_insert_threads,
        "layers": layers,
        "DistMethod": dist_str,
    });

    let mut insert_batches_json = Map::new();
    if let Some(prev_batches) = existing_results
        .as_ref()
        .and_then(|r| r.get("benchmark1_insert"))
        .and_then(|b| b.as_object())
    {
        for (k, v) in prev_batches {
            insert_batches_json.insert(k.clone(), v.clone());
        }
    }

    let can_skip_b0 = !rebuild
        && effective_resume >= 0
        && PathBuf::from(format!("{index_path_str}_{effective_resume}")).is_dir()
        && existing_results
            .as_ref()
            .and_then(|r| r.get("benchmark0_query_before_insert"))
            .is_some();

    let (build_seconds, b0_r1, b0_r2) = if can_skip_b0 {
        let r = existing_results.as_ref().unwrap();
        let bs = r
            .get("build timeSeconds")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-4);
        let r1 = r
            .get("benchmark0_query_before_insert")
            .cloned()
            .unwrap_or(Value::Null);
        let r2 = r
            .get("benchmark0b_query_before_insert_round2")
            .cloned()
            .unwrap_or_else(|| r1.clone());
        println!(
            "[Benchmark] Resuming after batch {}/{}; reusing initial results from {}",
            effective_resume + 1,
            batches,
            output_file
        );
        let _ = std::io::stdout().flush();
        (bs, r1, r2)
    } else {
        let built_seconds: f64;
        let index = if rebuild || !index_path.is_dir() {
            if rebuild_ssd_only && index_path.is_dir() {
                if let Ok(entries) = fs::read_dir(&index_path) {
                    for ent in entries.flatten() {
                        let fname = ent.file_name().to_string_lossy().to_string();
                        if fname.starts_with("ssdmapping_") || fname == "indexloader.ini" {
                            let _ = fs::remove_file(ent.path());
                        }
                    }
                }
            } else if index_path.exists() {
                let _ = fs::remove_dir_all(&index_path);
            }
            fs::create_dir_all(&index_path)
                .map_err(|e| format!("Failed to create {index_path_str}: {e}"))?;

        let build_start = Instant::now();
        let posting_limit = (4 * std::mem::size_of::<T>()).to_string();
        let idx = SpannIndex::<T>::new();
        idx.set_parameter("IndexAlgoType", "BKT", Some("Base"))
            .unwrap();
        idx.set_parameter("DistCalcMethod", &dist_str, Some("Base"))
            .unwrap();
        idx.set_parameter("Dim", &dimension.to_string(), Some("Base"))
            .unwrap();
        idx.set_parameter("IndexDirectory", &index_path_str, Some("Base"))
            .unwrap();

        idx.set_parameter(
            "isExecute",
            if rebuild_ssd_only { "false" } else { "true" },
            Some("SelectHead"),
        )
        .unwrap();
        idx.set_parameter("SelectHeadType", "BKT", Some("SelectHead"))
            .unwrap();
        idx.set_parameter("SelectThreshold", "0", Some("SelectHead"))
            .unwrap();
        idx.set_parameter("SplitFactor", "0", Some("SelectHead"))
            .unwrap();
        idx.set_parameter("SplitThreshold", "0", Some("SelectHead"))
            .unwrap();
        idx.set_parameter("Ratio", "0.2", Some("SelectHead"))
            .unwrap();
        idx.set_parameter("ParallelBKTBuild", "true", Some("SelectHead"))
            .unwrap();
        idx.set_parameter(
            "NumberOfThreads",
            &max_build_threads.to_string(),
            Some("SelectHead"),
        )
        .unwrap();

        idx.set_parameter(
            "isExecute",
            if rebuild_ssd_only { "false" } else { "true" },
            Some("BuildHead"),
        )
        .unwrap();
        idx.set_parameter("AddCountForRebuild", "10000", Some("BuildHead"))
            .unwrap();
        idx.set_parameter("RefineIterations", "2", Some("BuildHead"))
            .unwrap();
        idx.set_parameter("BKTLambdaFactor", "100.0", Some("BuildHead"))
            .unwrap();
        idx.set_parameter(
            "NumberOfThreads",
            &max_build_threads.to_string(),
            Some("BuildHead"),
        )
        .unwrap();

        idx.set_parameter("isExecute", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("BuildSsdIndex", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("Storage", "FILEIO", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("Update", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("InPlace", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("SteadyState", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("Layers", &layers.to_string(), Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter(
            "NumberOfThreads",
            &max_build_threads.to_string(),
            Some("BuildSSDIndex"),
        )
        .unwrap();
        idx.set_parameter("InternalResultNum", "64", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("SearchInternalResultNum", "64", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("PostingPageLimit", &posting_limit, Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter(
            "SearchPostingPageLimit",
            &posting_limit,
            Some("BuildSSDIndex"),
        )
        .unwrap();
        idx.set_parameter("BufferLength", &posting_limit, Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("ExcludeHead", "false", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("ResultNum", &search_k.to_string(), Some("BuildSSDIndex"))
            .unwrap();
        if let Some(ref q) = quantizer_opt {
            let _ = idx.set_parameter("QuantizerFilePath", &quantizer_path, Some("Base"));
            let _ = idx.set_parameter("EnableADC", "true", Some("BuildSSDIndex"));
            idx.set_quantizer(Some(Arc::clone(q)));
        }
        idx.set_parameter(
            "SearchThreadNum",
            &num_search_threads.to_string(),
            Some("BuildSSDIndex"),
        )
        .unwrap();
        idx.set_parameter(
            "AppendThreadNum",
            &num_insert_threads.to_string(),
            Some("BuildSSDIndex"),
        )
        .unwrap();
        idx.set_parameter("ReassignThreadNum", "0", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("DisableReassign", "false", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("ReassignK", "64", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("LatencyLimit", "50.0", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("MergeThreshold", "10", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("StartFileSizeGB", "1", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("OneClusterCutMax", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("AsyncMergeInSearch", "false", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("AllowZeroReplica", "false", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("ShareDB", "true", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("MaxCheck", "4096", Some("BuildSSDIndex"))
            .unwrap();
        idx.set_parameter("DistributedVersionMap", "false", Some("BuildSSDIndex"))
            .unwrap();

        // Apply section overrides from INI (`[SelectHead]`, `[BuildHead]`, `[BuildSSDIndex]`, plus TiKV keys in `[Benchmark]`)
        for (k, v) in ini.get_parameters("Benchmark") {
            if matches!(
                k.to_ascii_lowercase().as_str(),
                "storage"
                    | "tikvpdaddresses"
                    | "tikvkeyprefix"
                    | "distributedversionmap"
                    | "searchcheckversionmaponlylayer0"
                    | "asyncrpcmaxinflight"
            ) {
                let _ = idx.set_parameter(&k, &v, Some("BuildSSDIndex"));
            }
        }
        for sec in ["SelectHead", "BuildHead", "BuildSSDIndex"] {
            for (k, v) in ini.get_parameters(sec) {
                let _ = idx.set_parameter(&k, &v, Some(sec));
            }
        }

        let opts_snap = idx.get_options();
        match opts_snap.storage {
            Storage::FILEIO => println!("SPANNIndex:UseFileIO"),
            Storage::TIKVIO => println!("ExtraDynamicSearcher:UseTiKV"),
            _ => {}
        }
        if opts_snap.storage != Storage::TIKVIO || !opts_snap.distributed_version_map {
            for l in 0..layers {
                println!("Using local in-memory VersionMap (layer={l})");
            }
        }

        let direct_file_build = if all_vecs_opt.is_none()
            && insert_vector_count == 0
            && delete_vector_count == 0
            && !vector_path.is_empty()
        {
            if let Ok(mut f) = File::open(&vector_path) {
                use std::io::Read;
                let mut hdr = [0u8; 8];
                if f.read_exact(&mut hdr).is_ok() {
                    let file_rows = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
                    file_rows > 0 && (file_rows as usize) == base_vector_count
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if direct_file_build {
            let _ = idx.set_parameter("VectorPath", &vector_path, Some("Base"));
            let _ = idx.set_parameter("VectorType", "DEFAULT", Some("Base"));
            let _ = idx.set_parameter("VectorSize", &base_vector_count.to_string(), Some("Base"));
            idx.build_index_from_options(false)
                .map_err(|e| format!("BuildIndexFromOptions failed: {e:?}"))?;
        } else {
            let base_vs = if let Some(ref all_vecs) = all_vecs_opt {
                all_vecs.slice_range(0, base_vector_count as SizeType)
            } else {
                let vs = BasicVectorSet::load_range(
                    Path::new(&vector_path),
                    vec_load_type,
                    0,
                    base_vector_count as SizeType,
                )
                .map_err(|e| format!("Failed to load base slice from {vector_path}: {e:?}"))?;
                if (vs.count() as usize) < base_vector_count {
                    return Err(format!(
                        "Base slice smaller than requested ({} < {})",
                        vs.count(),
                        base_vector_count
                    ));
                }
                vs
            };
            let base_meta = Arc::new(MemMetadataSet::new());
            for vid in 0..base_vector_count {
                base_meta.add(vid.to_string().as_bytes());
            }
            idx.set_metadata(Some(base_meta));
            idx.build_index(
                base_vs.data(),
                base_vector_count as SizeType,
                dimension,
                false,
            )
            .map_err(|e| format!("BuildIndex failed: {e:?}"))?;
            drop(base_vs);
        }

            println!("SPFresh: initialize p_localToGlobal(0) and versionMap ({base_vector_count})");
            built_seconds = build_start.elapsed().as_secs_f64().max(1e-6);
            idx
        } else {
            built_seconds = existing_results
                .as_ref()
                .and_then(|r| r.get("build timeSeconds"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-4);
            let loaded = SpannIndex::<T>::load_index_from_folder(&index_path)
                .map_err(|e| format!("LoadIndex({index_path_str}) failed: {e:?}"))?;
            for sec in ["SelectHead", "BuildHead", "BuildSSDIndex"] {
                for (k, v) in ini.get_parameters(sec) {
                    let _ = loaded.set_parameter(&k, &v, Some(sec));
                }
            }
            loaded
        };

        let _ = benchmark_query_performance(
            &index,
            &queryset,
            None,
            top_k,
            search_k,
            num_search_threads,
            num_queries,
            0,
            batches,
            layers,
            false,
        );
        let r1 = benchmark_query_performance(
            &index,
            &queryset,
            truth_opt.as_ref(),
            top_k,
            search_k,
            num_search_threads,
            num_queries,
            0,
            batches,
            layers,
            true,
        );
        let _ = benchmark_query_performance(
            &index,
            &queryset,
            None,
            top_k,
            search_k,
            num_search_threads,
            num_queries,
            0,
            batches,
            layers,
            false,
        );
        let r2 = benchmark_query_performance(
            &index,
            &queryset,
            truth_opt.as_ref(),
            top_k,
            search_k,
            num_search_threads,
            num_queries,
            0,
            batches,
            layers,
            true,
        );

        index
            .save_index_to_folder(&index_path)
            .map_err(|e| format!("SaveIndex({index_path_str}) failed: {e:?}"))?;
        println!("Save MetaIndex({})", index.get_num_samples());
        drop(index);

        log_benchmark_search_summary("Initial R1", &r1);
        log_benchmark_search_summary("Initial R2", &r2);
        write_benchmark_json_incremental(
            output_file,
            &config_json,
            built_seconds,
            &r1,
            &r2,
            &insert_batches_json,
        )?;
        (built_seconds, r1, r2)
    };

    if insert_batch_size > 0 {
        let mut prev_path = if effective_resume >= 0 {
            PathBuf::from(format!("{index_path_str}_{effective_resume}"))
        } else {
            index_path.clone()
        };

        let start_iter = (effective_resume + 1).max(0) as usize;
        let inplace_batches = std::env::var("BENCHMARK_INPLACE_BATCHES")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        for iter in start_iter..batches {
            let clone_path = PathBuf::from(format!("{index_path_str}_{iter}"));
            if clone_path.exists() {
                let _ = fs::remove_dir_all(&clone_path);
            }

            let t_load = Instant::now();
            let prev_index = SpannIndex::<T>::load_index_from_folder(&prev_path)
                .map_err(|e| format!("Reload {:?} failed: {e:?}", prev_path))?;
            prev_index
                .check()
                .map_err(|e| format!("Check {:?} failed: {e:?}", prev_path))?;
            let load_sec = t_load.elapsed().as_secs_f64();
            let loaded_count = prev_index.get_num_samples();

            let t_clone = Instant::now();
            drop(prev_index);
            if inplace_batches {
                if prev_path != clone_path {
                    fs::rename(&prev_path, &clone_path)
                        .map_err(|e| format!("rename {:?} -> {:?}: {e}", prev_path, clone_path))?;
                    let _ = fs::create_dir_all(&index_path);
                }
            } else {
                copy_dir_recursive(&prev_path, &clone_path)?;
            }
            let clone_index = SpannIndex::<T>::load_index_from_folder(&clone_path)
                .map_err(|e| format!("Clone load {:?} failed: {e:?}", clone_path))?;
            let _ = clone_index.set_parameter(
                "IndexDirectory",
                &clone_path.to_string_lossy(),
                Some("Base"),
            );
            clone_index
                .check()
                .map_err(|e| format!("Clone check {:?} failed: {e:?}", clone_path))?;
            let clone_sec = t_clone.elapsed().as_secs_f64();

            let batch_vec_start = base_vector_count + iter * insert_batch_size;
            let batch_vs = if let Some(ref all_vecs) = all_vecs_opt {
                all_vecs.slice_range(
                    batch_vec_start as SizeType,
                    (batch_vec_start + insert_batch_size) as SizeType,
                )
            } else {
                let vs = BasicVectorSet::load_range(
                    Path::new(&vector_path),
                    vec_load_type,
                    batch_vec_start as SizeType,
                    (batch_vec_start + insert_batch_size) as SizeType,
                )
                .map_err(|e| {
                    format!("Failed to load batch {} slice from {vector_path}: {e:?}", iter + 1)
                })?;
                if (vs.count() as usize) < insert_batch_size {
                    return Err(format!(
                        "Batch {} slice smaller than requested ({} < {})",
                        iter + 1,
                        vs.count(),
                        insert_batch_size
                    ));
                }
                vs
            };

            let sent = AtomicUsize::new(0);
            let add_failed = AtomicUsize::new(0);
            let stop_concurrent_search = std::sync::atomic::AtomicBool::new(false);
            let concurrent_q_cursor = AtomicUsize::new(0);
            let concurrent_latencies: parking_lot::Mutex<Vec<f64>> =
                parking_lot::Mutex::new(Vec::new());
            let ins_start = Instant::now();
            let mut barrier_sec = 0.0f64;

            std::thread::scope(|s| {
                for _ in 0..search_during_insert_threads {
                    let idx_ref = &clone_index;
                    let qset_ref = &queryset;
                    let stop_ref = &stop_concurrent_search;
                    let qcur_ref = &concurrent_q_cursor;
                    let lats_ref = &concurrent_latencies;
                    s.spawn(move || {
                        let mut local_lats = Vec::with_capacity(1024);
                        let q_cnt = qset_ref.count().max(1) as usize;
                        while !stop_ref.load(Ordering::Relaxed) {
                            let qi = qcur_ref.fetch_add(1, Ordering::Relaxed) % q_cnt;
                            let q_bytes = qset_ref.get_vector(qi as SizeType).unwrap();
                            let mut qr = QueryResult::new(q_bytes, search_k, false);
                            let t0 = Instant::now();
                            if idx_ref.search_index(&mut qr, false).is_ok() {
                                local_lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                        }
                        if !local_lats.is_empty() {
                            lats_ref.lock().extend(local_lats);
                        }
                    });
                }

                std::thread::scope(|ins_scope| {
                    for _ in 0..num_insert_threads {
                        let idx_ref = &clone_index;
                        let bvs_ref = &batch_vs;
                        let sent_ref = &sent;
                        let fail_ref = &add_failed;
                        ins_scope.spawn(move || loop {
                            let local_i = sent_ref.fetch_add(1, Ordering::Relaxed);
                            if local_i >= insert_batch_size {
                                break;
                            }
                            let source_id = batch_vec_start + local_i;
                            let single_meta = Arc::new(MemMetadataSet::new());
                            single_meta.add(source_id.to_string().as_bytes());
                            let vec_bytes = bvs_ref.get_vector(local_i as SizeType).unwrap();
                            if idx_ref
                                .add_index(vec_bytes, 1, dimension, Some(single_meta), false, false)
                                .is_err()
                            {
                                fail_ref.fetch_add(1, Ordering::Relaxed);
                            }
                        });
                    }
                });

                let barrier_start = Instant::now();
                while !clone_index.all_finished() {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                barrier_sec = barrier_start.elapsed().as_secs_f64();
                stop_concurrent_search.store(true, Ordering::Release);
            });

            if add_failed.load(Ordering::Relaxed) > 0 {
                return Err("AddIndex failed".to_string());
            }

            let ins_sec = ins_start.elapsed().as_secs_f64().max(1e-6);
            let ins_tput = (insert_batch_size as f64) / ins_sec;
            let conc_lats = concurrent_latencies.into_inner();
            let conc_search_json = if search_during_insert_threads > 0 && !conc_lats.is_empty() {
                let conc_qps = (conc_lats.len() as f64) / ins_sec;
                json!({
                    "queries": conc_lats.len(),
                    "qps": conc_qps,
                    "latencyMs": stat_summary_json(summarize_values(&conc_lats)),
                })
            } else {
                Value::Null
            };

            let _ = benchmark_query_performance(
                &clone_index,
                &queryset,
                None,
                top_k,
                search_k,
                num_search_threads,
                num_queries,
                iter + 1,
                batches,
                layers,
                false,
            );
            let search_r1 = benchmark_query_performance(
                &clone_index,
                &queryset,
                truth_opt.as_ref(),
                top_k,
                search_k,
                num_search_threads,
                num_queries,
                iter + 1,
                batches,
                layers,
                true,
            );
            let _ = benchmark_query_performance(
                &clone_index,
                &queryset,
                None,
                top_k,
                search_k,
                num_search_threads,
                num_queries,
                iter + 1,
                batches,
                layers,
                false,
            );
            let search_r2 = benchmark_query_performance(
                &clone_index,
                &queryset,
                truth_opt.as_ref(),
                top_k,
                search_k,
                num_search_threads,
                num_queries,
                iter + 1,
                batches,
                layers,
                true,
            );

            let save_start = Instant::now();
            clone_index
                .save_index_to_folder(&clone_path)
                .map_err(|e| format!("Save batch {} failed: {e:?}", iter + 1))?;
            let save_sec = save_start.elapsed().as_secs_f64();
            println!("Save MetaIndex({})", clone_index.get_num_samples());

            log_checkpoint_layer_stats(&clone_index, layers, iter + 1, batches);
            fs::write(&checkpoint_file, format!("{iter}\n"))
                .map_err(|e| format!("Write checkpoint.txt failed: {e}"))?;
            println!("Checkpoint saved: batch {}/{}", iter + 1, batches);

            let mut batch_entry = json!({
                "Load timeSeconds": load_sec,
                "Load vectorCount": loaded_count,
                "Clone timeSeconds": clone_sec,
                "batch barrier waitSeconds": barrier_sec,
                "inserted": insert_batch_size,
                "insert timeSeconds": ins_sec,
                "insert throughput": ins_tput,
                "search": search_r1,
                "search_round2": search_r2,
                "save timeSeconds": save_sec,
            });
            if !conc_search_json.is_null() {
                batch_entry["concurrentSearch"] = conc_search_json;
            }
            insert_batches_json.insert(format!("batch_{}", iter + 1), batch_entry);

            println!(
                "[Benchmark] Batch {}/{}: inserted={} in {:.1}s ({:.1} vec/s)",
                iter + 1,
                batches,
                insert_batch_size,
                ins_sec,
                ins_tput
            );
            log_benchmark_search_summary(&format!("Batch {}/{} R1", iter + 1, batches), &search_r1);
            log_benchmark_search_summary(&format!("Batch {}/{} R2", iter + 1, batches), &search_r2);
            write_benchmark_json_incremental(
                output_file,
                &config_json,
                build_seconds,
                &b0_r1,
                &b0_r2,
                &insert_batches_json,
            )?;

            drop(clone_index);
            prev_path = clone_path;
            if iter > 0 {
                let old_clone = PathBuf::from(format!("{index_path_str}_{}", iter - 1));
                let _ = fs::remove_dir_all(old_clone);
            }
        }
    }

    write_benchmark_json_incremental(
        output_file,
        &config_json,
        build_seconds,
        &b0_r1,
        &b0_r2,
        &insert_batches_json,
    )?;
    Ok(())
}

fn cmd_benchmark_from_config() -> i32 {
    let Ok(config_path) = std::env::var("BENCHMARK_CONFIG") else {
        println!("Skipping benchmark test - BENCHMARK_CONFIG environment variable not set");
        return 0;
    };
    let output_file = std::env::var("BENCHMARK_OUTPUT").unwrap_or_else(|_| "output.json".to_string());
    let mut ini = IniReader::new();
    if let Err(err) = ini.load_ini_file(Path::new(&config_path)) {
        eprintln!("Failed to load benchmark config file {config_path}: {err:?}");
        return 1;
    }

    let vt_str = ini.get_parameter::<String>("Benchmark", "ValueType", "Float".to_string());
    let res = match vt_str.as_str() {
        "UInt8" => run_benchmark_typed::<u8>(&ini, &output_file),
        "Int8" => run_benchmark_typed::<i8>(&ini, &output_file),
        _ => run_benchmark_typed::<f32>(&ini, &output_file),
    };
    match res {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("ERROR: {err}");
            1
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list_content") {
        std::process::exit(cmd_list_content());
    }

    let mut run_filter: Option<String> = None;
    let mut idx = 0usize;
    while idx < args.len() {
        if let Some(rest) = args[idx].strip_prefix("--run_test=") {
            run_filter = Some(rest.to_string());
        } else if args[idx] == "--run_test" && idx + 1 < args.len() {
            run_filter = Some(args[idx + 1].clone());
            idx += 1;
        }
        idx += 1;
    }

    match run_filter.as_deref() {
        Some("SPFreshTest/BenchmarkFromConfig") | Some("BenchmarkFromConfig") => {
            std::process::exit(cmd_benchmark_from_config());
        }
        Some(filter) => {
            std::process::exit(run_cargo_selectors(filter));
        }
        None => {
            if std::env::var("BENCHMARK_CONFIG").is_ok() {
                std::process::exit(cmd_benchmark_from_config());
            }
            eprintln!("Usage: SPTAGTest [--list_content] [--run_test=<Suite[/Case][:...]>]");
            std::process::exit(1);
        }
    }
}
