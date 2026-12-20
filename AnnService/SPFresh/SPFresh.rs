//! Port of `AnnService/src/SPFresh/main.cpp` and `inc/SPFresh/SPFresh.h` (`spfresh`).
//!
//! Implements `update_test`, `in_place_update`, `out_of_place_update`, `steady_state_update`,
//! `stress_test`, `search_during_update`, and `recovery` on `SpannIndexOps`, including:
//! - Concurrent insert threads (`insert_thread_num`, `step`, `end_vector_num`)
//! - Optional concurrent search threads (`search_during_update`, `search_thread_num`)
//! - Rate-limited delete workers (`delete_qps`)
//! - Steady-state & stress-test binary trace replay (`days`, `update_file_prefix`, `update_mapping_prefix`)
//! - Latency percentile tracking, `all_finished()` barrier synchronization, `checkpoint()`
//! - Per-batch recall verification against pre-saved truth files OR dynamically updated live ground truth.

use crate::Helper::arguments_parser::{
    compute_raw_bytes_distance, preprocess_sptag_args, read_size_type_le,
    write_binary_query_results, IniOverride, PercentileSummary,
};
use crate::SSDServing::ssd_index::{
    add_stats_slice, avg_stats_slice, reset_stats_slice, summarize_search_stats,
    AggregatedSearchStatsSummary, StopW,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use crate::Core::{
    create_vector_reader, BasicVectorSet, DistCalcMethod, ErrorCode, QueryResult, ReaderOptions,
    RecallStats, SizeType, SptagResult, TopKResultSet, TruthFileType, TruthSet, VectorFileType,
    VectorValueType, EPSILON, MAX_DIST,
};
use crate::Core::SPANN::{
    load_spann_from_folder, load_spann_from_folder_with_params, Options, SearchStats, SpannIndexOps,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Formats dynamic truth filenames matching `SPFresh::GetTruthFileName`:
/// `< 1000` -> `prefix-N`, `< 1M` -> `prefix-(N/1000)k`,
/// `< 1B` -> `prefix-(N/1M)M` or `prefix-X.XXM`, `>= 1B` -> `prefix-(N/1B)B`.
pub fn get_truth_file_name(truth_file_prefix: &str, vector_count: i32) -> String {
    let mut name = String::with_capacity(truth_file_prefix.len() + 16);
    name.push_str(truth_file_prefix);
    name.push('-');
    if vector_count < 1_000 {
        name.push_str(&vector_count.to_string());
    } else if vector_count < 1_000_000 {
        name.push_str(&(vector_count / 1_000).to_string());
        name.push('k');
    } else if vector_count < 1_000_000_000 {
        if vector_count % 1_000_000 == 0 {
            name.push_str(&(vector_count / 1_000_000).to_string());
            name.push('M');
        } else {
            let count_m = (vector_count as f32) / 1_000_000.0;
            name.push_str(&format!("{:.2}M", count_m));
        }
    } else {
        name.push_str(&(vector_count / 1_000_000_000).to_string());
        name.push('B');
    }
    name
}

/// Loads a logical-to-index VID mapping file (`[vector_num: i32 (LE)][vector_num * i32 (LE)]`),
/// matching `SPFresh::LoadUpdateMapping`.
pub fn load_update_mapping(path: &Path) -> SptagResult<Vec<SizeType>> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; 4];
    reader.read_exact(&mut hdr)?;
    let count = i32::from_le_bytes(hdr);
    if count < 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    let mut out = Vec::with_capacity(count as usize);
    let mut buf = [0u8; 4];
    for _ in 0..(count as usize) {
        reader.read_exact(&mut buf)?;
        out.push(i32::from_le_bytes(buf) as SizeType);
    }
    Ok(out)
}

/// Saves a logical-to-index VID mapping file (`[vector_num: i32 (LE)][vector_num * i32 (LE)]`).
pub fn save_update_mapping(path: &Path, mapping: &[SizeType]) -> SptagResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&(mapping.len() as i32).to_le_bytes())?;
    for &vid in mapping {
        #[allow(clippy::unnecessary_cast)]
        let v32 = vid as i32;
        writer.write_all(&v32.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Loads a steady-state daily update trace (`[update_size: i32][delete_set: i32 * N][insert_set: i32 * N]`),
/// matching `SPFresh::LoadUpdateTrace`.
pub fn load_update_trace(path: &Path) -> SptagResult<(SizeType, Vec<SizeType>, Vec<SizeType>)> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; 4];
    reader.read_exact(&mut hdr)?;
    let update_size = i32::from_le_bytes(hdr);
    if update_size < 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    let n = update_size as usize;
    let mut delete_set = Vec::with_capacity(n);
    let mut insert_set = Vec::with_capacity(n);
    let mut buf = [0u8; 4];
    for _ in 0..n {
        reader.read_exact(&mut buf)?;
        delete_set.push(i32::from_le_bytes(buf) as SizeType);
    }
    for _ in 0..n {
        reader.read_exact(&mut buf)?;
        insert_set.push(i32::from_le_bytes(buf) as SizeType);
    }
    Ok((update_size as SizeType, insert_set, delete_set))
}

/// Writes a steady-state daily update trace (`[update_size: i32][delete_set][insert_set]`).
pub fn save_update_trace(
    path: &Path,
    delete_set: &[SizeType],
    insert_set: &[SizeType],
) -> SptagResult<()> {
    if delete_set.len() != insert_set.len() {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&(insert_set.len() as i32).to_le_bytes())?;
    for &d in delete_set {
        #[allow(clippy::unnecessary_cast)]
        let d32 = d as i32;
        writer.write_all(&d32.to_le_bytes())?;
    }
    for &ins in insert_set {
        #[allow(clippy::unnecessary_cast)]
        let i32_val = ins as i32;
        writer.write_all(&i32_val.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Loads a stress-test daily trace (`[update_size: i32][insert_set: i32 * N]`),
/// matching `SPFresh::LoadUpdateTraceStressTest`.
pub fn load_update_trace_stress_test(path: &Path) -> SptagResult<(SizeType, Vec<SizeType>)> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; 4];
    reader.read_exact(&mut hdr)?;
    let update_size = i32::from_le_bytes(hdr);
    if update_size < 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    let n = update_size as usize;
    let mut insert_set = Vec::with_capacity(n);
    let mut buf = [0u8; 4];
    for _ in 0..n {
        reader.read_exact(&mut buf)?;
        insert_set.push(i32::from_le_bytes(buf) as SizeType);
    }
    Ok((update_size as SizeType, insert_set))
}

/// Writes a stress-test daily trace (`[update_size: i32][insert_set: i32 * N]`).
pub fn save_update_trace_stress_test(path: &Path, insert_set: &[SizeType]) -> SptagResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&(insert_set.len() as i32).to_le_bytes())?;
    for &ins in insert_set {
        #[allow(clippy::unnecessary_cast)]
        let i32_val = ins as i32;
        writer.write_all(&i32_val.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Seeks into `opts.full_vector_path` (`DEFAULT` binary format) to load only the `insert_set` rows,
/// matching `SPFresh::LoadUpdateVectors`.
pub fn load_update_vectors(
    opts: &Options,
    insert_set: &[SizeType],
    update_size: SizeType,
) -> SptagResult<BasicVectorSet> {
    let file = File::open(&opts.full_vector_path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let total_rows = read_size_type_le(&mut reader)?;
    let mut col_buf = [0u8; 4];
    reader.read_exact(&mut col_buf)?;
    let col = i32::from_le_bytes(col_buf);
    if total_rows < 0 || col <= 0 {
        return Err(ErrorCode::FailedParseValue);
    }

    let elem_size = opts.value_type.element_size();
    let row_bytes = (col as usize) * elem_size;
    let count = (update_size.max(0) as usize).min(insert_set.len());
    let header_bytes =
        (std::mem::size_of::<SizeType>() + std::mem::size_of::<i32>()) as u64;

    let mut data = vec![0u8; count * row_bytes];
    for (i, &src_vid) in insert_set.iter().take(count).enumerate() {
        if src_vid < 0 || src_vid >= total_rows {
            return Err(ErrorCode::VectorNotFound);
        }
        let byte_offset = header_bytes + (src_vid as u64) * (row_bytes as u64);
        reader.seek(SeekFrom::Start(byte_offset))?;
        reader.read_exact(&mut data[i * row_bytes..(i + 1) * row_bytes])?;
    }

    BasicVectorSet::from_bytes(data, opts.value_type, col, count as SizeType)
}

/// In-memory live ground-truth tracker that maintains `index_vid -> vector_bytes`
/// across inserts, deletes, and steady-state / stress-test VID remappings.
#[derive(Debug, Clone)]
pub struct DynamicTruthTracker {
    value_type: VectorValueType,
    dimension: i32,
    dist_method: DistCalcMethod,
    active_vectors: BTreeMap<SizeType, Vec<u8>>,
}

impl DynamicTruthTracker {
    pub fn new(
        value_type: VectorValueType,
        dimension: i32,
        dist_method: DistCalcMethod,
    ) -> Self {
        Self {
            value_type,
            dimension,
            dist_method,
            active_vectors: BTreeMap::new(),
        }
    }

    /// Seeds initial live vectors `0..count` from `vector_set`.
    pub fn seed_range(&mut self, vector_set: &BasicVectorSet, start: SizeType, end: SizeType) {
        let s = start.max(0);
        let e = end.min(vector_set.count()).max(s);
        for vid in s..e {
            if let Some(bytes) = vector_set.get_vector(vid) {
                self.active_vectors.insert(vid, bytes.to_vec());
            }
        }
    }

    pub fn insert(&mut self, index_vid: SizeType, vec_bytes: &[u8]) {
        self.active_vectors.insert(index_vid, vec_bytes.to_vec());
    }

    pub fn delete(&mut self, index_vid: SizeType) {
        self.active_vectors.remove(&index_vid);
    }

    pub fn active_count(&self) -> usize {
        self.active_vectors.len()
    }

    /// Computes exact brute-force top-`k` ground-truth VID sets over all currently active vectors.
    pub fn compute_truth_sets(&self, query_set: &BasicVectorSet, k: usize) -> Vec<BTreeSet<SizeType>> {
        compute_dynamic_truth(
            query_set,
            &self.active_vectors,
            self.value_type,
            self.dimension,
            self.dist_method,
            k,
        )
    }
}

/// Computes exact brute-force top-`k` ground truth over an arbitrary dynamic `active_vectors` map.
pub fn compute_dynamic_truth(
    query_set: &BasicVectorSet,
    active_vectors: &BTreeMap<SizeType, Vec<u8>>,
    value_type: VectorValueType,
    dimension: i32,
    dist_method: DistCalcMethod,
    k: usize,
) -> Vec<BTreeSet<SizeType>> {
    let nq = query_set.count().max(0) as usize;
    let eff_k = k.max(1).min(active_vectors.len().max(1));
    let mut out = Vec::with_capacity(nq);

    for qi in 0..nq {
        let Some(q_bytes) = query_set.get_vector(qi as SizeType) else {
            out.push(BTreeSet::new());
            continue;
        };
        let mut topk = TopKResultSet::new(eff_k);
        for (&vid, d_bytes) in active_vectors {
            let dist = compute_raw_bytes_distance(q_bytes, d_bytes, value_type, dimension, dist_method);
            topk.add_point(vid, dist);
        }
        let set: BTreeSet<SizeType> = topk
            .into_sorted_vec()
            .into_iter()
            .filter(|r| r.vid >= 0)
            .map(|r| r.vid)
            .collect();
        out.push(set);
    }
    out
}

/// Port of `SPFresh::CalculateRecallSPFresh`: computes mean/std/min/max recall with distance-tie
/// tolerance and logs the reverse recall percentile distribution.
pub fn calculate_recall_spfresh(
    results: &[QueryResult],
    truth: &[BTreeSet<SizeType>],
    k: usize,
    truth_k: usize,
    query_set: Option<&BasicVectorSet>,
    vector_set: Option<&BasicVectorSet>,
    dist_method: DistCalcMethod,
) -> RecallStats {
    let num_queries = results.len().min(truth.len());
    if num_queries == 0 || k == 0 || truth_k == 0 {
        return RecallStats::default();
    }

    let mut per_query = vec![0.0_f32; num_queries];
    let mut mean_recall = 0.0_f32;
    let mut min_recall = MAX_DIST;
    let mut max_recall = 0.0_f32;
    let mut mean_mrr = 0.0_f32;
    let mut visited = vec![false; k];

    for i in 0..num_queries {
        visited.fill(false);
        let mut min_pos = k;
        let res_row = &results[i].results;
        let k_eff = k.min(res_row.len());

        for &truth_id in &truth[i] {
            for j in 0..k_eff {
                if visited[j] || res_row[j].vid < 0 {
                    continue;
                }
                if res_row[j].vid == truth_id {
                    per_query[i] += 1.0;
                    visited[j] = true;
                    if j < min_pos {
                        min_pos = j;
                    }
                    break;
                } else if let (Some(qs), Some(vs)) = (query_set, vector_set) {
                    if let (Some(qv), Some(tv)) = (qs.get_vector(i as SizeType), vs.get_vector(truth_id)) {
                        let dist = res_row[j].dist;
                        let truth_dist = compute_raw_bytes_distance(
                            qv,
                            tv,
                            vs.value_type(),
                            vs.dimension(),
                            dist_method,
                        );
                        let tie = match dist_method {
                            DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
                                (dist - truth_dist).abs() < EPSILON
                            }
                            DistCalcMethod::L2 => {
                                (dist - truth_dist).abs() < EPSILON * (dist + EPSILON)
                            }
                            DistCalcMethod::Undefined => false,
                        };
                        if tie {
                            per_query[i] += 1.0;
                            visited[j] = true;
                            if j < min_pos {
                                min_pos = j;
                            }
                            break;
                        }
                    }
                }
            }
        }

        let denom = truth[i].len().min(truth_k).max(1) as f32;
        per_query[i] /= denom;
        mean_recall += per_query[i];
        min_recall = min_recall.min(per_query[i]);
        max_recall = max_recall.max(per_query[i]);
        if min_pos < k {
            mean_mrr += 1.0 / ((min_pos + 1) as f32);
        }
    }

    mean_recall /= num_queries as f32;
    let var: f32 = per_query
        .iter()
        .map(|&r| {
            let d = r - mean_recall;
            d * d
        })
        .sum::<f32>()
        / (num_queries as f32);
    let std_recall = var.sqrt();

    let per_q_f64: Vec<f64> = per_query.iter().map(|&v| v as f64).collect();
    let dist_table = PercentileSummary::format_distribution(&per_q_f64, true);
    tracing::info!(
        "Recall{}@{}: {:.6} (std={:.6}, min={:.3}, max={:.3})\n{}",
        k,
        truth_k,
        mean_recall,
        std_recall,
        min_recall,
        max_recall,
        dist_table
    );

    RecallStats {
        mean_recall,
        std_recall,
        min_recall,
        max_recall,
        mrr: mean_mrr / (num_queries as f32),
    }
}

/// Metrics for one search evaluation point in SPFresh (`StableSearch` or `SearchDuringUpdate`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpfreshSearchMetrics {
    pub internal_result_num: usize,
    pub num_queries: usize,
    pub avg_qps: f64,
    pub recall_at_k: f32,
    pub mrr_at_k: f32,
    pub stats_summary: AggregatedSearchStatsSummary,
}

/// Metrics for a single update batch or steady-state day in SPFresh.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpfreshBatchReport {
    pub batch_index: usize,
    pub inserted_count: usize,
    pub deleted_count: usize,
    pub insert_latency_us: PercentileSummary,
    pub delete_latency_us: Option<PercentileSummary>,
    pub send_throughput_vps: f64,
    pub sync_throughput_vps: f64,
    pub during_update_searches: Vec<SpfreshSearchMetrics>,
    pub post_batch_sweeps: Vec<SpfreshSearchMetrics>,
    pub checkpointed: bool,
}

/// Which SPFresh update mode was executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpfreshMode {
    InPlaceUpdate,
    OutOfPlaceUpdate,
    SteadyStateUpdate,
    StressTest,
    Recovery,
}

/// Complete report returned by `spfresh::update_test` and mode-specific harnesses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshReport {
    pub mode: SpfreshMode,
    pub initial_sweeps: Vec<SpfreshSearchMetrics>,
    pub batches: Vec<SpfreshBatchReport>,
    pub final_active_vectors: usize,
}

fn load_full_vector_set_opt(opts: &Options, num_threads: usize) -> SptagResult<Option<BasicVectorSet>> {
    let path_str = if !opts.full_vector_path.is_empty() {
        &opts.full_vector_path
    } else {
        &opts.vector_path
    };
    if path_str.is_empty() || !Path::new(path_str).exists() {
        return Ok(None);
    }
    // Load when `load_all_vectors` is requested, in incremental update mode (`!steady_state`),
    // or whenever no pre-computed truth file exists so dynamic ground truth can be tracked.
    let should_load = opts.load_all_vectors
        || !opts.steady_state
        || (opts.cal_truth && opts.truth_file_prefix.is_empty() && opts.truth_path.is_empty());
    if !should_load {
        return Ok(None);
    }

    let r_opts = ReaderOptions::new(opts.value_type, opts.dim, opts.vector_type)
        .with_delimiter(opts.vector_delimiter.clone())
        .with_threads(num_threads.max(1) as u32);
    let mut reader = create_vector_reader(r_opts)?;
    reader.load_file(path_str)?;
    let mut vs = reader.get_all_vectors()?;
    if opts.dist_calc_method == DistCalcMethod::Cosine {
        vs.normalize(num_threads.max(1));
    }
    Ok(Some(vs))
}

fn load_spfresh_query_set(index: &dyn SpannIndexOps, opts: &Options) -> SptagResult<BasicVectorSet> {
    let eff_qtype = if opts.query_type == VectorFileType::Undefined {
        opts.vector_type
    } else {
        opts.query_type
    };
    let (q_vt, q_dim) = if let Some(q) = index.get_quantizer() {
        (q.reconstruct_type(), q.reconstruct_dim())
    } else {
        (opts.value_type, opts.dim)
    };
    let r_opts = ReaderOptions::new(q_vt, q_dim, eff_qtype)
        .with_delimiter(opts.query_delimiter.clone())
        .with_threads(opts.search_thread_num.max(1) as u32);
    let mut reader = create_vector_reader(r_opts)?;
    reader.load_file(&opts.query_path)?;
    reader.get_all_vectors()
}

fn resolve_truth_sets(
    opts: &Options,
    truth_file_candidate: &str,
    num_queries: usize,
    truth_k: usize,
    query_set: &BasicVectorSet,
    tracker: Option<&DynamicTruthTracker>,
) -> SptagResult<Option<Vec<BTreeSet<SizeType>>>> {
    let candidate = if opts.update && !truth_file_candidate.is_empty() {
        truth_file_candidate
    } else {
        &opts.truth_path
    };

    if !candidate.is_empty() && Path::new(candidate).exists() {
        let eff_type = if opts.truth_type == TruthFileType::Undefined {
            if candidate.to_ascii_lowercase().contains("bin") {
                TruthFileType::DEFAULT
            } else {
                TruthFileType::TXT
            }
        } else {
            opts.truth_type
        };
        let load_k = if opts.truth_result_num > 0 {
            (opts.truth_result_num as usize).max(truth_k)
        } else {
            truth_k
        };
        let ts = TruthSet::load_from_file(Path::new(candidate), eff_type, num_queries, truth_k.min(load_k))?;
        return Ok(Some(ts.to_sets(truth_k)));
    }

    if let Some(trk) = tracker {
        if trk.active_count() > 0 {
            return Ok(Some(trk.compute_truth_sets(query_set, truth_k)));
        }
    }

    Ok(None)
}

/// Port of `SPFresh::StableSearch`: runs `avg_stats_num` passes of multi-threaded search,
/// aggregates 16-layer `SearchStats`, and evaluates `Recall@K` (or writes binary results).
#[allow(clippy::too_many_arguments)]
pub fn stable_search(
    index: &dyn SpannIndexOps,
    num_threads: usize,
    query_set: &BasicVectorSet,
    vector_set: Option<&BasicVectorSet>,
    avg_stats_num: usize,
    query_count_limit: usize,
    internal_result_num: usize,
    truth_file_name: &str,
    opts: &Options,
    tracker: Option<&DynamicTruthTracker>,
    cal_truth: bool,
    elapsed_sec: f64,
    _show_status: bool,
) -> SptagResult<SpfreshSearchMetrics> {
    if avg_stats_num == 0 || query_set.count() <= 0 {
        return Ok(SpfreshSearchMetrics::default());
    }

    let num_queries = (query_set.count() as usize).min(query_count_limit);
    let k = opts.result_num.max(1) as usize;
    let res_cap = k.max(internal_result_num.max(1));

    let mut results: Vec<QueryResult> = (0..num_queries)
        .map(|i| {
            QueryResult::new(
                query_set.get_vector(i as SizeType).unwrap_or(&[]),
                res_cap,
                false,
            )
        })
        .collect();
    let mut stats = vec![SearchStats::default(); num_queries];
    let mut total_stats = vec![SearchStats::default(); num_queries];
    reset_stats_slice(&mut total_stats);

    let mut total_qps = 0.0_f64;
    for _ in 0..avg_stats_num {
        for (j, qr) in results.iter_mut().enumerate() {
            qr.target = query_set
                .get_vector(j as SizeType)
                .unwrap_or(&[])
                .to_vec();
            qr.reset();
            qr.quantized_target = None;
        }
        reset_stats_slice(&mut stats);
        total_qps += crate::SSDServing::ssd_index::search_sequential(
            index,
            num_threads.max(1),
            &mut results,
            &mut stats,
            query_count_limit,
            internal_result_num,
        )?;
        add_stats_slice(&mut total_stats, &stats);
    }

    avg_stats_slice(&mut total_stats, avg_stats_num);
    let avg_qps = total_qps / (avg_stats_num as f64);
    let stats_summary = summarize_search_stats(&total_stats);

    let mut recall_at_k = 0.0_f32;
    let mut mrr_at_k = 0.0_f32;

    if cal_truth {
        if opts.search_result.is_empty() {
            if let Some(truth_sets) =
                resolve_truth_sets(opts, truth_file_name, num_queries, k, query_set, tracker)?
            {
                let tie_vs = vector_set.filter(|_| tracker.is_none());
                let rstats = calculate_recall_spfresh(
                    &results,
                    &truth_sets,
                    k,
                    k,
                    Some(query_set),
                    tie_vs,
                    opts.dist_calc_method,
                );
                recall_at_k = rstats.mean_recall;
                mrr_at_k = rstats.mrr;
            }
        } else {
            let out_path = PathBuf::from(format!("{}{:.0}", opts.search_result, elapsed_sec));
            write_binary_query_results(&out_path, &results, k)?;
        }
    }

    Ok(SpfreshSearchMetrics {
        internal_result_num,
        num_queries,
        avg_qps,
        recall_at_k,
        mrr_at_k,
        stats_summary,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_stable_search_sweep(
    index: &dyn SpannIndexOps,
    query_set: &BasicVectorSet,
    vector_set: Option<&BasicVectorSet>,
    truth_file_name: &str,
    opts: &Options,
    tracker: Option<&DynamicTruthTracker>,
    cal_truth: bool,
    elapsed_sec: f64,
) -> SptagResult<Vec<SpfreshSearchMetrics>> {
    let num_threads = opts.search_thread_num.max(1) as usize;
    let search_times = opts.search_times.max(1) as usize;
    let q_limit = opts.query_count_limit.max(0) as usize;

    let irns: Vec<usize> = if opts.max_internal_result_num != -1
        && opts.min_internal_result_num > 0
        && opts.step_internal_result_num > 0
        && opts.min_internal_result_num <= opts.max_internal_result_num
    {
        (opts.min_internal_result_num..=opts.max_internal_result_num)
            .step_by(opts.step_internal_result_num as usize)
            .map(|v| v as usize)
            .collect()
    } else {
        vec![opts.search_internal_result_num.max(1) as usize]
    };

    let mut out = Vec::with_capacity(irns.len());
    for irn in irns {
        out.push(stable_search(
            index,
            num_threads,
            query_set,
            vector_set,
            search_times,
            q_limit,
            irn,
            truth_file_name,
            opts,
            tracker,
            cal_truth,
            elapsed_sec,
            true,
        )?);
    }
    Ok(out)
}

/// Dedicated concurrent search helper (`SearchDuringUpdate`): executes `search_times` rounds of
/// multi-threaded search against `index` while background updates are running.
pub fn search_during_update(
    index: &dyn SpannIndexOps,
    query_set: &BasicVectorSet,
    opts: &Options,
    elapsed_sec: f64,
) -> SptagResult<SpfreshSearchMetrics> {
    index.get_db_stat();
    let metrics = stable_search(
        index,
        opts.search_thread_num.max(1) as usize,
        query_set,
        None,
        opts.search_times.max(1) as usize,
        opts.query_count_limit.max(0) as usize,
        opts.search_internal_result_num.max(1) as usize,
        "",
        opts,
        None,
        false,
        elapsed_sec,
        false,
    )?;
    index.get_db_stat();
    Ok(metrics)
}

fn wait_until_all_finished(index: &dyn SpannIndexOps) {
    while !index.all_finished() {
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn try_checkpoint(index: &dyn SpannIndexOps, opts: &Options) -> SptagResult<bool> {
    if opts.disable_checkpoint {
        return Ok(false);
    }
    match index.checkpoint() {
        Ok(()) => Ok(true),
        Err(ErrorCode::Undefined) => Ok(false),
        Err(ErrorCode::FailedCreateFile) if opts.persistent_buffer_path.is_empty() => Ok(false),
        Err(e) => Err(e),
    }
}

fn run_incremental_update_impl(
    index: &Arc<dyn SpannIndexOps>,
    mode: SpfreshMode,
) -> SptagResult<SpfreshReport> {
    let opts = index.get_options();
    let step = opts.step as SizeType;
    if step <= 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    let step_u = step as usize;
    let sw = StopW::new();

    let num_search_threads = opts.search_thread_num.max(1) as usize;
    let insert_threads = opts.insert_thread_num.max(1) as usize;

    let vector_set = load_full_vector_set_opt(&opts, num_search_threads)?
        .ok_or(ErrorCode::LackOfInputs)?;
    let query_set = load_spfresh_query_set(index.as_ref(), &opts)?;

    let mut cur_count = index.get_num_samples().max(0);
    let target_end = if opts.end_vector_num != -1 {
        (opts.end_vector_num as SizeType).min(vector_set.count())
    } else {
        vector_set.count()
    };
    let insert_count = (target_end - cur_count).max(0);
    let num_batches = (insert_count / step).max(0) as usize;

    let mut tracker = DynamicTruthTracker::new(
        vector_set.value_type(),
        vector_set.dimension(),
        opts.dist_calc_method,
    );
    tracker.seed_range(&vector_set, 0, cur_count);

    index.force_compaction();
    index.get_db_stat();

    let initial_sweeps = if !opts.only_search_final_batch {
        run_stable_search_sweep(
            index.as_ref(),
            &query_set,
            Some(&vector_set),
            &opts.truth_path,
            &opts,
            Some(&tracker),
            opts.cal_truth,
            sw.get_elapsed_sec(),
        )?
    } else {
        Vec::new()
    };

    let mut batches = Vec::with_capacity(num_batches);
    let mut next_delete_cursor: SizeType = 0;

    for batch_idx in 0..num_batches {
        let batch_sw = StopW::new();
        let next_ins = AtomicUsize::new(0);
        let ins_lat_us: Vec<Mutex<f64>> = (0..step_u).map(|_| Mutex::new(0.0)).collect();
        let assigned_vids: Vec<Mutex<Option<SizeType>>> =
            (0..step_u).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<ErrorCode>> = Mutex::new(None);
        let workers_done = AtomicBool::new(false);
        let during_searches: Mutex<Vec<SpfreshSearchMetrics>> = Mutex::new(Vec::new());

        let del_count_this_batch = if mode == SpfreshMode::OutOfPlaceUpdate && opts.delete_qps > 0 {
            (opts.delete_qps as usize).min(cur_count.saturating_sub(next_delete_cursor).max(0) as usize)
        } else {
            0usize
        };
        let next_del = AtomicUsize::new(0);
        let del_lat_us: Vec<Mutex<f64>> =
            (0..del_count_this_batch).map(|_| Mutex::new(0.0)).collect();

        let worker_count = insert_threads.min(step_u.max(1));

        std::thread::scope(|s| {
            // Concurrent insert workers
            for _ in 0..worker_count {
                s.spawn(|| loop {
                    let offset = next_ins.fetch_add(1, Ordering::Relaxed);
                    if offset >= step_u {
                        break;
                    }
                    let src_vid = cur_count + (offset as SizeType);
                    let Some(vec_bytes) = vector_set.get_vector(src_vid) else {
                        break;
                    };
                    let t0 = Instant::now();
                    let res = index.add_index_with_vids(
                        vec_bytes,
                        1,
                        vector_set.dimension(),
                        None,
                        false,
                        false,
                    );
                    let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
                    match res {
                        Ok(vids) => {
                            let vid = vids.first().copied().unwrap_or(src_vid);
                            *assigned_vids[offset].lock().unwrap() = Some(vid);
                            *ins_lat_us[offset].lock().unwrap() = us;
                        }
                        Err(e) => {
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }

            // Optional concurrent delete worker (for OutOfPlaceUpdate + delete_qps)
            if del_count_this_batch > 0 {
                let qps_cap = opts.delete_qps.max(1) as u64;
                let per_op_sleep = if qps_cap >= 1_000 {
                    Duration::ZERO
                } else {
                    Duration::from_micros((1_000_000 / qps_cap).min(2_000))
                };
                let del_lat_ref = &del_lat_us;
                let next_del_ref = &next_del;
                let del_base = next_delete_cursor;
                s.spawn(move || loop {
                    let di = next_del_ref.fetch_add(1, Ordering::Relaxed);
                    if di >= del_count_this_batch {
                        break;
                    }
                    let del_vid = del_base + (di as SizeType);
                    let t0 = Instant::now();
                    let _ = index.delete_index_by_id(del_vid);
                    *del_lat_ref[di].lock().unwrap() = t0.elapsed().as_secs_f64() * 1_000_000.0;
                    if !per_op_sleep.is_zero() {
                        std::thread::sleep(per_op_sleep);
                    }
                });
            }

            // Optional concurrent search-during-update monitor
            if opts.search_during_update {
                let done_ref = &workers_done;
                let ins_ref = &next_ins;
                let during_ref = &during_searches;
                s.spawn(|| {
                    // Run at least one concurrent search pass while updates are active/finishing
                    loop {
                        if let Ok(m) =
                            search_during_update(index.as_ref(), &query_set, &opts, sw.get_elapsed_sec())
                        {
                            during_ref.lock().unwrap().push(m);
                        }
                        if done_ref.load(Ordering::Acquire) || ins_ref.load(Ordering::Relaxed) >= step_u {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                });
            }
        });

        workers_done.store(true, Ordering::Release);

        if let Some(err) = *first_err.lock().unwrap() {
            return Err(err);
        }

        let send_sec = batch_sw.get_elapsed_sec().max(1e-9);
        wait_until_all_finished(index.as_ref());
        let sync_sec = batch_sw.get_elapsed_sec().max(1e-9);

        // Update dynamic ground-truth tracker for inserted and deleted vectors.
        for (offset, slot) in assigned_vids.iter().enumerate().take(step_u) {
            let src_vid = cur_count + (offset as SizeType);
            let actual_vid = slot.lock().unwrap().unwrap_or(src_vid);
            if let Some(bytes) = vector_set.get_vector(src_vid) {
                tracker.insert(actual_vid, bytes);
            }
        }
        for di in 0..del_count_this_batch {
            tracker.delete(next_delete_cursor + (di as SizeType));
        }
        next_delete_cursor += del_count_this_batch as SizeType;
        cur_count += step;

        if mode == SpfreshMode::OutOfPlaceUpdate {
            index.force_compaction();
        }
        let checkpointed = try_checkpoint(index.as_ref(), &opts)?;

        let ins_lats: Vec<f64> = ins_lat_us.iter().map(|m| *m.lock().unwrap()).collect();
        let del_summary = if del_count_this_batch > 0 {
            let dl: Vec<f64> = del_lat_us.iter().map(|m| *m.lock().unwrap()).collect();
            Some(PercentileSummary::from_f64_slice(&dl))
        } else {
            None
        };

        let post_batch_sweeps = if opts.only_search_final_batch && batch_idx + 1 != num_batches {
            Vec::new()
        } else {
            let truth_file_name = if !opts.truth_file_prefix.is_empty() {
                let candidate_direct = format!("{}{}", opts.truth_file_prefix, batch_idx);
                if Path::new(&candidate_direct).exists() {
                    candidate_direct
                } else {
                    #[allow(clippy::unnecessary_cast)]
                    let cnt32 = cur_count as i32;
                    get_truth_file_name(&opts.truth_file_prefix, cnt32)
                }
            } else {
                String::new()
            };

            index.stop_merge();
            let res = run_stable_search_sweep(
                index.as_ref(),
                &query_set,
                Some(&vector_set),
                &truth_file_name,
                &opts,
                Some(&tracker),
                opts.cal_truth,
                sw.get_elapsed_sec(),
            )?;
            index.open_merge();
            res
        };

        batches.push(SpfreshBatchReport {
            batch_index: batch_idx,
            inserted_count: step_u,
            deleted_count: del_count_this_batch,
            insert_latency_us: PercentileSummary::from_f64_slice(&ins_lats),
            delete_latency_us: del_summary,
            send_throughput_vps: (step_u as f64) / send_sec,
            sync_throughput_vps: (step_u as f64) / sync_sec,
            during_update_searches: during_searches.into_inner().unwrap(),
            post_batch_sweeps,
            checkpointed,
        });
    }

    Ok(SpfreshReport {
        mode,
        initial_sweeps,
        batches,
        final_active_vectors: tracker.active_count(),
    })
}

/// Runs SPFresh in-place incremental update harness (`InPlace=true`).
pub fn in_place_update(index: &Arc<dyn SpannIndexOps>) -> SptagResult<SpfreshReport> {
    let mut opts = index.get_options();
    opts.in_place = true;
    opts.out_of_place = false;
    opts.steady_state = false;
    opts.update = true;
    index.set_options(opts);
    run_incremental_update_impl(index, SpfreshMode::InPlaceUpdate)
}

/// Runs SPFresh out-of-place incremental update + compaction harness (`OutOfPlace=true`).
pub fn out_of_place_update(index: &Arc<dyn SpannIndexOps>) -> SptagResult<SpfreshReport> {
    let mut opts = index.get_options();
    opts.in_place = false;
    opts.out_of_place = true;
    opts.steady_state = false;
    opts.update = true;
    index.set_options(opts);
    run_incremental_update_impl(index, SpfreshMode::OutOfPlaceUpdate)
}

/// Runs SPFresh steady-state multi-day trace replay (`SteadyStateSPFresh` / `StressTest`).
pub fn steady_state_update(index: &Arc<dyn SpannIndexOps>) -> SptagResult<SpfreshReport> {
    let opts = index.get_options();
    let days = opts.days;
    if days <= 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    let days_u = days as usize;
    let sw = StopW::new();

    let num_search_threads = opts.search_thread_num.max(1) as usize;
    let insert_threads = opts.insert_thread_num.max(1) as usize;

    let full_vector_set = load_full_vector_set_opt(&opts, num_search_threads)?;
    let query_set = load_spfresh_query_set(index.as_ref(), &opts)?;

    let initial_samples = index.get_num_samples().max(0);
    let mapping_cap = if opts.end_vector_num > 0 {
        (opts.end_vector_num as usize).max(initial_samples as usize)
    } else if let Some(vs) = &full_vector_set {
        (vs.count().max(initial_samples)) as usize
    } else {
        initial_samples as usize
    };

    let mut mapping: Vec<SizeType> = if !opts.update_mapping_prefix.is_empty()
        && Path::new(&opts.update_mapping_prefix).exists()
    {
        load_update_mapping(Path::new(&opts.update_mapping_prefix))?
    } else {
        (0..mapping_cap).map(|i| i as SizeType).collect()
    };

    let mut tracker = DynamicTruthTracker::new(
        opts.value_type,
        opts.dim,
        opts.dist_calc_method,
    );
    if let Some(vs) = &full_vector_set {
        let has_deletions = index.get_num_deleted() > 0;
        let seed_limit = (initial_samples as usize)
            .min(mapping.len())
            .min(vs.count() as usize);
        for (logical_id, &idx_vid) in mapping.iter().enumerate().take(seed_limit) {
            if idx_vid >= 0 && (!has_deletions || index.contain_sample(idx_vid)) {
                if let Some(bytes) = vs.get_vector(logical_id as SizeType) {
                    tracker.insert(idx_vid, bytes);
                }
            }
        }
    }

    index.force_compaction();
    index.get_db_stat();

    let initial_sweeps = if !opts.only_search_final_batch {
        run_stable_search_sweep(
            index.as_ref(),
            &query_set,
            full_vector_set.as_ref(),
            &opts.truth_path,
            &opts,
            (tracker.active_count() > 0).then_some(&tracker),
            opts.cal_truth,
            sw.get_elapsed_sec(),
        )?
    } else {
        Vec::new()
    };

    let mode = if opts.stress_test {
        SpfreshMode::StressTest
    } else {
        SpfreshMode::SteadyStateUpdate
    };

    let mut batches = Vec::with_capacity(days_u);

    for day in 0..days_u {
        let trace_path = PathBuf::from(format!("{}{}", opts.update_file_prefix, day));
        let (update_size, insert_set, delete_set) = if !opts.stress_test {
            load_update_trace(&trace_path)?
        } else {
            let (sz, ins) = load_update_trace_stress_test(&trace_path)?;
            (sz, ins, Vec::new())
        };
        let update_u = update_size.max(0) as usize;

        // Ensure `mapping` is large enough for any logical ID referenced by `insert_set` or `delete_set`.
        let max_logical = insert_set
            .iter()
            .chain(delete_set.iter())
            .copied()
            .max()
            .unwrap_or(0);
        if (max_logical as usize) >= mapping.len() {
            let old_len = mapping.len();
            let new_len = (max_logical as usize) + 1;
            mapping.extend((old_len..new_len).map(|i| i as SizeType));
        }

        let day_vectors: BasicVectorSet = if opts.load_all_vectors {
            full_vector_set
                .as_ref()
                .cloned()
                .ok_or(ErrorCode::LackOfInputs)?
        } else if let Some(vs) = &full_vector_set {
            vs.clone()
        } else {
            load_update_vectors(&opts, &insert_set, update_size)?
        };
        let indexed_by_logical = opts.load_all_vectors || full_vector_set.is_some();

        let day_sw = StopW::new();
        let next_ins = AtomicUsize::new(0);
        let next_del = AtomicUsize::new(0);
        let ins_lat_us: Vec<Mutex<f64>> = (0..update_u).map(|_| Mutex::new(0.0)).collect();
        let del_lat_us: Vec<Mutex<f64>> =
            (0..delete_set.len()).map(|_| Mutex::new(0.0)).collect();
        let new_vids: Vec<Mutex<Option<SizeType>>> =
            (0..update_u).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<ErrorCode>> = Mutex::new(None);
        let workers_done = AtomicBool::new(false);
        let during_searches: Mutex<Vec<SpfreshSearchMetrics>> = Mutex::new(Vec::new());

        let mapping_snapshot = mapping.clone();
        let worker_count = insert_threads.min(update_u.max(1));

        std::thread::scope(|s| {
            // Concurrent delete thread (steady-state non-stress mode)
            if !opts.stress_test && !delete_set.is_empty() {
                let del_ref = &delete_set;
                let map_ref = &mapping_snapshot;
                let del_lat_ref = &del_lat_us;
                let next_del_ref = &next_del;
                let qps_limit = opts.delete_qps;
                s.spawn(move || {
                    let per_op_sleep = if qps_limit > 0 && qps_limit < 1_000 {
                        Duration::from_micros((1_000_000 / (qps_limit as u64)).min(2_000))
                    } else {
                        Duration::ZERO
                    };
                    loop {
                        let di = next_del_ref.fetch_add(1, Ordering::Relaxed);
                        if di >= del_ref.len() {
                            break;
                        }
                        let logical_id = del_ref[di] as usize;
                        let target_vid = map_ref[logical_id];
                        let t0 = Instant::now();
                        let _ = index.delete_index_by_id(target_vid);
                        *del_lat_ref[di].lock().unwrap() =
                            t0.elapsed().as_secs_f64() * 1_000_000.0;
                        if !per_op_sleep.is_zero() {
                            std::thread::sleep(per_op_sleep);
                        }
                    }
                });
            }

            // Concurrent insert threads
            for _ in 0..worker_count {
                let ins_ref = &insert_set;
                let map_ref = &mapping_snapshot;
                let dv_ref = &day_vectors;
                let ins_lat_ref = &ins_lat_us;
                let new_vid_ref = &new_vids;
                let next_ins_ref = &next_ins;
                let err_ref = &first_err;
                let is_stress = opts.stress_test;

                s.spawn(move || loop {
                    let idx = next_ins_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= update_u {
                        break;
                    }
                    let logical_id = ins_ref[idx];
                    if is_stress {
                        let prev_vid = map_ref[logical_id as usize];
                        let _ = index.delete_index_by_id(prev_vid);
                    }
                    let row_idx = if indexed_by_logical {
                        logical_id
                    } else {
                        idx as SizeType
                    };
                    let Some(vec_bytes) = dv_ref.get_vector(row_idx) else {
                        let mut g = err_ref.lock().unwrap();
                        if g.is_none() {
                            *g = Some(ErrorCode::VectorNotFound);
                        }
                        break;
                    };
                    let t0 = Instant::now();
                    let res = index.add_index_with_vids(
                        vec_bytes,
                        1,
                        dv_ref.dimension(),
                        None,
                        false,
                        false,
                    );
                    let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
                    match res {
                        Ok(vids) => {
                            let assigned = vids.first().copied().unwrap_or(logical_id);
                            *new_vid_ref[idx].lock().unwrap() = Some(assigned);
                            *ins_lat_ref[idx].lock().unwrap() = us;
                        }
                        Err(e) => {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }

            // Concurrent search-during-update monitor
            if opts.search_during_update {
                let done_ref = &workers_done;
                let next_ins_ref = &next_ins;
                let during_ref = &during_searches;
                let query_ref = &query_set;
                let opts_ref = &opts;
                let sw_ref = &sw;
                let sampling = opts.sampling.max(1) as SizeType;
                let sample_size = (update_size / sampling).max(1);
                let mut next_sample_point = sample_size + update_size * (day as SizeType);

                s.spawn(move || loop {
                    if index.get_num_deleted() >= next_sample_point {
                        next_sample_point += sample_size;
                    }
                    if let Ok(m) = search_during_update(
                        index.as_ref(),
                        query_ref,
                        opts_ref,
                        sw_ref.get_elapsed_sec(),
                    ) {
                        during_ref.lock().unwrap().push(m);
                    }
                    if done_ref.load(Ordering::Acquire)
                        || next_ins_ref.load(Ordering::Relaxed) >= update_u
                    {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                });
            }
        });

        workers_done.store(true, Ordering::Release);

        if let Some(err) = *first_err.lock().unwrap() {
            return Err(err);
        }

        let send_sec = day_sw.get_elapsed_sec().max(1e-9);
        wait_until_all_finished(index.as_ref());
        let sync_sec = day_sw.get_elapsed_sec().max(1e-9);

        // Apply deletions & insertions to `mapping` and `tracker` for dynamic ground truth.
        if !opts.stress_test {
            for &del_logical in &delete_set {
                let old_vid = mapping[del_logical as usize];
                tracker.delete(old_vid);
            }
        }
        for idx in 0..update_u {
            let logical_id = insert_set[idx];
            if opts.stress_test {
                let prev_vid = mapping[logical_id as usize];
                tracker.delete(prev_vid);
            }
            let assigned = new_vids[idx]
                .lock()
                .unwrap()
                .unwrap_or(mapping[logical_id as usize]);
            mapping[logical_id as usize] = assigned;

            let row_idx = if indexed_by_logical {
                logical_id
            } else {
                idx as SizeType
            };
            if let Some(vec_bytes) = day_vectors.get_vector(row_idx) {
                tracker.insert(assigned, vec_bytes);
            }
        }

        index.get_db_stat();
        let checkpointed = try_checkpoint(index.as_ref(), &opts)?;

        if !opts.update_mapping_prefix.is_empty() {
            let save_map_path = PathBuf::from(format!("{}{}", opts.update_mapping_prefix, day));
            save_update_mapping(&save_map_path, &mapping)?;
        }

        let truth_file_name = if !opts.stress_test {
            format!("{}{}", opts.truth_file_prefix, day)
        } else {
            opts.truth_path.clone()
        };

        let post_batch_sweeps = if opts.only_search_final_batch && day + 1 != days_u {
            Vec::new()
        } else {
            index.stop_merge();
            let res = run_stable_search_sweep(
                index.as_ref(),
                &query_set,
                full_vector_set.as_ref(),
                &truth_file_name,
                &opts,
                (tracker.active_count() > 0).then_some(&tracker),
                opts.cal_truth,
                sw.get_elapsed_sec(),
            )?;
            index.open_merge();
            res
        };

        let ins_lats: Vec<f64> = ins_lat_us.iter().map(|m| *m.lock().unwrap()).collect();
        let del_summary = if !opts.stress_test && !delete_set.is_empty() {
            let dl: Vec<f64> = del_lat_us.iter().map(|m| *m.lock().unwrap()).collect();
            Some(PercentileSummary::from_f64_slice(&dl))
        } else {
            None
        };

        batches.push(SpfreshBatchReport {
            batch_index: day,
            inserted_count: update_u,
            deleted_count: if opts.stress_test { update_u } else { delete_set.len() },
            insert_latency_us: PercentileSummary::from_f64_slice(&ins_lats),
            delete_latency_us: del_summary,
            send_throughput_vps: (update_u as f64) / send_sec,
            sync_throughput_vps: (update_u as f64) / sync_sec,
            during_update_searches: during_searches.into_inner().unwrap(),
            post_batch_sweeps,
            checkpointed,
        });
    }

    Ok(SpfreshReport {
        mode,
        initial_sweeps,
        batches,
        final_active_vectors: tracker.active_count(),
    })
}

/// Runs SPFresh stress-test mode (`StressTest=true`, deleting and re-inserting active logical IDs).
pub fn stress_test(index: &Arc<dyn SpannIndexOps>) -> SptagResult<SpfreshReport> {
    let mut opts = index.get_options();
    opts.steady_state = true;
    opts.stress_test = true;
    opts.update = true;
    index.set_options(opts);
    steady_state_update(index)
}

/// Runs post-checkpoint recovery verification (`Recovery=true`) on an already-loaded `SpannIndexOps`.
pub fn recovery_on_index(index: &Arc<dyn SpannIndexOps>) -> SptagResult<SpfreshReport> {
    let mut opts = index.get_options();
    opts.recovery = true;
    index.set_options(opts.clone());

    match index.check() {
        Ok(()) | Err(ErrorCode::Undefined) => {}
        Err(e) => return Err(e),
    }
    index.force_compaction();
    index.get_db_stat();

    let sw = StopW::new();
    let num_threads = opts.search_thread_num.max(1) as usize;
    let full_vs = load_full_vector_set_opt(&opts, num_threads)?;
    let sweeps = if !opts.query_path.is_empty() && Path::new(&opts.query_path).exists() {
        let query_set = load_spfresh_query_set(index.as_ref(), &opts)?;
        run_stable_search_sweep(
            index.as_ref(),
            &query_set,
            full_vs.as_ref(),
            &opts.truth_path,
            &opts,
            None,
            opts.cal_truth,
            sw.get_elapsed_sec(),
        )?
    } else {
        Vec::new()
    };

    let live = (index.get_num_samples() - index.get_num_deleted()).max(0) as usize;
    Ok(SpfreshReport {
        mode: SpfreshMode::Recovery,
        initial_sweeps: sweeps,
        batches: Vec::new(),
        final_active_vectors: live,
    })
}

/// Recovers a checkpointed SPFresh index from `store_path` using a customizable folder loader.
pub fn recovery_with_loader<FLoad>(
    store_path: &Path,
    overrides: &[IniOverride],
    loader: FLoad,
) -> SptagResult<SpfreshReport>
where
    FLoad: FnOnce(&Path) -> SptagResult<Arc<dyn SpannIndexOps>>,
{
    let index = loader(store_path)?;
    for ov in overrides {
        let sec = if ov.section.is_empty() {
            None
        } else {
            Some(ov.section.as_str())
        };
        index.set_parameter(&ov.key, &ov.value, sec)?;
    }
    let _ = index.set_parameter("Recovery", "true", Some("BuildSSDIndex"));
    recovery_on_index(&index)
}

/// Recovers a checkpointed SPFresh index from `store_path`.
pub fn recovery(store_path: &Path) -> SptagResult<SpfreshReport> {
    recovery_with_loader(store_path, &[], load_spann_from_folder)
}

/// Dispatches `UpdateTest` across `Recovery`, `StressTest`, `SteadyStateUpdate`, `OutOfPlaceUpdate`,
/// and `InPlaceUpdate` based on `index.get_options()`.
pub fn update_test_on_index(index: &Arc<dyn SpannIndexOps>) -> SptagResult<SpfreshReport> {
    let opts = index.get_options();
    if opts.recovery && !opts.steady_state && !opts.stress_test && opts.step <= 0 {
        recovery_on_index(index)
    } else if opts.stress_test {
        stress_test(index)
    } else if opts.steady_state {
        steady_state_update(index)
    } else if opts.out_of_place && !opts.in_place {
        out_of_place_update(index)
    } else {
        in_place_update(index)
    }
}

/// Loads a SPANN/SPFresh index from `store_path`, applies `overrides` both before and after
/// `load_from_folder` (so recovery/WAL flags take effect during storage load), and runs `UpdateTest`.
pub fn update_test_with_overrides(
    store_path: &Path,
    overrides: &[IniOverride],
) -> SptagResult<SpfreshReport> {
    let raw_overrides: Vec<(Option<&str>, &str, &str)> = overrides
        .iter()
        .map(|ov| {
            let sec = if ov.section.is_empty() {
                None
            } else {
                Some(ov.section.as_str())
            };
            (sec, ov.key.as_str(), ov.value.as_str())
        })
        .collect();
    let index = load_spann_from_folder_with_params(store_path, &raw_overrides)?;
    update_test_on_index(&index)
}

/// Port of `SPTAG::SSDServing::SPFresh::UpdateTest(storePath)`.
pub fn update_test(store_path: &Path) -> SptagResult<SpfreshReport> {
    update_test_with_overrides(store_path, &[])
}

#[derive(Debug, Parser)]
#[command(name = "spfresh", about = "Run SPFresh dynamic update & steady-state harness")]
struct SpfreshCliArgs {
    #[arg(short = 'x', long = "index", required = false)]
    store_flag: Option<PathBuf>,

    #[arg(value_name = "STORE_PATH", required = false)]
    positional_store: Option<PathBuf>,
}

/// Parses CLI arguments (`spfresh <store_path> [Section.Key=Value ...]`) into `(store_path, overrides)`.
pub fn parse_cli_args<I, S>(args: I) -> SptagResult<(PathBuf, Vec<IniOverride>)>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let (norm_args, overrides) = preprocess_sptag_args(args, &[], &[]);
    let parsed =
        SpfreshCliArgs::try_parse_from(norm_args).map_err(|_| ErrorCode::FailedParseValue)?;
    let path = parsed
        .store_flag
        .or(parsed.positional_store)
        .ok_or(ErrorCode::LackOfInputs)?;
    Ok((path, overrides))
}

/// Entrypoint for `spfresh` CLI binary.
pub fn run_cli<I, S>(args: I) -> SptagResult<SpfreshReport>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let (store_path, overrides) = parse_cli_args(args)?;
    update_test_with_overrides(&store_path, &overrides)
}
