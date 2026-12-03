//! Port of `AnnService/src/SSDServing/main.cpp`, `inc/SSDServing/main.h`,
//! `inc/SSDServing/Utils.h`, and `inc/SSDServing/SSDIndex.h` (`ssd_serving`).
//!
//! Provides `boot_program`, `search`, `search_sequential`, `output_result`, `StopW`,
//! 16-layer `SearchStats` aggregation, multi-pass `SearchInternalResultNum` sweeps,
//! exact rerank, `GenerateTruth`, and `recall_analysis` (`debug_search_disk_index`).

use crate::Helper::arguments_parser::{
    apply_overrides_to_ini, compute_raw_bytes_distance, generate_truth_any, preprocess_sptag_args,
    write_binary_query_results, IniOverride, PercentileSummary, SplitMix64,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use crate::Core::{
    add_point_to_query_result, create_vector_reader, sort_query_result, str_utils, BasicVectorSet,
    DistCalcMethod, ErrorCode, IniReader, QueryResult, ReaderOptions, SizeType, SptagResult,
    StringConvert, TruthFileType, TruthSet, VectorFileType, VectorValueType,
};
use crate::Quantizer::load_quantizer_from_file;
use crate::Core::SPANN::{
    create_spann_instance, load_spann_from_folder, Options, SearchStats, SpannIndexOps,
    SEARCH_LATENCY_BREAKDOWN_LAYERS,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const SEC_BASE: &str = "Base";
pub const SEC_SELECT_HEAD: &str = "SelectHead";
pub const SEC_BUILD_HEAD: &str = "BuildHead";
pub const SEC_BUILD_SSD_INDEX: &str = "BuildSSDIndex";
pub const SEC_SEARCH_SSD_INDEX: &str = "SearchSSDIndex";

pub type ConfigMap = BTreeMap<String, BTreeMap<String, String>>;

/// Millisecond interval helper matching `SSDServing::Utils::getMsInterval`.
#[inline]
pub fn get_ms_interval(start: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64() * 1000.0
}

/// Second interval helper matching `SSDServing::Utils::getSecInterval`.
#[inline]
pub fn get_sec_interval(start: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64()
}

/// Minute interval helper matching `SSDServing::Utils::getMinInterval`.
#[inline]
pub fn get_min_interval(start: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64() / 60.0
}

/// Stopwatch helper matching `SPTAG::SSDServing::Utils::StopW`.
#[derive(Debug, Clone)]
pub struct StopW {
    time_begin: Instant,
}

impl Default for StopW {
    fn default() -> Self {
        Self::new()
    }
}

impl StopW {
    pub fn new() -> Self {
        Self {
            time_begin: Instant::now(),
        }
    }

    pub fn get_elapsed_ms(&self) -> f64 {
        get_ms_interval(self.time_begin, Instant::now())
    }

    pub fn get_elapsed_sec(&self) -> f64 {
        get_sec_interval(self.time_begin, Instant::now())
    }

    pub fn get_elapsed_min(&self) -> f64 {
        get_min_interval(self.time_begin, Instant::now())
    }

    pub fn reset(&mut self) {
        self.time_begin = Instant::now();
    }
}

/// Per-layer latency & count summary for one active SPANN disk layer (`0..16`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerBreakdownSummary {
    pub layer: usize,
    pub posting_read_ms: PercentileSummary,
    pub version_map_ms: PercentileSummary,
    pub comp_ms: PercentileSummary,
    pub setup_ms: PercentileSummary,
    pub total_ms: PercentileSummary,
    pub posting_count: PercentileSummary,
    pub list_elements_count: PercentileSummary,
    pub version_check_count: PercentileSummary,
    pub disk_access_count: PercentileSummary,
}

/// Aggregated `SearchStats` distribution across all queries in a pass/sweep.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AggregatedSearchStatsSummary {
    pub ex_elements_count: PercentileSummary,
    pub head_latency_ms: PercentileSummary,
    pub setup_latency_ms: PercentileSummary,
    pub comp_latency_ms: PercentileSummary,
    pub disk_read_latency_ms: PercentileSummary,
    pub version_map_latency_ms: PercentileSummary,
    pub ex_latency_ms: PercentileSummary,
    pub total_search_latency_ms: PercentileSummary,
    pub disk_access_count: PercentileSummary,
    pub disk_io_count: PercentileSummary,
    pub layers: Vec<LayerBreakdownSummary>,
}

/// Resets a slice of `SearchStats` (including all 16 breakdown layers) matching `ResetStats`.
pub fn reset_stats_slice(total_stats: &mut [SearchStats]) {
    for st in total_stats {
        st.total_list_elements_count = 0;
        st.ex_latency = 0.0;
        st.total_search_latency = 0.0;
        st.total_latency = 0.0;
        st.disk_access_count = 0;
        st.disk_io_count = 0;
        st.comp_latency = 0.0;
        st.disk_read_latency = 0.0;
        st.version_map_latency = 0.0;
        st.ex_set_up_latency = 0.0;
        st.reset_breakdown();
    }
}

/// Accumulates `added_stats` into `total_stats` (including all 16 breakdown layers) matching `AddStats`.
pub fn add_stats_slice(total_stats: &mut [SearchStats], added_stats: &[SearchStats]) {
    let n = total_stats.len().min(added_stats.len());
    for i in 0..n {
        let dst = &mut total_stats[i];
        let src = &added_stats[i];
        dst.total_list_elements_count += src.total_list_elements_count;
        dst.ex_latency += src.ex_latency;
        dst.total_search_latency += src.total_search_latency;
        dst.total_latency += src.total_latency;
        dst.disk_access_count += src.disk_access_count;
        dst.disk_io_count += src.disk_io_count;
        dst.comp_latency += src.comp_latency;
        dst.disk_read_latency += src.disk_read_latency;
        dst.version_map_latency += src.version_map_latency;
        dst.ex_set_up_latency += src.ex_set_up_latency;

        for layer in 0..SEARCH_LATENCY_BREAKDOWN_LAYERS {
            dst.layer_setup_latency[layer] += src.layer_setup_latency[layer];
            dst.layer_posting_read_latency[layer] += src.layer_posting_read_latency[layer];
            dst.layer_comp_latency[layer] += src.layer_comp_latency[layer];
            dst.layer_version_map_latency[layer] += src.layer_version_map_latency[layer];
            dst.layer_total_latency[layer] += src.layer_total_latency[layer];
            dst.layer_posting_count[layer] += src.layer_posting_count[layer];
            dst.layer_list_elements_count[layer] += src.layer_list_elements_count[layer];
            dst.layer_version_check_count[layer] += src.layer_version_check_count[layer];
            dst.layer_disk_access_count[layer] += src.layer_disk_access_count[layer];
        }
    }
}

/// Averages `total_stats` over `avg_stats_num` runs (including all 16 breakdown layers) matching `AvgStats`.
pub fn avg_stats_slice(total_stats: &mut [SearchStats], avg_stats_num: usize) {
    if avg_stats_num <= 1 {
        return;
    }
    let denom_i = avg_stats_num as i32;
    let denom_f = avg_stats_num as f64;
    for dst in total_stats {
        dst.total_list_elements_count /= denom_i;
        dst.ex_latency /= denom_f;
        dst.total_search_latency /= denom_f;
        dst.total_latency /= denom_f;
        dst.disk_access_count /= denom_i;
        dst.disk_io_count /= denom_i;
        dst.comp_latency /= denom_f;
        dst.disk_read_latency /= denom_f;
        dst.version_map_latency /= denom_f;
        dst.ex_set_up_latency /= denom_f;

        for layer in 0..SEARCH_LATENCY_BREAKDOWN_LAYERS {
            dst.layer_setup_latency[layer] /= denom_f;
            dst.layer_posting_read_latency[layer] /= denom_f;
            dst.layer_comp_latency[layer] /= denom_f;
            dst.layer_version_map_latency[layer] /= denom_f;
            dst.layer_total_latency[layer] /= denom_f;
            dst.layer_posting_count[layer] /= denom_i;
            dst.layer_list_elements_count[layer] /= denom_i;
            dst.layer_version_check_count[layer] /= denom_i;
            dst.layer_disk_access_count[layer] /= denom_i;
        }
    }
}

/// Summarizes a slice of `SearchStats` including active 16-layer latency & count breakdowns.
pub fn summarize_search_stats(stats: &[SearchStats]) -> AggregatedSearchStatsSummary {
    let collect_f64 = |f: fn(&SearchStats) -> f64| -> PercentileSummary {
        let vals: Vec<f64> = stats.iter().map(f).collect();
        PercentileSummary::from_f64_slice(&vals)
    };

    let mut layers = Vec::new();
    for layer in 0..SEARCH_LATENCY_BREAKDOWN_LAYERS {
        let active = stats.iter().any(|ss| {
            ss.layer_posting_count[layer] > 0
                || ss.layer_list_elements_count[layer] > 0
                || ss.layer_version_check_count[layer] > 0
                || ss.layer_disk_access_count[layer] > 0
                || ss.layer_total_latency[layer] > 0.0
                || ss.layer_posting_read_latency[layer] > 0.0
        });
        if !active {
            continue;
        }

        let posting_read: Vec<f64> = stats
            .iter()
            .map(|s| s.layer_posting_read_latency[layer])
            .collect();
        let version_map: Vec<f64> = stats
            .iter()
            .map(|s| s.layer_version_map_latency[layer])
            .collect();
        let comp: Vec<f64> = stats.iter().map(|s| s.layer_comp_latency[layer]).collect();
        let setup: Vec<f64> = stats.iter().map(|s| s.layer_setup_latency[layer]).collect();
        let total: Vec<f64> = stats.iter().map(|s| s.layer_total_latency[layer]).collect();
        let p_cnt: Vec<f64> = stats
            .iter()
            .map(|s| s.layer_posting_count[layer] as f64)
            .collect();
        let l_cnt: Vec<f64> = stats
            .iter()
            .map(|s| s.layer_list_elements_count[layer] as f64)
            .collect();
        let v_cnt: Vec<f64> = stats
            .iter()
            .map(|s| s.layer_version_check_count[layer] as f64)
            .collect();
        let d_cnt: Vec<f64> = stats
            .iter()
            .map(|s| s.layer_disk_access_count[layer] as f64)
            .collect();

        layers.push(LayerBreakdownSummary {
            layer,
            posting_read_ms: PercentileSummary::from_f64_slice(&posting_read),
            version_map_ms: PercentileSummary::from_f64_slice(&version_map),
            comp_ms: PercentileSummary::from_f64_slice(&comp),
            setup_ms: PercentileSummary::from_f64_slice(&setup),
            total_ms: PercentileSummary::from_f64_slice(&total),
            posting_count: PercentileSummary::from_f64_slice(&p_cnt),
            list_elements_count: PercentileSummary::from_f64_slice(&l_cnt),
            version_check_count: PercentileSummary::from_f64_slice(&v_cnt),
            disk_access_count: PercentileSummary::from_f64_slice(&d_cnt),
        });
    }

    AggregatedSearchStatsSummary {
        ex_elements_count: collect_f64(|s| s.total_list_elements_count as f64),
        head_latency_ms: collect_f64(|s| (s.total_search_latency - s.ex_latency).max(0.0)),
        setup_latency_ms: collect_f64(|s| s.ex_set_up_latency),
        comp_latency_ms: collect_f64(|s| s.comp_latency),
        disk_read_latency_ms: collect_f64(|s| s.disk_read_latency),
        version_map_latency_ms: collect_f64(|s| s.version_map_latency),
        ex_latency_ms: collect_f64(|s| s.ex_latency),
        total_search_latency_ms: collect_f64(|s| s.total_search_latency),
        disk_access_count: collect_f64(|s| s.disk_access_count as f64),
        disk_io_count: collect_f64(|s| s.disk_io_count as f64),
        layers,
    }
}

/// Diagnostic breakdown produced when `Options::recall_analysis` is enabled (`SSDIndex.h:358-578`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecallAnalysisReport {
    pub sample_size: usize,
    pub query_head_recall: f32,
    pub bf_top_postings_truth_recall: f32,
    pub shorter_than_selected_heads_pct: f32,
    pub longer_than_selected_heads_pct: f32,
    pub no_shorter_in_selected_heads_pct: f32,
    pub exists_shorter_in_selected_heads_pct: f32,
    pub rng_ann_not_found_loss_pct: f32,
    pub posting_cut_loss_pct: f32,
    pub rng_rule_loss_pct: f32,
}

/// Metrics for a single `SearchInternalResultNum` sweep point in `ssd_serving::search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsdSweepPassReport {
    pub internal_result_num: usize,
    pub num_queries: usize,
    pub qps: f64,
    pub recall_at_k: f32,
    pub mrr_at_k: f32,
    pub stats_summary: AggregatedSearchStatsSummary,
}

/// Complete report returned by `ssd_serving::search`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SsdSearchReport {
    pub warmup_executed: bool,
    pub warmup_queries: usize,
    pub num_queries: usize,
    pub result_num: usize,
    pub sweeps: Vec<SsdSweepPassReport>,
    pub recall_analysis: Option<RecallAnalysisReport>,
    pub output_file: Option<PathBuf>,
}

/// Complete report returned by `ssd_serving::boot_program`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SsdServingReport {
    pub built_index: bool,
    pub loaded_index: bool,
    pub generated_truth: bool,
    pub search_report: Option<SsdSearchReport>,
}

/// Writes binary search results matching `SPTAG::SSDServing::ssd_index::OutputResult`.
pub fn output_result(
    output: &Path,
    results: &[QueryResult],
    result_num: usize,
) -> SptagResult<()> {
    if output.as_os_str().is_empty() {
        return Ok(());
    }
    write_binary_query_results(output, results, result_num)
}

fn prepare_query_target_with_quantizer(
    qr: &mut QueryResult,
    quantizer: Option<&Arc<dyn crate::Core::IQuantizer>>,
) {
    qr.reset();
    if let Some(q) = quantizer {
        let adc = q.get_enable_adc();
        let buf_len = if adc {
            q.quantize_size()
        } else {
            q.num_subvectors().max(1) as usize
        };
        let mut qbuf = vec![0u8; buf_len];
        q.quantize_vector(&qr.target, &mut qbuf, adc);
        qr.quantized_target = Some(qbuf);
    } else {
        qr.quantized_target = None;
    }
}

/// Multi-threaded query dispatcher matching `SSDIndex::SearchSequential`.
/// Returns actual QPS (`num_queries / elapsed_sec`).
pub fn search_sequential(
    index: &dyn SpannIndexOps,
    num_threads: usize,
    results: &mut [QueryResult],
    stats: &mut [SearchStats],
    max_query_count: usize,
    internal_result_num: usize,
) -> SptagResult<f64> {
    let num_queries = results
        .len()
        .min(stats.len())
        .min(max_query_count);
    if num_queries == 0 {
        return Ok(0.0);
    }

    if internal_result_num > 0 {
        let _ = index.set_parameter(
            "SearchInternalResultNum",
            &internal_result_num.to_string(),
            Some(SEC_BUILD_SSD_INDEX),
        );
    }

    let worker_count = num_threads.max(1).min(num_queries);
    let queries_sent = AtomicUsize::new(0);
    let res_slots: Vec<Mutex<QueryResult>> = results[..num_queries]
        .iter()
        .cloned()
        .map(Mutex::new)
        .collect();
    let stat_slots: Vec<Mutex<SearchStats>> = stats[..num_queries]
        .iter()
        .cloned()
        .map(Mutex::new)
        .collect();
    let first_err: Mutex<Option<ErrorCode>> = Mutex::new(None);

    let sw = StopW::new();

    std::thread::scope(|s| {
        for tid in 0..worker_count {
            let res_ref = &res_slots;
            let stat_ref = &stat_slots;
            let sent_ref = &queries_sent;
            let err_ref = &first_err;
            s.spawn(move || loop {
                let qid = sent_ref.fetch_add(1, Ordering::Relaxed);
                if qid >= num_queries {
                    break;
                }
                let mut qr = res_ref[qid].lock().unwrap().clone();
                let mut st = SearchStats {
                    thread_id: tid as i32,
                    search_request_time: Some(Instant::now()),
                    ..SearchStats::default()
                };
                let t0 = Instant::now();
                let status = index.search_with_stats(&mut qr, Some(&mut st), false);
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if st.total_search_latency <= 0.0 {
                    st.total_search_latency = wall_ms;
                }
                if st.total_latency <= 0.0 {
                    st.total_latency = st.total_search_latency;
                }

                match status {
                    Ok(()) => {
                        *res_ref[qid].lock().unwrap() = qr;
                        *stat_ref[qid].lock().unwrap() = st;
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
    });

    if let Some(err) = *first_err.lock().unwrap() {
        return Err(err);
    }

    let sending_cost = sw.get_elapsed_sec().max(1e-9);
    let qps = (num_queries as f64) / sending_cost;

    for i in 0..num_queries {
        let mut qr = res_slots[i].lock().unwrap().clone();
        qr.quantized_target = None;
        results[i] = qr;
        stats[i] = stat_slots[i].lock().unwrap().clone();
    }

    tracing::info!(
        "Finish sending in {:.3} seconds, actualQPS is {:.2}, query count {}.",
        sending_cost,
        qps,
        num_queries
    );

    Ok(qps)
}

#[allow(clippy::too_many_arguments)]
fn run_recall_analysis(
    index: &dyn SpannIndexOps,
    query_set: &BasicVectorSet,
    vector_set: Option<&BasicVectorSet>,
    results: &[QueryResult],
    truth: &[BTreeSet<SizeType>],
    num_queries: usize,
    k: usize,
    truth_k: usize,
    internal_result_num: usize,
    opts: &Options,
) -> SptagResult<Option<RecallAnalysisReport>> {
    let Some(head_index) = index.memory_index() else {
        return Ok(None);
    };
    if num_queries == 0 || truth.is_empty() || head_index.get_num_samples() <= 0 {
        return Ok(None);
    }

    let sample_size = num_queries.min(100);
    let head_samples = head_index.get_num_samples();
    let sample_k = (head_samples as usize).min(1000);
    let sample_eps = 1e-6_f32;

    let mut rng = SplitMix64::new(0x5350_414E_4E5F_5241);
    let samples: Vec<usize> = (0..sample_size)
        .map(|_| rng.gen_usize(num_queries))
        .collect();

    let mut head_acc = 0.0_f32;
    let mut truth_acc = 0.0_f32;
    let mut shorter = 0.0_f32;
    let mut longer = 0.0_f32;
    let mut build_near_query_heads = 0.0_f32;
    let mut build_ann_not_found = 0.0_f32;
    let mut build_rng_rule = 0.0_f32;
    let mut build_posting_cut = 0.0_f32;

    for &q_sample in &samples {
        let Some(q_bytes) = query_set.get_vector(q_sample as SizeType) else {
            continue;
        };

        let mut query_ann_heads = QueryResult::new(q_bytes, k.max(internal_result_num), false);
        head_index.search_index(&mut query_ann_heads, false)?;
        let query_ann_longest_dist = query_ann_heads
            .results
            .get(internal_result_num.saturating_sub(1))
            .map(|r| r.dist)
            .unwrap_or(f32::MAX);

        let mut query_bf_heads = QueryResult::new(q_bytes, sample_k.max(internal_result_num), false);
        for y in 0..head_samples {
            if let Some(h_bytes) = head_index.get_sample_bytes(y) {
                let d = head_index.compute_distance(q_bytes, &h_bytes);
                add_point_to_query_result(&mut query_bf_heads, y, d);
            }
        }
        sort_query_result(&mut query_bf_heads);

        let mut visited = vec![false; internal_result_num];
        for y in 0..internal_result_num.min(query_bf_heads.results.len()) {
            for (z, vis) in visited
                .iter_mut()
                .enumerate()
                .take(internal_result_num.min(query_ann_heads.results.len()))
            {
                if *vis {
                    continue;
                }
                if (query_ann_heads.results[z].dist - query_bf_heads.results[y].dist).abs()
                    < sample_eps
                {
                    head_acc += 1.0;
                    *vis = true;
                    break;
                }
            }
        }

        let mut truth_rem = truth[q_sample].clone();
        let mut tmp_found: BTreeMap<SizeType, BTreeSet<SizeType>> = BTreeMap::new();
        let _ = index.debug_search_disk_index(
            &mut query_bf_heads,
            internal_result_num as i32,
            sample_k as i32,
            None,
            Some(&truth_rem),
            Some(&mut tmp_found),
        );

        for z in 0..k.min(query_bf_heads.results.len()) {
            if truth_rem.contains(&query_bf_heads.results[z].vid) {
                truth_acc += 1.0;
            }
        }

        for z in 0..k.min(results[q_sample].results.len()) {
            truth_rem.remove(&results[q_sample].results[z].vid);
        }

        for (head_id, vids_in_posting) in &tmp_found {
            let Some(head_vec) = head_index.get_sample_bytes(*head_id) else {
                continue;
            };
            let q2truth_posting = head_index.compute_distance(q_bytes, &head_vec);

            for &vid in vids_in_posting {
                if !truth_rem.contains(&vid) {
                    continue;
                }
                if q2truth_posting < query_ann_longest_dist {
                    shorter += 1.0;
                } else {
                    longer += 1.0;
                    let Some(vs) = vector_set else {
                        continue;
                    };
                    let Some(v_bytes) = vs.get_vector(vid) else {
                        continue;
                    };
                    let v2vhead = head_index.compute_distance(v_bytes, &head_vec);
                    let mut near_query_selected_heads = BTreeSet::new();
                    for z in 0..internal_result_num.min(query_ann_heads.results.len()) {
                        let cand_hid = query_ann_heads.results[z].vid;
                        if cand_hid < 0 {
                            break;
                        }
                        if let Some(cand_hvec) = head_index.get_sample_bytes(cand_hid) {
                            let v2qhead = head_index.compute_distance(v_bytes, &cand_hvec);
                            if v2qhead < v2vhead {
                                near_query_selected_heads.insert(cand_hid);
                            }
                        }
                    }
                    if near_query_selected_heads.is_empty() {
                        continue;
                    }
                    build_near_query_heads += 1.0;

                    let debug_irn = opts.debug_build_internal_result_num.max(1) as usize;
                    let mut ann_truth_head = QueryResult::new(v_bytes, debug_irn, false);
                    head_index.search_index(&mut ann_truth_head, false)?;

                    let found_ann = ann_truth_head
                        .results
                        .iter()
                        .any(|r| near_query_selected_heads.contains(&r.vid));
                    if !found_ann {
                        build_ann_not_found += 1.0;
                        continue;
                    }

                    let mut replicas: Vec<SizeType> = Vec::new();
                    let rep_cap = opts.replica_count.max(1) as usize;
                    for item in &ann_truth_head.results {
                        if replicas.len() >= rep_cap || item.vid < 0 {
                            break;
                        }
                        let Some(cand_sample) = head_index.get_sample_bytes(item.vid) else {
                            continue;
                        };
                        let mut good = true;
                        for &r_hid in &replicas {
                            if let Some(r_sample) = head_index.get_sample_bytes(r_hid) {
                                if opts.rng_factor
                                    * head_index.compute_distance(&r_sample, &cand_sample)
                                    < item.dist
                                {
                                    good = false;
                                    break;
                                }
                            }
                        }
                        if good {
                            replicas.push(item.vid);
                        }
                    }

                    let in_replicas = near_query_selected_heads
                        .iter()
                        .any(|hid| replicas.contains(hid));
                    if in_replicas {
                        build_posting_cut += 1.0;
                    } else {
                        build_rng_rule += 1.0;
                    }
                }
            }
        }
    }

    let lost = (shorter + longer).max(1e-9);
    let pct_scale = if shorter + longer > 0.0 {
        100.0 / lost
    } else {
        0.0
    };

    Ok(Some(RecallAnalysisReport {
        sample_size,
        query_head_recall: head_acc
            / (sample_size.max(1) as f32)
            / (internal_result_num.max(1) as f32),
        bf_top_postings_truth_recall: truth_acc
            / (sample_size.max(1) as f32)
            / (truth_k.max(1) as f32),
        shorter_than_selected_heads_pct: shorter * pct_scale,
        longer_than_selected_heads_pct: longer * pct_scale,
        no_shorter_in_selected_heads_pct: (longer - build_near_query_heads) * pct_scale,
        exists_shorter_in_selected_heads_pct: build_near_query_heads * pct_scale,
        rng_ann_not_found_loss_pct: build_ann_not_found * pct_scale,
        posting_cut_loss_pct: build_posting_cut * pct_scale,
        rng_rule_loss_pct: build_rng_rule * pct_scale,
    }))
}

/// Executes the full `SSDServing::SSDIndex::Search` pipeline on `index`:
/// warmup pass, multi-pass `SearchSequential` across `SearchInternalResultNum` sweeps,
/// 16-layer `SearchStats` aggregation, optional rerank, ground-truth recall/MRR evaluation,
/// binary search result output, and optional `recall_analysis`.
pub fn search(index: &dyn SpannIndexOps) -> SptagResult<SsdSearchReport> {
    let opts = index.get_options();
    let quantizer = index.get_quantizer();
    if quantizer.is_some() {
        index.set_quantizer_adc(opts.enable_adc);
    }

    if opts.rerank > 0 && quantizer.is_some() {
        return Err(ErrorCode::Fail);
    }

    let num_threads = opts.search_thread_num.max(1) as usize;
    let base_internal_result_num = opts.search_internal_result_num.max(1) as usize;
    let orig_k = opts.result_num.max(1) as usize;
    let mut final_k = orig_k;
    let truth_k = if opts.truth_result_num <= 0 {
        if opts.rerank > 0 {
            (opts.rerank as usize).min(orig_k).max(1)
        } else {
            orig_k
        }
    } else {
        opts.truth_result_num as usize
    };
    let query_limit = if opts.query_count_limit <= 0 {
        0usize
    } else {
        opts.query_count_limit as usize
    };

    let (query_value_type, query_dim) = if let Some(q) = &quantizer {
        (q.reconstruct_type(), q.reconstruct_dim())
    } else {
        (opts.value_type, opts.dim)
    };

    // 1. Optional warmup pass
    let mut warmup_executed = false;
    let mut warmup_queries = 0usize;
    if !opts.warmup_path.is_empty() {
        let warmup_type = if opts.warmup_type == VectorFileType::Undefined {
            if opts.query_type == VectorFileType::Undefined {
                opts.vector_type
            } else {
                opts.query_type
            }
        } else {
            opts.warmup_type
        };
        let wu_reader_opts =
            ReaderOptions::new(query_value_type, query_dim, warmup_type)
                .with_delimiter(opts.warmup_delimiter.clone())
                .with_threads(num_threads as u32);
        let mut wu_reader = create_vector_reader(wu_reader_opts)?;
        wu_reader.load_file(&opts.warmup_path)?;
        let wu_set = wu_reader.get_all_vectors()?;
        warmup_queries = (wu_set.count().max(0) as usize).min(query_limit);

        let mut wu_results: Vec<QueryResult> = (0..warmup_queries)
            .map(|i| {
                let mut qr = QueryResult::new(
                    wu_set.get_vector(i as SizeType).unwrap_or(&[]),
                    orig_k.max(base_internal_result_num),
                    false,
                );
                prepare_query_target_with_quantizer(&mut qr, quantizer.as_ref());
                qr
            })
            .collect();
        let mut wu_stats = vec![SearchStats::default(); warmup_queries];
        search_sequential(
            index,
            num_threads,
            &mut wu_results,
            &mut wu_stats,
            query_limit,
            base_internal_result_num,
        )?;
        warmup_executed = true;
    }

    // 2. Load query set
    let eff_query_type = if opts.query_type == VectorFileType::Undefined {
        opts.vector_type
    } else {
        opts.query_type
    };
    let q_reader_opts = ReaderOptions::new(query_value_type, query_dim, eff_query_type)
        .with_delimiter(opts.query_delimiter.clone())
        .with_threads(num_threads as u32);
    let mut q_reader = create_vector_reader(q_reader_opts)?;
    q_reader.load_file(&opts.query_path)?;
    let query_set = q_reader.get_all_vectors()?;
    let num_queries = (query_set.count().max(0) as usize).min(query_limit);

    // 3. Load optional base vectors (used for rerank, distance-tie tolerance, and recall analysis)
    let vector_set: Option<BasicVectorSet> =
        if !opts.vector_path.is_empty() && Path::new(&opts.vector_path).exists() {
            let v_reader_opts =
                ReaderOptions::new(opts.value_type, opts.dim, opts.vector_type)
                    .with_delimiter(opts.vector_delimiter.clone())
                    .with_threads(num_threads as u32);
            if let Ok(mut v_reader) = create_vector_reader(v_reader_opts) {
                if v_reader.load_file(&opts.vector_path).is_ok() {
                    if let Ok(mut vs) = v_reader.get_all_vectors() {
                        if opts.dist_calc_method == DistCalcMethod::Cosine && quantizer.is_none() {
                            vs.normalize(num_threads);
                        }
                        Some(vs)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

    // 4. Load optional ground truth
    let truth_sets: Option<Vec<BTreeSet<SizeType>>> = if !opts.truth_path.is_empty() {
        let eff_truth_type = if opts.truth_type == TruthFileType::Undefined {
            if opts.truth_path.to_ascii_lowercase().contains("bin") {
                TruthFileType::DEFAULT
            } else {
                TruthFileType::TXT
            }
        } else {
            opts.truth_type
        };
        let ts = TruthSet::load_from_file(
            Path::new(&opts.truth_path),
            eff_truth_type,
            num_queries,
            truth_k,
        )?;
        Some(ts.to_sets(truth_k))
    } else {
        None
    };

    // 5. Build `SearchInternalResultNum` sweep schedule
    let sweep_irns: Vec<usize> = if opts.max_internal_result_num != -1
        && opts.min_internal_result_num > 0
        && opts.step_internal_result_num > 0
        && opts.min_internal_result_num <= opts.max_internal_result_num
    {
        (opts.min_internal_result_num..=opts.max_internal_result_num)
            .step_by(opts.step_internal_result_num as usize)
            .map(|v| v as usize)
            .collect()
    } else {
        vec![base_internal_result_num]
    };

    let search_times = opts.search_times.max(1) as usize;
    let mut sweeps = Vec::with_capacity(sweep_irns.len());
    let mut final_results: Vec<QueryResult> = Vec::new();
    let mut final_irn = base_internal_result_num;

    for iter_irn in sweep_irns {
        final_irn = iter_irn;
        let res_cap = orig_k.max(iter_irn);
        let mut results: Vec<QueryResult> = (0..num_queries)
            .map(|i| {
                QueryResult::new(
                    query_set.get_vector(i as SizeType).unwrap_or(&[]),
                    res_cap,
                    false,
                )
            })
            .collect();
        let mut pass_stats = vec![SearchStats::default(); num_queries];
        let mut total_stats = vec![SearchStats::default(); num_queries];
        reset_stats_slice(&mut total_stats);

        let mut qps_acc = 0.0_f64;
        for _ in 0..search_times {
            for qr in &mut results {
                prepare_query_target_with_quantizer(qr, quantizer.as_ref());
            }
            reset_stats_slice(&mut pass_stats);
            qps_acc += search_sequential(
                index,
                num_threads,
                &mut results,
                &mut pass_stats,
                num_queries,
                iter_irn,
            )?;
            add_stats_slice(&mut total_stats, &pass_stats);
        }
        avg_stats_slice(&mut total_stats, search_times);
        let avg_qps = qps_acc / (search_times as f64);

        let mut eff_k = orig_k;
        if opts.rerank > 0 {
            if let Some(vs) = &vector_set {
                let cand_limit = orig_k.min(res_cap);
                for (qi, qr) in results.iter_mut().enumerate() {
                    let Some(qv) = query_set.get_vector(qi as SizeType) else {
                        continue;
                    };
                    for slot in qr.results.iter_mut().take(cand_limit) {
                        if slot.vid < 0 {
                            continue;
                        }
                        if let Some(dv) = vs.get_vector(slot.vid) {
                            slot.dist = compute_raw_bytes_distance(
                                qv,
                                dv,
                                query_set.value_type(),
                                query_set.dimension(),
                                opts.dist_calc_method,
                            );
                        }
                    }
                    qr.results[..cand_limit].sort_by(|a, b| {
                        a.dist
                            .total_cmp(&b.dist)
                            .then_with(|| a.vid.cmp(&b.vid))
                    });
                }
                eff_k = (opts.rerank as usize).min(cand_limit).max(1);
            }
        }

        let (recall_at_k, mrr_at_k) = if let Some(ts) = &truth_sets {
            let tie_vs = vector_set.as_ref().filter(|vs| {
                vs.value_type() == query_set.value_type()
                    && vs.dimension() == query_set.dimension()
            });
            let rstats = TruthSet::calculate_recall_stats(
                &results,
                ts,
                eff_k,
                Some(&query_set),
                tie_vs,
                opts.dist_calc_method,
            );
            (rstats.mean_recall, rstats.mrr)
        } else {
            (0.0, 0.0)
        };

        let stats_summary = summarize_search_stats(&total_stats);
        tracing::info!(
            "InternalResultNum={} QPS={:.2} Recall@{}={:.6} MRR@{}={:.6} TotalLatencyAvg={:.3}ms P99={:.3}ms",
            iter_irn,
            avg_qps,
            eff_k,
            recall_at_k,
            eff_k,
            mrr_at_k,
            stats_summary.total_search_latency_ms.mean,
            stats_summary.total_search_latency_ms.p99
        );

        sweeps.push(SsdSweepPassReport {
            internal_result_num: iter_irn,
            num_queries,
            qps: avg_qps,
            recall_at_k,
            mrr_at_k,
            stats_summary,
        });

        final_k = eff_k;
        final_results = results;
    }

    // 6. Optional binary search result file output
    let output_file = if !opts.search_result.is_empty() {
        let out_path = PathBuf::from(&opts.search_result);
        output_result(&out_path, &final_results, final_k)?;
        Some(out_path)
    } else {
        None
    };

    // 7. Optional recall analysis
    let recall_analysis = if opts.recall_analysis && quantizer.is_none() {
        if let Some(ts) = &truth_sets {
            run_recall_analysis(
                index,
                &query_set,
                vector_set.as_ref(),
                &final_results,
                ts,
                num_queries,
                final_k,
                truth_k,
                final_irn,
                &opts,
            )?
        } else {
            None
        }
    } else {
        None
    };

    Ok(SsdSearchReport {
        warmup_executed,
        warmup_queries,
        num_queries,
        result_num: final_k,
        sweeps,
        recall_analysis,
        output_file,
    })
}

/// Parses an `ssd_serving` INI file + optional CLI `Section.Key=Value` overrides, performing
/// the exact `[SearchSSDIndex]` -> `[BuildSSDIndex]` parameter remapping from `SSDServing/main.cpp`.
pub fn parse_ssd_serving_ini(
    configuration_path: &Path,
    overrides: &[IniOverride],
) -> SptagResult<(
    ConfigMap,
    VectorValueType,
    DistCalcMethod,
    bool,
    bool,
    String,
)> {
    let mut ini = IniReader::new();
    ini.load_ini_file(configuration_path)?;

    // Determine effective `build_ssd` / `search_ssd` after considering CLI overrides.
    let mut ini_with_ov = ini.clone();
    apply_overrides_to_ini(&mut ini_with_ov, overrides);

    let mut config_map = ConfigMap::new();
    for sec in [SEC_BASE, SEC_SELECT_HEAD, SEC_BUILD_HEAD, SEC_BUILD_SSD_INDEX] {
        config_map.insert(sec.to_string(), ini.get_parameters(sec).clone());
    }

    let value_type = ini_with_ov.get_parameter(SEC_BASE, "ValueType", VectorValueType::Undefined);
    let dist_calc_method =
        ini_with_ov.get_parameter(SEC_BASE, "DistCalcMethod", DistCalcMethod::Undefined);
    let build_ssd = ini_with_ov.get_parameter(SEC_BUILD_SSD_INDEX, "isExecute", false);
    let search_ssd = ini_with_ov.get_parameter(SEC_SEARCH_SSD_INDEX, "isExecute", false);
    let quantizer_file_path =
        ini_with_ov.get_parameter(SEC_BASE, "QuantizerFilePath", String::new());

    let map_search_param = |raw_param: &str| -> String {
        if str_utils::str_equal_ignore_case(raw_param, "PostingPageLimit") {
            "SearchPostingPageLimit".to_string()
        } else if str_utils::str_equal_ignore_case(raw_param, "InternalResultNum") {
            "SearchInternalResultNum".to_string()
        } else {
            raw_param.to_string()
        }
    };

    let search_params = ini.get_parameters(SEC_SEARCH_SSD_INDEX).clone();
    {
        let ssd_map = config_map
            .entry(SEC_BUILD_SSD_INDEX.to_string())
            .or_default();
        for (raw_param, value) in search_params {
            if build_ssd && str_utils::str_equal_ignore_case(&raw_param, "BuildSsdIndex") {
                continue;
            }
            if build_ssd && str_utils::str_equal_ignore_case(&raw_param, "isExecute") {
                continue;
            }
            ssd_map.insert(map_search_param(&raw_param), value);
        }
    }

    // Apply CLI `Section.Key=Value` overrides LAST so they take precedence over both
    // `[BuildSSDIndex]` and `[SearchSSDIndex]` entries in the INI file.
    for ov in overrides {
        if ov.section.eq_ignore_ascii_case(SEC_SEARCH_SSD_INDEX) {
            if !(build_ssd
                && (str_utils::str_equal_ignore_case(&ov.key, "BuildSsdIndex")
                    || str_utils::str_equal_ignore_case(&ov.key, "isExecute")))
            {
                let mapped = map_search_param(&ov.key).to_ascii_lowercase();
                config_map
                    .entry(SEC_BUILD_SSD_INDEX.to_string())
                    .or_default()
                    .insert(mapped, ov.value.clone());
            }
        } else {
            let target_sec = match ov.section.to_ascii_lowercase().as_str() {
                "base" => SEC_BASE.to_string(),
                "selecthead" => SEC_SELECT_HEAD.to_string(),
                "buildhead" => SEC_BUILD_HEAD.to_string(),
                "buildssdindex" => SEC_BUILD_SSD_INDEX.to_string(),
                _ => ov.section.clone(),
            };
            config_map
                .entry(target_sec)
                .or_default()
                .insert(ov.key.to_ascii_lowercase(), ov.value.clone());
        }
    }

    Ok((
        config_map,
        value_type,
        dist_calc_method,
        build_ssd,
        search_ssd,
        quantizer_file_path,
    ))
}

fn map_lookup_ci<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    map.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn map_flag_true(config_map: &ConfigMap, section: &str, key: &str) -> bool {
    config_map
        .iter()
        .find(|(s, _)| s.eq_ignore_ascii_case(section))
        .and_then(|(_, m)| map_lookup_ci(m, key))
        .and_then(|v| bool::parse_sptag(v).or_else(|| crate::Helper::arguments_parser::parse_bool_token(v).ok()))
        .unwrap_or(false)
}

/// Port of `SPTAG::SSDServing::BootProgram` using `crate::Core::SPANN::{create_spann_instance, load_spann_from_folder}`.
pub fn boot_program(
    for_ann_index_test_tool: bool,
    config_map: &mut ConfigMap,
    configuration_path: Option<&Path>,
    value_type: VectorValueType,
    dist_calc_method: DistCalcMethod,
    data_file_path: Option<&str>,
    index_file_path: Option<&str>,
) -> SptagResult<SsdServingReport> {
    boot_program_with_hooks(
        for_ann_index_test_tool,
        config_map,
        configuration_path,
        &[],
        value_type,
        dist_calc_method,
        data_file_path,
        index_file_path,
        create_spann_instance,
        load_spann_from_folder,
    )
}

/// Customizable `BootProgram` allowing injection of SPANN factory & folder loader
/// (used by both production `boot_program` and unit/integration tests).
#[allow(clippy::too_many_arguments)]
pub fn boot_program_with_hooks<FCreate, FLoad>(
    for_ann_index_test_tool: bool,
    config_map: &mut ConfigMap,
    configuration_path: Option<&Path>,
    cli_overrides: &[IniOverride],
    mut value_type: VectorValueType,
    mut dist_calc_method: DistCalcMethod,
    data_file_path: Option<&str>,
    index_file_path: Option<&str>,
    factory: FCreate,
    loader: FLoad,
) -> SptagResult<SsdServingReport>
where
    FCreate: FnOnce(VectorValueType) -> Option<Arc<dyn SpannIndexOps>>,
    FLoad: FnOnce(&Path) -> SptagResult<Arc<dyn SpannIndexOps>>,
{
    let mut search_ssd = false;
    let quantizer_file_path: String;

    if for_ann_index_test_tool {
        let base_sec = config_map.entry(SEC_BASE.to_string()).or_default();
        base_sec.insert("ValueType".to_string(), value_type.to_sptag_string());
        base_sec.insert(
            "DistCalcMethod".to_string(),
            dist_calc_method.to_sptag_string(),
        );
        if let Some(df) = data_file_path {
            base_sec.insert("VectorPath".to_string(), df.to_string());
        }
        if let Some(idx_p) = index_file_path {
            base_sec.insert("IndexDirectory".to_string(), idx_p.to_string());
        }
        base_sec.insert("DeleteHeadVectors".to_string(), "true".to_string());
        quantizer_file_path = map_lookup_ci(base_sec, "QuantizerFilePath")
            .unwrap_or("")
            .to_string();

        let select_sec = config_map.entry(SEC_SELECT_HEAD.to_string()).or_default();
        select_sec.insert("isExecute".to_string(), "true".to_string());

        let head_sec = config_map.entry(SEC_BUILD_HEAD.to_string()).or_default();
        head_sec.insert("isExecute".to_string(), "true".to_string());
        head_sec.insert("KDTNumber".to_string(), "2".to_string());
        head_sec.insert("NeighborhoodSize".to_string(), "32".to_string());
        head_sec.insert("TPTNumber".to_string(), "32".to_string());
        head_sec.insert("TPTLeafSize".to_string(), "2000".to_string());
        head_sec.insert("MaxCheck".to_string(), "4096".to_string());
        head_sec.insert("MaxCheckForRefineGraph".to_string(), "4096".to_string());
        head_sec.insert("RefineIterations".to_string(), "3".to_string());
        head_sec.insert("GraphNeighborhoodScale".to_string(), "1".to_string());
        head_sec.insert("GraphCEFScale".to_string(), "1".to_string());

        let ssd_sec = config_map
            .entry(SEC_BUILD_SSD_INDEX.to_string())
            .or_default();
        ssd_sec.insert("isExecute".to_string(), "true".to_string());
        ssd_sec.insert("BuildSsdIndex".to_string(), "true".to_string());
    } else {
        let cfg_path = configuration_path.ok_or(ErrorCode::FailedOpenFile)?;
        let (parsed_map, vt, dm, _build_ssd, do_search, qfp) =
            parse_ssd_serving_ini(cfg_path, cli_overrides)?;
        // Merge into `config_map` while preserving any caller-supplied pre-overrides.
        for (sec, kvs) in parsed_map {
            let dst = config_map.entry(sec).or_default();
            for (k, v) in kvs {
                dst.insert(k, v);
            }
        }
        if vt != VectorValueType::Undefined {
            value_type = vt;
        }
        if dm != DistCalcMethod::Undefined {
            dist_calc_method = dm;
        }
        search_ssd = do_search;
        quantizer_file_path = qfp;
    }

    let any_build_stage = for_ann_index_test_tool
        || map_flag_true(config_map, SEC_SELECT_HEAD, "isExecute")
        || map_flag_true(config_map, SEC_BUILD_HEAD, "isExecute")
        || map_flag_true(config_map, SEC_BUILD_SSD_INDEX, "BuildSsdIndex");

    let index_dir_opt: Option<PathBuf> = config_map
        .iter()
        .find(|(s, _)| s.eq_ignore_ascii_case(SEC_BASE))
        .and_then(|(_, m)| map_lookup_ci(m, "IndexDirectory"))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let mut built_index = false;
    let mut loaded_index = false;

    // BuildIndex vs LoadIndex flow on `SpannIndexOps`:
    // When no build stage is enabled and an existing SPANN folder exists, load via `loader`;
    // otherwise construct a fresh `SpannIndexOps` instance and invoke `build_index_from_options`.
    let index: Arc<dyn SpannIndexOps> = if !any_build_stage
        && index_dir_opt
            .as_ref()
            .is_some_and(|dir| dir.join("indexloader.ini").exists())
    {
        let idx = loader(index_dir_opt.as_ref().unwrap())?;
        if !quantizer_file_path.is_empty() && idx.get_quantizer().is_none() {
            let q = load_quantizer_from_file(Path::new(&quantizer_file_path))?
                .ok_or(ErrorCode::FailedOpenFile)?;
            idx.set_quantizer(Some(q));
        }
        for (sec, kvs) in config_map.iter() {
            for (k, v) in kvs {
                idx.set_parameter(k, v, Some(sec))?;
            }
        }
        loaded_index = true;
        idx
    } else {
        let idx = factory(value_type).ok_or(ErrorCode::FailedParseValue)?;
        if !quantizer_file_path.is_empty() {
            let q = load_quantizer_from_file(Path::new(&quantizer_file_path))?
                .ok_or(ErrorCode::FailedOpenFile)?;
            idx.set_quantizer(Some(q));
        }
        for (sec, kvs) in config_map.iter() {
            for (k, v) in kvs {
                idx.set_parameter(k, v, Some(sec))?;
            }
        }
        idx.build_index_from_options(false)?;
        if any_build_stage {
            built_index = true;
        } else {
            loaded_index = true;
        }
        idx
    };

    let opts = index.get_options();
    if dist_calc_method == DistCalcMethod::Undefined {
        dist_calc_method = opts.dist_calc_method;
    }

    // Optional `GenerateTruth` step matching `SSDServing/main.cpp:112-155`.
    let mut generated_truth = false;
    if opts.generate_truth {
        let quant = index.get_quantizer();
        let (vec_vt, vec_dim) = if let Some(q) = &quant {
            (VectorValueType::UInt8, q.num_subvectors())
        } else {
            (opts.value_type, opts.dim)
        };
        let vec_reader_opts =
            ReaderOptions::new(vec_vt, vec_dim, opts.vector_type)
                .with_delimiter(opts.vector_delimiter.clone())
                .with_threads(opts.ssd_number_of_threads.max(1) as u32);
        let mut vec_reader = create_vector_reader(vec_reader_opts)?;
        vec_reader.load_file(&opts.vector_path)?;
        let mut vector_set = vec_reader.get_all_vectors()?;

        let eff_qtype = if opts.query_type == VectorFileType::Undefined {
            opts.vector_type
        } else {
            opts.query_type
        };
        let (q_vt, q_dim) = if let Some(q) = &quant {
            (q.reconstruct_type(), q.reconstruct_dim())
        } else {
            (opts.value_type, opts.dim)
        };
        let q_reader_opts = ReaderOptions::new(q_vt, q_dim, eff_qtype)
            .with_delimiter(opts.query_delimiter.clone())
            .with_threads(opts.ssd_number_of_threads.max(1) as u32);
        let mut q_reader = create_vector_reader(q_reader_opts)?;
        q_reader.load_file(&opts.query_path)?;
        let query_set = q_reader.get_all_vectors()?;

        if dist_calc_method == DistCalcMethod::Cosine && quant.is_none() {
            vector_set.normalize(opts.ssd_number_of_threads.max(1) as usize);
        }

        let k_truth = if opts.truth_result_num > 0 {
            opts.truth_result_num as usize
        } else {
            opts.result_num.max(1) as usize
        };
        let eff_truth_type = if opts.truth_type == TruthFileType::Undefined {
            if opts.truth_path.to_ascii_lowercase().contains("bin") {
                TruthFileType::DEFAULT
            } else {
                TruthFileType::TXT
            }
        } else {
            opts.truth_type
        };

        let truth = generate_truth_any(
            &query_set,
            &vector_set,
            dist_calc_method,
            k_truth,
            quant.as_deref(),
            opts.ssd_number_of_threads.max(1) as usize,
        )?;

        let truth_path = Path::new(&opts.truth_path);
        if let Some(parent) = truth_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
            }
        }
        truth.save_to_file(truth_path, eff_truth_type)?;
        if eff_truth_type == TruthFileType::DEFAULT {
            let dist_path = PathBuf::from(format!("{}.dist.bin", opts.truth_path));
            truth.save_dist_bin(&dist_path)?;
        }
        generated_truth = true;
    }

    let search_report = if search_ssd {
        Some(search(index.as_ref())?)
    } else {
        None
    };

    Ok(SsdServingReport {
        built_index,
        loaded_index,
        generated_truth,
        search_report,
    })
}

#[derive(Debug, Parser)]
#[command(name = "ssd_serving", about = "Build and benchmark SPANN SSD index")]
struct SsdServingCliArgs {
    #[arg(short = 'c', long = "config", required = false)]
    config_flag: Option<PathBuf>,

    #[arg(value_name = "CONFIG_FILE", required = false)]
    positional_config: Option<PathBuf>,
}

/// Parses CLI arguments (`ssd_serving <config.ini> [Section.Key=Value ...]`) into `(config_path, overrides)`.
pub fn parse_cli_args<I, S>(args: I) -> SptagResult<(PathBuf, Vec<IniOverride>)>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let (norm_args, overrides) = preprocess_sptag_args(args, &[], &[]);
    let parsed =
        SsdServingCliArgs::try_parse_from(norm_args).map_err(|_| ErrorCode::FailedParseValue)?;
    let cfg = parsed
        .config_flag
        .or(parsed.positional_config)
        .ok_or(ErrorCode::LackOfInputs)?;
    Ok((cfg, overrides))
}

/// Entrypoint for `ssd_serving` CLI binary.
pub fn run_cli<I, S>(args: I) -> SptagResult<SsdServingReport>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let (cfg_path, overrides) = parse_cli_args(args)?;
    let mut config_map = ConfigMap::new();
    boot_program_with_hooks(
        false,
        &mut config_map,
        Some(&cfg_path),
        &overrides,
        VectorValueType::Undefined,
        DistCalcMethod::Undefined,
        None,
        None,
        create_spann_instance,
        load_spann_from_folder,
    )
}
