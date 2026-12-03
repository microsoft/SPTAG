//! Port of `AnnService/src/IndexSearcher/main.cpp` (`index_searcher`).
//!
//! Loads any SPTAG index (`BKT`, `KDT`, `SPANN`) via `crate::Core::SPANN::load_any_index`,
//! loads queries via `create_vector_reader`, supports batching, multi-threaded search,
//! metadata/filter output, ground-truth generation/loading (`TruthSet`), and latency
//! percentile + QPS + Recall@K / MRR@K reporting.

use crate::Helper::arguments_parser::{
    apply_overrides_to_ini, generate_truth_any, parse_bool_token, preprocess_sptag_args,
    IniOverride, PercentileSummary,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use crate::Core::{
    create_vector_reader, BasicVectorSet, DimensionType, ErrorCode, IniReader, QueryResult,
    QuantizerType, ReaderOptions, SizeType, SptagResult, TruthFileType, TruthSet, VectorFileType,
    VectorIndex, VectorValueType, MAX_DIST,
};
use crate::Core::SPANN::load_any_index;
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const LEGACY_SEARCHER_FLAGS: &[(&str, &str)] = &[
    ("-dl", "--delimiter"),
    ("-norm", "--normalized"),
    ("-tk", "--truthknn"),
    ("-df", "--data"),
    ("-dft", "--datafiletype"),
    ("-adc", "--adc"),
    ("-of", "--outputformat"),
];

const BOOLEAN_SEARCHER_FLAGS: &[&str] = &[
    "-a",
    "--withmeta",
    "-g",
    "--gentruth",
    "--adc",
    "--normalized",
];

#[derive(Debug, Parser)]
#[command(name = "index_searcher", about = "Search SPTAG BKT, KDT, or SPANN index")]
struct SearcherCliArgs {
    #[arg(short = 'd', long = "dimension", default_value_t = 0)]
    dimension: DimensionType,

    #[arg(
        short = 'v',
        long = "valuetype",
        visible_alias = "vectortype",
        default_value = "Float"
    )]
    value_type: String,

    #[arg(
        short = 'f',
        long = "inputformat",
        visible_alias = "filetype",
        default_value = "TXT"
    )]
    input_format: String,

    #[arg(long = "delimiter", default_value = "|")]
    delimiter: String,

    #[arg(
        short = 't',
        long = "threads",
        visible_alias = "thread",
        default_value_t = 32
    )]
    threads: u32,

    #[arg(
        long = "normalized",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    normalized: bool,

    #[arg(short = 'i', long = "input")]
    query_file: String,

    #[arg(short = 'x', long = "index")]
    index_folder: String,

    #[arg(short = 'r', long = "truth", default_value = "")]
    truth_file: String,

    #[arg(short = 'o', long = "result", visible_alias = "output", default_value = "")]
    result_file: String,

    #[arg(short = 'm', long = "maxcheck", default_value = "8192")]
    max_check: String,

    #[arg(
        short = 'a',
        long = "withmeta",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    with_meta: bool,

    #[arg(long = "filter")]
    metadata_filter: Option<String>,

    #[arg(short = 'k', long = "knn", visible_alias = "KNN", default_value_t = 32)]
    k: usize,

    #[arg(long = "truthknn", visible_alias = "truthKNN", default_value_t = -1)]
    truth_k: isize,

    #[arg(long = "data", default_value = "")]
    data_file: String,

    #[arg(
        long = "datafiletype",
        visible_alias = "dataFileType",
        default_value = "DEFAULT"
    )]
    data_file_type: String,

    #[arg(short = 'b', long = "batchsize", default_value_t = 10_000)]
    batch: usize,

    #[arg(
        short = 'g',
        long = "gentruth",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    gen_truth: bool,

    #[arg(short = 'q', long = "debugquery", default_value_t = -1)]
    debug_query: SizeType,

    #[arg(
        long = "adc",
        num_args = 0..=1,
        default_missing_value = "true",
        value_parser = parse_bool_token
    )]
    enable_adc: Option<bool>,

    #[arg(long = "outputformat", visible_alias = "ouputformat", default_value_t = 0)]
    output_format: i32,

    #[arg(long = "logfile")]
    log_file: Option<PathBuf>,
}

/// Programmatic & CLI configuration for `index_searcher`.
#[derive(Debug, Clone)]
pub struct SearcherOptions {
    pub input_value_type: VectorValueType,
    pub dimension: DimensionType,
    pub input_file_type: VectorFileType,
    pub vector_delimiter: String,
    pub thread_num: u32,
    pub normalized: bool,
    pub query_file: String,
    pub index_folder: String,
    pub data_file: String,
    pub data_file_type: VectorFileType,
    pub truth_file: String,
    pub result_file: String,
    pub max_check: String,
    pub with_meta: bool,
    pub metadata_filter: Option<String>,
    pub k: usize,
    pub truth_k: isize,
    pub batch: usize,
    pub gen_truth: bool,
    pub debug_query: SizeType,
    pub enable_adc: Option<bool>,
    pub output_format: i32,
    pub log_file: Option<PathBuf>,
    pub overrides: Vec<IniOverride>,
}

impl Default for SearcherOptions {
    fn default() -> Self {
        Self {
            input_value_type: VectorValueType::Float,
            dimension: 0,
            input_file_type: VectorFileType::TXT,
            vector_delimiter: "|".to_string(),
            thread_num: 32,
            normalized: false,
            query_file: String::new(),
            index_folder: String::new(),
            data_file: String::new(),
            data_file_type: VectorFileType::DEFAULT,
            truth_file: String::new(),
            result_file: String::new(),
            max_check: "8192".to_string(),
            with_meta: false,
            metadata_filter: None,
            k: 32,
            truth_k: -1,
            batch: 10_000,
            gen_truth: false,
            debug_query: -1,
            enable_adc: None,
            output_format: 0,
            log_file: None,
            overrides: Vec::new(),
        }
    }
}

impl SearcherOptions {
    pub fn parse_from_iter<I, S>(args: I) -> SptagResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        let (norm_args, overrides) =
            preprocess_sptag_args(args, LEGACY_SEARCHER_FLAGS, BOOLEAN_SEARCHER_FLAGS);
        let parsed =
            SearcherCliArgs::try_parse_from(norm_args).map_err(|_| ErrorCode::FailedParseValue)?;

        let input_value_type = VectorValueType::from_str(&parsed.value_type)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let input_file_type = VectorFileType::from_str(&parsed.input_format)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let data_file_type = VectorFileType::from_str(&parsed.data_file_type)
            .map_err(|_| ErrorCode::FailedParseValue)?;

        Ok(Self {
            input_value_type,
            dimension: parsed.dimension,
            input_file_type,
            vector_delimiter: parsed.delimiter,
            thread_num: parsed.threads.max(1),
            normalized: parsed.normalized,
            query_file: parsed.query_file,
            index_folder: parsed.index_folder,
            data_file: parsed.data_file,
            data_file_type,
            truth_file: parsed.truth_file,
            result_file: parsed.result_file,
            max_check: parsed.max_check,
            with_meta: parsed.with_meta,
            metadata_filter: parsed.metadata_filter,
            k: parsed.k.max(1),
            truth_k: parsed.truth_k,
            batch: parsed.batch.max(1),
            gen_truth: parsed.gen_truth,
            debug_query: parsed.debug_query,
            enable_adc: parsed.enable_adc,
            output_format: parsed.output_format,
            log_file: parsed.log_file,
            overrides,
        })
    }
}

/// Aggregated search metrics for a single `MaxCheck` setting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaxCheckMetrics {
    pub max_check: String,
    pub num_queries: usize,
    pub latency_ms: PercentileSummary,
    pub qps: f64,
    pub recall_at_k: f32,
    pub mrr_at_k: f32,
}

/// Complete report produced by `index_searcher::run`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRunReport {
    pub total_queries: usize,
    pub k: usize,
    pub truth_k: usize,
    pub metrics_by_max_check: Vec<MaxCheckMetrics>,
}

fn infer_truth_file_type(path: &str) -> TruthFileType {
    if path.to_ascii_lowercase().contains("bin") {
        TruthFileType::DEFAULT
    } else if path.to_ascii_lowercase().ends_with(".ivecs") {
        TruthFileType::XVEC
    } else {
        TruthFileType::TXT
    }
}

fn value_base_square(index: &dyn VectorIndex, query_value_type: VectorValueType) -> f32 {
    let base = if let Some(q) = index.get_quantizer() {
        q.get_base()
    } else {
        match query_value_type {
            VectorValueType::Int8 => 127,
            VectorValueType::UInt8 => 255,
            VectorValueType::Int16 => 32767,
            VectorValueType::Float | VectorValueType::Undefined => 1,
        }
    };
    (base as f32) * (base as f32)
}

/// Runs `index_searcher` from CLI arguments.
pub fn run_cli<I, S>(args: I) -> SptagResult<SearchRunReport>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let opts = SearcherOptions::parse_from_iter(args)?;
    run(&opts)
}

/// Executes `index_searcher` with the given `SearcherOptions`.
pub fn run(options: &SearcherOptions) -> SptagResult<SearchRunReport> {
    if options.query_file.is_empty() || options.index_folder.is_empty() {
        return Err(ErrorCode::FailedParseValue);
    }

    let index = load_any_index(Path::new(&options.index_folder))?;

    // Configure quantizer ADC mode: honor explicit flag if provided; otherwise enable ADC
    // automatically for RaBitQQuantizer (matching RaBitQAutoTuner's ADC recall target).
    if let Some(q) = index.get_quantizer() {
        let adc = options
            .enable_adc
            .unwrap_or_else(|| q.quantizer_type() == QuantizerType::RaBitQQuantizer);
        index.set_quantizer_adc(adc);
    }

    let mut ini = IniReader::new();
    apply_overrides_to_ini(&mut ini, &options.overrides);

    let sections = ["Base", "SelectHead", "BuildHead", "BuildSSDIndex", "Index"];
    for sec in sections {
        if !ini.does_parameter_exist(sec, "NumberOfThreads") {
            ini.set_parameter(sec, "NumberOfThreads", options.thread_num.to_string());
        }
        for (k, v) in ini.get_parameters(sec) {
            index.set_parameter(k, v, Some(sec))?;
        }
    }

    let inferred_dim = if options.dimension > 0 {
        options.dimension
    } else if let Some(q) = index.get_quantizer() {
        q.reconstruct_dim()
    } else {
        index.get_feature_dim()
    };

    let query_reader_opts =
        ReaderOptions::new(options.input_value_type, inferred_dim, options.input_file_type)
            .with_delimiter(options.vector_delimiter.clone())
            .with_threads(options.thread_num)
            .with_normalized(options.normalized);
    let mut query_reader = create_vector_reader(query_reader_opts)?;
    query_reader.load_file(&options.query_file)?;
    let query_vectors = query_reader.get_vector_set(0, options.debug_query)?;
    let query_metas = query_reader.get_metadata_set()?;

    let total_queries = query_vectors.count().max(0) as usize;
    let k = options.k.max(1);
    let truth_k = if options.truth_k <= 0 {
        k
    } else {
        options.truth_k as usize
    };

    // Load optional original/quantized base data vectors (for ground-truth generation & tie-breaking).
    let data_vectors: Option<BasicVectorSet> = if !options.data_file.is_empty() {
        let primary_opts = ReaderOptions::new(
            query_vectors.value_type(),
            query_vectors.dimension(),
            options.data_file_type,
        )
        .with_delimiter(options.vector_delimiter.clone())
        .with_threads(options.thread_num);
        let mut data_reader = create_vector_reader(primary_opts)?;
        data_reader.load_file(&options.data_file)?;
        match data_reader.get_all_vectors() {
            Ok(mut vs) => {
                if index.get_dist_calc_method() == crate::Core::DistCalcMethod::Cosine
                    && index.get_quantizer().is_none()
                {
                    vs.normalize(options.thread_num as usize);
                }
                Some(vs)
            }
            Err(ErrorCode::DimensionSizeMismatch) if index.get_quantizer().is_some() => {
                let q = index.get_quantizer().unwrap();
                let fallback_opts = ReaderOptions::new(
                    VectorValueType::UInt8,
                    q.num_subvectors(),
                    options.data_file_type,
                )
                .with_delimiter(options.vector_delimiter.clone())
                .with_threads(options.thread_num);
                let mut fb_reader = create_vector_reader(fallback_opts)?;
                fb_reader.load_file(&options.data_file)?;
                Some(fb_reader.get_all_vectors()?)
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };

    // Generate or load ground truth if requested.
    let loaded_truth: Option<TruthSet> = if !options.truth_file.is_empty() {
        let truth_type = infer_truth_file_type(&options.truth_file);
        let truth_path = Path::new(&options.truth_file);
        if options.gen_truth {
            let dv = data_vectors.as_ref().ok_or(ErrorCode::LackOfInputs)?;
            let use_quantizer_for_truth = index.get_quantizer().filter(|q| {
                dv.value_type() == VectorValueType::UInt8
                    && dv.dimension() == q.num_subvectors()
                    && query_vectors.value_type() != VectorValueType::UInt8
            });
            let generated = generate_truth_any(
                &query_vectors,
                dv,
                index.get_dist_calc_method(),
                truth_k,
                use_quantizer_for_truth.as_deref(),
                options.thread_num as usize,
            )?;
            if let Some(parent) = truth_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
                }
            }
            generated.save_to_file(truth_path, truth_type)?;
            if truth_type == TruthFileType::DEFAULT {
                let dist_bin = PathBuf::from(format!("{}.dist.bin", options.truth_file));
                generated.save_dist_bin(&dist_bin)?;
            }
        }
        Some(TruthSet::load_from_file(
            truth_path,
            truth_type,
            total_queries,
            truth_k,
        )?)
    } else {
        None
    };

    // Open optional output result file.
    let mut result_writer: Option<BufWriter<File>> = if !options.result_file.is_empty() {
        let out_path = Path::new(&options.result_file);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
            }
        }
        let file = File::create(out_path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut w = BufWriter::new(file);
        if options.output_format == 1 {
            w.write_all(&(total_queries as i32).to_le_bytes())?;
            w.write_all(&(k as i32).to_le_bytes())?;
        }
        Some(w)
    } else {
        None
    };

    let mut log_writer: Option<BufWriter<File>> = if let Some(lp) = &options.log_file {
        let file = File::create(lp).map_err(|_| ErrorCode::FailedCreateFile)?;
        Some(BufWriter::new(file))
    } else {
        None
    };

    let max_checks: Vec<String> = {
        let v = crate::Core::str_utils::split_string(&options.max_check, "#");
        if v.is_empty() {
            vec!["8192".to_string()]
        } else {
            v
        }
    };

    let mut internal_result_num = k;
    if index.get_index_algo_type() == crate::Core::IndexAlgoType::SPANN {
        if let Ok(spann_irn) = index
            .get_parameter("SearchInternalResultNum", Some("BuildSSDIndex"))
            .parse::<usize>()
        {
            internal_result_num = internal_result_num.max(spann_irn);
        }
    }

    let all_truth_sets: Option<Vec<BTreeSet<SizeType>>> =
        loaded_truth.as_ref().map(|ts| ts.to_sets(truth_k));

    let batch_cap = options.batch.max(1);
    let mut all_latencies_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(total_queries); max_checks.len()];
    let mut total_wall_sec: Vec<f64> = vec![0.0; max_checks.len()];
    let mut weighted_recall_sum: Vec<f64> = vec![0.0; max_checks.len()];
    let mut weighted_mrr_sum: Vec<f64> = vec![0.0; max_checks.len()];

    let base_square = value_base_square(index.as_ref(), query_vectors.value_type());
    let num_threads = (options.thread_num as usize).max(1);
    let filter_bytes = options.metadata_filter.as_ref().map(|s| s.as_bytes().to_vec());

    tracing::info!(
        "[query]\t[maxcheck]\t[avg_ms]\t[p50_ms]\t[p90_ms]\t[p95_ms]\t[p99_ms]\t[recall@{}]\t[qps]",
        k
    );

    let mut start_query = 0usize;
    while start_query < total_queries {
        let num_queries = batch_cap.min(total_queries - start_query);
        let batch_query_vs =
            query_vectors.slice_range(start_query as SizeType, (start_query + num_queries) as SizeType);

        let mut results: Vec<QueryResult> = (0..num_queries)
            .map(|i| {
                let target = query_vectors
                    .get_vector((start_query + i) as SizeType)
                    .unwrap_or(&[]);
                QueryResult::new(target, internal_result_num, options.with_meta)
            })
            .collect();

        for (mc_idx, mc_str) in max_checks.iter().enumerate() {
            index.set_parameter("MaxCheck", mc_str, None)?;
            let parsed_mc = mc_str.parse::<i32>().unwrap_or(8192);

            for qr in &mut results {
                qr.reset();
                qr.quantized_target = None;
            }

            let next_q = AtomicUsize::new(0);
            let result_slots: Vec<Mutex<QueryResult>> =
                results.iter().cloned().map(Mutex::new).collect();
            let batch_lat_ms: Vec<Mutex<f64>> = (0..num_queries).map(|_| Mutex::new(0.0)).collect();
            let first_err: Mutex<Option<ErrorCode>> = Mutex::new(None);

            let worker_count = num_threads.min(num_queries.max(1));
            let batch_start = Instant::now();

            std::thread::scope(|s| {
                for _ in 0..worker_count {
                    s.spawn(|| loop {
                        let qid = next_q.fetch_add(1, Ordering::Relaxed);
                        if qid >= num_queries {
                            break;
                        }
                        let mut qr = result_slots[qid].lock().unwrap().clone();
                        let t1 = Instant::now();
                        let res = if let Some(needle) = &filter_bytes {
                            let pred = |meta: &[u8]| -> bool {
                                if needle.is_empty() {
                                    true
                                } else {
                                    meta.windows(needle.len()).any(|w| w == needle.as_slice())
                                }
                            };
                            index.search_index_with_filter(&mut qr, &pred, parsed_mc, false)
                        } else {
                            index.search_index(&mut qr, false)
                        };
                        let elapsed_ms = t1.elapsed().as_secs_f64() * 1000.0;
                        if let Err(e) = res {
                            let mut err_guard = first_err.lock().unwrap();
                            if err_guard.is_none() {
                                *err_guard = Some(e);
                            }
                            break;
                        }
                        *result_slots[qid].lock().unwrap() = qr;
                        *batch_lat_ms[qid].lock().unwrap() = elapsed_ms;
                    });
                }
            });

            if let Some(err) = *first_err.lock().unwrap() {
                return Err(err);
            }

            let batch_sec = batch_start.elapsed().as_secs_f64().max(1e-9);
            total_wall_sec[mc_idx] += batch_sec;

            let mut cur_lats = Vec::with_capacity(num_queries);
            for qid in 0..num_queries {
                results[qid] = result_slots[qid].lock().unwrap().clone();
                let ms = *batch_lat_ms[qid].lock().unwrap();
                cur_lats.push(ms);
                all_latencies_ms[mc_idx].push(ms);
            }

            let batch_summary = PercentileSummary::from_f64_slice(&cur_lats);
            let (batch_recall, batch_mrr) = if let Some(truth_sets) = &all_truth_sets {
                let truth_slice = &truth_sets[start_query..start_query + num_queries];
                let tie_vs = data_vectors.as_ref().filter(|dv| {
                    dv.value_type() == batch_query_vs.value_type()
                        && dv.dimension() == batch_query_vs.dimension()
                });
                let stats = TruthSet::calculate_recall_stats(
                    &results,
                    truth_slice,
                    k,
                    Some(&batch_query_vs),
                    tie_vs,
                    index.get_dist_calc_method(),
                );
                (stats.mean_recall, stats.mrr)
            } else {
                (0.0, 0.0)
            };

            weighted_recall_sum[mc_idx] += (batch_recall as f64) * (num_queries as f64);
            weighted_mrr_sum[mc_idx] += (batch_mrr as f64) * (num_queries as f64);

            if let Some(lw) = log_writer.as_mut() {
                writeln!(
                    lw,
                    "{:.6} {:.6} {:.6} {:.6} {:.6}",
                    batch_summary.mean / 1000.0,
                    batch_summary.std_dev / 1000.0,
                    batch_summary.min / 1000.0,
                    batch_summary.max / 1000.0,
                    batch_recall
                )?;
            }

            tracing::info!(
                "{}-{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.2}",
                start_query,
                start_query + num_queries,
                mc_str,
                batch_summary.mean,
                batch_summary.p50,
                batch_summary.p90,
                batch_summary.p95,
                batch_summary.p99,
                batch_recall,
                (num_queries as f64) / batch_sec
            );
        }

        // Write search results for the final `MaxCheck` pass of this batch (matching C++ `IndexSearcher`).
        if let Some(writer) = result_writer.as_mut() {
            if options.output_format == 0 {
                let idx_meta = index.get_metadata();
                for (i, qr) in results.iter().enumerate() {
                    if let Some(qm) = &query_metas {
                        if let Some(bytes) = qm.get_metadata((start_query + i) as SizeType) {
                            writer.write_all(&bytes)?;
                        } else {
                            write!(writer, "{}", i)?;
                        }
                    } else {
                        write!(writer, "{}", i)?;
                    }
                    writer.write_all(b":")?;
                    for j in 0..k {
                        let (vid, dist) = qr
                            .results
                            .get(j)
                            .map(|r| (r.vid, r.dist))
                            .unwrap_or((-1, MAX_DIST));
                        write!(writer, "{:.6}@", dist / base_square)?;
                        if vid < 0 {
                            writer.write_all(b"NULL|")?;
                            continue;
                        }
                        if !options.with_meta {
                            write!(writer, "{}|", vid)?;
                        } else {
                            let meta_bytes = qr
                                .results
                                .get(j)
                                .filter(|r| !r.meta.is_empty())
                                .map(|r| r.meta.clone())
                                .or_else(|| idx_meta.as_ref().and_then(|m| m.get_metadata(vid)))
                                .unwrap_or_default();
                            writer.write_all(&meta_bytes)?;
                            writer.write_all(b"|")?;
                        }
                    }
                    writer.write_all(b"\n")?;
                }
            } else {
                for qr in &results {
                    for j in 0..k {
                        #[allow(clippy::unnecessary_cast)]
                        let (vid, dist) = qr
                            .results
                            .get(j)
                            .map(|r| (r.vid as i32, r.dist))
                            .unwrap_or((-1, MAX_DIST));
                        writer.write_all(&vid.to_le_bytes())?;
                        writer.write_all(&dist.to_le_bytes())?;
                    }
                }
            }
        }

        start_query += num_queries;
    }

    if let Some(mut w) = result_writer {
        w.flush()?;
    }
    if let Some(mut lw) = log_writer {
        lw.flush()?;
    }

    let mut metrics_by_max_check = Vec::with_capacity(max_checks.len());
    for (mc_idx, mc_str) in max_checks.into_iter().enumerate() {
        let summary = PercentileSummary::from_f64_slice(&all_latencies_ms[mc_idx]);
        let qps = if total_queries > 0 && total_wall_sec[mc_idx] > 0.0 {
            (total_queries as f64) / total_wall_sec[mc_idx]
        } else {
            0.0
        };
        let recall_at_k = if total_queries > 0 {
            (weighted_recall_sum[mc_idx] / (total_queries as f64)) as f32
        } else {
            0.0
        };
        let mrr_at_k = if total_queries > 0 {
            (weighted_mrr_sum[mc_idx] / (total_queries as f64)) as f32
        } else {
            0.0
        };

        tracing::info!(
            "0-{}\t{}\tavg={:.4}ms\tp50={:.4}ms\tp90={:.4}ms\tp95={:.4}ms\tp99={:.4}ms\trecall@{}={:.4}\tqps={:.2}",
            total_queries,
            mc_str,
            summary.mean,
            summary.p50,
            summary.p90,
            summary.p95,
            summary.p99,
            k,
            recall_at_k,
            qps
        );

        metrics_by_max_check.push(MaxCheckMetrics {
            max_check: mc_str,
            num_queries: total_queries,
            latency_ms: summary,
            qps,
            recall_at_k,
            mrr_at_k,
        });
    }

    Ok(SearchRunReport {
        total_queries,
        k,
        truth_k,
        metrics_by_max_check,
    })
}
