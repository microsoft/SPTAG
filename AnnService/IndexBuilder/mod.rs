//! Port of `AnnService/src/IndexBuilder/main.cpp` (`index_builder`).
//!
//! Supports building `BKT`, `KDT`, and `SPANN` indexes with INI section forwarding,
//! `Section.Key=Value` CLI overrides, `FileMetadataSet` / `MemMetadataSet` metadata indexing,
//! quantizer loading (`crate::Quantizer::load_quantizer_from_file`), and `[RaBitQAutoTune]`
//! automatic bit-width tuning (`crate::Quantizer::RaBitQAutoTuner`).

use crate::Helper::arguments_parser::{
    apply_overrides_to_ini, compute_raw_bytes_distance, parse_bool_token, preprocess_sptag_args,
    vector_set_to_f32, write_size_type_le, IniOverride,
};
use clap::Parser;
use crate::Core::{
    create_vector_reader, str_utils, DimensionType, DistCalcMethod, ErrorCode, FileMetadataSet,
    IQuantizer, IndexAlgoType, IniReader, MetadataSet, ReaderOptions, SizeType, SptagResult,
    StringConvert, VectorFileType, VectorValueType,
};
use crate::Quantizer::{
    load_quantizer_from_file, RaBitQAutoTuner, RaBitQQuantizer, AUTO_TUNED_QUANTIZER_FILENAME,
};
use crate::Core::SPANN::{create_any_index, create_spann_instance};
use std::cmp::Ordering as CmpOrdering;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

pub const AUTO_TUNED_MODEL_NAME: &str = "auto_tuned_quantizer.bin";

const LEGACY_BUILDER_FLAGS: &[(&str, &str)] = &[
    ("-pq", "--quantizer"),
    ("-dl", "--delimiter"),
    ("-norm", "--normalized"),
];

const BOOLEAN_BUILDER_FLAGS: &[&str] = &[
    "-m",
    "--meta",
    "--metaindex",
    "--normalized",
];

#[derive(Debug, Parser)]
#[command(name = "index_builder", about = "Build SPTAG BKT, KDT, or SPANN vector index")]
struct BuilderCliArgs {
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

    #[arg(short = 'i', long = "input", default_value = "")]
    input: String,

    #[arg(short = 'o', long = "output", visible_alias = "outputfolder")]
    output: String,

    #[arg(short = 'a', long = "algo")]
    algo: String,

    #[arg(short = 'c', long = "config", default_value = "")]
    config: String,

    #[arg(short = 'q', long = "quantizer", default_value = "")]
    quantizer: String,

    #[arg(
        short = 'm',
        long = "meta",
        visible_alias = "metaindex",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    meta: bool,
}

/// Programmatic & CLI configuration for `index_builder`.
#[derive(Debug, Clone)]
pub struct BuilderOptions {
    pub input_value_type: VectorValueType,
    pub dimension: DimensionType,
    pub input_file_type: VectorFileType,
    pub vector_delimiter: String,
    pub thread_num: u32,
    pub normalized: bool,
    pub input_files: String,
    pub output_folder: String,
    pub index_algo_type: IndexAlgoType,
    pub builder_config_file: String,
    pub quantizer_file: String,
    pub meta_mapping: bool,
    pub metadata_file: Option<PathBuf>,
    pub metadata_index_file: Option<PathBuf>,
    pub overrides: Vec<IniOverride>,
}

impl Default for BuilderOptions {
    fn default() -> Self {
        Self {
            input_value_type: VectorValueType::Float,
            dimension: 0,
            input_file_type: VectorFileType::TXT,
            vector_delimiter: "|".to_string(),
            thread_num: 32,
            normalized: false,
            input_files: String::new(),
            output_folder: String::new(),
            index_algo_type: IndexAlgoType::BKT,
            builder_config_file: String::new(),
            quantizer_file: String::new(),
            meta_mapping: false,
            metadata_file: None,
            metadata_index_file: None,
            overrides: Vec::new(),
        }
    }
}

impl BuilderOptions {
    pub fn parse_from_iter<I, S>(args: I) -> SptagResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        let (norm_args, overrides) =
            preprocess_sptag_args(args, LEGACY_BUILDER_FLAGS, BOOLEAN_BUILDER_FLAGS);
        let parsed =
            BuilderCliArgs::try_parse_from(norm_args).map_err(|_| ErrorCode::FailedParseValue)?;

        let input_value_type = VectorValueType::from_str(&parsed.value_type)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let input_file_type = VectorFileType::from_str(&parsed.input_format)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let index_algo_type =
            IndexAlgoType::from_str(&parsed.algo).map_err(|_| ErrorCode::FailedParseValue)?;

        Ok(Self {
            input_value_type,
            dimension: parsed.dimension,
            input_file_type,
            vector_delimiter: parsed.delimiter,
            thread_num: parsed.threads.max(1),
            normalized: parsed.normalized,
            input_files: parsed.input,
            output_folder: parsed.output,
            index_algo_type,
            builder_config_file: parsed.config,
            quantizer_file: parsed.quantizer,
            meta_mapping: parsed.meta,
            metadata_file: None,
            metadata_index_file: None,
            overrides,
        })
    }
}

/// Summary returned by `run_with_report`.
#[derive(Debug, Clone)]
pub struct BuilderRunReport {
    pub output_folder: PathBuf,
    pub num_vectors: SizeType,
    pub stored_dimension: DimensionType,
    pub auto_tuned_bits: Option<u8>,
    pub auto_tuned_recall: Option<f32>,
    pub quantizer_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct RaBitQAutoTuneSettings {
    enabled: bool,
    target_recall: f32,
    max_bytes_budget: usize,
    num_samples: SizeType,
    test_queries: usize,
    result_count: usize,
    oversample_factor: usize,
    batch_size: SizeType,
}

impl RaBitQAutoTuneSettings {
    fn from_ini(ini: &IniReader) -> Self {
        let enabled = ini.get_parameter("RaBitQAutoTune", "Enable", false)
            || ini.get_parameter("RaBitQAutoTune", "isExecute", false);
        let target_recall = ini.get_parameter("RaBitQAutoTune", "TargetRecall", 0.9_f32);
        let max_bytes_budget = ini.get_parameter("RaBitQAutoTune", "MaxBytesBudget", 0usize);
        let num_samples = if ini.does_parameter_exist("RaBitQAutoTune", "NumSamples") {
            ini.get_parameter("RaBitQAutoTune", "NumSamples", 10_000 as SizeType)
        } else {
            ini.get_parameter("RaBitQAutoTune", "TrainSamples", 10_000 as SizeType)
        };
        let test_queries = if ini.does_parameter_exist("RaBitQAutoTune", "TestQueries") {
            ini.get_parameter("RaBitQAutoTune", "TestQueries", 100usize)
        } else {
            ini.get_parameter("RaBitQAutoTune", "NumQueries", 100usize)
        };
        let result_count = ini.get_parameter("RaBitQAutoTune", "ResultCount", 10usize);
        let oversample_factor = ini
            .get_parameter("RaBitQAutoTune", "OversampleFactor", 1usize)
            .max(1);
        let batch_size = ini
            .get_parameter("RaBitQAutoTune", "BatchSize", 1_000_000 as SizeType)
            .max(1);

        Self {
            enabled,
            target_recall,
            max_bytes_budget,
            num_samples: num_samples.max(1),
            test_queries: test_queries.max(1),
            result_count: result_count.max(1),
            oversample_factor,
            batch_size,
        }
    }
}

fn select_top_k_indices(scores: &mut Vec<(SizeType, f32)>, k: usize) -> Vec<SizeType> {
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }
    let cmp = |a: &(SizeType, f32), b: &(SizeType, f32)| -> CmpOrdering {
        a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
    };
    let eff_k = k.min(scores.len());
    if eff_k < scores.len() {
        scores.select_nth_unstable_by(eff_k - 1, cmp);
        scores.truncate(eff_k);
    }
    scores.sort_unstable_by(cmp);
    scores.iter().map(|&(vid, _)| vid).collect()
}

#[allow(clippy::too_many_arguments)]
fn evaluate_oversampled_adc_recall(
    quantizer: &RaBitQQuantizer,
    base: &[f32],
    num_base: usize,
    queries: &[f32],
    num_queries: usize,
    truth: &[Vec<SizeType>],
    result_count: usize,
    _oversample_factor: usize,
    threads: usize,
) -> SptagResult<f32> {
    // Evaluate ADC Recall@`result_count` directly so indexes without a separate raw-float
    // reranking store (`BktIndex<u8>`, `KdtIndex<u8>`, quantized `SpannIndex<u8>`) meet `TargetRecall`.
    RaBitQAutoTuner::evaluate_bits(
        quantizer,
        base,
        num_base,
        queries,
        num_queries,
        truth,
        result_count,
        threads,
    )
}

struct AutoTunePipelineOutput {
    quantizer: Arc<RaBitQQuantizer>,
    selected_bits: u8,
    selected_recall: f32,
    code_dim: DimensionType,
    quantizer_path: PathBuf,
    preserved_meta: Option<Arc<dyn MetadataSet>>,
}

fn run_rabitq_autotune_pipeline(
    tune: &RaBitQAutoTuneSettings,
    reader_opts: &ReaderOptions,
    source_input_files: &str,
    dist_method: DistCalcMethod,
    output_folder: &Path,
    quan_output_path: &Path,
) -> SptagResult<AutoTunePipelineOutput>
{
    let mut vector_reader = create_vector_reader(reader_opts.clone())?;
    vector_reader.load_file(source_input_files)?;
    let train_set = vector_reader.get_vector_set(0, tune.num_samples)?;
    let preserved_meta = vector_reader.get_metadata_set()?;
    if train_set.count() <= 0 || train_set.dimension() <= 0 {
        return Err(ErrorCode::EmptyData);
    }

    let dim = train_set.dimension();
    let dim_u = dim as usize;
    let n_base = train_set.count() as usize;
    let base_f32 = vector_set_to_f32(&train_set)?;
    let threads = (reader_opts.thread_num as usize).max(1);

    fs::create_dir_all(output_folder).map_err(|_| ErrorCode::FailedCreateFile)?;

    let (selected_quantizer, selected_bits, selected_recall, code_dim) =
        if tune.max_bytes_budget == 0 && tune.oversample_factor <= 1 {
            let res = RaBitQAutoTuner::run(
                &base_f32,
                n_base,
                dim,
                tune.test_queries,
                tune.result_count,
                threads,
                tune.target_recall,
                dist_method,
                output_folder,
            )?;
            (
                res.quantizer,
                res.selected_bits,
                res.recall,
                res.code_dimension,
            )
        } else {
            let mut centroid_model = RaBitQQuantizer::new(dim, 8, false)?;
            centroid_model.train(&base_f32, n_base)?;

            let mut max_bits: u8 = 8;
            if tune.max_bytes_budget > 0 {
                max_bits = 0;
                for b in 1..=8u8 {
                    let cand = centroid_model.clone_with_bits(b)?;
                    if (cand.num_subvectors() as usize) <= tune.max_bytes_budget {
                        max_bits = b;
                    }
                }
                if max_bits == 0 {
                    return Err(ErrorCode::Fail);
                }
            }

            let actual_queries = tune.test_queries.min(n_base);
            let queries = &base_f32[..actual_queries * dim_u];
            let eff_k = tune.result_count.min(n_base);

            let mut truth = Vec::with_capacity(actual_queries);
            for qi in 0..actual_queries {
                let q_bytes_off = qi * dim_u * 4;
                let _ = q_bytes_off;
                let q_slice = &queries[qi * dim_u..(qi + 1) * dim_u];
                let mut scores = Vec::with_capacity(n_base);
                for j in 0..n_base {
                    let b_slice = &base_f32[j * dim_u..(j + 1) * dim_u];
                    let dist = match dist_method {
                        DistCalcMethod::L2 => {
                            let mut s = 0.0_f32;
                            for (&a, &b) in q_slice.iter().zip(b_slice.iter()) {
                                let d = a - b;
                                s += d * d;
                            }
                            s
                        }
                        _ => {
                            let mut qa = Vec::with_capacity(dim_u * 4);
                            let mut ba = Vec::with_capacity(dim_u * 4);
                            for &v in q_slice {
                                qa.extend_from_slice(&v.to_le_bytes());
                            }
                            for &v in b_slice {
                                ba.extend_from_slice(&v.to_le_bytes());
                            }
                            compute_raw_bytes_distance(
                                &qa,
                                &ba,
                                VectorValueType::Float,
                                dim,
                                dist_method,
                            )
                        }
                    };
                    scores.push((j as SizeType, dist));
                }
                truth.push(select_top_k_indices(&mut scores, eff_k));
            }

            // Binary-search minimum bits in 1..=max_bits meeting target_recall.
            let mut low: i32 = 1;
            let mut high: i32 = max_bits as i32;
            let mut best_bits: u8 = 0;
            let mut best_recall: f32 = 0.0;
            let mut best_quant: Option<RaBitQQuantizer> = None;

            while low <= high {
                let mid = low + (high - low) / 2;
                let cand = centroid_model.clone_with_bits(mid as u8)?;
                let r = evaluate_oversampled_adc_recall(
                    &cand,
                    &base_f32,
                    n_base,
                    queries,
                    actual_queries,
                    &truth,
                    tune.result_count,
                    tune.oversample_factor,
                    threads,
                )?;
                if r >= tune.target_recall {
                    best_bits = mid as u8;
                    best_recall = r;
                    best_quant = Some(cand);
                    high = mid - 1;
                } else {
                    low = mid + 1;
                }
            }

            let chosen = best_quant.ok_or(ErrorCode::Fail)?;
            let cdim = chosen.num_subvectors();
            let q_arc = Arc::new(chosen);

            let legacy_path = output_folder.join(AUTO_TUNED_QUANTIZER_FILENAME);
            let f_leg = File::create(&legacy_path).map_err(|_| ErrorCode::DiskIOFail)?;
            let mut w_leg = BufWriter::new(f_leg);
            q_arc.save_quantizer(&mut w_leg)?;
            w_leg.flush().map_err(|_| ErrorCode::DiskIOFail)?;

            (q_arc, best_bits, best_recall, cdim)
        };

    // Save `auto_tuned_quantizer.bin` in `output_folder` (in addition to `rabitq_auto_quantizer.bin`).
    let auto_tuned_path = output_folder.join(AUTO_TUNED_MODEL_NAME);
    {
        let file = File::create(&auto_tuned_path).map_err(|_| ErrorCode::DiskIOFail)?;
        let mut writer = BufWriter::new(file);
        selected_quantizer.save_quantizer(&mut writer)?;
        writer.flush().map_err(|_| ErrorCode::DiskIOFail)?;
    }

    // Stream-quantize all input vectors into `quan_output_path` in `DEFAULT` binary format.
    if let Some(parent) = quan_output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    {
        let file = File::create(quan_output_path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        let zero_count: SizeType = 0;
        write_size_type_le(&mut writer, zero_count)?;
        writer.write_all(&code_dim.to_le_bytes())?;

        selected_quantizer.set_enable_adc(true);
        let mut code_buf = vec![0u8; code_dim as usize];
        let mut written: SizeType = 0;
        let mut start: SizeType = 0;

        loop {
            let batch = vector_reader.get_vector_set(start, start + tune.batch_size)?;
            if batch.count() <= 0 {
                break;
            }
            if batch.value_type() == VectorValueType::Float {
                for i in 0..batch.count() {
                    let raw = batch.get_vector(i).ok_or(ErrorCode::LackOfInputs)?;
                    selected_quantizer.quantize_vector(raw, &mut code_buf, false);
                    writer.write_all(&code_buf)?;
                }
            } else {
                let batch_f32 = vector_set_to_f32(&batch)?;
                let d_u = batch.dimension() as usize;
                let mut f32_bytes = vec![0u8; d_u * 4];
                for i in 0..(batch.count() as usize) {
                    for (j, &v) in batch_f32[i * d_u..(i + 1) * d_u].iter().enumerate() {
                        f32_bytes[j * 4..(j + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                    selected_quantizer.quantize_vector(&f32_bytes, &mut code_buf, false);
                    writer.write_all(&code_buf)?;
                }
            }
            written += batch.count();
            if batch.count() < tune.batch_size {
                break;
            }
            start += tune.batch_size;
        }
        writer.flush()?;

        // Backpatch final vector count at byte offset 0.
        let mut patch_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(quan_output_path)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        patch_file.seek(SeekFrom::Start(0))?;
        write_size_type_le(&mut patch_file, written)?;
        patch_file.flush()?;
    }

    Ok(AutoTunePipelineOutput {
        quantizer: selected_quantizer,
        selected_bits,
        selected_recall,
        code_dim,
        quantizer_path: auto_tuned_path,
        preserved_meta,
    })
}

/// Runs `index_builder` from CLI arguments.
pub fn run_cli<I, S>(args: I) -> SptagResult<BuilderRunReport>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let opts = BuilderOptions::parse_from_iter(args)?;
    run_with_report(&opts)
}

/// Executes `index_builder` with the given `BuilderOptions`.
pub fn run(options: &BuilderOptions) -> SptagResult<()> {
    run_with_report(options).map(|_| ())
}

/// Executes `index_builder` and returns a `BuilderRunReport` with index & auto-tuning details.
pub fn run_with_report(options: &BuilderOptions) -> SptagResult<BuilderRunReport> {
    if options.output_folder.is_empty() || options.index_algo_type == IndexAlgoType::Undefined {
        return Err(ErrorCode::FailedParseValue);
    }

    let mut ini = IniReader::new();
    if !options.builder_config_file.is_empty() {
        ini.load_ini_file(&options.builder_config_file)?;
    }
    apply_overrides_to_ini(&mut ini, &options.overrides);

    let mut eff_value_type = options.input_value_type;
    let mut eff_dim = options.dimension;
    let mut eff_file_type = options.input_file_type;
    let mut eff_input_files = options.input_files.clone();

    if eff_input_files.is_empty() && ini.does_parameter_exist("Base", "ValueType") {
        eff_value_type = ini.get_parameter("Base", "ValueType", VectorValueType::Undefined);
        if eff_value_type == VectorValueType::Undefined {
            return Err(ErrorCode::FailedParseValue);
        }
    }

    let output_folder = PathBuf::from(&options.output_folder);
    let mut quantizer_file = options.quantizer_file.clone();
    let mut loaded_quantizer: Option<Arc<dyn IQuantizer>> = None;
    let mut auto_tuned_bits: Option<u8> = None;
    let mut auto_tuned_recall: Option<f32> = None;
    let mut preloaded_meta: Option<Arc<dyn MetadataSet>> = None;

    let tune_settings = RaBitQAutoTuneSettings::from_ini(&ini);
    if quantizer_file.is_empty() && tune_settings.enabled {
        let source_path = if eff_input_files.is_empty() {
            ini.get_parameter("Base", "VectorPath", String::new())
        } else {
            eff_input_files.clone()
        };
        if source_path.is_empty() {
            return Err(ErrorCode::LackOfInputs);
        }

        let source_file_type = if eff_input_files.is_empty() {
            ini.get_parameter("Base", "VectorType", eff_file_type)
        } else {
            eff_file_type
        };
        let source_dim = if eff_dim > 0 {
            eff_dim
        } else {
            ini.get_parameter("Base", "Dim", 0 as DimensionType)
        };

        let mut dist_method =
            ini.get_parameter("Index", "DistCalcMethod", DistCalcMethod::Undefined);
        if dist_method == DistCalcMethod::Undefined {
            dist_method = ini.get_parameter("Base", "DistCalcMethod", DistCalcMethod::Undefined);
        }
        if dist_method == DistCalcMethod::Undefined {
            dist_method = DistCalcMethod::L2;
        }

        let quan_path = if eff_input_files.is_empty() {
            let base_vp = ini.get_parameter("Base", "VectorPath", "vectors.bin".to_string());
            PathBuf::from(format!("{base_vp}.quan"))
        } else {
            let first_part = str_utils::split_string(&eff_input_files, ",")
                .into_iter()
                .next()
                .unwrap_or_else(|| eff_input_files.clone());
            // Place `.quan` inside `output_folder` when possible to avoid polluting read-only input dirs,
            // unless input has comma-paired metadata paths where replacing the prefix matches C++.
            let fname = Path::new(&first_part)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("vectors.bin");
            output_folder.join(format!("{fname}.quan"))
        };

        let reader_opts = ReaderOptions::new(eff_value_type, source_dim, source_file_type)
            .with_delimiter(options.vector_delimiter.clone())
            .with_threads(options.thread_num)
            .with_normalized(options.normalized);

        let tuned = run_rabitq_autotune_pipeline(
            &tune_settings,
            &reader_opts,
            &source_path,
            dist_method,
            &output_folder,
            &quan_path,
        )?;

        auto_tuned_bits = Some(tuned.selected_bits);
        auto_tuned_recall = Some(tuned.selected_recall);
        quantizer_file = tuned.quantizer_path.to_string_lossy().to_string();
        loaded_quantizer = Some(tuned.quantizer);
        preloaded_meta = tuned.preserved_meta;
        let code_dim = tuned.code_dim;

        let quan_str = quan_path.to_string_lossy().to_string();
        if eff_input_files.is_empty() {
            ini.set_parameter("Base", "VectorPath", &quan_str);
            ini.set_parameter("Base", "VectorType", "DEFAULT");
            ini.set_parameter("Base", "ValueType", "UInt8");
            ini.set_parameter("Base", "Dim", code_dim.to_string());
        } else {
            let parts = str_utils::split_string(&eff_input_files, ",");
            if parts.len() >= 3 {
                eff_input_files = format!("{},{},{}", quan_str, parts[1], parts[2]);
            } else {
                eff_input_files = quan_str;
            }
            eff_file_type = VectorFileType::DEFAULT;
        }
        eff_value_type = VectorValueType::UInt8;
        eff_dim = code_dim;
    }

    if loaded_quantizer.is_none() && !quantizer_file.is_empty() {
        let q = load_quantizer_from_file(Path::new(&quantizer_file))?
            .ok_or(ErrorCode::FailedParseValue)?;
        loaded_quantizer = Some(q);
    }

    // If a RaBitQ quantizer is active, ensure `DistCalcMethod` is set when unspecified (`InnerProduct` for compact v7, `L2` otherwise).
    if let Some(q) = loaded_quantizer
        .as_ref()
        .filter(|q| q.quantizer_type() == crate::Core::QuantizerType::RaBitQQuantizer)
    {
        let default_dist = if q.is_compact_ip() {
            "InnerProduct"
        } else {
            "L2"
        };
        if !ini.does_parameter_exist("Index", "DistCalcMethod") {
            ini.set_parameter("Index", "DistCalcMethod", default_dist);
        }
        if !ini.does_parameter_exist("Base", "DistCalcMethod") {
            ini.set_parameter("Base", "DistCalcMethod", default_dist);
        }
    }

    // Quantized indexes in SPTAG store u8 codewords (`BktIndex<u8>`, `KdtIndex<u8>`, `SpannIndex<u8>`).
    let index_value_type = if loaded_quantizer.is_some() {
        VectorValueType::UInt8
    } else {
        eff_value_type
    };

    let sections = ["Base", "SelectHead", "BuildHead", "BuildSSDIndex", "Index"];
    for sec in sections {
        if !ini.does_parameter_exist(sec, "NumberOfThreads") {
            ini.set_parameter(sec, "NumberOfThreads", options.thread_num.to_string());
        }
    }

    let num_built: SizeType;
    let stored_dim: DimensionType;

    if eff_input_files.is_empty() {
        // Config-driven build (e.g. SPANN `[Base] VectorPath=...`).
        if options.index_algo_type == IndexAlgoType::SPANN {
            let spann = create_spann_instance(index_value_type).ok_or(ErrorCode::Fail)?;
            if let Some(q) = &loaded_quantizer {
                q.set_enable_adc(false);
                spann.set_quantizer(Some(q.clone()));
                if let Some(fname) = Path::new(&quantizer_file)
                    .file_name()
                    .and_then(|s| s.to_str())
                {
                    let _ = spann.set_parameter("QuantizerFilePath", fname, Some("Base"));
                }
            }
            for sec in sections {
                for (k, v) in ini.get_parameters(sec) {
                    spann.set_parameter(k, v, Some(sec))?;
                }
            }
            spann.build_index_from_options(options.normalized)?;
            spann.save_index_to_folder(&output_folder)?;
            num_built = spann.get_num_samples();
            stored_dim = spann.get_feature_dim();
        } else {
            return Err(ErrorCode::LackOfInputs);
        }
    } else {
        if eff_dim <= 0 && eff_file_type == VectorFileType::TXT {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        let reader_opts = ReaderOptions::new(eff_value_type, eff_dim, eff_file_type)
            .with_delimiter(options.vector_delimiter.clone())
            .with_threads(options.thread_num)
            .with_normalized(options.normalized);
        let mut reader = create_vector_reader(reader_opts)?;
        reader.load_file(&eff_input_files)?;
        let vecset = reader.get_all_vectors()?;
        if vecset.count() <= 0 {
            return Err(ErrorCode::EmptyData);
        }

        let metadata: Option<Arc<dyn MetadataSet>> =
            if let (Some(mf), Some(mif)) = (&options.metadata_file, &options.metadata_index_file) {
                Some(Arc::new(FileMetadataSet::open(mf, mif)?))
            } else if let Some(m) = reader.get_metadata_set()? {
                Some(m)
            } else {
                preloaded_meta
            };

        let index_builder =
            create_any_index(options.index_algo_type, index_value_type).ok_or(ErrorCode::Fail)?;

        if let Some(q) = &loaded_quantizer {
            // Keep ADC disabled while building SDC graph edges on quantized codes, unless auto-tuned
            // or configured; `BktIndex` / `KdtIndex` use `l2_distance_sdc` for stored-to-stored edges.
            if auto_tuned_bits.is_none() {
                q.set_enable_adc(false);
            }
            index_builder.set_quantizer(Some(q.clone()));
            if auto_tuned_bits.is_some() {
                let _ = index_builder.set_parameter(
                    "QuantizerFilePath",
                    AUTO_TUNED_MODEL_NAME,
                    Some("Index"),
                );
            }
        }

        for sec in sections {
            for (k, v) in ini.get_parameters(sec) {
                index_builder.set_parameter(k, v, Some(sec))?;
            }
        }

        match options.index_algo_type {
            IndexAlgoType::BKT | IndexAlgoType::KDT => {
                if metadata.is_some() || options.meta_mapping {
                    index_builder.add_index(
                        vecset.data(),
                        vecset.count(),
                        vecset.dimension(),
                        metadata,
                        options.meta_mapping,
                        options.normalized,
                    )?;
                } else {
                    index_builder.build_index(
                        vecset.data(),
                        vecset.count(),
                        vecset.dimension(),
                        options.normalized,
                    )?;
                }
            }
            IndexAlgoType::SPANN => {
                if metadata.is_some() {
                    index_builder.set_metadata(metadata);
                }
                index_builder.build_index(
                    vecset.data(),
                    vecset.count(),
                    vecset.dimension(),
                    options.normalized,
                )?;
            }
            IndexAlgoType::Undefined => return Err(ErrorCode::FailedParseValue),
        }

        index_builder.save_index_to_folder(&output_folder)?;
        num_built = index_builder.get_num_samples();
        stored_dim = index_builder.get_feature_dim();
    }

    let quantizer_path = if quantizer_file.is_empty() {
        None
    } else {
        Some(PathBuf::from(&quantizer_file))
    };

    tracing::info!(
        "Index built and saved to {:?} (algo={}, vectors={}, dim={})",
        output_folder,
        options.index_algo_type.to_sptag_string(),
        num_built,
        stored_dim
    );

    Ok(BuilderRunReport {
        output_folder,
        num_vectors: num_built,
        stored_dimension: stored_dim,
        auto_tuned_bits,
        auto_tuned_recall,
        quantizer_path,
    })
}
