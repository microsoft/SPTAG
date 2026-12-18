//! Port of `AnnService/src/Quantizer/main.cpp` & `inc/Quantizer/Training.h` (`quantizer`).
//!
//! Supports training and vector quantization for `PQQuantizer`, `OPQQuantizer`, and
//! `RaBitQQuantizer`, saving quantizer binary models, quantized `UInt8` vectors, optional
//! uncompressed vectors, reconstructed vectors, and metadata files.

use crate::Helper::arguments_parser::{parse_bool_token, preprocess_sptag_args};
use clap::Parser;
use crate::Core::{
    create_vector_reader, BasicVectorSet, DimensionType, DistCalcMethod, ErrorCode, IQuantizer,
    QuantizerType, ReaderOptions, SizeType, SptagResult, VectorElement, VectorFileType,
    VectorSetReader, VectorValueType,
};
use crate::Quantizer::{
    load_quantizer_from_file, train_opq_with_options, train_pq_with_options, train_rabitq,
    OPQTrainOptions, PQTrainOptions,
};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const LEGACY_QUANTIZER_FLAGS: &[(&str, &str)] = &[
    ("-dd", "--dist"),
    ("-dl", "--delimiter"),
    ("-norm", "--normalized"),
    ("-om", "--outputmeta"),
    ("-omi", "--outputmetaindex"),
    ("-oq", "--outputquantizer"),
    ("-qt", "--quantizer"),
    ("-qd", "--quantizeddim"),
    ("-rc", "--rabitq-centroids"),
    ("-ts", "--train-samples"),
    ("-debug", "--debug"),
    ("-kml", "--lambda"),
    ("-ofv", "--output-full"),
    ("-orv", "--output-reconstruct"),
];

const BOOLEAN_QUANTIZER_FLAGS: &[&str] = &["--normalized", "--debug", "--compact-ip"];

#[derive(Debug, Parser)]
#[command(
    name = "quantizer",
    about = "Train PQ / OPQ / RaBitQ quantizers and quantize vector datasets"
)]
struct QuantizerCliArgs {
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
    input_files: String,

    #[arg(short = 'o', long = "output")]
    output_file: String,

    #[arg(long = "dist", default_value = "L2")]
    dist_calc_method: String,

    #[arg(long = "outputmeta", default_value = "")]
    output_metadata_file: String,

    #[arg(long = "outputmetaindex", default_value = "")]
    output_metadata_index_file: String,

    #[arg(long = "outputquantizer", default_value = "")]
    output_quantizer_file: String,

    #[arg(short = 'q', long = "quantizer", default_value = "None")]
    quantizer_type: String,

    #[arg(long = "quantizeddim", default_value_t = -1)]
    quantized_dim: DimensionType,

    #[arg(long = "bits")]
    bits: Option<u8>,

    #[arg(
        long = "rabitq-centroids",
        visible_alias = "rabitq_centroids",
        default_value = ""
    )]
    rabitq_centroids: String,

    #[arg(
        long = "train-samples",
        visible_alias = "train_samples",
        default_value_t = 10_000
    )]
    training_samples: SizeType,

    #[arg(long = "ks", default_value_t = 256)]
    ks_per_subvector: usize,

    #[arg(long = "max-iters", default_value_t = 25)]
    max_iters: usize,

    #[arg(long = "opq-iters", default_value_t = 10)]
    opq_iters: usize,

    #[arg(long = "seed", default_value_t = 42)]
    seed: u64,

    #[arg(
        long = "debug",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    debug: bool,

    #[arg(long = "lambda", default_value_t = 0.0)]
    kmeans_lambda: f32,

    #[arg(
        long = "output-full",
        visible_alias = "output_full",
        default_value = ""
    )]
    output_full_vec_file: String,

    #[arg(
        long = "output-reconstruct",
        visible_alias = "output_reconstruct",
        default_value = ""
    )]
    output_reconstruct_vec_file: String,

    #[arg(
        long = "compact-ip",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    compact_ip: bool,
}

/// Programmatic & CLI options for `quantizer`.
#[derive(Debug, Clone)]
pub struct QuantizerOptions {
    pub input_value_type: VectorValueType,
    pub dimension: DimensionType,
    pub input_file_type: VectorFileType,
    pub vector_delimiter: String,
    pub thread_num: u32,
    pub normalized: bool,
    pub input_files: String,
    pub output_file: String,
    pub dist_calc_method: DistCalcMethod,
    pub output_full_vec_file: String,
    pub output_reconstruct_vec_file: String,
    pub output_metadata_file: String,
    pub output_metadata_index_file: String,
    pub output_quantizer_file: String,
    pub quantizer_type: QuantizerType,
    pub quantized_dim: DimensionType,
    pub bits: Option<u8>,
    pub rabitq_centroids: String,
    pub training_samples: SizeType,
    pub ks_per_subvector: usize,
    pub max_iters: usize,
    pub opq_iters: usize,
    pub seed: u64,
    pub debug: bool,
    pub kmeans_lambda: f32,
    pub compact_ip: bool,
}

impl Default for QuantizerOptions {
    fn default() -> Self {
        Self {
            input_value_type: VectorValueType::Float,
            dimension: 0,
            input_file_type: VectorFileType::TXT,
            vector_delimiter: "|".to_string(),
            thread_num: 32,
            normalized: false,
            input_files: String::new(),
            output_file: String::new(),
            dist_calc_method: DistCalcMethod::L2,
            output_full_vec_file: String::new(),
            output_reconstruct_vec_file: String::new(),
            output_metadata_file: String::new(),
            output_metadata_index_file: String::new(),
            output_quantizer_file: String::new(),
            quantizer_type: QuantizerType::None,
            quantized_dim: -1,
            bits: None,
            rabitq_centroids: String::new(),
            training_samples: 10_000,
            ks_per_subvector: 256,
            max_iters: 25,
            opq_iters: 10,
            seed: 42,
            debug: false,
            kmeans_lambda: 0.0,
            compact_ip: false,
        }
    }
}

impl QuantizerOptions {
    pub fn parse_from_iter<I, S>(args: I) -> SptagResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        let (norm_args, _overrides) =
            preprocess_sptag_args(args, LEGACY_QUANTIZER_FLAGS, BOOLEAN_QUANTIZER_FLAGS);
        let parsed =
            QuantizerCliArgs::try_parse_from(norm_args).map_err(|_| ErrorCode::FailedParseValue)?;

        let input_value_type = VectorValueType::from_str(&parsed.value_type)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let input_file_type = VectorFileType::from_str(&parsed.input_format)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let quantizer_type = QuantizerType::from_str(&parsed.quantizer_type)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let dist_calc_method = DistCalcMethod::from_str(&parsed.dist_calc_method)
            .map_err(|_| ErrorCode::FailedParseValue)?;

        Ok(Self {
            input_value_type,
            dimension: parsed.dimension,
            input_file_type,
            vector_delimiter: parsed.delimiter,
            thread_num: parsed.threads.max(1),
            normalized: parsed.normalized,
            input_files: parsed.input_files,
            output_file: parsed.output_file,
            dist_calc_method,
            output_full_vec_file: parsed.output_full_vec_file,
            output_reconstruct_vec_file: parsed.output_reconstruct_vec_file,
            output_metadata_file: parsed.output_metadata_file,
            output_metadata_index_file: parsed.output_metadata_index_file,
            output_quantizer_file: parsed.output_quantizer_file,
            quantizer_type,
            quantized_dim: parsed.quantized_dim,
            bits: parsed.bits,
            rabitq_centroids: parsed.rabitq_centroids,
            training_samples: parsed.training_samples.max(1),
            ks_per_subvector: parsed.ks_per_subvector.clamp(1, 256),
            max_iters: parsed.max_iters.max(1),
            opq_iters: parsed.opq_iters.max(1),
            seed: parsed.seed,
            debug: parsed.debug,
            kmeans_lambda: parsed.kmeans_lambda,
            compact_ip: parsed.compact_ip,
        })
    }
}

/// Result returned by `quantizer::run`.
#[derive(Clone)]
pub struct QuantizerRunReport {
    pub quantizer: Option<Arc<dyn IQuantizer>>,
    pub vectors_processed: SizeType,
    pub quantized_dimension: DimensionType,
    pub output_file: PathBuf,
    pub quantizer_file: Option<PathBuf>,
}

fn ensure_parent_dir(path_str: &str) -> SptagResult<()> {
    if path_str.is_empty() {
        return Ok(());
    }
    if let Some(parent) = Path::new(path_str).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    Ok(())
}

fn remove_if_exists(path_str: &str) {
    if !path_str.is_empty() {
        let p = Path::new(path_str);
        if p.exists() {
            let _ = fs::remove_file(p);
        }
    }
}

fn save_quantizer_to_path(quantizer: &dyn IQuantizer, path_str: &str) -> SptagResult<()> {
    if path_str.is_empty() {
        return Ok(());
    }
    ensure_parent_dir(path_str)?;
    let file = File::create(path_str).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);
    quantizer.save_quantizer(&mut writer)?;
    writer.flush()?;
    Ok(())
}

fn train_pq_for_set<T: VectorElement>(
    set: &BasicVectorSet,
    num_subvectors: DimensionType,
    ks: usize,
    opts: &PQTrainOptions,
) -> SptagResult<Arc<dyn IQuantizer>> {
    let slice = set.as_slice::<T>().ok_or(ErrorCode::FailedParseValue)?;
    let pq = train_pq_with_options(
        slice,
        set.count() as usize,
        set.dimension(),
        num_subvectors,
        ks,
        false,
        opts,
    )?;
    Ok(Arc::new(pq))
}

fn train_opq_for_set<T: VectorElement>(
    set: &BasicVectorSet,
    num_subvectors: DimensionType,
    ks: usize,
    opts: &OPQTrainOptions,
) -> SptagResult<Arc<dyn IQuantizer>> {
    let slice = set.as_slice::<T>().ok_or(ErrorCode::FailedParseValue)?;
    let opq = train_opq_with_options(
        slice,
        set.count() as usize,
        set.dimension(),
        num_subvectors,
        ks,
        false,
        opts,
    )?;
    Ok(Arc::new(opq))
}

fn load_rabitq_local_centroids(path: &str, dim: DimensionType) -> SptagResult<Vec<f32>> {
    let xvec_opts = ReaderOptions::new(VectorValueType::Float, dim, VectorFileType::XVEC);
    let mut reader = create_vector_reader(xvec_opts)?;
    if reader.load_file(path).is_ok() {
        if let Ok(vs) = reader.get_all_vectors() {
            if vs.count() > 0 && vs.dimension() == dim {
                if let Some(s) = vs.as_slice::<f32>() {
                    return Ok(s.to_vec());
                }
            }
        }
    }
    let def_opts = ReaderOptions::new(VectorValueType::Float, dim, VectorFileType::DEFAULT);
    let mut def_reader = create_vector_reader(def_opts)?;
    def_reader.load_file(path)?;
    let vs = def_reader.get_all_vectors()?;
    if vs.count() <= 0 || vs.dimension() != dim {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    vs.as_slice::<f32>()
        .map(|s| s.to_vec())
        .ok_or(ErrorCode::FailedParseValue)
}

fn convert_i8_vs_to_unit_f32(set: &BasicVectorSet) -> SptagResult<BasicVectorSet> {
    let i8_slice = set.as_slice::<i8>().ok_or(ErrorCode::FailedParseValue)?;
    let inv = 1.0_f32 / 127.0_f32;
    let f32_vec: Vec<f32> = i8_slice.iter().map(|&x| (x as f32) * inv).collect();
    BasicVectorSet::from_slice(&f32_vec, set.dimension())
}

fn quantize_and_save(
    reader: &dyn VectorSetReader,
    options: &QuantizerOptions,
    quantizer: &Arc<dyn IQuantizer>,
) -> SptagResult<SizeType> {
    let batch_size = options.training_samples.max(1);
    let threads = (options.thread_num as usize).max(1);
    let code_dim = quantizer.num_subvectors();
    let code_dim_u = code_dim.max(1) as usize;

    ensure_parent_dir(&options.output_file)?;
    ensure_parent_dir(&options.output_full_vec_file)?;
    ensure_parent_dir(&options.output_reconstruct_vec_file)?;

    remove_if_exists(&options.output_file);
    remove_if_exists(&options.output_full_vec_file);
    remove_if_exists(&options.output_reconstruct_vec_file);

    let mut total_processed: SizeType = 0;
    let mut offset: SizeType = 0;

    loop {
        let mut set = reader.get_vector_set(offset, offset + batch_size)?;
        let count = set.count();
        if count <= 0 {
            break;
        }
        let count_u = count as usize;

        if options.quantizer_type == QuantizerType::RaBitQQuantizer
            && set.value_type() == VectorValueType::Int8
        {
            set = convert_i8_vs_to_unit_f32(&set)?;
        }
        if options.normalized {
            set.normalize(threads);
        }

        let code_slots: Vec<Mutex<Vec<u8>>> = (0..count_u)
            .map(|_| Mutex::new(vec![0u8; code_dim_u]))
            .collect();
        let next_idx = AtomicUsize::new(0);
        let worker_count = threads.min(count_u.max(1));

        std::thread::scope(|s| {
            for _ in 0..worker_count {
                s.spawn(|| loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= count_u {
                        break;
                    }
                    if let Some(raw_vec) = set.get_vector(idx as SizeType) {
                        let mut dst = code_slots[idx].lock().unwrap();
                        quantizer.quantize_vector(raw_vec, &mut dst, false);
                    }
                });
            }
        });

        let mut flat_codes = Vec::with_capacity(count_u * code_dim_u);
        for slot in &code_slots {
            flat_codes.extend_from_slice(&slot.lock().unwrap());
        }
        let quantized_vs =
            BasicVectorSet::from_bytes(flat_codes, VectorValueType::UInt8, code_dim, count)?;
        quantized_vs.append_save(Path::new(&options.output_file))?;

        if !options.output_full_vec_file.is_empty() {
            set.append_save(Path::new(&options.output_full_vec_file))?;
        }

        if !options.output_reconstruct_vec_file.is_empty() {
            let rec_size = quantizer.reconstruct_size();
            let rec_slots: Vec<Mutex<Vec<u8>>> = (0..count_u)
                .map(|_| Mutex::new(vec![0u8; rec_size]))
                .collect();
            let next_rec = AtomicUsize::new(0);

            std::thread::scope(|s| {
                for _ in 0..worker_count {
                    s.spawn(|| loop {
                        let idx = next_rec.fetch_add(1, Ordering::Relaxed);
                        if idx >= count_u {
                            break;
                        }
                        if let Some(qvec) = quantized_vs.get_vector(idx as SizeType) {
                            let mut dst = rec_slots[idx].lock().unwrap();
                            quantizer.reconstruct_vector(qvec, &mut dst);
                        }
                    });
                }
            });

            let mut flat_rec = Vec::with_capacity(count_u * rec_size);
            for slot in &rec_slots {
                flat_rec.extend_from_slice(&slot.lock().unwrap());
            }
            let rec_vs = BasicVectorSet::from_bytes(
                flat_rec,
                quantizer.reconstruct_type(),
                quantizer.reconstruct_dim(),
                count,
            )?;
            rec_vs.append_save(Path::new(&options.output_reconstruct_vec_file))?;
        }

        total_processed += count;
        if count < batch_size {
            break;
        }
        offset += batch_size;
    }

    Ok(total_processed)
}

fn save_optional_metadata(reader: &dyn VectorSetReader, options: &QuantizerOptions) -> SptagResult<()> {
    if !options.output_metadata_file.is_empty() && !options.output_metadata_index_file.is_empty() {
        if let Some(meta) = reader.get_metadata_set()? {
            ensure_parent_dir(&options.output_metadata_file)?;
            ensure_parent_dir(&options.output_metadata_index_file)?;
            meta.save_to_files(
                Path::new(&options.output_metadata_file),
                Path::new(&options.output_metadata_index_file),
            )?;
        }
    }
    Ok(())
}

/// Runs `quantizer` from CLI arguments.
pub fn run_cli<I, S>(args: I) -> SptagResult<QuantizerRunReport>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let opts = QuantizerOptions::parse_from_iter(args)?;
    run(&opts)
}

/// Executes `quantizer` with the given `QuantizerOptions`.
pub fn run(options: &QuantizerOptions) -> SptagResult<QuantizerRunReport> {
    if options.input_files.is_empty() || options.output_file.is_empty() {
        return Err(ErrorCode::FailedParseValue);
    }

    let reader_opts = ReaderOptions::new(
        options.input_value_type,
        options.dimension,
        options.input_file_type,
    )
    .with_delimiter(options.vector_delimiter.clone())
    .with_threads(options.thread_num)
    .with_normalized(options.normalized);
    let mut reader = create_vector_reader(reader_opts)?;
    reader.load_file(&options.input_files)?;

    match options.quantizer_type {
        QuantizerType::None => {
            ensure_parent_dir(&options.output_file)?;
            remove_if_exists(&options.output_file);

            let batch_size = options.training_samples.max(1);
            let mut offset: SizeType = 0;
            let mut total: SizeType = 0;
            let mut out_dim: DimensionType = options.dimension;
            loop {
                let mut set = reader.get_vector_set(offset, offset + batch_size)?;
                if set.count() <= 0 {
                    break;
                }
                out_dim = set.dimension();
                if options.normalized {
                    set.normalize(options.thread_num as usize);
                }
                set.append_save(Path::new(&options.output_file))?;
                total += set.count();
                if set.count() < batch_size {
                    break;
                }
                offset += batch_size;
            }
            save_optional_metadata(reader.as_ref(), options)?;

            Ok(QuantizerRunReport {
                quantizer: None,
                vectors_processed: total,
                quantized_dimension: out_dim,
                output_file: PathBuf::from(&options.output_file),
                quantizer_file: None,
            })
        }

        QuantizerType::PQQuantizer => {
            let existing_q = if !options.output_quantizer_file.is_empty()
                && Path::new(&options.output_quantizer_file).exists()
            {
                let q = load_quantizer_from_file(Path::new(&options.output_quantizer_file))?
                    .ok_or(ErrorCode::FailedParseValue)?;
                q.set_enable_adc(false);
                Some(q)
            } else {
                None
            };

            let quantizer = if let Some(q) = existing_q {
                q
            } else {
                let mut train_set = reader.get_vector_set(0, options.training_samples)?;
                if train_set.count() <= 0 {
                    return Err(ErrorCode::EmptyData);
                }
                if options.normalized {
                    train_set.normalize(options.thread_num as usize);
                }
                let qdim = if options.quantized_dim > 0 {
                    options.quantized_dim
                } else {
                    return Err(ErrorCode::FailedParseValue);
                };
                let pq_opts = PQTrainOptions {
                    max_iters: options.max_iters,
                    training_samples: options.training_samples.max(0) as usize,
                    seed: options.seed,
                    dist_calc_method: options.dist_calc_method,
                };
                let q = match train_set.value_type() {
                    VectorValueType::Int8 => {
                        train_pq_for_set::<i8>(&train_set, qdim, options.ks_per_subvector, &pq_opts)?
                    }
                    VectorValueType::UInt8 => {
                        train_pq_for_set::<u8>(&train_set, qdim, options.ks_per_subvector, &pq_opts)?
                    }
                    VectorValueType::Int16 => train_pq_for_set::<i16>(
                        &train_set,
                        qdim,
                        options.ks_per_subvector,
                        &pq_opts,
                    )?,
                    VectorValueType::Float => train_pq_for_set::<f32>(
                        &train_set,
                        qdim,
                        options.ks_per_subvector,
                        &pq_opts,
                    )?,
                    VectorValueType::Undefined => return Err(ErrorCode::FailedParseValue),
                };
                save_quantizer_to_path(q.as_ref(), &options.output_quantizer_file)?;
                q
            };

            quantizer.set_enable_adc(false);
            let processed = quantize_and_save(reader.as_ref(), options, &quantizer)?;
            save_optional_metadata(reader.as_ref(), options)?;

            Ok(QuantizerRunReport {
                quantized_dimension: quantizer.num_subvectors(),
                quantizer: Some(quantizer),
                vectors_processed: processed,
                output_file: PathBuf::from(&options.output_file),
                quantizer_file: (!options.output_quantizer_file.is_empty())
                    .then(|| PathBuf::from(&options.output_quantizer_file)),
            })
        }

        QuantizerType::OPQQuantizer => {
            let existing_q = if !options.output_quantizer_file.is_empty()
                && Path::new(&options.output_quantizer_file).exists()
            {
                let q = load_quantizer_from_file(Path::new(&options.output_quantizer_file))?
                    .ok_or(ErrorCode::FailedParseValue)?;
                q.set_enable_adc(false);
                Some(q)
            } else {
                None
            };

            let quantizer = if let Some(q) = existing_q {
                q
            } else {
                let mut train_set = reader.get_vector_set(0, options.training_samples)?;
                if train_set.count() <= 0 {
                    return Err(ErrorCode::EmptyData);
                }
                if options.normalized {
                    train_set.normalize(options.thread_num as usize);
                }
                let qdim = if options.quantized_dim > 0 {
                    options.quantized_dim
                } else {
                    return Err(ErrorCode::FailedParseValue);
                };
                let opq_opts = OPQTrainOptions {
                    opq_iters: options.opq_iters,
                    kmeans_iters: options.max_iters,
                    training_samples: options.training_samples.max(0) as usize,
                    seed: options.seed,
                    dist_calc_method: options.dist_calc_method,
                };
                let q = match train_set.value_type() {
                    VectorValueType::Int8 => train_opq_for_set::<i8>(
                        &train_set,
                        qdim,
                        options.ks_per_subvector,
                        &opq_opts,
                    )?,
                    VectorValueType::UInt8 => train_opq_for_set::<u8>(
                        &train_set,
                        qdim,
                        options.ks_per_subvector,
                        &opq_opts,
                    )?,
                    VectorValueType::Int16 => train_opq_for_set::<i16>(
                        &train_set,
                        qdim,
                        options.ks_per_subvector,
                        &opq_opts,
                    )?,
                    VectorValueType::Float => train_opq_for_set::<f32>(
                        &train_set,
                        qdim,
                        options.ks_per_subvector,
                        &opq_opts,
                    )?,
                    VectorValueType::Undefined => return Err(ErrorCode::FailedParseValue),
                };
                save_quantizer_to_path(q.as_ref(), &options.output_quantizer_file)?;
                q
            };

            quantizer.set_enable_adc(false);
            let processed = quantize_and_save(reader.as_ref(), options, &quantizer)?;
            save_optional_metadata(reader.as_ref(), options)?;

            Ok(QuantizerRunReport {
                quantized_dimension: quantizer.num_subvectors(),
                quantizer: Some(quantizer),
                vectors_processed: processed,
                output_file: PathBuf::from(&options.output_file),
                quantizer_file: (!options.output_quantizer_file.is_empty())
                    .then(|| PathBuf::from(&options.output_quantizer_file)),
            })
        }

        QuantizerType::RaBitQQuantizer => {
            if !matches!(
                options.input_value_type,
                VectorValueType::Float | VectorValueType::Int8
            ) {
                return Err(ErrorCode::FailedParseValue);
            }

            let existing_q = if !options.output_quantizer_file.is_empty()
                && Path::new(&options.output_quantizer_file).exists()
            {
                if !options.rabitq_centroids.is_empty() {
                    return Err(ErrorCode::FailedParseValue);
                }
                let q = load_quantizer_from_file(Path::new(&options.output_quantizer_file))?
                    .ok_or(ErrorCode::FailedParseValue)?;
                if q.quantizer_type() != QuantizerType::RaBitQQuantizer {
                    return Err(ErrorCode::FailedParseValue);
                }
                Some(q)
            } else {
                None
            };

            let quantizer = if let Some(q) = existing_q {
                q
            } else {
                let raw_train = reader.get_vector_set(0, options.training_samples)?;
                let train_set = if raw_train.value_type() == VectorValueType::Int8 {
                    convert_i8_vs_to_unit_f32(&raw_train)?
                } else {
                    raw_train
                };
                if train_set.count() <= 0 {
                    return Err(ErrorCode::EmptyData);
                }
                let dim = train_set.dimension();
                let bits_raw = options.bits.map(i32::from).unwrap_or_else(|| {
                    if options.quantized_dim > 0 {
                        options.quantized_dim
                    } else {
                        2
                    }
                });
                if !(1..=8).contains(&bits_raw) {
                    return Err(ErrorCode::FailedParseValue);
                }
                let local_centroids = if !options.rabitq_centroids.is_empty() {
                    Some(load_rabitq_local_centroids(&options.rabitq_centroids, dim)?)
                } else {
                    None
                };

                let train_slice = train_set
                    .as_slice::<f32>()
                    .ok_or(ErrorCode::FailedParseValue)?;
                let mut rabitq = train_rabitq(
                    train_slice,
                    train_set.count() as usize,
                    dim,
                    bits_raw as u8,
                    options.normalized,
                    local_centroids.as_deref(),
                )?;
                if options.compact_ip {
                    if options.dist_calc_method == DistCalcMethod::L2 || local_centroids.is_some() {
                        return Err(ErrorCode::FailedParseValue);
                    }
                    rabitq.set_compact_ip(true);
                }
                let q: Arc<dyn IQuantizer> = Arc::new(rabitq);
                save_quantizer_to_path(q.as_ref(), &options.output_quantizer_file)?;
                q
            };

            quantizer.set_enable_adc(false);
            let processed = quantize_and_save(reader.as_ref(), options, &quantizer)?;
            save_optional_metadata(reader.as_ref(), options)?;

            Ok(QuantizerRunReport {
                quantized_dimension: quantizer.num_subvectors(),
                quantizer: Some(quantizer),
                vectors_processed: processed,
                output_file: PathBuf::from(&options.output_file),
                quantizer_file: (!options.output_quantizer_file.is_empty())
                    .then(|| PathBuf::from(&options.output_quantizer_file)),
            })
        }

        QuantizerType::Undefined => Err(ErrorCode::FailedParseValue),
    }
}
