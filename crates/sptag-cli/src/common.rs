//! Shared CLI utilities: legacy SPTAG argument normalization, `Section.Key=Value` overrides,
//! latency/metric percentile calculations, binary result I/O, and deterministic RNG.

use serde::{Deserialize, Serialize};
use sptag_common::{
    BasicVectorSet, DimensionType, DistCalcMethod, ErrorCode, IniReader, QueryResult, SizeType,
    SptagResult, TruthSet, VectorValueType, MAX_DIST,
};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Once;

static LOG_INIT: Once = Once::new();

/// Initializes `tracing_subscriber` once per process.
pub fn init_cli_logging() {
    LOG_INIT.call_once(|| {
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .try_init();
    });
}

/// Represents a CLI `Section.Key=Value` (or global `Key=Value`) INI parameter override.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IniOverride {
    pub section: String,
    pub key: String,
    pub value: String,
}

impl IniOverride {
    pub fn new(
        section: impl Into<String>,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        Self {
            section: section.into(),
            key: key.into(),
            value: value.into(),
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let eq_idx = raw.find('=')?;
        let left = raw[..eq_idx].trim();
        if left.is_empty() {
            return None;
        }
        let value = raw[eq_idx + 1..].trim().to_string();
        if let Some(dot_idx) = left.find('.') {
            let section = left[..dot_idx].trim().to_string();
            let key = left[dot_idx + 1..].trim().to_string();
            if key.is_empty() {
                return None;
            }
            Some(Self {
                section,
                key,
                value,
            })
        } else {
            Some(Self {
                section: String::new(),
                key: left.to_string(),
                value,
            })
        }
    }
}

/// Applies `Section.Key=Value` overrides onto an `IniReader`.
pub fn apply_overrides_to_ini(ini: &mut IniReader, overrides: &[IniOverride]) {
    for ov in overrides {
        tracing::info!("Set [{}]{} = {}", ov.section, ov.key, ov.value);
        ini.set_parameter(&ov.section, &ov.key, &ov.value);
    }
}

/// Parses SPTAG boolean CLI tokens (`true`/`false`/`1`/`0`/`yes`/`no`).
pub fn parse_bool_token(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        other => Err(format!("invalid boolean value: '{other}'")),
    }
}

/// Normalizes legacy C++ `ArgumentsParser` single-dash multi-char flags (e.g. `-pq`, `-dl`, `-tk`)
/// into GNU `--long` flags for `clap`, while extracting freeform `Section.Key=Value` tokens.
pub fn preprocess_sptag_args<I, S>(
    args: I,
    legacy_flag_map: &[(&str, &str)],
    boolean_flags: &[&str],
) -> (Vec<OsString>, Vec<IniOverride>)
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let raw_vec: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let mut normalized = Vec::with_capacity(raw_vec.len());
    let mut overrides = Vec::new();

    if raw_vec.is_empty() {
        return (normalized, overrides);
    }
    normalized.push(raw_vec[0].clone());

    let mut expect_value = false;
    let mut after_double_dash = false;

    for token_os in raw_vec.into_iter().skip(1) {
        let Some(token_str) = token_os.to_str() else {
            expect_value = false;
            normalized.push(token_os);
            continue;
        };

        if after_double_dash {
            normalized.push(token_os);
            continue;
        }

        if token_str == "--" {
            after_double_dash = true;
            expect_value = false;
            normalized.push(token_os);
            continue;
        }

        // Check if this token is a flag (note: negative numbers like "-1" or "-0.5" are values, not flags).
        let looks_like_negative_number = token_str.starts_with('-')
            && token_str.len() > 1
            && token_str.as_bytes()[1].is_ascii_digit();

        if expect_value {
            // For boolean flags (`num_args = 0..=1`), the next token is only consumed as its value
            // if it actually parses as a bool token (`true`/`false`/`1`/`0`).
            expect_value = false;
            normalized.push(token_os);
            continue;
        }

        if token_str.starts_with('-') && !looks_like_negative_number {
            let mut rewritten = token_str.to_string();
            if !token_str.starts_with("--") {
                for &(legacy, canonical) in legacy_flag_map {
                    if token_str == legacy {
                        rewritten = canonical.to_string();
                        break;
                    } else if let Some(rest) = token_str.strip_prefix(legacy) {
                        if rest.starts_with('=') {
                            rewritten = format!("{canonical}{rest}");
                            break;
                        }
                    }
                }
            }

            let has_inline_eq = rewritten.contains('=');
            let flag_head = rewritten.split('=').next().unwrap_or(&rewritten);
            let is_bool_flag = boolean_flags
                .iter()
                .any(|bf| bf.eq_ignore_ascii_case(flag_head));
            let is_help_or_version =
                flag_head == "-h" || flag_head == "--help" || flag_head == "-V" || flag_head == "--version";

            if !has_inline_eq && !is_bool_flag && !is_help_or_version {
                expect_value = true;
            }

            normalized.push(OsString::from(rewritten));
            continue;
        }

        // Non-flag token: check if it is a `Section.Key=Value` or `Key=Value` override.
        if token_str.contains('=') {
            if let Some(ov) = IniOverride::parse(token_str) {
                overrides.push(ov);
                continue;
            }
        }

        normalized.push(token_os);
    }

    (normalized, overrides)
}

/// Summary of latency or count distributions (`Avg`, `50%`, `90%`, `95%`, `99%`, `99.9%`, `Max`/`Min`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PercentileSummary {
    pub count: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub p99_9: f64,
    pub max: f64,
}

impl PercentileSummary {
    pub fn from_f64_slice(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mut sorted: Vec<f64> = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let sum: f64 = sorted.iter().sum();
        let mean = sum / (n as f64);
        let var: f64 = sorted
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (n as f64);

        let idx = |ratio: f64| -> usize { ((n as f64 * ratio) as usize).min(n - 1) };

        Self {
            count: n,
            mean,
            std_dev: var.sqrt(),
            min: sorted[0],
            p50: sorted[idx(0.50)],
            p90: sorted[idx(0.90)],
            p95: sorted[idx(0.95)],
            p99: sorted[idx(0.99)],
            p99_9: sorted[idx(0.999)],
            max: sorted[n - 1],
        }
    }

    pub fn from_f32_slice(values: &[f32]) -> Self {
        let vals_f64: Vec<f64> = values.iter().map(|&v| v as f64).collect();
        Self::from_f64_slice(&vals_f64)
    }

    /// Formats a percentile distribution table matching C++ `PrintPercentiles`.
    pub fn format_distribution(values: &[f64], reverse: bool) -> String {
        if values.is_empty() {
            return "Avg\t50tiles\t90tiles\t95tiles\t99tiles\t99.9tiles\tMax\n0.000\t0.000\t0.000\t0.000\t0.000\t0.000\t0.000".to_string();
        }
        let mut collects = values.to_vec();
        if reverse {
            collects.sort_by(|a, b| b.total_cmp(a));
        } else {
            collects.sort_by(|a, b| a.total_cmp(b));
        }
        let n = collects.len();
        let avg = collects.iter().sum::<f64>() / (n as f64);
        let idx = |ratio: f64| -> usize { ((n as f64 * ratio) as usize).min(n - 1) };
        let tail_label = if reverse { "Min" } else { "Max" };
        format!(
            "Avg\t50tiles\t90tiles\t95tiles\t99tiles\t99.9tiles\t{}\n{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
            tail_label,
            avg,
            collects[idx(0.50)],
            collects[idx(0.90)],
            collects[idx(0.95)],
            collects[idx(0.99)],
            collects[idx(0.999)],
            collects[n - 1]
        )
    }
}

#[inline]
#[allow(clippy::unnecessary_cast)]
pub fn write_size_type_le(writer: &mut dyn Write, val: SizeType) -> SptagResult<()> {
    if std::mem::size_of::<SizeType>() == 8 {
        writer.write_all(&(val as i64).to_le_bytes())?;
    } else {
        writer.write_all(&(val as i32).to_le_bytes())?;
    }
    Ok(())
}

#[inline]
#[allow(clippy::unnecessary_cast)]
pub fn read_size_type_le(reader: &mut dyn Read) -> SptagResult<SizeType> {
    if std::mem::size_of::<SizeType>() == 8 {
        let mut buf = [0u8; 8];
        reader.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf) as SizeType)
    } else {
        let mut buf = [0u8; 4];
        reader.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf) as SizeType)
    }
}

/// Writes binary search results matching C++ `SSDIndex::OutputResult` / `IndexSearcher` format `1`:
/// `[num_queries: i32 (LE)][result_num: i32 (LE)]` followed by `num_queries * result_num` pairs
/// of `[vid: i32 (LE)][dist: f32 (LE)]`.
pub fn write_binary_query_results(
    path: &Path,
    results: &[QueryResult],
    result_num: usize,
) -> SptagResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);

    let q_count = results.len() as i32;
    let k_i32 = result_num as i32;
    writer
        .write_all(&q_count.to_le_bytes())
        .map_err(|_| ErrorCode::DiskIOFail)?;
    writer
        .write_all(&k_i32.to_le_bytes())
        .map_err(|_| ErrorCode::DiskIOFail)?;

    for qr in results {
        for j in 0..result_num {
            #[allow(clippy::unnecessary_cast)]
            let (vid, dist) = qr
                .results
                .get(j)
                .map(|r| (r.vid as i32, r.dist))
                .unwrap_or((-1, MAX_DIST));
            writer
                .write_all(&vid.to_le_bytes())
                .map_err(|_| ErrorCode::DiskIOFail)?;
            writer
                .write_all(&dist.to_le_bytes())
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
    }
    writer.flush().map_err(|_| ErrorCode::DiskIOFail)?;
    Ok(())
}

/// Reads binary search results written by `write_binary_query_results`.
pub fn read_binary_query_results(path: &Path) -> SptagResult<Vec<Vec<(i32, f32)>>> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr)?;
    let num_queries = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let k = i32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if num_queries < 0 || k < 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    let nq = num_queries as usize;
    let ku = k as usize;
    let mut all = Vec::with_capacity(nq);
    let mut pair_buf = [0u8; 8];
    for _ in 0..nq {
        let mut row = Vec::with_capacity(ku);
        for _ in 0..ku {
            reader.read_exact(&mut pair_buf)?;
            let vid = i32::from_le_bytes([pair_buf[0], pair_buf[1], pair_buf[2], pair_buf[3]]);
            let dist = f32::from_le_bytes([pair_buf[4], pair_buf[5], pair_buf[6], pair_buf[7]]);
            row.push((vid, dist));
        }
        all.push(row);
    }
    Ok(all)
}

/// Converts any `BasicVectorSet` (`Int8`, `UInt8`, `Int16`, `Float`) into a flat `Vec<f32>`.
pub fn vector_set_to_f32(vs: &BasicVectorSet) -> SptagResult<Vec<f32>> {
    match vs.value_type() {
        VectorValueType::Float => vs
            .as_slice::<f32>()
            .map(|s| s.to_vec())
            .ok_or(ErrorCode::FailedParseValue),
        VectorValueType::Int8 => vs
            .as_slice::<i8>()
            .map(|s| s.iter().map(|&v| v as f32).collect())
            .ok_or(ErrorCode::FailedParseValue),
        VectorValueType::UInt8 => vs
            .as_slice::<u8>()
            .map(|s| s.iter().map(|&v| v as f32).collect())
            .ok_or(ErrorCode::FailedParseValue),
        VectorValueType::Int16 => vs
            .as_slice::<i16>()
            .map(|s| s.iter().map(|&v| v as f32).collect())
            .ok_or(ErrorCode::FailedParseValue),
        VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
    }
}

/// Type-dispatched wrapper around `TruthSet::generate_truth` for all `VectorValueType`s.
pub fn generate_truth_any(
    query_set: &BasicVectorSet,
    vector_set: &BasicVectorSet,
    dist_method: DistCalcMethod,
    k: usize,
    quantizer: Option<&dyn sptag_common::IQuantizer>,
    threads: usize,
) -> SptagResult<TruthSet> {
    let val_type = query_set.value_type();
    match val_type {
        VectorValueType::Int8 => {
            sptag_common::generate_truth::<i8>(query_set, vector_set, dist_method, k, quantizer, threads)
        }
        VectorValueType::UInt8 => {
            sptag_common::generate_truth::<u8>(query_set, vector_set, dist_method, k, quantizer, threads)
        }
        VectorValueType::Int16 => {
            sptag_common::generate_truth::<i16>(query_set, vector_set, dist_method, k, quantizer, threads)
        }
        VectorValueType::Float => {
            sptag_common::generate_truth::<f32>(query_set, vector_set, dist_method, k, quantizer, threads)
        }
        VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
    }
}

/// Computes exact scalar distance between two raw byte slices of `value_type` and `dim`.
pub fn compute_raw_bytes_distance(
    a: &[u8],
    b: &[u8],
    value_type: VectorValueType,
    dim: DimensionType,
    method: DistCalcMethod,
) -> f32 {
    let d = dim.max(0) as usize;
    match value_type {
        VectorValueType::Float => {
            let mut acc = 0.0_f32;
            match method {
                DistCalcMethod::L2 => {
                    for i in 0..d {
                        let o = i * 4;
                        let xa = f32::from_le_bytes([a[o], a[o + 1], a[o + 2], a[o + 3]]);
                        let xb = f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
                        let diff = xa - xb;
                        acc += diff * diff;
                    }
                    acc
                }
                DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
                    for i in 0..d {
                        let o = i * 4;
                        let xa = f32::from_le_bytes([a[o], a[o + 1], a[o + 2], a[o + 3]]);
                        let xb = f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
                        acc += xa * xb;
                    }
                    1.0 - acc
                }
                DistCalcMethod::Undefined => MAX_DIST,
            }
        }
        VectorValueType::Int8 => {
            let mut acc = 0.0_f32;
            match method {
                DistCalcMethod::L2 => {
                    for i in 0..d {
                        let diff = (a[i] as i8 as f32) - (b[i] as i8 as f32);
                        acc += diff * diff;
                    }
                    acc
                }
                DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
                    for i in 0..d {
                        acc += (a[i] as i8 as f32) * (b[i] as i8 as f32);
                    }
                    (127.0 * 127.0) - acc
                }
                DistCalcMethod::Undefined => MAX_DIST,
            }
        }
        VectorValueType::UInt8 => {
            let mut acc = 0.0_f32;
            match method {
                DistCalcMethod::L2 => {
                    for i in 0..d {
                        let diff = (a[i] as f32) - (b[i] as f32);
                        acc += diff * diff;
                    }
                    acc
                }
                DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
                    for i in 0..d {
                        acc += (a[i] as f32) * (b[i] as f32);
                    }
                    (255.0 * 255.0) - acc
                }
                DistCalcMethod::Undefined => MAX_DIST,
            }
        }
        VectorValueType::Int16 => {
            let mut acc = 0.0_f32;
            match method {
                DistCalcMethod::L2 => {
                    for i in 0..d {
                        let o = i * 2;
                        let xa = i16::from_le_bytes([a[o], a[o + 1]]) as f32;
                        let xb = i16::from_le_bytes([b[o], b[o + 1]]) as f32;
                        let diff = xa - xb;
                        acc += diff * diff;
                    }
                    acc
                }
                DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
                    for i in 0..d {
                        let o = i * 2;
                        let xa = i16::from_le_bytes([a[o], a[o + 1]]) as f32;
                        let xb = i16::from_le_bytes([b[o], b[o + 1]]) as f32;
                        acc += xa * xb;
                    }
                    (32767.0 * 32767.0) - acc
                }
                DistCalcMethod::Undefined => MAX_DIST,
            }
        }
        VectorValueType::Undefined => MAX_DIST,
    }
}

/// Lightweight deterministic SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper_exclusive
        }
    }

    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}
