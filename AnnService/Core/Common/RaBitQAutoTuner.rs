use crate::Core::Common::rabitq_quantizer::RaBitQQuantizer;
use rayon::prelude::*;
use crate::Core::{
    DimensionType, DistCalcMethod, ErrorCode, IQuantizer, SizeType, SptagResult,
};
use crate::Core::Common::compute_distance;
use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const AUTO_TUNED_QUANTIZER_FILENAME: &str = "rabitq_auto_quantizer.bin";

#[derive(Clone)]
pub struct RaBitQAutoTuneResult {
    pub selected_bits: u8,
    pub recall: f32,
    pub code_dimension: DimensionType,
    pub quantizer_path: Option<PathBuf>,
    pub quantizer: Arc<RaBitQQuantizer>,
}

#[inline]
fn cmp_dist_vid(a: &(SizeType, f32), b: &(SizeType, f32)) -> Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

fn top_k_indices(scores: &mut Vec<(SizeType, f32)>, k: usize) -> Vec<SizeType> {
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }
    let eff_k = k.min(scores.len());
    if eff_k < scores.len() {
        scores.select_nth_unstable_by(eff_k - 1, cmp_dist_vid);
        scores.truncate(eff_k);
    }
    scores.sort_unstable_by(cmp_dist_vid);
    scores.iter().map(|&(vid, _)| vid).collect()
}

/// Automatic RaBitQ bit-width selector matching `SPTAG::COMMON::RaBitQAutoTuner`.
pub struct RaBitQAutoTuner;

impl RaBitQAutoTuner {
    /// Binary-searches the minimum bit width in `1..=8` whose evaluated recall meets `target_recall`.
    pub fn select_minimum_bits<F>(target_recall: f32, mut evaluator: F) -> SptagResult<(u8, f32)>
    where
        F: FnMut(u8) -> SptagResult<f32>,
    {
        if !target_recall.is_finite() || !(0.0..=1.0).contains(&target_recall) {
            return Err(ErrorCode::FailedParseValue);
        }

        let mut selected_bits: u8 = 0;
        let mut selected_recall: f32 = 0.0;
        let mut low: i32 = 1;
        let mut high: i32 = 8;

        while low <= high {
            let bits = low + (high - low) / 2;
            let recall = evaluator(bits as u8)?;
            if !recall.is_finite() {
                return Err(ErrorCode::Fail);
            }
            if recall >= target_recall {
                selected_bits = bits as u8;
                selected_recall = recall;
                high = bits - 1;
            } else {
                low = bits + 1;
            }
        }

        if selected_bits == 0 {
            Err(ErrorCode::Fail)
        } else {
            Ok((selected_bits, selected_recall))
        }
    }

    /// Evaluates ADC recall@`result_count` of `quantizer` on `queries` against `base` ground-truth `truth`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_bits(
        quantizer: &RaBitQQuantizer,
        base: &[f32],
        num_base: usize,
        queries: &[f32],
        num_queries: usize,
        truth: &[Vec<SizeType>],
        result_count: usize,
        threads: usize,
    ) -> SptagResult<f32> {
        Self::evaluate_bits_with_distance(
            quantizer,
            base,
            num_base,
            queries,
            num_queries,
            truth,
            result_count,
            threads,
            DistCalcMethod::L2,
        )
    }

    /// Evaluates ADC recall@`result_count` under `distance` (`L2`, `Cosine`, or `InnerProduct`).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_bits_with_distance(
        quantizer: &RaBitQQuantizer,
        base: &[f32],
        num_base: usize,
        queries: &[f32],
        num_queries: usize,
        truth: &[Vec<SizeType>],
        result_count: usize,
        threads: usize,
        distance: DistCalcMethod,
    ) -> SptagResult<f32> {
        let dim = quantizer.dimension() as usize;
        if num_base == 0
            || num_queries == 0
            || result_count == 0
            || base.len() != num_base * dim
            || queries.len() != num_queries * dim
            || truth.len() != num_queries
        {
            return Err(ErrorCode::FailedParseValue);
        }

        let code_dim = quantizer.num_subvectors() as usize;
        let mut codes = vec![0u8; num_base * code_dim];
        codes
            .par_chunks_exact_mut(code_dim)
            .enumerate()
            .for_each(|(i, code_dst)| {
                let raw_slice = bytemuck::cast_slice::<f32, u8>(&base[i * dim..(i + 1) * dim]);
                quantizer.quantize_vector(raw_slice, code_dst, false);
            });

        quantizer.set_enable_adc(true);
        let q_buf_size = quantizer.quantize_size();
        let eff_k = result_count.min(num_base);
        let use_l2 = distance == DistCalcMethod::L2;

        let eval_closure = || -> Vec<f32> {
            (0..num_queries)
                .into_par_iter()
                .map(|q_idx| {
                    let mut q_code = vec![0u8; q_buf_size];
                    let q_raw =
                        bytemuck::cast_slice::<f32, u8>(&queries[q_idx * dim..(q_idx + 1) * dim]);
                    quantizer.quantize_vector(q_raw, &mut q_code, true);

                    let mut scores = Vec::with_capacity(num_base);
                    for j in 0..num_base {
                        let cand = &codes[j * code_dim..(j + 1) * code_dim];
                        let d = if use_l2 {
                            quantizer.l2_distance(&q_code, cand)
                        } else {
                            quantizer.cosine_distance(&q_code, cand)
                        };
                        scores.push((j as SizeType, d));
                    }
                    let top = top_k_indices(&mut scores, eff_k);

                    let gt = &truth[q_idx];
                    let denom = eff_k.min(gt.len());
                    if denom == 0 {
                        return 0.0;
                    }
                    let mut matches = 0usize;
                    for &truth_vid in gt.iter().take(denom) {
                        if top.contains(&truth_vid) {
                            matches += 1;
                        }
                    }
                    (matches as f32) / (denom as f32)
                })
                .collect()
        };

        let query_recalls = if threads > 0 {
            match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                Ok(pool) => pool.install(eval_closure),
                Err(_) => eval_closure(),
            }
        } else {
            eval_closure()
        };

        let sum: f64 = query_recalls.iter().map(|&r| r as f64).sum();
        Ok((sum / (num_queries as f64)) as f32)
    }

    /// Runs end-to-end RaBitQ auto-tuning and optionally writes `rabitq_auto_quantizer.bin` to `output_folder`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_optional_output(
        base: &[f32],
        num_base: usize,
        dimension: DimensionType,
        query_num: usize,
        result_count: usize,
        threads: usize,
        target_recall: f32,
        distance: DistCalcMethod,
        output_folder: Option<&Path>,
    ) -> SptagResult<RaBitQAutoTuneResult> {
        if num_base == 0
            || dimension <= 0
            || query_num == 0
            || result_count == 0
            || threads == 0
            || !target_recall.is_finite()
            || !(0.0..=1.0).contains(&target_recall)
            || distance == DistCalcMethod::Undefined
            || base.len() != num_base * (dimension as usize)
        {
            return Err(ErrorCode::FailedParseValue);
        }

        let dim = dimension as usize;
        let mut centroid_model = RaBitQQuantizer::new(dimension, 8, false)?;
        centroid_model.train(base, num_base)?;

        let actual_queries = query_num.min(num_base);
        let queries = &base[..actual_queries * dim];
        let eff_k = result_count.min(num_base);

        // Compute exact ground-truth top-K
        let truth: Vec<Vec<SizeType>> = (0..actual_queries)
            .into_par_iter()
            .map(|q_idx| {
                let q_vec = &queries[q_idx * dim..(q_idx + 1) * dim];
                let mut scores = Vec::with_capacity(num_base);
                for j in 0..num_base {
                    let b_vec = &base[j * dim..(j + 1) * dim];
                    let dist = compute_distance(q_vec, b_vec, distance);
                    scores.push((j as SizeType, dist));
                }
                top_k_indices(&mut scores, eff_k)
            })
            .collect();

        let mut selected: Option<RaBitQQuantizer> = None;
        let (selected_bits, recall) = Self::select_minimum_bits(target_recall, |bits| {
            let candidate = centroid_model.clone_with_bits(bits).map_err(|_| ErrorCode::Fail)?;
            let r = Self::evaluate_bits_with_distance(
                &candidate,
                base,
                num_base,
                queries,
                actual_queries,
                &truth,
                result_count,
                threads,
                distance,
            )?;
            if r >= target_recall {
                selected = Some(candidate);
            }
            Ok(r)
        })?;

        let quantizer = selected.ok_or(ErrorCode::Fail)?;
        let code_dimension = quantizer.num_subvectors();

        let quantizer_path = if let Some(folder) = output_folder {
            if folder.as_os_str().is_empty() {
                return Err(ErrorCode::FailedParseValue);
            }
            fs::create_dir_all(folder).map_err(|_| ErrorCode::DiskIOFail)?;
            let path = folder.join(AUTO_TUNED_QUANTIZER_FILENAME);
            let file = File::create(&path).map_err(|_| ErrorCode::DiskIOFail)?;
            let mut writer = BufWriter::new(file);
            quantizer.save_quantizer(&mut writer)?;
            writer.flush().map_err(|_| ErrorCode::DiskIOFail)?;
            Some(path)
        } else {
            None
        };

        Ok(RaBitQAutoTuneResult {
            selected_bits,
            recall,
            code_dimension,
            quantizer_path,
            quantizer: Arc::new(quantizer),
        })
    }

    /// Runs RaBitQ auto-tuning and persists `rabitq_auto_quantizer.bin` in `output_folder`,
    /// matching `SPTAG::COMMON::RaBitQAutoTuner<float>::Run`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        base: &[f32],
        num_base: usize,
        dimension: DimensionType,
        query_num: usize,
        result_count: usize,
        threads: usize,
        target_recall: f32,
        distance: DistCalcMethod,
        output_folder: &Path,
    ) -> SptagResult<RaBitQAutoTuneResult> {
        if output_folder.as_os_str().is_empty() {
            return Err(ErrorCode::FailedParseValue);
        }
        Self::run_optional_output(
            base,
            num_base,
            dimension,
            query_num,
            result_count,
            threads,
            target_recall,
            distance,
            Some(output_folder),
        )
    }
}
