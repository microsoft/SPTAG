use crate::Core::Common::opq_quantizer::OPQQuantizer;
use crate::Core::Common::pq_quantizer::PQQuantizer;
use crate::Core::Common::rabitq_quantizer::{generate_orthogonal_matrix_f64, RaBitQQuantizer};
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use crate::Core::{DimensionType, DistCalcMethod, ErrorCode, SptagResult, VectorElement};

#[derive(Debug, Clone)]
pub struct PQTrainOptions {
    pub max_iters: usize,
    pub training_samples: usize,
    pub seed: u64,
    pub dist_calc_method: DistCalcMethod,
}

impl Default for PQTrainOptions {
    fn default() -> Self {
        Self {
            max_iters: 25,
            training_samples: 0, // 0 = use all provided vectors
            seed: 42,
            dist_calc_method: DistCalcMethod::L2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OPQTrainOptions {
    pub opq_iters: usize,
    pub kmeans_iters: usize,
    pub training_samples: usize,
    pub seed: u64,
    pub dist_calc_method: DistCalcMethod,
}

impl Default for OPQTrainOptions {
    fn default() -> Self {
        Self {
            opq_iters: 10,
            kmeans_iters: 15,
            training_samples: 0, // 0 = use all provided vectors
            seed: 42,
            dist_calc_method: DistCalcMethod::L2,
        }
    }
}

#[inline]
fn l2_sqr_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        acc += d * d;
    }
    acc
}

fn subsample_rows_f32(
    data: &[f32],
    num_vectors: usize,
    dim: usize,
    max_samples: usize,
    seed: u64,
) -> (Vec<f32>, usize) {
    if max_samples == 0 || max_samples >= num_vectors {
        return (data.to_vec(), num_vectors);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..num_vectors).collect();
    indices.partial_shuffle(&mut rng, max_samples);
    indices.truncate(max_samples);
    indices.sort_unstable();

    let mut sampled = Vec::with_capacity(max_samples * dim);
    for idx in indices {
        sampled.extend_from_slice(&data[idx * dim..(idx + 1) * dim]);
    }
    (sampled, max_samples)
}

/// Initializes `k` centroids of dimension `d` using K-means++ (gracefully handling `n < k`).
fn kmeans_plusplus_init(samples: &[f32], n: usize, d: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centers = vec![0.0_f32; k * d];
    if n == 0 {
        return centers;
    }

    if n <= k {
        for i in 0..n {
            centers[i * d..(i + 1) * d].copy_from_slice(&samples[i * d..(i + 1) * d]);
        }
        for i in n..k {
            let src_idx = i % n;
            centers[i * d..(i + 1) * d].copy_from_slice(&samples[src_idx * d..(src_idx + 1) * d]);
        }
        return centers;
    }

    let first = rng.gen_range(0..n);
    centers[..d].copy_from_slice(&samples[first * d..(first + 1) * d]);

    let mut min_dists = vec![f32::INFINITY; n];
    for c_idx in 1..k {
        let prev_center = &centers[(c_idx - 1) * d..c_idx * d];
        let mut total_weight = 0.0_f64;
        for i in 0..n {
            let dist = l2_sqr_f32(&samples[i * d..(i + 1) * d], prev_center);
            if dist < min_dists[i] {
                min_dists[i] = dist;
            }
            total_weight += min_dists[i] as f64;
        }

        let chosen = if total_weight <= 0.0 || !total_weight.is_finite() {
            rng.gen_range(0..n)
        } else {
            let target = rng.gen::<f64>() * total_weight;
            let mut cumulative = 0.0_f64;
            let mut picked = n - 1;
            for (i, &w) in min_dists.iter().enumerate() {
                cumulative += w as f64;
                if cumulative >= target {
                    picked = i;
                    break;
                }
            }
            picked
        };

        centers[c_idx * d..(c_idx + 1) * d]
            .copy_from_slice(&samples[chosen * d..(chosen + 1) * d]);
    }

    centers
}

/// Runs Lloyd's K-means iterations in `f32`/`f64`, splitting/re-seeding empty clusters to high-error points.
/// Returns `(centers, labels)`.
fn run_lloyd_kmeans(
    samples: &[f32],
    n: usize,
    d: usize,
    k: usize,
    max_iters: usize,
    init_centers: Option<&[f32]>,
    seed: u64,
) -> (Vec<f32>, Vec<usize>) {
    let mut centers = match init_centers {
        Some(existing) if existing.len() == k * d => existing.to_vec(),
        _ => kmeans_plusplus_init(samples, n, d, k, seed),
    };

    let mut labels = vec![0usize; n];
    let mut dists = vec![0.0_f32; n];
    let iters = max_iters.max(1);

    for _iter in 0..iters {
        let mut changed = false;
        for i in 0..n {
            let x = &samples[i * d..(i + 1) * d];
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let dist = l2_sqr_f32(x, &centers[c * d..(c + 1) * d]);
                if dist < best_d {
                    best_d = dist;
                    best_c = c;
                }
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                changed = true;
            }
            dists[i] = best_d;
        }

        let mut sums = vec![0.0_f64; k * d];
        let mut counts = vec![0usize; k];
        for i in 0..n {
            let c = labels[i];
            counts[c] += 1;
            let x = &samples[i * d..(i + 1) * d];
            let sum_c = &mut sums[c * d..(c + 1) * d];
            for j in 0..d {
                sum_c[j] += x[j] as f64;
            }
        }

        // Handle empty clusters by assigning farthest unassigned points
        let mut empty_clusters: Vec<usize> = (0..k).filter(|&c| counts[c] == 0).collect();
        if !empty_clusters.is_empty() && n > 0 {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by(|&a, &b| dists[b].total_cmp(&dists[a]));
            for (rank, empty_c) in empty_clusters.drain(..).enumerate() {
                let donor_pt = order[rank % n];
                centers[empty_c * d..(empty_c + 1) * d]
                    .copy_from_slice(&samples[donor_pt * d..(donor_pt + 1) * d]);
                counts[empty_c] = 1;
                let x = &samples[donor_pt * d..(donor_pt + 1) * d];
                for j in 0..d {
                    sums[empty_c * d + j] = x[j] as f64;
                }
                changed = true;
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                let dst = &mut centers[c * d..(c + 1) * d];
                let src = &sums[c * d..(c + 1) * d];
                for j in 0..d {
                    dst[j] = (src[j] * inv) as f32;
                }
            }
        }

        if !changed {
            break;
        }
    }

    // Final assignment for up-to-date labels
    for i in 0..n {
        let x = &samples[i * d..(i + 1) * d];
        let mut best_c = 0usize;
        let mut best_d = f32::INFINITY;
        for c in 0..k {
            let dist = l2_sqr_f32(x, &centers[c * d..(c + 1) * d]);
            if dist < best_d {
                best_d = dist;
                best_c = c;
            }
        }
        labels[i] = best_c;
    }

    (centers, labels)
}

/// General-purpose K-means trainer on `f32` vectors (useful for training local RaBitQ centroids).
pub fn train_kmeans_f32(
    data: &[f32],
    num_vectors: usize,
    dimension: DimensionType,
    num_centroids: usize,
    max_iters: usize,
    seed: u64,
) -> SptagResult<Vec<f32>> {
    if dimension <= 0 || num_centroids == 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    if num_vectors == 0 {
        return Err(ErrorCode::EmptyData);
    }
    let dim = dimension as usize;
    if data.len() != num_vectors * dim {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    let (centers, _) = run_lloyd_kmeans(data, num_vectors, dim, num_centroids, max_iters, None, seed);
    Ok(centers)
}

/// Computes the exact Orthogonal Procrustes solution $R = U V^T$ maximizing $\operatorname{tr}(R^T M)$
/// via One-sided Jacobi SVD + two-pass Gram-Schmidt orthonormal completion for rank-deficient columns.
fn orthogonal_procrustes_f64(m_row_major: &[f64], dim: usize) -> Vec<f64> {
    // Store B = M and V = I in column-major layout for contiguous column rotations.
    let mut col_b = vec![0.0_f64; dim * dim];
    let mut col_v = vec![0.0_f64; dim * dim];
    for col in 0..dim {
        col_v[col * dim + col] = 1.0;
        for row in 0..dim {
            col_b[col * dim + row] = m_row_major[row * dim + col];
        }
    }

    const MAX_SWEEPS: usize = 60;
    const TOL: f64 = 1e-13;

    for _sweep in 0..MAX_SWEEPS {
        let mut converged = true;
        for p in 0..dim {
            for q in (p + 1)..dim {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = 0.0_f64;
                let p_off = p * dim;
                let q_off = q * dim;
                for r in 0..dim {
                    let bp = col_b[p_off + r];
                    let bq = col_b[q_off + r];
                    app += bp * bp;
                    aqq += bq * bq;
                    apq += bp * bq;
                }

                if apq.abs() > TOL * (app * aqq).sqrt() && apq.abs() > 1e-30 {
                    converged = false;
                    let zeta = (aqq - app) / (2.0 * apq);
                    let t = if zeta >= 0.0 {
                        1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                    } else {
                        -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = c * t;

                    for r in 0..dim {
                        let bp = col_b[p_off + r];
                        let bq = col_b[q_off + r];
                        col_b[p_off + r] = c * bp - s * bq;
                        col_b[q_off + r] = s * bp + c * bq;

                        let vp = col_v[p_off + r];
                        let vq = col_v[q_off + r];
                        col_v[p_off + r] = c * vp - s * vq;
                        col_v[q_off + r] = s * vp + c * vq;
                    }
                }
            }
        }
        if converged {
            break;
        }
    }

    // Extract orthonormal columns of U, completing any zero-singular-value columns via Gram-Schmidt.
    let mut col_u = vec![0.0_f64; dim * dim];
    let mut valid_cols: Vec<usize> = Vec::with_capacity(dim);
    let mut null_cols: Vec<usize> = Vec::new();

    for j in 0..dim {
        let off = j * dim;
        let mut norm_sq = 0.0_f64;
        for r in 0..dim {
            norm_sq += col_b[off + r] * col_b[off + r];
        }
        let sigma = norm_sq.sqrt();
        if sigma > 1e-12 {
            let inv = 1.0 / sigma;
            for r in 0..dim {
                col_u[off + r] = col_b[off + r] * inv;
            }
            valid_cols.push(j);
        } else {
            null_cols.push(j);
        }
    }

    // Two-pass modified Gram-Schmidt against existing valid columns to keep U strictly orthogonal
    for &j in &null_cols {
        let mut best_cand = vec![0.0_f64; dim];
        let mut best_norm = -1.0_f64;

        for e_idx in 0..dim {
            let mut cand = vec![0.0_f64; dim];
            cand[e_idx] = 1.0;
            for _pass in 0..2 {
                for &prev in &valid_cols {
                    let prev_col = &col_u[prev * dim..(prev + 1) * dim];
                    let mut proj = 0.0_f64;
                    for r in 0..dim {
                        proj += prev_col[r] * cand[r];
                    }
                    for r in 0..dim {
                        cand[r] -= proj * prev_col[r];
                    }
                }
            }
            let norm: f64 = cand.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > best_norm {
                best_norm = norm;
                best_cand = cand;
                if norm > 0.5 {
                    break;
                }
            }
        }

        let inv = if best_norm > 0.0 { 1.0 / best_norm } else { 1.0 };
        let dst = &mut col_u[j * dim..(j + 1) * dim];
        for r in 0..dim {
            dst[r] = best_cand[r] * inv;
        }
        valid_cols.push(j);
    }

    // Compute row-major R = U * V^T: R[i, k] = sum_j U[i, j] * V[k, j]
    let mut r_mat = vec![0.0_f64; dim * dim];
    for j in 0..dim {
        let u_col = &col_u[j * dim..(j + 1) * dim];
        let v_col = &col_v[j * dim..(j + 1) * dim];
        for i in 0..dim {
            let u_ij = u_col[i];
            let r_row = &mut r_mat[i * dim..(i + 1) * dim];
            for k in 0..dim {
                r_row[k] += u_ij * v_col[k];
            }
        }
    }

    r_mat
}

/// Trains a `PQQuantizer<T>` using parallel subvector K-means++ & Lloyd updates (`Quantizer/Training.h`).
pub fn train_pq<T: VectorElement>(
    data: &[T],
    num_vectors: usize,
    dimension: DimensionType,
    num_subvectors: DimensionType,
    ks_per_subvector: usize,
    enable_adc: bool,
) -> SptagResult<PQQuantizer<T>> {
    train_pq_with_options(
        data,
        num_vectors,
        dimension,
        num_subvectors,
        ks_per_subvector,
        enable_adc,
        &PQTrainOptions::default(),
    )
}

/// Trains a `PQQuantizer<T>` with explicit `PQTrainOptions`.
pub fn train_pq_with_options<T: VectorElement>(
    data: &[T],
    num_vectors: usize,
    dimension: DimensionType,
    num_subvectors: DimensionType,
    ks_per_subvector: usize,
    enable_adc: bool,
    options: &PQTrainOptions,
) -> SptagResult<PQQuantizer<T>> {
    if dimension <= 0
        || num_subvectors <= 0
        || dimension % num_subvectors != 0
        || ks_per_subvector == 0
        || ks_per_subvector > 256
    {
        return Err(ErrorCode::FailedParseValue);
    }
    if num_vectors == 0 {
        return Err(ErrorCode::EmptyData);
    }

    let dim = dimension as usize;
    if data.len() != num_vectors * dim {
        return Err(ErrorCode::DimensionSizeMismatch);
    }

    let m = num_subvectors as usize;
    let d_sub = dim / m;

    let data_f32: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
    let (sampled, n_samp) =
        subsample_rows_f32(&data_f32, num_vectors, dim, options.training_samples, options.seed);

    let sub_codebooks: Vec<Vec<T>> = (0..m)
        .into_par_iter()
        .map(|sub_idx| {
            let mut sub_samples = vec![0.0_f32; n_samp * d_sub];
            for i in 0..n_samp {
                let src_start = i * dim + sub_idx * d_sub;
                sub_samples[i * d_sub..(i + 1) * d_sub]
                    .copy_from_slice(&sampled[src_start..src_start + d_sub]);
            }
            let (centers_f32, _) = run_lloyd_kmeans(
                &sub_samples,
                n_samp,
                d_sub,
                ks_per_subvector,
                options.max_iters,
                None,
                options.seed.wrapping_add((sub_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            centers_f32.into_iter().map(T::from_f32).collect()
        })
        .collect();

    let mut codebooks = Vec::with_capacity(m * ks_per_subvector * d_sub);
    for cb in sub_codebooks {
        codebooks.extend_from_slice(&cb);
    }

    PQQuantizer::<T>::new_with_dist(
        num_subvectors,
        ks_per_subvector,
        d_sub as DimensionType,
        enable_adc,
        codebooks,
        options.dist_calc_method,
    )
}

/// Trains an `OPQQuantizer<T>` via alternating subvector K-means and Orthogonal Procrustes SVD updates.
pub fn train_opq<T: VectorElement>(
    data: &[T],
    num_vectors: usize,
    dimension: DimensionType,
    num_subvectors: DimensionType,
    ks_per_subvector: usize,
    enable_adc: bool,
) -> SptagResult<OPQQuantizer<T>> {
    train_opq_with_options(
        data,
        num_vectors,
        dimension,
        num_subvectors,
        ks_per_subvector,
        enable_adc,
        &OPQTrainOptions::default(),
    )
}

/// Trains an `OPQQuantizer<T>` with explicit `OPQTrainOptions`.
pub fn train_opq_with_options<T: VectorElement>(
    data: &[T],
    num_vectors: usize,
    dimension: DimensionType,
    num_subvectors: DimensionType,
    ks_per_subvector: usize,
    enable_adc: bool,
    options: &OPQTrainOptions,
) -> SptagResult<OPQQuantizer<T>> {
    if dimension <= 0
        || num_subvectors <= 0
        || dimension % num_subvectors != 0
        || ks_per_subvector == 0
        || ks_per_subvector > 256
    {
        return Err(ErrorCode::FailedParseValue);
    }
    if num_vectors == 0 {
        return Err(ErrorCode::EmptyData);
    }

    let dim = dimension as usize;
    if data.len() != num_vectors * dim {
        return Err(ErrorCode::DimensionSizeMismatch);
    }

    let m = num_subvectors as usize;
    let d_sub = dim / m;

    let data_f32: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
    let (x_mat, n_samp) =
        subsample_rows_f32(&data_f32, num_vectors, dim, options.training_samples, options.seed);

    // Initialize R with a seeded orthogonal rotation to balance coordinate variance across subspaces
    let mut r_f64 = generate_orthogonal_matrix_f64(dim, options.seed ^ 0x4F50_515F_494E_4954);
    let mut r_f32: Vec<f32> = r_f64.iter().map(|&v| v as f32).collect();

    let outer_iters = options.opq_iters.max(1);
    let mut sub_centers: Vec<Option<Vec<f32>>> = vec![None; m];
    let mut z_mat = vec![0.0_f32; n_samp * dim];
    let mut z_hat = vec![0.0_f32; n_samp * dim];

    for iter in 0..outer_iters {
        // Rotate training vectors: Z = X * R (equivalent to z_n = R^T * x_n)
        z_mat
            .par_chunks_exact_mut(dim)
            .enumerate()
            .for_each(|(i, z_row)| {
                let x_row = &x_mat[i * dim..(i + 1) * dim];
                z_row.fill(0.0);
                for (r, &x_r) in x_row.iter().enumerate() {
                    if x_r != 0.0 {
                        let rot_row = &r_f32[r * dim..(r + 1) * dim];
                        for c in 0..dim {
                            z_row[c] += x_r * rot_row[c];
                        }
                    }
                }
            });

        // Update subvector codebooks in rotated space
        let updated: Vec<(Vec<f32>, Vec<usize>)> = (0..m)
            .into_par_iter()
            .map(|sub_idx| {
                let mut sub_samples = vec![0.0_f32; n_samp * d_sub];
                for i in 0..n_samp {
                    let src_start = i * dim + sub_idx * d_sub;
                    sub_samples[i * d_sub..(i + 1) * d_sub]
                        .copy_from_slice(&z_mat[src_start..src_start + d_sub]);
                }
                let sub_seed = options
                    .seed
                    .wrapping_add((sub_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                run_lloyd_kmeans(
                    &sub_samples,
                    n_samp,
                    d_sub,
                    ks_per_subvector,
                    options.kmeans_iters,
                    sub_centers[sub_idx].as_deref(),
                    sub_seed,
                )
            })
            .collect();

        for (sub_idx, (centers, labels)) in updated.into_iter().enumerate() {
            for (i, &lbl) in labels.iter().enumerate().take(n_samp) {
                let dst_start = i * dim + sub_idx * d_sub;
                z_hat[dst_start..dst_start + d_sub]
                    .copy_from_slice(&centers[lbl * d_sub..(lbl + 1) * d_sub]);
            }
            sub_centers[sub_idx] = Some(centers);
        }

        if iter + 1 < outer_iters {
            // Procrustes cross-covariance M = X^T * Z_hat (dim x dim in f64)
            let mut m_cov = vec![0.0_f64; dim * dim];
            for n_idx in 0..n_samp {
                let x_row = &x_mat[n_idx * dim..(n_idx + 1) * dim];
                let zh_row = &z_hat[n_idx * dim..(n_idx + 1) * dim];
                for i in 0..dim {
                    let xi = x_row[i] as f64;
                    if xi != 0.0 {
                        let m_row = &mut m_cov[i * dim..(i + 1) * dim];
                        for j in 0..dim {
                            m_row[j] += xi * (zh_row[j] as f64);
                        }
                    }
                }
            }

            r_f64 = orthogonal_procrustes_f64(&m_cov, dim);
            r_f32 = r_f64.iter().map(|&v| v as f32).collect();
        }
    }

    let mut codebooks = Vec::with_capacity(m * ks_per_subvector * d_sub);
    for cb in sub_centers.into_iter().flatten() {
        codebooks.extend_from_slice(&cb);
    }

    OPQQuantizer::<T>::new_with_dist(
        num_subvectors,
        ks_per_subvector,
        d_sub as DimensionType,
        enable_adc,
        codebooks,
        r_f32,
        options.dist_calc_method,
    )
}

/// Trains a `RaBitQQuantizer` (v3 global or v4 local-residual when `local_centroids` is provided).
pub fn train_rabitq(
    data: &[f32],
    num_vectors: usize,
    dimension: DimensionType,
    bits: u8,
    normalize: bool,
    local_centroids: Option<&[f32]>,
) -> SptagResult<RaBitQQuantizer> {
    let mut quantizer = RaBitQQuantizer::new(dimension, bits, normalize)?;
    quantizer.train(data, num_vectors)?;

    if let Some(centers) = local_centroids {
        let dim = dimension as usize;
        if centers.is_empty() || centers.len() % dim != 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        let num_centers = centers.len() / dim;
        quantizer.set_local_centroids(centers, num_centers)?;
    }

    Ok(quantizer)
}
