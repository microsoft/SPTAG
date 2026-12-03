use crate::Core::Common::workspace::normalize_slice_exact;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    AbortOperation, Dataset, DimensionType, DistCalcMethod, IQuantizer, SizeType, VectorElement,
    VectorValueType, MAX_DIST,
};
use crate::Core::Common::{compute_distance, compute_l2_distance};
use std::sync::Arc;

/// Exact counterpart to `SPTAG::COMMON::KmeansArgs<T>` from `BKTree.h`.
/// Publicly exposed for `sptag-spann` (`SelectHead` and `ExtraDynamicSearcher::Split`).
pub struct KmeansArgs<T: VectorElement> {
    pub quantizer: Option<Arc<dyn IQuantizer>>,
    pub k: usize,
    pub dk: usize,
    pub dim: DimensionType,
    pub rdim: DimensionType,
    pub thread_num: usize,
    pub dist_method: DistCalcMethod,
    pub centers: Vec<T>,
    pub new_t_centers: Vec<T>,
    pub new_centers: Vec<f32>,
    pub counts: Vec<SizeType>,
    pub new_counts: Vec<SizeType>,
    pub label: Vec<usize>,
    pub cluster_idx: Vec<SizeType>,
    pub cluster_dist: Vec<f32>,
    pub weighted_counts: Vec<f32>,
    pub new_weighted_counts: Vec<f32>,
}

impl<T: VectorElement> KmeansArgs<T> {
    pub fn new(
        k: usize,
        dim: DimensionType,
        datasize: SizeType,
        thread_num: usize,
        dist_method: DistCalcMethod,
        quantizer: Option<Arc<dyn IQuantizer>>,
    ) -> Self {
        let k = k.max(1);
        let th = thread_num.max(1);
        let rdim = quantizer
            .as_ref()
            .map(|q| q.reconstruct_dim())
            .unwrap_or(dim);
        let d_usize = dim.max(0) as usize;
        let rd_usize = rdim.max(0) as usize;
        let n_usize = datasize.max(0) as usize;

        Self {
            quantizer,
            k,
            dk: k,
            dim,
            rdim,
            thread_num: th,
            dist_method,
            centers: vec![T::zeroed(); k * d_usize],
            new_t_centers: vec![T::zeroed(); k * d_usize],
            new_centers: vec![0.0; th * k * rd_usize],
            counts: vec![0; k],
            new_counts: vec![0; th * k],
            label: vec![0; n_usize],
            cluster_idx: vec![-1; th * k],
            cluster_dist: vec![0.0; th * k],
            weighted_counts: vec![0.0; k],
            new_weighted_counts: vec![0.0; th * k],
        }
    }

    #[inline]
    pub fn center(&self, cluster: usize) -> &[T] {
        let d = self.dim as usize;
        &self.centers[cluster * d..(cluster + 1) * d]
    }

    #[inline]
    pub fn compute_dist(&self, px: &[T], py: &[T]) -> f32 {
        if let Some(q) = &self.quantizer {
            let xb = bytemuck::cast_slice(px);
            let yb = bytemuck::cast_slice(py);
            match self.dist_method {
                DistCalcMethod::L2 => q.l2_distance_sdc(xb, yb),
                _ => q.cosine_distance_sdc(xb, yb),
            }
        } else {
            compute_distance(px, py, self.dist_method)
        }
    }

    #[inline]
    pub fn clear_counts(&mut self) {
        self.new_counts.fill(0);
        self.new_weighted_counts.fill(0.0);
    }

    #[inline]
    pub fn clear_centers(&mut self) {
        self.new_centers.fill(0.0);
    }

    #[inline]
    pub fn clear_dists(&mut self, dist: f32) {
        self.cluster_idx.fill(-1);
        self.cluster_dist.fill(dist);
    }

    pub fn shuffle(&mut self, indices: &mut [SizeType], first: SizeType, _last: SizeType) {
        let mut pos = vec![0 as SizeType; self.k];
        pos[0] = first;
        for k in 1..self.k {
            pos[k] = pos[k - 1] + self.new_counts[k - 1];
        }

        for k in 0..self.k {
            if self.counts[k] == 0 {
                continue;
            }
            let mut i = pos[k] as usize;
            while self.new_counts[k] > 0 {
                let lbl = self.label[i];
                let swapid = (pos[lbl] + self.new_counts[lbl] - 1) as usize;
                self.new_counts[lbl] -= 1;
                indices.swap(i, swapid);
                self.label.swap(i, swapid);
            }
            let end_k = (pos[k] + self.counts[k]) as usize;
            while i < end_k && indices[i] != self.cluster_idx[k] {
                i += 1;
            }
            if i < end_k {
                indices.swap(i, end_k - 1);
            }
        }
    }
}

pub fn refine_lambda<T: VectorElement>(args: &KmeansArgs<T>, size: SizeType) -> f32 {
    if size <= 0 {
        return 0.0;
    }
    let mut maxcluster: Option<usize> = None;
    let mut max_count: SizeType = 0;
    for k in 0..args.dk {
        if args.counts[k] > max_count && args.new_counts[k] > 0 {
            maxcluster = Some(k);
            max_count = args.counts[k];
        }
    }
    let Some(mc) = maxcluster else {
        return 0.0;
    };
    let avg_dist = args.new_weighted_counts[mc] / (args.new_counts[mc] as f32);
    let lambda = (args.cluster_dist[mc] - avg_dist) / (size as f32);
    lambda.max(0.0)
}

pub fn refine_centers<T: VectorElement, R: VectorElement>(
    data: &Dataset<T>,
    args: &mut KmeansArgs<T>,
) -> f32 {
    let d = args.dim as usize;
    let rd = args.rdim as usize;
    let mut maxcluster: Option<usize> = None;
    let mut max_count: SizeType = 0;

    for k in 0..args.dk {
        if args.counts[k] > max_count && args.new_counts[k] > 0 && args.cluster_idx[k] >= 0 {
            let far = data
                .with_row(args.cluster_idx[k], |row| {
                    compute_l2_distance(row, &args.centers[k * d..(k + 1) * d]) > 1e-6
                })
                .unwrap_or(false);
            if far {
                maxcluster = Some(k);
                max_count = args.counts[k];
            }
        }
    }

    let mut diff = 0.0_f32;
    let mut reconstruct_vec = vec![R::zeroed(); rd];
    let base = args
        .quantizer
        .as_ref()
        .map(|q| q.get_base())
        .unwrap_or_else(T::base_value);

    for k in 0..args.dk {
        let t_start = k * d;
        let t_end = (k + 1) * d;
        if args.counts[k] == 0 {
            if let Some(mc) = maxcluster {
                let nextid = args.cluster_idx[mc];
                let copied = data
                    .with_row(nextid, |row| {
                        args.new_t_centers[t_start..t_end].copy_from_slice(&row[..d]);
                    })
                    .is_some();
                if !copied {
                    args.new_t_centers[t_start..t_end]
                        .copy_from_slice(&args.centers[t_start..t_end]);
                }
            } else {
                args.new_t_centers[t_start..t_end].copy_from_slice(&args.centers[t_start..t_end]);
            }
        } else {
            let c_start = k * rd;
            let c_end = (k + 1) * rd;
            let cnt_f = args.counts[k] as f32;
            let curr_centers = &mut args.new_centers[c_start..c_end];
            for val in curr_centers.iter_mut() {
                *val /= cnt_f;
            }
            if args.dist_method == DistCalcMethod::Cosine {
                normalize_slice_exact(curr_centers, base);
            }
            if let Some(q) = &args.quantizer {
                for j in 0..rd {
                    reconstruct_vec[j] = R::from_f32(curr_centers[j]);
                }
                q.quantize_vector(
                    bytemuck::cast_slice(&reconstruct_vec),
                    bytemuck::cast_slice_mut(&mut args.new_t_centers[t_start..t_end]),
                    false,
                );
            } else {
                let is_float = T::VALUE_TYPE == VectorValueType::Float;
                for j in 0..d {
                    let cval = if !is_float && args.dist_method == DistCalcMethod::Cosine {
                        curr_centers[j].trunc()
                    } else {
                        curr_centers[j]
                    };
                    args.new_t_centers[t_start + j] = T::from_f32(cval);
                }
            }
        }
        diff += compute_l2_distance(
            &args.new_t_centers[t_start..t_end],
            &args.centers[t_start..t_end],
        );
    }
    diff
}

#[allow(clippy::too_many_arguments)]
fn kmeans_assign_chunk<T: VectorElement, R: VectorElement>(
    data: &Dataset<T>,
    indices_slice: &[SizeType],
    centers: &[T],
    counts: &[SizeType],
    quantizer: Option<&Arc<dyn IQuantizer>>,
    dist_method: DistCalcMethod,
    dk: usize,
    d: usize,
    rd: usize,
    update_centers: bool,
    lambda: f32,
    out_labels: &mut [usize],
    out_new_counts: &mut [SizeType],
    out_new_centers: &mut [f32],
    out_cluster_idx: &mut [SizeType],
    out_cluster_dist: &mut [f32],
    out_weighted_counts: &mut [f32],
) -> f32 {
    let mut idist = 0.0_f32;
    let mut rec_buf: Vec<R> = if let Some(q) = quantizer {
        let elem_sz = std::mem::size_of::<R>().max(1);
        let n_elems = (q.reconstruct_size() + elem_sz - 1) / elem_sz;
        vec![R::zeroed(); n_elems.max(rd)]
    } else {
        Vec::new()
    };

    for (local_i, &vid) in indices_slice.iter().enumerate() {
        let mut clusterid = 0usize;
        let mut smallest_dist = MAX_DIST;

        data.with_row(vid, |vec_row| {
            for k in 0..dk {
                let center_k = &centers[k * d..(k + 1) * d];
                let raw_dist = if let Some(q) = quantizer {
                    let xb = bytemuck::cast_slice(vec_row);
                    let yb = bytemuck::cast_slice(center_k);
                    match dist_method {
                        DistCalcMethod::L2 => q.l2_distance_sdc(xb, yb),
                        _ => q.cosine_distance_sdc(xb, yb),
                    }
                } else {
                    compute_distance(vec_row, center_k, dist_method)
                };
                let dist = raw_dist + lambda * (counts[k] as f32);
                if dist > -MAX_DIST && dist < smallest_dist {
                    clusterid = k;
                    smallest_dist = dist;
                }
            }

            out_labels[local_i] = clusterid;
            out_new_counts[clusterid] += 1;
            out_weighted_counts[clusterid] += smallest_dist;
            idist += smallest_dist;

            if update_centers {
                let center_acc = &mut out_new_centers[clusterid * rd..(clusterid + 1) * rd];
                if let Some(q) = quantizer {
                    q.reconstruct_vector(
                        bytemuck::cast_slice(vec_row),
                        bytemuck::cast_slice_mut(&mut rec_buf),
                    );
                    for j in 0..rd {
                        center_acc[j] += rec_buf[j].to_f32();
                    }
                } else {
                    for j in 0..rd {
                        center_acc[j] += vec_row[j].to_f32();
                    }
                }
                if smallest_dist > out_cluster_dist[clusterid] {
                    out_cluster_dist[clusterid] = smallest_dist;
                    out_cluster_idx[clusterid] = vid;
                }
            } else if smallest_dist <= out_cluster_dist[clusterid] {
                out_cluster_dist[clusterid] = smallest_dist;
                out_cluster_idx[clusterid] = vid;
            }
        });
    }
    idist
}

pub fn kmeans_assign<T: VectorElement, R: VectorElement>(
    data: &Dataset<T>,
    indices: &[SizeType],
    first: SizeType,
    last: SizeType,
    args: &mut KmeansArgs<T>,
    update_centers: bool,
    lambda: f32,
) -> f32 {
    if last <= first {
        return 0.0;
    }
    let first_u = first as usize;
    let last_u = last as usize;
    let total = last_u - first_u;
    let k = args.k;
    let dk = args.dk;
    let d = args.dim as usize;
    let rd = args.rdim as usize;
    let th = args.thread_num;

    if th <= 1 || total < 64 {
        return kmeans_assign_chunk::<T, R>(
            data,
            &indices[first_u..last_u],
            &args.centers,
            &args.counts,
            args.quantizer.as_ref(),
            args.dist_method,
            dk,
            d,
            rd,
            update_centers,
            lambda,
            &mut args.label[first_u..last_u],
            &mut args.new_counts[..k],
            &mut args.new_centers[..k * rd],
            &mut args.cluster_idx[..k],
            &mut args.cluster_dist[..k],
            &mut args.new_weighted_counts[..k],
        );
    }

    let subsize = (total - 1) / th + 1;
    let centers_ref = &args.centers;
    let counts_ref = &args.counts;
    let quant_ref = args.quantizer.as_ref();
    let dist_method = args.dist_method;

    let label_range = &mut args.label[first_u..last_u];
    let new_counts_chunks: Vec<&mut [SizeType]> = args.new_counts.chunks_mut(k).collect();
    let new_centers_chunks: Vec<&mut [f32]> = args.new_centers.chunks_mut(k * rd).collect();
    let cluster_idx_chunks: Vec<&mut [SizeType]> = args.cluster_idx.chunks_mut(k).collect();
    let cluster_dist_chunks: Vec<&mut [f32]> = args.cluster_dist.chunks_mut(k).collect();
    let weighted_chunks: Vec<&mut [f32]> = args.new_weighted_counts.chunks_mut(k).collect();
    let label_chunks: Vec<&mut [usize]> = label_range.chunks_mut(subsize).collect();
    let active_threads = label_chunks.len();

    let mut partial_dists = vec![0.0_f32; active_threads];

    std::thread::scope(|s| {
        for (
            tid,
            (
                (
                    (((lbl_chunk, nc_chunk), ncent_chunk), cidx_chunk),
                    (cdist_chunk, wc_chunk),
                ),
                out_dist,
            ),
        ) in label_chunks
            .into_iter()
            .zip(new_counts_chunks.into_iter())
            .zip(new_centers_chunks.into_iter())
            .zip(cluster_idx_chunks.into_iter())
            .zip(cluster_dist_chunks.into_iter().zip(weighted_chunks.into_iter()))
            .zip(partial_dists.iter_mut())
            .enumerate()
        {
            let istart = first_u + tid * subsize;
            let iend = (istart + lbl_chunk.len()).min(last_u);
            let idx_slice = &indices[istart..iend];
            s.spawn(move || {
                *out_dist = kmeans_assign_chunk::<T, R>(
                    data,
                    idx_slice,
                    centers_ref,
                    counts_ref,
                    quant_ref,
                    dist_method,
                    dk,
                    d,
                    rd,
                    update_centers,
                    lambda,
                    lbl_chunk,
                    nc_chunk,
                    ncent_chunk,
                    cidx_chunk,
                    cdist_chunk,
                    wc_chunk,
                );
            });
        }
    });

    let curr_dist: f32 = partial_dists.iter().sum();

    for i in 1..active_threads {
        for c in 0..dk {
            args.new_counts[c] += args.new_counts[i * k + c];
            args.new_weighted_counts[c] += args.new_weighted_counts[i * k + c];
        }
    }

    if update_centers {
        for i in 1..active_threads {
            let offset = i * k * rd;
            for j in 0..(dk * rd) {
                args.new_centers[j] += args.new_centers[offset + j];
            }
            for c in 0..dk {
                let idx_ic = args.cluster_idx[i * k + c];
                let dist_ic = args.cluster_dist[i * k + c];
                if idx_ic != -1 && dist_ic > args.cluster_dist[c] {
                    args.cluster_dist[c] = dist_ic;
                    args.cluster_idx[c] = idx_ic;
                }
            }
        }
    } else {
        for i in 1..active_threads {
            for c in 0..dk {
                let idx_ic = args.cluster_idx[i * k + c];
                let dist_ic = args.cluster_dist[i * k + c];
                if idx_ic != -1 && dist_ic <= args.cluster_dist[c] {
                    args.cluster_dist[c] = dist_ic;
                    args.cluster_idx[c] = idx_ic;
                }
            }
        }
    }

    curr_dist
}

pub fn init_centers<T: VectorElement, R: VectorElement>(
    data: &Dataset<T>,
    indices: &[SizeType],
    first: SizeType,
    last: SizeType,
    args: &mut KmeansArgs<T>,
    samples: i32,
    try_iters: i32,
    rng: &mut ChaCha8Rng,
) -> f32 {
    if last <= first {
        return 0.0;
    }
    let batch_end = (first + samples.max(1) as SizeType).min(last);
    let d = args.dim as usize;
    let mut lambda = 0.0_f32;
    let mut min_cluster_dist = MAX_DIST;

    for _ in 0..try_iters.max(1) {
        for c in 0..args.dk {
            let randid = rng.gen_range(first..last) as usize;
            data.with_row(indices[randid], |row| {
                args.centers[c * d..(c + 1) * d].copy_from_slice(&row[..d]);
            });
        }
        args.clear_counts();
        args.clear_dists(-MAX_DIST);
        let curr_dist = kmeans_assign::<T, R>(data, indices, first, batch_end, args, true, 0.0);
        if curr_dist < min_cluster_dist {
            min_cluster_dist = curr_dist;
            args.new_t_centers.copy_from_slice(&args.centers);
            args.counts.copy_from_slice(&args.new_counts[..args.k]);
            lambda = refine_lambda(args, batch_end - first);
        }
    }
    lambda
}

#[allow(clippy::too_many_arguments)]
pub fn try_clustering<T: VectorElement, R: VectorElement>(
    data: &Dataset<T>,
    indices: &mut [SizeType],
    first: SizeType,
    last: SizeType,
    args: &mut KmeansArgs<T>,
    samples: i32,
    lambda_factor: f32,
    _debug: bool,
    abort: Option<&dyn AbortOperation>,
) -> f32 {
    if last <= first {
        return 0.0;
    }
    let seed = 5489u64
        .wrapping_add((first as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(last as u64);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let adjusted_lambda =
        init_centers::<T, R>(data, indices, first, last, args, samples, 3, &mut rng);
    if abort.is_some_and(|a| a.should_abort()) {
        return 0.0;
    }

    let batch_end = (first + samples.max(1) as SizeType).min(last);
    let mut min_cluster_dist = MAX_DIST;
    let mut no_improvement = 0i32;
    let base = args
        .quantizer
        .as_ref()
        .map(|q| q.get_base() as f32)
        .unwrap_or_else(|| T::base_value() as f32);
    let original_lambda = if lambda_factor > 0.0 && batch_end > first {
        base * base / lambda_factor / ((batch_end - first) as f32)
    } else {
        0.0
    };
    let eff_lambda = adjusted_lambda.min(original_lambda);

    for _iter in 0..100 {
        args.centers.copy_from_slice(&args.new_t_centers);
        indices[first as usize..last as usize].shuffle(&mut rng);

        args.clear_centers();
        args.clear_counts();
        args.clear_dists(-MAX_DIST);
        let curr_dist =
            kmeans_assign::<T, R>(data, indices, first, batch_end, args, true, eff_lambda);
        args.counts.copy_from_slice(&args.new_counts[..args.k]);

        if curr_dist < min_cluster_dist {
            no_improvement = 0;
            min_cluster_dist = curr_dist;
        } else {
            no_improvement += 1;
        }

        let curr_diff = refine_centers::<T, R>(data, args);
        if abort.is_some_and(|a| a.should_abort()) {
            return 0.0;
        }
        if curr_diff < 1e-3 || no_improvement >= 5 {
            break;
        }
    }

    let d = args.dim as usize;
    args.clear_counts();
    args.clear_dists(MAX_DIST);
    let _ = kmeans_assign::<T, R>(data, indices, first, last, args, false, 0.0);
    for c in 0..args.dk {
        let cidx = args.cluster_idx[c];
        if cidx != -1 {
            data.with_row(cidx, |row| {
                args.centers[c * d..(c + 1) * d].copy_from_slice(&row[..d]);
            });
        }
    }

    args.clear_counts();
    args.clear_dists(MAX_DIST);
    let _ = kmeans_assign::<T, R>(data, indices, first, last, args, false, 0.0);
    args.counts.copy_from_slice(&args.new_counts[..args.k]);

    let count_avg = ((last - first) as f32) / (args.dk as f32);
    if count_avg <= 0.0 {
        return 0.0;
    }
    let mut count_std = 0.0_f32;
    for i in 0..args.dk {
        let diff = (args.counts[i] as f32) - count_avg;
        count_std += diff * diff;
    }
    (count_std / (args.dk as f32)).sqrt() / count_avg
}

fn dispatch_try_clustering<T: VectorElement>(
    data: &Dataset<T>,
    indices: &mut [SizeType],
    first: SizeType,
    last: SizeType,
    args: &mut KmeansArgs<T>,
    samples: i32,
    lambda_factor: f32,
    debug: bool,
    abort: Option<&dyn AbortOperation>,
) -> f32 {
    if let Some(q) = args.quantizer.clone() {
        match q.reconstruct_type() {
            VectorValueType::Int8 => try_clustering::<T, i8>(
                data,
                indices,
                first,
                last,
                args,
                samples,
                lambda_factor,
                debug,
                abort,
            ),
            VectorValueType::UInt8 => try_clustering::<T, u8>(
                data,
                indices,
                first,
                last,
                args,
                samples,
                lambda_factor,
                debug,
                abort,
            ),
            VectorValueType::Int16 => try_clustering::<T, i16>(
                data,
                indices,
                first,
                last,
                args,
                samples,
                lambda_factor,
                debug,
                abort,
            ),
            VectorValueType::Float => try_clustering::<T, f32>(
                data,
                indices,
                first,
                last,
                args,
                samples,
                lambda_factor,
                debug,
                abort,
            ),
            VectorValueType::Undefined => 0.0,
        }
    } else {
        try_clustering::<T, T>(
            data,
            indices,
            first,
            last,
            args,
            samples,
            lambda_factor,
            debug,
            abort,
        )
    }
}

pub fn dynamic_factor_select<T: VectorElement>(
    data: &Dataset<T>,
    indices: &mut [SizeType],
    first: SizeType,
    last: SizeType,
    args: &mut KmeansArgs<T>,
    samples: i32,
) -> f32 {
    let mut best_lambda_factor = 100.0_f32;
    let mut best_count_std = f32::MAX;
    let mut lambda_factor = 0.001_f32;
    while lambda_factor <= 1000.0 + 1e-3 {
        let count_std = dispatch_try_clustering(
            data,
            indices,
            first,
            last,
            args,
            samples,
            lambda_factor,
            true,
            None,
        );
        if count_std < best_count_std {
            best_lambda_factor = lambda_factor;
            best_count_std = count_std;
        }
        lambda_factor *= 10.0;
    }
    best_lambda_factor
}

#[allow(clippy::too_many_arguments)]
pub fn kmeans_clustering<T: VectorElement>(
    data: &Dataset<T>,
    indices: &mut [SizeType],
    first: SizeType,
    last: SizeType,
    args: &mut KmeansArgs<T>,
    samples: i32,
    lambda_factor: f32,
    debug: bool,
    abort: Option<&dyn AbortOperation>,
) -> usize {
    dispatch_try_clustering(
        data,
        indices,
        first,
        last,
        args,
        samples,
        lambda_factor,
        debug,
        abort,
    );

    if abort.is_some_and(|a| a.should_abort()) {
        return 1;
    }

    let mut num_clusters = 0usize;
    for i in 0..args.k {
        if args.counts[i] > 0 {
            num_clusters += 1;
        }
    }
    if num_clusters <= 1 {
        return num_clusters;
    }
    args.shuffle(indices, first, last);
    num_clusters
}
