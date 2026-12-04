use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::Common::compute_distance;
use sptag::Core::Graph::normalize_slice_exact;
use sptag::Core::{
    BasicVectorSet, DistCalcMethod, QueryResult, SizeType, VectorElement, VectorValueType,
};

#[allow(dead_code)]
pub fn generate_clustered_dataset<T: VectorElement>(
    num_vectors: usize,
    num_queries: usize,
    dim: usize,
    method: DistCalcMethod,
    seed: u64,
) -> (Vec<T>, Vec<T>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let num_clusters = 16usize;
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in 0..num_clusters {
        for d in 0..dim {
            centers[c * dim + d] = match T::VALUE_TYPE {
                VectorValueType::UInt8 => {
                    if (c + d) % 3 == 0 {
                        rng.gen_range(130.0..240.0)
                    } else {
                        rng.gen_range(5.0..35.0)
                    }
                }
                VectorValueType::Int8 => rng.gen_range(-90.0..90.0),
                VectorValueType::Int16 => rng.gen_range(-10000.0..10000.0),
                _ => rng.gen_range(-10.0..10.0),
            };
        }
    }
    let spread = match T::VALUE_TYPE {
        VectorValueType::UInt8 => 14.0,
        VectorValueType::Int8 => 15.0,
        VectorValueType::Int16 => 1500.0,
        _ => 1.5,
    };

    let sample_point = |rng: &mut ChaCha8Rng| -> Vec<T> {
        let c = rng.gen_range(0..num_clusters);
        let mut raw = vec![0.0_f32; dim];
        for d in 0..dim {
            let noise: f32 = rng.gen_range(-spread..spread) + rng.gen_range(-spread..spread);
            raw[d] = centers[c * dim + d] + noise * 0.5;
        }
        raw.into_iter().map(T::from_f32).collect()
    };

    let mut base = Vec::with_capacity(num_vectors * dim);
    for _ in 0..num_vectors {
        base.extend(sample_point(&mut rng));
    }
    let mut queries = Vec::with_capacity(num_queries * dim);
    for _ in 0..num_queries {
        let mut q = sample_point(&mut rng);
        if method == DistCalcMethod::Cosine {
            normalize_slice_exact(&mut q, T::base_value());
        }
        queries.extend(q);
    }
    (base, queries)
}

#[allow(dead_code)]
pub fn brute_force_topk<T: VectorElement>(
    base: &[T],
    query: &[T],
    dim: usize,
    k: usize,
    method: DistCalcMethod,
) -> Vec<(SizeType, f32)> {
    let mut dists: Vec<(SizeType, f32)> = base
        .chunks_exact(dim)
        .enumerate()
        .map(|(vid, row)| (vid as SizeType, compute_distance(query, row, method)))
        .collect();
    dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    dists.truncate(k);
    dists
}

/// Evaluates recall for `batch` out of `batches` using `[IDs][Distances]` strided `BasicVectorSet`
/// matching `TestUtils::TestDataGenerator::EvaluateRecall` (`Test/inc/TestDataGenerator.h`).
#[allow(dead_code)]
pub fn evaluate_batch_recall(
    results: &[QueryResult],
    truth: &BasicVectorSet,
    k: usize,
    truth_k: usize,
    batch: usize,
    _batches: usize,
) -> f32 {
    let queries = results.len();
    if queries == 0 || k == 0 {
        return 0.0;
    }
    let id_slice: &[SizeType] = bytemuck::cast_slice(
        &truth.data()[..((batch + 1) * queries * truth_k * std::mem::size_of::<SizeType>())],
    );
    let mut hits = 0usize;
    for (q_idx, qr) in results.iter().enumerate() {
        let row_start = (batch * queries + q_idx) * truth_k;
        let expected = &id_slice[row_start..row_start + k.min(truth_k)];
        for r in qr.results.iter().take(k) {
            if r.vid >= 0 && expected.contains(&r.vid) {
                hits += 1;
            }
        }
    }
    (hits as f32) / ((queries * k) as f32)
}
