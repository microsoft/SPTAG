use approx::assert_relative_eq;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::{
    DimensionType, DistCalcMethod, ErrorCode, IQuantizer, QuantizerType, VectorElement,
    VectorValueType,
};
use sptag::Core::Common::rabitq_quantizer::{
    excode_ip, pack_rabitqplus_code, unpack_rabitqplus_code, IP_LOCAL_MODEL_VERSION,
    IP_MODEL_VERSION, LEGACY_MODEL_VERSION, MODEL_MAGIC,
};
use sptag::Quantizer::{
    load_quantizer, load_quantizer_from_bytes, load_quantizer_from_file, train_kmeans_f32,
    train_opq, train_opq_with_options, train_pq, train_pq_with_options, train_rabitq,
    OPQQuantizer, OPQTrainOptions, PQQuantizer, PQTrainOptions, RaBitQAutoTuner, RaBitQQuantizer,
};
use sptag::Core::Common::compute_l2_distance;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct LocalScratchDir {
    path: PathBuf,
}

impl LocalScratchDir {
    fn new(name: &str) -> Self {
        let id = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("w1_quant_test_scratch")
            .join(format!("{}_{}_{}", name, std::process::id(), id));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("failed to create local scratch dir");
        Self { path: root }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for LocalScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn pearson_correlation(xs: &[f32], ys: &[f32]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len() as f64;
    let mean_x = xs.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mean_y = ys.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = (x as f64) - mean_x;
        let dy = (y as f64) - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    cov / (var_x.sqrt() * var_y.sqrt())
}

fn exact_top_k_l2(query: &[f32], base: &[f32], n: usize, dim: usize, k: usize) -> Vec<usize> {
    let mut scores: Vec<(usize, f32)> = (0..n)
        .map(|i| (i, compute_l2_distance(query, &base[i * dim..(i + 1) * dim])))
        .collect();
    scores.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scores.truncate(k);
    scores.into_iter().map(|(idx, _)| idx).collect()
}

fn save_and_reload_all(
    q: &dyn IQuantizer,
    scratch_name: &str,
) -> (
    Arc<dyn IQuantizer>,
    Arc<dyn IQuantizer>,
    Arc<dyn IQuantizer>,
) {
    let mut buf = Vec::new();
    q.save_quantizer(&mut buf).expect("save_quantizer failed");
    assert_eq!(buf.len() as u64, q.buffer_size());

    let mut cursor = Cursor::new(&buf);
    let from_reader = load_quantizer(&mut cursor)
        .expect("load_quantizer reader failed")
        .expect("expected Some(quantizer)");
    assert_eq!(cursor.position(), buf.len() as u64);

    let from_bytes = load_quantizer_from_bytes(&buf)
        .expect("load_quantizer_from_bytes failed")
        .expect("expected Some(quantizer)");

    let dir = LocalScratchDir::new(scratch_name);
    let file_path = dir.path().join("quantizer.bin");
    fs::write(&file_path, &buf).expect("write quantizer file failed");
    let from_file = load_quantizer_from_file(&file_path)
        .expect("load_quantizer_from_file failed")
        .expect("expected Some(quantizer)");

    (from_reader, from_bytes, from_file)
}

fn make_rabitq_test_vectors(count: usize, dim: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(count * dim);
    for v in 0..count {
        for d in 0..dim {
            values.push((v as f32) * 0.125 + (d as f32) * 0.01);
        }
    }
    values
}

// ============================================================================
// 1. RaBitQ Bit Pack / Unpack & Inner Product Kernel Tests (bits 1..=8)
// ============================================================================

#[test]
fn test_rabitq_pack_unpack_and_excode_ip_all_bits() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for &dim in &[64usize, 128, 768] {
        let query: Vec<f32> = (0..dim).map(|_| rng.gen_range(-50.0_f32..100.0_f32)).collect();
        for bits in 1..=8usize {
            let max_code = 1u16 << bits;
            let codes: Vec<u8> = (0..dim).map(|_| (rng.gen_range(0..max_code)) as u8).collect();
            let mut packed = vec![0xAAu8; dim * bits / 8];
            pack_rabitqplus_code(&codes, &mut packed, dim, bits);

            let mut unpacked = vec![0u8; dim];
            unpack_rabitqplus_code(&packed, &mut unpacked, dim, bits);
            assert_eq!(
                unpacked, codes,
                "pack/unpack mismatch at dim={dim}, bits={bits}"
            );

            let expected_ip: f32 = query
                .iter()
                .zip(codes.iter())
                .map(|(&q, &c)| q * (c as f32))
                .sum();
            let actual_ip = excode_ip(&query, &packed, dim, bits);
            let tol = (expected_ip.abs() * 1e-5).max(1e-3);
            assert!(
                (actual_ip - expected_ip).abs() <= tol,
                "excode_ip mismatch at dim={dim}, bits={bits}: got {actual_ip}, expected {expected_ip}"
            );
        }
    }
}

// ============================================================================
// 2. PQQuantizer Tests (ADC/SDC, Save/Load Binary Layout, All Element Types, Recall)
// ============================================================================

#[test]
fn test_pq_stored_distances_independent_of_adc_mode() {
    // Port of RaBitQQuantizerTest.cpp::PQStoredDistancesAreIndependentOfADCMode
    let codebooks = vec![0.0_f32, 2.0_f32, 0.0_f32, 3.0_f32];
    let quantizer = PQQuantizer::<f32>::new(2, 2, 1, true, codebooks).unwrap();
    let x = [0u8, 0u8];
    let y = [1u8, 1u8];

    assert!(quantizer.get_enable_adc());
    assert_eq!(quantizer.l2_distance_sdc(&x, &y), 13.0);

    let query = [0.0_f32, 0.0_f32];
    let mut adc_buf = vec![0u8; quantizer.quantize_size()];
    quantizer.quantize_vector(bytemuck::cast_slice(&query), &mut adc_buf, true);
    assert_eq!(quantizer.l2_distance(&adc_buf, &y), 13.0);
    // Even while enable_adc == true, l2_distance_sdc must still treat inputs as stored codes
    assert_eq!(quantizer.l2_distance_sdc(&x, &y), 13.0);

    quantizer.set_enable_adc(false);
    assert!(!quantizer.get_enable_adc());
    assert_eq!(quantizer.l2_distance_sdc(&x, &y), 13.0);
    assert_eq!(quantizer.l2_distance(&x, &y), 13.0);
}

fn check_pq_type_roundtrip<T: VectorElement + std::fmt::Debug + PartialEq>(
    sample_values: &[T],
    num_vecs: usize,
    dim: DimensionType,
    num_sub: DimensionType,
    ks: usize,
) {
    let pq = train_pq(sample_values, num_vecs, dim, num_sub, ks, false).unwrap();
    assert_eq!(pq.quantizer_type(), QuantizerType::PQQuantizer);
    assert_eq!(pq.reconstruct_type(), T::VALUE_TYPE);
    assert_eq!(pq.get_base(), T::base_value());
    assert_eq!(pq.reconstruct_dim(), dim);
    assert_eq!(
        pq.reconstruct_size(),
        (dim as usize) * std::mem::size_of::<T>()
    );
    assert_eq!(pq.num_subvectors(), num_sub);

    // Check exact C++ header layout: [1: u8][val_type: u8][m: i32][ks: i32][d_sub: i32][codebooks...]
    let mut bytes = Vec::new();
    pq.save_quantizer(&mut bytes).unwrap();
    assert_eq!(bytes[0], QuantizerType::PQQuantizer as u8);
    assert_eq!(bytes[1], T::VALUE_TYPE as u8);
    assert_eq!(i32::from_le_bytes(bytes[2..6].try_into().unwrap()), num_sub);
    assert_eq!(
        i32::from_le_bytes(bytes[6..10].try_into().unwrap()),
        ks as i32
    );
    assert_eq!(
        i32::from_le_bytes(bytes[10..14].try_into().unwrap()),
        dim / num_sub
    );

    let (r1, r2, r3) = save_and_reload_all(&pq, "pq_roundtrip");
    for loaded in [r1, r2, r3] {
        assert_eq!(loaded.quantizer_type(), QuantizerType::PQQuantizer);
        assert_eq!(loaded.reconstruct_type(), T::VALUE_TYPE);
        assert_eq!(loaded.buffer_size(), pq.buffer_size());

        // Also test unaligned raw_vec and vec_out buffers (+1 byte offset)
        let elem_bytes = (dim as usize) * std::mem::size_of::<T>();
        let mut unaligned_in = vec![0u8; elem_bytes + 1];
        unaligned_in[1..].copy_from_slice(bytemuck::cast_slice(&sample_values[..dim as usize]));

        let mut code_a = vec![0u8; num_sub as usize];
        let mut code_b = vec![0u8; num_sub as usize];
        pq.quantize_vector(&unaligned_in[1..], &mut code_a, false);
        loaded.quantize_vector(&unaligned_in[1..], &mut code_b, false);
        assert_eq!(code_a, code_b);

        let mut rec_a = vec![0u8; pq.reconstruct_size()];
        let mut rec_b = vec![0u8; loaded.reconstruct_size()];
        pq.reconstruct_vector(&code_a, &mut rec_a);
        loaded.reconstruct_vector(&code_b, &mut rec_b);
        assert_eq!(rec_a, rec_b);

        loaded.set_enable_adc(true);
        let mut unaligned_adc = vec![0u8; loaded.quantize_size() + 1];
        loaded.quantize_vector(&unaligned_in[1..], &mut unaligned_adc[1..], true);
        let d_adc = loaded.l2_distance(&unaligned_adc[1..], &code_b);
        assert!(d_adc.is_finite() && d_adc >= 0.0);
    }
}

#[test]
fn test_pq_all_value_types_and_binary_compat() {
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let n = 64usize;
    let dim = 16;
    let m = 4;
    let ks = 16;

    let f32_vecs: Vec<f32> = (0..n * dim as usize)
        .map(|_| rng.gen_range(-20.0..20.0))
        .collect();
    let i8_vecs: Vec<i8> = (0..n * dim as usize)
        .map(|_| rng.gen_range(-100..=100))
        .collect();
    let u8_vecs: Vec<u8> = (0..n * dim as usize)
        .map(|_| rng.gen_range(0..=240))
        .collect();
    let i16_vecs: Vec<i16> = (0..n * dim as usize)
        .map(|_| rng.gen_range(-5000..=5000))
        .collect();

    check_pq_type_roundtrip(&f32_vecs, n, dim, m, ks);
    check_pq_type_roundtrip(&i8_vecs, n, dim, m, ks);
    check_pq_type_roundtrip(&u8_vecs, n, dim, m, ks);
    check_pq_type_roundtrip(&i16_vecs, n, dim, m, ks);
}

#[test]
fn test_pq_256_centroids_recall_and_distance_correlation() {
    // Port of ReconstructIndexSimilarityTest.cpp at fast unit-test scale with Ks = 256
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let n = 320usize;
    let q_count = 32usize;
    let dim = 32usize;
    let m = 8usize; // 8 subvectors x 4 dims
    let ks = 256usize;
    let k_top = 10usize;

    let num_clusters = 16usize;
    let centers: Vec<f32> = (0..num_clusters * dim)
        .map(|_| rng.gen_range(-50.0_f32..50.0_f32))
        .collect();
    let mut base = vec![0.0_f32; n * dim];
    for i in 0..n {
        let c = i % num_clusters;
        for d in 0..dim {
            base[i * dim + d] = centers[c * dim + d] + rng.gen_range(-3.0_f32..3.0_f32);
        }
    }
    let mut queries = vec![0.0_f32; q_count * dim];
    for i in 0..q_count {
        let c = i % num_clusters;
        for d in 0..dim {
            queries[i * dim + d] = centers[c * dim + d] + rng.gen_range(-3.0_f32..3.0_f32);
        }
    }

    let opts = PQTrainOptions {
        max_iters: 20,
        training_samples: 0,
        seed: 77,
        ..Default::default()
    };
    let pq = train_pq_with_options(
        &base,
        n,
        dim as DimensionType,
        m as DimensionType,
        ks,
        true,
        &opts,
    )
    .unwrap();
    assert_eq!(pq.ks_per_subvector(), 256);
    assert_eq!(pq.quantize_size(), 256 * m * 4);

    let mut codes = vec![0u8; n * m];
    for i in 0..n {
        pq.quantize_vector(
            bytemuck::cast_slice(&base[i * dim..(i + 1) * dim]),
            &mut codes[i * m..(i + 1) * m],
            false,
        );
    }

    let mut exact_dists = Vec::with_capacity(q_count * n);
    let mut adc_dists = Vec::with_capacity(q_count * n);
    let mut sdc_dists = Vec::with_capacity(q_count * n);
    let mut adc_hits = 0usize;
    let mut sdc_hits = 0usize;

    for qi in 0..q_count {
        let q_slice = &queries[qi * dim..(qi + 1) * dim];
        let q_bytes = bytemuck::cast_slice::<f32, u8>(q_slice);
        let gt = exact_top_k_l2(q_slice, &base, n, dim, k_top);

        pq.set_enable_adc(true);
        let mut adc_buf = vec![0u8; pq.quantize_size()];
        pq.quantize_vector(q_bytes, &mut adc_buf, true);

        pq.set_enable_adc(false);
        let mut q_code = vec![0u8; pq.quantize_size()];
        pq.quantize_vector(q_bytes, &mut q_code, true);

        pq.set_enable_adc(true);
        let mut adc_scores = Vec::with_capacity(n);
        let mut sdc_scores = Vec::with_capacity(n);
        for bi in 0..n {
            let b_slice = &base[bi * dim..(bi + 1) * dim];
            let c_slice = &codes[bi * m..(bi + 1) * m];
            let exact = compute_l2_distance(q_slice, b_slice);
            let d_adc = pq.l2_distance(&adc_buf, c_slice);
            let d_sdc = pq.l2_distance_sdc(&q_code, c_slice);

            exact_dists.push(exact);
            adc_dists.push(d_adc);
            sdc_dists.push(d_sdc);
            adc_scores.push((bi, d_adc));
            sdc_scores.push((bi, d_sdc));
        }

        adc_scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        sdc_scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        for &g in &gt {
            if adc_scores[..k_top].iter().any(|&(idx, _)| idx == g) {
                adc_hits += 1;
            }
            if sdc_scores[..k_top].iter().any(|&(idx, _)| idx == g) {
                sdc_hits += 1;
            }
        }
    }

    let corr_adc = pearson_correlation(&exact_dists, &adc_dists);
    let corr_sdc = pearson_correlation(&exact_dists, &sdc_dists);
    let recall_adc = (adc_hits as f32) / ((q_count * k_top) as f32);
    let recall_sdc = (sdc_hits as f32) / ((q_count * k_top) as f32);

    assert!(corr_adc > 0.995, "PQ ADC correlation too low: {corr_adc}");
    assert!(corr_sdc > 0.99, "PQ SDC correlation too low: {corr_sdc}");
    assert!(recall_adc > 0.80, "PQ ADC recall@10 too low: {recall_adc}");
    assert!(recall_sdc > 0.70, "PQ SDC recall@10 too low: {recall_sdc}");
    assert!(
        recall_adc >= recall_sdc,
        "ADC should be >= SDC ({recall_adc} vs {recall_sdc})"
    );
}

// ============================================================================
// 3. OPQQuantizer Tests (Orthogonality, Imbalanced Subspace Gain over PQ, All Types, Save/Load)
// ============================================================================

fn check_opq_type_roundtrip<T: VectorElement + std::fmt::Debug>(
    sample_values: &[T],
    num_vecs: usize,
    dim: DimensionType,
    num_sub: DimensionType,
    ks: usize,
) {
    let opts = OPQTrainOptions {
        opq_iters: 5,
        kmeans_iters: 10,
        training_samples: 0,
        seed: 99,
        ..Default::default()
    };
    let opq =
        train_opq_with_options(sample_values, num_vecs, dim, num_sub, ks, false, &opts).unwrap();
    assert_eq!(opq.quantizer_type(), QuantizerType::OPQQuantizer);
    assert_eq!(opq.reconstruct_type(), T::VALUE_TYPE);
    assert_eq!(opq.get_base(), T::base_value());
    assert_eq!(opq.reconstruct_dim(), dim);
    assert_eq!(
        opq.reconstruct_size(),
        (dim as usize) * std::mem::size_of::<T>()
    );

    // Verify R * R^T == I
    let d = dim as usize;
    let r = opq.opq_matrix();
    for i in 0..d {
        for j in 0..d {
            let mut dot = 0.0_f32;
            for k in 0..d {
                dot += r[i * d + k] * r[j * d + k];
            }
            let expected = if i == j { 1.0_f32 } else { 0.0_f32 };
            assert!(
                (dot - expected).abs() < 1e-4,
                "OPQ matrix not orthogonal at ({i},{j}): {dot}"
            );
        }
    }

    let (r1, r2, r3) = save_and_reload_all(&opq, "opq_roundtrip");
    for loaded in [r1, r2, r3] {
        assert_eq!(loaded.quantizer_type(), QuantizerType::OPQQuantizer);
        assert_eq!(loaded.reconstruct_type(), T::VALUE_TYPE);
        assert_eq!(loaded.buffer_size(), opq.buffer_size());

        let raw_v0 = bytemuck::cast_slice::<T, u8>(&sample_values[..d]);
        let raw_v1 = bytemuck::cast_slice::<T, u8>(&sample_values[d..2 * d]);
        let mut c0_a = vec![0u8; num_sub as usize];
        let mut c0_b = vec![0u8; num_sub as usize];
        let mut c1 = vec![0u8; num_sub as usize];
        opq.quantize_vector(raw_v0, &mut c0_a, false);
        loaded.quantize_vector(raw_v0, &mut c0_b, false);
        loaded.quantize_vector(raw_v1, &mut c1, false);
        assert_eq!(c0_a, c0_b);

        let mut rec_a = vec![0u8; opq.reconstruct_size()];
        let mut rec_b = vec![0u8; loaded.reconstruct_size()];
        opq.reconstruct_vector(&c0_a, &mut rec_a);
        loaded.reconstruct_vector(&c0_b, &mut rec_b);
        assert_eq!(rec_a, rec_b);

        let sdc_before = loaded.l2_distance_sdc(&c0_b, &c1);
        loaded.set_enable_adc(true);
        let sdc_after = loaded.l2_distance_sdc(&c0_b, &c1);
        assert_eq!(
            sdc_before, sdc_after,
            "OPQ l2_distance_sdc must ignore enable_adc"
        );
    }
}

#[test]
fn test_opq_all_value_types_and_rank_deficient_input() {
    let mut rng = ChaCha8Rng::seed_from_u64(321);
    let n = 48usize;
    let dim = 16;
    let m = 4;
    let ks = 16;

    let f32_vecs: Vec<f32> = (0..n * dim as usize)
        .map(|_| rng.gen_range(-100.0..100.0))
        .collect();
    let i8_vecs: Vec<i8> = (0..n * dim as usize)
        .map(|_| rng.gen_range(-120..=120))
        .collect();
    let u8_vecs: Vec<u8> = (0..n * dim as usize)
        .map(|_| rng.gen_range(5..=250))
        .collect();
    let i16_vecs: Vec<i16> = (0..n * dim as usize)
        .map(|_| rng.gen_range(-20000..=20000))
        .collect();

    check_opq_type_roundtrip(&f32_vecs, n, dim, m, ks);
    check_opq_type_roundtrip(&i8_vecs, n, dim, m, ks);
    check_opq_type_roundtrip(&u8_vecs, n, dim, m, ks);
    check_opq_type_roundtrip(&i16_vecs, n, dim, m, ks);

    // Also test rank-deficient N < D (4 vectors in 16D): OPQ matrix must remain strictly orthogonal!
    check_opq_type_roundtrip(&f32_vecs[..4 * 16], 4, 16, 4, 4);
}

#[test]
fn test_opq_beats_pq_on_skewed_subspace_and_exact_identity_reconstruction() {
    // 1. Exact reconstruction check with small synthetic OPQ
    #[rustfmt::skip]
    let r_mat = vec![
        0.0_f32, 1.0, 0.0, 0.0,
       -1.0,     0.0, 0.0, 0.0,
        0.0,     0.0, 0.0, 1.0,
        0.0,     0.0,-1.0, 0.0,
    ];
    let codebooks = vec![
        0.0_f32, 0.0, -20.0, 10.0, // subvector 0 centroids 0 and 1
        0.0, 0.0, -40.0, 30.0, // subvector 1 centroids 0 and 1
    ];
    let opq = OPQQuantizer::<f32>::new(2, 2, 2, false, codebooks, r_mat).unwrap();
    let x = [10.0_f32, 20.0, 30.0, 40.0];
    let mut code = [0u8; 2];
    opq.quantize_vector(bytemuck::cast_slice(&x), &mut code, false);
    assert_eq!(code, [1, 1]);
    let mut x_rec = [0.0_f32; 4];
    opq.reconstruct_vector(&code, bytemuck::cast_slice_mut(&mut x_rec));
    for i in 0..4 {
        assert_relative_eq!(x_rec[i], x[i], epsilon = 1e-5);
    }

    // 2. Skewed variance dataset: all high-variance energy concentrated in first 4 coordinates of 16D.
    let mut rng = ChaCha8Rng::seed_from_u64(555);
    let n = 256usize;
    let dim = 16usize;
    let mut skewed = vec![0.0_f32; n * dim];
    for i in 0..n {
        for j in 0..4 {
            skewed[i * dim + j] = rng.gen_range(-100.0_f32..100.0_f32);
        }
        for j in 4..dim {
            skewed[i * dim + j] = rng.gen_range(-0.01_f32..0.01_f32);
        }
    }

    let pq = train_pq(&skewed, n, 16, 4, 16, false).unwrap();
    let opq_trained = train_opq(&skewed, n, 16, 4, 16, false).unwrap();

    let compute_mse = |q: &dyn IQuantizer| -> f64 {
        let mut err = 0.0_f64;
        let mut c = vec![0u8; 4];
        let mut rec = vec![0.0_f32; dim];
        for i in 0..n {
            let orig = &skewed[i * dim..(i + 1) * dim];
            q.quantize_vector(bytemuck::cast_slice(orig), &mut c, false);
            q.reconstruct_vector(&c, bytemuck::cast_slice_mut(&mut rec));
            err += compute_l2_distance(orig, &rec) as f64;
        }
        err / (n as f64)
    };

    let mse_pq = compute_mse(&pq);
    let mse_opq = compute_mse(&opq_trained);
    assert!(
        mse_opq < mse_pq * 0.4,
        "Expected OPQ MSE ({mse_opq}) to be much smaller than PQ MSE ({mse_pq}) on skewed subspace"
    );
}

// ============================================================================
// 4. RaBitQQuantizer Tests (Porting Test/src/RaBitQQuantizerTest.cpp + v2/v3/v4)
// ============================================================================

#[test]
fn test_rabitq_stores_requested_bits_1_to_8() {
    // Port of OfficialCompactRaBitQStoresRequestedBits
    let count = 96usize;
    let dim = 128usize;
    let raw = make_rabitq_test_vectors(count, dim);

    for bits in 1..=8u8 {
        let mut quantizer = RaBitQQuantizer::new(dim as DimensionType, bits, false).unwrap();
        quantizer.train(&raw, count).unwrap();
        assert_eq!(
            quantizer.num_subvectors(),
            (dim as i32) * (bits as i32) / 8 + 6 * 4
        );

        let mut code = vec![0u8; quantizer.num_subvectors() as usize];
        quantizer.quantize_vector(bytemuck::cast_slice(&raw[..dim]), &mut code, false);

        let mut reconstructed = vec![0.0_f32; dim];
        quantizer.reconstruct_vector(&code, bytemuck::cast_slice_mut(&mut reconstructed));
        assert!(reconstructed.iter().all(|v| v.is_finite()));

        quantizer.set_enable_adc(true);
        let mut query = vec![0u8; quantizer.quantize_size()];
        quantizer.quantize_vector(bytemuck::cast_slice(&raw[dim..2 * dim]), &mut query, true);
        let dist = quantizer.l2_distance(&query, &code);
        assert!(dist.is_finite());

        let mut far_code = vec![0u8; quantizer.num_subvectors() as usize];
        quantizer.quantize_vector(
            bytemuck::cast_slice(&raw[(count - 1) * dim..count * dim]),
            &mut far_code,
            false,
        );
        let mut q0 = vec![0u8; quantizer.quantize_size()];
        quantizer.quantize_vector(bytemuck::cast_slice(&raw[..dim]), &mut q0, true);
        assert!(quantizer.l2_distance(&q0, &code) < quantizer.l2_distance(&q0, &far_code));
    }
}

#[test]
fn test_rabitq_handles_exact_centroid_vector() {
    // Port of OfficialCompactRaBitQHandlesCentroidVector
    let dim = 128usize;
    let values: Vec<f32> = (0..dim).map(|d| (d as f32) * 0.01).collect();
    let mut quantizer = RaBitQQuantizer::new(dim as DimensionType, 3, false).unwrap();
    quantizer.train(&values, 1).unwrap();

    let mut code = vec![0u8; quantizer.num_subvectors() as usize];
    quantizer.quantize_vector(bytemuck::cast_slice(&values), &mut code, false);

    let mut reconstructed = vec![0.0_f32; dim];
    quantizer.reconstruct_vector(&code, bytemuck::cast_slice_mut(&mut reconstructed));
    for d in 0..dim {
        assert!((reconstructed[d] - values[d]).abs() < 1e-4);
    }

    quantizer.set_enable_adc(true);
    let mut query = vec![0u8; quantizer.quantize_size()];
    quantizer.quantize_vector(bytemuck::cast_slice(&values), &mut query, true);
    let dist = quantizer.l2_distance(&query, &code);
    assert!(dist.is_finite() && dist.abs() < 1e-4);
}

#[test]
fn test_rabitq_encoded_width_matches_saved_model_padded_dim() {
    // Port of RaBitQEncodedWidthMatchesSavedModel (dim = 70 -> padded = 128, bits = 5)
    let dim = 70usize;
    let bits = 5u8;
    let values: Vec<f32> = (0..dim * 2).map(|i| (i as f32) / 13.0).collect();

    let mut quantizer = RaBitQQuantizer::new(dim as DimensionType, bits, false).unwrap();
    quantizer.train(&values, 2).unwrap();
    assert_eq!(quantizer.padded_dimension(), 128);
    assert_eq!(quantizer.num_subvectors(), 128 * (bits as i32) / 8 + 24);

    let (r1, r2, r3) = save_and_reload_all(&quantizer, "rabitq_width");
    for loaded in [r1, r2, r3] {
        assert_eq!(loaded.num_subvectors(), quantizer.num_subvectors());
        assert_eq!(loaded.reconstruct_dim(), 70);
    }
}

#[test]
fn test_rabitq_rotation_preserves_geometry_and_persistence() {
    // Port of RaBitQRotationPreservesGeometryAndPersistence
    for &dimension in &[3usize, 70, 128] {
        for &normalize in &[false, true] {
            let mut values = vec![0.0_f32; dimension * 2];
            for (i, v) in values.iter_mut().enumerate() {
                *v = ((i + 1) as f32).sin() + ((i % 7) as f32);
            }

            let mut quantizer =
                RaBitQQuantizer::new(dimension as DimensionType, 3, normalize).unwrap();
            quantizer.train(&values, 2).unwrap();
            assert_eq!(quantizer.model_version(), IP_MODEL_VERSION);

            let padded = dimension.div_ceil(64) * 64;
            let expected_buf_size = (2 + 24 + 4 * (padded + dimension * padded)) as u64;
            assert_eq!(quantizer.buffer_size(), expected_buf_size);

            quantizer.set_enable_adc(true);
            let mut first = vec![0u8; quantizer.quantize_size()];
            let mut second = vec![0u8; quantizer.quantize_size()];
            quantizer.quantize_vector(
                bytemuck::cast_slice(&values[..dimension]),
                &mut first,
                true,
            );
            quantizer.quantize_vector(
                bytemuck::cast_slice(&values[dimension..2 * dimension]),
                &mut second,
                true,
            );

            let norm0: f32 = values[..dimension]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            let norm1: f32 = values[dimension..]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            let mut orig_dist = 0.0_f32;
            for d in 0..dimension {
                let s0 = if normalize { norm0 } else { 1.0 };
                let s1 = if normalize { norm1 } else { 1.0 };
                let diff = values[d] / s0 - values[dimension + d] / s1;
                orig_dist += diff * diff;
            }

            let mut rot_dist = 0.0_f32;
            for d in 0..padded {
                let a = f32::from_le_bytes(first[d * 4..(d + 1) * 4].try_into().unwrap());
                let b = f32::from_le_bytes(second[d * 4..(d + 1) * 4].try_into().unwrap());
                rot_dist += (a - b) * (a - b);
            }
            assert_relative_eq!(rot_dist, orig_dist, max_relative = 1e-4, epsilon = 1e-5);
            assert_ne!(
                &first[..dimension * 4],
                bytemuck::cast_slice::<f32, u8>(&values[..dimension])
            );

            let (disk_loaded, mem_loaded, file_loaded) =
                save_and_reload_all(&quantizer, "rabitq_rot");
            let cloned = Arc::new(quantizer.clone_with_bits(4).unwrap()) as Arc<dyn IQuantizer>;

            for model in [&disk_loaded, &mem_loaded, &file_loaded, &cloned] {
                model.set_enable_adc(true);
                let mut q = vec![0u8; model.quantize_size()];
                model.quantize_vector(bytemuck::cast_slice(&values[..dimension]), &mut q, true);
                assert_eq!(q, first);
            }

            let mut code = vec![0u8; quantizer.num_subvectors() as usize];
            let mut loaded_code = vec![0u8; disk_loaded.num_subvectors() as usize];
            quantizer.quantize_vector(
                bytemuck::cast_slice(&values[..dimension]),
                &mut code,
                false,
            );
            disk_loaded.quantize_vector(
                bytemuck::cast_slice(&values[..dimension]),
                &mut loaded_code,
                false,
            );
            assert_eq!(code, loaded_code);

            let mut rec = vec![0.0_f32; dimension];
            let mut loaded_rec = vec![0.0_f32; dimension];
            quantizer.reconstruct_vector(&code, bytemuck::cast_slice_mut(&mut rec));
            mem_loaded.reconstruct_vector(&code, bytemuck::cast_slice_mut(&mut loaded_rec));
            assert_eq!(rec, loaded_rec);
        }
    }
}

#[test]
fn test_rabitq_legacy_v2_model_keeps_identity_transform_and_serialization() {
    // Port of RaBitQLegacyModelKeepsIdentityTransform
    let header_words: [u32; 6] = [MODEL_MAGIC, LEGACY_MODEL_VERSION, 128, 128, 3, 0];
    let mut full_bytes = Vec::new();
    full_bytes.push(QuantizerType::RaBitQQuantizer as u8);
    full_bytes.push(VectorValueType::Float as u8);
    full_bytes.extend_from_slice(bytemuck::cast_slice(&header_words));
    full_bytes.extend(std::iter::repeat_n(0u8, 128 * 4));

    let legacy = load_quantizer_from_bytes(&full_bytes)
        .unwrap()
        .expect("expected Some(RaBitQQuantizer)");
    assert_eq!(legacy.buffer_size(), full_bytes.len() as u64);

    let raw = make_rabitq_test_vectors(4, 128);
    legacy.set_enable_adc(true);
    let mut query = vec![0u8; legacy.quantize_size()];
    legacy.quantize_vector(bytemuck::cast_slice(&raw[..128]), &mut query, true);
    assert_eq!(
        &query[..128 * 4],
        bytemuck::cast_slice::<f32, u8>(&raw[..128])
    );

    let (reloaded, reloaded_mem, _) = save_and_reload_all(legacy.as_ref(), "rabitq_v2");
    assert_eq!(reloaded.buffer_size(), legacy.buffer_size());
    reloaded_mem.set_enable_adc(true);
    let mut loaded_query = vec![0u8; reloaded_mem.quantize_size()];
    reloaded_mem.quantize_vector(bytemuck::cast_slice(&raw[..128]), &mut loaded_query, true);
    assert_eq!(query, loaded_query);

    let raw70 = make_rabitq_test_vectors(16, 70);
    let mut q_v2 = RaBitQQuantizer::new(70, 4, false).unwrap();
    q_v2.train_v2_identity(&raw70, 16).unwrap();
    assert_eq!(q_v2.model_version(), LEGACY_MODEL_VERSION);
    assert_eq!(
        q_v2.set_local_centroids(&raw70[..70 * 2], 2),
        Err(ErrorCode::FailedParseValue)
    );
}

#[test]
fn test_rabitq_v4_local_centroids_preserve_adc_sdc_and_persistence() {
    // Port of RaBitQLocalCentroidsPreserveADCSDCAndPersistence across bits 1, 2, 3, 4, 7, 8
    let count = 32usize;
    let center_count = 4usize;

    for &dimension in &[70usize, 128] {
        for &bits in &[1u8, 2, 3, 4, 7, 8] {
            let mut values = vec![0.0_f32; count * dimension];
            for i in 0..count {
                for d in 0..dimension {
                    values[i * dimension + d] =
                        8.0 * ((i / 8) as f32) + (((i + 1) * (d + 1)) as f32).sin();
                }
            }
            let mut centers = vec![0.0_f32; center_count * dimension];
            for c in 0..center_count {
                centers[c * dimension..(c + 1) * dimension]
                    .copy_from_slice(&values[(c * 8) * dimension..(c * 8 + 1) * dimension]);
            }

            let mut quantizer =
                RaBitQQuantizer::new(dimension as DimensionType, bits, false).unwrap();
            quantizer.train(&values, count).unwrap();
            let global_size = quantizer.buffer_size();

            quantizer
                .set_local_centroids(&centers, center_count)
                .unwrap();
            assert_eq!(quantizer.model_version(), IP_LOCAL_MODEL_VERSION);
            assert_eq!(quantizer.local_centroid_count(), center_count);
            assert_eq!(quantizer.num_subvectors(), 128 * (bits as i32) / 8 + 28);
            assert_eq!(
                quantizer.buffer_size(),
                global_size + 4 + (center_count * 128 * 4) as u64
            );

            let code_dim = quantizer.num_subvectors() as usize;
            let mut codes = vec![0u8; count * code_dim];
            for i in 0..count {
                quantizer.quantize_vector(
                    bytemuck::cast_slice(&values[i * dimension..(i + 1) * dimension]),
                    &mut codes[i * code_dim..(i + 1) * code_dim],
                    false,
                );
            }

            let (disk_loaded, mem_loaded, _) = save_and_reload_all(&quantizer, "rabitq_v4");
            let cloned = Arc::new(quantizer.clone_with_bits(bits).unwrap()) as Arc<dyn IQuantizer>;
            let other_bits = quantizer
                .clone_with_bits(if bits == 7 { 8 } else { 7 })
                .unwrap();
            assert_eq!(other_bits.local_centroid_count(), center_count);

            for model in [&disk_loaded, &mem_loaded, &cloned] {
                model.set_enable_adc(true);
                assert_eq!(
                    model.quantize_size(),
                    (128 + 2 + center_count + 1 + center_count) * 4
                );

                let mut query = vec![0u8; model.quantize_size()];
                model.quantize_vector(
                    bytemuck::cast_slice(&values[..dimension]),
                    &mut query,
                    true,
                );

                let mut encoded = vec![0u8; code_dim];
                for i in 0..count {
                    model.quantize_vector(
                        bytemuck::cast_slice(&values[i * dimension..(i + 1) * dimension]),
                        &mut encoded,
                        false,
                    );
                    let orig_code = &codes[i * code_dim..(i + 1) * code_dim];
                    assert_eq!(&encoded, orig_code);
                    assert!(model.l2_distance(&query, orig_code).is_finite());
                }

                for center in 0..center_count {
                    let c_code = &codes[(center * 8) * code_dim..(center * 8 + 1) * code_dim];
                    let stored_id =
                        u32::from_le_bytes(c_code[code_dim - 4..code_dim].try_into().unwrap())
                            as usize;
                    assert_eq!(stored_id, center);

                    let mut rec = vec![0.0_f32; dimension];
                    model.reconstruct_vector(c_code, bytemuck::cast_slice_mut(&mut rec));
                    let target = &centers[center * dimension..(center + 1) * dimension];
                    let mut exact = 0.0_f64;
                    for d in 0..dimension {
                        assert!((rec[d] - target[d]).abs() < 2e-4);
                        let diff = (values[d] - target[d]) as f64;
                        exact += diff * diff;
                    }
                    let est = model.l2_distance(&query, c_code);
                    let tol = (0.001_f32).max((exact as f32) * 1e-5);
                    assert!(
                        (est - (exact as f32)).abs() <= tol,
                        "center distance mismatch: est={est}, exact={exact}"
                    );
                }

                let first_idx = if dimension == 128 { 3 } else { 0 };
                let first = &codes[first_idx * code_dim..(first_idx + 1) * code_dim];
                let second = &codes[25 * code_dim..26 * code_dim];
                let mut rec_first = vec![0.0_f32; dimension];
                model.reconstruct_vector(first, bytemuck::cast_slice_mut(&mut rec_first));
                model.quantize_vector(bytemuck::cast_slice(&rec_first), &mut query, true);
                let adc_dist = model.l2_distance(&query, second);

                model.set_enable_adc(false);
                let sdc_via_l2 = model.l2_distance(first, second);
                let sdc_direct = model.l2_distance_sdc(first, second);
                assert_relative_eq!(sdc_via_l2, adc_dist, max_relative = 1e-4, epsilon = 1e-4);
                assert_eq!(sdc_via_l2, sdc_direct);
            }

            let mut saved = Vec::new();
            quantizer.save_quantizer(&mut saved).unwrap();
            let count_off = global_size as usize;
            saved[count_off..count_off + 4].copy_from_slice(&0u32.to_le_bytes());
            assert!(matches!(
                load_quantizer_from_bytes(&saved),
                Err(ErrorCode::FailedParseValue)
            ));
        }
    }
}

#[test]
#[should_panic(expected = "Invalid local RaBitQ centroid ID")]
fn test_rabitq_v4_invalid_centroid_id_panics() {
    let dim = 64usize;
    let raw = make_rabitq_test_vectors(8, dim);
    let q = train_rabitq(
        &raw,
        8,
        dim as DimensionType,
        3,
        false,
        Some(&raw[..2 * dim]),
    )
    .unwrap();
    let code_dim = q.num_subvectors() as usize;
    let mut c0 = vec![0u8; code_dim];
    let mut c1 = vec![0u8; code_dim];
    q.quantize_vector(bytemuck::cast_slice(&raw[..dim]), &mut c0, false);
    q.quantize_vector(bytemuck::cast_slice(&raw[dim..2 * dim]), &mut c1, false);
    c1[code_dim - 4..code_dim].copy_from_slice(&2u32.to_le_bytes());
    let _ = q.l2_distance_sdc(&c0, &c1);
}

#[test]
fn test_rabitq_directional_sdc_and_adc_toggle_invariance() {
    let count = 64usize;
    let dim = 128usize;
    let mut rng = ChaCha8Rng::seed_from_u64(888);
    let raw: Vec<f32> = (0..count * dim)
        .map(|_| rng.gen_range(-10.0_f32..10.0_f32))
        .collect();
    let centers = train_kmeans_f32(&raw, count, dim as DimensionType, 4, 15, 42).unwrap();

    for local in [false, true] {
        let q = train_rabitq(
            &raw,
            count,
            dim as DimensionType,
            4,
            false,
            if local {
                Some(centers.as_slice())
            } else {
                None
            },
        )
        .unwrap();

        let code_dim = q.num_subvectors() as usize;
        let mut codes = vec![0u8; count * code_dim];
        for i in 0..count {
            q.quantize_vector(
                bytemuck::cast_slice(&raw[i * dim..(i + 1) * dim]),
                &mut codes[i * code_dim..(i + 1) * code_dim],
                false,
            );
        }

        q.set_enable_adc(false);
        let mut sdc_off = Vec::new();
        for x in 0..8 {
            for y in 8..16 {
                let cx = &codes[x * code_dim..(x + 1) * code_dim];
                let cy = &codes[y * code_dim..(y + 1) * code_dim];
                let d_sdc = q.l2_distance_sdc(cx, cy);
                let d_l2 = q.l2_distance(cx, cy);
                assert_eq!(d_sdc, d_l2);
                sdc_off.push(d_sdc);
            }
        }

        q.set_enable_adc(true);
        let mut idx = 0usize;
        let mut asymmetric_pairs = 0usize;
        for x in 0..8 {
            for y in 8..16 {
                let cx = &codes[x * code_dim..(x + 1) * code_dim];
                let cy = &codes[y * code_dim..(y + 1) * code_dim];
                let d_xy = q.l2_distance_sdc(cx, cy);
                let d_yx = q.l2_distance_sdc(cy, cx);
                assert_eq!(d_xy, sdc_off[idx]);
                if (d_xy - d_yx).abs() > 1e-4 {
                    asymmetric_pairs += 1;
                }

                let mut rec_x = vec![0.0_f32; dim];
                q.reconstruct_vector(cx, bytemuck::cast_slice_mut(&mut rec_x));
                let mut q_buf = vec![0u8; q.quantize_size()];
                q.quantize_vector(bytemuck::cast_slice(&rec_x), &mut q_buf, true);
                let d_from_reconstructed_adc = q.l2_distance(&q_buf, cy);
                assert_relative_eq!(
                    d_xy,
                    d_from_reconstructed_adc,
                    max_relative = 1e-4,
                    epsilon = 1e-3
                );

                idx += 1;
            }
        }
        assert!(
            asymmetric_pairs > 0,
            "RaBitQ directional SDC should exhibit operand directionality"
        );
    }
}

#[test]
fn test_rabitq_adc_vs_sdc_recall_and_correlation_across_bit_widths() {
    let mut rng = ChaCha8Rng::seed_from_u64(20261203);
    let n = 200usize;
    let q_count = 24usize;
    let dim = 128usize;
    let k_top = 10usize;

    let num_clusters = 8usize;
    let cluster_centers: Vec<f32> = (0..num_clusters * dim)
        .map(|_| rng.gen_range(-20.0_f32..20.0_f32))
        .collect();
    let mut base = vec![0.0_f32; n * dim];
    for i in 0..n {
        let c = i % num_clusters;
        for d in 0..dim {
            base[i * dim + d] = cluster_centers[c * dim + d] + rng.gen_range(-4.0_f32..4.0_f32);
        }
    }
    let mut queries = vec![0.0_f32; q_count * dim];
    for i in 0..q_count {
        let c = i % num_clusters;
        for d in 0..dim {
            queries[i * dim + d] =
                cluster_centers[c * dim + d] + rng.gen_range(-4.0_f32..4.0_f32);
        }
    }

    let learned_centers =
        train_kmeans_f32(&base, n, dim as DimensionType, num_clusters, 20, 42).unwrap();

    let mut global_recalls = std::collections::HashMap::new();

    for local in [false, true] {
        let mut prev_corr = 0.0_f64;
        for &bits in &[1u8, 2, 3, 4, 7, 8] {
            let q = train_rabitq(
                &base,
                n,
                dim as DimensionType,
                bits,
                false,
                if local {
                    Some(learned_centers.as_slice())
                } else {
                    None
                },
            )
            .unwrap();

            let code_dim = q.num_subvectors() as usize;
            let mut codes = vec![0u8; n * code_dim];
            for i in 0..n {
                q.quantize_vector(
                    bytemuck::cast_slice(&base[i * dim..(i + 1) * dim]),
                    &mut codes[i * code_dim..(i + 1) * code_dim],
                    false,
                );
            }

            let mut gt_dists = Vec::with_capacity(q_count * n);
            let mut adc_dists = Vec::with_capacity(q_count * n);
            let mut sdc_dists = Vec::with_capacity(q_count * n);
            let mut adc_hits = 0usize;

            for qi in 0..q_count {
                let q_slice = &queries[qi * dim..(qi + 1) * dim];
                let q_bytes = bytemuck::cast_slice::<f32, u8>(q_slice);
                let gt = exact_top_k_l2(q_slice, &base, n, dim, k_top);

                q.set_enable_adc(true);
                let mut q_adc = vec![0u8; q.quantize_size()];
                q.quantize_vector(q_bytes, &mut q_adc, true);

                let mut q_code = vec![0u8; code_dim];
                q.quantize_vector(q_bytes, &mut q_code, false);

                let mut scores = Vec::with_capacity(n);
                for bi in 0..n {
                    let b_slice = &base[bi * dim..(bi + 1) * dim];
                    let c_slice = &codes[bi * code_dim..(bi + 1) * code_dim];
                    gt_dists.push(compute_l2_distance(q_slice, b_slice));
                    let d_adc = q.l2_distance(&q_adc, c_slice);
                    let d_sdc = q.l2_distance_sdc(&q_code, c_slice);
                    adc_dists.push(d_adc);
                    sdc_dists.push(d_sdc);
                    scores.push((bi, d_adc));
                }
                scores.sort_by(|a, b| a.1.total_cmp(&b.1));
                for &g in &gt {
                    if scores[..k_top].iter().any(|&(idx, _)| idx == g) {
                        adc_hits += 1;
                    }
                }
            }

            let corr_adc = pearson_correlation(&gt_dists, &adc_dists);
            let corr_sdc = pearson_correlation(&gt_dists, &sdc_dists);
            let recall_adc = (adc_hits as f32) / ((q_count * k_top) as f32);

            if !local {
                global_recalls.insert(bits, recall_adc);
            } else if bits <= 4 {
                let g_rec = global_recalls[&bits];
                assert!(
                    recall_adc > g_rec,
                    "Expected v4 local RaBitQ recall ({recall_adc}) > v3 global recall ({g_rec}) at bits={bits}"
                );
            }

            assert!(
                corr_adc > 0.90,
                "local={local}, bits={bits}: ADC corr too low ({corr_adc})"
            );
            assert!(
                corr_sdc > 0.85,
                "local={local}, bits={bits}: SDC corr too low ({corr_sdc})"
            );
            if bits >= 3 {
                assert!(
                    corr_adc > 0.985 && recall_adc > 0.65,
                    "local={local}, bits={bits}: expected high accuracy (corr={corr_adc}, recall={recall_adc})"
                );
            }
            if bits >= 7 {
                assert!(
                    corr_adc > 0.999 && recall_adc > 0.90,
                    "local={local}, bits={bits}: expected near-exact accuracy (corr={corr_adc}, recall={recall_adc})"
                );
            }
            assert!(
                corr_adc + 1e-3 >= prev_corr,
                "local={local}, bits={bits}: correlation regressed ({corr_adc} < {prev_corr})"
            );
            prev_corr = corr_adc;
        }
    }
}

// ============================================================================
// 5. RaBitQAutoTuner & Polymorphic Loader Edge-Case Tests
// ============================================================================

#[test]
fn test_rabitq_auto_tuner_selects_first_qualifying_bit() {
    let mut evaluated = Vec::new();
    let (selected, recall) = RaBitQAutoTuner::select_minimum_bits(0.75, |bits| {
        evaluated.push(bits);
        Ok((bits as f32) * 0.2)
    })
    .unwrap();

    assert_eq!(selected, 4);
    assert_relative_eq!(recall, 0.8, epsilon = 1e-5);
    assert_eq!(evaluated, vec![4, 2, 3]);

    let fail_res = RaBitQAutoTuner::select_minimum_bits(1.0, |_bits| Ok(0.99));
    assert_eq!(fail_res, Err(ErrorCode::Fail));

    assert_eq!(
        RaBitQAutoTuner::select_minimum_bits(1.5, |_bits| Ok(1.0)),
        Err(ErrorCode::FailedParseValue)
    );
}

#[test]
fn test_rabitq_auto_tuner_produces_native_build_handoff() {
    let vector_count = 6usize;
    let query_count = 2usize;
    let dimension = 8;
    let mut base_data = vec![0.0_f32; vector_count * (dimension as usize)];
    for row in 0..vector_count {
        for col in 0..(dimension as usize) {
            base_data[row * (dimension as usize) + col] = (row as f32) * 0.5 + (col as f32) * 0.01;
        }
    }

    let out_dir = LocalScratchDir::new("rabitq_auto_handoff");
    let result = RaBitQAutoTuner::run(
        &base_data,
        vector_count,
        dimension,
        query_count,
        10,
        2,
        0.9,
        DistCalcMethod::L2,
        out_dir.path(),
    )
    .expect("RaBitQAutoTuner::run failed");

    assert_eq!(result.selected_bits, 1);
    assert_eq!(result.code_dimension, result.quantizer.num_subvectors());
    let q_path = result.quantizer_path.as_ref().expect("expected quantizer_path");
    assert!(q_path.exists());

    let loaded = load_quantizer_from_file(q_path)
        .unwrap()
        .expect("expected loaded quantizer");
    assert_eq!(loaded.num_subvectors(), result.code_dimension);
    assert_eq!(loaded.quantizer_type(), QuantizerType::RaBitQQuantizer);
}

#[test]
fn test_rabitq_auto_tuner_selects_multi_bit_for_high_recall() {
    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    let n = 128usize;
    let dim = 64;
    let base: Vec<f32> = (0..n * (dim as usize))
        .map(|_| rng.gen_range(-10.0_f32..10.0_f32))
        .collect();

    let res = RaBitQAutoTuner::run_optional_output(
        &base,
        n,
        dim,
        16,
        5,
        2,
        0.92,
        DistCalcMethod::L2,
        None,
    )
    .unwrap();

    assert!((2..=8).contains(&res.selected_bits));
    assert!(res.recall >= 0.92);
    assert_eq!(res.quantizer.bits(), res.selected_bits);
}

#[test]
fn test_polymorphic_loader_none_and_invalid_inputs() {
    let none_bytes = [QuantizerType::None as u8, VectorValueType::Float as u8];
    assert!(load_quantizer_from_bytes(&none_bytes).unwrap().is_none());
    let mut cursor = Cursor::new(&none_bytes);
    assert!(load_quantizer(&mut cursor).unwrap().is_none());

    let bad_rabitq = [QuantizerType::RaBitQQuantizer as u8, VectorValueType::UInt8 as u8];
    assert!(matches!(
        load_quantizer_from_bytes(&bad_rabitq),
        Err(ErrorCode::FailedParseValue)
    ));

    assert!(matches!(
        load_quantizer_from_bytes(&[99u8, 0u8]),
        Err(ErrorCode::FailedParseValue)
    ));
}

#[test]
fn test_rabitq_prepare_stored_code_query_bit_exact_with_sdc() {
    let dim = 256usize;
    let count = 32usize;
    let raw = make_rabitq_test_vectors(count, dim);
    let centroids = &raw[..4 * dim];

    for bits in [2u8, 4u8, 8u8] {
        for local in [None, Some(centroids)] {
            let q = train_rabitq(&raw, count, dim as DimensionType, bits, false, local).unwrap();
            let code_len = q.num_subvectors() as usize;
            let mut codes = vec![vec![0u8; code_len]; count];
            for i in 0..count {
                let row_bytes = bytemuck::cast_slice(&raw[i * dim..(i + 1) * dim]);
                q.quantize_vector(row_bytes, &mut codes[i], false);
            }

            for adc_flag in [false, true] {
                q.set_enable_adc(adc_flag);
                for x in 0..8 {
                    let prep = q
                        .prepare_stored_code_query(&codes[x])
                        .expect("expected predecoded stored query buffer");
                    assert!(q.is_valid_query_target_len(prep.len()));
                    for y in 0..count {
                        let l2_sdc = q.l2_distance_sdc(&codes[x], &codes[y]);
                        let l2_fast = q.l2_distance(&prep, &codes[y]);
                        assert_eq!(l2_sdc.to_bits(), l2_fast.to_bits());

                        let ip_sdc = q.cosine_distance_sdc(&codes[x], &codes[y]);
                        let ip_fast = q.cosine_distance(&prep, &codes[y]);
                        assert_eq!(ip_sdc.to_bits(), ip_fast.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn test_rabitq_v7_compact_ip_2bit_roundtrip_and_fast_adc() {
    use sptag::Core::Common::rabitq_quantizer::IP_COMPACT_MODEL_VERSION;
    use sptag::Core::Common::{f16_to_f32, f32_to_f16, FastIpQuery256};

    // Verify IEEE-754 binary16 round-to-nearest-even on normal odd/even ties and subnormal ties
    assert_eq!(f32_to_f16(f32::from_bits(0x38ff_f000)), 0x0800);
    assert_eq!(f32_to_f16(f32::from_bits(0x3880_3000)), 0x0402);
    assert_eq!(f32_to_f16(f32::from_bits(0x3880_1000)), 0x0400);
    assert_eq!(f32_to_f16(f32::from_bits(0x3300_0000)), 0x0000);
    assert_eq!(f32_to_f16(f32::from_bits(0x3380_0000)), 0x0001);
    assert_eq!(f32_to_f16(f32::from_bits(0x33c0_0000)), 0x0002);
    assert!((f16_to_f32(f32_to_f16(-1.25_f32)) + 1.25_f32).abs() < 1e-6);

    let dim = 256usize;
    let count = 32usize;
    let base_raw = make_rabitq_test_vectors(count, dim);

    // Test across tiny (1e-5), standard (1.0), and huge (1e+4, where raw <c, r> ~ 1e8 >> 65504!) FP32 scales!
    for &fp32_scale in &[1e-5_f32, 1.0_f32, 1e4_f32] {
        let raw: Vec<f32> = base_raw.iter().map(|&v| v * fp32_scale).collect();
        let q_std = train_rabitq(&raw, count, dim as DimensionType, 2, false, None).unwrap();
        assert_eq!(q_std.num_subvectors(), 88);

        let mut q_compact = q_std.clone_with_bits(2).unwrap();
        q_compact.set_compact_ip(true);
        q_compact.set_enable_adc(true);
        assert!(q_compact.is_compact_ip());
        assert_eq!(q_compact.model_version(), IP_COMPACT_MODEL_VERSION);
        assert_eq!(q_compact.num_subvectors(), 68);
        let adc_params = q_compact
            .rabitq_global_ip_adc_params()
            .expect("expected compact ADC params");
        assert_eq!(adc_params.0, 256);
        assert_eq!(adc_params.1, 2);
        assert!(adc_params.2.is_some());

        let mut saved = Vec::new();
        q_compact.save_quantizer(&mut saved).unwrap();
        assert_eq!(saved.len() as u64, q_compact.buffer_size());
        let reloaded = load_quantizer_from_bytes(&saved)
            .unwrap()
            .expect("expected loaded compact v7 quantizer");
        assert_eq!(reloaded.num_subvectors(), 68);
        reloaded.set_enable_adc(true);
        let reloaded_params = reloaded
            .rabitq_global_ip_adc_params()
            .expect("expected reloaded compact ADC params");
        assert_eq!(reloaded_params, adc_params);

        q_std.set_enable_adc(true);

        let mut q_buf = vec![0u8; reloaded.quantize_size()];
        reloaded.quantize_vector(bytemuck::cast_slice(&raw[..dim]), &mut q_buf, true);
        let fast_q_opt = FastIpQuery256::from_adc_buffer(&q_buf, 256, 2, reloaded_params.2);

        for i in 0..count {
            let vec_bytes = bytemuck::cast_slice(&raw[i * dim..(i + 1) * dim]);
            let mut c_std = vec![0u8; 88];
            let mut c_cmp = vec![0u8; 68];
            q_std.quantize_vector(vec_bytes, &mut c_std, false);
            reloaded.quantize_vector(vec_bytes, &mut c_cmp, false);
            assert_eq!(&c_std[..64], &c_cmp[..64]);

            let d_std = q_std.cosine_distance(&q_buf, &c_std);
            let d_cmp = reloaded.cosine_distance(&q_buf, &c_cmp);
            assert!(d_cmp.is_finite(), "scale={fp32_scale}: non-finite d_cmp={d_cmp}");
            let scale_eps = 2e-2_f32 * (fp32_scale * fp32_scale).max(1.0);
            assert_relative_eq!(d_cmp, d_std, max_relative = 3e-3, epsilon = scale_eps);

            #[cfg(target_arch = "x86_64")]
            if let Some(ref fast_q) = fast_q_opt {
                assert!(fast_q.compact_ip);
                let d_fast = unsafe { fast_q.score_code_avx512(&c_cmp) };
                assert!(d_fast.is_finite(), "scale={fp32_scale}: non-finite d_fast={d_fast}");
                assert_relative_eq!(d_fast, d_std, max_relative = 3e-3, epsilon = scale_eps);
            }

            let mut rec = vec![0.0_f32; dim];
            reloaded.reconstruct_vector(&c_cmp, bytemuck::cast_slice_mut(&mut rec));
            assert!(rec.iter().all(|v| v.is_finite()));
        }
    }
}

