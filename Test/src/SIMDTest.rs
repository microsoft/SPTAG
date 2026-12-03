use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::{DistCalcMethod, VectorElement, VectorValueType};
use sptag::Core::Common::*;

const TEST_DIMS: &[usize] = &[
    0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 133, 256, 512, 784,
    1024,
];

fn assert_rel_close(actual: f32, expected: f32, rel_tol: f32, ctx: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(actual.abs()).max(1e-6);
    assert!(
        diff <= rel_tol * scale,
        "{ctx}: actual={actual}, expected={expected}, diff={diff}, rel={}",
        diff / scale
    );
}

// ============================================================================
// 1. InstructionSet & Runtime Feature Detection Tests
// ============================================================================
#[test]
fn test_instruction_set_detection() {
    let f = cpu_features();
    assert_eq!(f.sse, InstructionSet::sse());
    assert_eq!(f.sse2, InstructionSet::sse2());
    assert_eq!(f.avx, InstructionSet::avx());
    assert_eq!(f.avx2, InstructionSet::avx2());
    assert_eq!(f.fma, InstructionSet::fma());
    assert_eq!(f.has_avx512(), InstructionSet::avx512());
    assert!(!InstructionSet::instruction_set_name().is_empty());
}

// ============================================================================
// 2. Port of DistanceTest.cpp: All Types, All Methods, All ISAs, Odd Dims
// ============================================================================
#[test]
fn test_distance_i8_all_dims_and_isas() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1001);
    for &dim in TEST_DIMS {
        let x: Vec<i8> = (0..dim).map(|_| rng.gen_range(-127i8..=127i8)).collect();
        let y: Vec<i8> = (0..dim).map(|_| rng.gen_range(-127i8..=127i8)).collect();

        let l2_ref = distance::scalar::l2_i8(&x, &y);
        let cos_ref = distance::scalar::cosine_i8(&x, &y);

        // Max L2 for dim <= 256 and i8 in [-127, 127] is 16,515,072 < 2^24 (16,777,216), so f32 is 100% exact!
        let exact = dim <= 256;

        let l2_disp = compute_l2_distance(&x, &y);
        let cos_disp = compute_cosine_distance(&x, &y);
        let ip_disp = compute_distance(&x, &y, DistCalcMethod::InnerProduct);
        assert_eq!(cos_disp, ip_disp);
        assert_eq!(compute_distance(&x, &y, DistCalcMethod::Undefined), 0.0);

        if exact {
            assert_eq!(l2_disp, l2_ref, "i8 L2 exact mismatch at dim={dim}");
            assert_eq!(cos_disp, cos_ref, "i8 Cosine exact mismatch at dim={dim}");
        } else {
            assert_rel_close(l2_disp, l2_ref, 1e-5, &format!("i8 L2 dim={dim}"));
            assert_rel_close(cos_disp, cos_ref, 1e-5, &format!("i8 Cosine dim={dim}"));
        }

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if cpu_features().has_sse2() {
                let s_l2 = distance::sse2::l2_i8(&x, &y);
                let s_cos = distance::sse2::cosine_i8(&x, &y);
                if exact {
                    assert_eq!(s_l2, l2_ref, "SSE2 i8 L2 dim={dim}");
                    assert_eq!(s_cos, cos_ref, "SSE2 i8 Cos dim={dim}");
                } else {
                    assert_rel_close(s_l2, l2_ref, 1e-5, "SSE2 i8 L2");
                    assert_rel_close(s_cos, cos_ref, 1e-5, "SSE2 i8 Cos");
                }
            }
            if cpu_features().has_avx2_fma() {
                let a_l2 = distance::avx2::l2_i8(&x, &y);
                let a_cos = distance::avx2::cosine_i8(&x, &y);
                if exact {
                    assert_eq!(a_l2, l2_ref, "AVX2 i8 L2 dim={dim}");
                    assert_eq!(a_cos, cos_ref, "AVX2 i8 Cos dim={dim}");
                } else {
                    assert_rel_close(a_l2, l2_ref, 1e-5, "AVX2 i8 L2");
                    assert_rel_close(a_cos, cos_ref, 1e-5, "AVX2 i8 Cos");
                }
            }
            if cpu_features().has_avx512() {
                let z_l2 = distance::avx512::l2_i8(&x, &y);
                let z_cos = distance::avx512::cosine_i8(&x, &y);
                if exact {
                    assert_eq!(z_l2, l2_ref, "AVX512 i8 L2 dim={dim}");
                    assert_eq!(z_cos, cos_ref, "AVX512 i8 Cos dim={dim}");
                } else {
                    assert_rel_close(z_l2, l2_ref, 1e-5, "AVX512 i8 L2");
                    assert_rel_close(z_cos, cos_ref, 1e-5, "AVX512 i8 Cos");
                }
            }
        }
    }
}

#[test]
fn test_distance_u8_all_dims_and_isas() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1002);
    for &dim in TEST_DIMS {
        let x: Vec<u8> = (0..dim).map(|_| rng.gen()).collect();
        let y: Vec<u8> = (0..dim).map(|_| rng.gen()).collect();

        let l2_ref = distance::scalar::l2_u8(&x, &y);
        let cos_ref = distance::scalar::cosine_u8(&x, &y);
        let exact = dim <= 256;

        let l2_disp = compute_l2_distance(&x, &y);
        let cos_disp = compute_cosine_distance(&x, &y);
        let ip_disp = compute_distance(&x, &y, DistCalcMethod::InnerProduct);
        assert_eq!(cos_disp, ip_disp);

        if exact {
            assert_eq!(l2_disp, l2_ref, "u8 L2 exact mismatch at dim={dim}");
            assert_eq!(cos_disp, cos_ref, "u8 Cosine exact mismatch at dim={dim}");
        } else {
            assert_rel_close(l2_disp, l2_ref, 1e-5, &format!("u8 L2 dim={dim}"));
            assert_rel_close(cos_disp, cos_ref, 1e-5, &format!("u8 Cosine dim={dim}"));
        }

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if cpu_features().has_sse2() {
                assert_rel_close(distance::sse2::l2_u8(&x, &y), l2_ref, 1e-5, "SSE2 u8 L2");
                assert_rel_close(
                    distance::sse2::cosine_u8(&x, &y),
                    cos_ref,
                    1e-5,
                    "SSE2 u8 Cos",
                );
            }
            if cpu_features().has_avx2_fma() {
                assert_rel_close(distance::avx2::l2_u8(&x, &y), l2_ref, 1e-5, "AVX2 u8 L2");
                assert_rel_close(
                    distance::avx2::cosine_u8(&x, &y),
                    cos_ref,
                    1e-5,
                    "AVX2 u8 Cos",
                );
            }
            if cpu_features().has_avx512() {
                assert_rel_close(
                    distance::avx512::l2_u8(&x, &y),
                    l2_ref,
                    1e-5,
                    "AVX512 u8 L2",
                );
                assert_rel_close(
                    distance::avx512::cosine_u8(&x, &y),
                    cos_ref,
                    1e-5,
                    "AVX512 u8 Cos",
                );
            }
        }
    }
}

#[test]
fn test_distance_i16_small_exact_and_full_range() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1003);

    // 1. Small integer range [-100, 100]: exact integer equality in f32!
    for &dim in TEST_DIMS {
        let x: Vec<i16> = (0..dim).map(|_| rng.gen_range(-100i16..=100i16)).collect();
        let y: Vec<i16> = (0..dim).map(|_| rng.gen_range(-100i16..=100i16)).collect();

        let l2_ref = distance::scalar::l2_i16(&x, &y);
        let l2_disp = compute_l2_distance(&x, &y);
        if dim <= 256 {
            assert_eq!(l2_disp, l2_ref, "small i16 L2 exact mismatch at dim={dim}");
        } else {
            assert_rel_close(l2_disp, l2_ref, 1e-5, "small i16 L2");
        }
    }

    // 2. Full SPTAG i16 range [-32767, 32767] matching DistanceTest.cpp!
    for &dim in TEST_DIMS {
        let x: Vec<i16> = (0..dim)
            .map(|_| rng.gen_range(-32767i16..=32767i16))
            .collect();
        let y: Vec<i16> = (0..dim)
            .map(|_| rng.gen_range(-32767i16..=32767i16))
            .collect();

        let l2_ref = distance::scalar::l2_i16(&x, &y);
        let cos_ref = distance::scalar::cosine_i16(&x, &y);

        assert_rel_close(
            compute_l2_distance(&x, &y),
            l2_ref,
            1e-4,
            &format!("i16 L2 dim={dim}"),
        );
        assert_rel_close(
            compute_cosine_distance(&x, &y),
            cos_ref,
            1e-4,
            &format!("i16 Cosine dim={dim}"),
        );

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if cpu_features().has_sse2() {
                assert_rel_close(distance::sse2::l2_i16(&x, &y), l2_ref, 1e-4, "SSE2 i16 L2");
                assert_rel_close(
                    distance::sse2::cosine_i16(&x, &y),
                    cos_ref,
                    1e-4,
                    "SSE2 i16 Cos",
                );
            }
            if cpu_features().has_avx2_fma() {
                assert_rel_close(distance::avx2::l2_i16(&x, &y), l2_ref, 1e-4, "AVX2 i16 L2");
                assert_rel_close(
                    distance::avx2::cosine_i16(&x, &y),
                    cos_ref,
                    1e-4,
                    "AVX2 i16 Cos",
                );
            }
            if cpu_features().has_avx512() {
                assert_rel_close(
                    distance::avx512::l2_i16(&x, &y),
                    l2_ref,
                    1e-4,
                    "AVX512 i16 L2",
                );
                assert_rel_close(
                    distance::avx512::cosine_i16(&x, &y),
                    cos_ref,
                    1e-4,
                    "AVX512 i16 Cos",
                );
            }
        }
    }
}

#[test]
fn test_distance_f32_all_dims_and_isas() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1004);
    for &dim in TEST_DIMS {
        let x: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
        let y: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();

        let l2_ref = distance::scalar::l2_f32(&x, &y);
        let cos_ref = distance::scalar::cosine_f32(&x, &y);

        assert_rel_close(
            compute_l2_distance(&x, &y),
            l2_ref,
            1e-4,
            &format!("f32 L2 dim={dim}"),
        );
        assert_rel_close(
            compute_cosine_distance(&x, &y),
            cos_ref,
            1e-4,
            &format!("f32 Cosine dim={dim}"),
        );
        assert_eq!(
            compute_distance(&x, &y, DistCalcMethod::InnerProduct),
            compute_cosine_distance(&x, &y)
        );

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if cpu_features().has_sse2() {
                assert_rel_close(distance::sse2::l2_f32(&x, &y), l2_ref, 1e-4, "SSE2 f32 L2");
                assert_rel_close(
                    distance::sse2::cosine_f32(&x, &y),
                    cos_ref,
                    1e-4,
                    "SSE2 f32 Cos",
                );
            }
            if cpu_features().has_avx2_fma() {
                assert_rel_close(distance::avx2::l2_f32(&x, &y), l2_ref, 1e-4, "AVX2 f32 L2");
                assert_rel_close(
                    distance::avx2::cosine_f32(&x, &y),
                    cos_ref,
                    1e-4,
                    "AVX2 f32 Cos",
                );
            }
            if cpu_features().has_avx512() {
                assert_rel_close(
                    distance::avx512::l2_f32(&x, &y),
                    l2_ref,
                    1e-4,
                    "AVX512 f32 L2",
                );
                assert_rel_close(
                    distance::avx512::cosine_f32(&x, &y),
                    cos_ref,
                    1e-4,
                    "AVX512 f32 Cos",
                );
            }
        }
    }
}

#[test]
fn test_compute_distance_bytes_aligned_and_unaligned() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x2001);

    for &dim in &[3usize, 17, 63, 65, 100, 128, 133] {
        // Unaligned f32 bytes (offset by 1 and 3 bytes!)
        let xf: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let yf: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let mut bx = vec![0xAAu8; 1 + dim * 4 + 5];
        let mut by = vec![0xBBu8; 3 + dim * 4 + 5];
        bx[1..1 + dim * 4].copy_from_slice(bytemuck::cast_slice(&xf));
        by[3..3 + dim * 4].copy_from_slice(bytemuck::cast_slice(&yf));

        let d_l2 = compute_distance_bytes(
            VectorValueType::Float,
            DistCalcMethod::L2,
            &bx[1..],
            &by[3..],
            dim,
        );
        let d_cos = compute_distance_bytes(
            VectorValueType::Float,
            DistCalcMethod::Cosine,
            &bx[1..],
            &by[3..],
            dim,
        );
        assert_eq!(d_l2, compute_l2_distance(&xf, &yf));
        assert_eq!(d_cos, compute_cosine_distance(&xf, &yf));

        // Unaligned i16 bytes (offset by 1 byte!)
        let xi16: Vec<i16> = (0..dim).map(|_| rng.gen_range(-1000i16..1000i16)).collect();
        let yi16: Vec<i16> = (0..dim).map(|_| rng.gen_range(-1000i16..1000i16)).collect();
        let mut bxi = vec![0u8; 1 + dim * 2];
        let mut byi = vec![0u8; 1 + dim * 2];
        bxi[1..].copy_from_slice(bytemuck::cast_slice(&xi16));
        byi[1..].copy_from_slice(bytemuck::cast_slice(&yi16));

        assert_eq!(
            compute_distance_bytes(
                VectorValueType::Int16,
                DistCalcMethod::L2,
                &bxi[1..],
                &byi[1..],
                dim
            ),
            compute_l2_distance(&xi16, &yi16)
        );
        assert_eq!(
            compute_distance_bytes(
                VectorValueType::Int16,
                DistCalcMethod::InnerProduct,
                &bxi[1..],
                &byi[1..],
                dim
            ),
            compute_cosine_distance(&xi16, &yi16)
        );
    }

    // Cosine similarity <-> distance conversion helpers
    let sim = 0.75_f32;
    let d_i8 = convert_cosine_similarity_to_distance::<i8>(sim);
    assert_rel_close(
        convert_distance_back_to_cosine_similarity::<i8>(d_i8),
        sim,
        1e-6,
        "i8 sim roundtrip",
    );
    let d_f32 = convert_cosine_similarity_to_distance::<f32>(sim);
    assert_rel_close(
        convert_distance_back_to_cosine_similarity::<f32>(d_f32),
        sim,
        1e-6,
        "f32 sim roundtrip",
    );
}

#[test]
fn test_multithreaded_distance_selector() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x2002);
    let dim = 133usize;
    let count = 256usize;
    let x: Vec<Vec<i8>> = (0..count)
        .map(|_| (0..dim).map(|_| rng.gen_range(-127i8..=127i8)).collect())
        .collect();
    let y: Vec<Vec<i8>> = (0..count)
        .map(|_| (0..dim).map(|_| rng.gen_range(-127i8..=127i8)).collect())
        .collect();

    let expected: Vec<f32> = (0..count)
        .map(|i| distance::scalar::l2_i8(&x[i], &y[i]))
        .collect();

    let fn_ptr = select_distance_fn::<i8>(DistCalcMethod::L2);
    let mut actual = vec![0.0f32; count];
    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in actual.chunks_mut(64).enumerate() {
            let x_ref = &x;
            let y_ref = &y;
            s.spawn(move || {
                let start = chunk_idx * 64;
                for (k, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = fn_ptr(&x_ref[start + k], &y_ref[start + k]);
                }
            });
        }
    });
    assert_eq!(actual, expected);
}

// ============================================================================
// 3. Port of SIMDTest.cpp & Vector Utilities (ComputeSum, Mean, Normalize)
// ============================================================================
#[test]
fn test_compute_sum_all_types_and_dims() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x3001);

    for &dim in TEST_DIMS {
        // i8 (including wrapping edge cases)
        let x_i8: Vec<i8> = (0..dim).map(|_| rng.gen()).collect();
        let y_i8: Vec<i8> = (0..dim).map(|_| rng.gen()).collect();
        let mut ref_i8 = x_i8.clone();
        simd_utils::scalar::sum_i8(&mut ref_i8, &y_i8);
        let mut got_i8 = x_i8.clone();
        compute_sum(&mut got_i8, &y_i8);
        assert_eq!(got_i8, ref_i8, "sum_i8 mismatch at dim={dim}");

        // u8
        let x_u8: Vec<u8> = (0..dim).map(|_| rng.gen()).collect();
        let y_u8: Vec<u8> = (0..dim).map(|_| rng.gen()).collect();
        let mut ref_u8 = x_u8.clone();
        simd_utils::scalar::sum_u8(&mut ref_u8, &y_u8);
        let mut got_u8 = x_u8.clone();
        compute_sum(&mut got_u8, &y_u8);
        assert_eq!(got_u8, ref_u8, "sum_u8 mismatch at dim={dim}");

        // i16
        let x_i16: Vec<i16> = (0..dim).map(|_| rng.gen()).collect();
        let y_i16: Vec<i16> = (0..dim).map(|_| rng.gen()).collect();
        let mut ref_i16 = x_i16.clone();
        simd_utils::scalar::sum_i16(&mut ref_i16, &y_i16);
        let mut got_i16 = x_i16.clone();
        compute_sum(&mut got_i16, &y_i16);
        assert_eq!(got_i16, ref_i16, "sum_i16 mismatch at dim={dim}");

        // f32
        let x_f32: Vec<f32> = (0..dim).map(|_| rng.gen_range(-10.0f32..10.0f32)).collect();
        let y_f32: Vec<f32> = (0..dim).map(|_| rng.gen_range(-10.0f32..10.0f32)).collect();
        let mut ref_f32 = x_f32.clone();
        simd_utils::scalar::sum_f32(&mut ref_f32, &y_f32);
        let mut got_f32 = x_f32.clone();
        compute_sum(&mut got_f32, &y_f32);
        assert_eq!(got_f32, ref_f32, "sum_f32 mismatch at dim={dim}");

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if cpu_features().has_sse2() {
                let mut t = x_f32.clone();
                simd_utils::sse2::sum_f32(&mut t, &y_f32);
                assert_eq!(t, ref_f32);
                let mut ti = x_i8.clone();
                simd_utils::sse2::sum_i8(&mut ti, &y_i8);
                assert_eq!(ti, ref_i8);
            }
            if cpu_features().has_avx2_fma() {
                let mut t = x_f32.clone();
                simd_utils::avx2::sum_f32(&mut t, &y_f32);
                assert_eq!(t, ref_f32);
                let mut ti = x_i16.clone();
                simd_utils::avx2::sum_i16(&mut ti, &y_i16);
                assert_eq!(ti, ref_i16);
            }
        }
    }
}

#[test]
fn test_sum_and_mean_and_normalization() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x3002);

    for &dim in &[3usize, 17, 63, 65, 100, 128, 133] {
        let rows = 37usize;
        let data: Vec<f32> = (0..rows * dim)
            .map(|_| rng.gen_range(-5.0f32..5.0f32))
            .collect();
        let (sums, means) = compute_sum_and_mean(&data, dim);
        assert_eq!(sums.len(), dim);
        assert_eq!(means.len(), dim);

        for j in 0..dim {
            let mut expected_sum = 0.0_f64;
            for r in 0..rows {
                expected_sum += data[r * dim + j] as f64;
            }
            assert!((sums[j] - expected_sum).abs() < 1e-9);
            assert_rel_close(means[j], (expected_sum / (rows as f64)) as f32, 1e-6, "mean");
        }

        // Single-slice normalize parity (SIMD vs scalar)
        let mut v_simd = data[..dim].to_vec();
        let mut v_scal = data[..dim].to_vec();
        normalize_slice(&mut v_simd, f32::base_value());
        simd_utils::scalar::normalize_slice_scalar(&mut v_scal, f32::base_value());
        for j in 0..dim {
            assert_rel_close(v_simd[j], v_scal[j], 1e-6, "normalize_slice f32");
        }
        // Unit norm check
        let norm_sq: f32 = v_simd.iter().map(|x| x * x).sum();
        assert_rel_close(norm_sq, 1.0, 1e-5, "unit norm");

        // Zero vector uniform fallback check
        let mut zeros = vec![0.0_f32; dim];
        normalize_slice(&mut zeros, 1);
        let expected_uniform = (1.0 / (dim as f64).sqrt()) as f32;
        for &z in &zeros {
            assert_eq!(z, expected_uniform);
        }

        // BatchNormalize parallel vs sequential
        let mut b1 = data.clone();
        let mut b4 = data.clone();
        batch_normalize(&mut b1, dim, 1, 1);
        batch_normalize(&mut b4, dim, 1, 4);
        assert_eq!(b1, b4);

        // Unaligned batch_normalize_bytes
        let mut unaligned = vec![0u8; 1 + data.len() * 4];
        unaligned[1..].copy_from_slice(bytemuck::cast_slice(&data));
        batch_normalize_bytes(VectorValueType::Float, &mut unaligned[1..], dim, 1, 4);
        let expected_bytes = bytemuck::cast_slice::<f32, u8>(&b1);
        assert_eq!(&unaligned[1..], expected_bytes);

        // Integer normalize_slice & compute_mean_typed checks (i8, u8, i16)
        let mut vi8: Vec<i8> = (0..dim).map(|_| rng.gen_range(-100i8..=100i8)).collect();
        let mut vi8_ref = vi8.clone();
        normalize_slice(&mut vi8, i8::base_value());
        simd_utils::scalar::normalize_slice_scalar(&mut vi8_ref, i8::base_value());
        assert_eq!(vi8, vi8_ref);

        let mut vu8: Vec<u8> = (0..dim).map(|_| rng.gen_range(1u8..=200u8)).collect();
        let mut vu8_ref = vu8.clone();
        normalize_slice(&mut vu8, u8::base_value());
        simd_utils::scalar::normalize_slice_scalar(&mut vu8_ref, u8::base_value());
        assert_eq!(vu8, vu8_ref);

        let mut vi16: Vec<i16> = (0..dim).map(|_| rng.gen_range(-5000i16..=5000i16)).collect();
        let mut vi16_ref = vi16.clone();
        normalize_slice(&mut vi16, i16::base_value());
        simd_utils::scalar::normalize_slice_scalar(&mut vi16_ref, i16::base_value());
        assert_eq!(vi16, vi16_ref);

        let i8_rows: Vec<i8> = (0..rows * dim)
            .map(|_| rng.gen_range(-100i8..=100i8))
            .collect();
        let mean_i8 = compute_mean_typed(&i8_rows, dim);
        assert_eq!(mean_i8.len(), dim);
    }
}

#[test]
fn test_rabitq_ip16_non_64_multiples_for_1_4_8_bits() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4099);
    for &dim in &[16usize, 32, 48, 80, 112] {
        let query: Vec<f32> = (0..dim).map(|_| rng.gen_range(-3.0f32..3.0f32)).collect();
        for &bits in &[1usize, 4, 8] {
            let max_code = ((1usize << bits) - 1) as u8;
            let raw: Vec<u8> = (0..dim).map(|_| rng.gen_range(0..=max_code)).collect();
            let mut compact = vec![0u8; rabitq_compact_code_bytes(dim, bits)];
            packing_rabitqplus_code(&raw, &mut compact, dim, bits);
            let mut unpacked = vec![0u8; dim];
            unpacking_rabitqplus_code(&compact, &mut unpacked, dim, bits);
            assert_eq!(unpacked, raw);

            let expected: f32 = query
                .iter()
                .zip(raw.iter())
                .map(|(&q, &c)| q * (c as f32))
                .sum();
            let got = select_excode_ip_fn(bits)(&query, &compact, dim);
            assert_rel_close(got, expected, 1e-5, &format!("ip16 bits={bits} dim={dim}"));
        }
    }
}

// ============================================================================
// 4. RaBitQ Bit-Packing, Inner-Product, Binary Code, FastScan & Rotation Parity
// ============================================================================
#[test]
fn test_rabitq_excode_pack_unpack_and_ip_all_bits_1_to_8() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4001);

    for &dim in &[64usize, 128, 192, 256, 320, 512, 768] {
        let query: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let query_int: Vec<f32> = (0..dim).map(|_| rng.gen_range(-7i32..=7i32) as f32).collect();

        for bits in 1..=8usize {
            let max_code = ((1usize << bits) - 1) as u8;
            let mut raw: Vec<u8> = (0..dim).map(|_| rng.gen_range(0..=max_code)).collect();
            // Force extremal values at boundaries (including index 63 for MSB sign-bit coverage!)
            raw[0] = 0;
            raw[1] = max_code;
            raw[63] = max_code;
            raw[dim - 1] = max_code;

            let compact_bytes = rabitq_compact_code_bytes(dim, bits);
            let mut compact_disp = vec![0xFFu8; compact_bytes];
            let mut compact_scal = vec![0x00u8; compact_bytes];

            packing_rabitqplus_code(&raw, &mut compact_disp, dim, bits);
            rabitq_simd::scalar::packing_rabitqplus_code(&raw, &mut compact_scal, dim, bits);

            // Byte-for-byte identical packing between AVX2 and Scalar!
            assert_eq!(
                compact_disp, compact_scal,
                "Byte-for-byte pack mismatch for bits={bits}, dim={dim}"
            );

            // Exact roundtrip unpack!
            let mut unpacked = vec![0xEEu8; dim];
            unpacking_rabitqplus_code(&compact_disp, &mut unpacked, dim, bits);
            assert_eq!(
                unpacked, raw,
                "Pack->Unpack roundtrip mismatch for bits={bits}, dim={dim}"
            );

            // Reference inner product against unpacked raw codes:
            let expected_ip: f32 = query
                .iter()
                .zip(raw.iter())
                .map(|(&q, &c)| q * (c as f32))
                .sum();
            let expected_ip_int: f32 = query_int
                .iter()
                .zip(raw.iter())
                .map(|(&q, &c)| q * (c as f32))
                .sum();

            let ip_fn = select_excode_ip_fn(bits);
            let got_ip = ip_fn(&query, &compact_disp, dim);
            let got_ip_int = ip_fn(&query_int, &compact_disp, dim);

            assert_eq!(
                got_ip_int, expected_ip_int,
                "Exact integer-valued query IP mismatch for bits={bits}, dim={dim}"
            );
            assert_rel_close(
                got_ip,
                expected_ip,
                1e-5,
                &format!("Float query IP bits={bits}, dim={dim}"),
            );

            // Also verify scalar IP functions directly:
            let scal_ip = match bits {
                1 => rabitq_simd::scalar::ip_fx_u1(&query, &compact_disp, dim),
                2 => rabitq_simd::scalar::ip_fx_u2(&query, &compact_disp, dim),
                3 => rabitq_simd::scalar::ip_fx_u3(&query, &compact_disp, dim),
                4 => rabitq_simd::scalar::ip_fx_u4(&query, &compact_disp, dim),
                5 => rabitq_simd::scalar::ip_fx_u5(&query, &compact_disp, dim),
                6 => rabitq_simd::scalar::ip_fx_u6(&query, &compact_disp, dim),
                7 => rabitq_simd::scalar::ip_fx_u7(&query, &compact_disp, dim),
                8 => rabitq_simd::scalar::ip_fx_u8(&query, &compact_disp, dim),
                _ => unreachable!(),
            };
            assert_rel_close(
                got_ip,
                scal_ip,
                1e-5,
                &format!("AVX2 vs Scalar IP bits={bits}, dim={dim}"),
            );

            // Verify full_est_dist helper:
            let f_add = 1.25_f32;
            let f_rescale = -0.05_f32;
            let g_add = 0.75_f32;
            let k1xsumq = -0.5_f32 * query.iter().sum::<f32>();
            let est = full_est_dist(
                &compact_disp,
                &query,
                dim,
                bits,
                f_add,
                f_rescale,
                g_add,
                k1xsumq,
            );
            let est_ref =
                f_add + g_add + f_rescale * (expected_ip + k1xsumq * (max_code as f32));
            assert_rel_close(est, est_ref, 1e-4, "full_est_dist");

            #[cfg(target_arch = "x86_64")]
            unsafe {
                if cpu_features().has_avx2_fma() {
                    let avx2_ip = match bits {
                        1 => rabitq_simd::avx2::ip_fx_u1(&query, &compact_disp, dim),
                        2 => rabitq_simd::avx2::ip_fx_u2(&query, &compact_disp, dim),
                        3 => rabitq_simd::avx2::ip_fx_u3(&query, &compact_disp, dim),
                        4 => rabitq_simd::avx2::ip_fx_u4(&query, &compact_disp, dim),
                        5 => rabitq_simd::avx2::ip_fx_u5(&query, &compact_disp, dim),
                        6 => rabitq_simd::avx2::ip_fx_u6(&query, &compact_disp, dim),
                        7 => rabitq_simd::avx2::ip_fx_u7(&query, &compact_disp, dim),
                        8 => rabitq_simd::avx2::ip_fx_u8(&query, &compact_disp, dim),
                        _ => unreachable!(),
                    };
                    assert_rel_close(avx2_ip, scal_ip, 1e-5, "AVX2 explicit ip_fx_u*");
                }
                if cpu_features().has_avx512() {
                    let avx512_ip = match bits {
                        1 => rabitq_simd::avx512::ip_fx_u1(&query, &compact_disp, dim),
                        2 => rabitq_simd::avx512::ip_fx_u2(&query, &compact_disp, dim),
                        3 => rabitq_simd::avx512::ip_fx_u3(&query, &compact_disp, dim),
                        4 => rabitq_simd::avx512::ip_fx_u4(&query, &compact_disp, dim),
                        5 => rabitq_simd::avx512::ip_fx_u5(&query, &compact_disp, dim),
                        6 => rabitq_simd::avx512::ip_fx_u6(&query, &compact_disp, dim),
                        7 => rabitq_simd::avx512::ip_fx_u7(&query, &compact_disp, dim),
                        8 => rabitq_simd::avx512::ip_fx_u8(&query, &compact_disp, dim),
                        _ => unreachable!(),
                    };
                    assert_rel_close(avx512_ip, scal_ip, 1e-5, "AVX512 explicit ip_fx_u*");
                }
            }
        }
    }
}

#[test]
fn test_rabitq_1bit_binary_transpose_and_warmup_popcount() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4002);

    // Include non-512 multiples (64, 192, 320, 448, 576, 704) to exercise masked remainder blocks!
    for &padded_dim in &[64usize, 128, 192, 320, 448, 512, 576, 704, 1024] {
        let bin_raw: Vec<u8> = (0..padded_dim).map(|_| rng.gen_range(0..=1u8)).collect();
        let bin_i32: Vec<i32> = bin_raw.iter().map(|&b| b as i32).collect();
        let words = padded_dim / 64;

        let mut packed_u64 = vec![0u64; words];
        let mut packed_from_i32 = vec![0u64; words];
        pack_binary_u64(&bin_raw, &mut packed_u64, padded_dim);
        rabitq_simd::pack_binary_i32_to_u64(&bin_i32, &mut packed_from_i32, padded_dim);
        assert_eq!(packed_u64, packed_from_i32);

        let mut unpacked = vec![0u8; padded_dim];
        unpack_binary_u64(&packed_u64, &mut unpacked, padded_dim);
        assert_eq!(unpacked, bin_raw);

        let expected_ppc: u32 = bin_raw.iter().map(|&b| b as u32).sum();
        assert_eq!(popcount_bin(&packed_u64, padded_dim), expected_ppc);

        // ip_bin_f32 / mask_ip_x0_q parity
        let query: Vec<f32> = (0..padded_dim)
            .map(|_| rng.gen_range(-3.0f32..3.0f32))
            .collect();
        let expected_mask_ip: f32 = query
            .iter()
            .zip(bin_raw.iter())
            .map(|(&q, &b)| if b != 0 { q } else { 0.0 })
            .sum();
        let got_mask_ip = ip_bin_f32(&query, &packed_u64, padded_dim);
        let scal_mask_ip = rabitq_simd::scalar::mask_ip_x0_q(&query, &packed_u64, padded_dim);
        assert_rel_close(got_mask_ip, expected_mask_ip, 1e-5, "ip_bin_f32");
        assert_rel_close(got_mask_ip, scal_mask_ip, 1e-5, "ip_bin_f32 scalar vs avx2");

        // Multi-bit query transpose + popcount inner products (b_query = 4 and 8)
        for b_query in [4usize, 8usize] {
            let max_q = (1u16 << b_query) - 1;
            let q_u16: Vec<u16> = (0..padded_dim)
                .map(|_| rng.gen_range(0..=max_q))
                .collect();
            let q_u8: Vec<u8> = q_u16.iter().map(|&v| v as u8).collect();

            let mut tq_64_disp = vec![0u64; words * b_query];
            let mut tq_64_scal = vec![0u64; words * b_query];
            new_transpose_bin(&q_u16, &mut tq_64_disp, padded_dim, b_query);
            rabitq_simd::scalar::new_transpose_bin(&q_u16, &mut tq_64_scal, padded_dim, b_query);
            assert_eq!(tq_64_disp, tq_64_scal, "new_transpose_bin dim={padded_dim}");

            let mut tq_512_disp = vec![0u64; words * b_query];
            let mut tq_512_scal = vec![0u64; words * b_query];
            new_transpose_bin_512(&q_u8, &mut tq_512_disp, padded_dim, b_query);
            rabitq_simd::scalar::new_transpose_bin_512(
                &q_u8,
                &mut tq_512_scal,
                padded_dim,
                b_query,
            );
            assert_eq!(
                tq_512_disp, tq_512_scal,
                "new_transpose_bin_512 dim={padded_dim}"
            );

            let delta = 0.125_f32;
            let vl = -1.5_f32;
            let exact_int_ip: u32 = bin_raw
                .iter()
                .zip(q_u16.iter())
                .map(|(&b, &qv)| (b as u32) * (qv as u32))
                .sum();
            let expected_res = delta * (exact_int_ip as f32) + vl * (expected_ppc as f32);

            let got_64 =
                rabitq_simd::ip_x0_q(&packed_u64, &tq_64_disp, delta, vl, padded_dim, b_query);
            let got_512 =
                warmup_ip_x0_q_512(&packed_u64, &tq_512_disp, delta, vl, padded_dim, b_query);
            let scal_512 = rabitq_simd::scalar::warmup_ip_x0_q_512(
                &packed_u64,
                &tq_512_disp,
                delta,
                vl,
                padded_dim,
                b_query,
            );
            assert_eq!(got_64, expected_res);
            assert_eq!(got_512, expected_res);
            assert_eq!(got_512, scal_512);
        }
    }
}

#[test]
fn test_rabitq_scalar_quantize_and_fastscan() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4003);

    for &dim in &[7usize, 16, 33, 64, 133] {
        let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
        let lo = -1.0_f32;
        let delta_u8 = 2.0_f32 / 255.0;
        let delta_u16 = 2.0_f32 / 65535.0;

        let mut out_u8 = vec![0u8; dim];
        let mut ref_u8 = vec![0u8; dim];
        rabitq_simd::scalar_quantize_u8(&mut out_u8, &v, dim, lo, delta_u8);
        rabitq_simd::scalar::scalar_quantize_u8(&mut ref_u8, &v, dim, lo, delta_u8);
        assert_eq!(out_u8, ref_u8);

        let mut out_u16 = vec![0u16; dim];
        let mut ref_u16 = vec![0u16; dim];
        rabitq_simd::scalar_quantize_u16(&mut out_u16, &v, dim, lo, delta_u16);
        rabitq_simd::scalar::scalar_quantize_u16(&mut ref_u16, &v, dim, lo, delta_u16);
        assert_eq!(out_u16, ref_u16);
    }

    // FastScan 32-vector batch LUT accumulation parity (low-acc & high-acc)
    for &dim in &[64usize, 128, 256] {
        let num_vecs = 32usize;
        let cols = dim / 8;
        let mut raw_bits = vec![0u8; num_vecs * dim];
        let mut msb_codes = vec![0u8; num_vecs * cols];
        for v_idx in 0..num_vecs {
            for d in 0..dim {
                raw_bits[v_idx * dim + d] = rng.gen_range(0..=1u8);
            }
            rabitq_simd::pack_binary_u8_msb(
                &raw_bits[v_idx * dim..(v_idx + 1) * dim],
                &mut msb_codes[v_idx * cols..(v_idx + 1) * cols],
                dim,
            );
        }

        let mut blocks = vec![0u8; cols * 32];
        rabitq_simd::fastscan_pack_codes(dim, &msb_codes, num_vecs, &mut blocks);

        // u8 LUT test
        let q_small: Vec<f32> = (0..dim).map(|_| rng.gen_range(0u8..=4u8) as f32).collect();
        let mut lut_f32 = vec![0.0f32; (dim / 4) * 16];
        rabitq_simd::fastscan_pack_lut_f32(dim, &q_small, &mut lut_f32);
        let lut_u8: Vec<u8> = lut_f32.iter().map(|&x| x as u8).collect();

        let mut res_disp = [0u16; 32];
        let mut res_scal = [0u16; 32];
        rabitq_simd::fastscan_accumulate(&blocks, &lut_u8, &mut res_disp, dim);
        rabitq_simd::scalar::fastscan_accumulate(&blocks, &lut_u8, &mut res_scal, dim);
        assert_eq!(res_disp, res_scal);

        for v_idx in 0..num_vecs {
            let expected: u16 = (0..dim)
                .map(|d| (raw_bits[v_idx * dim + d] as u16) * (q_small[d] as u16))
                .sum();
            assert_eq!(res_disp[v_idx], expected);
        }

        // High-accuracy u16 LUT test
        let q_hacc: Vec<f32> = (0..dim)
            .map(|_| rng.gen_range(0u16..=500u16) as f32)
            .collect();
        rabitq_simd::fastscan_pack_lut_f32(dim, &q_hacc, &mut lut_f32);
        let lut_u16: Vec<u16> = lut_f32.iter().map(|&x| x as u16).collect();
        let mut hc_lut = vec![0u8; (dim / 4) * 32];
        rabitq_simd::fastscan_transfer_lut_hacc(&lut_u16, dim, &mut hc_lut);

        let mut hres_disp = [0i32; 32];
        let mut hres_scal = [0i32; 32];
        rabitq_simd::fastscan_accumulate_hacc(&blocks, &hc_lut, &mut hres_disp, dim);
        rabitq_simd::scalar::fastscan_accumulate_hacc(&blocks, &hc_lut, &mut hres_scal, dim);
        assert_eq!(hres_disp, hres_scal);

        for v_idx in 0..num_vecs {
            let expected: i32 = (0..dim)
                .map(|d| (raw_bits[v_idx * dim + d] as i32) * (q_hacc[d] as i32))
                .sum();
            assert_eq!(hres_disp[v_idx], expected);
        }
    }
}

#[test]
fn test_rabitq_rotations_matrix_and_fht_kac() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4004);

    // 1. Matrix-vector rotation parity across non-multiple dimensions
    for &(dim, padded_dim) in &[
        (17usize, 64usize),
        (63, 64),
        (65, 128),
        (100, 128),
        (133, 192),
    ] {
        let vec: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
        let mat: Vec<f32> = (0..dim * padded_dim)
            .map(|_| rng.gen_range(-0.5f32..0.5f32))
            .collect();

        let mut out_disp = vec![0.0f32; padded_dim];
        let mut out_scal = vec![0.0f32; padded_dim];
        rotate_vec(&vec, &mat, dim, padded_dim, &mut out_disp);
        rabitq_simd::scalar::rotate_vec(&vec, &mat, dim, padded_dim, &mut out_scal);
        let norm_out = out_scal.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let err_out = out_disp
            .iter()
            .zip(out_scal.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            err_out / norm_out <= 1e-5,
            "rotate_vec L2 rel error {} > 1e-5",
            err_out / norm_out
        );
        for j in 0..padded_dim {
            assert!((out_disp[j] - out_scal[j]).abs() <= 1e-5 + 1e-4 * out_scal[j].abs());
        }

        // Exact integer parity check for rotate_vec
        let vec_int: Vec<f32> = (0..dim).map(|i| ((i as i32 % 7) - 3) as f32).collect();
        let mat_int: Vec<f32> = (0..dim * padded_dim)
            .map(|i| ((i as i32 % 5) - 2) as f32)
            .collect();
        let mut oi_disp = vec![0.0f32; padded_dim];
        let mut oi_scal = vec![0.0f32; padded_dim];
        rotate_vec(&vec_int, &mat_int, dim, padded_dim, &mut oi_disp);
        rabitq_simd::scalar::rotate_vec(&vec_int, &mat_int, dim, padded_dim, &mut oi_scal);
        assert_eq!(oi_disp, oi_scal, "exact integer rotate_vec mismatch");

        let mut inv_disp = vec![0.0f32; dim];
        let mut inv_scal = vec![0.0f32; dim];
        rotate_vec_transpose(&out_disp, &mat, dim, padded_dim, &mut inv_disp);
        rabitq_simd::scalar::rotate_vec_transpose(&out_disp, &mat, dim, padded_dim, &mut inv_scal);
        for i in 0..dim {
            assert!((inv_disp[i] - inv_scal[i]).abs() <= 1e-5 + 1e-4 * inv_scal[i].abs());
        }
    }

    // 2. Orthogonal identity/permutation check for rotate_vec + rotate_vec_transpose
    let dim = 75usize;
    let padded_dim = 128usize;
    let mut ortho = vec![0.0f32; dim * padded_dim];
    for i in 0..dim {
        ortho[i * padded_dim + ((i * 7 + 3) % padded_dim)] = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let x: Vec<f32> = (0..dim).map(|_| rng.gen_range(-3.0f32..3.0f32)).collect();
    let mut rx = vec![0.0f32; padded_dim];
    let mut rec = vec![0.0f32; dim];
    rotate_vec(&x, &ortho, dim, padded_dim, &mut rx);
    rotate_vec_transpose(&rx, &ortho, dim, padded_dim, &mut rec);
    for i in 0..dim {
        assert_rel_close(rec[i], x[i], 1e-6, "orthogonal roundtrip");
    }

    // 3. FHT, flip_sign, kacs_walk, and fht_kac_rotate orthogonality & scalar parity!
    for &len in &[2usize, 6, 8, 10, 14, 18, 30, 32, 34, 66, 100, 130] {
        let mask_len = (len + 7) / 8;
        let mask: Vec<u8> = (0..mask_len).map(|_| rng.gen()).collect();
        let orig: Vec<f32> = (0..len).map(|_| rng.gen_range(-5.0f32..5.0f32)).collect();

        let mut fs_disp = orig.clone();
        let mut fs_scal = orig.clone();
        flip_sign(&mask, &mut fs_disp);
        rabitq_simd::scalar::flip_sign(&mask, &mut fs_scal);
        assert_eq!(fs_disp, fs_scal, "flip_sign mismatch at len={len}");

        let mut kw_disp = orig.clone();
        let mut kw_scal = orig.clone();
        kacs_walk(&mut kw_disp);
        rabitq_simd::scalar::kacs_walk(&mut kw_scal);
        assert_eq!(kw_disp, kw_scal, "kacs_walk mismatch at len={len}");
    }

    for &pow2 in &[4usize, 8, 16, 64, 128, 256, 512] {
        let orig: Vec<f32> = (0..pow2).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let mut a = orig.clone();
        let mut b = orig.clone();
        fht_inplace(&mut a);
        rabitq_simd::scalar::fht_inplace(&mut b);
        assert_eq!(a, b, "fht_inplace exact parity len={pow2}");

        // Involution property: FHT(FHT(x)) == pow2 * x
        fht_inplace(&mut a);
        for i in 0..pow2 {
            let rec = a[i] / (pow2 as f32);
            assert!(
                (rec - orig[i]).abs() <= 1e-5 + 1e-4 * orig[i].abs(),
                "FHT involution mismatch at i={i}: got {rec}, expected {}",
                orig[i]
            );
        }
    }

    // FhtKacRotator preserves norms & inner products on both power-of-two and non-power-of-two dims!
    for &(dim, padded_dim) in &[
        (64usize, 64usize),
        (100, 128),
        (128, 128),
        (133, 192),
        (300, 320),
    ] {
        let flip_masks: Vec<u8> = (0..4 * (padded_dim / 8)).map(|_| rng.gen()).collect();
        let u: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();

        let mut ru = vec![0.0f32; padded_dim];
        let mut rv = vec![0.0f32; padded_dim];
        fht_kac_rotate(&u, &flip_masks, dim, padded_dim, &mut ru);
        fht_kac_rotate(&v, &flip_masks, dim, padded_dim, &mut rv);

        let norm_u: f32 = u.iter().map(|x| x * x).sum();
        let norm_ru: f32 = ru.iter().map(|x| x * x).sum();
        assert_rel_close(norm_ru, norm_u, 1e-4, &format!("FhtKac norm dim={dim}"));

        let dot_uv: f32 = u.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let dot_ruv: f32 = ru.iter().zip(rv.iter()).map(|(a, b)| a * b).sum();
        assert_rel_close(dot_ruv, dot_uv, 1e-3, &format!("FhtKac ip dim={dim}"));
    }
}
