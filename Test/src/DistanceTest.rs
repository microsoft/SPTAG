use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::Core::Common::*;
use sptag::Core::{DistCalcMethod, VectorValueType};

const TEST_DIMS: &[usize] = &[
    0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 133, 256, 512, 784,
    1024,
];

fn assert_rel_close(actual: f32, expected: f32, rel_tol: f32, ctx: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(actual.abs()).max(1e-6);
    assert!(
        diff <= rel_tol * scale,
        "{ctx}: actual={actual}, expected={expected}, diff={diff}"
    );
}

#[test]
fn test_distance_i8_u8_i16_f32_all_dims_and_isas() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1001);
    for &dim in TEST_DIMS {
        let xi8: Vec<i8> = (0..dim).map(|_| rng.gen_range(-127i8..=127i8)).collect();
        let yi8: Vec<i8> = (0..dim).map(|_| rng.gen_range(-127i8..=127i8)).collect();
        assert_rel_close(
            compute_l2_distance(&xi8, &yi8),
            distance::scalar::l2_i8(&xi8, &yi8),
            1e-5,
            "i8 L2",
        );
        assert_rel_close(
            compute_cosine_distance(&xi8, &yi8),
            distance::scalar::cosine_i8(&xi8, &yi8),
            1e-5,
            "i8 Cos",
        );
        assert_eq!(
            compute_distance(&xi8, &yi8, DistCalcMethod::InnerProduct),
            compute_cosine_distance(&xi8, &yi8)
        );

        let xu8: Vec<u8> = (0..dim).map(|_| rng.gen()).collect();
        let yu8: Vec<u8> = (0..dim).map(|_| rng.gen()).collect();
        assert_rel_close(
            compute_l2_distance(&xu8, &yu8),
            distance::scalar::l2_u8(&xu8, &yu8),
            1e-5,
            "u8 L2",
        );
        assert_rel_close(
            compute_cosine_distance(&xu8, &yu8),
            distance::scalar::cosine_u8(&xu8, &yu8),
            1e-5,
            "u8 Cos",
        );

        let xi16: Vec<i16> = (0..dim)
            .map(|_| rng.gen_range(-32767i16..=32767i16))
            .collect();
        let yi16: Vec<i16> = (0..dim)
            .map(|_| rng.gen_range(-32767i16..=32767i16))
            .collect();
        assert_rel_close(
            compute_l2_distance(&xi16, &yi16),
            distance::scalar::l2_i16(&xi16, &yi16),
            1e-4,
            "i16 L2",
        );
        assert_rel_close(
            compute_cosine_distance(&xi16, &yi16),
            distance::scalar::cosine_i16(&xi16, &yi16),
            1e-4,
            "i16 Cos",
        );

        let xf32: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
        let yf32: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
        assert_rel_close(
            compute_l2_distance(&xf32, &yf32),
            distance::scalar::l2_f32(&xf32, &yf32),
            1e-4,
            "f32 L2",
        );
        assert_rel_close(
            compute_cosine_distance(&xf32, &yf32),
            distance::scalar::cosine_f32(&xf32, &yf32),
            1e-4,
            "f32 Cos",
        );
    }
}

#[test]
fn test_compute_distance_bytes_unaligned_and_multithreaded_selector() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x2001);
    for &dim in &[3usize, 17, 63, 65, 100, 128, 133] {
        let xf: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let yf: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0f32)).collect();
        let mut bx = vec![0xAAu8; 1 + dim * 4 + 5];
        let mut by = vec![0xBBu8; 3 + dim * 4 + 5];
        bx[1..1 + dim * 4].copy_from_slice(bytemuck::cast_slice(&xf));
        by[3..3 + dim * 4].copy_from_slice(bytemuck::cast_slice(&yf));

        assert_eq!(
            compute_distance_bytes(
                VectorValueType::Float,
                DistCalcMethod::L2,
                &bx[1..],
                &by[3..],
                dim
            ),
            compute_l2_distance(&xf, &yf)
        );
        assert_eq!(
            compute_distance_bytes(
                VectorValueType::Float,
                DistCalcMethod::Cosine,
                &bx[1..],
                &by[3..],
                dim
            ),
            compute_cosine_distance(&xf, &yf)
        );
    }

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

#[test]
fn test_i8_vnni_extreme_bounds_and_prepared_query_256() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x3003);
    for &dim in &[64usize, 65, 128, 193, 256, 300] {
        let mut x = vec![0i8; dim];
        let mut y = vec![0i8; dim];
        for i in 0..dim {
            x[i] = match i % 5 {
                0 => -128,
                1 => 127,
                2 => -1,
                3 => 0,
                _ => rng.gen_range(-128i8..=127i8),
            };
            y[i] = match (i + 2) % 5 {
                0 => -128,
                1 => 127,
                2 => -1,
                3 => 0,
                _ => rng.gen_range(-128i8..=127i8),
            };
        }
        let expected_cos = distance::scalar::cosine_i8(&x, &y);
        let expected_l2 = distance::scalar::l2_i8(&x, &y);
        assert_rel_close(compute_cosine_distance(&x, &y), expected_cos, 1e-5, "i8 extreme Cos");
        assert_rel_close(compute_l2_distance(&x, &y), expected_l2, 1e-5, "i8 extreme L2");
        assert_rel_close(
            compute_distance_bytes(
                VectorValueType::Int8,
                DistCalcMethod::InnerProduct,
                bytemuck::cast_slice(&x),
                bytemuck::cast_slice(&y),
                dim,
            ),
            expected_cos,
            1e-5,
            "i8 bytes IP",
        );
        if dim == 256 {
            if let Some(pq) = PreparedCosineI8Query256::from_i8_bytes(bytemuck::cast_slice(&x)) {
                #[cfg(target_arch = "x86_64")]
                {
                    let got = unsafe { pq.score_row_ptr(y.as_ptr() as *const u8) };
                    assert_rel_close(got, expected_cos, 1e-5, "PreparedCosineI8Query256");
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = pq;
            }
        }
    }
}

