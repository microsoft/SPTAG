use sptag::Core::Graph::{create_instance, MultiIndexScan};
use sptag::Core::{BasicResult, IndexAlgoType, VectorValueType};
use std::sync::Arc;

#[test]
fn test_multi_index_scan_rank_fn_and_weighted() {
    let n = 500i32;
    let m = 10i32;
    let k = 5usize;

    let mut vecs0 = Vec::with_capacity((n * m) as usize);
    let mut vecs1 = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs0.push(i as f32);
            vecs1.push((n - 1 - i) as f32);
        }
    }

    let idx0 = create_instance(IndexAlgoType::BKT, VectorValueType::Float).unwrap();
    idx0.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx0.build_index(bytemuck::cast_slice(&vecs0), n, m, false)
        .unwrap();

    let idx1 = create_instance(IndexAlgoType::KDT, VectorValueType::Float).unwrap();
    idx1.set_parameter("DistCalcMethod", "L2", None).unwrap();
    idx1.build_index(bytemuck::cast_slice(&vecs1), n, m, false)
        .unwrap();

    let q0: Vec<u8> = bytemuck::cast_slice(&vec![100.0_f32; m as usize]).to_vec();
    let q1: Vec<u8> = bytemuck::cast_slice(&vec![399.0_f32; m as usize]).to_vec();

    let rank_sum = Arc::new(|dists: &[f32]| -> f32 { dists.iter().sum() });
    let mut scan = MultiIndexScan::new(
        vec![idx0.clone(), idx1.clone()],
        vec![q0.clone(), q1.clone()],
        k,
        Some(rank_sum),
        false,
        20,
        200,
    );

    let mut out = Vec::new();
    let mut res = BasicResult::default();
    while scan.next_result(&mut res) {
        out.push(res.clone());
    }
    scan.close();

    assert_eq!(out.len(), k);
    assert_eq!(out[0].vid, 100);
    assert!(out[0].dist < 1e-5);
    for w in out.windows(2) {
        assert!(w[0].dist <= w[1].dist + 1e-5);
    }

    let mut wscan = MultiIndexScan::with_weights(
        vec![idx0, idx1],
        vec![q0, q1],
        vec![0.7, 0.3],
        k,
        false,
        20,
        200,
    );
    let wresults: Vec<BasicResult> = (&mut wscan).collect();
    assert_eq!(wresults.len(), k);
    assert_eq!(wresults[0].vid, 100);
}
