#[path = "../inc/TestDataGenerator.rs"]
mod test_data_generator;

use approx::assert_relative_eq;
use sptag::Core::{
    calculate_recall, generate_truth, BasicResult, BasicVectorSet, DistCalcMethod, QueryResult,
    SizeType, TruthFileType, TruthSet, VectorValueType,
};

#[test]
fn test_recall_uses_query_and_batch_strides() {
    let queries = 3usize;
    let k = 3usize;
    let batches = 2usize;
    let rows = (batches + 1) * queries;
    let id_bytes = rows * k * std::mem::size_of::<SizeType>();
    let dist_bytes = rows * k * std::mem::size_of::<f32>();
    let mut raw = vec![0u8; id_bytes + dist_bytes];

    for i in 0..(rows * k) {
        let vid = (100 + i) as SizeType;
        let dist = 1000.0_f32 + (i as f32);
        raw[i * 4..(i + 1) * 4].copy_from_slice(&vid.to_le_bytes());
        let d_off = id_bytes + i * 4;
        raw[d_off..d_off + 4].copy_from_slice(&dist.to_le_bytes());
    }

    let truth_rows =
        (rows * (std::mem::size_of::<SizeType>() + std::mem::size_of::<f32>()) / 4) as SizeType;
    let truth =
        BasicVectorSet::from_bytes(raw, VectorValueType::Float, k as i32, truth_rows).unwrap();

    for batch in 0..=batches {
        let mut results = Vec::with_capacity(queries);
        for query in 0..queries {
            let mut qr = QueryResult::new(&[], k, false);
            for neighbor in 0..k {
                let id = (100 + (batch * queries + query) * k + neighbor) as SizeType;
                qr.results[neighbor] = BasicResult::new(id, 1.0);
            }
            results.push(qr);
        }
        let full_recall =
            test_data_generator::evaluate_batch_recall(&results, &truth, k, k, batch, batches);
        assert_relative_eq!(full_recall, 1.0, epsilon = 1e-6);

        for qr in &mut results {
            qr.results[0] = BasicResult::new(-1, 1.0);
        }
        let partial_recall =
            test_data_generator::evaluate_batch_recall(&results, &truth, k, k, batch, batches);
        assert_relative_eq!(partial_recall, 2.0 / 3.0, epsilon = 1e-4);
    }
}

#[test]
fn test_truth_set_formats_brute_force_and_recall() {
    let docs = BasicVectorSet::from_slice::<f32>(
        &[
            0.0, 0.0, // 0
            1.0, 0.0, // 1
            1.0, 0.0, // 2 (exact distance tie with 1)
            5.0, 5.0, // 3
            10.0, 10.0, // 4
        ],
        2,
    )
    .unwrap();

    let queries = BasicVectorSet::from_slice::<f32>(
        &[
            0.0, 0.0, // closest: 0 (d=0), then 1 (d=1), 2 (d=1)
            9.5, 9.5, // closest: 4 (d=0.5), then 3 (d=40.5)
        ],
        2,
    )
    .unwrap();

    let truth = generate_truth::<f32>(&queries, &docs, DistCalcMethod::L2, 2, None, 2).unwrap();
    assert_eq!(truth.query_count(), 2);
    assert_eq!(truth.neighbors[0], vec![0, 1]);
    assert_eq!(truth.neighbors[1], vec![4, 3]);

    let dir = tempfile::tempdir().unwrap();
    for (ft, ext) in [
        (TruthFileType::DEFAULT, "truth.default"),
        (TruthFileType::XVEC, "truth.ivecs"),
        (TruthFileType::TXT, "truth.txt"),
    ] {
        let p = dir.path().join(ext);
        truth.save_to_file(&p, ft).unwrap();
        let loaded = TruthSet::load_from_file(&p, ft, 2, 2).unwrap();
        assert_eq!(loaded.neighbors, truth.neighbors);
    }

    let mut qr0 = QueryResult::new(&[0u8; 8], 2, false);
    qr0.results = vec![BasicResult::new(0, 0.0), BasicResult::new(2, 1.0)];
    let mut qr1 = QueryResult::new(&[0u8; 8], 2, false);
    qr1.results = vec![BasicResult::new(4, 0.5), BasicResult::new(-1, 1e9)];

    let truth_sets = truth.to_sets(2);
    let r_id_only = calculate_recall(
        &[qr0.clone(), qr1.clone()],
        &truth_sets,
        2,
        None,
        None,
        DistCalcMethod::L2,
    );
    assert_relative_eq!(r_id_only, 0.5, epsilon = 1e-5);
    let stats = TruthSet::calculate_recall_stats(
        &[qr0, qr1],
        &truth_sets,
        2,
        Some(&queries),
        Some(&docs),
        DistCalcMethod::L2,
    );
    assert_relative_eq!(stats.mean_recall, 0.75, epsilon = 1e-5);
    assert_relative_eq!(stats.mrr, 1.0, epsilon = 1e-5);
}
