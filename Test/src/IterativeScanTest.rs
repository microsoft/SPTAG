#[path = "../inc/TestDataGenerator.rs"]
mod test_data_generator;

use sptag::Core::Graph::{query_add_point, query_sort_result, BktIndex, KdtIndex, MemMetadataSet};
use sptag::Core::SPANN::{Options, SpannIndex};
use sptag::Core::{
    DimensionType, DistCalcMethod, MetadataSet, QueryResult, SizeType, Storage, VectorIndex,
};
use std::collections::HashSet;
use std::sync::Arc;
use test_data_generator::{brute_force_topk, generate_clustered_dataset};

#[test]
fn test_bkt_and_kdt_iterative_scan_monotonic_and_recall() {
    let n = 1500i32;
    let m = 10i32;
    let mut vecs = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs.push(i as f32);
        }
    }
    let meta_entries: Vec<Vec<u8>> = (0..n).map(|i| i.to_string().into_bytes()).collect();
    let metaset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&meta_entries));

    let bkt = BktIndex::<f32>::new();
    bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    bkt.set_parameter("NumberOfThreads", "4", None).unwrap();
    bkt.build_index_with_metadata(
        bytemuck::cast_slice(&vecs),
        n,
        m,
        Some(metaset),
        false,
        false,
    )
    .unwrap();
    bkt.set_parameter("MaxCheck", "5", None).unwrap();

    let q0 = vec![0.0_f32; m as usize];
    let mut iter = bkt
        .get_iterator(bytemuck::cast_slice(&q0), false, None, 0)
        .unwrap();
    let mut collected_meta = Vec::new();
    for _ in 0..2 {
        let batch_res = iter.next(5);
        assert_eq!(batch_res.result_num, 5);
        for item in &batch_res.results {
            assert!(item.relax_mono);
            collected_meta.push(String::from_utf8(item.meta.clone()).unwrap());
        }
    }
    iter.close();
    let expected: Vec<String> = (0..10).map(|i| i.to_string()).collect();
    assert_eq!(collected_meta, expected);

    let rn = 1200usize;
    let rq = 10usize;
    let rdim = 32usize;
    let rk = 10usize;
    let (rbase, rqueries) = generate_clustered_dataset::<i8>(rn, rq, rdim, DistCalcMethod::L2, 888);
    let rbkt = BktIndex::<i8>::new();
    rbkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    rbkt.set_parameter("NumberOfThreads", "4", None).unwrap();
    rbkt.set_parameter("CEF", "250", None).unwrap();
    rbkt.build_index_typed(&rbase, rn as SizeType, rdim as DimensionType, false)
        .unwrap();

    let rkdt = KdtIndex::<i8>::new();
    rkdt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    rkdt.set_parameter("CEF", "250", None).unwrap();
    rkdt.build_index_typed(&rbase, rn as SizeType, rdim as DimensionType, false)
        .unwrap();
    let mut kdt_it = rkdt
        .get_iterator(bytemuck::cast_slice(&rqueries[..rdim]), false, None, 0)
        .unwrap();
    let kdt_batch = kdt_it.next(5);
    assert_eq!(kdt_batch.result_num, 5);
    for w in kdt_batch.results.windows(2) {
        assert!(w[0].dist <= w[1].dist + 1e-5);
    }
    kdt_it.close();

    let mut hits = 0usize;
    for qi in 0..rq {
        let qslice = &rqueries[qi * rdim..(qi + 1) * rdim];
        let truth = brute_force_topk(&rbase, qslice, rdim, rk, DistCalcMethod::L2);
        let truth_ids: HashSet<SizeType> = truth.iter().map(|&(id, _)| id).collect();

        let mut it = rbkt
            .get_iterator(bytemuck::cast_slice(qslice), false, None, 0)
            .unwrap();
        let mut iter_qr = QueryResult::new(bytemuck::cast_slice(qslice), rk, false);
        let mut relax_mono = false;
        while !relax_mono {
            let res = it.next(4);
            if res.result_num == 0 {
                break;
            }
            for w in res.results.windows(2) {
                assert!(w[0].dist <= w[1].dist + 1e-5);
            }
            for item in &res.results {
                relax_mono = item.relax_mono;
                query_add_point(&mut iter_qr, item.vid, item.dist);
            }
        }
        it.close();
        query_sort_result(&mut iter_qr);
        for item in &iter_qr.results {
            if truth_ids.contains(&item.vid) {
                hits += 1;
            }
        }
    }
    let iter_recall = (hits as f64) / ((rq * rk) as f64);
    assert!(
        iter_recall >= 0.95,
        "Iterative scan recall: {:.4}",
        iter_recall
    );
}

#[test]
fn test_spann_random_iterative_scan() {
    let tmp = tempfile::tempdir().unwrap();
    let n = 300usize;
    let dim = 16usize;
    let (base, queries) = generate_clustered_dataset::<f32>(n, 4, dim, DistCalcMethod::L2, 1024);

    let mut opts = Options::default();
    opts.dim = dim as DimensionType;
    opts.index_directory = tmp.path().to_string_lossy().into_owned();
    opts.storage = Storage::FILEIO;
    opts.select_head = true;
    opts.build_head = true;
    opts.enable_ssd = true;
    opts.build_ssd_index = true;
    opts.ratio = 0.2;
    opts.replica_count = 4;
    opts.posting_page_limit = 2;
    opts.internal_result_num = 16;
    opts.search_internal_result_num = 16;

    let spann = SpannIndex::<f32>::from_options(opts);
    spann
        .build_index(bytemuck::cast_slice(&base), n as SizeType, dim as DimensionType, false)
        .unwrap();

    let q0 = &queries[..dim];
    let mut it = spann
        .get_iterator(bytemuck::cast_slice(q0), false, None, 0)
        .unwrap();
    let mut seen = HashSet::new();
    let mut total = 0usize;
    for _ in 0..4 {
        let batch = it.next(5);
        if batch.result_num == 0 {
            break;
        }
        for item in &batch.results[..batch.result_num] {
            assert!(item.vid >= 0);
            assert!(seen.insert(item.vid), "duplicate VID {} in SPANN iterator", item.vid);
            total += 1;
        }
    }
    it.close();
    assert!(total >= 10);
}
