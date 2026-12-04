use sptag::Core::Graph::{create_instance, MemMetadataSet};
use sptag::Core::SPANN::{Options, SpannIndex};
use sptag::Core::{
    IndexAlgoType, MetadataSet, QueryResult, VectorIndex, VectorValueType,
};
use std::sync::Arc;

#[test]
fn test_filtered_search_bkt_and_kdt() {
    let n = 600i32;
    let m = 10i32;
    let mut vecs = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs.push(i as f32);
        }
    }
    let meta_entries: Vec<Vec<u8>> = (0..n).map(|i| i.to_string().into_bytes()).collect();
    let metaset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&meta_entries));

    for algo in [IndexAlgoType::BKT, IndexAlgoType::KDT] {
        let idx = create_instance(algo, VectorValueType::Float).unwrap();
        idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
        idx.set_metadata(Some(metaset.clone()));
        idx.build_index(bytemuck::cast_slice(&vecs), n, m, false)
            .unwrap();

        let filter = |meta: &[u8]| -> bool { meta != b"2" && meta != b"0" };
        for q_val in [0i32, 2, 4] {
            let qvec = vec![q_val as f32; m as usize];
            let mut res = QueryResult::new(bytemuck::cast_slice(&qvec), 3, true);
            idx.search_index_with_filter(&mut res, &filter, 0, false)
                .unwrap();
            for r in &res.results {
                assert!(r.vid >= 0);
                assert_ne!(r.meta, b"0");
                assert_ne!(r.meta, b"2");
            }
        }
    }
}

#[test]
fn test_filtered_search_spann() {
    let tmp = tempfile::tempdir().unwrap();
    let n = 200i32;
    let m = 8i32;
    let mut vecs = Vec::with_capacity((n * m) as usize);
    for i in 0..n {
        for _ in 0..m {
            vecs.push(i as f32);
        }
    }
    let meta_entries: Vec<Vec<u8>> = (0..n).map(|i| format!("id_{i}").into_bytes()).collect();
    let metaset: Arc<dyn MetadataSet> = Arc::new(MemMetadataSet::from_entries(&meta_entries));

    let mut opts = Options::default();
    opts.dim = m;
    opts.index_directory = tmp.path().to_string_lossy().into_owned();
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
    spann.set_metadata(Some(metaset));
    spann
        .build_index(bytemuck::cast_slice(&vecs), n, m, false)
        .unwrap();

    let filter = |meta: &[u8]| -> bool { meta != b"id_0" && meta != b"id_1" };
    let q0 = vec![0.0_f32; m as usize];
    let mut res = QueryResult::new(bytemuck::cast_slice(&q0), 4, true);
    spann
        .search_index_with_filter(&mut res, &filter, 0, false)
        .unwrap();
    for r in &res.results {
        assert!(r.vid >= 0);
        assert_ne!(r.meta, b"id_0");
        assert_ne!(r.meta, b"id_1");
    }
}
