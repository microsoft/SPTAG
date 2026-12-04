#[path = "../inc/TestDataGenerator.rs"]
mod test_data_generator;

use sptag::Core::Graph::{create_instance, load_index_from_folder, MemMetadataSet};
use sptag::Core::{
    DimensionType, DistCalcMethod, IndexAlgoType, MetadataSet, QueryResult, SizeType,
    VectorValueType,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tempfile::tempdir;
use test_data_generator::generate_clustered_dataset;

fn run_concurrent_stress(algo: IndexAlgoType) {
    let tmp = tempdir().unwrap();
    let save_dir = tmp.path().join("concurrent_save");

    let n = 300usize;
    let m = 12usize;
    let (vecs, _) = generate_clustered_dataset::<f32>(n, 10, m, DistCalcMethod::L2, 2026);
    let metas: Vec<Vec<u8>> = (0..n).map(|i| format!("k_{}", i).into_bytes()).collect();

    let init_count = 120usize;
    let init_meta: Arc<dyn MetadataSet> =
        Arc::new(MemMetadataSet::from_entries(&metas[..init_count]));

    let index = create_instance(algo, VectorValueType::Float).unwrap();
    index.set_parameter("DistCalcMethod", "L2", None).unwrap();
    index.set_parameter("NumberOfThreads", "4", None).unwrap();
    index.set_parameter("DataBlockSize", "64", None).unwrap();
    index.set_parameter("DataCapacity", "65536", None).unwrap();
    index
        .set_parameter("AddCountForRebuild", "80", None)
        .unwrap();
    index
        .add_index(
            bytemuck::cast_slice(&vecs[..init_count * m]),
            init_count as SizeType,
            m as DimensionType,
            Some(init_meta),
            true,
            false,
        )
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let vecs_arc = Arc::new(vecs);
    let metas_arc = Arc::new(metas);

    std::thread::scope(|s| {
        for tid in 0..2usize {
            let idx = index.clone();
            let stop_f = stop.clone();
            let v = vecs_arc.clone();
            let mt = metas_arc.clone();
            s.spawn(move || {
                let mut cursor = init_count + tid;
                while !stop_f.load(Ordering::Relaxed) {
                    let pos = cursor % n;
                    let slice = &v[pos * m..(pos + 1) * m];
                    let single_meta: Arc<dyn MetadataSet> =
                        Arc::new(MemMetadataSet::from_entries([mt[pos].clone()]));
                    let _ = idx.add_index(
                        bytemuck::cast_slice(slice),
                        1,
                        m as DimensionType,
                        Some(single_meta),
                        true,
                        false,
                    );
                    cursor = cursor.wrapping_add(2);
                }
            });
        }

        {
            let idx = index.clone();
            let stop_f = stop.clone();
            s.spawn(move || {
                let mut id: SizeType = 5;
                while !stop_f.load(Ordering::Relaxed) {
                    let cur_max = idx.get_num_samples();
                    if cur_max > 20 {
                        let target = id % (cur_max / 2).max(1);
                        let _ = idx.delete_index_by_id(target);
                        if id % 3 == 0 {
                            let _ = idx.reset_index_by_id(target);
                        }
                    }
                    id = id.wrapping_add(7);
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
        }

        for tid in 0..2usize {
            let idx = index.clone();
            let stop_f = stop.clone();
            let v = vecs_arc.clone();
            s.spawn(move || {
                let mut q_idx = tid * 13;
                while !stop_f.load(Ordering::Relaxed) {
                    let pos = q_idx % n;
                    let qslice = &v[pos * m..(pos + 1) * m];
                    let mut qr = QueryResult::new(bytemuck::cast_slice(qslice), 5, true);
                    assert_eq!(idx.search_index(&mut qr, false), Ok(()));
                    q_idx = q_idx.wrapping_add(1);
                }
            });
        }

        {
            let idx = index.clone();
            let stop_f = stop.clone();
            let dir = save_dir.clone();
            s.spawn(move || {
                while !stop_f.load(Ordering::Relaxed) {
                    let _ = idx.save_index_to_folder(&dir);
                    let _ = idx.refine_index(None);
                    std::thread::sleep(Duration::from_millis(40));
                }
            });
        }

        std::thread::sleep(Duration::from_millis(800));
        stop.store(true, Ordering::Release);
    });

    assert!(index.get_num_samples() >= init_count as SizeType);
    let final_dir = tmp.path().join("final_saved");
    index.save_index_to_folder(&final_dir).unwrap();
    let reloaded = load_index_from_folder(&final_dir).unwrap();
    assert!(reloaded.get_num_samples() > 0);
}

#[test]
fn test_concurrent_bkt_and_kdt() {
    run_concurrent_stress(IndexAlgoType::BKT);
    run_concurrent_stress(IndexAlgoType::KDT);
}
