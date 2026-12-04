#[path = "../inc/TestDataGenerator.rs"]
mod test_data_generator;

use sptag::Core::Graph::{query_add_point, query_sort_result, BktIndex};
use sptag::Core::SPANN::{
    ExtraDynamicSearcher, ExtraWorkSpace, IExtraSearcher, MemoryKV, Options, SearchStats,
    SpannIndex, SpannParentOps,
};
use sptag::Core::{
    BasicResult, DimensionType, DistCalcMethod, KeyValueIO, OptHashPosVector, QueryResult,
    SizeType, Storage, VectorIndex, VectorValueType, VERSION_UNINIT,
};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use test_data_generator::generate_clustered_dataset;

#[test]
fn test_search_paths_match_delete_first_across_visibility_interleavings() {
    for is_tikv in [false, true] {
        for iterative in [false, true] {
            for async_merge in [false, true] {
                let mut opts = Options::default();
                opts.dim = 1;
                opts.value_type = VectorValueType::UInt8;
                opts.dist_calc_method = DistCalcMethod::L2;
                opts.storage = if is_tikv {
                    Storage::TIKVIO
                } else {
                    Storage::FILEIO
                };
                opts.share_db = false;
                opts.async_merge_in_search = async_merge;
                opts.merge_threshold = -1;
                opts.distributed_version_map = false;
                opts.index_directory = ":memory:".to_string();

                let parent = SpannIndex::<u8>::from_options(opts.clone());
                let parent_ops: Arc<dyn SpannParentOps> = parent.shared_state().clone();
                let store = Arc::new(MemoryKV::new());
                let db: Arc<dyn KeyValueIO> = store.clone();
                let searcher = ExtraDynamicSearcher::<u8>::new(
                    &mut opts,
                    0,
                    parent_ops,
                    Some(db.clone()),
                )
                .unwrap();

                let mut ws = ExtraWorkSpace::default();
                ws.initialize(64, 2, 2, 4096, false, false);
                ws.posting_ids = vec![10, 11];

                for id in 3..8i32 {
                    searcher.reset_index(id).unwrap();
                }

                let target = [0u8];
                let rec_size = std::mem::size_of::<SizeType>() + 2;
                let mut posting = vec![0u8; rec_size * 2];

                // Test 1,296 visibility sequences across all 4 mode combinations
                for sequence in (0..7776usize).step_by(6) {
                    ws.deduper.clear();
                    let mut reference_seen: HashSet<SizeType> = HashSet::new();
                    let mut remaining = sequence;

                    for _record in 0..5 {
                        let event = remaining % 6;
                        remaining /= 6;
                        let id = (event / 2) as SizeType;
                        let live = (event % 2) != 0;
                        if live {
                            searcher.reset_index(id).unwrap();
                        } else {
                            let _ = searcher.delete_index(id);
                        }

                        let new_candidate = (is_tikv || live) && reference_seen.insert(id);
                        let expected = live && new_candidate;
                        let val = id as u8;
                        for slot in 0..2 {
                            let off = slot * rec_size;
                            posting[off..off + 4].copy_from_slice(&id.to_le_bytes());
                            posting[off + 4] = 0;
                            posting[off + 5] = val;
                        }
                        db.put(10, &posting, Duration::from_secs(5)).unwrap();
                        db.put(11, &posting, Duration::from_secs(5)).unwrap();

                        let mut query = QueryResult::new(&target, 4, false);
                        if iterative {
                            let mut results: Vec<BasicResult> = Vec::new();
                            searcher
                                .search_index_iterative_scan(&mut ws, &query, &mut results, true)
                                .unwrap();
                            assert_eq!(
                                results.len(),
                                usize::from(expected),
                                "iterative mismatch: is_tikv={is_tikv}, async_merge={async_merge}, seq={sequence}"
                            );
                            if expected {
                                assert_eq!(results[0].vid, id);
                            }
                        } else {
                            let mut stats = SearchStats::default();
                            searcher
                                .search_index(&mut ws, &mut query, Some(&mut stats), None, None, true)
                                .unwrap();
                            let accepted: Vec<SizeType> = query
                                .results
                                .iter()
                                .filter(|r| r.vid >= 0)
                                .map(|r| r.vid)
                                .collect();
                            assert_eq!(
                                accepted.len(),
                                usize::from(expected),
                                "search_index mismatch: is_tikv={is_tikv}, async_merge={async_merge}, seq={sequence}"
                            );
                            if expected {
                                assert_eq!(accepted[0], id);
                            }
                            assert_eq!(stats.total_list_elements_count, i32::from(new_candidate));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_search_preserves_max_heap_after_version_filtering() {
    for is_tikv in [false, true] {
        for deleted_id in [-1i32, 0, 31, 63, 64] {
            let mut opts = Options::default();
            opts.dim = 1;
            opts.value_type = VectorValueType::UInt8;
            opts.dist_calc_method = DistCalcMethod::L2;
            opts.storage = if is_tikv {
                Storage::TIKVIO
            } else {
                Storage::FILEIO
            };
            opts.share_db = false;
            opts.async_merge_in_search = false;
            opts.distributed_version_map = false;
            opts.index_directory = ":memory:".to_string();

            let parent = SpannIndex::<u8>::from_options(opts.clone());
            let parent_ops: Arc<dyn SpannParentOps> = parent.shared_state().clone();
            let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
            let searcher = ExtraDynamicSearcher::<u8>::new(
                &mut opts,
                0,
                parent_ops,
                Some(db.clone()),
            )
            .unwrap();

            for id in 0..128i32 {
                searcher.reset_index(id).unwrap();
            }

            let rec_size = std::mem::size_of::<SizeType>() + 2;
            let mut posting = vec![0u8; 64 * rec_size];
            for id in 0..64i32 {
                let off = (id as usize) * rec_size;
                posting[off..off + 4].copy_from_slice(&id.to_le_bytes());
                posting[off + 4] = VERSION_UNINIT;
                posting[off + 5] = (id + 1) as u8;
                if id == deleted_id || deleted_id == 64 {
                    searcher.delete_index(id).unwrap();
                }
            }
            db.put(100, &posting, Duration::from_secs(5)).unwrap();

            let mut ws = ExtraWorkSpace::default();
            ws.initialize(64, 2, 2, 4096, false, false);
            ws.posting_ids = vec![100];

            let target = [0u8];
            let mut query = QueryResult::new(&target, 64, false);
            let mut stats = SearchStats::default();
            searcher
                .search_index(&mut ws, &mut query, Some(&mut stats), None, None, true)
                .unwrap();

            for idx in 1..64usize {
                let parent_idx = (idx - 1) / 2;
                let p = &query.results[parent_idx];
                let c = &query.results[idx];
                assert!(
                    p.dist > c.dist || (p.dist == c.dist && p.vid >= c.vid),
                    "max-heap violated at parent={parent_idx} vs child={idx}"
                );
            }

            assert!(query_add_point(&mut query, 1000, 0.25));
            query_sort_result(&mut query);

            let mut expected = vec![1000i32];
            for id in 0..64i32 {
                if expected.len() >= 64 {
                    break;
                }
                if id != deleted_id && deleted_id != 64 {
                    expected.push(id);
                }
            }
            for (i, &exp_vid) in expected.iter().enumerate() {
                assert_eq!(query.results[i].vid, exp_vid);
            }
            for i in expected.len()..64 {
                assert_eq!(query.results[i].vid, -1);
            }
        }
    }
}

#[test]
fn test_dedup_hash_table_collisions_growth_and_visibility() {
    let mut dedup = OptHashPosVector::with_init(2, 1);
    assert_eq!(dedup.pool_size(), 7);
    for id in 0..500 {
        assert!(!dedup.check_and_set(id));
        assert!(dedup.check_and_set(id));
    }
    assert!(dedup.pool_size() > 7);
    for id in 0..500 {
        assert!(dedup.check_and_set(id));
    }

    let mut gen_dedup = OptHashPosVector::with_init(64, 2);
    for round in 0..70_000u32 {
        gen_dedup.clear();
        let probe = (round % 500) as SizeType;
        assert!(!gen_dedup.check_and_set(probe));
        assert!(gen_dedup.check_and_set(probe));
    }

    let dim = 8usize;
    let n = 64usize;
    let (vecs, _) = generate_clustered_dataset::<u8>(n, 1, dim, DistCalcMethod::L2, 919);
    let bkt = BktIndex::<u8>::new();
    bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    bkt.build_index_typed(&vecs, n as SizeType, dim as DimensionType, false)
        .unwrap();

    for seq in 0..120 {
        let id = (seq % 8) as SizeType;
        let live = (seq % 3) != 0;
        if live {
            let _ = bkt.reset_index_by_id(id);
        } else {
            let _ = bkt.delete_index_by_id(id);
        }

        let target = &vecs[(id as usize) * dim..(id as usize + 1) * dim];
        let mut qr = QueryResult::new(target, 4, false);
        bkt.search_index(&mut qr, false).unwrap();
        if live {
            assert_eq!(qr.results[0].vid, id);
        } else {
            assert!(qr.results.iter().all(|r| r.vid != id));
        }
    }
}
