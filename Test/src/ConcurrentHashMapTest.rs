use approx::assert_relative_eq;
use dashmap::DashMap;
use sptag::Core::{
    add_point_to_query_result, sort_query_result, DistPriorityQueue, InvalidIDBehavior,
    JobThreadPool, LabelSet, MaxHeap, MinHeap, NodeDistPair, PostingSizeRecord, QueryResult,
    SizeType, WorkSpace, WorkSpacePool,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn test_concurrent_map_insert_assign_erase_and_cas() {
    let map: Arc<DashMap<i32, i32>> = Arc::new(DashMap::new());
    assert!(map.is_empty());
    assert!(map.get(&1).is_none());

    map.entry(1).or_insert(10);
    map.entry(1).or_insert(20);
    assert_eq!(*map.get(&1).unwrap(), 10);

    map.insert(1, 20);
    map.insert(2, 30);
    assert_eq!(map.len(), 2);

    // Conditional compare-and-swap via DashMap shard lock
    let cas = |m: &DashMap<i32, i32>, key: i32, expected: i32, desired: i32| -> bool {
        if let Some(mut v) = m.get_mut(&key) {
            if *v == expected {
                *v = desired;
                return true;
            }
        }
        false
    };
    assert!(!cas(&map, 1, 10, 40));
    assert!(cas(&map, 1, 20, 40));
    assert!(!cas(&map, 3, 0, 1));
    assert_eq!(*map.get(&1).unwrap(), 40);
    assert!(map.remove(&1).is_some());
    assert!(map.remove(&1).is_none());
    map.clear();
    assert!(map.is_empty());

    // Multi-threaded compare-and-swap & concurrent reads
    map.insert(0, 0);
    let workers = 4;
    let updates = 500;
    let invalid_read = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let m = Arc::clone(&map);
            let bad = Arc::clone(&invalid_read);
            s.spawn(move || {
                for _ in 0..updates {
                    loop {
                        let cur = match m.get(&0) {
                            Some(v) if *v >= 0 => *v,
                            _ => {
                                bad.store(true, Ordering::Release);
                                return;
                            }
                        };
                        if cas(&m, 0, cur, cur + 1) {
                            break;
                        }
                    }
                }
            });
        }
    });
    assert!(!invalid_read.load(Ordering::Acquire));
    assert_eq!(*map.get(&0).unwrap(), workers * updates);
}

#[test]
fn test_min_heap_and_max_heap_deterministic_tie_breaking() {
    let mut min_h = MinHeap::<NodeDistPair>::with_capacity(5);
    min_h.insert(NodeDistPair::new(10, 2.0));
    min_h.insert(NodeDistPair::new(3, 1.0));
    min_h.insert(NodeDistPair::new(1, 1.0));
    min_h.insert(NodeDistPair::new(7, 0.5));
    min_h.insert(NodeDistPair::new(9, 3.0));
    min_h.insert(NodeDistPair::new(2, 0.25));

    assert_eq!(min_h.len(), 5);
    assert_eq!(min_h.pop().unwrap().node, 2);
    assert_eq!(min_h.pop().unwrap().node, 7);
    assert_eq!(min_h.pop().unwrap().node, 1);
    assert_eq!(min_h.pop().unwrap().node, 3);

    let mut topk = MaxHeap::<NodeDistPair>::with_capacity(3);
    for (nid, d) in [(5, 4.0), (4, 1.0), (2, 1.0), (8, 0.5), (1, 1.0)] {
        topk.insert(NodeDistPair::new(nid, d));
    }
    assert_eq!(topk.len(), 3);
    assert_eq!(topk.top().unwrap().node, 2);
}

#[test]
fn test_dist_priority_queue_and_query_result_set_helpers() {
    let mut dpq = DistPriorityQueue::with_size(3);
    assert!(dpq.insert(10.0));
    assert!(dpq.insert(4.0));
    assert!(dpq.insert(7.0));
    assert_relative_eq!(dpq.worst(), 10.0);
    assert!(!dpq.insert(12.0));
    assert!(dpq.insert(2.0));
    assert_relative_eq!(dpq.worst(), 7.0);

    let mut qr = QueryResult::new(&[0u8; 4], 3, false);
    add_point_to_query_result(&mut qr, 50, 3.0);
    add_point_to_query_result(&mut qr, 20, 1.5);
    add_point_to_query_result(&mut qr, 10, 1.5);
    add_point_to_query_result(&mut qr, 5, 0.25);
    sort_query_result(&mut qr);

    let vids: Vec<SizeType> = qr.results.iter().map(|r| r.vid).collect();
    assert_eq!(vids, vec![5, 10, 20]);
}

#[test]
fn test_workspace_pool_label_set_posting_size_and_thread_pool() {
    let pool = Arc::new(WorkSpacePool::new_workspace_pool(4, 256, 2));
    std::thread::scope(|s| {
        for tid in 0..8 {
            let p = Arc::clone(&pool);
            s.spawn(move || {
                for iter in 0..40 {
                    let mut ws: WorkSpace = p.rent();
                    ws.reset(256, 10);
                    let vid = (tid * 100 + iter) as SizeType;
                    assert!(!ws.check_and_set(vid));
                    assert!(ws.check_and_set(vid));
                    p.return_workspace(ws);
                }
            });
        }
    });
    assert!(pool.available() >= 4);

    let dir = tempfile::tempdir().unwrap();
    let ls = LabelSet::new();
    ls.initialize(10, 4, 32, InvalidIDBehavior::AlwaysNotContains);
    assert!(ls.insert(2));
    assert!(!ls.insert(2));
    assert!(ls.insert(7));
    ls.add_batch(5).unwrap();
    assert!(ls.insert(14));
    assert!(ls.reset(2));
    let ls_path = dir.path().join("delete_ids.bin");
    ls.save_to_file(&ls_path).unwrap();
    let ls2 = LabelSet::new();
    ls2.load_from_file(&ls_path, 4, 32, InvalidIDBehavior::AlwaysContains)
        .unwrap();
    assert_eq!(ls2.count(), 2);
    assert!(ls2.contains(7) && ls2.contains(14));

    let psr = PostingSizeRecord::new();
    psr.initialize(6, 4, 32);
    assert!(psr.update_size(1, 10));
    assert_eq!(psr.inc_size(1, 5), Some(15));
    let psr_path = dir.path().join("posting_sizes.bin");
    psr.save_to_file(&psr_path).unwrap();
    let psr2 = PostingSizeRecord::new();
    psr2.load_from_file(&psr_path, 4, 32).unwrap();
    assert_eq!(psr2.get_size(1), Some(15));

    let jpool = JobThreadPool::new(4);
    let sum = Arc::new(AtomicUsize::new(0));
    for i in 1..=100usize {
        let s = Arc::clone(&sum);
        jpool.push_job(move |abort| {
            if !abort.should_abort() {
                s.fetch_add(i, Ordering::SeqCst);
            }
        });
    }
    jpool.wait_all_clear();
    assert_eq!(sum.load(Ordering::SeqCst), 100 * 101 / 2);
    jpool.shutdown();
}
