use approx::assert_relative_eq;
use sptag_common::{
    add_point_to_query_result, sort_query_result, DistPriorityQueue, InvalidIDBehavior,
    JobThreadPool, LabelSet, MaxHeap, MinHeap, NodeDistPair, OptHashPosVector, PostingSizeRecord,
    QueryResult, SizeType, WorkSpace, WorkSpacePool,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn test_min_heap_and_max_heap_deterministic_tie_breaking() {
    // Bounded MinHeap matching SPTAG::COMMON::Heap<NodeDistPair>
    let mut min_h = MinHeap::<NodeDistPair>::with_capacity(5);
    min_h.insert(NodeDistPair::new(10, 2.0));
    min_h.insert(NodeDistPair::new(3, 1.0));
    min_h.insert(NodeDistPair::new(1, 1.0)); // tie on dist=1.0, smaller node wins
    min_h.insert(NodeDistPair::new(7, 0.5));
    min_h.insert(NodeDistPair::new(9, 3.0));
    min_h.insert(NodeDistPair::new(2, 0.25)); // triggers bounded leaf eviction

    assert_eq!(min_h.len(), 5);
    let p0 = min_h.pop().unwrap();
    assert_eq!((p0.node, p0.distance), (2, 0.25));
    let p1 = min_h.pop().unwrap();
    assert_eq!((p1.node, p1.distance), (7, 0.5));
    let p2 = min_h.pop().unwrap();
    assert_eq!((p2.node, p2.distance), (1, 1.0));
    let p3 = min_h.pop().unwrap();
    assert_eq!((p3.node, p3.distance), (3, 1.0));

    // Bounded top-K MaxHeap keeps the K smallest elements
    let mut topk = MaxHeap::<NodeDistPair>::with_capacity(3);
    for (nid, d) in [(5, 4.0), (4, 1.0), (2, 1.0), (8, 0.5), (1, 1.0)] {
        topk.insert(NodeDistPair::new(nid, d));
    }
    assert_eq!(topk.len(), 3);
    // Top-3 smallest are (8, 0.5), (1, 1.0), (2, 1.0); worst at top() is (2, 1.0)
    assert_eq!(topk.top().unwrap().node, 2);
    let mut popped = Vec::new();
    while let Some(x) = topk.pop() {
        popped.push(x.node);
    }
    assert_eq!(popped, vec![2, 1, 8]);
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
fn test_opt_hash_pos_vector_collisions_resize_and_generation_wraparound() {
    // Small initial table (size=2, exp=1 -> ex=2, pool_size = (1 << 3) - 1 = 7) to force
    // second-block fallback AND automatic DoubleSize() while preserving every visited ID!
    let mut dedup = OptHashPosVector::with_init(2, 1);
    assert_eq!(dedup.pool_size(), 7);
    assert_eq!(dedup.hash_table_exponent(), 1);

    for id in 0..100 {
        // First visit must return false ("not previously visited")
        assert!(!dedup.check_and_set(id), "id {id} should be unvisited");
        // Immediate repeat must return true ("already visited")
        assert!(dedup.check_and_set(id), "id {id} should now be visited");
    }
    // Table must have grown automatically and still remember all 100 IDs
    assert!(dedup.pool_size() > 7);
    for id in 0..100 {
        assert!(dedup.check_and_set(id), "id {id} lost across double_size()");
    }

    // O(1) clear() + generation counter wraparound across > u16::MAX (70,000) clears!
    let mut gen_dedup = OptHashPosVector::with_init(64, 2);
    for round in 0..70_000u32 {
        gen_dedup.clear();
        let probe_a = (round % 500) as SizeType;
        let probe_b = ((round * 13 + 7) % 500) as SizeType;
        assert!(!gen_dedup.check_and_set(probe_a));
        assert!(gen_dedup.check_and_set(probe_a));
        if probe_b != probe_a {
            assert!(!gen_dedup.check_and_set(probe_b));
            assert!(gen_dedup.check_and_set(probe_b));
        }
    }
}

#[test]
fn test_workspace_and_workspace_pool_concurrent_rent_return() {
    let pool = Arc::new(WorkSpacePool::new_workspace_pool(4, 256, 2));
    assert_eq!(pool.available(), 4);

    std::thread::scope(|s| {
        for tid in 0..8 {
            let p = Arc::clone(&pool);
            s.spawn(move || {
                for iter in 0..50 {
                    let mut ws: WorkSpace = p.rent();
                    ws.reset(256, 10);
                    let vid = (tid * 100 + iter) as SizeType;
                    assert!(!ws.check_and_set(vid));
                    assert!(ws.check_and_set(vid));
                    ws.spt_queue.insert(NodeDistPair::new(vid, 1.25));
                    assert_eq!(ws.spt_queue.pop().unwrap().node, vid);
                    p.return_workspace(ws);
                }
            });
        }
    });

    assert!(pool.available() >= 4);
}

#[test]
fn test_label_set_and_posting_size_record_roundtrip() {
    let dir = tempfile::tempdir().unwrap();

    // LabelSet
    let ls = LabelSet::new();
    ls.initialize(10, 4, 32, InvalidIDBehavior::AlwaysNotContains);
    assert_eq!(ls.count(), 0);
    assert!(ls.insert(2));
    assert!(!ls.insert(2)); // idempotent
    assert!(ls.insert(7));
    assert_eq!(ls.count(), 2);
    assert!(ls.contains(2));
    assert!(!ls.contains(3));
    assert!(!ls.contains(999)); // AlwaysNotContains

    ls.add_batch(5).unwrap();
    assert_eq!(ls.rows(), 15);
    assert!(ls.insert(14));
    assert!(ls.reset(2));
    assert!(!ls.contains(2));
    assert_eq!(ls.count(), 2);

    let ls_path = dir.path().join("delete_ids.bin");
    ls.save_to_file(&ls_path).unwrap();
    assert_eq!(std::fs::metadata(&ls_path).unwrap().len(), ls.buffer_size());

    let ls2 = LabelSet::new();
    ls2.load_from_file(&ls_path, 4, 32, InvalidIDBehavior::AlwaysContains)
        .unwrap();
    assert_eq!(ls2.count(), 2);
    assert!(!ls2.contains(2));
    assert!(ls2.contains(7));
    assert!(ls2.contains(14));
    assert!(ls2.contains(999)); // AlwaysContains

    // PostingSizeRecord
    let psr = PostingSizeRecord::new();
    psr.initialize(6, 4, 32);
    assert_eq!(psr.get_size(0), Some(0));
    assert!(psr.update_size(1, 10));
    assert_eq!(psr.inc_size(1, 5), Some(15));
    psr.add_batch(4).unwrap();
    assert_eq!(psr.get_posting_num(), 10);
    assert_eq!(psr.inc_size(9, 7), Some(7));

    let psr_path = dir.path().join("posting_sizes.bin");
    psr.save_to_file(&psr_path).unwrap();

    let psr2 = PostingSizeRecord::new();
    psr2.load_from_file(&psr_path, 4, 32).unwrap();
    assert_eq!(psr2.get_posting_num(), 10);
    assert_eq!(psr2.get_size(0), Some(0));
    assert_eq!(psr2.get_size(1), Some(15));
    assert_eq!(psr2.get_size(9), Some(7));
}

#[test]
fn test_job_thread_pool_execution_and_shutdown() {
    let pool = JobThreadPool::new(4);
    let sum = Arc::new(AtomicUsize::new(0));

    for i in 1..=200usize {
        let s = Arc::clone(&sum);
        pool.push_job(move |abort| {
            if !abort.should_abort() {
                s.fetch_add(i, Ordering::SeqCst);
            }
        });
    }

    pool.wait_all_clear();
    assert!(pool.all_clear());
    assert_eq!(pool.job_count(), 0);
    assert_eq!(sum.load(Ordering::SeqCst), 200 * 201 / 2);

    // High-priority front push & graceful shutdown draining queued jobs
    let counter = Arc::new(AtomicUsize::new(0));
    for _ in 0..50 {
        let c = Arc::clone(&counter);
        pool.push_job_front(move |_| {
            c.fetch_add(1, Ordering::SeqCst);
        });
    }
    pool.shutdown();
    assert_eq!(counter.load(Ordering::SeqCst), 50);
}
