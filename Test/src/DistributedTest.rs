//! Unit & protocol verification suite for `sptag::Core::SPANN::Distributed`.
//!
//! Covers:
//! 1. `ConsistentHashRing` deterministic balance, incremental remap (~1/N), and node removal.
//! 2. `DistributedProtocol` wire framing round-trips, grant-epoch version enforcement,
//!    and rejection of legacy admission-only (`Mirror=0`) batch responses.
//! 3. `MembershipLease` + `LeaseGuardedPostingIO`: zero-overhead direct `multi_get`
//!    batch reads after writes, zero-wait cooperative handover (`surrender_slot_lease`),
//!    crash/partition guard-band fencing (`KeyConflict`), and outbound RPC deadline capping.
//! 4. `RemoteLeaseTable`: durable `start_incarnation` across restarts, `while_granted`
//!    pinning closing check-then-use races, and stale unlock rejection.
//! 5. `StructuralJournal`: head-sharded (`wal/split/v2/<layer>/<src_head_id>`) split rollback,
//!    post-decision completion after lost delete reply, and guarded merge retirement.
//! 6. `HeadSyncLog`: idempotent `event_id` receipts, `HSS2` 64-bucket snapshot installation
//!    on compacted gaps, and bounded snapshot manifest cleanup.
//! 7. `resolve_insert_vids` & `InsertDelivery`: single-CAS batch reservation, compact 16B
//!    digest verification, concurrent duplicate-key convergence, and retryable chunk delivery.

use parking_lot::Mutex;
use sptag::Core::SPANN::Distributed::{
    BatchAppendWAL, BatchRemoteAppendRequest, BatchRemoteAppendResponse, BatchRemoteSender,
    ConsistentHashRing, DispatchCommand, DispatchCommandType, DispatchResult, DispatchStatus,
    HeadSyncEntry, HeadSyncLog, HeadSyncOp, InsertDelivery, LeaseGuardedPostingIO, MembershipLease,
    MembershipLeaseConfig, NodeRegisterMsg, RemoteAppendRequest, RemoteLeaseTable, RemoteLockOp,
    RemoteLockRequest, RemoteLockResponse, RemoteLockStatus, RingUpdateAckMsg, RingUpdateMsg,
    SplitWalHeader, StructuralChild, StructuralJournal, StructuralRecord, StructuralStage,
    resolve_insert_vids,
};
use sptag::Core::SPANN::MemoryKV;
use sptag::Core::{CasResult, ErrorCode, KeyValueIO, SizeType, SptagResult};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

struct SpyKV {
    inner: MemoryKV,
    multi_get_calls: AtomicUsize,
    last_write_timeout_ms: AtomicUsize,
}

impl SpyKV {
    fn new() -> Self {
        Self {
            inner: MemoryKV::new(),
            multi_get_calls: AtomicUsize::new(0),
            last_write_timeout_ms: AtomicUsize::new(0),
        }
    }
}

impl KeyValueIO for SpyKV {
    fn shut_down(&self) {
        self.inner.shut_down();
    }
    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.inner.get_str(key, timeout)
    }
    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.inner.get(key, timeout)
    }
    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.multi_get_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.multi_get(keys, timeout)
    }
    fn multi_get_str(&self, keys: &[String], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.multi_get_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.multi_get_str(keys, timeout)
    }
    fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.last_write_timeout_ms
            .store(timeout.as_millis() as usize, Ordering::Relaxed);
        self.inner.put_str(key, value, timeout)
    }
    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.last_write_timeout_ms
            .store(timeout.as_millis() as usize, Ordering::Relaxed);
        self.inner.put(key, value, timeout)
    }
    fn multi_put(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<()> {
        self.last_write_timeout_ms
            .store(timeout.as_millis() as usize, Ordering::Relaxed);
        self.inner.multi_put(keys, values, timeout)
    }
    fn multi_put_str(&self, keys: &[String], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<bool>> {
        self.last_write_timeout_ms
            .store(timeout.as_millis() as usize, Ordering::Relaxed);
        self.inner.multi_put_str(keys, values, timeout)
    }
    fn compare_and_swap(
        &self,
        key: &str,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.inner
            .compare_and_swap(key, value, previous_not_exist, previous_value, timeout)
    }
    fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.last_write_timeout_ms
            .store(timeout.as_millis() as usize, Ordering::Relaxed);
        self.inner.merge(key, value, timeout)
    }
    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.inner.delete(key)
    }
    fn delete_str(&self, key: &str, timeout: Duration) -> SptagResult<()> {
        self.inner.delete_str(key, timeout)
    }
    fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
        self.inner.multi_delete_str(keys, timeout)
    }
    fn scan_prefix(&self, prefix: &str, limit: usize, timeout: Duration) -> SptagResult<Vec<(String, Vec<u8>)>> {
        self.inner.scan_prefix(prefix, limit, timeout)
    }
}

#[test]
fn test_consistent_hash_ring_balance_and_scale() {
    let mut ring = ConsistentHashRing::new(150);
    assert!(ring.is_empty());
    assert_eq!(ring.get_owner(42), -1);

    for n in 1..=3 {
        ring.add_node(n);
    }
    assert_eq!(ring.node_count(), 3);

    let mut counts = BTreeMap::new();
    let mut initial_owners = Vec::with_capacity(3000);
    for hid in 0..3000 {
        let owner = ring.get_owner(hid);
        assert!((1..=3).contains(&owner));
        *counts.entry(owner).or_insert(0usize) += 1;
        initial_owners.push(owner);
    }
    // Each of the 3 nodes should own roughly ~1000 keys (well within [650, 1350]).
    for n in 1..=3 {
        let c = counts[&n];
        assert!((650..=1350).contains(&c), "node {n} owned {c}/3000 keys");
    }

    // Scale-out to 4 nodes: only ~1/4 of keys should move to node 4; none move between 1..=3.
    ring.add_node(4);
    let mut moved = 0usize;
    for (hid, &old_owner) in initial_owners.iter().enumerate() {
        let new_owner = ring.get_owner(hid as SizeType);
        if new_owner != old_owner {
            assert_eq!(new_owner, 4);
            moved += 1;
        }
    }
    assert!((450..=1100).contains(&moved), "unexpected moved count: {moved}");

    // Scale-in removing node 4 restores exact prior mapping.
    ring.remove_node(4);
    for (hid, &old_owner) in initial_owners.iter().enumerate() {
        assert_eq!(ring.get_owner(hid as SizeType), old_owner);
    }
}

#[test]
fn test_distributed_protocol_wire_roundtrip_and_version_guards() {
    for epoch in [0u32, 3u32] {
        let req = RemoteAppendRequest {
            head_id: 17,
            head_vec: vec![1, 2, 3, 4],
            append_num: 2,
            append_posting: b"rowArowB".to_vec(),
            layer: 0,
            fencing_token: 99,
            grant_epoch: epoch,
        };
        let wire = req.encode();
        let parsed = RemoteAppendRequest::decode_exact(&wire).expect("valid frame");
        assert_eq!(parsed, req);
        assert!(RemoteAppendRequest::decode_exact(&wire[..wire.len() - 1]).is_none());
    }

    // Structural Replace/Delete uses distinct major version so legacy peers reject it.
    let replace = RemoteAppendRequest {
        head_id: 9,
        head_vec: b"old".to_vec(),
        append_num: RemoteAppendRequest::REPLACE_POSTING,
        append_posting: b"new".to_vec(),
        layer: 0,
        fencing_token: 777,
        grant_epoch: 2,
    };
    assert_eq!(
        RemoteAppendRequest::decode_exact(&replace.encode()).unwrap(),
        replace
    );

    let batch = BatchRemoteAppendRequest {
        items: vec![replace.clone()],
    };
    assert_eq!(BatchRemoteAppendRequest::decode(&batch.encode()).unwrap(), batch);

    // BatchRemoteAppendResponse v1.1 accepted; legacy v1.0 admission-only rejected!
    let ack = BatchRemoteAppendResponse {
        success_count: 5,
        fail_count: 0,
    };
    let mut ack_bytes = ack.encode();
    assert_eq!(BatchRemoteAppendResponse::decode(&ack_bytes).unwrap(), ack);
    ack_bytes[2] = 0; // downgrade mirror version to 0
    ack_bytes[3] = 0;
    assert!(BatchRemoteAppendResponse::decode(&ack_bytes).is_none());

    // HeadSync batch with event IDs
    let hs = vec![
        HeadSyncEntry {
            op: HeadSyncOp::Add,
            head_vid: 10,
            head_vector: vec![9; 16],
            layer: 0,
            shard: -1,
            event_id: "evt-1".to_string(),
        },
        HeadSyncEntry {
            op: HeadSyncOp::Delete,
            head_vid: 11,
            head_vector: Vec::new(),
            layer: 0,
            shard: -1,
            event_id: "evt-2".to_string(),
        },
    ];
    let hs_wire = HeadSyncEntry::encode_batch(&hs).unwrap();
    assert_eq!(HeadSyncEntry::decode_batch(&hs_wire).unwrap(), hs);

    // Dispatch, Lock, and Ring messages
    let cmd = DispatchCommand {
        command_type: DispatchCommandType::Insert,
        dispatch_id: 42,
        round: 3,
    };
    assert_eq!(DispatchCommand::decode(&cmd.encode()).unwrap(), cmd);

    let dres = DispatchResult {
        status: DispatchStatus::Failed,
        dispatch_id: 42,
        round: 3,
        wall_time: 1.25,
        node_index: 2,
        error_code: ErrorCode::DiskIOFail as i32,
    };
    assert_eq!(DispatchResult::decode(&dres.encode()).unwrap(), dres);

    let lreq = RemoteLockRequest {
        op: RemoteLockOp::Unlock,
        head_id: 55,
        layer: 1,
        token: 0x1_0000_0005,
        grant_epoch: 73,
    };
    assert_eq!(RemoteLockRequest::decode(&lreq.encode()).unwrap(), lreq);

    let lresp = RemoteLockResponse {
        status: RemoteLockStatus::Granted,
        token: 0x1_0000_0005,
    };
    assert_eq!(RemoteLockResponse::decode(&lresp.encode()).unwrap(), lresp);

    let reg = NodeRegisterMsg {
        node_index: 1,
        host: "127.0.0.1".to_string(),
        port: "19000".to_string(),
        store: "tikv:20160".to_string(),
    };
    assert_eq!(NodeRegisterMsg::decode(&reg.encode()).unwrap(), reg);

    let rmsg = RingUpdateMsg {
        ring_version: 2,
        vnode_count: 150,
        node_indices: vec![2, 3],
    };
    assert_eq!(RingUpdateMsg::decode(&rmsg.encode()).unwrap(), rmsg);

    let rack = RingUpdateAckMsg {
        node_index: 2,
        ring_version: 2,
    };
    assert_eq!(RingUpdateAckMsg::decode(&rack.encode()).unwrap(), rack);
}

#[test]
fn test_membership_lease_cooperative_handover_and_guard_band() {
    let spy = Arc::new(SpyKV::new());
    let db: Arc<dyn KeyValueIO> = spy.clone();
    db.put(7, b"seed", Duration::from_secs(1)).unwrap();

    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(1000),
        renew_interval: Duration::from_millis(120),
        guard_band: Duration::from_millis(200),
        max_write_rpc_deadline: Duration::from_millis(150),
    };
    let authority = Arc::new(MembershipLease::with_config(Arc::clone(&db), cfg));
    let ep_a = MembershipLease::format_endpoint("worker-a", "19000");
    let ep_b = MembershipLease::format_endpoint("worker-b", "19000");
    let ep_c = MembershipLease::format_endpoint("worker-c", "19000");

    authority.bootstrap(std::slice::from_ref(&ep_a), 64).unwrap();
    assert_eq!(
        authority.bootstrap(std::slice::from_ref(&ep_a), 64),
        Err(ErrorCode::KeyConflict)
    );

    let (r1, _) = authority.read().unwrap();
    assert!(r1.active && r1.epoch == 1);

    // 1. Direct RawKV batch reads remain 100% intact after writes, and write timeout is capped.
    let io_a1 = LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&authority), &r1, 1, 0).unwrap();
    io_a1.merge(7, b"-before", Duration::from_secs(10)).unwrap();
    assert!(spy.last_write_timeout_ms.load(Ordering::Relaxed) <= 150);

    let vals = io_a1.multi_get(&[7], Duration::from_secs(1)).unwrap();
    assert_eq!(spy.multi_get_calls.load(Ordering::Relaxed), 1);
    assert_eq!(vals[0].as_deref(), Some(b"seed-before".as_slice()));

    // 2. Cooperative scale-out (A -> A, B): explicit surrender activates epoch 2 with zero wait.
    let t0 = Instant::now();
    authority
        .authorize(1, &[ep_a.clone(), ep_b.clone()], 64)
        .unwrap();
    io_a1.shut_down();
    authority
        .wait_and_activate_epoch(2, t0 + Duration::from_secs(5))
        .unwrap();
    assert!(t0.elapsed() < Duration::from_millis(500));

    // 3. Uncooperative transition (A, B -> C): old writers get fenced out with KeyConflict.
    let (r2, _) = authority.read().unwrap();
    assert!(r2.active && r2.epoch == 2);
    let io_a2 = LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&authority), &r2, 1, 0).unwrap();
    let io_b2 = LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&authority), &r2, 2, 0).unwrap();

    authority
        .authorize(2, std::slice::from_ref(&ep_c), 64)
        .unwrap();
    authority
        .wait_and_activate_epoch(3, Instant::now() + Duration::from_secs(5))
        .unwrap();

    assert_eq!(
        io_a2.merge(7, b"-stale", Duration::from_secs(1)),
        Err(ErrorCode::KeyConflict)
    );
    assert_eq!(io_b2.delete(7), Err(ErrorCode::KeyConflict));

    let (r3, _) = authority.read().unwrap();
    assert!(r3.active && r3.epoch == 3);
    let io_c3 = LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&authority), &r3, 1, 0).unwrap();
    io_c3.merge(7, b"-after", Duration::from_secs(1)).unwrap();
    assert_eq!(
        io_c3.get(7, Duration::from_secs(1)).unwrap().as_deref(),
        Some(b"seed-before-after".as_slice())
    );

    // Epoch-scoped BatchAppendWAL isolation
    let wal_e1 = BatchAppendWAL::new(Arc::clone(&db), 0, 1);
    let wal_e3 = BatchAppendWAL::new(Arc::clone(&db), 0, 3);
    assert!(wal_e1.put(1, b"old-epoch-batch"));
    assert!(!wal_e1.put(1, b"duplicate"));
    assert!(wal_e3.scan().unwrap().is_empty());
    assert_eq!(wal_e1.scan().unwrap().len(), 1);
}

#[test]
fn test_pending_write_is_fenced_even_if_the_payload_never_changed() {
    use sptag::Core::SPANN::Distributed::{FaultAction, FaultController, FaultRule, FaultStorage, FaultWaitResult};
    let storage = Arc::new(MemoryKV::new());
    let ctrl = FaultController::new();
    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(500),
        guard_band: Duration::from_millis(60),
        renew_interval: Duration::from_millis(100),
        max_write_rpc_deadline: Duration::from_millis(200),
    };
    let auth = Arc::new(MembershipLease::with_config(storage.clone(), cfg));
    let slots = [MembershipLease::format_endpoint("same-worker", "19000")];
    auth.bootstrap(&slots, 64).unwrap();
    let old = Arc::new(LeaseGuardedPostingIO::new(
        FaultStorage::new(storage.clone(), ctrl.clone()), auth.clone(), &auth.read().unwrap().0, 1, 0,
    ).unwrap());
    let timeout = Duration::from_secs(4);
    old.put(7, b"original", timeout).unwrap();
    let barrier = Arc::new(ctrl.arm_scoped(FaultRule::one_shot(
        "storage.cas-posting.before", 7, 1, FaultAction::Pause,
    )));
    let writer = old.clone();
    let blocked = barrier.clone();
    let task = thread::spawn(move || blocked.track(|| writer.multi_merge(&[7], &[b"-late".to_vec()], timeout)));
    let hit = barrier.wait_for_paused_or_finished(timeout);
    let activation = auth.authorize(1, &slots, 128)
        .and_then(|_| auth.wait_and_activate_epoch(2, Instant::now() + timeout));
    barrier.resume();
    let result = task.join().unwrap();
    assert_eq!(hit, FaultWaitResult::Paused);
    activation.unwrap();
    assert!(!old.has_write_grant());
    assert_eq!(result, Err(ErrorCode::KeyConflict));
    let new = LeaseGuardedPostingIO::new(storage, auth.clone(), &auth.read().unwrap().0, 1, 0).unwrap();
    assert_eq!(new.get(7, timeout).unwrap().unwrap(), b"original");
}

#[test]
fn lease_lost_reply_does_not_allow_another_instance_to_claim_the_slot() {
    use sptag::Core::SPANN::Distributed::{FaultAction, FaultController, FaultRule, FaultStorage};
    let ctrl = FaultController::new();
    let db = FaultStorage::new(Arc::new(MemoryKV::new()), ctrl.clone());
    let auth = MembershipLease::new(db);
    let ep = MembershipLease::format_endpoint("owner", "19000");
    auth.bootstrap(std::slice::from_ref(&ep), 64).unwrap();
    let timeout = Duration::from_secs(1);
    let mut seq = 0;
    ctrl.arm(FaultRule::one_shot("storage.cas.after", -1, 1, FaultAction::Fail));
    auth.renew_slot_lease(1, 1, &ep, &mut seq, timeout).unwrap();
    assert!(ctrl.events().iter().any(|e| e.injected));
    assert_eq!(seq, 1);
    assert_eq!(auth.renew_slot_lease(1, 1, &ep, &mut 0, timeout), Err(ErrorCode::KeyConflict));
    auth.renew_slot_lease(1, 1, &ep, &mut seq, timeout).unwrap();
    assert_eq!(seq, 2);
}

#[test]
fn test_target_must_confirm_the_current_cut_before_activation() {
    let db = Arc::new(MemoryKV::new());
    let auth = Arc::new(MembershipLease::new(db));
    let old = MembershipLease::format_endpoint("a", "19000");
    let next = MembershipLease::format_endpoint("b", "19000");
    auth.bootstrap(std::slice::from_ref(&old), 64).unwrap();
    auth.surrender_slot_lease(1, 1, &old).unwrap();
    auth.authorize(1, std::slice::from_ref(&next), 64).unwrap();
    assert!(auth.wait_for_ready_epoch(2, Instant::now() + Duration::from_millis(150)).is_err());
    let staged = auth.read().unwrap().0;
    assert!(!staged.active);
    assert!(auth.confirm_ready(&staged, 0, &old, || Ok(())).is_err());
    assert!(auth.confirm_ready(&staged, 0, &next, || Err(ErrorCode::DiskIOFail)).is_err());
    let controller = auth.clone();
    let deadline = Instant::now() + Duration::from_secs(3);
    let th = thread::spawn(move || controller.wait_for_ready_epoch(2, deadline));
    while !th.is_finished() && Instant::now() < deadline {
        auth.confirm_ready(&staged, 0, &next, || Ok(())).unwrap();
        thread::sleep(Duration::from_millis(10));
    }
    th.join().unwrap().unwrap();
    assert!(auth.read().unwrap().0.active);
}

#[test]
fn test_remote_lease_table_incarnation_and_pinning() {
    let db = Arc::new(MemoryKV::new());
    let first = RemoteLeaseTable::new(4, 30);
    let restarted = RemoteLeaseTable::new(4, 1000);

    assert!(first.start_incarnation(db.as_ref(), 0, 1));
    let stale_tok = first.try_acquire(0);
    assert!(stale_tok > 0);

    // WhileGranted pins the bucket even across TTL expiry so a next grant cannot race in-flight IO.
    first
        .while_granted(0, stale_tok, || {
            thread::sleep(Duration::from_millis(45));
            assert_eq!(first.try_acquire(0), 0);
            assert!(!first.release(0, stale_tok));
            Ok(())
        })
        .unwrap();

    let next_tok = first.try_acquire(0);
    assert!(next_tok > stale_tok);
    assert!(!first.validate(0, stale_tok));

    // Owner restart bumps durable incarnation so tokens never move backward or collide.
    assert!(restarted.start_incarnation(db.as_ref(), 0, 1));
    let fresh_tok = restarted.try_acquire(0);
    assert!(fresh_tok > next_tok);
    assert!(!restarted.release(0, stale_tok));
    assert!(restarted.validate(0, fresh_tok));
    assert!(restarted
        .while_granted(0, stale_tok, || panic!("must reject stale token"))
        .is_err());
}

#[test]
fn test_structural_journal_head_sharded_rollback_and_completion() {
    let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
    let j = StructuralJournal::new(Arc::clone(&db), 0);
    assert_eq!(j.key(4), "wal/split/v2/0/4");

    let mut s = StructuralRecord {
        header: SplitWalHeader {
            job_id: 8,
            src_head_id: 4,
            stage: StructuralStage::Begin,
            ..SplitWalHeader::default()
        },
        merge: false,
        retired: 4,
        retired_bytes: b"AB".to_vec(),
        children: vec![
            StructuralChild {
                id: 1,
                fresh: true,
                center: b"x".to_vec(),
                bytes: b"A".to_vec(),
                before: Vec::new(),
            },
            StructuralChild {
                id: 2,
                fresh: true,
                center: b"y".to_vec(),
                bytes: b"B".to_vec(),
                before: Vec::new(),
            },
        ],
    };

    let postings = Mutex::new(BTreeMap::from([(4, b"AB".to_vec()), (1, b"A".to_vec())]));
    let heads = Mutex::new(BTreeSet::from([4, 1]));
    let interrupt = Mutex::new(false);

    let replay = |src_id: SizeType| -> bool {
        let raw = j.read(src_id).expect("journal present");
        let rec = StructuralRecord::decode(&raw).expect("valid record");
        j.finish(
            &rec,
            |id| Some(postings.lock().get(&id).cloned()),
            |id, expected, next| {
                let mut g = postings.lock();
                if g.get(&id).map(|v| v.as_slice()) != Some(expected) {
                    return false;
                }
                g.insert(id, next.to_vec());
                true
            },
            |id, expected| {
                let mut g = postings.lock();
                let Some(cur) = g.get(&id) else {
                    return true;
                };
                if cur.as_slice() != expected {
                    return false;
                }
                g.remove(&id);
                !*interrupt.lock()
            },
            |id, center| {
                let mut h = heads.lock();
                if center.is_empty() {
                    h.remove(&id);
                } else {
                    h.insert(id);
                }
                true
            },
        )
    };

    // 1. Pre-decision incomplete split rolls back clean to source head 4.
    assert!(j.create(&s));
    let mut competing = s.clone();
    competing.header.job_id += 1;
    assert!(!j.create(&competing));
    *interrupt.lock() = true;
    assert!(!replay(4));
    assert!(!j.decide(&mut s));
    assert_eq!(s.header.stage, StructuralStage::Begin);
    *interrupt.lock() = false;
    assert!(replay(4));
    assert!(j.read(4).is_none());
    assert_eq!(*heads.lock(), BTreeSet::from([4]));
    assert_eq!(postings.lock().get(&4).unwrap(), b"AB");

    // 2. Post-decision split survives a lost source-delete reply and finishes idempotently.
    assert!(j.create_next(&mut s));
    assert!(j.decide(&mut s));
    postings.lock().insert(1, b"A".to_vec());
    postings.lock().insert(2, b"B".to_vec());
    *interrupt.lock() = true;
    assert!(!replay(4));
    assert!(j.read(4).is_some());
    assert_eq!(*heads.lock(), BTreeSet::from([1, 2]));
    *interrupt.lock() = false;
    assert!(replay(4));
    assert!(j.read(4).is_none());

    // 3. Guarded merge refuses to delete loser if loser bytes changed concurrently, then completes when matched.
    s = StructuralRecord {
        header: SplitWalHeader {
            job_id: 10,
            src_head_id: 2,
            stage: StructuralStage::Begin,
            ..SplitWalHeader::default()
        },
        merge: true,
        retired: 2,
        retired_bytes: b"B".to_vec(),
        children: vec![StructuralChild {
            id: 1,
            fresh: false,
            center: Vec::new(),
            bytes: b"AB".to_vec(),
            before: Vec::new(),
        }],
    };
    assert!(j.create(&s));
    assert!(j.decide(&mut s));
    postings.lock().insert(1, b"AB+".to_vec());
    postings.lock().insert(2, b"different".to_vec());
    assert!(!replay(2));
    assert!(heads.lock().contains(&2));
    postings.lock().insert(2, b"B".to_vec());
    assert!(replay(2));
    assert_eq!(*heads.lock(), BTreeSet::from([1]));
    assert_eq!(postings.lock().get(&1).unwrap(), b"AB+");
    assert!(!postings.lock().contains_key(&2));

    // A split that keeps its source must publish the sibling before shrinking
    // the source, even when an append arrives between the decision and replay.
    let mut split = StructuralRecord {
        header: SplitWalHeader { src_head_id: 1, job_id: 11, ..Default::default() },
        merge: false,
        retired: -1,
        retired_bytes: b"AB+".to_vec(),
        children: vec![
            StructuralChild { id: 1, bytes: b"A+".to_vec(), center: vec![1], ..Default::default() },
            StructuralChild { id: 3, fresh: true, bytes: b"B".to_vec(), center: vec![3], ..Default::default() },
        ],
    };
    assert!(j.create(&split));
    assert!(j.decide(&mut split));
    assert!(!replay(1));
    assert_eq!(postings.lock()[&1], b"AB+");
    postings.lock().insert(3, b"B".to_vec());
    postings.lock().get_mut(&1).unwrap().push(b'C');
    assert!(replay(1));
    assert_eq!(postings.lock()[&1], b"A+C");
    assert_eq!(*heads.lock(), BTreeSet::from([1, 3]));
}

#[test]
fn test_headsync_log_idempotent_receipts_and_snapshot_gap_recovery() {
    let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
    let writer = HeadSyncLog::new(Arc::clone(&db), 0, 50);

    let mut batch = vec![
        HeadSyncEntry {
            op: HeadSyncOp::Add,
            head_vid: 100,
            head_vector: vec![1; 8],
            layer: 0,
            shard: 0,
            event_id: "wal/split/v2/0/4/17/100/A".to_string(),
        },
        HeadSyncEntry {
            op: HeadSyncOp::Add,
            head_vid: 200,
            head_vector: vec![2; 8],
            layer: 0,
            shard: 0,
            event_id: "hs-evt-200".to_string(),
        },
    ];
    let v = writer.append(0, &mut batch);
    assert_eq!(v, 2);
    // Duplicate append with same event_ids is idempotent and does not bump version!
    assert_eq!(writer.append(0, &mut batch), 2);
    assert!(writer.published(0, batch[0].clone()));

    let mut del = vec![HeadSyncEntry {
        op: HeadSyncOp::Delete,
        head_vid: 100,
        head_vector: Vec::new(),
        layer: 0,
        shard: 0,
        event_id: "hs-evt-del-100".to_string(),
    }];
    assert_eq!(writer.append(0, &mut del), 3);

    // A delayed journal replay must not resurrect head 100 after compaction.
    assert_eq!(writer.compact_log_before(0, 2).unwrap(), 1);
    assert!(writer.published(0, batch[0].clone()));
    assert_eq!(writer.append(0, &mut batch[..1]), 1);
    assert_eq!(writer.get_latest_version(0), 3);

    let installed_heads = Arc::new(Mutex::new(BTreeSet::new()));
    let ih_clone = Arc::clone(&installed_heads);
    let reader = HeadSyncLog::new(Arc::clone(&db), 1, 50);
    reader
        .start_reconciler(
            vec![0],
            Arc::new(|_ve| true),
            Some(Arc::new(move |entries, _cut, _ver| {
                let mut h = ih_clone.lock();
                h.clear();
                for ve in entries {
                    if ve.entry.op == HeadSyncOp::Add {
                        h.insert(ve.entry.head_vid);
                    } else {
                        h.remove(&ve.entry.head_vid);
                    }
                }
                true
            })),
            BTreeMap::from([(0, 0)]),
            None,
            true,
        )
        .unwrap();

    reader.reconcile_shard(0);
    assert_eq!(reader.load_cursor(0), 3);
    assert_eq!(*installed_heads.lock(), BTreeSet::from([200]));
    reader.stop();
}

#[test]
fn test_insert_identity_and_delivery_retry() {
    let db = Arc::new(MemoryKV::new());
    db.put_str("vm:0", &(9 as SizeType).to_le_bytes(), Duration::from_secs(1))
        .unwrap();

    let keys = vec!["req:a".to_string(), "req:b".to_string()];
    let reordered = vec!["req:b".to_string(), "req:a".to_string()];

    let db2 = Arc::clone(&db);
    let r_clone = reordered.clone();
    let other = thread::spawn(move || {
        resolve_insert_vids(db2.as_ref(), 10, 100, 2, Some(&r_clone), b"yx", 1, 3, 2)
    });
    let first = resolve_insert_vids(db.as_ref(), 10, 100, 2, Some(&keys), b"xy", 1, 2, 0).unwrap();
    let retry = other.join().unwrap().unwrap();

    assert_eq!(first[0], retry[1]);
    assert_eq!(first[1], retry[0]);
    assert_ne!(first[0], first[1]);

    // Reusing key with different vector bytes must fail closed!
    assert!(resolve_insert_vids(db.as_ref(), 10, 100, 2, Some(&keys), b"xz", 1, 1, 0).is_err());

    // Anonymous insert advances past all reserved VIDs.
    let fresh = resolve_insert_vids(db.as_ref(), 10, 100, 1, None, b"z", 1, 1, 0).unwrap();
    assert!(fresh[0] > first[0].max(first[1]));

    // InsertDelivery preserves unconfirmed items on failure and clears them on retry success.
    struct MockSender {
        fail: Mutex<bool>,
    }
    impl BatchRemoteSender for MockSender {
        fn send_batch_remote_append(
            &self,
            _target: i32,
            items: &mut Vec<RemoteAppendRequest>,
        ) -> SptagResult<()> {
            if *self.fail.lock() {
                Err(ErrorCode::DiskIOFail)
            } else {
                items.clear();
                Ok(())
            }
        }
    }

    let sender = MockSender {
        fail: Mutex::new(true),
    };
    let delivery = InsertDelivery::new();
    delivery.add(2, RemoteAppendRequest::default());
    assert_eq!(delivery.flush(&sender), Err(ErrorCode::DiskIOFail));
    assert_eq!(delivery.pending(), 1);
    *sender.fail.lock() = false;
    delivery.flush(&sender).unwrap();
    assert_eq!(delivery.pending(), 0);
}

#[test]
fn test_headsync_h1_through_h6_complete_fault_matrix() {
    struct FaultHeadKV {
        inner: MemoryKV,
        fail_key: Mutex<Option<String>>,
        lost_reply_key: Mutex<Option<String>>,
    }
    impl FaultHeadKV {
        fn new() -> Self {
            Self {
                inner: MemoryKV::new(),
                fail_key: Mutex::new(None),
                lost_reply_key: Mutex::new(None),
            }
        }
    }
    impl KeyValueIO for FaultHeadKV {
        fn shut_down(&self) {
            self.inner.shut_down();
        }
        fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
            if self.fail_key.lock().as_deref() == Some(key) {
                return Err(ErrorCode::DiskIOFail);
            }
            self.inner.get_str(key, timeout)
        }
        fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
            self.inner.get(key, timeout)
        }
        fn multi_get(
            &self,
            keys: &[SizeType],
            timeout: Duration,
        ) -> SptagResult<Vec<Option<Vec<u8>>>> {
            self.inner.multi_get(keys, timeout)
        }
        fn multi_get_str(
            &self,
            keys: &[String],
            timeout: Duration,
        ) -> SptagResult<Vec<Option<Vec<u8>>>> {
            let fk = self.fail_key.lock().clone();
            if let Some(ref target) = fk {
                if keys.iter().any(|k| k == target) {
                    return Err(ErrorCode::DiskIOFail);
                }
            }
            self.inner.multi_get_str(keys, timeout)
        }
        fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
            if self.fail_key.lock().as_deref() == Some(key) {
                return Err(ErrorCode::DiskIOFail);
            }
            self.inner.put_str(key, value, timeout)?;
            let matches = {
                let mut g = self.lost_reply_key.lock();
                if g.as_deref() == Some(key) {
                    *g = None;
                    true
                } else {
                    false
                }
            };
            if matches {
                return Err(ErrorCode::DiskIOFail);
            }
            Ok(())
        }
        fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
            self.inner.put(key, value, timeout)
        }
        fn multi_put(
            &self,
            keys: &[SizeType],
            values: &[Vec<u8>],
            timeout: Duration,
        ) -> SptagResult<()> {
            self.inner.multi_put(keys, values, timeout)
        }
        fn multi_put_str(
            &self,
            keys: &[String],
            values: &[Vec<u8>],
            timeout: Duration,
        ) -> SptagResult<Vec<bool>> {
            let fk = self.fail_key.lock().clone();
            if let Some(ref target) = fk {
                if keys.iter().any(|k| k == target) {
                    return Err(ErrorCode::DiskIOFail);
                }
            }
            self.inner.multi_put_str(keys, values, timeout)
        }
        fn compare_and_swap(
            &self,
            key: &str,
            value: &[u8],
            previous_not_exist: bool,
            previous_value: &[u8],
            timeout: Duration,
        ) -> SptagResult<CasResult> {
            if self.fail_key.lock().as_deref() == Some(key) {
                return Err(ErrorCode::DiskIOFail);
            }
            let res = self.inner.compare_and_swap(
                key,
                value,
                previous_not_exist,
                previous_value,
                timeout,
            )?;
            let matches = {
                let mut g = self.lost_reply_key.lock();
                if g.as_deref() == Some(key) {
                    *g = None;
                    true
                } else {
                    false
                }
            };
            if matches {
                return Err(ErrorCode::DiskIOFail);
            }
            Ok(res)
        }
        fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
            self.inner.merge(key, value, timeout)
        }
        fn delete(&self, key: SizeType) -> SptagResult<()> {
            self.inner.delete(key)
        }
        fn delete_str(&self, key: &str, timeout: Duration) -> SptagResult<()> {
            self.inner.delete_str(key, timeout)
        }
        fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
            self.inner.multi_delete_str(keys, timeout)
        }
        fn scan_prefix(
            &self,
            prefix: &str,
            limit: usize,
            timeout: Duration,
        ) -> SptagResult<Vec<(String, Vec<u8>)>> {
            self.inner.scan_prefix(prefix, limit, timeout)
        }
    }

    let make_add = |vid: SizeType, evt: &str| HeadSyncEntry {
        op: HeadSyncOp::Add,
        head_vid: vid,
        head_vector: vec![vid as u8; 8],
        layer: 0,
        shard: 0,
        event_id: evt.to_string(),
    };

    // H1a: Crash/error when writing hs/v/0 leaves readers at version 0.
    // Note: `read_counter("hs/v/0")` returns `Some(0)` when key is absent, so failing `put_str`
    // on `hs/v/0` tests pre-commit publication failure!
    struct FailPutOnlyKV {
        inner: FaultHeadKV,
        fail_put_key: Mutex<Option<String>>,
    }
    impl KeyValueIO for FailPutOnlyKV {
        fn shut_down(&self) { self.inner.shut_down(); }
        fn get_str(&self, k: &str, t: Duration) -> SptagResult<Option<Vec<u8>>> { self.inner.get_str(k, t) }
        fn get(&self, k: SizeType, t: Duration) -> SptagResult<Option<Vec<u8>>> { self.inner.get(k, t) }
        fn multi_get(&self, k: &[SizeType], t: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> { self.inner.multi_get(k, t) }
        fn multi_get_str(&self, k: &[String], t: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> { self.inner.multi_get_str(k, t) }
        fn put_str(&self, k: &str, v: &[u8], t: Duration) -> SptagResult<()> {
            if self.fail_put_key.lock().as_deref() == Some(k) {
                return Err(ErrorCode::DiskIOFail);
            }
            self.inner.put_str(k, v, t)
        }
        fn put(&self, k: SizeType, v: &[u8], t: Duration) -> SptagResult<()> { self.inner.put(k, v, t) }
        fn multi_put(&self, k: &[SizeType], v: &[Vec<u8>], t: Duration) -> SptagResult<()> { self.inner.multi_put(k, v, t) }
        fn multi_put_str(&self, k: &[String], v: &[Vec<u8>], t: Duration) -> SptagResult<Vec<bool>> { self.inner.multi_put_str(k, v, t) }
        fn compare_and_swap(&self, k: &str, v: &[u8], pne: bool, pv: &[u8], t: Duration) -> SptagResult<CasResult> {
            if self.fail_put_key.lock().as_deref() == Some(k) {
                return Err(ErrorCode::DiskIOFail);
            }
            self.inner.compare_and_swap(k, v, pne, pv, t)
        }
        fn merge(&self, k: SizeType, v: &[u8], t: Duration) -> SptagResult<usize> { self.inner.merge(k, v, t) }
        fn delete(&self, k: SizeType) -> SptagResult<()> { self.inner.delete(k) }
        fn delete_str(&self, k: &str, t: Duration) -> SptagResult<()> { self.inner.delete_str(k, t) }
        fn multi_delete_str(&self, k: &[String], t: Duration) -> SptagResult<()> { self.inner.multi_delete_str(k, t) }
        fn scan_prefix(&self, p: &str, l: usize, t: Duration) -> SptagResult<Vec<(String, Vec<u8>)>> { self.inner.scan_prefix(p, l, t) }
    }

    let wrap_kv = Arc::new(FailPutOnlyKV {
        inner: FaultHeadKV::new(),
        fail_put_key: Mutex::new(Some("hs/v/0".to_string())),
    });
    let db: Arc<dyn KeyValueIO> = Arc::clone(&wrap_kv) as Arc<dyn KeyValueIO>;
    let writer = HeadSyncLog::new(Arc::clone(&db), 0, 5000);

    let mut b1 = vec![make_add(10, "e-10")];
    assert_eq!(writer.append(0, &mut b1), 0);
    assert_eq!(writer.get_latest_version(0), 0);
    *wrap_kv.fail_put_key.lock() = None;

    // H1b: Lost commit reply AFTER hs/v/0 commit succeeds returns 0 to caller,
    // AND retrying the exact same batch resolves via durable receipt to version 1 without duplicating!
    *wrap_kv.inner.lost_reply_key.lock() = Some("hs/v/0".to_string());
    assert_eq!(writer.append(0, &mut b1), 0);
    assert_eq!(writer.get_latest_version(0), 1);
    assert_eq!(writer.append(0, &mut b1), 1);

    // Append entries 2..=7 (with entry 6 being a Delete of head 10 and entry 7 being Add of head 70)
    for (v, id) in [(2, 20), (3, 30), (4, 40), (5, 50)] {
        let mut bx = vec![make_add(id, &format!("e-{id}"))];
        assert_eq!(writer.append(0, &mut bx), v);
    }
    let mut b6 = vec![HeadSyncEntry {
        op: HeadSyncOp::Delete,
        head_vid: 10,
        head_vector: Vec::new(),
        layer: 0,
        shard: 0,
        event_id: "e-del-10".to_string(),
    }];
    assert_eq!(writer.append(0, &mut b6), 6);
    let mut b7 = vec![make_add(70, "e-70")];
    assert_eq!(writer.append(0, &mut b7), 7);

    // H2: Omitted/duplicate/reordered notifications still converge via log order.
    let applied_seq = Arc::new(Mutex::new(Vec::new()));
    let seq_c = Arc::clone(&applied_seq);
    let reader_h2 = HeadSyncLog::new(Arc::clone(&db), 2, 5000);
    reader_h2
        .start_reconciler(
            vec![0],
            Arc::new(move |ve| {
                seq_c.lock().push((ve.version, ve.entry.op, ve.entry.head_vid));
                true
            }),
            None,
            BTreeMap::from([(0, 0)]),
            None,
            true,
        )
        .unwrap();
    reader_h2.reconcile_shard(0);
    reader_h2.reconcile_shard(0);
    reader_h2.stop();
    assert_eq!(reader_h2.load_cursor(0), 7);
    assert_eq!(applied_seq.lock().len(), 7);

    // H3 + H5: Peer TiKV cursor `hs/c/3/0` is already at 7, while local paired head cut is at 5!
    // Simultaneously inject read failure AND apply failure on entry 6 while entry 7 is readable.
    // Verify:
    //   1) H3: `loaded_cut = {0: 5}` forces replay from 6 (does NOT trust stale-ahead TiKV cursor 7!);
    //   2) H5a: When entry 6 read fails (`hs/e/0/0000000000000006`), cursor stays at 5 and entry 7 is NOT applied;
    //   3) H5b: When entry 6 apply returns false, cursor stays at 5 and entry 7 is NOT applied;
    //   4) Once cleared, entries 6 (Delete 10) and 7 (Add 70) apply strictly in order [6, 7]!
    let reader_h35 = HeadSyncLog::new(Arc::clone(&db), 3, 5000);
    reader_h35.store_cursor(0, 7); // Simulate cursor saved ahead of crashed local head state (v5)

    let fail_apply_v6 = Arc::new(Mutex::new(true));
    let fa_c = Arc::clone(&fail_apply_v6);
    let replayed = Arc::new(Mutex::new(Vec::new()));
    let rep_c = Arc::clone(&replayed);

    reader_h35
        .start_reconciler(
            vec![0],
            Arc::new(move |ve| {
                if ve.version == 6 && *fa_c.lock() {
                    return false;
                }
                rep_c.lock().push((ve.version, ve.entry.op, ve.entry.head_vid));
                true
            }),
            None,
            BTreeMap::from([(0, 5)]),
            None,
            true,
        )
        .unwrap();

    // H5a: Entry 6 read fails while entry 7 exists -> nothing applied!
    *wrap_kv.inner.fail_key.lock() = Some("hs/e/0/0000000000000006".to_string());
    reader_h35.reconcile_shard(0);
    assert!(replayed.lock().is_empty());
    *wrap_kv.inner.fail_key.lock() = None;

    // H5b: Entry 6 apply fails -> nothing applied, entry 7 NOT skipped ahead!
    reader_h35.reconcile_shard(0);
    assert!(replayed.lock().is_empty());

    // Clear apply fault -> replays 6 then 7 in exact order!
    *fail_apply_v6.lock() = false;
    reader_h35.reconcile_shard(0);
    reader_h35.stop();
    assert_eq!(
        *replayed.lock(),
        vec![(6, HeadSyncOp::Delete, 10), (7, HeadSyncOp::Add, 70)]
    );

    // H4 (interrupted snapshot install) + H6 (interrupted checkpoint_heads):
    db.delete_str("hs/e/0/0000000000000004", Duration::from_secs(1))
        .unwrap(); // Compact entry 4 so cut=3 hits a gap -> forces H4 snapshot install!
    let fail_install = Arc::new(Mutex::new(true));
    let fi_c = Arc::clone(&fail_install);
    let installed_set = Arc::new(Mutex::new(BTreeSet::from([10, 20, 30])));
    let is_c = Arc::clone(&installed_set);

    let reader_h46 = HeadSyncLog::new(Arc::clone(&db), 4, 5000);
    reader_h46
        .start_reconciler(
            vec![0],
            Arc::new(|_ve| true),
            Some(Arc::new(move |entries, _cut, _ver| {
                if *fi_c.lock() {
                    return false; // Simulate interrupted snapshot install
                }
                let mut h = is_c.lock();
                h.clear();
                for ve in entries {
                    if ve.entry.op == HeadSyncOp::Add {
                        h.insert(ve.entry.head_vid);
                    } else {
                        h.remove(&ve.entry.head_vid);
                    }
                }
                true
            })),
            BTreeMap::from([(0, 3)]),
            None,
            true,
        )
        .unwrap();

    // H4a: Interrupted snapshot install keeps previous base intact (`{10, 20, 30}`) and leaves cursor at 3 (NOT 7)!
    reader_h46.reconcile_shard(0);
    assert_eq!(*installed_set.lock(), BTreeSet::from([10, 20, 30]));
    assert_eq!(reader_h46.load_cursor(0), 3);

    // H4b: Retry completes snapshot install to v7 (`{20, 30, 40, 50, 70}`) and advances cursor to 7!
    *fail_install.lock() = false;
    reader_h46.reconcile_shard(0);
    assert_eq!(*installed_set.lock(), BTreeSet::from([20, 30, 40, 50, 70]));
    assert_eq!(reader_h46.load_cursor(0), 7);

    // H6: Crash/failure inside `checkpoint_heads` returns false cleanly without corrupting state.
    let bad_ckpt: sptag::Core::SPANN::Distributed::HeadSyncInstallFn =
        Arc::new(|_e, _c, _v| false);
    assert!(!reader_h46.checkpoint_heads(&bad_ckpt));
    let good_ckpt: sptag::Core::SPANN::Distributed::HeadSyncInstallFn =
        Arc::new(|entries, cut, ver| !entries.is_empty() && cut.get(&0) == Some(&7) && ver == 0);
    assert!(reader_h46.checkpoint_heads(&good_ckpt));
    reader_h46.stop();
}

#[test]
fn test_membership_e1_through_e6_and_dispatch_s3_s4_fault_matrix() {
    use sptag::Core::SPANN::Distributed::{DispatchCoordinator, PeerNetwork};

    // E1–E6 Membership transfer fault boundaries
    let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(800),
        renew_interval: Duration::from_millis(100),
        guard_band: Duration::from_millis(150),
        max_write_rpc_deadline: Duration::from_millis(120),
    };
    let auth = Arc::new(MembershipLease::with_config(Arc::clone(&db), cfg));
    let ep_a = MembershipLease::format_endpoint("host-a", "19001");
    let ep_b = MembershipLease::format_endpoint("host-b", "19002");

    auth.bootstrap(std::slice::from_ref(&ep_a), 64).unwrap();
    let (r1, _) = auth.read().unwrap();
    let io_a = LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&auth), &r1, 1, 0).unwrap();

    // E1: Without an authoritative `authorize` transition, a dropped heartbeat / stale suspicion
    // does NOT revoke A's grant; A keeps renewing and writing cleanly.
    thread::sleep(Duration::from_millis(250));
    io_a.put(1, b"pre-cut-commit", Duration::from_secs(1)).unwrap();

    // E2: Authorize Epoch 2 (`[ep_b]`), then simulate control-plane crash BEFORE `wait_and_activate_epoch`.
    // Roster is persisted in staging (`active == false`, `epoch == 2`). B cannot bind yet!
    auth.authorize(1, std::slice::from_ref(&ep_b), 64).unwrap();
    let (r2_staged, _) = auth.read().unwrap();
    assert_eq!(r2_staged.epoch, 2);
    assert!(!r2_staged.active);
    assert!(
        LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&auth), &r2_staged, 1, 0).is_err(),
        "E2/E3: B must not bind to an unactivated staged roster while A's lease may still be active"
    );

    // E5: Calling `authorize` again for the same transition or recovering via a fresh control-plane
    // instance resolves from durable roster state; once A surrenders/expires, epoch 2 activates idempotently.
    io_a.shut_down();
    let recovered_auth = Arc::new(MembershipLease::with_config(Arc::clone(&db), cfg));
    recovered_auth
        .wait_and_activate_epoch(2, Instant::now() + Duration::from_secs(3))
        .unwrap();
    // Calling `wait_and_activate_epoch(2)` a second time (after lost commit reply) succeeds idempotently!
    recovered_auth
        .wait_and_activate_epoch(2, Instant::now() + Duration::from_secs(1))
        .unwrap();

    // E3: Pre-cut commit is preserved, and A's stale IO handle is fenced with KeyConflict.
    assert_eq!(
        io_a.put(1, b"zombie-overwrite", Duration::from_secs(1)),
        Err(ErrorCode::KeyConflict)
    );
    let (r2_active, _) = recovered_auth.read().unwrap();
    assert!(r2_active.active && r2_active.epoch == 2);
    let io_b =
        LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&recovered_auth), &r2_active, 1, 0)
            .unwrap();
    assert_eq!(
        io_b.get(1, Duration::from_secs(1)).unwrap().as_deref(),
        Some(b"pre-cut-commit".as_slice())
    );
    io_b.shut_down();

    // S3 & S4: Dropped DispatchResult timeout + retry, and mixed partial worker accounting
    use sptag::Socket::{ConnectionID, Packet, PacketHeader, PacketProcessStatus, PacketType, INVALID_CONNECTION_ID};
    struct MockPeerNet {
        reachable: Mutex<BTreeSet<i32>>,
        sent: Mutex<Vec<DispatchCommand>>,
    }
    impl PeerNetwork for MockPeerNet {
        fn get_peer_connection(&self, node_index: i32) -> ConnectionID {
            if self.reachable.lock().contains(&node_index) {
                node_index as ConnectionID
            } else {
                INVALID_CONNECTION_ID
            }
        }
        fn invalidate_peer_connection(&self, _node_index: i32) {}
        fn num_nodes(&self) -> i32 {
            4
        }
        fn local_node_index(&self) -> i32 {
            0
        }
        fn send_packet(
            &self,
            _conn_id: ConnectionID,
            pkt: Packet,
            callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
        ) {
            if let Some(cmd) = DispatchCommand::decode(&pkt.body) {
                self.sent.lock().push(cmd);
            }
            if let Some(cb) = callback {
                cb(true);
            }
        }
        fn send_server_packet(
            &self,
            _conn_id: ConnectionID,
            _pkt: Packet,
            callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
        ) {
            if let Some(cb) = callback {
                cb(true);
            }
        }
    }

    let make_res_pkt = |res: DispatchResult| -> Packet {
        let body = res.encode();
        Packet {
            header: PacketHeader::new(
                PacketType::DispatchResult,
                PacketProcessStatus::Ok,
                body.len() as u32,
                INVALID_CONNECTION_ID,
                0,
            ),
            body,
        }
    };

    let net = Arc::new(MockPeerNet {
        reachable: Mutex::new(BTreeSet::from([1, 2, 3])),
        sent: Mutex::new(Vec::new()),
    });
    let net_trait: Arc<dyn PeerNetwork> = Arc::clone(&net) as Arc<dyn PeerNetwork>;
    let coord = DispatchCoordinator::new();
    coord.set_network(Arc::downgrade(&net_trait));
    let members = BTreeSet::from([1, 2, 3]);

    // S3: Worker 2's completed reply is dropped -> request times out with `missing_nodes = {2}`;
    // retrying a new dispatch ID succeeds cleanly when all 3 replies arrive!
    let id1 = coord.broadcast_dispatch_command(DispatchCommandType::Search, 0, Some(&members));
    coord.handle_dispatch_result(
        1,
        make_res_pkt(DispatchResult {
            status: DispatchStatus::Success,
            dispatch_id: id1,
            round: 0,
            wall_time: 0.01,
            node_index: 1,
            error_code: 0,
        }),
    );
    coord.handle_dispatch_result(
        3,
        make_res_pkt(DispatchResult {
            status: DispatchStatus::Success,
            dispatch_id: id1,
            round: 0,
            wall_time: 0.01,
            node_index: 3,
            error_code: 0,
        }),
    );
    let sum1 = coord.wait_for_dispatch_result(id1, Duration::from_millis(80));
    assert!(!sum1.succeeded());
    assert_eq!(sum1.outcome(), "timeout");
    assert_eq!(sum1.wall_times.len(), 2);
    assert_eq!(sum1.missing_nodes, BTreeSet::from([2]));

    // Late arrival for expired `id1` does not pollute subsequent `id2` retry!
    coord.handle_dispatch_result(
        2,
        make_res_pkt(DispatchResult {
            status: DispatchStatus::Success,
            dispatch_id: id1,
            round: 0,
            wall_time: 0.02,
            node_index: 2,
            error_code: 0,
        }),
    );
    let id2 = coord.broadcast_dispatch_command(DispatchCommandType::Search, 0, Some(&members));
    for ni in [1, 2, 3] {
        coord.handle_dispatch_result(
            ni as u32,
            make_res_pkt(DispatchResult {
                status: DispatchStatus::Success,
                dispatch_id: id2,
                round: 0,
                wall_time: 0.005,
                node_index: ni,
                error_code: 0,
            }),
        );
    }
    let sum2 = coord.wait_for_dispatch_result(id2, Duration::from_millis(500));
    assert!(sum2.succeeded() && sum2.outcome() == "success" && sum2.wall_times.len() == 3);

    // S4: Mixed partial replies (node 1 succeeds, node 2 fails storage, node 3 unreachable)
    // counts `wall_times.len() == 1`, `worker_errors = {2: DiskIOFail}`, `unavailable_nodes = {3}`.
    net.reachable.lock().remove(&3);
    let id3 = coord.broadcast_dispatch_command(DispatchCommandType::Search, 1, Some(&members));
    coord.handle_dispatch_result(
        1,
        make_res_pkt(DispatchResult {
            status: DispatchStatus::Success,
            dispatch_id: id3,
            round: 1,
            wall_time: 0.01,
            node_index: 1,
            error_code: 0,
        }),
    );
    coord.handle_dispatch_result(
        2,
        make_res_pkt(DispatchResult {
            status: DispatchStatus::Failed,
            dispatch_id: id3,
            round: 1,
            wall_time: 0.01,
            node_index: 2,
            error_code: ErrorCode::DiskIOFail as i32,
        }),
    );
    let sum3 = coord.wait_for_dispatch_result(id3, Duration::from_millis(200));
    assert!(!sum3.succeeded());
    assert_eq!(sum3.wall_times.len(), 1);
    assert_eq!(sum3.worker_errors.get(&2), Some(&(ErrorCode::DiskIOFail as i32)));
    assert_eq!(sum3.unavailable_nodes, BTreeSet::from([3]));
}

#[test]
fn test_cross_epoch_wal_mixed_owner_cas_and_storage_gc() {
    use sptag::Core::SPANN::Distributed::{
        delete_insert_receipts, purge_insert_receipts_by_prefix,
    };

    let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());

    // 1. Cross-epoch scan (`epoch <= current_epoch`) + mixed-owner CAS partial stripping
    let wal_e2_w0 = BatchAppendWAL::new(Arc::clone(&db), 0, 2);
    let wal_e3_w1 = BatchAppendWAL::new(Arc::clone(&db), 1, 3);
    let wal_e4_future = BatchAppendWAL::new(Arc::clone(&db), 0, 4);

    let mixed_batch = BatchRemoteAppendRequest {
        items: vec![
            RemoteAppendRequest {
                head_id: 10,
                head_vec: Vec::new(),
                append_num: 1,
                append_posting: b"item10".to_vec(),
                layer: 0,
                fencing_token: 0,
                grant_epoch: 2,
            },
            RemoteAppendRequest {
                head_id: 20,
                head_vec: Vec::new(),
                append_num: 1,
                append_posting: b"item20".to_vec(),
                layer: 0,
                fencing_token: 0,
                grant_epoch: 2,
            },
        ],
    };
    let raw_mixed = mixed_batch.encode();
    assert!(wal_e2_w0.put(7, &raw_mixed));
    assert!(wal_e4_future.put(1, &raw_mixed)); // Future epoch 4 must NOT be scanned by epoch 3!

    let scanned = wal_e3_w1.scan_cluster_epoch().unwrap();
    assert_eq!(scanned.len(), 1);
    assert_eq!((scanned[0].0, scanned[0].1, scanned[0].2), (2, 0, 7));

    // Worker 1 strips `head_id == 10`, leaving `head_id == 20` via CAS:
    let remaining_for_w2 = BatchRemoteAppendRequest {
        items: vec![mixed_batch.items[1].clone()],
    }
    .encode();
    let cas = wal_e3_w1
        .cas_update_for_epoch_node(2, 0, 7, &raw_mixed, &remaining_for_w2)
        .unwrap();
    assert!(cas.swapped);

    // Worker 2 reads the shrunk WAL, applies `head_id == 20`, and deletes `(epoch=2, node=0, id=7)`:
    let scanned2 = wal_e3_w1.scan_cluster_epoch().unwrap();
    assert_eq!(scanned2.len(), 1);
    let decoded2 = BatchRemoteAppendRequest::decode(&scanned2[0].3).unwrap();
    assert_eq!(decoded2.items.len(), 1);
    assert_eq!(decoded2.items[0].head_id, 20);
    assert!(wal_e3_w1.delete_for_epoch_node(2, 0, 7));
    assert!(wal_e3_w1.scan_cluster_epoch().unwrap().is_empty());

    // 2. HeadSyncLog snapshot page sub-key pruning (`hs/s/0/<obs>/<bucket>/0`) + `compact_log_before`
    let hs = HeadSyncLog::new(Arc::clone(&db), 0, 5000);
    // Repeatedly update head 64 (bucket 0) 40 times (> SNAPSHOT_RETENTION_VERSIONS = 32)
    // so bucket 0's pages from v1..=v7 become unreferenced and MUST be pruned!
    for v in 1..=40u64 {
        let op = if v % 2 == 1 {
            HeadSyncOp::Add
        } else {
            HeadSyncOp::Delete
        };
        let mut b = vec![HeadSyncEntry {
            op,
            head_vid: 64,
            head_vector: if op == HeadSyncOp::Add {
                vec![v as u8; 8]
            } else {
                Vec::new()
            },
            layer: 0,
            shard: 0,
            event_id: format!("gc-evt-{v}"),
        }];
        assert_eq!(hs.append(0, &mut b), v);
    }
    // Version 1's manifest AND bucket-0 page (`hs/s/0/0000000000000001/0/0`) must both be deleted!
    assert!(db.get_str("hs/s/0/0000000000000001", Duration::from_secs(1)).unwrap().is_none());
    assert!(db
        .get_str("hs/s/0/0000000000000001/0/0", Duration::from_secs(1))
        .unwrap()
        .is_none());

    // Compact historical log entries `< 35` while preserving latest snapshot readability!
    let compacted = hs.compact_log_before(0, 35).unwrap();
    assert_eq!(compacted, 34);
    assert!(db.get_str("hs/e/0/0000000000000001", Duration::from_secs(1)).unwrap().is_none());
    assert!(db.get_str("hs/r/0/gc-evt-1", Duration::from_secs(1)).unwrap().is_none());
    assert!(db.get_str("hs/e/0/0000000000000023", Duration::from_secs(1)).unwrap().is_some()); // 0x23 == 35

    // 3. InsertIdentity receipt window GC (`purge_insert_receipts_by_prefix` & `delete_insert_receipts`)
    db.put_str("vm:0", &(9 as SizeType).to_le_bytes(), Duration::from_secs(1))
        .unwrap();
    let day1_keys = vec!["2026-12-05/a".to_string(), "2026-12-05/b".to_string()];
    let day2_keys = vec!["2026-12-06/c".to_string()];
    resolve_insert_vids(db.as_ref(), 10, 100, 2, Some(&day1_keys), b"12", 1, 1, 0).unwrap();
    resolve_insert_vids(db.as_ref(), 10, 100, 1, Some(&day2_keys), b"3", 1, 1, 0).unwrap();

    assert_eq!(
        purge_insert_receipts_by_prefix(db.as_ref(), "2026-12-05/", 1).unwrap(),
        2
    );
    assert!(db
        .get_str("insert/item/2026-12-05/a", Duration::from_secs(1))
        .unwrap()
        .is_none());
    assert!(db
        .get_str("insert/item/2026-12-06/c", Duration::from_secs(1))
        .unwrap()
        .is_some());
    assert_eq!(delete_insert_receipts(db.as_ref(), &day2_keys).unwrap(), 1);
    assert!(db
        .get_str("insert/item/2026-12-06/c", Duration::from_secs(1))
        .unwrap()
        .is_none());
}

#[test]
fn test_deterministic_fault_controller_and_fault_storage() {
    use sptag::Core::SPANN::Distributed::{
        FaultAction, FaultController, FaultRule, FaultStorage, FaultWaitResult,
    };

    let backing = Arc::new(MemoryKV::new());
    let ctrl = FaultController::new();
    let fstore = FaultStorage::new(backing.clone() as Arc<dyn KeyValueIO>, Arc::clone(&ctrl));
    let timeout = Duration::from_secs(1);

    // 1. One-shot `storage.put.before` fails without mutating backing store, then next Put succeeds
    ctrl.arm(FaultRule::one_shot(
        "storage.put.before",
        42,
        1,
        FaultAction::Fail,
    ));
    assert_eq!(
        fstore.put(42, b"v1", timeout).unwrap_err(),
        ErrorCode::DiskIOFail
    );
    assert!(backing.get(42, timeout).unwrap().is_none());
    fstore.put(42, b"v1", timeout).unwrap();
    assert_eq!(backing.get(42, timeout).unwrap().unwrap(), b"v1");

    // 2. `storage.put.after` commits to backing store AND returns `DiskIOFail` (lost-reply uncertainty!)
    ctrl.arm(FaultRule::one_shot(
        "storage.put.after",
        42,
        1,
        FaultAction::Fail,
    ));
    assert_eq!(
        fstore.put(42, b"v2", timeout).unwrap_err(),
        ErrorCode::DiskIOFail
    );
    assert_eq!(backing.get(42, timeout).unwrap().unwrap(), b"v2");

    // 3. `storage.multimerge.partial` commits first key only and returns `Fail`
    ctrl.arm(FaultRule::one_shot(
        "storage.multimerge.partial",
        -1,
        1,
        FaultAction::Fail,
    ));
    let mm_err = fstore
        .multi_merge(&[100, 101], &[b"a".to_vec(), b"b".to_vec()], timeout)
        .unwrap_err();
    assert_eq!(mm_err, ErrorCode::Fail);
    assert_eq!(backing.get(100, timeout).unwrap().unwrap(), b"a");
    assert!(backing.get(101, timeout).unwrap().is_none());

    // 4. Scoped `Pause` + `wait_for_paused_or_finished` + `resume` deterministic barrier
    let pause_handle = ctrl.arm_scoped(FaultRule::one_shot(
        "storage.cas-posting.before",
        42,
        1,
        FaultAction::Pause,
    ));
    let fstore_bg = Arc::clone(&fstore);
    let handle_bg = Arc::new(pause_handle);
    let h_thread = Arc::clone(&handle_bg);
    let worker_join = std::thread::spawn(move || {
        h_thread.track(|| {
            fstore_bg
                .compare_and_swap_posting(42, b"v3", false, b"v2", Duration::from_secs(2))
                .unwrap()
        })
    });

    assert_eq!(
        handle_bg.wait_for_paused_or_finished(Duration::from_secs(2)),
        FaultWaitResult::Paused
    );
    // While paused BEFORE CAS, concurrent owner modifies posting 42 (`v2 -> owner_b`):
    backing.put(42, b"owner_b", timeout).unwrap();
    // Resume paused thread -> Raft/CAS rejects stale `expected = v2` cleanly!
    handle_bg.resume();
    let cas_out = worker_join.join().unwrap();
    assert!(!cas_out.swapped);
    assert_eq!(cas_out.actual_value, b"owner_b");
    assert_eq!(backing.get(42, timeout).unwrap().unwrap(), b"owner_b");
}

#[test]
fn test_headsync_two_publishers_cannot_commit_each_others_events() {
    use sptag::Core::SPANN::Distributed::{global_faults, FaultAction, FaultRule, FaultWaitResult};
    let db = Arc::new(MemoryKV::new());
    let a = HeadSyncLog::new(db.clone(), 0, 500);
    let b = HeadSyncLog::new(db, 1, 500);
    let event = |head_vid| HeadSyncEntry {
        head_vid,
        head_vector: vec![1; 8],
        event_id: format!("event-{head_vid}"),
        ..Default::default()
    };
    let rule = |action| global_faults().arm_scoped(FaultRule::one_shot(
        "worker.headsync.before_version_cas", 0, 1, action,
    ));
    let pause = Arc::new(rule(FaultAction::Pause));
    let fail = rule(FaultAction::Fail);
    let task = pause.clone();
    let writer = thread::spawn(move || task.track(|| a.append(0, &mut [event(10)])));
    let hit = pause.wait_for_paused_or_finished(Duration::from_secs(3));
    let failed = fail.track(|| b.append(0, &mut [event(11)]));
    pause.resume();
    assert_eq!(writer.join().unwrap(), 1);
    assert_eq!(hit, FaultWaitResult::Paused);
    assert!(fail.triggered());
    assert_eq!(failed, 0);
    assert_eq!(b.read_since(0, 0, 1, 1).0[0].entry.head_vid, 10);
    assert!(b.published(0, event(10)));
    assert!(!b.published(0, event(11)));
    assert_eq!(b.append(0, &mut [event(11)]), 2);
}

#[test]
fn test_version_io_failure_preserves_posting_and_cold_restart_replays_retirement() {
    use sptag::Core::SPANN::Distributed::{FaultAction, FaultController, FaultRule, FaultStorage, WorkerNode};
    use sptag::Core::SPANN::{ExtraDynamicSearcher, ExtraWorkSpace, IExtraSearcher, Options, SharedIndexState, SpannParentOps};
    use sptag::Core::{create_mem_instance, DistCalcMethod, IndexAlgoType, QueryResult, Storage, VectorValueType};
    let mut opts = Options::default();
    opts.dim = 4;
    opts.value_type = VectorValueType::Float;
    opts.storage = Storage::TIKVIO;
    opts.distributed_version_map = true;
    opts.dist_calc_method = DistCalcMethod::L2;
    opts.async_merge_in_search = false;
    let parent = Arc::new(SharedIndexState::<f32>::new(opts.clone()));
    let top = create_mem_instance(IndexAlgoType::BKT, VectorValueType::Float).unwrap();
    let raw: Vec<u8> = (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect();
    top.build_index(&raw, 16, 4, false).unwrap();
    parent.set_top_index(Some(top));
    parent.replace_top_local_to_global_slots(&(0..16).collect::<Vec<_>>());
    let db = Arc::new(MemoryKV::new());
    let ctrl = FaultController::new();
    let ds = ExtraDynamicSearcher::<f32>::new(
        &mut opts, 0, parent.parent_handle(), Some(FaultStorage::new(db.clone(), ctrl.clone())),
    ).unwrap();
    ds.version_map().initialize(32, 1024, 10_000, None).unwrap();
    let mut posting = Vec::new();
    for id in [0 as SizeType, 17] {
        posting.extend(id.to_le_bytes());
        posting.push(ds.version_map().default_version());
        posting.extend([0u8; 16]);
    }
    let timeout = Duration::from_secs(2);
    db.put(0, &posting, timeout).unwrap();
    let search = || {
        let mut ws = parent.rent_extra_workspace();
        ws.posting_ids.push(0);
        let mut qr = QueryResult::new(&[0; 16], 2, false);
        ds.search_index(&mut ws, &mut qr, None, None, None, true)?;
        Ok::<_, ErrorCode>(qr.results.iter().map(|r| r.vid).collect::<Vec<_>>())
    };
    assert!(search().unwrap().contains(&17));
    ctrl.arm(FaultRule::persistent("storage.multiget-string.before", -1, FaultAction::Fail));
    assert_eq!(search(), Err(ErrorCode::DiskIOFail));
    ctrl.clear();
    ctrl.arm(FaultRule::one_shot("storage.get-string.before", -1, 3, FaultAction::Fail));
    assert_eq!(ds.split(&mut ExtraWorkSpace::default(), 0, true), Err(ErrorCode::DiskIOFail));
    assert!(ctrl.events().iter().any(|e| e.injected));
    assert_eq!(db.get(0, timeout).unwrap(), Some(posting));
    ctrl.clear();
    ctrl.arm(FaultRule::one_shot("storage.cas.before", -1, 1, FaultAction::Fail));
    assert_eq!(ds.delete_index(17), Err(ErrorCode::DiskIOFail));
    assert!(search().unwrap().contains(&17));
    ds.version_map().set_version(17, 1);
    assert!(!search().unwrap().contains(&17));
    // A closer stale copy must not consume the VID before the live payload.
    let mut versions = db.get(0, timeout).unwrap().unwrap();
    versions.extend((17 as SizeType).to_le_bytes());
    versions.push(1);
    versions.extend([1.0_f32; 4].iter().flat_map(|v| v.to_le_bytes()));
    db.put(0, &versions, timeout).unwrap();
    let mut ws = parent.rent_extra_workspace();
    ws.posting_ids.push(0);
    let mut qr = QueryResult::new(&[0; 16], 2, false);
    ds.search_index(&mut ws, &mut qr, None, None, None, true).unwrap();
    assert_eq!(qr.results.iter().find(|r| r.vid == 17).unwrap().dist, 4.0);
    let mut ws = parent.rent_extra_workspace();
    ws.posting_ids.push(0);
    let mut iterated = Vec::new();
    ds.search_index_iterative_scan(&mut ws, &qr, &mut iterated, true).unwrap();
    assert_eq!(iterated.iter().find(|r| r.vid == 17).unwrap().dist, 4.0);

    let log = HeadSyncLog::new(db.clone(), 0, 500);
    assert_eq!(log.append(0, &mut [HeadSyncEntry {
        op: HeadSyncOp::Delete, head_vid: 0, event_id: "retire".into(), ..Default::default()
    }]), 1);
    assert!(log.store_cursor(0, 1));
    let worker = WorkerNode::initialize(0, ("d".into(), "1000".into()),
        vec![("a".into(), "1111".into())], vec!["mock".into()], 64).unwrap();
    worker.set_authority(Arc::new(MembershipLease::new(db)));
    assert!(parent.loaded_head_cut().is_empty());
    ds.set_worker(Some(worker.clone())).unwrap();
    assert!(!parent.contain_sample_in_layer(0, 1));
    ds.set_worker(None).unwrap();
    worker.shutdown();
}

#[test]
fn test_monotonic_metadata_and_sequential_headsync() {
    use sptag::Core::Common::TikvVersionMap;
    use sptag::Core::IVersionMap;

    let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
    let timeout = Duration::from_secs(1);

    // (a) `TikvVersionMap` monotonic `vc:0` CAS: lagging worker with smaller local count MUST NOT roll `vc:0` backward!
    let vm_fast = TikvVersionMap::new(Arc::clone(&db), 0);
    let vm_lagging = TikvVersionMap::new(Arc::clone(&db), 0);
    vm_lagging.initialize(100, 1024, 10_000, None).unwrap();
    vm_fast.initialize(100, 1024, 10_000, None).unwrap();
    vm_fast.advance_count_to(500).unwrap();
    // Lagging worker flushes its stale `count = 120`:
    vm_lagging.add_batch(20, false).unwrap();
    vm_lagging.save_to_file(std::path::Path::new("")).unwrap();
    let raw_vc = db.get_str("vc:0", timeout).unwrap().unwrap();
    let persisted_vc = SizeType::from_le_bytes(raw_vc.try_into().unwrap());
    assert_eq!(
        persisted_vc, 500,
        "Lagging worker save_metadata rolled vc:0 backward!"
    );

    // (b) `HeadSyncLog::append` write-once + monotonic `hs/v/0` CAS under concurrent/paused writers:
    let hs_a = HeadSyncLog::new(Arc::clone(&db), 0, 5000);
    let hs_b = HeadSyncLog::new(Arc::clone(&db), 1, 5000);
    let mut e1 = vec![HeadSyncEntry {
        op: HeadSyncOp::Add,
        head_vid: 10,
        head_vector: vec![1u8; 8],
        layer: 0,
        shard: 0,
        event_id: "evt-a-1".to_string(),
    }];
    let mut e2 = vec![HeadSyncEntry {
        op: HeadSyncOp::Add,
        head_vid: 11,
        head_vector: vec![2u8; 8],
        layer: 0,
        shard: 0,
        event_id: "evt-b-1".to_string(),
    }];
    let v1 = hs_a.append(0, &mut e1);
    let v2 = hs_b.append(0, &mut e2);
    assert_eq!(v1, 1);
    assert_eq!(v2, 2);
    assert_eq!(hs_a.get_latest_version(0), 2);
    let (replayed, gap) = hs_a.read_since(0, 0, 2, 16);
    assert!(!gap);
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0].entry.head_vid, 10);
    assert_eq!(replayed[1].entry.head_vid, 11);
}

#[test]
fn test_empty_slots_endpoint_validation_and_unallocated_vid_delete_cas() {
    use sptag::Core::Common::TikvVersionMap;
    use sptag::Core::SPANN::Distributed::DispatcherNode;
    use sptag::Core::{IVersionMap, VERSION_DELETED, VERSION_UNINIT};
    use sptag::DistributedCluster::cluster_daemon::{
        run_with_stop_signal, DistributedCli, LeaseAction, SubCommand,
    };
    use std::sync::Barrier;

    // 1. Empty / placeholder slot encoding and validation (`0::` must never become an active ring node).
    assert_eq!(MembershipLease::format_endpoint("", ""), "");
    assert_eq!(MembershipLease::format_endpoint("127.0.0.1", ""), "");
    assert_eq!(MembershipLease::format_endpoint("", "9001"), "");
    assert!(MembershipLease::parse_endpoint("0::").is_none());
    assert!(!MembershipLease::valid_slots(
        &[MembershipLease::format_endpoint("127.0.0.1", "9001"), "0::".to_string()],
        64
    ));
    let placeholder_slots = [
        MembershipLease::format_endpoint("127.0.0.1", "9001"),
        String::new(),
    ];
    assert!(MembershipLease::valid_slots(&placeholder_slots, 64));

    let db: Arc<dyn KeyValueIO> = Arc::new(MemoryKV::new());
    let auth = MembershipLease::new(Arc::clone(&db));
    auth.bootstrap(&placeholder_slots, 64).unwrap();
    let (roster, _) = auth.read().unwrap();
    assert_eq!(roster.slots, placeholder_slots);
    let ring = MembershipLease::build_ring(&roster);
    assert_eq!(ring.node_count(), 1);
    assert!(ring.has_node(1) && !ring.has_node(2));

    let disp = DispatcherNode::initialize(
        ("127.0.0.1".to_string(), "0".to_string()),
        vec![
            ("127.0.0.1".to_string(), "19001".to_string()),
            (String::new(), String::new()),
        ],
        64,
    )
    .unwrap();
    assert_eq!(disp.hash_ring().node_count(), 1);
    assert!(disp.hash_ring().has_node(1) && !disp.hash_ring().has_node(2));

    // Reject empty mandatory endpoints on CLI.
    assert!(run_with_stop_signal(
        DistributedCli {
            command: SubCommand::Lease {
                pd: "127.0.0.1:1".to_string(),
                prefix: "unused".to_string(),
                lease_ttl_ms: 1000,
                guard_band_ms: 100,
                action: LeaseAction::Bootstrap {
                    slots: ",".to_string(),
                    vnodes: 64,
                },
            },
        },
        None,
    )
    .is_err());

    // 2. Unallocated / gap dynamic VIDs (< vc:0) must fail delete with false (404) without writing tombstones,
    //    and concurrent deletes on a materialized VID must admit at most one winner via CAS.
    let vm = Arc::new(TikvVersionMap::new(Arc::clone(&db), 0));
    vm.initialize(100, 1024, 10_000, None).unwrap();
    vm.advance_count_to(110).unwrap();
    vm.set_version(102, VERSION_UNINIT);
    vm.set_version(105, VERSION_UNINIT);

    // 101 is < vc:0 (110) but was never materialized:
    assert!(vm.deleted(101));
    assert_eq!(vm.get_version(101), VERSION_DELETED);
    assert!(!vm.delete(101));
    assert_eq!(
        db.get_str(&vm.version_key(101), Duration::from_secs(1)).unwrap(),
        None,
        "failed delete on unallocated gap VID must not materialize a tombstone"
    );
    let contained = vm.get_contained_ids().unwrap();
    assert_eq!(contained.len(), 102);
    assert!(!contained.contains(&101) && contained.contains(&102) && contained.contains(&105));

    // Delayed retry materializing 101 still succeeds cleanly:
    vm.set_version(101, VERSION_UNINIT);
    assert!(!vm.deleted(101));

    // 8 threads racing `delete(102)` concurrently -> exactly ONE thread returns `true`!
    let threads = 8usize;
    let bar = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let vm_c = Arc::clone(&vm);
        let b = Arc::clone(&bar);
        handles.push(thread::spawn(move || {
            b.wait();
            vm_c.delete(102)
        }));
    }
    let winners = handles
        .into_iter()
        .map(|h| h.join().unwrap())
        .filter(|&ok| ok)
        .count();
    assert_eq!(winners, 1, "concurrent delete CAS must produce exactly 1 winner");
    assert!(vm.deleted(102));
}

#[test]
fn test_coalesced_vm_reservation_and_batched_fenced_multi_merge() {
    use sptag::Core::SPANN::Distributed::{
        resolve_insert_vids_with_coalescer, FaultAction, FaultController, FaultRule, FaultStorage,
        FaultWaitResult, VmReservationCoalescer,
    };
    use std::sync::Barrier;

    // 1. 16 concurrent threads reserving 3 VIDs each through `VmReservationCoalescer`:
    //    when 1st leader holds a slow `vm:0` CAS, followers coalesce into <= 3 `vm:0` CAS calls total,
    //    and all 48 allocated VIDs form a contiguous bijection `[100..148)`!
    struct SlowVmKV {
        inner: MemoryKV,
        vm_cas_calls: AtomicUsize,
    }
    impl KeyValueIO for SlowVmKV {
        fn shut_down(&self) {
            self.inner.shut_down();
        }
        fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
            self.inner.get_str(key, timeout)
        }
        fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
            self.inner.get(key, timeout)
        }
        fn multi_get(
            &self,
            keys: &[SizeType],
            timeout: Duration,
        ) -> SptagResult<Vec<Option<Vec<u8>>>> {
            self.inner.multi_get(keys, timeout)
        }
        fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
            self.inner.put_str(key, value, timeout)
        }
        fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
            self.inner.put(key, value, timeout)
        }
        fn compare_and_swap(
            &self,
            key: &str,
            value: &[u8],
            previous_not_exist: bool,
            previous_value: &[u8],
            timeout: Duration,
        ) -> SptagResult<CasResult> {
            if key == "vm:0" {
                self.vm_cas_calls.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(8));
            }
            self.inner
                .compare_and_swap(key, value, previous_not_exist, previous_value, timeout)
        }
        fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
            self.inner.merge(key, value, timeout)
        }
        fn delete(&self, key: SizeType) -> SptagResult<()> {
            self.inner.delete(key)
        }
    }

    let slow_kv = Arc::new(SlowVmKV {
        inner: MemoryKV::new(),
        vm_cas_calls: AtomicUsize::new(0),
    });
    slow_kv
        .put_str("vm:0", &(99 as SizeType).to_le_bytes(), Duration::from_secs(1))
        .unwrap();
    let coalescer = Arc::new(VmReservationCoalescer::new());
    let threads = 16usize;
    let bar = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let kv = Arc::clone(&slow_kv);
        let coal = Arc::clone(&coalescer);
        let b = Arc::clone(&bar);
        handles.push(thread::spawn(move || {
            let ks: Vec<String> = (0..3).map(|j| format!("c:{t}:{j}")).collect();
            let payload = [t as u8, (t + 1) as u8, (t + 2) as u8];
            b.wait();
            resolve_insert_vids_with_coalescer(
                kv.as_ref(),
                100,
                10_000,
                3,
                Some(&ks),
                &payload,
                1,
                1,
                0,
                Some(coal.as_ref()),
            )
            .unwrap()
            .0
        }));
    }
    let mut all_vids = BTreeSet::new();
    for h in handles {
        all_vids.extend(h.join().unwrap());
    }
    assert_eq!(all_vids, (100..148).collect::<BTreeSet<SizeType>>());
    let cas_cnt = slow_kv.vm_cas_calls.load(Ordering::Relaxed);
    assert!(
        cas_cnt <= 4,
        "expected coalesced vm:0 CAS count <= 4 across 16 concurrent callers, got {cas_cnt}"
    );

    // 2. Batched `LeaseGuardedPostingIO::multi_merge_dedup` deduplicates in a single pass AND
    //    fences multi-key pending tickets across epoch handover!
    let storage = Arc::new(MemoryKV::new());
    let ctrl = FaultController::new();
    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(500),
        guard_band: Duration::from_millis(60),
        renew_interval: Duration::from_millis(100),
        max_write_rpc_deadline: Duration::from_millis(200),
    };
    let auth = Arc::new(MembershipLease::with_config(storage.clone(), cfg));
    let slots = [MembershipLease::format_endpoint("batch-owner", "19000")];
    auth.bootstrap(&slots, 64).unwrap();
    let timeout = Duration::from_secs(4);
    storage.put(10, b"rec0rec1", timeout).unwrap();
    storage.put(11, b"recA", timeout).unwrap();

    let old_io = Arc::new(
        LeaseGuardedPostingIO::new(
            FaultStorage::new(storage.clone(), ctrl.clone()),
            auth.clone(),
            &auth.read().unwrap().0,
            1,
            0,
        )
        .unwrap(),
    );

    // `rec1` is already present in 10 -> deduplicated to `rec0rec1rec2` (12B), 11 -> `recArecB` (8B)
    let sizes = old_io
        .multi_merge_dedup(
            &[10, 11],
            &[b"rec1rec2".to_vec(), b"recB".to_vec()],
            4,
            timeout,
        )
        .unwrap();
    assert_eq!(sizes, vec![12, 8]);
    assert_eq!(old_io.get(10, timeout).unwrap().unwrap(), b"rec0rec1rec2");
    assert_eq!(old_io.get(11, timeout).unwrap().unwrap(), b"recArecB");
    // Replaying identical batch is a pure no-op!
    assert_eq!(
        old_io
            .multi_merge_dedup(
                &[10, 11],
                &[b"rec1rec2".to_vec(), b"recB".to_vec()],
                4,
                timeout,
            )
            .unwrap(),
        vec![12, 8]
    );

    // Pause multi-key batch before posting CAS on second key `11` during epoch handover:
    // multi-line ticket must rotate BOTH keys 10 and 11, fencing the paused writer!
    let barrier = Arc::new(ctrl.arm_scoped(FaultRule::one_shot(
        "storage.cas-posting.before",
        11,
        1,
        FaultAction::Pause,
    )));
    let writer = Arc::clone(&old_io);
    let b_ref = Arc::clone(&barrier);
    let task = thread::spawn(move || {
        b_ref.track(|| {
            writer.multi_merge_dedup(
                &[10, 11],
                &[b"recZ".to_vec(), b"recW".to_vec()],
                4,
                timeout,
            )
        })
    });
    assert_eq!(
        barrier.wait_for_paused_or_finished(timeout),
        FaultWaitResult::Paused
    );
    auth.authorize(1, &slots, 128).unwrap();
    auth.wait_and_activate_epoch(2, Instant::now() + timeout)
        .unwrap();
    barrier.resume();
    assert_eq!(task.join().unwrap(), Err(ErrorCode::KeyConflict));
    let new_io =
        LeaseGuardedPostingIO::new(storage, auth.clone(), &auth.read().unwrap().0, 1, 0).unwrap();
    // Key 10 committed before pause on 11, key 11's late CAS was rejected by rotated generation!
    assert_eq!(new_io.get(10, timeout).unwrap().unwrap(), b"rec0rec1rec2recZ");
    assert_eq!(new_io.get(11, timeout).unwrap().unwrap(), b"recArecB");
}

#[test]
fn test_concurrent_fenced_read_postings_and_rejoin_metadata_sync() {
    use sptag::Core::Common::TikvVersionMap;
    use sptag::Core::IVersionMap;

    let storage = Arc::new(MemoryKV::new());
    let auth = Arc::new(MembershipLease::new(storage.clone()));
    let slots = [MembershipLease::format_endpoint("read-owner", "19010")];
    auth.bootstrap(&slots, 64).unwrap();
    let timeout = Duration::from_secs(4);

    // Key 20 = COLD, Key 21 = LIVE, Key 22 = RETIRED, Key 23 = missing
    storage.put(20, b"cold20", timeout).unwrap();
    storage.put(21, b"cold21", timeout).unwrap();
    storage.put(22, b"cold22", timeout).unwrap();

    let io = LeaseGuardedPostingIO::new(
        storage.clone(),
        auth.clone(),
        &auth.read().unwrap().0,
        1,
        0,
    )
    .unwrap();
    io.merge(21, b"_live", timeout).unwrap();
    io.delete(22).unwrap();

    let batch = io.multi_get(&[20, 21, 22, 23], timeout).unwrap();
    assert_eq!(batch[0].as_deref(), Some(&b"cold20"[..]));
    assert_eq!(batch[1].as_deref(), Some(&b"cold21_live"[..]));
    assert_eq!(batch[2], None);
    assert_eq!(batch[3], None);

    // Rejoining worker metadata sync: when peer worker advances `vc:0`/`vm:0` while a worker is
    // out of the active ring, `load_metadata_from_tikv` refreshes local watermarks accurately.
    let vm_writer = TikvVersionMap::new(storage.clone(), 0);
    vm_writer.initialize(100, 1024, 10_000, None).unwrap();
    let vm_rejoiner = TikvVersionMap::new(storage.clone(), 0);
    vm_rejoiner.load_metadata_from_tikv().unwrap();
    assert_eq!(vm_rejoiner.count(), 100);

    vm_writer.advance_count_to(250).unwrap();
    assert_eq!(vm_rejoiner.count(), 100);
    vm_rejoiner.load_metadata_from_tikv().unwrap();
    assert_eq!(vm_rejoiner.count(), 250);
    assert!(vm_rejoiner.max_vid() >= 249);
}

#[test]
fn test_unified_sharded_fenced_postings_and_sharded_version_map() {
    use sptag::Core::Common::TikvVersionMap;
    use sptag::Core::SPANN::Distributed::{
        encode_fenced_live_posting, fenced_posting_sharded_key, unified_posting_mode_key,
        FaultAction, FaultController, FaultRule, FaultStorage, FaultWaitResult,
        UNIFIED_SHARDED_V1,
    };
    use sptag::Core::{IVersionMap, VERSION_DELETED, VERSION_UNINIT};

    let storage = Arc::new(MemoryKV::new());
    let ctrl = FaultController::new();
    let timeout = Duration::from_secs(4);

    // Enable unified sharded mode for layer 0 and pre-populate initial fenced LIVE postings.
    storage
        .put_str(&unified_posting_mode_key(0), UNIFIED_SHARDED_V1, timeout)
        .unwrap();
    storage
        .put_str(
            &fenced_posting_sharded_key(0, 100),
            &encode_fenced_live_posting(b"p100_a"),
            timeout,
        )
        .unwrap();
    storage
        .put_str(
            &fenced_posting_sharded_key(0, 101),
            &encode_fenced_live_posting(b"p101_a"),
            timeout,
        )
        .unwrap();

    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(500),
        guard_band: Duration::from_millis(60),
        renew_interval: Duration::from_millis(100),
        max_write_rpc_deadline: Duration::from_millis(200),
    };
    let auth = Arc::new(MembershipLease::with_config(storage.clone(), cfg));
    let slots = [MembershipLease::format_endpoint("unified-owner", "19020")];
    auth.bootstrap(&slots, 64).unwrap();

    // Arm persistent failures on integer cold `backing` reads (`get` / `multiget`) to prove
    // unified mode executes ZERO dual-key cold fallback reads on reads, appends, or new heads!
    ctrl.arm(FaultRule::persistent("storage.get.before", -1, FaultAction::Fail));
    ctrl.arm(FaultRule::persistent(
        "storage.multiget.before",
        -1,
        FaultAction::Fail,
    ));

    let fstore = FaultStorage::new(storage.clone(), ctrl.clone());
    let old_io = Arc::new(
        LeaseGuardedPostingIO::new(fstore.clone(), auth.clone(), &auth.read().unwrap().0, 1, 0)
            .unwrap(),
    );

    let mut bufs = Vec::new();
    let mut lens = Vec::new();
    let mut seen = Vec::new();
    old_io
        .multi_get_streaming(&[100, 101, 102], &mut bufs, &mut lens, timeout, &mut |i, b| {
            seen.push((i, b.to_vec()));
        })
        .unwrap();
    assert_eq!(lens, vec![Some(6), Some(6), None]);
    assert_eq!(seen, vec![(0, b"p100_a".to_vec()), (1, b"p101_a".to_vec())]);

    // Append to existing sharded key 100 AND brand-new head 102 without touching `backing.get`!
    let sizes = old_io
        .multi_merge_dedup(
            &[100, 102],
            &[b"p100_ap100_b".to_vec(), b"p102_a".to_vec()],
            6,
            timeout,
        )
        .unwrap();
    assert_eq!(sizes, vec![12, 6]);
    assert_eq!(old_io.get(100, timeout).unwrap().unwrap(), b"p100_ap100_b");
    assert_eq!(old_io.get(102, timeout).unwrap().unwrap(), b"p102_a");

    // Verify `fence_pending` rotates sharded `s/<hex>/p/0/<head>` keys across epoch handover!
    let pause = Arc::new(ctrl.arm_scoped(FaultRule::one_shot(
        "storage.cas-posting.before",
        101,
        1,
        FaultAction::Pause,
    )));
    let w_io = Arc::clone(&old_io);
    let p_ref = Arc::clone(&pause);
    let writer = thread::spawn(move || p_ref.track(|| w_io.merge(101, b"p101_z", timeout)));
    assert_eq!(
        pause.wait_for_paused_or_finished(timeout),
        FaultWaitResult::Paused
    );
    auth.authorize(1, &slots, 128).unwrap();
    auth.wait_and_activate_epoch(2, Instant::now() + timeout)
        .unwrap();
    pause.resume();
    assert_eq!(writer.join().unwrap(), Err(ErrorCode::KeyConflict));

    let new_io =
        LeaseGuardedPostingIO::new(fstore, auth.clone(), &auth.read().unwrap().0, 1, 0).unwrap();
    assert_eq!(new_io.get(101, timeout).unwrap().unwrap(), b"p101_a");

    // Verify hash-sharded `TikvVersionMap` preserves `v:0:` substring & full CAS semantics.
    let svm = TikvVersionMap::with_sharding(storage.clone(), 0, true);
    let k5 = svm.version_key(5);
    assert!(k5.starts_with("s/") && k5.contains("/v:0:0000000005"), "key={k5}");
    svm.initialize(50, 1024, 1024, None).unwrap();
    svm.advance_count_to(53).unwrap();
    let vers = svm.batch_get_versions(&[0, 49, 50, 51], sptag::Core::VersionReadPolicy::UseCache);
    assert_eq!(
        vers,
        vec![VERSION_UNINIT, VERSION_UNINIT, VERSION_DELETED, VERSION_DELETED]
    );
    assert!(svm.delete(10));
    assert!(!svm.delete(10));
    assert!(!svm.delete(51));
}

#[test]
fn test_thousand_node_roster_ring_and_headsync_batch_scale() {
    let db = Arc::new(MemoryKV::new());
    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(200),
        guard_band: Duration::from_millis(40),
        renew_interval: Duration::from_millis(50),
        max_write_rpc_deadline: Duration::from_millis(100),
    };
    let auth = Arc::new(MembershipLease::with_config(db.clone(), cfg));

    // 1. 1,024-node roster bootstrap, ring parity (`from_nodes` vs `add_node`), and batched handover.
    let slots_1024: Vec<String> = (1..=1024)
        .map(|i| MembershipLease::format_endpoint(&format!("10.0.{}.{}", i / 256, i % 256), "28804"))
        .collect();
    assert!(MembershipLease::valid_slots(&slots_1024, 64));
    auth.bootstrap(&slots_1024, 64).unwrap();
    let (r1, _) = auth.read().unwrap();
    assert_eq!(r1.slots.len(), 1024);

    let fast_ring = MembershipLease::build_ring(&r1);
    assert_eq!(fast_ring.node_count(), 1024);

    // Verify `from_nodes` produces identical owners to incremental `add_node` + `remove_node`.
    let mut inc_ring = ConsistentHashRing::new(64);
    for n in 1..=32 {
        inc_ring.add_node(n);
    }
    let batch_ring = ConsistentHashRing::from_nodes(64, 1..=32);
    for hid in 0..2000 {
        assert_eq!(inc_ring.get_owner(hid), batch_ring.get_owner(hid));
    }
    inc_ring.remove_node(17);
    let batch_minus = ConsistentHashRing::from_nodes(64, (1..=32).filter(|&x| x != 17));
    for hid in 0..2000 {
        assert_eq!(inc_ring.get_owner(hid), batch_minus.get_owner(hid));
    }

    // Surrender 1,020 slots and leave 4 missing to expire via batched `read_slot_leases_batch` handover!
    for slot in 1..=1020u32 {
        auth.surrender_slot_lease(1, slot, &slots_1024[(slot - 1) as usize])
            .unwrap();
    }
    let mut slots_1025 = slots_1024.clone();
    slots_1025.push(MembershipLease::format_endpoint("10.0.9.1", "28804"));
    auth.authorize(1, &slots_1025, 64).unwrap();
    auth.wait_and_activate_epoch(2, Instant::now() + Duration::from_secs(3))
        .unwrap();
    let (r2, _) = auth.read().unwrap();
    assert!(r2.active && r2.epoch == 2 && r2.slots.len() == 1025);
    assert_eq!(
        auth.read_slot_leases_batch(1, &[1, 512, 1024]).unwrap().len(),
        3
    );

    // 2. 1,024-shard `HeadSyncLog::read_base_cut` and `catch_up` via batched `multi_get_str`.
    let hs = HeadSyncLog::new(db.clone(), 0, 500);
    let mut evt = vec![HeadSyncEntry {
        op: HeadSyncOp::Add,
        head_vid: 42,
        head_vector: vec![7u8; 16],
        layer: 0,
        shard: 777,
        event_id: "scale1k-evt-1".to_string(),
    }];
    assert_eq!(hs.append(777, &mut evt), 1);
    let (cut, entries) = hs.read_base_cut(1024).unwrap();
    assert_eq!(cut.len(), 1024);
    assert_eq!(cut.get(&777), Some(&1));
    assert_eq!(cut.get(&0), Some(&0));
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].entry.head_vid, 42);
}

#[test]
fn test_sharded_epoch_fence_block_vid_reservation_and_binary_wire() {
    use sptag::Core::Common::TikvVersionMap;
    use sptag::Core::SPANN::Distributed::{
        resolve_insert_vids_with_coalescer, VmReservationCoalescer,
    };
    use sptag::Core::IVersionMap;
    use sptag::DistributedCluster::{
        decode_bin_insert_request, decode_bin_insert_response, decode_bin_search_request,
        decode_bin_search_response, encode_bin_insert_request, encode_bin_insert_response,
        encode_bin_search_request, encode_bin_search_response,
    };

    // 1. Sharded 8-byte `epoch_fence` avoids 35KB+ `roster` reads on steady-state writes & renewals!
    struct RosterReadCounterKV {
        inner: MemoryKV,
        roster_reads: AtomicUsize,
        vm_cas_calls: AtomicUsize,
        v_get_calls: AtomicUsize,
    }
    impl KeyValueIO for RosterReadCounterKV {
        fn shut_down(&self) {
            self.inner.shut_down();
        }
        fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
            if key == MembershipLease::roster_key() {
                self.roster_reads.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.get_str(key, timeout)
        }
        fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
            self.inner.get(key, timeout)
        }
        fn multi_get(
            &self,
            keys: &[SizeType],
            timeout: Duration,
        ) -> SptagResult<Vec<Option<Vec<u8>>>> {
            self.inner.multi_get(keys, timeout)
        }
        fn multi_get_str(
            &self,
            keys: &[String],
            timeout: Duration,
        ) -> SptagResult<Vec<Option<Vec<u8>>>> {
            if keys.iter().any(|k| k.contains("v:0:")) {
                self.v_get_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.multi_get_str(keys, timeout)
        }
        fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
            self.inner.put_str(key, value, timeout)
        }
        fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
            self.inner.put(key, value, timeout)
        }
        fn multi_put(
            &self,
            keys: &[SizeType],
            values: &[Vec<u8>],
            timeout: Duration,
        ) -> SptagResult<()> {
            self.inner.multi_put(keys, values, timeout)
        }
        fn multi_put_str(
            &self,
            keys: &[String],
            values: &[Vec<u8>],
            timeout: Duration,
        ) -> SptagResult<Vec<bool>> {
            self.inner.multi_put_str(keys, values, timeout)
        }
        fn compare_and_swap(
            &self,
            key: &str,
            value: &[u8],
            previous_not_exist: bool,
            previous_value: &[u8],
            timeout: Duration,
        ) -> SptagResult<CasResult> {
            if key == "vm:0" {
                self.vm_cas_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner
                .compare_and_swap(key, value, previous_not_exist, previous_value, timeout)
        }
        fn multi_compare_and_swap(
            &self,
            keys: &[String],
            values: &[Vec<u8>],
            previous_not_exist: &[bool],
            previous_values: &[Vec<u8>],
            timeout: Duration,
        ) -> SptagResult<Vec<CasResult>> {
            self.inner.multi_compare_and_swap(
                keys,
                values,
                previous_not_exist,
                previous_values,
                timeout,
            )
        }
        fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
            self.inner.merge(key, value, timeout)
        }
        fn delete(&self, key: SizeType) -> SptagResult<()> {
            self.inner.delete(key)
        }
        fn delete_str(&self, key: &str, timeout: Duration) -> SptagResult<()> {
            self.inner.delete_str(key, timeout)
        }
        fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
            self.inner.multi_delete_str(keys, timeout)
        }
        fn scan_prefix(
            &self,
            prefix: &str,
            limit: usize,
            timeout: Duration,
        ) -> SptagResult<Vec<(String, Vec<u8>)>> {
            self.inner.scan_prefix(prefix, limit, timeout)
        }
    }

    let kv = Arc::new(RosterReadCounterKV {
        inner: MemoryKV::new(),
        roster_reads: AtomicUsize::new(0),
        vm_cas_calls: AtomicUsize::new(0),
        v_get_calls: AtomicUsize::new(0),
    });
    let db: Arc<dyn KeyValueIO> = kv.clone();
    let cfg = MembershipLeaseConfig {
        lease_ttl: Duration::from_millis(600),
        renew_interval: Duration::from_millis(80),
        guard_band: Duration::from_millis(80),
        max_write_rpc_deadline: Duration::from_millis(200),
    };
    let auth = Arc::new(MembershipLease::with_config(Arc::clone(&db), cfg));
    let ep1 = MembershipLease::format_endpoint("node-1", "19000");
    auth.bootstrap(std::slice::from_ref(&ep1), 64).unwrap();
    let (r1, _) = auth.read().unwrap();
    let io = LeaseGuardedPostingIO::new(Arc::clone(&db), Arc::clone(&auth), &r1, 1, 0).unwrap();

    let reads_before = kv.roster_reads.load(Ordering::Relaxed);
    for round in 0..8u8 {
        io.multi_merge_dedup(&[5, 6], &[vec![round; 4], vec![round + 10; 4]], 4, Duration::from_secs(1))
            .unwrap();
    }
    thread::sleep(Duration::from_millis(180)); // covers >= 2 background renewals + async ticket flush
    assert_eq!(
        kv.roster_reads.load(Ordering::Relaxed),
        reads_before,
        "steady-state writes and renewals must use 8-byte sharded epoch_fence with ZERO full roster reads!"
    );
    assert!(
        db.scan_prefix("membership/v2/pending/1/", 0, Duration::from_secs(1))
            .unwrap()
            .is_empty(),
        "async retired-ticket reaper must batch-clean committed pending tickets!"
    );
    io.shut_down();

    // 2. Block VID reservation (`min_block_size = 256`) serves 20 sequential batches in 1 `vm:0` CAS,
    //    and `TikvVersionMap::ensure_insert_versions` skips `multi_get_str` on dynamic VIDs!
    let vm = TikvVersionMap::with_sharding(Arc::clone(&db), 0, true);
    vm.initialize(100, 1024, 1024, None).unwrap();
    let block_coal = VmReservationCoalescer::with_block_size(256);
    kv.vm_cas_calls.store(0, Ordering::Relaxed);
    kv.v_get_calls.store(0, Ordering::Relaxed);

    let mut allocated = Vec::new();
    for b in 0..20 {
        let payload = [b as u8; 8];
        let (vids, last) = resolve_insert_vids_with_coalescer(
            db.as_ref(),
            100,
            10_000,
            8,
            None,
            &payload,
            1,
            1,
            0,
            Some(&block_coal),
        )
        .unwrap();
        if let Some(l) = last {
            vm.observe_max_vid(l);
        }
        vm.advance_count_to(*vids.iter().max().unwrap() + 1).unwrap();
        let vers = vm.ensure_insert_versions(&vids, 0xff, false).unwrap();
        assert_eq!(vers.len(), 8);
        allocated.extend(vids);
    }
    assert_eq!(allocated, (100..260).collect::<Vec<SizeType>>());
    assert_eq!(
        kv.vm_cas_calls.load(Ordering::Relaxed),
        1,
        "20 batches (160 VIDs) inside 256-VID block must perform only 1 vm:0 CAS!"
    );
    assert_eq!(
        kv.v_get_calls.load(Ordering::Relaxed),
        0,
        "dynamic VID ensure_insert_versions must use 1-RTT CAS with 0 pre-read multi_get_str calls!"
    );

    // 3. Binary wire protocol (`SPBS`/`SPBR`/`SPBI`/`SPBO`) round-trip & unaligned decode safety.
    let sreq_bytes = encode_bin_search_request(&[1.25, -2.5, 3.75, 0.0], 10, Some(2), true, Some(500));
    let mut unaligned_sreq = vec![0xAA];
    unaligned_sreq.extend_from_slice(&sreq_bytes);
    let parsed_sreq = decode_bin_search_request(&unaligned_sreq[1..]).unwrap();
    assert_eq!(parsed_sreq.query, vec![1.25, -2.5, 3.75, 0.0]);
    assert_eq!(parsed_sreq.k, 10);
    assert_eq!(parsed_sreq.target_worker, Some(2));
    assert!(parsed_sreq.allow_failover);
    assert_eq!(parsed_sreq.timeout_ms, Some(500));

    let sresp_bytes = encode_bin_search_response(1, 3, 2, true, &[(42, 0.125), (99, 0.5)]);
    let parsed_sresp = decode_bin_search_response(&sresp_bytes).unwrap();
    assert_eq!(parsed_sresp.worker, 1);
    assert_eq!(parsed_sresp.epoch, 3);
    assert_eq!(parsed_sresp.routed_worker, 2);
    assert!(parsed_sresp.failover);
    assert_eq!(parsed_sresp.results, vec![(42, 0.125), (99, 0.5)]);

    let ireq_bytes = encode_bin_insert_request(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        2,
        3,
        Some("bin-req-1"),
        None,
        None,
        true,
        Some(1200),
    );
    let mut unaligned_ireq = vec![0x55, 0x66, 0x77];
    unaligned_ireq.extend_from_slice(&ireq_bytes);
    let parsed_ireq = decode_bin_insert_request(&unaligned_ireq[3..]).unwrap();
    assert_eq!(parsed_ireq.request_id.as_deref(), Some("bin-req-1"));
    assert_eq!(parsed_ireq.count, 2);
    assert_eq!(parsed_ireq.dim, 3);
    assert_eq!(parsed_ireq.flat_vectors, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let bad_nan = encode_bin_search_request(&[f32::NAN, 1.0], 5, None, true, None);
    assert!(decode_bin_search_request(&bad_nan).is_err());

    let iresp_bytes = encode_bin_insert_response(0, 2, 1, 2, true, &[500, 501]);
    let parsed_iresp = decode_bin_insert_response(&iresp_bytes).unwrap();
    assert_eq!(parsed_iresp.vids, vec![500, 501]);
    assert!(parsed_iresp.retried);
}