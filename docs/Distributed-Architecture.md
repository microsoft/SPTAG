# Distributed SPANN / SPFresh Execution Flow Graphs & Fault-Tolerance Architecture

[Documentation index](README.md) | [TiKV storage integration](TiKV-Integration.md) |
[System architecture](Architecture.md) | [CI/CD verification](CI-CD.md) |
[Editable Excalidraw flow diagrams (`G1–E6` + error model)](figures/distributed-fault-tolerance.excalidraw)

This document defines the execution flow graphs, step-by-step state machines,
failure modes, storage-commit fencing invariants, and client feedback contracts
implemented in [`AnnService/Core/SPANN/Distributed/`](../AnnService/Core/SPANN/Distributed/mod.rs)
and [`AnnService/DistributedCluster/`](../AnnService/DistributedCluster/mod.rs).

---

## 1. System Topology & Design Audit Improvements

```text
                       ┌──────────────────────────────────────┐
                       │            External Client           │
                       └──────────────────┬───────────────────┘
                                          │ HTTP/JSON or Binary RPC
                                          ▼
                       ┌──────────────────────────────────────┐
                       │            DispatcherNode            │
                       │  - MembershipLease Epoch Reconciler  │
                       │  - Search / Idempotent Insert Router │
                       │  - Structured Error Attribution      │
                       └──────┬───────────┬───────────┬───────┘
                              │           │           │
             ┌────────────────┘           │           └────────────────┐
             ▼                            ▼                            ▼
   ┌───────────────────┐        ┌───────────────────┐        ┌───────────────────┐
   │   WorkerNode 0    │◄──────►│   WorkerNode 1    │◄──────►│   WorkerNode 2    │
   │  - In-mem HeadIdx │  Peer  │  - In-mem HeadIdx │  Peer  │  - In-mem HeadIdx │
   │    (Int8/F32+NUMA)│  RPC   │    (Int8/F32+NUMA)│  RPC   │    (Int8/F32+NUMA)│
   │  - LeaseGuardedIO │        │  - LeaseGuardedIO │        │  - LeaseGuardedIO │
   │  - RemoteLeaseTbl │        │  - RemoteLeaseTbl │        │  - RemoteLeaseTbl │
   └─────────┬─────────┘        └─────────┬─────────┘        └─────────┬─────────┘
             │                            │                            │
             └────────────────────────────┼────────────────────────────┘
                                          ▼
                     ┌─────────────────────────────────────────┐
                     │          TiKV RawKV + PD Cluster        │
                     │  - Postings (`RawBatchGet` / `RawCAS`)  │
                     │  - VersionMap (`vi:0`, `vc:0`, `vm:0`)  │
                     │  - Membership Leases (`SPTAG-LEASE1`)   │
                     │  - Journals (`SJ01`, `BatchAppendWAL`)  │
                     │  - Topology (`HeadSyncLog`, `SPB1`)     │
                     └─────────────────────────────────────────┘
```

### Critical Design Audit & Hardened Invariants

1. **Storage-Committed CAS Posting Fencing Across Container Pause (`G2 / E3`)**:
   A purely clock-based pre-check (`Instant::now() + guard_band < valid_until`)
   can be frozen between admission and socket transmission (`docker pause` / VM
   stun). `LeaseGuardedPostingIO` pairs monotonic clock guard bands with
   **single-key `CompareAndSwap` (`compare_and_swap_posting` / `merge_with_cas`)**
   at the TiKV Raft commit boundary and fences expired slot leases in
   `wait_and_activate_epoch`. Any delayed write from an unpaused former owner is
   rejected atomically with `ErrorCode::KeyConflict` (`HTTP 409 lease_fenced`).
2. **Write-Once `HeadSyncLog` Slots & Monotonic Version CAS (`H1 / E3`)**:
   `HeadSyncLog::append` guards uncommitted vs committed log slots (`hs/e/<shard>/<v>`)
   via `CompareAndSwap` and advances `hs/v/<shard>` strictly via monotonic CAS
   from `base`, preventing a slow or paused former shard writer from overwriting
   committed topology entries or rolling `hs/v/<shard>` backward.
3. **Monotonic Distributed `TikvVersionMap` Watermarks (`P1 / P2 / I2`)**:
   Both `vc:{layer}` and `vm:{layer}` advance monotonically via CAS
   (`advance_count_to` / `save_metadata`), ensuring lagging workers never roll
   the cluster vector watermark backward during concurrent strided inserts.
4. **Mixed-Precision `Int8 Head + RaBitQ 2-bit SSD` & NUMA Compatibility (`H3–H6 / I1`)**:
   `SharedIndexState`, `ExtraDynamicSearcher::make_upper_layer_query`, and
   `HeadGeneration` preserve unquantized `Int8` `HeadIndex` (`quantizer == None`)
   during `RaBitQ 2-bit` split/merge/headsync reconstruction and refresh
   `numa_top_replicas` atomically on snapshot installation.
5. **External Gateway & Deterministic Fault-Injection Plane**:
   `distributed dispatcher`, `distributed worker`, and `distributed kv-server`
   expose structured HTTP/JSON endpoints (`/v1/search`, `/v1/insert`,
   `/v1/delete`, `/v1/status`, `/v1/admin/reconfigure`, `/v1/fault/*`) alongside
   in-process `FaultController` + `FaultStorage` (`AnnService/Core/SPANN/Distributed/FaultInjection.rs`).

---

## 2. Execution Flow Graphs & Step-by-Step Fault / State Matrices

### 2.1 Flow 1 — Membership, Lease Handover & Split-Brain Fencing (`G1–G3`, `E1–E6`)

```text
[Bootstrap Epoch 1]
        │
        ▼
┌───────────────────┐   authorize(E -> E+1)    ┌───────────────────────────┐
│ Epoch E (Active)  │ ───────────────────────► │ Epoch E+1 (active=false)  │
│ Workers renew seq │                          │ Staged Roster + PrevSlots │
└─────────┬─────────┘                          └──────┬─────────────┬──────┘
          │                                           │             │
          │                               Cooperative │             │ Uncooperative Crash / Pause
          │                                 SIGTERM   │             │ (seq quiet >= TTL + guard_band)
          │                                           ▼             ▼
          │                                  ┌──────────────────────────────┐
          │                                  │ Old Slot Lease Surrendered   │
          │                                  │ (`surrendered=1` via CAS)    │
          │                                  └──────────────┬───────────────┘
          │                                                 │ CAS `roster(E+1, active=true)`
          │                                                 ▼
          │ Late write from paused E owner   ┌──────────────────────────────┐
          └───────► Rejected (`KeyConflict`  │ Epoch E+1 (Active)           │
                    / `409 lease_fenced`)    │ New Owners Bind & Replay WAL │
                                             └──────────────────────────────┘
```

| Step / Boundary | Fault Type | Persistent / In-Memory State | Recovery & Client Feedback |
| --- | --- | --- | --- |
| **E1**: Heartbeat / gossip drop | Transient packet loss while worker holds valid lease | `membership/v1/roster` remains `Epoch E, active=true` | Worker retains write grant; no false eviction |
| **E2**: Crash mid-`authorize` | Control plane dies before/after writing staged roster | `Epoch E+1, active=false` durable in `membership/v1/roster` | Retry of `authorize` / `wait_and_activate_epoch` resumes idempotently; workers refuse binding to unactivated roster |
| **G1**: Request routed to dead worker | Worker `SIGKILL` before ring converges | Dispatcher holds stale route until timeout/refresh | Targeted call returns `503 unavailable` or `504 timeout`; failover call routes to healthy peer (`200 OK`) |
| **G2 / E3**: Paused former owner (`docker pause`) | Container frozen mid-write, unpaused after `Epoch E+1` activates | Local `Instant` expired + old lease `surrendered=1` + posting bytes changed | `LeaseGuardedPostingIO` & TiKV `RawCompareAndSwap` reject stale write with `KeyConflict` (`409 lease_fenced`); 0 data loss |
| **E4 / G3**: Storage/PD quorum loss during handover | PD/TiKV unavailable during readiness/lease poll | Staged roster stays `active=false` | Activation waits fail-closed (`503 storage_error`) until quorum recovers |
| **E5 / E6**: Lost activation CAS reply / graceful `SIGTERM` | Reply dropped after roster flip, or pod drains cleanly | `surrendered=1` written after draining in-flight ops | Cooperative handover activates in `0` TTL wait; lost CAS reply resolves idempotently by reading `Epoch E+1, active=true` |

---

### 2.2 Flow 2 — Distributed Search (`S1–S4`)

```text
Client ──► Dispatcher (/v1/search)
               │
               ├─► Select Active Healthy Worker (or Failover Candidate)
               ▼
         Worker Admission Gate (`inflight < max_concurrent_queries`)
               │
               ├─► [1] Local HeadIndex Search (`Int8`/`Float` BKT + NUMA Replica)
               ├─► [2] Region-Grouped TiKV `RawBatchGet` (`baseline_db`)
               ├─► [3] `TikvVersionMap` Post-Heap Live Filtering & Dedup
               └─► [4] Top-K Rerank & Response ──► Dispatcher ──► Client
```

| Step / Boundary | Fault Type | System State | Client Feedback & Recovery |
| --- | --- | --- | --- |
| **S1a**: Worker admission saturated | Concurrent queries exceed `max_concurrent_queries` | Worker index intact; admission counter at cap | Worker returns `429 resource_exhausted`; Dispatcher fails over to peer when `allow_failover=true` or surfaces `429` |
| **S1b**: Worker crash / pause mid-query | `SIGKILL` or `docker pause` during execution | Peer TCP socket closes or stalls | Dispatcher enforces per-try deadline (`504 timeout` / `503 unavailable`) and fails over to healthy worker |
| **S2a**: Transient TiKV `ServerIsBusy` / `NotLeader` | Region leader transfer or store backpressure | PD cache invalidated | `TikvIo` retries automatically with backoff; client receives `200 OK` |
| **S2b**: Persistent TiKV read outage | Quorum lost on required region | Read fails with `ErrorCode::DiskIOFail` | Worker & Dispatcher return `503 storage_error` (never silent empty/corrupt results); retries are read-only |
| **S3 / S4**: Dropped search response | Reply lost between worker and dispatcher | Request `dispatch_id` / HTTP socket expires at deadline | Returns `504 timeout`; clean retry returns baseline Top-K ranking |

---

### 2.3 Flow 3 — Idempotent Distributed Insert & Delete (`I1–I8`, `E6`)

```text
Client (`request_id`, `vectors`) ──► Dispatcher ──► Coordinating Worker
                                                        │
      ┌─────────────────────────────────────────────────┘
      ▼
[1] `resolve_insert_vids`: Batch `multi_get_str("insert/item/*")`
    + Single CAS on `vm:0` + `CAS("insert/item/<k>", (vid, digest64, width32))`
      │
      ▼
[2] `advance_count_to` (Monotonic CAS on `vc:0` & `vm:0`) + RNG Head Selection
      │
      ├─────────────────────────────┬─────────────────────────────────┐
      ▼ (Local Owned Heads)         ▼ (Remote Owned Heads)            │
[3a] Local `batch_append_ex`  [3b] `InsertDelivery` Chunked RPC       │
     ├─ Live head: `multi_merge`    │                                 │
     └─ Retired head (`I1`):        ▼                                 │
        Sync RNG reroute      Receiver `BatchAppendWAL::put` (`I6`)   │
                                    │                                 │
                                    ├─ Apply under owner lock         │
                                    ├─ Retired/unseen head (`I1/I4`): │
                                    │  Sync RNG reroute               │
                                    └─ Delete WAL on `fail==0` + ACK  │
      └─────────────────────────────┴─────────────────────────────────┘
                                    │
                                    ▼
                        [4] `InsertDelivery` Barrier (`I8`)
                         ──► Return `200 OK {vids}` iff ALL local + remote + rerouted writes succeeded
```

| Step / Boundary | Fault Type | Durable State | Recovery & Client Feedback |
| --- | --- | --- | --- |
| **Idempotency Check** | Duplicate retry with same `request_id` + same vectors | `insert/item/<key>` holds `(vid, digest64, width32)` | Resolves to **exact same VIDs** (`0` new `vm:0` allocation) and completes missing replicas (`200 OK`) |
| **Payload Conflict** | Reused `request_id` with different vector bytes | Digest mismatch against `insert/item/<key>` | Fails closed immediately with `409 idempotency_conflict`; prior record untouched |
| **I1 / I4**: Head retired or child not yet replayed | Split/Merge retired target head before sender replayed `HeadSync` | Target head absent in receiver `HeadIndex` | Synchronous `missing_sync_heads` fallback re-runs RNG selection against live heads before barrier `I8` |
| **I2**: Storage write outage | TiKV rejects `CAS` / `Put` / `Merge` | Subset of replicas may be written; `vm:0` monotonic | Fails closed with `503 storage_error`; caller retry with same `request_id` safely converges |
| **I3 / I7**: Lost remote chunk or dropped ACK | Peer unreachable or ACK dropped after apply | `InsertDelivery` retains unconfirmed chunk | Bounded retry; if peer died, fails closed (`503`/`504`) so client never sees false `200 OK` |
| **I5**: Concurrent `Reassign` vs `Append` | Background split reassign races new insert | Serialized by per-head stripe `FineGrainedRWLock` + `TikvVersionMap` CAS | Older version filtered; current version remains reachable |
| **I6 / E6**: Receiver crash after `BatchAppendWAL` | Worker killed after WAL `put` before/during apply, or evacuated on scale-in | `wal/rappend-grant/<epoch>/<worker>/<batch>` durable in TiKV | Restarted worker (or surviving ring owners via atomic CAS partial-batch stripping) replays all pending records |

---

### 2.4 Flow 4 — Distributed Split (`P1–P8`)

```text
[Trigger: Posting > Limit] ──► Check Owner & Acquire Source Lock
       │
       ▼
[P1/P2] Read Source Posting + Filter Deleted/Stale Versions
       ├─ Read error ──► Preserve source, retry (`P8` 3x backoff on cascade)
       ├─ Live count < limit ──► CAS-write compacted source & exit
       ▼
[2-Means Clustering] (Isometric Float32 on RaBitQ + Non-Head Medoid Selection)
       │
       ▼
[P3] Acquire Child Stripe Locks + Remote Bucket Leases (`lease/inc/<layer>/<node>` Fencing Token)
       ├─ Contended ──► Release child locks/leases, requeue source with backoff
       ▼
[Journal Begin] Persist `wal/split/v2/<layer>/<src_head_id>` (`SJ01`, `Stage=Begin`, before/after images)
       │
       ▼
[P4/P5] Write Child 0 & Child 1 (`put_expected_posting` CAS / Fenced Remote Append)
       ├─ Crash/Error BEFORE `decide` ──► Recovery rolls back speculative children & restores source!
       ▼
[Journal Commit] Atomic CAS `SJ01` -> `Stage=BothDone`
       │
       ▼
[P6/P7] Retire Source Posting + Publish Idempotent `HeadSync` (`Add` children, `Delete` source) + Clear Journal
       ├─ Crash/Lost-Reply AFTER `decide` ──► Any owner of `src_head_id` replays forward idempotently!
```

### 2.5 Flow 5 — Distributed Merge (`M1–M7`)

```text
[Trigger: Underfull Posting] ──► Lock Source & Verify Underfull (`M1`)
       │
       ▼
[Search Nearby Heads] ──► Acquire Candidate Lock / Fenced Remote Bucket Lease (`M2`, `M6`)
       ├─ Busy ──► Release source lock, requeue with backoff (`M2`)
       ├─ Candidate read I/O error ──► Abort attempt, keep both postings intact (`M3`)
       ▼
[Journal Begin] Persist `SJ01` (`merge=true, Stage=Begin`, survivor union + loser before-image)
       │
       ▼
[M4] Write Union to Survivor Posting (`put_expected_posting` CAS / Fenced Remote Replace)
       │
       ▼
[Journal Commit] Atomic CAS `SJ01` -> `Stage=BothDone`
       │
       ▼
[M5/M7] Guarded Delete of Loser Posting + Publish Idempotent `HeadSync Delete` + Clear Journal
```

### 2.6 Flow 6 — HeadSync Topology Log, Sealed Local `HeadGeneration` & Stateless `SPB1` (`H1–H6`)

```text
Owner Split/Merge ──► `HeadSyncLog::append(shard)`
                         ├─ Write-once CAS `hs/e/<S>/<v>` + receipt `hs/r/<S>/<event_id>` (`H1`)
                         ├─ Publish 64-bucket CRC `HSS2` COW snapshot `hs/s/<S>/<v>`
                         ├─ Monotonic CAS `hs/v/<S>` (`base -> v`)
                         └─ Best-effort TCP `HeadSyncRequest` hint to peers (`H2`)
                                   │
                                   ▼
Peer Reconciler (`hs/c/<node>/<S>`)
   ├─ Contiguous entries available ──► Apply in strict order `v = cur + 1` (`H5`)
   │                                   + Append CRC32 `HSR1` `redo-<seq>` (`H3`)
   └─ Log compacted (`gap == true`) or empty disk (`SPB1`)
      ──► Stage full `HSS2` snapshot (`Int8` or quantized head) + `cut` + CRC32 `seal`
      ──► Atomic `rename(gen.next -> CURRENT)` (`H4`, `H6`)
```

---

## 3. Running Unit, Fault-Recovery, and Multi-Container CI Suites

```bash
# 1. Protocol, consistent-hash ring, CAS fencing, FaultController/FaultStorage, WAL CAS & HeadSync unit suite
cargo test --release --test DistributedTest

# 2. Multi-worker + Mock PD/TiKV + G/S/I/P/M/H/E matrix + Mixed-Precision Int8+RaBitQ2 + SPB1 CLI suite
cargo test --release --test DistributedFaultRecoveryTest -- --test-threads=1

# 3. Real Single-Host Multi-Container Docker Distributed & Fault-Injection CI (C1-C5)
./Tools/ci/run_local_ci.sh --suite distributed-containers
```
