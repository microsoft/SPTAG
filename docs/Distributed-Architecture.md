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
   stun). Comparing the old payload alone also fails when the next owner has
   not changed it. `LeaseGuardedPostingIO` reads a generation, registers a
   `membership/v2/pending/<epoch>/<nonce>` ticket, then rechecks the active
   roster and grant before CAS of the **entire generation and payload**.
   An ambiguous result leaves the ticket in storage. After staging, the
   controller rotates the generation of every outstanding target, preserving
   the winning bytes or creating a cold marker for a missing key. A delayed
   CAS can win before rotation, or fail after it, even for identical payloads.
2. **Write-Once `HeadSyncLog` Slots & Monotonic Version CAS (`H1 / E3`)**:
   `hs/partitions` fixes the shard count independently of worker ownership.
   `HeadSyncLog::append` selects a proposal at `hs/p/<shard>` by CAS. Competing
   publishers finish the selected batch first. `hs/v/<shard>` commits the
   prepared slots and snapshot; success requires the caller's own events.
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
   `/v1/delete`, `/v1/status`, `/v1/admin/reconfigure`, `/v1/fault/*`) over
   persistent HTTP/1.1 Keep-Alive connections (`TCP_NODELAY`, pooled upstream
   forwarding, lock-free cached roster checks, and least-inflight load
   balancing) alongside in-process `FaultController` + `FaultStorage`
   (`AnnService/Core/SPANN/Distributed/FaultInjection.rs`).

**Storage and rollout boundary.** This protocol requires linearizable single-key
CAS, complete prefix scans and a shared control namespace. Upgrade all readers
and writers together. By default, legacy cold postings stay immutable and leased
reads resolve `membership/v2/posting/<layer>/<key>` alongside the cold base; when
`membership/v2/unified/<layer> = sharded_v1` is set (together with optional
`TiKVHashShardKeys=true`), initial and live postings share a single hash-sharded
fenced record layout (`s/<hex>/p/<layer>/<head>` and `s/<hex>/v:<layer>:<vid:010>`)
with zero-copy streaming reads and zero dual-key fallback amplification.
Direct raw reads can be stale. Writes add ticket, roster and generation RPCs;
the fenced record stores the full posting. The epoch fence covers posting mutations,
with same-worker concurrent appends coalesced via `LocalAppendCoalescer` and
multi-region RawKV reads/writes multiplexed per TiKV store over bidirectional
gRPC `BatchCommands` streams (with automatic unary fallback). For 1,000-node
clusters, ring lookups use a contiguous sorted `ConsistentHashRing`, peer links
above 32 workers connect lazily on demand with pipelined zero-thread-spawn
`send_multi_batch_remote_append`, and epoch handover / `HeadSyncLog` cursors /
gateway routing use batched `multi_get_str` and bounded Power-of-K selection.
Version keys, request receipts and topology use separate protocols; RawKV does
not give an atomic transaction across them. A failed batch can be partly visible.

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
          │                                                 │ Rotate E's pending generations
          │                                                 │ Challenge each target; wait for all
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
| **E2**: Crash mid-`authorize` | Control plane dies after staging | `Epoch E+1, active=false` durable in `membership/v1/roster` | Retry `authorize` / `wait_for_ready_epoch`; workers refuse binding to unactivated roster |
| **G1**: Request routed to dead worker | Worker `SIGKILL` before ring converges | Dispatcher holds stale route until timeout/refresh | Targeted call returns `503 unavailable` or `504 timeout`; failover call routes to healthy peer (`200 OK`) |
| **G2 / E3**: Paused former owner | Frozen before CAS, including vnode-only moves | All prior slots participate; unresolved posting generations rotated | Stale comparison fails (`409 lease_fenced`) even if the next owner made no write |
| **E4 / G3**: Unready target | Offline endpoint, unreadable VM, HeadSync cut or recovery state | Missing fresh target reply; roster stays staged | `503`; repair and retry the same transition |
| **E5 / E6**: Lost activation CAS reply / graceful `SIGTERM` | Reply dropped after roster flip, or pod drains cleanly | `surrendered=1` written after draining in-flight ops | Cooperative handover activates in `0` TTL wait; lost CAS reply resolves idempotently by reading `Epoch E+1, active=true` |

The daemon requires a fresh challenge response from each target before
activation. The Dispatcher also checks worker identity, epoch and health after
activation. Failure of this last check can return `503` with an already active
roster. Embedded callers of `wait_and_activate_epoch` own the readiness barrier.
A crashed holder that did not surrender must be replaced through an epoch change.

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
               ├─► [2] Batch-read generation overlay, then cold rows as needed
               ├─► [3] Check live version equality before dedup; propagate VM errors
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
[1] CAS `insert/request/<id>` Pending (count, dimension, type, SHA-256 of client values)
    `resolve_insert_vids_with_coalescer`: Batch `multi_get_str("insert/item/*")`
    + Coalesced contiguous CAS on `vm:0` + Parallel `multi_compare_and_swap("insert/item/*")`
      │
      ▼
[2] `advance_count_to` (Monotonic CAS on `vc:0` & `vm:0`)
    + `ensure_insert_versions` (Parallel `CAS` materializing `v:0:<vid>`) + Parallel RNG Head Selection
      │
      ├─────────────────────────────┬─────────────────────────────────┐
      ▼ (Local Owned Heads)         ▼ (Remote Owned Heads, Overlapped)│
[3a] Local `batch_append_ex`  [3b] `InsertDelivery` Chunked RPC       │
     ├─ Live head: single-pass      │                                 │
     │  `multi_merge_dedup`         ▼                                 │
     │  (1 aggregated ticket +      Receiver `BatchAppendWAL::put` (`I6`)
     │   parallel `commit_postings`)│
     └─ Retired head (`I1`):        ├─ WAL failure: reject, no Apply  │
        Sync RNG reroute            ├─ Apply under owner lock         │
                                    ├─ Retired/unseen head (`I1/I4`): │
                                    │  Sync RNG reroute               │
                                    └─ Delete WAL iff all succeeded   │
      └─────────────────────────────┴─────────────────────────────────┘
                                    │
                                    ▼
                        [4] `InsertDelivery` Barrier (`I8`)
                         ──► CAS Pending to Committed(vids) after all deliveries
                         ──► Return `200 OK {vids, outcome: committed}`
```

| Step / Boundary | Fault Type | Durable State | Recovery & Client Feedback |
| --- | --- | --- | --- |
| **Idempotency Check** | Same `request_id` and vectors | Pending or committed whole-batch receipt | Resume delivery using stable item VIDs, or return the committed VID list |
| **Payload Conflict** | Changed count, order, dimension, type or values | Identity mismatch | `409 idempotency_conflict`; keep original receipt |
| **I1 / I4**: Head retired or child not yet replayed | Split/Merge retired target head before sender replayed `HeadSync` | Target head absent in receiver `HeadIndex` | Synchronous `missing_sync_heads` fallback re-runs RNG selection against live heads before barrier `I8` |
| **I2**: Storage write outage | TiKV rejects `CAS` / `Put` / `Merge` | Subset of replicas may be written; `vm:0` monotonic | Fails closed with `503 storage_error`; caller retry with same `request_id` safely converges |
| **I3 / I7**: Lost remote chunk or dropped ACK | Peer unreachable or ACK dropped after apply | `InsertDelivery` retains unconfirmed chunk | Bounded retry; if peer died, fails closed (`503`/`504`) so client never sees false `200 OK` |
| **I5**: Concurrent `Reassign` vs `Append` | Replacement fails or target fills | Distributed reassign adds replicas at the existing version | Existing live copies remain valid; check capacity and deduplicate before copying |
| **I6 / E6**: Receiver crash after `BatchAppendWAL` | Worker killed after WAL `put` before/during apply, or evacuated on scale-in | `wal/rappend-grant/<epoch>/<worker>/<batch>` durable in TiKV | Restarted worker (or surviving ring owners via atomic CAS partial-batch stripping) replays all pending records |

`outcome=unknown` covers an unconfirmed write or lost reply. Retry inserts with
the original ID and identical batch. `rejected` describes a pre-admission
failure, `conflict` an identity mismatch. Delete returns `404 not_found` for a
missing/already deleted VID; VM I/O errors return `503 storage_error`. A bad
upstream response is `502 protocol_error`, not an acknowledgement.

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
[P4/P5] Prepare non-source children by expected-value CAS / fenced RPC
       ├─ Failure before decision ──► CAS Begin -> RollingBack, undo matching images
       ├─ A retained source stays intact until sibling publication
       ▼
[Journal Commit] Atomic CAS `SJ01` -> `Stage=BothDone`
       │
       ▼
[P6/P7] Publish and locally apply children first. Then either:
       ├─ Retain source: compact by CAS preserving any appended tail
       └─ Retire source: publish Delete, then remove only the expected posting
       └─ CAS exact journal -> SJC1(job_id); a stale cleanup cannot clear a successor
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
[M5/M7] Publish and apply HeadSync Delete -> conditional loser removal -> CAS journal tombstone
```

Remote lock and unlock carry the grant epoch. The receiver acquires the local
stripe before granting a bucket lease. Local mutations recheck the bucket under
the stripe; an admitted remote mutation pins its token through the operation.

### 2.6 Flow 6 — HeadSync Topology Log, Sealed Local `HeadGeneration` & Stateless `SPB1` (`H1–H6`)

```text
Owner Split/Merge ──► `HeadSyncLog::append(shard)`
                         ├─ CAS proposal hs/p/<S>; help an earlier winner if needed
                         ├─ Write-once CAS `hs/e/<S>/<v>` + receipt `hs/r/<S>/<event_id>` (`H1`)
                         ├─ Publish 64-bucket CRC `HSS2` COW snapshot `hs/s/<S>/<v>`
                         ├─ Monotonic CAS `hs/v/<S>` (`base -> v`)
                         └─ Best-effort TCP `HeadSyncRequest` hint to peers (`H2`)
                                   │
                                   ▼
Peer Reconciler (sealed local cut or zero; `hs/c/<node>/<S>` is only an acknowledgement)
   ├─ Contiguous entries available ──► Apply in strict order `v = cur + 1` (`H5`)
   │                                   + Append CRC32 `HSR1` `redo-<seq>` (`H3`)
   └─ Log compacted (`gap == true`) or empty disk (`SPB1`)
      ──► Stage full `HSS2` snapshot (`Int8` or quantized head) + `cut` + CRC32 `seal`
      ──► Atomic `rename(gen.next -> CURRENT)` (`H4`, `H6`)
      ──► Without persistent local storage: project in memory; replay again on restart
```

### 2.7 1,000-Node Control-Plane Hotspot Elimination, Stateless Multi-Active Dispatchers & Binary Wire Protocol

- **16-Shard 8-Byte Epoch Fence (`s/00..0f/membership/v2/ef`) & Async Ticket Reaper**: `MembershipLease::activate` monotonically advances all 16 hash-sharded 8-byte epoch-fence keys before lease-wait or `fence_pending`. Steady-state writes, lease renewals, and worker readiness probes read only their local 8-byte shard instead of the full `membership/v1/roster`, while committed pending tickets are batch-deleted asynchronously by the resident lease thread (and flushed synchronously on shutdown/revocation).
- **Block VID Reservation & 1-RTT Dynamic Version Materialization**: `VmReservationCoalescer` pre-reserves contiguous VID blocks at large worker counts (`> 4` workers) and caches observed `vm:0` bytes, while `TikvVersionMap` coalesces concurrent `vc:0` advances and materializes dynamic per-VID versions directly via 1-RTT `multi_compare_and_swap(..., not_exist = true)`. Steady-state receiver `BatchAppendWAL` recovery runs only on ring/epoch changes or local pending failures.
- **Stateless Multi-Active Gateways & Zero-Copy Binary Endpoints**: `distributed dispatcher --stateless-gateway` runs horizontally scalable HTTP gateways synchronized via `MembershipLease` and per-epoch `membership/v2/http_endpoints/<epoch>` (staged before epoch activation for zero-lag endpoint visibility). Both `Dispatcher` and `Worker` expose `POST /v1/bin/search` (`SPBS`/`SPBR`) and `POST /v1/bin/insert` (`SPBI`/`SPBO`, cross-protocol SHA-256 `request_id` compatible with JSON `/v1/insert`), and `Dispatcher` forwards JSON requests upstream to `Worker` over the binary wire format.
- **Leader-Elected Auto-Failover & Auto-Rejoin Watchdog (`--auto-failover-grace-ms`)**: Multiple Dispatchers elect a single active watchdog leader via a monotonic-sequence TiKV CAS lease (`membership/v2/controller_lease`, immune to host wall-clock skew). The leader monitors active and desired slots (`membership/v2/desired_topology`), automatically evicts unhealthy workers after `auto_failover_grace_ms` (`scale-in`), and automatically re-admits restarted/recovered workers (`scale-out`) once their `/healthz` reports ready for grant.
- **Streaming Cold `FILEIO` Importer (`distributed import-fileio`) & Multi-Layer / Full-Feature Parity**: Pre-splits RawKV hash-sharded keyspaces via `SplitRegion(is_raw_kv = true)`, balances both single-replica regions (`transfer-region`) and multi-replica Raft leaders (`transfer-leader`, e.g. `max-replicas = 3`) evenly across `Up` TiKV stores via PD HTTP while freezing background region migration, normalizes `LocalVersionMap` cold version bytes (`0x00 -> 0xff` on layer 0; `0xfe` default on `layer > 0`) and syncs tombstones across `ShareDB = true/false` multi-layer (`layers = 1..8`) SPANN indexes, preserves `[MetaData]` files, spot-verifies payloads, and materializes ready-to-serve `TIKVIO` directories + optional `SPB1` manifests. Distributed workers support all value types (`Float`, `Int8`, `Int16`, `UInt8`), metrics (`L2`, `InnerProduct`, `Cosine` with automatic gateway query normalization), metadata filtering (`search_index_with_filter`), streaming iterators (`SpannResultIterator`), `reset_index_by_id` tombstones, and multi-layer dynamic splits/merges with `HeadSyncLog` bound to the topmost dynamic layer.

---

## 3. Running Unit, Fault-Recovery, and Multi-Container CI Suites

```bash
# 1. Complete distributed unit, multi-layer/filter/iterator/mixed-precision fault-recovery, TiKVIOTest & MultiIndexExperiment suite
./Tools/ci/run_local_ci.sh --suite distributed

# 2. Real worker processes and HTTP clients; simulated PD/TiKV service (C1-C5)
./Tools/ci/run_local_ci.sh --suite distributed-containers

# 3. Isolated PD + three TiKV stores; explicitly runs the ignored integration test
./Tools/ci/run_local_ci.sh --suite distributed-tikv

# 4. 10M-vector SIFT10M distributed scale-out / scale-in + 3-replica TiKV scaling gate
./Tools/ci/run_local_ci.sh --suite sift10m-distributed --sift-data-dir /path/to/sift10m --scratch-dir /path/to/scratch --perf-mode hard
```

The last suite pre-splits 16 RawKV regions via `SplitRegion(is_raw_kv = true)`,
checks three ready peers per region, and reads back the inserted payloads across
workers. Leader failover and quorum loss are not injected into that cluster.

---

## 4. Production CLI Quick Reference & Multi-Host Validation Summary

### 4.1 Streaming Cold `FILEIO` Import & Cluster Launch

```bash
# 1. Stream an existing cold FILEIO SPANN index into TiKV across S parallel shards
#    (Shard 0 pre-splits 64 RawKV regions, pins them evenly across Up TiKV stores, and publishes SPB1)
./target/release/distributed import-fileio \
  --source-dir /data/cold_fileio_index \
  --output-dir /data/tikv_worker_index \
  --pd 10.0.0.1:2379 \
  --prefix prod_idx \
  --shard 0 --num-shards 2 \
  --threads 16 \
  --pre-split-regions 64 \
  --verify-samples 64 \
  --publish-spb1-shards 2

# 2. Bootstrap Epoch 1 membership
./target/release/distributed lease \
  --pd 10.0.0.1:2379 --prefix prod_idx \
  bootstrap --slots 10.0.0.1:19101,10.0.0.2:19101 --vnodes 150

# 3. Start Workers (from --index-dir or empty-disk --open-base-dir)
./target/release/distributed worker \
  --worker-index 0 \
  --dispatcher 10.0.0.1:19100 \
  --workers 10.0.0.1:19101,10.0.0.2:19101 \
  --pd 10.0.0.1:2379 --prefix prod_idx \
  --value-type Float --open-base-dir /data/worker0_base \
  --http-addr 0.0.0.0:19201

# 4. Start Primary Dispatcher + Horizontally Scalable Stateless Gateways with Auto-Failover Watchdog
./target/release/distributed dispatcher \
  --listen 0.0.0.0:19100 \
  --workers 10.0.0.1:19101,10.0.0.2:19101 \
  --worker-http-endpoints 10.0.0.1:19201,10.0.0.2:19201 \
  --pd 10.0.0.1:2379 --prefix prod_idx \
  --http-addr 0.0.0.0:19200 \
  --auto-failover-grace-ms 3000

./target/release/distributed dispatcher \
  --listen "" \
  --workers 10.0.0.1:19101,10.0.0.2:19101 \
  --pd 10.0.0.1:2379 --prefix prod_idx \
  --http-addr 0.0.0.0:19200 \
  --stateless-gateway \
  --auto-failover-grace-ms 3000
```

### 4.2 Recorded 213M Two-Host (`spectrum-1` + `spectrum-2`) Validation Summary

Measured across two physical hosts (`10.190.129.20` + `10.190.129.14`, `replication.max-replicas = 1` on a 2-store RawKV deployment, 64 pre-split RawKV data regions pinned `32 / 32` across stores) on a **213M-vector (`256D Int8` Head + `RaBitQ 2-bit` Posting, InnerProduct)** index:

| Workload / Scenario | Configuration | Result |
| --- | --- | --- |
| **Distributed Search (`k=10`)** | 2 Workers + dual multi-active gateways + `/v1/bin/search` (`c=64`) | **`1,415.7 QPS`** (`+11.4%` vs single JSON gateway; Vamana Head reaches `1,401 QPS` with `P95/P99 = 65.6ms / 75.6ms` and `-20%` Head footprint) |
| **Distributed Idempotent Insert** | 2 Workers + dual multi-active gateways + `/v1/bin/insert` (`c=16`, batch=64) | **`2,813.5 vec/s`** (`P50 = 305.6ms`, `+51.9%` vs JSON gateway; `2,439.7 vec/s` at `c=48`) |
| **Multi-Host `import-fileio`** | 2-shard concurrent import + `--pre-split-regions 64` + PD store pinning | Exact `32 + 32 = 64` RawKV region balance across both physical TiKV stores with zero mid-import region migration |
| **Leader-Elected Auto-Failover & Rejoin** | Hard `SIGKILL` of `Worker 1` & primary `Dispatcher 1` (`--auto-failover-grace-ms 2000`) | Secondary `--stateless-gateway` wins `ControllerLease`, evicts `Worker 1` in `2.73s` with **zero `409` write blips**, and auto-rejoins empty-disk `Worker 1` (`SPB1`) with outage inserts immediately searchable |

### 4.3 SIFT10M (10,000,000 Vectors) 3-Replica TiKV Distributed Scaling Gate (`sift10m-distributed-scaling`)

Measured on `pingcap/tikv:v8.5.5` (1 PD + 3 TiKV stores, `replication.max-replicas = 3`, 64 pre-split RawKV data regions balanced `22 / 21 / 21` across stores with `max_store_leader_skew = 1`) after streaming `9,900,000` cold `FILEIO` vectors via `distributed import-fileio` + inserting `100,000` dynamic vectors (`50K` on 1 Worker, online `SPB1` scale-out, `50K` on $N$ Workers $\rightarrow$ exact `10,000,000` live vectors, `0` head divergence), with each Worker pinned to an isolated 4-core slice:

| Scale Point | Search QPS (`10K` queries, `10.0M` index) | Search Latency (`P50 / P95 / P99`) | Search Scaling Ratio | Recall@5 (Min Per-Worker) | Dynamic Insert (`vec/s`, 3-Replica Raft) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1 Worker (4 cores)** | `793.1 QPS` | `79.5ms / 97.2ms / 103.9ms` | `1.00x` | `0.95806` (`0.95806`) | `698.3 vec/s` |
| **2 Workers (8 cores)** | **`1,665.7 QPS`** | **`37.6ms / 49.2ms / 55.3ms`** | **`2.10x`** | **`0.95806`** (`0.95590`) | **`827.4 vec/s` (`1.185x`)** |
| **4 Workers (16 cores)** | **`2,534.7 QPS`** | **`36.3ms / 52.6ms / 60.8ms`** | **`3.26x`** | **`0.95806`** (`0.95590`) | **`823.1 vec/s` (`1.325x`)** |

