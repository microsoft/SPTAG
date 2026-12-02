# Distributed SIFT1M Insert acceptance

On a Linux host with local Docker, prepare the 900,000/100,000 split from the
[pinned SIFT1M matrices](../search-sift1m/RUN.md). Run from this directory:

```sh
python3 prepare.py /path/to/sift1m/base.fbin /data/sift-insert-matrices
python3 run.py --image "$IMAGE" --data /data/sift-insert-matrices \
  --output /data/insert-control-run --case control
```

`$IMAGE` must contain the test-enabled `FailureRecoveryCases`, PD and TiKV
binaries under `/runtime`, including the `sift-insert-*` roles. All output paths
must be new. Pass `--case` multiple times or omit it to run all supported
cases; `--help` lists them. `local_*` selects five distinct local posting
targets and verifies no outbound append RPC. `receiver_crash_partial` exposes
a deterministic partial batch using one real key write; `receiver_crash_written`
pauses after the full batch write. Both read back the cut before SIGKILL and
use a fresh inspector afterward. By default *every* case gets an isolated Docker
network, PD/TiKV datadirs and a freshly built index. During Insert there are
exactly three worker containers and a separate dispatcher, PD and TiKV. After
the four compute roles exit, a fresh process reads the raw TiKV postings
without loading the index or running index recovery. This checks persisted
writes, not power-loss recovery.

To amortize the build without sharing mutable state:

```sh
python3 run.py --image "$IMAGE" --data /data/sift-insert-matrices \
  --build-only --output /data/insert-pristine
python3 run.py --image "$IMAGE" --data /data/sift-insert-matrices \
  --baseline /data/insert-pristine --case unknown_written --output /data/insert-retry-run
```

Never mount, modify or restart the sealed fixture while it is a copy source.
`--baseline` expects `cold.json` (with the original prefix, run ID, build image,
native manifest and split manifest), clean service exits in `controller.jsonl`,
the complete `index/`, and `infrastructure/{pd,tikv}/{data/,*.toml}`. The
runner uses sparse, non-hardlinked private copies and checks every copied
file's contents before starting its service. The network aliases, key prefix
and `/index` path stay the same. Per-case working index and service datadirs are
removed after cleanup, unless requested with `--keep-working-data`; logs,
topology, copy receipts and oracle inputs are retained.

`PASS` requires complete, consistent evidence. `VIOLATION` records a failed
behavioral check; `HARNESS_ERROR` denotes missing/inconsistent prerequisites
or incomplete execution. Either returns nonzero. The source hash is checked
over the two matrices reconstructed as the original 1M base, not just against
an editable split manifest. Each command selects **five** tail rows by real
routing, not all 100k: one local and two on each remote owner. The oracle
compares raw new records to source bytes, checks placement/VID/version and
physical multiplicity, samples old source records on the five touched heads,
and compares counts and FNV64 digests of prior bytes across all mapped heads.
It distinguishes operation code, decoded worker reply, public wait result and
actual writes. A successful packet alone is not proof of commit. A retried
input with multiple live identities is a violation, not a harness error.

Use SDR as the reference host for new runs. The SDR three-worker control
passed; the full fault matrix below is historical GCR evidence, not an SDR run.

The [recorded GCR run](insert-results.json) returned **3 PASS, 6 VIOLATION,
0 HARNESS_ERROR**. Control, RPC response loss with retransmission, and the
flush barrier passed. Request loss, failure before commit, partial commit,
failure after commit and receiver SIGKILL all returned a successful worker
packet despite a failed flush. After a lost dispatcher result, reissuing
the same five inputs produced two live VIDs per input. The RPC retransmission,
in contrast, preserved logical identity despite duplicate physical copies.
Those recorded cases select the synchronous remote-apply path. They do not certify the
asynchronous WAL path, split/merge routing, reassign contention, client API,
or ingestion of the entire 100k pool.

### Additional single-host selectors (require fresh execution)

| Branch | `--case` | Required evidence |
|---|---|---|
| I1 | `merge_stale` | A new Merge control actually retires the target. Sender still selects it under a delayed Delete, owner misses under its posting lock. |
| I2 | `local_before_write_retry`, `local_partial_write_retry`, `local_after_write_retry` | Two real AddIndex dispatches, same five inputs, snapshots on each side of the retry; compare assigned and live identities. |
| I3 | `request_retry`, `request_not_delivered` | Dropped request ID has no receive. Real sender deadline and per-node attempt numbers distinguish retransmission from exhaustion. |
| I3 | `sender_crash`, `sender_crash_retry` | SIGKILL worker 0 while worker 1 is holding the received chunk before apply. Only then release its receiver, inspect orphaned work and check the missing dispatch result. |
| I4 | `split_visibility` | A new Split control publishes a new child. Sender applied its Add, owner is held before replaying that Add. Require a real routed VID, receiver miss, fallback destination and live bytes. |
| I5 | `reassign_conflict` | A receiver MultiMerge holds the intended posting lock; Reassign of a real base replica actually contends for it. Inspect the new current version, both payloads and preserved prior bytes. |
| I6 | `receiver_crash_retry`, `receiver_crash_partial_retry`, `receiver_crash_written_retry` | Capture the unwritten/one-written/all-written cut and inspect after death, before restarting or issuing any retry. |
| I6/I8 | `receiver_crash_wal`, `receiver_crash_wal_retry` | Only the target admits via the receiver WAL. Require its durable batch ID and serialized inputs, ACK, and pre-apply pause. The `_retry` selector additionally observes native startup replay and WAL cleanup **before** repeating the original inputs. |
| I8 | `fallback_barrier` | Same real retired-head miss as I1. Hold Reassign **after** it enqueues an outbound append on the owner, witness nonzero queue depth, compare dispatch wait return to release on the host's monotonic clock, and inspect postings at return and after exit. |

`merge_stale`, `split_visibility`, and `fallback_barrier` run a fresh structural
producer on the **same private TiKV**, stop it, then restore zero replay cursors.
The gate is on actual product replay, not an artificial receiver error. These
three cases and `reassign_conflict` send two SIFT rows to different heads on
one real owner. Outside I4 the first can be a base centroid if its actual RNG
route matches; bytes and source offsets identify the matrix.

I4 scans held-out offsets in order and selects a private seven-row split
source: one original singleton plus six distinct real base rows. Four are
on the intended owner and closer to the held-out query than its cold route;
the other three rows form the source-side group. After a fault-free product
Split, its worker must really route that offset to a newly elected remote
child before saving its own native index. Only that sender reopens its checkpoint. The
owner and third worker reopen the cold heads. The sender must replay the
published Add and route the exact saved offset again; both inserted rows
must come from the held-out matrix. The oracle orders the actual missed RPC
between the owner's paused Add and its eventual apply. This exercises a
splitter that already knew the child, **not** a cold peer learning a searchable
child from the publication alone. Split medoid IDs can vary; neither the
child nor the final Insert route is forced.
The third worker participates in dispatch. Other cases retain the five-row
workload described above.

Crash `_retry` cases replace the dispatcher and all three compute processes,
not PD, TiKV, or their data. `restart/` contains the separate process evidence
and fresh inspector scan. A clean retry packet alone is not a pass. No selector
tests cross-host failure, a power cycle, or an external-client ACK.

For the TiKV-region quorum branch, run `python3 region_quorum.py` with the same
`--baseline`, `--image`, `--data` and a new `--output`. The runner creates two
additional stores on its private network and waits for three healthy voters
in **every** region. After a real remote chunk is admitted, it pauses two
stores, releases the receiver, records the dispatch result before restoring
quorum, then checks the original and retried VIDs and raw posting bytes.
This is a single-host simulation, not loss of PD or the application control plane.
