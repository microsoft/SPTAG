# Logical host loss: insert, structural maintenance and delayed replay

These are real native SPANN, DispatcherNode, WorkerNode and TiKV operations, not
simulated responses. Each case uses a 512 × 8 float index, a dedicated internal
Docker network, one PD and one TiKV, private per-container `/disk` directories,
no published ports, and an independent caller and raw-storage observer. Each
worker receives a *copy* of the original routing seed, never a copy of the
failed worker's disk. `/bus` is test IPC, including trigger files, the immutable
batch descriptor (native dispatch carries a round, not vectors), results and
evidence. The caller-facing reply path is test IPC, **not** an external product
client protocol. All storage and compute are on **one physical host**.

## Reproduce

Build `SPTAGLibStatic` in a **private Linux copy** of the checkout with
`SPTAG_FAILURE_TESTS`, `TIKV` and `ROCKSDB` enabled. Run `link.sh` only in
that disposable build environment: it attaches `probe.inc` to the existing
fixture translation unit without modifying maintained registration. For example
with source `/src`, build `/logical-build`, configuration `Review` and a private
suite directory `/art` containing `probe.inc`:

```sh
sh /art/link.sh /src /art /logical-build Review
python3 run.py --image "$RUNTIME" --probe /art/probe --output /private/new-run
python3 oracle.py /private/new-run/{retry,reconfigure,peer,split-pre,split-post,merge-pre,merge-post}
```

The runtime needs Python 3, `/runtime/{pd-server,tikv-server}`, and the matching
SPTAG build's shared libraries. `run.py` imports `../run_cases.py`. A run's
`execution.json` reports controller completion, **not** a behavioral pass.
Use `--case` to select cases. No cleanup command needs privileges over any
pre-existing container/network. Offline compiler and container resource limits
for SDR were 2–3 CPUs per role and 384–512 PIDs; no host firewall, global
Docker settings or shared PD/TiKV state are changed.

| Case | Sequence and oracle |
|---|---|
| `retry` | Admit a real remote chunk to the receiver WAL, stop its actual apply task, receive all successful dispatch results, suppress the caller reply, SIGKILL the dispatcher. Caller resubmits the same one-item batch through a fresh dispatcher to the surviving two workers. Release the old apply only after the retry wait. Compare raw postings, live VIDs, payload, prior records and reply. |
| `reconfigure` | Same failure and held old task. Start a newly configured three-worker cohort on private seeds and the **same live store**. Select a head whose real ring owner changes; verify both runtime owner identities. Old and new worker processes overlap. This is explicit cold cohort reconfiguration, not live dynamic membership consensus. Distinguish logical identity from duplicate physical records. |
| `peer` | A real split publishes new children. Hold another worker in HeadSync before Add. Write a novel payload that actually routes through a published child. Two independent client processes request reads through the respective workers at the caller ACK and after release. Each read runs a native head query and reads its routed posting, checking exact VID, version, non-deletion and vector bytes. This is route reachability, not top-K rank. |
| `split-pre`, `split-post` | Hold the real split immediately before parent retirement or immediately after durable parent deletion, before publication. Caller/observer survive the owner's SIGKILL. Replacement starts with the unmodified bootstrap seed and shared TiKV, not failed-host checkpoints. Inspect normal recovery, accessible original records, missing postings, raw generation bytes and publication. |
| `merge-pre`, `merge-post` | Same, holding after the survivor Put before loser retirement, or after durable loser deletion before publication. The replacement is armed to pause on a native posting delete. Only an observed cleanup operation authorizes its kill and a second replacement. |

**Structural limit:** physical retirement is observable. It is not an atomic,
durable structural commit decision. The existing split WAL is a cross-owner
write aid; the product does not expose a decision-driven, fenced
split/merge takeover/cleanup protocol here. The runner does not recreate a
decision from its evidence files, manually finish the operation, issue GC, or
kill an idle replacement and call it a cleanup interruption. An unmet boundary
is reported as incomplete even if every process starts successfully. Startup
observations are bounded and do not rule out unrelated later maintenance.

## Recorded on SDR01, 2026-12-01

[Per-case verdicts](recorded/verdicts.json) and [raw receipts](recorded/receipts.tar.gz).
To recheck, extract the archive into a new directory and point `oracle.py` at
its seven case directories. Controller logs identify the distinct disks,
containers and SIGKILL exits; `bus/snapshot{0,1,2}` are independent TiKV scans.
Binary hashes identify the executed probe revision for each group. All seven
accepted executions used the same product source bundle (SHA-256
`997172fd2d39792ad37c94fbd7e6573498de97fd1d79d22da89cdf64366c519a`).

| Case | Result | Observation |
|---|---|---|
| Insert, same ring | Violation | The replacement timed out, but two live identities, 512 and 514, persisted for one caller input at head 0. |
| Insert, reconfigured ring | Logical pass for this item | Owner changed 2→3. Retry acknowledged VID 512; three physical records held the same VID, version and payload at head 142. Both insert runs preserved all 1,018 prior posting records; no different-payload VID collision was observed. This does not establish a general idempotency guarantee. |
| Split, before retirement | Incomplete | All prior live records remained reachable after fresh-cohort startup. Source 150 remained; independently scanned durable bytes did not change during recovery. |
| Split, after retirement | Incomplete; reachability failure | Head 150 was still mapped but its posting was absent. 223 prior live records were absent from the reopened projection. This is not a claim that the bytes were erased from TiKV. |
| Merge, before retirement | Incomplete | Loser 150 still existed. No prior live payload was missing. |
| Merge, after retirement | Incomplete; stale mapping | Loser 150 remained mapped without a posting. The survivor preserved every prior live payload. |
| Delayed peer | Violation | At ACK, owner routed to child 569 and read VID 1417; peer cursor was 0. After replay both cursors were 3 and both workers contained the child, but none of the lagging worker's actual query candidates reached the payload. The owner still reached it. Full searches ran on both; no top-K rank requirement was used. |

For **all four structural runs**, no publication was observed at the cut and
the fresh replacement did not enter the armed posting-delete cleanup boundary.
Consequently no second takeover during cleanup is certified. The cold
replacement cohort has its own dispatcher and peer addresses; the failed
owner's disk was never remounted. Earlier attempts with the old dispatcher
could not give its replacement worker a ring; those are not counted as runs
of recovery cleanup.

### E6: former owner restarts with a queued mutation

`--case former-owner-restart` produced a **violation** on SDR01
([verdict](recorded-e6/verdicts.json), [replayable evidence](recorded-e6/receipts.tar.gz)).
The caller did not retry. The independent TiKV observer saw the following
for head 142; counts refer to exact aligned VID/version/vector records.

| Observer cut | `wal/rappend/1/1` | A: VID 512 | B: VID 514 | Posting bytes |
|---|---|---:|---:|---:|
| Before dispatch | absent | 0 | 0 | 370 |
| Old dispatch successful, receiver paused before apply | present | 0 | 0 | 370 |
| A killed (137, not OOM) | same bytes | 0 | 0 | 370 |
| B serving head 142 and its distinct write complete | same bytes | 0 | 1 | 407 |
| A reopened original disk, native recovery finished | absent | 1 | 1 | 444 |

A was receiver index 1 (ring node 2); B was ring node 3 on a separate cold
seed copy. No surrogate mounted A's disk or drained its WAL while A was down.
On A's normal `SetWorker` startup, native recovery logged one pending batch.
The new A process witnessed batch 1 at `remote.before-apply`, a successful
local `storage.multimerge.after`, then `remote.before-wal-delete`. Its final
ring named B as owner. The final posting equals **the complete pre-restart
posting plus exactly A's 37-byte WAL record**, including version 255. No
unchanged bytes or WAL disappearance alone are classified as a stale commit.

This tests actual recovery under an explicit two-to-three-node routing
change on one physical host, not a production consensus transfer or a
durable fencing-grant implementation. Recovery is scheduled during startup;
the final ring observation does not establish that A had installed that ring
*before* its write. No execution blocker remained.
