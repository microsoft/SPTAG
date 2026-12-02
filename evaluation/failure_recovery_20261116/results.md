# Failure recovery: results by fault boundary

The IDs and fault branches below follow [FAULT_INJECTION.md](FAULT_INJECTION.md).
Each fault branch has exactly one result: **PASS**, **VIOLATION** or **NOT RUN**.
PASS and VIOLATION require a witnessed fault and evidence that decides the named
requirement. NOT RUN means no qualifying test: an attempt that missed the cut,
failed in the harness, or lacked the required observation does not count.

## Search (S1–S4)

The historical `search_s1_store_*` names correspond to **S2**; `search_s2_*`
corresponds to **S1**. The [original run](search-sift1m/run-001/verdict.json)
predates the strict S2/S4 checks. Its case-level verdicts do not supersede the
branch-level observations below.

| ID | Fault branch | Result | Observation / evidence |
|---|---|---|---|
| S1 | Exhaust query threads at admission | PASS | `search_s2_resource_rejection`: real thread creation failed with EAGAIN; the worker returned a resource error. |
| S1 | Kill worker during query | PASS | `search_s2_node_crash`: SIGKILL during posting read; two replies, dispatcher timeout. The old runner separately failed a ring-ACK check; prior ring delivery does not measure worker liveness. |
| S2 | Fail posting read | PASS | `search_s1_store_error`: target worker returned a storage error; the other two succeeded. Retry matched baseline ranks and sampled index state. |
| S2 | Lose successful read reply | PASS | `search_s1_store_reply_lost`: worker reported a storage error; retry matched baseline ranks and sampled index state. |
| S2 | Disconnect TiKV | VIOLATION | In `s2-h4-f6d0254e/run`, four target BatchGets failed, two healthy workers replied, and dispatch expired at 45 s. The target entered per-key Get retry and sent no error before reconnect (145 s harness cutoff). `ExtraTiKVController.h:549–594,980–992` explains why: while transport stays disconnected, Get retries without a limit; the bounded branch requires a received region error. Thus sustained disconnect cannot produce the required worker storage-error response. The dispatcher timeout is not a worker error or an assumed worker deadline. |
| S3 | Drop completed result | PASS | `search_s3_dispatch_result_lost`: dispatcher timed out; retry of the same queries reproduced the control rankings at the workers. |
| S4 | Aggregate one failed worker (resource / storage) | VIOLATION | `WaitForAllResults` returned two successful timings but no error status distinguishing resource from storage failure. The strict `search_s1_store_error` and `search_s1_store_reply_lost` reruns each failed only `round1.S4.caller_reports_outcome` (38/39 checks passed): the S2 worker and retry checks passed in both. |
| S4 | Aggregate one missing worker | VIOLATION | In the strict S1 worker-death and S3 dropped-result runs, two workers succeeded, but the public wait returned empty timings without a successful count or timeout status. In both runs the only failed check was `round1.S4.caller_reports_outcome`. |

## Insert (I1–I8)

Five real inputs routed 1/2/2 across owners on a 900k-vector index. An
independent reader inspected persisted TiKV postings. A successful worker
packet is not an external-client ACK. See the [original run](insert-sift1m/insert-results.json)
and the [I4 readback and replay evidence](insert-sift1m/i4-sdr-verdict.json).

| ID | Fault branch | Result | Observation / evidence |
|---|---|---|---|
| I1 | Delay Delete; route to retired head | VIOLATION | `merge_stale`: sender routed VID 900001 to retired head 52. The receiver queued reassignment on the miss; dispatch reported success without all records reachable, including at final inspection. |
| I2 | Local append: before first write | VIOLATION | `local_before_write`: five distinct local heads, zero remote sends. No new row persisted. AddIndex returned a storage error; the worker returned success. |
| I2 | Local append: after one target | VIOLATION | `local_partial_write`: the adapter wrote one actual posting before returning failure. Independent readback found 1/5 inputs, prior records intact. Worker returned success. |
| I2 | Local append: after successful write | VIOLATION | `local_after_write`: all 5/5 persisted but the local operation returned a storage error. Worker hid that error. |
| I2 | Retry after each local write cut | VIOLATION | All three `local_*_retry` runs assigned different VIDs on redispatch. After partial or full first writes, readback found multiple live identities for a retried input; before the first write, the mapping changed but no live duplicate was observed. |
| I3 | Lose outbound chunk through exhaustion | VIOLATION | `request_not_delivered`: no matching receive; only 3/5 persisted. Flush failed, but the worker reported success. |
| I3 | Retransmit after a lost request | PASS | `request_retry`: the dropped request was retried and all five inputs were present. |
| I3 | Crash sender with chunk outstanding | PASS | `sender_crash_retry`: dispatcher timed out with origin missing; after restart, retry of the original inputs passed the persisted-record checks. |
| I4 | Publish child before owner applies Add | PASS | In two independent `split_visibility` runs, held-out SIFT row 7 routed to published child 608895 while the owner was paused before Add. On the actual miss, the receiver reassigned VID 900000 to head 871433. A fresh reader verified its payload; all three workers converged. The sender reopened its own splitter checkpoint, not a cold peer reconstructed solely from publication. Evidence: `i4-f6d0254e/i4-run-{04,05}.tgz`. |
| I5 | Reassign races remote append on same head | PASS | `reassign_conflict`: both operations targeted head 55315; after contention the independent readback found both effective records. |
| I6 | Kill receiver before apply | VIOLATION | `receiver_crash`: SIGKILL; neither target row was written, 3/5 persisted, but the origin reported success. Restart/retry safety not established. |
| I6 | Kill during partial apply | VIOLATION | `receiver_crash_partial`: confirmed one of two target rows durable, then SIGKILL before the response. Independent inspection found 4/5 inputs. Origin flush failed but worker reported success. The test adapter exposes the cut with one real single-key write; this does not assert partial atomicity of native TiKV MultiMerge. |
| I6 | Kill after durable apply | VIOLATION | `receiver_crash_written`: both target rows durable before SIGKILL, no response sent, 5/5 inputs persisted. Origin flush failed but worker reported success without confirmation. |
| I6 | Retry after the three synchronous receiver crash cuts | PASS | `receiver_crash_retry`, `receiver_crash_partial_retry`, `receiver_crash_written_retry`: after restart, redispatch of the original inputs passed the live-identity and placement checks in all three runs. This does not excuse the first dispatch's false success. |
| I6 | Recover durable receiver WAL on restart | PASS | `receiver_crash_wal_retry`: the receiver's batch was present in the WAL before restart. Replay checks ran before redispatch; the WAL was empty and the retry passed. |
| I7 | Lose batch response after write | PASS | `response_lost`: retransmission left one live VID per input. Two inputs had an extra physical copy, not a second logical identity. |
| I8 | Local slice done, remote work outstanding | PASS | `flush_barrier`: dispatcher did not finish during the pause. After release, all five records persisted exactly once. |
| I8 | Final status when remote flush fails | VIOLATION | `before_commit`: 3/5 persisted; `partial_commit`: 4/5. Both returned successful worker packets. In `after_commit` all 5 persisted, but the worker still hid a failed flush. |
| I8 | Fallback-generated work still queued | VIOLATION | `fallback_barrier`: dispatch returned success while the receiver's derived append was held. Not all records were reachable at return or at final inspection. |
| I8 | Receiver WAL admission versus final success | VIOLATION | `receiver_crash_wal_retry`: the first dispatch reported success when not all five records were reachable. Durable WAL admission and later replay did not make that first success valid. |

## Split (P1–P8)

| ID | Fault branch | Result | Observation / missing execution |
|---|---|---|---|
| P1 | Fail locked source read | PASS | `source_read_failure`: one targeted hit on head 1120; disk error, no children, all 31 source records unchanged byte-for-byte. |
| P1 | Source retired | PASS | `source_retired`: stale Split issued no source Get and left both existing children unchanged. |
| P2 | Fail high-water-mark publication | PASS | `watermark_failure`: growth to 900001 failed; durable maximum stayed at 899999 and mapped postings were unchanged. |
| P3 | Opposing owners contend for child locks | PASS | `opposed_owners`: source 25567 exhausted lock retries twice, ran again and retained record coverage. |
| P4 | Fail first child Put | PASS | `first_child_put`: all 31 source records survived the failed first write. |
| P4 | Fail second child Put | PASS | `second_child_put`: first write committed, second failed. The source remained unchanged and no orphan remained. |
| P5 | Crash after one remote child is durable | VIOLATION | `remote_child_crash`: child 5066 retained 15 records but was not published. Its Split WAL entry remained after worker replacement. |
| P6 | Fail source deletion | VIOLATION | `source_delete_failure`: source survived, but neither durable child was published. |
| P6 | Lose successful source deletion reply | VIOLATION | `source_delete_reply_lost`: source was physically absent but still mapped; neither child was published. |
| P6 | Crash after both child writes, before cleanup | VIOLATION | `children_written_crash`: children retained 15 and 16 records respectively, but neither was reachable. |
| P7 | Lose notification; restore peer from older checkpoint | VIOLATION | `peer_checkpoint_replay`: after three dropped notifications, the restored peer retained cursor 3 and the old source; both published children were missing from its map. |
| P8 | Fail first read of oversized cascade child | PASS | `cascade_child_retry`: child 3329 retried the failed Get successfully; triggering VID 651610 remained reachable. |

For the three Split replacement runs, only the affected worker was replaced. None received the ring within 15 seconds. Independent TiKV reads followed a further 15-second observation; the results establish state in that window, not permanent loss.

## Merge (M1–M7)

| ID | Fault branch | Result | Observation / missing execution |
|---|---|---|---|
| M1 | Fail source read | PASS | `source_read_failure`: one hit on head 52; disk error, both postings unchanged, neither retired. |
| M1 | Source retired | PASS | `retired_source`: the attempt stopped with the original postings intact. |
| M2 | Local / remote candidate lock contention | PASS | `local_candidate_busy`, `remote_candidate_busy`: each retried the same source exactly once. |
| M3 | Fail locked candidate Get | PASS | `candidate_read_failure`: both original postings remained intact and both locks were released. |
| M4 | Fail survivor Put before write | PASS | `survivor_put_failure`: the two original postings retained 7 and 24 records. |
| M4 | Lose successful survivor Put reply | PASS | `survivor_reply_lost`: the deduplicated 30-record union was durable and the loser remained intact. |
| M5 | Fail loser deletion / lose successful deletion reply | VIOLATION | `loser_delete_failure`, `loser_reply_lost`: the survivor retained the union in both. Within 15 seconds neither run published Delete; two peers still exposed loser 52. Later convergence was not measured. |
| M6 | Holder crashes after write / after delete, before unlock | VIOLATION | Both runs rejected the expired token before owner restart. After restart the owner reissued the old token: a stale write persisted and a stale unlock revoked the replacement lease. This was process restart, not cross-host takeover. |
| M7 | Delay / duplicate / reorder Delete | PASS | `delay_delete`, `duplicate_delete`, `reorder_delete`: peers retired head 52 during delayed delivery; neither duplicate Delete nor reordered stale Add revived it. |

## HeadSync (H1–H6)

| ID | Fault branch | Result | Observation / missing execution |
|---|---|---|---|
| H1 | Crash during publication | PASS | `publication_crash`: after restart, retry published the orphaned log entry once; independent cursors were 1/1/1. This does not establish atomic publication of structural metadata. |
| H1 | Lose commit reply | VIOLATION | `commit_reply_lost`: retry returned version 2 rather than the original version 1. Independent log read found version 2; all three cursors reached 2. |
| H2 | No notification after publication | PASS | `no_notification`: owner persisted Delete for head 2 without broadcasting. All three workers removed it; independent TiKV read found version 1 and cursors 1/1/1. This was omission at the sender, not packet interception. |
| H2 | Duplicate / reorder notification | PASS | `duplicate_notification` and `reordered_notification`: workers converged on the expected head state and independent cursors were 2/2/2 in both runs. Reordering was inside a notification request, not at the TCP layer. |
| H3 | Restore heads at 5 with separately saved cursor 7 | VIOLATION | `stale_checkpoint`: neither Delete at versions 6 and 7 replayed against the restored version-5 heads. A local query succeeded, but the worker did not rejoin the ring. |
| H4 | Next log entry compacted | PASS | Patched run `sptag-fr-8a366639ae4e`: with entry 6 missing, the normal reconciler recovered from base v5 using the v7 snapshot and replayed entry 8. Before the fix, `compacted_gap` ended at cursors 7/5/7 (VIOLATION). |
| H4 | Interrupt snapshot installation | PASS | In that run, SIGKILL hit `headsync.snapshot-staged` at v7. Normal restart retained complete v5, retried installation and replayed v8 without manual repair. A second reopen without a worker matched all 117,520 head slots byte-for-byte against the healthy peer. This used an existing base and private persistent disk, not empty-disk bootstrap. |
| H5 | Entry 6 fails to read while 7 exists | PASS | `read_six_failure`: affected cursor stayed at 5 during the fault; after release, workers converged and independent cursors were 7/7/7. |
| H5 | Entry 6 fails to apply while 7 exists | VIOLATION | `apply_six_failure`: the affected cursor reached 7 while entry 6's Add was still missing. Independent final cursors were 7/7/7; cursor agreement did not imply head agreement. |
| H6 | Crash during checkpoint | VIOLATION | `checkpoint_crash`: after SIGKILL during checkpoint, restart loaded the older heads with cursor 7 and did not replay the missing suffix. |

The [H4 snapshot receipt](headsync-sift1m/h4-sdr-verdict.json) covers recovery
with an existing base. The separate [empty-disk H3–H6 receipt](headsync-sift1m/empty-logical-host-sdr-verdict.json)
records a PASS on a fresh logical host: after compaction and interruption of
the first installer, the replacement opened at cursor 5, replayed through 8,
and preserved the expected head IDs and vectors on reopen. This is not a
retrospective PASS for the stale-checkpoint and checkpoint-crash cases above.

## Membership (G1–G3) and ownership transfer (E1–E6)

| ID | Fault branch | Result | Observation / missing execution |
|---|---|---|---|
| G1 | Stale membership routes to departed worker | VIOLATION | After A exited, the same dispatcher sent two more searches to A. Both expired correctly at 3 s, but timeout only expires the request; this dispatcher has no path to reconcile its configured ring or authorize eviction. |
| G2 | Queued mutation after grant revocation | NOT RUN | A committed under its old ring after B took over (G3). No actual grant was revoked; this cannot establish behavior after a revocation. |
| G3 | Partition source during handover | VIOLATION | With A isolated from its dispatcher but connected to TiKV, replacement B committed and then A committed to the same posting. This falsifies exclusive commit on cold replacement. |
| E1 | Lose heartbeat / stale gossip | NOT RUN | A missed heartbeat 3, received 2 and 4, and continued writing. This was a dispatcher-to-worker heartbeat, not an authoritative investigation of a missing owner heartbeat. |
| E2 | Crash after decision, before revocation | NOT RUN | Dispatcher loss was tested; there is no recorded transfer decision to interrupt before revocation. |
| E3 | Partition source / resume queued write | VIOLATION | After A's pre-cut write, B wrote without confirmation A was fenced. Resuming A committed a third marker. Independent TiKV bytes matched all three appends in order (740 to 851 bytes). |
| E4 | Target cannot read through cut / readiness reply lost | NOT RUN | B acknowledged installing its ring. There is no read-through-cut readiness request or reply to interrupt. |
| E5 | Crash granting ownership / lose grant reply | NOT RUN | Both dispatchers advertised ring version 1 for different endpoints; no durable ownership grant commit or reply was reached. |
| E6 | Sender retains the old ring | VIOLATION | Disconnected A retained its route and committed after B. It neither rejected the stale write nor refreshed the route; see G3. |
| E6 | Former owner restarts with queued mutations | VIOLATION | A died with VID 512 pending in WAL batch 1. After replacement B committed VID 514 to head 142, an independent reader found B's bytes but not A's. A restarted from its own disk, replayed batch 1, appended its exact 37-byte record and cleared the WAL; B's bytes remained intact. This is a separate restart run under cold reconfiguration, not a consensus grant revocation. |

[Membership evidence and reproduction](membership/README.md). G3, E3 and E6
describe different requirements falsified by the **same** in-flight stale commit,
not three independent failures. The [E6 restart run](logical-hosts/README.md#e6-former-owner-restarts-with-a-queued-mutation)
separately exercised native WAL replay.

## Cross-host sequences

These are additional sequences, not inferred from the operation tests above. For
local fault injection, a logical host is an isolated failure domain: interrupt only
its processes, links or private disk while an independent caller and durable-state
observer survive. Results from that setup are labeled **single-host simulation**;
they test protocol behavior, not physical host or power failure.

| Document IDs | Required fault sequence | Result |
|---|---|---|
| E3–E5, M6 | Partition admitted owner, fence, activate replacement, resume old owner | NOT RUN |
| I6–I8 | Lose reply and dispatcher; retry same batch with old chunk in flight | VIOLATION |
| I6–I8 | Repeat dispatcher replacement after cold worker reconfiguration | PASS |
| P4–P7, M4–M7 | Lose job host; interrupt replacement during structural cleanup | NOT RUN |
| I8, H2–H5 | Hold back peer HeadSync; inspect reachability at ACK and after replay | VIOLATION |
| H3–H6 | Replace host with empty disk; compact during install, crash and resume elsewhere | PASS |
| G3, E2–E5 | Lose control-plane quorum during handover | NOT RUN |
| I8 | Lose a required TiKV region's quorum during a write | VIOLATION |

**Dispatcher replacement (single-host simulation):** with the same ring, retry
timed out and one input acquired two live VIDs (512 and 514). After a cold
reconfiguration moving the head from worker 2 to 3, retry preserved VID 512:
three physical copies, one logical identity. Both runs preserved the 1,018 prior
records. The caller reply was test IPC, not a production external-client ACK.

**Structural takeover:** four runs killed the job owner on either side of
physical retirement. After Split retirement, 223 previously live records were
unreachable through the reopened index; after Merge retirement, the loser
remained mapped without a posting, but the survivor preserved the payloads.
These cuts bracketed physical retirement, not a durable job decision. Native
startup replays receiver WAL and HeadSync but does not resume a structural job.
No replacement entered job-specific cleanup, so no second takeover during
cleanup was tested. [Four-run replay and missing production boundaries](structural-compound/README.md).

**Delayed peer:** at caller ACK the owner could route to child 569 and read VID
1417. After replay both workers contained the child and reported cursor 3, yet
only the owner's query candidates reached the payload. This checks routed
posting bytes, not top-K rank. [Case receipts and replay instructions](logical-hosts/README.md).

**Region quorum (single-host simulation):** `region-quorum-iM7NbIjo/run/region_quorum`
verified three healthy voters per region and paused two after a remote chunk was
admitted, before applying it. While both were still paused, flush failed (code 1),
yet the sender reported success (status/code 0/0) and the dispatcher collected all
three successful replies in 82.61 s, before its 120 s deadline. This falsifies the
failure/unknown requirement independently of subsequent recovery. In that run the
first post-recovery inspector exhausted its region-error retries. A fresh repeat
(`region-quorum-iM7NbIjo/repeat/region_quorum`) reproduced false success at
82.53 s. Independent reads after recovery found all five correct records; retry
kept the same five VIDs and yielded two physical copies of each. Prior posting
contents were unchanged. Eventual durability does not justify the earlier success.

**Empty-disk replacement (single-host simulation):** before the bootstrap change,
`s2-h4-f6d0254e/empty-replacement` failed at `LoadIndex`, before installation.
In [the patched run `sptag-fr-9534d7ef1abd`](headsync-sift1m/empty-logical-host-sdr-verdict.json),
the observer confirmed entries 1–5 were compacted while the first empty-disk
installer was paused at version 5, before SIGKILL. A different logical host
opened all 117,515 expected live heads at cursor 5 using only shared state and
a fresh disk. It applied entries 6, 7 and 8 in order. All 117,512 remaining
head IDs and vectors matched at cursor 8, including after reopening the disk.
