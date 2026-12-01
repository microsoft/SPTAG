# Failure recovery: SIFT1M acceptance results

**17 cases: 10 PASS, 7 VIOLATION, 0 HARNESS_ERROR.** Each row is one three-worker test on real TiKV;
repeats and small-fixture diagnostics are not counted. PASS means the observed
behavior met the contract, which can include an expected error or timeout.

| Operation | Test | Result | What happened |
|---|---|---|---|
| Search | `control` | PASS | All three workers completed the 10,000 official queries on the 1M-vector index; the recall check passed. |
| Search | `search_s1_store_error` | PASS | Posting read failed before execution. Worker 0 reported an error; the other two reported success. |
| Search | `search_s1_store_reply_lost` | PASS | Posting read completed but its result was lost. Worker 0 reported an error; the other two reported success. |
| Search | `search_s1_store_disconnect` | PASS | TiKV was stopped during worker 0's read. Two workers replied; the dispatcher timed out. |
| Search | `search_s1_store_deadline` | PASS | TiKV was paused. The read hit its gRPC deadline; two workers replied and the dispatcher timed out. |
| Search | `search_s2_resource_rejection` | PASS | Worker 0 could not create a thread under its PID limit and reported an error; the other two succeeded. |
| Search | `search_s2_node_crash` | **VIOLATION** | After worker 0 was killed, two workers replied and the dispatcher timed out as expected. The ring still had 3 nodes and `AllWorkersAcked()` stayed true at the deadline. That flag records prior ring delivery, not liveness; the retry used a new dispatcher. |
| Search | `search_s3_dispatch_result_lost` | PASS | Worker 0 finished but its result was dropped. Two workers replied; the dispatcher timed out. |
| Insert | `control` | PASS | All 5 inputs persisted, distributed 1/2/2 across owners, with one live VID per input. |
| Insert | `request_not_delivered` | **VIOLATION** | One owner never received the request. Only 3/5 inputs persisted; worker 0 reported success despite the failed flush. |
| Insert | `before_commit` | **VIOLATION** | Only 3/5 persisted, but worker 0 reported success. After redispatch, each of those 3 inputs had two live VIDs. |
| Insert | `partial_commit` | **VIOLATION** | The target persisted only one of its two inputs (4/5 overall). Worker 0 reported success despite the failed flush. |
| Insert | `after_commit` | **VIOLATION** | All 5 persisted, but the flush returned an error that worker 0 reported as success. |
| Insert | `receiver_crash` | **VIOLATION** | The target was killed before applying its two inputs. Only 3/5 persisted; worker 0 reported success. |
| Insert | `flush_barrier` | PASS | Dispatch did not complete while the receiver was paused before apply. After release, all 5 persisted exactly once. |
| Insert | `response_lost` | PASS | An RPC retransmission preserved one live VID per input. Two inputs had an extra physical copy; this is a logical-identity pass, not physical deduplication. |
| Insert | `unknown_written` | **VIOLATION** | All 5 persisted before the dispatcher timed out. Redispatch gave every input a second live VID. |

Insert checks use five held-out vectors against a 900k-vector index and an
independent reader of durable TiKV data. “Reported success” refers to the
worker result received by the dispatcher, not an external client acknowledgment.
The [Insert verdict summary](insert-sift1m/insert-results.json) lists the per-case evidence paths.
