# Distributed SIFT Split acceptance

Use the [Insert runbook](../insert-sift1m/RUN.md) to prepare the SIFT matrices
and a pristine, stopped 900k-vector baseline. From this directory, run:

```sh
python3 run.py --image "$IMAGE" --data "$MATRICES" --baseline "$PRISTINE" \
  --output "$NEW_OUTPUT"
```

The image must include the `sift-split-*` roles in `FailureRecoveryCases`.
Each `--case` uses a private baseline, a real PD/TiKV namespace and a
three-worker ring. The private config uses four posting pages (one for
contention/cascade) and `PostingVectorLimit=0`. Execution is sequential.

| Boundary | `--case` | Required witness |
|---|---|---|
| Control | `control` | Two elected children cover every original record. |
| P1 | `source_read_failure`, `source_retired` | Locked read fails; or a stale Split after an actual retiring Split does not issue a posting read. |
| P2 | `watermark_failure` | A real SIFT tail Insert attempts the growth CAS; compare the watermark and all mapped posting digests before/after. Growth is in `AddIndex`, not in K-means. |
| P3 | `opposed_owners` | Two queued product jobs, reverse remote lock rejection, exhaustion, later job for the yielding source. Each private singleton source gets nearby same-route base rows and the opposing source’s real SIFT self record before scheduling. |
| P4 | `first_child_put`, `second_child_put` | Fail the owner’s actual storage Put to the elected child; for the second cut require a successful first Put. |
| P5 | `remote_child_crash` | SIGKILL after the first (remote) write, with the matching SplitWAL and child bytes already in TiKV. Check finish-or-undo and no orphan/WAL after restart. |
| P6 | `source_delete_failure`, `source_delete_reply_lost`, `children_written_crash` | Before/after storage Delete error or kill with both new children durable but cleanup not started. |
| P7 | `peer_checkpoint_replay` | A nonpublisher drops a real notification, catches up by reconciliation, then is killed. Reload the old cold heads without rewinding the durable cursor or repairing the view. |
| P8 | `cascade_child_retry` | A naturally oversized posting schedules a child; fail its queued Get and require the same child to read successfully and complete on retry. |

For P4–P7, a private singleton posting retains its cold record and gains records
from two real SIFT neighborhoods sampled from the first 32,768 verified base
rows, with their actual VIDs, current versions, and 128-float payloads.
This controls candidate routes without choosing either child for the product.
`route-setup.json` distinguishes these cases from natural cold posting tests.
Candidate filtering is not evidence: K-means can elect different children.
A missed cut is a harness error, not coverage. Recovery cases replace only
the victim, keeping its shard identity, the two healthy workers, dispatcher and live TiKV,
capture pre-reconcile heads and allow 15 seconds each for ring rejoin and recovery.
Failure to receive the new ring is recorded separately from (and cannot suppress)
the readback of durable keys and replacement-worker heads. A separate
post-exit inspector reads affected physical keys, VID versions, SplitWAL and
the published log. This is not a permanent-host-loss or takeover test.
`python -B -m unittest discover -s . -p test_split.py` only tests the oracle and runner.
