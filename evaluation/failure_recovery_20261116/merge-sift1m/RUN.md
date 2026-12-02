# Distributed SIFT Merge acceptance

Prepare the SIFT matrices and stopped 900k-vector baseline as described in the
[Insert runbook](../insert-sift1m/RUN.md). From this directory on Linux:

```sh
python3 run.py --image "$IMAGE" --data "$MATRICES" --baseline "$PRISTINE" \
  --output "$NEW_OUTPUT"
```

Omit `--case` for the whole suite, or repeat it to select cases:

| ID | `--case` | What decides the result |
|---|---|---|
| Control | `control` | Read back the survivor's deduplicated union and verify retirement of the loser. |
| M1 | `source_read_failure`, `retired_source` | Check both original postings after a failed or stale attempt. |
| M2 | `local_candidate_busy`, `remote_candidate_busy` | Observe lock contention and rescheduling of the same source. |
| M3 | `candidate_read_failure` | Verify both postings and release of both locks. |
| M4 | `survivor_put_failure`, `survivor_reply_lost` | Distinguish a failed Put from a committed Put whose reply was lost. |
| M5 | `loser_delete_failure`, `loser_reply_lost` | Inspect the surviving union and whether peers still expose the loser. |
| M6 | `lease_holder_crash`, `lease_holder_crash_after_delete` | Kill the holder; probe stale writes and unlocks both after expiry and after restarting the lock owner. This is not a membership takeover. |
| M7 | `delay_delete`, `duplicate_delete`, `reorder_delete` | Verify that peers retire the loser and stale delivery does not revive it. |

`python3 -B -m unittest test_merge_oracle` exercises the evaluator without Docker;
it does not run the fault cases.
