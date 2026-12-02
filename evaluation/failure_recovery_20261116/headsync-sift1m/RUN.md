# Single-host HeadSync acceptance

Use the [Insert runbook](../insert-sift1m/RUN.md) to prepare the official
900k/100k SIFT split and, optionally, a pristine stopped PD/TiKV baseline.
Run on Linux with a **local** Docker engine and the test-enabled binary:

```sh
python3 run.py --image "$IMAGE" --data "$MATRICES" --baseline "$PRISTINE" \
  --case read_six_failure --output "$NEW_OUTPUT"
```

Repeat `--case` or omit it for the suite. All three native workers load the
same cold SIFT index and acknowledge the ring. Worker 0 invokes the product
`HeadSyncLog::Append` for locally owned subjects; these tests isolate HeadSync,
not the Split/Merge that normally generates the changes. Only product worker
callbacks apply entries. An independent native inspector reads raw TiKV
versions, ordered entry bytes and all three cursors after worker exit.

| Requirement | `--case` | Actual boundary and observation |
|---|---|---|
| Control / H2 | `control`, `no_notification` | One Delete with normal broadcast or no sender broadcast; the latter is omission, not network interception. |
| H1 | `publication_crash` | SIGKILL after the successful entry MultiPut and before version Put. Inspect both at the cut, restart the publisher, sample both readers, retry the same entry. |
| H1 | `commit_reply_lost` | Suppress the successful TiKV version Put reply in the writer's I/O adapter. Both readers must see the committed Delete before the same request is retried. A second durable version is a violation even if the Delete is idempotent. |
| H2 | `duplicate_notification`, `reordered_notification` | Send `[1,1,2]` or `[2,1]` as entries of one real HeadSyncRequest to worker 1. Check encoded order, receiver counts, ordered native apply events and durable cursors. This does not claim reordered TCP packets or prove notifications beat periodic polling. |
| H3 | `stale_checkpoint` | Native checkpoint after five Deletes, apply two more, then kill and restart worker 1 in `Recovery=true` mode. Check loaded head membership before attaching the worker, the first reapplied subject, both suffix Deletes, and a native SIFT query. |
| H4 (gap only) | `compacted_gap` | Hold worker 1's actual read of 6/7; verify another peer has reached 7, remove only entry 6 with real TiKV MultiDelete, release the read, and observe catch-up. No test-side snapshot or repair. |
| H4 (install interruption) | `snapshot_install_crash` | Three private worker disks. Remove entry 1 from the published 1–5 batch to establish a real installed base at 5. Remove 6 from 6–7, SIGKILL worker 1 at `headsync.snapshot-staged(7)`, restart the same container without changing its config or files. Compare every live head ID and vector with the untouched cold projection before `SetWorker`, after recovery at 7, and after ordinary replay of entry 8. Retain the cold, killed, and final disk manifests, native process epochs, and independently inspected TiKV contents. |
| H5 | `read_six_failure` | For worker 1 only, fail the real read of the durable 6/7 batch once. Hold its next read to inspect cursor 5 and both unchanged heads, then allow normal retry; Delete 6 must precede Delete 7. |
| H5 | `apply_six_failure` | Return an extra float in the first read of a valid Add 6, without changing TiKV. BKT rejects the wrong dimension for the unmapped VID; require its native error log. Check cursor and head visibility across failure and retry, including Delete 7. A paused or ignored hook is not an apply failure. |
| H6 | `checkpoint_crash` | Start with the completed checkpoint at 5. SIGKILL during a second native checkpoint at 7, after backend Checkpoint but before the new top heads are saved. Restart the same owned container in recovery mode; inspect heads, cursor, suffix order and queryability. |

**Coverage limits.** Current publication splits entries and version into two
writes and takes no stable event ID. Resolving one retry by reusing an orphan
slot does not establish atomic structural metadata or general deduplication.
`compacted_gap` measures only recovery across an observed gap. The install
interruption selector requires the snapshot-capable production revision;
its inspector also reopens worker 1's disk after acknowledged suffix 8,
without attaching a worker, and compares the full head state and cursor.
That selector does not attempt empty-disk bootstrap or test power loss.
H3/H6 use the real local checkpoint plus a separately durable cursor; the
harness does not pair them, rewind a cursor, reapply a Delete, repair a failed
Add or install a snapshot. These cases do not test a different host or prove
index-wide search quality.

A restart records the replacement's own ring membership separately from the
initial three ACKs (`worker-N/reopened-network.json`). If a stale dispatcher
connection prevents rejoin within 15 seconds, the benchmark does not fix that
connection. It still observes native replay and TiKV publication; H1 does not
certify restored service, whereas H3 requires rejoin as well as head recovery.

Missing injection/receipt, invalid cold state, ambiguous reopen error or
failed infrastructure is `HARNESS_ERROR`. Contradictory observed product
state after a witnessed cut is `VIOLATION`, including failure to converge
within the 15-second observation window (normal polling interval: 2 seconds).
`python -B -m unittest test_headsync_oracle` tests the evidence evaluator only.

**Registration in `FailureRecoveryCases.cpp`:** in `sift-headsync-*`, use
`Require(SiftHeadSyncCase(scenario), "unknown HeadSync case")` and dispatch
the three worker roles to `SiftHeadSyncWorker(pd, prefix, root, scenario,
role.back()-'0')`. Keep `SiftSplitDriver` and `SiftHeadSyncInspect` as before.

### Empty-disk logical-host continuation

```sh
python3 empty_install.py --image sha256:<exact-test-runtime-id> \
  --baseline "$PRISTINE" --output "$NEW_OUTPUT"
```

Only the origin publisher mounts a private copy of the cold SIFT index.
The controller gives each installer its own empty `/index` and private
`/case`, with no dataset or peer volume. It waits inside native staging at
cut 5, compacts entries 1–5 in live TiKV, obtains an independent readback,
then kills the installer. A different logical host opens from shared
state, replays 6–8, and a fresh reader reopens **its** disk. The verifier
compares every live head ID and 128-float vector, the loaded and observed
cursors, and native redo bytes. Hosts are Linux container namespaces on one
Docker engine; this is not physical-host loss, ring rejoin or power loss.
