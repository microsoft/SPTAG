# Compound Split/Merge owner loss (P4–P7 / M4–M7)

**Blocked at the first requested cut, not a behavioral verdict.** The four
private logical-host executions paused on either side of *physical retirement*.
None held the writer on either side of a durable structural decision.

From this directory (Python 3.9+, no Docker, credentials or external endpoint):

```
python -B replay.py
python -B -m unittest discover -s . -p test_compound.py
```

`replay.py` reads the pinned [raw archive](../logical-hosts/recorded/receipts.tar.gz),
not the recorded verdicts. Exit **2** means authenticated-by-digest receipts
but an unmet boundary; **1** means bad/incomplete evidence. There is no
switch to convert a blocked run into a pass. Output includes run, probe and
snapshot identities. This replays evidence of native startup, not a new
native execution. The original controller used private internal networking,
no published ports, disjoint disks, seed-only replacements and a surviving
caller, observer and TiKV. It armed a *generic* posting-delete pause; even a
hit would not by itself identify a reclaim by the interrupted structural job.

| Recorded cut (owner's injected event) | Writes observed before kill | Subject 150 in post-kill TiKV scan | Replacement's mapped missing head / missing prior live records |
|---|---|---|---|
| `split.children-written` | children 752, 513 | present | none / 0 |
| `insert.split-parent-deleted` | children 757, 513 | absent | 150 / 223 |
| `merge.before-loser-cleanup` | survivor 431 | present | none / 0 |
| `merge.loser-deleted` | survivor 431 | absent | 150 / 0 |

Each has one verified non-OOM SIGKILL of the paused owner, publication
version 0, and a fresh replacement reaching `after-normal-recovery`, with no
injected replacement delete. Independent raw scans before and after reopen
were equal. The 223 count is set difference of exact live VID/version/vector
records in mapped postings, **not** erased TiKV records. See
[`probe.inc`](../logical-hosts/probe.inc) (`SetWorker`, `WaitForRing`,
`Idle`, six-second observation) and [`run.py`](../logical-hosts/run.py).

## What actually runs in production

Paths below are relative to `AnnService/inc/Core/SPANN/` in this checkout.

* `ExtraDynamicSearcher.h:1845–1898,2069–2080,2140–2156,2195–2239`:
  Split's compensation list is process-local. The remote branch writes
  `Stage::Begin` and clears it on remote success **before** source deletion
  and HeadSync (also on exhausted failure); it does not check the WAL write
  result. New local children don't go through that branch. `Distributed/SplitWAL.h`
  encodes IDs, remote owner, time and stage, with `Write`/`Clear` but no
  scanner/reclaimer. The stage enum/comment about GC is not a consumer or a
  decision. Deleting by child head ID could erase a reused/existing posting.
* `ExtraDynamicSearcher.h:2486–2558,2612–2618`: both Merge branches overwrite
  the elected survivor at its current key, change the loser's local head map,
  delete the loser key, then later publish Delete. The job-local selected
  IDs and merged bytes do not survive as a discoverable intent/outcome.
* `ExtraDynamicSearcher.h:979–1023`; `Distributed/HeadSyncLog.h:101–138`:
  topology is grouped by owner; local entry writes, snapshot publication and
  version advance are separate, and remote publication is delegated. A log
  version is neither a structural commit nor a job-keyed publication receipt.
* `ExtraDynamicSearcher.h:620–673,812–886,3474–3499`: `SetWorker` constructs
  SplitWAL, starts **HeadSync** reconciliation and invokes
  `RecoverPendingBatchAppendWAL` (receiver append work). The load-time WAL
  loop replays vector assignments. None of these dispatches an unfinished
  Split/Merge job. These call paths, not a timeout or an empty key scan, are
  the reason there is no native structural cleanup to interrupt here.

## Executable acceptance contract

[`decision.py`](decision.py) separates evidence/coverage errors from witnessed
safety errors. `exercise(hosts, op, side)` is the kill-order gate for each of
`split`/`merge` × `pre`/`post`. **There is deliberately no current positive
native binding.** The `Plan`, `View` and `Pause` types are in-memory oracle
inputs, not proposed wire encodings or a test-authored decision log.

The binding must be a reviewed decoder of actual product receipts. It must
bound waits, verify private internal networking/no exposed ports, disjoint
worker disks and stable shared store, correlate held native job scopes with
immutable process/container identities, and verify kills by ID, exit 137 and
non-OOM state. Start both replacements from independent cold seeds, never
the owner's disk or the caller's plan. Read all affected shard publications
and generation-qualified keys independently in the held interval. The
quiescent fixture inventories unrelated generations before mutation. Collect
the baseline live rows from native reads **before** staging. The binder may
pause/resume native work; it may not write decisions, progress or postings.

1. Hold at the **actual conditional decision operation**, immediately before,
   or after confirmed durable success but before any associated publication.
   The store must positively identify the prepared or committed job, plan,
   staged contents and authoritative old/new references respectively.
2. Replace only after verifying that cut. A prepared job may abort or commit;
   a committed one may only finish forward. Hold the replacement in that
   job's native conditional reclaim **after storage success and before
   recording progress**. Compare raw reads immediately before/after: exactly
   the intended abandoned/retired generation went away; it is still pending.
   Only then authorize the second crash. Do not kill on an idle interval,
   an unscoped `storage.delete.*` event, or a marker supplied by the caller.
3. Independent final scans and serving projections from the second replacement
   and peer must agree on one decision, exact live records and all stable
   events, with no pending work, orphan, duplicate publication or damage to
   unrelated generations. A missing witness is not evidence of success or loss.

## Minimum production delta to make the cuts meaningful (not implemented)

Use the [existing structural recovery contract](../DISTRIBUTED_JOB_ROUTING_DESIGN.md)
at the two mutation sites above. Persist a discoverable job ID, expected
input generations, staged generation references and exact per-shard events
*before* destructive writes. Keep old references readable. At a single
conditional durable linearization point verify expected generations and the
provided grant, choose the new live references and record pending event IDs;
resolve an ambiguous reply by job ID. Readers/writers must honor those
references, including when a Merge overwrites a survivor or Split reuses an
existing head. A marker Put alongside today's in-place operations is not atomic.

On normal worker startup after routing and valid authorization are available,
discover unfinished jobs from shared storage. Allow abort/reclaim or commit
for prepared jobs; committed jobs publish by stable ID and finish forward.
Condition each mutation on the job/grant and exact generation, wait for
reader safety before reclaim, and advance durable progress idempotently even
after a lost delete reply. A newer write at the same head must survive. Keep
a durable outcome or equivalent proof after clearing pending work. Add the
three job-scoped observation points above to this path, not to the scheduler.
An authorized recovery grant is an **input** to this design, not something a
ring position, process identity or test runner can issue. No membership or
control-plane change is part of this harness.
