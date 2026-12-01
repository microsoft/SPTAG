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
must be new. Pass `--case` multiple times or omit it to run all nine supported
cases; `--help` lists them. By default *every* case gets an isolated Docker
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
These cases select the synchronous remote-apply path. They do not certify the
asynchronous WAL path, split/merge routing, reassign contention, client API,
or ingestion of the entire 100k pool.
