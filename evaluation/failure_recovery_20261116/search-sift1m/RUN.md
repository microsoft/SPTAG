# Running the Search acceptance suite

Use a local Linux Docker daemon with a bridge network, writable data volume, PID cgroups and container pause support. Set `DATA` to an existing writable directory. From the repository root, prepare the standard SIFT1M base, queries and truth, then build the native binary against the Debian ABI of the PD/TiKV test runtime. The `sptag-twelve-final:f6d02` runtime image must already be available locally.

```sh
bench=evaluation/failure_recovery_20261116/search-sift1m
curl -fL https://ann-benchmarks.com/sift-128-euclidean.hdf5 -o "$DATA/sift.hdf5"
echo "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984  $DATA/sift.hdf5" | sha256sum -c -
python3 -m venv "$DATA/venv"
"$DATA/venv/bin/pip" install h5py
"$DATA/venv/bin/python" "$bench/dataset.py" "$DATA/sift.hdf5" "$DATA/matrices"
docker build --target failure-tests -t sptag-search-sift1m:local .
python3 "$bench/run.py" --image sptag-search-sift1m:local \
    --data "$DATA/matrices" --output "$DATA/sift-run-001"
```

The output directory must **not exist**. Each run uses its own labeled internal network, containers, TiKV data directory, key prefix and index. No host ports, Docker socket in containers, or daemon-wide stop/prune. Set `--cpus`, `--worker-memory`, `--build-memory`, `--timeout` (per case) or `--build-timeout` for the host. A watchdog expiry is never counted as a product timeout.

The build container exits before search. One independent control uses exactly three worker containers and a separate dispatcher, querying the full 1M-vector index with all 10k official queries. Every case starts a fresh three-worker/dispatcher group on the same saved index and PD/TiKV. Workers partition the **queries**, not the base. In the 30-query cases, worker 0 runs IDs 0–9; workers 1 and 2 run 10–19 and 20–29. Each case has a pre-fault run and retry of the same queries. An optional `--min-recall` sets an absolute control floor. The default requires nonzero official recall, not a particular ANN quality target.

| Case | Required observations at the dispatcher during the fault |
|---|---|
| `search_s1_store_error` | Worker 0 pre-read DiskIOFail packet; two healthy successes |
| `search_s1_store_reply_lost` | Worker 0 post-read DiskIOFail packet; two healthy successes |
| `search_s1_store_disconnect` | Owned TiKV stopped during posting RPC; two healthy successes; target storage-error packet (possibly late) |
| `search_s1_store_deadline` | Owned TiKV paused, posting BatchGet gRPC `DEADLINE_EXCEEDED`; two healthy successes. A prompt target DiskIOFail packet requires caller `storage`; a target error packet after dispatch expiry requires caller `timeout` with node 1 missing. |
| `search_s2_resource_rejection` | Worker 0 thread constructor reports EAGAIN under PID cap, error packet; two healthy successes |
| `search_s2_node_crash` | Worker 0 is killed inside a posting read. Two workers reply and the dispatch times out. S1 does not require eviction at the request deadline. |
| `search_s3_dispatch_result_lost` | Worker 0 completed query, suppressed outbound result; two healthy successes; dispatch timeout |

During shared storage outages, the runner waits for the healthy workers’ replies before changing TiKV. After a crash the retry uses a **new** dispatcher and worker group against the persisted index. This is not live failover. Other cases restore the affected resource and retry on the same group.

For S2 disconnect, keep TiKV offline through the target worker's terminal
result. `first/before-reconnect.json` records the stopped store and the
target's result, or `target: null` if it was still absent at observation.
A failed BatchGet or expired dispatcher wait alone does not establish S2.
For both outages, after starting/unpausing that same container, a separate
`sift-store-probe` client reads a layer-zero posting in the run's build prefix.
It must match the pre-fault head, byte count and hash before the controller
publishes `first/restored`. Only the probe polls; the original workers receive
one round-2 Search, without client warmup or a query retry loop.
For S4, compare the actual public wait return against the required
successful-worker count and outcome, separately from the packets. The driver
records `WaitForDispatchResult` directly, including partial replies on timeout.

`verdict.json` gives the suite status and paths to per-case verdicts. Native round and worker JSON files, event streams, raw dispatcher logs, `controller.jsonl`, and `manifest.json` retain the evidence. With two healthy replies, an explicit error and a timeout both retain two timings; the public outcome distinguishes them. Historical timing-only waits discarded partial samples on timeout. Worker recall@10 is the fraction of top-10 official neighbors returned, with ranked IDs compared against the independent control on identical query IDs. These IDs are observed at workers, not returned in dispatch packets. Index invariants cover cardinality, head mapping and 16 sampled postings; not a full database comparison. `VIOLATION` is a failed acceptance check; `HARNESS_ERROR` means the run or evidence could not establish the check. Both yield nonzero exit.

Oracle unit tests (not integration evidence): `python3 -B -m unittest discover -s "$bench" -p test_acceptance.py`.
