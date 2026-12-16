# CI/CD Rules, Adding Custom Tests, and AI Auto-Merge Guide

[Documentation index](README.md) | [Contributing guide](../CONTRIBUTING.md) |
[Benchmark methodology](Benchmarking.md) | [Evaluation reports](../evaluation/README.md)

SPTAG enforces a **hybrid automated verification pipeline** combining live
GitHub Cloud correctness/sanitizer gates, **same-host Pre-PR vs Post-PR SIFT10M
performance evidence**, and **unattended AI review & auto-merge** so rapid
commits are verified for correctness, memory safety, and real-world recall and
latency without manual line-by-line policing.

---

## 1. Pipeline Overview (Two-Tier Gates + AI Auto-Merge)

On every push and pull request, [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)
runs the following pipeline automatically:

| Stage | Job | Where it runs | What it verifies |
| --- | --- | --- | --- |
| **Tier 1: Correctness** | `documentation` | GitHub Cloud | Markdown link/heading/fence checks (`Tools/check-docs.mjs`), shell syntax, offline SHA256 & metric verification of published SIFT10M/1M reports, and CI unit tests |
| **Tier 1: Correctness** | `linux-baseline` | GitHub Cloud | Release default build (`MULTITENANT=OFF`), C++/Python SDKs & CLI cross-process reload, `MULTITENANT=OFF` legacy server & unsupported-RPC rejection (`Test/python/test_multitenant_off.py`), `exact_truth` tie-breaking, **auto-discovered C++ unit suites**, and the **SPANN `FILEIO` dynamic-layer grow/shrink/merge suite** |
| **Tier 1: Correctness** | `linux-asan` | GitHub Cloud | AddressSanitizer (`-DUSE_ASAN=ON`) across concurrent containers, SPANN dynamic-layer workloads, and `-DMULTITENANT=ON` concurrent `ReadEpoch` / LRU eviction / delete-reclaim tests |
| **Tier 1: Correctness** | `linux-feature-matrix` | GitHub Cloud | Parallel builds and tests for `TIKV=ON` (`TiKVIOTest` + `DynamicLayerTest`), `RABITQ=ON` (`RaBitQQuantizerTest`), and `MULTITENANT=ON` (`SPTAGTenantTest`, `SPTAGTiKVClientTest`, and `Test/tenant_smoke.py`) |
| **Tier 2: Performance Evidence** | `sift10m-perf-evidence-gate` | Committer host $\rightarrow$ Cloud verification | When core engine paths change, verifies `ci-evidence/sift10m-fileio/` (**same-host Pre-PR Base vs Post-PR Candidate** across `sift10m-fileio-layer1-matched` and `sift10m-fileio-layer2`): checks `base_source_tree_sha256` & `source_tree_sha256`, canonical BigANN 10M hashes, all 22 query rounds, 10 insert batches, and `check_count` 10M bijection |
| **Final Audit & Merge** | `ai-merge-gate` | GitHub Cloud (`github-copilot-cli`) | Evaluates all job statuses and the 11-phase / 10-batch paired SIFT10M series against [`.github/ci-merge-instructions.md`](../.github/ci-merge-instructions.md): **filters isolated single-batch host jitter and rejects any genuine recall, search-latency, QPS, or insertion regression**, updating a sticky PR comment and auto-merging passing PRs |

---

## 2. How to Follow the CI/CD Rules When Opening a PR

> AI coding agents (GitHub Copilot, Claude Code, Codex, etc.) automatically read
> [`AGENTS.md`](../AGENTS.md) and [`.github/copilot-instructions.md`](../.github/copilot-instructions.md)
> and follow these exact steps. Human contributors follow the same workflow.

### Case A: Docs, Tests, or Tooling Only (No Core Engine Diff)

If your PR does **not** touch `AnnService/`, `CMakeLists.txt`, `GPUSupport/`, or
`Wrappers/`, **no SIFT10M run is required**. Run the fast local check and open
your PR:

```bash
./Tools/ci/run_local_ci.sh --suite quick
# Or inside a clean Ubuntu 24.04 container if your host toolchain differs:
./Tools/ci/run_local_ci.sh --docker --suite quick
```

### Case B: Core Engine Changes (`AnnService/`, `CMakeLists.txt`, `GPUSupport/`, `Wrappers/`)

**Step 1 — Finalize code edits and run fast local correctness + ASAN checks**

```bash
./Tools/ci/run_local_ci.sh --suite quick
./Tools/ci/run_local_ci.sh --suite asan
```

**Step 2 — Record same-host Pre-PR vs Post-PR SIFT10M evidence on a scratch disk**

Once all C++/CMake edits are final, point `--scratch-dir` to a partition with
`>= 140 GiB` free space (for example `/raid/$USER/sift10m-ci`) and run:

```bash
./Tools/ci/run_local_ci.sh --suite record-sift10m --scratch-dir /raid/$USER/sift10m-ci
```

This single command automatically:
1. Downloads and SHA256-verifies `sift-first-10m.u8bin` (~1.22 GiB via HTTP
   `Range`) and `query.10k.u8bin` via [`Tools/ci/prepare_sift_data.py`](../Tools/ci/prepare_sift_data.py)
   if not already present, and generates/caches the exact 11-phase 10M ground truth;
2. Checks out the target base commit (`merge-base`, Pre-PR) in a temporary
   worktree and builds both Pre-PR `base/SPTAGTest` and Post-PR `Release/SPTAGTest`
   + `check_count`;
3. Executes **Pre-PR (Base)** and **Post-PR (Candidate)** back-to-back on the
   same machine for both [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](../evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md)
   and [`evaluation/2026-11-09-sift10m-fileio-layer2`](../evaluation/2026-11-09-sift10m-fileio-layer2/README.md),
   verifies `[0, 10,000,000)` live IDs and 100K inserted metadata bijection via
   `check_count`, and immediately deletes the multi-GB temporary indexes;
4. Writes the compact compressed evidence bundle (~300 KB) into
   `ci-evidence/sift10m-fileio/` bound to both `base_source_tree_sha256` and
   `source_tree_sha256`.

> **Important**: Do **not** modify any files under `AnnService/`,
> `CMakeLists.txt`, `GPUSupport/`, or `Wrappers/` after recording — even a
> 1-byte edit changes `source_tree_sha256` and fails cloud verification.

**Step 3 — Commit `ci-evidence/sift10m-fileio/` with your code and push**

```bash
git add ci-evidence/sift10m-fileio
git commit -m "feat: your change with SIFT10M Pre-PR vs Post-PR evidence"
git push
```

To request AI audit comments *without* unattended merging on a work-in-progress
PR, mark the PR as **Draft** or add label `hold` / `do-not-merge` / `wip`.

---

## 3. How to Add Your Own Tests (Zero Framework Edits)

### A. Adding a C++ Unit Test

Create `Test/src/MyFeatureTest.cpp` (or add an enabled `BOOST_AUTO_TEST_CASE` to
an existing suite):

```cpp
#include "inc/Test.h"

BOOST_AUTO_TEST_SUITE(MyFeatureTest)

BOOST_AUTO_TEST_CASE(BasicBehavior)
{
    BOOST_CHECK_EQUAL(1 + 1, 2);
}

BOOST_AUTO_TEST_SUITE_END()
```

- **No `CMakeLists.txt` edit needed** (`Test/src/*.cpp` is globbed automatically).
- **No workflow edit needed** ([`Tools/ci/discover_tests.py`](../Tools/ci/discover_tests.py)
  discovers and executes all enabled suites/cases not listed in
  [`Tools/ci/test-exclusions.json`](../Tools/ci/test-exclusions.json)).
- Run locally: `./Tools/ci/run_local_ci.sh --suite unit`.

### B. Adding a Python Unit Test

Create `Test/python/test_<feature>.py` using `unittest.TestCase`. Both local and
cloud CI discover and run it automatically via `unittest discover`.

### C. Adding a Custom Benchmark Profile (`Tools/ci/profiles/<name>.json`)

Drop a single JSON file into `Tools/ci/profiles/` — no Python or GitHub Actions
YAML edits required:

#### Option 1: Custom SPANN / SPFresh Configuration (`"kind": "spfresh"`)

See [`Tools/ci/profiles/sift1m-fileio-layer1.json`](../Tools/ci/profiles/sift1m-fileio-layer1.json).
You can customize `layers`, `value_type`, `dimension`, `dist_calc_method`,
`ini_overrides`, `"suites"` tags, and declarative `"rules"`, for example
`Tools/ci/profiles/sift1m-merge24-check4096.json`:

```json
{
  "kind": "spfresh",
  "description": "SIFT 1M with MergeThreshold=24 and MaxCheck=4096",
  "suites": ["pr-standard-suite"],
  "layers": 2,
  "value_type": "UInt8",
  "dimension": 128,
  "dist_calc_method": "L2",
  "base_vectors": 990000,
  "insert_vectors": 10000,
  "batch_num": 10,
  "num_queries": 2000,
  "top_k": 5,
  "build_threads": 32,
  "search_threads": 16,
  "insert_threads": 8,
  "append_threads": 16,
  "max_check": 4096,
  "min_free_gib": 35,
  "min_recall": 0.945,
  "baseline_report": null,
  "ini_overrides": {
    "BuildSSDIndex": {
      "MergeThreshold": 24
    }
  },
  "rules": [
    { "metric": "final_p95_ms", "op": "<=", "value": 15.0, "severity": "block" }
  ]
}
```

#### Option 2: Any Custom Script or Executable (`"kind": "custom-command"`)

Have your script or binary write a JSON object of metrics to `{metrics_json}`
and declare acceptance rules in `Tools/ci/profiles/my-custom-bench.json`:

```json
{
  "kind": "custom-command",
  "description": "Custom recall and peak RSS memory benchmark",
  "suites": ["pr-standard-suite"],
  "command": [
    "python3",
    "Examples/python/my_bench.py",
    "--binary", "{binary}",
    "--output", "{metrics_json}"
  ],
  "rules": [
    { "metric": "recall_at_10",  "op": ">=", "value": 0.96, "severity": "block" },
    { "metric": "search_p95_ms", "op": "<=", "value": 8.0,  "severity": "block" },
    { "metric": "peak_rss_gib",  "op": "<=", "value": 4.0,  "severity": "block" }
  ]
}
```

Run locally or in CI:

```bash
./Tools/ci/run_local_ci.sh --suite sift --profile my-custom-bench
```

#### Built-in Multi-Tenant Suites & Performance Gate

Because `-DMULTITENANT=ON` is an opt-in CMake feature requiring RocksDB, CI
verifies both the default `MULTITENANT=OFF` path (`linux-baseline`) and explicit
`MULTITENANT=ON` builds (`linux-feature-matrix` + `linux-asan`), plus an
in-process `tenantperf` query & dynamic `Insert` resource/recall/A-B benchmark
profile
([`Tools/ci/profiles/multitenant-sift-gate.json`](../Tools/ci/profiles/multitenant-sift-gate.json))
covering all-resident vs single-tenant `Legacy` SPANN, constrained-LRU dirty
snapshot eviction, uncheckpointed `_exit(0)` crash + WAL (`recovery_log`) replay,
read-only reopen thread reclamation, and same-host `Base` vs `PR` A/B query and
insert ratios:

```bash
# Full C++ MultiTenant + PostingBackends + TiKVPostingClient + CLI/server smoke:
./Tools/ci/run_local_ci.sh --suite multitenant

# Multi-tenant ASAN concurrency, ReadEpoch retirement, and LRU eviction checks:
./Tools/ci/run_local_ci.sh --suite multitenant-asan

# In-process tenantperf query + dynamic Insert + LRU/WAL + Base-vs-PR A-B gate:
./Tools/ci/run_local_ci.sh --suite multitenant-ab --perf-mode hard
```

---

## 4. Customizing Metrics & AI Auto-Merge Criteria

Unattended PR review and auto-merge are controlled by two versioned files:

1. **Natural-language AI review instructions**:
   [`.github/ci-merge-instructions.md`](../.github/ci-merge-instructions.md) —
   defines how the AI auditor uses the 11-phase query series (`round2_series`)
   and 10-batch insert series (`insert_series`) to filter isolated host spikes
   and **reject any genuine regression** in Recall@5, Search Latency
   (`Mean / P50 / P95 / P99`), QPS, or insertion throughput.
2. **Declarative quantitative floor & auto-merge settings**:
   [`Tools/ci/gate-policy.json`](../Tools/ci/gate-policy.json) — configures
   `automerge` (`enabled`, `merge_method`, `min_ai_confidence`, `hold_labels`,
   `required_jobs`) and metric floor rules (`>=`, `<=`, `==`). During PR runs,
   `ai-merge-gate` loads policy files from the **target base branch** when
   present so an unreviewed PR cannot silently weaken its own merge bar.

### LLM & GitHub Repository Settings

- **Zero-secret default**: `ai-merge-gate` uses GitHub Actions' built-in
  `GITHUB_TOKEN` with `permissions: copilot-requests: write` to invoke
  **GitHub Copilot CLI** (`@github/copilot -s --no-ask-user` with zero tool
  permissions). If org policy requires a user-billed token, set repository
  secret `COPILOT_GITHUB_TOKEN`.
- **Custom OpenAI / Azure AI Foundry endpoint (optional)**: set repository
  variables `AI_MERGE_API_URL`, `AI_MERGE_MODEL` and secret `AI_MERGE_API_KEY`.
- **Enabling unattended PR merge in GitHub**:
  1. In **`Settings -> General`**, enable **`Allow auto-merge`**.
  2. In **`Settings -> Actions -> General -> Workflow permissions`**, select
     **`Read and write permissions`** (or configure secret `AUTOMERGE_TOKEN`).
  3. In **`Settings -> Rules -> Rulesets`**, require status checks:
     - `documentation`
     - `linux-baseline`
     - `linux-asan`
     - `linux-feature-matrix (tikv-mock, -DTIKV=ON -DRABITQ=OFF, TiKVIOTest:DynamicLayerTest)`
     - `linux-feature-matrix (rabitq, -DTIKV=OFF -DRABITQ=ON, RaBitQQuantizerTest)`
     - `linux-feature-matrix (multitenant, -DROCKSDB=ON -DMULTITENANT=ON -DTIKV=ON -DRABITQ=ON, MultiTenant:PostingBackends:TiKVPostingClient)`
     - `sift10m-perf-evidence-gate`
     - `ai-merge-gate`

---

## 5. Optional: Attaching a Dedicated Self-Hosted Benchmark Runner

In addition to committer-local evidence recording,
[`.github/workflows/sift-benchmark.yml`](../.github/workflows/sift-benchmark.yml)
supports running same-host Pre-PR vs Post-PR SIFT suites on a dedicated Linux
x64 server when labeled `run-sift-perf` / `run-sift-10m` or dispatched manually:

```bash
./Tools/ci/setup_self_hosted_runner.sh ~/actions-runner --install-runner --download-sift 11m
cd ~/actions-runner
./config.sh --url https://github.com/microsoft/SPTAG --token <TOKEN> --labels sptag-perf
sudo ./svc.sh install && sudo ./svc.sh start
```
