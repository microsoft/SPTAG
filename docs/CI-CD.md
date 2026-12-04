# GitHub CI/CD: Automated Correctness and SIFT Performance Gates

[Documentation index](README.md) | [Benchmark methodology](Benchmarking.md) |
[Evaluation reports](../evaluation/README.md)

SPTAG uses a two-tier GitHub Actions pipeline so rapid commits and pull requests
are automatically verified for memory safety, multi-backend compilation,
dynamic-layer correctness, and SIFT recall/latency/throughput regressions before
merging.

## 1. Tier 1: GitHub-Hosted PR & Push Gate (`ci.yml`)

Workflow: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) — runs
automatically on every `push` and `pull_request` on `ubuntu-24.04` without
external infrastructure:

| Job | What it validates |
| --- | --- |
| `documentation` | Markdown link/heading/fence checks (`Tools/check-docs.mjs`), shell syntax, offline verification of all published SIFT10M/SIFT1M reports (`Tools/ci/sift_eval_gate.py verify-published`), and evaluation/CI Python unit tests |
| `linux-baseline` | Release build (`FOLLY=OFF, TBB=ON`), standalone C++ SDK, Python SDK (`Test/python`), CLI save/load/search, exact-truth tie-breaking (`exact_truth`), SIFT lifecycle profile/guard tests, and **zero-config auto-discovered** C++ unit suites + SPANN `FILEIO` dynamic-layer suite (`Tools/ci/discover_tests.py`) |
| `linux-asan` | AddressSanitizer (`USE_ASAN=ON`) build and execution across concurrent map, helper, and dynamic-layer `FILEIO` grow/shrink/merge workloads to catch heap/stack overflows and use-after-free bugs |
| `linux-feature-matrix` | Parallel feature builds and tests for **`TIKV=ON`** (`TiKVIOTest` + `DynamicLayerTest` mock cluster/routing suite with regenerated `kvproto`) and **`RABITQ=ON`** (`RaBitQQuantizerTest`) |
| `sift10m-perf-evidence-gate` | When engine files (`AnnService/`, `CMakeLists.txt`, `GPUSupport/`, `Wrappers/`) change, verifies committed local-agent SIFT10M evidence (`ci-evidence/sift10m-fileio/`) for **both** [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](../evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md) and [`evaluation/2026-11-09-sift10m-fileio-layer2`](../evaluation/2026-11-09-sift10m-fileio-layer2/README.md): checks `source_tree_sha256` code binding, `artifacts.sha256`, canonical BigANN 10M hashes, 22-round/10-batch telemetry invariants, and `check_count` 10M bijection |
| `ai-merge-gate` | Audits all CI job results and verified SIFT10M benchmark reports against [`.github/ci-merge-instructions.md`](../.github/ci-merge-instructions.md) and [`Tools/ci/gate-policy.json`](../Tools/ci/gate-policy.json) via **GitHub Copilot CLI** (`copilot-requests: write`) or custom OpenAI/Azure AI Foundry endpoints, posts a sticky PR review report, and **automatically merges passing PRs** pinned to `head_sha` |

## 2. Hybrid Performance Workflow: Committer-Agent Local SIFT10M + Cloud Verification

Full-scale SIFT10M `FILEIO` Layer-1 and Layer-2 benchmarks require >100 GiB of
scratch SSD/tmpfs and multi-core hardware that exceed GitHub-hosted 4-vCPU VMs.
Instead of shrinking PR performance gates down to toy synthetic datasets:

1. **Committer's Agent runs SIFT10M locally** (guided automatically by
   [`AGENTS.md`](../AGENTS.md) and [`.github/copilot-instructions.md`](../.github/copilot-instructions.md)):
   ```bash
   # Auto-downloads 10M SIFT if missing, runs Layer-1 & Layer-2 + check_count, deletes multi-GB indexes,
   # and writes ~250 KB verifiable evidence into ci-evidence/sift10m-fileio/
   ./Tools/ci/run_local_ci.sh --suite record-sift10m
   git add ci-evidence/sift10m-fileio
   ```
   *(If `/` has limited space, pass `--scratch-dir /path/on/large/disk`.)*
2. **GitHub Cloud `sift10m-perf-evidence-gate` verifies authenticity in seconds**:
   - Recomputes `source_tree_sha256` across `AnnService/`, `CMakeLists.txt`,
     `GPUSupport/`, and `Wrappers/`. Editing even 1 byte of C++ code after
     recording invalidates the evidence immediately.
   - Verifies `artifacts.sha256`, official BigANN 10M / query / exact-truth
     hashes, all 22 query rounds, 10 insert batches, and `check_count` `[0, 10M)`
     live ID & metadata bijection, then compares directly against
     [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](../evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md)
     and [`evaluation/2026-11-09-sift10m-fileio-layer2`](../evaluation/2026-11-09-sift10m-fileio-layer2/README.md).
3. **Optional Self-Hosted Runner (`sift-benchmark.yml`)**:
   Workflow [`.github/workflows/sift-benchmark.yml`](../.github/workflows/sift-benchmark.yml)
   remains available if you also attach a dedicated `[self-hosted, linux, x64, sptag-perf]`
   machine (triggered via PR labels `run-sift-perf` / `run-sift-10m`, protected
   branch pushes, or manual dispatch):

- **Triggers**:
  - **PR label**: add label `run-sift-perf` to any in-repository PR to run the
    standard SIFT suite (`sift32k-dynamic-lifecycle` + `sift1m-fileio-layer1` +
    `sift1m-fileio-layer2`), or `run-sift-10m` to run the full 10M matched
    Layer-1 and Layer-2 evaluations. Fork PRs are blocked from executing on the
    self-hosted runner for safety.
  - **Protected branch push**: runs automatically on pushes to `main` and
    `users/qiazh/pre-merge-tikv-bugfix`.
  - **Manual dispatch (`Actions -> SIFT Performance & Lifecycle Gate`)**: select
    a suite or pass any drop-in `custom_profile` name from `Tools/ci/profiles/`.
    If SIFT `.u8bin` files are missing on the runner, `auto_download_sift=true`
    automatically fetches and SHA256-verifies the exact byte range from public
    BigANN.
- **Baseline comparison & cleanup**:
  - `sift10m-fileio-layer1-matched` and `sift10m-fileio-layer2` mirror the
    configurations and compare directly against the committed baselines in
    [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](../evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md)
    and [`evaluation/2026-11-09-sift10m-fileio-layer2`](../evaluation/2026-11-09-sift10m-fileio-layer2/README.md).
  - Concurrency is serialized (`cancel-in-progress: false`) so two benchmarks
    never contend for CPU or disk IO on the same host.
  - Generated multi-GB index directories are automatically removed after
    archiving `summary.md`, `summary.json`, `output.json`, and `saved-indexloader.ini`.

## 3. Running Locally & Setting Up a New Benchmark Machine

### A. One-Command Local Reproduction (`run_local_ci.sh`)

Anyone can run the exact CI gates locally without copying YAML commands:

```bash
# Default quick gate: docs + Release build + auto-discovered C++/Python unit + dynamic-layer tests
./Tools/ci/run_local_ci.sh

# Run inside a clean Ubuntu 24.04 Docker container matching GitHub Actions (Tools/ci/Dockerfile)
./Tools/ci/run_local_ci.sh --docker --suite quick

# Run AddressSanitizer or Base-vs-HEAD A/B performance gate locally
./Tools/ci/run_local_ci.sh --suite asan
./Tools/ci/run_local_ci.sh --suite ab --base-ref HEAD~1

# Run a real SIFT profile (automatically downloads & SHA256-verifies 1M SIFT if missing!)
./Tools/ci/run_local_ci.sh --suite sift --profile sift1m-fileio-layer1
```

To pre-download and SHA256-verify public SIFT / BigANN slices (`1m` ~128 MiB,
`10m` ~1.22 GiB, or `11m` ~1.34 GiB via HTTP Range requests) on any machine:

```bash
python3 Tools/ci/prepare_sift_data.py --scale 10m --output-dir /data/sift
```

### B. One-Command Self-Hosted Runner Bootstrap (`setup_self_hosted_runner.sh`)

On a brand-new Linux x64 server, a single command downloads the official GitHub
Actions runner binary, downloads & SHA256-verifies the SIFT dataset, and writes
`<runner>/.env`:

```bash
./Tools/ci/setup_self_hosted_runner.sh ~/actions-runner --install-runner --download-sift 11m
cd ~/actions-runner
./config.sh --url https://github.com/microsoft/SPTAG --token <TOKEN> --labels sptag-perf
sudo ./svc.sh install && sudo ./svc.sh start
```

## 4. Adding Your Own Unit Tests or Benchmarks (Zero Framework Edits)

### A. Adding a C++ or Python Unit Test

- **C++**: Create `Test/src/MyFeatureTest.cpp` with `BOOST_AUTO_TEST_SUITE(MyFeatureTest)`
  (or add an enabled `BOOST_AUTO_TEST_CASE` to an existing suite). `Test/CMakeLists.txt`
  compiles `Test/src/*.cpp` automatically, and [`Tools/ci/discover_tests.py`](../Tools/ci/discover_tests.py)
  discovers and runs every enabled suite/case not listed in
  [`Tools/ci/test-exclusions.json`](../Tools/ci/test-exclusions.json).
- **Python**: Create `Test/python/test_my_feature.py` or `Tools/ci/test_my_gate.py`;
  `unittest discover` runs it automatically.

### B. Adding a Custom Benchmark Profile (`Tools/ci/profiles/<name>.json`)

Drop a single JSON file into `Tools/ci/profiles/` — no Python or workflow edits
needed:

1. **Custom SPANN/SPFresh configuration** (`"kind": "spfresh"`): see
   [`Tools/ci/profiles/sift1m-fileio-layer1.json`](../Tools/ci/profiles/sift1m-fileio-layer1.json).
   Supports `layers`, `value_type`, `dimension`, `dist_calc_method`,
   `ini_overrides` (`{"BuildSSDIndex": {"MergeThreshold": 24}}`), `"suites"`
   tags, and custom `"rules"`.
2. **Any custom script or C++ binary** (`"kind": "custom-command"`): write any
   script that outputs a JSON object to `{metrics_json}` and declare metric
   rules directly in `Tools/ci/profiles/my-custom-bench.json`:

   ```json
   {
     "kind": "custom-command",
     "description": "Custom recall and memory ceiling check",
     "suites": ["pr-standard-suite"],
     "command": ["python3", "Examples/python/my_bench.py", "--output", "{metrics_json}"],
     "rules": [
       { "metric": "recall_at_10", "op": ">=", "value": 0.96, "severity": "block" },
       { "metric": "peak_rss_gib", "op": "<=", "value": 4.0,  "severity": "block" }
     ]
   }
   ```

   Run locally or in CI with:
   ```bash
   ./Tools/ci/run_local_ci.sh --suite sift --profile my-custom-bench
   ```

## 5. Customizing Metrics & AI Instructions for Unattended Auto-Merge

Unattended PR review and auto-merge is controlled by two human-editable files:

1. **Natural-language AI review instructions**:
   [`.github/ci-merge-instructions.md`](../.github/ci-merge-instructions.md) —
   defines how the AI auditor weighs recall, latency/throughput trade-offs,
   shared-VM cloud jitter, custom benchmark outputs, and policy-tampering checks.
2. **Declarative quantitative floor & auto-merge config**:
   [`Tools/ci/gate-policy.json`](../Tools/ci/gate-policy.json) — defines
   `automerge` settings (`enabled`, `merge_method`, `min_ai_confidence`,
   `hold_labels`, `required_jobs`) and metric rules (`>=`, `<=`, `==`, `block`
   vs `warn` vs `perf`).

### LLM & GitHub Permissions Setup

- **Zero-config default**: `ai-merge-gate` uses GitHub Actions' built-in
  `GITHUB_TOKEN` with `permissions: copilot-requests: write` to invoke
  **GitHub Copilot CLI** (`@github/copilot` in non-interactive `-s --no-ask-user`
  mode with zero tool permissions). If org policy requires a user-billed token,
  set secret `COPILOT_GITHUB_TOKEN` (fine-grained PAT with `Copilot Requests`).
- **Custom OpenAI / Azure AI Foundry override (optional)**: set repository
  variables `AI_MERGE_API_URL`, `AI_MERGE_MODEL` and secret `AI_MERGE_API_KEY`.
- **Enabling unattended PR merge**:
  1. In **`Settings -> General`**, enable **`Allow auto-merge`**.
  2. In **`Settings -> Actions -> General -> Workflow permissions`**, select
     **`Read and write permissions`** (or configure repository secret
     `AUTOMERGE_TOKEN` with a classic PAT / GitHub App token if org policy
     keeps `GITHUB_TOKEN` read-only or requires independent PR approval).
  3. Add label `hold` / `do-not-merge` / `wip` (or mark PR as Draft) whenever
     you want the AI audit comment *without* automatic merging.
  4. In **`Settings -> Rules -> Rulesets`**, require status checks:
     - `documentation`
     - `linux-baseline`
     - `linux-asan`
     - `linux-feature-matrix (tikv-mock, -DTIKV=ON -DRABITQ=OFF, TiKVIOTest:DynamicLayerTest)`
     - `linux-feature-matrix (rabitq, -DTIKV=OFF -DRABITQ=ON, RaBitQQuantizerTest)`
     - `sift10m-perf-evidence-gate`
     - `ai-merge-gate`
