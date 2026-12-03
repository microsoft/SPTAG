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
| `linux-baseline` | Release build (`FOLLY=OFF, TBB=ON`), standalone C++ SDK, Python SDK (`Test/python`), CLI save/load/search, exact-truth tie-breaking (`exact_truth`), SIFT lifecycle profile/guard tests, core C++ unit suites, and the SPANN `FILEIO` dynamic-layer growth/shrink/merge suite (`FileIOLayerTest`) |
| `linux-asan` | AddressSanitizer (`USE_ASAN=ON`) build and execution across concurrent map, helper, and dynamic-layer `FILEIO` grow/shrink/merge workloads to catch heap/stack overflows and use-after-free bugs |
| `linux-feature-matrix` | Parallel feature builds and tests for **`TIKV=ON`** (`TiKVIOTest` + `DynamicLayerTest` mock cluster/routing suite with regenerated `kvproto`) and **`RABITQ=ON`** (`RaBitQQuantizerTest`) |
| `pr-ab-perf-gate` | Checks out both PR `base` and `head` on the same VM, runs interleaved `SPFreshTest/BenchmarkFromConfig` trials across **FILEIO Layer 1** and **FILEIO Layer 2**, enforces Recall@5 and telemetry invariants, checks QPS / P95 latency / insert throughput ratios, and publishes a Base-vs-PR Markdown table to the GitHub Actions Summary |

## 2. Tier 2: Self-Hosted Real SIFT Performance Gate (`sift-benchmark.yml`)

Workflow: [`.github/workflows/sift-benchmark.yml`](../.github/workflows/sift-benchmark.yml) —
runs on a dedicated Linux machine labeled `[self-hosted, linux, x64, sptag-perf]`
with local SIFT `.u8bin` vectors:

- **Triggers**:
  - **PR label**: add label `run-sift-perf` to any in-repository PR to run the
    standard SIFT suite (`sift32k-dynamic-lifecycle` + `sift1m-fileio-layer1` +
    `sift1m-fileio-layer2`), or `run-sift-10m` to run the full 10M matched
    Layer-1 and Layer-2 evaluations. Fork PRs are blocked from executing on the
    self-hosted runner for safety.
  - **Protected branch push**: runs automatically on pushes to `main` and
    `users/qiazh/pre-merge-tikv-bugfix`.
  - **Manual dispatch (`Actions -> SIFT Performance & Lifecycle Gate`)**: select
    any individual profile (`sift32k-dynamic-lifecycle`, `sift1m-fileio-layer1`,
    `sift1m-fileio-layer2`, `sift10m-fileio-layer1-matched`,
    `sift10m-fileio-layer2`, `sift10m-both`).
- **Baseline comparison & cleanup**:
  - `sift10m-fileio-layer1-matched` and `sift10m-fileio-layer2` mirror the
    configurations and compare directly against the committed baselines in
    [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](../evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md)
    and [`evaluation/2026-11-09-sift10m-fileio-layer2`](../evaluation/2026-11-09-sift10m-fileio-layer2/README.md).
  - Concurrency is serialized (`cancel-in-progress: false`) so two benchmarks
    never contend for CPU or disk IO on the same host.
  - Generated multi-GB index directories are automatically removed after
    archiving `summary.md`, `summary.json`, `output.json`, and `saved-indexloader.ini`.

## 3. Registering a Self-Hosted Runner (One-Time Setup)

1. In GitHub, open **`Settings -> Actions -> Runners -> New self-hosted runner`**
   (Linux x64), download/extract the runner into a dedicated folder (for example
   `~/actions-runner`), and configure it with the `sptag-perf` label:
   ```bash
   ./config.sh --url https://github.com/microsoft/SPTAG --token <TOKEN> --labels sptag-perf
   ```
2. Point the runner at your local SIFT `.u8bin` directory (`sift-first-11m.u8bin`
   or `sift-first-10m.u8bin` plus `query.10k.u8bin`):
   ```bash
   ./Tools/ci/setup_self_hosted_runner.sh ~/actions-runner \
     /home/qiazh/SPTAG/benchmark-output/sift11m-auto-lifecycle/input
   ```
3. Start the runner (interactive `./run.sh` or background service
   `sudo ./svc.sh install && sudo ./svc.sh start`).

## 4. Enforcing Branch Protection (Blocking Broken Merges)

In GitHub **`Settings -> Rules -> Rulesets`** (targeting `main` and
`users/qiazh/pre-merge-tikv-bugfix`), enable **Require status checks to pass**
and add:

- `documentation`
- `linux-baseline`
- `linux-asan`
- `linux-feature-matrix (tikv-mock)`
- `linux-feature-matrix (rabitq)`
- `pr-ab-perf-gate`
