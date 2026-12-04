# Agent Instructions for `microsoft/SPTAG`

This repository enforces a **hybrid CI/CD verification model** combining live
GitHub Cloud correctness/sanitizer gates with **committer-local SIFT10M
performance evidence** and unattended AI merge review.

## 1. Local Correctness & Unit Test Workflow

- Run the unified local check before pushing:
  ```bash
  ./Tools/ci/run_local_ci.sh --suite quick
  ```
- When adding new tests:
  - **C++ unit tests**: add `Test/src/<Name>Test.cpp` (or add enabled cases to
    existing suites). [`Tools/ci/discover_tests.py`](Tools/ci/discover_tests.py)
    discovers and executes them automatically in CI.
  - **Custom benchmarks**: add `Tools/ci/profiles/<name>.json`; see
    [`docs/CI-CD.md`](docs/CI-CD.md).

## 2. Mandatory SIFT10M Performance Evidence Rule (Core Engine Changes)

GitHub-hosted 4-vCPU runners execute all correctness, ASAN, TiKV-mock, and
RaBitQ unit tests, while **performance gating** uses the two full-scale SIFT10M
`FILEIO` profiles:

- [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md) (`Layers=1`)
- [`evaluation/2026-11-09-sift10m-fileio-layer2`](evaluation/2026-11-09-sift10m-fileio-layer2/README.md) (`Layers=2`)

Whenever your changes touch **`AnnService/`**, **`CMakeLists.txt`**,
**`GPUSupport/`**, or **`Wrappers/`**, you **MUST** execute the SIFT10M evidence
recorder on your local machine **after finalizing all code edits** and commit
the generated [`ci-evidence/sift10m-fileio/`](docs/CI-CD.md) directory with your
PR:

```bash
./Tools/ci/run_local_ci.sh --suite record-sift10m
git add ci-evidence/sift10m-fileio
```

### Important Invariants

1. **Do NOT edit engine files after recording**: `ci-evidence/sift10m-fileio/provenance.json`
   binds to the exact `source_tree_sha256` of `AnnService/`, `CMakeLists.txt`,
   `GPUSupport/`, and `Wrappers/`. Even a 1-byte code edit after recording will
   fail the cloud `sift10m-perf-evidence-gate` check.
2. **Disk headroom**: if the repository disk has `< 140 GiB` free, pass
   `--scratch-dir <PATH_ON_LARGE_DISK_OR_SHM>` so temporary 10M indexes are
   built on scratch storage and automatically deleted after `check_count`
   verification.
3. **Never fabricate or hand-edit files under `ci-evidence/`**: GitHub Cloud CI
   verifies `artifacts.sha256`, `source_tree_sha256`, canonical BigANN SIFT10M
   input/truth SHA256s, all 22 query-round percentile invariants, 10-batch
   throughput equations, and `check_count` 10M bijection logs before invoking
   [`Tools/ci/ai_merge_gate.py`](Tools/ci/ai_merge_gate.py).
