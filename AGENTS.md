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
  - **Rust test suites**: add `Test/src/<Name>Test.rs` (or add `#[test]` cases
    to existing suites under `Test/src/*.rs`). [`Tools/ci/discover_tests.py`](Tools/ci/discover_tests.py)
    discovers and executes them automatically via `target/release/SPTAGTest` in CI.
  - **Custom benchmarks**: add `Tools/ci/profiles/<name>.json`; see
    [`docs/CI-CD.md`](docs/CI-CD.md).

## 2. Mandatory SIFT10M Performance Evidence Rule (Core Engine Changes)

GitHub-hosted 4-vCPU runners execute all correctness, ASAN, TiKV-mock, and
RaBitQ unit tests, while **performance gating** uses the two full-scale SIFT10M
`FILEIO` profiles:

- [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md) (`Layers=1`)
- [`evaluation/2026-11-09-sift10m-fileio-layer2`](evaluation/2026-11-09-sift10m-fileio-layer2/README.md) (`Layers=2`)

Whenever your changes touch **`AnnService/`**, **`Cargo.toml`**,
**`Cargo.lock`**, or **`ThirdParty/kvproto/`**, you **MUST** execute the same-host
**Pre-PR (Base) vs Post-PR (Candidate)** SIFT10M evidence recorder on your local
machine **after finalizing all code edits** and commit the generated
[`ci-evidence/sift10m-fileio/`](docs/CI-CD.md) directory with your PR:

```bash
# Use --scratch-dir on a large SSD/RAID partition (>140 GiB free)
./Tools/ci/run_local_ci.sh --suite record-sift10m --scratch-dir /path/to/large-scratch
git add ci-evidence/sift10m-fileio
```

### Important Invariants

1. **Same-host Pre-PR vs Post-PR comparison**: `record-sift10m` automatically
   checks out the target base commit (`merge-base`), builds both Base and PR
   binaries, runs both back-to-back on `sift10m-fileio-layer1-matched` and
   `sift10m-fileio-layer2`, and records both `base_source_tree_sha256` and
   post-PR `source_tree_sha256`.
2. **Do NOT edit engine files after recording**: even a 1-byte code edit after
   recording will invalidate `source_tree_sha256` and fail the cloud
   `sift10m-perf-evidence-gate` check.
3. **Never fabricate or hand-edit files under `ci-evidence/`**: GitHub Cloud CI
   verifies `artifacts.sha256`, `base_source_tree_sha256`, `source_tree_sha256`,
   canonical BigANN SIFT10M input/truth SHA256s, all 22 query-round percentile
   invariants, 10-batch throughput equations, and `check_count` 10M bijection
   logs before invoking [`Tools/ci/ai_merge_gate.py`](Tools/ci/ai_merge_gate.py),
   which filters single-batch random noise and **rejects any genuine recall,
   search-latency, QPS, or insertion regression**.
