# GitHub Copilot Instructions for `microsoft/SPTAG`

Follow [`AGENTS.md`](../AGENTS.md) and [`docs/CI-CD.md`](../docs/CI-CD.md):

1. **Correctness & Memory Safety**:
   - Run `./Tools/ci/run_local_ci.sh --suite quick` (and `--suite asan` when
     touching pointers, concurrency, or SPANN dynamic layers).
   - New C++ unit suites in `Test/src/*.cpp` and Python tests in `Test/python/`
     are discovered automatically; do not hardcode whitelists in workflows.
2. **SIFT10M Pre-PR vs Post-PR Performance Evidence (Required for Engine Changes)**:
   - If you modify any file under `AnnService/`, `CMakeLists.txt`,
     `GPUSupport/`, or `Wrappers/`, run
     `./Tools/ci/run_local_ci.sh --suite record-sift10m --scratch-dir <LARGE_SCRATCH_DIR>`
     locally after your final code edit so both Pre-PR (Base) and Post-PR
     (Candidate) are measured on the same host across
     `sift10m-fileio-layer1-matched` and `sift10m-fileio-layer2`, then commit
     `ci-evidence/sift10m-fileio/` in your PR. See [`docs/CI-CD.md`](../docs/CI-CD.md).
3. **Customizing Merge Policy**:
   - Edit [`.github/ci-merge-instructions.md`](ci-merge-instructions.md) or
     [`Tools/ci/gate-policy.json`](../Tools/ci/gate-policy.json) only when the
     user explicitly requests changing CI merge thresholds or criteria.
