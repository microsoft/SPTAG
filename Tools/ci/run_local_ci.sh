#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Unified one-command local CI reproduction runner.
#
# Examples:
#   ./Tools/ci/run_local_ci.sh                          # Quick gate: docs + build + auto-discovered C++/Python unit + dynamic-layer
#   ./Tools/ci/run_local_ci.sh --suite unit             # Build + auto-discover & run all C++ and Python unit tests
#   ./Tools/ci/run_local_ci.sh --suite asan             # Build & run AddressSanitizer suite
#   ./Tools/ci/run_local_ci.sh --suite ab               # Build Base vs HEAD and run FILEIO Layer 1 & 2 A/B benchmark gate
#   ./Tools/ci/run_local_ci.sh --suite sift --profile sift1m-fileio-layer1   # Auto-download 1M SIFT if missing & run profile
#   ./Tools/ci/run_local_ci.sh --docker --suite quick   # Execute inside clean Ubuntu 24.04 Docker container

set -euo pipefail
export GIT_LFS_SKIP_SMUDGE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUITE="quick"
PROFILE="sift10m-fileio-layer1-matched"
PROFILE_FILE=""
BASE_REF=""
SCRATCH_DIR=""
USE_DOCKER=0
PERF_MODE="warn"
JOBS="${SPTAG_BUILD_JOBS:-}"
SIFT_DATA_DIR="${SPTAG_SIFT_DATA_DIR:-$REPO_ROOT/benchmark-output/sift11m-auto-lifecycle/input}"
WORK_DIR="$REPO_ROOT/.ci-local-out"

usage() {
  cat <<'EOF'
Usage: ./Tools/ci/run_local_ci.sh [options]

Options:
  --suite <name>         Suite to run: quick (default), all, docs, unit, dynamic-layer,
                         asan, multitenant, multitenant-asan, multitenant-ab,
                         tikv-mock, rabitq, record-sift10m, verify-sift10m, ab, sift
  --profile <name>       Benchmark profile name in Tools/ci/profiles/ (for --suite sift)
  --profile-file <path>  Custom benchmark profile JSON file (for --suite sift)
  --scratch-dir <dir>    Temporary scratch disk directory for 10M index files (for record-sift10m)
  --base-ref <git-ref>   Git ref to compare against in --suite ab / verify-sift10m
  --sift-data-dir <dir>  Directory for SIFT .u8bin files (auto-downloaded if missing)
  --perf-mode <mode>     Performance threshold mode: warn (default) or hard
  --jobs <N>             Parallel CMake build jobs (default: min(nproc, 16))
  --docker               Run inside reproducible Ubuntu 24.04 Docker container (Tools/ci/Dockerfile)
  -h, --help             Show this help message
EOF
}

ORIG_ARGS=("$@")
while [ "$#" -gt 0 ]; do
  case "$1" in
    --suite) SUITE="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --profile-file) PROFILE_FILE="$2"; shift 2 ;;
    --scratch-dir) SCRATCH_DIR="$2"; shift 2 ;;
    --base-ref) BASE_REF="$2"; shift 2 ;;
    --sift-data-dir) SIFT_DATA_DIR="$2"; shift 2 ;;
    --perf-mode) PERF_MODE="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --docker) USE_DOCKER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [ "$USE_DOCKER" -eq 1 ]; then
  CONTAINER_ARGS=()
  SKIP_NEXT=0
  for arg in "${ORIG_ARGS[@]}"; do
    if [ "$arg" = "--docker" ]; then
      continue
    fi
    CONTAINER_ARGS+=("$arg")
  done
  IMAGE_TAG="sptag-ci-ubuntu2404:local"
  echo "=== Building reproducible CI container ($IMAGE_TAG) ==="
  docker build -t "$IMAGE_TAG" -f "$REPO_ROOT/Tools/ci/Dockerfile" "$REPO_ROOT/Tools/ci"
  echo "=== Running inside container ($IMAGE_TAG) ==="
  exec docker run --rm \
    -u "$(id -u):$(id -g)" \
    -v "$REPO_ROOT:/workspace" \
    -w /workspace \
    -e HOME=/tmp \
    "$IMAGE_TAG" \
    bash ./Tools/ci/run_local_ci.sh "${CONTAINER_ARGS[@]}"
fi

cd "$REPO_ROOT"

if [ -n "$SCRATCH_DIR" ]; then
  mkdir -p "$SCRATCH_DIR"
  SCRATCH_DIR="$(realpath "$SCRATCH_DIR")"
  WORK_DIR="$SCRATCH_DIR/ci-work"
fi
mkdir -p "$WORK_DIR"

if [ -z "$JOBS" ]; then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$JOBS" -gt 16 ]; then JOBS=16; fi
fi

CMAKE_EXTRA_ARGS=()
CXX_PREFIX_FLAGS=()
if [ -n "${SPTAG_CMAKE_PREFIX_PATH:-}" ]; then
  CMAKE_EXTRA_ARGS+=("-DCMAKE_PREFIX_PATH=${SPTAG_CMAKE_PREFIX_PATH}")
  CXX_PREFIX_FLAGS+=("-isystem" "${SPTAG_CMAKE_PREFIX_PATH}/include" "-L${SPTAG_CMAKE_PREFIX_PATH}/lib" "-L${SPTAG_CMAKE_PREFIX_PATH}/lib/x86_64-linux-gnu")
elif [ -d "$HOME/.local/sptag-deps/usr" ]; then
  CMAKE_EXTRA_ARGS+=("-DCMAKE_PREFIX_PATH=$HOME/.local/sptag-deps/usr")
  CXX_PREFIX_FLAGS+=("-isystem" "$HOME/.local/sptag-deps/usr/include" "-L$HOME/.local/sptag-deps/usr/lib/x86_64-linux-gnu")
  export LD_LIBRARY_PATH="$HOME/.local/sptag-deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GENERATOR_ARGS=(-G Ninja)
fi

ensure_zstd() {
  if [ ! -f "$REPO_ROOT/ThirdParty/zstd/build/cmake/CMakeLists.txt" ]; then
    git submodule update --init ThirdParty/zstd
  fi
}

build_baseline() {
  ensure_zstd
  local bdir="$WORK_DIR/build-pr"
  echo "=== Building Release SPTAGTest + _SPTAG + exact_truth + check_count (jobs=$JOBS, build_dir=$bdir) ==="
  cmake -S . -B "$bdir" "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF \
    -DLIBRARYONLY=OFF
  cmake --build "$bdir" --target _SPTAG _SPTAGClient server indexbuilder indexsearcher SPTAGTest --parallel "$JOBS"
  g++ -O3 -std=c++20 -mavx2 -fopenmp -DTBB -IAnnService "${CXX_PREFIX_FLAGS[@]}" \
    evaluation/2026-11-05-sift10m-tikv-pool16-cq8/exact_truth.cpp \
    Release/libDistanceUtils.a \
    -o Release/exact_truth
  g++ -O3 -std=c++20 -mavx2 -fopenmp -DTBB -IAnnService "${CXX_PREFIX_FLAGS[@]}" \
    evaluation/2026-11-05-sift10m-tikv-pool16-cq8/check_count.cpp \
    Release/libSPTAGLibStatic.a Release/libDistanceUtils.a Release/libzstd.a \
    -ltbb -lnuma -lboost_filesystem -lboost_system -lboost_thread -lpthread -ldl \
    -o Release/check_count
}

run_docs() {
  echo "=== [docs] Verifying docs, shell scripts, published reports, and CI unit tests ==="
  if command -v node >/dev/null 2>&1; then
    node --test Tools/check-docs.test.mjs
    node Tools/check-docs.mjs
  else
    echo "WARN: node not installed locally; skipping Tools/check-docs.mjs (use --docker for full check)."
  fi
  bash -n build_spresh.sh Tools/ci/setup_self_hosted_runner.sh Tools/ci/run_local_ci.sh
  python3 Tools/ci/sift_eval_gate.py verify-published
  python3 -m unittest discover -s Tools/ci -p 'test_*.py' -v
}

run_unit() {
  build_baseline
  echo "=== [unit] Running Python SDK & SIFT contract unit tests ==="
  PYTHONPATH="$REPO_ROOT/Release:${PYTHONPATH:-}" python3 -m unittest discover -s Test/python -v
  EXACT_TRUTH_BIN="$REPO_ROOT/Release/exact_truth" \
    python3 -m unittest discover -s evaluation/2026-11-05-sift10m-tikv-pool16-cq8 -p 'test_reproduce.py' -k exact_truth -v
  SPTAG_TEST_BINARY="$REPO_ROOT/Release/SPTAGTest" \
    python3 -m unittest discover -s benchmark-output/sift11m-auto-lifecycle -p 'test_profile.py' -v
  echo "=== [unit] Auto-discovering & running C++ unit tests ==="
  python3 Tools/ci/discover_tests.py --binary "$REPO_ROOT/Release/SPTAGTest" \
    --mode unit --working-dir "$WORK_DIR/unit-cwd" --run
}

run_dynamic_layer() {
  build_baseline
  echo "=== [dynamic-layer] Auto-discovering & running SPANN FILEIO dynamic-layer suite ==="
  python3 Tools/ci/discover_tests.py --binary "$REPO_ROOT/Release/SPTAGTest" \
    --mode dynamic-layer --working-dir "$WORK_DIR/dyn-cwd" --run
}

run_asan() {
  ensure_zstd
  echo "=== [asan] Building and running AddressSanitizer suite ==="
  cmake -S . -B build-local-asan "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DUSE_ASAN=ON \
    -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$WORK_DIR/asan-bin" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$WORK_DIR/asan-bin" \
    -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$WORK_DIR/asan-bin"
  cmake --build build-local-asan --target SPTAGTest --parallel "$JOBS"
  ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:strict_string_checks=1" \
    "$WORK_DIR/asan-bin/SPTAGTest" \
    '--run_test=CommonHelperTest:IniReaderTest:ConcurrentHashMapTest:MultiTenantCoreTest:FileIOLayerTest/ShrinkPreScreensIneligibleDeletionsAndTargetRejections:FileIOLayerTest/OrdinaryMergeHonorsConfiguredThreshold:FileIOLayerTest/AutomaticOrdinaryMergeSmallWorkload' \
    --log_level=test_suite --color_output=no
}

run_multitenant() {
  ensure_zstd
  git submodule update --init ThirdParty/RaBitQOfficial
  (cd ThirdParty/kvproto && ./generate_cpp.sh)
  local mt_bdir="$WORK_DIR/build-multitenant"
  local mt_bin="$WORK_DIR/multitenant-bin"
  mkdir -p "$REPO_ROOT/Release" "$mt_bin"
  echo "=== [multitenant] Building MULTITENANT=ON + TIKV=ON + RABITQ=ON targets ==="
  cmake -S . -B "$mt_bdir" "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DGPU=OFF -DLARGEVID=OFF \
    -DLIBRARYONLY=OFF -DMULTITENANT=ON -DTIKV=ON -DRABITQ=ON \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$mt_bin" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$mt_bin" \
    -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$mt_bin"
  cmake --build "$mt_bdir" --target SPTAGTenantTest SPTAGTiKVClientTest tenanttool server _SPTAGClient --parallel "$JOBS"
  if [ -f "$REPO_ROOT/Release/SPTAGClient.py" ] && [ ! -f "$mt_bin/SPTAGClient.py" ]; then
    cp "$REPO_ROOT/Release/SPTAGClient.py" "$mt_bin/SPTAGClient.py"
  elif [ -f "$mt_bdir/Wrappers/SPTAGClient.py" ] && [ ! -f "$mt_bin/SPTAGClient.py" ]; then
    cp "$mt_bdir/Wrappers/SPTAGClient.py" "$mt_bin/SPTAGClient.py"
  fi
  OMP_NUM_THREADS=2 "$mt_bin/SPTAGTenantTest" --log_level=test_suite --color_output=no
  OMP_NUM_THREADS=2 "$mt_bin/SPTAGTiKVClientTest" --log_level=test_suite --color_output=no
  OMP_NUM_THREADS=2 python3 "$REPO_ROOT/Test/tenant_smoke.py" --bin-dir "$mt_bin"
}

run_multitenant_asan() {
  ensure_zstd
  local mt_asan_bdir="$WORK_DIR/build-multitenant-asan"
  local mt_asan_bin="$WORK_DIR/multitenant-asan-bin"
  echo "=== [multitenant-asan] Building and running multi-tenant ASAN concurrency & LRU suite ==="
  cmake -S . -B "$mt_asan_bdir" "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DUSE_ASAN=ON -DMULTITENANT=ON \
    -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$mt_asan_bin" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$mt_asan_bin" \
    -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$mt_asan_bin"
  cmake --build "$mt_asan_bdir" --target SPTAGTenantTest --parallel "$JOBS"
  OMP_NUM_THREADS=2 ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:strict_string_checks=1" \
    "$mt_asan_bin/SPTAGTenantTest" \
    '--run_test=MultiTenant/ConcurrentEpochReadersEvictionAndDeleteReclaimSafely:MultiTenant/LRUEvictionChurnStabilizesMemoryAndThreadsAcrossPasses:MultiTenant/ReadOnlyLoadDefersThreadsAndLocksAndCleanReopenSkipsLoad:MultiTenant/ConcurrentSearchInsertUnloadAndCheckpoint:PostingBackends/InProcessPostingBackendContract' \
    --log_level=test_suite --color_output=no
}

run_multitenant_ab() {
  ensure_zstd
  local resolved_base=""
  if [ -n "$BASE_REF" ]; then
    resolved_base="$BASE_REF"
  else
    resolved_base="$(resolve_default_base_sha)"
  fi
  mkdir -p "$WORK_DIR/multitenant-ab"
  SPTAG_MT_BASE_REF="$resolved_base" python3 Tools/ci/sift_eval_gate.py sift-profile \
    --profile multitenant-sift-gate \
    --binary "$REPO_ROOT/Tools/ci/multitenant_bench_gate.py" \
    --sift-data-dir "$SIFT_DATA_DIR" \
    --work-dir "$WORK_DIR/multitenant-ab" \
    --perf-mode "$PERF_MODE"
}

run_tikv_mock() {
  ensure_zstd
  (cd ThirdParty/kvproto && ./generate_cpp.sh)
  cmake -S . -B build-local-tikv "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DGPU=OFF \
    -DTIKV=ON -DRABITQ=OFF \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$WORK_DIR/tikv-bin" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$WORK_DIR/tikv-bin" \
    -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$WORK_DIR/tikv-bin"
  cmake --build build-local-tikv --target SPTAGTest --parallel "$JOBS"
  python3 Tools/ci/discover_tests.py --binary "$WORK_DIR/tikv-bin/SPTAGTest" \
    --only-suite TiKVIOTest --only-suite DynamicLayerTest --run
}

run_rabitq() {
  ensure_zstd
  git submodule update --init ThirdParty/RaBitQOfficial
  cmake -S . -B build-local-rabitq "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DGPU=OFF \
    -DTIKV=OFF -DRABITQ=ON \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$WORK_DIR/rabitq-bin" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$WORK_DIR/rabitq-bin" \
    -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$WORK_DIR/rabitq-bin"
  cmake --build build-local-rabitq --target SPTAGTest --parallel "$JOBS"
  python3 Tools/ci/discover_tests.py --binary "$WORK_DIR/rabitq-bin/SPTAGTest" \
    --only-suite RaBitQQuantizerTest --run
}

run_ab() {
  build_baseline
  mkdir -p "$WORK_DIR/ab"
  BASE_BIN="$REPO_ROOT/Release/SPTAGTest"
  if [ -n "$BASE_REF" ]; then
    echo "=== [ab] Building comparison base ref: $BASE_REF ==="
    BASE_WT="$WORK_DIR/base-worktree"
    rm -rf "$BASE_WT"
    git worktree prune
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$BASE_WT" "$BASE_REF"
    trap 'git worktree remove --force "$BASE_WT" >/dev/null 2>&1 || true' EXIT
    git -C "$BASE_WT" submodule update --init --reference "$REPO_ROOT/ThirdParty/zstd" ThirdParty/zstd
    cmake -S "$BASE_WT" -B "$WORK_DIR/base-build" "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
      -DCMAKE_BUILD_TYPE=Release -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF
    cmake --build "$WORK_DIR/base-build" --target SPTAGTest --parallel "$JOBS"
    BASE_BIN="$BASE_WT/Release/SPTAGTest"
  fi
  python3 Tools/ci/sift_eval_gate.py ab-compare \
    --base-binary "$BASE_BIN" \
    --pr-binary "$REPO_ROOT/Release/SPTAGTest" \
    --allow-broken-base \
    --work-dir "$WORK_DIR/ab" \
    --base-vectors 6000 \
    --insert-vectors 2000 \
    --batch-num 2 \
    --num-queries 200 \
    --layers 1 2 \
    --threads 2 \
    --repeats 2 \
    --max-check 1024 \
    --perf-mode "$PERF_MODE"
}

run_sift() {
  build_baseline
  mkdir -p "$WORK_DIR/sift"
  if [ -z "$PROFILE_FILE" ]; then
    case "$PROFILE" in
      multitenant-*) REQ_SCALE="" ;;
      *10m*) REQ_SCALE="10m" ;;
      *dynamic-lifecycle*) REQ_SCALE="11m" ;;
      *) REQ_SCALE="1m" ;;
    esac
    if [ -n "$REQ_SCALE" ] && [ ! -f "$SIFT_DATA_DIR/query.10k.u8bin" ] && [ ! -f "$SIFT_DATA_DIR/query.10K.u8bin" ]; then
      echo "=== [sift] SIFT dataset not found in $SIFT_DATA_DIR; auto-downloading scale=$REQ_SCALE ==="
      python3 Tools/ci/prepare_sift_data.py --scale "$REQ_SCALE" --output-dir "$SIFT_DATA_DIR"
    fi
    python3 Tools/ci/sift_eval_gate.py sift-profile \
      --profile "$PROFILE" \
      --binary "$REPO_ROOT/Release/SPTAGTest" \
      --exact-truth-binary "$REPO_ROOT/Release/exact_truth" \
      --sift-data-dir "$SIFT_DATA_DIR" \
      --work-dir "$WORK_DIR/sift/$PROFILE" \
      --perf-mode "$PERF_MODE"
  else
    python3 Tools/ci/sift_eval_gate.py sift-profile \
      --profile-file "$PROFILE_FILE" \
      --binary "$REPO_ROOT/Release/SPTAGTest" \
      --exact-truth-binary "$REPO_ROOT/Release/exact_truth" \
      --sift-data-dir "$SIFT_DATA_DIR" \
      --work-dir "$WORK_DIR/sift/custom" \
      --perf-mode "$PERF_MODE"
  fi
}

resolve_default_base_sha() {
  if [ -n "$BASE_REF" ]; then
    git rev-parse "$BASE_REF"
    return
  fi
  local head_sha
  head_sha="$(git rev-parse HEAD)"
  for candidate_target in origin/users/qiazh/pre-merge-tikv-bugfix origin/main origin/master; do
    if git rev-parse --verify "$candidate_target" >/dev/null 2>&1; then
      local mb
      mb="$(git merge-base HEAD "$candidate_target" 2>/dev/null || true)"
      if [ -n "$mb" ] && [ "$mb" != "$head_sha" ]; then
        echo "$mb"
        return
      fi
    fi
  done
  git rev-parse HEAD~1 2>/dev/null || echo "$head_sha"
}

run_record_sift10m() {
  build_baseline
  local resolved_base_sha
  resolved_base_sha="$(resolve_default_base_sha)"
  echo "=== [record-sift10m] Building Pre-PR Base SPTAGTest from commit $resolved_base_sha ==="
  SIFT10M_BASE_WT="$WORK_DIR/sift10m-base-wt"
  local base_bdir="$WORK_DIR/sift10m-base-build"
  rm -rf "$SIFT10M_BASE_WT" "$base_bdir"
  git worktree prune
  GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$SIFT10M_BASE_WT" "$resolved_base_sha"
  trap 'git worktree remove --force "$SIFT10M_BASE_WT" >/dev/null 2>&1 || true' EXIT
  git -C "$SIFT10M_BASE_WT" submodule update --init --reference "$REPO_ROOT/ThirdParty/zstd" ThirdParty/zstd
  cmake -S "$SIFT10M_BASE_WT" -B "$base_bdir" "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF \
    -DLIBRARYONLY=OFF
  cmake --build "$base_bdir" --target SPTAGTest --parallel "$JOBS"

  if [ ! -f "$SIFT_DATA_DIR/sift-first-10m.u8bin" ] && \
     [ ! -f "$SIFT_DATA_DIR/sift-first-11m.u8bin" ] && \
     [ ! -f "$SIFT_DATA_DIR/bigann_base.u8bin" ]; then
    echo "=== [record-sift10m] SIFT10M dataset not found in $SIFT_DATA_DIR; auto-downloading 10M ==="
    python3 Tools/ci/prepare_sift_data.py --scale 10m --output-dir "$SIFT_DATA_DIR"
  fi
  SCRATCH_ARGS=()
  if [ -n "$SCRATCH_DIR" ]; then
    SCRATCH_ARGS=(--scratch-dir "$SCRATCH_DIR/sift10m-runs")
  fi
  python3 Tools/ci/sift_eval_gate.py record-pr-evidence \
    --repo-root "$REPO_ROOT" \
    --base-repo-root "$SIFT10M_BASE_WT" \
    --base-commit "$resolved_base_sha" \
    --base-binary "$SIFT10M_BASE_WT/Release/SPTAGTest" \
    --binary "$REPO_ROOT/Release/SPTAGTest" \
    --exact-truth-binary "$REPO_ROOT/Release/exact_truth" \
    --count-checker-binary "$REPO_ROOT/Release/check_count" \
    --sift-data-dir "$SIFT_DATA_DIR" \
    --perf-mode "$PERF_MODE" \
    "${SCRATCH_ARGS[@]}"
  echo "=== Verifying recorded SIFT10M Pre-PR vs Post-PR evidence offline ==="
  python3 Tools/ci/sift_eval_gate.py verify-pr-evidence \
    --repo-root "$REPO_ROOT" \
    --base-sha "$resolved_base_sha" \
    --head-sha HEAD \
    --require-evidence \
    --output-dir "$WORK_DIR/verify-sift10m" \
    --perf-mode "$PERF_MODE"
}

run_verify_sift10m() {
  BASE_ARGS=(--require-evidence)
  if [ -n "$BASE_REF" ]; then
    BASE_ARGS=(--base-sha "$BASE_REF" --head-sha HEAD)
  fi
  python3 Tools/ci/sift_eval_gate.py verify-pr-evidence \
    --repo-root "$REPO_ROOT" \
    "${BASE_ARGS[@]}" \
    --output-dir "$WORK_DIR/verify-sift10m" \
    --perf-mode "$PERF_MODE"
}

case "$SUITE" in
  docs) run_docs ;;
  unit) run_unit ;;
  dynamic-layer) run_dynamic_layer ;;
  asan) run_asan ;;
  multitenant) run_multitenant ;;
  multitenant-asan) run_multitenant_asan ;;
  multitenant-ab) run_multitenant_ab ;;
  tikv-mock) run_tikv_mock ;;
  rabitq) run_rabitq ;;
  record-sift10m) run_record_sift10m ;;
  verify-sift10m) run_verify_sift10m ;;
  ab) run_ab ;;
  sift) run_sift ;;
  quick)
    run_docs
    run_unit
    run_dynamic_layer
    ;;
  all)
    run_docs
    run_unit
    run_dynamic_layer
    run_asan
    run_ab
    ;;
  *)
    echo "Unknown --suite '$SUITE'" >&2
    usage >&2
    exit 1
    ;;
esac

echo "=== Local CI suite '$SUITE' PASSED ==="
