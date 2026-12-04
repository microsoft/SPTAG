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

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUITE="quick"
PROFILE="sift1m-fileio-layer1"
PROFILE_FILE=""
BASE_REF=""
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
                         asan, tikv-mock, rabitq, ab, sift
  --profile <name>       Benchmark profile name in Tools/ci/profiles/ (for --suite sift)
  --profile-file <path>  Custom benchmark profile JSON file (for --suite sift)
  --base-ref <git-ref>   Git ref to compare against in --suite ab (default: HEAD~1 or HEAD)
  --sift-data-dir <dir>  Directory for SIFT .u8bin files (auto-downloaded if missing in --suite sift)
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

if [ -z "$JOBS" ]; then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$JOBS" -gt 16 ]; then JOBS=16; fi
fi

CMAKE_EXTRA_ARGS=()
if [ -n "${SPTAG_CMAKE_PREFIX_PATH:-}" ]; then
  CMAKE_EXTRA_ARGS+=("-DCMAKE_PREFIX_PATH=${SPTAG_CMAKE_PREFIX_PATH}")
elif [ -d "$HOME/.local/sptag-deps/usr" ]; then
  CMAKE_EXTRA_ARGS+=("-DCMAKE_PREFIX_PATH=$HOME/.local/sptag-deps/usr")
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
  echo "=== Building Release SPTAGTest + _SPTAG + exact_truth (jobs=$JOBS) ==="
  cmake -S . -B build-local-ci "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF \
    -DLIBRARYONLY=OFF
  cmake --build build-local-ci --target _SPTAG indexbuilder indexsearcher SPTAGTest --parallel "$JOBS"
  g++ -O3 -std=c++20 -mavx2 -fopenmp -DTBB -IAnnService \
    evaluation/2026-11-05-sift10m-tikv-pool16-cq8/exact_truth.cpp \
    Release/libDistanceUtils.a \
    -o Release/exact_truth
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
    '--run_test=CommonHelperTest:IniReaderTest:ConcurrentHashMapTest:FileIOLayerTest/ShrinkPreScreensIneligibleDeletionsAndTargetRejections:FileIOLayerTest/OrdinaryMergeHonorsConfiguredThreshold:FileIOLayerTest/AutomaticOrdinaryMergeSmallWorkload' \
    --log_level=test_suite --color_output=no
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
    git worktree add --detach "$BASE_WT" "$BASE_REF"
    trap 'git worktree remove --force "$BASE_WT" >/dev/null 2>&1 || true' EXIT
    git -C "$BASE_WT" submodule update --init ThirdParty/zstd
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
      *10m*) REQ_SCALE="10m" ;;
      *dynamic-lifecycle*) REQ_SCALE="11m" ;;
      *) REQ_SCALE="1m" ;;
    esac
    if [ ! -f "$SIFT_DATA_DIR/query.10k.u8bin" ] && [ ! -f "$SIFT_DATA_DIR/query.10K.u8bin" ]; then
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

case "$SUITE" in
  docs) run_docs ;;
  unit) run_unit ;;
  dynamic-layer) run_dynamic_layer ;;
  asan) run_asan ;;
  tikv-mock) run_tikv_mock ;;
  rabitq) run_rabitq ;;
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
