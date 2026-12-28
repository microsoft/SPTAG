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
                         distributed, distributed-containers, distributed-tikv, sift10m-distributed,
                         asan, tikv-mock, rabitq, record-sift10m, verify-sift10m, ab, sift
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
  docker build -t "$IMAGE_TAG" -f "$REPO_ROOT/Tools/ci/Dockerfile" "$REPO_ROOT"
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

build_baseline() {
  echo "=== Building Release Rust binaries & test suites (jobs=$JOBS) ==="
  rustc -Vv
  RUSTFLAGS="${RUSTFLAGS:--D warnings}" cargo build --release --bins -j "$JOBS"
  RUSTFLAGS="${RUSTFLAGS:--D warnings}" cargo test --release --no-run -j "$JOBS"
}

build_tree_sptagtest() {
  local wt="$1"
  local bdir="$2"
  if [ -f "$wt/Cargo.toml" ]; then
    CARGO_TARGET_DIR="$bdir" cargo build --release --bin SPTAGTest --manifest-path "$wt/Cargo.toml" -j "$JOBS" >&2
    echo "$bdir/release/SPTAGTest"
  else
    git -C "$wt" submodule update --init ThirdParty/zstd >&2
    cmake -S "$wt" -B "$bdir" "${GENERATOR_ARGS[@]}" "${CMAKE_EXTRA_ARGS[@]}" \
      -DCMAKE_BUILD_TYPE=Release -DFOLLY=OFF -DTBB=ON -DSPDK=OFF -DROCKSDB=OFF -DTIKV=OFF -DGPU=OFF -DRABITQ=OFF \
      -DLIBRARYONLY=OFF >&2
    cmake --build "$bdir" --target SPTAGTest --parallel "$JOBS" >&2
    echo "$wt/Release/SPTAGTest"
  fi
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
  python3 -m unittest discover -s evaluation/2026-11-05-sift10m-tikv-pool16-cq8 -p 'test_*.py' -v
  python3 -m unittest discover -s Tools/ci -p 'test_*.py' -v
}

run_unit() {
  build_baseline
  echo "=== [unit] Running exact_truth tie-breaking & CLI quickstart checks ==="
  EXACT_TRUTH_BIN="$REPO_ROOT/target/release/exact_truth" \
    python3 -m unittest discover -s evaluation/2026-11-05-sift10m-tikv-pool16-cq8 -p 'test_reproduce.py' -k exact_truth -v
  if command -v node >/dev/null 2>&1; then
    node Tools/quickstart.mjs target/release
  fi
  echo "=== [unit] Auto-discovering & running Rust unit tests ==="
  cargo test --release --lib
  python3 Tools/ci/discover_tests.py --binary "$REPO_ROOT/target/release/SPTAGTest" \
    --mode unit --working-dir "$WORK_DIR/unit-cwd" --run
  echo "=== [unit] Running DedupCandidateTest visibility & max-heap suite ==="
  cargo test --release --test DedupCandidateTest
}

run_dynamic_layer() {
  build_baseline
  echo "=== [dynamic-layer] Running SPANN FILEIO dynamic SPFresh split/merge/recovery suite ==="
  cargo test --release --test SPFreshTest
}

run_asan() {
  echo "=== [asan] Building and running Rust Nightly AddressSanitizer suite ==="
  if rustup toolchain list | grep -q '^nightly'; then
    ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:strict_string_checks=1" \
    RUSTFLAGS="-Zsanitizer=address" \
      cargo +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
      --test CommonHelperTest --test IniReaderTest --test ConcurrentHashMapTest --test DedupCandidateTest --test DistributedTest
  else
    echo "WARN: nightly toolchain not installed; install via 'rustup toolchain install nightly -c rust-src' for ASAN."
    cargo test --release --test CommonHelperTest --test IniReaderTest --test ConcurrentHashMapTest --test DedupCandidateTest
  fi
}

run_tikv_mock() {
  build_baseline
  python3 Tools/ci/discover_tests.py --binary "$REPO_ROOT/target/release/SPTAGTest" \
    --only-suite TiKVIOTest --only-suite SPFreshTest --run
}

run_rabitq() {
  build_baseline
  python3 Tools/ci/discover_tests.py --binary "$REPO_ROOT/target/release/SPTAGTest" \
    --only-suite RaBitQQuantizerTest --only-suite ReconstructIndexSimilarityTest --run
}

run_distributed() {
  RUSTFLAGS="${RUSTFLAGS:--D warnings}" cargo test --release --lib \
    --test DistributedTest \
    --test DistributedFaultRecoveryTest \
    --test TiKVIOTest \
    --test MultiIndexExperiment \
    -- --test-threads=1
}

run_sift10m_distributed() {
  build_baseline
  RUSTFLAGS="${RUSTFLAGS:--D warnings}" cargo build --release --bin distributed --bin indexbuilder
  if [ ! -f "$SIFT_DATA_DIR/sift-first-10m.u8bin" ] && \
     [ ! -f "$SIFT_DATA_DIR/sift-first-11m.u8bin" ] && \
     [ ! -f "$SIFT_DATA_DIR/bigann_base.u8bin" ]; then
    echo "=== [sift10m-distributed] SIFT10M dataset not found in $SIFT_DATA_DIR; auto-downloading 10M ==="
    python3 Tools/ci/prepare_sift_data.py --scale 10m --output-dir "$SIFT_DATA_DIR"
  fi
  local dist_work="$WORK_DIR/sift10m-distributed"
  if [ -n "$SCRATCH_DIR" ]; then
    dist_work="$SCRATCH_DIR/sift10m-distributed"
  fi
  local cache_arg=()
  if [ -d "$(dirname "$SIFT_DATA_DIR")/sift10m-ci-cache" ]; then
    cache_arg=(--cache-dir "$(dirname "$SIFT_DATA_DIR")/sift10m-ci-cache")
  elif [ -n "$SCRATCH_DIR" ]; then
    cache_arg=(--cache-dir "$SCRATCH_DIR/sift-cache")
  fi
  python3 Tools/ci/sift_eval_gate.py sift-profile \
    --profile sift10m-distributed-scaling \
    --binary "$REPO_ROOT/target/release/SPTAGTest" \
    --exact-truth-binary "$REPO_ROOT/target/release/exact_truth" \
    --sift-data-dir "$SIFT_DATA_DIR" \
    "${cache_arg[@]}" \
    --work-dir "$dist_work" \
    --perf-mode "$PERF_MODE"
}

run_distributed_containers() {
  echo "=== [distributed-containers] Running Multi-Container Docker Distributed & Fault-Injection CI ==="
  python3 Tools/ci/run_distributed_container_ci.py \
    --repo-root "$REPO_ROOT" \
    --output-json "$WORK_DIR/distributed-containers-report.json"
}

run_ab() {
  build_baseline
  mkdir -p "$WORK_DIR/ab"
  BASE_BIN="$REPO_ROOT/target/release/SPTAGTest"
  if [ -n "$BASE_REF" ]; then
    echo "=== [ab] Building comparison base ref: $BASE_REF ==="
    BASE_WT="$WORK_DIR/base-worktree"
    rm -rf "$BASE_WT" "$WORK_DIR/base-build"
    git worktree prune
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$BASE_WT" "$BASE_REF"
    trap 'git worktree remove --force "$BASE_WT" >/dev/null 2>&1 || true' EXIT
    BASE_BIN="$(build_tree_sptagtest "$BASE_WT" "$WORK_DIR/base-build")"
  fi
  python3 Tools/ci/sift_eval_gate.py ab-compare \
    --base-binary "$BASE_BIN" \
    --pr-binary "$REPO_ROOT/target/release/SPTAGTest" \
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
      --binary "$REPO_ROOT/target/release/SPTAGTest" \
      --exact-truth-binary "$REPO_ROOT/target/release/exact_truth" \
      --sift-data-dir "$SIFT_DATA_DIR" \
      --work-dir "$WORK_DIR/sift/$PROFILE" \
      --perf-mode "$PERF_MODE"
  else
    python3 Tools/ci/sift_eval_gate.py sift-profile \
      --profile-file "$PROFILE_FILE" \
      --binary "$REPO_ROOT/target/release/SPTAGTest" \
      --exact-truth-binary "$REPO_ROOT/target/release/exact_truth" \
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
  for candidate_target in origin/users/zhangt/main-rust origin/users/qiazh/pre-merge-tikv-bugfix origin/main origin/master; do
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
  local base_wt="$WORK_DIR/sift10m-base-wt"
  local base_bdir="$WORK_DIR/sift10m-base-build"
  rm -rf "$base_wt" "$base_bdir"
  git worktree prune
  GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$base_wt" "$resolved_base_sha"
  trap 'git worktree remove --force "${base_wt:-}" >/dev/null 2>&1 || true' EXIT
  local base_bin
  base_bin="$(build_tree_sptagtest "$base_wt" "$base_bdir")"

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
    --base-repo-root "$base_wt" \
    --base-commit "$resolved_base_sha" \
    --base-binary "$base_bin" \
    --binary "$REPO_ROOT/target/release/SPTAGTest" \
    --exact-truth-binary "$REPO_ROOT/target/release/exact_truth" \
    --count-checker-binary "$REPO_ROOT/target/release/check_count" \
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
  tikv-mock) run_tikv_mock ;;
  rabitq) run_rabitq ;;
  distributed) run_distributed ;;
  distributed-containers) run_distributed_containers ;;
  distributed-tikv) bash Tools/ci/run_real_tikv_ci.sh ;;
  sift10m-distributed) run_sift10m_distributed ;;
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
    run_tikv_mock
    run_rabitq
    run_distributed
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
