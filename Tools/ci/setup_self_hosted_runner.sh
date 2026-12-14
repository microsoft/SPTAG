#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Non-destructive helper to bootstrap a GitHub Actions self-hosted runner on any
# Linux x64 host for `.github/workflows/sift-benchmark.yml`.
#
# Usage:
#   ./Tools/ci/setup_self_hosted_runner.sh <RUNNER_DIR> [options]
#
# Examples:
#   # One-command setup on a brand-new server (installs runner binary + downloads 11M SIFT + writes .env):
#   ./Tools/ci/setup_self_hosted_runner.sh ~/actions-runner --install-runner --download-sift 11m
#
#   # Reuse existing runner dir and existing SIFT data directory:
#   ./Tools/ci/setup_self_hosted_runner.sh ~/actions-runner --sift-data-dir /data/sift

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./Tools/ci/setup_self_hosted_runner.sh <RUNNER_DIR> [options]

Options:
  --sift-data-dir <dir>        Directory containing SIFT .u8bin files
                               (default: <repo>/benchmark-output/sift11m-auto-lifecycle/input)
  --cache-dir <dir>            Cache directory for sliced prefixes and exact truth
                               (default: ~/.cache/sptag-ci-sift)
  --download-sift <1m|10m|11m> Automatically download & SHA256-verify SIFT dataset if missing
  --install-runner             Download & extract official GitHub Actions Linux x64 runner into <RUNNER_DIR>
  --runner-version <ver>       GitHub Actions runner version for --install-runner (default: 2.322.0)
  -h, --help                   Show this help message
EOF
}

if [ "$#" -lt 1 ]; then
  usage >&2
  exit 1
fi

if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  usage
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW_RUNNER_DIR="$1"
shift

SIFT_DATA_DIR="$REPO_ROOT/benchmark-output/sift11m-auto-lifecycle/input"
CACHE_DIR="$HOME/.cache/sptag-ci-sift"
DOWNLOAD_SCALE=""
INSTALL_RUNNER=0
RUNNER_VERSION="2.322.0"

# Backward compatibility with positional [SIFT_DATA_DIR] [CACHE_DIR]
if [ "$#" -ge 1 ] && [[ "$1" != --* ]]; then
  SIFT_DATA_DIR="$1"
  shift
  if [ "$#" -ge 1 ] && [[ "$1" != --* ]]; then
    CACHE_DIR="$1"
    shift
  fi
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --sift-data-dir) SIFT_DATA_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --download-sift) DOWNLOAD_SCALE="$2"; shift 2 ;;
    --install-runner) INSTALL_RUNNER=1; shift ;;
    --runner-version) RUNNER_VERSION="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [ "$INSTALL_RUNNER" -eq 1 ]; then
  mkdir -p "$RAW_RUNNER_DIR"
  RUNNER_DIR="$(realpath "$RAW_RUNNER_DIR")"
  if [ ! -f "$RUNNER_DIR/config.sh" ]; then
    TARBALL="actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz"
    URL="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/${TARBALL}"
    echo "Downloading GitHub Actions runner v${RUNNER_VERSION} into $RUNNER_DIR ..."
    curl -fsSL "$URL" -o "$RUNNER_DIR/$TARBALL"
    tar -xzf "$RUNNER_DIR/$TARBALL" -C "$RUNNER_DIR"
    rm -f "$RUNNER_DIR/$TARBALL"
  fi
else
  if [ ! -d "$RAW_RUNNER_DIR" ]; then
    echo "Error: RUNNER_DIR does not exist: $RAW_RUNNER_DIR (pass --install-runner to create & download)" >&2
    exit 1
  fi
  RUNNER_DIR="$(realpath "$RAW_RUNNER_DIR")"
fi

if [ -n "$DOWNLOAD_SCALE" ]; then
  mkdir -p "$SIFT_DATA_DIR"
  python3 "$REPO_ROOT/Tools/ci/prepare_sift_data.py" \
    --scale "$DOWNLOAD_SCALE" \
    --output-dir "$SIFT_DATA_DIR"
fi

if [ ! -d "$SIFT_DATA_DIR" ]; then
  echo "Error: SIFT_DATA_DIR does not exist: $SIFT_DATA_DIR (pass --download-sift 1m|10m|11m to fetch automatically)" >&2
  exit 1
fi

SIFT_DATA_DIR="$(realpath "$SIFT_DATA_DIR")"
mkdir -p "$CACHE_DIR"
CACHE_DIR="$(realpath "$CACHE_DIR")"

FOUND_BASE=0
for candidate in sift-first-11m.u8bin sift-first-10m.u8bin sift-first-1000000.u8bin bigann_base.u8bin; do
  if [ -f "$SIFT_DATA_DIR/$candidate" ]; then
    FOUND_BASE=1
    echo "Found SIFT base vectors: $SIFT_DATA_DIR/$candidate"
    break
  fi
done

if [ "$FOUND_BASE" -eq 0 ]; then
  echo "Error: No SIFT base .u8bin file found in $SIFT_DATA_DIR (pass --download-sift 1m|10m|11m)" >&2
  exit 1
fi

if [ ! -f "$SIFT_DATA_DIR/query.10k.u8bin" ] && [ ! -f "$SIFT_DATA_DIR/query.10K.u8bin" ]; then
  echo "Error: Missing query.10k.u8bin in $SIFT_DATA_DIR (pass --download-sift 1m|10m|11m)" >&2
  exit 1
fi

ENV_FILE="$RUNNER_DIR/.env"
touch "$ENV_FILE"
grep -v -E '^(SPTAG_SIFT_DATA_DIR|SPTAG_CI_CACHE_DIR)=' "$ENV_FILE" > "$ENV_FILE.tmp" || true
{
  cat "$ENV_FILE.tmp"
  echo "SPTAG_SIFT_DATA_DIR=$SIFT_DATA_DIR"
  echo "SPTAG_CI_CACHE_DIR=$CACHE_DIR"
} > "$ENV_FILE"
rm -f "$ENV_FILE.tmp"

echo "Configured $ENV_FILE:"
echo "  SPTAG_SIFT_DATA_DIR=$SIFT_DATA_DIR"
echo "  SPTAG_CI_CACHE_DIR=$CACHE_DIR"
echo "Next steps in $RUNNER_DIR:"
echo "  1. If not yet registered: ./config.sh --url https://github.com/<ORG>/<REPO> --token <TOKEN> --labels sptag-perf"
echo "  2. Start runner: ./run.sh   (or: sudo ./svc.sh install && sudo ./svc.sh start)"
