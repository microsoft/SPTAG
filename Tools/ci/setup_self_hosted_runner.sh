#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Non-destructive helper to prepare environment variables for a GitHub Actions
# self-hosted runner executing `.github/workflows/sift-benchmark.yml`.
#
# Usage:
#   ./Tools/ci/setup_self_hosted_runner.sh <RUNNER_DIR> [SIFT_DATA_DIR] [CACHE_DIR]
#
# After downloading and extracting the official GitHub Actions runner into
# <RUNNER_DIR> and running:
#   ./config.sh --url https://github.com/microsoft/SPTAG --token <TOKEN> --labels sptag-perf
# execute this script to write `<RUNNER_DIR>/.env` and verify SIFT data files.

set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <RUNNER_DIR> [SIFT_DATA_DIR] [CACHE_DIR]" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER_DIR="$(realpath "$1")"
SIFT_DATA_DIR="${2:-$REPO_ROOT/benchmark-output/sift11m-auto-lifecycle/input}"
CACHE_DIR="${3:-$HOME/.cache/sptag-ci-sift}"

if [ ! -d "$RUNNER_DIR" ]; then
  echo "Error: RUNNER_DIR does not exist: $RUNNER_DIR" >&2
  exit 1
fi

if [ ! -d "$SIFT_DATA_DIR" ]; then
  echo "Error: SIFT_DATA_DIR does not exist: $SIFT_DATA_DIR" >&2
  exit 1
fi

SIFT_DATA_DIR="$(realpath "$SIFT_DATA_DIR")"
mkdir -p "$CACHE_DIR"
CACHE_DIR="$(realpath "$CACHE_DIR")"

FOUND_BASE=0
for candidate in sift-first-11m.u8bin sift-first-10m.u8bin bigann_base.u8bin; do
  if [ -f "$SIFT_DATA_DIR/$candidate" ]; then
    FOUND_BASE=1
    echo "Found SIFT base vectors: $SIFT_DATA_DIR/$candidate"
    break
  fi
done

if [ "$FOUND_BASE" -eq 0 ]; then
  echo "Error: No SIFT base .u8bin file found in $SIFT_DATA_DIR" >&2
  exit 1
fi

if [ ! -f "$SIFT_DATA_DIR/query.10k.u8bin" ] && [ ! -f "$SIFT_DATA_DIR/query.10K.u8bin" ]; then
  echo "Error: Missing query.10k.u8bin in $SIFT_DATA_DIR" >&2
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
echo "Start or restart the runner service in $RUNNER_DIR to apply."
