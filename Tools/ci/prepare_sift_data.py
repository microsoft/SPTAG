#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""One-command SIFT / BigANN dataset downloader, slicer, and SHA256 verifier.

Downloads only the exact required byte prefix from the public BigANN dataset via
HTTP Range requests (no 128 GB full download required), verifies exact SHA256
digests, and writes a manifest compatible with both `Tools/ci/sift_eval_gate.py`
and `benchmark-output/sift11m-auto-lifecycle/run_experiment.py`.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import time
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[2]
GIB = 1024 ** 3
BIGANN_SOURCE = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/"
DIMENSION = 128

SCALE_SPECS = {
    "1m": {
        "count": 1_000_000,
        "filename": "sift-first-1000000.u8bin",
        "sha256": "7cdd76b29c338b78bf17c2ad5060b383110b0bf6ba914e8a77e7e642ba7a6111",
        "min_free_gib": 5,
    },
    "10m": {
        "count": 10_000_000,
        "filename": "sift-first-10m.u8bin",
        "sha256": "3f92342f582ebe3aa50751be105791e11894c4caac5b9d3321999457c56b054d",
        "min_free_gib": 15,
    },
    "11m": {
        "count": 11_000_000,
        "filename": "sift-first-11m.u8bin",
        "sha256": "e46a99c165bdc421ffbea8a94b5106eb4e1cfaad7e58cefcced13fd2d2236299",
        "min_free_gib": 20,
    },
}

QUERY_SPEC = {
    "count": 10_000,
    "remote_name": "query.public.10K.u8bin",
    "filename": "query.10k.u8bin",
    "sha256": "eca755831fc9a8004e14886df48b81109a8ed3bfc6b632509c93c0460a30d552",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_existing_u8bin(path, count, expected_sha256):
    path = Path(path)
    expected_bytes = 8 + count * DIMENSION
    if not path.is_file() or path.stat().st_size != expected_bytes:
        return False
    with path.open("rb") as stream:
        header = stream.read(8)
    if header != struct.pack("<II", count, DIMENSION):
        return False
    return sha256_file(path) == expected_sha256


def slice_from_larger_local_file(output_dir, target_path, target_count, expected_sha256):
    candidates = (
        output_dir / "sift-first-11m.u8bin",
        output_dir / "sift-first-10m.u8bin",
        output_dir / "bigann_base.u8bin",
    )
    for src in candidates:
        if not src.is_file() or src.resolve() == target_path.resolve():
            continue
        with src.open("rb") as stream:
            header = stream.read(8)
            if len(header) != 8:
                continue
            rows, dim = struct.unpack("<II", header)
            if dim != DIMENSION or rows < target_count:
                continue
            partial = target_path.with_suffix(".partial")
            with partial.open("wb") as out:
                out.write(struct.pack("<II", target_count, DIMENSION))
                remaining = target_count * DIMENSION
                while remaining > 0:
                    chunk = stream.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
        if remaining == 0 and sha256_file(partial) == expected_sha256:
            partial.replace(target_path)
            print(f"Sliced {target_path.name} ({target_count} vectors) from local {src.name}", flush=True)
            return True
        partial.unlink(missing_ok=True)
    return False


def download_u8bin(remote_name, destination, count, source_count, expected_sha256,
                   source_url=BIGANN_SOURCE, timeout_seconds=3600):
    destination = Path(destination)
    expected_size = 8 + count * DIMENSION
    ranged = count < source_count

    request = urllib.request.Request(source_url.rstrip("/") + "/" + remote_name)
    if ranged:
        request.add_header("Range", f"bytes=0-{expected_size - 1}")

    partial = destination.with_suffix(".partial")
    started = time.monotonic()
    print(f"Downloading {destination.name} ({expected_size / (1024 ** 2):.1f} MiB) from {request.full_url} ...",
          flush=True)
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        if ranged:
            expected_range = f"bytes 0-{expected_size - 1}/{8 + source_count * DIMENSION}"
            if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                raise RuntimeError(
                    f"Remote server did not honor HTTP Range request (status={response.status}, "
                    f"Content-Range={response.headers.get('Content-Range')})"
                )
        raw_header = response.read(8)
        if raw_header != struct.pack("<II", source_count, DIMENSION):
            raise ValueError(f"Unexpected remote u8bin header in {remote_name}")

        output.write(struct.pack("<II", count, DIMENSION))
        remaining = expected_size - 8
        while remaining > 0:
            if time.monotonic() - started > timeout_seconds:
                raise TimeoutError(f"Download of {destination.name} exceeded {timeout_seconds}s")
            chunk = response.read(min(4 * 1024 * 1024, remaining))
            if not chunk:
                raise EOFError(f"Unexpected EOF while downloading {destination.name}")
            output.write(chunk)
            remaining -= len(chunk)

    actual_sha = sha256_file(partial)
    if actual_sha != expected_sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {destination.name}: expected {expected_sha256}, got {actual_sha}"
        )
    partial.replace(destination)
    print(f"Verified {destination.name} (sha256={actual_sha[:16]}...)", flush=True)


def prepare_sift_dataset(output_dir, scale="1m", source_url=BIGANN_SOURCE, skip_disk_check=False):
    spec = SCALE_SPECS[scale]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not skip_disk_check:
        free_gib = shutil.disk_usage(output_dir).free / GIB
        if free_gib < spec["min_free_gib"]:
            raise RuntimeError(
                f"At least {spec['min_free_gib']} GiB free disk space is required in {output_dir} "
                f"for scale={scale} (found {free_gib:.2f} GiB)"
            )

    query_path = output_dir / QUERY_SPEC["filename"]
    alt_query = output_dir / "query.10K.u8bin"
    if verify_existing_u8bin(query_path, QUERY_SPEC["count"], QUERY_SPEC["sha256"]):
        print(f"Reusing verified {query_path}", flush=True)
    elif verify_existing_u8bin(alt_query, QUERY_SPEC["count"], QUERY_SPEC["sha256"]):
        shutil.copy2(alt_query, query_path)
        print(f"Copied verified {alt_query.name} -> {query_path.name}", flush=True)
    else:
        download_u8bin(
            QUERY_SPEC["remote_name"], query_path,
            count=QUERY_SPEC["count"], source_count=QUERY_SPEC["count"],
            expected_sha256=QUERY_SPEC["sha256"], source_url=source_url,
        )

    base_path = output_dir / spec["filename"]
    if verify_existing_u8bin(base_path, spec["count"], spec["sha256"]):
        print(f"Reusing verified {base_path}", flush=True)
    elif not slice_from_larger_local_file(output_dir, base_path, spec["count"], spec["sha256"]):
        download_u8bin(
            "base.1B.u8bin", base_path,
            count=spec["count"], source_count=1_000_000_000,
            expected_sha256=spec["sha256"], source_url=source_url,
        )

    manifest = {
        "source": source_url,
        "scale": scale,
        "vectors": spec["count"],
        "dimension": DIMENSION,
        "files": {
            query_path.name: {
                "bytes": query_path.stat().st_size,
                "sha256": QUERY_SPEC["sha256"],
            },
            base_path.name: {
                "bytes": base_path.stat().st_size,
                "sha256": spec["sha256"],
            },
        },
    }
    manifest_path = output_dir / "sift-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # If writing into benchmark-output/sift11m-auto-lifecycle/input with 11M vectors,
    # also keep parent data.json populated for run_experiment.py.
    if scale == "11m" and output_dir.name == "input":
        parent_data_json = output_dir.parent / "data.json"
        if not parent_data_json.is_file():
            parent_data_json.write_text(json.dumps({
                "source": source_url,
                "vectors": spec["count"],
                "dimension": DIMENSION,
                "files": manifest["files"],
            }, indent=2) + "\n", encoding="utf-8")

    return manifest


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale", choices=tuple(SCALE_SPECS.keys()), default="1m",
        help="SIFT vector prefix size to download/prepare: 1m (~128 MiB), 10m (~1.22 GiB), or 11m (~1.34 GiB)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "benchmark-output/sift11m-auto-lifecycle/input",
        help="Target directory for .u8bin files (default: benchmark-output/sift11m-auto-lifecycle/input)",
    )
    parser.add_argument(
        "--source-url", default=BIGANN_SOURCE,
        help="Override base URL for BigANN files (useful for internal mirrors)",
    )
    parser.add_argument(
        "--skip-disk-check", action="store_true",
        help="Skip minimum free disk space check",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        manifest = prepare_sift_dataset(
            args.output_dir,
            scale=args.scale,
            source_url=args.source_url,
            skip_disk_check=args.skip_disk_check,
        )
        print(json.dumps(manifest, indent=2), flush=True)
        return 0
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
