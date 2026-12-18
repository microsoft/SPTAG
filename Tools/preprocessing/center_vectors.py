#!/usr/bin/env python3
"""Translate Int8 SPTAG DEFAULT binary vectors by subtracting a centroid vector.

Supports streaming 100M+ vector datasets in bounded RAM (`CHUNK_SIZE = 1_000_000`)
so base vectors and queries share the same origin before SPANN / SPFresh indexing.
"""

import argparse
import os
import struct
import numpy as np

CHUNK_SIZE = 1_000_000  # vectors per chunk


def parse_args():
    parser = argparse.ArgumentParser(
        description="Translate vectors by subtracting a center vector."
    )
    parser.add_argument(
        "input_path",
        help="Source vectors bin file (int32/int64 count, int32 dim, int8 payload).",
    )
    parser.add_argument(
        "center_path",
        help="Center vector bin file with dim int8 values (computed and saved if absent).",
    )
    parser.add_argument(
        "output_path",
        help="Destination centered vectors bin file.",
    )
    parser.add_argument(
        "--large_id",
        action="store_true",
        help="Read/write 12-byte header (int64 row count + int32 dim) instead of 8-byte int32 header.",
    )
    parser.add_argument(
        "--norm",
        action="store_true",
        help="L2-normalize each translated vector to norm 127 before quantizing to int8.",
    )
    parser.add_argument(
        "--norm_center",
        "--normCenter",
        "-normCenter",
        action="store_true",
        dest="norm_center",
        help="L2-normalize the center vector to norm 127 before subtracting it.",
    )
    return parser.parse_args()


def read_header(fin, large_id: bool):
    if large_id:
        count, dim = struct.unpack("<qi", fin.read(12))
        return count, dim, 12
    count, dim = struct.unpack("<ii", fin.read(8))
    return count, dim, 8


def compute_and_save_center(input_path: str, center_path: str, large_id: bool):
    with open(input_path, "rb") as fin:
        count, dim, _ = read_header(fin, large_id)
        acc = np.zeros(dim, dtype=np.float64)
        remaining = count
        while remaining > 0:
            n = min(CHUNK_SIZE, remaining)
            chunk = np.frombuffer(fin.read(n * dim), dtype=np.int8).reshape(n, dim)
            acc += chunk.sum(axis=0, dtype=np.float64)
            remaining -= n
        center = np.clip(np.round(acc / max(count, 1)), -128, 127).astype(np.int8)
    with open(center_path, "wb") as fout:
        fout.write(center.tobytes())


def main():
    args = parse_args()
    with open(args.input_path, "rb") as fin:
        count, dim, header_bytes = read_header(fin, args.large_id)
    print(
        f"count={count}, dim={dim}, large_id={args.large_id}, "
        f"norm={args.norm}, normCenter={args.norm_center}"
    )

    if not os.path.exists(args.center_path):
        print(f"Computing mean center vector -> {args.center_path} ...")
        compute_and_save_center(args.input_path, args.center_path, args.large_id)

    with open(args.center_path, "rb") as fc:
        center = np.frombuffer(fc.read(dim), dtype=np.int8).astype(np.float64)
    if args.norm_center:
        center_norm = np.linalg.norm(center)
        if center_norm > 0:
            center = center / center_norm * 127.0

    print(f"center (first 10 dims): {center[:10]}")
    print(f"center norm: {np.linalg.norm(center):.6f}")

    print("Translating...")
    with open(args.input_path, "rb") as fin, open(args.output_path, "wb") as fout:
        fin.seek(header_bytes)
        if args.large_id:
            fout.write(struct.pack("<qi", count, dim))
        else:
            fout.write(struct.pack("<ii", count, dim))

        remaining = count
        while remaining > 0:
            n = min(CHUNK_SIZE, remaining)
            chunk = np.frombuffer(fin.read(n * dim), dtype=np.int8).reshape(n, dim)
            translated = chunk.astype(np.float64) - center
            if args.norm:
                l2 = np.linalg.norm(translated, axis=1, keepdims=True)
                nonzero = l2[:, 0] > 0
                translated[nonzero] = translated[nonzero] / l2[nonzero] * 127.0
            translated = np.clip(np.round(translated), -128, 127).astype(np.int8)
            fout.write(translated.tobytes())
            remaining -= n
            print(f"  {count - remaining}/{count} done", end="\r")

    print(f"\nWritten to {args.output_path}")


if __name__ == "__main__":
    main()
