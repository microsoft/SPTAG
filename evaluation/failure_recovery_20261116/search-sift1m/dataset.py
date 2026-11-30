"""Prepare and validate standard SIFT1M matrices and score Search results."""
import argparse
import hashlib
from pathlib import Path
import struct


NBASE, NQUERY, DIM, K = 1_000_000, 10_000, 128, 10
OFFICIAL = {
    "base.fbin": "8c7b3d999ba3133f865af72df078f77c2d248fdb80571d7ea1f1bb8e1750658e",
    "query.fbin": "9b0082b67d0ac55b4c7d42216560344567ad87ce3e75a9d5214a0762f1c15d65",
    "truth.ibin": "b13dbf370590829050f554d747fbf79d43f6d81bd0f7d3b34f1483135af8ebcf",
}
MATRICES = (
    ("train", "base.fbin", NBASE, DIM, "<f4"),
    ("test", "query.fbin", NQUERY, DIM, "<f4"),
    ("neighbors", "truth.ibin", NQUERY, 100, "<i4"),
)


def load(directory):
    files = {}
    for _, name, rows, width, _ in MATRICES:
        path = directory / name
        h = hashlib.sha256()
        with path.open("rb") as f:
            header = f.read(8)
            if len(header) != 8:
                raise ValueError(f"{name}: truncated header")
            n, d = struct.unpack("<ii", header)
            if (n, d) != (rows, width):
                raise ValueError(f"{name}: unexpected shape {n} x {d}")
            if path.stat().st_size != 8 + n * d * 4:
                raise ValueError(f"{name}: file length does not match header")
            h.update(header)
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        files[name] = {"rows": n, "width": d, "sha256": h.hexdigest()}
        if h.hexdigest() != OFFICIAL[name]:
            raise ValueError(f"{name}: not the pinned official SIFT1M conversion; see RUN.md")
    width = files["truth.ibin"]["width"]
    truth = []
    with (directory / "truth.ibin").open("rb") as f:
        f.seek(8)
        for _ in range(NQUERY):
            ids = struct.unpack(f"<{K}i", f.read(K * 4))
            if len(set(ids)) != K or min(ids) < 0 or max(ids) >= NBASE:
                raise ValueError("invalid official top-10 truth row")
            truth.append(frozenset(ids))
            f.seek(4 * (width - K), 1)
    return files, truth


def score(rows, truth):
    """rows is keyed by original zero-based query number, never by returned order."""
    hits = 0
    for q, ids in rows.items():
        if (type(q) is not int or not 0 <= q < len(truth) or len(ids) != K
                or any(type(i) is not int or not 0 <= i < NBASE for i in ids) or len(set(ids)) != K):
            raise ValueError(f"invalid ranked result for query {q}")
        hits += len(truth[q].intersection(ids))
    if not rows:
        raise ValueError("empty recall population")
    return {"queries": len(rows), "hits": hits, "denominator": K * len(rows),
            "recall_at_10": hits / (K * len(rows))}


def prepare(hdf5, destination):
    import h5py

    with h5py.File(hdf5, "r") as source:
        for key, _, rows, width, _ in MATRICES:
            if source[key].shape != (rows, width):
                raise ValueError(f"{key}: expected {(rows, width)}, got {source[key].shape}")
        destination.mkdir(parents=True, exist_ok=False)
        for key, name, rows, width, dtype in MATRICES:
            with (destination / name).open("xb") as output:
                output.write(struct.pack("<ii", rows, width))
                for start in range(0, rows, 4096):
                    source[key][start:start + 4096].astype(dtype, copy=False).tofile(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert the standard SIFT1M HDF5 to size-prefixed matrices.")
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.hdf5, args.destination)
