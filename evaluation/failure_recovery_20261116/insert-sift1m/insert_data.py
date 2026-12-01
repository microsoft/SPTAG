"""Verify that the two matrices reconstruct the pinned SIFT1M base, in order."""
import hashlib
import json
import struct

BASE, INSERT, DIM = 900_000, 100_000, 128


def verify(root, official):
    source = hashlib.sha256(struct.pack("<ii", BASE + INSERT, DIM))
    parts = {}
    for name, first, n in (("base.fbin", 0, BASE), ("insert.fbin", BASE, INSERT)):
        file = root / name
        h = hashlib.sha256()
        with file.open("rb") as f:
            header = f.read(8)
            if header != struct.pack("<ii", n, DIM) or file.stat().st_size != 8 + n * DIM * 4:
                raise ValueError(f"{name}: wrong shape or file length")
            h.update(header)
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
                source.update(block)
        parts[name] = dict(first=first, end_exclusive=first+n, sha256=h.hexdigest())
    verified = dict(source_sha256=source.hexdigest(), dimension=DIM, parts=parts)
    if source.hexdigest() != official or verified != json.loads((root / "split.json").read_text()):
        raise ValueError("split does not match the pinned official SIFT1M source and split manifest")
    return verified
