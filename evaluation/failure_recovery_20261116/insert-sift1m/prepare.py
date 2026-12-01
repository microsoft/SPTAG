"""Split the pinned SIFT1M base in source order; never use query/truth rows for Insert."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "search-sift1m"))
from dataset import DIM, NBASE, OFFICIAL


def prepare(source, destination):
    with source.open("rb") as src:
        header = src.read(8)
        if header != struct.pack("<ii", NBASE, DIM):
            raise ValueError("expected the standard SIFT1M base matrix")
        destination.mkdir(parents=True, exist_ok=False)
        digest = hashlib.sha256(header)
        parts = {}
        for name, first, end in (("base.fbin", 0, 900_000), ("insert.fbin", 900_000, NBASE)):
            part_header = struct.pack("<ii", end - first, DIM)
            part_digest = hashlib.sha256(part_header)
            with (destination / name).open("xb") as out:
                out.write(part_header)
                pending = (end - first) * DIM * 4
                while pending:
                    chunk = src.read(min(pending, 1 << 20))
                    if not chunk:
                        raise ValueError("truncated SIFT base")
                    digest.update(chunk)
                    part_digest.update(chunk)
                    out.write(chunk)
                    pending -= len(chunk)
            parts[name] = dict(first=first, end_exclusive=end, sha256=part_digest.hexdigest())
        if src.read(1) or digest.hexdigest() != OFFICIAL["base.fbin"]:
            raise ValueError("unexpected source hash or trailing data; discard incomplete output")
    (destination / "split.json").write_text(json.dumps(dict(source_sha256=digest.hexdigest(),
        dimension=DIM, parts=parts), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
