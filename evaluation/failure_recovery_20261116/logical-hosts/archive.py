"""Export replayable case evidence without copying private service disks."""
import argparse
import json
from pathlib import Path
import tarfile

from oracle import evaluate


def export(cases, out):
    out.mkdir(exist_ok=False)
    verdicts = []
    with tarfile.open(out / "receipts.tar.gz", "w:gz") as tar:
        for root in cases:
            verdicts.append(evaluate(root))
            for path in sorted([root/"execution.json", root/"controller.jsonl",
                                *root.glob("bus/*"), *root.glob("*/events.jsonl"),
                                *root.glob("*-worker3-1.log")]):
                tar.add(path, arcname=str(path.relative_to(root.parent)))
    (out/"verdicts.json").write_text(json.dumps(verdicts, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("case_dirs", type=Path, nargs="+")
    a = p.parse_args()
    export(a.case_dirs, a.out)
