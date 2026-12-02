"""Recheck the four pinned private logical-host executions without extracting files."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tarfile

from decision import CoverageError, decision_boundary, need


ARCHIVE = Path(__file__).resolve().parents[1] / "logical-hosts/recorded/receipts.tar.gz"
SHA256 = "66de9eb9078f6ddeeb3d5b713f898ad9bec4bd69b96ea37911b0567c529d3a57"
POINTS = {"split-pre": "split.children-written", "split-post": "insert.split-parent-deleted",
          "merge-pre": "merge.before-loser-cleanup", "merge-post": "merge.loser-deleted"}


def lines(raw):
    return [json.loads(line) for line in raw.splitlines()]


def live(rows):
    return {r["record"] for posting in rows.values() for r in posting
            if not r["deleted"] and r["version"] == r["current_version"]}


def inspect(case, read):
    get = lambda path: json.loads(read(path))
    run = get("execution.json")
    need(run["case"] == case and run["execution"] == "boundaries-recorded", "wrong execution")
    ctl = lines(read("controller.jsonl"))
    roles = {e["name"].removeprefix(run["run"] + "-"): e for e in ctl if e["action"] == "create"}
    need(len({r["disk"] for r in roles.values()}) == len(roles), "disk reused")
    owner, replacement = [roles[n] for n in ("worker1-1", "worker2-1")]
    kill, = [e for e in ctl if e["action"] == "kill"]
    need(kill["container_id"] == owner["container_id"] != replacement["container_id"]
         and kill["state"]["ExitCode"] == 137 and kill["state"]["OOMKilled"] is False
         and owner["time"] < kill["time"] < replacement["time"], "unverified owner loss")
    for role in ("pd", "tikv", "observer1-0", "caller1-0"):
        e = roles[role]
        stop, = [v for v in ctl if v["action"] == "stop" and v["container_id"] == e["container_id"]]
        need(e["time"] < owner["time"] and stop["time"] > replacement["time"], "lost witness/store")

    cut = get("bus/cut")
    entries = lines(read("worker1-1/events.jsonl"))
    hold, = [e for e in entries if e["injected"]]
    need(hold["point"] == cut["point"] == POINTS[case] and
         hold["subject"] == cut["subject"] == cut["key"], "retirement hook mismatch")
    prior = [e for e in entries if e["sequence"] < hold["sequence"]
             and e["process_epoch"] == hold["process_epoch"]]
    def subjects(point):
        return [e["subject"] for e in prior if e["point"] == point]
    split = case.startswith("split")
    writes = subjects("split.planned-child" if split else "merge.survivor-selected")
    need(len(set(writes)) == (2 if split else 1) and subjects("storage.put.after") == writes,
         "elected targets do not match durable writes")
    after = case.endswith("post")
    need(subjects("storage.delete.after") == ([cut["subject"]] if after else []),
         "delete completion does not match cut")
    key = lambda h: struct.pack("<i", h).hex()
    snap = [get(f"bus/snapshot{i}") for i in range(3)]
    need(all(snap) and all(snap[1].get(key(h)) for h in writes) and
         (key(cut["subject"]) in snap[1]) != after, "raw mutation readback mismatch")
    need(cut["published"] == 0 and not any(bytes.fromhex(k).startswith(b"hs/") for k in snap[1]),
         "not before publication on this pristine fixture")
    need(get("bus/ready2-0") is True and get("bus/ready2-1") is True
         and get("bus/caller-done") is True, "no completed private cold start")
    events = lines(read("worker2-1/events.jsonl"))
    need(events and all(e["process_epoch"] != hold["process_epoch"] for e in events),
         "replacement process trace missing")
    before, end = [get("bus/" + f) for f in ("before", "reopened2")]
    need(end["boundary"] == "after-normal-recovery" and live(before["postings"]), "no native projection")
    # Cross-check the reopened projection against the independent final raw scan.
    missing = end.get("missing_postings", [])
    for h, rows in end["postings"].items():
        if int(h) in missing:
            need(not rows, "missing posting reported with records")
            continue
        need(snap[2].get(key(int(h))) == "".join(r["record"] for r in rows),
             "reopened posting differs from independent observer")
    need(all(key(h) not in snap[2] for h in missing), "reported missing posting exists")
    try:
        decision_boundary(case.split("-")[1], hold["point"])
    except CoverageError as exc:
        reason = str(exc)
    else:
        raise CoverageError("unknown decision format: native decoder required")
    return dict(case=case, run=run["run"], probe_sha256=run["probe_sha256"], owner_hold=hold,
                writes=writes, retired_key_present=not after, publication_version=cut["published"],
                replacement_epochs=sorted({e["process_epoch"] for e in events}),
                replacement_delete_pauses=sum(e["point"] == "storage.delete.before" and e["injected"]
                                              for e in events),
                verified_kills=1, unchanged_across_reopen=snap[1] == snap[2],
                missing_mapped=missing, missing_live=len(live(before["postings"]) - live(end["postings"])),
                snapshot_sha256=[hashlib.sha256(read(f"bus/snapshot{i}")).hexdigest() for i in range(3)],
                coverage="BLOCKED", reason=reason)


def main():
    try:
        need(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA256, "unrecognized receipt bundle")
        with tarfile.open(ARCHIVE) as tar:
            results = [inspect(case, lambda f: tar.extractfile(case + "/" + f).read())
                       for case in POINTS]
        print(json.dumps(results, indent=2))
        return 2  # verified observations, compound boundary NOT certified
    except (CoverageError, ValueError, OSError, KeyError, tarfile.TarError) as exc:
        print(f"HARNESS_ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
