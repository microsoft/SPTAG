"""Validate prerequisites and fault witnesses before judging product state."""
import json
import re
import struct

RESTARTS = {"publication_crash": 0, "stale_checkpoint": 1, "checkpoint_crash": 1,
            "snapshot_install_crash": 1}
SEVEN = {"compacted_gap", "stale_checkpoint", "read_six_failure", "apply_six_failure", "checkpoint_crash"}
CASES = ("control", "no_notification", "commit_reply_lost", "publication_crash",
         "duplicate_notification", "reordered_notification", "stale_checkpoint",
         "compacted_gap", "read_six_failure", "apply_six_failure", "checkpoint_crash",
         "snapshot_install_crash")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def payload(head, vector=b""):
    return (struct.pack("<BiI", 0 if vector else 1, head, len(vector)) + vector
            + struct.pack("<ii", 0, 0)).hex()


def evaluate(case, root, data):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    require(case in CASES, "unknown HeadSync selector")
    if case=="snapshot_install_crash":
        from install_oracle import evaluate_install
        return evaluate_install(root,read)
    driver, op, disk = map(read, ("driver", "operation", "sync-inspection"))
    require(driver == dict(scenario=case, ring_nodes=3, all_acked=True) and op["scenario"] == case,
            "wrong dispatcher evidence")
    heads = read("subjects")
    count = 7 if case in SEVEN else (2 if case in ("duplicate_notification","reordered_notification") else 1)
    require(len(heads) == len(set(heads)) == count, "wrong subjects")
    initial = [not (case == "apply_six_failure" and i == 5) for i in range(count)]
    base = [False] * 5 + initial[5:]
    final = [not p for p in initial]
    expected = [payload(h) for h in heads]
    if case == "apply_six_failure":
        with (data / "base.fbin").open("rb") as matrix:
            matrix.seek(8 + heads[5] * 512)
            vector = matrix.read(512)
        require(len(vector) == 512, "missing source vector")
        expected[5] = payload(heads[5], vector)
    for wi in range(3):
        require(read(f"worker-{wi}/sync-before") == dict(present=initial, cursor=0),
                "nonpristine worker baseline")
        if case in SEVEN:
            require(read(f"worker-{wi}/five") == dict(present=base, cursor=5),
                    "version-five base not established")
    rejoin = None
    if case in RESTARTS:
        dead, live, cut = map(read, ("killed", "restarted", "kill-ready"))
        point, version = {"publication_crash": ("storage.multiput.after", 0),
                          "stale_checkpoint": ("after-seven", 7),
                          "checkpoint_crash": ("storage.checkpoint.after", 7)}[case]
        require(dead["exit"] == 137 and dead["oom"] is False and dead["worker"] == RESTARTS[case]
                and dead["id"] == live["id"] and dead["started"] != live["started"]
                and cut["point"] == point and cut["version"] == version, "missing requested crash/restart")
        if case == "publication_crash":
            require(cut["entry"] == expected[0], "no durable entry before publisher death")
        rejoin = read(f"worker-{RESTARTS[case]}/reopened-network")
        require(rejoin["worker"] == RESTARTS[case] and rejoin["scenario"] == case and
                type(rejoin["ring_nodes"]) == int, "invalid new-epoch network observation")
    ok = True
    if case in ("publication_crash", "commit_reply_lost"):
        retry = read("before-retry")
        if case == "commit_reply_lost":
            require(retry["entry"] == expected[0] and retry["version"] == 1, "commit not durable")
        for wi in (1, 2):
            ok &= read(f"worker-{wi}/uncertain") == dict(present=[retry["version"] == 0], cursor=retry["version"])
    if case in ("duplicate_notification", "reordered_notification", "no_notification"):
        sender = [json.loads(line) for line in (root / "sift-headsync-worker0-events.jsonl").read_text().splitlines()]
        sent = [e["subject"] for e in sender if e["point"] == "insert.sync.send-delete"]
        wanted_hints = (heads[:1] + heads if case == "duplicate_notification" else
                        heads[::-1] if case == "reordered_notification" else [])
        require(sent == wanted_hints, "wrong encoded hint order")
        if wanted_hints:
            log = (root / "worker1.log").read_text(errors="replace")
            require(re.search(rf"\[HeadSync stats H2-receiver\][^\n]*recv_entries={len(sent)}\b", log),
                    "duplicate/reordered hints not received")
    if case in ("read_six_failure", "apply_six_failure", "compacted_gap"):
        require(read("suffix-fault") == dict(scenario=case, versions=[6, 7]), "suffix not intercepted")
        if case != "compacted_gap":
            ok &= read("blocked") == dict(present=base, cursor=5)
        if case == "compacted_gap":
            require(read("compacted") and disk["entries"][5] == "", "entry six was not compacted")
            expected[5] = ""
        elif case == "apply_six_failure":
            log = (root / "worker1.log").read_text(errors="replace")
            require(f"Failed to add head index for VID {heads[5]} to top index." in log,
                    "no real product Add failure")
    reopened = None
    if case in ("stale_checkpoint", "checkpoint_crash"):
        require(read("worker-1/precrash") == dict(present=final, cursor=7), "suffix not applied before kill")
        reopened = read("worker-1/reopen")
        require("load_code" not in reopened, f"native reopen failed; no replay observation: {reopened}")
        probe = read("worker-1/reopen-query")
        # The second Checkpoint was interrupted before writing new heads.
        ok &= reopened["present"] == base and probe["success"] and 0 <= probe["vid"] < 900000
        if case == "stale_checkpoint":
            ok &= rejoin["ring_nodes"] == 3   # recovered service requirement
    ok &= disk["entries"] == expected and disk["version"] == count and disk["cursors"] == [count]*3
    ok &= op["return_version"] == count
    states = []
    for wi in range(3):
        row = read(f"worker-{wi}/sync-after")
        require(type(row["cursor"]) == int and isinstance(row["present"], list) and
                len(row["present"]) == count and all(type(p) == bool for p in row["present"]) and
                isinstance(row["applied"], list), "malformed worker state")
        states.append(row)
        wanted = heads[5:] if wi == 1 and reopened else heads
        applied = row["applied"]
        if case == "apply_six_failure" and wi == 1:
            # One failed Add attempt followed by one successful retry. The
            # after-add hook fires even on native failure: check final presence.
            wanted = heads[:6] + heads[5:]
        ok &= row["present"] == final and row["cursor"] == count
        if case != "compacted_gap" or wi != 1:
            ok &= applied == wanted
    return bool(ok), dict(subjects=heads, durable=disk, workers=states, reopened=reopened, rejoin=rejoin,
                         scope="gap catch-up only; no snapshot-install cut" if case == "compacted_gap"
                         else "named single-host branch only")
