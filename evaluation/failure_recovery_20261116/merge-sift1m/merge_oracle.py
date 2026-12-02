"""M1–M7 contracts. A missing injection/receipt is not a product verdict."""
import json
from collections import Counter

FAULTS = {
    "source_read_failure": ("storage.get.before", "source"),
    "candidate_read_failure": ("storage.get.before", "candidate"),
    "survivor_put_failure": ("storage.put.before", "survivor"),
    "survivor_reply_lost": ("storage.put.after", "survivor"),
    "loser_delete_failure": ("storage.delete.before", "loser"),
    "loser_reply_lost": ("storage.delete.after", "loser"),
}
BUSY = ("local_candidate_busy", "remote_candidate_busy")
CRASH = ("lease_holder_crash", "lease_holder_crash_after_delete")
SYNC = ("delay_delete", "duplicate_delete", "reorder_delete")
CASES = ("control", "retired_source", *FAULTS, *BUSY, *CRASH, *SYNC)
KEYS = ("source", "candidate")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ordered(trace, *steps):
    events = iter((e["point"], e["head"]) for e in trace)
    return all(step in events for step in steps)


def physical(snapshot):
    return {k: (snapshot[k]["present"], snapshot[k]["records"]) for k in KEYS}


def probe_ok(probe, initial, markers, old):
    after_positive = initial + [markers[0]]
    return (probe["stale"] == old and probe["fresh"] not in (0, old)
            and probe["positive"] and probe["still_writable"] and not probe["stale_write"]
            and probe["stale_unlock"] == 0 and probe["unlock_reply_denied"] and probe["release"] == 1
            and all(probe[k]["present"] for k in ("before", "after_positive", "after"))
            and probe["before"]["records"] == initial
            and probe["after_positive"]["records"] == after_positive
            and probe["after"]["records"] == after_positive + [markers[2]])


def evaluate(case, root, data=None):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    return assess(case, read, lambda name: (root / name).read_text(errors="replace"))


def assess(case, read, read_log):
    before, after = read("merge-before"), read("merge-after")
    crash = case in CRASH
    require(case in CASES and before["scenario"] == case, "wrong case")
    peer = before["peer"]
    require(peer in ((0,) if case == BUSY[0] else (1, 2)), "wrong candidate route")
    for phase in (("", "reopen/") if crash else ("",)):
        require(read(phase + "ring-ready") is True, "missing ACK barrier")
        for i in range(3):
            ready = read(f"{phase}worker-{i}/ready")
            require((ready["scenario"], ready["worker"], ready["ring_nodes"]) == (case, i, 3),
                    "wrong worker/ring")
    driver = read(("reopen/" if crash else "") + "driver")
    require((driver["scenario"], driver["all_acked"], driver["ring_nodes"]) == (case, True, 3),
            "wrong terminal ring")
    src, cand = (before[k] for k in KEYS)
    win, lose = before["survivor"], before["loser"]
    require(src != cand and {src, cand} == {win, lose}, "wrong pair")
    w, l = ("source", "candidate") if win == src else ("candidate", "source")
    originals = {k: (True, before[k+"_records"]) for k in KEYS}
    union = set(originals[w][1]) | set(originals[l][1])
    require(all(originals[k][1] for k in KEYS), "empty pair")
    shard = peer if l == "candidate" else 0
    version = 2 if case == "reorder_delete" else 1
    history = ([[shard, 1, "add", lose]] if version == 2 else []) + [[shard, version, "delete", lose]]
    locked = ("merge.remote-candidate-locked", cand)
    selected = (("merge.survivor-selected", win), ("merge.loser-selected", lose))
    put = ("storage.put.after", win)
    deleted = ("merge.loser-deleted", lose)
    detail = dict(source=src, candidate=cand, survivor=win, loser=lose, peer=peer,
                  history=after["history"], survivor_records=len(after[w]["records"]))

    def merged(snap):
        return snap[w]["present"] and Counter(snap[w]["records"]) == Counter(union)

    if crash:
        cut, kill, restart = read("lease-cut"), read("kill"), read("restart")
        is_delete = case == CRASH[1]
        boundary = deleted if is_delete else ("merge.before-loser-cleanup", lose)
        require(ordered(cut["trace"], locked, *selected, put, boundary) and
                [(e["point"], e["head"]) for e in cut["trace"] if e["injected"]] == [boundary],
                "wrong held-lease cut")
        require(kill["peer"] == peer and kill["exit"] == 137 and not kill["oom"] and
                kill["owner"] != kill["holder"] and restart["previous"] == kill["owner"] and
                restart["owner"] != restart["previous"], "missing holder death or owner restart")
        old = cut["grant"]
        require(old > 0 and w == "candidate", "no observed grant on remote survivor")
        postings = cut["postings"]
        initial = postings[w]["records"]
        expected_loser = (False, []) if is_delete else originals[l]
        ok = merged(postings) and physical(postings)[l] == expected_loser
        markers = before["markers"]
        require(len(set(markers)) == len(markers) == 6 and not union.intersection(markers),
                "ambiguous fenced-write markers")
        for name, log_prefix in (("expiry-probe", ""), ("restarted-probe", "reopen-")):
            p = read(name)
            fence = probe_ok(p, initial, markers[:3] if not log_prefix else markers[3:], old)
            if fence:
                # Fail status alone could be a transport error. Demand owner-side rejection.
                log = read_log(f"{log_prefix}worker{peer}.log")
                require(f"fencing token {old} rejected for headID {cand} (stale lease)" in log,
                        "missing receive-side stale-write rejection")
            detail[name] = dict(fenced=fence, token=p["fresh"], stale_write=p["stale_write"],
                                stale_unlock=p["stale_unlock"], replacement_write=p["positive"])
            ok &= fence
            initial = p["after"]["records"]
        # This is a lease test, not a requirement that abandoned loser bytes
        # can never be garbage collected by a recovering product.
        return (ok and after[w]["current"] and after[w]["records"] == initial
                and all(e[-1] != win or e[2] != "delete" for e in after["history"])), detail

    op = read("operation")
    require(op["scenario"] == case, "wrong merge operation")
    trace = op["trace"]
    views = [read(f"worker-{i}/visibility") for i in range(3)]
    detail["visibility"] = views
    normal = (merged(after) and after[w]["current"] and physical(after)[l] == (False, [])
              and after["history"] == history and after["cursors"] == [version]*3 and
              all(v[w] and not v[l] and v["cursor"] == version for v in views))
    if case in FAULTS:
        point, subject = FAULTS[case]
        fault = point, before[subject]
        actual = [(e["point"], e["head"]) for e in trace if e["injected"]]
        require(actual == [fault] and read("fault-cut") == {"point": point, "head": before[subject]},
                "wrong storage fault")
        steps = [] if subject == "source" else [("storage.get.after", src), locked]
        if subject in ("survivor", "loser"):
            steps.extend(selected)
        if subject == "loser":
            steps += [put, ("merge.before-loser-cleanup", lose)]
        require(ordered(trace, *steps, fault), "fault not inside selected merge")
        cut = read("fault-readback")
        if subject == "loser":
            expected = originals[l] if case == "loser_delete_failure" else (False, [])
            safe = merged(cut) and cut[w]["current"] and cut["visible"][w] and physical(cut)[l] == expected
            detail.update(survivor_safe_at_cut=safe, cleanup_converged=normal)
            return safe and normal, detail
        if case == "survivor_reply_lost":
            retained = lambda s: merged(s) and physical(s)[l] == originals[l]
        else:
            retained = lambda s: physical(s) == originals
        safe = retained(cut) and all(cut["visible"].values()) and all(cut[k]["current"] for k in KEYS)
        if case == "survivor_reply_lost" and op["success"]:
            # A resolved uncertain Put is also safe, but only with explicit
            # readback prior to deletion, not merely a successful return code.
            return (safe and normal and ordered(trace, fault, ("storage.get.after", win), deleted)), detail
        ok = (safe and op["disk_error"] and retained(after)
              and after["history"] == [] and after["cursors"] == [0]*3 and all(after[k]["current"] for k in KEYS)
              and all(v["source"] and v["candidate"] for v in views))
        if subject == "candidate":
            ok &= op["locks_free"]
        return ok, detail
    if case in BUSY:
        jobs = op["jobs"]
        require(bool(jobs), "missing executor receipts")
        first = jobs[0]["trace"]
        if case == BUSY[0]:
            require(ordered(first, ("merge.before-candidate-lock", cand), ("merge.candidate-lock-busy", cand)),
                    "wrong local lock contender")
        else:
            require(read("released") == {"denied": 1, "candidate": cand}, "no matching owner-side lease denial")
        # No scan to a second neighbor, no harness resubmission.
        first_gets = [e["head"] for e in first if e["point"] == "storage.get.before"]
        ok = (physical(read("first-attempt")) == originals and first_gets == [src] and jobs[0]["failed"]
              and len(jobs) == 2 and all(j["source"] == src for j in jobs) and jobs[1]["success"]
              and ordered(jobs[1]["trace"], *selected, put, deleted))
        return ok and normal, dict(detail, attempts=len(jobs))
    if case == "retired_source":
        prior = read("before-retired-attempt")
        return (lose == src and not op["retired_read"] and op["success"] and normal
                and physical(prior) == physical(after)
                and not any(e["point"] in ("storage.put.before", "storage.delete.before") for e in trace)), detail
    require(ordered(trace, locked, *selected, put, deleted), "merge did not commit selected pair")
    ok = op["success"] and normal
    if case == "delay_delete":
        cut = read("delay-cut")
        require([(e["point"], e["head"]) for e in cut["trace"] if e["injected"]]
                == [("insert.sync.send-delete", lose)], "missing delayed notification")
        during = [read(f"worker-{i}/during-delay") for i in (1, 2)]
        detail["during_delay"] = during
        ok &= all(v["cursor"] in (0, 1) and not (v["cursor"] == 1 and v["present"]) for v in during)
    if case in ("duplicate_delete", "reorder_delete"):
        ok &= all(read(f"worker-{i}/pre-replay") == {"cursor": version, "present": False} for i in range(3))
        ok &= all(not read(f"worker-{i}/replay-received")["present"] for i in (1, 2))
    return ok, detail
