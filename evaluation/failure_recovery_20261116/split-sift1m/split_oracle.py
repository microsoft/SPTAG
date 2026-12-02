"""Reconcile actual Split cuts with reopened worker views and physical TiKV state."""
import json
from collections import Counter

CASES = ("control", "source_read_failure", "source_retired", "watermark_failure",
         "opposed_owners", "first_child_put", "second_child_put", "remote_child_crash",
         "source_delete_failure", "source_delete_reply_lost", "children_written_crash",
         "peer_checkpoint_replay", "cascade_child_retry")
CRASH = {"remote_child_crash", "children_written_crash"}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def indexes(trace, point, subject=None):
    return [i for i, e in enumerate(trace) if e["point"] == point and
            (subject is None or e["id"] == subject)]


def hit(trace, point, subject=None):
    positions = [i for i in indexes(trace, point, subject) if trace[i]["hit"]]
    require(len(positions) == 1, f"expected one injected {point} for {subject}")
    return positions[0]


def evaluate(case, root, data):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    before, op, after = (read("split-" + n) for n in ("before", "operation", "after"))
    source, owner = before["source"], before["worker"]
    children = op["children"]
    restarted = case in CRASH or case == "peer_checkpoint_replay"
    driver = read("driver")
    require(case in CASES and op["scenario"] == case and op["worker"] == owner and
            op["source"] == source and owner in range(3) and driver["scenario"] == case and
            driver["ring_nodes"] == 3 and driver["all_acked"] and
            len(before["records"]) >= before["posting_limit"], "wrong scenario, owner, ring or source")
    heads = {row["head"]: row for row in after["heads"]}
    require(len(heads) == len(after["heads"]) and not {source, *children} - heads.keys(),
            "incomplete physical split readback")
    live = {h for h, row in heads.items() if row["live"]}
    reachable = Counter(r for h in live for r in heads[h]["records"])
    missing = Counter(before["records"]) - reachable
    valid = (after["ok"] and not after["wal"] and not missing and
             all(row["live"] == row["present"] and (not row["live"] or row["current"])
                 for row in heads.values()))
    trace = op.get("trace", [])
    planned = [e["id"] for e in trace if e["point"] == "split.planned-child"]
    started = [e["id"] for e in trace if e["point"] == "split.before-child"]
    old = live == {source} and heads[source]["records"] == before["records"]
    new = len(children) == len(set(children)) == 2 and live == set(children)
    rejoin = None
    if restarted:
        kill = read("kill")
        victim = (owner + 1) % 3 if case == "peer_checkpoint_replay" else owner
        cut = kill["cut"]
        require(cut == read("paused") and cut["scenario"] == case and cut["worker"] == victim and
                kill["container_id"] and kill["exit"] == 137 and not kill["oom"], "unverified process death")
        restart = read("restart")
        require(restart["worker"] == victim and restart["previous"] == kill["container_id"] and
                len(set([restart["previous"], restart["new"], *restart["surviving"]])) == 4,
                "missing replacement process")
        rejoin = read(f"reopen/worker-{victim}/ready")["ring_nodes"]
        restored = read(f"reopen/worker-{victim}/restored")
        valid &= rejoin == 3
        valid &= all(restored["heads"][str(h)] == (h in live) for h in {source, *children})
    if case == "control":
        valid &= op["success"] and new and op["children_written"] == 1 and not op["fault_hits"]
    elif case == "source_read_failure":
        hit(trace, "storage.get.before", source)
        valid &= old and not children and op["source_read_failed"] and op["return_code"] == 0x20
    elif case == "source_retired":
        prior = read("retired-children")
        require(len(prior) == 2 and str(source) not in prior, "no completed source retirement")
        valid &= (op["success"] and op["source_gets"] == 0 and not planned and not started and
                  not op["children_written"] and new and all(prior[str(h)] == heads[h]["records"] for h in live))
    elif case == "watermark_failure":
        previous, current = read("allocation-before"), read("allocation-after")
        i = hit(trace, "storage.version-max-cas.before")
        require(trace[i]["id"] > previous["vm"], "CAS did not grow the max VID")
        valid &= (old and not op["success"] and previous["heads"] == current["heads"] and
                  not previous["records"] and not current["records"] and previous["vm"] == current["vm"])
    elif case in ("first_child_put", "second_child_put"):
        n = 1 if case == "first_child_put" else 2
        require(len(set(planned)) == len(planned) == 2 and started == planned[:n], "wrong child ordinal")
        i = hit(trace, "storage.put.before", started[-1])
        require(i > indexes(trace, "split.before-child", started[-1])[0], "Put not inside selected child")
        if n == 2:
            require(any(j < i for j in indexes(trace, "storage.put.after", started[0])),
                    "first child Put never committed")
        valid &= old and not op["success"] and not op["children_written"]
    elif case in ("source_delete_failure", "source_delete_reply_lost"):
        i = hit(trace, "storage.delete." + ("after" if case.endswith("lost") else "before"), source)
        require(planned == started == children and len(set(children)) == 2 and source not in children and
                indexes(trace[:i], "split.children-written", source), "not at cleanup after both child writes")
        valid &= all(h in live and heads[h]["records"] for h in children)
        # Durable children, not surviving source bytes, must cover all inputs.
        valid &= not (Counter(before["records"]) - Counter(r for h in children for r in heads[h]["records"]))
    elif case in CRASH:
        first = children[0]
        physical = op["physical"]
        require(len(children) == len(set(children)) == 2 and cut["point"] == op["cut"] and
                op["source_records"] == before["records"] and physical[str(first)], "invalid crash evidence")
        if case == "remote_child_crash":
            require(op["cut"] == "split.remote-child-durable" and op["started"] == [first] and
                    len(op["wal"]) == 1 and op["wal"][0]["source"] == source and
                    op["wal"][0]["remote"] == first and op["wal"][0]["owner"] != owner + 1,
                    "no interrupted first remote child and matching SplitWAL")
            valid &= old or new
        else:
            require(op["cut"] == "split.children-written" and op["started"] == children and
                    source not in children and physical[str(children[1])], "no pre-cleanup crash")
            valid &= new
    elif case == "peer_checkpoint_replay":
        ckpt = read(f"reopen/worker-{victim}/checkpoint-heads")
        peer = read(f"reopen/worker-{victim}/restored")
        require(cut["point"] == "peer-after-reconcile" and cut["cursor"] == 3 and cut["dropped"] > 0 and
                ckpt[str(source)] and all(not ckpt[str(h)] for h in children),
                "peer did not lose notification and reload older heads")
        valid &= new and peer["latest"] == peer["cursor"] == cut["cursor"]
    elif case == "cascade_child_retry":
        h = op["detail"]["cascade_child"]
        oversized = read("cascade-before")
        require(oversized["head"] == h and len(oversized["records"]) > before["posting_limit"] and
                op["detail"]["trigger"] in before["records"], "missing actual oversized child/Append trigger")
        i = hit(trace, "storage.get.before", h)
        require(indexes(trace[:i], "split.cascade-scheduled", h) and indexes(trace[:i], "split.job-start", h),
                "not the scheduled oversized child's first read")
        # A no-op on a retired head isn't a successful retry of the Get.
        failed = indexes(trace[i+1:], "split.job-failed", h)
        later = trace[i+2+failed[0]:] if failed else []
        starts = indexes(later, "split.job-start", h)
        reads = indexes(later, "storage.get.after", h)
        ends = indexes(later, "split.job-succeeded", h)
        valid &= bool(op["success"] and starts and reads and ends and starts[0] < reads[0] < ends[0] and
                      op["detail"]["trigger"] in reachable and not (Counter(oversized["records"])-reachable))
    elif case == "opposed_owners":
        peer = before["peer"]
        a, b = read("a-trace"), read("b-trace")
        require(before["peer_owner"] != owner and indexes(a, "split.remote-lock-rejected", peer) and
                indexes(a, "lease.remote-denied-source-busy", source) and
                indexes(b, "split.remote-lock-rejected", source), "no opposing real lock attempts")
        exhausted = indexes(b, "split.remote-child-lock-exhausted", source)
        valid &= bool(exhausted and indexes(b[exhausted[0]+1:], "split.job-start", peer) and
                      indexes(b[exhausted[0]+1:], "split.job-succeeded", peer) and
                      indexes(a, "split.children-written", source) and
                      not (Counter(before["peer_records"]) - reachable))
    return bool(valid), dict(source=source, owner=owner, records=len(before["records"]), children=children,
                             fault_hits=op.get("fault_hits"), return_code=op.get("return_code"),
                             missing_records=sum(missing.values()), wal=after["wal"], replacement_ring=rejoin)
