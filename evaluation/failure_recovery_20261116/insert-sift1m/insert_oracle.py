"""Reconcile packet receipts, assigned identities, source bytes and raw TiKV observations."""
from collections import Counter
import json
import math
import struct

from insert_data import BASE, DIM, INSERT

FAULTS = {
    "control": None,
    "request_not_delivered": ("worker0", "remote.before-send"),
    "response_lost": ("worker1", "remote.before-response"),
    "before_commit": ("worker1", "storage.multimerge.before"),
    "partial_commit": ("worker1", "storage.multimerge.partial"),
    "after_commit": ("worker1", "storage.multimerge.after"),
    "unknown_written": ("driver", "insert.dispatch.drop-result"),
    "receiver_crash": ("worker1", "remote.before-apply"),
    "flush_barrier": ("worker1", "remote.before-apply"),
}
CASES = tuple(FAULTS)
RETRY = {"before_commit", "unknown_written"}
RECORD = 5 + DIM * 4


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def only(items, detail):
    require(len(items) == 1, f"need one {detail}, found {len(items)}")
    return items[0]


def matching(events, point, subject=None):
    return [e for e in events if e["point"] == point and (subject is None or e["subject"] == subject)]


def load_events(root, role, killed):
    path = root / f"sift-insert-{role}-events.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if killed and lines and not lines[-1].endswith(b"\n"):
        lines.pop()
    events = [json.loads(line) for line in lines]
    require(len(set(e["process_epoch"] for e in events)) <= 1, f"mixed {role} epochs")
    require(len(set(e["sequence"] for e in events)) == len(events), f"duplicate {role} event")
    return sorted(events, key=lambda e: e["sequence"])


def snapshot(s, mapped):
    heads = {r["head"]: (r["old_count"], r["old_fnv64"]) for r in s["heads"]}
    require(set(heads) == mapped and len(heads) == len(s["heads"]), "incomplete raw posting scan")
    records = s["records"]
    new = Counter(r["head"] for r in records)
    for r in s["heads"]:
        require(type(r["old_count"]) is int and r["old_count"] >= 0 and
                type(r["old_fnv64"]) is int and 0 <= r["old_fnv64"] < 2**64 and
                r["byte_count"] == RECORD * (r["old_count"] + new[r["head"]]), "posting length mismatch")
    for r in records:
        raw = bytes.fromhex(r["record"])
        require(r["head"] in heads and len(raw) == RECORD and
                struct.unpack_from("<iB", raw) == (r["vid"], r["version"]) and r["vid"] >= BASE and
                type(r["explicit_version"]) is bool and type(r["deleted"]) is bool and
                0 <= r["current_version"] <= 255 and r["deleted"] == (r["current_version"] == 254) and
                (r["explicit_version"] or r["current_version"] == 255),
                "inconsistent raw record/header/durable version")
    for key in ("vm", "vc", "vi"):
        require(s[key] is None or type(s[key]) is int, "invalid version-map metadata")
    return heads


def source_ledger(ledger, matrix, mapped):
    rows = ledger["rows"]
    require(len(rows) == 5 and len({r["input_offset"] for r in rows}) == 5 and
            len({r["vid"] for r in rows}) == 5 and len({r["head"] for r in rows}) == 5 and
            Counter(r["owner"] for r in rows) == {0: 1, 1: 2, 2: 2} and ledger["queued"] == 4,
            "expected one local and four remote distinct inputs/heads/assigned identities")
    result = {}
    with matrix.open("rb") as f:
        for r in rows:
            i = r["input_offset"]
            require(type(i) is int and 0 <= i < INSERT and r["head"] in mapped and
                    type(r["vid"]) is int and r["vid"] >= BASE, "invalid input/assignment")
            f.seek(8 + i * DIM * 4)
            raw = f.read(DIM * 4)
            require(len(raw) == DIM * 4 and raw.hex() == r["vector_hex"], "ledger differs from SIFT source")
            result[r["vid"]] = (i, r["head"], raw)
    return result


def base_samples(samples, heads, rows, matrix):
    observed = Counter(r["head"] for r in samples)
    require(observed == {r["head"]: min(2, heads[r["head"]][0]) for r in rows} and
            all(observed[r["head"]] > 0 for r in rows), "missing sampled pre-existing records")
    valid = True
    with matrix.open("rb") as f:
        for sample in samples:
            vid = sample["vid"]
            require(type(vid) is int and 0 <= vid < BASE, "invalid baseline sample identity")
            raw = bytes.fromhex(sample["record"])
            require(len(raw) == RECORD and struct.unpack_from("<i", raw)[0] == vid,
                    "invalid sampled baseline raw record")
            f.seek(8 + vid * DIM * 4)
            valid &= raw[5:] == f.read(DIM * 4)
    return valid


def check_records(records, assigned):
    counts = Counter()
    good = True
    for r in records:
        raw = bytes.fromhex(r["record"])
        ref = assigned.get(r["vid"])
        good &= (ref is not None and r["head"] == ref[1] and raw[5:] == ref[2] and
                 not r["deleted"] and r["version"] == r["current_version"])
        counts[r["vid"]] += 1
    return good, counts


def rpc_evidence(case, dispatch, ledger, events, number):
    """Tie RPCs on each receiver to sends during this AddIndex/Flush attempt."""
    origin = events["worker0"]
    begin = only(matching(origin, "insert.attempt.begin", dispatch), "begin")["sequence"]
    end = only(matching(origin, "insert.attempt.end", dispatch), "end")["sequence"]
    attempt = [e for e in origin if begin < e["sequence"] < end]
    for r in ledger["rows"]:
        if r["owner"]:
            only(matching(attempt, f"insert.routed.{r['head']}", r["vid"]), "actual remote route")
    sends = matching(attempt, "remote.before-send")
    ids = {e["subject"] for e in sends}
    require(len(ids) == len(sends) == (3 if case == "response_lost" and number == 1 else 2),
            "unexpected number of RPC attempts")
    owners = Counter()
    fault = FAULTS[case] if number == 1 else None
    for send in sends:
        rid = send["subject"]
        received = [(i, e) for i in (1, 2) for e in matching(events[f"worker{i}"], "insert.rpc.received", rid)]
        if send["injected"]:
            require(fault == ("worker0", "remote.before-send") and not received, "dropped RPC was received")
            continue
        i, rx = only(received, "matching remote receive")
        owners[i] += 1
        log = events[f"worker{i}"]
        nxt = min((e["sequence"] for e in log if e["sequence"] > rx["sequence"] and
                   e["point"] == "insert.rpc.received"), default=math.inf)
        window = [e for e in log if rx["sequence"] < e["sequence"] < nxt]
        apply = only(matching(window, "remote.before-apply", 0), "synchronous remote apply")
        here = [e for e in window if e["injected"]]
        if here:
            require(len(here) == 1 and fault == (f"worker{i}", here[0]["point"]) and
                    here[0]["sequence"] >= apply["sequence"], "fault outside target RPC")
        if here and case == "receiver_crash":
            require(not matching(window, "remote.before-response", rid), "killed receiver sent response")
        else:
            response = only(matching(window, "remote.before-response", rid), "remote response or drop")
            require(apply["sequence"] < response["sequence"], "response before apply")
            if not (here and case in {"before_commit", "partial_commit"}):
                writes = matching(window, "storage.multimerge.after")
                require(any(apply["sequence"] < e["sequence"] < response["sequence"] for e in writes),
                        "missing durable write before RPC response")
            if here and case == "partial_commit":
                require(any(e["subject"] in {r["head"] for r in ledger["rows"] if r["owner"] == i}
                            for e in matching(window, "storage.multimerge.partial-written")),
                        "no targeted partial-write receipt")
    expected = [1] if case == "request_not_delivered" and number == 1 else (
        [1, 2] if case == "response_lost" and number == 1 else [1, 1])
    require(sorted(owners.values()) == expected, "remote owners not exercised as requested")
    return ids, owners


def evaluate(case, root, data):
    kind = FAULTS[case]
    driver = read(root / "driver.json")
    rounds = driver["rounds"]
    require(driver["scenario"] == case and len(rounds) == (2 if case in RETRY else 1), "wrong dispatch series")
    mapping = read(root / "mapping.json")
    mapped = {r["head"] for r in mapping}
    require(len(mapped) == len({r["key"] for r in mapping}) == len(mapping) and len(mapped) > 16,
            "missing or ambiguous durable posting mapping")
    topology = read(root / "topology.json")
    aliases = ("dispatcher", "pd", "tikv", "worker0", "worker1", "worker2", "inspector")
    require(len({topology[a]["id"] for a in aliases}) == len(aliases) and
            len({topology[a]["network"] for a in aliases}) == 1 and
            len({topology[a]["image_id"] for a in aliases}) == 1, "invalid isolated container topology")
    for i in range(3):
        require(read(root / f"worker-{i}/ready.json") == {"worker": i, "ring_nodes": 3}, "worker ring not ready")
    logs = {role: load_events(root, role, case == "receiver_crash" and role == "worker1")
            for role in ("driver", "worker0", "worker1", "worker2")}
    injected = [(role, e["point"]) for role, log in logs.items() for e in log if e["injected"]]
    require(injected == ([kind] if kind else []), f"wrong injection(s): {injected}")
    checks, details, assigned, dispatches, rpcids = {}, [], {}, set(), set()
    previous = None
    for n, d in enumerate(rounds, 1):
        def check(name, value):
            checks[f"round{n}.{name}"] = bool(value)
        did = d["id"]
        require(d == read(root / f"round-{n}.json") and d["round"] == n and did not in dispatches and
                d["ring_nodes"] == 3 and d["all_acked"] is True, "dispatch round or membership mismatch")
        dispatches.add(did)
        ledger = read(root / f"ledger-{n}.json")
        require(ledger["round"] == n and ledger["dispatch"] == did, "wrong ledger/dispatch")
        inputs = source_ledger(ledger, data / "insert.fbin", mapped)
        if n == 2:
            require(sorted(inputs.values()) == sorted(assigned.values()), "retry did not repeat the same input")
        sent, owners = rpc_evidence(case, did, ledger, logs, n)
        require(sent.isdisjoint(rpcids), "reused RPC transaction identity")
        rpcids.update(sent)
        before, after = [read(root / f"{s}-{n}.json") for s in ("before", "after")]
        bh, ah = snapshot(before, mapped), snapshot(after, mapped)
        if n == 1:
            require(not before["records"] and sum(v[0] for v in bh.values()) > BASE // 2,
                    "not a pristine populated 900k fixture")
            check("existing_samples_match_base_matrix", base_samples(read(root / "base-samples.json"),
                  bh, ledger["rows"], data / "base.fbin"))
        else:
            require(before == previous, "retry prestate not the first observed poststate")
        previous = after
        for vid, ref in inputs.items():
            check(f"identity_not_reassigned.{vid}", vid not in assigned or ref == assigned[vid])
        assigned.update(inputs)
        good, counts = check_records(after["records"], assigned)
        check("raw_payload_vid_version_placement", good)
        check("old_posting_bytes_unchanged", ah == bh)
        check("durable_allocation", after["vm"] is not None and after["vm"] >= max(assigned))
        check("initial_count_preserved", before["vi"] == after["vi"])
        check("count_not_regressed", before["vc"] is not None and after["vc"] is not None and
              before["vc"] <= after["vc"])
        expected = [1, 2, 2]
        if n == 1:
            if case in ("before_commit", "receiver_crash"):
                expected[1] = 0
            elif case == "partial_commit":
                expected[1] = 1
            elif case == "request_not_delivered":
                expected[3 - next(iter(owners))] = 0
        observed = [sum(counts[r["vid"]] > 0 for r in ledger["rows"] if r["owner"] == i) for i in range(3)]
        check("durable_inputs_per_owner", observed == expected)
        live_ids = {}
        for vid, (offset, _, _) in assigned.items():
            live_ids.setdefault(offset, set())
        for r in after["records"]:
            if r["vid"] in assigned and not r["deleted"] and r["version"] == r["current_version"]:
                live_ids[assigned[r["vid"]][0]].add(r["vid"])
        if n == 2:
            check("one_live_identity_per_retried_input", all(len(ids) == 1 for ids in live_ids.values()))
        op = [read(root / f"worker-{i}/result-{n}.json") for i in range(3)]
        receipts = [dict(sequence=e["sequence"], point=e["point"], injected=e["injected"])
                    for e in logs["driver"] if e["subject"] == did and e["point"].startswith("insert.dispatch.")]
        require(d["receipts"] == receipts, "driver receipt trace disagrees with event log")
        received = [e for e in receipts if e["point"].startswith("insert.dispatch.received.")]
        require(len(received) == 3, "missing or duplicate worker dispatch receipt")
        for i, o in enumerate(op):
            require((o["worker"], o["dispatch"], o["round"]) == (i, did, n), "wrong worker operation")
            point = f"insert.dispatch.received.{i+1}.{o['packet_status']}.{o['packet_code']}"
            only(matching(received, point), "decoded worker result")
            code = o["add_code"] or o["flush_code"]
            check(f"worker{i}.reply_propagates_code", o["packet_status"] == int(code != 0) and
                  o["packet_code"] == code)
            check(f"worker{i}.local_allocation", o["local_size_before"] == BASE + (5*(n-1) if i == 0 else 0)
                  and o["local_size_after"] == o["local_size_before"] + (5 if i == 0 else 0))
            meta, after_meta = o["metadata_count_before"], o["metadata_count_after"]
            check(f"worker{i}.metadata", (meta == after_meta == -1) or
                  (meta >= 0 and after_meta == meta + (5 if i == 0 else 0)))
        check("addindex", ledger["add_code"] == op[0]["add_code"] == 0)
        failed_flush = n == 1 and case in ("request_not_delivered", "before_commit", "partial_commit",
                                            "after_commit", "receiver_crash")
        check("flush_outcome", (op[0]["flush_code"] != 0) == failed_flush and
              all(o["add_code"] == o["flush_code"] == 0 for o in op[1:]))
        timeout = n == 1 and case == "unknown_written"
        require(d["deadline_sec"] > 0 and math.isfinite(d["wait_sec"]) and d["wait_sec"] >= 0,
                "invalid dispatch timing")
        times = d["worker_times"]
        check("driver_terminal_state", (len(matching(receipts, "insert.dispatch.timeout")) == int(timeout))
              and len(times) == (0 if timeout else sum(o["packet_status"] == 0 for o in op))
              and all(math.isfinite(x) and x >= 0 for x in times))
        if timeout:
            drop = only([e for e in matching(receipts, "insert.dispatch.drop-result") if e["injected"]], "drop")
            check("deadline_after_drop", only(matching(received, "insert.dispatch.received.1.0.0"), "receipt")[
                  "sequence"] < drop["sequence"] < only(matching(receipts, "insert.dispatch.timeout"),
                  "timeout")["sequence"] and d["wait_sec"] >= d["deadline_sec"] - 0.1)
        if not timeout and op[0]["packet_status"] == 0:
            check("reported_success_has_all_source_rows", observed == [1, 2, 2] and good)
        details.append(dict(round=n, dispatch=did, inputs=[dict(source_row=BASE+r["input_offset"],
            vid=r["vid"], owner=r["owner"], head=r["head"], copies=counts[r["vid"]]) for r in ledger["rows"]],
            worker_results=op, received_inputs_by_owner=observed, worker_timings_returned=len(times),
            deadline_sec=d["deadline_sec"], wait_sec=d["wait_sec"], dispatcher_timeout=timeout,
            actual_live_ids={i: sorted(v) for i, v in live_ids.items()},
            version_map={k: [before[k], after[k]] for k in ("vc", "vi", "vm")}))
    if case in {"receiver_crash", "flush_barrier"}:
        crash = case == "receiver_crash"
        receipt = read(root / ("kill.json" if crash else "barrier.json"))
        paused = receipt["paused"]
        require(receipt["container_id"] == topology["worker1"]["id"] and paused ==
                read(root / "worker-1/paused.json") and paused["worker"] == 1 and
                paused["dispatch"] == rounds[0]["id"], "barrier at wrong worker/dispatch")
        targets = {r["head"] for r in ledger["rows"] if r["owner"] == 1}
        held = paused["target_state"]
        cut = snapshot(held, targets)
        checks["no_target_write_before_release"] = (
            cut == {h: bh[h] for h in targets} and not held["records"])
        checks["no_origin_or_dispatch_completion_before_release"] = (
            receipt["origin_finished"] is False and receipt["dispatcher_finished"] is False)
        if crash:
            require(receipt["exit"] == 137 and receipt["oom"] is False, "not a requested receiver SIGKILL")
    return all(checks.values()), {"rounds": details, "mapped_postings": len(mapped), "checks": checks,
                                   "injections": injected, "sampled_insert_rows": 5}
