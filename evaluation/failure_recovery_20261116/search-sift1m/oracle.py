"""Compare worker-ranked output to independent control and real dispatcher receipts."""
from collections import Counter
import errno
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import search_bench as bench
from run_cases import read
import dataset

REOPEN = {bench.CRASH}
OUTAGE = {bench.DEADLINE, bench.DISCONNECT}
TIMEOUT = {bench.CRASH, bench.DROP}
PACKET = re.compile(r"DispatchCoordinator: Result id=(\d+) round=(\d+) node=(-?\d+) status=(\d+) errorCode=(-?\d+)")
EXPIRY = re.compile(r"DispatchCoordinator: Timeout waiting for results \(id=(\d+),")


def packets(text, rid, number):
    received, late = [], []
    expired = False
    for line in text.splitlines():
        timeout = EXPIRY.search(line)
        if timeout and int(timeout[1]) == rid:
            expired = True
        m = PACKET.search(line)
        if m and (int(m[1]), int(m[2])) == (rid, number):
            (late if expired else received).append(tuple(map(int, m.groups()[2:])))
    return received, late


def outage_outcome(received, late):
    healthy = [(2, 0, 0), (3, 0, 0)]
    target = (1, 1, 0x20)
    if sorted(received) == [target, *healthy] and not late:
        return "storage"
    if sorted(received) == healthy and late == [target]:
        return "timeout"
    return None


def disconnect_error(cut, outage, query, decoded, late):
    rid = outage["id"]
    target = {"id": rid, "round": 1, "worker": 0, "status": 1, "error_code": 0x20}
    return (outage["running"] is False and cut["running"] is False and
            cut["id"] == rid and cut["container_id"] == outage["container_id"] and
            cut["target"] == target and all(query[k] == v for k, v in target.items()) and
            [p for p in decoded + late if p[0] == 1] == [(1, 1, 0x20)])


def partition(record, number, rid, worker, count):
    if (record["round"], record["id"], record["worker"]) != (number, rid, worker):
        raise ValueError(f"unmatched query record: round {number}, worker {worker}")
    rows = {}
    for r in record["rows"]:
        q = r["qid"]
        if q in rows or len(r["distances"]) != dataset.K or not all(math.isfinite(x) for x in r["distances"]):
            raise ValueError(f"duplicate query or invalid distance row {q}")
        rows[q] = r["ids"]
    expected = range(worker * count // 3, (worker + 1) * count // 3)
    if set(rows) != (set(expected) if record["status"] == 0 else set()):
        raise ValueError(f"missing/overlapping/wrong partition or failed result with rows: worker {worker}")
    return rows


def evaluate(case, root, truth, control, min_recall):
    is_control = case == "control"
    checks, details = {}, []
    baseline = control["rows"] if control is not None else {}
    if not is_control and not baseline:
        raise ValueError("no independent successful control")
    fingerprint = control["fingerprint"] if control is not None else None
    for phase in ["first", "reopen"] if case in REOPEN else ["first"]:
        folder = root / phase
        suffix = "-reopen" if phase == "reopen" else ""
        driver = read(folder / "driver.json")
        rounds = driver["rounds"]
        numbers = ([0] if is_control else [2] if suffix else [0, 1] if case in REOPEN else [0, 1, 2])
        if (driver["scenario"] != case or [r["round"] for r in rounds] != numbers
                or len({r["id"] for r in rounds}) != len(rounds)):
            raise ValueError("wrong scenario, round sequence or reused dispatch ID in dispatcher transcript")
        events = bench._events(root, "sift-driver" + suffix)
        text = (folder / "dispatcher.log").read_text(errors="replace")
        for w in range(3):
            role = f"sift-worker-{w}{suffix}"
            worker_events = bench._events(root, role)
            injected = [e for e in worker_events if e["injected"]]
            to_inject = w == 0 and not suffix and not is_control
            if len(injected) != int(to_inject):
                raise ValueError(f"{role}: expected {int(to_inject)} injections, observed {len(injected)}")
            if to_inject:
                rid = rounds[1]["id"]
                inj = injected[0]
                if inj["point"] != bench.POINTS[case] or (case == bench.DROP and inj["subject"] != rid):
                    raise ValueError("injection did not hit intended boundary")
                entered = [e for e in worker_events if e["point"] == "search.executor.command" and
                           e["sequence"] < inj["sequence"]]
                if not entered or entered[-1]["subject"] != rid:
                    raise ValueError("injection was outside the fault command")
                if case in {bench.CRASH, bench.RESOURCE, *OUTAGE}:
                    paused = read(folder / "worker-0/paused.json")
                    if (paused["id"], paused["round"], paused["worker"]) != (rid, 1, 0):
                        raise ValueError("external fault did not target worker 0 during dispatch")
                if case == bench.CRASH:
                    checks["target_killed_before_wait_return"] = (
                        read(folder / "kill.json") == {"id": rid, "exit": 137, "oom": False}
                        and rounds[1]["crash_receipt_at_return"])
                if case == bench.RESOURCE:
                    checks["real_thread_resource_exhaustion"] = (
                        read(folder / "pids.json") == {"id": rid, "limit": 1}
                        and any(e["sequence"] > inj["sequence"] and e["point"] == "search.executor.thread-creation-error"
                                and e["subject"] == errno.EAGAIN for e in worker_events))
                if case in OUTAGE:
                    outage, rpc = read(folder / "outage.json"), read(folder / "rpc-failure.json")
                    paused = case == bench.DEADLINE
                    checks["actual_store_outage_and_failed_batch_get"] = (
                        outage["id"] == rid and outage["running"] == paused and outage["paused"] == paused
                        and rpc in worker_events and rpc["sequence"] > inj["sequence"]
                        and rpc["point"] == "tikv.raw-batch-get.grpc-error"
                        and rpc["subject"] in ((4,) if paused else (4, 14)))
                    # Older artifacts have only an empty restored marker.
                    probe_path = folder / "probe.json"
                    ready = False
                    if probe_path.is_file():
                        probe, restored = read(probe_path), read(folder / "restored")
                        build = read(root.parent / "index/build.json")
                        sample = read(folder / "worker-0/before.json")["posting_samples"][0]
                        ready = (restored["probe"] == probe and restored["id"] == rid and
                                 restored["container_id"] == outage["container_id"] and
                                 restored["probe_id"] != restored["container_id"] and
                                 probe["pd"] == build["pd"] and probe["prefix"] == build["prefix"] and
                                 probe["sample"] == sample and sample["byte_count"] > 0 and probe["calls"] > 0)
                    checks["restored_fixture_posting_read"] = ready
            for boundary in ["before", "after"]:
                if case == bench.CRASH and w == 0 and not suffix and boundary == "after":
                    continue
                snap = read(folder / f"worker-{w}/{boundary}.json")
                if fingerprint is None:
                    fingerprint = snap
                checks[f"{phase}.{w}.{boundary}.index_fingerprint"] = (
                    snap == fingerprint and snap["sample_count"] == dataset.NBASE and
                    snap["dimension"] == dataset.DIM and snap["head_count"] >= 16 and
                    len({s["head"] for s in snap["posting_samples"] if s["byte_count"] > 0}) == 16)

        for number, r in zip(numbers, rounds):
            rid = r["id"]
            if r != read(folder / f"round-{number}.json"):
                raise ValueError("round snapshot differs from driver transcript")
            fault = number == 1
            timed_out = any(e["subject"] == rid and e["point"] == "search.dispatch.timeout" for e in events)
            decoded, late = packets(text, rid, number)
            # A storage RPC deadline is not a dispatcher deadline. Classify
            # by target packet order, then independently check pending events and caller.
            packet_outcome = outage_outcome(decoded, late) if fault and case in OUTAGE else None
            expect_timeout = fault and (case in TIMEOUT or packet_outcome == "timeout")
            error = (0x12 if case == bench.RESOURCE else 0x20) if fault and not expect_timeout else 0
            expected = [(2, 0, 0), (3, 0, 0)] + ([] if expect_timeout else [(1, int(bool(error)), error)])
            event_counts = Counter(e["point"] for e in events if e["subject"] == rid and
                                   e["point"].startswith("search.dispatch.received."))
            tag = f"round{number}"
            if fault and case in OUTAGE:
                checks[f"{tag}.decisive_outage_packet_order"] = packet_outcome is not None
            checks[f"{tag}.identified_worker_packets"] = sorted(expected) == sorted(decoded)
            if not (fault and case == bench.CRASH):
                checks[f"{tag}.three_registered_workers"] = r["ring_nodes"] == 3 and r["all_acked"]
            checks[f"{tag}.real_pending_dispatch_receipts"] = event_counts == Counter(
                f"search.dispatch.received.{s}.{c}" for _, s, c in expected)
            checks[f"{tag}.deadline"] = (timed_out == expect_timeout and
                (not timed_out or r["wait_sec"] >= r["deadline_sec"] > 0))
            times = r["worker_times"]
            if fault and (error or expect_timeout):
                # S4 concerns the public wait result, never decoded socket
                # receipts or diagnostic logs.
                caller = r.get("caller_result")
                checks[f"{tag}.S4.caller_reports_outcome"] = (
                    isinstance(caller, dict) and caller.get("successful_workers") == 2 and
                    caller.get("missing_nodes") == ([1] if expect_timeout else []) and
                    caller.get("outcome") == ("timeout" if expect_timeout else
                                              "resource" if case == bench.RESOURCE else "storage"))
            elif isinstance(r.get("caller_result"), dict) or case in OUTAGE:
                checks[f"{tag}.caller_reports_success"] = r.get("caller_result") == {
                    "outcome": "success", "successful_workers": 3, "missing_nodes": []}
            # Historical timing-only waits discarded partial samples on timeout.
            legacy_timeout = expect_timeout and not isinstance(r.get("caller_result"), dict)
            checks[f"{tag}.successful_timings_only"] = (len(times) == (0 if legacy_timeout else 2 if expect_timeout or error else 3)
                                                         and all(math.isfinite(t) and t >= 0 for t in times))
            count = dataset.NQUERY if is_control else 30
            rows, worker_detail = {}, {}
            for w in range(3):
                wr = folder / f"worker-{w}"
                entered = read(wr / f"entered-{number}.json")
                if (entered["round"], entered["id"], entered["worker"]) != (number, rid, w):
                    raise ValueError("worker entry does not match dispatcher")
                result_file = wr / f"query-{number}.json"
                if fault and case == bench.CRASH and w == 0:
                    checks[f"{tag}.no_result_from_dead_worker"] = not result_file.exists()
                    continue
                q = read(result_file)
                shard = partition(q, number, rid, w, count)
                target_outage = fault and w == 0 and case in OUTAGE
                if not target_outage:
                    worker_error = error if w == 0 else 0
                    checks[f"{tag}.worker{w}.status"] = (q["status"], q["error_code"]) == (int(bool(worker_error)), worker_error)
                elif case == bench.DISCONNECT:
                    checks[f"{tag}.S2.disconnected_worker_reports_error"] = disconnect_error(
                        read(folder / "before-reconnect.json"), read(folder / "outage.json"), q, decoded, late)
                else:
                    checks[f"{tag}.deadline_worker_storage_error"] = (
                        (q["status"], q["error_code"]) == (1, 0x20) and
                        [p for p in decoded + late if p[0] == 1] == [(1, 1, 0x20)])
                if shard:
                    if not is_control:
                        checks[f"{tag}.worker{w}.ranked_ids_match_control"] = all(
                            ids == baseline[qid] for qid, ids in shard.items())
                    rows.update(shard)
                worker_detail[w] = {"status": q["status"], "error_code": q["error_code"],
                                    "recall": dataset.score(shard, truth) if shard else None}
            metric = dataset.score(rows, truth) if rows else None
            if is_control:
                checks["control_recall"] = bool(metric and metric["recall_at_10"] > 0 and
                                                metric["recall_at_10"] >= min_recall)
                baseline = rows
            details.append({"phase": phase, **r, "timed_out": timed_out, "received_node_status_error": decoded,
                            "late_node_status_error": late, "workers": worker_detail, "worker_recall": metric,
                            "independent_control_same_queries": dataset.score({q: baseline[q] for q in rows}, truth)
                            if rows and not is_control else None})

    return all(checks.values()), {
        "checks": checks, "rounds": details, "fault_point": None if is_control else bench.POINTS[case],
        "roles": {"dispatcher": "separate", "target_worker": None if is_control else 0,
                  "worker_to_dispatch_node": {"0": 1, "1": 2, "2": 3}},
        "recovery": "fresh three workers and dispatcher" if case in REOPEN else "same process group",
        "scope": "decoded socket receipts vs dispatcher wait return; ranked IDs/recall at workers only",
    }, {"rows": baseline, "fingerprint": fingerprint}
