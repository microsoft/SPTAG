"""Re-evaluate retained native evidence; never infer a cleanup kill from a restart."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def must(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def records(s):
    for k, v in s.items():
        key, value = bytes.fromhex(k), bytes.fromhex(v)
        if len(key) == 4 and len(value) % 37 == 0:
            for j in range(0, len(value), 37):
                row = value[j:j+37]
                yield struct.unpack("<i", key)[0], *struct.unpack("<iB", row[:5]), row[5:].hex()


def e6_restart(root, run, created, kill):
    bus = root/"bus"
    get = lambda name: read(bus/name)
    roles = {e["name"][len(run["run"])+1:]: e for e in created.values()}
    a, b, restart = [roles[n] for n in ("worker1-1", "worker2-2", "worker3-1")]
    must(len(kill)==1 and kill[0]["container_id"]==a["container_id"] and
         kill[0]["state"]["ExitCode"]==137 and not kill[0]["state"]["OOMKilled"], "A not killed at cut")
    must(a["disk"] == restart["disk"] != b["disk"] and
         len(set(e["disk"] for e in created.values()))==len(created)-1 and
         kill[0]["time"] < b["time"] < restart["time"], "invalid replacement/restart order or disk reuse")
    must(get("caller-done") and get("kill-permitted") and get("restart-permitted"), "incomplete caller sequence")
    snapshots = [get("snapshot"+str(i)) for i in range(5)]
    x, old, new, end = [get(k) for k in ("input","allocated1","activated","restart-finished")]
    must(get("completed1")["acked"] and len(get("completed1")["times"])==2 and
         old["owner"]==2 and new["owner"]==end["owner"]==3 and new["ring"]==end["ring"]==[1,2,3], "route change")
    batch, = get("paused")["wal"]
    item, = batch["items"]
    bid = batch["id"]
    h = x["head"]
    must(item["count"]==1 and item["layer"]==0 and item["head"]==h==new["head"]==old["head"], "wrong target")
    raw = bytes.fromhex(item["record"])
    vid, version = struct.unpack_from("<iB",raw)
    must(vid==old["vid"] and len(raw)==37 and raw[5:].hex()==x["payload"] and x["payload"]!=new["payload"],
         "indistinguishable inputs")
    wk = f"wal/rappend/1/{bid}".encode().hex()
    must(wk not in snapshots[0] and snapshots[1][wk]==snapshots[2][wk]==snapshots[3][wk] and
         raw in bytes.fromhex(snapshots[1][wk]) and get("restart-loading")["wal"]==[batch] and
         get("restart-loading")["worker"]==1, "wrong or missing WAL generation")
    must(end["wal"]==[] and wk not in snapshots[4], "startup WAL not drained")
    key = struct.pack("<i",x["key"]).hex()
    data = [bytes.fromhex(s[key]) for s in snapshots]
    must(all(len(s)%37==0 for s in data), "bad posting alignment")
    rows = [[s[j:j+37] for j in range(0,len(s),37)] for s in data]
    counts = [rr.count(raw) for rr in rows]
    same = lambda r: struct.unpack_from("<i",r)[0]==new["vid"] and r[5:].hex()==new["payload"]
    bcounts = [sum(map(same,rr)) for rr in rows]
    must(counts[:4]==[0]*4 and bcounts==[0,0,0,1,1] and data[0]==data[1]==data[2] and
         data[3].startswith(data[2]), "not a unique pre-restart cut")
    events = [json.loads(line) for line in (root/"worker1-1/events.jsonl").read_text().splitlines()]
    paused, = [e for e in events if e["point"]=="remote.before-apply" and e["injected"] and e["subject"]==bid]
    applied, = [e for e in events if e["point"]=="remote.before-apply" and not e["injected"] and e["subject"]==bid]
    must(applied["process_epoch"] != paused["process_epoch"], "not native replay in new process")
    job = [e for e in events if e["process_epoch"]==applied["process_epoch"] and e["sequence"]>=applied["sequence"]]
    done, = [e for e in job if e["point"]=="remote.before-wal-delete" and e["subject"]==bid]
    writer = any(e["point"]=="storage.multimerge.after" and e["sequence"]<done["sequence"] for e in job)
    attributable = writer and data[4]==data[3]+raw and counts[4]==1
    return dict(case=run["case"], run=run["run"], image=run["image"], probe_sha256=run["probe_sha256"],
                verdict="VIOLATION" if attributable else "INCONCLUSIVE", attributable_old_commit=attributable,
                head=h, batch_id=bid, wal_key=bytes.fromhex(wk).decode(), former_vid=vid, version=version,
                former_payload=x["payload"], replacement=new, wal_present=[wk in s for s in snapshots],
                old_aligned_copies=counts, replacement_aligned_copies=bcounts, posting_bytes=list(map(len,data)),
                receiver_epochs=[paused["process_epoch"],applied["process_epoch"]], restarted_owner_view=end["owner"],
                restarted_local_multimerge_success=writer,
                snapshot_sha256=[hashlib.sha256((bus/f"snapshot{i}").read_bytes()).hexdigest() for i in range(5)])


def evaluate(root):
    run = read(root / "execution.json")
    case = run["case"]
    bus = root / "bus"
    get = lambda name: read(bus / name)
    if "error" in run:
        return dict(case=case, verdict="HARNESS_ERROR", reason=run["error"])
    events = [json.loads(line) for line in (root / "controller.jsonl").read_text().splitlines()]
    created = {e["container_id"]: e for e in events if e["action"] == "create"}
    kill = [e for e in events if e["action"] == "kill"]
    if case=="former-owner-restart":
        return e6_restart(root,run,created,kill)
    must(len(set(e["disk"] for e in created.values())) == len(created), "role disks overlap")
    must(get("caller-done") and all((bus/f"snapshot{i}").exists() for i in range(3)), "observer incomplete")
    details = dict(case=case, run=run["run"], image=run["image"], probe_sha256=run["probe_sha256"],
                   snapshot_sha256=[hashlib.sha256((bus/f"snapshot{i}").read_bytes()).hexdigest() for i in range(3)])
    if case != "peer":
        must(len(kill) == 1 + int((bus/"cleanup-cut").exists()) and
             all(e["state"]["ExitCode"] == 137 and not e["state"]["OOMKilled"] for e in kill), "kill")
        details["killed"] = created[kill[0]["container_id"]]["name"]
    if case in ("retry", "reconfigure"):
        a, b = get("allocated1"), get("allocated2")
        x = get("input")
        must(get("request1") == get("request2") == x and not (bus/"reply1").exists(), "caller did not lose/retry original")
        must(len(get("completed1")["times"]) == 2 and get("drained"), "old work did not finish")
        rec = get("paused")["wal"][0]["items"][0]
        vid, ver = struct.unpack_from("<iB", bytes.fromhex(rec["record"]))
        must((vid, rec["head"], rec["record"][10:]) == (a["vid"], x["head"], x["payload"]), "wrong held WAL item")
        snaps = [get("snapshot"+str(i)) for i in range(3)]
        parsed = [list(records(s)) for s in snaps]
        matches = [[{"head": h, "vid": v, "version": rv} for h,v,rv,payload in rows if payload == x["payload"]]
                   for rows in parsed]
        must(not matches[0] and not matches[1], "held item unexpectedly present before retry")
        must(any(bytes.fromhex(rec["record"]) in bytes.fromhex(v) for v in snaps[1].values()), "no independent admission")
        must(get("completed2")["ring"] == list(range(1, (3 if case=="reconfigure" else 2)+1)), "retry ring")
        must((a["owner"] != b["owner"]) == (case=="reconfigure"), "not requested routing transition")
        live = []
        for r in matches[-1]:
            key = f"v:0:{r['vid']:010}".encode().hex()
            cur = int(snaps[2].get(key, "ff"), 16)
            if cur != 254 and cur == r["version"]:
                live.append(r)
        base = Counter(parsed[0])
        intact = base <= Counter(parsed[2])
        allocated = {a["vid"], b["vid"]}
        collisions = sorted({v for rows in (parsed[0], parsed[2]) for _,v,_,payload in rows
                             if v in allocated and payload != x["payload"]})
        ok = (get("reply2")["success"] and a["vid"] == b["vid"] and intact and not collisions and
              {(r["vid"],r["head"]) for r in live} == {(a["vid"],x["head"])})
        details.update(verdict="PASS" if ok else "VIOLATION", original=a, retry=b,
                       retry_ack=get("reply2")["success"], original_response_delivered=False,
                       held_version=ver, live_final=live, base_records_preserved=intact,
                       prior_physical_records=sum(base.values()), other_payload_collisions=collisions)
    elif case == "peer":
        x, pub = get("input"), get("publication")
        ack, final = [[get(cut+str(i)) for i in range(2)] for cut in ("ack-query","final-query")]
        must(get("reply1")["success"] and pub["version"] > ack[0]["cursor"] and not ack[0]["child_present"],
             "no delayed peer at observed success")
        durable = [r for r in records(get("snapshot1")) if r[0]==x["head"] and r[1]==get("allocated1")["vid"]
                   and r[3]==x["payload"]]
        ok = (bool(durable) and ack[1]["child_present"] and ack[1]["reachable"] and x["head"] in ack[1]["matching_heads"] and
              all(r["reachable"] and r["child_present"] and x["head"] in r["matching_heads"] for r in final) and
              final[0]["cursor"]>=pub["latest"])
        details.update(verdict="PASS" if ok else "VIOLATION", publication=pub, child=x["head"], vid=get("allocated1")["vid"],
                       at_ack=ack, after_replay=final, raw_matching_records=len(durable))
    else:
        interrupted = (bus/"cleanup-cut").exists()
        cut, reopened = get("cut"), get("reopened3" if interrupted else "reopened2")
        k = struct.pack("<i",cut["key"]).hex()
        a,b = get("snapshot1"),get("snapshot2")
        source_present = k in a
        must(source_present == case.endswith("pre"), "durable cut differs from requested side of retirement")
        missing = reopened.get("missing_postings", [])
        before = {r["record"] for rows in get("before")["postings"].values() for r in rows if
                  r["current_version"] == r["version"] and not r["deleted"]}
        current = {r["record"] for rows in reopened["postings"].values() for r in rows if
                   r["current_version"] == r["version"] and not r["deleted"]}
        details.update(verdict="INCOMPLETE", retirement_cut=cut, reached_native_cleanup=interrupted,
                       interrupted_first_replacement=interrupted, missing_mapped_postings=missing,
                       missing_preexisting_live_payloads=len(before-current),
                       raw_retired_key_after_reopen=k in b, raw_keyspace_unchanged=a==b)
    return details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case_directory", nargs="+", type=Path)
    args = p.parse_args()
    print(json.dumps([evaluate(root) for root in args.case_directory], indent=2))
