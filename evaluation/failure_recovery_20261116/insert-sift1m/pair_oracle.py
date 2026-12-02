"""Reconcile a two-head synchronous RPC against its structural or lock witness."""
from collections import Counter
import struct

from insert_oracle import BASE, DIM, INSERT, RECORD, load_events, matching, only, read, require, snapshot


def source(data, file, offset):
    require(file in ("insert.fbin", "base.fbin") and
            0 <= offset < (BASE if file == "base.fbin" else INSERT), "invalid SIFT coordinate")
    with (data/file).open("rb") as f:
        f.seek(8 + offset * DIM * 4)
        vector = f.read(DIM * 4)
        require(len(vector) == DIM * 4, "short SIFT reference row")
        return vector


def effective(state, live, rows, routed):
    copies = Counter()
    valid = True
    expected = {r["vid"]: r for r in rows}
    for record in state["records"]:
        vid = record["vid"]
        row = expected.get(vid)
        if not row or bytes.fromhex(record["record"])[5:].hex() != row["vector_hex"]:
            valid = False
            continue
        if record["head"] in live and not record["deleted"] and record["version"] == record["current_version"]:
            valid &= record["head"] in routed[vid]
            copies[vid] += 1
    return valid and set(copies) == set(expected)


def conflict_readback(setup, observed, data):
    vid, head = setup["vid"], setup["head"]
    record = bytes.fromhex(setup["record"])
    require(len(record)==RECORD and struct.unpack_from("<i",record)[0]==vid and
            source(data,"base.fbin",vid)==record[5:] and setup["source"]!=head and observed["head"]==head,
            "wrong maintenance source")
    current = observed["current"]
    new = struct.pack("<iB",vid,current)+record[5:]
    old = bytes.fromhex(setup["destination_before"])
    base = b"".join(b for b in map(bytes.fromhex,observed["records"]) if struct.unpack_from("<i",b)[0]<BASE)
    return current != record[4] and current != 254 and base==old+new


def evaluate_pair(case, root, data):
    conflict = case=="reassign_conflict"
    child = case=="split_visibility"
    checks = {}
    def get(file):
        return read(root / (file+".json"))
    topo = get("topology")
    aliases = ("pd","tikv","dispatcher","worker0","worker1","worker2","inspector")
    require(len({topo[a]["id"] for a in aliases})==7 and len({topo[a]["network"] for a in aliases})==1 and
            len({topo[a]["image_id"] for a in aliases})==1, "invalid three-worker topology")
    for i in range(3):
        require(get(f"worker-{i}/ready")=={"worker":i,"ring_nodes":3},"worker not ready")
    ledger, driver = get("ledger-1"), get("driver")
    d = only(driver["rounds"],"insert dispatch")
    did = d["id"]
    require(driver["scenario"]==case and d==get("round-1") and d["round"]==ledger["round"]==1 and
            ledger["dispatch"]==did and d["ring_nodes"]==3 and d["all_acked"],"wrong dispatch")
    rows = ledger["rows"]
    require(len(rows)==len({r["vid"] for r in rows})==len({r["head"] for r in rows})==ledger["queued"]==2,
            "not a two-head chunk")
    for row in rows:
        require(row["vid"]>=BASE and source(data,row["matrix"],row["input_offset"]).hex()==row["vector_hex"],
                "ledger differs from SIFT input")
    h,vid = rows[0]["head"],rows[0]["vid"]
    mapped = get("mapping")
    heads = {m["head"] for m in mapped}
    require(len(heads)==len(mapped)>16 and all(m["key"]==m["head"] for m in mapped),"bad posting map")
    before, after = get("before-1"), get("after-1")
    bh, ah = snapshot(before,heads), snapshot(after,heads)
    require(not before["records"] and sum(n for n,_ in bh.values())>BASE//2,"not pristine Insert state")
    live = set(heads)
    sender, owner = 0,1
    if not conflict:
        producer = get("producer/topology")
        require(all(producer[a]["id"]==topo[a]["id"] for a in ("pd","tikv")) and
                all(producer[a]["id"]!=topo[a]["id"] for a in aliases[2:]), "not same-store new compute epoch")
        cold = get("cold-mapping")
        pubs = get("publications")
        require(heads==set(cold)|{p["head"] for p in pubs},"incomplete structural posting map")
        pub = only([p for p in pubs if p["head"]==h],"target structural entry")
        owner = pub["owner"]
        sender = (owner+1)%3
        require(pub["add"]==child and (h not in cold)==child, "wrong topology transition")
        if child:
            split = get("producer/split-after")
            plan = get("producer/i4-route")
            setup = get("producer/route-setup")
            before_split = get("producer/split-before")
            originals = [bytes.fromhex(r) for r in before_split["records"]]
            base_ids = [struct.unpack_from("<i", r)[0] for r in originals]
            require(len(set(base_ids))==len(originals)==7 and
                    setup["cold_records"]==before_split["records"][:1] and
                    base_ids[0]==before_split["source"] and
                    all(len(r)==RECORD and source(data,"base.fbin",i)==r[5:]
                        for i,r in zip(base_ids,originals)), "invalid private split source")
            sender = plan["sender"]
            require(sender == get("producer/split-operation")["worker"] and sender != owner and
                    setup["held_out"]==plan["input_offset"] and setup["remote_max_distance"]<setup["cold_distance"] and
                    (plan["head"],plan["input_offset"]) == (h, rows[0]["input_offset"]) and
                    all(r["matrix"]=="insert.fbin" for r in rows), "not the splitter's real held-out route")
            require(split["ok"] and h in get("producer/split-operation")["children"],
                    "unverified split child")
        else:
            merge, pair = get("producer/merge-after"), get("producer/merge-before")
            loser = only([k for k in ("source","candidate") if pair[k]==h],"merge loser")
            require(not merge[loser]["present"] and merge["candidate" if loser=="source" else "source"]["current"],
                    "unverified merge retirement")
        live = set(cold)
        for p in pubs:
            (live.add if p["add"] else live.discard)(p["head"])
        for i in range(3):
            v = get(f"worker-{i}/view")
            lag = i==(owner if child else sender)
            require((v["head"],v["version"],v["sender"],v["owner"])==(h,pub["version"],sender,owner) and
                    v["present"]==(not child if lag else child) and (not lag or v["cursor"]<pub["version"]),
                    "missing delayed apply / inconsistent view")
            converged = get(f"worker-{i}/converged")
            checks[f"worker{i}_converged"] = converged["present"]==child and converged["cursor"]>=pub["version"]
    require(all(r["owner"]==owner for r in rows) and rows[1]["head"] in live, "wrong receiver targets")
    logs = [load_events(root,f"worker{i}",False) for i in range(3)]
    origin, peer = logs[sender],logs[owner]
    begin = only(matching(origin,"insert.attempt.begin",did),"begin")["sequence"]
    if child:
        require(any(e["sequence"]<begin for e in matching(origin,"insert.sync.applied-add",h)),
                "sender did not replay the published Add before Insert")
    end = only(matching(origin,"insert.attempt.end",did),"end")["sequence"]
    attempt = [e for e in origin if begin<e["sequence"]<end]
    rid = only(matching(attempt,"remote.before-send"),"origin chunk")["subject"]
    for r in rows:
        only(matching(attempt,f"insert.routed.{r['head']}",r["vid"]),"actual origin route")
    rx = only(matching(peer,"insert.rpc.received",rid),"matched receiver chunk")["sequence"]
    response = only(matching(peer,"remote.before-response",rid),"receiver response")["sequence"]
    rpc = [e for e in peer if rx<e["sequence"]<response]
    only(matching(rpc,"remote.before-apply",0),"synchronous apply")
    injected = Counter((i,e["point"],e["subject"]) for i,log in enumerate(logs) for e in log if e["injected"])
    routed = {r["vid"]:{r["head"]} for r in rows}
    if conflict:
        setup = get("conflict")
        require(setup["head"]==h,"remote chunk missed maintenance destination")
        gate = only([e for e in rpc if e["injected"]],"locked MultiMerge")
        require(injected=={(owner,"storage.multimerge.before",gate["subject"]):1},"wrong lock injection")
        busy = only(matching(rpc,"append.posting-lock-busy",h),"contested same posting lock")
        published = only(matching(peer,"reassign.version-published",setup["vid"]),"maintenance version")
        require(gate["sequence"]<published["sequence"]<busy["sequence"],"not concurrent same-head work")
        checks["effective_maintenance_and_prior_bytes"] = (get("maintenance")["code"]==0 and
            conflict_readback(setup,get("conflict-after"),data))
        checks["unrelated_base_postings_preserved"] = all(ah[k]==bh[k] for k in heads-{h})
    else:
        lag = owner if child else sender
        point = "insert.sync.before-add" if child else "insert.sync.before-delete"
        expected = Counter({(lag,point,h):1})
        if case=="fallback_barrier":
            queued_event = only([e for e in peer if e["injected"] and e["subject"]==vid and
                                 e["point"].startswith("insert.reassigned-remote.")],"enqueued remote fallback")
            expected[(owner,queued_event["point"],vid)]+=1
        require(injected==expected,"incorrect apply or fallback gate")
        miss = only(matching(rpc,"insert.batch-head-miss",h),"actual locked receiver miss")
        if child:
            held = only([e for e in matching(peer,point,h) if e["injected"]],"held owner Add")
            applied = only(matching(peer,"insert.sync.applied-add",h),"owner Add after release")
            require(held["sequence"] < miss["sequence"] < response < applied["sequence"],
                    "owner Add did not bracket the real missed RPC")
        queued = matching(rpc,f"insert.miss-queued.{h}",vid)
        checks["miss_queued_for_reassign"] = len(queued)==1 and queued[0]["sequence"]>miss["sequence"]
        routed[vid]={int(e["point"].split(".")[-1]) for e in peer if e["sequence"]>miss["sequence"] and
                     e["subject"]==vid and e["point"].startswith(("insert.reassigned-local.","insert.reassigned-remote."))}
        routed[vid].discard(h)
        if case=="fallback_barrier":
            require(get("derived-paused")["queued"]>0 and get("derived-paused")["head"]==h and
                    get("derived-release")["head"]==h and
                    get("derived-barrier")["receiver"]==owner,"missing held derived job")
        checks["old_postings_preserved"] = ah==bh
    packets = load_events(root,"driver",False)
    receipts = [dict(sequence=e["sequence"],point=e["point"],injected=e["injected"]) for e in packets
                if e["subject"]==did and e["point"].startswith("insert.dispatch.")]
    require(receipts==d["receipts"],"driver trace mismatch")
    success = False
    for i in range(3):
        o=get(f"worker-{i}/result-1")
        require((o["worker"],o["dispatch"],o["round"])==(i,did,1),"wrong worker operation")
        only(matching(receipts,f"insert.dispatch.received.{i+1}.{o['packet_status']}.{o['packet_code']}"),"decoded packet")
        code = o["add_code"] or o["flush_code"]
        checks[f"worker{i}_propagates_code"] = o["packet_status"]==int(code!=0) and o["packet_code"]==code
        if i==sender:
            require(ledger["add_code"]==o["add_code"],"wrong AddIndex outcome")
            success=o["packet_status"]==0
    require(not matching(receipts,"insert.dispatch.timeout"), "dispatch did not resolve")
    if case=="fallback_barrier":
        checks["no_dispatch_success_while_fallback_held"] = (
            not success or d["wait_return_ns"]>=get("derived-release")["before_resume_ns"])
    durable = effective(after,live,rows,routed)
    checks["reachable_final"] = durable or (case=="merge_stale" and not success)
    if not conflict:
        at = get("at-result")
        snapshot(at,heads)
        checks["success_implies_reachable_at_result"] = not success or effective(at,live,rows,routed)
    return all(checks.values()), dict(checks=checks,dispatch=did,rpc=rid,sender=sender,owner=owner,head=h,vid=vid,
                                      destinations={v:sorted(hs) for v,hs in routed.items()})
