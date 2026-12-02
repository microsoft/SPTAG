"""Compare every live global head and its vector, independent of slot packing."""
import hashlib
import json
import struct
from headsync_oracle import payload, require


def mapping(path, slots):
    row=struct.Struct("<iiB512s")
    data=path.read_bytes()
    require(len(data)==slots*row.size and slots>0,"invalid full-head evidence length")
    alive={}
    for i,(local,global_id,live,vector) in enumerate(row.iter_unpack(data)):
        require(local==i and live in (0,1),"malformed slot evidence")
        if live:
            require(global_id not in alive,"duplicate live global head")
            alive[global_id]=vector
    return alive


def evaluate_install(root,read):
    case="snapshot_install_crash"
    heads=read("subjects")
    require(len(set(heads))==len(heads)==8,"wrong H4 subjects")
    encoded=list(map(payload,heads))
    require(read("driver")==dict(scenario=case,ring_nodes=3,all_acked=True),"wrong topology")
    for v,missing in ((5,1),(7,6)):
        require(read(f"compacted-{v}")==dict(removed=missing,before=encoded[missing-1],healthy_cursor=v),
                "missing real compaction preimage")
        require(read(f"observed-gap-{v}")==dict(first_missing=missing,last_retained=v,last_bytes=encoded[v-1]),
                "missing real gapped read")
    dead,live,cut=map(read,("killed","restarted","kill-ready"))
    require(dead["exit"]==137 and dead["oom"] is False and dead["worker"]==1 and
            dead["id"]==live["id"] and dead["started"]!=live["started"],"same-identity SIGKILL/restart missing")
    require(cut["point"]=="headsync.snapshot-staged" and cut["version"]==7,"wrong installer cut")
    events=[json.loads(line) for line in (root/"sift-headsync-worker1-events.jsonl").read_text().splitlines()]
    def stages(v):
        return [e for e in events if e["point"]=="headsync.snapshot-staged" and e["subject"]==v]
    deaths=[e for e in stages(7) if e["injected"]]
    require(len(deaths)==1 and any(e["process_epoch"]==deaths[0]["process_epoch"] and not e["injected"]
            and e["sequence"]<deaths[0]["sequence"] for e in stages(5)), "missing prior install or actual cut")
    disk=read("sync-inspection")
    expected=encoded.copy()
    expected[0]=expected[5]=""
    ok=disk==dict(version=8,entries=expected,cursors=[8]*3) and cut["old_cursor"]==5
    ok &= read("operation")==dict(scenario=case,return_version=8)
    killed_files,after_files=map(read,("killed-install-files","after-install-files"))
    prefix=read("build-manifest")["prefix"]
    directory="hs-checkpoint/headsync/"
    def generation_cut(files,gen):
        require(gen.startswith("gen-") and gen[4:].isdigit(),"invalid generation selector")
        key=directory+gen+"/"
        lines=files[key+"cut"]["text"].splitlines()
        require(lines[0]==prefix and len(lines)==2+int(lines[1]) and
                files[key+"head.ids"]["bytes"]>0,"invalid generation/namespace")
        return dict(tuple(map(int,line.split())) for line in lines[2:])
    def manifest(files,pointer):
        return generation_cut(files,files[directory+pointer]["text"].strip())
    staged=[p[len(directory):] for p in killed_files if p.startswith(directory) and p.endswith(".next")]
    require(len(staged)==1 and manifest(killed_files,staged[0]).get(0)==7,"wrong staged generation")
    active_seven=read("worker-1/installed-seven")["active_generation"]
    ok &= manifest(killed_files,"CURRENT").get(0)==5 and generation_cut(after_files,active_seven).get(0)==7
    ok &= manifest(after_files,"CURRENT").get(0) in (7,8)
    baseline=read("worker-2/cold")
    cold=mapping(root/"worker-2/cold.bin",baseline["slots"])
    require(all(h in cold for h in heads),"subjects missing from cold full mapping")
    samples={}
    def check(i,phase,v):
        key=f"worker-{i}/{phase}"
        state=read(key)
        seen=mapping(root/(key+".bin"),state["slots"])
        h=hashlib.sha256()
        for gid,vector in sorted(seen.items()):
            h.update(struct.pack("<i",gid)+vector)
        samples[key]=dict(cursor=state["cursor"],live=len(seen),sha256=h.hexdigest(),subjects=state["present"])
        removed=set(heads[:v])
        return (seen=={j:vec for j,vec in cold.items() if j not in removed} and
                state["present"]==[x not in removed for x in heads] and state["cursor"]==v)
    for i in range(3):
        for phase,v in (("cold",0),("installed-five",5),("installed-seven",7),("after-suffix",8)):
            ok &= check(i,phase,v)
    restored=read("worker-1/normal-reopen")["cursor"]
    ok &= restored in (5,7) and check(1,"normal-reopen",restored)
    ok &= check(1,"post-suffix-reopen",8)
    if restored==5:
        require(read("reopened-gap-7")==read("observed-gap-7") and
                any(e["process_epoch"]!=deaths[0]["process_epoch"] for e in stages(7)),
                "old base without normal gap retry")
    new=[e for e in events if e["process_epoch"]!=deaths[0]["process_epoch"]]
    replay=[e for e in new if e["point"]=="insert.sync.applied-delete" and e["subject"]==heads[-1]]
    ok &= len(replay)==1 and any(e["point"]=="headsync.cursor-stored" and e["subject"]==8 and
            e["sequence"]>replay[0]["sequence"] for e in new)
    probe=read("worker-1/reopen-query")
    ok &= probe["success"] and 0<=probe["vid"]<900000
    return bool(ok),dict(scope="real staged install interrupted on intact worker disk",subjects=heads,
                         samples=samples,durable=disk,old_epoch=deaths[0]["process_epoch"],query=probe)
