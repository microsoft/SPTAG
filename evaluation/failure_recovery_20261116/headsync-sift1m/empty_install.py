#!/usr/bin/env python3
"""Cold publisher, interrupted empty bootstrap, second empty host, private observer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import sys
import time
import zlib

from headsync_oracle import payload, require
from install_oracle import mapping

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "insert-sift1m"))
import cold
from run_cases import ContainerRunner, read


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def events(root, role):
    return [json.loads(row) for row in (root / role / f"empty-hs-{role}-events.jsonl").read_text().splitlines()]


def disk_manifest(disk):
    result = {}
    for path in sorted(disk.rglob("*")):
        if path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            row = dict(bytes=path.stat().st_size, sha256=h.hexdigest())
            if path.name in ("cut", "CURRENT") or path.suffix == ".next":
                row["text"] = path.read_text()
            result[path.relative_to(disk).as_posix()] = row
    return result


def oracle(root):
    get = lambda p: read(root / (p + ".json"))
    dead, host_a, host_b = map(get, ("killed", "host-interrupted", "host-resume"))
    require(dead["ExitCode"] == 137 and not dead["OOMKilled"], "no confirmed SIGKILL")
    require(host_a["id"] != host_b["id"] and host_a["hostname"] != host_b["hostname"] and
            all(a != b for a, b in zip(host_a["namespaces"], host_b["namespaces"])) and
            set(host_a["mounts"].values()).isdisjoint(host_b["mounts"].values()), "hosts not isolated")
    require(get("empty-interrupted") == get("empty-resume") == [], "nonempty private disk")
    killed = get("staged-disk")
    nexts = [k for k in killed if k.endswith(".next")]
    require(len(nexts) == 1 and not any(k.endswith("/CURRENT") for k in killed), "expected staged, uninstalled snapshot")
    marker = Path(nexts[0])
    gen = killed[nexts[0]]["text"].strip()
    require(re.fullmatch(r"gen-[0-9]+", gen) and marker.name == gen + ".next", "invalid stage pointer")
    generation = (marker.parent / gen).as_posix()
    cut = killed[generation + "/cut"]["text"].splitlines()
    require(cut[0] == get("origin")["prefix"] and len(cut) == 3 + int(cut[1]) and
            re.fullmatch(r"[a-f0-9]{64}",cut[-1]) and
            dict(tuple(map(int, row.split())) for row in cut[2:-1]) == {0:5,1:0,2:0} and
            killed[generation + "/head.ids"]["bytes"] > 0, "wrong staged native generation")
    a = events(root, "interrupted")
    require(sum(e["point"] == "headsync.snapshot-staged" and e["injected"] and e["subject"] == 5
                for e in a) == 1, "no interrupted production stage")
    history = [json.loads(row) for row in (root/"controller.jsonl").read_text().splitlines()]
    def pos(action, **fields):
        hits = [i for i,e in enumerate(history) if e["action"]==action and
                all(e.get(k)==v for k,v in fields.items())]
        require(len(hits)==1, f"ambiguous controller event {action}: {fields}")
        return hits[0]
    order = [pos("observed",role="interrupted",receipt="staged"),
             pos("start",role="resume",id=host_b["id"]),
             pos("observed",role="observer",receipt="before-compact"),
             pos("permit",role="caller",phase="compact"),
             pos("observed",role="observer",receipt="after-compact"),
             pos("killed",id=host_a["id"]),
             pos("observed",role="observer",receipt="after-kill"),
             pos("permit",role="resume",phase="open"),
             pos("observed",role="observer",receipt="at-five"),
             pos("permit",role="caller",phase="suffix"),
             pos("observed",role="observer",receipt="final")]
    require(order == sorted(order), "compaction/install/restart order not established")
    for role, state in get("survivors").items():
        host = get("host-"+role)
        require(state["id"]==host["id"] and state["started"]==host["started"] and
                state["restarts"]==0 and host["image"]==host_a["image"]==host_b["image"],
                f"{role} did not survive")
    require(set(get("survivors"))=={"caller","observer"}, "missing surviving actors")
    subjects = get("caller/subjects")
    require(len(set(subjects)) == len(subjects) == 8, "wrong mutation set")
    entries = list(map(payload, subjects))
    for phase, want in (("before-compact", entries[:5]), ("after-compact", [None]*5), ("after-kill", [None]*5)):
        require(get("observer/" + phase) == dict(version=5, entries=want, cursors=[0,0,0]),
                f"observer could not establish {phase}")
    baseline = mapping(root / "caller/cold.bin", get("caller/cold")["slots"])
    require(all(h in baseline for h in subjects), "origin does not contain selected subjects")
    failures, samples = [], {}
    def check(value, msg):
        if not value:
            failures.append(msg)
    for phase, version in (("caller/cold", 0), ("resume/opened", 5), ("resume/applied", 8), ("reopen/opened", 8)):
        meta = get(phase)
        heads = mapping(root / (phase + ".bin"), meta["slots"])
        h = hashlib.sha256()
        for gid, vec in sorted(heads.items()):
            h.update(struct.pack("<i", gid) + vec)
        samples[phase] = dict(live=len(heads), sha256=h.hexdigest(), cut=meta["cut"])
        removed = set(subjects[:version])
        check(heads == {g:v for g,v in baseline.items() if g not in removed}, f"{phase}: different full projection")
        if version:
            check(meta["cut"] == {"0":version, "1":0, "2":0}, f"{phase}: mismatched local replay cut")
    check(get("observer/at-five") == dict(version=5,entries=[None]*5,cursors=[5,0,0]), "base ACK mismatch")
    check(get("observer/final") == dict(version=8,entries=[None]*5+entries[5:],cursors=[8,0,0]), "suffix/ACK mismatch")
    b = events(root, "resume")
    seq = [(e["point"], e["subject"]) for e in b if e["point"] in
           ("headsync.snapshot-staged", "insert.sync.applied-delete","headsync.cursor-stored") and e["subject"] != 0]
    # Initial acknowledgement at latest==loaded uses StoreCursor directly;
    # its actual TiKV value is independently checked above.
    check(seq == [("headsync.snapshot-staged", 5)] +
          [("insert.sync.applied-delete", gid) for gid in subjects[5:]] + [("headsync.cursor-stored", 8)],
          "suffix native apply/ack order mismatch")
    disk = root/"disk-resume"
    pointers = list(disk.rglob("headsync/CURRENT"))
    require(len(pointers)==1, "ambiguous final disk generation")
    active = pointers[0].read_text().strip()
    require(re.fullmatch(r"gen-[0-9]+", active), "invalid final disk pointer")
    gen_dir = pointers[0].parent/active
    expected_redo = b"HSR1"+struct.pack("<I",3)
    for v in range(6,9):
        body = bytes.fromhex(entries[v-1])
        expected_redo += struct.pack("<QQ",v,len(body)) + body
    expected_redo += struct.pack("<Q", zlib.crc32(expected_redo))
    check((gen_dir/"cut").read_text().splitlines() == cut and
          sorted(p.name for p in gen_dir.glob("redo-*")) == ["redo-1"] and
          (gen_dir/"redo-1").read_bytes() == expected_redo, "disk cut/contiguous native redo mismatch")
    # An ordinary disk reopen must use its committed generation + redo, not another shared install.
    revents = root/"reopen/empty-hs-reopen-events.jsonl"
    check(not revents.exists() or not any(e["point"] == "headsync.snapshot-staged" for e in events(root,"reopen")),
          "reopen reinstalled shared snapshot instead of recovering its own generation")
    query = get("resume/query")
    check(query["code"] == 0 and 0 <= query["vid"] < 900000, "native query failed")
    return dict(status="VIOLATION" if failures else "PASS", failures=failures, samples=samples,
                subjects=subjects, native_order=seq, durable=get("observer/final"), query=query)


class Run(ContainerRunner):
    def __init__(self, a):
        a.output.mkdir(exist_ok=False)
        super().__init__(a.image, a.output, a.timeout)
        self.seed = a.baseline.resolve(strict=True)
        self.origin = cold.validate(self.seed, read(self.seed / "cold.json")["split"])
        self.ids, self.disks = {}, {}

    def owned(self, name):
        obj = json.loads(self.docker("inspect", self.ids[name]).stdout)[0]
        require(obj["Id"] == self.ids[name] and obj["Config"]["Labels"]["sptag.failure-run"] == self.run_id and
                obj["Image"] == self.image, "unowned container")
        return obj

    def launch(self, suffix, alias, root, command, memory="6g"):
        infra = suffix in ("pd","tikv")
        opts = ["-v", f"{root}:/case"]
        disk = self.disks.get(suffix)
        if infra:
            source = self.seed / "infrastructure" / suffix
            save(self.output / ("restore-"+suffix+".json"), cold.copy_verify(source/"data", root/"data", self.remaining()))
            shutil.copyfile(source / (suffix+".toml"), root / (suffix+".toml"))
        else:
            opts += ["-e", "SIFT_INDEX_ROOT=/index", "-e", "OMP_NUM_THREADS=2", "-v", f"{disk}:/index"]
        name = f"{self.run_id}-{suffix}"
        cid = self.docker("create", "--name", name, "--hostname", name, "--network", self.network,
                          "--network-alias", alias, "--label", f"sptag.failure-run={self.run_id}",
                          "--user", f"{os.getuid()}:{os.getgid()}", "--cpus", "4", "--pids-limit", "512",
                          "--memory", memory, *opts, self.image, *command).stdout.strip()
        self.containers.append(name)
        self.ids[name] = cid
        obj = self.owned(name)
        mounts = {x["Destination"]:x["Source"] for x in obj["Mounts"]}
        want = {"/case":str(root)}
        if not infra:
            want["/index"] = str(disk)
        require(mounts == want and len(obj["NetworkSettings"]["Networks"]) == 1, "unexpected container access")
        self.docker("start", cid)
        self.event(action="start", role=suffix, id=cid, mounts=mounts)
        if not infra and suffix != "reopen":
            ns = self.docker("exec", cid, "sh", "-c",
                "for n in uts pid mnt ipc net; do readlink /proc/self/ns/$n; done").stdout.splitlines()
            require(len(ns)==5, "no Linux namespace receipt")
            save(self.output/f"host-{suffix}.json", dict(id=cid, hostname=name, namespaces=ns,
                 image=obj["Image"], mounts=mounts, started=self.state(cid)["StartedAt"]))
        return name

    def role(self, role, disk=None):
        disk = disk or self.output / ("disk-" + role)
        if role != "reopen":
            disk.mkdir()
        self.disks[role] = disk
        if role == "caller":
            save(self.output / "restore-origin.json", cold.copy_verify(self.seed/"index", disk, self.remaining()))
        if role in ("interrupted","resume"):
            save(self.output / f"empty-{role}.json", sorted(p.name for p in disk.iterdir()))
        out = self.output / role
        out.mkdir()
        cmd = ["/runtime/FailureRecoveryCases", "empty-hs-"+role, "pd:2379",self.origin["prefix"], "/case", "empty"]
        if role=="resume":
            # Keep both hosts' namespaces alive concurrently so Linux cannot
            # recycle namespace inode numbers. Start the native open only after SIGKILL.
            cmd = ["sh","-c",'while test ! -f /case/allow-open; do sleep .1; done; exec "$@"',"gate",*cmd]
        return self.launch(role, role, out, cmd)

    def receipt(self, role, n):
        self.wait(self.ids[f"{self.run_id}-{role}"], (self.output/role/(n+".json")).is_file, role+"/"+n)
        self.event(action="observed", role=role, receipt=n)

    def allow(self, role, n):
        self.event(action="permit",role=role,phase=n)
        (self.output/role/("allow-"+n)).touch(exist_ok=False)

    def observe(self, n):
        self.allow("observer", n)
        self.receipt("observer", n)

    def run(self):
        save(self.output/"origin.json", self.origin)
        self.start(True)
        observer, caller = self.role("observer"), self.role("caller")
        self.receipt("caller","published-5")
        interrupted = self.role("interrupted")
        self.receipt("interrupted","staged")
        resume = self.role("resume")
        self.observe("before-compact")
        self.allow("caller","compact")
        self.receipt("caller","compacted")
        self.observe("after-compact")
        require(self.owned(interrupted)["State"]["Running"], "victim not alive after compaction")
        self.docker("kill","--signal","KILL",self.ids[interrupted])
        self.docker("wait",self.ids[interrupted])
        save(self.output/"killed.json",self.owned(interrupted)["State"])
        self.event(action="killed",id=self.ids[interrupted])
        self.observe("after-kill")
        save(self.output/"staged-disk.json",disk_manifest(self.disks["interrupted"]))
        self.allow("resume","open")
        self.receipt("resume","opened")
        self.observe("at-five")
        self.allow("caller","suffix")
        self.receipt("caller","published-8")
        self.observe("final")
        self.allow("resume","sample")
        self.wait_for_exit(self.ids[resume])
        self.wait_for_exit(self.ids[self.role("reopen",self.disks["resume"])])
        self.allow("caller","done")
        self.wait_for_exit(self.ids[caller])
        self.wait_for_exit(self.ids[observer])
        survivors={}
        for role,name in (("caller",caller),("observer",observer)):
            obj=self.owned(name)
            survivors[role]=dict(id=obj["Id"],started=obj["State"]["StartedAt"],restarts=obj["RestartCount"])
        save(self.output/"survivors.json",survivors)
        return oracle(self.output)

    def clean(self):
        self.case_deadline = None
        for name in reversed(self.containers):
            cid = self.owned(name)["Id"]
            if self.state(cid)["Running"]:
                self.docker("stop","--time","3",cid)
            with (self.output/(name+".log")).open("w") as log:
                result=self.docker("logs",cid)
                log.write(result.stdout+result.stderr)
            self.docker("rm","-v",cid)
        if self.created_network:
            net=json.loads(self.docker("network","inspect",self.network).stdout)[0]
            require(net["Labels"]["sptag.failure-run"]==self.run_id,"wrong network owner")
            self.docker("network","rm",net["Id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True)
    p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    require(re.fullmatch(r"sha256:[a-f0-9]{64}",a.image),"immutable counterpart image ID required")
    r=Run(a)
    result=dict(run_id=r.run_id,image=r.image,status="HARNESS_ERROR")
    try:
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
        r.case_deadline=time.monotonic()+r.timeout
        result.update(r.run())
    except Exception as exc:
        result["error"]=str(exc)
    finally:
        try:
            r.clean()
        finally:
            save(r.output/"verdict.json",result)
    print(json.dumps(result),flush=True)
    sys.exit(0 if result["status"]=="PASS" else 1)
