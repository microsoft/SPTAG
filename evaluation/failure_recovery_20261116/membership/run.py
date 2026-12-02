#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_cases import ContainerRunner, read


def save(path, data):
    part = path.with_suffix(".writing")
    part.write_text(json.dumps(data, indent=2) + "\n")
    part.replace(path)


class Membership(ContainerRunner):
    def role(self, slot, signals, seed):
        suffix = ("driver", "a", "b", "c")[slot]
        name = f"{self.run_id}-{suffix}"
        mounts = ["-v", f"{signals}:/case"]
        if slot:
            copy = self.output / f"disk-{suffix}"
            shutil.copytree(seed / "local", copy)
            mounts += ["-v", f"{copy}:/case/local"]
        cmd = ["/runtime/MembershipProbe", str(slot) if slot else "driver"]
        cid = self.docker("run", "-d", "--name", name, "--label", f"sptag.failure-run={self.run_id}",
                          "--network", self.network, "--network-alias", suffix, "--cpus", "2",
                          "--memory", "3g", "--pids-limit", "512", "--user", f"{os.getuid()}:{os.getgid()}",
                          *mounts, self.image, *cmd).stdout.strip()
        self.containers.append(name)
        self.event(action="start", name=name, container_id=cid, command=cmd)
        return name

    def mutate(self, name, *cmd):
        label = self.docker("inspect", "-f", '{{index .Config.Labels "sptag.failure-run"}}', name)
        if name not in self.containers or label.stdout.strip() != self.run_id:
            raise RuntimeError(f"refusing to alter unowned container: {name}")
        self.docker(*cmd, name)
        self.event(action=" ".join(cmd), name=name)

    def exercise(self, seed_image, phase):
        self.start(True)
        seed, signals = self.output / "seed", self.output / "signals"
        seed.mkdir()
        signals.mkdir()
        probe_image = self.image
        self.image = seed_image
        try:
            builder = self.launch("seed", "seed", seed, ["/runtime/FailureRecoveryCases", "local",
                                  "pd:2379", self.run_id, "/case", "write_control"])
            self.wait_for_exit(builder)
        finally:
            self.image = probe_image
        if phase == "reconfigure":
            return self.reconfigure(signals, seed)
        driver, a, b, c = [self.role(i, signals, seed) for i in range(4)]
        self.wait(b, (signals / "held.json").is_file, "B acquired lease and wrote before pause")
        self.mutate(b, "pause")
        try:
            if not self.state(b)["Paused"]:
                raise RuntimeError("holder not paused")
            save(signals / "holder-paused.json", {"name": b})
            self.wait(c, (signals / "replacement.json").is_file, "replacement holder acquired lease")
            (signals / "resume-stale").touch()
        finally:
            self.mutate(b, "unpause")
        self.wait(driver, (signals / "search-1.json").is_file, "healthy dispatch before departure")
        self.mutate(a, "kill", "--signal", "KILL")
        code = self.docker("wait", a).stdout.strip()
        state = self.state(a)
        if code != "137" or state["OOMKilled"] or state["Running"]:
            raise RuntimeError(f"unverified departure {state}")
        save(signals / "departed.json", {"exit": int(code), "oom": False, "name": a})
        for node in [driver, b, c]:
            self.wait_for_exit(node)
        logs = self.docker("logs", driver)
        return evaluate(signals, logs.stdout + logs.stderr)

    def reconfigure(self, signals, seed):
        ctrl = self.run_id + "-routes"
        self.docker("network", "create", "--internal", "--label", f"sptag.failure-run={self.run_id}", ctrl)
        self.ctrl_net = ctrl

        def boot(role, alias, dispatcher=False):
            name = self.run_id + "-" + role
            net = ctrl if dispatcher else self.network
            disk = self.output / ("disk-" + role)
            shutil.copytree(seed / "local", disk)
            cmd = ["/runtime/MembershipProbe", role]
            cid = self.docker("create", "--name", name, "--label", f"sptag.failure-run={self.run_id}",
                              "--network", net, "--network-alias", alias if dispatcher else alias + "-data", "--cpus", "2",
                              "--memory", "3g", "--pids-limit", "512", "--user", f"{os.getuid()}:{os.getgid()}",
                              "-v", f"{signals}:/case", "-v", f"{disk}:/case/local", self.image, *cmd)
            self.containers.append(name)
            if not dispatcher and role != "observe":
                self.docker("network", "connect", "--alias", alias, ctrl, name)
            self.mutate(name, "start")
            self.event(action="boot", role=role, container_id=cid.stdout.strip(), network=net, alias=alias)
            return name

        observer = boot("observe", "observer")
        first = boot("old-driver", "driver", True)
        a = boot("old-worker", "source")
        self.wait(a, (signals / "at-commit.json").is_file, "A admitted before storage write")
        if a not in self.containers:
            raise RuntimeError("unowned source")
        self.docker("network", "disconnect", ctrl, a)
        attached = json.loads(self.docker("inspect", a).stdout)[0]["NetworkSettings"]["Networks"]
        if set(attached) != {self.network}:
            raise RuntimeError(f"source partition incorrect: {attached.keys()}")
        self.event(action="partition source from dispatcher", name=a, remaining=list(attached))
        self.mutate(first, "kill", "--signal", "KILL")
        self.stop(first)
        second = boot("new-driver", "driver", True)
        b = boot("new-worker", "target")
        self.wait(b, (signals / "new-write.json").is_file, "B committed from reconfigured startup ring")
        (signals / "release-old").touch()
        for node in [observer, a, b, second]:
            self.wait_for_exit(node)
        evidence = {k: read(signals / (k + ".json")) for k in
                    ["source-acked", "precut", "at-commit", "target-acked", "new-write", "late", "observed"]}
        if not (evidence["new-write"]["ok"] and evidence["new-write"]["exact"]):
            raise RuntimeError("new route did not write the target posting")
        stale = evidence["late"]["ok"] and evidence["observed"]["includes_stale_append"]
        return {"configured_replacement_fences_old_commit": "VIOLATION" if stale else
                ("PASS" if not evidence["late"]["ok"] and evidence["observed"]["pre_and_target_only"] else "UNKNOWN"),
                "scope": "operator cold reconfiguration, NOT authoritative revocation or quorum failover",
                "evidence": evidence}

    def cleanup(self):
        super().cleanup()
        if hasattr(self, "ctrl_net"):
            self.docker("network", "rm", self.ctrl_net)


def evaluate(s, log):
    def get(name):
        return read(s / f"{name}.json")

    searches = [get(f"search-{i}") for i in range(4)]
    if not all(len(x["times"]) == 3 and x["nodes"] == [1, 2, 3] for x in searches[:2]):
        raise RuntimeError("healthy control dispatch did not return all three timings")
    observed = {}
    for i, x in enumerate(searches):
        qid = x["id"]
        replies = sorted(int(slot) for slot in re.findall(
            rf"Result id={qid} round={i} node=(\d+) status=0 errorCode=0 ", log))
        if replies != ([1, 2, 3] if i < 2 else [2, 3]):
            raise RuntimeError(f"unexpected successful receipts for id {qid}: {replies}")
        timeout = f"Timeout waiting for results (id={qid}, 1 remaining, nodes=[1])" in log
        observed[qid] = {**x, "reply_slots": replies, "product_timeout": timeout}
    stale = list(observed.values())[2:]
    deadline = all(x["product_timeout"] and x["wait_sec"] >= x["deadline"] - 0.05 and
                   not x["times"] for x in stale)
    retained = all(x["nodes"] == [1, 2, 3] and x["all_acked"] for x in stale)
    drop = get("drop")
    if (s / "beat-1-2.json").exists() or any(
        get(f"beat-{slot}-2")["id"] != drop["id"] for slot in [2, 3]):
        raise RuntimeError("heartbeat loss not isolated to A")
    held, fresh, stale_write, done = [get(k) for k in ("held", "replacement", "stale", "lease-done")]
    lease = (held["write_ok"] and held["exact"] and fresh["token"] != held["token"] and
             fresh["denials"] > 0 and fresh["write_ok"] and fresh["exact"] and
             not stale_write["write_ok"] and stale_write["unchanged"] and stale_write["unlock_api"] == 0
             and done["release_api"] == 1 and done["write_ok"] and done["exact"])
    return {"G1": {"status": "PARTIAL" if deadline else "VIOLATION", "deadline_branch": deadline,
                   "departed_slot_retained_in_both_retries": retained, "dispatch": observed},
            "E1": {"status": "PARTIAL", "lost_heartbeat": drop, "owner_after_loss": held["owner"],
                   "committed_while_heartbeat_missing": held["write_ok"] and held["exact"],
                   "grant_investigation": "not implemented"},
            "M6_live_owner_control": {"status": "PASS" if lease else "VIOLATION",
                                      "before_pause": held, "replacement": fresh,
                                      "resumed_holder": stale_write, "final": done},
            "blocked": {"G2": "no revocation/commit grant", "G3": "no transfer state",
                        "E2": "no durable transfer intent", "E3": "no owner fence/cut",
                        "E4": "no target readiness", "E5": "no durable grant commit",
                        "E6": "no ownership epoch refresh/restart recovery",
                        "E3-E5/M6": "live structural lease is not an ownership transfer",
                        "control_plane_quorum": "no SPTAG membership quorum to interrupt"}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--seed-image", default="sptag-search-sift1m:three")
    p.add_argument("--phase", choices=["dispatch", "reconfigure"], default="dispatch")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir()
    def image(ref):
        return subprocess.check_output(["docker", "image", "inspect", "-f", "{{.Id}}", ref], text=True).strip()
    r = Membership(image(args.image), args.output, 180)
    seed = image(args.seed_image)
    save(args.output / "manifest.json", {"run": r.run_id, "probe_image": r.image, "seed_image": seed,
         "source_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                           for f in ("probe.cpp", "run.py", "Dockerfile")}})
    try:
        verdict = r.exercise(seed, args.phase)
    except Exception as exc:
        save(args.output / "verdict.json", {"status": "HARNESS_ERROR", "error": str(exc)})
        raise
    finally:
        r.cleanup()
    save(args.output / "verdict.json", verdict)
    if args.phase == "reconfigure":
        return int(verdict["configured_replacement_fences_old_commit"] != "PASS")
    return int(not verdict["G1"]["deadline_branch"] or not verdict["E1"]["committed_while_heartbeat_missing"]
               or verdict["M6_live_owner_control"]["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
