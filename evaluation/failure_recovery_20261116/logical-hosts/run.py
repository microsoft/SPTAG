"""Bounded Linux/Docker controller; use a new output directory for each invocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_cases import ContainerRunner

CASES = ("retry", "reconfigure", "peer", "split-pre", "split-post", "merge-pre", "merge-post", "former-owner-restart")


class Run(ContainerRunner):
    def __init__(self, a, case):
        root = a.output / case
        root.mkdir()
        super().__init__(a.image, root, 160)
        self.case, self.probe = case, a.probe.resolve(strict=True)
        self.bus = root / "bus"
        self.bus.mkdir()
        self.ids = {}

    def launch(self, suffix, alias, root, command, memory="2g"):
        name = f"{self.run_id}-{suffix}"
        infra = suffix in ("pd", "tikv")
        if suffix == "tikv":
            with (root / "tikv.toml").open("a") as out:
                out.write('\n[storage]\nreserve-space="0MB"\n')
        mounts = ["-v", f"{root.resolve()}:" + ("/case" if infra else "/disk")]
        if not infra:
            mounts += ["-v", f"{self.bus.resolve()}:/bus", "-v", f"{self.probe}:/probe:ro",
                       "-v", f"{HERE / 'caller.py'}:/caller.py:ro"]
        cid = self.docker("create", "--name", name, "--label", f"sptag.failure-run={self.run_id}",
                          "--network", self.network, "--network-alias", alias, "--cpus", "2",
                          "--memory", memory, "--pids-limit", "384", "--user", f"{os.getuid()}:{os.getgid()}",
                          *mounts, self.image, *command).stdout.strip()
        self.ids[name] = cid
        self.containers.append(name)
        self.event(action="create", container_id=cid, name=name, alias=alias, disk=str(root), command=command)
        self.docker("start", cid)
        return name

    def role(self, role, phase=1, wi=0, n=2):
        suffix = f"{role}{phase}-{wi}"
        root = self.output / suffix
        if self.case == "former-owner-restart" and role == "worker" and phase == 3:
            root = self.output / f"worker1-{wi}"  # same former-owner disk, new process
        elif role == "worker":
            shutil.copytree(self.output / "seed1-0", root)
        else:
            root.mkdir()
        alias = "dispatch" if role == "driver" else f"w{wi}" if role == "worker" else role
        if role in ("worker", "driver") and phase >= 2 and self.case in ("reconfigure", "former-owner-restart"):
            alias = "new" + alias
        elif role in ("worker", "driver") and phase > 1 and self.case not in ("retry", "reconfigure", "peer"):
            alias = f"g{phase}" + alias
        cmd = ["python3", "/caller.py", self.case] if role in ("caller", "client") else [
            "/probe", role, self.case, self.run_id, str(phase), str(n), str(wi)]
        if role == "client":
            cmd.append(str(wi))
        return self.launch(suffix, alias, root, cmd)

    def stop(self, name, crash=False):
        cid = self.ids[name]
        detail = json.loads(self.docker("inspect", cid).stdout)[0]
        assert detail["Config"]["Labels"]["sptag.failure-run"] == self.run_id
        if detail["State"]["Running"]:
            self.docker("kill", "-s", "KILL", cid) if crash else self.docker("stop", "-t", "1", cid)
        state = self.state(cid)
        if crash and (state["ExitCode"] != 137 or state["OOMKilled"]):
            raise RuntimeError(f"unverified kill: {state}")
        log = self.docker("logs", cid)
        (self.output / (name + ".log")).write_text(log.stdout + log.stderr)
        self.event(action="kill" if crash else "stop", container_id=cid, state=state)
        self.docker("rm", "-v", cid)
        self.containers.remove(name)

    def barrier(self, name, files):
        for file in files:
            self.wait(name, (self.bus / file).is_file, file)

    def execute(self):
        self.start(True)
        seed = self.role("seed")
        self.wait_for_exit(seed)
        self.stop(seed)
        caller = self.role("caller")
        if self.case == "peer":
            for i in range(2):
                self.role("client", wi=i)
        observer = self.role("observer")
        driver = self.role("driver")
        peers = [self.role("worker", wi=i) for i in range(2)]
        if self.case == "former-owner-restart":
            self.barrier(observer, ["snapshot1", "kill-permitted"])
            self.stop(peers[1], crash=True)
            (self.bus / "owner-exited").write_text("true")
            self.barrier(observer, ["snapshot2"])
            self.role("driver", 2, n=3)
            for i in (0, 2):  # slot 1 belongs to A. Do not drain A's WAL by starting a surrogate.
                self.role("worker", 2, i, 3)
            self.barrier(caller, ["restart-permitted"])
            self.role("worker", 3, 1, 3)
        elif self.case in ("retry", "reconfigure"):
            self.barrier(driver, ["completed1", "paused"])
            self.stop(driver, crash=True)
            (self.bus / "lost").write_text("true")
            n = 3 if self.case == "reconfigure" else 2
            self.role("driver", 2, n=n)
            if n == 3:
                for i in range(n):
                    self.role("worker", 2, i, n)
        elif self.case != "peer":
            self.barrier(peers[1], ["cut"])
            self.stop(peers[1], crash=True)
            (self.bus / "lost").write_text("true")
            self.barrier(observer, ["snapshot1"])
            self.role("driver", 2)
            self.role("worker", 2, 0)
            replacement = self.role("worker", 2, 1)
            def cleanup_or_idle():
                events = self.output / "worker2-1/events.jsonl"
                if events.exists():
                    for line in events.read_text().splitlines(keepends=True):
                        if line.endswith("\n"):
                            e = json.loads(line)
                            if e["point"] == "storage.delete.before" and e["injected"]:
                                return e
                return (self.bus / "reopened2").is_file()
            self.wait(replacement, cleanup_or_idle, "replacement cleanup or idle observation")
            hit = cleanup_or_idle()
            if isinstance(hit, dict):
                (self.bus / "cleanup-cut").write_text(json.dumps(hit))
                self.stop(replacement, crash=True)
                self.role("driver", 3)
                self.role("worker", 3, 0)
                self.role("worker", 3, 1)
        self.barrier(caller, ["caller-done"])
        self.wait_for_exit(caller)
        self.wait_for_exit(observer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append", choices=CASES)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output = a.output.resolve()
    a.output.mkdir(exist_ok=False)
    errors = 0
    for case in a.case or CASES:
        r = Run(a, case)
        result = dict(case=case, run=r.run_id, probe_sha256=hashlib.sha256(r.probe.read_bytes()).hexdigest())
        try:
            result["image"] = r.docker("image", "inspect", "-f", "{{.Id}}", r.image).stdout.strip()
            r.execute()
            result["execution"] = "boundaries-recorded"
        except Exception as exc:
            errors += 1
            result["error"] = str(exc)
        finally:
            for name in reversed(r.containers[:]):
                r.stop(name)
            if r.created_network:
                net = json.loads(r.docker("network", "inspect", r.network).stdout)[0]
                assert net["Labels"]["sptag.failure-run"] == r.run_id
                r.docker("network", "rm", net["Id"])
            (r.output / "execution.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
