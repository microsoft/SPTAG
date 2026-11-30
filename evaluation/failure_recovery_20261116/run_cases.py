#!/usr/bin/env python3
"""Fault suites: shared execution, separate current and historical oracles."""
import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path


HARNESS_ERRORS = (RuntimeError, TimeoutError, OSError, ValueError, KeyError, subprocess.TimeoutExpired)


def read(path):
    return json.loads(path.read_text())


def count(snapshot, vid, current_only=True):
    return sum(1 for records in snapshot["postings"].values() for record in records
               if record["vid"] == vid and
               (not current_only or (not record["deleted"] and
                                     record["version"] == record["current_version"])))


def valid_records(snapshot):
    return {r["record"] for records in snapshot["postings"].values() for r in records
            if not r["deleted"] and r["version"] == r["current_version"]}


class ContainerRunner:
    def __init__(self, image, output, timeout):
        self.image = image
        self.output = output.resolve()
        self.timeout = timeout
        self.run_id = "sptag-fr-" + uuid.uuid4().hex[:12]
        self.network = self.run_id
        self.containers = []
        self.created_network = False
        self.log_sequence = 0
        self.case_deadline = None

    def remaining(self):
        if self.case_deadline is None:
            return self.timeout
        seconds = self.case_deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("testbench deadline expired (not a product timeout)")
        return seconds

    @staticmethod
    def uses_storage(case):
        return True

    def event(self, **fields):
        with (self.output / "controller.jsonl").open("a") as out:
            out.write(json.dumps({"time": time.time(), **fields}) + "\n")

    def docker(self, *args, check=True):
        proc = subprocess.run(["docker", *map(str, args)], capture_output=True, text=True,
                              timeout=self.remaining())
        if check and proc.returncode:
            raise RuntimeError(f"docker {' '.join(map(str, args))}: {proc.stderr}")
        return proc

    def launch(self, suffix, alias, root, command, memory="4g"):
        name = f"{self.run_id}-{suffix}"
        proc = self.docker("run", "-d", "--name", name, "--label", f"sptag.failure-run={self.run_id}",
                          "--network", self.network, "--network-alias", alias,
                          "--cpus", "2", "--memory", memory, "--pids-limit", "512",
                          "--user", f"{os.getuid()}:{os.getgid()}",
                          "-v", f"{root.resolve()}:/case", self.image, *command)
        self.containers.append(name)
        self.event(action="start", name=name, container_id=proc.stdout.strip(), command=command)
        return name

    def state(self, name):
        return json.loads(self.docker("inspect", name).stdout)[0]["State"]

    def wait(self, name, predicate, description):
        deadline = time.monotonic() + self.remaining()
        while time.monotonic() < deadline:
            if predicate():
                return
            state = self.state(name)
            if not state["Running"]:
                if predicate():
                    return
                raise RuntimeError(f"{description}: {name} exited {state['ExitCode']}; see container log")
            time.sleep(0.1)
        raise TimeoutError(description)

    def wait_for_exit(self, name):
        if self.docker("wait", name).stdout.strip() != "0":
            raise RuntimeError("native case failed after writing evidence")

    def stop(self, name, crash=False):
        self.event(action="crash" if crash else "stop", name=name)
        if self.state(name)["Running"]:
            if crash:
                self.docker("kill", "--signal", "KILL", name)
            else:
                self.docker("stop", "--time", "3", name)
        exit_code = self.docker("wait", name).stdout.strip()
        log = self.docker("logs", name)
        self.log_sequence += 1
        log_path = self.output / f"{name}-{self.log_sequence}.log"
        log_path.write_text(log.stdout + log.stderr)
        self.event(action="exit", name=name, exit_code=exit_code, log=log_path.name)
        self.docker("rm", name)
        self.containers.remove(name)

    def start(self, use_storage):
        self.docker("network", "create", "--internal", "--label", f"sptag.failure-run={self.run_id}", self.network)
        self.created_network = True
        if use_storage:
            self.start_storage()

    def start_storage(self):
        infrastructure = self.output / "infrastructure"
        infrastructure.mkdir()
        pdroot, kvroot = infrastructure / "pd", infrastructure / "tikv"
        pdroot.mkdir()
        kvroot.mkdir()
        (pdroot / "pd.toml").write_text('[replication]\nmax-replicas=1\n')
        pd = self.launch("pd", "pd", pdroot, [
            "/runtime/pd-server", "--name=pd", "--data-dir=/case/data",
            "--config=/case/pd.toml",
            "--client-urls=http://0.0.0.0:2379", "--advertise-client-urls=http://pd:2379",
            "--peer-urls=http://0.0.0.0:2380", "--advertise-peer-urls=http://pd:2380",
            "--initial-cluster=pd=http://pd:2380"], "1g")
        ip = json.loads(self.docker("inspect", pd).stdout)[0]["NetworkSettings"]["Networks"][self.network]["IPAddress"]

        def healthy():
            try:
                with urllib.request.urlopen(f"http://{ip}:2379/pd/api/v1/health", timeout=2) as response:
                    members = json.load(response)
                    return response.status == 200 and bool(members) and all(x["health"] for x in members)
            except (OSError, ValueError):
                return False
        self.wait(pd, healthy, "PD health")
        (kvroot / "tikv.toml").write_text(
            '[storage.block-cache]\ncapacity="128MB"\n'
            '[rocksdb]\nmax-background-jobs=2\n')
        tikv = self.launch("tikv", "tikv", kvroot, [
            "/runtime/tikv-server", "--addr=0.0.0.0:20160", "--advertise-addr=tikv:20160",
            "--status-addr=0.0.0.0:20180", "--pd=pd:2379", "--data-dir=/case/data",
            "--config=/case/tikv.toml"], "3g")

        def store_ready():
            try:
                with urllib.request.urlopen(f"http://{ip}:2379/pd/api/v1/stores", timeout=2) as response:
                    return any(s["store"].get("state_name") == "Up" for s in json.load(response).get("stores", []))
            except (OSError, ValueError):
                return False
        self.wait(tikv, store_ready, "TiKV store registration")

    def native(self, case, role, root, scenario=None):
        return self.launch(f"{case}-{role}", "sender" if role == "sender" else "receiver", root,
                           ["/runtime/FailureRecoveryCases", role, "pd:2379",
                            f"{self.run_id}-{case}", "/case", scenario or case])

    @staticmethod
    def observed(root, role, point, injected=False):
        path = root / f"{role}-events.jsonl"
        if not path.exists():
            return False
        # Ignore only an unfinished final line while the producer is writing.
        lines = path.read_text().splitlines(keepends=True)
        return any(e["point"] == point and (not injected or e["injected"])
                   for e in (json.loads(line) for line in lines if line.endswith("\n")))

    @classmethod
    def triggered(cls, root, role, point):
        return cls.observed(root, role, point, injected=True)

    def execute_case(self, case, root):
        raise NotImplementedError

    def evaluate(self, case, root):
        raise NotImplementedError

    def run_case(self, case):
        root = self.output / case
        root.mkdir()
        started = time.monotonic()
        owned_before = set(self.containers)
        self.case_deadline = started + self.timeout
        try:
            self.execute_case(case, root)
            passed, evidence = self.evaluate(case, root)
            result = {"case": case, "status": "PASS" if passed else "VIOLATION", "evidence": evidence}
        except HARNESS_ERRORS as exc:
            result = {"case": case, "status": "HARNESS_ERROR", "error": str(exc)}
        finally:
            self.case_deadline = None  # cleanup must still run after the watchdog expires
            for name in list(self.containers):
                if name not in owned_before:
                    self.stop(name)
        result["elapsed_seconds"] = time.monotonic() - started
        (root / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    def cleanup(self):
        for name in list(reversed(self.containers)):
            self.stop(name)
        if self.created_network:
            self.docker("network", "rm", self.network)
