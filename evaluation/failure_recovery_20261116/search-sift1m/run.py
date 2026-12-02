#!/usr/bin/env python3
"""Reproduce the distributed SIFT1M Search fault suite on one Linux Docker host."""
import argparse
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import search_bench as bench
from run_cases import ContainerRunner, read

import dataset
import oracle


def save(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


class SiftRunner(ContainerRunner):
    def __init__(self, args, image_id, truth):
        super().__init__(image_id, args.output, args.timeout)
        self.args = args
        self.truth = truth
        self.index = self.output / "index"
        self.index.mkdir()
        self.prefix = "sift1m-" + self.run_id
        self.ids = {}
        self.logs = {}
        self.control = None

    def launch(self, suffix, alias, root, command, memory="4g"):
        infra = suffix in ("pd", "tikv")
        name = f"{self.run_id}-{suffix}"
        mounts = ["-v", f"{root.resolve()}:/case"]
        if not infra:
            mounts += ["-v", f"{self.args.data}:/data:ro", "-v", f"{self.index}:/index",
                       "-e", "SIFT_INDEX_ROOT=/index", "-e", "OMP_NUM_THREADS=2"]
        proc = self.docker("create", "--name", name, "--label", f"sptag.failure-run={self.run_id}",
                           "--network", self.network, "--network-alias", alias, "--cpus",
                           "2" if infra else str(self.args.cpus), "--memory", memory,
                           "--pids-limit", "512", "--user", f"{os.getuid()}:{os.getgid()}",
                           *mounts, self.image, *command)
        self.ids[name] = proc.stdout.strip()
        if alias == "dispatcher":
            phase = "reopen" if suffix.endswith("-reopen") else "first"
            self.logs[name] = root / phase / "dispatcher.log"
        self.containers.append(name)
        self.event(action="create", container_id=self.ids[name], name=name, alias=alias, command=command)
        self.mutate("start", name)
        return name

    def owned(self, name):
        container_id = self.ids[name]
        inspect = json.loads(self.docker("inspect", container_id).stdout)[0]
        if (inspect["Id"] != container_id or
                inspect["Config"]["Labels"].get("sptag.failure-run") != self.run_id):
            raise RuntimeError(f"refusing to alter unowned container: {name}")
        return container_id

    def mutate(self, action, name, *options):
        container_id = self.owned(name)
        proc = self.docker(action, *options, container_id)
        self.event(action=action, name=name, container_id=container_id, options=options)
        return proc

    def cleanup(self):
        errors = []
        for name in list(reversed(self.containers)):
            try:
                self.stop(name)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        if self.created_network:
            net = json.loads(self.docker("network", "inspect", self.network).stdout)[0]
            if net["Labels"].get("sptag.failure-run") != self.run_id:
                raise RuntimeError(f"refusing to alter unowned network: {self.network}")
            self.docker("network", "rm", net["Id"])
        if errors:
            raise RuntimeError("; ".join(errors))

    def stop(self, name):
        container_id = self.owned(name)
        state = self.state(container_id)
        if state["Paused"]:
            self.mutate("unpause", name)
        if state["Running"]:
            self.mutate("stop", name, "--time", "3")
        self.log_sequence += 1
        logfile = self.logs.pop(name, self.output / f"{name}-{self.log_sequence}.log")
        logfile.parent.mkdir(exist_ok=True)
        with logfile.open("wb") as out:
            subprocess.run(["docker", "logs", container_id], stdout=out, stderr=subprocess.STDOUT,
                           check=True, timeout=self.remaining())
        self.event(action="exit", name=name, log=str(logfile.relative_to(self.output)), state=self.state(container_id))
        self.mutate("rm", name, "-v")
        self.containers.remove(name)
        del self.ids[name]

    def role(self, case, root, role, alias):
        return self.launch(f"{case}-{role}", alias, root,
                           ["/runtime/FailureRecoveryCases", role, "pd:2379", self.prefix, "/case", case],
                           self.args.build_memory if role == "sift-build" else self.args.worker_memory)

    def build(self):
        root = self.output / "build"
        root.mkdir()
        self.case_deadline = time.monotonic() + self.args.build_timeout
        try:
            builder = self.role("build", root, "sift-build", "builder")
            self.wait_for_exit(builder)
            m = read(self.index / "build.json")
            if (m["base_count"], m["dimension"], m["query_count"], m["k"], m["prefix"], m["pd"], m["storage"]) != (
                    dataset.NBASE, dataset.DIM, dataset.NQUERY, dataset.K, self.prefix, "pd:2379", "TIKVIO"):
                raise ValueError("native build manifest mismatch")
        finally:
            self.case_deadline = None
        self.stop(builder)

    def outage(self, case, root, phase, worker, driver, request):
        for i in [1, 2]:
            self.wait(driver, lambda: (phase / f"worker-{i}/query-1.json").is_file(),
                      f"healthy worker {i} completed before shared store outage")
        self.wait(driver, lambda: sum(e["point"] == "search.dispatch.received.0.0" and e["subject"] == request
                                      for e in bench._events(root, "sift-driver")) == 2,
                  "two healthy packets received before stopping shared TiKV")
        store = f"{self.run_id}-tikv"
        paused = case == bench.DEADLINE
        try:
            if paused:
                self.mutate("pause", store)
            else:
                self.mutate("stop", store, "--time", "1")
            state = self.state(self.ids[store])
            if not (state["Paused"] if paused else not state["Running"]):
                raise RuntimeError("failed to establish real TiKV outage")
            save(phase / "outage.json", {"id": request, "paused": state["Paused"],
                                        "running": state["Running"], "container_id": self.ids[store]})
            (phase / "release").touch()
            def failed_rpc():
                events = bench._events(root, "sift-worker-0")
                hooks = [e for e in events if e["injected"] and e["point"] == bench.POINTS[case]]
                return hooks and next((e for e in events if e["sequence"] > hooks[0]["sequence"]
                                       and e["point"] == "tikv.raw-batch-get.grpc-error"
                                       and e["subject"] in ((4,) if paused else (14, 4))), None)
            self.wait(worker, failed_rpc, "failed real posting BatchGet while store unavailable")
            save(phase / "rpc-failure.json", failed_rpc())
            self.wait(driver, lambda: (phase / "round-1.json").exists(), "dispatcher returned during outage")
            # Keep the fault active even if the public wait expires first.
            self.wait(worker, (phase / "worker-0/query-1.json").is_file,
                      "worker finished its fault-round fetch before reconnect")
        finally:
            previous, self.case_deadline = self.case_deadline, None
            try:
                state = self.state(self.owned(store))
                if state["Paused"]:
                    self.mutate("unpause", store)
                elif not state["Running"]:
                    try:
                        if case == bench.DISCONNECT:
                            result = phase / "worker-0/query-1.json"
                            q = read(result) if result.is_file() else None
                            save(phase / "before-reconnect.json", {
                                "container_id": self.ids[store], "id": request, "running": False,
                                "target": {k: q[k] for k in ("id", "round", "worker", "status", "error_code")}
                                if q is not None else None})
                    finally:
                        self.mutate("start", store)
            finally:
                self.case_deadline = previous
        probe = self.role(case, root, "sift-store-probe", "probe")
        self.wait(probe, (phase / "probe.json").is_file, "independent fixture posting read")
        save(phase / "restored", {"id": request, "container_id": self.owned(store),
                                  "probe_id": self.ids[probe], "probe": read(phase / "probe.json")})
        self.wait_for_exit(probe)
        self.stop(probe)

    def phase(self, case, root, reopen):
        phase = root / ("reopen" if reopen else "first")
        suffix = "-reopen" if reopen else ""
        workers = [self.role(case, root, f"sift-worker-{i}{suffix}", f"worker{i}") for i in range(3)]
        for i, worker in enumerate(workers):
            self.wait(worker, (phase / f"worker-{i}/before.json").exists, f"worker {i} opened the full index")
        driver = self.role(case, root, "sift-driver" + suffix, "dispatcher")
        worker = workers[0]
        crashed = False
        if not reopen and case in (bench.CRASH, bench.RESOURCE, bench.DEADLINE, bench.DISCONNECT):
            pause = phase / "worker-0/paused.json"
            self.wait(worker, pause.exists, "worker 0 paused inside the fault-round operation")
            request = read(pause)["id"]
            if case == bench.CRASH:
                self.mutate("kill", worker, "--signal", "KILL")
                code = int(self.docker("wait", self.ids[worker]).stdout)
                state = self.state(self.ids[worker])
                save(phase / "kill.json", {"id": request, "exit": code, "oom": state["OOMKilled"]})
                crashed = True
            elif case == bench.RESOURCE:
                self.mutate("update", worker, "--pids-limit", "1")
                limit = int(self.docker("inspect", "-f", "{{.HostConfig.PidsLimit}}", self.ids[worker]).stdout)
                if limit != 1:
                    raise RuntimeError("no PID cap on target worker")
                save(phase / "pids.json", {"id": request, "limit": limit})
                (phase / "release").touch()
                self.wait(worker, lambda: (phase / "worker-0/query-1.json").exists(),
                          f"worker resource rejection (expected EAGAIN={errno.EAGAIN})")
                self.mutate("update", worker, "--pids-limit", "512")
                (phase / "restored").touch()
            else:
                self.outage(case, root, phase, worker, driver, request)
        self.wait_for_exit(driver)
        for name in workers[int(crashed):]:
            self.wait_for_exit(name)
        for name in [driver, *workers]:
            self.stop(name)

    def execute_case(self, case, root):
        self.phase(case, root, False)
        if case in oracle.REOPEN:
            self.phase(case, root, True)

    def evaluate(self, case, root):
        passed, detail, reference = oracle.evaluate(case, root, self.truth, self.control, self.args.min_recall)
        if case == "control" and passed:
            self.control = reference
        return passed, detail


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="directory with base.fbin, query.fbin and truth.ibin")
    p.add_argument("--image", required=True, help="local image with /runtime binaries")
    p.add_argument("--output", type=Path, required=True, help="must not exist")
    p.add_argument("--timeout", type=int, default=3600, help="case watchdog (not the product deadline)")
    p.add_argument("--build-timeout", type=int, default=21600)
    p.add_argument("--build-memory", default="12g")
    p.add_argument("--worker-memory", default="4g")
    p.add_argument("--cpus", type=int, default=4, help="CPU cap per non-storage container")
    p.add_argument("--min-recall", type=float, default=0.0, help="control recall@10 must be positive and >= threshold")
    args = p.parse_args(argv)
    if sys.platform != "linux" or min(args.timeout, args.build_timeout, args.cpus) <= 0 or not 0 <= args.min_recall <= 1:
        p.error("requires Linux, positive limits and recall threshold in [0,1]")
    args.data, args.output = args.data.resolve(strict=True), args.output.resolve()
    if args.data in args.output.parents or args.output == args.data:
        p.error("--output must not be inside --data")
    args.output.mkdir(parents=True, exist_ok=False)
    runner = None
    results = []
    summary = {"status": "HARNESS_ERROR", "results": results, "cases_requested": ["control", *bench.CASES]}
    try:
        files, truth = dataset.load(args.data)
        image_id = subprocess.check_output(["docker", "image", "inspect", "-f", "{{.Id}}", args.image],
                                           timeout=60, text=True).strip()
        runner = SiftRunner(args, image_id, truth)
        save(args.output / "manifest.json", {"data": files, "image": args.image, "image_id": image_id,
             "run_id": runner.run_id, "tikv_prefix": runner.prefix, "cpus": args.cpus,
             "build_memory": args.build_memory, "worker_memory": args.worker_memory,
             "min_control_recall_at_10": args.min_recall, "watchdog_sec": args.timeout})
        runner.start(True)
        runner.build()
        for case in ["control", *bench.CASES]:
            result = runner.run_case(case)
            results.append({"case": case, "status": result["status"], "verdict": f"{case}/verdict.json"})
            print(f"{case}: {result['status']}", flush=True)
            if case == "control" and runner.control is None:
                break
        summary["status"] = ("HARNESS_ERROR" if any(r["status"] == "HARNESS_ERROR" for r in results)
                             else "PASS" if len(results) == 8 and all(r["status"] == "PASS" for r in results)
                             else "VIOLATION")
    except (Exception, KeyboardInterrupt) as exc:
        summary["error"] = repr(exc)
    finally:
        if runner is not None:
            try:
                runner.case_deadline = None
                runner.cleanup()
            except Exception as exc:
                summary.update(status="HARNESS_ERROR", cleanup_error=repr(exc))
        save(args.output / "verdict.json", summary)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
