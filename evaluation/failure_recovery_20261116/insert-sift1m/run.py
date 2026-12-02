#!/usr/bin/env python3
"""Run SIFT1M distributed Insert cases on a Linux Docker host."""
import argparse
import copy
import importlib.util
import json
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import insert_data
import cold
from insert_oracle import CASES, RESTART, PROJECTION, evaluate

SEARCH_DIR = Path(__file__).resolve().parents[1] / "search-sift1m"
sys.path.insert(0, str(SEARCH_DIR))
spec = importlib.util.spec_from_file_location("sift_search_runner", SEARCH_DIR / "run.py")
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)
save = search.save


class InsertRunner(search.SiftRunner):
    def __init__(self, args, image_id, baseline):
        super().__init__(args, image_id, None)
        self.baseline = baseline
        self.restored = {}
        self.topology = {}
        if baseline:
            self.prefix = baseline["prefix"]

    def launch(self, suffix, alias, root, command, memory="4g"):
        if suffix in ("pd", "tikv"):
            if self.baseline:
                src = self.args.baseline / "infrastructure" / suffix
                self.restored[suffix] = cold.copy_verify(src / "data", root / "data", self.remaining())
                shutil.copyfile(src / f"{suffix}.toml", root / f"{suffix}.toml")
            elif suffix == "tikv":
                with (root / "tikv.toml").open("a") as out:
                    out.write('\n[storage]\nreserve-space="0MB"\n')
        name = super().launch(suffix, alias, root, command, memory)
        self.logs[name] = self.output / f"{suffix}.log"
        detail = json.loads(self.docker("inspect", self.owned(name)).stdout)[0]
        self.topology[alias] = dict(id=detail["Id"], image_id=detail["Image"], role=suffix,
                                    network=self.network, command=command)
        save(self.output / "topology.json", self.topology)
        return name

    def native_role(self, role, alias, case):
        if case == "split_visibility" and role.startswith("worker"):
            producer = self.output / "producer"
            sender = search.read(producer / "i4-route.json")["sender"]
            if role == f"worker{sender}":
                # Same worker identity reopens its own native split checkpoint.
                # Others load the unmodified cold head files. Restore the normal
                # Insert thresholds, not the producer's smaller split threshold.
                original = self.index
                private = original / "i4-sender"
                private.mkdir()
                (producer / "sender-index").rename(private / "index")
                shutil.copyfile(original / "build.json", private / "build.json")
                shutil.copyfile(original / "index/indexloader.ini", private / "index/indexloader.ini")
                self.index = private
                try:
                    return self.launch(role, alias, self.output,
                        ["/runtime/FailureRecoveryCases", "sift-insert-" + role, "pd:2379",
                         self.prefix, "/case", case], self.args.worker_memory)
                finally:
                    self.index = original
        return self.launch(role, alias, self.output,
            ["/runtime/FailureRecoveryCases", "sift-insert-" + role, "pd:2379",
             self.prefix, "/case", case],
            self.args.build_memory if role == "build" else self.args.worker_memory)

    def bootstrap(self, case):
        if self.baseline:
            self.restored["index"] = cold.copy_verify(self.args.baseline / "index", self.index,
                                                       self.remaining())
        self.start(True)
        if self.baseline:
            save(self.output / "restore.json", {"prefix": self.prefix, "baseline": str(self.args.baseline),
                                                "builder": self.baseline["image"], "copies": self.restored})
        else:
            builder = self.native_role("build", "builder", case)
            self.wait_for_exit(builder)
            self.stop(builder)
        return cold.build_manifest(self.output, self.prefix)

    def execute(self, case):
        self.case_deadline = time.monotonic() + self.args.timeout
        if case in PROJECTION:
            self.produce_topology(case)
        first = RESTART.get(case, case)
        self.dispatch(first)
        if case in RESTART:
            root = self.output
            retry = root / "restart"
            retry.mkdir()
            save(retry / "retry-input.json", search.read(root / "ledger-1.json"))
            if first=="receiver_crash_wal":
                (retry/"expect-wal-replay").touch(exist_ok=False)
            # Fresh compute processes, same live PD/TiKV IDs, namespace and index.
            self.output = retry
            try:
                self.dispatch("control")
            finally:
                self.output = root

    def produce_topology(self, case):
        root = self.output / "producer"
        root.mkdir()
        op = "split" if case == "split_visibility" else "merge"
        cold_index = self.index
        if op == "split":
            # SPANN SaveIndex(new_path) first checkpoints its configured /index/index.
            # Keep even that implicit write out of the cold owner/third-worker files.
            private = cold_index / "i4-producer"
            private.mkdir()
            shutil.copytree(cold_index / "index", private / "index")
            shutil.copyfile(cold_index / "build.json", private / "build.json")
            self.index = private
        ini = self.index / "index" / "indexloader.ini"
        original = ini.read_bytes()
        try:
            if op == "split":
                text = original
                for key, value in ((b"PostingPageLimit", b"1"), (b"PostingVectorLimit", b"0")):
                    text, n = re.subn(rb"(?m)^" + key + rb"=\d+", key + b"=" + value, text)
                    if n != 1:
                        raise ValueError(f"ambiguous {key!r} in private index")
                ini.write_bytes(text)
            def start(role, alias):
                i4_worker = op == "split" and role.startswith("worker")
                return self.launch("producer-" + role, alias, root,
                    ["/runtime/FailureRecoveryCases", f"sift-{'insert' if i4_worker else op}-{role}", "pd:2379",
                     self.prefix, "/case", "i4_split_producer" if i4_worker else "control"], self.args.worker_memory)
            driver = start("driver", "dispatcher")
            self.wait(driver, (root / "driver-listening.json").is_file, "producer dispatcher")
            workers = [start(f"worker{i}", f"worker{i}") for i in range(3)]
            if op == "split":
                # The driver can't reach its terminal barrier if a worker fails
                # its route preflight. Surface that error rather than timing out.
                while not (root / "driver.json").is_file():
                    self.remaining()
                    for name in [driver, *workers]:
                        state = self.state(name)
                        if not state["Running"] and state["ExitCode"] != 0:
                            raise RuntimeError(f"I4 producer {name} exited {state['ExitCode']}")
                    time.sleep(.5)
            for name in [driver, *workers]:
                self.wait_for_exit(name)
                self.stop(name)
            inspector = start("inspect", "inspector")
            self.wait_for_exit(inspector)
            self.stop(inspector)
            save(root / "topology.json", self.topology)
        finally:
            self.index = cold_index

    def dispatch(self, case):
        root = self.output
        driver = self.native_role("driver", "dispatcher", case)
        self.wait(driver, (root / "driver-listening.json").is_file, "dispatcher listener")
        workers = [self.native_role(f"worker{i}", f"worker{i}", case) for i in range(3)]
        for i, worker in enumerate(workers):
            self.wait(worker, (root / f"worker-{i}/ready.json").is_file, f"worker{i} readiness")
        crash = case.startswith("receiver_crash")
        if case == "fallback_barrier":
            self.wait(driver, (root / "derived-paused.json").is_file, "real derived Reassign")
            owner = search.read(root / "worker-0/view.json")["owner"]
            # The receiver may correctly defer its ACK until Reassign finishes;
            # never wait indefinitely for an ACK in order to release that work.
            # Hold through readback if the public wait completes prematurely.
            until = time.monotonic() + 3
            while time.monotonic() < until and not (root / "round-1.json").exists():
                time.sleep(0.05)
            done = (root / "round-1.json").exists()
            if done:
                self.wait(driver, (root / "at-result.json").is_file, "readback with derived work held")
            save(root / "derived-barrier.json", {"round_finished": done, "receiver": owner,
                 "receiver_sent_response": self.observed(root, f"sift-insert-worker{owner}", "remote.before-response")})
            (root / "release-derived").touch(exist_ok=False)
        if crash or case in ("flush_barrier", "sender_crash"):
            target = workers[1]
            paused = root / "worker-1/paused.json"
            self.wait(target, paused.is_file, "target inside remote apply")
            self.wait(driver, lambda: self.observed(root, "sift-insert-driver",
                      "insert.dispatch.received.2.0.0"), "dispatch received target's empty shard result")
            receipt = {"paused": search.read(paused), "container_id": self.owned(target),
                       "origin_finished": (root / "worker-0/result-1.json").exists(),
                       "dispatcher_finished": (root / "driver.json").exists()}
            if crash or case == "sender_crash":
                if case=="receiver_crash_wal":
                    self.wait(driver,(root/"driver.json").is_file,"dispatcher outcome at durable admission")
                    receipt["dispatcher_finished"] = True
                    receipt["origin_finished"] = (root/"worker-0/result-1.json").is_file()
                if case == "sender_crash":
                    self.wait(workers[2], lambda: self.observed(root, "sift-insert-worker2", "remote.before-response"),
                              "second chunk independently applied")
                    target = workers[0]
                    receipt["container_id"] = self.owned(target)
                self.mutate("kill", target, "--signal", "KILL")
                code = int(self.docker("wait", self.ids[target]).stdout)
                state = self.state(self.ids[target])
                receipt.update(exit=code, oom=state["OOMKilled"])
                if code != 137 or state["OOMKilled"]:
                    raise ValueError("target did not exit via the requested SIGKILL")
                save(root / "kill.json", receipt)
                if case == "sender_crash":
                    (root / "release").touch(exist_ok=False)
            else:
                save(root / "barrier.json", receipt)
                (root / "release").touch(exist_ok=False)
        self.wait_for_exit(driver)
        for i, worker in enumerate(workers):
            if not ((crash and i == 1) or (case == "sender_crash" and i == 0)):
                self.wait_for_exit(worker)
        for name in [driver, *workers]:
            self.stop(name)
        inspector = self.native_role("inspect", "inspector", case)
        self.wait_for_exit(inspector)
        self.stop(inspector)


def arguments(argv=None, *, cases=CASES, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, required=True, help="directory created by prepare.py")
    p.add_argument("--image", required=True, help="local Docker runtime image tag or digest")
    p.add_argument("--case", dest="cases", action="append", choices=cases,
                   help="run one case (repeatable); default: all")
    p.add_argument("--baseline", "--cold-baseline", type=Path,
                   help="sealed, stopped pristine fixture (cold.json, index/, infrastructure/)")
    p.add_argument("--build-only", action="store_true", help="produce a stopped, sealed, pristine fixture")
    p.add_argument("--keep-working-data", action="store_true",
                   help="keep index/storage data after verdict; otherwise retain logs and evidence only")
    p.add_argument("--output", type=Path, required=True, help="new directory (must not exist)")
    p.add_argument("--timeout", type=int, default=7200, help="per-case watchdog after build, seconds")
    p.add_argument("--build-timeout", type=int, default=21600)
    p.add_argument("--build-memory", default="12g")
    p.add_argument("--worker-memory", default="6g")
    p.add_argument("--cpus", type=int, default=4)
    args = p.parse_args(argv)
    if sys.platform != "linux" or min(args.timeout, args.build_timeout, args.cpus) <= 0:
        p.error("requires Linux and positive limits")
    args.output = args.output.resolve()
    args.data = args.data.resolve(strict=True)
    if args.data == args.output or args.data in args.output.parents:
        p.error("--output must not be inside --data")
    if args.build_only and (args.baseline or args.cases):
        p.error("--build-only cannot be combined with --baseline or --case")
    if args.baseline:
        args.baseline = args.baseline.resolve(strict=True)
        if args.baseline == args.output or args.baseline in args.output.parents:
            p.error("--output cannot be inside the sealed fixture")
    return args


def main(argv=None, *, cases=CASES, runner_type=InsertRunner, oracle=evaluate, description=__doc__):
    args = arguments(argv, cases=cases, description=description)
    requested = args.cases or list(cases)
    if len(set(requested)) != len(requested):
        raise SystemExit("--case must be unique")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    summary = {"status": "HARNESS_ERROR", "cases_requested": requested, "results": results}
    try:
        data = insert_data.verify(args.data, search.dataset.OFFICIAL["base.fbin"])
        image = subprocess.check_output(["docker", "image", "inspect", "-f", "{{.Id}}", args.image],
                                        timeout=60, text=True).strip()
        seal = cold.validate(args.baseline, data) if args.baseline else None
        save(args.output / "manifest.json", {"data": data, "image": args.image, "image_id": image,
             "baseline": str(args.baseline) if seal else "fresh native build per case",
             "limits": {k: getattr(args, k) for k in ("timeout", "build_timeout", "build_memory",
                                                      "worker_memory", "cpus")}})
        if args.build_only:
            runner = InsertRunner(args, image, None)
            try:
                runner.case_deadline = time.monotonic() + args.build_timeout
                build = runner.bootstrap("control")
                for suffix in ("tikv", "pd"):
                    name = f"{runner.run_id}-{suffix}"
                    runner.mutate("stop", name, "--time", "120")
                    state = runner.state(runner.ids[name])
                    if state["ExitCode"] not in (0, 143) or state["OOMKilled"]:
                        raise RuntimeError(f"unclean stop: {name}")
                    runner.stop(name)
            finally:
                runner.case_deadline = None
                runner.cleanup()
            save(args.output / "cold.json", dict(prefix=runner.prefix, run_id=runner.run_id,
                                                 image=image, build=build, split=data))
            summary.update(status="READY", cases_requested=[])
            return 0
        for case in requested:
            local = copy.copy(args)
            local.output = args.output / case
            local.output.mkdir()
            runner = runner_type(local, image, seal)
            result = {"case": case, "status": "HARNESS_ERROR", "run_id": runner.run_id,
                      "tikv_prefix": runner.prefix}
            started = time.monotonic()
            try:
                runner.case_deadline = started + args.build_timeout
                build = runner.bootstrap(case)
                save(local.output / "build-manifest.json", build)
                runner.execute(case)
                passed, detail = oracle(case, local.output, args.data)
                result.update(status="PASS" if passed else "VIOLATION", evidence=detail)
            except Exception as exc:
                result["error"] = repr(exc)
            finally:
                runner.case_deadline = None
                try:
                    runner.cleanup()
                    if not args.keep_working_data:
                        for path in [runner.index, *(local.output / "infrastructure" / role / "data"
                                                     for role in ("pd", "tikv"))]:
                            if path.exists():
                                shutil.rmtree(path)
                except Exception as exc:
                    result.update(status="HARNESS_ERROR", cleanup_error=repr(exc))
                result["elapsed_seconds"] = time.monotonic() - started
                save(local.output / "verdict.json", result)
            results.append({k: result[k] for k in ("case", "status")})
            save(args.output / "verdict.json", summary)
            print(f"{case}: {result['status']}", flush=True)
        summary["status"] = ("HARNESS_ERROR" if any(r["status"] == "HARNESS_ERROR" for r in results)
                             else "PASS" if all(r["status"] == "PASS" for r in results) else "VIOLATION")
    except Exception as exc:
        summary["error"] = repr(exc)
    finally:
        save(args.output / "verdict.json", summary)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
