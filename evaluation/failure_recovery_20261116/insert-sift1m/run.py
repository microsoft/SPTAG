#!/usr/bin/env python3
"""Run SIFT1M distributed Insert cases on a Linux Docker host."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import insert_data
import cold
from insert_oracle import CASES, evaluate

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
        root = self.output
        driver = self.native_role("driver", "dispatcher", case)
        self.wait(driver, (root / "driver-listening.json").is_file, "dispatcher listener")
        workers = [self.native_role(f"worker{i}", f"worker{i}", case) for i in range(3)]
        for i, worker in enumerate(workers):
            self.wait(worker, (root / f"worker-{i}/ready.json").is_file, f"worker{i} readiness")
        crash = case == "receiver_crash"
        if crash or case == "flush_barrier":
            target = workers[1]
            paused = root / "worker-1/paused.json"
            self.wait(target, paused.is_file, "target inside remote apply")
            self.wait(driver, lambda: self.observed(root, "sift-insert-driver",
                      "insert.dispatch.received.2.0.0"), "dispatch received target's empty shard result")
            receipt = {"paused": search.read(paused), "container_id": self.owned(target),
                       "origin_finished": (root / "worker-0/result-1.json").exists(),
                       "dispatcher_finished": (root / "driver.json").exists()}
            if crash:
                self.mutate("kill", target, "--signal", "KILL")
                code = int(self.docker("wait", self.ids[target]).stdout)
                state = self.state(self.ids[target])
                receipt.update(exit=code, oom=state["OOMKilled"])
                if code != 137 or state["OOMKilled"]:
                    raise ValueError("target did not exit via the requested SIGKILL")
                save(root / "kill.json", receipt)
            else:
                save(root / "barrier.json", receipt)
                (root / "release").touch(exist_ok=False)
        self.wait_for_exit(driver)
        for i, worker in enumerate(workers):
            if not (crash and i == 1):
                self.wait_for_exit(worker)
        for name in [driver, *workers]:
            self.stop(name)
        inspector = self.native_role("inspect", "inspector", case)
        self.wait_for_exit(inspector)
        self.stop(inspector)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="directory created by prepare.py")
    p.add_argument("--image", required=True, help="local Docker runtime image tag or digest")
    p.add_argument("--case", dest="cases", action="append", choices=CASES,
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


def main(argv=None):
    args = arguments(argv)
    requested = args.cases or list(CASES)
    if len(set(requested)) != len(requested) or set(requested) - set(CASES):
        raise SystemExit(f"--case must be unique and one of: {', '.join(CASES)}")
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
            runner = InsertRunner(local, image, seal)
            result = {"case": case, "status": "HARNESS_ERROR", "run_id": runner.run_id,
                      "tikv_prefix": runner.prefix}
            started = time.monotonic()
            try:
                runner.case_deadline = started + args.build_timeout
                build = runner.bootstrap(case)
                save(local.output / "build-manifest.json", build)
                runner.execute(case)
                passed, detail = evaluate(case, local.output, args.data)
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
