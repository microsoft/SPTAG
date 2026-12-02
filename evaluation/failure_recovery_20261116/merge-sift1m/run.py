#!/usr/bin/env python3
"""Verify Merge boundaries on a private SIFT1M/TiKV baseline with three workers."""
import importlib.util
import signal
import sys
import time
from pathlib import Path

from merge_oracle import CASES, evaluate

split = Path(__file__).resolve().parents[1] / "split-sift1m"
sys.path.insert(0, str(split))
spec = importlib.util.spec_from_file_location("merge_maintenance", split / "run.py")
maintenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maintenance)


class MergeRunner(maintenance.SplitRunner):
    operation = "merge"

    def execute(self, case):
        if not case.startswith("lease_holder_crash"):
            return super().execute(case)
        root = self.output
        self.case_deadline = time.monotonic() + self.args.timeout
        driver = self.native_role("driver", "dispatcher", case)
        self.wait(driver, (root / "driver-listening.json").is_file, "dispatcher listener")
        holder = self.native_role("worker0", "worker0", case)
        peers = [self.native_role(f"worker{i}", f"worker{i}", case) for i in (1, 2)]
        self.wait(holder, (root / "lease-cut.json").is_file, "initiator paused under live grant")
        read = maintenance.insert.search.read
        peer = read(root / "merge-before.json")["peer"]
        old_owner = self.owned(peers[peer-1])
        receipt = dict(holder=self.owned(holder), owner=old_owner, peer=peer)
        self.mutate("kill", holder, "--signal", "KILL")
        code = int(self.docker("wait", self.ids[holder]).stdout)
        if code != 137 or self.state(self.ids[holder])["OOMKilled"]:
            raise RuntimeError("holder did not exit via the requested SIGKILL")
        maintenance.insert.save(root / "kill.json", dict(receipt, exit=code, oom=False))
        self.wait(peers[2-peer], (root / "expiry-probe.json").is_file, "third worker fenced probes")
        for name in (holder, driver, *peers):
            self.stop(name)

        phase = root / "reopen"
        phase.mkdir()

        def reopen(role, alias):
            return self.launch("reopen-" + role, alias, root, ["/runtime/FailureRecoveryCases",
                "sift-merge-" + role, "pd:2379", self.prefix, "/case/reopen", case], self.args.worker_memory)

        driver = reopen("driver", "dispatcher")
        self.wait(driver, (phase / "driver-listening.json").is_file, "reopened dispatcher")
        workers = [reopen(f"worker{i}", f"worker{i}") for i in range(3)]
        maintenance.insert.save(root / "restart.json", {"owner": self.owned(workers[peer]), "previous": old_owner})
        for name in (driver, *workers):
            self.wait_for_exit(name)
            self.stop(name)
        inspector = self.native_role("inspect", "inspector", case)
        self.wait_for_exit(inspector)
        self.stop(inspector)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(maintenance.insert.main(cases=CASES, runner_type=MergeRunner, oracle=evaluate,
                                     description=__doc__))
