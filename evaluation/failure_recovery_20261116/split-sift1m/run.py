#!/usr/bin/env python3
"""Run distributed Split acceptance on a private copy of the 900k SIFT index."""
import importlib.util
from pathlib import Path
import re
import signal
import sys
import time

from split_oracle import CASES, evaluate

INSERT_DIR = Path(__file__).resolve().parents[1] / "insert-sift1m"
sys.path.insert(0, str(INSERT_DIR))
spec = importlib.util.spec_from_file_location("sift_insert_runner", INSERT_DIR / "run.py")
insert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(insert)


class SplitRunner(insert.InsertRunner):
    operation = "split"

    def bootstrap(self, case):
        manifest = super().bootstrap(case)
        if self.operation != "split":
            return manifest
        # Set the maintenance threshold on the private worker copy only. Cold
        # postings are smaller than the original 64-page build-time limit.
        path = self.index / "index" / "indexloader.ini"
        text = path.read_text()
        pages = 1 if case in ("cascade_child_retry", "opposed_owners") else 4
        for key, value in (("PostingPageLimit", pages), ("PostingVectorLimit", 0)):
            text, n = re.subn(rf"(?m)^{key}=\d+$", f"{key}={value}", text)
            if n != 1:
                raise ValueError(f"expected exactly one {key} in private index config")
        path.write_text(text)
        return manifest

    def native_role(self, role, alias, case):
        if role == "build":
            return super().native_role(role, alias, case)
        return self.launch(role, alias, self.output,
            ["/runtime/FailureRecoveryCases", f"sift-{self.operation}-{role}", "pd:2379",
             self.prefix, "/case", case], self.args.worker_memory)

    def execute(self, case):
        self.case_deadline = time.monotonic() + self.args.timeout
        driver = self.native_role("driver", "dispatcher", case)
        self.wait(driver, (self.output / "driver-listening.json").is_file, "dispatcher listener")
        workers = [self.native_role(f"worker{i}", f"worker{i}", case) for i in range(3)]
        for i, worker in enumerate(workers):
            self.wait(worker, (self.output / f"worker-{i}" / "ready.json").is_file, f"worker{i} readiness")
        if self.operation == "split" and case in ("remote_child_crash", "children_written_crash",
                                                   "peer_checkpoint_replay"):
            self.restart_at_cut(case, driver, workers)
            inspector = self.native_role("inspect", "inspector", case)
            self.wait_for_exit(inspector)
            self.stop(inspector)
            return
        for name in [driver, *workers]:
            self.wait_for_exit(name)
            self.stop(name)
        inspector = self.native_role("inspect", "inspector", case)
        self.wait_for_exit(inspector)
        self.stop(inspector)

    def restart_at_cut(self, case, driver, workers):
        root = self.output
        self.wait(driver, (root / "source.json").is_file, "source selection")
        owner = insert.search.read(root / "source.json")["owner"]
        victim = (owner + 1) % 3 if case == "peer_checkpoint_replay" else owner
        target = workers[victim]
        self.wait(target, (root / "paused.json").is_file, "selected process inside split boundary")
        cut = insert.search.read(root / "paused.json")
        if cut["scenario"] != case or cut["worker"] != victim:
            raise ValueError("pause not in expected worker")
        receipt = {"cut": cut, "container_id": self.owned(target)}
        self.mutate("kill", target, "--signal", "KILL")
        code = int(self.docker("wait", self.ids[target]).stdout)
        state = self.state(self.ids[target])
        if code != 137 or state["OOMKilled"]:
            raise RuntimeError("expected external SIGKILL, not OOM or ordinary exit")
        insert.save(root / "kill.json", dict(receipt, exit=code, oom=False))
        self.stop(target)
        # Keep the original dispatcher and nonvictims alive. Require the
        # replacement itself to receive the ring; an old dispatcher ACK
        # does not prove that the restarted worker has rejoined.
        phase = root / "reopen"
        phase.mkdir()
        role = f"worker{victim}"
        replacement = self.launch("reopen-" + role, role, root,
            ["/runtime/FailureRecoveryCases", "sift-split-" + role, "pd:2379",
             self.prefix, "/case/reopen", case], self.args.worker_memory)
        self.wait(replacement, (phase / f"worker-{victim}/ready.json").is_file, "replacement ring")
        insert.save(root / "restart.json", dict(previous=receipt["container_id"], new=self.owned(replacement),
                    worker=victim, surviving=[self.owned(w) for w in workers if w != target]))
        for name in [driver, replacement, *(w for w in workers if w != target)]:
            self.wait_for_exit(name)
            self.stop(name)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(insert.main(cases=CASES, runner_type=SplitRunner, oracle=evaluate, description=__doc__))
