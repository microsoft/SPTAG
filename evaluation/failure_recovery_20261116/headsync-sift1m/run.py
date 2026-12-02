#!/usr/bin/env python3
"""Exercise durable HeadSync on three SIFT workers with private PD/TiKV."""
import importlib.util
import hashlib
from pathlib import Path
import re
import shutil
import signal
import sys
import time

from headsync_oracle import CASES, RESTARTS, evaluate

INSERT = Path(__file__).resolve().parents[1] / "insert-sift1m"
sys.path.insert(0, str(INSERT))
spec = importlib.util.spec_from_file_location("hs_insert_runner", INSERT / "run.py")
insert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(insert)


class HeadSyncRunner(insert.InsertRunner):
    def install_files(self):
        private=self.output/"disks"/"worker1"
        def digest(path):
            h=hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024*1024), b""):
                    h.update(block)
            return h.hexdigest()
        result={}
        for path in sorted(private.rglob("*")):
            if not path.is_file():
                continue
            row=dict(bytes=path.stat().st_size,sha256=digest(path))
            if path.name in ("CURRENT","cut") or path.suffix==".next":
                row["text"]=path.read_text()
            result[path.relative_to(private).as_posix()]=row
        return result

    def config(self, key, value):
        path = self.index / "index" / "indexloader.ini"
        text, changes = re.subn(rf"(?m)^{key}=.*$", f"{key}={value}", path.read_text())
        if changes != 1:
            raise ValueError(f"expected exactly one {key} in private config")
        path.write_text(text)

    def native_role(self, role, alias, case):
        if role == "build":
            return super().native_role(role, alias, case)
        if case=="snapshot_install_crash" and role.startswith("worker"):
            shared=self.index
            private=self.output/"disks"/role
            shutil.copytree(shared,private)
            self.index=private
            try:
                (private/"hs-checkpoint").mkdir()
                self.config("PersistentBufferPath","/index/hs-checkpoint")
                if role=="worker1":
                    insert.save(self.output/"before-install-files.json",self.install_files())
                return self.launch(role, alias, self.output,
                    ["/runtime/FailureRecoveryCases", f"sift-headsync-{role}", "pd:2379",
                     self.prefix, "/case", case], self.args.worker_memory)
            finally:
                self.index=shared
        return self.launch(role, alias, self.output,
            ["/runtime/FailureRecoveryCases", f"sift-headsync-{role}", "pd:2379",
             self.prefix, "/case", case], self.args.worker_memory)

    def execute(self, case):
        self.case_deadline = time.monotonic() + self.args.timeout
        checkpoint = case in ("checkpoint_crash", "stale_checkpoint")
        if checkpoint:
            # Only worker1 invokes Checkpoint; other processes already loaded
            # before Recovery=true is selected for its new process.
            (self.index / "hs-checkpoint").mkdir()
            self.config("PersistentBufferPath", "/index/hs-checkpoint")
        driver = self.native_role("driver", "dispatcher", case)
        self.wait(driver, (self.output / "driver-listening.json").is_file, "dispatcher listener")
        workers = [self.native_role(f"worker{i}", f"worker{i}", case) for i in range(3)]
        for i, worker in enumerate(workers):
            self.wait(worker, (self.output / f"worker-{i}/ready.json").is_file, f"worker{i} readiness")
        if case in RESTARTS:
            victim = workers[RESTARTS[case]]
            self.wait(victim, (self.output / "kill-ready.json").is_file, "native crash cut")
            self.mutate("kill", victim, "--signal", "KILL")
            code = int(self.docker("wait", self.owned(victim)).stdout)
            state = self.state(self.ids[victim])
            if code != 137 or state["OOMKilled"]:
                raise ValueError("requested SIGKILL not established")
            if checkpoint:
                self.config("Recovery", "true")
            if case=="snapshot_install_crash":
                insert.save(self.output/"killed-install-files.json",self.install_files())
            insert.save(self.output / "killed.json", dict(worker=RESTARTS[case], exit=code,
                        oom=state["OOMKilled"], id=self.ids[victim], started=state["StartedAt"]))
            self.mutate("start", victim)
            started = self.state(self.ids[victim])["StartedAt"]
            if started == state["StartedAt"]:
                raise ValueError("same process epoch after restart")
            insert.save(self.output / "restarted.json", dict(id=self.ids[victim], started=started))
        # A failed worker cannot write its done file. Do not spend the whole
        # driver watchdog waiting for a barrier that can no longer complete.
        pending = {driver, *workers}
        while pending:
            self.remaining()
            for name in tuple(pending):
                state = self.state(self.ids[name])
                if not state["Running"]:
                    if state["ExitCode"] != 0:
                        raise RuntimeError(f"{name} exited {state['ExitCode']}; see container log")
                    pending.remove(name)
            if pending:
                time.sleep(0.25)
        for name in [driver, *workers]:
            self.stop(name)
        if case=="snapshot_install_crash":
            insert.save(self.output/"after-install-files.json",self.install_files())
        shared=self.index
        if case=="snapshot_install_crash":
            self.index=self.output/"disks"/"worker1"
        try:
            inspector = self.native_role("inspect", "inspector", case)
        finally:
            self.index=shared
        self.wait_for_exit(inspector)
        self.stop(inspector)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(insert.main(cases=CASES, runner_type=HeadSyncRunner, oracle=evaluate, description=__doc__))
