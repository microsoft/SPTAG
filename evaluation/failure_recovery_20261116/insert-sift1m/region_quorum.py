"""Single-host, three-voter TiKV outage during a distributed SIFT Insert."""
import json
import shutil
import signal
import sys
import time
import urllib.request

import run
from insert_oracle import check_records, read, require, snapshot, source_ledger


class RegionQuorum(run.InsertRunner):
    def api(self, route, data=None):
        req = urllib.request.Request(self.pd_url + route,
                                     None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as response:
            return json.load(response)

    def placement(self):
        stores = self.api("stores")["stores"]
        ids = {s["store"]["id"] for s in stores if s["store"]["state_name"] == "Up"}
        regions = self.api("regions")
        if len(ids) != 3 or not regions["count"] or regions["count"] != len(regions["regions"]):
            return None
        for r in regions["regions"]:
            voters = {p["store_id"] for p in r["peers"] if p.get("role_name", "Voter") == "Voter"
                      and not p.get("is_learner")}
            if voters != ids or r.get("pending_peers") or r.get("down_peers"):
                return None
        return {"stores": [s["store"] for s in stores], "regions": regions["regions"]}

    def start_storage(self):
        super().start_storage()
        pd = self.owned(self.run_id + "-pd")
        ip = json.loads(self.docker("inspect", pd).stdout)[0]["NetworkSettings"]["Networks"][self.network]["IPAddress"]
        self.pd_url = f"http://{ip}:2379/pd/api/v1/"
        self.api("config", {"max-replicas": 3})
        for alias in ("tikv2", "tikv3"):
            root = self.output / "infrastructure" / alias
            root.mkdir()
            shutil.copyfile(root.parent / "tikv/tikv.toml", root / "tikv.toml")
            self.launch(alias, alias, root, ["/runtime/tikv-server", "--addr=0.0.0.0:20160",
                        f"--advertise-addr={alias}:20160", "--status-addr=0.0.0.0:20180",
                        "--pd=pd:2379", "--data-dir=/case/data", "--config=/case/tikv.toml"], "3g")
        self.wait(pd, self.placement, "three healthy voters in every region")

    def execute(self, case):
        self.case_deadline = time.monotonic() + self.args.timeout
        root = self.output
        scenario = "flush_barrier"
        driver = self.native_role("driver", "dispatcher", scenario)
        self.wait(driver, (root / "driver-listening.json").is_file, "dispatcher listener")
        workers = [self.native_role(f"worker{i}", f"worker{i}", scenario) for i in range(3)]
        self.wait(workers[1], (root / "worker-1/paused.json").is_file, "admitted remote chunk")
        placement = self.placement()
        require(placement, "voter placement changed before the write")
        held = []
        try:
            for alias in ("tikv2", "tikv3"):
                name = self.run_id + "-" + alias
                self.mutate("pause", name)
                held.append(name)
            require(all(self.state(self.owned(n))["Paused"] for n in held), "missing quorum cut")
            run.save(root / "cut.json", {"placement": placement, "paused": [self.ids[n] for n in held],
                                         "aliases": ["tikv2", "tikv3"]})
            (root / "release").touch(exist_ok=False)
            self.wait(driver, (root / "round-1.json").is_file, "public wait returned during quorum loss")
            run.save(root / "outcome-at-cut.json", {"reply": read(root / "round-1.json"),
                     "still_paused": [self.state(self.owned(n))["Paused"] for n in held]})
        finally:
            for name in reversed(held):
                self.mutate("unpause", name)
        # PD's cached placement alone can still describe the pre-outage leaders.
        # Wait for a new majority election/heartbeat before a fresh client reads.
        time.sleep(35)
        self.wait(self.owned(self.run_id + "-pd"), self.placement, "recovered voter placement")
        for n in [driver, *workers]:
            self.wait_for_exit(n)
            self.stop(n)
        inspector = self.native_role("inspect", "inspector", scenario)
        self.wait_for_exit(inspector)
        self.stop(inspector)
        retry = root / "restart"
        retry.mkdir()
        run.save(retry / "retry-input.json", read(root / "ledger-1.json"))
        self.output = retry
        try:
            self.dispatch("control")
        finally:
            self.output = root

    def cleanup(self):
        super().cleanup()
        if not self.args.keep_working_data:
            for role in ("tikv2", "tikv3"):
                path = self.output / "infrastructure" / role / "data"
                if path.is_dir():
                    shutil.rmtree(path)


def evaluate(case, root, data):
    cut = read(root / "outcome-at-cut.json")
    require(cut["still_paused"] == [True, True], "quorum restored before result")
    reply = cut["reply"]
    worker = read(root / "worker-0/result-1.json")
    require(worker["dispatch"] == reply["id"] == read(root / "worker-1/paused.json")["dispatch"],
            "outcome does not match paused write")
    first, retry = root, root / "restart"
    mapped = {r["head"] for r in read(first / "mapping.json")}
    assignments = [source_ledger(read(p / "ledger-1.json"), data / "insert.fbin", mapped)
                   for p in (first, retry)]
    snapshots = [read(p) for p in (first / "before-1.json", first / "after-1.json", retry / "after-1.json")]
    old = [snapshot(s, mapped) for s in snapshots]
    same = {a[0]: vid for vid, a in assignments[0].items()} == {a[0]: vid for vid, a in assignments[1].items()}
    require({v[0] for v in assignments[0].values()} == {v[0] for v in assignments[1].values()},
            "retry used different input offsets")
    expected = dict(assignments[0])
    expected.update(assignments[1])
    valid, counts = check_records(snapshots[-1]["records"], expected)
    identities = {i: sorted(vid for vid in counts if vid in expected and expected[vid][0] == i)
                  for i, _, _ in assignments[0].values()}
    false_success = (worker["flush_code"] != 0 and worker["packet_status"] == 0 and
                     len(reply["worker_times"]) == 3)
    detail = dict(false_success=false_success, flush_code=worker["flush_code"], wait_seconds=reply["wait_sec"],
                  deadline_seconds=reply["deadline_sec"], worker_times=reply["worker_times"],
                  unchanged_mapping=same, prior_intact=old[0] == old[1] == old[2],
                  valid_payloads=valid, final_ids=identities)
    # Do not assign a PASS to an ambiguous API return lacking a failure/unknown response.
    reported = worker["packet_status"] != 0 or (not reply["worker_times"] and reply["wait_sec"] >= reply["deadline_sec"])
    return (reported and not false_success and same and valid and detail["prior_intact"] and
            all(len(v) == 1 for v in identities.values())), detail


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(run.main(cases=("region_quorum",), runner_type=RegionQuorum,
                      oracle=evaluate, description=__doc__))
