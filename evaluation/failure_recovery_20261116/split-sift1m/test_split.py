"""Oracle/lifecycle unit tests; not TiKV acceptance results."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from split_oracle import evaluate


class Evidence(unittest.TestCase):
    def setup_case(self, case):
        self.case = case
        self.op = dict(worker=1, source=4, scenario=case, children=[5, 6], success=False,
                       fault_hits=1, children_written=0, trace=[])
        self.after = dict(ok=True, wal=[], heads=[
            dict(head=h, live=h == 4, present=h == 4, current=h == 4, records=["A", "B"] if h == 4 else [])
            for h in (4, 5, 6)])
        self.files = {"split-before": dict(source=4, worker=1, records=["A", "B"], posting_limit=2),
                      "split-operation": self.op, "split-after": self.after,
                      "driver": dict(scenario=case, all_acked=True, ring_nodes=3)}

    def event(self, point, subject, hit=False):
        self.op["trace"].append(dict(point=point, id=subject, hit=hit))

    def verdict(self):
        def contents(path):
            return json.dumps(self.files[path.with_suffix("").as_posix()])
        with patch.object(Path, "read_text", contents):
            return evaluate(self.case, Path("."), None)[0]

    def test_second_put_requires_first_commit_and_second_key(self):
        self.setup_case("second_child_put")
        for h in (5, 6):
            self.event("split.planned-child", h)
        self.event("split.before-child", 5)
        self.event("storage.put.after", 5)
        self.event("split.before-child", 6)
        self.event("storage.put.before", 6, True)
        self.assertTrue(self.verdict())
        self.op["trace"][-1]["id"] = 5
        with self.assertRaises(ValueError):
            self.verdict()
        self.op["trace"][-1]["id"] = 6
        self.after["heads"][0]["records"].pop()
        self.assertFalse(self.verdict())

    def test_remote_crash_rejects_surviving_orphan_and_wal(self):
        self.setup_case("remote_child_crash")
        point = "split.remote-child-durable"
        cut = dict(point=point, scenario=self.case, worker=1)
        self.files.update({"paused": cut, "kill": dict(cut=cut, container_id="victim", exit=137, oom=False),
                           "restart": dict(previous="victim", new="new", worker=1, surviving=["A", "B"]),
                           "reopen/worker-1/ready": {"ring_nodes": 3},
                           "reopen/worker-1/restored": {"heads": {"4": True, "5": False, "6": False}}})
        wal = dict(source=4, remote=5, owner=3)
        self.op.update(cut=point, started=[5], physical={"5": ["B"], "6": []}, wal=[wal],
                       source_records=["A", "B"])
        self.assertTrue(self.verdict())
        self.after["heads"][1]["present"] = True
        self.assertFalse(self.verdict())
        self.after["heads"][1]["present"] = False
        self.after["wal"] = [wal]
        self.assertFalse(self.verdict())

    def test_cascade_requires_retry_read_of_same_child(self):
        self.setup_case("cascade_child_retry")
        self.files["split-before"]["posting_limit"] = 1
        self.files["cascade-before"] = dict(head=5, records=["A", "B"])
        self.op.update(success=True, detail={"cascade_child": 5, "trigger": "B"})
        for point in ("split.cascade-scheduled", "split.job-start", "storage.get.before",
                      "split.job-failed", "split.job-start", "storage.get.after", "split.job-succeeded"):
            self.event(point, 5, point == "storage.get.before")
        self.after["heads"][0].update(live=False, present=False, current=False, records=[])
        for row, record in zip(self.after["heads"][1:], ["A", "B"]):
            row.update(live=True, present=True, current=True, records=[record])
        self.assertTrue(self.verdict())
        self.op["trace"][-2]["id"] = 6
        self.assertFalse(self.verdict())


class RunnerLifecycle(unittest.TestCase):
    def test_only_selected_peer_restarts_after_verified_kill(self):
        from run import SplitRunner, insert
        runner = Mock()
        runner.output = Path("case-root")
        runner.prefix = "test-prefix"
        runner.ids = {"w2": "id2"}
        runner.owned.side_effect = lambda name: "id-" + name
        runner.docker.return_value.stdout = "137"
        runner.state.return_value = {"OOMKilled": False}
        runner.launch.return_value = "replacement"
        with patch.object(insert.search, "read", side_effect=[{"owner": 1},
                  {"scenario": "peer_checkpoint_replay", "worker": 2}]), \
                patch.object(insert, "save"), patch.object(Path, "mkdir"):
            SplitRunner.restart_at_cut(runner, "peer_checkpoint_replay", "driver", ["w0", "w1", "w2"])
        runner.mutate.assert_called_once_with("kill", "w2", "--signal", "KILL")
        self.assertEqual(runner.launch.call_args.args[:2], ("reopen-worker2", "worker2"))
        methods = [entry[0] for entry in runner.method_calls]
        self.assertEqual(methods[:methods.index("launch")].count("stop"), 1)


if __name__ == "__main__":
    unittest.main()
