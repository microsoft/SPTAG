"""Oracle inputs only: these tests do not count as native fault executions."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from headsync_oracle import evaluate, payload


class HeadSyncEvidence(unittest.TestCase):
    def evidence(self, case, n):
        self.files = {}
        self.case = case
        self.h = list(range(10, 10+n))
        self.put("subjects", self.h)
        self.put("driver", dict(scenario=case, ring_nodes=3, all_acked=True))
        self.put("operation", dict(scenario=case, return_version=n))
        self.disk = dict(entries=list(map(payload, self.h)), version=n, cursors=[n]*3)
        for i in range(3):
            self.put(f"worker-{i}/sync-before", dict(present=[True]*n, cursor=0))
            self.put(f"worker-{i}/sync-after", dict(present=[False]*n, cursor=n, applied=self.h))
            if n == 7:
                self.put(f"worker-{i}/five", dict(present=[False]*5+[True]*2, cursor=5))

    def put(self, name, obj):
        self.files[name+".json"] = json.dumps(obj)

    def verdict(self):
        self.put("sync-inspection", self.disk)
        with patch.object(Path, "read_text", lambda p, **kw: self.files[p.as_posix()]):
            return evaluate(self.case, Path("."), None)[0]

    def test_duplicate_notification_requires_receipt_and_log_order(self):
        self.evidence("duplicate_notification", 2)
        self.files["sift-headsync-worker0-events.jsonl"] = "\n".join(
            json.dumps(dict(point="insert.sync.send-delete", subject=h)) for h in (10, 10, 11))
        self.files["worker1.log"] = "[HeadSync stats H2-receiver] recv_entries=0"
        with self.assertRaisesRegex(ValueError, "not received"):
            self.verdict()
        self.files["worker1.log"] = "[HeadSync stats H2-receiver] recv_entries=3"
        self.assertTrue(self.verdict())
        self.put("worker-1/sync-after", dict(present=[False]*2, cursor=2, applied=[11, 10]))
        self.assertFalse(self.verdict())

    def test_uncertain_publication_conflicting_durable_version(self):
        self.evidence("commit_reply_lost", 1)
        self.put("before-retry", dict(entry=payload(10), version=1))
        for wi in (1, 2):
            self.put(f"worker-{wi}/uncertain", dict(present=[False], cursor=1))
        self.assertTrue(self.verdict())
        self.disk.update(entries=[payload(10)]*2, version=2, cursors=[2]*3)
        self.assertFalse(self.verdict())

    def test_read_cut_must_hold_both_heads_and_cursor(self):
        self.evidence("read_six_failure", 7)
        self.put("suffix-fault", dict(scenario=self.case, versions=[6, 7]))
        self.put("blocked", dict(present=[False]*5+[True]*2, cursor=5))
        self.assertTrue(self.verdict())
        self.put("blocked", dict(present=[False]*6+[True], cursor=5))
        self.assertFalse(self.verdict())
        self.put("suffix-fault", dict(scenario=self.case, versions=[7]))
        with self.assertRaisesRegex(ValueError, "not intercepted"):
            self.verdict()

    def test_restored_heads_need_suffix_replay_in_new_epoch(self):
        self.evidence("checkpoint_crash", 7)
        self.put("killed", dict(worker=1, exit=137, oom=False, id="w1", started="a"))
        self.put("restarted", dict(id="w1", started="b"))
        self.put("kill-ready", dict(point="storage.checkpoint.after", version=7))
        self.put("worker-1/precrash", dict(present=[False]*7, cursor=7))
        self.put("worker-1/reopen", dict(present=[False]*5+[True]*2, cursor=7))
        self.put("worker-1/reopened-network", dict(worker=1, scenario=self.case, ring_nodes=3))
        self.put("worker-1/reopen-query", dict(success=True, vid=40))
        self.put("worker-1/sync-after", dict(present=[False]*7, cursor=7, applied=[]))
        self.assertFalse(self.verdict())
        self.put("worker-1/sync-after", dict(present=[False]*7, cursor=7, applied=self.h[5:]))
        self.assertTrue(self.verdict())
        self.put("restarted", dict(id="w1", started="a"))
        with self.assertRaisesRegex(ValueError, "restart"):
            self.verdict()


if __name__ == "__main__":
    unittest.main()
