import unittest
from copy import deepcopy

from merge_oracle import assess, probe_ok


def event(point, head, injected=False):
    return dict(point=point, head=head, injected=injected)


def receipts(case):
    # One shared record; equating total counts or concatenating both postings is wrong.
    before = dict(scenario=case, source=1, candidate=2, loser=1, survivor=2, peer=1,
                  source_records=["a", "b"], candidate_records=["b", "c"])
    version = 2 if case == "reorder_delete" else 1
    old = {k: dict(records=before[k+"_records"], present=True, current=True) for k in ("source", "candidate")}
    after = dict(source=dict(records=[], present=False, current=False),
                 candidate=dict(records=["a", "b", "c"], present=True, current=True),
                 history=([[0, 1, "add", 1]] if version == 2 else []) + [[0, version, "delete", 1]],
                 cursors=[version]*3)
    trace = [event("storage.get.after", 1), event("merge.remote-candidate-locked", 2),
             event("merge.survivor-selected", 2), event("merge.loser-selected", 1),
             event("storage.put.after", 2), event("merge.loser-deleted", 1)]
    op = dict(scenario=case, success=True, trace=trace, disk_error=False)
    f = {"merge-before": before, "merge-after": after, "operation": op, "ring-ready": True,
         "driver": dict(scenario=case, all_acked=True, ring_nodes=3)}
    for i in range(3):
        f[f"worker-{i}/ready"] = dict(scenario=case, worker=i, ring_nodes=3)
        f[f"worker-{i}/visibility"] = dict(source=False, candidate=True, cursor=version)
        f[f"worker-{i}/pre-replay"] = dict(present=False, cursor=version)
        f[f"worker-{i}/replay-received"] = dict(present=False)
    return f, old


class MergeContracts(unittest.TestCase):
    def verdict(self, f):
        return assess(f["operation"]["scenario"], f.__getitem__, None)[0]

    def test_control_rejects_duplicate_or_stale_copy(self):
        f, _ = receipts("control")
        self.assertTrue(self.verdict(f))
        f["merge-after"]["candidate"]["records"].append("b")
        self.assertFalse(self.verdict(f))
        f["merge-after"]["candidate"]["records"].pop()
        f["worker-2/visibility"]["source"] = True
        self.assertFalse(self.verdict(f))

    def test_lost_reply_is_not_prewrite_failure(self):
        f, old = receipts("survivor_reply_lost")
        trace = f["operation"]["trace"][:-1]
        trace[-1]["injected"] = True
        f["operation"].update(trace=trace, success=False, disk_error=True)
        f["fault-cut"] = dict(point="storage.put.after", head=2)
        snap = dict(source=old["source"], candidate=f["merge-after"]["candidate"])
        f["fault-readback"] = dict(deepcopy(snap), visible=dict(source=True, candidate=True))
        f["merge-after"].update(deepcopy(snap), history=[], cursors=[0]*3)
        f["merge-after"]["source"]["current"] = True
        for i in range(3):
            f[f"worker-{i}/visibility"] = dict(source=True, candidate=True, cursor=0)
        self.assertTrue(self.verdict(f))
        f["fault-readback"]["candidate"] = old["candidate"]
        self.assertFalse(self.verdict(f))
        f["fault-cut"]["head"] = 1
        with self.assertRaises(ValueError):
            self.verdict(f)

    def test_cleanup_needs_safety_at_cut_and_eventual_retirement(self):
        f, old = receipts("loser_delete_failure")
        trace = f["operation"]["trace"][:-1] + [event("merge.before-loser-cleanup", 1),
                                                 event("storage.delete.before", 1, True)]
        f["operation"].update(trace=trace, success=False, disk_error=True)
        f["fault-cut"] = dict(point="storage.delete.before", head=1)
        f["fault-readback"] = dict(source=old["source"], candidate=f["merge-after"]["candidate"],
                                   visible=dict(source=True, candidate=True))
        self.assertTrue(self.verdict(f))
        f["merge-after"]["source"] = old["source"]
        self.assertFalse(self.verdict(f))
        self.assertTrue(assess("loser_delete_failure", f.__getitem__, None)[1]["survivor_safe_at_cut"])

    def test_remote_busy_requires_owner_denial_then_same_source_retry(self):
        f, old = receipts("remote_candidate_busy")
        f["first-attempt"] = old
        f["released"] = dict(candidate=2, denied=1)
        jobs = [dict(source=1, failed=True, trace=[event("storage.get.before", 1)]),
                dict(source=1, success=True, trace=f["operation"]["trace"])]
        f["operation"]["jobs"] = jobs
        self.assertTrue(self.verdict(f))
        jobs[1]["source"] = 2
        self.assertFalse(self.verdict(f))
        f["released"]["candidate"] = 1
        with self.assertRaises(ValueError):
            self.verdict(f)

    def test_retired_source_attempt_does_not_read_or_mutate_it(self):
        f, _ = receipts("retired_source")
        f["operation"].update(trace=[], retired_read=False)
        f["before-retired-attempt"] = deepcopy(f["merge-after"])
        self.assertTrue(self.verdict(f))
        f["operation"]["retired_read"] = True
        self.assertFalse(self.verdict(f))

    def test_candidate_get_must_follow_grant_and_release_both_locks(self):
        f, old = receipts("candidate_read_failure")
        trace = f["operation"]["trace"][:2] + [event("storage.get.before", 2, True)]
        f["operation"].update(trace=trace, locks_free=True, success=False, disk_error=True)
        f["fault-cut"] = dict(point="storage.get.before", head=2)
        f["fault-readback"] = dict(old, visible=dict(source=True, candidate=True))
        f["merge-after"].update(old, history=[], cursors=[0]*3)
        for i in range(3):
            f[f"worker-{i}/visibility"].update(source=True, cursor=0)
        self.assertTrue(self.verdict(f))
        f["operation"]["locks_free"] = False
        self.assertFalse(self.verdict(f))
        trace.pop(1)
        with self.assertRaises(ValueError):
            self.verdict(f)

    def test_delayed_delete_requires_durable_convergence_after_release(self):
        f, _ = receipts("delay_delete")
        f["delay-cut"] = {"trace": [event("insert.sync.send-delete", 1, True)]}
        for i in (1, 2):
            f[f"worker-{i}/during-delay"] = {"present": True, "cursor": 0}
        self.assertTrue(self.verdict(f))
        f["merge-after"]["cursors"][1] = 0
        self.assertFalse(self.verdict(f))

    def test_stale_notification_cannot_briefly_revive_then_disappear(self):
        f, _ = receipts("reorder_delete")
        self.assertTrue(self.verdict(f))
        f["worker-1/replay-received"]["present"] = True
        self.assertFalse(self.verdict(f))

    def test_restart_token_reuse_and_invisible_stale_write(self):
        initial = list("abcd")
        records = lambda values: dict(records=values, present=True)
        probe = dict(stale=7, fresh=9, positive=True, still_writable=True, stale_write=False,
                     release=1, stale_unlock=0, unlock_reply_denied=True, before=records(initial),
                     after_positive=records(initial+["x"]), after=records(initial+["x", "z"]))
        self.assertTrue(probe_ok(probe, initial, "xyz", 7))
        self.assertFalse(probe_ok(dict(probe, fresh=7), initial, "xyz", 7))
        probe["after"]["records"].append("y")
        self.assertFalse(probe_ok(probe, initial, "xyz", 7))


if __name__ == "__main__":
    unittest.main()
