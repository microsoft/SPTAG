import json
import tarfile
import unittest

from decision import CoverageError, Pause, exercise, first_cut, second_cut
from replay import ARCHIVE, POINTS, inspect


class RecordedCuts(unittest.TestCase):
    def test_only_retirement_witnessed(self):
        with tarfile.open(ARCHIVE) as archive:
            for case in POINTS:
                with self.subTest(case=case):
                    read = lambda name: archive.extractfile(case + "/" + name).read()
                    result = inspect(case, read)
                    self.assertEqual((result["coverage"], result["verified_kills"],
                                      result["replacement_delete_pauses"]), ("BLOCKED", 1, 0))
                    self.assertEqual(result["missing_live"], 223 if case == "split-post" else 0)
                    op, side = case.split("-")
                    with self.assertRaisesRegex(CoverageError, "required"):
                        first_cut(op, side, result["run"],
                                  Pause(result["run"], "", result["owner_hold"]["point"]), None)

    def test_wrong_victim_is_not_a_valid_incomplete_run(self):
        with tarfile.open(ARCHIVE) as archive:
            def read(name):
                raw = archive.extractfile("merge-pre/" + name).read()
                if name == "controller.jsonl":
                    rows = [json.loads(line) for line in raw.splitlines()]
                    next(e for e in rows if e["action"] == "kill")["container_id"] = "elsewhere"
                    return "\n".join(map(json.dumps, rows)).encode()
                return raw
            with self.assertRaisesRegex(CoverageError, "owner loss"):
                inspect("merge-pre", read)

    def test_actual_loser_delete_is_not_a_replacement_reclaim(self):
        with tarfile.open(ARCHIVE) as archive:
            rows = map(json.loads, archive.extractfile("merge-post/worker1-1/events.jsonl"))
            delete, = [e for e in rows if e["point"] == "storage.delete.after"]
            pause = Pause("replacement", "", delete["point"], (delete["subject"],))
            with self.assertRaisesRegex(CoverageError, "native replacement reclaim"):
                second_cut("owner", "replacement", pause, None, None, None)

    def test_no_external_host_actions(self):
        class External:
            def private_internal_network_and_disjoint_disks(self):
                return False
        with self.assertRaisesRegex(CoverageError, "private"):
            exercise(External(), "split", "pre")
