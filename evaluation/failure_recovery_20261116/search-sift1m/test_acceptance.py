import unittest

import dataset
import oracle


class AcceptanceTests(unittest.TestCase):
    def test_outage_wait_depends_on_terminal_packet_order(self):
        healthy, target = [(3, 0, 0), (2, 0, 0)], (1, 1, 32)
        self.assertEqual(oracle.outage_outcome([*healthy, target], []), "storage")
        self.assertEqual(oracle.outage_outcome(healthy, [target]), "timeout")
        for before, after in [(healthy, []), ([*healthy, target], [target]),
                              (healthy, [(1, 0, 0)]), ([healthy[0]] * 2, [target])]:
            self.assertIsNone(oracle.outage_outcome(before, after))

    def test_disconnect_requires_offline_storage_error_and_matching_packet(self):
        outage = {"id": 11, "container_id": "store", "running": False}
        q = {"id": 11, "round": 1, "worker": 0, "status": 1, "error_code": 32}
        cut = dict(outage, target=q)
        p = [(1, 1, 32)]
        for received, late in [(p, []), ([], p)]:
            self.assertTrue(oracle.disconnect_error(cut, outage, q, received, late))
        self.assertFalse(oracle.disconnect_error(dict(cut, target=None), outage, q, [], p))
        self.assertFalse(oracle.disconnect_error(cut, outage, q, [], []))
        self.assertFalse(oracle.disconnect_error(cut, outage, q, [], [(1, 1, 18)]))

    def test_partial_packets_and_late_error_not_successful_completion(self):
        prefix = "DispatchCoordinator: "
        text = "\n".join(prefix + s for s in [
            "Result id=11 round=1 node=3 status=0 errorCode=0 wallTime=0.1",
            "Result id=11 round=1 node=2 status=0 errorCode=0 wallTime=0.1",
            "Timeout waiting for results (id=11, 1 remaining, nodes=[1])",
            "Result id=11 round=1 node=1 status=1 errorCode=32 wallTime=0.0",
            "Result id=12 round=2 node=1 status=0 errorCode=0 wallTime=0.1",
        ])
        self.assertEqual(oracle.packets(text, 11, 1), ([(3, 0, 0), (2, 0, 0)], [(1, 1, 32)]))

    def test_query_partition_cannot_substitute_target_rows(self):
        r = {"worker": 2, "round": 1, "id": 5, "status": 0, "rows": [
            {"qid": i, "ids": list(range(10)), "distances": list(range(10))} for i in range(20, 30)]}
        self.assertEqual(len(oracle.partition(r, 1, 5, 2, 30)), 10)
        r["rows"][0]["qid"] = 0
        with self.assertRaises(ValueError):
            oracle.partition(r, 1, 5, 2, 30)

    def test_official_truth_uses_original_query_number_and_unique_ids(self):
        truth = [{*range(10)}, {*range(10, 20)}]
        self.assertEqual(dataset.score({1: list(range(8, 18))}, truth)["recall_at_10"], 0.8)
        with self.assertRaises(ValueError):
            dataset.score({1: [10] * 10}, truth)


if __name__ == "__main__":
    unittest.main()
