#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
from pathlib import Path
import struct
import tempfile
import unittest

import sift_eval_gate as gate


class SiftEvalGateTests(unittest.TestCase):
    def test_validates_committed_sift10m_layer1_and_layer2_outputs(self):
        for layers, rel_dir, expected_recall, expected_qps in (
            (1, "evaluation/2026-11-09-sift10m-fileio-layer1-matched", 0.9576, 6066.375),
            (2, "evaluation/2026-11-09-sift10m-fileio-layer2", 0.9505, 3990.24),
        ):
            report_dir = gate.REPO_ROOT / rel_dir
            data = json.loads((report_dir / "benchmark-output.json").read_text())
            log_text = (report_dir / "run.log").read_text()
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "checkpoint.txt"
                ckpt.write_text("9\n")
                metrics = gate.validate_spfresh_output(
                    data, log_text,
                    report_dir / "saved-indexloader.ini",
                    ckpt,
                    base_vectors=9_900_000,
                    insert_vectors=100_000,
                    batch_num=10,
                    num_queries=10_000,
                    top_k=5,
                    layers=layers,
                    max_check=8192,
                )
            self.assertAlmostEqual(metrics["final_recall_at_k"], expected_recall, places=4)
            self.assertAlmostEqual(metrics["final_qps"], expected_qps, places=2)

            baseline = gate.load_published_sift10m_baseline(rel_dir)
            self.assertAlmostEqual(baseline["final_recall_at_k"], expected_recall, places=4)
            self.assertAlmostEqual(
                baseline["aggregate_insert_vps"],
                metrics["aggregate_insert_vps"],
                places=2,
            )

    def test_rejects_forbidden_log_marker_and_nonmonotonic_percentiles(self):
        report_dir = gate.REPO_ROOT / "evaluation/2026-11-09-sift10m-fileio-layer1-matched"
        data = json.loads((report_dir / "benchmark-output.json").read_text())
        log_text = (report_dir / "run.log").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.txt"
            ckpt.write_text("9\n")
            with self.assertRaisesRegex(gate.GateFailure, "Forbidden failure marker"):
                gate.validate_spfresh_output(
                    data, log_text + "\nAddIndex failed\n",
                    report_dir / "saved-indexloader.ini",
                    ckpt,
                    base_vectors=9_900_000, insert_vectors=100_000, batch_num=10,
                    num_queries=10_000, top_k=5, layers=1, max_check=8192,
                )

            broken = json.loads(json.dumps(data))
            broken["results"]["benchmark0b_query_before_insert_round2"]["p95"] = 999.0
            with self.assertRaisesRegex(gate.GateFailure, "Non-monotonic latency percentiles"):
                gate.validate_spfresh_output(
                    broken, log_text,
                    report_dir / "saved-indexloader.ini",
                    ckpt,
                    base_vectors=9_900_000, insert_vectors=100_000, batch_num=10,
                    num_queries=10_000, top_k=5, layers=1, max_check=8192,
                )

    def test_regression_thresholds_distinguish_recall_warn_hard_and_collapse(self):
        ref = {
            "final_recall_at_k": 0.9600,
            "final_qps": 5000.0,
            "final_p95_ms": 6.0,
            "aggregate_insert_vps": 4000.0,
        }

        # 1. Recall drop always fails hard even in warn mode
        cand_recall_drop = dict(ref, final_recall_at_k=0.9450)
        failures, warnings, _ = gate.evaluate_regression_thresholds(
            cand_recall_drop, ref,
            min_recall=0.94, max_recall_drop=0.01,
            min_qps_ratio=0.85, max_p95_ratio=1.20, min_insert_ratio=0.80,
            perf_mode="warn",
        )
        self.assertEqual(len(failures), 1)
        self.assertIn("Recall@K dropped", failures[0])
        self.assertEqual(warnings, [])

        # 2. Moderate QPS regression warns in warn mode, fails in hard mode
        cand_moderate_slow = dict(ref, final_qps=4000.0)  # 0.80x < 0.85x
        failures_w, warnings_w, _ = gate.evaluate_regression_thresholds(
            cand_moderate_slow, ref,
            min_recall=0.94, max_recall_drop=0.01,
            min_qps_ratio=0.85, max_p95_ratio=1.20, min_insert_ratio=0.80,
            perf_mode="warn",
        )
        self.assertEqual(failures_w, [])
        self.assertEqual(len(warnings_w), 1)

        failures_h, warnings_h, _ = gate.evaluate_regression_thresholds(
            cand_moderate_slow, ref,
            min_recall=0.94, max_recall_drop=0.01,
            min_qps_ratio=0.85, max_p95_ratio=1.20, min_insert_ratio=0.80,
            perf_mode="hard",
        )
        self.assertEqual(len(failures_h), 1)
        self.assertEqual(warnings_h, [])

        # 3. Severe throughput collapse (>60% loss) fails even in warn mode
        cand_collapse = dict(ref, final_qps=1500.0)  # 0.30x < 0.40x
        failures_c, _, _ = gate.evaluate_regression_thresholds(
            cand_collapse, ref,
            min_recall=0.94, max_recall_drop=0.01,
            min_qps_ratio=0.85, max_p95_ratio=1.20, min_insert_ratio=0.80,
            perf_mode="warn",
        )
        self.assertEqual(len(failures_c), 1)
        self.assertIn("SEVERE:", failures_c[0])

    def test_deterministic_generator_and_prefix_extractor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vec1 = root / "v1.u8bin"
            qry1 = root / "q1.u8bin"
            vec2 = root / "v2.u8bin"
            qry2 = root / "q2.u8bin"
            gate.generate_clustered_u8bin(vec1, qry1, 256, 32, seed=42)
            gate.generate_clustered_u8bin(vec2, qry2, 256, 32, seed=42)
            self.assertEqual(vec1.read_bytes(), vec2.read_bytes())
            self.assertEqual(qry1.read_bytes(), qry2.read_bytes())

            sliced = root / "slice_100.u8bin"
            gate.extract_u8bin_prefix(vec1, sliced, 100)
            rows, dim = struct.unpack("<II", sliced.read_bytes()[:8])
            self.assertEqual((rows, dim), (100, 128))
            self.assertEqual(sliced.read_bytes()[8:], vec1.read_bytes()[8 : 8 + 100 * 128])

    def test_missing_base_binary_fails_unless_allow_broken_base_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = gate.main([
                "ab-compare",
                "--base-binary", str(root / "nonexistent-base"),
                "--pr-binary", str(root / "nonexistent-pr"),
                "--work-dir", str(root / "out"),
                "--layers", "1",
            ])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
