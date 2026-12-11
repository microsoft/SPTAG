#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import multitenant_bench_gate as mt_gate
import sift_eval_gate as gate


class MultiTenantBenchGateUnitTests(unittest.TestCase):
    def test_profile_is_discoverable_and_rules_evaluate_clean_sample(self):
        profiles = gate.load_profiles(gate.REPO_ROOT / "Tools/ci/profiles")
        self.assertIn("multitenant-sift-gate", profiles)
        spec = profiles["multitenant-sift-gate"]
        self.assertEqual(spec["kind"], "custom-command")
        self.assertEqual(spec["suites"], ["multitenant-suite"])

        passing_sample = {
            "total_errors": 0,
            "insert_errors": 0,
            "insert_vid_verified": 1,
            "failed_nodes": 0,
            "over_byte_target": 0,
            "lru_slot_excess": 0,
            "insert_reopen_thread_excess": 0,
            "resident_recall_at_5": 0.972,
            "lru_recall_at_5": 0.972,
            "lru_vs_resident_recall_abs_diff": 0.0,
            "insert_resident_recall_at_5": 0.974,
            "insert_lru_recall_at_5": 0.974,
            "insert_crash_recall_at_5": 0.973,
            "lru_total_loads": 48,
            "lru_total_evictions": 44,
            "insert_lru_evictions": 18,
            "lru_hot_t0_hit_rate": 0.91,
            "peak_rss_mib": 320.5,
            "insert_peak_rss_mib": 680.0,
            "resident_vs_legacy_qps_ratio": 0.93,
            "resident_vs_legacy_p95_ratio": 1.08,
            "insert_resident_vs_legacy_vec_ratio": 0.96,
            "lru_max_load_ms": 18.4,
            "lru_max_eviction_ms": 4.2,
            "ab_resident_recall_delta": 0.0,
            "ab_lru_recall_delta": 0.0,
            "ab_insert_recall_delta": 0.0,
            "ab_resident_qps_ratio": 1.01,
            "ab_resident_p95_ratio": 0.99,
            "ab_lru_hot_qps_ratio": 1.02,
            "ab_lru_hot_p95_ratio": 0.98,
            "ab_peak_rss_ratio": 1.0,
            "ab_insert_resident_vec_ratio": 1.01,
            "ab_insert_resident_p95_ratio": 0.98,
            "ab_insert_lru_hot_vec_ratio": 1.0,
        }
        failures, warnings = gate.evaluate_declarative_rules(
            passing_sample, spec["rules"], perf_mode="hard", label="multitenant-sift-gate"
        )
        self.assertEqual(failures, [])
        self.assertEqual(warnings, [])

        # Regressing RSS, VID integrity, or resident slot cap must hard-fail even in warn perf_mode.
        regressed = dict(passing_sample, lru_slot_excess=1, peak_rss_mib=4096.0, insert_vid_verified=0)
        failures, _ = gate.evaluate_declarative_rules(
            regressed, spec["rules"], perf_mode="warn", label="multitenant-sift-gate"
        )
        self.assertEqual(len(failures), 3)

    def test_parse_tenantperf_query_output_ignores_warmup_and_reads_measured(self):
        sample_csv = "\n".join([
            "# query,name,threads,seconds,completed_in_window,errors,qps,p50_ms,p95_ms,p99_ms,elapsed_with_drain_s,cpu_cores,process_peak_rss_kib",
            "# cache,name,hits,misses,loads,evictions,snapshot_bytes,last_load_ms,last_eviction_ms",
            "# prefill_seconds,0.125",
            "# warmup",
            "query,all,4,1,500,0,500,1.2,2.4,3.5,1.01,2.0,100000",
            "node,4,4,8192,0,0,0",
            "# measured",
            "query,all,4,3,3600,0,1200.0,0.8,1.9,2.7,3.01,3.5,204800",
            "query,t000,4,3,2500,0,833.3,0.7,1.5,2.1,3.01,3.5,204800",
            "node,4,4,65536,0,0,0",
            "cache,t000,2480,20,2,0,16384,5.5,0.0",
            "cache,t001,100,40,12,11,16384,9.25,2.75",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "query.csv"
            p.write_text(sample_csv, encoding="utf-8")
            parsed = mt_gate.parse_tenantperf_query_output(p)

        self.assertAlmostEqual(parsed["prefill_seconds"], 0.125)
        self.assertAlmostEqual(parsed["queries"]["all"]["qps"], 1200.0)
        self.assertEqual(parsed["queries"]["all"]["peak_rss_kib"], 204800)
        self.assertEqual(parsed["node"]["resident_tenants"], 4)
        self.assertFalse(parsed["node"]["failed"])
        self.assertEqual(parsed["cache"]["t001"]["evictions"], 11)
        self.assertAlmostEqual(parsed["cache"]["t001"]["last_load_ms"], 9.25)

    def test_u8bin_roundtrip_and_exact_recall_computation(self):
        vectors, queries = mt_gate.generate_synthetic_clustered_sift(256, 16, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            u8_path = tmp_dir / "v.u8bin"
            mt_gate.write_u8bin(u8_path, vectors)
            loaded = mt_gate.read_u8bin(u8_path)
            np.testing.assert_array_equal(vectors, loaded)

            truth = mt_gate.compute_exact_topk_distances(vectors, queries, k=5)
            self.assertEqual(truth.shape, (16, 5))

            acc_csv = tmp_dir / "acc.csv"
            rows = ["tenant,query,rank,id,distance"]
            for qid in range(16):
                for rank in range(5):
                    # First 4 ranks match truth, 5th rank misses -> exact recall 0.80.
                    dist = truth[qid, rank] if rank < 4 else truth[qid, 4] + 1000.0
                    rows.append(f"t000,{qid},{rank},{rank},{dist}")
            acc_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            recalls = mt_gate.compute_recall_from_accuracy_csv(acc_csv, {"t000": truth}, k=5)
            self.assertAlmostEqual(recalls["t000"], 0.80, places=6)

    def test_parse_tenantperf_insert_output_extracts_summary_and_cache(self):
        fields = [
            "insert_summary", "tenant", "checkpoint", "hot", "12", "4", "4", "2", "16", "16",
            "192", "3072", "0", "0", "1", "0", "18.5", "0.42", "0.0", "7314.3",
            "457.1", "4.2", "12.5", "28.0", "55.0", "12.0", "31.0", "400", "0", "952.4",
            "1.1", "2.3", "3.4", "20", "0", "4.5", "6.2", "40960", "22", "245760",
            "28", "220000", "24", "180000", "22", "262144", "0", "10", "0", "0",
        ]
        sample_csv = "\n".join([
            ",".join(fields),
            "tenant_insert,t000,8192,256,0,0,4.0,11.0,22.0",
            "node,4,4,1048576,34359738368,0,0",
            "cache,t000,50,12,8,7,204800,6.5,1.2",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "insert.csv"
            p.write_text(sample_csv, encoding="utf-8")
            parsed = mt_gate.parse_tenantperf_insert_output(p)

        self.assertEqual(parsed["summary"]["inserted_vectors"], 3072)
        self.assertEqual(parsed["summary"]["vid_verified"], 1)
        self.assertAlmostEqual(parsed["summary"]["insert_vec_per_s"], 7314.3)
        self.assertEqual(parsed["tenants"]["t000"]["inserted"], 256)
        self.assertEqual(parsed["cache"]["t000"]["evictions"], 7)

    def test_ab_metrics_neutral_when_base_absent_and_ratios_when_present(self):
        cand = {
            "resident_recall_at_5": 0.96,
            "lru_recall_at_5": 0.96,
            "insert_resident_recall_at_5": 0.965,
            "resident_qps": 950.0,
            "resident_p95_ms": 2.2,
            "lru_hot_qps": 600.0,
            "lru_hot_p95_ms": 4.4,
            "peak_rss_mib": 330.0,
            "insert_resident_vec_per_s": 7600.0,
            "insert_resident_p95_ms": 11.0,
            "insert_lru_hot_vec_per_s": 5400.0,
        }
        neutral = mt_gate.compute_ab_metrics(cand, None, "skipped")
        self.assertFalse(neutral["ab_compared"])
        self.assertEqual(neutral["ab_resident_qps_ratio"], 1.0)
        self.assertEqual(neutral["ab_insert_resident_vec_ratio"], 1.0)

        base = dict(
            cand,
            resident_qps=1000.0,
            resident_p95_ms=2.0,
            peak_rss_mib=300.0,
            insert_resident_vec_per_s=8000.0,
            insert_resident_p95_ms=10.0,
            insert_lru_hot_vec_per_s=6000.0,
        )
        compared = mt_gate.compute_ab_metrics(cand, base, "explicit-binary")
        self.assertTrue(compared["ab_compared"])
        self.assertAlmostEqual(compared["ab_resident_qps_ratio"], 0.95)
        self.assertAlmostEqual(compared["ab_resident_p95_ratio"], 1.10)
        self.assertAlmostEqual(compared["ab_peak_rss_ratio"], 1.10)
        self.assertAlmostEqual(compared["ab_insert_resident_vec_ratio"], 0.95)
        self.assertAlmostEqual(compared["ab_insert_resident_p95_ratio"], 1.10)
        self.assertAlmostEqual(compared["ab_insert_lru_hot_vec_ratio"], 0.90)
        self.assertEqual(mt_gate.max_planned_ops_per_tenant(12, 16), 77)


if __name__ == "__main__":
    unittest.main()
