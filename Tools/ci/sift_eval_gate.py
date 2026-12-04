#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""CI/CD correctness and performance gate for SPTAG SPANN / SIFT evaluations.

Supports three modes:
1. verify-published : Offline integrity check of committed evaluation reports.
2. ab-compare       : Same-host Base-vs-PR A/B correctness, recall, QPS, latency,
                      and insertion-throughput comparison across FILEIO Layer 1 & 2.
3. sift-profile     : Self-hosted real-SIFT evaluation against committed baselines
                      in evaluation/ and benchmark-output/sift11m-auto-lifecycle/.
"""

import argparse
import configparser
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_DIR = REPO_ROOT / "Tools/ci/profiles"
DEFAULT_POLICY_FILE = REPO_ROOT / "Tools/ci/gate-policy.json"
GIB = 1024 ** 3

PUBLISHED_SIFT10M_REPORTS = (
    "evaluation/2026-11-09-sift10m-fileio-layer1-matched",
    "evaluation/2026-11-09-sift10m-fileio-layer2",
    "evaluation/2026-11-09-sift10m-tikv-layer1-presplit128",
    "evaluation/2026-11-06-sift10m-tikv-layer2-presplit128",
)

KNOWN_SIFT_HASHES = {
    1_000_000: "7cdd76b29c338b78bf17c2ad5060b383110b0bf6ba914e8a77e7e642ba7a6111",
    10_000_000: "3f92342f582ebe3aa50751be105791e11894c4caac5b9d3321999457c56b054d",
    "queries_10k": "eca755831fc9a8004e14886df48b81109a8ed3bfc6b632509c93c0460a30d552",
    "truth_10m_top5": "2cfad2347ac180705e701d43e9fd5a46cbc9e4cd4bd2695b8fe4959dfc287c1b",
}

FORBIDDEN_LOG_MARKERS = (
    "Using random generation!",
    "AddIndex failed",
    "giving up",
    "read postings fail",
    "BatchGetVersions: MultiGet failed",
    "Segmentation fault",
    "AddressSanitizer:",
)

BUILTIN_SIFT_PROFILES = {
    "sift1m-fileio-layer1": {
        "kind": "spfresh",
        "suites": ["pr-standard-suite"],
        "layers": 1,
        "base_vectors": 990_000,
        "insert_vectors": 10_000,
        "batch_num": 10,
        "num_queries": 2_000,
        "top_k": 5,
        "build_threads": 32,
        "search_threads": 16,
        "insert_threads": 8,
        "append_threads": 16,
        "max_check": 8192,
        "min_free_gib": 35,
        "min_recall": 0.950,
        "baseline_report": None,
    },
    "sift1m-fileio-layer2": {
        "kind": "spfresh",
        "suites": ["pr-standard-suite"],
        "layers": 2,
        "base_vectors": 990_000,
        "insert_vectors": 10_000,
        "batch_num": 10,
        "num_queries": 2_000,
        "top_k": 5,
        "build_threads": 32,
        "search_threads": 16,
        "insert_threads": 8,
        "append_threads": 16,
        "max_check": 8192,
        "min_free_gib": 35,
        "min_recall": 0.945,
        "baseline_report": None,
    },
    "sift10m-fileio-layer1-matched": {
        "kind": "spfresh",
        "suites": ["sift10m-both"],
        "layers": 1,
        "base_vectors": 9_900_000,
        "insert_vectors": 100_000,
        "batch_num": 10,
        "num_queries": 10_000,
        "top_k": 5,
        "build_threads": 80,
        "search_threads": 32,
        "insert_threads": 16,
        "append_threads": 48,
        "max_check": 8192,
        "min_free_gib": 120,
        "min_recall": 0.950,
        "baseline_report": "evaluation/2026-11-09-sift10m-fileio-layer1-matched",
    },
    "sift10m-fileio-layer2": {
        "kind": "spfresh",
        "suites": ["sift10m-both"],
        "layers": 2,
        "base_vectors": 9_900_000,
        "insert_vectors": 100_000,
        "batch_num": 10,
        "num_queries": 10_000,
        "top_k": 5,
        "build_threads": 80,
        "search_threads": 32,
        "insert_threads": 16,
        "append_threads": 48,
        "max_check": 8192,
        "min_free_gib": 140,
        "min_recall": 0.945,
        "baseline_report": "evaluation/2026-11-09-sift10m-fileio-layer2",
    },
    "sift32k-dynamic-lifecycle": {
        "kind": "dynamic-lifecycle",
        "suites": ["pr-standard-suite"],
        "pivot_count": 16_384,
        "merge_threshold": 32,
        "phase_timeout_seconds": 900,
        "min_free_gib": 25,
        "min_recall": 0.950,
        "baseline_formal_seconds": 553.15,
    },
}


class GateFailure(RuntimeError):
    """Raised when a correctness or hard performance gate fails."""


def require(condition, message):
    if not condition:
        raise GateFailure(message)


def load_profiles(profiles_dir=DEFAULT_PROFILES_DIR):
    """Load drop-in benchmark profiles from `Tools/ci/profiles/*.json`."""
    profiles = dict(BUILTIN_SIFT_PROFILES)
    profiles_dir = Path(profiles_dir)
    if profiles_dir.is_dir():
        for path in sorted(profiles_dir.glob("*.json")):
            spec = json.loads(path.read_text(encoding="utf-8"))
            require(isinstance(spec, dict) and "kind" in spec,
                    f"Invalid benchmark profile JSON (missing 'kind'): {path}")
            profiles[path.stem] = spec
    return profiles


SIFT_PROFILES = load_profiles()


def load_gate_policy(policy_path=DEFAULT_POLICY_FILE):
    policy_path = Path(policy_path) if policy_path else None
    if policy_path and policy_path.is_file():
        return json.loads(policy_path.read_text(encoding="utf-8"))
    return {}


def evaluate_declarative_rules(values, rules, *, perf_mode="warn", label="gate"):
    """Evaluate declarative metric rules (`metric`, `op`, `value`, `severity`)."""
    ops = {
        ">=": lambda a, b: a >= b,
        "<=": lambda a, b: a <= b,
        ">": lambda a, b: a > b,
        "<": lambda a, b: a < b,
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
    }
    hard_failures = []
    warnings = []
    for rule in rules or ():
        metric = rule["metric"]
        op_str = rule.get("op", ">=")
        threshold = rule["value"]
        severity = rule.get("severity", "block")
        require(op_str in ops, f"Unsupported operator {op_str!r} in rule {rule}")
        if metric not in values or values[metric] is None:
            msg = f"[{label}] Missing required metric '{metric}' for rule {metric} {op_str} {threshold}"
            if severity == "warn":
                warnings.append(msg)
            else:
                hard_failures.append(msg)
            continue
        actual = values[metric]
        if not ops[op_str](actual, threshold):
            desc = f" ({rule['description']})" if rule.get("description") else ""
            msg = f"[{label}] Rule failed: {metric}={actual} (expected {op_str} {threshold}){desc}"
            if severity == "block" or (severity == "perf" and perf_mode == "hard"):
                hard_failures.append(msg)
            else:
                warnings.append(msg)
    return hard_failures, warnings


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_ld_library_path():
    extra = Path.home() / ".local/sptag-deps/usr/lib/x86_64-linux-gnu"
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if extra.is_dir():
        return f"{extra}:{current}" if current else str(extra)
    return current


def write_u8bin(path, rows_bytes, count, dimension=128):
    path = Path(path)
    require(len(rows_bytes) == count * dimension, "Vector payload byte size mismatch")
    with path.open("wb") as stream:
        stream.write(struct.pack("<II", count, dimension))
        stream.write(rows_bytes)


def generate_clustered_u8bin(vector_path, query_path, total_vectors, num_queries,
                             dimension=128, clusters=32, seed=1729):
    """Generate deterministic clustered UInt8 vectors for reproducible CI A/B checks."""
    rng = random.Random(seed)
    centers = [
        [rng.randint(24, 231) for _ in range(dimension)]
        for _ in range(clusters)
    ]

    def sample_point(spread):
        center = centers[rng.randrange(clusters)]
        return bytes(
            max(0, min(255, center[d] + rng.randint(-spread, spread)))
            for d in range(dimension)
        )

    base_payload = bytearray()
    for _ in range(total_vectors):
        base_payload.extend(sample_point(20))
    write_u8bin(vector_path, base_payload, total_vectors, dimension)

    query_payload = bytearray()
    for _ in range(num_queries):
        query_payload.extend(sample_point(16))
    write_u8bin(query_path, query_payload, num_queries, dimension)


def extract_u8bin_prefix(source_path, target_path, count, dimension=128):
    source_path = Path(source_path)
    target_path = Path(target_path)
    with source_path.open("rb") as src:
        header = src.read(8)
        require(len(header) == 8, f"Truncated u8bin header: {source_path}")
        rows, dim = struct.unpack("<II", header)
        require(dim == dimension and rows >= count,
                f"Expected >= {count}x{dimension} in {source_path}, got {rows}x{dim}")
        require(source_path.stat().st_size == 8 + rows * dim,
                f"File size mismatch in {source_path}")
        temp_path = target_path.with_suffix(".partial")
        with temp_path.open("wb") as dst:
            dst.write(struct.pack("<II", count, dimension))
            remaining = count * dimension
            while remaining > 0:
                chunk = src.read(min(8 * 1024 * 1024, remaining))
                require(bool(chunk), f"Unexpected EOF reading {source_path}")
                dst.write(chunk)
                remaining -= len(chunk)
        temp_path.replace(target_path)


def render_spfresh_ini(vector_path, query_path, index_path, *, layers, base_vectors,
                       insert_vectors, batch_num, num_queries, top_k=5,
                       build_threads=4, search_threads=4, insert_threads=2,
                       append_threads=4, max_check=2048, truth_path="",
                       value_type="UInt8", dimension=128, dist_calc_method="L2",
                       ini_overrides=None):
    lines = [
        "[Benchmark]",
        f"VectorPath={vector_path}",
        f"QueryPath={query_path}",
        f"IndexPath={index_path}",
        f"ValueType={value_type}",
        f"Dimension={dimension}",
        f"BaseVectorCount={base_vectors}",
        f"InsertVectorCount={insert_vectors}",
        "DeleteVectorCount=0",
        f"BatchNum={batch_num}",
        f"TopK={top_k}",
        f"NumSearchThreads={search_threads}",
        f"NumInsertThreads={insert_threads}",
        "NumSearchDuringInsertThreads=0",
        f"NumQueries={num_queries}",
        f"DistMethod={dist_calc_method}",
        "Rebuild=true",
        "Resume=-1",
        f"Layers={layers}",
    ]
    if not truth_path:
        per_batch = insert_vectors // batch_num
        truth_path = (
            f"perftest_batchtruth.{dist_calc_method}.{value_type}_{base_vectors}_{dimension}_"
            f"{num_queries}_{top_k}_{per_batch}_0_{batch_num}"
        )
    lines.append(f"TruthPath={truth_path}")
    lines.extend([
        "",
        "[SelectHead]",
        f"NumberOfThreads={build_threads}",
        "",
        "[BuildHead]",
        f"NumberOfThreads={build_threads}",
        f"MaxCheck={max_check}",
        "",
        "[BuildSSDIndex]",
        "Storage=FILEIO",
        f"NumberOfThreads={build_threads}",
        "PostingPageLimit=4",
        "SearchPostingPageLimit=4",
        "BufferLength=4",
        "SearchInternalResultNum=64",
        "LatencyLimit=50",
        f"AppendThreadNum={append_threads}",
        f"MaxCheck={max_check}",
        "StartFileSizeGB=1",
        "GrowthFileSizeGB=1",
        "DistributedVersionMap=false",
        "SearchCheckVersionMapOnlyLayer0=true",
        "",
    ])
    rendered = "\n".join(lines)
    if ini_overrides:
        cfg = configparser.ConfigParser()
        cfg.optionxform = str
        cfg.read_string(rendered)
        for section, kv_map in ini_overrides.items():
            if not cfg.has_section(section):
                cfg.add_section(section)
            for key, val in kv_map.items():
                cfg.set(section, str(key), str(val))
        from io import StringIO
        buf = StringIO()
        cfg.write(buf, space_around_delimiters=False)
        rendered = buf.getvalue()
    return rendered


def validate_spfresh_output(data, log_text, saved_ini_path, checkpoint_path, *,
                            base_vectors, insert_vectors, batch_num,
                            num_queries, top_k, layers, max_check,
                            value_type="UInt8", dimension=128, dist_calc_method="L2"):
    """Validate SPFreshTest/BenchmarkFromConfig output JSON, logs, and saved index config."""
    require(insert_vectors % batch_num == 0, "insert_vectors must be divisible by batch_num")
    per_batch = insert_vectors // batch_num
    total_vectors = base_vectors + insert_vectors

    cfg = data.get("config", {})
    expected_cfg = {
        "ValueType": value_type,
        "dimension": dimension,
        "baseVectorCount": base_vectors,
        "insertVectorCount": insert_vectors,
        "DeleteVectorCount": 0,
        "BatchNum": batch_num,
        "numQueries": num_queries,
        "topK": top_k,
        "layers": layers,
        "DistMethod": dist_calc_method,
    }
    for key, expected in expected_cfg.items():
        require(cfg.get(key) == expected,
                f"Output config[{key}]={cfg.get(key)!r} != expected {expected!r}")

    for marker in (
        "SPANNIndex:UseFileIO",
        "Using local in-memory VersionMap (layer=0",
        f"initialize p_localToGlobal(0) and versionMap ({base_vectors})",
    ):
        require(marker in log_text, f"Missing runtime evidence in log: {marker}")
    if layers >= 2:
        require("Using local in-memory VersionMap (layer=1" in log_text,
                "Missing layer=1 local VersionMap marker in log")

    for marker in FORBIDDEN_LOG_MARKERS:
        require(marker not in log_text, f"Forbidden failure marker in log: {marker}")

    results = data.get("results", {})
    build_seconds = float(results.get("build timeSeconds", -1))
    require(math.isfinite(build_seconds) and build_seconds > 0, "Invalid build timeSeconds")

    batches = results.get("benchmark1_insert", {})
    expected_batch_keys = {f"batch_{i}" for i in range(1, batch_num + 1)}
    require(set(batches) == expected_batch_keys,
            f"Expected {batch_num} insert batches, found {sorted(batches)}")

    query_records = [
        (0, 1, results["benchmark0_query_before_insert"]),
        (0, 2, results["benchmark0b_query_before_insert_round2"]),
    ]
    insert_seconds_sum = 0.0
    for phase in range(1, batch_num + 1):
        batch = batches[f"batch_{phase}"]
        expected_loaded = base_vectors + (phase - 1) * per_batch
        require(batch.get("inserted") == per_batch and batch.get("Load vectorCount") == expected_loaded,
                f"Batch {phase} count mismatch: {batch}")
        ins_sec = float(batch.get("insert timeSeconds", 0))
        ins_tput = float(batch.get("insert throughput", 0))
        require(math.isfinite(ins_sec) and ins_sec > 0 and math.isfinite(ins_tput) and ins_tput > 0,
                f"Non-positive insertion timing in batch {phase}")
        expected_rate = per_batch / ins_sec
        require(abs(ins_tput - expected_rate) / expected_rate < 0.02,
                f"Inconsistent batch {phase} throughput {ins_tput} vs {expected_rate}")
        insert_seconds_sum += ins_sec
        query_records.append((phase, 1, batch["search"]))
        query_records.append((phase, 2, batch["search_round2"]))

    ckpt_pattern = (
        rf"Checkpoint layer stats: batch (\d+)/{batch_num} "
        r"layer=0 samples=(\d+) deleted=(\d+) headMapping=(\d+)"
    )
    counts = re.findall(ckpt_pattern, log_text)
    require([int(r[0]) for r in counts] == list(range(1, batch_num + 1)),
            f"Missing layer-0 checkpoint stats in log (found {len(counts)}/{batch_num})")
    for phase_s, samples_s, deleted_s, mapping_s in counts:
        expected_samples = base_vectors + int(phase_s) * per_batch
        require(int(samples_s) == int(mapping_s) == expected_samples and int(deleted_s) == 0,
                f"Checkpoint {phase_s} membership mismatch: samples={samples_s}, mapping={mapping_s}, deleted={deleted_s}")

    if layers >= 2:
        upper_pattern = (
            rf"Checkpoint layer stats: batch (\d+)/{batch_num} "
            r"layer=1 samples=(\d+) deleted=(\d+) headMapping=(\d+)"
        )
        upper_counts = re.findall(upper_pattern, log_text)
        require([int(r[0]) for r in upper_counts] == list(range(1, batch_num + 1)),
                f"Missing layer-1 checkpoint stats in log (found {len(upper_counts)}/{batch_num})")

    meta_counts = [int(v) for v in re.findall(r"Save MetaIndex\((\d+)\)", log_text)]
    expected_meta = {base_vectors + i * per_batch for i in range(batch_num + 1)}
    require(meta_counts and meta_counts[-1] == total_vectors and expected_meta.issubset(set(meta_counts)),
            f"Metadata save counts mismatch: {meta_counts}")

    require(Path(checkpoint_path).read_text().strip() == str(batch_num - 1),
            f"Expected checkpoint marker {batch_num - 1}")

    saved = configparser.ConfigParser()
    saved.read(saved_ini_path)
    require(saved.getint("Base", "VectorSize") == total_vectors,
            f"Saved VectorSize {saved.get('Base', 'VectorSize', fallback=None)} != {total_vectors}")
    expected_ssd = {
        "Storage": "FILEIO",
        "Layers": str(layers),
        "MaxCheck": str(max_check),
        "PostingPageLimit": "4",
        "SearchPostingPageLimit": "4",
        "BufferLength": "4",
    }
    for key, expected in expected_ssd.items():
        actual = saved.get("BuildSSDIndex", key, fallback=None)
        require(actual == expected, f"Saved BuildSSDIndex.{key}={actual!r} != {expected!r}")
    require(not saved.getboolean("BuildSSDIndex", "DistributedVersionMap"),
            "FILEIO index must keep DistributedVersionMap=false")

    round2_rows = []
    for phase, round_id, query in query_records:
        recall_obj = query.get("recall") or {}
        require(query.get("numQueries") == recall_obj.get("numQueries") == num_queries and
                recall_obj.get("k") == top_k,
                f"Phase {phase} round {round_id} query/recall shape mismatch")
        recall_val = float(recall_obj.get("recallAtK", -1))
        require(0.0 <= recall_val <= 1.0, f"Invalid recall {recall_val}")
        qps = float(query.get("qps", -1))
        mean_ms = float(query.get("meanLatency", -1))
        min_ms = float(query.get("minLatency", -1))
        p50_ms = float(query.get("p50", -1))
        p90_ms = float(query.get("p90", -1))
        p95_ms = float(query.get("p95", -1))
        p99_ms = float(query.get("p99", -1))
        max_ms = float(query.get("maxLatency", -1))
        require(all(math.isfinite(x) for x in (qps, mean_ms, min_ms, p50_ms, p90_ms, p95_ms, p99_ms, max_ms)),
                f"Non-finite latency/QPS in phase {phase} round {round_id}")
        require(qps > 0 and mean_ms > 0, f"Non-positive QPS/meanLatency in phase {phase} round {round_id}")
        require(0 <= min_ms <= p50_ms <= p90_ms <= p95_ms <= p99_ms <= max_ms,
                f"Non-monotonic latency percentiles in phase {phase} round {round_id}")

        layer_breakdown = query.get("latencyBreakdown", {}).get("layers", {})
        require(set(layer_breakdown) == {str(i) for i in range(layers)},
                f"Expected layer breakdown keys 0..{layers - 1}, got {sorted(layer_breakdown)}")
        for layer_metrics in layer_breakdown.values():
            require(float(layer_metrics.get("postingCountMean", 0)) > 0 and
                    float(layer_metrics.get("listElementsMean", 0)) > 0 and
                    float(layer_metrics.get("versionCheckCountMean", -1)) == 0 and
                    float(layer_metrics.get("versionMapMs", {}).get("mean", -1)) == 0,
                    f"Unexpected FILEIO layer telemetry in phase {phase} round {round_id}: {layer_metrics}")

        if round_id == 2:
            round2_rows.append({
                "phase": phase,
                "active_vectors": base_vectors + phase * per_batch,
                "recall_at_k": recall_val,
                "qps": qps,
                "mean_ms": mean_ms,
                "p50_ms": p50_ms,
                "p95_ms": p95_ms,
                "p99_ms": p99_ms,
            })

    final_r2 = round2_rows[-1]
    return {
        "layers": layers,
        "total_vectors": total_vectors,
        "build_seconds": build_seconds,
        "final_recall_at_k": final_r2["recall_at_k"],
        "min_round2_recall_at_k": min(r["recall_at_k"] for r in round2_rows),
        "final_qps": final_r2["qps"],
        "final_mean_ms": final_r2["mean_ms"],
        "final_p50_ms": final_r2["p50_ms"],
        "final_p95_ms": final_r2["p95_ms"],
        "final_p99_ms": final_r2["p99_ms"],
        "insert_total_seconds": insert_seconds_sum,
        "aggregate_insert_vps": insert_vectors / insert_seconds_sum,
        "round2_series": round2_rows,
    }


def load_published_sift10m_baseline(report_relpath):
    report_dir = REPO_ROOT / report_relpath
    results = json.loads((report_dir / "results.json").read_text())
    final_round2 = next(
        row for row in results["query_rounds"]
        if row["phase"] == 10 and row["round"] == 2
    )
    with (report_dir / "insertions.csv").open(newline="") as handle:
        insert_rows = list(csv.DictReader(handle))
    total_inserted = sum(int(r["inserted"]) for r in insert_rows)
    total_insert_sec = sum(float(r["insert_seconds"]) for r in insert_rows)
    return {
        "source_report": report_relpath,
        "final_recall_at_k": float(final_round2["recall_at_5"]),
        "final_qps": float(final_round2["qps"]),
        "final_mean_ms": float(final_round2["mean_ms"]),
        "final_p95_ms": float(final_round2["p95_ms"]),
        "final_p99_ms": float(final_round2["p99_ms"]),
        "aggregate_insert_vps": total_inserted / total_insert_sec,
    }


def evaluate_regression_thresholds(candidate, reference, *, min_recall, max_recall_drop,
                                   min_qps_ratio, max_p95_ratio, min_insert_ratio,
                                   perf_mode="warn", label="layer"):
    """Compare candidate metrics against reference (Base binary or published report).

    Returns (hard_failures, warnings, deltas_dict).
    """
    hard_failures = []
    warnings = []

    cand_recall = candidate["final_recall_at_k"]
    ref_recall = reference["final_recall_at_k"]
    recall_delta = cand_recall - ref_recall

    if cand_recall < min_recall:
        hard_failures.append(
            f"[{label}] Final Recall@K {cand_recall:.5f} < minimum required {min_recall:.5f}"
        )
    if ref_recall - cand_recall > max_recall_drop:
        hard_failures.append(
            f"[{label}] Recall@K dropped by {ref_recall - cand_recall:.5f} "
            f"(ref={ref_recall:.5f} -> cand={cand_recall:.5f}, max allowed drop={max_recall_drop:.5f})"
        )

    qps_ratio = candidate["final_qps"] / reference["final_qps"]
    p95_ratio = candidate["final_p95_ms"] / reference["final_p95_ms"]
    ins_ratio = candidate["aggregate_insert_vps"] / reference["aggregate_insert_vps"]

    perf_issues = []
    if qps_ratio < min_qps_ratio:
        perf_issues.append(
            f"[{label}] QPS ratio {qps_ratio:.3f}x ({candidate['final_qps']:.1f} vs {reference['final_qps']:.1f}) "
            f"< {min_qps_ratio:.2f}x"
        )
    if p95_ratio > max_p95_ratio:
        perf_issues.append(
            f"[{label}] P95 latency ratio {p95_ratio:.3f}x ({candidate['final_p95_ms']:.3f}ms vs "
            f"{reference['final_p95_ms']:.3f}ms) > {max_p95_ratio:.2f}x"
        )
    if ins_ratio < min_insert_ratio:
        perf_issues.append(
            f"[{label}] Insert vectors/s ratio {ins_ratio:.3f}x "
            f"({candidate['aggregate_insert_vps']:.1f} vs {reference['aggregate_insert_vps']:.1f}) "
            f"< {min_insert_ratio:.2f}x"
        )

    # Severe collapse (>60% throughput loss or >2.5x P95 explosion) always fails even in warn mode.
    if qps_ratio < 0.40 or ins_ratio < 0.35 or p95_ratio > 2.50:
        hard_failures.extend(f"SEVERE: {msg}" for msg in perf_issues)
    elif perf_mode == "hard":
        hard_failures.extend(perf_issues)
    else:
        warnings.extend(perf_issues)

    deltas = {
        "recall_delta": recall_delta,
        "qps_ratio": qps_ratio,
        "p95_ratio": p95_ratio,
        "insert_vps_ratio": ins_ratio,
    }
    return hard_failures, warnings, deltas


def run_single_spfresh_trial(binary_path, workdir, vector_path, query_path, *,
                             layers, base_vectors, insert_vectors, batch_num,
                             num_queries, top_k=5, build_threads=4, search_threads=4,
                             insert_threads=2, append_threads=4, max_check=2048,
                             truth_path="", timeout_seconds=3600, keep_index=False,
                             value_type="UInt8", dimension=128, dist_calc_method="L2",
                             ini_overrides=None):
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    index_dir = workdir / "index"
    ini_path = workdir / "benchmark.ini"
    output_json = workdir / "output.json"
    run_log = workdir / "run.log"

    ini_text = render_spfresh_ini(
        vector_path, query_path, index_dir,
        layers=layers, base_vectors=base_vectors, insert_vectors=insert_vectors,
        batch_num=batch_num, num_queries=num_queries, top_k=top_k,
        build_threads=build_threads, search_threads=search_threads,
        insert_threads=insert_threads, append_threads=append_threads,
        max_check=max_check, truth_path=truth_path,
        value_type=value_type, dimension=dimension,
        dist_calc_method=dist_calc_method, ini_overrides=ini_overrides,
    )
    ini_path.write_text(ini_text)

    env = os.environ.copy()
    env["BENCHMARK_CONFIG"] = str(ini_path)
    env["BENCHMARK_OUTPUT"] = str(output_json)
    ld_path = default_ld_library_path()
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path

    try:
        with run_log.open("w") as log_handle:
            completed = subprocess.run(
                [str(Path(binary_path).resolve()), "--run_test=SPFreshTest/BenchmarkFromConfig",
                 "--log_level=message", "--color_output=no"],
                cwd=workdir,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
        if completed.returncode != 0:
            tail = "\n".join(run_log.read_text(errors="replace").splitlines()[-30:])
            raise GateFailure(
                f"SPFreshTest/BenchmarkFromConfig exited with {completed.returncode} in {workdir}:\n{tail}"
            )

        data = json.loads(output_json.read_text())
        log_text = run_log.read_text(errors="replace")
        final_index_dir = workdir / f"index_{batch_num - 1}"
        metrics = validate_spfresh_output(
            data, log_text,
            final_index_dir / "indexloader.ini",
            index_dir / "checkpoint.txt",
            base_vectors=base_vectors,
            insert_vectors=insert_vectors,
            batch_num=batch_num,
            num_queries=num_queries,
            top_k=top_k,
            layers=layers,
            max_check=max_check,
            value_type=value_type,
            dimension=dimension,
            dist_calc_method=dist_calc_method,
        )
        shutil.copy2(final_index_dir / "indexloader.ini", workdir / "saved-indexloader.ini")
        return metrics
    finally:
        if not keep_index:
            for candidate in workdir.glob("index*"):
                if candidate.is_dir() and not candidate.is_symlink():
                    shutil.rmtree(candidate, ignore_errors=True)


def median_trial_metrics(trials):
    if len(trials) == 1:
        return trials[0]
    merged = dict(trials[-1])
    for key in ("build_seconds", "final_recall_at_k", "min_round2_recall_at_k",
                "final_qps", "final_mean_ms", "final_p50_ms", "final_p95_ms",
                "final_p99_ms", "insert_total_seconds", "aggregate_insert_vps"):
        merged[key] = statistics.median(t[key] for t in trials)
    return merged


def format_ab_markdown(title, comparisons, hard_failures, warnings, perf_mode):
    status_badge = "FAIL" if hard_failures else ("WARN" if warnings else "PASS")
    lines = [
        f"## {title} — `{status_badge}` (perf gate: `{perf_mode}`)",
        "",
        "| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in comparisons:
        label = item["label"]
        base = item["reference"]
        cand = item["candidate"]
        deltas = item["deltas"]
        lines.extend([
            f"| `{label}` | Final Recall@5 | {base['final_recall_at_k']:.4f} | {cand['final_recall_at_k']:.4f} | {deltas['recall_delta']:+.4f} |",
            f"| `{label}` | Final QPS | {base['final_qps']:.1f} | {cand['final_qps']:.1f} | {deltas['qps_ratio']:.3f}x |",
            f"| `{label}` | Final P95 (ms) | {base['final_p95_ms']:.3f} | {cand['final_p95_ms']:.3f} | {deltas['p95_ratio']:.3f}x |",
            f"| `{label}` | Insert (vec/s) | {base['aggregate_insert_vps']:.1f} | {cand['aggregate_insert_vps']:.1f} | {deltas['insert_vps_ratio']:.3f}x |",
        ])
    if warnings:
        lines.extend(["", "### Performance Warnings", *[f"- {w}" for w in warnings]])
    if hard_failures:
        lines.extend(["", "### Gate Failures", *[f"- {f}" for f in hard_failures]])
    lines.append("")
    return "\n".join(lines)


def append_step_summary(markdown_text):
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as handle:
            handle.write(markdown_text + "\n")


def structures_close(lhs, rhs, rel_tol=1e-11, abs_tol=1e-11):
    """Recursively compare JSON-like structures tolerating Python 3.12 Neumaier float ULP diffs."""
    if type(lhs) is not type(rhs):
        if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)) and \
           not isinstance(lhs, bool) and not isinstance(rhs, bool):
            return math.isclose(float(lhs), float(rhs), rel_tol=rel_tol, abs_tol=abs_tol)
        return False
    if isinstance(lhs, float):
        return math.isclose(lhs, rhs, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(lhs, dict):
        return lhs.keys() == rhs.keys() and all(
            structures_close(lhs[k], rhs[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in lhs
        )
    if isinstance(lhs, (list, tuple)):
        return len(lhs) == len(rhs) and all(
            structures_close(a, b, rel_tol=rel_tol, abs_tol=abs_tol) for a, b in zip(lhs, rhs)
        )
    return lhs == rhs


def cmd_verify_published(_args):
    recipe_dir = REPO_ROOT / "evaluation/2026-11-05-sift10m-tikv-pool16-cq8"
    require((recipe_dir / "publish_report.py").is_file(), f"Missing report verifier in {recipe_dir}")
    if str(recipe_dir) not in sys.path:
        sys.path.insert(0, str(recipe_dir))
    import publish_report  # pylint: disable=import-outside-toplevel
    import reproduce  # pylint: disable=import-outside-toplevel

    source_prov = json.loads((recipe_dir / "publication-provenance.json").read_text())
    for rel_report in PUBLISHED_SIFT10M_REPORTS:
        root = (REPO_ROOT / rel_report).resolve()
        require(root.is_dir(), f"Missing published report directory: {root}")
        for line in (root / "artifacts.sha256").read_text().splitlines():
            checksum, name = line.split("  ", 1)
            path = root / name
            require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                    f"Artifact path escapes report: {name}")
            require(sha256_file(path) == checksum, f"Published artifact changed: {rel_report}/{name}")
        manifest, metrics = publish_report.read_measurements(root)
        published_results = json.loads((root / "results.json").read_text())
        require(structures_close(published_results, metrics),
                f"Published metrics differ from raw outputs in {rel_report}")
        provenance = json.loads((root / "binary-provenance.json").read_text())
        require(manifest["source_checkout"] == provenance["source_commit"] ==
                source_prov["published_source_commit"], f"Unmeasured source in {rel_report}")
        require(provenance["binary_sha256"] == manifest["binary_sha256"] ==
                source_prov["measured_binary_sha256"] and
                provenance["checker_sha256"] == manifest["count_checker_sha256"] ==
                source_prov["measured_count_checker_sha256"],
                f"Wrong measured executable in {rel_report}")
        require(provenance["source_sha256"] == source_prov["source_sha256"],
                f"Source fingerprints differ in {rel_report}")
        for name, checksum in manifest["recipe_sha256"].items():
            require(sha256_file(root / "recorded-recipe" / name) == checksum,
                    f"Archived measured recipe changed: {rel_report}/{name}")
        inputs = json.loads((root / "input-checksums.json").read_text())
        require(inputs["native_base_sha256"] == reproduce.HASHES["input/sift-first-10m.u8bin"] and
                inputs["native_queries_sha256"] == reproduce.HASHES["input/query.10K.u8bin"] and
                inputs["phase_truth_sha256"] == reproduce.HASHES["tikv/" + reproduce.TRUTH],
                f"Wrong input identities in {rel_report}")
        if manifest.get("storage", "TIKVIO") == "TIKVIO":
            publish_report.verify_presplit(root, manifest)
        print(f"VERIFIED published report: {rel_report}", flush=True)

    sift1m_sha = REPO_ROOT / "evaluation/2026-10-28-sift1m/artifacts.sha256"
    require(sift1m_sha.is_file(), f"Missing SIFT1M checksum manifest: {sift1m_sha}")
    for line in sift1m_sha.read_text().splitlines():
        if not line.strip():
            continue
        expected_hash, rel_file = line.split(None, 1)
        target = sift1m_sha.parent / rel_file.strip()
        require(target.is_file() and sha256_file(target) == expected_hash,
                f"Checksum mismatch in {sift1m_sha.parent / rel_file.strip()}")
    print("VERIFIED published report: evaluation/2026-10-28-sift1m", flush=True)


def cmd_ab_compare(args):
    work_root = args.work_dir.resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    total_vectors = args.base_vectors + args.insert_vectors

    if args.vectors and args.queries:
        vector_path = args.vectors.resolve()
        query_path = args.queries.resolve()
    else:
        data_dir = work_root / "synthetic-data"
        data_dir.mkdir(exist_ok=True)
        vector_path = data_dir / f"clustered_{total_vectors}.u8bin"
        query_path = data_dir / f"queries_{args.num_queries}.u8bin"
        if not vector_path.exists() or not query_path.exists():
            generate_clustered_u8bin(
                vector_path, query_path,
                total_vectors=total_vectors,
                num_queries=args.num_queries,
                seed=args.seed,
            )

    comparisons = []
    all_failures = []
    all_warnings = []

    for layers in args.layers:
        label = f"FILEIO-Layer{layers}"
        base_trials = []
        cand_trials = []
        base_error = None
        base_usable = args.base_binary is not None and args.base_binary.is_file()
        if not base_usable and not args.allow_broken_base:
            raise GateFailure(f"Missing base binary: {args.base_binary}")
        if not base_usable:
            base_error = f"Base binary unavailable ({args.base_binary})"

        # Interleave Base and Candidate trials so shared-host drift affects both equally.
        for repeat in range(args.repeats):
            shared_truth_dir = work_root / f"truth-l{layers}"
            shared_truth_dir.mkdir(exist_ok=True)
            truth_name = (
                f"perftest_batchtruth.L2.UInt8_{args.base_vectors}_128_"
                f"{args.num_queries}_{args.top_k}_{args.insert_vectors // args.batch_num}_0_{args.batch_num}"
            )
            shared_truth = shared_truth_dir / truth_name

            if base_usable and base_error is None:
                base_dir = work_root / f"l{layers}-base-r{repeat}"
                try:
                    base_metrics = run_single_spfresh_trial(
                        args.base_binary, base_dir, vector_path, query_path,
                        layers=layers, base_vectors=args.base_vectors,
                        insert_vectors=args.insert_vectors, batch_num=args.batch_num,
                        num_queries=args.num_queries, top_k=args.top_k,
                        build_threads=args.threads, search_threads=args.threads,
                        insert_threads=max(1, args.threads // 2), append_threads=args.threads,
                        max_check=args.max_check,
                        truth_path=str(shared_truth) if shared_truth.is_file() else "",
                        timeout_seconds=args.timeout_seconds,
                    )
                    generated_truth = base_dir / truth_name
                    if not shared_truth.is_file() and generated_truth.is_file():
                        shutil.copy2(generated_truth, shared_truth)
                    base_trials.append(base_metrics)
                except GateFailure as exc:
                    if not args.allow_broken_base:
                        raise
                    base_error = str(exc).splitlines()[0]

            cand_dir = work_root / f"l{layers}-pr-r{repeat}"
            cand_metrics = run_single_spfresh_trial(
                args.pr_binary, cand_dir, vector_path, query_path,
                layers=layers, base_vectors=args.base_vectors,
                insert_vectors=args.insert_vectors, batch_num=args.batch_num,
                num_queries=args.num_queries, top_k=args.top_k,
                build_threads=args.threads, search_threads=args.threads,
                insert_threads=max(1, args.threads // 2), append_threads=args.threads,
                max_check=args.max_check,
                truth_path=str(shared_truth) if shared_truth.is_file() else "",
                timeout_seconds=args.timeout_seconds,
            )
            generated_cand_truth = cand_dir / truth_name
            if not shared_truth.is_file() and generated_cand_truth.is_file():
                shutil.copy2(generated_cand_truth, shared_truth)
            cand_trials.append(cand_metrics)

        cand_med = median_trial_metrics(cand_trials)
        if base_error is not None or not base_trials:
            all_warnings.append(
                f"[{label}] Base comparison skipped because base failed ({base_error}); "
                "validated PR standalone correctness and recall."
            )
            if cand_med["final_recall_at_k"] < args.min_recall:
                all_failures.append(
                    f"[{label}] Final Recall@K {cand_med['final_recall_at_k']:.5f} < "
                    f"minimum required {args.min_recall:.5f}"
                )
            comparisons.append({
                "label": label,
                "reference": cand_med,
                "candidate": cand_med,
                "deltas": {
                    "recall_delta": 0.0,
                    "qps_ratio": 1.0,
                    "p95_ratio": 1.0,
                    "insert_vps_ratio": 1.0,
                },
            })
            continue

        ref_med = median_trial_metrics(base_trials)
        failures, warnings, deltas = evaluate_regression_thresholds(
            cand_med, ref_med,
            min_recall=args.min_recall,
            max_recall_drop=args.max_recall_drop,
            min_qps_ratio=args.min_qps_ratio,
            max_p95_ratio=args.max_p95_ratio,
            min_insert_ratio=args.min_insert_ratio,
            perf_mode=args.perf_mode,
            label=label,
        )
        policy = load_gate_policy(args.policy_file)
        extra_rules = policy.get("profile_overrides", {}).get(label, [])
        if extra_rules:
            rule_f, rule_w = evaluate_declarative_rules(
                {**cand_med, **deltas}, extra_rules, perf_mode=args.perf_mode, label=label
            )
            failures.extend(rule_f)
            warnings.extend(rule_w)
        all_failures.extend(failures)
        all_warnings.extend(warnings)
        comparisons.append({
            "label": label,
            "reference": ref_med,
            "candidate": cand_med,
            "deltas": deltas,
        })

    markdown = format_ab_markdown(
        "SPANN FILEIO Base vs PR Benchmark Gate",
        comparisons, all_failures, all_warnings, args.perf_mode,
    )
    (work_root / "ab-summary.md").write_text(markdown, encoding="utf-8")
    (work_root / "ab-summary.json").write_text(
        json.dumps({
            "status": "failed" if all_failures else ("warn" if all_warnings else "passed"),
            "perf_mode": args.perf_mode,
            "comparisons": comparisons,
            "warnings": all_warnings,
            "failures": all_failures,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(markdown, flush=True)
    append_step_summary(markdown)
    for warning in all_warnings:
        print(f"::warning::{warning}", flush=True)
    if all_failures:
        raise GateFailure("; ".join(all_failures))


def prepare_cached_sift_inputs(sift_data_dir, cache_dir, total_vectors, num_queries):
    sift_data_dir = Path(sift_data_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    query_candidates = (
        sift_data_dir / "query.10k.u8bin",
        sift_data_dir / "query.10K.u8bin",
    )
    raw_query = next((p for p in query_candidates if p.is_file()), None)
    require(raw_query is not None, f"Missing SIFT query.10k.u8bin in {sift_data_dir}")
    require(sha256_file(raw_query) == KNOWN_SIFT_HASHES["queries_10k"],
            f"SIFT query SHA256 mismatch: {raw_query}")

    if num_queries == 10_000:
        query_out = raw_query
    else:
        query_out = cache_dir / f"sift-queries-{num_queries}.u8bin"
        if not query_out.is_file():
            extract_u8bin_prefix(raw_query, query_out, num_queries)

    exact_match = cache_dir / f"sift-first-{total_vectors}.u8bin"
    if exact_match.is_file():
        expected_sha = KNOWN_SIFT_HASHES.get(total_vectors)
        if expected_sha:
            require(sha256_file(exact_match) == expected_sha, f"Corrupted cached slice: {exact_match}")
        return exact_match, query_out

    source_candidates = (
        sift_data_dir / f"sift-first-{total_vectors}.u8bin",
        sift_data_dir / "sift-first-10m.u8bin",
        sift_data_dir / "sift-first-11m.u8bin",
        sift_data_dir / "bigann_base.u8bin",
    )
    raw_base = next((p for p in source_candidates if p.is_file()), None)
    require(raw_base is not None,
            f"No SIFT base vector file found in {sift_data_dir} for {total_vectors} vectors")
    extract_u8bin_prefix(raw_base, exact_match, total_vectors)
    expected_sha = KNOWN_SIFT_HASHES.get(total_vectors)
    if expected_sha:
        require(sha256_file(exact_match) == expected_sha,
                f"Extracted SIFT {total_vectors} prefix SHA256 mismatch")
    return exact_match, query_out


def run_dynamic_lifecycle_profile(profile_name, spec, work_root, args):
    run_id = f"ci-{profile_name}-{int(time.time())}"
    runner = REPO_ROOT / "benchmark-output/sift11m-auto-lifecycle/run_experiment.py"
    runs_dir = REPO_ROOT / "benchmark-output/sift11m-auto-lifecycle/runs" / run_id
    free_gib = shutil.disk_usage(work_root).free / GIB
    require(free_gib >= spec["min_free_gib"],
            f"Need >= {spec['min_free_gib']} GiB free for {profile_name}, have {free_gib:.2f} GiB")

    started = time.monotonic()
    try:
        cmd = [
            sys.executable, "-u", str(runner),
            "--run-id", run_id,
            "--pivot-count", str(spec["pivot_count"]),
            "--merge-threshold", str(spec["merge_threshold"]),
            "--growth-calibration",
            "--discard-growth-index",
            "--phase-timeout-seconds", str(spec["phase_timeout_seconds"]),
        ]
        subprocess.run(cmd, cwd=runner.parent, check=True)
        elapsed = time.monotonic() - started
        status = json.loads((runs_dir / "status.json").read_text())
        require(status.get("state") == "passed", f"{profile_name} did not pass: {status}")
        rows = [json.loads(line) for line in (runs_dir / "metrics.jsonl").read_text().splitlines()]
        verifies = [r for r in rows if "verify" in r]
        phases = [r for r in rows if "phase" in r]
        max_layers = max(r["layers"] for r in phases)
        final_layers = next(r["layers"] for r in phases if r["phase"] == "complete")
        min_recall = min(r["recall_at_5"] for r in verifies)
        deleted_hits = sum(r["deleted_hits"] for r in verifies)
        formal_sec = next(r["elapsed_seconds"] for r in phases if r["phase"] == "complete")
        require(max_layers >= 2 and final_layers == 1,
                f"Expected automatic 1->2->1 transition, got max_layers={max_layers}, final={final_layers}")
        require(min_recall >= spec["min_recall"] and deleted_hits == 0,
                f"Lifecycle recall/deleted check failed: min_recall={min_recall}, deleted_hits={deleted_hits}")

        for artifact in ("status.json", "metrics.jsonl", "growth-metrics.jsonl", "frozen-thresholds.json"):
            src = runs_dir / artifact
            if src.is_file():
                shutil.copy2(src, work_root / artifact)

        baseline_sec = spec["baseline_formal_seconds"]
        ratio = formal_sec / baseline_sec
        warnings = []
        failures = []
        if ratio > args.max_p95_ratio:
            msg = f"[{profile_name}] Formal runtime {formal_sec:.1f}s vs {baseline_sec:.1f}s ({ratio:.2f}x)"
            if args.perf_mode == "hard":
                failures.append(msg)
            else:
                warnings.append(msg)

        badge = "FAIL" if failures else ("WARN" if warnings else "PASS")
        md = "\n".join([
            f"## Real SIFT Dynamic Lifecycle Gate (`{profile_name}`) — `{badge}`",
            "",
            "| Metric | Baseline | Measured | Status |",
            "| --- | ---: | ---: | --- |",
            f"| Topology transition | `1 -> 2 -> 1` | `1 -> {max_layers} -> {final_layers}` | PASS |",
            f"| Min Recall@5 (all checkpoints & reload) | >= {spec['min_recall']:.4f} | {min_recall:.5f} | PASS |",
            f"| Deleted hits | 0 | {deleted_hits} | PASS |",
            f"| Formal phase seconds | {baseline_sec:.1f}s | {formal_sec:.1f}s ({ratio:.2f}x) | {badge} |",
            f"| Total wall-clock seconds | - | {elapsed:.1f}s | INFO |",
            "",
        ])
        (work_root / "summary.md").write_text(md, encoding="utf-8")
        (work_root / "summary.json").write_text(
            json.dumps({
                "profile": profile_name,
                "status": "failed" if failures else ("warn" if warnings else "passed"),
                "min_recall_at_5": min_recall,
                "formal_seconds": formal_sec,
                "total_seconds": elapsed,
                "warnings": warnings,
                "failures": failures,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        print(md, flush=True)
        append_step_summary(md)
        if failures:
            raise GateFailure("; ".join(failures))
    finally:
        if not args.keep_index and runs_dir.is_dir():
            for idx_dir in runs_dir.glob("*-index"):
                if idx_dir.is_dir() and not idx_dir.is_symlink():
                    shutil.rmtree(idx_dir, ignore_errors=True)


def run_custom_command_profile(profile_name, spec, work_root, args):
    """Execute a user-defined drop-in benchmark command and evaluate declarative rules."""
    min_free = float(spec.get("min_free_gib", 0))
    if min_free > 0:
        free_gib = shutil.disk_usage(work_root).free / GIB
        require(free_gib >= min_free,
                f"Need >= {min_free} GiB free for {profile_name}, have {free_gib:.2f} GiB")

    metrics_json = work_root / "metrics.json"
    raw_cmd = spec.get("command")
    require(isinstance(raw_cmd, list) and raw_cmd,
            f"Custom profile {profile_name} must define a non-empty 'command' list")

    placeholders = {
        "repo_root": str(REPO_ROOT),
        "work_dir": str(work_root),
        "metrics_json": str(metrics_json),
        "binary": str(args.binary.resolve()),
        "sift_data_dir": str(args.sift_data_dir.resolve()),
    }
    cmd = [str(part).format(**placeholders) for part in raw_cmd]
    cwd = Path(str(spec.get("working_dir", "{repo_root}")).format(**placeholders)).resolve()
    env = os.environ.copy()
    ld_path = default_ld_library_path()
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
    for k, v in (spec.get("env") or {}).items():
        env[str(k)] = str(v).format(**placeholders)

    run_log = work_root / "run.log"
    started = time.monotonic()
    with run_log.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            cmd, cwd=cwd, env=env, stdout=log_handle, stderr=subprocess.STDOUT,
            timeout=args.timeout_seconds, check=False,
        )
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        tail = "\n".join(run_log.read_text(errors="replace").splitlines()[-30:])
        raise GateFailure(
            f"Custom profile {profile_name} exited with {completed.returncode}:\n{tail}"
        )

    require(metrics_json.is_file(),
            f"Custom profile {profile_name} did not write expected metrics JSON: {metrics_json}")
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    require(isinstance(metrics, dict), f"metrics.json in {profile_name} must be a JSON object")
    metrics.setdefault("wall_seconds", elapsed)

    policy = load_gate_policy(args.policy_file)
    rules = list(spec.get("rules") or []) + list(
        policy.get("profile_overrides", {}).get(profile_name, [])
    )
    failures, warnings = evaluate_declarative_rules(
        metrics, rules, perf_mode=args.perf_mode, label=profile_name
    )

    badge = "FAIL" if failures else ("WARN" if warnings else "PASS")
    lines = [
        f"## Custom Benchmark Gate (`{profile_name}`) — `{badge}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, val in metrics.items():
        if isinstance(val, (int, float, str, bool)):
            lines.append(f"| `{key}` | {val} |")
    if warnings:
        lines.extend(["", "### Warnings", *[f"- {w}" for w in warnings]])
    if failures:
        lines.extend(["", "### Gate Failures", *[f"- {f}" for f in failures]])
    lines.append("")
    markdown = "\n".join(lines)

    (work_root / "summary.md").write_text(markdown, encoding="utf-8")
    (work_root / "summary.json").write_text(
        json.dumps({
            "profile": profile_name,
            "kind": "custom-command",
            "status": "failed" if failures else ("warn" if warnings else "passed"),
            "candidate": metrics,
            "warnings": warnings,
            "failures": failures,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(markdown, flush=True)
    append_step_summary(markdown)
    for warning in warnings:
        print(f"::warning::{warning}", flush=True)
    if failures:
        raise GateFailure("; ".join(failures))


def resolve_profile_spec(args):
    profiles = load_profiles(args.profiles_dir)
    if args.profile_file:
        spec = json.loads(args.profile_file.read_text(encoding="utf-8"))
        name = args.profile or args.profile_file.stem
        return name, spec
    require(args.profile and args.profile in profiles,
            f"Unknown profile {args.profile!r}. Available profiles: {sorted(profiles)}")
    return args.profile, profiles[args.profile]


def cmd_list_profiles(args):
    profiles = load_profiles(args.profiles_dir)
    selected = []
    for name, spec in sorted(profiles.items()):
        if args.suite:
            suites = spec.get("suites") or []
            if args.suite not in suites:
                continue
        selected.append(name)
    for name in selected:
        print(name)


def cmd_sift_profile(args):
    profile_name, spec = resolve_profile_spec(args)
    work_root = args.work_dir.resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    if spec["kind"] == "dynamic-lifecycle":
        run_dynamic_lifecycle_profile(profile_name, spec, work_root, args)
        return
    if spec["kind"] == "custom-command":
        run_custom_command_profile(profile_name, spec, work_root, args)
        return

    free_gib = shutil.disk_usage(work_root).free / GIB
    require(free_gib >= spec["min_free_gib"],
            f"Need >= {spec['min_free_gib']} GiB free for {profile_name}, have {free_gib:.2f} GiB")

    value_type = spec.get("value_type", "UInt8")
    dimension = int(spec.get("dimension", 128))
    dist_calc = spec.get("dist_calc_method", "L2")
    ini_overrides = spec.get("ini_overrides")

    total_vectors = spec["base_vectors"] + spec["insert_vectors"]
    cache_dir = (args.cache_dir or (work_root / "cache")).resolve()
    if spec.get("vector_path") and spec.get("query_path"):
        vector_path = Path(spec["vector_path"]).expanduser().resolve()
        query_path = Path(spec["query_path"]).expanduser().resolve()
    else:
        vector_path, query_path = prepare_cached_sift_inputs(
            args.sift_data_dir, cache_dir, total_vectors, spec["num_queries"]
        )

    per_batch = spec["insert_vectors"] // spec["batch_num"]
    truth_name = (
        f"perftest_batchtruth.{dist_calc}.{value_type}_{spec['base_vectors']}_{dimension}_"
        f"{spec['num_queries']}_{spec['top_k']}_{per_batch}_0_{spec['batch_num']}"
    )
    cached_truth = cache_dir / truth_name
    if (not cached_truth.is_file() and value_type == "UInt8" and dimension == 128 and dist_calc == "L2"
            and args.exact_truth_binary and args.exact_truth_binary.is_file()):
        subprocess.run([
            str(args.exact_truth_binary.resolve()),
            str(vector_path), str(query_path),
            str(spec["base_vectors"]), str(per_batch), str(spec["batch_num"]),
            str(min(32, os.cpu_count() or 8)), str(cached_truth),
        ], check=True)
    if total_vectors == 10_000_000 and spec["num_queries"] == 10_000 and cached_truth.is_file():
        require(sha256_file(cached_truth) == KNOWN_SIFT_HASHES["truth_10m_top5"],
                f"Cached 10M truth SHA256 mismatch: {cached_truth}")

    trial_dir = work_root / profile_name
    cand_metrics = run_single_spfresh_trial(
        args.binary, trial_dir, vector_path, query_path,
        layers=spec["layers"],
        base_vectors=spec["base_vectors"],
        insert_vectors=spec["insert_vectors"],
        batch_num=spec["batch_num"],
        num_queries=spec["num_queries"],
        top_k=spec["top_k"],
        build_threads=spec["build_threads"],
        search_threads=spec["search_threads"],
        insert_threads=spec["insert_threads"],
        append_threads=spec["append_threads"],
        max_check=spec["max_check"],
        truth_path=str(cached_truth) if cached_truth.is_file() else "",
        timeout_seconds=args.timeout_seconds,
        keep_index=args.keep_index,
        value_type=value_type,
        dimension=dimension,
        dist_calc_method=dist_calc,
        ini_overrides=ini_overrides,
    )
    generated_truth = trial_dir / truth_name
    if not cached_truth.is_file() and generated_truth.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(generated_truth, cached_truth)

    failures = []
    warnings = []
    comparisons = []
    min_recall = args.min_recall if args.min_recall is not None else spec["min_recall"]

    if args.base_binary:
        base_metrics = run_single_spfresh_trial(
            args.base_binary, work_root / f"{profile_name}-base", vector_path, query_path,
            layers=spec["layers"],
            base_vectors=spec["base_vectors"],
            insert_vectors=spec["insert_vectors"],
            batch_num=spec["batch_num"],
            num_queries=spec["num_queries"],
            top_k=spec["top_k"],
            build_threads=spec["build_threads"],
            search_threads=spec["search_threads"],
            insert_threads=spec["insert_threads"],
            append_threads=spec["append_threads"],
            max_check=spec["max_check"],
            truth_path=str(cached_truth) if cached_truth.is_file() else "",
            timeout_seconds=args.timeout_seconds,
            keep_index=False,
            value_type=value_type,
            dimension=dimension,
            dist_calc_method=dist_calc,
            ini_overrides=ini_overrides,
        )
        reference = base_metrics
    elif spec.get("baseline_report"):
        reference = load_published_sift10m_baseline(spec["baseline_report"])
    else:
        reference = None

    deltas = {}
    if reference is not None:
        f_list, w_list, deltas = evaluate_regression_thresholds(
            cand_metrics, reference,
            min_recall=min_recall,
            max_recall_drop=args.max_recall_drop,
            min_qps_ratio=args.min_qps_ratio,
            max_p95_ratio=args.max_p95_ratio,
            min_insert_ratio=args.min_insert_ratio,
            perf_mode=args.perf_mode,
            label=profile_name,
        )
        failures.extend(f_list)
        warnings.extend(w_list)
        comparisons.append({
            "label": profile_name,
            "reference": reference,
            "candidate": cand_metrics,
            "deltas": deltas,
        })
        markdown = format_ab_markdown(
            f"Real SIFT Evaluation Gate (`{profile_name}`)",
            comparisons, failures, warnings, args.perf_mode,
        )
    else:
        if cand_metrics["final_recall_at_k"] < min_recall:
            failures.append(
                f"[{profile_name}] Final Recall@5 {cand_metrics['final_recall_at_k']:.5f} < {min_recall:.5f}"
            )
        badge = "FAIL" if failures else "PASS"
        markdown = "\n".join([
            f"## Real SIFT Evaluation Gate (`{profile_name}`) — `{badge}`",
            "",
            "| Metric | Measured | Gate |",
            "| --- | ---: | --- |",
            f"| Final Recall@5 | {cand_metrics['final_recall_at_k']:.5f} | >= {min_recall:.4f} |",
            f"| Final QPS | {cand_metrics['final_qps']:.1f} | > 0 |",
            f"| Final Mean / P95 / P99 (ms) | {cand_metrics['final_mean_ms']:.3f} / {cand_metrics['final_p95_ms']:.3f} / {cand_metrics['final_p99_ms']:.3f} | monotonic |",
            f"| Aggregate Insert (vec/s) | {cand_metrics['aggregate_insert_vps']:.1f} | > 0 |",
            f"| Build Time (s) | {cand_metrics['build_seconds']:.2f} | > 0 |",
            "",
        ])

    policy = load_gate_policy(args.policy_file)
    custom_rules = list(spec.get("rules") or []) + list(
        policy.get("profile_overrides", {}).get(profile_name, [])
    )
    if custom_rules:
        rf, rw = evaluate_declarative_rules(
            {**cand_metrics, **deltas}, custom_rules, perf_mode=args.perf_mode, label=profile_name
        )
        failures.extend(rf)
        warnings.extend(rw)

    (work_root / "summary.md").write_text(markdown, encoding="utf-8")
    (work_root / "summary.json").write_text(
        json.dumps({
            "profile": profile_name,
            "status": "failed" if failures else ("warn" if warnings else "passed"),
            "candidate": cand_metrics,
            "reference": reference,
            "warnings": warnings,
            "failures": failures,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(markdown, flush=True)
    append_step_summary(markdown)
    for warning in warnings:
        print(f"::warning::{warning}", flush=True)
    if failures:
        raise GateFailure("; ".join(failures))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify-published", help="Offline-verify all committed SIFT evaluation reports")

    lp = sub.add_parser("list-profiles", help="List discovered benchmark profiles in Tools/ci/profiles/")
    lp.add_argument("--suite", default=None, help="Filter profiles tagged with a specific suite name")
    lp.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES_DIR)

    ab = sub.add_parser("ab-compare", help="Run same-host Base vs PR FILEIO benchmark gate")
    ab.add_argument("--base-binary", type=Path, required=True)
    ab.add_argument("--pr-binary", type=Path, required=True)
    ab.add_argument("--work-dir", type=Path, required=True)
    ab.add_argument("--vectors", type=Path, default=None)
    ab.add_argument("--queries", type=Path, default=None)
    ab.add_argument("--base-vectors", type=int, default=8_000)
    ab.add_argument("--insert-vectors", type=int, default=2_000)
    ab.add_argument("--batch-num", type=int, default=4)
    ab.add_argument("--num-queries", type=int, default=200)
    ab.add_argument("--top-k", type=int, default=5)
    ab.add_argument("--layers", type=int, nargs="+", default=[1, 2], choices=(1, 2))
    ab.add_argument("--threads", type=int, default=2)
    ab.add_argument("--max-check", type=int, default=2048)
    ab.add_argument("--repeats", type=int, default=2)
    ab.add_argument("--seed", type=int, default=1729)
    ab.add_argument("--allow-broken-base", action="store_true",
                    help="Validate PR standalone if base revision fails to build or run")
    ab.add_argument("--min-recall", type=float, default=0.94)
    ab.add_argument("--max-recall-drop", type=float, default=0.01)
    ab.add_argument("--min-qps-ratio", type=float, default=0.80)
    ab.add_argument("--max-p95-ratio", type=float, default=1.25)
    ab.add_argument("--min-insert-ratio", type=float, default=0.75)
    ab.add_argument("--perf-mode", choices=("warn", "hard"), default="warn")
    ab.add_argument("--policy-file", type=Path, default=DEFAULT_POLICY_FILE)
    ab.add_argument("--timeout-seconds", type=int, default=900)

    sp = sub.add_parser("sift-profile", help="Run a drop-in SIFT or custom evaluation profile")
    sp.add_argument("--profile", default=None,
                    help="Profile name matching Tools/ci/profiles/<name>.json")
    sp.add_argument("--profile-file", type=Path, default=None,
                    help="Explicit path to a custom benchmark profile JSON file")
    sp.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES_DIR)
    sp.add_argument("--policy-file", type=Path, default=DEFAULT_POLICY_FILE)
    sp.add_argument("--binary", type=Path, default=REPO_ROOT / "Release/SPTAGTest")
    sp.add_argument("--base-binary", type=Path, default=None,
                    help="Optional baseline SPTAGTest binary for live A/B comparison instead of archived report")
    sp.add_argument("--exact-truth-binary", type=Path, default=None)
    sp.add_argument("--sift-data-dir", type=Path,
                    default=REPO_ROOT / "benchmark-output/sift11m-auto-lifecycle/input")
    sp.add_argument("--cache-dir", type=Path, default=None)
    sp.add_argument("--work-dir", type=Path, required=True)
    sp.add_argument("--min-recall", type=float, default=None)
    sp.add_argument("--max-recall-drop", type=float, default=0.008)
    sp.add_argument("--min-qps-ratio", type=float, default=0.85)
    sp.add_argument("--max-p95-ratio", type=float, default=1.20)
    sp.add_argument("--min-insert-ratio", type=float, default=0.80)
    sp.add_argument("--perf-mode", choices=("warn", "hard"), default="hard")
    sp.add_argument("--timeout-seconds", type=int, default=86_400)
    sp.add_argument("--keep-index", action="store_true")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-published":
            cmd_verify_published(args)
        elif args.command == "list-profiles":
            cmd_list_profiles(args)
        elif args.command == "ab-compare":
            cmd_ab_compare(args)
        elif args.command == "sift-profile":
            cmd_sift_profile(args)
    except GateFailure as exc:
        print(f"::error::{exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
