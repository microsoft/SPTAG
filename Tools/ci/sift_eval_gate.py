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
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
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
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "ci-evidence/sift10m-fileio"
ENGINE_SOURCE_PATHS = (
    "AnnService",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "ThirdParty/kvproto",
    "CMakeLists.txt",
    "GPUSupport",
    "Wrappers",
)


def default_ci_binary(name):
    exe_suffix = ".exe" if os.name == "nt" else ""
    rust_bin = REPO_ROOT / "target/release" / f"{name}{exe_suffix}"
    if rust_bin.is_file():
        return rust_bin
    cpp_bin = REPO_ROOT / "Release" / f"{name}{exe_suffix}"
    if cpp_bin.is_file():
        return cpp_bin
    return rust_bin
REQUIRED_SIFT10M_PROFILES = ("sift10m-fileio-layer1-matched", "sift10m-fileio-layer2")
FINAL_10M_VERIFIED_MARKER = (
    "VERIFIED: saved index reload reports 10000000 samples; contained IDs exactly "
    "[0,10000000); all 100000 inserted metadata entries map bijectively within their batches."
)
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
    insert_series = []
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
        insert_series.append({
            "batch": phase,
            "inserted": per_batch,
            "insert_seconds": ins_sec,
            "insert_vps": ins_tput,
        })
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
        require(min_ms <= mean_ms <= max_ms,
                f"Mean search latency {mean_ms} outside [min={min_ms}, max={max_ms}] in phase {phase} round {round_id}")

        lb = query.get("latencyBreakdown") or {}
        layer_breakdown = lb.get("layers", {})
        require(set(layer_breakdown) == {str(i) for i in range(layers)},
                f"Expected layer breakdown keys 0..{layers - 1}, got {sorted(layer_breakdown)}")
        layers_total_mean = 0.0
        for layer_metrics in layer_breakdown.values():
            require(float(layer_metrics.get("postingCountMean", 0)) > 0 and
                    float(layer_metrics.get("listElementsMean", 0)) > 0 and
                    float(layer_metrics.get("versionCheckCountMean", -1)) == 0 and
                    float(layer_metrics.get("versionMapMs", {}).get("mean", -1)) == 0,
                    f"Unexpected FILEIO layer telemetry in phase {phase} round {round_id}: {layer_metrics}")
            layers_total_mean += float((layer_metrics.get("totalMs") or {}).get("mean", 0.0))

        posting_read_mean = float((lb.get("postingReadMs") or {}).get("mean", 0.0))
        comp_mean = float((lb.get("compMs") or {}).get("mean", 0.0))
        setup_mean = float((lb.get("setupMs") or {}).get("mean", 0.0))
        head_mean = max(0.0, mean_ms - layers_total_mean)

        if round_id == 2:
            round2_rows.append({
                "phase": phase,
                "active_vectors": base_vectors + phase * per_batch,
                "recall_at_k": recall_val,
                "qps": qps,
                "mean_ms": mean_ms,
                "p50_ms": p50_ms,
                "p90_ms": p90_ms,
                "p95_ms": p95_ms,
                "p99_ms": p99_ms,
                "posting_read_mean_ms": posting_read_mean,
                "comp_mean_ms": comp_mean,
                "setup_mean_ms": setup_mean,
                "head_mean_ms": head_mean,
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
        "final_p90_ms": final_r2["p90_ms"],
        "final_p95_ms": final_r2["p95_ms"],
        "final_p99_ms": final_r2["p99_ms"],
        "max_round2_mean_ms": max(r["mean_ms"] for r in round2_rows),
        "max_round2_p95_ms": max(r["p95_ms"] for r in round2_rows),
        "max_round2_p99_ms": max(r["p99_ms"] for r in round2_rows),
        "final_posting_read_mean_ms": final_r2["posting_read_mean_ms"],
        "final_comp_mean_ms": final_r2["comp_mean_ms"],
        "final_head_mean_ms": final_r2["head_mean_ms"],
        "insert_total_seconds": insert_seconds_sum,
        "aggregate_insert_vps": insert_vectors / insert_seconds_sum,
        "round2_series": round2_rows,
        "insert_series": insert_series,
    }


def compute_paired_series_stats(candidate, reference):
    """Compute de-noised cross-phase & cross-batch paired statistics (PR vs Base).

    Used by `ai-merge-gate` to separate single-batch host/IO jitter from genuine
    search latency, QPS, recall, or insertion throughput regressions.
    """
    cand_r2 = candidate.get("round2_series") or []
    ref_r2 = reference.get("round2_series") or []
    stats = {}
    if cand_r2 and len(cand_r2) == len(ref_r2):
        n_phases = len(cand_r2)
        rec_deltas = [c["recall_at_k"] - r["recall_at_k"] for c, r in zip(cand_r2, ref_r2)]
        mean_ratios = [c["mean_ms"] / r["mean_ms"] for c, r in zip(cand_r2, ref_r2)]
        p50_ratios = [c["p50_ms"] / r["p50_ms"] for c, r in zip(cand_r2, ref_r2)]
        p95_ratios = [c["p95_ms"] / r["p95_ms"] for c, r in zip(cand_r2, ref_r2)]
        p99_ratios = [c["p99_ms"] / r["p99_ms"] for c, r in zip(cand_r2, ref_r2)]
        qps_ratios = [c["qps"] / r["qps"] for c, r in zip(cand_r2, ref_r2)]
        stats.update({
            "num_query_phases": n_phases,
            "phase_median_recall_delta": round(statistics.median(rec_deltas), 6),
            "phases_recall_lower": sum(1 for d in rec_deltas if d < -1e-6),
            "phase_median_mean_latency_ratio": round(statistics.median(mean_ratios), 4),
            "phases_mean_latency_slower_gt_1pct": sum(1 for x in mean_ratios if x > 1.01),
            "phase_median_p50_ratio": round(statistics.median(p50_ratios), 4),
            "phases_p50_slower_gt_1pct": sum(1 for x in p50_ratios if x > 1.01),
            "phase_median_p95_ratio": round(statistics.median(p95_ratios), 4),
            "phases_p95_slower_gt_1pct": sum(1 for x in p95_ratios if x > 1.01),
            "phase_median_p99_ratio": round(statistics.median(p99_ratios), 4),
            "phases_p99_slower_gt_2pct": sum(1 for x in p99_ratios if x > 1.02),
            "phase_median_qps_ratio": round(statistics.median(qps_ratios), 4),
            "phases_qps_lower_gt_1pct": sum(1 for x in qps_ratios if x < 0.99),
        })

    cand_ins = candidate.get("insert_series") or []
    ref_ins = reference.get("insert_series") or []
    if cand_ins and len(cand_ins) == len(ref_ins):
        ins_ratios = [c["insert_vps"] / r["insert_vps"] for c, r in zip(cand_ins, ref_ins)]
        stats.update({
            "num_insert_batches": len(cand_ins),
            "batch_median_insert_vps_ratio": round(statistics.median(ins_ratios), 4),
            "batches_insert_lower_gt_1pct": sum(1 for x in ins_ratios if x < 0.99),
        })
    return stats


def load_published_sift10m_baseline(report_relpath):
    report_dir = REPO_ROOT / report_relpath
    results = json.loads((report_dir / "results.json").read_text())
    round2_all = [row for row in results["query_rounds"] if row["round"] == 2]
    final_round2 = next(row for row in round2_all if row["phase"] == 10)
    lb = final_round2.get("latency_breakdown") or {}
    layers_total_mean = sum(
        float((lm.get("totalMs") or {}).get("mean", 0.0))
        for lm in (lb.get("layers") or {}).values()
    )
    mean_ms = float(final_round2["mean_ms"])
    with (report_dir / "insertions.csv").open(newline="") as handle:
        insert_rows = list(csv.DictReader(handle))
    total_inserted = sum(int(r["inserted"]) for r in insert_rows)
    total_insert_sec = sum(float(r["insert_seconds"]) for r in insert_rows)
    return {
        "source_report": report_relpath,
        "final_recall_at_k": float(final_round2["recall_at_5"]),
        "final_qps": float(final_round2["qps"]),
        "final_mean_ms": mean_ms,
        "final_p50_ms": float(final_round2["p50_ms"]),
        "final_p90_ms": float(final_round2["p90_ms"]),
        "final_p95_ms": float(final_round2["p95_ms"]),
        "final_p99_ms": float(final_round2["p99_ms"]),
        "max_round2_mean_ms": max(float(r["mean_ms"]) for r in round2_all),
        "max_round2_p95_ms": max(float(r["p95_ms"]) for r in round2_all),
        "max_round2_p99_ms": max(float(r["p99_ms"]) for r in round2_all),
        "final_posting_read_mean_ms": float((lb.get("postingReadMs") or {}).get("mean", 0.0)),
        "final_comp_mean_ms": float((lb.get("compMs") or {}).get("mean", 0.0)),
        "final_head_mean_ms": max(0.0, mean_ms - layers_total_mean),
        "aggregate_insert_vps": total_inserted / total_insert_sec,
    }


def evaluate_regression_thresholds(candidate, reference, *, min_recall, max_recall_drop,
                                   min_qps_ratio, max_p95_ratio, min_insert_ratio,
                                   max_mean_ratio=None, max_p50_ratio=None, max_p99_ratio=None,
                                   perf_mode="warn", label="layer"):
    """Compare candidate metrics (including full search latency distribution) against reference.

    Returns (hard_failures, warnings, deltas_dict).
    """
    hard_failures = []
    warnings = []

    if max_mean_ratio is None:
        max_mean_ratio = max_p95_ratio
    if max_p50_ratio is None:
        max_p50_ratio = max_p95_ratio
    if max_p99_ratio is None:
        max_p99_ratio = round(max_p95_ratio + 0.15, 3)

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
    mean_ratio = candidate["final_mean_ms"] / reference["final_mean_ms"]
    p50_ratio = (
        candidate["final_p50_ms"] / reference["final_p50_ms"]
        if "final_p50_ms" in candidate and "final_p50_ms" in reference else mean_ratio
    )
    p95_ratio = candidate["final_p95_ms"] / reference["final_p95_ms"]
    p99_ratio = (
        candidate["final_p99_ms"] / reference["final_p99_ms"]
        if "final_p99_ms" in candidate and "final_p99_ms" in reference else p95_ratio
    )
    max_phase_p95_ratio = (
        candidate["max_round2_p95_ms"] / reference["max_round2_p95_ms"]
        if "max_round2_p95_ms" in candidate and "max_round2_p95_ms" in reference else p95_ratio
    )
    ins_ratio = candidate["aggregate_insert_vps"] / reference["aggregate_insert_vps"]

    perf_issues = []
    if qps_ratio < min_qps_ratio:
        perf_issues.append(
            f"[{label}] QPS ratio {qps_ratio:.3f}x ({candidate['final_qps']:.1f} vs {reference['final_qps']:.1f}) "
            f"< {min_qps_ratio:.2f}x"
        )
    if mean_ratio > max_mean_ratio:
        perf_issues.append(
            f"[{label}] Mean search latency ratio {mean_ratio:.3f}x "
            f"({candidate['final_mean_ms']:.3f}ms vs {reference['final_mean_ms']:.3f}ms) > {max_mean_ratio:.2f}x"
        )
    if "final_p50_ms" in candidate and "final_p50_ms" in reference and p50_ratio > max_p50_ratio:
        perf_issues.append(
            f"[{label}] P50 search latency ratio {p50_ratio:.3f}x "
            f"({candidate['final_p50_ms']:.3f}ms vs {reference['final_p50_ms']:.3f}ms) > {max_p50_ratio:.2f}x"
        )
    if p95_ratio > max_p95_ratio:
        perf_issues.append(
            f"[{label}] P95 search latency ratio {p95_ratio:.3f}x ({candidate['final_p95_ms']:.3f}ms vs "
            f"{reference['final_p95_ms']:.3f}ms) > {max_p95_ratio:.2f}x"
        )
    if "final_p99_ms" in candidate and "final_p99_ms" in reference and p99_ratio > max_p99_ratio:
        perf_issues.append(
            f"[{label}] P99 search latency ratio {p99_ratio:.3f}x "
            f"({candidate['final_p99_ms']:.3f}ms vs {reference['final_p99_ms']:.3f}ms) > {max_p99_ratio:.2f}x"
        )
    if max_phase_p95_ratio > max_p95_ratio + 0.15:
        perf_issues.append(
            f"[{label}] Worst-batch P95 search latency ratio {max_phase_p95_ratio:.3f}x "
            f"({candidate['max_round2_p95_ms']:.3f}ms vs {reference['max_round2_p95_ms']:.3f}ms) "
            f"> {max_p95_ratio + 0.15:.2f}x"
        )
    if ins_ratio < min_insert_ratio:
        perf_issues.append(
            f"[{label}] Insert vectors/s ratio {ins_ratio:.3f}x "
            f"({candidate['aggregate_insert_vps']:.1f} vs {reference['aggregate_insert_vps']:.1f}) "
            f"< {min_insert_ratio:.2f}x"
        )

    # Severe collapse (>60% throughput loss or >2.2x mean / >2.5x P95 / >2.8x P99 latency explosion) always fails hard.
    if qps_ratio < 0.40 or ins_ratio < 0.35 or mean_ratio > 2.20 or p95_ratio > 2.50 or p99_ratio > 2.80:
        hard_failures.extend(f"SEVERE: {msg}" for msg in perf_issues)
    elif perf_mode == "hard":
        hard_failures.extend(perf_issues)
    else:
        warnings.extend(perf_issues)

    deltas = {
        "recall_delta": recall_delta,
        "qps_ratio": qps_ratio,
        "mean_latency_ratio": mean_ratio,
        "p50_ratio": p50_ratio,
        "p95_ratio": p95_ratio,
        "p99_ratio": p99_ratio,
        "max_phase_p95_ratio": max_phase_p95_ratio,
        "insert_vps_ratio": ins_ratio,
    }
    return hard_failures, warnings, deltas


def run_single_spfresh_trial(binary_path, workdir, vector_path, query_path, *,
                             layers, base_vectors, insert_vectors, batch_num,
                             num_queries, top_k=5, build_threads=4, search_threads=4,
                             insert_threads=2, append_threads=4, max_check=2048,
                             truth_path="", timeout_seconds=3600, keep_index=False,
                             value_type="UInt8", dimension=128, dist_calc_method="L2",
                             ini_overrides=None, count_checker_binary=None):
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
        started_t = time.monotonic()
        with run_log.open("w", encoding="utf-8") as log_handle:
            proc = subprocess.Popen(
                [str(Path(binary_path).resolve()), "--run_test=SPFreshTest/BenchmarkFromConfig",
                 "--log_level=message", "--color_output=no"],
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log_handle.write(line)
                    if any(tag in line for tag in (
                        "select head time:",
                        "Save block mapping",
                        "Checkpoint saved: batch",
                        "VERIFIED:",
                    )):
                        log_handle.flush()
                        print(f"  [{workdir.name}] {line.rstrip()}", flush=True)
                    if time.monotonic() - started_t > timeout_seconds:
                        proc.kill()
                        raise GateFailure(f"Timed out after {timeout_seconds}s in {workdir}")
                returncode = proc.wait(timeout=60)
            finally:
                if proc.poll() is None:
                    proc.kill()
        if returncode != 0:
            tail = "\n".join(run_log.read_text(errors="replace").splitlines()[-30:])
            raise GateFailure(
                f"SPFreshTest/BenchmarkFromConfig exited with {returncode} in {workdir}:\n{tail}"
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
        shutil.copy2(index_dir / "checkpoint.txt", workdir / "checkpoint.txt")

        if count_checker_binary and Path(count_checker_binary).is_file():
            chk_proc = subprocess.run(
                [str(Path(count_checker_binary).resolve()), str(final_index_dir)],
                capture_output=True,
                text=True,
                env=env,
                timeout=1800,
                check=False,
            )
            chk_out = ((chk_proc.stdout or "") + (chk_proc.stderr or ""))
            (workdir / "final-count-check.log").write_text(chk_out, encoding="utf-8")
            require(
                chk_proc.returncode == 0 and FINAL_10M_VERIFIED_MARKER in chk_out,
                f"check_count failed on {final_index_dir} (exit={chk_proc.returncode}):\n{chk_out[-500:]}",
            )

        return metrics
    finally:
        if not keep_index:
            for candidate in workdir.glob("index*"):
                if candidate.is_dir() and not candidate.is_symlink():
                    shutil.rmtree(candidate, ignore_errors=True)
            for pfile in workdir.glob("perftest_*"):
                if pfile.is_file():
                    pfile.unlink(missing_ok=True)


def median_trial_metrics(trials):
    if len(trials) == 1:
        return trials[0]
    merged = dict(trials[-1])
    for key in ("build_seconds", "final_recall_at_k", "min_round2_recall_at_k",
                "final_qps", "final_mean_ms", "final_p50_ms", "final_p90_ms",
                "final_p95_ms", "final_p99_ms", "max_round2_mean_ms",
                "max_round2_p95_ms", "max_round2_p99_ms",
                "final_posting_read_mean_ms", "final_comp_mean_ms", "final_head_mean_ms",
                "insert_total_seconds", "aggregate_insert_vps"):
        if all(key in t for t in trials):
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
            f"| `{label}` | Search Mean Latency (ms) | {base['final_mean_ms']:.3f} | {cand['final_mean_ms']:.3f} | {deltas.get('mean_latency_ratio', 1.0):.3f}x |",
        ])
        if "final_p50_ms" in base and "final_p50_ms" in cand:
            lines.append(
                f"| `{label}` | Search P50 Latency (ms) | {base['final_p50_ms']:.3f} | {cand['final_p50_ms']:.3f} | {deltas.get('p50_ratio', 1.0):.3f}x |"
            )
        lines.append(
            f"| `{label}` | Search P95 Latency (ms) | {base['final_p95_ms']:.3f} | {cand['final_p95_ms']:.3f} | {deltas['p95_ratio']:.3f}x |"
        )
        if "final_p99_ms" in base and "final_p99_ms" in cand:
            lines.append(
                f"| `{label}` | Search P99 Latency (ms) | {base['final_p99_ms']:.3f} | {cand['final_p99_ms']:.3f} | {deltas.get('p99_ratio', 1.0):.3f}x |"
            )
        if "final_posting_read_mean_ms" in base and "final_posting_read_mean_ms" in cand:
            lines.append(
                f"| `{label}` | Latency Breakdown: Head / DiskRead / Comp (ms) | "
                f"{base['final_head_mean_ms']:.2f} / {base['final_posting_read_mean_ms']:.2f} / {base['final_comp_mean_ms']:.2f} | "
                f"{cand['final_head_mean_ms']:.2f} / {cand['final_posting_read_mean_ms']:.2f} / {cand['final_comp_mean_ms']:.2f} | - |"
            )
        lines.extend([
            f"| `{label}` | Final QPS | {base['final_qps']:.1f} | {cand['final_qps']:.1f} | {deltas['qps_ratio']:.3f}x |",
            f"| `{label}` | Insert (vec/s) | {base['aggregate_insert_vps']:.1f} | {cand['aggregate_insert_vps']:.1f} | {deltas['insert_vps_ratio']:.3f}x |",
        ])
        paired = item.get("paired_series_stats") or {}
        if paired.get("num_query_phases"):
            nq = paired["num_query_phases"]
            lines.append(
                f"| `{label}` | De-noised {nq}-Phase Median (MeanLat / P95 / QPS) | - | - | "
                f"{paired['phase_median_mean_latency_ratio']:.3f}x ({paired['phases_mean_latency_slower_gt_1pct']}/{nq} slower) · "
                f"{paired['phase_median_p95_ratio']:.3f}x · "
                f"{paired['phase_median_qps_ratio']:.3f}x ({paired['phases_qps_lower_gt_1pct']}/{nq} lower) |"
            )
        if paired.get("num_insert_batches"):
            nb = paired["num_insert_batches"]
            lines.append(
                f"| `{label}` | De-noised {nb}-Batch Median Insert | - | - | "
                f"{paired['batch_median_insert_vps_ratio']:.3f}x ({paired['batches_insert_lower_gt_1pct']}/{nb} lower) |"
            )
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


def compute_source_tree_sha256(repo_root=REPO_ROOT, engine_paths=ENGINE_SOURCE_PATHS):
    """Compute a deterministic SHA256 over engine sources, manifests and the toolchain pin.

    Independent of git commit SHA, mtimes, or absolute paths so committing the
    generated `ci-evidence/` report afterwards preserves the exact hash, while
    modifying even 1 byte of engine code invalidates stale evidence immediately.
    """
    repo_root = Path(repo_root).resolve()
    existing_roots = [p for p in engine_paths if (repo_root / p).exists()]
    rel_files = set()

    git_dir = repo_root / ".git"
    if git_dir.exists() and existing_roots:
        tracked = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--", *existing_roots],
            capture_output=True, text=True, check=False,
        )
        untracked = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard", "--", *existing_roots],
            capture_output=True, text=True, check=False,
        )
        if tracked.returncode == 0 and untracked.returncode == 0:
            for line in (tracked.stdout + "\n" + untracked.stdout).splitlines():
                if line.strip():
                    rel_files.add(Path(line.strip()).as_posix())

    if not rel_files:
        for entry in existing_roots:
            target = repo_root / entry
            if target.is_file():
                rel_files.add(target.relative_to(repo_root).as_posix())
            elif target.is_dir():
                for child in target.rglob("*"):
                    if child.is_file() and "__pycache__" not in child.parts:
                        rel_files.add(child.relative_to(repo_root).as_posix())

    digest = hashlib.sha256()
    for rel_posix in sorted(rel_files):
        full = repo_root / rel_posix
        if full.is_file():
            raw = full.read_bytes()
            digest.update(f"{rel_posix}\0{len(raw)}\0".encode("utf-8"))
            digest.update(raw)
            digest.update(b"\n")
        else:
            digest.update(f"{rel_posix}\0DELETED\n".encode("utf-8"))
    return digest.hexdigest(), len(rel_files)


def has_engine_diff_vs_base(repo_root, base_sha, head_sha="HEAD", engine_paths=ENGINE_SOURCE_PATHS):
    repo_root = Path(repo_root).resolve()
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_sha}...{head_sha}", "--", *engine_paths],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        # Fallback to two-dot diff if merge-base is shallow
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-only", base_sha, head_sha, "--", *engine_paths],
            capture_output=True, text=True, check=False,
        )
    require(proc.returncode == 0, f"Failed to compute git diff {base_sha}..{head_sha}: {proc.stderr}")
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return bool(changed), changed


def detect_host_hardware():
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    ram_gib = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gib = round(kb / (1024 ** 2), 1)
                break
    return {
        "os": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count() or 1,
        "ram_gib": ram_gib,
    }


def write_artifacts_sha256(evidence_dir):
    evidence_dir = Path(evidence_dir).resolve()
    lines = []
    for path in sorted(evidence_dir.rglob("*")):
        if not path.is_file() or path.name == "artifacts.sha256":
            continue
        rel = path.relative_to(evidence_dir).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    (evidence_dir / "artifacts.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_artifacts_sha256(evidence_dir):
    evidence_dir = Path(evidence_dir).resolve()
    manifest = evidence_dir / "artifacts.sha256"
    require(manifest.is_file(), f"Missing artifacts.sha256 in {evidence_dir}")
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_sha, rel_name = line.split("  ", 1)
        rel_path = Path(rel_name)
        require(not rel_path.is_absolute() and ".." not in rel_path.parts,
                f"Illegal path in artifacts.sha256: {rel_name}")
        target = evidence_dir / rel_path
        require(target.is_file(), f"Missing evidence artifact listed in artifacts.sha256: {rel_name}")
        require(sha256_file(target) == expected_sha,
                f"SHA256 mismatch for evidence artifact {rel_name}")
        checked += 1
    require(checked > 0, f"Empty artifacts.sha256 in {evidence_dir}")


def choose_scratch_dir(explicit_scratch, required_gib):
    if explicit_scratch:
        scratch = Path(explicit_scratch).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        return scratch
    env_scratch = os.environ.get("SPTAG_SCRATCH_DIR")
    if env_scratch:
        scratch = Path(env_scratch).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        return scratch
    default_scratch = REPO_ROOT / ".ci-local-out/sift10m-scratch"
    default_scratch.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(default_scratch.parent).free / GIB >= required_gib:
        default_scratch.mkdir(parents=True, exist_ok=True)
        return default_scratch
    shm = Path("/dev/shm")
    if shm.is_dir() and shutil.disk_usage(shm).free / GIB >= required_gib + 40:
        shm_scratch = shm / f"sptag-sift10m-{os.getuid()}"
        shm_scratch.mkdir(parents=True, exist_ok=True)
        return shm_scratch
    default_scratch.mkdir(parents=True, exist_ok=True)
    return default_scratch


def compute_git_ref_source_tree_sha256(repo_root, git_ref, engine_paths=ENGINE_SOURCE_PATHS):
    """Compute the exact same `source_tree_sha256` directly from any git commit/ref."""
    repo_root = Path(repo_root).resolve()
    ls_proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", git_ref, "--", *engine_paths],
        capture_output=True, text=True, check=False,
    )
    if ls_proc.returncode != 0:
        return None
    rel_files = sorted({Path(line.strip()).as_posix() for line in ls_proc.stdout.splitlines() if line.strip()})
    digest = hashlib.sha256()
    for rel_posix in rel_files:
        blob = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{git_ref}:{rel_posix}"],
            capture_output=True, check=True,
        ).stdout
        digest.update(f"{rel_posix}\0{len(blob)}\0".encode("utf-8"))
        digest.update(blob)
        digest.update(b"\n")
    return digest.hexdigest()


def save_spfresh_trial_artifacts(trial_scratch, dst_dir):
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trial_scratch / "output.json", dst_dir / "benchmark-output.json")
    shutil.copy2(trial_scratch / "saved-indexloader.ini", dst_dir / "saved-indexloader.ini")
    shutil.copy2(trial_scratch / "checkpoint.txt", dst_dir / "checkpoint.txt")
    if (trial_scratch / "final-count-check.log").is_file():
        shutil.copy2(trial_scratch / "final-count-check.log", dst_dir / "final-count-check.log")
    with (trial_scratch / "run.log").open("rb") as src_log, \
         gzip.open(dst_dir / "run.log.gz", "wb", compresslevel=6) as dst_gz:
        shutil.copyfileobj(src_log, dst_gz)


def verify_single_recorded_spfresh_dir(prof_dir, spec):
    gz_log = prof_dir / "run.log.gz"
    raw_log = prof_dir / "run.log"
    if gz_log.is_file():
        with gzip.open(gz_log, "rt", encoding="utf-8", errors="replace") as fh:
            log_text = fh.read()
    elif raw_log.is_file():
        log_text = raw_log.read_text(encoding="utf-8", errors="replace")
    else:
        raise GateFailure(f"Missing run.log.gz in {prof_dir}")

    count_log_path = prof_dir / "final-count-check.log"
    require(count_log_path.is_file() and FINAL_10M_VERIFIED_MARKER in count_log_path.read_text(errors="replace"),
            f"Missing or failed 10M check_count verification in {count_log_path}")

    data = json.loads((prof_dir / "benchmark-output.json").read_text(encoding="utf-8"))
    return validate_spfresh_output(
        data, log_text,
        prof_dir / "saved-indexloader.ini",
        prof_dir / "checkpoint.txt",
        base_vectors=spec["base_vectors"],
        insert_vectors=spec["insert_vectors"],
        batch_num=spec["batch_num"],
        num_queries=spec["num_queries"],
        top_k=spec["top_k"],
        layers=spec["layers"],
        max_check=spec["max_check"],
    )


def cmd_record_pr_evidence(args):
    """Run same-host Base (pre-PR) vs Candidate (post-PR) SIFT10M Layer-1 & Layer-2 locally."""
    repo_root = args.repo_root.resolve()
    profiles_map = load_profiles(args.profiles_dir)
    profile_names = list(args.profiles or REQUIRED_SIFT10M_PROFILES)
    for name in profile_names:
        require(name in profiles_map, f"Unknown profile {name!r}")

    require(args.base_binary and args.base_binary.is_file(),
            f"Same-host pre-PR vs post-PR SIFT10M requires --base-binary (missing {args.base_binary})")
    if args.base_repo_root:
        base_source_sha, _ = compute_source_tree_sha256(args.base_repo_root.resolve())
    elif args.base_commit:
        base_source_sha = compute_git_ref_source_tree_sha256(repo_root, args.base_commit)
        require(base_source_sha is not None, f"Could not resolve --base-commit {args.base_commit} in {repo_root}")
    else:
        raise GateFailure("Provide --base-repo-root or --base-commit so pre-PR engine tree hash is recorded")

    source_sha_before, file_count = compute_source_tree_sha256(repo_root)
    max_free_needed = max(float(profiles_map[p].get("min_free_gib", 120)) for p in profile_names)
    scratch_root = choose_scratch_dir(args.scratch_dir, max_free_needed)
    free_gib = shutil.disk_usage(scratch_root).free / GIB
    require(
        free_gib >= max_free_needed,
        f"Need >= {max_free_needed} GiB free in scratch directory {scratch_root} (found {free_gib:.2f} GiB). "
        "Pass --scratch-dir <PATH_ON_LARGE_DISK> (for example /raid/<user>/sift10m-scratch).",
    )

    cache_dir = (args.cache_dir or (scratch_root / "sift-cache")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    vector_path, query_path = prepare_cached_sift_inputs(
        args.sift_data_dir, cache_dir, 10_000_000, 10_000
    )
    require(sha256_file(vector_path) == KNOWN_SIFT_HASHES[10_000_000],
            f"10M SIFT base SHA256 mismatch: {vector_path}")
    require(sha256_file(query_path) == KNOWN_SIFT_HASHES["queries_10k"],
            f"10K SIFT query SHA256 mismatch: {query_path}")

    truth_name = "perftest_batchtruth.L2.UInt8_9900000_128_10000_5_10000_0_10"
    cached_truth = cache_dir / truth_name
    if not cached_truth.is_file():
        default_cache_truth = Path.home() / ".cache/sptag-ci-sift" / truth_name
        if default_cache_truth.is_file() and sha256_file(default_cache_truth) == KNOWN_SIFT_HASHES["truth_10m_top5"]:
            shutil.copy2(default_cache_truth, cached_truth)
        else:
            require(args.exact_truth_binary and args.exact_truth_binary.is_file(),
                    f"Missing cached 10M truth ({cached_truth}) and --exact-truth-binary not provided")
            subprocess.run([
                str(args.exact_truth_binary.resolve()),
                str(vector_path), str(query_path),
                "9900000", "10000", "10",
                str(min(32, os.cpu_count() or 8)), str(cached_truth),
            ], check=True)
    require(sha256_file(cached_truth) == KNOWN_SIFT_HASHES["truth_10m_top5"],
            f"10M exact truth SHA256 mismatch: {cached_truth}")

    evidence_dir = args.evidence_dir.resolve()
    progress_file = evidence_dir / ".record-progress.json"
    can_resume = False
    if evidence_dir.exists() and progress_file.is_file():
        try:
            prev_prog = json.loads(progress_file.read_text(encoding="utf-8"))
            can_resume = (
                prev_prog.get("base_source_tree_sha256") == base_source_sha
                and prev_prog.get("source_tree_sha256") == source_sha_before
            )
        except Exception:  # pylint: disable=broad-except
            can_resume = False
    if not can_resume and evidence_dir.exists():
        shutil.rmtree(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    progress_file.write_text(
        json.dumps({
            "base_source_tree_sha256": base_source_sha,
            "source_tree_sha256": source_sha_before,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    host_info = detect_host_hardware()
    ncpus = host_info["logical_cpus"]
    comparisons = []
    all_failures = []
    all_warnings = []

    for profile_name in profile_names:
        spec = profiles_map[profile_name]
        build_t = min(spec["build_threads"], ncpus)
        search_t = min(spec["search_threads"], ncpus)
        insert_t = min(spec["insert_threads"], ncpus)
        append_t = min(spec["append_threads"], ncpus)

        saved_base_dir = evidence_dir / profile_name / "base"
        if can_resume and (saved_base_dir / "final-count-check.log").is_file():
            print(f"=== [1/2 Pre-PR Base] Reusing verified checkpoint for {profile_name} ===", flush=True)
            base_metrics = verify_single_recorded_spfresh_dir(saved_base_dir, spec)
        else:
            base_scratch = scratch_root / f"{profile_name}-base"
            if base_scratch.exists():
                shutil.rmtree(base_scratch)
            print(f"=== [1/2 Pre-PR Base] Running {profile_name} (scratch={base_scratch}) ===", flush=True)
            base_metrics = run_single_spfresh_trial(
                args.base_binary, base_scratch, vector_path, query_path,
                layers=spec["layers"],
                base_vectors=spec["base_vectors"],
                insert_vectors=spec["insert_vectors"],
                batch_num=spec["batch_num"],
                num_queries=spec["num_queries"],
                top_k=spec["top_k"],
                build_threads=build_t,
                search_threads=search_t,
                insert_threads=insert_t,
                append_threads=append_t,
                max_check=spec["max_check"],
                truth_path=str(cached_truth),
                timeout_seconds=args.timeout_seconds,
                keep_index=False,
                count_checker_binary=args.count_checker_binary,
            )
            save_spfresh_trial_artifacts(base_scratch, saved_base_dir)
            shutil.rmtree(base_scratch, ignore_errors=True)
            print(
                f"=== [1/2 Pre-PR Base] Completed {profile_name}: "
                f"Recall@5={base_metrics['final_recall_at_k']:.4f}, "
                f"Mean={base_metrics['final_mean_ms']:.3f}ms, P95={base_metrics['final_p95_ms']:.3f}ms, "
                f"QPS={base_metrics['final_qps']:.1f}, Insert={base_metrics['aggregate_insert_vps']:.1f} vec/s ===",
                flush=True,
            )

        saved_pr_dir = evidence_dir / profile_name / "pr"
        if can_resume and (saved_pr_dir / "final-count-check.log").is_file():
            print(f"=== [2/2 Post-PR Candidate] Reusing verified checkpoint for {profile_name} ===", flush=True)
            cand_metrics = verify_single_recorded_spfresh_dir(saved_pr_dir, spec)
        else:
            pr_scratch = scratch_root / f"{profile_name}-pr"
            if pr_scratch.exists():
                shutil.rmtree(pr_scratch)
            print(f"=== [2/2 Post-PR Candidate] Running {profile_name} (scratch={pr_scratch}) ===", flush=True)
            cand_metrics = run_single_spfresh_trial(
                args.binary, pr_scratch, vector_path, query_path,
                layers=spec["layers"],
                base_vectors=spec["base_vectors"],
                insert_vectors=spec["insert_vectors"],
                batch_num=spec["batch_num"],
                num_queries=spec["num_queries"],
                top_k=spec["top_k"],
                build_threads=build_t,
                search_threads=search_t,
                insert_threads=insert_t,
                append_threads=append_t,
                max_check=spec["max_check"],
                truth_path=str(cached_truth),
                timeout_seconds=args.timeout_seconds,
                keep_index=False,
                count_checker_binary=args.count_checker_binary,
            )
            save_spfresh_trial_artifacts(pr_scratch, saved_pr_dir)
            shutil.rmtree(pr_scratch, ignore_errors=True)
            print(
                f"=== [2/2 Post-PR Candidate] Completed {profile_name}: "
                f"Recall@5={cand_metrics['final_recall_at_k']:.4f}, "
                f"Mean={cand_metrics['final_mean_ms']:.3f}ms, P95={cand_metrics['final_p95_ms']:.3f}ms, "
                f"QPS={cand_metrics['final_qps']:.1f}, Insert={cand_metrics['aggregate_insert_vps']:.1f} vec/s ===",
                flush=True,
            )

        f_list, w_list, deltas = evaluate_regression_thresholds(
            cand_metrics, base_metrics,
            min_recall=spec["min_recall"],
            max_recall_drop=args.max_recall_drop,
            min_qps_ratio=args.min_qps_ratio,
            max_p95_ratio=args.max_p95_ratio,
            min_insert_ratio=args.min_insert_ratio,
            perf_mode=args.perf_mode,
            label=profile_name,
        )
        paired_stats = compute_paired_series_stats(cand_metrics, base_metrics)
        all_failures.extend(f_list)
        all_warnings.extend(w_list)
        comparisons.append({
            "label": profile_name,
            "comparison_mode": "same-host-base-vs-pr",
            "reference": base_metrics,
            "candidate": cand_metrics,
            "deltas": deltas,
            "paired_series_stats": paired_stats,
        })

    source_sha_after, _ = compute_source_tree_sha256(repo_root)
    require(
        source_sha_before == source_sha_after,
        "Engine source files modified while SIFT10M benchmark was running; refusing to write tainted provenance.",
    )

    provenance = {
        "schema_version": 2,
        "comparison_mode": "same-host-base-vs-pr",
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_commit": args.base_commit,
        "base_source_tree_sha256": base_source_sha,
        "base_binary_sha256": sha256_file(args.base_binary),
        "source_tree_sha256": source_sha_after,
        "engine_paths": list(ENGINE_SOURCE_PATHS),
        "engine_file_count": file_count,
        "profiles": profile_names,
        "host": host_info,
        "binary_sha256": sha256_file(args.binary),
        "count_checker_sha256": (
            sha256_file(args.count_checker_binary)
            if args.count_checker_binary and args.count_checker_binary.is_file() else None
        ),
        "input_checksums": {
            "native_base_sha256": KNOWN_SIFT_HASHES[10_000_000],
            "native_queries_sha256": KNOWN_SIFT_HASHES["queries_10k"],
            "phase_truth_sha256": KNOWN_SIFT_HASHES["truth_10m_top5"],
        },
    }
    if (repo_root / "rust-toolchain.toml").is_file():
        provenance["rustc"] = subprocess.check_output(
            ["rustc", "-Vv"], cwd=repo_root, text=True,
        ).strip()
    (evidence_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    markdown = format_ab_markdown(
        "Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence",
        comparisons, all_failures, all_warnings, args.perf_mode,
    )
    (evidence_dir / "ab-summary.md").write_text(markdown, encoding="utf-8")
    (evidence_dir / "ab-summary.json").write_text(
        json.dumps({
            "status": "failed" if all_failures else ("warn" if all_warnings else "passed"),
            "comparison_mode": "same-host-base-vs-pr",
            "perf_mode": args.perf_mode,
            "base_commit": args.base_commit,
            "base_source_tree_sha256": base_source_sha,
            "source_tree_sha256": source_sha_after,
            "host": host_info,
            "comparisons": comparisons,
            "warnings": all_warnings,
            "failures": all_failures,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    progress_file.unlink(missing_ok=True)
    write_artifacts_sha256(evidence_dir)
    print(markdown, flush=True)
    if all_failures:
        raise GateFailure("; ".join(all_failures))


def cmd_verify_pr_evidence(args):
    """Cloud gate: verify committed same-host Base vs PR SIFT10M Layer-1 & Layer-2 evidence."""
    repo_root = args.repo_root.resolve()
    evidence_dir = args.evidence_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    current_source_sha, _ = compute_source_tree_sha256(repo_root)
    engine_changed = True
    changed_files = []
    if args.base_sha and not args.require_evidence:
        engine_changed, changed_files = has_engine_diff_vs_base(
            repo_root, args.base_sha, args.head_sha or "HEAD"
        )

    prov_path = evidence_dir / "provenance.json"
    if not engine_changed:
        md = (
            "## SIFT10M FILEIO Performance Evidence Gate — `PASS` (no engine code changes)\n\n"
            "No files under `AnnService/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `ThirdParty/kvproto/`, `CMakeLists.txt`, "
            "`GPUSupport/`, or `Wrappers/` changed relative to the target base revision; local SIFT10M "
            "re-measurement is not required.\n"
        )
        (out_dir / "ab-summary.md").write_text(md, encoding="utf-8")
        (out_dir / "ab-summary.json").write_text(
            json.dumps({
                "status": "passed",
                "engine_changed": False,
                "source_tree_sha256": current_source_sha,
                "comparisons": [],
                "warnings": [],
                "failures": [],
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        print(md, flush=True)
        append_step_summary(md)
        return

    if not prov_path.is_file():
        sample = ", ".join(changed_files[:8]) if changed_files else "core engine paths"
        raise GateFailure(
            f"Core engine code changed ({sample}), but local SIFT10M Pre-PR vs Post-PR performance evidence "
            f"is missing at {evidence_dir.relative_to(repo_root) if evidence_dir.is_relative_to(repo_root) else evidence_dir}. "
            "Have your local agent run `./Tools/ci/run_local_ci.sh --suite record-sift10m` "
            "(runs Base vs PR on `sift10m-fileio-layer1-matched` & `sift10m-fileio-layer2`) and commit "
            "`ci-evidence/sift10m-fileio/`."
        )

    verify_artifacts_sha256(evidence_dir)
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    recorded_sha = prov.get("source_tree_sha256")
    require(
        recorded_sha == current_source_sha,
        f"Stale SIFT10M performance evidence: recorded post-PR source_tree_sha256={recorded_sha} != "
        f"current engine source tree {current_source_sha}. Re-run "
        "`./Tools/ci/run_local_ci.sh --suite record-sift10m` after your latest engine or toolchain changes.",
    )

    require(
        prov.get("comparison_mode") == "same-host-base-vs-pr" and prov.get("base_source_tree_sha256"),
        "Evidence in ci-evidence/sift10m-fileio must record same-host Pre-PR (Base) vs Post-PR (Candidate) runs.",
    )
    if args.base_sha and (repo_root / ".git").exists():
        valid_base_shas = set()
        direct_base_tree = compute_git_ref_source_tree_sha256(repo_root, args.base_sha)
        if direct_base_tree:
            valid_base_shas.add(direct_base_tree)
        mb = subprocess.run(
            ["git", "-C", str(repo_root), "merge-base", args.base_sha, args.head_sha or "HEAD"],
            capture_output=True, text=True, check=False,
        )
        if mb.returncode == 0 and mb.stdout.strip():
            mb_tree = compute_git_ref_source_tree_sha256(repo_root, mb.stdout.strip())
            if mb_tree:
                valid_base_shas.add(mb_tree)
        if valid_base_shas:
            require(
                prov["base_source_tree_sha256"] in valid_base_shas,
                f"Recorded Pre-PR base_source_tree_sha256={prov['base_source_tree_sha256']} does not match "
                f"target base branch or merge-base ({sorted(valid_base_shas)}). Re-run `record-sift10m` against "
                "the current target branch.",
            )

    inputs = prov.get("input_checksums") or {}
    require(
        inputs.get("native_base_sha256") == KNOWN_SIFT_HASHES[10_000_000]
        and inputs.get("native_queries_sha256") == KNOWN_SIFT_HASHES["queries_10k"]
        and inputs.get("phase_truth_sha256") == KNOWN_SIFT_HASHES["truth_10m_top5"],
        f"Invalid SIFT10M input/truth SHA256s in provenance.json: {inputs}",
    )
    require(prov.get("count_checker_sha256") and prov.get("base_binary_sha256"),
            "Missing base_binary_sha256 or count_checker_sha256 in provenance.json")

    profiles_map = load_profiles(args.profiles_dir)
    policy = load_gate_policy(args.policy_file)
    recorded_profiles = prov.get("profiles") or []
    for req_prof in REQUIRED_SIFT10M_PROFILES:
        require(req_prof in recorded_profiles,
                f"Evidence bundle missing required profile '{req_prof}' (found {recorded_profiles})")

    comparisons = []
    all_failures = []
    all_warnings = []

    for profile_name in recorded_profiles:
        spec = profiles_map[profile_name]
        prof_dir = evidence_dir / profile_name
        require((prof_dir / "base").is_dir() and (prof_dir / "pr").is_dir(),
                f"Expected both {prof_dir / 'base'} (pre-PR) and {prof_dir / 'pr'} (post-PR) directories")

        base_metrics = verify_single_recorded_spfresh_dir(prof_dir / "base", spec)
        cand_metrics = verify_single_recorded_spfresh_dir(prof_dir / "pr", spec)

        f_list, w_list, deltas = evaluate_regression_thresholds(
            cand_metrics, base_metrics,
            min_recall=spec["min_recall"],
            max_recall_drop=args.max_recall_drop,
            min_qps_ratio=args.min_qps_ratio,
            max_p95_ratio=args.max_p95_ratio,
            min_insert_ratio=args.min_insert_ratio,
            perf_mode=args.perf_mode,
            label=profile_name,
        )
        paired_stats = compute_paired_series_stats(cand_metrics, base_metrics)
        extra_rules = list(spec.get("rules") or []) + list(
            policy.get("profile_overrides", {}).get(profile_name, [])
        )
        if extra_rules:
            rf, rw = evaluate_declarative_rules(
                {**cand_metrics, **deltas, **paired_stats},
                extra_rules, perf_mode=args.perf_mode, label=profile_name,
            )
            f_list.extend(rf)
            w_list.extend(rw)
        all_failures.extend(f_list)
        all_warnings.extend(w_list)
        comparisons.append({
            "label": profile_name,
            "comparison_mode": "same-host-base-vs-pr",
            "reference": base_metrics,
            "candidate": cand_metrics,
            "deltas": deltas,
            "paired_series_stats": paired_stats,
        })

    host = prov.get("host") or {}
    markdown = format_ab_markdown(
        "Verified Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Gate",
        comparisons, all_failures, all_warnings, args.perf_mode,
    )
    host_note = (
        f"\n> Verified `base_tree={prov['base_source_tree_sha256'][:12]}...` vs "
        f"`pr_tree={current_source_sha[:12]}...` · "
        f"Same-host measurement on `{host.get('cpu_model', 'unknown')}` "
        f"(`{host.get('logical_cpus', '?')}` logical CPUs, `{host.get('ram_gib', '?')}` GiB RAM) "
        f"at `{prov.get('recorded_at_utc', '')}`\n"
    )
    markdown = markdown + host_note

    (out_dir / "ab-summary.md").write_text(markdown, encoding="utf-8")
    (out_dir / "ab-summary.json").write_text(
        json.dumps({
            "status": "failed" if all_failures else ("warn" if all_warnings else "passed"),
            "comparison_mode": "same-host-base-vs-pr",
            "engine_changed": engine_changed,
            "perf_mode": args.perf_mode,
            "base_commit": prov.get("base_commit"),
            "base_source_tree_sha256": prov.get("base_source_tree_sha256"),
            "source_tree_sha256": current_source_sha,
            "recorded_at_utc": prov.get("recorded_at_utc"),
            "host": host,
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
    sp.add_argument("--binary", type=Path, default=default_ci_binary("SPTAGTest"))
    sp.add_argument("--base-binary", type=Path, default=None,
                    help="Optional baseline SPTAGTest binary for live A/B comparison instead of archived report")
    sp.add_argument("--exact-truth-binary", type=Path, default=default_ci_binary("exact_truth"))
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

    rec = sub.add_parser(
        "record-pr-evidence",
        help="Run same-host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 locally",
    )
    rec.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    rec.add_argument("--base-repo-root", type=Path, default=None,
                     help="Checked-out Pre-PR base worktree used to compute base_source_tree_sha256")
    rec.add_argument("--base-commit", default=None,
                     help="Git commit SHA of Pre-PR base revision")
    rec.add_argument("--base-binary", type=Path, required=True,
                     help="Compiled SPTAGTest binary from Pre-PR base revision")
    rec.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    rec.add_argument("--scratch-dir", type=Path, default=None,
                     help="Temporary scratch directory on fast SSD/RAID for multi-GB 10M indexes")
    rec.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES_DIR)
    rec.add_argument("--profiles", nargs="+", default=list(REQUIRED_SIFT10M_PROFILES))
    rec.add_argument("--binary", type=Path, default=default_ci_binary("SPTAGTest"),
                     help="Compiled SPTAGTest binary from Post-PR candidate code")
    rec.add_argument("--exact-truth-binary", type=Path, default=default_ci_binary("exact_truth"))
    rec.add_argument("--count-checker-binary", type=Path, default=default_ci_binary("check_count"))
    rec.add_argument("--sift-data-dir", type=Path,
                     default=REPO_ROOT / "benchmark-output/sift11m-auto-lifecycle/input")
    rec.add_argument("--cache-dir", type=Path, default=None)
    rec.add_argument("--max-recall-drop", type=float, default=0.008)
    rec.add_argument("--min-qps-ratio", type=float, default=0.85)
    rec.add_argument("--max-p95-ratio", type=float, default=1.20)
    rec.add_argument("--min-insert-ratio", type=float, default=0.80)
    rec.add_argument("--perf-mode", choices=("warn", "hard"), default="warn")
    rec.add_argument("--timeout-seconds", type=int, default=86_400)

    ver = sub.add_parser(
        "verify-pr-evidence",
        help="Verify committed SIFT10M FILEIO Layer-1 & Layer-2 PR evidence in GitHub Cloud CI",
    )
    ver.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ver.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    ver.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES_DIR)
    ver.add_argument("--policy-file", type=Path, default=DEFAULT_POLICY_FILE)
    ver.add_argument("--base-sha", default=None)
    ver.add_argument("--head-sha", default="HEAD")
    ver.add_argument("--require-evidence", action="store_true",
                     help="Require SIFT10M evidence even if engine files did not change vs base")
    ver.add_argument("--output-dir", type=Path, required=True)
    ver.add_argument("--max-recall-drop", type=float, default=0.008)
    ver.add_argument("--min-qps-ratio", type=float, default=0.85)
    ver.add_argument("--max-p95-ratio", type=float, default=1.20)
    ver.add_argument("--min-insert-ratio", type=float, default=0.80)
    ver.add_argument("--perf-mode", choices=("warn", "hard"), default="warn")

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
        elif args.command == "record-pr-evidence":
            cmd_record_pr_evidence(args)
        elif args.command == "verify-pr-evidence":
            cmd_verify_pr_evidence(args)
    except GateFailure as exc:
        print(f"::error::{exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
