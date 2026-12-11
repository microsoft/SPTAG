#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""In-process multi-tenant SPANN correctness, resource, and A/B performance gate.

Drives the standalone C++ `tenantperf` harness (compiled with `-DMULTITENANT=ON`)
across:
  1. Single-tenant legacy SPANN reference (`build legacy`, `query legacy`, and
     dynamic `insert-many legacy`);
  2. Multi-tenant all-resident mode (`slots == num_tenants`, `uniform` mix) for
     both steady-state `Search` and concurrent dynamic `Insert` + `Checkpoint` +
     read-only reopen thread reclamation;
  3. Multi-tenant constrained-LRU churn mode (`slots == lru_slots`, `hot` and
     `uniform` mixes) for both `Search` and dirty-tenant `Insert` eviction, plus
     uncheckpointed `_exit(0)` crash + WAL (`recovery_log`) replay verification,
     exact pre-/post-insert Top-5 recall, resident-slot hard limits, hot-tenant
     cache hit rate, load/eviction latency, and process peak RSS;
  4. Optional same-host Pre-PR (`Base`) vs Post-PR (`Candidate`) A/B query and
     dynamic insert ratios when a `MULTITENANT`-capable base binary or git ref is
     available.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_K = 5
DIM = 128


def read_u8bin(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"Truncated .u8bin header: {path}")
        count, dim = struct.unpack("<ii", header)
        if count <= 0 or dim != DIM:
            raise ValueError(f"Expected positive count and dim={DIM} in {path}, got ({count}, {dim})")
        rows = min(count, max_rows) if max_rows is not None else count
        raw = handle.read(rows * dim)
        if len(raw) != rows * dim:
            raise ValueError(f"Incomplete .u8bin payload in {path}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(rows, dim).copy()


def write_u8bin(path: Path, array: np.ndarray) -> None:
    arr = np.ascontiguousarray(array, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != DIM:
        raise ValueError(f"Expected (N, {DIM}) uint8 array, got {arr.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<ii", int(arr.shape[0]), int(arr.shape[1])))
        handle.write(arr.tobytes())


def generate_synthetic_clustered_sift(
    total_vectors: int, num_queries: int, seed: int = 20261128
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_clusters = max(32, min(256, total_vectors // 256))
    centers = rng.uniform(32.0, 224.0, size=(n_clusters, DIM))
    assign = rng.integers(0, n_clusters, size=total_vectors)
    noise = rng.normal(0.0, 14.0, size=(total_vectors, DIM))
    vectors = np.clip(np.rint(centers[assign] + noise), 0, 255).astype(np.uint8)

    q_assign = rng.integers(0, n_clusters, size=num_queries)
    q_noise = rng.normal(0.0, 14.0, size=(num_queries, DIM))
    queries = np.clip(np.rint(centers[q_assign] + q_noise), 0, 255).astype(np.uint8)
    return vectors, queries


def prepare_tenant_shards_and_queries(
    work_dir: Path,
    sift_data_dir: Path | None,
    *,
    num_tenants: int,
    vectors_per_tenant: int,
    insert_vectors_per_tenant: int = 0,
    num_queries: int,
    allow_synthetic: bool,
) -> tuple[str, list[tuple[str, Path, np.ndarray]], Path, np.ndarray]:
    rows_per_shard = vectors_per_tenant + insert_vectors_per_tenant
    total_needed = num_tenants * rows_per_shard
    vec_src: Path | None = None
    qry_src: Path | None = None
    if sift_data_dir and sift_data_dir.is_dir():
        for cand in (
            "sift-first-1000000.u8bin",
            "sift-first-10m.u8bin",
            "sift-first-11m.u8bin",
        ):
            p = sift_data_dir / cand
            if p.is_file():
                vec_src = p
                break
        for qcand in ("query.10k.u8bin", "query.10K.u8bin", "queries-10000.u8bin"):
            qp = sift_data_dir / qcand
            if qp.is_file():
                qry_src = qp
                break

    if vec_src is not None and qry_src is not None:
        all_vectors = read_u8bin(vec_src, max_rows=total_needed)
        if all_vectors.shape[0] < total_needed:
            raise RuntimeError(
                f"{vec_src} has only {all_vectors.shape[0]} rows, need {total_needed}"
            )
        queries = read_u8bin(qry_src, max_rows=num_queries)
        dataset_kind = "real-sift"
    elif allow_synthetic:
        all_vectors, queries = generate_synthetic_clustered_sift(total_needed, num_queries)
        dataset_kind = "synthetic-clustered"
    else:
        raise RuntimeError(
            f"Missing SIFT .u8bin inputs under {sift_data_dir} and --allow-synthetic not set"
        )

    inputs_dir = work_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    query_path = inputs_dir / "queries.u8bin"
    write_u8bin(query_path, queries)

    shards: list[tuple[str, Path, np.ndarray]] = []
    for idx in range(num_tenants):
        name = f"t{idx:03d}"
        start = idx * rows_per_shard
        shard_arr = all_vectors[start : start + rows_per_shard]
        shard_path = inputs_dir / f"{name}.u8bin"
        write_u8bin(shard_path, shard_arr)
        shards.append((name, shard_path, shard_arr))

    return dataset_kind, shards, query_path, queries


def compute_exact_topk_distances(vectors: np.ndarray, queries: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """Return exact sorted squared-L2 Top-K distances of shape (Q, k) as float32."""
    v = vectors.astype(np.float32)
    q = queries.astype(np.float32)
    v_norm = np.sum(v * v, axis=1)[None, :]
    q_norm = np.sum(q * q, axis=1)[:, None]
    dists = np.maximum(0.0, q_norm + v_norm - 2.0 * (q @ v.T))
    part = np.partition(dists, kth=min(k - 1, dists.shape[1] - 1), axis=1)[:, :k]
    return np.sort(part, axis=1).astype(np.float32)


def compute_recall_from_accuracy_csv(
    csv_path: Path,
    truth_by_tenant: dict[str, np.ndarray],
    *,
    k: int = TOP_K,
    dist_eps: float = 1e-3,
) -> dict[str, float]:
    by_tenant_query: dict[tuple[str, int], list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            tname = row["tenant"]
            if tname not in truth_by_tenant:
                continue
            qid = int(row["query"])
            by_tenant_query.setdefault((tname, qid), []).append(float(row["distance"]))

    per_tenant: dict[str, float] = {}
    for tname, truth_dists in truth_by_tenant.items():
        nq = truth_dists.shape[0]
        hits = 0
        for qid in range(nq):
            got = by_tenant_query.get((tname, qid), [])[:k]
            kth_truth = float(truth_dists[qid, k - 1]) + dist_eps
            hits += sum(1 for d in got if d <= kth_truth)
        per_tenant[tname] = hits / float(nq * k)
    return per_tenant


def parse_tenantperf_query_output(path: Path) -> dict[str, Any]:
    """Parse the `# measured` section of a `tenantperf query` output file."""
    in_measured = False
    queries: dict[str, dict[str, float | int]] = {}
    cache: dict[str, dict[str, float | int]] = {}
    node: dict[str, int | bool] | None = None
    prefill_seconds = 0.0

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# prefill_seconds,"):
            prefill_seconds = float(line.split(",", 1)[1])
            continue
        if line == "# warmup":
            in_measured = False
            continue
        if line == "# measured":
            in_measured = True
            continue
        if line.startswith("#") or not in_measured:
            continue

        parts = line.split(",")
        tag = parts[0]
        if tag == "query" and len(parts) == 13:
            name = parts[1]
            queries[name] = {
                "threads": int(parts[2]),
                "seconds": float(parts[3]),
                "completed": int(parts[4]),
                "errors": int(parts[5]),
                "qps": float(parts[6]),
                "p50_ms": float(parts[7]),
                "p95_ms": float(parts[8]),
                "p99_ms": float(parts[9]),
                "elapsed_s": float(parts[10]),
                "cpu_cores": float(parts[11]),
                "peak_rss_kib": int(parts[12]),
            }
        elif tag == "node" and len(parts) == 7:
            node = {
                "resident_tenants": int(parts[1]),
                "max_resident_tenants": int(parts[2]),
                "resident_bytes": int(parts[3]),
                "max_resident_bytes": int(parts[4]),
                "over_byte_target": int(parts[5]),
                "failed": parts[6] not in ("0", "false", "False"),
            }
        elif tag == "cache" and len(parts) == 9:
            cache[parts[1]] = {
                "hits": int(parts[2]),
                "misses": int(parts[3]),
                "loads": int(parts[4]),
                "evictions": int(parts[5]),
                "snapshot_bytes": int(parts[6]),
                "last_load_ms": float(parts[7]),
                "last_eviction_ms": float(parts[8]),
            }

    if "all" not in queries:
        raise ValueError(f"Missing measured 'query,all,...' row in {path}")
    return {
        "prefill_seconds": prefill_seconds,
        "queries": queries,
        "node": node,
        "cache": cache,
    }


def parse_tenantperf_insert_output(path: Path) -> dict[str, Any]:
    """Parse a `tenantperf insert-many` CSV output file."""
    summary: dict[str, Any] | None = None
    tenants: dict[str, dict[str, int | float]] = {}
    cache: dict[str, dict[str, int | float]] = {}
    node: dict[str, int | bool] | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        tag = p[0]
        if tag == "insert_summary" and len(p) >= 50:
            summary = {
                "mode": p[1],
                "persist_mode": p[2],
                "mix": p[3],
                "num_tenants": int(p[4]),
                "slots": int(p[5]),
                "writers": int(p[6]),
                "readers": int(p[7]),
                "batch_rows": int(p[8]),
                "ops_per_tenant": int(p[9]),
                "completed_ops": int(p[10]),
                "inserted_vectors": int(p[11]),
                "insert_errors": int(p[12]),
                "capacity_timeouts": int(p[13]),
                "vid_verified": int(p[14]),
                "post_reopen_errors": int(p[15]),
                "open_ms": float(p[16]),
                "insert_wall_s": float(p[17]),
                "drain_ms": float(p[18]),
                "insert_vec_per_s": float(p[19]),
                "insert_ops_per_s": float(p[20]),
                "insert_p50_ms": float(p[21]),
                "insert_p95_ms": float(p[22]),
                "insert_p99_ms": float(p[23]),
                "checkpoint_ms": float(p[24]),
                "close_ms": float(p[25]),
                "reopen_ms": float(p[26]),
                "read_count": int(p[27]),
                "read_errors": int(p[28]),
                "read_qps": float(p[29]),
                "read_p50_ms": float(p[30]),
                "read_p95_ms": float(p[31]),
                "read_p99_ms": float(p[32]),
                "ckpt_read_count": int(p[33]),
                "ckpt_read_errors": int(p[34]),
                "ckpt_read_p95_ms": float(p[35]),
                "ckpt_read_p99_ms": float(p[36]),
                "rss_open_kib": int(p[37]),
                "threads_open": int(p[38]),
                "rss_post_insert_kib": int(p[39]),
                "threads_post_insert": int(p[40]),
                "rss_post_ckpt_kib": int(p[41]),
                "threads_post_ckpt": int(p[42]),
                "rss_post_reopen_kib": int(p[43]),
                "threads_post_reopen": int(p[44]),
                "peak_rss_kib": int(p[45]),
            }
        elif tag == "tenant_insert" and len(p) >= 9:
            tenants[p[1]] = {
                "initial": int(p[2]),
                "inserted": int(p[3]),
                "errors": int(p[4]),
                "timeouts": int(p[5]),
                "p50_ms": float(p[6]),
                "p95_ms": float(p[7]),
                "p99_ms": float(p[8]),
            }
        elif tag == "node" and len(p) == 7:
            node = {
                "resident_tenants": int(p[1]),
                "max_resident_tenants": int(p[2]),
                "resident_bytes": int(p[3]),
                "max_resident_bytes": int(p[4]),
                "over_byte_target": int(p[5]),
                "failed": p[6] not in ("0", "false", "False"),
            }
        elif tag == "cache" and len(p) == 9:
            cache[p[1]] = {
                "hits": int(p[2]),
                "misses": int(p[3]),
                "loads": int(p[4]),
                "evictions": int(p[5]),
                "snapshot_bytes": int(p[6]),
                "last_load_ms": float(p[7]),
                "last_eviction_ms": float(p[8]),
            }

    if summary is None:
        raise ValueError(f"Missing 'insert_summary,...' row in {path}")
    return {"summary": summary, "tenants": tenants, "node": node, "cache": cache}


def write_tenant_ini(path: Path, build_threads: int = 4) -> None:
    path.write_text(
        f"[SelectHead]\n"
        f"NumberOfThreads={build_threads}\n"
        f"Ratio=0.10\n\n"
        f"[BuildHead]\n"
        f"NumberOfThreads={build_threads}\n\n"
        f"[BuildSSDIndex]\n"
        f"NumberOfThreads={build_threads}\n"
        f"PostingPageLimit=12\n"
        f"SearchPostingPageLimit=12\n"
        f"InternalResultNum=64\n"
        f"SearchInternalResultNum=64\n"
        f"MaxCheck=4096\n",
        encoding="utf-8",
    )


def build_tenantperf_in_dir(source_dir: Path, build_dir: Path, out_bin_dir: Path) -> Path:
    out_bin_dir.mkdir(parents=True, exist_ok=True)
    prefix_args: list[str] = []
    local_deps = Path.home() / ".local/sptag-deps/usr"
    if local_deps.is_dir():
        prefix_args.append(f"-DCMAKE_PREFIX_PATH={local_deps}")
    jobs = min(16, os.cpu_count() or 4)
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source_dir),
            "-B",
            str(build_dir),
            *prefix_args,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={out_bin_dir}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={out_bin_dir}",
            "-DFOLLY=OFF",
            "-DTBB=ON",
            "-DSPDK=OFF",
            "-DMULTITENANT=ON",
            "-DTIKV=OFF",
            "-DGPU=OFF",
            "-DRABITQ=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "tenantperf", "-j", str(jobs)],
        check=True,
    )
    binary = out_bin_dir / "tenantperf"
    if not binary.is_file():
        raise RuntimeError(f"Expected tenantperf binary at {binary}")
    return binary


def run_trial(
    tenantperf_bin: Path,
    trial_dir: Path,
    shards: list[tuple[str, Path, np.ndarray]],
    query_path: Path,
    queries: np.ndarray,
    truth_by_tenant: dict[str, np.ndarray],
    *,
    initial_vectors: int,
    insert_batch_rows: int,
    insert_ops_per_tenant: int,
    lru_slots: int,
    threads: int,
    warmup_seconds: float,
    measure_seconds: float,
    cache_mib: int,
    storage: str,
) -> dict[str, Any]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    ini_path = trial_dir / "tenant_profile.ini"
    write_tenant_ini(ini_path, build_threads=min(8, os.cpu_count() or 4))

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["TENANT_PERF_CONFIG"] = str(ini_path)
    env["TENANT_PERF_CACHE_MIB"] = str(cache_mib)
    env["SPTAG_POSTING_STORAGE"] = storage
    local_lib = Path.home() / ".local/sptag-deps/usr/lib/x86_64-linux-gnu"
    ld_parts = [str(tenantperf_bin.parent)]
    if local_lib.is_dir():
        ld_parts.append(str(local_lib))
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    manifest_path = trial_dir / "manifest.txt"
    manifest_lines = [f"{name} {path} {initial_vectors}" for name, path, _ in shards]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    legacy_manifest_path = trial_dir / "manifest_legacy.txt"
    legacy_manifest_path.write_text(f"{shards[0][0]} {shards[0][1]} {initial_vectors}\n", encoding="utf-8")
    names = [name for name, _, _ in shards]
    shard_by_name = {name: arr for name, _, arr in shards}
    num_tenants = len(names)

    try:
        # 1. Build multi-tenant node on initial_vectors per shard.
        mt_root = trial_dir / "mt_node"
        t0 = time.monotonic()
        subprocess.run(
            [str(tenantperf_bin), "build-many", str(mt_root), str(manifest_path)],
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        mt_build_seconds = time.monotonic() - t0

        # 2. Build single-tenant legacy reference on shard 0.
        legacy_root = trial_dir / "legacy_node"
        subprocess.run(
            [
                str(tenantperf_bin),
                "build",
                "legacy",
                str(legacy_root),
                str(shards[0][1]),
                str(initial_vectors),
                names[0],
            ],
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        sample_names = sorted(truth_by_tenant.keys())

        # 3. Exact Top-5 recall in all-resident mode vs constrained-LRU mode.
        acc_res_csv = trial_dir / "accuracy_resident.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "accuracy",
                "tenant",
                str(mt_root),
                str(query_path),
                str(acc_res_csv),
                str(num_tenants),
                *sample_names,
            ],
            env=env,
            check=True,
        )
        res_recalls = compute_recall_from_accuracy_csv(acc_res_csv, truth_by_tenant)

        # Pass ALL tenant names under lru_slots so accuracy traverses full LRU eviction & reload.
        acc_lru_csv = trial_dir / "accuracy_lru.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "accuracy",
                "tenant",
                str(mt_root),
                str(query_path),
                str(acc_lru_csv),
                str(lru_slots),
                *names,
            ],
            env=env,
            check=True,
        )
        lru_recalls = compute_recall_from_accuracy_csv(acc_lru_csv, truth_by_tenant)

        # 4. Query latency/throughput/RSS: legacy, multi-tenant all-resident, and LRU churn (hot + uniform).
        legacy_q_csv = trial_dir / "query_legacy.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "query",
                "legacy",
                str(legacy_root),
                str(query_path),
                str(legacy_q_csv),
                "1",
                str(threads),
                f"{measure_seconds:.2f}",
                f"{warmup_seconds:.2f}",
                "uniform",
                names[0],
            ],
            env=env,
            check=True,
        )
        legacy_stats = parse_tenantperf_query_output(legacy_q_csv)

        res_q_csv = trial_dir / "query_resident_uniform.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "query",
                "tenant",
                str(mt_root),
                str(query_path),
                str(res_q_csv),
                str(num_tenants),
                str(threads),
                f"{measure_seconds:.2f}",
                f"{warmup_seconds:.2f}",
                "uniform",
                *names,
            ],
            env=env,
            check=True,
        )
        res_stats = parse_tenantperf_query_output(res_q_csv)

        lru_hot_csv = trial_dir / "query_lru_hot.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "query",
                "tenant",
                str(mt_root),
                str(query_path),
                str(lru_hot_csv),
                str(lru_slots),
                str(threads),
                f"{measure_seconds:.2f}",
                f"{warmup_seconds:.2f}",
                "hot",
                *names,
            ],
            env=env,
            check=True,
        )
        lru_hot_stats = parse_tenantperf_query_output(lru_hot_csv)

        lru_uni_csv = trial_dir / "query_lru_uniform.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "query",
                "tenant",
                str(mt_root),
                str(query_path),
                str(lru_uni_csv),
                str(lru_slots),
                str(threads),
                f"{measure_seconds:.2f}",
                f"{warmup_seconds:.2f}",
                "uniform",
                *names,
            ],
            env=env,
            check=True,
        )
        lru_uni_stats = parse_tenantperf_query_output(lru_uni_csv)

        # 5. Dynamic Insert benchmark & durability gate (legacy, all-resident, constrained-LRU dirty eviction, and crash+WAL replay).
        mt_insert_lru_root = trial_dir / "mt_insert_lru_node"
        mt_insert_crash_root = trial_dir / "mt_insert_crash_node"
        shutil.copytree(mt_root, mt_insert_lru_root)
        shutil.copytree(mt_root, mt_insert_crash_root)

        insert_readers = max(1, min(2, threads // 2))
        legacy_ins_csv = trial_dir / "insert_legacy.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "insert-many",
                "legacy",
                str(legacy_root),
                str(legacy_manifest_path),
                str(query_path),
                str(legacy_ins_csv),
                "1",
                str(threads),
                str(insert_readers),
                str(insert_batch_rows),
                str(insert_ops_per_tenant),
                "uniform",
                "checkpoint",
            ],
            env=env,
            check=True,
        )
        legacy_ins = parse_tenantperf_insert_output(legacy_ins_csv)

        res_ins_csv = trial_dir / "insert_resident.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "insert-many",
                "tenant",
                str(mt_root),
                str(manifest_path),
                str(query_path),
                str(res_ins_csv),
                str(num_tenants),
                str(threads),
                str(insert_readers),
                str(insert_batch_rows),
                str(insert_ops_per_tenant),
                "uniform",
                "checkpoint",
            ],
            env=env,
            check=True,
        )
        res_ins = parse_tenantperf_insert_output(res_ins_csv)

        post_res_truth = {
            tname: compute_exact_topk_distances(
                shard_by_name[tname][: initial_vectors + int(res_ins["tenants"][tname]["inserted"])],
                queries,
                k=TOP_K,
            )
            for tname in sample_names
        }
        acc_post_res_csv = trial_dir / "accuracy_post_insert_resident.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "accuracy",
                "tenant",
                str(mt_root),
                str(query_path),
                str(acc_post_res_csv),
                str(num_tenants),
                *sample_names,
            ],
            env=env,
            check=True,
        )
        post_res_recalls = compute_recall_from_accuracy_csv(acc_post_res_csv, post_res_truth)

        lru_ins_csv = trial_dir / "insert_lru_hot.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "insert-many",
                "tenant",
                str(mt_insert_lru_root),
                str(manifest_path),
                str(query_path),
                str(lru_ins_csv),
                str(lru_slots),
                str(threads),
                str(insert_readers),
                str(insert_batch_rows),
                str(insert_ops_per_tenant),
                "hot",
                "checkpoint",
            ],
            env=env,
            check=True,
        )
        lru_ins = parse_tenantperf_insert_output(lru_ins_csv)

        post_lru_truth = {
            tname: compute_exact_topk_distances(
                shard_by_name[tname][: initial_vectors + int(lru_ins["tenants"][tname]["inserted"])],
                queries,
                k=TOP_K,
            )
            for tname in sample_names
        }
        acc_post_lru_csv = trial_dir / "accuracy_post_insert_lru.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "accuracy",
                "tenant",
                str(mt_insert_lru_root),
                str(query_path),
                str(acc_post_lru_csv),
                str(lru_slots),
                *names,
            ],
            env=env,
            check=True,
        )
        post_lru_recalls = compute_recall_from_accuracy_csv(acc_post_lru_csv, post_lru_truth)

        crash_ops = max(2, insert_ops_per_tenant // 4)
        crash_ins_csv = trial_dir / "insert_crash_lru.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "insert-many",
                "tenant",
                str(mt_insert_crash_root),
                str(manifest_path),
                str(query_path),
                str(crash_ins_csv),
                str(lru_slots),
                str(threads),
                str(insert_readers),
                str(insert_batch_rows),
                str(crash_ops),
                "uniform",
                "crash-recover",
            ],
            env=env,
            check=True,
        )
        crash_ins = parse_tenantperf_insert_output(crash_ins_csv)

        post_crash_truth = {
            tname: compute_exact_topk_distances(
                shard_by_name[tname][: initial_vectors + int(crash_ins["tenants"][tname]["inserted"])],
                queries,
                k=TOP_K,
            )
            for tname in sample_names
        }
        acc_post_crash_csv = trial_dir / "accuracy_post_insert_crash.csv"
        subprocess.run(
            [
                str(tenantperf_bin),
                "accuracy",
                "tenant",
                str(mt_insert_crash_root),
                str(query_path),
                str(acc_post_crash_csv),
                str(lru_slots),
                *sample_names,
            ],
            env=env,
            check=True,
        )
        post_crash_recalls = compute_recall_from_accuracy_csv(acc_post_crash_csv, post_crash_truth)

        res_recall_mean = float(np.mean(list(res_recalls.values())))
        lru_recall_mean = float(np.mean(list(lru_recalls.values())))
        post_res_recall_mean = float(np.mean(list(post_res_recalls.values())))
        post_lru_recall_mean = float(np.mean(list(post_lru_recalls.values())))
        post_crash_recall_mean = float(np.mean(list(post_crash_recalls.values())))

        res_all = res_stats["queries"]["all"]
        leg_all = legacy_stats["queries"]["all"]
        hot_all = lru_hot_stats["queries"]["all"]
        uni_all = lru_uni_stats["queries"]["all"]

        leg_ins_s = legacy_ins["summary"]
        res_ins_s = res_ins["summary"]
        lru_ins_s = lru_ins["summary"]
        crash_ins_s = crash_ins["summary"]

        res_node = res_stats["node"] or {}
        hot_node = lru_hot_stats["node"] or {}
        uni_node = lru_uni_stats["node"] or {}
        res_ins_node = res_ins["node"] or {}
        lru_ins_node = lru_ins["node"] or {}
        crash_ins_node = crash_ins["node"] or {}

        hot_t0_cache = lru_hot_stats["cache"].get(names[0], {})
        hot_t0_hits = int(hot_t0_cache.get("hits", 0))
        hot_t0_misses = int(hot_t0_cache.get("misses", 0))
        hot_t0_hit_rate = hot_t0_hits / float(max(1, hot_t0_hits + hot_t0_misses))

        all_lru_cache_rows = list(lru_hot_stats["cache"].values()) + list(lru_uni_stats["cache"].values())
        total_lru_loads = sum(int(r.get("loads", 0)) for r in all_lru_cache_rows)
        total_lru_evictions = sum(int(r.get("evictions", 0)) for r in all_lru_cache_rows)
        max_load_ms = max((float(r.get("last_load_ms", 0.0)) for r in all_lru_cache_rows), default=0.0)
        max_evict_ms = max((float(r.get("last_eviction_ms", 0.0)) for r in all_lru_cache_rows), default=0.0)

        insert_lru_evictions = sum(int(r.get("evictions", 0)) for r in lru_ins["cache"].values())
        insert_reopen_thread_excess = max(
            0, int(res_ins_s["threads_post_reopen"]) - int(res_ins_s["threads_open"]) - 2
        )
        insert_vid_verified = int(
            int(leg_ins_s["vid_verified"]) == 1
            and int(res_ins_s["vid_verified"]) == 1
            and int(lru_ins_s["vid_verified"]) == 1
            and int(crash_ins_s["vid_verified"]) == 1
        )
        insert_errors = (
            int(leg_ins_s["insert_errors"])
            + int(res_ins_s["insert_errors"])
            + int(lru_ins_s["insert_errors"])
            + int(crash_ins_s["insert_errors"])
            + int(leg_ins_s["post_reopen_errors"])
            + int(res_ins_s["post_reopen_errors"])
            + int(lru_ins_s["post_reopen_errors"])
            + int(crash_ins_s["post_reopen_errors"])
            + int(leg_ins_s["read_errors"])
            + int(res_ins_s["read_errors"])
            + int(lru_ins_s["read_errors"])
            + int(crash_ins_s["read_errors"])
            + int(leg_ins_s["ckpt_read_errors"])
            + int(res_ins_s["ckpt_read_errors"])
            + int(lru_ins_s["ckpt_read_errors"])
        )

        lru_slot_excess = max(
            0,
            int(hot_node.get("resident_tenants", 0)) - lru_slots,
            int(uni_node.get("resident_tenants", 0)) - lru_slots,
            int(lru_ins_node.get("resident_tenants", 0)) - lru_slots,
            int(crash_ins_node.get("resident_tenants", 0)) - lru_slots,
        )
        total_errors = (
            int(res_all["errors"])
            + int(hot_all["errors"])
            + int(uni_all["errors"])
            + int(leg_all["errors"])
            + insert_errors
        )
        failed_nodes = (
            int(bool(res_node.get("failed")))
            + int(bool(hot_node.get("failed")))
            + int(bool(uni_node.get("failed")))
            + int(bool(res_ins_node.get("failed")))
            + int(bool(lru_ins_node.get("failed")))
            + int(bool(crash_ins_node.get("failed")))
        )
        over_byte_target = (
            int(res_node.get("over_byte_target", 0))
            + int(hot_node.get("over_byte_target", 0))
            + int(uni_node.get("over_byte_target", 0))
            + int(res_ins_node.get("over_byte_target", 0))
            + int(lru_ins_node.get("over_byte_target", 0))
            + int(crash_ins_node.get("over_byte_target", 0))
        )
        query_peak_rss_mib = max(
            int(res_all["peak_rss_kib"]),
            int(hot_all["peak_rss_kib"]),
            int(uni_all["peak_rss_kib"]),
        ) / 1024.0
        insert_peak_rss_mib = max(
            int(res_ins_s["peak_rss_kib"]),
            int(lru_ins_s["peak_rss_kib"]),
            int(crash_ins_s["peak_rss_kib"]),
        ) / 1024.0

        return {
            "mt_build_seconds": round(mt_build_seconds, 3),
            "total_errors": total_errors,
            "insert_errors": insert_errors,
            "insert_vid_verified": insert_vid_verified,
            "failed_nodes": failed_nodes,
            "over_byte_target": over_byte_target,
            "lru_slot_excess": lru_slot_excess,
            "resident_recall_at_5": round(res_recall_mean, 5),
            "lru_recall_at_5": round(lru_recall_mean, 5),
            "lru_vs_resident_recall_abs_diff": round(abs(lru_recall_mean - res_recall_mean), 6),
            "legacy_qps": round(float(leg_all["qps"]), 2),
            "legacy_p95_ms": round(float(leg_all["p95_ms"]), 3),
            "resident_qps": round(float(res_all["qps"]), 2),
            "resident_p50_ms": round(float(res_all["p50_ms"]), 3),
            "resident_p95_ms": round(float(res_all["p95_ms"]), 3),
            "resident_p99_ms": round(float(res_all["p99_ms"]), 3),
            "resident_vs_legacy_qps_ratio": round(float(res_all["qps"]) / max(1e-6, float(leg_all["qps"])), 4),
            "resident_vs_legacy_p95_ratio": round(float(res_all["p95_ms"]) / max(1e-6, float(leg_all["p95_ms"])), 4),
            "lru_hot_qps": round(float(hot_all["qps"]), 2),
            "lru_hot_p95_ms": round(float(hot_all["p95_ms"]), 3),
            "lru_hot_p99_ms": round(float(hot_all["p99_ms"]), 3),
            "lru_hot_t0_hit_rate": round(hot_t0_hit_rate, 4),
            "lru_uniform_qps": round(float(uni_all["qps"]), 2),
            "lru_uniform_p95_ms": round(float(uni_all["p95_ms"]), 3),
            "lru_total_loads": total_lru_loads,
            "lru_total_evictions": total_lru_evictions,
            "lru_max_load_ms": round(max_load_ms, 3),
            "lru_max_eviction_ms": round(max_evict_ms, 3),
            "peak_rss_mib": round(query_peak_rss_mib, 2),
            "legacy_insert_vec_per_s": round(float(leg_ins_s["insert_vec_per_s"]), 2),
            "legacy_insert_p95_ms": round(float(leg_ins_s["insert_p95_ms"]), 3),
            "insert_resident_vec_per_s": round(float(res_ins_s["insert_vec_per_s"]), 2),
            "insert_resident_p50_ms": round(float(res_ins_s["insert_p50_ms"]), 3),
            "insert_resident_p95_ms": round(float(res_ins_s["insert_p95_ms"]), 3),
            "insert_resident_p99_ms": round(float(res_ins_s["insert_p99_ms"]), 3),
            "insert_resident_checkpoint_ms": round(float(res_ins_s["checkpoint_ms"]), 3),
            "insert_resident_vs_legacy_vec_ratio": round(
                float(res_ins_s["insert_vec_per_s"]) / max(1e-6, float(leg_ins_s["insert_vec_per_s"])), 4
            ),
            "insert_resident_recall_at_5": round(post_res_recall_mean, 5),
            "insert_reopen_thread_excess": insert_reopen_thread_excess,
            "insert_lru_hot_vec_per_s": round(float(lru_ins_s["insert_vec_per_s"]), 2),
            "insert_lru_hot_p95_ms": round(float(lru_ins_s["insert_p95_ms"]), 3),
            "insert_lru_evictions": insert_lru_evictions,
            "insert_lru_recall_at_5": round(post_lru_recall_mean, 5),
            "insert_crash_recovery_ms": round(float(crash_ins_s["reopen_ms"]), 3),
            "insert_crash_recall_at_5": round(post_crash_recall_mean, 5),
            "insert_peak_rss_mib": round(insert_peak_rss_mib, 2),
        }
    finally:
        for d in (
            trial_dir / "mt_node",
            trial_dir / "legacy_node",
            trial_dir / "mt_insert_lru_node",
            trial_dir / "mt_insert_crash_node",
        ):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


def resolve_optional_base_binary(
    repo_root: Path, work_dir: Path, base_tenantperf: Path | None, base_ref: str | None
) -> tuple[Path | None, str]:
    if base_tenantperf and base_tenantperf.is_file():
        return base_tenantperf.resolve(), "explicit-binary"

    ref = base_ref or os.environ.get("SPTAG_MT_BASE_REF", "").strip()
    if not ref:
        return None, "not-requested"

    probe = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{ref}:CMakeLists.txt"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or "option(MULTITENANT" not in (probe.stdout or ""):
        return None, f"skipped-base-without-multitenant({ref})"

    wt_dir = work_dir / "base-wt"
    if wt_dir.exists():
        subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt_dir)], check=False)
        shutil.rmtree(wt_dir, ignore_errors=True)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    subprocess.run(
        ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt_dir), ref],
        env=env,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(wt_dir), "submodule", "update", "--init", "ThirdParty/zstd"],
        env=env,
        check=True,
    )
    # Compile the standalone benchmark harness identically against both revisions when
    # base predates the `insert-many` subcommand in Test/tenant_perf.cpp.
    base_harness = wt_dir / "Test" / "tenant_perf.cpp"
    cand_harness = repo_root / "Test" / "tenant_perf.cpp"
    if cand_harness.is_file() and (
        not base_harness.is_file() or '"insert-many"' not in base_harness.read_text(encoding="utf-8")
    ):
        shutil.copy2(cand_harness, base_harness)
    base_bin = build_tenantperf_in_dir(wt_dir, work_dir / "build-base", work_dir / "bin-base")
    return base_bin, f"git-ref({ref})"


def compute_ab_metrics(candidate: dict[str, Any], base: dict[str, Any] | None, ab_mode: str) -> dict[str, Any]:
    if base is None:
        return {
            "ab_mode": ab_mode,
            "ab_compared": False,
            "ab_resident_recall_delta": 0.0,
            "ab_lru_recall_delta": 0.0,
            "ab_resident_qps_ratio": 1.0,
            "ab_resident_p95_ratio": 1.0,
            "ab_lru_hot_qps_ratio": 1.0,
            "ab_lru_hot_p95_ratio": 1.0,
            "ab_peak_rss_ratio": 1.0,
            "ab_insert_recall_delta": 0.0,
            "ab_insert_resident_vec_ratio": 1.0,
            "ab_insert_resident_p95_ratio": 1.0,
            "ab_insert_lru_hot_vec_ratio": 1.0,
        }
    return {
        "ab_mode": ab_mode,
        "ab_compared": True,
        "ab_resident_recall_delta": round(candidate["resident_recall_at_5"] - base["resident_recall_at_5"], 5),
        "ab_lru_recall_delta": round(candidate["lru_recall_at_5"] - base["lru_recall_at_5"], 5),
        "ab_resident_qps_ratio": round(candidate["resident_qps"] / max(1e-6, base["resident_qps"]), 4),
        "ab_resident_p95_ratio": round(candidate["resident_p95_ms"] / max(1e-6, base["resident_p95_ms"]), 4),
        "ab_lru_hot_qps_ratio": round(candidate["lru_hot_qps"] / max(1e-6, base["lru_hot_qps"]), 4),
        "ab_lru_hot_p95_ratio": round(candidate["lru_hot_p95_ms"] / max(1e-6, base["lru_hot_p95_ms"]), 4),
        "ab_peak_rss_ratio": round(candidate["peak_rss_mib"] / max(1e-6, base["peak_rss_mib"]), 4),
        "ab_insert_recall_delta": round(
            candidate["insert_resident_recall_at_5"] - base["insert_resident_recall_at_5"], 5
        ),
        "ab_insert_resident_vec_ratio": round(
            candidate["insert_resident_vec_per_s"] / max(1e-6, base["insert_resident_vec_per_s"]), 4
        ),
        "ab_insert_resident_p95_ratio": round(
            candidate["insert_resident_p95_ms"] / max(1e-6, base["insert_resident_p95_ms"]), 4
        ),
        "ab_insert_lru_hot_vec_ratio": round(
            candidate["insert_lru_hot_vec_per_s"] / max(1e-6, base["insert_lru_hot_vec_per_s"]), 4
        ),
    }


def max_planned_ops_per_tenant(num_tenants: int, ops_per_tenant: int) -> int:
    hot_tenants = max(1, num_tenants // 5)
    hot_ops_total = int(round(num_tenants * ops_per_tenant * 0.80))
    hot_ops_each = (hot_ops_total + hot_tenants - 1) // hot_tenants
    return max(ops_per_tenant, hot_ops_each)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--sift-data-dir", type=Path, default=None)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--tenantperf", type=Path, default=None)
    parser.add_argument("--base-tenantperf", type=Path, default=None)
    parser.add_argument("--base-ref", type=str, default=None)
    parser.add_argument("--num-tenants", type=int, default=12)
    parser.add_argument("--vectors-per-tenant", type=int, default=8192)
    parser.add_argument("--insert-batch-rows", type=int, default=16)
    parser.add_argument("--insert-ops-per-tenant", type=int, default=16)
    parser.add_argument("--lru-slots", type=int, default=4)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup-seconds", type=float, default=1.0)
    parser.add_argument("--measure-seconds", type=float, default=3.0)
    parser.add_argument("--cache-mib", type=int, default=64)
    parser.add_argument("--storage", choices=("ROCKSDBIO", "FILEIO"), default="ROCKSDBIO")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    cand_bin = args.tenantperf
    if cand_bin is None or not cand_bin.is_file():
        cand_bin = build_tenantperf_in_dir(repo_root, work_dir / "build-cand", work_dir / "bin-cand")
    cand_bin = cand_bin.resolve()

    insert_vectors_per_tenant = args.insert_batch_rows * max_planned_ops_per_tenant(
        args.num_tenants, args.insert_ops_per_tenant
    )
    dataset_kind, shards, query_path, queries = prepare_tenant_shards_and_queries(
        work_dir,
        args.sift_data_dir,
        num_tenants=args.num_tenants,
        vectors_per_tenant=args.vectors_per_tenant,
        insert_vectors_per_tenant=insert_vectors_per_tenant,
        num_queries=args.num_queries,
        allow_synthetic=args.allow_synthetic,
    )

    sample_indices = sorted({0, len(shards) // 2, len(shards) - 1})
    truth_by_tenant = {
        shards[i][0]: compute_exact_topk_distances(shards[i][2][: args.vectors_per_tenant], queries, k=TOP_K)
        for i in sample_indices
    }

    base_bin: Path | None = None
    ab_mode = "not-requested"
    try:
        base_bin, ab_mode = resolve_optional_base_binary(
            repo_root, work_dir, args.base_tenantperf, args.base_ref
        )
        base_metrics = None
        if base_bin is not None:
            base_metrics = run_trial(
                base_bin,
                work_dir / "trial-base",
                shards,
                query_path,
                queries,
                truth_by_tenant,
                initial_vectors=args.vectors_per_tenant,
                insert_batch_rows=args.insert_batch_rows,
                insert_ops_per_tenant=args.insert_ops_per_tenant,
                lru_slots=args.lru_slots,
                threads=args.threads,
                warmup_seconds=args.warmup_seconds,
                measure_seconds=args.measure_seconds,
                cache_mib=args.cache_mib,
                storage=args.storage,
            )

        cand_metrics = run_trial(
            cand_bin,
            work_dir / "trial-candidate",
            shards,
            query_path,
            queries,
            truth_by_tenant,
            initial_vectors=args.vectors_per_tenant,
            insert_batch_rows=args.insert_batch_rows,
            insert_ops_per_tenant=args.insert_ops_per_tenant,
            lru_slots=args.lru_slots,
            threads=args.threads,
            warmup_seconds=args.warmup_seconds,
            measure_seconds=args.measure_seconds,
            cache_mib=args.cache_mib,
            storage=args.storage,
        )
    finally:
        wt_dir = work_dir / "base-wt"
        if wt_dir.exists():
            subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt_dir)], check=False)
            shutil.rmtree(wt_dir, ignore_errors=True)
        shutil.rmtree(work_dir / "inputs", ignore_errors=True)

    output = {
        "dataset_kind": dataset_kind,
        "storage": args.storage,
        "num_tenants": args.num_tenants,
        "vectors_per_tenant": args.vectors_per_tenant,
        "insert_vectors_per_tenant": insert_vectors_per_tenant,
        "lru_slots": args.lru_slots,
        **cand_metrics,
        **compute_ab_metrics(cand_metrics, base_metrics, ab_mode),
    }
    if base_metrics is not None:
        output["base_trial"] = base_metrics

    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
