#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""End-to-end Mixed-Precision Int8 Head + RaBitQ 2-bit Incremental Insert CI Gate.

Builds a 256D Int8 BKT HeadIndex + RaBitQ 2-bit SSD index (`ExcludeHead=false`,
`AllowZeroReplica=true`, `Update=true`), executes 5 multi-threaded incremental
insert batches (including clustered + near-duplicate vectors) with exact Int8
forward-store reranking, and emits `metrics.json` for `sift_eval_gate.py`.
"""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np


def write_default_bin(path: Path, arr: np.ndarray) -> None:
    rows, cols = arr.shape
    with path.open("wb") as fh:
        fh.write(struct.pack("<ii", rows, cols))
        fh.write(arr.tobytes())


def generate_synthetic_256d_int8(base_n: int, ins_n: int, query_n: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    dim = 256
    total_n = base_n + ins_n
    n_clusters = max(32, total_n // 200)
    centers = rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)

    assign = rng.integers(0, n_clusters, size=total_n)
    noise = rng.normal(0.0, 0.08, size=(total_n, dim)).astype(np.float32)
    vecs = centers[assign] + noise
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    vecs_i8 = np.clip(np.round(vecs * 115.0), -127, 127).astype(np.int8)

    # Inject realistic duplicate template cluster (~1% of incremental slice) to guard against same_head spin
    dup_cnt = max(16, ins_n // 100)
    vecs_i8[base_n : base_n + dup_cnt] = vecs_i8[0]

    q_assign = rng.integers(0, n_clusters, size=query_n)
    q_vecs = centers[q_assign] + rng.normal(0.0, 0.08, size=(query_n, dim)).astype(np.float32)
    q_vecs /= np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-6)
    queries_i8 = np.clip(np.round(q_vecs * 120.0), -127, 127).astype(np.int8)

    # Build SPTAG phase-truth layout `[all_phase_ids (i32) | all_phase_dists (f32)]`
    # for both 1-batch initial build and 5-batch incremental insert!
    q_i32 = queries_i8.astype(np.int32)
    x_all = vecs_i8.astype(np.int32)
    dots_all = q_i32 @ x_all.T
    row_idx = np.arange(query_n)[:, None]

    def top10_for_prefix(end_n: int):
        sub = dots_all[:, :end_n]
        part = np.argpartition(-sub, 10, axis=1)[:, :10]
        order = np.argsort(-sub[row_idx, part], axis=1)
        ids = part[row_idx, order].astype(np.int32)
        dists = (16129.0 - sub[row_idx, ids].astype(np.float32)).astype(np.float32)
        return ids, dists

    ids0, dists0 = top10_for_prefix(base_n)
    gt_base_bytes = (
        struct.pack("<ii", 4 * query_n, 10)
        + ids0.tobytes() + ids0.tobytes()
        + dists0.tobytes() + dists0.tobytes()
    )

    return vecs_i8, queries_i8, gt_base_bytes, top10_for_prefix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sptag-test-bin", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--metrics-json", type=Path, required=True)
    ap.add_argument("--base-vectors", type=int, default=int(os.environ.get("SPTAG_MIXED_BASE", "24000")))
    ap.add_argument("--insert-vectors", type=int, default=int(os.environ.get("SPTAG_MIXED_INSERT", "6000")))
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--queries", type=int, default=200)
    args = ap.parse_args()

    bin_dir = args.sptag_test_bin.resolve().parent
    quantizer_bin = bin_dir / "quantizer"
    ssdserving_bin = bin_dir / "ssdserving"
    for b in (args.sptag_test_bin, quantizer_bin, ssdserving_bin):
        if not b.is_file():
            raise SystemExit(f"Missing required release binary: {b}")

    w = args.work_dir.resolve()
    if w.exists():
        import shutil
        shutil.rmtree(w)
    w.mkdir(parents=True, exist_ok=True)
    idx_dir = w / "idx"
    idx_dir.mkdir(parents=True, exist_ok=True)

    vecs_i8, queries_i8, gt_base_bytes, top10_for_prefix = generate_synthetic_256d_int8(
        args.base_vectors, args.insert_vectors, args.queries
    )
    per_b = args.insert_vectors // args.batches
    phase_ids, phase_dists = [], []
    for ph in range(args.batches + 1):
        pids, pdists = top10_for_prefix(args.base_vectors + ph * per_b)
        phase_ids.append(pids.tobytes())
        phase_dists.append(pdists.tobytes())
    gt_5b_bytes = (
        struct.pack("<ii", 2 * (args.batches + 1) * args.queries, 10)
        + b"".join(phase_ids)
        + b"".join(phase_dists)
    )
    center = np.round(vecs_i8[: args.base_vectors].astype(np.float32).mean(axis=0)).astype(np.int16)
    centered_i8 = np.clip(vecs_i8.astype(np.int16) - center, -128, 127).astype(np.int8)

    raw_all_p = w / "raw_all.i8bin"
    cen_base_p = w / "centered_base.i8bin"
    cen_all_p = w / "centered_all.i8bin"
    q_i8_p = w / "queries_raw.i8bin"
    q_f32_p = w / "queries_unit.fbin"
    gt_base_p = w / "truth_base_k10.bin"
    gt_5b_p = w / "truth_5b_k10.bin"
    b2_base_p = w / "b2_base.u8bin"
    model_p = w / "rabitq_b2_model.bin"

    write_default_bin(raw_all_p, vecs_i8)
    write_default_bin(cen_base_p, centered_i8[: args.base_vectors])
    write_default_bin(cen_all_p, centered_i8)
    write_default_bin(q_i8_p, queries_i8)
    write_default_bin(q_f32_p, (queries_i8.astype(np.float32) / np.float32(127.0)))
    gt_base_p.write_bytes(gt_base_bytes)
    gt_5b_p.write_bytes(gt_5b_bytes)

    threads = min(16, os.cpu_count() or 4)
    subprocess.run([
        str(quantizer_bin),
        "-d", "256", "-v", "Int8", "-f", "DEFAULT", "-t", str(threads),
        "-i", str(cen_base_p),
        "-o", str(b2_base_p),
        "-q", "RaBitQ", "--bits", "2", "--dist", "InnerProduct",
        "--train-samples", str(args.base_vectors),
        "-oq", str(model_p),
    ], check=True)

    head_ini = w / "head_int8.ini"
    head_ini.write_text(f"""[Base]
ValueType=Int8
DistCalcMethod=InnerProduct
IndexAlgoType=BKT
Dim=256
VectorPath={cen_base_p}
VectorType=DEFAULT
IndexDirectory={idx_dir}

[SelectHead]
isExecute=true
SelectHeadType=BKT
ParallelBKTBuild=true
Ratio=0.2
NumberOfThreads={threads}

[BuildHead]
isExecute=true
NeighborhoodSize=32
TPTNumber=4
RefineIterations=2
GraphNeighborhoodScale=1
GraphCEFScale=1
CEF=200
MaxCheckForRefineGraph=1024
MaxCheck=1024
NumberOfThreads={threads}

[BuildSSDIndex]
isExecute=false
BuildSsdIndex=false
""", encoding="utf-8")
    subprocess.run([str(ssdserving_bin), str(head_ini)], check=True)

    build_ini = w / "build_ssd.ini"
    build_json = w / "build_ssd.json"
    build_ini.write_text(f"""[Benchmark]
VectorPath={b2_base_p}
QueryPath={q_f32_p}
TruthPath={gt_base_p}
ForwardVectorPath={raw_all_p}
RawQueryPath={q_i8_p}
ForwardValueType=Int8
RerankDistMethod=InnerProduct
QuantizerFilePath={model_p}
IndexPath={idx_dir}
ValueType=Float
Dimension=256
BaseVectorCount={args.base_vectors}
InsertVectorCount=0
DeleteVectorCount=0
BatchNum=1
TopK=10
SearchK=120
NumBuildThreads={threads}
NumSearchThreads={min(8, threads)}
NumInsertThreads={min(8, threads)}
NumQueries={args.queries}
DistMethod=InnerProduct
Rebuild=false
RebuildSSDOnly=true
Layers=1

[BuildHead]
NeighborhoodSize=32
MaxCheck=2048

[BuildSSDIndex]
Storage=FILEIO
NumberOfThreads={threads}
ReplicaCount=8
PostingPageLimit=4
SearchPostingPageLimit=4
BufferLength=4
PostingVectorLimit=1
ExcludeHead=false
AllowZeroReplica=true
AssignVectorPath={cen_base_p}
RNGBackfill=false
InternalResultNum=128
SearchInternalResultNum=128
SpdkBatchSize=128
EnableADC=true
AppendThreadNum={min(8, threads)}
MaxCheck=2048
MaxSizeGB=4
StartFileSizeGB=1
GrowthFileSizeGB=1
ShareDB=true
DisableCheckpoint=true
""", encoding="utf-8")

    env = os.environ.copy()
    env["BENCHMARK_CONFIG"] = str(build_ini)
    env["BENCHMARK_OUTPUT"] = str(build_json)
    subprocess.run([str(args.sptag_test_bin), "--run_test=SPFreshTest/BenchmarkFromConfig"], env=env, check=True)

    ins_ini = w / "insert_5b.ini"
    ins_json = w / "insert_5b.json"
    ins_log = w / "insert_5b.log"
    ins_ini.write_text(f"""[Benchmark]
VectorPath={cen_all_p}
QueryPath={q_f32_p}
TruthPath={gt_5b_p}
ForwardVectorPath={raw_all_p}
RawQueryPath={q_i8_p}
ForwardValueType=Int8
RerankDistMethod=InnerProduct
QuantizerFilePath={model_p}
IndexPath={idx_dir}
ValueType=Float
Dimension=256
BaseVectorCount={args.base_vectors}
InsertVectorCount={args.insert_vectors}
DeleteVectorCount=0
BatchNum={args.batches}
TopK=10
SearchK=120
NumBuildThreads={threads}
NumSearchThreads={min(8, threads)}
NumInsertThreads={min(8, threads)}
NumQueries={args.queries}
DistMethod=InnerProduct
Rebuild=false
Layers=1

[BuildHead]
NeighborhoodSize=32
MaxCheck=2048

[BuildSSDIndex]
Storage=FILEIO
NumberOfThreads={threads}
ReplicaCount=8
PostingPageLimit=4
SearchPostingPageLimit=4
BufferLength=4
PostingVectorLimit=1
ExcludeHead=false
AllowZeroReplica=true
InternalResultNum=128
SearchInternalResultNum=128
SpdkBatchSize=128
EnableADC=true
AppendThreadNum={min(8, threads)}
InsertThreadNum={min(8, threads)}
MaxCheck=2048
MaxSizeGB=4
StartFileSizeGB=1
GrowthFileSizeGB=1
ShareDB=true
DisableCheckpoint=true
""", encoding="utf-8")

    env["BENCHMARK_CONFIG"] = str(ins_ini)
    env["BENCHMARK_OUTPUT"] = str(ins_json)
    env["BENCHMARK_INPLACE_BATCHES"] = "1"
    with ins_log.open("w", encoding="utf-8") as lf:
        subprocess.run([str(args.sptag_test_bin), "--run_test=SPFreshTest/BenchmarkFromConfig"], env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

    b_out = json.loads(build_json.read_text(encoding="utf-8"))
    init_recall = float(b_out["results"]["benchmark0b_query_before_insert_round2"]["recall"]["recallAtK"])

    i_out = json.loads(ins_json.read_text(encoding="utf-8"))
    b_map = i_out["results"]["benchmark1_insert"]
    final_b = b_map[f"batch_{args.batches}"]
    final_r2_key = next(k for k in final_b if k.endswith("_round2"))
    final_recall = float(final_b[final_r2_key]["recall"]["recallAtK"])
    per_batch_vecs = args.insert_vectors / args.batches
    secs = [float(b_map[f"batch_{i}"]["insert timeSeconds"]) for i in range(1, args.batches + 1)]
    rates = [per_batch_vecs / max(s, 1e-6) for s in secs]
    agg_vps = args.insert_vectors / max(sum(secs), 1e-6)
    steady_vps = float(np.median(rates[1:])) if len(rates) > 1 else rates[0]

    # Parse layer=1 head growth to ensure no domino/cascade split inflation
    layer1_counts = []
    for ln in ins_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "layer=1 samples=" in ln:
            for tok in ln.split():
                if tok.startswith("samples="):
                    layer1_counts.append(int(tok.split("=")[1]))
    init_heads = int(args.base_vectors * 0.2)
    final_heads = layer1_counts[-1] if layer1_counts else init_heads
    head_growth_per_1k = max(0, final_heads - init_heads) / max(args.insert_vectors / 1000.0, 1.0)

    metrics = {
        "initial_recall_at_10": round(init_recall, 4),
        "final_recall_at_10": round(final_recall, 4),
        "aggregate_insert_vps": round(agg_vps, 2),
        "batch1_insert_vps": round(rates[0], 2),
        "steady_median_insert_vps": round(steady_vps, 2),
        "batch1_to_steady_ratio": round(rates[0] / max(steady_vps, 1e-6), 4),
        "head_growth_per_1k_inserts": round(head_growth_per_1k, 2),
    }
    args.metrics_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
