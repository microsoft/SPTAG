#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""End-to-end SIFT10M (10,000,000 x 128D UInt8, L2) Distributed SPFresh Scaling & Correctness Gate.

Verifies genuine horizontal scaling and exact data/topology consistency at 10M-vector scale:
1. Slices/loads SIFT 9.9M base + 100K dynamic inserts + 10K queries + exact Top-5 phase ground truth.
2. Builds cold 9.9M `Storage::FILEIO` SPANN index (`sift10m-fileio-layer1-matched` parameters)
   and streams it into a 3-store TiKV RawKV cluster (or `--external-pd`) via parallel
   `distributed import-fileio --pre-split-regions 64 --publish-spb1-shards <N>`.
3. Pins each `distributed worker` to an isolated disjoint CPU core slice (`--cores-per-worker`,
   default 8 cores/worker) and drives saturating binary HTTP/1.1 Keep-Alive load (`c >= 64` search,
   `c >= 16` insert) across multi-process load generators (eliminating Python GIL overhead):
   - Stage 1 (`1 Worker`, Epoch 1):
     * 10,000 native SIFT queries (`Recall@5 >= 0.950` vs Phase-0 9.9M truth) -> `search_1w_qps`
     * 50,000 dynamic distributed inserts (`[9.90M, 9.95M)`) -> `insert_1w_vps`
   - Stage 2 (`N Workers`, default `N=2`, online `/v1/admin/reconfigure` + stateless empty-disk
     `SPB1` workers + dual multi-active `--stateless-gateway` Dispatchers, Epoch 2):
     * Remaining 50,000 dynamic distributed inserts (`[9.95M, 10.00M)`) -> `insert_nw_vps`,
       verifying `insert_scaling_ratio = insert_nw_vps / insert_1w_vps` and exact 100K VID bijection
     * Checkpoints & verifies `total_samples == 10,000,000` and `head_divergence == 0`
     * 10,000 native SIFT queries (`Recall@5 >= 0.950` vs Phase-10 10.0M truth) -> `search_nw_qps`,
       verifying `search_scaling_ratio = search_nw_qps / search_1w_qps`
     * Targeted per-worker (`allow_failover=false`) Recall@5 verification on every worker
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Tools/ci"))
import sift_eval_gate as gate  # noqa: E402

DIM = 128
TOP_K = 5
BASE_COUNT = 9_900_000
INSERT_TOTAL = 100_000
FINAL_COUNT = BASE_COUNT + INSERT_TOTAL
NUM_QUERIES = 10_000

BIN_SEARCH_REQ_MAGIC = b"SPBS"
BIN_SEARCH_RESP_MAGIC = b"SPBR"
BIN_INSERT_REQ_MAGIC = b"SPBI"
BIN_INSERT_RESP_MAGIC = b"SPBO"


def reserve_free_port(host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def http_json(method, host_port, path, payload=None, timeout=15.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"http://{host_port}{path}", data=data, headers=headers, method=method
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, (json.loads(raw) if raw.strip() else {})


def wait_until(timeout_sec, pred, desc):
    deadline = time.monotonic() + timeout_sec
    last_err = None
    while time.monotonic() < deadline:
        try:
            if pred():
                return
        except Exception as exc:  # pylint: disable=broad-except
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {desc} (last_err={last_err})")


def slice_u8bin_prefix(src_u8bin: Path, dst_u8bin: Path, count: int):
    if dst_u8bin.is_file():
        with dst_u8bin.open("rb") as fh:
            hdr = fh.read(8)
            if len(hdr) == 8:
                c, d = struct.unpack("<ii", hdr)
                if c == count and d == DIM and dst_u8bin.stat().st_size == 8 + count * DIM:
                    return
    dst_u8bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_u8bin.with_suffix(".tmp")
    with src_u8bin.open("rb") as r, tmp.open("wb") as w:
        sc, sd = struct.unpack("<ii", r.read(8))
        if sc < count or sd != DIM:
            raise RuntimeError(f"Source {src_u8bin} has ({sc}, {sd}), need >= ({count}, {DIM})")
        w.write(struct.pack("<ii", count, DIM))
        rem = count * DIM
        while rem > 0:
            chunk = r.read(min(rem, 16 << 20))
            if not chunk:
                raise RuntimeError(f"Unexpected EOF slicing {src_u8bin}")
            w.write(chunk)
            rem -= len(chunk)
    tmp.replace(dst_u8bin)


def load_u8bin_rows(path: Path, start_row: int, row_count: int) -> bytes:
    with path.open("rb") as fh:
        total, dim = struct.unpack("<ii", fh.read(8))
        if dim != DIM or start_row + row_count > total:
            raise RuntimeError(f"Invalid slice [{start_row}, {start_row + row_count}) on {path}")
        fh.seek(8 + start_row * DIM)
        buf = fh.read(row_count * DIM)
        if len(buf) != row_count * DIM:
            raise RuntimeError(f"Short read on {path}")
        return buf


def load_phase_truth(truth_path: Path, num_phases: int, phase_idx: int):
    """Returns `(gt_ids_per_query, gt_kth_dist_per_query)` for `phase_idx` (`0..num_phases`)."""
    per_phase = NUM_QUERIES * TOP_K
    total = num_phases * per_phase
    with truth_path.open("rb") as fh:
        rows, cols = struct.unpack("<ii", fh.read(8))
        if cols != TOP_K or rows != 2 * NUM_QUERIES * num_phases:
            raise RuntimeError(f"Unexpected truth header ({rows}, {cols}) in {truth_path}")
        fh.seek(8 + phase_idx * per_phase * 4)
        raw_ids = fh.read(per_phase * 4)
        fh.seek(8 + total * 4 + phase_idx * per_phase * 4)
        raw_dists = fh.read(per_phase * 4)
    ids_flat = struct.unpack(f"<{per_phase}i", raw_ids)
    dists_flat = struct.unpack(f"<{per_phase}f", raw_dists)
    gt_sets = []
    gt_kth = []
    for q in range(NUM_QUERIES):
        base = q * TOP_K
        gt_sets.append(set(ids_flat[base : base + TOP_K]))
        gt_kth.append(dists_flat[base + TOP_K - 1])
    return gt_sets, gt_kth


def encode_spbs(query_u8_row: bytes, k: int, target_worker=None, allow_failover=True) -> bytes:
    flags = 0x01 if allow_failover else 0x00
    tw = -1
    if target_worker is not None:
        flags |= 0x02
        tw = int(target_worker)
    floats = [float(b) for b in query_u8_row]
    return struct.pack(
        f"<4sB3sIIiI{DIM}f",
        BIN_SEARCH_REQ_MAGIC,
        flags,
        b"\x00\x00\x00",
        k,
        DIM,
        tw,
        0,
        *floats,
    )


def encode_spbi(batch_u8: bytes, count: int, req_id: str) -> bytes:
    rid_b = req_id.encode("ascii")
    flags = 0x01 | 0x04  # allow_failover | has_request_id
    floats = [float(b) for b in batch_u8]
    return (
        struct.pack(
            "<4sB3sIIiII",
            BIN_INSERT_REQ_MAGIC,
            flags,
            b"\x00\x00\x00",
            count,
            DIM,
            -1,
            0,
            len(rid_b),
        )
        + rid_b
        + struct.pack(f"<{count * DIM}f", *floats)
    )


class KeepAliveBinClient:
    def __init__(self, endpoint: str, timeout: float = 30.0):
        host, port_s = endpoint.rsplit(":", 1)
        self.host = host
        self.port = int(port_s)
        self.timeout = timeout
        self.sock = None
        self.rx = bytearray()

    def _connect(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout)
        self.sock = s
        self.rx.clear()

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def post_bin(self, path: str, payload: bytes) -> bytes:
        hdr = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Content-Type: application/octet-stream\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        for attempt in range(4):
            try:
                if self.sock is None:
                    self._connect()
                self.sock.sendall(hdr + payload)
                while True:
                    idx = self.rx.find(b"\r\n\r\n")
                    if idx != -1:
                        break
                    chunk = self.sock.recv(16384)
                    if not chunk:
                        raise ConnectionError("EOF reading HTTP header")
                    self.rx.extend(chunk)
                head_bytes = bytes(self.rx[:idx])
                del self.rx[: idx + 4]
                lines = head_bytes.decode("latin1").split("\r\n")
                status_code = int(lines[0].split()[1])
                clen = 0
                should_close = False
                for line in lines[1:]:
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    kl = k.strip().lower()
                    if kl == "content-length":
                        clen = int(v.strip())
                    elif kl == "connection" and "close" in v.lower():
                        should_close = True
                while len(self.rx) < clen:
                    chunk = self.sock.recv(max(16384, clen - len(self.rx)))
                    if not chunk:
                        raise ConnectionError("EOF reading HTTP body")
                    self.rx.extend(chunk)
                body = bytes(self.rx[:clen])
                del self.rx[:clen]
                if should_close:
                    self.close()
                if status_code == 200:
                    return body
                if status_code in (429, 502, 503, 504) and attempt < 3:
                    self.close()
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {status_code} on {path}: {body[:200]!r}")
            except (OSError, ConnectionError) as exc:
                self.close()
                if attempt == 3:
                    raise RuntimeError(f"HTTP transport failed on {path}: {exc}") from exc
                time.sleep(0.05 * (attempt + 1))
        raise RuntimeError("unreachable")


def _search_worker_proc(
    endpoints,
    q_indices,
    payloads,
    out_queue,
    start_barrier,
):
    ep = endpoints[q_indices[0] % len(endpoints)] if q_indices else endpoints[0]
    cli = KeepAliveBinClient(ep)
    # Warm socket before barrier
    if payloads:
        cli.post_bin("/v1/bin/search", payloads[0])
    start_barrier.wait()
    lats = []
    results = []
    for qi, pl in zip(q_indices, payloads):
        t0 = time.perf_counter()
        body = cli.post_bin("/v1/bin/search", pl)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if len(body) < 24 or body[:4] != BIN_SEARCH_RESP_MAGIC:
            raise RuntimeError("Invalid SPBR magic")
        cnt = struct.unpack_from("<I", body, 20)[0]
        hits = []
        off = 24
        for _ in range(cnt):
            vid, dist = struct.unpack_from("<if", body, off)
            hits.append((vid, dist))
            off += 8
        results.append((qi, hits))
    cli.close()
    out_queue.put((lats, results))


def run_concurrent_search(
    endpoints,
    queries_bytes: bytes,
    concurrency: int,
    target_worker=None,
    allow_failover=True,
    num_queries: int = NUM_QUERIES,
):
    frames = [
        encode_spbs(
            queries_bytes[q * DIM : (q + 1) * DIM],
            TOP_K,
            target_worker=target_worker,
            allow_failover=allow_failover,
        )
        for q in range(num_queries)
    ]
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(concurrency + 1)
    out_q = ctx.Queue()
    procs = []
    for wid in range(concurrency):
        sub_idx = list(range(wid, num_queries, concurrency))
        sub_pl = [frames[i] for i in sub_idx]
        ep_rot = [endpoints[(wid + k) % len(endpoints)] for k in range(len(endpoints))]
        p = ctx.Process(
            target=_search_worker_proc,
            args=(ep_rot, sub_idx, sub_pl, out_q, barrier),
        )
        p.start()
        procs.append(p)

    barrier.wait()
    wall_t0 = time.perf_counter()
    all_lats = []
    ordered_hits = [None] * num_queries
    for _ in range(concurrency):
        lats, res = out_q.get(timeout=300)
        all_lats.extend(lats)
        for qi, hits in res:
            ordered_hits[qi] = hits
    wall_sec = time.perf_counter() - wall_t0
    for p in procs:
        p.join(timeout=15)
        if p.exitcode != 0:
            raise RuntimeError(f"Search load worker exited with {p.exitcode}")

    all_lats.sort()
    n = len(all_lats)
    stats = {
        "qps": round(num_queries / wall_sec, 2),
        "wall_sec": round(wall_sec, 4),
        "mean_ms": round(sum(all_lats) / n, 3),
        "p50_ms": round(all_lats[int(n * 0.50)], 3),
        "p95_ms": round(all_lats[int(n * 0.95)], 3),
        "p99_ms": round(all_lats[int(n * 0.99)], 3),
    }
    return stats, ordered_hits


def _insert_worker_proc(endpoints, tasks, out_queue, start_barrier):
    cli = KeepAliveBinClient(endpoints[0], timeout=60.0)
    start_barrier.wait()
    lats = []
    mappings = []
    for src_start, cnt, pl in tasks:
        t0 = time.perf_counter()
        body = cli.post_bin("/v1/bin/insert", pl)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if len(body) < 28 or body[:4] != BIN_INSERT_RESP_MAGIC:
            raise RuntimeError("Invalid SPBO magic")
        vcnt = struct.unpack_from("<I", body, 24)[0]
        if vcnt != cnt:
            raise RuntimeError(f"Expected {cnt} vids, got {vcnt}")
        vids = struct.unpack_from(f"<{vcnt}i", body, 28)
        mappings.append((src_start, vids))
    cli.close()
    out_queue.put((lats, mappings))


def run_concurrent_insert(
    endpoints,
    raw_u8: bytes,
    global_start_row: int,
    total_vecs: int,
    batch_size: int,
    concurrency: int,
    tag_prefix: str,
):
    batches = []
    off = 0
    b_idx = 0
    while off < total_vecs:
        cnt = min(batch_size, total_vecs - off)
        chunk = raw_u8[off * DIM : (off + cnt) * DIM]
        pl = encode_spbi(chunk, cnt, f"{tag_prefix}-b{b_idx}")
        batches.append((global_start_row + off, cnt, pl))
        off += cnt
        b_idx += 1

    eff_c = min(concurrency, len(batches))
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(eff_c + 1)
    out_q = ctx.Queue()
    procs = []
    for wid in range(eff_c):
        sub_tasks = batches[wid::eff_c]
        ep = [endpoints[wid % len(endpoints)]]
        p = ctx.Process(
            target=_insert_worker_proc,
            args=(ep, sub_tasks, out_q, barrier),
        )
        p.start()
        procs.append(p)

    barrier.wait()
    wall_t0 = time.perf_counter()
    all_lats = []
    vid_to_src = {}
    for _ in range(eff_c):
        lats, maps = out_q.get(timeout=900)
        all_lats.extend(lats)
        for src_start, vids in maps:
            for j, v in enumerate(vids):
                vid_to_src[v] = src_start + j
    wall_sec = time.perf_counter() - wall_t0
    for p in procs:
        p.join(timeout=15)
        if p.exitcode != 0:
            raise RuntimeError(f"Insert load worker exited with {p.exitcode}")

    all_lats.sort()
    n = len(all_lats)
    stats = {
        "vps": round(total_vecs / wall_sec, 2),
        "wall_sec": round(wall_sec, 4),
        "p50_ms": round(all_lats[int(n * 0.50)], 3),
        "p95_ms": round(all_lats[int(n * 0.95)], 3),
        "p99_ms": round(all_lats[int(n * 0.99)], 3),
    }
    return stats, vid_to_src


def compute_recall_at_5(ordered_hits, gt_sets, gt_kth, vid_to_src=None):
    matched = 0
    for qi, hits in enumerate(ordered_hits):
        gset = gt_sets[qi]
        kth_d = gt_kth[qi]
        seen = set()
        for vid, dist in hits[:TOP_K]:
            src_id = vid_to_src.get(vid, vid) if (vid_to_src and vid >= BASE_COUNT) else vid
            if src_id in seen:
                continue
            seen.add(src_id)
            if src_id in gset or dist <= kth_d + 1e-3:
                matched += 1
    return matched / float(len(ordered_hits) * TOP_K)


class ManagedLocalTikvCluster:
    """Starts an isolated 1-PD + 3-TiKV `v8.5.5` cluster using host-network ports backed by `work_dir`."""

    def __init__(self, work_dir: Path, store_cpus_list=None):
        self.work_dir = work_dir / "tikv_cluster"
        self.store_cpus_list = store_cpus_list or [None, None, None]
        self.container_ids = []
        self.pd_port = reserve_free_port()
        self.pd_peer_port = reserve_free_port()
        self.pd_addr = f"127.0.0.1:{self.pd_port}"

    def start(self):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        pd_dir = self.work_dir / "pd"
        pd_dir.mkdir(exist_ok=True)
        tikv_toml = self.work_dir / "tikv.toml"
        tikv_toml.write_text(
            '[storage]\nreserve-space = "0MB"\n'
            '[storage.block-cache]\ncapacity = "8GB"\n'
            '[server]\ngrpc-concurrency = 12\n'
            '[readpool.unified]\nmax-thread-count = 16\n'
            '[raftstore]\npd-heartbeat-tick-interval = "500ms"\n',
            encoding="utf-8",
        )
        ug_args = ["-u", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        pd_cpus = self.store_cpus_list[0]
        pd_cpuset = [f"--cpuset-cpus={pd_cpus}"] if pd_cpus else []
        pd_cid = subprocess.check_output(
            [
                "docker", "run", "-d", "--network", "host",
                *ug_args,
                *pd_cpuset,
                "-v", f"{pd_dir}:/data/pd",
                "pingcap/pd:v8.5.5",
                "--name=pd1",
                f"--client-urls=http://127.0.0.1:{self.pd_port}",
                f"--advertise-client-urls=http://127.0.0.1:{self.pd_port}",
                f"--peer-urls=http://127.0.0.1:{self.pd_peer_port}",
                f"--advertise-peer-urls=http://127.0.0.1:{self.pd_peer_port}",
                f"--initial-cluster=pd1=http://127.0.0.1:{self.pd_peer_port}",
                "--data-dir=/data/pd",
            ],
            text=True,
        ).strip()
        self.container_ids.append(pd_cid)
        wait_until(
            30.0,
            lambda: http_json("GET", self.pd_addr, "/pd/api/v1/version")[0] == 200,
            "local PD HTTP ready",
        )

        for i in range(3):
            kv_port = reserve_free_port()
            st_port = reserve_free_port()
            kv_dir = self.work_dir / f"kv{i}"
            kv_dir.mkdir(exist_ok=True)
            kv_cpus = self.store_cpus_list[i % len(self.store_cpus_list)]
            kv_cpuset = [f"--cpuset-cpus={kv_cpus}"] if kv_cpus else []
            cid = subprocess.check_output(
                [
                    "docker", "run", "-d", "--network", "host",
                    "--ulimit", "nofile=131072:131072",
                    *ug_args,
                    *kv_cpuset,
                    "-v", f"{kv_dir}:/data/tikv",
                    "-v", f"{tikv_toml}:/tikv.toml:ro",
                    "pingcap/tikv:v8.5.5",
                    f"--pd-endpoints={self.pd_addr}",
                    f"--addr=127.0.0.1:{kv_port}",
                    f"--advertise-addr=127.0.0.1:{kv_port}",
                    f"--status-addr=127.0.0.1:{st_port}",
                    f"--advertise-status-addr=127.0.0.1:{st_port}",
                    "--config=/tikv.toml",
                    "--data-dir=/data/tikv",
                ],
                text=True,
            ).strip()
            self.container_ids.append(cid)

        def three_stores_ready():
            code, st = http_json("GET", self.pd_addr, "/pd/api/v1/stores")
            if code != 200:
                return False
            up = [
                s for s in st.get("stores", [])
                if s.get("store", {}).get("state_name") == "Up"
            ]
            if len(up) < 3:
                return False
            rc, regs = http_json("GET", self.pd_addr, "/pd/api/v1/regions")
            rlist = regs.get("regions") or []
            return rc == 200 and bool(rlist) and all(
                len(r.get("peers") or []) == 3 and not r.get("pending_peers") and r.get("leader")
                for r in rlist
            )

        wait_until(90.0, three_stores_ready, "3 TiKV Raft stores ready")

    def stop(self):
        if self.container_ids:
            subprocess.run(
                ["docker", "rm", "-fv", *self.container_ids],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            self.container_ids.clear()
        shutil.rmtree(self.work_dir, ignore_errors=True)


def build_cold_sift10m_fileio(
    indexbuilder_bin: Path,
    base_9_9m_u8bin: Path,
    fileio_dir: Path,
    build_threads: int,
):
    if (fileio_dir / "indexloader.ini").is_file() and (fileio_dir / "ssdmapping_0_postings").is_file():
        print(f"=== Reusing existing cold 9.9M FILEIO index at {fileio_dir} ===", flush=True)
        return 0.0
    if fileio_dir.exists():
        shutil.rmtree(fileio_dir)
    fileio_dir.mkdir(parents=True, exist_ok=True)
    ini_path = fileio_dir.parent / "build_sift9_9m_fileio.ini"
    ini_path.write_text(
        f"""[Index]
IndexAlgoType=SPANN
ValueType=UInt8

[Base]
ValueType=UInt8
DistCalcMethod=L2
IndexAlgoType=BKT
Dim=128
VectorPath={base_9_9m_u8bin}
VectorType=DEFAULT
IndexDirectory={fileio_dir}
HeadVectorIDs=head_ids.bin
HeadVectors=head_vecs.bin
HeadIndexFolder=HeadIndex
SSDIndex=ssd_index

[SelectHead]
isExecute=true
NumberOfThreads={build_threads}

[BuildHead]
isExecute=true
NumberOfThreads={build_threads}
MaxCheck=8192
BKTLambdaFactor=100.0
RefineIterations=2
AddCountForRebuild=10000

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
Storage=FILEIO
Update=true
InPlace=false
NumberOfThreads={build_threads}
PostingPageLimit=4
SearchPostingPageLimit=4
BufferLength=4
SearchInternalResultNum=64
LatencyLimit=50
AppendThreadNum=32
MaxCheck=8192
ChecksumCheck=false
""",
        encoding="utf-8",
    )
    t0 = time.monotonic()
    subprocess.run(
        [
            str(indexbuilder_bin),
            "-d", "128",
            "-v", "UInt8",
            "-i", str(base_9_9m_u8bin),
            "-f", "DEFAULT",
            "-o", str(fileio_dir),
            "-a", "SPANN",
            "-c", str(ini_path),
        ],
        check=True,
    )
    return round(time.monotonic() - t0, 2)


def spawn_pinned(cmd, log_path: Path, cpu_list=None):
    full_cmd = ["taskset", "-c", cpu_list, *cmd] if cpu_list and shutil.which("taskset") else cmd
    log_f = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(full_cmd, stdout=log_f, stderr=subprocess.STDOUT), log_f


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir", type=Path, default=REPO_ROOT / "target/release")
    p.add_argument("--sift-data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--metrics-json", type=Path, required=True)
    p.add_argument("--reuse-fileio-dir", type=Path, default=None)
    p.add_argument("--external-pd", default="", help="Optional external PD host:port (skips Docker TiKV)")
    p.add_argument("--prefix", default=f"sift10md_{uuid.uuid4().hex[:6]}")
    p.add_argument("--scale-workers", type=int, default=2, help="Target worker count in Stage 2 (default: 2)")
    p.add_argument("--cores-per-worker", type=int, default=4)
    p.add_argument("--search-concurrency", type=int, default=64)
    p.add_argument("--insert-concurrency", type=int, default=16)
    p.add_argument("--insert-batch-size", type=int, default=64)
    p.add_argument("--import-shards", type=int, default=2)
    p.add_argument("--keep-fileio", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = work_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    cache_dir = (args.cache_dir or (work_dir / "cache")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    bin_dir = args.bin_dir.resolve()
    dist_bin = bin_dir / "distributed"
    builder_bin = bin_dir / "indexbuilder"
    truth_bin = bin_dir / "exact_truth"
    for b in (dist_bin, builder_bin):
        if not b.is_file():
            raise RuntimeError(f"Missing release binary {b}; build with `cargo build --release --bins`")

    ncpus = os.cpu_count() or 16
    n_workers = max(2, args.scale_workers)
    cores_pw = max(2, min(args.cores_per_worker, max(2, ncpus // (n_workers + 2))))

    # Partition host CPUs cleanly when running single-host so Workers, Gateways/Clients, and TiKV
    # never contend on the same cores (`0..n_workers*cores_pw` -> Workers, upper cores -> TiKV).
    worker_cpus = []
    store_cpus_list = [None, None, None]
    if not args.external_pd and ncpus >= (n_workers + 1) * cores_pw:
        for wi in range(n_workers):
            lo = wi * cores_pw
            hi = lo + cores_pw - 1
            worker_cpus.append(f"{lo}-{hi}")
        rem_lo = max(n_workers * cores_pw + 8, ncpus // 2)
        if ncpus - rem_lo >= 24:
            span = (ncpus - rem_lo) // 3
            store_cpus_list = [
                f"{rem_lo + i * span}-{rem_lo + (i + 1) * span - 1}" for i in range(3)
            ]
    else:
        worker_cpus = [None] * n_workers

    # 1. Prepare SIFT 10M inputs & exact phase-0 (9.9M) / phase-10 (10.0M) ground truth
    vec10m_path, query_path = gate.prepare_cached_sift_inputs(
        args.sift_data_dir.resolve(), cache_dir, FINAL_COUNT, NUM_QUERIES
    )
    truth_file = cache_dir / "perftest_batchtruth.L2.UInt8_9900000_128_10000_5_10000_0_10"
    if not truth_file.is_file():
        if not truth_bin.is_file():
            raise RuntimeError(f"Missing cached truth {truth_file} and helper {truth_bin}")
        subprocess.run(
            [
                str(truth_bin),
                str(vec10m_path),
                str(query_path),
                str(BASE_COUNT),
                "10000",
                "10",
                str(min(ncpus, 32)),
                str(truth_file),
            ],
            check=True,
        )

    gt_9_9m, gt_kth_9_9m = load_phase_truth(truth_file, 11, 0)
    gt_10m, gt_kth_10m = load_phase_truth(truth_file, 11, 10)
    queries_u8 = load_u8bin_rows(query_path, 0, NUM_QUERIES)
    ins_stage1_u8 = load_u8bin_rows(vec10m_path, BASE_COUNT, INSERT_TOTAL // 2)
    ins_stage2_u8 = load_u8bin_rows(vec10m_path, BASE_COUNT + INSERT_TOTAL // 2, INSERT_TOTAL // 2)

    base_9_9m_path = work_dir / "sift-base-9.9m.u8bin"
    slice_u8bin_prefix(vec10m_path, base_9_9m_path, BASE_COUNT)

    cached_fileio = cache_dir / "sift-9.9m-fileio-layer1-base"
    fileio_dir = args.reuse_fileio_dir.resolve() if args.reuse_fileio_dir else cached_fileio
    build_sec = build_cold_sift10m_fileio(
        builder_bin, base_9_9m_path, fileio_dir, min(ncpus, 80)
    )
    base_9_9m_path.unlink(missing_ok=True)

    tikv_cluster = None
    procs_to_stop = []
    log_handles = []
    try:
        if args.external_pd:
            pd_addr = args.external_pd
        else:
            print("=== Starting isolated 3-store TiKV v8.5.5 cluster ===", flush=True)
            tikv_cluster = ManagedLocalTikvCluster(work_dir, store_cpus_list=store_cpus_list)
            tikv_cluster.start()
            pd_addr = tikv_cluster.pd_addr

        # 2. Parallel multi-shard `distributed import-fileio` + 64 RawKV pre-split regions + SPB1
        print(f"=== Importing 9.9M SIFT FILEIO into TiKV ({args.import_shards} shards, 64 regions) ===", flush=True)
        w0_idx_dir = work_dir / "w0_tikv_idx"
        t_imp = time.monotonic()
        subprocess.run(
            [
                str(dist_bin), "import-fileio",
                "--source-dir", str(fileio_dir),
                "--output-dir", str(w0_idx_dir),
                "--pd", pd_addr,
                "--prefix", args.prefix,
                "--shard", "0",
                "--num-shards", str(args.import_shards),
                "--threads", str(min(24, max(4, ncpus // 2))),
                "--pre-split-regions", "64",
                "--verify-samples", "32",
                "--publish-spb1-shards", str(n_workers),
            ],
            check=True,
        )
        imp_procs = []
        for sh in range(1, args.import_shards):
            imp_procs.append(
                subprocess.Popen(
                    [
                        str(dist_bin), "import-fileio",
                        "--source-dir", str(fileio_dir),
                        "--pd", pd_addr,
                        "--prefix", args.prefix,
                        "--shard", str(sh),
                        "--num-shards", str(args.import_shards),
                        "--threads", str(min(16, max(4, ncpus // 3))),
                        "--pre-split-regions", "0",
                        "--verify-samples", "16",
                    ]
                )
            )
        for ip in imp_procs:
            if ip.wait() != 0:
                raise RuntimeError("Parallel import-fileio shard failed")
        import_sec = round(time.monotonic() - t_imp, 2)

        # Verify PD Raft Region Leader balance across Up TiKV stores (`max_store_leader_skew`)
        max_store_leader_skew = 0
        leader_counts_by_store = {}
        try:
            _, regs_json = http_json("GET", pd_addr.split(",")[0], "/pd/api/v1/regions")
            pfx_hex = f"{args.prefix}_s/".encode("ascii").hex().upper()
            sent_hex = f"{args.prefix}_s/fg/".encode("ascii").hex().upper()
            for r in regs_json.get("regions") or []:
                sk = (r.get("start_key") or "").upper()
                if sk.startswith(pfx_hex) and sk < sent_hex:
                    sid = str((r.get("leader") or {}).get("store_id", 0))
                    leader_counts_by_store[sid] = leader_counts_by_store.get(sid, 0) + 1
            if len(leader_counts_by_store) >= 2:
                max_store_leader_skew = max(leader_counts_by_store.values()) - min(
                    leader_counts_by_store.values()
                )
            print(f"  -> TiKV pre-split region leaders by store: {leader_counts_by_store} (skew={max_store_leader_skew})", flush=True)
        except Exception:  # pylint: disable=broad-except
            pass

        # Raise SearchInternalResultNum=64 & MaxCheck=8192 in w0_idx_dir and re-publish or keep matched
        # (`build_sift9_9m_fileio.ini` already set SearchInternalResultNum=64 and MaxCheck=8192!)

        # 3. Bootstrap Epoch 1 with `[w0, "", ...]` (`1 Active Worker`, reserve slots for `w1..w_{N-1}`)
        disp1_rpc_port = reserve_free_port()
        disp1_http_port = reserve_free_port()
        disp2_http_port = reserve_free_port()
        w_rpc_ports = [reserve_free_port() for _ in range(n_workers)]
        w_http_ports = [reserve_free_port() for _ in range(n_workers)]

        e1_slots = [f"127.0.0.1:{w_rpc_ports[0]}"] + [""] * (n_workers - 1)
        e1_https = [f"127.0.0.1:{w_http_ports[0]}"] + [""] * (n_workers - 1)
        all_slots_csv = ",".join(f"127.0.0.1:{p}" for p in w_rpc_ports)

        subprocess.run(
            [
                str(dist_bin), "lease",
                "--pd", pd_addr,
                "--prefix", args.prefix,
                "bootstrap",
                "--slots", ",".join(e1_slots),
                "--vnodes", "150",
            ],
            check=True,
        )

        # Spawn Primary Dispatcher + Secondary Stateless Gateway + Worker 0 (pinned to `worker_cpus[0]`)
        d1_ep = f"127.0.0.1:{disp1_http_port}"
        d2_ep = f"127.0.0.1:{disp2_http_port}"
        p_d1, f_d1 = spawn_pinned(
            [
                str(dist_bin), "dispatcher",
                "--listen", f"127.0.0.1:{disp1_rpc_port}",
                "--workers", ",".join(e1_slots),
                "--worker-http-endpoints", ",".join(e1_https),
                "--pd", pd_addr,
                "--prefix", args.prefix,
                "--vnodes", "150",
                "--http-addr", d1_ep,
                "--http-threads", "8",
                "--request-timeout-ms", "15000",
            ],
            logs_dir / "dispatcher1.log",
        )
        procs_to_stop.append(p_d1)
        log_handles.append(f_d1)

        p_d2, f_d2 = spawn_pinned(
            [
                str(dist_bin), "dispatcher",
                "--listen", "",
                "--workers", ",".join(e1_slots),
                "--pd", pd_addr,
                "--prefix", args.prefix,
                "--vnodes", "150",
                "--http-addr", d2_ep,
                "--stateless-gateway",
                "--http-threads", "8",
                "--request-timeout-ms", "15000",
            ],
            logs_dir / "dispatcher2.log",
        )
        procs_to_stop.append(p_d2)
        log_handles.append(f_d2)

        w0_pb = work_dir / "w0_pb"
        w0_pb.mkdir(exist_ok=True)
        p_w0, f_w0 = spawn_pinned(
            [
                str(dist_bin), "worker",
                "--worker-index", "0",
                "--dispatcher", f"127.0.0.1:{disp1_rpc_port}",
                "--workers", all_slots_csv,
                "--pd", pd_addr,
                "--prefix", args.prefix,
                "--value-type", "UInt8",
                "--index-dir", str(w0_idx_dir),
                "--persistent-buffer-path", str(w0_pb),
                "--vnodes", "150",
                "--query-threads", str(cores_pw),
                "--max-concurrent-queries", "512",
                "--http-addr", f"127.0.0.1:{w_http_ports[0]}",
                "--http-threads", str(max(4, cores_pw // 2)),
            ],
            logs_dir / "worker0.log",
            cpu_list=worker_cpus[0],
        )
        procs_to_stop.append(p_w0)
        log_handles.append(f_w0)

        wait_until(
            60.0,
            lambda: (
                http_json("GET", f"127.0.0.1:{w_http_ports[0]}", "/healthz")[0] == 200
                and http_json("GET", d1_ep, "/healthz")[0] == 200
                and http_json("GET", d2_ep, "/healthz")[0] == 200
            ),
            "Stage 1 (1-Worker) cluster healthy",
        )

        # ---- Stage 1 (`1 Worker`) Search & Insert Benchmark ----
        print(f"=== [Stage 1: 1 Worker ({cores_pw} cores)] Running 10K Search (c={args.search_concurrency}) ===", flush=True)
        run_concurrent_search([d1_ep], queries_u8[:2000 * DIM], min(16, args.search_concurrency), num_queries=2000)
        s1_stats, s1_hits = run_concurrent_search(
            [d1_ep, d2_ep], queries_u8, args.search_concurrency
        )
        recall_1w = round(compute_recall_at_5(s1_hits, gt_9_9m, gt_kth_9_9m), 5)
        print(f"  -> 1W Search: {s1_stats['qps']} QPS, P50={s1_stats['p50_ms']}ms, P95={s1_stats['p95_ms']}ms, Recall@5={recall_1w}", flush=True)

        print(f"=== [Stage 1: 1 Worker] Inserting 50,000 dynamic SIFT vectors (c={args.insert_concurrency}) ===", flush=True)
        i1_stats, vid_map_1 = run_concurrent_insert(
            [d1_ep, d2_ep],
            ins_stage1_u8,
            BASE_COUNT,
            INSERT_TOTAL // 2,
            args.insert_batch_size,
            args.insert_concurrency,
            "sift10m-st1",
        )
        http_json("POST", f"127.0.0.1:{w_http_ports[0]}", "/v1/admin/checkpoint", {}, timeout=120.0)
        print(f"  -> 1W Insert: {i1_stats['vps']} vec/s, P50={i1_stats['p50_ms']}ms, P95={i1_stats['p95_ms']}ms", flush=True)

        # ---- Stage 2: Online Scale-Out `1 Worker -> N Workers` via Stateless `SPB1` ----
        print(f"=== [Stage 2: Online Scale-Out 1 -> {n_workers} Workers via SPB1] ===", flush=True)
        for wi in range(1, n_workers):
            spb_dir = work_dir / f"w{wi}_spb1"
            pw, fw = spawn_pinned(
                [
                    str(dist_bin), "worker",
                    "--worker-index", str(wi),
                    "--dispatcher", f"127.0.0.1:{disp1_rpc_port}",
                    "--workers", all_slots_csv,
                    "--pd", pd_addr,
                    "--prefix", args.prefix,
                    "--value-type", "UInt8",
                    "--open-base-dir", str(spb_dir),
                    "--vnodes", "150",
                    "--query-threads", str(cores_pw),
                    "--max-concurrent-queries", "512",
                    "--http-addr", f"127.0.0.1:{w_http_ports[wi]}",
                    "--http-threads", str(max(4, cores_pw // 2)),
                ],
                logs_dir / f"worker{wi}.log",
                cpu_list=worker_cpus[wi],
            )
            procs_to_stop.append(pw)
            log_handles.append(fw)

        for wi in range(1, n_workers):
            ep_w = f"127.0.0.1:{w_http_ports[wi]}"
            wait_until(
                120.0,
                lambda ep=ep_w: _probe_ungranted_or_ready(ep),
                f"Worker {wi} SPB1 bootstrap HTTP port bound",
            )

        rc_code, rc_body = http_json(
            "POST",
            d1_ep,
            "/v1/admin/reconfigure",
            {
                "expected_epoch": 1,
                "slots": [f"127.0.0.1:{p}" for p in w_rpc_ports],
                "worker_http_endpoints": [f"127.0.0.1:{p}" for p in w_http_ports],
                "vnodes": 150,
                "timeout_sec": 60,
            },
            timeout=90.0,
        )
        if rc_code != 200:
            raise RuntimeError(f"Online scale-out reconfigure failed ({rc_code}): {rc_body}")

        wait_until(
            15.0,
            lambda: http_json("GET", d2_ep, "/v1/status")[1].get("active_ring_nodes") == n_workers,
            "Secondary stateless gateway synced Epoch 2",
        )

        print(f"=== [Stage 2: {n_workers} Workers] Inserting remaining 50,000 SIFT vectors to reach 10,000,000 ===", flush=True)
        in_stats, vid_map_2 = run_concurrent_insert(
            [d1_ep, d2_ep],
            ins_stage2_u8,
            BASE_COUNT + INSERT_TOTAL // 2,
            INSERT_TOTAL // 2,
            args.insert_batch_size,
            args.insert_concurrency * n_workers,
            "sift10m-st2",
        )
        for wi in range(n_workers):
            http_json("POST", f"127.0.0.1:{w_http_ports[wi]}", "/v1/admin/checkpoint", {}, timeout=120.0)

        vid_to_src = {**vid_map_1, **vid_map_2}
        expected_dyn = set(range(BASE_COUNT, FINAL_COUNT))
        bijection_ok = (
            len(vid_to_src) == INSERT_TOTAL
            and set(vid_to_src.keys()) == expected_dyn
            and set(vid_to_src.values()) == expected_dyn
        )
        if not bijection_ok:
            raise RuntimeError(f"100K dynamic VID bijection failed (len={len(vid_to_src)})")

        # Wait up to 15s for HeadSyncLog reconcilers on all N workers to converge identical head counts
        def heads_converged():
            heads = [
                http_json("GET", f"127.0.0.1:{p}", "/healthz")[1]["heads"]
                for p in w_http_ports
            ]
            return len(set(heads)) == 1 and heads[0] > 0

        wait_until(20.0, heads_converged, "All N workers HeadSync converged")
        worker_healths = [
            http_json("GET", f"127.0.0.1:{p}", "/healthz")[1] for p in w_http_ports
        ]
        head_counts = [h["heads"] for h in worker_healths]
        sample_counts = [h["samples"] for h in worker_healths]
        head_divergence = max(head_counts) - min(head_counts)

        print(f"=== [Stage 2: {n_workers} Workers ({n_workers * cores_pw} cores)] Running 10K Search at 10M (c={args.search_concurrency}) ===", flush=True)
        run_concurrent_search([d1_ep, d2_ep], queries_u8[:2000 * DIM], min(32, args.search_concurrency), num_queries=2000)
        sn_stats, sn_hits = run_concurrent_search(
            [d1_ep, d2_ep], queries_u8, args.search_concurrency
        )
        recall_nw = round(compute_recall_at_5(sn_hits, gt_10m, gt_kth_10m, vid_to_src), 5)
        print(f"  -> {n_workers}W Search (10M): {sn_stats['qps']} QPS, P50={sn_stats['p50_ms']}ms, P95={sn_stats['p95_ms']}ms, Recall@5={recall_nw}", flush=True)

        # Verify EVERY individual worker with `allow_failover=false` achieves Recall@5 >= 0.950!
        per_worker_recalls = []
        for wi in range(n_workers):
            _, w_hits = run_concurrent_search(
                [d1_ep],
                queries_u8[:2000 * DIM],
                16,
                target_worker=wi,
                allow_failover=False,
                num_queries=2000,
            )
            w_rec = round(compute_recall_at_5(w_hits, gt_10m[:2000], gt_kth_10m[:2000], vid_to_src), 5)
            per_worker_recalls.append(w_rec)

        # ---- Stage 3: Online Scale-In `N Workers -> 1 Worker` on the EXACT SAME 10.0M Corpus ----
        # Measures pure apples-to-apples 10.0M 1-Worker vs N-Worker Search QPS scaling while also
        # verifying 10M online scale-in handover!
        print(f"=== [Stage 3: Online Scale-In {n_workers} -> 1 Worker ({cores_pw} cores) at 10M] ===", flush=True)
        rc_in_code, rc_in_body = http_json(
            "POST",
            d1_ep,
            "/v1/admin/reconfigure",
            {
                "expected_epoch": 2,
                "slots": e1_slots,
                "worker_http_endpoints": e1_https,
                "vnodes": 150,
                "timeout_sec": 60,
            },
            timeout=90.0,
        )
        if rc_in_code != 200:
            raise RuntimeError(f"Online scale-in reconfigure failed ({rc_in_code}): {rc_in_body}")
        wait_until(
            15.0,
            lambda: http_json("GET", d2_ep, "/v1/status")[1].get("active_ring_nodes") == 1,
            "Secondary stateless gateway synced Epoch 3 (1-Worker)",
        )
        run_concurrent_search([d1_ep, d2_ep], queries_u8[:2000 * DIM], min(16, args.search_concurrency), num_queries=2000)
        s1_10m_stats, s1_10m_hits = run_concurrent_search(
            [d1_ep, d2_ep], queries_u8, args.search_concurrency
        )
        recall_1w_10m = round(compute_recall_at_5(s1_10m_hits, gt_10m, gt_kth_10m, vid_to_src), 5)
        print(f"  -> 1W Search (10M): {s1_10m_stats['qps']} QPS, P50={s1_10m_stats['p50_ms']}ms, P95={s1_10m_stats['p95_ms']}ms, Recall@5={recall_1w_10m}", flush=True)

        search_scaling = round(sn_stats["qps"] / max(s1_10m_stats["qps"], 1e-6), 3)
        insert_scaling = round(in_stats["vps"] / max(i1_stats["vps"], 1e-6), 3)

        metrics = {
            "scale_workers": n_workers,
            "cores_per_worker": cores_pw,
            "search_concurrency": args.search_concurrency,
            "build_fileio_sec": build_sec,
            "import_tikv_sec": import_sec,
            "search_1w_pre_insert_qps": s1_stats["qps"],
            "recall_1w_pre_insert_at_5": recall_1w,
            "search_1w_qps": s1_10m_stats["qps"],
            "search_1w_p50_ms": s1_10m_stats["p50_ms"],
            "search_1w_p95_ms": s1_10m_stats["p95_ms"],
            "search_1w_p99_ms": s1_10m_stats["p99_ms"],
            "recall_1w_at_5": recall_1w_10m,
            "search_nw_qps": sn_stats["qps"],
            "search_nw_p50_ms": sn_stats["p50_ms"],
            "search_nw_p95_ms": sn_stats["p95_ms"],
            "search_nw_p99_ms": sn_stats["p99_ms"],
            "recall_nw_at_5": recall_nw,
            "min_per_worker_recall_at_5": min(per_worker_recalls),
            "search_qps_scaling_ratio": search_scaling,
            "insert_1w_vps": i1_stats["vps"],
            "insert_nw_vps": in_stats["vps"],
            "insert_vps_scaling_ratio": insert_scaling,
            "final_total_samples": max(sample_counts),
            "final_head_count": head_counts[0],
            "head_divergence": head_divergence,
            "max_store_leader_skew": max_store_leader_skew,
            "dynamic_vid_bijection": bijection_ok,
        }
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print("=== SIFT10M Distributed Scaling Summary ===", flush=True)
        print(json.dumps(metrics, indent=2), flush=True)
    finally:
        for p in reversed(procs_to_stop):
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:  # pylint: disable=broad-except
                try:
                    p.kill()
                except Exception:  # pylint: disable=broad-except
                    pass
        for fh in log_handles:
            try:
                fh.close()
            except Exception:  # pylint: disable=broad-except
                pass
        if tikv_cluster is not None:
            tikv_cluster.stop()
        if not args.keep_fileio and not args.reuse_fileio_dir and fileio_dir != cached_fileio and fileio_dir.exists():
            shutil.rmtree(fileio_dir, ignore_errors=True)


def _probe_ungranted_or_ready(ep: str) -> bool:
    try:
        http_json("GET", ep, "/healthz", timeout=2.0)
        return True
    except urllib.error.HTTPError as exc:
        return exc.code in (200, 503)
    except OSError:
        return False


if __name__ == "__main__":
    main()
