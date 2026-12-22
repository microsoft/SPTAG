#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Single-Host Multi-Container Distributed SPFresh & Fault-Injection CI Runner.

Spins up an isolated 6-container (scaling out to 7-container) Linux cluster via Docker Compose:
  - `kv-store` (single-region PD/TiKV protocol simulator with controllable I/O faults)
  - `bootstrap` (builds cold index, publishes SPB1 SHA-256 paged blobs, bootstraps Epoch 1 lease)
  - `dispatcher` (stateless ring reconciler + external HTTP/JSON Search/Insert/Delete/Reconfigure gateway)
  - `worker-0`, `worker-1`, `worker-2` (stateless empty-disk SPFresh compute nodes)
  - `worker-3` (dynamically provisioned empty-disk scale-out node)

Executes 5 end-to-end distributed & fault-injection acceptance stages (`C1`–`C5`) and verifies
both exact client error feedback (`429 resource_exhausted`, `504 timeout`, `503 storage_error`,
`503 unavailable`, `409 idempotency_conflict`, `409 lease_fenced`) and post-recovery visibility.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except Exception:
            parsed = {"raw": raw}
        return e.code, parsed


def wait_until(desc: str, timeout_sec: float, pred) -> Any:
    deadline = time.monotonic() + timeout_sec
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        try:
            val = pred()
            if val:
                return val
        except Exception as exc:
            last_err = exc
        time.sleep(0.2)
    raise AssertionError(f"Timed out after {timeout_sec:.1f}s waiting for {desc} (last_err={last_err})")


def run_cmd(cmd: List[str], env: Dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, env=env, check=check, text=True, capture_output=True)


def make_distinct_vector(cluster_id: int, idx: int, dim: int = 16) -> List[float]:
    rng = random.Random(100_000 + cluster_id * 997 + idx)
    vec = [rng.uniform(-0.2, 0.2) for _ in range(dim)]
    vec[cluster_id % dim] = 50.0 + idx * 0.25
    return vec


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-container distributed SPFresh fault-injection CI")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--skip-cargo-build", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    compose_file = repo_root / "Tools" / "ci" / "docker-compose.distributed-ci.yml"
    dockerfile = repo_root / "Tools" / "ci" / "Dockerfile.distributed"
    dist_bin = repo_root / "target" / "release" / "distributed"

    if not args.skip_cargo_build or not dist_bin.is_file():
        print("=== [0/6] Building release `distributed` binary ===", flush=True)
        build_env = os.environ.copy()
        build_env.setdefault("RUSTFLAGS", "-D warnings")
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "distributed"],
            cwd=str(repo_root),
            env=build_env,
            check=True,
        )

    pid = os.getpid()
    project = f"sptagdist{pid}"
    image_tag = f"sptag-distributed:ci-{pid}"

    kv_port = reserve_port()
    disp_port = reserve_port()
    w0_port = reserve_port()
    w1_port = reserve_port()
    w2_port = reserve_port()
    w3_port = reserve_port()

    env = os.environ.copy()
    env.update(
        {
            "SPTAG_DIST_IMAGE": image_tag,
            "KV_HTTP_PORT": str(kv_port),
            "DISP_HTTP_PORT": str(disp_port),
            "W0_HTTP_PORT": str(w0_port),
            "W1_HTTP_PORT": str(w1_port),
            "W2_HTTP_PORT": str(w2_port),
            "W3_HTTP_PORT": str(w3_port),
        }
    )

    compose_base = ["docker", "compose", "-p", project, "-f", str(compose_file)]
    report: Dict[str, Any] = {"project": project, "stages": {}}

    try:
        print(f"=== [1/6] Building container image `{image_tag}` ===", flush=True)
        run_cmd(["docker", "build", "-t", image_tag, "-f", str(dockerfile), str(repo_root)], env)

        print("=== [2/6] Booting 5-container distributed SPFresh cluster (C1) ===", flush=True)
        t0 = time.monotonic()
        run_cmd(compose_base + ["up", "-d", "kv-store", "bootstrap", "dispatcher", "worker-0", "worker-1", "worker-2"], env)

        kv_url = f"http://127.0.0.1:{kv_port}"
        disp_url = f"http://127.0.0.1:{disp_port}"
        w_urls = [
            f"http://127.0.0.1:{w0_port}",
            f"http://127.0.0.1:{w1_port}",
            f"http://127.0.0.1:{w2_port}",
        ]

        wait_until(
            "dispatcher + 3 workers healthy in Epoch 1",
            30.0,
            lambda: (
                http_json("GET", f"{disp_url}/v1/status", timeout=2.0)[1].get("active_ring_nodes") == 3
                and all(http_json("GET", f"{u}/healthz", timeout=2.0)[0] == 200 for u in w_urls)
            ),
        )

        # C1: Multi-batch distributed inserts triggering cross-container BatchRemoteAppend, Split, and HeadSync
        tracked_vectors: List[Tuple[int, List[float]]] = []
        for batch_idx in range(4):
            vecs = [make_distinct_vector(batch_idx, j) for j in range(25)]
            code, body = http_json(
                "POST",
                f"{disp_url}/v1/insert",
                {"request_id": f"c1-batch-{batch_idx}", "vectors": vecs},
                timeout=15.0,
            )
            assert code == 200 and body.get("status") == "ok", f"C1 insert failed: {code} {body}"
            vids = body["vids"]
            assert len(vids) == 25
            for vid, v in zip(vids, vecs):
                tracked_vectors.append((int(vid), v))

        # Wait for HeadSync topology convergence across all 3 worker containers
        def heads_converged() -> bool:
            heads = [http_json("GET", f"{u}/healthz", timeout=2.0)[1].get("heads", 0) for u in w_urls]
            return len(set(heads)) == 1 and heads[0] > 0

        wait_until("HeadSync convergence across worker-0..2", 15.0, heads_converged)

        # Verify exact top-1 search reachability across every worker container
        for probe_idx in [0, 33, 67, 99]:
            exp_vid, qvec = tracked_vectors[probe_idx]
            for wi in range(3):
                code, sbody = http_json(
                    "POST",
                    f"{disp_url}/v1/search",
                    {"query": qvec, "k": 5, "target_worker": wi, "allow_failover": False},
                    timeout=5.0,
                )
                assert code == 200, f"C1 search on worker-{wi} failed: {code} {sbody}"
                got_vids = [int(r["vid"]) for r in sbody["results"]]
                assert exp_vid in got_vids, f"C1 VID {exp_vid} missing on worker-{wi}: {got_vids}"

        report["stages"]["C1_bootstrap_insert_split_headsync"] = {
            "passed": True,
            "inserted": len(tracked_vectors),
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        print("  [PASS] C1: Stateless SPB1 bootstrap + cross-container Insert/Split/HeadSync verified.", flush=True)

        # C2: Worker Admission Resource Exhaustion (429), Dropped Reply Timeout (504), & Automatic Failover (200)
        print("=== [3/6] Injecting Worker Admission Overload & Timeout Faults (C2: S1/S3) ===", flush=True)
        t_c2 = time.monotonic()
        _, qvec0 = tracked_vectors[0]

        # S1: Arm resource_exhausted on worker-0
        c_arm, _ = http_json(
            "POST",
            f"{w_urls[0]}/v1/fault/arm",
            {"point": "worker.search.admission", "subject": 0, "occurrence": 1, "count": 100, "action": "resource_exhausted"},
        )
        assert c_arm == 200

        c_429, b_429 = http_json(
            "POST",
            f"{disp_url}/v1/search",
            {"query": qvec0, "k": 5, "target_worker": 0, "allow_failover": False},
        )
        assert c_429 == 429 and b_429.get("code") == "resource_exhausted", f"Expected 429 resource_exhausted, got {c_429} {b_429}"

        # With allow_failover=True, Dispatcher transparently fails over away from overloaded worker-0!
        for _ in range(4):
            c_fo, b_fo = http_json("POST", f"{disp_url}/v1/search", {"query": qvec0, "k": 5, "allow_failover": True})
            assert c_fo == 200 and b_fo.get("status") == "ok", f"Expected failover 200 OK, got {c_fo} {b_fo}"
            assert b_fo.get("routed_worker") in (1, 2)

        http_json("POST", f"{w_urls[0]}/v1/fault/clear", {})

        # S3: Arm dropped reply on worker-0 -> Dispatcher enforces deadline and returns 504 timeout
        c_arm2, _ = http_json(
            "POST",
            f"{w_urls[0]}/v1/fault/arm",
            {"point": "worker.search.drop_reply", "subject": 0, "occurrence": 1, "count": 1, "action": "fail"},
        )
        assert c_arm2 == 200
        c_504, b_504 = http_json(
            "POST",
            f"{disp_url}/v1/search",
            {"query": qvec0, "k": 5, "target_worker": 0, "allow_failover": False, "timeout_ms": 500},
            timeout=5.0,
        )
        assert c_504 == 504 and b_504.get("code") == "timeout", f"Expected 504 timeout, got {c_504} {b_504}"
        http_json("POST", f"{w_urls[0]}/v1/fault/clear", {})

        # Clean retry immediately succeeds
        c_ok, b_ok = http_json(
            "POST",
            f"{disp_url}/v1/search",
            {"query": qvec0, "k": 5, "target_worker": 0, "allow_failover": False},
        )
        assert c_ok == 200 and int(b_ok["results"][0]["vid"]) == tracked_vectors[0][0]
        report["stages"]["C2_worker_overload_timeout_and_failover"] = {
            "passed": True,
            "elapsed_sec": round(time.monotonic() - t_c2, 3),
        }
        print("  [PASS] C2: 429 resource_exhausted, 504 timeout, and 200 failover feedback verified.", flush=True)

        # C3: Storage Transient Busy Retry, Read/Write Outage Attribution, & Idempotent Retry / Conflict (S2, I2, I7)
        print("=== [4/6] Injecting KV Storage Busy, Quorum Outage & Idempotency Conflicts (C3: S2/I2/I7) ===", flush=True)
        t_c3 = time.monotonic()

        # Transient server_is_busy (count=2) is retried transparently by TikvIo
        http_json("POST", f"{kv_url}/v1/fault/configure", {"server_is_busy_count": 2})
        c_busy_ok, b_busy_ok = http_json("POST", f"{disp_url}/v1/search", {"query": qvec0, "k": 5})
        assert c_busy_ok == 200, f"Transient server_is_busy should retry cleanly, got {c_busy_ok} {b_busy_ok}"

        # Full storage read outage MUST NOT return silent empty results; must surface 503 storage_error!
        http_json("POST", f"{kv_url}/v1/fault/configure", {"fail_all_reads": True})
        c_ro, b_ro = http_json("POST", f"{disp_url}/v1/search", {"query": qvec0, "k": 5})
        assert c_ro == 503 and b_ro.get("code") == "storage_error", f"Expected 503 storage_error on read outage, got {c_ro} {b_ro}"
        http_json("POST", f"{kv_url}/v1/fault/clear", {})

        # Full storage write outage fails closed (either 503 storage_error before lease expiry,
        # or 409 lease_fenced once blocked lease renewal expires the write grant!), and retrying
        # the same request_id after recovery converges to identical VIDs!
        outage_vecs = [make_distinct_vector(9, j) for j in range(6)]
        http_json("POST", f"{kv_url}/v1/fault/configure", {"fail_all_writes": True})
        c_wo, b_wo = http_json(
            "POST",
            f"{disp_url}/v1/insert",
            {"request_id": "c3-idem-req", "vectors": outage_vecs, "allow_failover": False},
        )
        assert (c_wo, b_wo.get("code")) in ((409, "lease_fenced"), (503, "storage_error")), (
            f"Expected write outage fail-closed error, got {c_wo} {b_wo}"
        )
        http_json("POST", f"{kv_url}/v1/fault/clear", {})
        wait_until(
            "workers re-acquire healthy lease grants after write outage clears",
            6.0,
            lambda: all(http_json("GET", f"{u}/healthz", timeout=2.0)[0] == 200 for u in w_urls),
        )

        c_r1, b_r1 = http_json("POST", f"{disp_url}/v1/insert", {"request_id": "c3-idem-req", "vectors": outage_vecs})
        c_r2, b_r2 = http_json("POST", f"{disp_url}/v1/insert", {"request_id": "c3-idem-req", "vectors": outage_vecs})
        assert c_r1 == 200 and c_r2 == 200 and b_r1["vids"] == b_r2["vids"], f"Idempotent retry mismatch: {b_r1} vs {b_r2}"
        for vid, v in zip(b_r1["vids"], outage_vecs):
            tracked_vectors.append((int(vid), v))

        # Reusing same request_id with mutated payload MUST return 409 idempotency_conflict!
        mutated_vecs = [list(row) for row in outage_vecs]
        mutated_vecs[0][0] += 123.0
        c_conf, b_conf = http_json("POST", f"{disp_url}/v1/insert", {"request_id": "c3-idem-req", "vectors": mutated_vecs})
        assert c_conf == 409 and b_conf.get("code") == "idempotency_conflict", f"Expected 409 idempotency_conflict, got {c_conf} {b_conf}"
        for changed in (outage_vecs[:-1], outage_vecs + [qvec0]):
            status, reply = http_json("POST", f"{disp_url}/v1/insert",
                                      {"request_id": "c3-idem-req", "vectors": changed})
            assert (status, reply["code"], reply["outcome"]) == (409, "idempotency_conflict", "conflict"), reply

        # Successful posting reads do not imply that visibility metadata was available.
        for op, fault, payload in [
            ("search", "fail_get_substring", {"query": qvec0, "k": 5}),
            ("delete", "fail_put_substring", {"vid": tracked_vectors[0][0]}),
        ]:
            assert http_json("POST", f"{kv_url}/v1/fault/configure", {fault: "v:0:"})[0] == 200
            try:
                status, reply = http_json("POST", f"{disp_url}/v1/{op}", payload, timeout=15)
                assert (status, reply.get("code")) == (503, "storage_error"), (status, reply)
                if op == "delete":
                    assert reply["outcome"] == "unknown", reply
            finally:
                assert http_json("POST", f"{kv_url}/v1/fault/clear", {})[0] == 200
            status, reply = http_json("POST", f"{disp_url}/v1/search", {"query": qvec0, "k": 5})
            assert status == 200 and reply["results"][0]["vid"] == tracked_vectors[0][0], reply

        # Lose a real committed insert reply and resolve the receipt on another worker.
        assert http_json("POST", f"{w_urls[0]}/v1/fault/arm",
                         {"point": "worker.insert.drop_reply", "subject": 0, "action": "fail"})[0] == 200
        lost = {"request_id": "c3-lost", "vectors": [make_distinct_vector(7, 73)]}
        status, reply = http_json("POST", f"{disp_url}/v1/insert",
                                  dict(lost, target_worker=0, timeout_ms=600, allow_failover=False))
        assert (status, reply.get("outcome")) == (504, "unknown"), reply
        rules = http_json("GET", f"{w_urls[0]}/v1/fault/snapshot")[1]["armed_rules"]
        assert any(r["point"] == "worker.insert.drop_reply" and r["injected_hits"] == 1 for r in rules)
        assert http_json("POST", f"{w_urls[0]}/v1/fault/clear", {})[0] == 200
        status, replay = http_json("POST", f"{disp_url}/v1/insert", dict(lost, target_worker=1))
        assert status == 200 and replay["outcome"] == "committed", replay
        status, reply = http_json("POST", f"{disp_url}/v1/insert", dict(lost, target_worker=2))
        assert status == 200 and reply["vids"] == replay["vids"], reply
        tracked_vectors.append((replay["vids"][0], lost["vectors"][0]))

        report["stages"]["C3_storage_outage_and_idempotency"] = {
            "passed": True,
            "elapsed_sec": round(time.monotonic() - t_c3, 3),
        }
        print("  [PASS] C3: Storage busy retry, 503 storage_error attribution, and 409 idempotency fencing verified.", flush=True)

        # C4: Real `docker pause` + Lease Handover (Epoch 1 -> 2) + `docker unpause` Zombie Split-Brain Fencing (G2, E3-E6)
        print("=== [5/6] Injecting Real `docker pause` + Epoch Handover + `docker unpause` Zombie Fencing (C4: G2/E3-E6) ===", flush=True)
        t_c4 = time.monotonic()
        run_cmd(compose_base + ["pause", "worker-2"], env)

        # Targeted search to paused container hits deadline -> 504 timeout, while failover search -> 200 OK
        c_p504, b_p504 = http_json(
            "POST",
            f"{disp_url}/v1/search",
            {"query": qvec0, "k": 5, "target_worker": 2, "allow_failover": False, "timeout_ms": 500},
            timeout=5.0,
        )
        assert c_p504 == 504 and b_p504.get("code") == "timeout", f"Paused container must timeout, got {c_p504} {b_p504}"

        # Evict paused worker-2 -> waits lease_ttl + guard_band (~2.4s) and activates Epoch 2 on [worker-0, worker-1]
        c_rec2, b_rec2 = http_json(
            "POST",
            f"{disp_url}/v1/admin/reconfigure",
            {
                "expected_epoch": 1,
                "slots": ["worker-0:19001", "worker-1:19001", ""],
                "worker_http_endpoints": ["worker-0:9101", "worker-1:9101", ""],
                "vnodes": 64,
                "timeout_sec": 15,
            },
            timeout=20.0,
        )
        assert c_rec2 == 200 and b_rec2.get("epoch") == 2, f"Epoch 2 handover failed: {c_rec2} {b_rec2}"

        # Commit new vectors in Epoch 2 while worker-2 is still paused
        e2_vecs = [make_distinct_vector(11, j) for j in range(10)]
        c_e2, b_e2 = http_json("POST", f"{disp_url}/v1/insert", {"request_id": "c4-epoch2-batch", "vectors": e2_vecs})
        assert c_e2 == 200, f"Epoch 2 insert failed: {c_e2} {b_e2}"
        for vid, v in zip(b_e2["vids"], e2_vecs):
            tracked_vectors.append((int(vid), v))

        # Unpause worker-2 (`SIGCONT`): zombie worker-2 MUST see revoked lease (503 /healthz + 409 lease_fenced on direct write)!
        run_cmd(compose_base + ["unpause", "worker-2"], env)
        wait_until(
            "unpaused zombie worker-2 revokes its lease (/healthz == 503)",
            6.0,
            lambda: http_json("GET", f"{w_urls[2]}/healthz", timeout=2.0)[0] == 503,
        )
        c_zf, b_zf = http_json(
            "POST",
            f"{w_urls[2]}/v1/insert",
            {"request_id": "zombie-attempt", "vectors": [make_distinct_vector(12, 0)]},
            timeout=5.0,
        )
        assert c_zf == 409 and b_zf.get("code") == "lease_fenced", f"Unpaused zombie worker-2 was NOT fenced: {c_zf} {b_zf}"

        report["stages"]["C4_docker_pause_handover_and_zombie_fencing"] = {
            "passed": True,
            "elapsed_sec": round(time.monotonic() - t_c4, 3),
        }
        print("  [PASS] C4: Real `docker pause` eviction + `docker unpause` 409 lease_fenced verified.", flush=True)

        # C5: Hard `docker kill -s SIGKILL` + Empty-Disk Scale-Out (`worker-3`) + Delete + Graceful SIGTERM 0-Wait Surrender
        print("=== [6/6] Injecting `docker kill -s SIGKILL`, Empty-Disk Scale-Out (`worker-3`), Delete & Graceful SIGTERM (C5) ===", flush=True)
        t_c5 = time.monotonic()

        run_cmd(compose_base + ["kill", "-s", "SIGKILL", "worker-1"], env)
        # Direct call through dispatcher before reconfigure (with allow_failover=False, target_worker=1 — re-add temporarily or probe):
        # Probe worker-1 directly or via status: worker-1 port is dead -> failover through dispatcher still works via worker-0!
        c_surv, b_surv = http_json("POST", f"{disp_url}/v1/search", {"query": qvec0, "k": 5, "allow_failover": True})
        assert c_surv == 200 and b_surv.get("routed_worker") == 0, f"Failover after SIGKILL worker-1 failed: {c_surv} {b_surv}"

        # Boot brand-new empty-disk `worker-3` container and reconfigure Epoch 2 -> Epoch 3 (`[worker-0, -, -, worker-3]`)!
        run_cmd(compose_base + ["--profile", "scaleout", "up", "-d", "worker-3"], env)
        w3_url = f"http://127.0.0.1:{w3_port}"

        c_rec3, b_rec3 = http_json(
            "POST",
            f"{disp_url}/v1/admin/reconfigure",
            {
                "expected_epoch": 2,
                "slots": ["worker-0:19001", "", "", "worker-3:19001"],
                "worker_http_endpoints": ["worker-0:9101", "", "", "worker-3:9101"],
                "vnodes": 64,
                "timeout_sec": 15,
            },
            timeout=20.0,
        )
        assert c_rec3 == 200 and b_rec3.get("epoch") == 3, f"Epoch 3 scale-out failed: {c_rec3} {b_rec3}"

        wait_until(
            "empty-disk worker-3 boots from SPB1 + HeadSyncLog and acquires Epoch 3 lease",
            15.0,
            lambda: (
                http_json("GET", f"{w3_url}/healthz", timeout=2.0)[0] == 200
                and http_json("GET", f"{w3_url}/healthz", timeout=2.0)[1].get("grant_epoch") == 3
            ),
        )

        # Verify brand-new empty-disk `worker-3` can find vectors inserted in Epoch 1 AND Epoch 2!
        for check_vid, check_vec in tracked_vectors:
            c_w3, b_w3 = http_json(
                "POST",
                f"{disp_url}/v1/search",
                {"query": check_vec, "k": 5, "target_worker": 3, "allow_failover": False},
                timeout=5.0,
            )
            assert c_w3 == 200, f"worker-3 search failed: {c_w3} {b_w3}"
            w3_vids = [int(r["vid"]) for r in b_w3["results"]]
            assert check_vid in w3_vids, f"Empty-disk worker-3 missing VID {check_vid}: {w3_vids}"

        # Delete a vector through Dispatcher and verify deletion + 404 on duplicate delete!
        del_vid, del_vec = tracked_vectors[-1]
        c_del, b_del = http_json("POST", f"{disp_url}/v1/delete", {"vid": del_vid})
        assert c_del == 200, f"Delete failed: {c_del} {b_del}"
        c_del2, b_del2 = http_json("POST", f"{disp_url}/v1/delete", {"vid": del_vid})
        assert c_del2 == 404 and b_del2.get("code") == "vector_not_found", f"Duplicate delete should return 404, got {c_del2} {b_del2}"

        c_after_del, b_after_del = http_json("POST", f"{disp_url}/v1/search", {"query": del_vec, "k": 5})
        assert c_after_del == 200
        assert del_vid not in [int(r["vid"]) for r in b_after_del["results"]], f"Deleted VID {del_vid} still returned!"

        # Graceful `docker stop worker-3` (SIGTERM) -> cooperative surrender enables sub-second Epoch 3 -> 4 scale-in!
        run_cmd(compose_base + ["stop", "-t", "10", "worker-3"], env)
        t_surr = time.monotonic()
        c_rec4, b_rec4 = http_json(
            "POST",
            f"{disp_url}/v1/admin/reconfigure",
            {
                "expected_epoch": 3,
                "slots": ["worker-0:19001"],
                "worker_http_endpoints": ["worker-0:9101"],
                "vnodes": 64,
                "timeout_sec": 10,
            },
            timeout=15.0,
        )
        surr_sec = time.monotonic() - t_surr
        assert c_rec4 == 200 and b_rec4.get("epoch") == 4, f"Cooperative Epoch 4 scale-in failed: {c_rec4} {b_rec4}"
        assert surr_sec < 1.5, f"Graceful SIGTERM cooperative surrender should activate in <1.5s (vs 2.4s TTL), took {surr_sec:.3f}s"

        # No process is serving this endpoint. The durable roster must remain staged.
        status, reply = http_json("POST", f"{disp_url}/v1/admin/reconfigure", {
            "expected_epoch": 4, "slots": ["offline:19001"],
            "worker_http_endpoints": ["offline:9101"], "vnodes": 64, "timeout_sec": 2,
        })
        assert (status, reply.get("code")) == (503, "unavailable"), (status, reply)
        roster = http_json("GET", f"{disp_url}/v1/status")[1]["roster"]
        assert roster["epoch"] == 5 and not roster["active"], roster

        report["stages"]["C5_sigkill_empty_disk_scaleout_delete_and_sigterm_surrender"] = {
            "passed": True,
            "cooperative_handover_sec": round(surr_sec, 3),
            "elapsed_sec": round(time.monotonic() - t_c5, 3),
        }
        print(f"  [PASS] C5: SIGKILL failover, empty-disk worker-3 scale-out, Delete, and {surr_sec:.3f}s 0-wait SIGTERM surrender verified!", flush=True)

        report["overall_passed"] = True
        if args.output_json:
            out_p = Path(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print("\n=== ALL MULTI-CONTAINER DISTRIBUTED & FAULT-INJECTION STAGES (C1-C5) PASSED! ===", flush=True)
        return 0

    except Exception as exc:
        print(f"\n[FAIL] Multi-container CI failed: {exc}", file=sys.stderr, flush=True)
        logs = subprocess.run(compose_base + ["--profile", "scaleout", "logs", "--tail=80"], env=env, text=True, capture_output=True)
        print("=== CONTAINER LOGS (tail=80) ===\n" + logs.stdout + logs.stderr, file=sys.stderr, flush=True)
        return 1
    finally:
        subprocess.run(compose_base + ["--profile", "scaleout", "down", "-v", "--remove-orphans"], env=env, capture_output=True)
        subprocess.run(["docker", "rmi", "-f", image_tag], env=env, capture_output=True)


if __name__ == "__main__":
    raise SystemExit(main())
