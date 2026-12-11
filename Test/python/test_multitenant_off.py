# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Verify MULTITENANT=OFF builds preserve legacy server behavior and reject tenant RPCs."""

import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import SPTAG


def _find_bin_dir() -> Path:
    sptag_file = getattr(SPTAG, "__file__", None)
    if sptag_file:
        return Path(sptag_file).resolve().parent
    return (Path(__file__).resolve().parents[2] / "Release").resolve()


def _reserve_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class MultiTenantOffServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin_dir = _find_bin_dir()
        cls.server_bin = cls.bin_dir / "server"
        if (cls.bin_dir / "tenanttool").exists():
            raise unittest.SkipTest("Binary directory was built with MULTITENANT=ON; covered by tenant_smoke.py.")
        if not cls.server_bin.is_file():
            raise unittest.SkipTest(f"server binary not built in {cls.bin_dir}")
        if str(cls.bin_dir) not in sys.path:
            sys.path.insert(0, str(cls.bin_dir))
        try:
            import SPTAGClient  # type: ignore
        except ImportError as exc:
            raise unittest.SkipTest(f"SPTAGClient wrapper not built in {cls.bin_dir}: {exc}")
        cls.client_module = SPTAGClient

    def test_multitenant_root_config_is_rejected_when_feature_disabled(self):
        port = _reserve_loopback_port()
        with tempfile.TemporaryDirectory(prefix="sptag-mt-off-cfg-") as tmp:
            work = Path(tmp)
            cfg = work / "mt_server.ini"
            cfg.write_text(
                f"[Service]\nListenAddr=127.0.0.1\nListenPort={port}\n"
                f"ThreadNumber=1\nSocketThreadNumber=1\n"
                f"[MultiTenant]\nRoot={work / 'node'}\n",
                encoding="utf-8",
            )
            env = dict(os.environ, OMP_NUM_THREADS="1")
            proc = subprocess.run(
                [str(self.server_bin), "-m", "socket", "-c", str(cfg)],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            self.assertNotEqual(proc.returncode, 0, combined)
            self.assertIn("MultiTenant.Root requires a MULTITENANT build", combined)

    def test_legacy_server_serves_queries_and_rejects_tenant_rpcs(self):
        port = _reserve_loopback_port()
        with tempfile.TemporaryDirectory(prefix="sptag-mt-off-legacy-") as tmp:
            work = Path(tmp)
            idx_dir = work / "bkt_index"
            vectors = np.arange(64 * 4, dtype=np.float32).reshape(64, 4)
            index = SPTAG.AnnIndex("BKT", "Float", 4)
            index.SetBuildParam("DistCalcMethod", "L2", "Index")
            index.SetBuildParam("NumberOfThreads", "1", "Index")
            self.assertTrue(index.Build(vectors, len(vectors), False))
            self.assertTrue(index.Save(str(idx_dir)))

            cfg = work / "legacy_server.ini"
            cfg.write_text(
                f"[Service]\nListenAddr=127.0.0.1\nListenPort={port}\n"
                f"ThreadNumber=1\nSocketThreadNumber=1\n"
                f"[QueryConfig]\nDefaultMaxResultNumber=3\n"
                f"[Index]\nList=BKT\n"
                f"[Index_BKT]\nIndexFolder={idx_dir}\n",
                encoding="utf-8",
            )
            env = dict(os.environ, OMP_NUM_THREADS="1")
            server = subprocess.Popen(
                [str(self.server_bin), "-m", "socket", "-c", str(cfg)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            client = None
            try:
                client = self.client_module.AnnClient("127.0.0.1", str(port))
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    self.assertIsNone(server.poll(), "Legacy server exited prematurely")
                    if client.IsConnected():
                        break
                    time.sleep(0.05)
                self.assertTrue(client.IsConnected(), "Client did not connect to legacy server")
                client.SetTimeoutMilliseconds(5000)

                q0 = vectors[0].tobytes()
                seed_bytes = vectors.tobytes()
                self.assertEqual(
                    client.CreateTenant("t1", seed_bytes, 64, 4, "Float", "L2")["status_name"],
                    "Socket_UnsupportedRequest",
                )
                self.assertEqual(
                    client.SearchTenant("t1", q0, 3, "Float")["status_name"],
                    "Socket_UnsupportedRequest",
                )
                self.assertEqual(
                    client.InsertTenant("t1", q0, 1, "Float")["status_name"],
                    "Socket_UnsupportedRequest",
                )
                self.assertEqual(
                    client.DeleteTenantVector("t1", 0)["status_name"],
                    "Socket_UnsupportedRequest",
                )
                self.assertEqual(
                    client.DeleteTenant("t1")["status_name"],
                    "Socket_UnsupportedRequest",
                )

                # Legacy single-index search must remain unaffected after rejected tenant RPCs.
                legacy = client.Search(q0, 3, "Float", False)
                self.assertEqual(len(legacy), 4)
                self.assertEqual(legacy[0][0], 0)
                self.assertAlmostEqual(legacy[1][0], 0.0, places=5)

                q7 = struct.pack("<4f", *vectors[7].tolist())
                legacy7 = client.Search(q7, 3, "Float", False)
                self.assertEqual(legacy7[0][0], 7)
                self.assertAlmostEqual(legacy7[1][0], 0.0, places=5)
            finally:
                del client
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    unittest.main()
