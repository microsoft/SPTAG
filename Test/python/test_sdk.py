import configparser
import gc
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import SPTAG


class SDKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectors = np.arange(128, dtype=np.float32)[:, None] + np.arange(8, dtype=np.float32)[None, :] / 8
        cls.indexes = {}
        for algorithm in ("BKT", "KDT"):
            index = SPTAG.AnnIndex(algorithm, "Float", 8)
            index.SetBuildParam("DistCalcMethod", "L2", "Index")
            index.SetBuildParam("NumberOfThreads", "1", "Index")
            if not index.Build(cls.vectors, len(cls.vectors), False):
                raise RuntimeError("Building {} failed".format(algorithm))
            cls.indexes[algorithm] = index

    def check_search(self, index):
        for row in (0, 31, 63):
            ids, distances, metadata, relaxed = index.Search(self.vectors[row], 3)
            self.assertEqual(len(ids), 3)
            self.assertEqual(len(distances), 3)
            self.assertEqual(ids[0], row)
            self.assertEqual(distances[0], 0)
            self.assertEqual(metadata, [None] * 3)
            self.assertEqual(relaxed, [False] * 3)

    def test_bkt_and_kdt_search_result_contract(self):
        for algorithm, index in self.indexes.items():
            with self.subTest(algorithm=algorithm):
                self.check_search(index)

    def test_save_load_and_repeat_search(self):
        for algorithm, index in self.indexes.items():
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory(prefix="sptag-sdk-test-") as directory:
                path = str(Path(directory) / "index")
                self.assertTrue(index.Save(path))
                loaded = SPTAG.AnnIndex.Load(path)
                self.assertTrue(loaded.ReadyToServe())
                self.check_search(loaded)
                self.check_search(loaded)

    def test_metadata_is_returned_as_bytes(self):
        index = SPTAG.AnnIndex("BKT", "Float", 8)
        index.SetBuildParam("DistCalcMethod", "L2", "Index")
        index.SetBuildParam("NumberOfThreads", "1", "Index")
        metadata = "".join("document-{}\n".format(row) for row in range(len(self.vectors))).encode("utf-8")
        self.assertTrue(index.BuildWithMetaData(self.vectors, metadata, len(self.vectors), False, False))
        ids, distances, values, relaxed = index.SearchWithMetaData(self.vectors[31], 3)
        self.assertEqual(ids[0], 31)
        self.assertEqual(distances[0], 0)
        self.assertEqual(values[0].rstrip(b"\n"), b"document-31")
        self.assertTrue(all(isinstance(value, bytes) for value in values))
        self.assertEqual(relaxed, [False] * 3)

    def test_repeated_result_lifetimes(self):
        for _ in range(500):
            ids, distances, metadata, relaxed = self.indexes["BKT"].Search(self.vectors[0], 3)
            self.assertEqual(metadata, [None] * 3)
            self.assertTrue(all(isinstance(value, bool) for value in relaxed))
        del ids, distances, metadata, relaxed
        gc.collect()

    def test_wrong_buffer_size_is_rejected(self):
        index = SPTAG.AnnIndex("BKT", "Float", 8)
        self.assertFalse(index.Build(self.vectors.astype(np.float64), len(self.vectors), False))

    def test_binary_metadata_offsets_and_lambda_filter(self):
        index = SPTAG.AnnIndex("BKT", "Float", 8)
        index.SetBuildParam("DistCalcMethod", "L2", "Index")
        index.SetBuildParam("NumberOfThreads", "1", "Index")
        index.SetBuildParam("MaxCheck", "1024", "Index")

        base_n = 100
        base_vecs = self.vectors[:base_n].copy()
        # Craft raw 8-byte binary payloads explicitly containing 0x0a ('\n') and 0x00 bytes
        base_ts = [1700000000 + row * 256 + (0x0A if row % 2 == 0 else 0x00) for row in range(base_n)]
        meta_blob = b"".join(struct.pack("<q", ts) for ts in base_ts)
        offsets = np.arange(0, (base_n + 1) * 8, 8, dtype=np.uint64)
        self.assertTrue(index.BuildWithMetaData(base_vecs, meta_blob, offsets, base_n, False, False))
        del meta_blob
        gc.collect()

        # Dynamically append more vectors with binary metadata
        extra_vecs = self.vectors[base_n:120].copy()
        extra_ts = [1800000000 + i * 256 + 0x0A for i in range(20)]
        extra_blob = b"".join(struct.pack("<q", ts) for ts in extra_ts)
        extra_offsets = np.arange(0, 21 * 8, 8, dtype=np.uint64)
        self.assertTrue(index.AddWithMetaData(extra_vecs, extra_blob, extra_offsets, 20, False, False))

        # 1. Top-K SearchWithFilter using Python lambda over opaque bytes
        def recent_or_div20(raw: bytes) -> bool:
            (ts,) = struct.unpack("<q", raw)
            if ts >= 1800000000:
                return True
            row_idx = (ts - 1700000000) >> 8
            return row_idx % 20 == 0

        ids, dists, metas, relaxed = index.SearchWithFilter(self.vectors[21], 4, True, recent_or_div20, 1024, 0)
        self.assertEqual(ids, [20, 40, 0, 60])
        self.assertEqual(struct.unpack("<q", metas[0])[0], base_ts[20])

        # 2. Fewer than K matching candidates returns exact matched subset (no -1 padding)
        ids_sub, _, metas_sub, _ = index.SearchWithFilter(
            self.vectors[119], 10, True, lambda raw: struct.unpack("<q", raw)[0] >= 1800000000 + 18 * 256
        )
        self.assertEqual(ids_sub, [119, 118])
        self.assertEqual(len(metas_sub), 2)

        # 3. 0 matching candidates returns empty lists cleanly
        ids_empty, dists_empty, metas_empty, _ = index.SearchWithFilter(
            self.vectors[0], 5, True, lambda _raw: False, 64, 0
        )
        self.assertEqual(ids_empty, [])
        self.assertEqual(dists_empty, [])
        self.assertEqual(metas_empty, [])

        # 4. Streaming GetIterator with lambda survives temporary query array GC
        temp_query = self.vectors[0].copy()
        it = index.GetIterator(temp_query, recent_or_div20, 1024, 0)
        del temp_query
        gc.collect()
        b1_ids, _, b1_metas, _ = it.Next(2)
        b2_ids, _, b2_metas, _ = it.Next(2)
        it.Close()
        self.assertEqual(b1_ids + b2_ids, [0, 20, 40, 60])
        self.assertEqual(len(b1_metas) + len(b2_metas), 4)

        # 5. Python exceptions raised inside the callback propagate cleanly
        def broken_filter(_raw: bytes) -> bool:
            raise ValueError("application predicate error")

        with self.assertRaisesRegex(ValueError, "application predicate error"):
            index.SearchWithFilter(self.vectors[0], 3, False, broken_filter)

    def test_spann_fileio_filter_and_posting_limit(self):
        with tempfile.TemporaryDirectory(prefix="sptag-py-spann-filter-") as directory:
            idx_dir = str(Path(directory) / "spann_idx")
            n = 64
            vecs = self.vectors[:n].copy()
            meta_blob = b"".join(struct.pack("<q", 1000 + i) for i in range(n))
            offsets = np.arange(0, (n + 1) * 8, 8, dtype=np.uint64)

            index = SPTAG.AnnIndex("SPANN", "Float", 8)
            index.SetBuildParam("IndexDirectory", idx_dir, "Base")
            index.SetBuildParam("IndexAlgoType", "BKT", "Base")
            index.SetBuildParam("DistCalcMethod", "L2", "Base")
            index.SetBuildParam("ValueType", "Float", "Base")
            index.SetBuildParam("isExecute", "true", "SelectHead")
            index.SetBuildParam("SelectHeadType", "Random", "SelectHead")
            index.SetBuildParam("Ratio", "0.25", "SelectHead")
            index.SetBuildParam("NumberOfThreads", "1", "SelectHead")
            index.SetBuildParam("isExecute", "true", "BuildHead")
            index.SetBuildParam("NumberOfThreads", "1", "BuildHead")
            index.SetBuildParam("isExecute", "true", "BuildSSDIndex")
            index.SetBuildParam("BuildSsdIndex", "true", "BuildSSDIndex")
            index.SetBuildParam("Storage", "FILEIO", "BuildSSDIndex")
            index.SetBuildParam("Layers", "2", "BuildSSDIndex")
            index.SetBuildParam("ShareDB", "true", "BuildSSDIndex")
            index.SetBuildParam("NumberOfThreads", "1", "BuildSSDIndex")
            index.SetBuildParam("SearchThreadNum", "1", "BuildSSDIndex")
            index.SetBuildParam("AppendThreadNum", "1", "BuildSSDIndex")
            index.SetBuildParam("StartFileSizeGB", "1", "BuildSSDIndex")
            index.SetBuildParam("Update", "true", "BuildSSDIndex")
            index.SetBuildParam("ExcludeHead", "false", "BuildSSDIndex")
            index.SetBuildParam("ReplicaCount", "2", "BuildSSDIndex")
            index.SetBuildParam("InternalResultNum", "8", "BuildSSDIndex")
            index.SetBuildParam("SearchInternalResultNum", "4", "BuildSSDIndex")
            index.SetBuildParam("FilterPostingLimit", "16", "BuildSSDIndex")
            index.SetBuildParam("MaxID", "1000", "BuildSSDIndex")

            self.assertTrue(index.BuildWithMetaData(vecs, meta_blob, offsets, n, False, False))
            self.assertTrue(index.Save(idx_dir))
            del index

            loaded = SPTAG.AnnIndex.Load(idx_dir)
            self.assertTrue(loaded.ReadyToServe())
            ids, _, metas, _ = loaded.SearchWithFilter(
                vecs[10], 3, True, lambda raw: (struct.unpack("<q", raw)[0] - 1000) % 5 == 0, 256, 16
            )
            self.assertEqual(ids, [10, 5, 15])
            self.assertEqual([struct.unpack("<q", m)[0] for m in metas], [1010, 1005, 1015])


class ExampleTest(unittest.TestCase):
    script = Path(__file__).resolve().parents[2] / "Examples" / "python" / "quickstart.py"

    def run_example(self, *args):
        return subprocess.run(
            [sys.executable, str(self.script), *map(str, args)],
            capture_output=True, text=True, timeout=60, check=False,
        )

    def test_own_data_and_independent_process_reload(self):
        with tempfile.TemporaryDirectory(prefix="sptag-own-data-") as directory:
            root = Path(directory)
            vectors = np.array([[0, 0], [1, 0], [0, 2], [3, 3]], dtype=np.float32)
            np.save(root / "vectors.npy", vectors)
            np.save(root / "queries.npy", vectors[:1])
            ids = ["doc-A", "doc-B", "doc-C", "doc-D"]
            (root / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
            index = root / "output"
            build = self.run_example(
                "--index", index, "--vectors", root / "vectors.npy",
                "--ids", root / "ids.json", "--queries", root / "queries.npy", "--k", 3,
            )
            load = self.run_example("--index", index, "--load", "--queries", root / "queries.npy", "--k", 3)
            for operation, result in (("build", build), ("load", load)):
                with self.subTest(operation=operation):
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["neighbors"][0], {"id": "doc-A", "row_id": 0, "distance": 0.0})
                    self.assertEqual(len(rows[0]["neighbors"]), 3)
            self.assertTrue((index / "index" / "indexloader.ini").is_file())
            self.assertEqual(json.loads((index / "ids.json").read_text(encoding="utf-8")), ids)
            repeated = self.run_example("--index", index)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("Output exists", repeated.stderr)

    def test_spann_disk_build_and_independent_process_reload(self):
        with tempfile.TemporaryDirectory(prefix="sptag-spann-example-") as directory:
            index = Path(directory) / "output"
            build = self.run_example("--algorithm", "SPANN", "--index", index)
            self.assertEqual(build.returncode, 0, build.stderr + build.stdout)
            postings = list((index / "index").glob("SPTAGFullList.bin*"))
            self.assertTrue(postings, "SPANN must create on-disk postings")
            self.assertTrue(all(path.stat().st_size > 0 for path in postings))
            config = configparser.ConfigParser()
            with (index / "index" / "indexloader.ini").open(encoding="utf-8") as loader:
                config.read_file(loader)
            self.assertEqual(config["Index"]["IndexAlgoType"], "SPANN")
            self.assertEqual(config["BuildSSDIndex"]["Storage"], "STATIC")
            self.assertEqual(config["BuildSSDIndex"]["Layers"], "1")
            load = self.run_example("--index", index, "--load", "--queries", index / "queries.npy")
            for operation, result in (("build", build), ("load", load)):
                with self.subTest(operation=operation):
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
                    self.assertEqual(len(rows), 3)
                    for expected, row in zip((0, 31, 63), rows):
                        self.assertEqual(row["neighbors"][0], {
                            "id": "document-{}".format(expected), "row_id": expected, "distance": 0.0,
                        })
                        self.assertEqual(len(row["neighbors"]), 3)

    def test_invalid_inputs_fail_before_creating_output(self):
        with tempfile.TemporaryDirectory(prefix="sptag-invalid-data-") as directory:
            root = Path(directory)
            valid = np.zeros((4, 2), dtype=np.float32)
            np.save(root / "valid.npy", valid)
            np.save(root / "double.npy", valid.astype(np.float64))
            np.save(root / "flat.npy", valid.reshape(-1))
            np.save(root / "empty.npy", np.zeros((0, 2), dtype=np.float32))
            np.save(root / "nonfinite.npy", np.full((4, 2), np.nan, dtype=np.float32))
            np.save(root / "wrong-dimension.npy", np.zeros((1, 3), dtype=np.float32))
            (root / "duplicate-ids.json").write_text(json.dumps(["same"] * 4), encoding="utf-8")
            (root / "short-ids.json").write_text(json.dumps(["one"]), encoding="utf-8")
            cases = [
                (["--vectors", root / "double.npy"], "finite float32"),
                (["--vectors", root / "flat.npy"], "two-dimensional"),
                (["--vectors", root / "empty.npy"], "two-dimensional"),
                (["--vectors", root / "nonfinite.npy"], "finite float32"),
                (["--vectors", root / "missing.npy"], "No such file"),
                (["--vectors", root / "valid.npy", "--queries", root / "wrong-dimension.npy"], "dimensions must match"),
                (["--vectors", root / "valid.npy", "--ids", root / "duplicate-ids.json"], "unique"),
                (["--vectors", root / "valid.npy", "--ids", root / "short-ids.json"], "one entry per vector"),
                (["--k", 0], "must be positive"),
                (["--vectors", root / "valid.npy", "--k", 5], "must not exceed"),
                (["--load"], "requires --queries"),
                (["--load", "--vectors", root / "valid.npy"], "cannot be combined"),
                (["--ids", root / "short-ids.json"], "requires --vectors"),
            ]
            for algorithm in ("BKT", "SPANN"):
                for number, (args, message) in enumerate(cases):
                    with self.subTest(algorithm=algorithm, args=args):
                        output = root / "output-{}-{}".format(algorithm, number)
                        result = self.run_example("--algorithm", algorithm, "--index", output, *args)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(message, result.stderr)
                        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
