from array import array
import gc
from pathlib import Path
import struct
import tempfile
import unittest

import SPTAG


class PythonFilterSDKTest(unittest.TestCase):
    @staticmethod
    def make_vectors(count: int, dim: int = 8) -> array:
        vals = []
        for row in range(count):
            for col in range(dim):
                vals.append(float(row) + float(col) / 8.0)
        return array("f", vals)

    def test_bkt_binary_metadata_and_lambda_filter(self):
        dim = 8
        base_n = 100
        vecs = self.make_vectors(120, dim)

        index = SPTAG.AnnIndex("BKT", "Float", dim)
        index.SetBuildParam("DistCalcMethod", "L2", "Index")
        index.SetBuildParam("NumberOfThreads", "1", "Index")
        index.SetBuildParam("MaxCheck", "1024", "Index")

        # Binary metadata explicitly containing 0x0A ('\n') and 0x00 bytes
        base_ts = [1700000000 + row * 256 + (0x0A if row % 2 == 0 else 0x00) for row in range(base_n)]
        meta_blob = b"".join(struct.pack("<q", ts) for ts in base_ts)
        offsets = array("Q", (i * 8 for i in range(base_n + 1)))
        self.assertTrue(index.BuildWithMetaData(vecs[: base_n * dim], meta_blob, offsets, base_n, False, False))
        del meta_blob
        gc.collect()

        extra_ts = [1800000000 + i * 256 + 0x0A for i in range(20)]
        extra_blob = b"".join(struct.pack("<q", ts) for ts in extra_ts)
        extra_offsets = array("Q", (i * 8 for i in range(21)))
        self.assertTrue(
            index.AddWithMetaData(vecs[base_n * dim : 120 * dim], extra_blob, extra_offsets, 20, False, False)
        )

        def predicate(raw: bytes) -> bool:
            (ts,) = struct.unpack("<q", raw)
            if ts >= 1800000000:
                return True
            row_idx = (ts - 1700000000) >> 8
            return row_idx % 20 == 0

        q21 = vecs[21 * dim : 22 * dim]
        ids, _, metas, _ = index.SearchWithFilter(q21, 4, True, predicate, 1024, 0)
        self.assertEqual(ids, [20, 40, 0, 60])
        self.assertEqual(struct.unpack("<q", metas[0])[0], base_ts[20])

        # Fewer than K matches returns exact matched count without -1 padding
        q119 = vecs[119 * dim : 120 * dim]
        ids_sub, _, metas_sub, _ = index.SearchWithFilter(
            q119, 10, True, lambda raw: struct.unpack("<q", raw)[0] >= 1800000000 + 18 * 256
        )
        self.assertEqual(ids_sub, [119, 118])
        self.assertEqual(len(metas_sub), 2)

        # 0 matches returns empty lists
        q0 = vecs[0:dim]
        ids_empty, dists_empty, metas_empty, _ = index.SearchWithFilter(q0, 5, True, lambda _raw: False, 64, 0)
        self.assertEqual(ids_empty, [])
        self.assertEqual(dists_empty, [])
        self.assertEqual(metas_empty, [])

        # Iterator holds its own copy of the target vector across GC cycles
        temp_q = array("f", vecs[0:dim])
        it = index.GetIterator(temp_q, predicate, 1024, 0)
        del temp_q
        gc.collect()
        b1_ids, _, b1_metas, _ = it.Next(2)
        b2_ids, _, b2_metas, _ = it.Next(2)
        it.Close()
        self.assertEqual(b1_ids + b2_ids, [0, 20, 40, 60])
        self.assertEqual(len(b1_metas) + len(b2_metas), 4)

        # Exceptions inside Python callback propagate cleanly
        def broken(_raw: bytes) -> bool:
            raise ValueError("application predicate error")

        with self.assertRaisesRegex(ValueError, "application predicate error"):
            index.SearchWithFilter(q0, 3, False, broken)

    def test_spann_fileio_multilayer_filter_and_posting_limit(self):
        dim = 8
        n = 64
        vecs = self.make_vectors(n, dim)
        meta_blob = b"".join(struct.pack("<q", 1000 + i) for i in range(n))
        offsets = array("Q", (i * 8 for i in range(n + 1)))

        with tempfile.TemporaryDirectory(prefix="sptag-py-spann-filter-") as directory:
            idx_dir = str(Path(directory) / "spann_idx")
            index = SPTAG.AnnIndex("SPANN", "Float", dim)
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
            q10 = vecs[10 * dim : 11 * dim]
            ids, _, metas, _ = loaded.SearchWithFilter(
                q10, 3, True, lambda raw: (struct.unpack("<q", raw)[0] - 1000) % 5 == 0, 256, 16
            )
            self.assertEqual(ids, [10, 5, 15])
            self.assertEqual([struct.unpack("<q", m)[0] for m in metas], [1010, 1005, 1015])


if __name__ == "__main__":
    unittest.main()
