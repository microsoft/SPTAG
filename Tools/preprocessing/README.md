# Centroid Shift Preprocessing (`center_vectors.py`)

[Documentation index](../../docs/README.md) | [Benchmark methodology](../../docs/Benchmarking.md)

`center_vectors.py` translates an `Int8` SPTAG `DEFAULT` binary dataset (`[count][dim][int8 payload]`) by subtracting a global center vector in streaming 1M-vector chunks.

## Why Centroid Shift Matters for Recall

Many production embedding models (e.g., 256D `Int8` normalized embeddings with norm `~121`) exhibit **anisotropic mean bias**: all base vectors sit in a narrow cone around a non-zero mean vector $c$, or the base corpus contains an unshifted bias while the online query encoder emits zero-centered queries (such as `query_fbv94.bin`).

Without centroid shifting:
1. **Query / Base Origin Mismatch**: When queries are zero-centered around the origin while base vectors remain offset by $c$, nearest-neighbor ground truth and graph routing degrade severely.
2. **BKT / RNG Partitioning Collapse**: Balanced K-Means Trees (`SelectHead` / `BuildHead`) and Relative Neighborhood Graph (`RNG`) pruning lose angular resolution when every vector shares a large common offset component.

On the 256D `Int8` `cheqi` dataset (`PostingPageLimit=8`, `MaxCheck=8192`), applying `center_vectors.py --norm_center` increases `Recall@5` from **`~0.85` to `0.94+`** (a **+9 percentage point** jump under identical index parameters).

---

## Binary File Layouts

* **Input / Output Vector File (`DEFAULT` format)**:
  * Standard 32-bit IDs (default): `[count: int32 LE][dim: int32 LE][count * dim bytes of int8]` (`8`-byte header).
  * 64-bit IDs (`--large_id`, matching `large-vid`): `[count: int64 LE][dim: int32 LE][count * dim bytes of int8]` (`12`-byte header).
* **Center File (`center.bin`)**:
  * Headerless raw `dim` bytes (`int8`), representing the per-dimension mean of the source corpus. If `center.bin` does not exist yet, `center_vectors.py` computes it automatically in a streaming pass and writes it to `center_path`.

---

## Usage & Modes

### 1. Normalized Centroid Shift (`--norm_center`) — Recommended for Unshifted Base + Centered Queries

Scales `center.bin` to L2 norm `127.0` (`center = center / ||center||_2 * 127.0`) before subtracting from each base vector and clamping to `[-128, 127]`:

```bash
python3 Tools/preprocessing/center_vectors.py \
  /path/to/vectors.bin.0 \
  /path/to/center.bin \
  /path/to/centered_vectors.bin \
  --norm_center
```

> **Important**: Check whether your query set is already zero-centered before shifting queries!
> * If your query file (e.g. `query_fbv94.bin`) was **already exported with zero-mean centering**, shift **only** the base vectors (`vectors.bin.0 -> centered_vectors.bin`) and query directly with `query_fbv94.bin`.
> * If your query file comes from the **same unshifted distribution** as `vectors.bin.0`, run `center_vectors.py` with the **exact same `center.bin` and flags** on both base vectors and query vectors so L2 distances remain invariant (`||(x - c) - (q - c)||_2 == ||x - q||_2` up to `int8` rounding/clipping).

### 2. Plain Mean Subtraction (Exact L2-Preserving Origin Shift)

Subtracts the raw `int8` mean vector `center.bin` without scaling to `127.0`. When applied to **both** base and query sets using the same `center.bin`, L2 rankings are preserved while centering BKT/TP-Tree splits at the origin:

```bash
# Step 1: Compute center.bin (if absent) and shift base vectors
python3 Tools/preprocessing/center_vectors.py \
  /path/to/raw_base.i8bin \
  /path/to/center.bin \
  /path/to/centered_base.i8bin

# Step 2: Shift raw queries using the exact same center.bin
python3 Tools/preprocessing/center_vectors.py \
  /path/to/raw_query.i8bin \
  /path/to/center.bin \
  /path/to/centered_query.i8bin
```

### 3. Centroid Shift + Re-Normalization (`--norm` for Cosine / InnerProduct)

When building `Cosine` or `InnerProduct` indexes over `Int8` vectors, pass `--norm` to re-normalize each translated vector back onto the radius-`127` sphere (`(x - c) / ||x - c||_2 * 127`):

```bash
python3 Tools/preprocessing/center_vectors.py \
  /path/to/raw_base.i8bin \
  /path/to/center.bin \
  /path/to/centered_norm_base.i8bin \
  --norm
```

---

## Quick Sanity Check Before Full 10M/100M Indexing

Before launching a multi-hour 10M+ SPFresh run, verify coordinate means and norms on the first 10K rows:

```bash
python3 - <<'PY'
import struct, numpy as np

for label, path in [("base", "centered_vectors.bin"), ("query", "query_fbv94.bin")]:
    with open(path, "rb") as f:
        n, d = struct.unpack("<ii", f.read(8))
        sample = np.frombuffer(f.read(min(n, 10000) * d), dtype=np.int8).reshape(-1, d)
    norms = np.linalg.norm(sample.astype(np.float32), axis=1)
    print(f"{label:6s}: rows={n}, dim={d}, mean[:5]={np.round(sample.mean(0)[:5], 2).tolist()}, norm={norms.mean():.2f}")
PY
```
