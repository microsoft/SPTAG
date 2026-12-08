# Centroid Shift Preprocessing (`center_vectors.py`)

[Documentation index](../../docs/README.md) | [Benchmark methodology](../../docs/Benchmarking.md)

`center_vectors.py` translates an `Int8` SPTAG `DEFAULT` binary dataset (`[count][dim][int8 payload]`) by subtracting the corpus mean vector $c$ in streaming 1M-vector chunks so the base point cloud is centered at the origin `(0, 0, ..., 0)`.

---

## 1. When Should You Apply Centroid Shift?

Run the quick 5-second diagnostic below on a 10K-row sample of your base vectors before building an index. Apply centroid shift whenever **`||mean(base)||_2` is non-trivial relative to `mean(||x||_2)`** (for example, on `Int8` embeddings with per-vector norm `~121`, a corpus mean norm `||mean(base)||_2 >= 15` indicates strong anisotropic cone bias):

```bash
python3 - <<'PY'
import struct, numpy as np

with open("vectors.bin.0", "rb") as f:
    n, d = struct.unpack("<ii", f.read(8))
    sample = np.frombuffer(f.read(min(n, 10000) * d), dtype=np.int8).reshape(-1, d).astype(np.float32)

vec_norm = np.linalg.norm(sample, axis=1).mean()
mean_norm = np.linalg.norm(sample.mean(axis=0))
print(f"rows={n}, dim={d} | mean(||x||)={vec_norm:.2f}, ||mean(x)||={mean_norm:.2f} (bias ratio={mean_norm/vec_norm:.1%})")
PY
```

* **Why unshifted bias hurts SPANN**: When all base vectors share a non-zero offset $c$, Balanced K-Means Trees (`SelectHead` / `BuildHead`), TP-Trees, and Relative Neighborhood Graph (`RNG`) pruning spend capacity on the shared offset direction instead of separating angular neighbors.

---

## 2. Core Rule: Shift Base by Plain Mean + Use `InnerProduct` (Ground Truth Invariant!)

When you shift **only the base vectors** by the raw corpus mean $c$ (`x' = x - c`, **without** `--norm_center` and **without** `--norm`), **always pair it with `DistCalcMethod=InnerProduct` — do NOT use `L2` with unshifted queries**:

### Why `InnerProduct` Preserves Exact Ground Truth
For any query vector $q$, subtracting $c$ from every base vector $x$ shifts all inner products by the **exact same query-only constant** $\langle q, c \rangle$:

$$\langle q,\; x - c \rangle = \langle q, x \rangle - \underbrace{\langle q, c \rangle}_{\text{constant across all } x}$$

1. **Exact Ground-Truth Invariance (`100%` overlap)**: For every query $q$, the exact Top-$K$ ranking over `x' = x - c` under `InnerProduct` is **mathematically identical** to the unshifted `InnerProduct` Ground Truth (up to `int8` clamping if any coordinate saturates `[-128, 127]`).
2. **Zero Query Preprocessing Needed**: Online queries `q` are **not** modified at query time.
3. **Higher SPANN Recall than `L2`**: Removing the shared offset $c$ eliminates the positive common-mode inner-product floor $\langle x_1, x_2 \rangle$ between candidate heads during `RNG` graph & posting pruning (`rng_factor * nn_dist <= cand_dist`), substantially improving Recall (`+3.5` to `+4.5` percentage points over `L2` at the same `SearchInternalResultNum` against the original unshifted Ground Truth).

### Why `L2` Breaks Ground Truth Unless Queries Are Also Shifted
Under `L2`, shifting only the base vectors changes the distance objective:

$$\|(x - c) - q\|_2^2 = \|x - (q + c)\|_2^2 \neq \|x - q\|_2^2$$

* Evaluating `x - c` against raw `q` under `L2` searches around `q + c` instead of `q` (collapsing true Recall against the unshifted Ground Truth to `< 5%`).
* If you must use `L2`, you **must** shift both base vectors and query vectors by the exact same `center.bin` (`||(x - c) - (q - c)||_2 == ||x - q||_2`), and even then `InnerProduct` on plain-centered base vectors achieves higher Recall at every `SearchInternalResultNum` budget.

---

## 3. Recommended Workflow (Plain Mean Shift + `InnerProduct`)

### Step 1: Shift Base Vectors by Plain Corpus Mean (No `--norm_center`, No `--norm`)

```bash
# Computes center.bin (if absent) in streaming 1M-row chunks and writes x' = clip(x - center, -128, 127)
python3 Tools/preprocessing/center_vectors.py \
  /path/to/vectors.bin.0 \
  /path/to/center.bin \
  /path/to/plain_centered_vectors.bin
```

> **Avoid `--norm_center` and `--norm` for Ground-Truth-preserving indexing**:
> * `--norm_center` scales `center.bin` up to L2 norm `127.0` (`center / ||center|| * 127`), which **overshoots** the true origin whenever `||center|| < 127` (e.g. turning a `25`-norm mean offset into an `86`-norm opposite offset and degrading `RNG` pruning under `InnerProduct`).
> * `--norm` rescales each shifted vector `x - c` by `127 / ||x - c||`, which is a non-linear per-vector scaling that alters the original Top-$K$ Ground Truth. Only use `--norm` if you intentionally want to define a new `Cosine` similarity space around the shifted origin.

### Step 2: Configure SPANN / SPFresh with `DistCalcMethod=InnerProduct`

Query directly with your original unshifted `QueryPath` and evaluate against the original unshifted `InnerProduct` Ground Truth:

```ini
[Benchmark]
VectorPath=/path/to/plain_centered_vectors.bin
QueryPath=/path/to/raw_queries.bin
DistMethod=InnerProduct
ValueType=Int8
Dimension=256

[BuildHead]
MaxCheck=8192

[BuildSSDIndex]
Storage=FILEIO
PostingPageLimit=8
SearchPostingPageLimit=8
BufferLength=8
InternalResultNum=64
SearchInternalResultNum=128
MaxCheck=8192
```

*(Tip: On high-dimensional `256D Int8` semantic embeddings with tight nearest-neighbor distance contrast $d_{100}/d_1 \approx 1.25$, increase `SearchInternalResultNum` from SIFT10M's `64` to `128–192` to reach `0.93–0.95+` `Recall@5`.)*

---

## 4. Binary File Layouts & CLI Flags Reference

* **Input / Output Vector File (`DEFAULT` format)**:
  * Standard 32-bit IDs (default): `[count: int32 LE][dim: int32 LE][count * dim bytes of int8]` (`8`-byte header).
  * 64-bit IDs (`--large_id`, matching `large-vid`): `[count: int64 LE][dim: int32 LE][count * dim bytes of int8]` (`12`-byte header).
* **Center File (`center.bin`)**:
  * Headerless raw `dim` bytes (`int8`), storing the rounded per-dimension mean of the source corpus. Automatically computed in bounded memory (`1M` rows/chunk) if `center_path` does not exist yet.
* **Optional Flags**:
  * `--large_id`: Read and write 12-byte `[int64 count, int32 dim]` headers.
  * `--norm`: Re-normalize each `(x - c)` to norm `127` (changes Ground Truth; only for defining a new centered-Cosine metric).
  * `--norm_center`: Scale `center.bin` to norm `127` before subtracting (legacy flag for synthetic OOD shift experiments; do **not** use for standard origin centering).
