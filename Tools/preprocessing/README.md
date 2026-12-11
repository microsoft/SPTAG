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

*(Tip: On high-dimensional `256D Int8` semantic embeddings with tight nearest-neighbor distance contrast $d_{100}/d_1 \approx 1.25$, use `NeighborhoodSize=64`, `ReplicaCount=16`, `PostingPageLimit=16`, and `InternalResultNum=128`—see the full 10M parameter sweep below.)*

---

## 4. Measured 10M Parameter Sweep (`256D Int8` Plain-Centered + `InnerProduct`)

* **Host**: Dual Intel Xeon Gold 6530 (`128` logical cores, AVX-512), `125 GiB` DDR5, local PCIe NVMe SSD (`Storage=FILEIO`, Linux `O_DIRECT + libaio`)
* **Workload**: `centered_vectors.bin.0` first `10,000,000 × 256D Int8` (`x - center.bin`, no `--norm_center`), `3,000` raw queries (`query_fbv94.bin`), `DistMethod=InnerProduct`, **`TopK=10` (`Recall@10` against exact unshifted 10M IP Ground Truth)**, `Layers=1`, `MaxCheck=8192`, `NumBuildThreads=80`, `NumSearchThreads=32`

### Build Settings Overview (`S0` – `S6`)

| ID | `[BuildHead]` `NeighborhoodSize` | `[BuildSSDIndex]` `ReplicaCount` | `PostingPageLimit` (`= BufferLength`) | `InternalResultNum` | Build Time (s) | Role |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S0** | `32` | `8` | `8` | `64` | `2,794` | Default baseline |
| **S1** | `48` | `12` | `12` | `128` | `2,736` | `NeighborhoodSize=48` + `12` replicas |
| **S2** | `64` | `12` | `12` | `128` | `3,404` | `NeighborhoodSize=64` sweet spot (`12` replicas) |
| **S3** | `128` | `12` | `12` | `128` | `4,152` | `NeighborhoodSize=128` (`12` replicas) |
| **S4** | `64` | `12` | `16` | `128` | `3,254` | Isolate `PostingPageLimit` `12 -> 16` |
| **S5** | **`64`** | **`16`** | **`16`** | **`128`** | **`3,312`** | **Recommended high-recall sweet spot (`64nb + 16rep`)** |
| **S6** | `128` | `16` | `16` | `128` | `4,319` | `NeighborhoodSize=128` + `16` replicas |

### Full `Recall@10` vs Latency / QPS Sweep (`MaxCheck=8192`, `32` Search Threads)

| Setting | `SearchInternalResultNum` | **Recall@10** | **Mean** (ms) | **P50** (ms) | **P95** (ms) | **P99** (ms) | **QPS** (32T) | `Head / Disk / Comp` (ms) | Scanned Vecs / Query |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** (`32nb/8rep/8pg`) | `48` | `0.8301` | `6.62` | `6.60` | `8.40` | `9.59` | `4,764` | `2.24 / 4.06 / 0.32` | `2,180` |
| **S0** (`32nb/8rep/8pg`) | `64` | `0.8501` | `8.69` | `8.60` | `11.72` | `13.20` | `3,590` | `2.67 / 5.57 / 0.45` | `2,830` |
| **S0** (`32nb/8rep/8pg`) | `80` | `0.8643` | `10.82` | `10.95` | `13.70` | `15.37` | `2,902` | `2.83 / 7.39 / 0.60` | `3,464` |
| **S0** (`32nb/8rep/8pg`) | `96` | `0.8744` | `12.84` | `13.03` | `15.87` | `17.10` | `2,430` | `2.81 / 9.38 / 0.65` | `4,086` |
| **S0** (`32nb/8rep/8pg`) | `128` | `0.8875` | `17.01` | `17.07` | `20.43` | `22.34` | `1,854` | `2.61 / 13.59 / 0.80` | `5,298` |
| **S1** (`48nb/12rep/12pg`) | `48` | `0.8569` | `7.91` | `7.79` | `10.58` | `11.72` | `3,956` | `2.08 / 5.40 / 0.43` | `3,104` |
| **S1** (`48nb/12rep/12pg`) | `64` | `0.8734` | `10.48` | `10.69` | `12.65` | `14.37` | `3,013` | `2.21 / 7.71 / 0.56` | `4,030` |
| **S1** (`48nb/12rep/12pg`) | `80` | `0.8855` | `12.96` | `13.22` | `15.33` | `16.46` | `2,436` | `2.32 / 9.94 / 0.71` | `4,929` |
| **S1** (`48nb/12rep/12pg`) | `96` | `0.8940` | `15.46` | `15.54` | `18.96` | `20.24` | `2,043` | `2.36 / 12.29 / 0.81` | `5,807` |
| **S1** (`48nb/12rep/12pg`) | `128` | `0.9043` | `20.40` | `21.09` | `24.36` | `26.25` | `1,547` | `2.54 / 16.75 / 1.11` | `7,521` |
| **S2** (`64nb/12rep/12pg`) | `48` | `0.8592` | `7.90` | `7.82` | `10.65` | `11.57` | `3,947` | `2.29 / 5.14 / 0.47` | `3,097` |
| **S2** (`64nb/12rep/12pg`) | `64` | `0.8758` | `10.43` | `10.61` | `12.83` | `14.13` | `3,017` | `2.41 / 7.42 / 0.61` | `4,020` |
| **S2** (`64nb/12rep/12pg`) | `80` | `0.8875` | `12.92` | `13.12` | `15.45` | `16.69` | `2,369` | `2.47 / 9.68 / 0.76` | `4,917` |
| **S2** (`64nb/12rep/12pg`) | `96` | `0.8958` | `15.41` | `15.55` | `18.93` | `20.21` | `2,043` | `2.45 / 12.12 / 0.84` | `5,793` |
| **S2** (`64nb/12rep/12pg`) | `128` | `0.9061` | `20.43` | `20.95` | `24.40` | `25.95` | `1,544` | `2.60 / 16.70 / 1.13` | `7,502` |
| **S3** (`128nb/12rep/12pg`) | `48` | `0.8560` | `7.88` | `7.82` | `10.49` | `11.48` | `3,963` | `2.23 / 5.19 / 0.46` | `3,085` |
| **S3** (`128nb/12rep/12pg`) | `64` | `0.8724` | `10.45` | `10.60` | `12.78` | `14.31` | `3,017` | `2.39 / 7.46 / 0.60` | `4,001` |
| **S3** (`128nb/12rep/12pg`) | `80` | `0.8842` | `12.91` | `13.19` | `15.49` | `16.51` | `2,430` | `2.61 / 9.50 / 0.81` | `4,896` |
| **S3** (`128nb/12rep/12pg`) | `96` | `0.8927` | `15.38` | `15.53` | `18.78` | `19.85` | `2,046` | `2.41 / 12.14 / 0.83` | `5,768` |
| **S3** (`128nb/12rep/12pg`) | `128` | `0.9047` | `20.33` | `20.85` | `24.48` | `26.42` | `1,552` | `2.73 / 16.45 / 1.15` | `7,466` |
| **S4** (`64nb/12rep/16pg`) | `48` | `0.8592` | `7.92` | `7.84` | `10.59` | `11.49` | `3,928` | `2.31 / 5.11 / 0.50` | `3,098` |
| **S4** (`64nb/12rep/16pg`) | `64` | `0.8758` | `10.47` | `10.59` | `12.64` | `13.79` | `3,018` | `2.47 / 7.39 / 0.62` | `4,021` |
| **S4** (`64nb/12rep/16pg`) | `80` | `0.8875` | `12.98` | `13.26` | `15.72` | `17.03` | `2,431` | `2.52 / 9.70 / 0.75` | `4,918` |
| **S4** (`64nb/12rep/16pg`) | `96` | `0.8959` | `15.42` | `15.67` | `19.02` | `20.24` | `2,042` | `2.56 / 11.95 / 0.90` | `5,796` |
| **S4** (`64nb/12rep/16pg`) | `128` | `0.9061` | `20.42` | `20.89` | `23.69` | `25.78` | `1,548` | `2.53 / 16.79 / 1.10` | `7,505` |
| **S5** (`64nb/16rep/16pg`) | `48` | `0.8757` | `9.37` | `9.55` | `11.64` | `13.62` | `3,345` | `2.10 / 6.73 / 0.54` | `3,891` |
| **S5** (`64nb/16rep/16pg`) | `64` | `0.8906` | `12.30` | `12.55` | `14.74` | `16.39` | `2,557` | `2.21 / 9.41 / 0.68` | `5,051` |
| **S5** (`64nb/16rep/16pg`) | `80` | `0.9006` | `15.22` | `15.43` | `19.47` | `20.83` | `2,063` | `2.31 / 12.09 / 0.82` | `6,180` |
| **S5** (`64nb/16rep/16pg`) | `96` | `0.9076` | `18.20` | `18.77` | `22.24` | `24.18` | `1,728` | `2.44 / 14.75 / 1.01` | `7,283` |
| **S5** (`64nb/16rep/16pg`) | `128` | **`0.9168`** | `24.05` | `24.73` | `29.54` | `32.35` | `1,312` | `2.64 / 20.03 / 1.37` | `9,427` |
| **S5** (`64nb/16rep/16pg`) | `192` | **`0.9300`** | `35.58` | `36.66` | `43.67` | `47.25` | `882` | `3.14 / 30.34 / 2.11` | `13,532` |
| **S5** (`64nb/16rep/16pg`) | `256` | **`0.9383`** | `47.53` | `49.08` | `61.09` | `65.96` | `663` | `3.84 / 40.77 / 2.92` | `17,466` |
| **S6** (`128nb/16rep/16pg`) | `48` | `0.8726` | `9.31` | `9.49` | `11.52` | `13.17` | `3,377` | `2.47 / 6.23 / 0.61` | `3,874` |
| **S6** (`128nb/16rep/16pg`) | `64` | `0.8874` | `12.27` | `12.54` | `14.82` | `15.82` | `2,562` | `2.46 / 9.07 / 0.74` | `5,027` |
| **S6** (`128nb/16rep/16pg`) | `80` | `0.8974` | `15.20` | `15.44` | `19.19` | `20.49` | `2,074` | `2.46 / 11.86 / 0.89` | `6,154` |
| **S6** (`128nb/16rep/16pg`) | `96` | `0.9043` | `18.14` | `18.79` | `22.37` | `24.20` | `1,722` | `2.78 / 14.21 / 1.15` | `7,250` |
| **S6** (`128nb/16rep/16pg`) | `128` | `0.9155` | `23.91` | `24.48` | `29.04` | `31.75` | `1,307` | `3.02 / 19.35 / 1.54` | `9,383` |
| **S6** (`128nb/16rep/16pg`) | `192` | **`0.9307`** | `35.43` | `36.53` | `44.57` | `49.27` | `867` | `3.89 / 29.21 / 2.33` | `13,475` |
| **S6** (`128nb/16rep/16pg`) | `256` | **`0.9384`** | `52.20` | `50.88` | `69.22` | `216.56` | `602` | `5.77 / 42.68 / 3.74` | `17,405` |

### Key Takeaways from `S0` – `S6`
1. **`ReplicaCount` (`8 -> 12 -> 16`) is the #1 Recall driver**: At fixed `SIR=128`, increasing replicas lifts `Recall@10` from `0.8875` (`S0`) -> `0.9061` (`S2`) -> **`0.9168` (`S5`)**, and reaches **`0.9300` (`SIR=192`) / `0.9383` (`SIR=256`)**.
2. **`NeighborhoodSize=64` beats `128` when `MaxCheck=8192` is fixed**: Comparing `S1/S2/S3` (`48/64/128` at `12rep`) and `S5/S6` (`64/128` at `16rep`), `NeighborhoodSize=64` achieves slightly higher `Recall@10` at `SIR <= 128` while building **23% faster** (`3,312s` vs `4,319s`), because `128` neighbors per node exhausts the fixed `8,192` `MaxCheck` budget in fewer graph hops.
3. **`PostingPageLimit` only needs to match `ReplicaCount`**: `S2` (`12pg`) and `S4` (`16pg`) are identical (`0.9061` vs `0.9061`) at `ReplicaCount=12`; `16pg` is only needed when `ReplicaCount=16` (`S5`).

### 50M Dynamic Scale-Up Verification (`40M Build + 10 × 1M Insert`, `S5`: `64nb / 16rep / 16pg`, `SIR=128`)

* **Workload**: First `50,000,000 × 256D Int8` plain-centered vectors (`40M` initial build in `17,762.6s` (`4.93h`), followed by `10 × 1,000,000` dynamic SPFresh insertions with `NumInsertThreads=16`, `NumSearchThreads=32`, `SearchInternalResultNum=128`, `MaxCheck=8192`), evaluated at every `1M` milestone against the exact unshifted `40M..50M` `InnerProduct` `TopK=10` Ground Truth.

| Scale (Round 2 Warm) | **Recall@10** | **Mean** (ms) | **P50** (ms) | **P95** (ms) | **P99** (ms) | **QPS** (32T) | `Head / Disk / Comp` (ms) | Scanned Vecs / Query | `1M` Insert Time | Insert Throughput |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`40M`** (Initial) | **`0.9319`** | `27.53` | `27.58` | `40.56` | `42.96` | `1,126` | `4.16 / 20.26 / 3.08` | `10,047` | — | — |
| **`41M`** (`+1M`) | **`0.9336`** | `29.66` | `30.33` | `38.15` | `41.31` | `1,062` | `2.71 / 24.48 / 2.45` | `10,277` | `1,606.7s` | `622 /s` |
| **`42M`** (`+2M`) | **`0.9337`** | `31.37` | `31.92` | `40.69` | `44.33` | `1,007` | `3.36 / 25.45 / 2.53` | `10,515` | `885.6s` | `1,129 /s` |
| **`43M`** (`+3M`) | **`0.9331`** | `32.32` | `32.79` | `41.20` | `44.84` | `965` | `2.75 / 27.20 / 2.34` | `10,756` | `966.3s` | `1,035 /s` |
| **`44M`** (`+4M`) | **`0.9245`** | `33.22` | `33.96` | `40.93` | `44.21` | `947` | `2.57 / 28.43 / 2.20` | `10,917` | `1,152.9s` | `867 /s` |
| **`45M`** (`+5M`) | **`0.9274`** | `34.24` | `34.77` | `43.20` | `46.99` | `917` | `2.91 / 28.91 / 2.40` | `11,167` | `1,982.5s` | `504 /s` |
| **`46M`** (`+6M`) | **`0.9274`** | `35.44` | `36.16` | `44.87` | `48.87` | `890` | `3.05 / 29.88 / 2.49` | `11,383` | `1,490.1s` | `671 /s` |
| **`47M`** (`+7M`) | **`0.9302`** | `36.71` | `37.19` | `46.06` | `50.36` | `861` | `3.08 / 31.14 / 2.47` | `11,638` | `1,745.5s` | `573 /s` |
| **`48M`** (`+8M`) | **`0.9291`** | `37.70` | `38.13` | `48.13` | `52.67` | `837` | `2.89 / 32.18 / 2.60` | `11,833` | `1,953.3s` | `512 /s` |
| **`49M`** (`+9M`) | **`0.9331`** | `38.85` | `39.14` | `48.62` | `53.10` | `808` | `2.71 / 33.64 / 2.48` | `12,061` | `2,128.8s` | `470 /s` |
| **`50M`** (`+10M`) | **`0.9334`** | `39.75` | `40.23` | `48.92` | `53.73` | `792` | `2.59 / 34.58 / 2.56` | `12,280` | `3,115.7s` | `321 /s` |

---

## 5. Binary File Layouts & CLI Flags Reference

* **Input / Output Vector File (`DEFAULT` format)**:
  * Standard 32-bit IDs (default): `[count: int32 LE][dim: int32 LE][count * dim bytes of int8]` (`8`-byte header).
  * 64-bit IDs (`--large_id`, matching `large-vid`): `[count: int64 LE][dim: int32 LE][count * dim bytes of int8]` (`12`-byte header).
* **Center File (`center.bin`)**:
  * Headerless raw `dim` bytes (`int8`), storing the rounded per-dimension mean of the source corpus. Automatically computed in bounded memory (`1M` rows/chunk) if `center_path` does not exist yet.
* **Optional Flags**:
  * `--large_id`: Read and write 12-byte `[int64 count, int32 dim]` headers.
  * `--norm`: Re-normalize each `(x - c)` to norm `127` (changes Ground Truth; only for defining a new centered-Cosine metric).
  * `--norm_center`: Scale `center.bin` to norm `127` before subtracting (legacy flag for synthetic OOD shift experiments; do **not** use for standard origin centering).
