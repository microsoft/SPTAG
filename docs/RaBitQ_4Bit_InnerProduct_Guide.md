# RaBitQ 2-Bit & 4-Bit Inner-Product Indexing and Rerank Guide (`256D Int8`)

This guide specifies the end-to-end workflow, mathematical invariants, binary layouts, and optimal configuration parameters for building and serving **Mixed-Precision `Int8` Head + `RaBitQ 2-bit` SSD** (recommended `200M+` flagship) and **Homogeneous `RaBitQ 4-bit`** SPANN / SPFresh indexes on `256D Int8` semantic embeddings under `DistCalcMethod=InnerProduct` with full-precision forward-store reranking.

> ### Recommended `213.2M` Optimal Configuration Summary
> For `200M+` `256D Int8` inner-product serving, **Mixed-Precision `Int8` Head + `RaBitQ 2-bit` SSD + `O_DIRECT` Forward Rerank** ([Section 7](#7-recommended-2132m-optimal-pipeline-mixed-precision-int8-head--rabitq-2-bit-ssd)) is the primary recommended architecture:
>
> | Architecture (`213.2M`, `Ratio = 0.2`) | Total Index Disk | `HeadIndex` RAM | `ALL Recall@10` (`MC=32k, SIR=256`) | `32T` Mean Latency / QPS | When to Choose |
> | :--- | :---: | :---: | :---: | :---: | :--- |
> | **`Int8` Head + `RaBitQ 2-bit` SSD (`SK=140`)** *(Recommended Optimal)* | **`414 GiB`** *(`~375 GiB` w/ `AZR=true, Backfill=false`)* | `21 GiB` *(`14.5 GiB` @ `nb=32`)* | **`92.95%`** *(`94.02%` @ `SIR=384`)* | **`21.99 ms` / `1,263 QPS`** | **Best overall disk (`-48%`), latency, QPS, and zero head-quantization loss** (forward store on NVMe RAID0 / dedicated SSD / KV) |
> | **Homogeneous `RaBitQ 4-bit` (`SK=40`)** *(Low-Rerank-IOPS Alternative)* | `536 GiB` *(`471 GiB` w/ `AZR=true`)* | `18 GiB` *(`12.0 GiB` @ `nb=32`)* | `93.07%` | `49.57 ms` / `610 QPS` *(pre-FastScan)* | When postings and forward store share a **single IOPS-bound drive** and forward lookups per query must stay `<= 40` |
> | **Unquantized `Int8` (`SK=10`)** *(Reference Baseline)* | `793 GiB` | `22 GiB` | `91.8%–93.0%` | `141.6 ms` / `221 QPS` *(SATA RAID0)* | Baseline accuracy reference without external forward store |

---

## 1. End-to-End Architecture Overview

The pipeline consists of four stages that preserve the original unshifted `InnerProduct` Ground Truth while reducing SSD index footprint by **40%–44%** and disk read latency by **~47%**:

1. **Origin Translation (`center_vectors.py`)**: Translates base `Int8` embeddings by subtracting the per-dimension corpus mean $c \in \mathbb{Z}^{256}$:
   $$x' = \mathrm{clip}(x - c,\; -128,\; 127)$$
   Under `InnerProduct`, $\langle q, x - c \rangle = \langle q, x \rangle - \langle q, c \rangle$. Because $-\langle q, c \rangle$ is constant across all base vectors $x$ for a given query $q$, the exact Top-$K$ ranking over $x'$ matches the unshifted `InnerProduct` Ground Truth while centering the point cloud at the origin for balanced tree partitioning, RNG graph pruning, and residual quantization.
2. **RaBitQ 4-Bit v5 Rotated Global Encoding (`quantizer`)**: Scales vectors to unit-sphere `Float32` ($v = x' / 127.0$, $q_f = q / 127.0$), trains a deterministic $256 \times 256$ Haar orthogonal rotation matrix $R$ ($R R^\top = I_{256}$) and rotated centroid $\mu = \mathbb{E}[v R^\top]$ on `1,000,000` base samples, and encodes each rotated residual $r = v R^\top - \mu$ into a **`152`-byte** compact record (`128 B` packed 4-bit RaBitQ+ codes + `24 B` floating-point estimator factors).
3. **Hybrid SPANN / SPFresh Construction (`BKT` Head Selection + Full-Precision `Int8` `BuildHead` + Quantized Code Swap + `BuildSSDIndex`)**:
   - **Stage 3a (`SelectHead=BKT` + `Int8` `BuildHead`)**: Selects `Ratio = 0.2` balanced cluster centroids via parallel `Int8` `BKT` clustering (`SelectHeadType=BKT, ParallelBKTBuild=true`) and builds the in-memory BKT head graph (`NeighborhoodSize=64, TPTNumber=8, RefineIterations=2, Scale=1, CEF=500, MaxCheck=4096`) using exact `Int8` SIMD inner-product distances, preserving full two-hop highway connectivity at `200M+` scale (`93%+` weighted recall; or `NeighborhoodSize=32, RefineIterations=1` for `1.30 h` ultra-fast / `12 GiB` low-RAM builds).
   - **Stage 3b (Head Vector Code Swap)**: Replaces `HeadIndex/vectors.bin` with the corresponding `152 B` RaBitQ 4-bit codewords indexed by `SPTAGHeadVectorIDs.bin`, copies `rabitq_b4_model.bin` to `HeadIndex/quantizer.bin`, and sets `ValueType=UInt8` and `[Quantizer]` in `HeadIndex/indexloader.ini`.
   - **Stage 3c (`BuildSSDIndex`)**: Assigns all `N` RaBitQ 4-bit base codewords across the quantized `HeadIndex` (`MaxCheck=4096, InternalResultNum=128`) using direct stored-code-to-ADC lookup tables (`prepare_stored_code_query`) and RNG pruning, then writes `EnableADC=true`, `ResultNum=40`, and `SpdkBatchSize` into `indexloader.ini`.
4. **Asymmetric Querying (`ADC`) + Top-40 Rerank (`Recall10@40`)**: Online search rotates the raw query once ($q_r = q_f R^\top$), precomputes query-only scalar factors (`1,036 B` ADC buffer), routes `MaxCheck = 32,768` head nodes to select `SearchInternalResultNum = 256` SSD postings via `O_DIRECT + libaio`, scores packed 4-bit entries directly with SIMD `ip_fx_u4`, and returns **Top-40 (`SearchK=40`)** candidate IDs. An external forward store fetches those `40` raw `256 B` vectors and computes exact $\langle q, x \rangle$ to emit the final **Top-10**.

---

## 2. Binary Record Layouts & Storage Accounting (`D = 256`)

For `D = 256` (`padded_dimension = 256`, multiple of `64`) and `bits = 4`, the IP-capable **RaBitQ v5** global model produces the following exact byte widths:

| Component | Formula (`D = 256, bits = 4`) | Byte Size | Notes |
| :--- | :--- | :---: | :--- |
| **Packed 4-bit Codeword** | `256 × 4 / 8` | `128 B` | `1` sign bit + `3` magnitude bits per rotated dimension |
| **Estimator Factors (`6 × f32`)** | `(f_add, f_rescale, f_error, delta, vl, ip_add)` | `24 B` | Stored contiguously after the `128 B` packed codeword |
| **Encoded `.u8bin` Row** | `128 + 24` (`num_subvectors = 152`) | **`152 B`** | Stored in SPTAG `DEFAULT` container (`[count:i32][152:i32][payload]`) |
| **SPANN SSD Posting Entry** | `VID (4 B) + Version (1 B) + Code (152 B)` | **`157 B`** | `40%` smaller than unquantized `Int8` (`261 B` / entry) |
| **RaBitQ Model File (`.bin`)** | `2 B prefix + 24 B header + (256 + 256²) × 4 B` | **`263,194 B`** | `~258 KiB`; holds `centroid` (`1 KiB`) + `rotation` (`256 KiB`) |
| **ADC Query Buffer (Runtime)** | `(256 + 2 + 1) × 4 B` | **`1,036 B`** | Prepared once per query (`rotated_q` + `k1xsumq` + `centroid_dot`) |

### Disk & Memory Footprint Scaling (`Ratio = 0.2`)

| Representation & Setting | Entry Bytes | **10M Measured `HeadIndex`** | **10M Measured `Postings`** | **10M Total Disk** | **213.2M Full-Scale Disk** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unquantized `Int8` (`64 / 12 / 12`)** | `261 B` | `1.00 GiB` | `~35–39 GiB` | `~36–40 GiB` | `~770 GiB` |
| **Unquantized `Int8` (`64 / 16 / 16`)** | `261 B` | `1.00 GiB` | `~45 GiB` | `~46 GiB` | `~960 GiB` |
| **RaBitQ `4-bit` (`64 / 12 / 12`)** | `157 B` | `821 MiB` | `20 GiB` | `22 GiB` | `~468 GiB` |
| **RaBitQ `4-bit` (`64 / 16 / 16`)** | `157 B` | `821 MiB` | `24 GiB` | `26 GiB` | `~536 GiB` |
| **RaBitQ `4-bit` (`32 / 16 / 16`, Recommended)** | `157 B` | **`560 MiB`** | **`24 GiB`** | **`26 GiB`** | **`~530 GiB`** (`~12 GiB` Head) |

---

## 3. Step-by-Step Workflow

### Step 1: Center Base `Int8` Vectors by Plain Mean

Compute the corpus mean `center.bin` (`256` signed `int8` bytes) and shift the base vectors without `--norm_center` and without `--norm`. Leave query files and Ground-Truth files unshifted:

```bash
python3 Tools/preprocessing/center_vectors.py \
  /path/to/raw_base_vectors.i8bin \
  /path/to/center.bin \
  /path/to/plain_centered_base.i8bin
```

### Step 2: Convert Queries to Unit-Scale `Float32` and Train / Encode RaBitQ 4-Bit

Scale the raw `Int8` queries by `1.0 / 127.0` into SPTAG `DEFAULT` `Float32` format (`[count: i32][dim: i32][float32 payload]`):

```bash
python3 - <<'PY'
import struct, numpy as np

inv = np.float32(1.0 / 127.0)
with open("/path/to/raw_queries.i8bin", "rb") as fin, \
     open("/path/to/queries_unit.fbin", "wb") as fout:
    nq, dim = struct.unpack("<II", fin.read(8))
    q_f32 = np.frombuffer(fin.read(nq * dim), dtype=np.int8).astype(np.float32) * inv
    fout.write(struct.pack("<ii", nq, dim) + q_f32.tobytes())
PY
```

Train the 4-bit RaBitQ `InnerProduct` model on `1,000,000` vectors and encode `plain_centered_base.i8bin` directly in streaming `1M`-vector batches (`Int8` inputs are converted in memory per batch via `x / 127.0`, requiring zero intermediate `Float32` base file on disk):

```bash
target/release/quantizer \
  -d 256 -v Int8 -f DEFAULT -t 80 \
  -i /path/to/plain_centered_base.i8bin \
  -o /path/to/base_rabitq_b4.u8bin \
  -q RaBitQ --bits 4 --dist InnerProduct --train-samples 1000000 \
  -oq /path/to/rabitq_b4_model.bin
```

*(Note: If your source base vectors are already `Float32`, pass `-v Float -i /path/to/base.fbin`; if running the legacy C++ `Release/quantizer` binary which only accepts `Float`, convert `.i8bin` to `.fbin` via `/ 127.0` first.)*

> **Model & Code Pairing Rule**: `rabitq_b4_model.bin` stores the random orthogonal matrix $R$ and rotated centroid $\mu$ used to pack `base_rabitq_b4.u8bin`. Keep each `.u8bin` file paired with the exact `rabitq_b4_model.bin` produced in the same training run.

### Step 3: Build SPANN Index (`BKT` `SelectHead` + `Int8` `BuildHead` -> Swap Quantized Codes -> `BuildSSDIndex`)

Index construction runs in three deterministic sub-steps:

#### Step 3.1: `SelectHead=BKT` and Full-Precision `Int8` `BuildHead`

Choose one of the two verified `[BuildHead]` presets depending on your build-time vs. recall budget (note: this exact `[BuildHead]` section also applies directly to unquantized `Int8` SPANN builds without RaBitQ):

| Preset | `[BuildHead]` Key Settings | `213.2M` `BuildHead` (`Ratio=0.2` / `0.1`) | `213.2M` `GLAPI` / `SBC5K` (`MC=32k, SIR=256`) |
| :--- | :---: | :---: | :---: |
| **High-Recall Default** *(shown below)* | `NeighborhoodSize=64, TPTNumber=8, RefineIterations=2` | **`~2.8 h`** / `~1.1 h` | **`~87.5%` / `~95.8%`** (`ALL ~93.0%`) |
| **Fast / Low-RAM (`12 GiB` Head)** | `NeighborhoodSize=32, TPTNumber=8, RefineIterations=1` | **`1.30 h`** / **`~0.5 h`** | **`85.84%` / `94.17%`** (`ALL 91.33%`) |

Save `head_int8.ini` (`BuildSSDIndex` disabled):

```ini
[Base]
ValueType=Int8
DistCalcMethod=InnerProduct
IndexAlgoType=BKT
Dim=256
VectorPath=/path/to/plain_centered_base.i8bin
VectorType=DEFAULT
IndexDirectory=/path/to/spann_rabitq4_idx

[SelectHead]
isExecute=true
SelectHeadType=BKT
ParallelBKTBuild=true
Ratio=0.2
NumberOfThreads=80

[BuildHead]
isExecute=true
NeighborhoodSize=64
TPTNumber=8
RefineIterations=2
GraphNeighborhoodScale=1
GraphCEFScale=1
CEF=500
MaxCheckForRefineGraph=4096
MaxCheck=4096
BKTLambdaFactor=100.0
AddCountForRebuild=10000
NumberOfThreads=80

[BuildSSDIndex]
isExecute=false
BuildSsdIndex=false
```

Execute `ssdserving`:

```bash
target/release/ssdserving /path/to/head_int8.ini
```

#### Step 3.2: Swap `HeadIndex/vectors.bin` to RaBitQ 4-Bit Codes

Stream `base_rabitq_b4.u8bin` along the sorted IDs in `SPTAGHeadVectorIDs.bin` to write the quantized `HeadIndex/vectors.bin`, copy `rabitq_b4_model.bin` to `HeadIndex/quantizer.bin`, and update `HeadIndex/indexloader.ini`:

```bash
python3 - <<'PY'
import numpy as np, shutil, struct

idx_dir = "/path/to/spann_rabitq4_idx"
b4_path = "/path/to/base_rabitq_b4.u8bin"
model_path = "/path/to/rabitq_b4_model.bin"

with open(f"{idx_dir}/SPTAGHeadVectorIDs.bin", "rb") as fh:
    h_cnt, _ = struct.unpack("<ii", fh.read(8))
    hids = np.frombuffer(fh.read(h_cnt * 4), dtype=np.int32)

with open(b4_path, "rb") as fb, open(f"{idx_dir}/HeadIndex/vectors.bin", "wb") as fout:
    n_rows, qdim = struct.unpack("<ii", fb.read(8))
    fout.write(struct.pack("<ii", h_cnt, qdim))
    chunk_rows = 1_048_576
    pos = 0
    sel_i = 0
    while pos < n_rows and sel_i < h_cnt:
        take = min(chunk_rows, n_rows - pos)
        buf = np.frombuffer(fb.read(take * qdim), dtype=np.uint8).reshape(take, qdim)
        end_pos = pos + take
        next_i = int(np.searchsorted(hids, end_pos, side="left"))
        if next_i > sel_i:
            fout.write(buf[hids[sel_i:next_i] - pos].tobytes())
            sel_i = next_i
        pos = end_pos

shutil.copy2(model_path, f"{idx_dir}/HeadIndex/quantizer.bin")

ini_path = f"{idx_dir}/HeadIndex/indexloader.ini"
txt = open(ini_path, "r", encoding="utf-8").read().replace("ValueType=Int8", "ValueType=UInt8")
if "[Quantizer]" not in txt:
    txt = "[Quantizer]\nQuantizerFilePath=quantizer.bin\n\n" + txt
open(ini_path, "w", encoding="utf-8").write(txt)
PY
```

#### Step 3.3: Build SSD Postings on All RaBitQ 4-Bit Vectors (`RebuildSSDOnly=true`)

Save `build_ssd.ini` (keep `[BuildSSDIndex] MaxCheck=4096` and `InternalResultNum=128` during construction for fast posting assignment; query-time `MaxCheck=32768` and `SearchInternalResultNum=256` are applied during evaluation):

```ini
[Benchmark]
VectorPath=/path/to/base_rabitq_b4.u8bin
QueryPath=/path/to/queries_unit.fbin
TruthPath=/path/to/unshifted_ip_truth_k10.bin
QuantizerFilePath=/path/to/rabitq_b4_model.bin
IndexPath=/path/to/spann_rabitq4_idx
OutputFile=/path/to/build_output.json
ValueType=Float
Dimension=256
BaseVectorCount=213188895
InsertVectorCount=0
DeleteVectorCount=0
BatchNum=1
TopK=10
SearchK=40
NumBuildThreads=80
NumSearchThreads=32
NumInsertThreads=16
NumQueries=3000
DistMethod=InnerProduct
Rebuild=false
RebuildSSDOnly=true
Layers=1

[BuildHead]
NeighborhoodSize=64
MaxCheck=4096

[BuildSSDIndex]
Storage=FILEIO
NumberOfThreads=80
ReplicaCount=16
PostingPageLimit=16
SearchPostingPageLimit=16
BufferLength=16
PostingVectorLimit=1
ExcludeHead=false
AllowZeroReplica=false
InternalResultNum=128
SearchInternalResultNum=256
SpdkBatchSize=256
EnableADC=true
LatencyLimit=50
AppendThreadNum=48
MaxCheck=4096
MaxSizeGB=680
StartFileSizeGB=500
GrowthFileSizeGB=20
ShareDB=true
DisableCheckpoint=true
DistributedVersionMap=false
SearchCheckVersionMapOnlyLayer0=true
```

Run `SPTAGTest` to build the SSD postings against the swapped quantized `HeadIndex`:

```bash
BENCHMARK_CONFIG=/path/to/build_ssd.ini \
BENCHMARK_OUTPUT=/path/to/build_output.json \
  target/release/SPTAGTest --run_test=SPFreshTest/BenchmarkFromConfig
```

#### Step 3.4: Evaluate Query Sets at `MaxCheck=32768, SearchInternalResultNum=256` (`Rebuild=false`)

Save `eval_query.ini` (`NumSearchThreads=32` for server throughput QPS, or `1` for single-query latency):

```ini
[Benchmark]
VectorPath=/path/to/base_rabitq_b4.u8bin
QueryPath=/path/to/queries_unit.fbin
TruthPath=/path/to/unshifted_ip_truth_k10.bin
QuantizerFilePath=/path/to/rabitq_b4_model.bin
IndexPath=/path/to/spann_rabitq4_idx
OutputFile=/path/to/eval_output.json
ValueType=Float
Dimension=256
BaseVectorCount=213188895
InsertVectorCount=0
DeleteVectorCount=0
BatchNum=1
TopK=10
SearchK=40
NumBuildThreads=80
NumSearchThreads=32
NumInsertThreads=16
NumQueries=3000
DistMethod=InnerProduct
Rebuild=false
Layers=1

[BuildHead]
NeighborhoodSize=64
MaxCheck=32768

[BuildSSDIndex]
Storage=FILEIO
NumberOfThreads=80
ReplicaCount=16
PostingPageLimit=16
SearchPostingPageLimit=16
BufferLength=16
PostingVectorLimit=1
ExcludeHead=false
InternalResultNum=256
SearchInternalResultNum=256
SpdkBatchSize=256
EnableADC=true
LatencyLimit=50
AppendThreadNum=48
MaxCheck=32768
MaxSizeGB=680
StartFileSizeGB=500
GrowthFileSizeGB=20
ShareDB=true
DisableCheckpoint=true
DistributedVersionMap=false
SearchCheckVersionMapOnlyLayer0=true
```

Run evaluation:

```bash
BENCHMARK_CONFIG=/path/to/eval_query.ini \
BENCHMARK_OUTPUT=/path/to/eval_output.json \
  target/release/SPTAGTest --run_test=SPFreshTest/BenchmarkFromConfig
```

### Step 4: Online Full-Precision Rerank (`Top-40 -> Top-10`)

In production serving, `SpannIndex::search_index` returns `SearchK = 40` candidate `VID`s ranked by asymmetric 4-bit RaBitQ inner-product estimates. Fetch the `40` raw `256 B` `Int8` vectors from your forward store / KV table and rerank by exact integer dot product against the raw `Int8` query:

```python
def rerank_top40_to_top10(raw_query_i8, candidate_vids_40, forward_store):
    """
    raw_query_i8: int8[256] (unshifted raw query)
    candidate_vids_40: list[int] of up to 40 VIDs from RaBitQ 4-bit SPANN search
    forward_store: lookup returning raw unshifted (or plain-centered) int8[256] per VID
    """
    q_i32 = raw_query_i8.astype("int32")
    scored = []
    for vid in candidate_vids_40:
        if vid < 0:
            continue
        vec_i32 = forward_store.get_int8_vector(vid).astype("int32")
        exact_dot = int(q_i32 @ vec_i32)
        scored.append((exact_dot, vid))
    # Larger dot product wins; break ties by smaller VID
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [vid for _, vid in scored[:10]]
```

Because `40 × 256 B = 10 KiB` of exact SIMD dot products takes `< 2 µs` on CPU, `Recall10@40` reported by `SPTAGTest` directly measures the exact post-rerank `Recall@10` once the 40 raw vectors are retrieved.

---

## 4. Measured 10M Benchmark Reference (`FBV9 A` 10M + `GLAPI` 3,000 Queries)

* **Host**: Dual Intel Xeon Gold 6530 (`128` logical cores, AVX-512), `125 GiB` DDR5, PCIe Gen4 NVMe (`O_DIRECT + libaio`)
* **Fixed Search Settings**: `Layers=1`, `DistMethod=InnerProduct`, `MaxCheck=8192`, `SearchInternalResultNum=128`, `SpdkBatchSize=128`, `NumSearchThreads=32`, evaluated against exact unshifted `GLAPI` (`3,000` queries) `InnerProduct` `TopK=10` Ground Truth.

| Mode | `[BuildHead]` / `[BuildSSDIndex]` (`nb/rep/pg`) | Metric | **Recall** | **Mean** (ms) | **P50 / P95 / P99** (ms) | **QPS** (32T) | `Head / Disk / Comp` (ms) | **10M Disk (`Head` + `Post`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unquantized `Int8`** | `64 / 12 / 12` | `R10@10` | `0.8246` | `25.26` | `25.48 / 29.30 / 31.71` | `1,248` | `2.28 / 21.72 / 1.24` | `~36–40 GiB` |
| **Unquantized `Int8`** | `64 / 16 / 16` | `R10@10` | **`0.8483`** | `28.25` | `28.52 / 33.99 / 37.14` | `1,110` | `2.33 / 24.18 / 1.72` | `~46 GiB` |
| **RaBitQ `2-bit`** | `64 / 12 / 12` | `R10@40` | `0.7372` | `13.24` | `13.29 / 15.64 / 17.31` | `2,369` | `2.50 / 8.43 / 2.29` | `15 GiB` (`686M + 14G`) |
| **RaBitQ `4-bit`** | `64 / 12 / 12` | `R10@40` | **`0.8136`** | **`16.84`** | `16.88 / 20.38 / 22.33` | **`1,864`** | `3.17 / 11.21 / 2.43` | **`22 GiB`** (`821M + 20G`) |
| **RaBitQ `4-bit`** | `64 / 16 / 16` | `R10@40` | **`0.8385`** | **`19.29`** | `19.45 / 23.26 / 26.24` | **`1,622`** | `3.30 / 12.98 / 3.00` | **`26 GiB`** (`821M + 24G`) |

### 4.1 10M Build-Time & Five-Query-Set Ablation (`MC = 32,768, SIR = 256`, 40-Core Host)

| Build Configuration (`0.2 / 16 / 16`) | `SelectHead` | `BuildHead` | `BuildSSD` | **Total Build** | `HeadIndex` | **ALL R@10** | **BC / GLAPI** | **SBC5K / DQA / AAO** |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `Random` + `nb=64, Scale=2, CEF=1000, Iter=2, SSD_MC=8192` | `~2 s` | `2,937.1 s` | `2,239.0 s` | `5,179.3 s` (`1.00×`) | `821 MiB` | — | `— / 90.84%` | `96.58% / — / —` |
| `Random` + `nb=32, TPT=8, Scale=1, CEF=500, Iter=1, SSD_MC=4096` | `~2 s` | `231.0 s` | `1,868.2 s` | `2,102.4 s` (`2.46×`) | `560 MiB` | `94.36%` | `90.80% / 90.61%` | `95.87% / 97.56% / 96.80%` |
| **`BKT` + `nb=32, TPT=8, Scale=1, CEF=500, Iter=1, SSD_MC=4096` *(Recommended)*** | **`56.9 s`** | **`220.7 s`** | **`649.8 s`** | **`930.8 s` (`5.56×`)** | **`560 MiB`** | **`94.37%`** | **`90.79% / 90.87%`** | **`95.78% / 97.45% / 96.87%`** |

---

## 5. Measured Full-Scale `213.2M` Results (`FBV9 A` `213,188,895` Vectors, All 5 Query Sets)

* **Measured Disk Sizes**:
  * **Unquantized `Int8 64/12/12`** (3×SATA RAID0, 40c): **`793 GiB`** (`HeadIndex = 22 GiB` + `Postings = ~771 GiB`)
  * **RaBitQ `4-bit 64/16/16`** (PCIe Gen4 NVMe, 128c): **`536 GiB`** (`HeadIndex = 18 GiB` + `Postings = 501 GiB` + `17 GiB` block/meta)

### 5.1 Five-Query-Set Comparison (`MaxCheck = 8192`, `SIR = 128`, `SpdkBatchSize = 128`, `32` Search Threads)

| Query Set | Queries | **Unquantized `Int8` (`64/12/12`) `R10@10`** | **RaBitQ `4-bit` (`64/16/16`) `R10@40`** | **RaBitQ4 Mean** (ms) | **P50 / P95 / P99** (ms) | **QPS** (32T) | **`Head / Disk / Comp`** (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GLAPI`** *(Hardest)* | `3,000` | `0.7762` | **`0.7806`** | `21.97` | `21.83 / 29.15 / 32.28` | `1,418` | `4.09 / 13.51 / 4.36` |
| **`BC`** *(Hard)* | `1,988` | `0.7930` | `0.7692` | `22.41` | `22.25 / 29.98 / 32.88` | `1,261` | `3.89 / 14.21 / 4.30` |
| **`SBC5K`** *(Core)* | `5,000` | `0.9346` | **`0.9147`** | `19.19` | `18.71 / 24.73 / 28.92` | `1,381` | `4.30 / 11.16 / 3.72` |
| **`DQA`** *(Easy)* | `2,000` | `0.9600` | **`0.9558`** | `19.66` | `19.63 / 26.11 / 30.12` | `1,571` | `3.22 / 12.79 / 3.64` |
| **`AAO`** *(Domain)* | `1,761` | `0.9346` | **`0.9274`** | `21.06` | `21.11 / 27.71 / 31.01` | `1,454` | `3.21 / 13.85 / 3.99` |
| **Weighted Total** | `13,749` | **`0.8833`** | **`0.8720`** | — | — | — | — |

### 5.2 Scaling Query-Time `MaxCheck` and `SIR` (`128` vs `256`) at `213.2M` (`GLAPI`)

At `213.2M` (`~43.8M` head nodes), scaling `MaxCheck` (`16,384` / `32,768`) and `SIR = 256` exceeds the `0.86` `GLAPI` recall target on both indexes (**`0.8750`** on `RaBitQ 4-bit 64/16/16` and **`0.8671`** on `Unquantized Int8 64/12/12`):

| Mode & Setting | Query `MaxCheck` | `SIR` (`bs`) | **`GLAPI` Recall** | **Mean** (ms) | **P50 / P95 / P99** (ms) | **QPS** (32T) | `Head / Disk / Comp` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RaBitQ `4-bit` (`64/16/16`, NVMe)** | `8,192` | `128` (`128`) | `0.7806` (`R10@40`) | `21.97` | `21.83 / 29.15 / 32.28` | `1,418` | `4.09 / 13.51 / 4.36` |
| **RaBitQ `4-bit` (`64/16/16`, NVMe)** | `16,384` | `128` (`128`) | `0.8143` (`R10@40`) | `23.05` | `22.49 / 32.03 / 36.57` | `1,302` | `7.23 / 10.93 / 4.89` |
| **RaBitQ `4-bit` (`64/16/16`, NVMe)** | `32,768` | `128` (`128`) | `0.8323` (`R10@40`) | `31.87` | `31.82 / 43.11 / 46.37` | `940` | `13.54 / 11.81 / 6.50` |
| **RaBitQ `4-bit` (`64/16/16`, NVMe)** | **`16,384`** | **`256`** (`128`) | **`0.8531`** (`R10@40`) | **`45.37`** | `46.61 / 62.44 / 66.55` | **`669`** | `7.74 / 28.14 / 9.46` |
| **RaBitQ `4-bit` (`64/16/16`, NVMe)** | **`16,384`** | **`256`** (`256`) | **`0.8531`** (`R10@40`) | `46.65` | `49.09 / 66.39 / 70.07` | `658` | `6.78 / 28.64 / 11.21` |
| **RaBitQ `4-bit` (`64/16/16`, NVMe)** | **`32,768`** | **`256`** (`256`) | **`0.8750`** (`R10@40`) | **`54.04`** | `56.34 / 74.71 / 78.96` | **`548`** | `13.70 / 27.76 / 12.56` |
| **Unquantized `Int8` (`64/12/12`, RAID0)** | `8,192` | `128` (`128`) | `0.7762` (`R10@10`) | `73.34` | `73.35 / 93.88 / 105.52` | `428` | `1.96 / 69.88 / 1.49` |
| **Unquantized `Int8` (`64/12/12`, RAID0)** | `16,384` | `128` (`128`) | `0.8083` (`R10@10`) | `71.79` | `71.96 / 90.89 / 99.67` | `438` | `3.81 / 66.45 / 1.52` |
| **Unquantized `Int8` (`64/12/12`, RAID0)** | `32,768` | `128` (`128`) | `0.8263` (`R10@10`) | `72.47` | `72.79 / 90.53 / 99.17` | `432` | `8.13 / 62.67 / 1.65` |
| **Unquantized `Int8` (`64/12/12`, RAID0)** | **`16,384`** | **`256`** (`256`) | **`0.8472`** (`R10@10`) | `140.98` | `142.44 / 175.79 / 193.45` | `223` | `3.82 / 134.22 / 2.91` |
| **Unquantized `Int8` (`64/12/12`, RAID0)** | **`32,768`** | **`256`** (`256`) | **`0.8671`** (`R10@10`) | `141.56` | `142.31 / 174.40 / 191.26` | `221` | `7.87 / 130.57 / 3.09` |

### 5.3 Five-Query-Set Overall Summary at `MaxCheck = 32,768, SIR = 256` (`RaBitQ 4-bit 64/16/16`, `213.2M`)

*(Note: `Recall@10` below is post-rerank `Recall10@40`. `SSD Posting Cmps` is `listElementsMean` across the 256 scanned postings; `Total Cmps` adds the `~32,768` in-memory `HeadIndex` routing checks and `40` full-precision rerank dot products.)*

| Query Set | Queries | **Recall@10** (`R10@40`) | **SSD Posting Cmps** | **Total Cmps (`Head + SSD + Rerank`)** | **Mean** (ms) | **P50 / P95 / P99** (ms) | **QPS** (32T) | `Head / Disk / Comp` (ms) |
| :--- | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **BC** | `1,988` | `86.57%` | `25,184.1` | **~57,992** | `54.20` | `54.27 / 77.59 / 85.24` | `559` | `17.40 / 25.90 / 10.88` |
| **GLAPI** | `3,000` | **`87.50%`** | `24,415.5` | **~57,224** | `54.04` | `56.34 / 74.71 / 78.96` | `548` | `13.70 / 27.76 / 12.56` |
| **SBC5K** | `5,000` | `95.80%` | `21,011.5` | **~53,820** | `44.71` | `43.36 / 63.94 / 75.69` | `674` | `19.09 / 15.28 / 10.32` |
| **DQA** | `2,000` | `98.16%` | `21,299.6` | **~54,108** | `49.34` | `49.91 / 69.94 / 75.89` | `622` | `13.88 / 24.46 / 10.99` |
| **AAO** | `1,761` | `96.39%` | `23,105.0` | **~55,913** | `50.80` | `50.31 / 73.70 / 81.19` | `578` | `16.50 / 23.47 / 10.81` |
| **ALL（全局加权）** | **13,749** | **93.07%** | **22,667.6** | **~55,476** | **49.57** | **49.61 / 70.39 / 78.52** | **610** | — |

### 5.4 `213.2M` `BuildHead` (`~43.7M` Heads) Optimization Progression (`120` Build Threads)

| Stage / Configuration (`Ratio = 0.2`) | Head Graph Parameters | **`BuildHead` Time** | Speedup | `HeadIndex` Size | `213.2M` Weighted `ALL R@10` (`MC=32k, SIR=256`) |
| :--- | :---: | ---: | :---: | :---: | :---: |
| **0. Pre-Optimization Baseline** (`RaBitQ-4b` SDC) | `nb=64, TPT=32, Iter=2, Scale=2, CEF=1000, MC=8192` | `~40.6 h` *(Select+Head `42.0 h`)* | `1.0×` | `18.0 GiB` | `93.07%` |
| **1. Hybrid `Int8` `BuildHead` (`D0` Full Scale)** | `nb=64, TPT=32, Iter=2, Scale=2, CEF=1000, MC=8192` | `~21.5 h` | `1.9×` | `18.0 GiB` | `~93.1%` |
| **2. Aligned Standard Scale (`D2`)** | `nb=64, TPT=32, Iter=2, Scale=1, CEF=500, MC=4096` | **`4.15 h`** (`14,957 s`) | **`9.8×`** | `18.0 GiB` | `~93.0%` |
| **3. Recommended Balanced (`TPT=8, Iter=2`)** | `nb=64, TPT=8, Iter=2, Scale=1, CEF=500, MC=4096` | **`~2.8 h`** *(nb=32: `~2.2 h`)* | **`~14.5×`** | `18.0 GiB` *(12.0 GiB)* | **`~93.0%`** (`GLAPI ~87.5%, SBC5K ~95.8%`) |
| **4. Ultra-Fast Single-Pass (`nb=32, TPT=8, Iter=1`)** | `nb=32, TPT=8, Iter=1, Scale=1, CEF=500, MC=4096` | **`1.30 h`** (`4,688 s`) | **`31.2×`** | **`12.0 GiB`** | `91.33%` (`GLAPI 85.84%, SBC5K 94.17%`) |

---

## 6. Parameter Governance & Hidden Engine Behaviors

Because `SPTAG` inherits separate default tables across `BKT` (`NeighborhoodGraph`), `SPANN::Options`, `ssdserving`, and `SPTAGTest`, omitting parameters in `.ini` files can trigger implicit fallback behaviors. Use the three-tier classification below when configuring builds and serving.

### 6.1 Recommended Tuning Knobs (Safe to Adjust per Workload & Hardware)

| Parameter | Section | Recommended Range | Effect & Guidance |
| :--- | :---: | :---: | :--- |
| **`MaxCheck` *(Query-time)*** | `[BuildHead]` & `[BuildSSDIndex]` | `16384` – `32768` | Hot-tunable without rebuilding. Caps `HeadIndex` routing checks; raising `8192 -> 32768` at `200M+` recovers `+5%` to `+9%` recall. |
| **`SearchInternalResultNum` (`SIR`)** | `[BuildSSDIndex]` | `128` – `256` | Hot-tunable without rebuilding. Controls how many SSD postings are read per query (`128` for `<25 ms` high QPS; `256` for `93%+` weighted recall). |
| **`SpdkBatchSize`** | `[BuildSSDIndex]` | Match `SIR` (`128` / `256`) | Hot-tunable. Controls Linux `libaio` `io_submit` page batch size; matching `SIR` minimizes syscall overhead. |
| **`SearchK` / `ResultNum`** | `[Benchmark]` / `[BuildSSDIndex]` | **`140`** (`2-bit`) / **`40`** (`4-bit`) | Candidate count returned for full-precision `Int8` rerank (`140` on `2-bit` with NVMe RAID0 / separated forward store, or `80–100` when sharing a single IOPS-bound NVMe; `40` on `4-bit`). |
| **`HeadSearchBeam` & `QueryRngFactor` & `RabitqLcbWeight`** | `[BuildSSDIndex]` | **`384`, `2.0`, `0.5`** *(or `0` to disable)* | Hot-tunable zero-extra-IO recall boost for `Int8 Head + RaBitQ 2-bit`: gathers a `384`-head candidate pool, keeps the closest `32` core heads unconditionally while pruning tail split-twin centroids (`QueryRngFactor=2.0`), and scores `2-bit` entries with an `f_error` lower-confidence bound (`RabitqLcbWeight=0.5`), lifting `10M` `Recall@10` by **`+0.20%`** (`BC +0.55%`, surpassing `4-bit` at `0` extra SSD reads). |
| **`Ratio`** *(Head Ratio)* | `[SelectHead]` | `0.20` *(default)* or **`0.30`** *(IOPS-saving)* | Raising `Ratio` from `0.20` to `0.30` cuts scanned SSD pages per query by **`-27.7%`** (`777 -> 562` pages @ `SIR=256`); requires setting `SelectThreshold=12, SplitFactor=2, SplitThreshold=60` in `[SelectHead]` (see Section 6.5). |
| **`ReplicaCount` / `PostingPageLimit` / `BufferLength`** | `[BuildSSDIndex]` | `16 / 16 / 16` *(or `12 / 12 / 12`)* | Build-time storage vs. recall knob. Keep all three equal (`16` = high-recall flagship `414 GiB` @ 213M `2-bit` / `536 GiB` @ 213M `4-bit`). |
| **`NumberOfThreads` / `AppendThreadNum`** | `[SelectHead]` / `[BuildHead]` / `[BuildSSDIndex]` | `80%–95%` of CPU cores / `32–48` | Scale build threads to physical host logical cores; size `AppendThreadNum` for dynamic SPFresh split workers. |
| **`StartFileSizeGB` / `MaxSizeGB`** | `[BuildSSDIndex]` | `~2.0 GiB/1M` (`2-bit`) / `~2.5 GiB/1M` (`4-bit`) | Pre-allocates the `_postings` file to avoid online file-growth stalls during bulk build and streaming inserts (`400 / 520` for `213.2M` `2-bit`). |

### 6.2 Guardrail Parameters (Must Pin Explicitly in `.ini` — Do Not Omit)

| Parameter | Pin Value | Why Omitting It Hurts |
| :--- | :---: | :--- |
| **`SelectHeadType` & `ParallelBKTBuild`** | `BKT` & `true` | Uniform `BKT` clustering (`~1 min` @ 10M) prevents dense clusters from overflowing `PostingPageLimit` during `BuildSSDIndex`, eliminating **`2.9×` slower** `zero_replica_set` online split storms caused by `Random` sampling. |
| **`NeighborhoodSize` & `TPTNumber` & `RefineIterations`** | `64`, `8`, `2` *(or `32, 8, 1` fast)* | At `200M+` (`43.7M` heads), `RefineIterations=2` builds two-hop global highway edges needed for `93%+` recall (`~2.8 h` `BuildHead`); `32, 8, 1` cuts `BuildHead` to `1.30 h` and `HeadIndex` to `12–14.5 GiB` (`91.5%` recall). Keep `RefineIterations >= 1`. |
| **`GraphNeighborhoodScale` & `GraphCEFScale`** | `1` & `1` | If omitted in custom `.ini`, `BKT` falls back to single-index defaults (`2.0` & `2.0`, expanding `CEF` to `2000` and neighbors to `128`), making `BuildHead` **`3.6×` slower** and adding **`+30 GiB` RAM**. |
| **`CEF` & `MaxCheckForRefineGraph`** | `500` & `4096` | Paired with `RefineIterations=2` and `TPTNumber=8`, preserves full-scale routing recall while keeping `200M+` `BuildHead` under `~2.8 h`. |
| **`[BuildSSDIndex] MaxCheck` & `InternalResultNum` *(Build-time)*** | `4096` & `128` | Exact lossless knee point: `8192` slows `BuildSSDIndex` by `2.5×` with `0%` gain, while dropping to `(2048, 64)` loses `-0.8%` recall on `BC/GLAPI` and saves `<7%` time. |
| **`ExcludeHead`** | `false` | `SPANN::Options` defaults to `true` (`SPTAGTest` overrides to `false`); pinning `false` ensures the `20%` head vectors are also written into SSD postings for uniform ADC scoring. |
| **`AllowZeroReplica`** | **`true`** *(200M+ Recommended)* / `false` | With `SelectHeadType=BKT`, setting `AllowZeroReplica=true` skips tail split/reassign storms on dense duplicate clusters, cutting `213.2M` `BuildSSDIndex` by **`-43.5%`** (`8.55 h -> 4.83 h`), saving **`53.5 GiB`** disk, reducing `1T` latency by **`-26.8%`**, and achieving **`91.46%` vs `91.33%`** weighted recall (Section 6.5). Use `false` only on synthetic benchmarks requiring strict `100%` posting coverage without forward fallback. |
| **`PostingVectorLimit`** | `1` | `SPANN::Options` defaults to `118`, which silently forces `PostingPageLimit >= ceil(118 * entry_bytes / 4096)` even when a smaller page limit is requested. |
| **`MaxID`** *(when corpus + inserts > `1B`)* | `2147483647` | `SPANN::Options` defaults to `1,000,000,000` (`1B`); any `VID >= MaxID` is **silently skipped** during posting scan without error. |

### 6.3 Parameters Not Recommended to Modify

* **Origin-shift flags (`--norm`, `--norm_center` in `center_vectors.py`)**: Keep disabled. Only pure translation $x - c$ preserves exact `InnerProduct` ordering; L2 normalization alters vector norms and invalidates unshifted `InnerProduct` Ground Truth.
* **`SelectHeadType=Random` on skewed web corpora**: Dense duplicate/template clusters exceed `PostingPageLimit` under uniform random sampling, triggering hours of online `zero_replica_set` `Split + Reassign` refills during `BuildSSDIndex`. Always prefer `SelectHeadType=BKT` (`ParallelBKTBuild=true`).
* **`EnableDataCompression` (zstd) & `EnableDeltaEncoding` on RaBitQ codes**: Keep `false`. Orthogonally rotated RaBitQ codewords have near-maximal bit entropy, yielding minimal compression savings while adding per-query CPU decompression latency.
* **Standalone `SearchPostingPageLimit` tuning in `FILEIO` mode**: Currently `ExtraDynamicSearcher` enforces `search_posting_page_limit = posting_page_limit` internally, so setting a smaller `SearchPostingPageLimit` alone has no runtime effect.

### 6.4 Hardcoded Engine Constants Relevant to Production Operations

Several runtime constants are currently compiled into the engine rather than exposed in `.ini` (candidates for externalization if deploying multi-shard or all-in-RAM nodes):

1. **Linux `O_DIRECT` & `AioContextPool` Sizing (`ExtraFileController.rs`)**: `FILEIO` opens `_postings` with `O_DIRECT` on Linux, budgets up to `64` cache-padded `AioContext`s (`ring_cap >= max(SpdkBatchSize, 512)`) against remaining `/proc/sys/fs/aio-max-nr` slots (scaling up to `256 x 1024` when `fs.aio-max-nr` is raised), and uses non-blocking `try_lock` probing plus zero-copy `AlignedPage` callbacks. On multi-shard hosts, set `sudo sysctl -w fs.aio-max-nr=1048576`.
2. **Background BKT Tree Rebuild Threads (`RebuildThreads` in `BKT/Index.rs`)**: Offline `BuildSSDIndex` sets `RebuildThreads = NumberOfThreads` for fast bulk splits, whereas online serving (`load_index_from_folder` and post-build SPFresh) sets `RebuildThreads = 1` so background tree rebuilds do not contend with concurrent insert and search threads. Explicit `[BuildHead] RebuildThreads=<N>` is also supported.
3. **Deterministic Random Seeds (`SelectHead.rs`, `QuantizerCli.rs`)**: `SelectHeadType=Random` uses fixed seed `5489` (`ChaCha8Rng`), and `quantizer` uses `--seed 42` by default for reproducible rotation matrices.

### 6.5 Verified `213.2M` `AllowZeroReplica` & `10M` `HeadRatio` Ablations

* **`213.2M` `AllowZeroReplica=true` vs `false` Single-Variable Ablation** (identical `43,745,955`-row `BKT` `HeadIndex`, `nb=32, TPT=8, Iter=1`, `MC=32,768, SIR=256`):

| `AllowZeroReplica` (`213.2M`) | `BuildSSDIndex` (`120T`) | Total Index Disk | `1T GLAPI` Latency | `ALL Recall@10` | `GLAPI` / `SBC5K` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `false` | `8.55 h` (`30,781 s`) | `524.5 GiB` | `16.69 ms` | `91.33%` | `85.84%` / `94.17%` |
| **`true` *(Recommended)*** | **`4.83 h` (`17,388 s`, `-43.5%`)** | **`471.0 GiB` (`-53.5 GiB`)** | **`12.22 ms` (`-26.8%`)** | **`91.46%`** | `85.75%` / **`94.72%`** |

* **`10M` `HeadRatio` (`0.10 .. 0.40`) IOPS vs. Head-RAM Sweep** (`nb=64, TPT=8, Iter=2, MC=32,768, SIR=256`; default `BKT` parameters `SelectThreshold=6, SplitFactor=5` cap selection at `31.1%`, so ratios `>= 0.30` add `SelectThreshold=12, SplitFactor=2, SplitThreshold=60` in `[SelectHead]` while keeping `BKTLeafSize=8` unchanged):

| `Ratio` | Selected Heads (`HeadIndex` RAM) | Mean Posting Len | **Scanned Pages / Query (`SIR=256`)** | `32T DiskRead` | `ALL Recall@10` (`GLAPI`) | Total Build Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10` | `1.00M` (`402 MiB`) | `130.0` | `1,406` (`5.49 p/list`) | `11.04 ms` | `95.29%` (`92.47%`) | `1,292 s` |
| `0.20` *(Default)* | `2.00M` (`803 MiB`) | `65.9` | `777` (`3.04 p/list`) | `8.66 ms` | `94.79%` (`91.10%`) | **`824 s`** |
| **`0.30` *(IOPS Sweet Spot)*** | `3.02M` (`1,212 MiB`) | `44.0` | **`562` (`2.20 p/list`, `-27.7%` IO)** | **`6.41 ms` (`-26%`)** | `94.78%` (`91.01%`) | `960 s` |
| `0.40` | `3.77M` (`1,513 MiB`) | `35.3` | `476` (`1.86 p/list`) | `5.52 ms` | `94.88%` (`91.10%`) | `1,085 s` |

---

## 7. Recommended `213.2M` Optimal Pipeline: Mixed-Precision `Int8` Head + `RaBitQ 2-bit` SSD

Keeping the `20%` in-memory `HeadIndex` in native **`Int8`** while quantizing SSD postings to **`RaBitQ 2-bit`** (`--bits 2 --dist InnerProduct`) with online `O_DIRECT + libaio` forward-store exact reranking (`SearchK = 140 -> Top-10`) is the **recommended optimal configuration for `213.2M`-scale `256D Int8` serving**:

1. **Zero Head Quantization Loss & Simpler Build**: `HeadIndex` searches native `Int8` vectors directly (`[Base] ValueType=Int8`), eliminating top-layer routing quantization loss and removing the `HeadIndex/vectors.bin` code-swap step required by homogeneous `4-bit`.
2. **Compact `93 B` SSD Posting Entries (`414 GiB` Total @ `213.2M`)**: For `D = 256, bits = 2`, each `.u8bin` codeword is **`88 B`** (`64 B` packed 2-bit codes + `24 B` `6 × f32` estimator factors), and each SSD posting entry is **`93 B`** (`4 B VID + 1 B Version + 88 B Code`) — **`40.8%` smaller than `4-bit` (`157 B`)** and **`64.4%` smaller than raw `Int8` (`261 B`)**.
3. **15-bit Two-Plane `AVX-512 FastScan` + Zero-Copy / Streaming `libaio`**: `256D` `2-bit` and `4-bit` global inner-product ADC scans automatically engage `scan_posting_fast_ip_avx512` (`VPMADDUBSW`, `~1 ms` per-query compute across 256 postings) overlapped with `FileIO::multi_get_streaming`.
4. **Native Dynamic SPFresh Support**: Online `add_index` (accepting pre-encoded `UInt8` codes, `Float32`, or centered `Int8` vectors), `delete_index`, posting `split` (`add_head_index` reconstructs split medoids into the `Int8` `HeadIndex`), and `reassign` operate natively in-place.

### Step 7.1: Center Base `Int8` Vectors & Encode `RaBitQ 2-Bit`

Center the base `Int8` corpus by plain mean (identical to Step 1; `10M`-sample `center.bin` matches the full `213.2M` `int8` centroid `256/256` byte-for-byte), prepare unit-scale `Float32` queries (`q / 127.0`), and train/encode the **`2-bit`** RaBitQ `InnerProduct` model:

```bash
# 1. Plain-mean center base Int8 vectors (keep raw_base_vectors.i8bin on NVMe for forward rerank)
python3 Tools/preprocessing/center_vectors.py \
  /path/to/raw_base_vectors.i8bin \
  /path/to/center.bin \
  /path/to/plain_centered_base.i8bin

# 2. Train 2-bit RaBitQ InnerProduct model on 1M samples & stream-encode all 213.2M vectors (88 B/row)
target/release/quantizer \
  -d 256 -v Int8 -f DEFAULT -t 120 \
  -i /path/to/plain_centered_base.i8bin \
  -o /path/to/base_rabitq_b2.u8bin \
  -q RaBitQ --bits 2 --dist InnerProduct --train-samples 1000000 \
  -oq /path/to/rabitq_b2_model.bin
```

### Step 7.2: Build Native `Int8` `HeadIndex` (`head_int8_213m.ini`)

Save `head_int8_213m.ini` and run `target/release/ssdserving /path/to/head_int8_213m.ini` (`HeadIndex` stays in native `Int8` — no Step 3.2 vector swap needed):

```ini
[Base]
ValueType=Int8
DistCalcMethod=InnerProduct
IndexAlgoType=BKT
Dim=256
VectorPath=/path/to/plain_centered_base.i8bin
VectorType=DEFAULT
IndexDirectory=/path/to/spann_213m_rabitq2_idx

[SelectHead]
isExecute=true
SelectHeadType=BKT
ParallelBKTBuild=true
Ratio=0.2
; Optional IOPS-saving Ratio=0.30 (-27.7% SSD pages/query): uncomment next 4 lines
; Ratio=0.3
; SelectThreshold=12
; SplitFactor=2
; SplitThreshold=60
NumberOfThreads=120

[BuildHead]
isExecute=true
; High-Recall Optimal: NeighborhoodSize=64, RefineIterations=2 (~2.8 h, 21 GiB HeadIndex)
; Fast / Low-RAM Option: NeighborhoodSize=32, RefineIterations=1 (~1.3 h, 14.5 GiB HeadIndex)
NeighborhoodSize=64
TPTNumber=8
RefineIterations=2
GraphNeighborhoodScale=1
GraphCEFScale=1
CEF=500
MaxCheckForRefineGraph=4096
MaxCheck=4096
BKTLambdaFactor=100.0
AddCountForRebuild=10000
NumberOfThreads=120

[BuildSSDIndex]
isExecute=false
BuildSsdIndex=false
```

### Step 7.3: Build `RaBitQ 2-Bit` SSD Postings (`build_ssd_213m_2bit.ini`)

Save `build_ssd_213m_2bit.ini` and execute `SPTAGTest`:

* **`AssignVectorPath`**: Points to `plain_centered_base.i8bin` so `BuildSSDIndex` routes all `213.2M` vectors against the `Int8` `HeadIndex` using exact `Int8` distances while writing `88 B` `2-bit` codewords into `_postings`.
* **`AllowZeroReplica=true`**: Recommended at `200M+` to avoid tail split storms (`-43.5%` build time).
* **`RNGBackfill`**: Set `true` for maximum recall completeness (`414 GiB` @ `213.2M`, fills all `16` replicas per vector), or `false` for `~2×` faster `BuildSSDIndex` and `~25%` smaller postings (`~330–375 GiB`).

```ini
[Benchmark]
VectorPath=/path/to/base_rabitq_b2.u8bin
QueryPath=/path/to/queries_unit.fbin
TruthPath=/path/to/unshifted_ip_truth_k10.bin
ForwardVectorPath=/path/to/raw_base_vectors.i8bin
RawQueryPath=/path/to/raw_queries.i8bin
ForwardValueType=Int8
RerankDistMethod=InnerProduct
QuantizerFilePath=/path/to/rabitq_b2_model.bin
IndexPath=/path/to/spann_213m_rabitq2_idx
OutputFile=/path/to/build_213m_2bit.json
ValueType=Float
Dimension=256
BaseVectorCount=213188895
InsertVectorCount=0
DeleteVectorCount=0
BatchNum=1
TopK=10
SearchK=140
NumBuildThreads=120
NumSearchThreads=32
NumInsertThreads=16
NumQueries=3000
DistMethod=InnerProduct
Rebuild=false
RebuildSSDOnly=true
Layers=1

[BuildHead]
NeighborhoodSize=64
MaxCheck=4096

[BuildSSDIndex]
Storage=FILEIO
NumberOfThreads=120
ReplicaCount=16
PostingPageLimit=16
SearchPostingPageLimit=16
BufferLength=16
PostingVectorLimit=1
ExcludeHead=false
AllowZeroReplica=true
AssignVectorPath=/path/to/plain_centered_base.i8bin
RNGBackfill=true
InternalResultNum=128
SearchInternalResultNum=128
SpdkBatchSize=128
EnableADC=true
LatencyLimit=50
AppendThreadNum=48
MaxCheck=4096
MaxSizeGB=520
StartFileSizeGB=400
GrowthFileSizeGB=20
MaxID=2147483647
ShareDB=true
DisableCheckpoint=true
DistributedVersionMap=false
SearchCheckVersionMapOnlyLayer0=true
```

```bash
BENCHMARK_CONFIG=/path/to/build_ssd_213m_2bit.ini \
BENCHMARK_OUTPUT=/path/to/build_213m_2bit.json \
  target/release/SPTAGTest --run_test=SPFreshTest/BenchmarkFromConfig
```

### Step 7.4: Recommended `213.2M` Serving / Evaluation Configuration (`eval_213m_2bit.ini`)

* **Operating Point Presets** (hot-tunable at query time via `MaxCheck`, `SearchInternalResultNum`, `SpdkBatchSize`, and `SearchK` without rebuilding):
  * **Balanced Production Optimal *(shown below)***: `MaxCheck=32768, SearchInternalResultNum=256, SpdkBatchSize=256, SearchK=140` -> **`92.95%` weighted `Recall@10`, `21.99 ms` mean latency, `1,263 QPS` (`32T`)**.
  * **High-Recall Tier (`94%+`)**: `MaxCheck=32768, SearchInternalResultNum=384, SpdkBatchSize=384, SearchK=140` -> **`94.02%` weighted `Recall@10` (`GLAPI 88.83%`), `30.83 ms`, `936 QPS`**.
  * **Low-Latency / High-QPS Tier (`~11 ms`)**: `MaxCheck=8192, SearchInternalResultNum=128, SpdkBatchSize=128, SearchK=140` -> **`88.18%` weighted `Recall@10`, `11.04 ms`, `1,987 QPS`**.
* **Storage Topology Guidance for `ForwardVectorPath` (`51 GiB` @ `213.2M`)**:
  * **NVMe RAID0 or Dedicated Forward Disk / KV *(Recommended)***: Keep `SearchK = 140`; `140` parallel `O_DIRECT + libaio` 4KB reads add only `~1.4 ms` at `32` threads (`~0.57 ms` at `1` thread).
  * **Single Shared NVMe Drive (Postings + Forward File on Same Disk)**: Lower `SearchK` to **`80–100`** at high concurrency (`32T`) to halve random 4KB forward-read IOPS contention (`4,480 -> ~2,560` concurrent reads) while preserving `1T` latency wins (`-15%` to `-17%` faster than `4-bit`).

```ini
[Benchmark]
VectorPath=/path/to/base_rabitq_b2.u8bin
QueryPath=/path/to/queries_unit.fbin
TruthPath=/path/to/unshifted_ip_truth_k10.bin
ForwardVectorPath=/path/to/raw_base_vectors.i8bin
RawQueryPath=/path/to/raw_queries.i8bin
ForwardValueType=Int8
RerankDistMethod=InnerProduct
QuantizerFilePath=/path/to/rabitq_b2_model.bin
IndexPath=/path/to/spann_213m_rabitq2_idx
OutputFile=/path/to/eval_213m_2bit.json
ValueType=Float
Dimension=256
BaseVectorCount=213188895
InsertVectorCount=0
DeleteVectorCount=0
BatchNum=1
TopK=10
SearchK=140
NumBuildThreads=120
NumSearchThreads=32
NumInsertThreads=16
NumQueries=3000
DistMethod=InnerProduct
Rebuild=false
Layers=1

[BuildHead]
NeighborhoodSize=64
MaxCheck=32768

[BuildSSDIndex]
Storage=FILEIO
NumberOfThreads=120
ReplicaCount=16
PostingPageLimit=16
SearchPostingPageLimit=16
BufferLength=16
PostingVectorLimit=1
ExcludeHead=false
InternalResultNum=256
SearchInternalResultNum=256
SpdkBatchSize=256
EnableADC=true
; Keep 0 on clean AllowZeroReplica=true static builds (0 split-twin heads);
; enable (384 / 2.0 / 0.5) when AllowZeroReplica=false or after heavy dynamic split workloads:
HeadSearchBeam=0
QueryRngFactor=0
RabitqLcbWeight=0
LatencyLimit=50
AppendThreadNum=48
MaxCheck=32768
MaxSizeGB=520
StartFileSizeGB=400
GrowthFileSizeGB=20
MaxID=2147483647
ShareDB=true
DisableCheckpoint=true
DistributedVersionMap=false
SearchCheckVersionMapOnlyLayer0=true
```

### 7.5 Measured `213.2M` Five-Query-Set Summary (`Int8` Head + `RaBitQ 2-bit` SSD, `SearchK = 140` Online `O_DIRECT` Rerank Included)

* **Disk Size (`213.2M`)**: **`414 GiB`** (`HeadIndex = 21 GiB` + `Postings = 374.8 GiB` + `Meta = 18 GiB`), **`-22.8%`** smaller than `RaBitQ 4-bit` (`536 GiB`) and **`-47.8%`** smaller than unquantized `Int8` (`793 GiB`).

| Operating Point (`32` Search Threads, `SearchK = 140`) | **`BC`** | **`GLAPI`** | **`SBC5K`** | **`DQA`** | **`AAO`** | **Weighted `Recall@10`** | **Weighted `Mean` (ms)** | **Mean `QPS` (`32T`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MC = 8,192, SIR = 128`** | `80.29%` | `80.13%` | `91.88%` | `96.06%` | `91.32%` | **`88.18%`** *(vs. `4-bit` `87.20%`)* | **`11.04 ms`** *(incl. `1.4 ms` rerank)* | **`1,987`** |
| **`MC = 16,384, SIR = 256`** | `85.87%` | `85.09%` | `94.82%` | `97.17%` | `94.24%` | **`91.67%`** | **`18.78 ms`** | **`1,502`** |
| **`MC = 32,768, SIR = 256` *(Optimal)*** | `87.72%` | `86.50%` | `95.95%` | `98.02%` | `95.56%` | **`92.95%`** *(vs. `4-bit` `93.07%`)* | **`21.99 ms`** *(vs. `4-bit` `49.57 ms`)* | **`1,263`** *(vs. `610`)* |
| **`MC = 32,768, SIR = 384`** | **`89.54%`** | **`88.83%`** | **`96.45%`** | **`98.26%`** | **`96.18%`** | **`94.02%`** | **`30.83 ms`** | **`936`** |

### 7.6 Controlled `10M` Same-Host `AVX-512` `2-Bit (SK=140)` vs `4-Bit (SK=40)` Latency Breakdown (Single Shared NVMe)

Both arms below share the exact same `2.00M` `BKT` Head IDs on Dual Xeon Gold 6530 (`AVX-512 FastScan` active on **both** `2-bit` and `4-bit`) with both `_postings` and `ForwardVectorPath` (`2.4 GiB`) co-located on a **single NVMe drive**:

* **Index Disk (`10M`)**: `2-bit Mixed` = **`20 GiB`** (`1.0 GiB Int8 Head + 19 GiB Postings`) vs `4-bit` = **`26 GiB`** (**`-23.1%` disk**).

| Operating Point (`MC / SIR`) | Arm (`O_DIRECT` Rerank On) | `ALL R@10` (`GLAPI` / `SBC5K`) | **`1T GLAPI` (`Disk / Comp / Rerank`)** | **`32T` Mean (`Head / Disk / Comp / Rerank`)** | `32T QPS` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`8,192 / 128`** | **`2-bit (SK=140)`** | `87.89%` (`83.90% / 89.66%`) | **`2.19 ms`** (`0.61 / 0.24 / 0.57`) | `22.80 ms` (`2.49 / 9.82 / 0.85 / 9.64`) | `1,360` |
| **`8,192 / 128`** | `4-bit (SK=40)` | `87.99%` (`83.87% / 89.78%`) | `2.18 ms` (`0.78 / 0.21 / 0.26`) | `20.54 ms` (`3.19 / 12.13 / 0.70 / 4.52`) | `1,512` |
| **`16,384 / 256`** | **`2-bit (SK=140)`** | `93.62%` (`90.22% / 94.79%`) | **`3.31 ms` (`-12%`)** (`0.94 / 0.43 / 0.57`) | **`37.41 ms`** (`4.95 / 19.79 / 1.57 / 11.11`) | **`836`** |
| **`16,384 / 256`** | `4-bit (SK=40)` | `93.81%` (`90.53% / 94.81%`) | `3.78 ms` (`1.24 / 0.43 / 0.27`) | `37.86 ms` (`6.79 / 25.42 / 1.10 / 4.55`) | `817` |
| **`32,768 / 256`** | **`2-bit (SK=140)`** | `94.53%` (`90.64% / 96.27%`) | **`4.72 ms` (`-15%`)** (`0.96 / 0.44 / 0.57`) | **`37.31 ms`** (`10.37 / 17.78 / 1.02 / 8.15`) | `811` |
| **`32,768 / 256`** | `4-bit (SK=40)` | `94.65%` (`91.06% / 96.14%`) | `5.58 ms` (`1.21 / 0.44 / 0.27`) | `37.97 ms` (`12.10 / 20.72 / 0.97 / 4.18`) | `814` |
| **`32,768 / 384`** | **`2-bit (SK=140)`** | `95.77%` (`92.90% / 96.97%`) | **`5.36 ms` (`-17%`)** (`1.30 / 0.65 / 0.57`) | **`51.74 ms`** (`10.66 / 28.58 / 2.06 / 10.44`) | **`604`** |
| **`32,768 / 384`** | `4-bit (SK=40)` | `96.01%` (`93.42% / 96.98%`) | `6.44 ms` (`1.71 / 0.66 / 0.27`) | `55.02 ms` (`14.17 / 34.77 / 1.65 / 4.43`) | `564` |

### 7.7 `Head` Latency, Zero-Extra-IO `Recall@10`, and Dynamic `Insert` Optimizations (`10M FBV9 A` Controlled Ablation)

On top of the `Int8 Head + RaBitQ 2-bit SSD` baseline (`1c0a3b69`), three orthogonal engine optimizations accelerate `Head` routing, lift `2-bit` `Recall@10` past `4-bit` at zero extra SSD reads, and raise dynamic SPFresh insert throughput by **`4.61×`** on Dual Xeon Gold 6530 (`AVX-512 VNNI`, Linux THP `[madvise]`):

1. **`Head` Search Acceleration (`-24%` to `-31.5%` Head Latency at Identical Recall)**:
   * Query-pinned `AVX-512 VNNI` (`VPDPBUSD`) 256D `Int8` inner-product kernel (`PreparedCosineI8Query256`), 4-cache-line (`256 B`) unvisited-neighbor prefetching in `BKT::search_internal`, single-word `(epoch << 32) | vid` `OptHashPosVector` (`O(1)` `clear()`, single cache-line probe), and Linux `MADV_HUGEPAGE` on multi-megabyte `Dataset` and workspace buffers (`AnonHugePages` `0 -> 988 MiB`).

| Operating Point (`MC / SIR`, Exact Same Recall) | `ALL Recall@10` | **Baseline `1T Head` -> Opt `1T Head`** | **Baseline `32T Head` -> Opt `32T Head`** | `32T QPS` (`Base -> Opt`) |
| :--- | :---: | :---: | :---: | :---: |
| **`8,192 / 128`** | `88.054%` | `0.73 ms -> 0.54 ms` (**`-26.0%`**) | `2.49 ms -> 2.11 ms` (**`-15.3%`**) | `1,392 -> 1,383` *(NVMe IOPS cap)* |
| **`16,384 / 256`** | `93.658%` | `1.37 ms -> 1.02 ms` (**`-25.5%`**) | `5.10 ms -> 4.21 ms` (**`-17.5%`**) | `857 -> 852` *(NVMe IOPS cap)* |
| **`32,768 / 256`** | `94.554%` | `2.76 ms -> 1.89 ms` (**`-31.5%`**) | `12.00 ms -> 9.13 ms` (**`-23.9%`**) | `823.3 -> 852.2` (**`+3.5%`**) |
| **`32,768 / 384`** | `95.801%` | `2.82 ms -> 1.99 ms` (**`-29.4%`**) | `12.50 ms -> 8.89 ms` (**`-28.9%`**) | `618.3 -> 616.3` *(NVMe IOPS cap)* |
| **`49,152 / 256`** | `94.663%` | `4.03 ms -> 2.83 ms` (**`-29.8%`**) | `17.32 ms -> 13.65 ms` (**`-21.2%`**) | `740.9 -> 833.0` (**`+12.4%`**) |

2. **Zero-Extra-IO `Recall@10` Optimization (`HeadSearchBeam=384, QueryRngFactor=2.0, RabitqLcbWeight=0.5`)**:
   * Preserves the closest `32` core heads unconditionally while pruning redundant split-twin centroids in the tail (`#33..#256` from a `384`-candidate beam) and scoring `2-bit` codes with `f_error` lower-confidence bounds (`SIR = 256` postings, `SK = 140` rerank, `20 GiB` disk unchanged):

| Configuration (`MC = 32,768, SIR = 256, SK = 140`) | **`ALL Recall@10`** | **`BC`** | **`GLAPI`** | **`SBC5K`** | **`DQA`** | **`AAO`** | `32T Mean` / `QPS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `2-bit` (`20 GiB`)** | `94.554%` | `90.69%` | `90.66%` | `96.21%` | `97.97%` | `96.95%` | `37.41 ms` / `823.3` |
| **Homogeneous `4-bit` (`26 GiB`, `SK = 40`)** | `94.650%` | — | `91.06%` | `96.14%` | — | — | `37.97 ms` / `814.0` |
| **Optimized `2-bit` (`Beam=384, QRNG=2.0, LCB=0.5`, `20 GiB`)** | **`94.752%` (`+0.198%`)** | **`91.24%` (`+0.55%`)** | **`90.70%`** | **`96.39%` (`+0.18%`)** | **`98.11%` (`+0.14%`)** | **`97.16%` (`+0.21%`)** | **`37.11 ms` / `839.4`** |

3. **Dynamic SPFresh Online Insert Throughput (`9.9M -> 10.0M`, `5 × 20,000` Vectors, `16` Insert Threads)**:
   * Routes and RNG-prunes mixed-precision inserts directly in RAM over native `Int8` head vectors (`add_index_with_assign` + `rng_selection_with_raw`), parallelizes zero-allocation `RaBitQ` batch encoding via `rayon`, clusters overflowing `2-bit` postings once in isometric rotated `Float32` space (`decode_for_isometric_clustering`, eliminating `~25,000` `rotate_vec_transpose` calls per split), and precomputes `ADC` head queries once per posting in `collect_reassign`:

| Insert Arm (`9.9M -> 10.0M`, `100K` Vectors, `16T`) | **Aggregate Throughput** | Total Time | **Batch 1 (`~1,570` Splits)** | **Steady-State Batches (`3–5`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (`Float32`, `1c0a3b69`)** | `655.5 vec/s` (`1.00×`) | `152.55 s` | `264.2 vec/s` (`75.7 s`) | `~1,027 vec/s` (`[1078.7, 1025.5, 978.2]`) |
| **Optimized (`Float32` Input)** | **`3,021.1 vec/s` (`4.61×`)** | **`33.10 s`** | **`2,292.5 vec/s` (`8.7 s`, `8.68×`)** | **`~3,545 vec/s` (`3.45×`, `[3597.9, 3498.1, 3537.8]`)** |
| **Optimized (Native Centered `Int8` Input)** | **`2,747.3 vec/s` (`4.19×`)** | **`36.40 s`** | **`1,814.8 vec/s` (`11.0 s`, `6.87×`)** | **`~3,437 vec/s` (`3.35×`, peak `3,713.8 vec/s`)** |

### 7.8 Full-Scale `213.2M` Same-Host Validation (`337 GiB` Index, Per-Socket NUMA `HeadIndex`, and `101×` Dynamic Insert)

Validated end-to-end on `213,188,895` `FBV9 A` vectors (`43,745,955` BKT heads, `nb=32, Iter=1, AllowZeroReplica=true, RNGBackfill=false` -> **`337 GiB` total disk**, `-28.5% / -134 GiB` vs. `471 GiB` `4-bit AZR=true`) on Dual Xeon Gold 6530 (`2` NUMA sockets, `128` threads):

1. **`BuildSSDIndex` Acceleration (`2.42×` Faster)**:
   * Zero-copy `raw_sample_ptr` + `AVX-512 VNNI` in `approximate_rng_with_options`, lock-free atomic quantizer reads, `O(1)` linear `head_offsets` prefix scan, and per-NUMA-socket local `HeadIndex` replicas cut `9.9M` `BuildSSDIndex` from `1,324.8 s` to **`548.3 s` (`2.42×`)**, with `80%` dynamic bulk-load fill factor reserving `20%` in-page headroom (`0` Day-1 online splits across `100K` inserts).
2. **`213.2M` `Head` & Stage-1 Search Latency (`13,749` Queries Across All 5 Sets, Identical Recall)**:
   * Automatic per-socket `MPOL_PREFERRED + MADV_HUGEPAGE` `HeadIndex` replication (`NumaUtils.rs`, `15.6 GiB` `AnonHugePages` per socket) eliminates cross-socket UPI traffic across concurrent search threads:

| Operating Point (`213.2M`, `337 GiB`) | `ALL Recall@10` | **`1T GLAPI Head` (`Base -> Opt`)** | **`32T Head` (`Base -> W3 -> W4_NUMA`)** | **`32T Stage-1` (`Head + Disk + Comp`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`MC = 8,192, SIR = 128`** | `84.99%` | `1.29 ms -> 0.74 ms` (**`-42.6%`**) | `2.97 ms -> 2.32 ms` (**`-21.9%`**) | `5.18 ms -> 4.28 ms` (**`-17.4%`**) |
| **`MC = 16,384, SIR = 256`** | `89.68%` | `2.34 ms -> 1.38 ms` (**`-41.0%`**) | `4.41 ms -> 3.07 ms` (**`-30.4%`**) | `9.34 ms -> 8.16 ms` (**`-12.6%`**) |
| **`MC = 32,768, SIR = 256` *(Optimal)*** | **`91.363%`** | **`5.52 ms -> 2.32 ms` (`-58.0%`, `2.38×`)** | **`9.65 -> 6.54 -> 5.46 ms` (`-43.4%`)** | **`14.19 ms -> 9.78 ms` (`-31.1%`)** |
| **`MC = 32,768, SIR = 384`** | **`92.361%`** | `3.91 ms -> 2.40 ms` (**`-38.6%`**) | **`10.19 ms -> 6.80 ms` (`-33.3%`)** | `23.45 ms -> 21.10 ms` (**`-10.0%`**) |

3. **`213.2M -> 213.3M` Dynamic SPFresh Insert (`5 × 20,000 = 100,000` Vectors, `16` Insert Threads)**:
   * Selecting non-head split medoids under `ExcludeHead=false` (eliminating `8.35M` existing-head domino merge-split cascades), guarding `new_heads_id[k] != head_id` against duplicate-cluster self-split spin loops, preserving exact `Int8` multi-replicas during `2-bit` splits, pooling `16 MiB` `ExtraWorkSpace` buffers, and scaling `AddCountForRebuild` proportionally (`>= 5%` head growth) cut `213.2M` `100K` insert time from **`90.2 minutes` (`18.5 vec/s`) to `53.5 seconds` (`1,869.2 vec/s` = `101.2×` speedup)**:

| `213.2M` Dynamic Insert Arm (`5 × 20K`, `16T`) | **Aggregate Throughput** | **Total Time** | **Batch 1 (`20K`)** | **Batches 1..5 (`vec/s`)** | Post-Insert `QPS` (`MC=4k, IR=128`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`1c0a3b69`, `Float32`)** | `18.5 vec/s` (`1.0×`) | `5,413.3 s` (`90.2 min`) | `3.9 vec/s` (`5,129.3 s`) | `[3.9, 534.7, 122.0, 497.6, 471.9]` | `2,008.2` (`15.15 ms`) |
| **Optimized (`8c61e70`, `Float32`)** | **`1,666.7 vec/s` (`90.2×`)** | **`60.0 s`** | **`1,249.5 vec/s` (`16.0 s`, `320.6×`)** | **`[1249.5, 2651.8, 3638.6, 882.5, 2421.2]`** | **`2,343.0` (`13.14 ms`)** |
| **Optimized (`8c61e70`, Native `Int8`)** | **`1,869.2 vec/s` (`101.2×`)** | **`53.5 s`** | **`1,140.9 vec/s` (`17.5 s`, `293.1×`)** | **`[1140.9, 2559.4, 1328.7, 2558.5, 3768.5]`** | **`2,350.3` (`13.11 ms`)** |




