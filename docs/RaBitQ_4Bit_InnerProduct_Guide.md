# RaBitQ 4-Bit Inner-Product Indexing and Rerank Guide (`256D Int8`)

This guide specifies the end-to-end workflow, mathematical invariants, binary layouts, and configuration parameters for building and serving **RaBitQ 4-bit** SPANN / SPFresh indexes on `256D Int8` semantic embeddings under `DistCalcMethod=InnerProduct` with **4× oversampling and full-precision rerank (`Recall10@40`)**.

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
| **`SearchK` / `ResultNum`** | `[Benchmark]` / `[BuildSSDIndex]` | `40` (`4× TopK`) | Candidate count returned for full-precision `Int8` rerank (`20` to reduce forward-store reads; `40–80` for maximum recall). |
| **`ReplicaCount` / `PostingPageLimit` / `BufferLength`** | `[BuildSSDIndex]` | `16 / 16 / 16` *(or `12 / 12 / 12`)* | Build-time storage vs. recall knob. Keep all three equal (`16` = high-recall flagship `~536 GiB` @ 213M; `12` = disk-saving `~465 GiB` @ 213M). |
| **`NumberOfThreads` / `AppendThreadNum`** | `[SelectHead]` / `[BuildHead]` / `[BuildSSDIndex]` | `80%–95%` of CPU cores / `32–48` | Scale build threads to physical host logical cores; size `AppendThreadNum` for dynamic SPFresh split workers. |
| **`StartFileSizeGB` / `MaxSizeGB`** | `[BuildSSDIndex]` | `~2.5 GiB` per `1M` vecs (`16p`) | Pre-allocates the `_postings` file to avoid online file-growth stalls during bulk build and streaming inserts. |

### 6.2 Guardrail Parameters (Must Pin Explicitly in `.ini` — Do Not Omit)

| Parameter | Pin Value | Why Omitting It Hurts |
| :--- | :---: | :--- |
| **`SelectHeadType` & `ParallelBKTBuild`** | `BKT` & `true` | Uniform `BKT` clustering (`~1 min` @ 10M) prevents dense clusters from overflowing `PostingPageLimit` during `BuildSSDIndex`, eliminating **`2.9×` slower** `zero_replica_set` online split storms caused by `Random` sampling. |
| **`NeighborhoodSize` & `TPTNumber` & `RefineIterations`** | `64`, `8`, `2` *(or `32, 8, 1` fast)* | At `200M+` (`43.7M` heads), `RefineIterations=2` builds two-hop global highway edges needed for `93%+` recall (`~2.8 h` `BuildHead`); `32, 8, 1` cuts `BuildHead` to `1.30 h` and `HeadIndex` to `12 GiB` (`91.33%` recall). Never set `RefineIterations=0` (`~5%` loss). |
| **`GraphNeighborhoodScale` & `GraphCEFScale`** | `1` & `1` | If omitted in custom `.ini`, `BKT` falls back to single-index defaults (`2.0` & `2.0`, expanding `CEF` to `2000` and neighbors to `128`), making `BuildHead` **`3.6×` slower** and adding **`+30 GiB` RAM**. |
| **`CEF` & `MaxCheckForRefineGraph`** | `500` & `4096` | Paired with `RefineIterations=2` and `TPTNumber=8`, preserves full-scale routing recall while keeping `200M+` `BuildHead` under `~2.8 h`. |
| **`[BuildSSDIndex] MaxCheck` & `InternalResultNum` *(Build-time)*** | `4096` & `128` | Exact lossless knee point: `8192` slows `BuildSSDIndex` by `2.5×` with `0%` gain, while dropping to `(2048, 64)` loses `-0.8%` recall on `BC/GLAPI` and saves `<7%` time. |
| **`ExcludeHead`** | `false` | `SPANN::Options` defaults to `true` (`SPTAGTest` overrides to `false`); pinning `false` ensures the `20%` head vectors are also written into SSD postings for uniform ADC scoring. |
| **`AllowZeroReplica`** | `false` | Keeps 100% vector completeness by splitting and refilling overflowed dense clusters during `BuildSSDIndex` for maximum recall. |
| **`PostingVectorLimit`** | `1` | `SPANN::Options` defaults to `118`, which silently forces `PostingPageLimit >= ceil(118 * entry_bytes / 4096)` even when a smaller page limit is requested. |
| **`MaxID`** *(when corpus + inserts > `1B`)* | `2147483647` | `SPANN::Options` defaults to `1,000,000,000` (`1B`); any `VID >= MaxID` is **silently skipped** during posting scan without error. |

### 6.3 Parameters Not Recommended to Modify

* **Origin-shift flags (`--norm`, `--norm_center` in `center_vectors.py`)**: Keep disabled. Only pure translation $x - c$ preserves exact `InnerProduct` ordering; L2 normalization alters vector norms and invalidates unshifted `InnerProduct` Ground Truth.
* **`SelectHeadType=Random` on skewed web corpora**: Dense duplicate/template clusters exceed `PostingPageLimit` under uniform random sampling, triggering hours of online `zero_replica_set` `Split + Reassign` refills during `BuildSSDIndex`. Always prefer `SelectHeadType=BKT` (`ParallelBKTBuild=true`).
* **`EnableDataCompression` (zstd) & `EnableDeltaEncoding` on RaBitQ codes**: Keep `false`. Orthogonally rotated 4-bit RaBitQ codewords have near-maximal bit entropy, yielding minimal compression savings while adding per-query CPU decompression latency.
* **Standalone `SearchPostingPageLimit` tuning in `FILEIO` mode**: Currently `ExtraDynamicSearcher` enforces `search_posting_page_limit = posting_page_limit` internally, so setting a smaller `SearchPostingPageLimit` alone has no runtime effect.

### 6.4 Hardcoded Engine Constants Relevant to Production Operations

Several runtime constants are currently compiled into the engine rather than exposed in `.ini` (candidates for externalization if deploying multi-shard or all-in-RAM nodes):

1. **Linux `O_DIRECT` & `AioContextPool` Sizing (`ExtraFileController.rs`)**: Aligned 1:1 with C++ `ExtraFileController.cpp`: `FILEIO` opens `_postings` with `O_DIRECT` on Linux (`UseDirectIO` applies to `ROCKSDBIO`), sets per-context depth to `SpdkBatchSize`, and sizes context count as `max(IOThreadsPerHandler, 2 * max(SearchThreadNum, NumberOfThreads) + (Layers + 1) * (InsertThreadNum + ReassignThreadNum + AppendThreadNum))` (with automatic fallback if OS `fs.aio-max-nr` is tighter). On multi-shard hosts, raise `sudo sysctl -w fs.aio-max-nr=1048576` for full concurrency.
2. **Background BKT Tree Rebuild Threads (`RebuildThreads` in `BKT/Index.rs`)**: Standalone `BKT` defaults to `1` matching C++; in `SPANN`, offline `BuildSSDIndex` sets `RebuildThreads = NumberOfThreads`, while online serving / dynamic SPFresh splits align `RebuildThreads` to `max(AppendThreadNum, ReassignThreadNum)` (and always cap at `available_parallelism()` so smaller serving VMs never oversubscribe). Explicit `[BuildHead] RebuildThreads=<N>` is also supported.
3. **Deterministic Random Seeds (`SelectHead.rs`, `QuantizerCli.rs`)**: `SelectHeadType=Random` uses fixed seed `5489` (`ChaCha8Rng`), and `quantizer` uses `--seed 42` by default for reproducible rotation matrices.

---

## 7. Mixed-Precision `Int8` Head + `RaBitQ 2-bit` SSD, `AVX-512 FastScan` & Streaming `libaio`

For high-dimensional two-tower inner-product workloads (`256D Int8` `FBV9 A`), keeping the `20%` in-memory `HeadIndex` in unquantized **`Int8`** while quantizing SSD postings to **`RaBitQ 2-bit`** (`--bits 2 --dist InnerProduct`) with online `O_DIRECT + libaio` forward-store reranking (`SearchK = 140 -> Top-10`) eliminates top-layer routing quantization loss and halves SSD posting I/O bandwidth:

* **Build & Dynamic SPFresh Support**:
  * Build `HeadIndex` directly on the centered `Int8` corpus (`[Base] ValueType=Int8`), then build SSD postings with `[Base] ValueType=Float`, `QuantizerFilePath=rabitq_b2_model.bin`, and `[BuildSSDIndex] AssignVectorPath=/path/to/centered_base.i8bin` (`RNGBackfill=true` optional; if `AssignVectorPath` is omitted, `BuildSSDIndex` automatically reconstructs vectors from the stored `RaBitQ` codes).
  * Online dynamic `add_index` (accepting either pre-encoded `UInt8` codes, `Float32`, or centered `Int8` vectors), `delete_index`, posting `split` (`add_head_index` automatically reconstructs split medoids into the `Int8` `HeadIndex`), and `reassign` work natively in-place.
* **15-bit Two-Plane `AVX-512 FastScan` + Streaming `libaio`**:
  * `256D` `2-bit` and `4-bit` global inner-product ADC scans automatically engage the `VPMADDUBSW` `FastIpQuery256` kernel (`~6.5x–8x` faster posting compute) overlapped with `FileIO::multi_get_streaming` (`64`-page `io_getevents` micro-batches).
  * In `SPTAGTest` (`BenchmarkFromConfig`), configure `ForwardVectorPath`, `RawQueryPath`, optional `ForwardValueType` (`Int8` / `UInt8` / `Float`), and optional `RerankDistMethod` (`InnerProduct` or `L2`) to include online `O_DIRECT + libaio` forward-store exact reranking inside end-to-end latency and QPS measurements.

### 7.1 Measured `213.2M` Five-Query-Set Summary (`Int8` Head + `RaBitQ 2-bit` SSD, `SearchK = 140` Online `O_DIRECT` Rerank Included)

* **Disk Size (`213.2M`)**: **`414 GiB`** (`HeadIndex = 21 GiB` + `Postings = 374.8 GiB` + `Meta = 18 GiB`), **`-22.8%`** smaller than `RaBitQ 4-bit` (`536 GiB`) and **`-47.8%`** smaller than unquantized `Int8` (`793 GiB`).

| Operating Point (`32` Search Threads, `SearchK = 140`) | **`BC`** | **`GLAPI`** | **`SBC5K`** | **`DQA`** | **`AAO`** | **Weighted `Recall@10`** | **Weighted `Mean` (ms)** | **Mean `QPS` (`32T`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MC = 8,192, SIR = 128`** | `80.29%` | `80.13%` | `91.88%` | `96.06%` | `91.32%` | **`88.18%`** *(vs. `4-bit` `87.20%`)* | **`11.04 ms`** *(incl. `1.4 ms` rerank)* | **`1,987`** |
| **`MC = 16,384, SIR = 256`** | `85.87%` | `85.09%` | `94.82%` | `97.17%` | `94.24%` | **`91.67%`** | **`18.78 ms`** | **`1,502`** |
| **`MC = 32,768, SIR = 256`** | `87.72%` | `86.50%` | `95.95%` | `98.02%` | `95.56%` | **`92.95%`** *(vs. `4-bit` `93.07%`)* | **`21.99 ms`** *(vs. `4-bit` `49.57 ms`)* | **`1,263`** *(vs. `610`)* |
| **`MC = 32,768, SIR = 384`** | **`89.54%`** | **`88.83%`** | **`96.45%`** | **`98.26%`** | **`96.18%`** | **`94.02%`** | **`30.83 ms`** | **`936`** |

### 7.2 Near-Lossless Storage Compaction (`--compact-ip`, `PackStaticPostings`, `HeadReplicaCount`)

Three orthogonal storage optimizations cut the `RaBitQ 2-bit` SSD posting footprint by **`-47.4%`** (`-63.2%` vs. `4-bit` postings) while preserving `< 0.1%` recall delta and full Copy-on-Write dynamic SPFresh `Add / Delete / Split / Reassign`:

1. **Compact `2×f16` Global-IP Factors (`quantizer --compact-ip`, Model `v7`)**:
   * Standard global-IP `RaBitQ v5` appends `6 × f32 = 24 B` per vector (`f_add, f_rescale, f_error, delta, lower_value, ip_add`), even though global inner-product ADC only consumes `(f_rescale, ip_add)` (and unbiased reconstruction derives `delta = -0.5 * f_rescale`).
   * Passing `--compact-ip` to `quantizer` (`--dist InnerProduct` without `--rabitq-centroids`) stores normalized `(f_rescale / u_res, (ip_add - 1) / u_add)` as IEEE-754 `f16` (`4 B` total, backed by two model-header RMS scale units `(u_res, u_add)` so arbitrary-magnitude `FP32` corpora never overflow or underflow `f16`), shrinking `256D` `2-bit` entries from **`93 B` -> `73 B` (`-21.5%`)** (`64 B` code + `4 B` `2×f16` + `5 B` VID/version). `FastIpQuery256` folds `(u_res, u_add)` into query constants and decodes the `2×f16` factors inline inside the `AVX-512` posting kernel.
2. **Zero-Straddle Tail Bin-Packing with Reference-Counted Block Reclamation (`[BuildSSDIndex] PackStaticPostings=true`)**:
   * Full `4 KB` pages of each bucket remain dedicated (`0 B` waste), while `< 4 KB` partial tail remainders are packed via 64-way Best-Fit bin-packing inside shared `4 KB` tail pages **without ever crossing a `4 KB` boundary** (encoding `PACKED_BLK_TAG | (tail_offset << 48) | tail_blk` on `blocks[num_blocks - 1]` in `SPTAGFullList.bin`), and unused trailing preallocated blocks are truncated via `finalize_packed_static()`.
   * **Zero extra read IOPS**: every bucket of byte length $S$ touches **strictly $\lceil S / 4096 \rceil$ pages** (identical to unpacked `FileIO`), and `multi_get_into` / `multi_get_streaming` (`libaio`) deduplicate reads when multiple probed buckets share the same `4 KB` tail page.
   * **Zero dead space on dynamic updates**: `BlockController` maintains a `1 Byte / 4 KB` reference-count array (`~25 MB` RAM per `100 GiB` of postings, rebuilt automatically from `SPTAGFullList.bin` on load). Dynamic `merge` Copy-on-Writes only the single partial tail page (leaving full `4 KB` pages untouched in-place), and `merge` / `put` / `delete` decrement block reference counts so shared tail blocks are automatically reclaimed into `free_blocks` as soon as their last referencing bucket updates or is deleted.
3. **Differential Head Replica Cap (`[BuildSSDIndex] HeadReplicaCount=<N>`)**:
   * Caps SSD posting replication for the `20%` vectors already resident in the in-memory `HeadIndex` (e.g. `HeadReplicaCount=4` while keeping `ReplicaCount=16` for the `80%` non-head vectors), cutting total posting entries by **`-15.0%`** without hurting boundary routing recall.

#### Measured `10M` `FBV9 A` (`256D`, `GLAPI`, `SearchK = 140` Online `O_DIRECT` Rerank) Storage Ablation

| Configuration (`10M` `FBV9 A`, `2M` `Int8` Head) | Entry Size | Logical Postings | Physical `_postings` | `4 KB` Page-Tail Waste | `Recall@10` (`SIR = 128 / 256 / 384`) | `32T QPS` (`SIR = 384`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RaBitQ 4-bit` Baseline** (`157 B`, `4 KB`-aligned, `16/16` rep) | `157 B` | `23.39 GiB` | `25.11 GiB` *(28.0 GiB prealloc)* | `6.85%` | — | — |
| **Standard `RaBitQ 2-bit`** (`93 B`, `4 KB`-aligned, `16/16` rep) | `93 B` | `13.80 GiB` | `17.58 GiB` | `21.48%` | `85.16% / 90.65% / 93.10%` | `1,069` |
| **`+ --compact-ip` + `PackStaticPostings=true`** (`73 B`, `16/16` rep) | `73 B` | `10.84 GiB` | **`10.84 GiB` (`-38.3%`)** | **`0.00%`** | `85.08% / 90.67% / 93.11%` | `1,158` |
| **`+ HeadReplicaCount=4`** (`73 B` + Packed + `4/16` rep) | `73 B` | `9.24 GiB` | **`9.24 GiB` (`-47.4%` vs `2-bit`)** | **`0.00%`** | **`85.13% / 90.60% / 93.01%`** | **`1,286` (`+20.3%`)** |


