# SPANN TiKV Storage Backend

This document explains how to build and test the TiKV storage backend for SPANN. This feature allows SPANN posting data to be stored in a TiKV distributed KV cluster, replacing local files (FILEIO) or RocksDB (ROCKSDBIO).

## Architecture Overview

```
SPANN Index
    │
    ▼
ExtraDynamicSearcher (KeyValueIO interface)
    │
    ├── ExtraFileController     (FILEIO - local files)
    ├── ExtraRocksDBController  (ROCKSDBIO - RocksDB)
    └── ExtraTiKVController     (TIKVIO - TiKV cluster)  ← NEW
            │
            ├── PD (Placement Driver) ── Region/Store routing
            └── TiKV Store ── RawPut / RawGet / RawDelete
```

## Prerequisites

### System Dependencies

* Rust toolchain (`rustc` / `cargo` >= 1.80 via `rustup`)
* Standard C/C++ linker (`build-essential` on Linux or MSVC Build Tools on Windows)
* Note: `ThirdParty/kvproto/proto/*.proto` is compiled automatically at build time via `AnnService/build.rs` and `protoc-bin-vendored` — no manual `protoc` or C++ gRPC installation is needed.

### TiKV Cluster

A running TiKV cluster is required for real-cluster runs (built-in tests also include an in-process gRPC Mock PD + TiKV cluster). You can deploy a cluster quickly with Docker Compose:

```bash
# Deploy 3 PD + 3 TiKV nodes using docker-compose.yml
cd /path/to/tikv
docker compose up -d

# Verify cluster health
curl http://127.0.0.1:2379/pd/api/v1/stores
```

Make sure at least one TiKV store has status `Up`.

## Building

```bash
cargo build --release
```

Build artifacts under `target/release/`:
- `ssdserving` — Builds initial SPANN/SPFresh index (into local `FILEIO` or `TIKVIO`) and runs search evaluation
- `spfresh` — Runs online incremental SPFresh updates (`InPlace`, `OutOfPlace`, `SearchDuringUpdate`, `SteadyState`, etc.) against an existing `indexloader.ini` store
- `cargo test --release --test TiKVTest` & `cargo test --release --test SPFreshTest` — Automated TiKV & SPFresh test suites

## Running Tests & TiKV Workflows

### Option 1: Built-in TiKV & SPFresh Test Suites (zero external setup)

These tests start an in-process gRPC Mock PD + TiKV cluster automatically and verify `TIKVIO` build, region-grouped `RawBatchGet` / `RawBatchPut`, `RawCompareAndSwap` (`MergeWithCAS`), `use_multi_chunk_posting`, and distributed `0xff` lazy `TiKVVersionMap`:

```bash
cargo test --release --test TiKVTest
cargo test --release --test SPFreshTest
```

### Option 2: Standalone `ssdserving` + `spfresh` against a Live TiKV Cluster

#### 1. Create `tikv_spfresh.ini`

```ini
[Base]
ValueType=UInt8
DistCalcMethod=L2
IndexAlgoType=BKT
Dim=128
VectorPath=sift1m/base.u8bin
VectorType=DEFAULT
QueryPath=sift1m/query.u8bin
QueryType=DEFAULT
TruthPath=sift1m/truth.ibin
TruthType=DEFAULT
IndexDirectory=proidx/spann_index

[SelectHead]
isExecute=true
TreeNumber=1
BKTKmeansK=32
BKTLeafSize=8
SamplesNumber=1000
SelectThreshold=50
SplitFactor=6
SplitThreshold=100
Ratio=0.10
NumberOfThreads=32

[BuildHead]
isExecute=true
NeighborhoodSize=32
TPTNumber=32
TPTLeafSize=2000
MaxCheck=8192
MaxCheckForRefineGraph=8192
RefineIterations=3
NumberOfThreads=32

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
Storage=TIKVIO
TiKVPDAddresses=127.0.0.1:2379
TiKVKeyPrefix=spann_test
DistributedVersionMap=true
SearchCheckVersionMapOnlyLayer0=true
PostingPageLimit=12
InternalResultNum=64
ReplicaCount=8
NumberOfThreads=32
Update=true
InPlace=true
SteadyState=false
FullVectorPath=sift1m/base_plus_insert.u8bin
EndVectorNum=120000
Step=5000
InsertThreadNum=8
AppendThreadNum=4
ReassignThreadNum=4

[SearchSSDIndex]
isExecute=true
BuildSsdIndex=false
InternalResultNum=64
SearchPostingPageLimit=12
ResultNum=10
MaxCheck=4096
SearchThreadNum=16
```

**Key TiKV Parameters:**

| Parameter | Description |
|-----------|-------------|
| `Storage` | Set to `TIKVIO` to enable the TiKV backend |
| `TiKVPDAddresses` | PD node addresses, comma-separated (e.g., `127.0.0.1:2379,127.0.0.1:2380`) |
| `TiKVKeyPrefix` | Key namespace prefix to isolate runs (`TiKVKeyPrefix` prefixes both posting keys and `TiKVVersionMap` keys) |
| `DistributedVersionMap` | `true` (default) uses `TiKVVersionMap` with lazy `0xff` layer-0 version semantics |
| `SearchCheckVersionMapOnlyLayer0` | Check distributed version map only on the leaf layer (`layer 0`) |

#### 2. Build Initial Index & Run Incremental Updates

```bash
mkdir -p proidx/spann_index

# Build initial SPANN index into TiKV and evaluate baseline search
./target/release/ssdserving tikv_spfresh.ini

# Run online SPFresh incremental insertions/splits/reassignments on TiKV
./target/release/spfresh proidx/spann_index
```

## Notes

1. **Key Prefix Isolation**: Use a different `TiKVKeyPrefix` for each fresh test run; otherwise stale data may affect results.

2. **TiKV API Version**: The current implementation uses the RawKV API V1, compatible with the TiKV default configuration (`api-version: 1`).

3. **Region Routing**: The client automatically discovers Region Leaders via PD and caches routing information. When regions split or migrate, it retries with cache invalidation (up to 3 attempts).

4. **Concurrency Safety**: The Merge operation (read-modify-write) is not atomic. The SPANN framework itself guarantees posting concurrency safety through upper-level locking.

5. **Data Durability**: Posting data stored in TiKV is durably replicated via Raft. Index metadata (head index, posting sizes, etc.) is still stored on the local filesystem.

## Key Source Files (Rust 1:1 Layout)

| File | Description |
|------|-------------|
| `AnnService/Core/SPANN/ExtraTiKVController.rs` | TiKV RawKV gRPC backend (`multi_get`, `multi_put`, `merge_with_cas`, region routing cache) |
| `AnnService/Core/Common/TiKVVersionMap.rs` | Distributed per-VID version map with lazy `0xff` layer-0 semantics |
| `AnnService/Core/DefinitionList.rs` | `Storage::TIKVIO` storage enum definition |
| `AnnService/Core/SPANN/Options.rs` | `tikv_pd_addresses`, `tikv_key_prefix`, `distributed_version_map`, and multi-chunk options |
| `AnnService/Core/SPANN/ExtraDynamicSearcher.rs` | `TIKVIO` initialization, batched `MultiPut` build, and CAS split/merge/append paths |
| `ThirdParty/kvproto/proto/` & `AnnService/build.rs` | PingCAP `kvproto` definitions compiled automatically via `tonic-build` |
| `Test/src/TiKVTest.rs` & `Test/src/SPFreshTest.rs` | Automated unit and end-to-end mock-cluster TiKV tests |
