# SPTAG (Rust Port — Phase 1 Conservative Equivalence)

Rust workspace port of [`microsoft/SPTAG`](https://github.com/microsoft/SPTAG) from `users/qiazh/pre-merge-tikv-bugfix` (`0f58965e`), implementing in-memory graph ANN (`BKT` / `KDT` + RNG/NNG), disk & distributed `SPANN` / `SPFresh`, `PQ` / `OPQ` / `RaBitQ` (v2–v4 + AutoTuner) quantization, local page-allocated `FileIO` + WAL, TiKV RawKV + `TikvVersionMap` (`0xff` lazy version semantics), and distributed `Server` / `Aggregator` / `Client` services.

## Workspace Architecture (9 Crates)

| Crate | Responsibility |
| --- | --- |
| `crates/sptag-common` | Core types (`SizeType`, `DimensionType`, `VectorElement` for `f32`/`i8`/`u8`/`i16`), `Dataset<T>`, `BasicVectorSet`, `MetadataSet`, `IniReader`, `VectorSetReader` (`DEFAULT`/`TXT`/`XVEC`), `TruthSet`, `FineGrainedLock`, `FineGrainedRWLock`, CRC32 & Base64 helpers |
| `crates/sptag-simd` | Runtime CPU-dispatched (`AVX-512` / `AVX2+FMA` / `SSE2` / scalar) `L2`, `Cosine`, and `InnerProduct` kernels, vector normalization, Fast Hadamard Transform (`FHT`), and `RaBitQ` bit-packing & 4-bit LUT FastScan kernels |
| `crates/sptag-quant` | `PQQuantizer`, `OPQQuantizer`, `RaBitQQuantizer` (v2–v4 binary model format, single-global & multi-centroid local residual quantization, symmetric SDC & asymmetric ADC distance), and `RaBitQAutoTuner` |
| `crates/sptag-kv` | Page-allocated `FileIO` (`BlockController`, posted-page mapping, optional zstd `Compressor` + dictionary training, CRC32 verification), `PersistentBuffer` WAL, `LocalVersionMap`, and `MemoryKV` |
| `crates/sptag-tikv` | Synchronous `KeyValueIO` client over TiKV RawKV + PD gRPC (`tonic`/`prost`), region cache with `NotLeader`/`KeyNotInRegion`/`EpochNotMatch` retry, `MergeWithCAS`, multi-chunk posting `RawScan`, `PostingCountCache`, and `TikvVersionMap` (`0xff` lazy uninitialized layer-0 semantics & `0xfe` upper-layer semantics) |
| `crates/sptag-index` | `BKTree`, `KDTree`, `Kmeans`, `NeighborhoodGraph` (RNG/NNG), `BktIndex<T>`, `KdtIndex<T>`, `ResultIterator`, and `MultiIndexScan` |
| `crates/sptag-spann` | Multi-layer `SpannIndex<T>`, `Options`, 16-layer `SearchStats` & 22-bucket atomic `IndexStats`, `SelectHead`, `ExtraStaticSearcher<T>`, `ExtraDynamicSearcher<T>` (`Split`, `MergePostings`, `Append`/`BatchAppend`, `CollectReAssign`/`Reassign`, `RefineIndex`, WAL `Checkpoint`/`Recovery`), and `SpannResultIterator<T>` |
| `crates/sptag-cli` | Production CLI library and 6 binaries: `index_builder`, `index_searcher`, `quantizer`, `balanced_data_partition`, `ssd_serving`, and `spfresh` |
| `crates/sptag-server` | Binary TCP framing (`PacketHeader`, `RemoteQuery`, `RemoteSearchResult`), `SearchService` (`sptag-server`), `AggregatorService` (`sptag-aggregator`), and pooled `ClientWrapper` (`sptag-client`) |

## Phase 1 Concurrency & Protocol Design

Phase 1 preserves C++ lock acquisition order and wire/on-disk formats 1:1 while isolating state behind explicit Rust ownership boundaries:

1. **`IdMetaAllocator` (`crates/sptag-spann/src/allocator.rs`)**: Encapsulates `m_dataAddLock` and contiguous `[begin, end)` VID + metadata block allocation.
2. **`SharedIndexState<T>` & `SpannParentOps` (`crates/sptag-spann/src/shared_state.rs`, `traits.rs`)**: Replaces C++ raw `SPANN::Index<T>* m_headIndex` back-pointers with cycle-free `Arc`/`Weak` trait handles while preserving `checkpoint_lock`, `data_add_lock`, `data_delete_lock`, `top_local_to_global_lock`, and per-posting `FineGrainedRWLock` ordering.
3. **`TikvVersionMap` (`crates/sptag-tikv/src/version_map.rs`)**: Implements lazy `0xff` (`VERSION_UNINIT`) layer-0 semantics (zero per-VID writes during initial build; `0xff -> 0x00` CAS transition on first reassignment; `0xfe` tombstone on delete) and `0xfe` default semantics for upper layers (`layer > 0`).

## Build & Test

```bash
# Build all libraries and 9 CLI/service binaries in release mode
cargo build --release --workspace

# Run the complete unit, concurrency, mock-TiKV, distributed server, and E2E parity test suite
cargo test --workspace
```

## Binaries

- `index_builder`: Build `BKT`, `KDT`, or `SPANN` indexes with optional quantizer or `[RaBitQAutoTune]`.
- `index_searcher`: Multi-threaded batched search, recall/MRR/latency percentile evaluation, and truth generation.
- `quantizer`: Train `PQ`, `OPQ`, or `RaBitQ` models and quantize/reconstruct vector sets.
- `balanced_data_partition`: Partition datasets into balanced K-means shards with RNG boundary replication.
- `ssd_serving`: Static/SSD SPANN build, warmup, `SearchInternalResultNum` sweeps, rerank, and recall breakdown analysis.
- `spfresh`: Dynamic SPFresh benchmark harness (`InPlace`, `OutOfPlace`, `SteadyState` trace replay, `StressTest`, `SearchDuringUpdate`, and WAL `Recovery`).
- `sptag-server` / `sptag-aggregator` / `sptag-client`: Distributed multi-shard ANN serving and centroid-routed Top-K aggregation.
