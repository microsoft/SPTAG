# SPTAG (Rust Port — Phase 1 Conservative Equivalence)

Rust port of [`microsoft/SPTAG`](https://github.com/microsoft/SPTAG) from `users/qiazh/pre-merge-tikv-bugfix` (`0f58965e`), preserving a **1:1 directory and filename hierarchy** with the C++ `AnnService/`, `Test/src/`, and `ThirdParty/kvproto/proto/` layout (`inc/` + `src/` unified into `.rs` files).

## Directory Layout (1:1 Aligned with C++ SPTAG)

| Path | C++ Counterpart & Responsibility |
| --- | --- |
| `AnnService/Core/` | `CommonDataStructure.rs`, `DefinitionList.rs`, `MetadataSet.rs`, `VectorSet.rs`, `VectorIndex.rs`, `ResultIterator.rs`, `MultiIndexScan.rs` |
| `AnnService/Core/Common/` | `Dataset.rs`, `DistanceUtils.rs`, `SIMDUtils.rs`, `InstructionUtils.rs`, `RaBitQSimd.rs`, `BKTree.rs`, `KDTree.rs`, `NeighborhoodGraph.rs`, `CommonUtils.rs` (Kmeans), `IQuantizer.rs`, `PQQuantizer.rs`, `OPQQuantizer.rs`, `RaBitQQuantizer.rs`, `RaBitQAutoTuner.rs`, `IVersionMap.rs`, `LocalVersionMap.rs`, `TiKVVersionMap.rs`, `LabelSet.rs`, `WorkSpace.rs`, `WorkSpacePool.rs`, `FineGrainedLock.rs`, `Checksum.rs`, `TruthSet.rs` |
| `AnnService/Core/BKT/` & `KDT/` | `BKT/Index.rs` (`BktIndex<T>`), `KDT/Index.rs` (`KdtIndex<T>`) |
| `AnnService/Core/SPANN/` | `Index.rs` (`SpannIndex<T>`), `Options.rs`, `IExtraSearcher.rs`, `ExtraStaticSearcher.rs`, `ExtraDynamicSearcher.rs`, `ExtraFileController.rs` (`FileIO`), `ExtraTiKVController.rs` (`TikvIo`), `PostingCountCache.rs`, `Compressor.rs` (zstd), `PersistentBuffer.rs` (WAL), `SPANNResultIterator.rs`, `SharedIndexState.rs`, `IdMetaAllocator.rs`, `Stats.rs` |
| `AnnService/Helper/` | `ArgumentsParser.rs`, `Base64Encode.rs`, `KeyValueIO.rs`, `SimpleIniReader.rs`, `VectorSetReaders.rs` (`DEFAULT`/`TXT`/`XVEC`/Memory) |
| `AnnService/SSDServing/` | `SelectHead.rs`, `SSDIndex.rs`, `main.rs` (`ssdserving`) |
| `AnnService/SPFresh/` | `SPFresh.rs`, `main.rs` (`spfresh`) |
| `AnnService/Quantizer/` | `Training.rs`, `QuantizerCli.rs`, `main.rs` (`quantizer`) |
| `AnnService/IndexBuilder/` & `IndexSearcher/` & `BalancedDataPartition/` | `indexbuilder`, `indexsearcher`, `balanceddatapartition` |
| `AnnService/Socket/`, `Server/`, `Client/`, `Aggregator/` | `Packet.rs`, `RemoteSearchQuery.rs`, `Connection.rs`, `SearchService.rs` (`server`), `ClientWrapper.rs` (`client`), `AggregatorService.rs` (`aggregator`) |
| `ThirdParty/kvproto/proto/` | PingCAP `kvproto` definitions (`errorpb`, `metapb`, `pdpb`, `kvrpcpb`, `tikvpb`) compiled via `AnnService/build.rs` |
| `Test/src/` | 14 test suites (`AlgoTest.rs`, `SIMDTest.rs`, `RaBitQQuantizerTest.rs`, `KVTest.rs`, `TiKVTest.rs`, `SSDServingTest.rs`, `SPFreshTest.rs`, `IniReaderTest.rs`, `CommonHelperTest.rs`, `WorkSpacePoolTest.rs`, `CLIToolsTest.rs`, `DistributedServingTest.rs`, `SpannDistributedE2ETest.rs`, `EndToEndParityTest.rs`) |

## Phase 1 Concurrency & Protocol Design

Phase 1 preserves C++ lock acquisition order and wire/on-disk formats 1:1 while isolating state behind explicit Rust ownership boundaries:

1. **`IdMetaAllocator` (`AnnService/Core/SPANN/IdMetaAllocator.rs`)**: Encapsulates `m_dataAddLock` and contiguous `[begin, end)` VID + metadata block allocation.
2. **`SharedIndexState<T>` & `SpannParentOps` (`AnnService/Core/SPANN/SharedIndexState.rs`, `IExtraSearcher.rs`)**: Replaces C++ raw `SPANN::Index<T>* m_headIndex` back-pointers with cycle-free `Arc`/`Weak` trait handles while preserving `checkpoint_lock`, `data_add_lock`, `data_delete_lock`, `top_local_to_global_lock`, and per-posting `FineGrainedRWLock` ordering.
3. **`TikvVersionMap` (`AnnService/Core/Common/TiKVVersionMap.rs`)**: Implements lazy `0xff` (`VERSION_UNINIT`) layer-0 semantics (zero per-VID writes during initial build; `0xff -> 0x00` CAS transition on first reassignment; `0xfe` tombstone on delete) and `0xfe` default semantics for upper layers (`layer > 0`).

## Build & Test

```bash
# Build SPTAG library and all 9 CLI/service binaries in release mode
cargo build --release

# Run the complete 125-test unit, concurrency, mock-TiKV, distributed server, and E2E parity suite
cargo test

# Run a single C++-named test suite directly
cargo test --test SPFreshTest
cargo test --test RaBitQQuantizerTest
```

## Binaries (Matching C++ CMake Target Names)

- `indexbuilder`: Build `BKT`, `KDT`, or `SPANN` indexes with optional quantizer or `[RaBitQAutoTune]`.
- `indexsearcher`: Multi-threaded batched search, recall/MRR/latency percentile evaluation, and truth generation.
- `quantizer`: Train `PQ`, `OPQ`, or `RaBitQ` models and quantize/reconstruct vector sets.
- `balanceddatapartition`: Partition datasets into balanced K-means shards with RNG boundary replication.
- `ssdserving`: Static/SSD SPANN build, warmup, `SearchInternalResultNum` sweeps, rerank, and recall breakdown analysis.
- `spfresh`: Dynamic SPFresh benchmark harness (`InPlace`, `OutOfPlace`, `SteadyState` trace replay, `StressTest`, `SearchDuringUpdate`, and WAL `Recovery`).
- `server` / `aggregator` / `client`: Distributed multi-shard ANN serving and centroid-routed Top-K aggregation.
