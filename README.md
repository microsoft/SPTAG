# SPTAG: Scalable Vector Search with Dynamic Indexing (Rust Edition)

[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

SPTAG (Space Partition Tree And Graph) is a vector search engine combining
partition trees and neighborhood graphs for approximate nearest-neighbor search,
with in-memory and disk-backed indexes, incremental index maintenance (`SPFresh`),
vector compression (`PQ`, `OPQ`, `RaBitQ`), TiKV distributed posting storage,
and distributed serving. Originally released by Microsoft Research and Microsoft Bing,
this branch (`users/zhangt/main-rust`) provides the **1:1 Rust implementation**
(`AnnService/` + `Test/src/`), maintaining full binary on-disk and wire-protocol
compatibility with C++ SPTAG (`users/qiazh/pre-merge-tikv-bugfix`).

**Start with:** [choose a capability](#choose-a-capability) |
[CLI quick start](docs/CLIQuickStart.md) |
[build & verify](#build--verify) |
[CI/CD & pass criteria](docs/CI-CD.md) |
[reproduce FILEIO/TiKV benchmarks](evaluation/2026-10-28-sift1m/Reproduce.md) |
[documentation index](docs/README.md).

<p align="center">
  <img src="docs/img/sptag.png" alt="SPTAG tree and graph search architecture" width="500"/>
</p>

## Choose a capability

| Your workload | Engine capability | Start here |
| --- | --- | --- |
| Search vectors in memory | `BKT` / `KDT` / `Vamana` | [CLI quick start](docs/CLIQuickStart.md), [Parameters](docs/Parameters.md) |
| Search disk-backed postings | `SPANN` (`STATIC` / `FILEIO`) | [SPANN configuration](docs/GettingStart.md#spann-index-build) |
| Maintain a changing corpus | `SPFresh` incremental insert/delete, split/merge/reassign & WAL | [Dynamic indexing](docs/Architecture.md#dynamic-index-maintenance) |
| Reduce vector storage cost | `PQ` / `OPQ` and Global `RaBitQ` (L2 & InnerProduct, auto-tuner) | [RaBitQ 2-Bit & 4-Bit IP Guide](docs/RaBitQ_4Bit_InnerProduct_Guide.md), [Quantization and tuning](docs/RaBitQ_Global_Quantizer.md) |
| Put dynamic postings in a storage cluster | `TiKV` RawKV backend (`TIKVIO` + lazy `0xff` `TiKVVersionMap`) | [TiKV integration](docs/TiKV-Integration.md) |
| Scale serving & construction across machines | `server`, `aggregator`, `client`, `balanceddatapartition`; SPIRE lineage | [Construction architecture](docs/Architecture.md#construction-and-multi-layer-indexes) |

## Directory layout (1:1 aligned with C++ `AnnService` & `Test`)

| Path | Responsibility |
| --- | --- |
| `AnnService/Core/` | `CommonDataStructure.rs`, `DefinitionList.rs`, `MetadataSet.rs`, `VectorSet.rs`, `VectorIndex.rs`, `ResultIterator.rs`, `MultiIndexScan.rs` |
| `AnnService/Core/Common/` | `Dataset.rs`, `DistanceUtils.rs`, `SIMDUtils.rs`, `InstructionUtils.rs`, `RaBitQSimd.rs`, `BKTree.rs`, `KDTree.rs`, `NeighborhoodGraph.rs`, `CommonUtils.rs`, `IQuantizer.rs`, `PQQuantizer.rs`, `OPQQuantizer.rs`, `RaBitQQuantizer.rs`, `RaBitQAutoTuner.rs`, `IVersionMap.rs`, `LocalVersionMap.rs`, `TiKVVersionMap.rs`, `LabelSet.rs`, `WorkSpace.rs`, `WorkSpacePool.rs`, `FineGrainedLock.rs`, `Checksum.rs`, `TruthSet.rs` |
| `AnnService/Core/BKT/` & `KDT/` | `BKT/Index.rs` (`BktIndex<T>`), `KDT/Index.rs` (`KdtIndex<T>`) |
| `AnnService/Core/SPANN/` | `Index.rs` (`SpannIndex<T>`), `Options.rs`, `IExtraSearcher.rs`, `ExtraStaticSearcher.rs`, `ExtraDynamicSearcher.rs`, `ExtraFileController.rs` (`FileIO`), `ExtraTiKVController.rs` (`TikvIo`), `PostingCountCache.rs`, `Compressor.rs`, `PersistentBuffer.rs`, `SPANNResultIterator.rs`, `SharedIndexState.rs`, `IdMetaAllocator.rs`, `Stats.rs` |
| `AnnService/Helper/` | `ArgumentsParser.rs`, `Base64Encode.rs`, `KeyValueIO.rs`, `SimpleIniReader.rs`, `VectorSetReaders.rs` |
| `AnnService/SSDServing/`, `SPFresh/`, `Quantizer/` | `ssdserving`, `spfresh`, and `quantizer` standalone executables |
| `AnnService/IndexBuilder/`, `IndexSearcher/`, `BalancedDataPartition/` | `indexbuilder`, `indexsearcher`, and `balanceddatapartition` CLI tools |
| `AnnService/Socket/`, `Server/`, `Client/`, `Aggregator/` | Distributed ANN serving (`server`, `client`, `aggregator`) |
| `ThirdParty/kvproto/proto/` | PingCAP `kvproto` definitions compiled automatically via `AnnService/build.rs` |
| `Test/src/` & `Test/inc/` | 22 C++-aligned test suites (`AlgoTest`, `Base64HelperTest`, `CommonHelperTest`, `ConcurrentHashMapTest`, `ConcurrentTest`, `DedupCandidateTest`, `DistanceTest`, `FilterTest`, `IniReaderTest`, `IterativeScanTest`, `KVTest`, `MultiIndexExperiment`, `MultiIndexScanTest`, `PerfTest`, `RaBitQQuantizerTest`, `ReconstructIndexSimilarityTest`, `SIMDTest`, `SPFreshTest`, `SSDServingTest`, `StringConvertTest`, `TestDataGeneratorTest`, `TiKVIOTest`) |

> Note on `ThirdParty/`: C/C++ submodules (`zstd`, `spdk`, `isal-l_crypto`, `RocksDB`, `RaBitQOfficial`, `folly`) are replaced by pure Rust implementations and Cargo crates, avoiding multi-GB submodule checkouts and Windows `xNVMe` path issues while keeping `ThirdParty/kvproto/proto/` in-tree.

## Build & verify

Use a Rust toolchain with Rust 2024 edition support for the vendored DiskANN
crates and a system C/C++ linker (`build-essential` on Linux or MSVC Build Tools
on Windows); `protoc` is vendored automatically.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch users/zhangt/main-rust https://github.com/microsoft/SPTAG.git
cd SPTAG

# Build SPTAG library and all 9 binaries into target/release/
cargo build --release

# Run the full unit, concurrency, mock-TiKV, distributed serving, and E2E test suite
cargo test --release

# Optional: run the self-checking CLI smoke test (Node.js 20+)
node Tools/quickstart.mjs target/release
```

Compiled binaries in `target/release/`: `indexbuilder`, `indexsearcher`, `quantizer`, `ssdserving`, `spfresh`, `balanceddatapartition`, `server`, `client`, and `aggregator`.

To use Vamana as a SPANN or SPFresh head, set `IndexAlgoType=Vamana` under
`[Base]`; head selection is configured independently. This branch uses the
in-tree DiskANN and DiskANN Providers crates based on DiskANN 0.48.0.

## Documentation

- [Documentation index](docs/README.md), [Linux installation](docs/LinuxInstallation.md), and [Windows installation](docs/WindowsInstallation.md).
- [CLI quick start](docs/CLIQuickStart.md) and [SPANN & CLI reference](docs/GettingStart.md).
- [Parameters](docs/Parameters.md), [Architecture](docs/Architecture.md), and [RaBitQ global quantizer](docs/RaBitQ_Global_Quantizer.md).
- [TiKV integration](docs/TiKV-Integration.md), [TiKV distributed version map](docs/TiKVDistributedVersionMapDesign.md), and [Benchmark methodology](docs/Benchmarking.md).
- [SIFT1M & SIFT10M evaluation index](evaluation/README.md), [changelog](CHANGELOG.md), and [contributing](CONTRIBUTING.md).

## Research and citation

SPTAG hosts research associated with SPANN, SPFresh, VBASE, and **SPIRE**:

- [SPIRE: Scalable Distributed Vector Search via Accuracy Preserving Index Construction (arXiv, 2025)](https://arxiv.org/abs/2512.17264).
- [SPFresh: Incremental In-Place Update for Billion-Scale Vector Search (SOSP 2023)](https://dl.acm.org/doi/10.1145/3600006.3613166).
- [VBASE: Unifying Online Vector Similarity Search and Relational Queries via Relaxed Monotonicity (OSDI 2023)](https://www.usenix.org/system/files/osdi23-zhang-qianxi_1.pdf).
- [SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search (NeurIPS 2021)](https://proceedings.neurips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf).

Citation entries and earlier references are in [References](docs/References.md).

## Contributing and reporting issues

Read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes. Report
reproducible bugs and feature requests through
[GitHub issues](https://github.com/microsoft/SPTAG/issues).
Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

SPTAG is available under the [MIT license](LICENSE).
