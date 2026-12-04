# SPTAG: A library for fast approximate nearest neighbor search

[![MIT licensed](https://img.shields.io/badge/license-MIT-yellow.svg)](https://github.com/Microsoft/SPTAG/blob/master/LICENSE)

## **SPTAG**

SPTAG (Space Partition Tree And Graph) is a library for large scale vector approximate nearest neighbor search scenarios released by [Microsoft Research (MSR)](https://www.msra.cn/) and [Microsoft Bing](http://bing.com).

This branch provides the **Rust implementation** of SPTAG (`AnnService/` + `Test/src/`), preserving **1:1 directory/filename structure, on-disk index formats, and network/TiKV wire protocols** with the C++ codebase.

<p align="center">
<img src="docs/img/sptag.png" alt="architecture" width="500"/>
</p>

## **What's NEW**
* Native Rust implementation of Core (`BKT`, `KDT`, `SPANN`), `SPFresh` (`FILEIO` + WAL & distributed `TIKVIO`), Global `PQ`/`OPQ`/`RaBitQ` (L2 & InnerProduct), and Distributed `Server`/`Aggregator`/`Client`
* Result Iterator with Relaxed Monotonicity Signal Support
* Research Paper [SPFresh: Incremental In-Place Update for Billion-Scale Vector Search](https://dl.acm.org/doi/10.1145/3600006.3613166) - _published in SOSP 2023_
* Research Paper [VBASE: Unifying Online Vector Similarity Search and Relational Queries via Relaxed Monotonicity](https://www.usenix.org/system/files/osdi23-zhang-qianxi_1.pdf) - _published in OSDI 2023_

## **Introduction**

This library represents samples as vectors compared by L2, Cosine, or InnerProduct distances, returning the nearest neighbors with the smallest distance for each query vector.

SPTAG provides in-memory tree-graph indexes (`BKT` — balanced k-means tree + relative neighborhood graph, and `KDT` — kd-tree + relative neighborhood graph) as well as disk- and KV-backed billion-scale cluster indexes (`SPANN` / `SPFresh`). `KDT` excels at fast index construction, `BKT` excels at high-dimensional search accuracy, and `SPANN` / `SPFresh` scale to billion-vector datasets on NVMe SSDs (`STATIC` / `FILEIO`) and distributed TiKV clusters (`TIKVIO`).

## **How it works**

SPTAG is inspired by the NGS approach [[WangL12](#References)]. It contains two basic modules: index builder and searcher.
The RNG is built on the k-nearest neighborhood graph [[WangWZTGL12](#References), [WangWJLZZH14](#References)]
for boosting connectivity. Balanced k-means trees replace kd-trees to avoid inaccurate distance bound estimation in very high-dimensional spaces.
Search begins in the space partition trees to find seed nodes for the RNG, then iteratively explores the trees and neighborhood graph. In `SPANN` / `SPFresh`, an upper in-memory `BKT`/`KDT` routes queries and incremental updates to compressed/paged posting lists on SSD or TiKV with online split, merge, and reassignment.

## **Highlights**
* **Fresh update (`SPFresh`)**: Online concurrent vector insertion, deletion, split/merge reassignment, WAL crash recovery (`FILEIO`), and optimistic CAS updates (`TIKVIO`)
* **Quantization**: `PQ`, `OPQ`, and Global `RaBitQ` (1–8 bit compact codes, AVX-512 / AVX2 asymmetric distance estimation for L2 & InnerProduct, optional local residual centroids)
* **Distributed serving**: Multi-shard `server`, `aggregator`, and `client` binaries, plus distributed `TiKV` RawKV storage and lazy `0xff` distributed version map
* **Cross-language binary compatibility**: Indexes, quantizer models, metadata files, TCP packets, and TiKV keys/postings are 100% interchangeable between C++ and Rust builds

## **Directory Layout (1:1 Aligned with C++ SPTAG)**

| Path | Responsibility |
| --- | --- |
| `AnnService/Core/` | `CommonDataStructure.rs`, `DefinitionList.rs`, `MetadataSet.rs`, `VectorSet.rs`, `VectorIndex.rs`, `ResultIterator.rs`, `MultiIndexScan.rs` |
| `AnnService/Core/Common/` | `Dataset.rs`, `DistanceUtils.rs`, `SIMDUtils.rs`, `InstructionUtils.rs`, `RaBitQSimd.rs`, `BKTree.rs`, `KDTree.rs`, `NeighborhoodGraph.rs`, `CommonUtils.rs`, `IQuantizer.rs`, `PQQuantizer.rs`, `OPQQuantizer.rs`, `RaBitQQuantizer.rs`, `RaBitQAutoTuner.rs`, `IVersionMap.rs`, `LocalVersionMap.rs`, `TiKVVersionMap.rs`, `LabelSet.rs`, `WorkSpace.rs`, `WorkSpacePool.rs`, `FineGrainedLock.rs`, `Checksum.rs`, `TruthSet.rs` |
| `AnnService/Core/BKT/` & `KDT/` | `BKT/Index.rs` (`BktIndex<T>`), `KDT/Index.rs` (`KdtIndex<T>`) |
| `AnnService/Core/SPANN/` | `Index.rs` (`SpannIndex<T>`), `Options.rs`, `IExtraSearcher.rs`, `ExtraStaticSearcher.rs`, `ExtraDynamicSearcher.rs`, `ExtraFileController.rs` (`FileIO`), `ExtraTiKVController.rs` (`TikvIo`), `PostingCountCache.rs`, `Compressor.rs`, `PersistentBuffer.rs`, `SPANNResultIterator.rs`, `SharedIndexState.rs`, `IdMetaAllocator.rs`, `Stats.rs` |
| `AnnService/Helper/` | `ArgumentsParser.rs`, `Base64Encode.rs`, `KeyValueIO.rs`, `SimpleIniReader.rs`, `VectorSetReaders.rs` |
| `AnnService/SSDServing/` & `SPFresh/` & `Quantizer/` | `ssdserving`, `spfresh`, and `quantizer` standalone workflows |
| `AnnService/IndexBuilder/` & `IndexSearcher/` & `BalancedDataPartition/` | `indexbuilder`, `indexsearcher`, and `balanceddatapartition` CLI tools |
| `AnnService/Socket/`, `Server/`, `Client/`, `Aggregator/` | Distributed ANN serving (`server`, `client`, `aggregator`) |
| `ThirdParty/kvproto/proto/` | PingCAP `kvproto` definitions compiled automatically via `AnnService/build.rs` |
| `Test/src/` | 14 integration and unit test suites (`AlgoTest`, `SIMDTest`, `RaBitQQuantizerTest`, `KVTest`, `TiKVTest`, `SSDServingTest`, `SPFreshTest`, etc.) |
| `docs/`, `Tools/`, `Script_AE/`, `evaluation/` | Design docs, parameter guides, NNI/OPQ helper scripts, and SPFresh/TiKV benchmark artifacts |

## **Build**

### **Requirements**

* Rust toolchain (`rustc` / `cargo` >= 1.80, Rust 2021 edition) via [rustup](https://rustup.rs/)
* No external CMake, Boost, SWIG, or system `protoc` installation is required (`protoc` is vendored automatically at build time)

### **Fast clone**

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/microsoft/SPTAG
```

### **Compile**

> Linux & macOS:
```bash
# Build SPTAG library and all 9 binaries in release mode
cargo build --release

# Optional: enable native host SIMD target features (e.g. AVX-512 / AVX2)
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

> Windows (PowerShell):
```powershell
cargo build --release
```
Compiled executables are placed in `target/release/` (`target\release\*.exe` on Windows):
`indexbuilder`, `indexsearcher`, `quantizer`, `ssdserving`, `spfresh`, `balanceddatapartition`, `server`, `client`, and `aggregator`.

For detailed OS setup instructions, see [Linux Installation](docs/LinuxInstallation.md) and [Windows Installation](docs/WindowsInstallation.md).

> Using Docker:
```bash
docker build -t sptag .
```
Builds a container image with all release binaries in `/app/target/release/` (and linked under `/app/Release/`).

### **Verify**

```bash
# Run the complete test suite
cargo test --release

# Run a specific test suite
cargo test --release --test SPFreshTest
cargo test --release --test RaBitQQuantizerTest
```

### **Usage**

* Quickstart CLI & configuration guide: [Get started](docs/GettingStart.md)
* Parameter tuning reference: [Parameters](docs/Parameters.md)
* Global RaBitQ quantization (L2 & InnerProduct): [RaBitQ Global Quantizer](docs/RaBitQ_Global_Quantizer.md)
* TiKV storage backend & distributed version map: [TiKV Integration](docs/TiKV-Integration.md) and [TiKV Distributed Version Map Design](docs/TiKVDistributedVersionMapDesign.md)
* Large-scale TiKV benchmark reproduction: [Benchmark Guide](BENCHMARK_GUIDE.md)

## **References**
Please cite SPTAG in your publications if it helps your research:
```bibtex
@inproceedings{xu2023spfresh,
  title={SPFresh: Incremental In-Place Update for Billion-Scale Vector Search},
  author={Xu, Yuming and Liang, Hengyu and Li, Jin and Xu, Shuotao and Chen, Qi and Zhang, Qianxi and Li, Cheng and Yang, Ziyue and Yang, Fan and Yang, Yuqing and others},
  booktitle={Proceedings of the 29th Symposium on Operating Systems Principles},
  pages={545--561},
  year={2023}
}

@inproceedings{zhang2023vbase,
  title={$\{$VBASE$\}$: Unifying Online Vector Similarity Search and Relational Queries via Relaxed Monotonicity},
  author={Zhang, Qianxi and Xu, Shuotao and Chen, Qi and Sui, Guoxin and Xie, Jiadong and Cai, Zhizhen and Chen, Yaoqi and He, Yinxuan and Yang, Yuqing and Yang, Fan and others},
  booktitle={17th USENIX Symposium on Operating Systems Design and Implementation (OSDI 23)},
  year={2023}
}

@inproceedings{ChenW21,
  author = {Qi Chen and
            Bing Zhao and
            Haidong Wang and
            Mingqin Li and
            Chuanjie Liu and
            Zengzhong Li and
            Mao Yang and
            Jingdong Wang},
  title = {SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search},
  booktitle = {35th Conference on Neural Information Processing Systems (NeurIPS 2021)},
  year = {2021}
}

@manual{ChenW18,
  author    = {Qi Chen and
               Haidong Wang and
               Mingqin Li and
               Gang Ren and
               Scarlett Li and
               Jeffery Zhu and
               Jason Li and
               Chuanjie Liu and
               Lintao Zhang and
               Jingdong Wang},
  title     = {SPTAG: A library for fast approximate nearest neighbor search},
  url       = {https://github.com/Microsoft/SPTAG},
  year      = {2018}
}

@inproceedings{WangL12,
  author    = {Jingdong Wang and
               Shipeng Li},
  title     = {Query-driven iterated neighborhood graph search for large scale indexing},
  booktitle = {ACM Multimedia 2012},
  pages     = {179--188},
  year      = {2012}
}

@inproceedings{WangWZTGL12,
  author    = {Jing Wang and
               Jingdong Wang and
               Gang Zeng and
               Zhuowen Tu and
               Rui Gan and
               Shipeng Li},
  title     = {Scalable k-NN graph construction for visual descriptors},
  booktitle = {CVPR 2012},
  pages     = {1106--1113},
  year      = {2012}
}

@article{WangWJLZZH14,
  author    = {Jingdong Wang and
               Naiyan Wang and
               You Jia and
               Jian Li and
               Gang Zeng and
               Hongbin Zha and
               Xian{-}Sheng Hua},
  title     = {Trinary-Projection Trees for Approximate Nearest Neighbor Search},
  journal   = {{IEEE} Trans. Pattern Anal. Mach. Intell.},
  volume    = {36},
  number    = {2},
  pages     = {388--403},
  year      = {2014}
}
```

## **Contribute**

This project welcomes contributions and suggestions from all users.

We use [GitHub issues](https://github.com/Microsoft/SPTAG/issues) for tracking suggestions and bugs.

## **License**
The entire codebase is under [MIT license](https://github.com/Microsoft/SPTAG/blob/master/LICENSE).
