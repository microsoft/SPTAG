# Setup SPTAG on Ubuntu / Linux

This guide describes how to build and verify the Rust implementation of SPTAG on Ubuntu / Debian Linux.

## 1. Install system build prerequisites

```bash
sudo apt-get update && sudo apt-get install -y build-essential curl git pkg-config
```

> Note: CMake, Boost, TBB, SWIG, and a system `protoc` installation are **not** required. `AnnService/build.rs` compiles the TiKV `kvproto` definitions automatically using a vendored `protoc` binary.

## 2. Install the Rust toolchain

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
rustc --version
```

## 3. Clone and build SPTAG

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/microsoft/SPTAG.git
cd SPTAG

# Standard release build (portable x86_64 with runtime AVX-512 / AVX2 / SSE2 dispatch)
cargo build --release

# Optional: optimize specifically for the host CPU microarchitecture
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

All compiled executables (`indexbuilder`, `indexsearcher`, `quantizer`, `ssdserving`, `spfresh`, `balanceddatapartition`, `server`, `client`, `aggregator`) are generated under `target/release/`.

## 4. Run tests

```bash
cargo test --release
```

