# Setup SPTAG on Windows

## Requirements

### 1. Visual Studio C++ Build Tools (MSVC linker)

1. Install **Visual Studio 2019 / 2022** (or **Visual Studio Build Tools**) and select the **Desktop development with C++** workload so `link.exe` and the Windows SDK are available.

![Visual Studio](img/visualstudio.png)

### 2. Rust toolchain (`rustup`)

1. Download and run `rustup-init.exe` from https://rustup.rs/ (default `x86_64-pc-windows-msvc` target).
2. Open a new PowerShell or Command Prompt window and verify `cargo --version`.

> Note: Boost, CMake, and SWIG are **not** required for the Rust build; `zstd-sys` and `kvproto` compile automatically via Cargo.

## Build & Verify

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/microsoft/SPTAG.git
cd SPTAG

# Compile library and all CLI / service binaries
cargo build --release

# Run the test suite
cargo test --release
```

All executables (`indexbuilder.exe`, `indexsearcher.exe`, `quantizer.exe`, `ssdserving.exe`, `spfresh.exe`, `balanceddatapartition.exe`, `server.exe`, `client.exe`, `aggregator.exe`) are generated under `target\release\`.

