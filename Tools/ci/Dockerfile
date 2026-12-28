# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Reproducible Ubuntu 24.04 CI environment matching `.github/workflows/ci.yml`.
# Used by `./Tools/ci/run_local_ci.sh --docker ...` so any developer can run
# identical builds, ASAN checks, TiKV/RaBitQ tests, and SIFT gates regardless of
# host OS/compiler versions.

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    git \
    nodejs \
    pkg-config \
    python3 \
    python3-numpy \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    PATH="/usr/local/cargo/bin:${PATH}"

WORKDIR /workspace
COPY rust-toolchain.toml ./
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    CARGO_HOME=/usr/local/cargo sh -s -- -y --no-modify-path --default-toolchain none \
    && rustup toolchain install --no-self-update \
    && rustc -Vv
