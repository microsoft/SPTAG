# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Reproducible Ubuntu 24.04 CI environment matching `.github/workflows/ci.yml`.
# Used by `./Tools/ci/run_local_ci.sh --docker ...` so any developer can run
# identical builds, ASAN checks, TiKV/RaBitQ tests, and SIFT gates regardless of
# host OS/compiler versions.

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG INSTALL_TIKV_DEPS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    libboost-filesystem-dev \
    libboost-regex-dev \
    libboost-serialization-dev \
    libboost-system-dev \
    libboost-test-dev \
    libboost-thread-dev \
    libnuma-dev \
    librocksdb-dev \
    libtbb-dev \
    ninja-build \
    nodejs \
    python3 \
    python3-dev \
    python3-numpy \
    swig \
    && if [ "$INSTALL_TIKV_DEPS" = "1" ]; then \
         apt-get install -y --no-install-recommends \
           libabsl-dev \
           libgrpc++-dev \
           libprotobuf-dev \
           pkg-config \
           protobuf-compiler \
           protobuf-compiler-grpc; \
       fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
