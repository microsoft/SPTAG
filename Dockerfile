ARG FAILURE_TEST_RUNTIME=sptag-twelve-final:f6d02
FROM debian:trixie-slim AS failure-build
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    g++ cmake make swig ca-certificates curl libboost-dev libboost-system-dev \
    libboost-filesystem-dev libboost-regex-dev libboost-serialization-dev \
    libboost-thread-dev libnuma-dev librocksdb-dev libgrpc++-dev libprotobuf-dev \
    protobuf-compiler-grpc nlohmann-json3-dev libtbb-dev libgflags-dev libsnappy-dev \
    liblz4-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN mkdir -p ThirdParty/zstd && curl -fsSL --retry 2 \
    https://codeload.github.com/facebook/zstd/tar.gz/e47e674cd09583ff0503f0f6defd6d23d8b718d3 \
    | tar -xz --strip-components=1 -C ThirdParty/zstd
COPY ThirdParty/kvproto/proto ThirdParty/kvproto/proto
RUN cd ThirdParty/kvproto && mkdir -p generated/kvproto && \
    protoc -Iproto --cpp_out=generated/kvproto proto/*.proto && \
    protoc -Iproto --grpc_out=generated/kvproto --plugin=protoc-gen-grpc=/usr/bin/grpc_cpp_plugin \
      proto/pdpb.proto proto/tikvpb.proto
COPY CMakeLists.txt .
COPY AnnService AnnService
COPY GPUSupport GPUSupport
COPY Wrappers Wrappers
COPY Test Test
ARG BUILD_JOBS=6
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Review -DCMAKE_CXX_FLAGS_REVIEW="-O2 -g0" \
    -DLIBRARYONLY=ON -DTIKV=ON -DROCKSDB=ON -DSPTAG_FAILURE_TESTS=ON && \
    cmake --build /build --target FailureRecoveryCases -j${BUILD_JOBS}

FROM ${FAILURE_TEST_RUNTIME} AS failure-tests
COPY --from=failure-build /src/Review/FailureRecoveryCases /runtime/FailureRecoveryCases

FROM mcr.microsoft.com/oss/mirror/docker.io/library/ubuntu:20.04
WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get -y install wget build-essential swig cmake git libnuma-dev python3.8-dev python3-distutils gcc-8 g++-8 \
    libboost-filesystem-dev libboost-test-dev libboost-serialization-dev libboost-regex-dev libboost-serialization-dev libboost-regex-dev libboost-thread-dev libboost-system-dev libtbb-dev

RUN wget https://bootstrap.pypa.io/pip/3.8/get-pip.py && python3.8 get-pip.py && python3.8 -m pip install numpy

ENV PYTHONPATH=/app/Release

COPY CMakeLists.txt ./
COPY AnnService ./AnnService/
COPY Test ./Test/
COPY Wrappers ./Wrappers/
COPY GPUSupport ./GPUSupport/
COPY ThirdParty ./ThirdParty/

RUN export CC=/usr/bin/gcc-8 && export CXX=/usr/bin/g++-8 && mkdir build && cd build && cmake .. && make -j && cd ..
