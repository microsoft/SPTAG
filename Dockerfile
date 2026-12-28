FROM rust:1.100.1-bookworm
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY AnnService ./AnnService/
COPY Test ./Test/
COPY ThirdParty ./ThirdParty/
COPY Tools/ci/*.rs ./Tools/ci/

RUN cargo build --release && ln -s /app/target/release /app/Release

ENV PATH="/app/target/release:${PATH}"

