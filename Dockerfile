FROM rust:bookworm AS builder

WORKDIR /build
RUN apt-get update \
    && apt-get install --yes --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*

# Cache Cargo workspace dependencies separately from application source
COPY Cargo.toml Cargo.lock* ./
COPY crates/recsys-engine/Cargo.toml crates/recsys-engine/Cargo.toml
COPY crates/trend-engine/Cargo.toml crates/trend-engine/Cargo.toml
COPY crates/worker/Cargo.toml crates/worker/Cargo.toml
RUN mkdir -p crates/recsys-engine/src crates/trend-engine/src crates/worker/src \
    && echo "" > crates/recsys-engine/src/lib.rs \
    && echo "" > crates/trend-engine/src/lib.rs \
    && echo "fn main() {}" > crates/worker/src/main.rs \
    && cargo build --release --bin recommendation-worker \
    && rm -rf crates/recsys-engine/src crates/trend-engine/src crates/worker/src

COPY crates ./crates
RUN touch crates/recsys-engine/src/lib.rs crates/trend-engine/src/lib.rs crates/worker/src/main.rs \
    && cargo build --release --bin recommendation-worker

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 worker

COPY --from=builder /build/target/release/recommendation-worker /usr/local/bin/recommendation-worker

USER worker
EXPOSE 7010
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["/usr/local/bin/recommendation-worker", "healthcheck"]
ENTRYPOINT ["/usr/local/bin/recommendation-worker"]
CMD ["serve"]
