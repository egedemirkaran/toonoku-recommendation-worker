FROM rust:bookworm AS builder

WORKDIR /build
RUN apt-get update \
    && apt-get install --yes --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 worker

COPY --from=builder /build/target/release/recommendation-worker /usr/local/bin/recommendation-worker

USER worker
EXPOSE 7010
ENTRYPOINT ["/usr/local/bin/recommendation-worker"]
CMD ["serve"]
