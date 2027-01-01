# Toonoku Discovery Engine (Rust)

Cargo workspace powering Toonoku's AI Series Profiling, 7-layer Personalized Recommendations (`crates/recsys-engine`), and 7-layer Dynamic Trending (`crates/trend-engine`).

## Workspace Crates

- `crates/recsys-engine` — Pure-Rust 7-layer personalized recommendation engine (Multi-Interest K-Means, Bipartite Personalized PageRank, Turkish stem TF-IDF, Empirical Bayes quality, Contextual LinUCB bandit, Dynamic Shannon-Entropy MMR)
- `crates/trend-engine` — Pure-Rust 7-layer dynamic trend engine (Anti-Bot format-fair attention, Diurnal Poisson-Gamma Burst Z-Score, Hawkes event-driven decay, Empirical Bayes stickiness & Wilson lower bound, Online LinUCB, Peak Saturation & Hysteresis)
- `crates/worker` (`toonoku-discovery-engine`) — Async RabbitMQ consumer, 15-minute periodic trend scheduler, and Axum HTTP compute/metrics/debug server (`:7010`)

## Commands

```bash
# Run RabbitMQ consumers + 15m trend scheduler + Axum HTTP server (:7010)
cargo run --bin toonoku-discovery-engine -- serve

# Backfill SeriesAiProfile for verified series missing a profile
cargo run --bin toonoku-discovery-engine -- backfill-series

# Force re-profile all verified series
cargo run --bin toonoku-discovery-engine -- backfill-series --force

# Recompute personalized recommendations for a single user
cargo run --bin toonoku-discovery-engine -- recompute-user --user-id 1

# Immediately compute and persist dynamic Trending rankings
cargo run --bin toonoku-discovery-engine -- recompute-trends
```

## Endpoints

- `GET /health/live` — liveness probe
- `GET /health/ready` — verifies PostgreSQL, Redis, and RabbitMQ readiness
- `GET /health/details` — live runtime counters, recent jobs ring buffer, and bandit states
- `POST /compute/user/{user_id}` — instant synchronous recommendation compute (~15ms, $0)
- `GET /debug/simulate/{user_id}` — read-only 7-layer user score & cluster simulator
- `GET /debug/bandit` — current LinUCB bandit states
- `GET /trends/explain` — live read-only 7-layer trend breakdown
- `POST /trends/recompute` — immediate trend calculation & Postgres/Redis persistence
- `GET /metrics` — Prometheus metrics
