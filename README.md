# Toonoku Recommendation Worker (Rust)

Standalone RabbitMQ consumer and AI recommendation engine for Toonoku.

## Commands

```bash
# Run RabbitMQ consumer + Axum health/metrics server (:7010)
cargo run -- serve

# Backfill SeriesAiProfile for verified series missing a profile
cargo run -- backfill-series

# Force re-profile all verified series
cargo run -- backfill-series --force

# Recompute personalized recommendations for a single user
cargo run -- recompute-user --user-id 1 --force-llm
```

## Endpoints

- `GET /health/live` — liveness probe
- `GET /health/ready` — verifies PostgreSQL, Redis, and RabbitMQ readiness
- `GET /metrics` — Prometheus metrics
