# Toonoku Discovery Engine (Rust)

Toonoku'nun **AI Seri Profilleme**, **7 Katmanlı Kişiselleştirilmiş Öneri (`crates/recsys-engine`)** ve **7 Katmanlı Dinamik Trend (`crates/trend-engine`)** motorlarını barındıran Rust Cargo Workspace'i.

## Dokümantasyon

- **[AGENTS.md](./AGENTS.md)** — Mimari kurallar, teknik tuzaklar ve zorunlu dokümantasyon/changelog kuralları
- **[CHANGELOG.md](./CHANGELOG.md)** — Tarihli detaylı sürüm ve değişiklik geçmişi
- **[AI Öneri Algoritması](./docs/ai-recommendation-algorithm.md)** — 30 görsel @ `768px` seri profilleme + 7 katmanlı `recsys-engine` (K-Means, PageRank, Türkçe TF-IDF, Empirical Bayes, 6D LinUCB, Dinamik MMR)
- **[Dinamik Trend Algoritması](./docs/trend-algorithm.md)** — 7 katmanlı `trend-engine` (Anti-Bot format-adil EAU, Poisson-Gamma Burst Z-Score, Hawkes Decay, Wilson LB, 4D LinUCB, Zirve Yorgunluğu + prod backup kıyaslaması)
- **[Mimari ve Operasyon Rehberi](./docs/architecture-and-operations.md)** — Ortam değişkenleri, HTTP API, RabbitMQ/Redis haritası, GHCR & Dokploy dağıtımı

## Workspace Yapısı

- `crates/recsys-engine` — Saf Rust 7 katmanlı kişiselleştirilmiş öneri kütüphanesi (`0 I/O`, `0 BLAS`)
- `crates/trend-engine` — Saf Rust 7 katmanlı dinamik trend kütüphanesi (`0 I/O`, `0 BLAS`)
- `crates/worker` (`toonoku-discovery-engine`) — Async RabbitMQ tüketicisi, 15 dakikalık periyodik trend zamanlayıcısı ve Axum HTTP sunucusu (`:7010`)

## Hızlı Komutlar

```bash
# Tüm workspace birim testlerini çalıştır
cargo test --workspace --locked

# RabbitMQ tüketicileri + 15dk trend zamanlayıcısı + Axum HTTP sunucusu (:7010)
cargo run --bin toonoku-discovery-engine -- serve

# Eksik profilli serileri AI ile profille
cargo run --bin toonoku-discovery-engine -- backfill-series

# Tüm doğrulanmış serileri zorla yeniden profille
cargo run --bin toonoku-discovery-engine -- backfill-series --force

# Tek bir kullanıcı için anlık öneri hesapla ($0)
cargo run --bin toonoku-discovery-engine -- recompute-user --user-id 1

# Dinamik trend sıralamasını hemen hesapla ve kaydet ($0)
cargo run --bin toonoku-discovery-engine -- recompute-trends
```
