# Mimari ve Operasyon Rehberi (`toonoku-discovery-engine`)

Bu rehber, **`toonoku-discovery-engine`** servisinin konfigürasyonu, HTTP API sözleşmeleri, RabbitMQ/Redis/PostgreSQL kaynakları, Docker/GHCR/Dokploy dağıtımı ve sorun giderme adımlarını özetler.

---

## 1. Ortam Değişkenleri (`.env`)

| Değişken | Zorunlu | Varsayılan | Açıklama |
| :--- | :---: | :--- | :--- |
| `DATABASE_URL` | Evet | — | PostgreSQL bağlantı adresi (Prisma ile aynı veritabanı) |
| `REDIS_URL` | Hayır | `redis://127.0.0.1:6379` | Snapshot cache, günlük AI bütçe ve trend kilidi için Redis |
| `RABBITMQ_URL` | Hayır | `amqp://guest:guest@127.0.0.1:5672` | Domain olayları için RabbitMQ AMQP adresi |
| `RABBITMQ_EXCHANGE` | Hayır | `toonoku.domain` | Topic exchange adı |
| `GEMINI_API_KEY` | Hayır | *(boş)* | Boş bırakılırsa seri profilleme `metadata-fallback` + deterministik 768d vektörle çalışır |
| `GEMINI_MODEL` | Hayır | `gemini-3.5-flash-lite` | Seri Vision/JSON analiz modeli (`x-goog-api-key` header) |
| `GEMINI_EMBEDDING_MODEL` | Hayır | `gemini-embedding-001` | 768 boyutlu semantik vektör modeli |
| `DAILY_AI_USD_CAP` | Hayır | `2.0` | Günlük maksimum Gemini harcama sınırı (USD) |
| `HTTP_ADDR` | Hayır | `0.0.0.0:7010` | Axum HTTP sunucusunun dinlediği adres |
| `SERIES_PREFETCH` | Hayır | `2` | Eşzamanlı seri profilleme iş sayısı (`Semaphore`) |
| `USER_PREFETCH` | Hayır | `5` | Eşzamanlı kullanıcı öneri iş sayısı (`Semaphore`) |
| `TREND_INTERVAL_SECONDS` | Hayır | `900` | Periyodik dinamik trend yenileme aralığı (sn, min `60`) |
| `RUST_LOG` | Hayır | `toonoku_discovery_engine=info,lapin=warn` | JSON yapılandırılmış tracing log seviyesi |

> **Backend Bağlantısı:** Backend tarafında `DISCOVERY_ENGINE_URL` (ör. `http://toonoku-discovery-engine:7010/health/ready`) kullanılır. Eski `RECOMMENDATION_WORKER_HEALTH_URL` değişkeni sıfır kesinti için geriye uyumlu alias olarak desteklenmeye devam eder.

---

## 2. HTTP Endpoint Sözleşmesi (`:7010`)

| Method | Path | Amaç |
| :---: | :--- | :--- |
| `GET` | `/health` | Readiness kontrolü (PostgreSQL + Redis + RabbitMQ) |
| `GET` | `/health/live` | Liveness probe (Docker `HEALTHCHECK` bunu kullanır) |
| `GET` | `/health/ready` | Readiness + sürüm + motor bilgisi |
| `GET` | `/health/details` | Canlı runtime sayaçları, RAM cache, son 60 iş ring buffer'ı ve bandit durumları |
| `POST` | `/compute/user/{user_id}` | Anlık senkron 7 katmanlı kullanıcı öneri hesabı (~15 ms, `$0`, DB+Redis yazar) |
| `GET` | `/debug/simulate/{user_id}` | Salt okunur kullanıcı skor, K-Means küme, PageRank, LinUCB ve MMR simülasyonu |
| `GET` | `/debug/bandit` | Aktif LinUCB segment ağırlıkları (`global`, `new_reader`, `veteran_reader`) |
| `GET` | `/trends/explain` | Salt okunur canlı 7 katmanlı trend kırılım tablosu |
| `POST` | `/trends/recompute` | Anlık dinamik trend hesabı + `TrendingSeries` ve Redis kaydı |
| `GET` | `/metrics` | Prometheus metrikleri |

---

## 3. RabbitMQ Topolojisi & Redis Anahtarları

### RabbitMQ (`toonoku.domain` topic exchange)
- **Seri Kuyruğu:** `toonoku.ai.series.profile.v1` (`routingKey = ai.series.profile.requested`)
  - Retry kuyrukları: `*.retry.30s`, `*.retry.5m`, `*.retry.30m` (her biri `x-dead-letter-routing-key = ai.series.profile.requested` ile döner)
- **Kullanıcı Kuyruğu:** `toonoku.ai.user.recommend.v1` (`routingKey = ai.user.recommend.requested`)
  - Retry kuyrukları: `*.retry.30s`, `*.retry.5m`, `*.retry.30m` (`x-dead-letter-routing-key = ai.user.recommend.requested`)
- **Dead-Letter Kuyruğu:** `toonoku.ai.dlq.v1` (3 retry sonrası veya bozuk JSON payload'larda)

### Redis Anahtarları
- `ai:rec:user:{userId}` — Kullanıcı öneri snapshot JSON önbelleği (TTL: `24 saat`)
- `ai:budget:{YYYY-MM-DD}` — Günlük Gemini token & USD harcama sayacı
- `trend:latest:v1` — Son dinamik trend motoru tam JSON çıktısı (TTL: `1 saat`)
- `trend:compute:lock` — Çok replikalı ortamlarda çift yazımı önleyen dağıtık kilit (TTL: `120 sn`)

---

## 4. Docker, GHCR ve Dokploy Dağıtımı

1. GitHub'da **`test`** veya **`main`** branch'ine push yapıldığında `.github/workflows/docker-ghcr.yml`:
   - `cargo test --workspace --locked` çalıştırır.
   - `linux/amd64` Docker imajını derleyip şu etiketlerle yayınlar:
     - `ghcr.io/egedemirkaran/toonoku-discovery-engine:test` (`test` branch)
     - `ghcr.io/egedemirkaran/toonoku-discovery-engine:latest` (`main` branch)
     - `ghcr.io/egedemirkaran/toonoku-discovery-engine:sha-<commit>`
2. Dokploy'da **Docker Image** kaynağına ilgili GHCR etiketi girilir; opsiyonel olarak GitHub Secrets'a `DOKPLOY_TEST_WEBHOOK_URL` / `DOKPLOY_PROD_WEBHOOK_URL` eklenirse her build sonrası otomatik redeploy tetiklenir.
3. Container içinde non-root `worker` (`uid 10001`) kullanıcısıyla çalışır ve 30 sn'de bir `/usr/local/bin/toonoku-discovery-engine healthcheck` ile kendi canlılığını doğrular.

---

## 5. Sık Karşılaşılan Sorunlar ve Çözümleri

- **`HTTP 404` on `/debug/simulate/{id}` veya `/trends/explain`:**
  - Dokploy'da çalışan container eski bir imaj sürümünde kalmış olabilir. Admin panel üstündeki rozetten sürümün `v0.4.0` olduğunu doğrula; değilse Dokploy'da **Redeploy** yap.
- **Loglarda `RecommendationImpression / TrendingImpression unavailable` uyarısı:**
  - Backend tarafında yeni Prisma şeması veritabanına uygulanmamıştır. Backend dizininde `bunx prisma db push` çalıştır; bu arada servis prior ağırlıklarla sıfır kesintiyle çalışmaya devam eder.
- **Gemini `HTTP 404` veya bütçe aşımı:**
  - `GEMINI_MODEL=gemini-3.5-flash-lite` olduğunu ve Redis `ai:budget:{YYYY-MM-DD}` değerinin `DAILY_AI_USD_CAP`'i aşmadığını kontrol et.
