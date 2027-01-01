# Toonoku Discovery Engine — Agent & Contributor Guide

Bu doküman, **`toonoku-discovery-engine`** Rust Cargo workspace'inde çalışan yapay zeka ajanları ve geliştiriciler için zorunlu mimari kuralları, bilinen tuzakları (pitfalls), test/deploy akışını ve **dokümantasyon/changelog güncelleme zorunluluğunu** tanımlar.

---

## 1. Workspace Yapısı ve Sorumluluk Sınırları

```text
toonoku-discovery-engine/
├── Cargo.toml                        # Workspace root (version = 0.4.0, resolver = 2)
├── Cargo.lock                        # CI'da --locked ile doğrulanır; Cargo.toml değişince güncel tutulmalı
├── Dockerfile                        # Multi-stage rust:bookworm -> debian:bookworm-slim
├── .github/workflows/docker-ghcr.yml # cargo test --workspace --locked + GHCR image build/push
├── AGENTS.md                         # Bu dosya (ajan ve geliştirici kuralları)
├── CHANGELOG.md                      # Tarihli detaylı değişiklik günlüğü (ZORUNLU GÜNCELLEME)
├── README.md                         # Hızlı başlangıç ve doküman indeksi
├── docs/
│   ├── ai-recommendation-algorithm.md # 7 katmanlı AI öneri + seri profilleme teknik rehberi
│   ├── trend-algorithm.md             # 7 katmanlı dinamik trend motoru teknik rehberi
│   └── architecture-and-operations.md # Env, RabbitMQ, Redis, HTTP API, Docker/Dokploy operasyon rehberi
└── crates/
    ├── recsys-engine/                # Saf Rust kütüphane (0 I/O, 0 dış BLAS): 7 katmanlı öneri motoru
    ├── trend-engine/                 # Saf Rust kütüphane (0 I/O, 0 dış BLAS): 7 katmanlı trend motoru
    └── worker/                       # `toonoku-discovery-engine` binary: DB, Redis, RabbitMQ, Gemini, Axum HTTP
```

### Temel Tasarım Prensipleri
1. **Saf Matematik vs I/O Ayrımı:**
   - `crates/recsys-engine` ve `crates/trend-engine` içine **asla** `sqlx`, `redis`, `reqwest`, `tokio` veya `lapin` bağımlılığı ekleme.
   - Tüm skorlama, kümeleme, PageRank, Bayes, LinUCB, MMR ve trend matematiği deterministik ve birim test edilebilir saf Rust fonksiyonları olarak bu iki crate içinde kalmalıdır.
2. **Sıfır Kullanıcı-Başı LLM Maliyeti:**
   - Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`) **yalnızca seri profilleme** (`SeriesAiProfile`) için kullanılır.
   - Kullanıcı öneri hesaplaması (`POST /compute/user/{user_id}` ve RabbitMQ consumer) ve trend hesaplaması (`POST /trends/recompute` ve 15 dk zamanlayıcı) **tamamen `$0` saf Rust** olarak çalışır. Kullanıcı başı Gemini metin üretimi bilinçli olarak kaldırılmıştır — açıkça istenmedikçe geri ekleme.
3. **Sıfır Harici BLAS Bağımlılığı:**
   - LinUCB matris tersleri (6×6 `recsys-engine`, 4×4 `trend-engine`) saf Rust Gauss-Jordan ile yazılmıştır. Docker imajını şişiren veya çapraz derlemeyi bozan C/Fortran BLAS kütüphaneleri ekleme.

---

## 2. Kritik Teknik Kurallar ve Bilinen Tuzaklar (ASLA İHLAL ETME)

1. **Prisma PostgreSQL Tarih Kolonları (`NaiveDateTime` Zorunluluğu):**
   - Backend Prisma şemasındaki tüm `DateTime` kolonları PostgreSQL'de **`TIMESTAMP(3) WITHOUT TIME ZONE`** tipindedir.
   - `sqlx` ile okurken **ASLA** doğrudan `chrono::DateTime<Utc>` kullanma — runtime panic üretir!
   - **Doğru kullanım:** `chrono::NaiveDateTime` olarak oku ve `.and_utc()` ile çevir; yazarken `.naive_utc()` bind et.
2. **Axum 0.8 Route Parametre Sözdizimi:**
   - Axum `0.8` path parametreleri **`/{user_id}`** biçimindedir (`/:user_id` kullanmak startup panic üretir).
3. **Gemini API Anahtarı Güvenliği:**
   - API anahtarını **asla** URL query parametresinde (`?key=...`) gönderme; her zaman **`x-goog-api-key`** HTTP başlığı ve `secrecy::SecretString` kullan.
   - Varsayılan modeller: Vision/JSON için `gemini-3.5-flash-lite` (`gemini-2.5-flash-lite` yeni kullanıcılar için 404 dönüyor), Embedding için `gemini-embedding-001` (`768` boyut).
4. **PostgreSQL `VARCHAR(N)` UTF-8 Kırpma:**
   - Gemini yanıtlarından gelen Türkçe metinleri DB'ye yazmadan önce mutlaka `db::truncate_chars(value, max_chars)` ile karakter-güvenli (UTF-8 boundary-safe) kırp; byte dilimleme (`&s[..n]`) Türkçe karakterlerde panic üretir.
5. **Graceful SQL Fallback (Sıfır Kesinti Deploy):**
   - Backend tarafında `prisma db push` henüz çalışmamış olabilir. Yeni eklenen tablo veya opsiyonel kolonlara (`RecommendationImpression`, `RecommendationBanditState`, `TrendingImpression`, `TrendingSeries.badgeKind/badgeLabel/metrics`) yapılan sorgular hata verirse worker **asla çökmemeli**; `warn!` loglayıp güvenli fallback'e düşmelidir.
6. **RabbitMQ Topolojisi ve Quorum Fallback:**
   - Retry kuyrukları seri ve kullanıcı kuyruğu için **ayrıdır** ve `x-dead-letter-routing-key` açıkça atanır.
   - Quorum kuyruk deklarasyonu reddedilirse mevcut kanal AMQP protokolü gereği kapanır; classic kuyruk fallback'i için mutlaka **yeni kanal** açılmalıdır (`rabbit.rs`).
7. **Bot / Crawler Filtrelemesi:**
   - Anonim `View` kayıtlarında şu IP önekleri tüm retention/trend/graf sorgularında dışlanmalıdır:
     - `2a03:2880:%` (Meta link preview)
     - `66.249.%` ve `2001:4860:4801:%` (Googlebot)
     - `157.55.%` ve `40.77.%` (Bingbot)
8. **Yayıncı Hesapları ve `Follower` Tablosu:**
   - `@toonokuofficial` gibi `OWNER`/`ADMIN` rollerine sahip yayıncı hesapları gerçek sanatçı değildir; `resolve_effective_creators` fonksiyonunu kullan (`SeriesCollaboration (ACCEPTED)`).
   - `Follower` tablosuna dokunma; Toonoku'da seri takibi **`Bookmark`** tablosudur.
9. **Gizli Bilgiler:**
   - `.env`, gerçek DB/Redis/RabbitMQ şifreleri veya API anahtarları **asla** commit edilmez.

---

## 3. Zorunlu Dokümantasyon ve Changelog Kuralı

> **ZORUNLU KURAL:** Bu repoda davranışsal, algoritmik, şema, endpoint, ortam değişkeni veya operasyonel herhangi bir değişiklik yapıldığında **aynı commit veya aynı PR içinde** aşağıdaki dosyaların güncel tutulması **ZORUNLUDUR**:

1. **`CHANGELOG.md` (Her anlamlı değişiklikte ZORUNLU):**
   - En üstteki ilgili sürüm (veya `[Unreleased]`) altına **tam tarih (`YYYY-MM-DD HH:MM`)** bilgisiyle ekle.
   - Değişiklikleri `Eklenenler (Added)`, `Değiştirilenler (Changed)`, `Düzeltilenler (Fixed)`, `Kaldırılanlar (Removed)` başlıkları altında somut metrik, endpoint ve dosya referanslarıyla yaz.
2. **`docs/ai-recommendation-algorithm.md`:**
   - `crates/recsys-engine/*`, `processor.rs`, `gemini.rs`, `image_prep.rs`, `db.rs` veya öneri endpoint/tablolarında herhangi bir formül, ağırlık, eşik, görsel örnekleme veya sinyal değişikliği yapıldığında güncelle.
3. **`docs/trend-algorithm.md`:**
   - `crates/trend-engine/*`, `trend_db.rs`, `trend_runner.rs` veya trend formülü/rozet/zamanlayıcı/tablo yapısında herhangi bir değişiklik yapıldığında güncelle.
4. **`docs/architecture-and-operations.md` & `README.md`:**
   - Yeni CLI komutu, HTTP endpoint'i, ortam değişkeni, Redis anahtarı, Prometheus metriği veya RabbitMQ kuyruğu eklendiğinde güncelle.

---

## 4. Geliştirme, Test ve Deploy Akışı

### Lokal Testler (Commit Öncesi Zorunlu)
```bash
# Linux / macOS
cargo test --workspace --locked

# Windows (MSVC BuildTools ortamı ile)
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cargo test --workspace --locked'
```
- Yeni bir dependency veya workspace crate eklendiyse önce `cargo test --workspace` ile `Cargo.lock` güncellenir, ardından `cargo test --workspace --locked` ile sıfır uyarı/hata doğrulanır.
- Yeni bir matematik kuralı veya bug fix eklendiğinde mutlaka ilgili crate içine regresyon birim testi ekle.

### Branch ve CI/CD (GHCR + Dokploy)
- **Test geliştirme:** Tüm yeni özellik ve deneysel değişiklikler **`test`** branch'ine pushlanır.
- **Canlı yayın:** Onaylanan değişiklikler **`main`** branch'ine alınır.
- **GitHub Actions (`.github/workflows/docker-ghcr.yml`):**
  - `test` ve `main` push'larında önce `cargo test --workspace --locked` çalıştırır.
  - Ardından `linux/amd64` Docker imajını derleyip **`ghcr.io/egedemirkaran/toonoku-discovery-engine:<branch>`** adresine pushlar.
  - `DOKPLOY_TEST_WEBHOOK_URL` / `DOKPLOY_PROD_WEBHOOK_URL` secret'ları tanımlıysa ilgili Dokploy servisini otomatik redeploy eder.
- **Offline Prod Backup Benchmark:**
  - `crates/trend-engine/examples/bench_json.rs` kullanılarak gerçek PostgreSQL yedeği üzerinden trend motoru değişiklikleri canlıya çıkmadan önce offline kıyaslanabilir.
