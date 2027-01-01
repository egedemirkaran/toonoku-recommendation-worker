# Changelog

Bu dosya **`toonoku-discovery-engine`** (eski adıyla `toonoku-recommendation-worker`) reposunda yapılan tüm önemli mimari, algoritmik, API ve altyapı değişikliklerini tarih bilgisiyle kayıt altına alır.

Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/) standardına ve [Semantic Versioning](https://semver.org/) sürümlemesine dayanır.

---

## [0.4.0] — 2027-01-01 16:57 (+01:00)

### Değiştirilenler (Changed)
- **Repo, Crate ve Binary Yeniden Adlandırma (`ba9c502` — `2027-01-01 16:57`):**
  - Proje hem AI Öneri hem Dinamik Trend motorlarını taşıdığı için GitHub reposu `toonoku-recommendation-worker` → **`toonoku-discovery-engine`** olarak yeniden adlandırıldı.
  - Workspace binary crate adı, `Dockerfile` çıktısı (`/usr/local/bin/toonoku-discovery-engine`), `RUST_LOG` varsayılan filtresi (`toonoku_discovery_engine=info,lapin=warn`), HTTP `User-Agent` (`Toonoku-DiscoveryEngine/0.4`) ve RabbitMQ consumer tag'leri güncellendi.
  - GHCR Docker imaj adresi **`ghcr.io/egedemirkaran/toonoku-discovery-engine:test`** oldu.

### Eklenenler (Added)
- **7 Katmanlı Dinamik Trend Motoru — `crates/trend-engine` (`5d16974` — `2027-01-01 07:38`):**
  - Sıfır I/O, sıfır dış BLAS bağımlılıklı yeni saf Rust crate `crates/trend-engine` eklendi (9 birim testi + offline JSON benchmark örneği `examples/bench_json.rs`):
    - **Katman 1 (`attention.rs`):** Anti-bot (Meta/Googlebot/Bingbot hariç), format-adil panel yoğunluğu çarpanı (`chapter_panel_fairness_factor`), tekil aktör spam freni (`1 / k√k`, okuma maks 4) ve son 48 saatlik Shannon Aktör Entropisi.
    - **Katman 2 (`burst.rs`):** Diurnal (günün saati) normalize edilmiş Empirical Bayes Poisson-Gamma (Negative Binomial) Patlama Z-Skoru + tekil okur büyümesi (`actorGrowth`). Tek aktörlü 24s trafikte pozitif patlama kredi engeli (`burst_z = 0.0`).
    - **Katman 3 (`attention.rs`):** Bölüm yayın yaşı yerine olay yaşı bazlı Hawkes üstel sönümleme (`τ_fast=6s`, `τ_heat=18s`, `τ_med=36s`, `τ_base=14g`). Tamamlanmış viral seriler anında #1 olabiliyor.
    - **Katman 4 (`quality.rs`):** Empirical Bayes bölüm tutma oranı (`Ch1 → Ch2/Ch5`), `earlyBounce` clickbait freni, son 7 gün yer imi dönüşümü, Wilson %95 güven alt sınırı ve **yalnızca `APPROVED` rapor** cezası.
    - **Katman 5 (`bandit.rs`):** Ölçekten bağımsız Robust Z-Score (`Median + max(1.4826*MAD, 0.85*σ)`, `T=1.85`) ve kapalı döngü 4×4 Gauss-Jordan **Online LinUCB** ağırlık öğrenicisi (`TrendingImpression` → `RecommendationBanditState (segment="trending")`).
    - **Katman 6 (`slate.rs`):** 48s+ Top-3 Zirve Yorgunluğu (`saturation_mult`), EMA Histerezis (`0.75 × yeni + 0.25 × önceki`) ve Top-10 yumuşak yaratıcı/tür çeşitliliği.
    - **Katman 7 (`slate.rs`):** Açıklanabilir Türkçe `"Neden Trend?"` rozetleri (`RISING_FAST`, `CLIMBING`, `FRESH_CHAPTER`, `HIGH_RETENTION`, `HOT`).
  - **Periyodik Zamanlayıcı & HTTP Route'ları (`trend_db.rs`, `trend_runner.rs`, `http.rs`, `main.rs`):**
    - Redis dağıtık kilidi (`trend:compute:lock`) ile her **15 dakikada bir** (`TREND_INTERVAL_SECONDS=900`) çalışan zamanlayıcı.
    - `GET /trends/explain` (canlı kırılım), `POST /trends/recompute` (anlık hesapla & DB/Redis yaz) ve `recompute-trends` CLI alt komutu.
    - Yeni `TrendingSeries.badgeKind/badgeLabel/metrics` kolonları henüz migrate edilmemişse eski 6 kolonlu insert'e otomatik fallback.
- **Kapsamlı Repo Dokümantasyonu (`AGENTS.md`, `CHANGELOG.md`, `docs/`):**
  - `AGENTS.md`, `CHANGELOG.md`, `docs/ai-recommendation-algorithm.md`, `docs/trend-algorithm.md` ve `docs/architecture-and-operations.md` eklendi.

### Düzeltilenler (Fixed)
- **GitHub Mermaid & MathJax/LaTeX Sözdizimi (`2027-01-01 21:12`):**
  - `docs/trend-algorithm.md` ve `docs/ai-recommendation-algorithm.md` içindeki Mermaid kenar etiketlerindeki tırnaksız parantez ve HTML `<br/>` etiketleri GitHub Mermaid parser'ına tam uyumlu tırnaklı sözdizimine çevrildi.
  - GitHub Markdown ön-işlemesinin `\_` kaçışlarını yutarak MathJax'ta `'_' allowed only in math mode` hatası üretmesini önlemek için tüm `\text{...}` bloklarındaki alt çizgili tanımlayıcılar camelCase'e çevrildi ve blok formüller çok satırlı `$$` biçimine alındı.

---

## [0.3.1] — 2027-01-01 06:57 (+01:00)

### Kaldırılanlar (Removed)
- **Kullanıcı Başı Gemini Metin Üretimi Kaldırıldı (`810fd24` — `2027-01-01 06:57`):**
  - `gemini.rs` içindeki `generate_personal_feedback`, `GeminiPersonalFeedback`, `GeminiSeriesReason` ve `db.rs` içindeki `fetch_existing_user_snapshot` / `reused_existing_copy` akışı tamamen temizlendi.
  - Gemini artık yalnızca seri profilleme (`analyze_series` + `embed_text`) için çağrılır; kullanıcı öneri üretimi `$0` ve ~10–25 ms sürer.

### Eklenenler (Added)
- **Anlık Senkron Kullanıcı Hesaplama (`810fd24`):**
  - `POST /compute/user/{user_id}` HTTP endpoint'i eklendi (Yenile, Zevk Kalibrasyonu ve İlgilenmiyorum aksiyonlarında F5'siz anlık güncelleme).
  - `recsys-engine` deterministik Türkçe persona metni keşfedilen çoklu ilgi kümelerini (`TasteCluster`) yansıtacak şekilde zenginleştirildi.

---

## [0.3.0] — 2027-01-01 05:59 (+01:00)

### Eklenenler (Added)
- **Cargo Workspace + 7 Katmanlı Dinamik Öneri Motoru — `crates/recsys-engine` (`048d844` — `2027-01-01 05:59`):**
  - Tek paket yapı `crates/recsys-engine` + `crates/worker` Cargo workspace'ine dönüştürüldü (12 yeni `recsys-engine` birim testi):
    - **Adaptif Çift Ufuklu Unutma (`decay.rs`):** Kişisel yarı ömür (`35..180g`), sıra×zaman hibrit unutma, 3 saatlik kısa vadeli oturum niyeti, kısmi okuma (`+0.60`), dwell kalitesi ve 2s binge bonusu (`+0.45`).
    - **Çoklu İlgi Kümeleme (`clustering.rs`):** Spherical Leader-Follower + K-Means (`K = 1..3`) + Rocchio negatif itme (`0.35`).
    - **Bipartite Personalized PageRank (`pagerank.rs`):** Kullanıcı↔Seri grafında 8 iterasyonlu RWR (`restart = 0.25`) + `1/√deg` popülerlik düzeltmesi ile 2-hop / 3-hop gizli seri keşfi.
    - **Türkçe Kök TF-IDF (`nlp.rs`):** Türkçe karakter normalizasyonu, ek kırpma ve katalog-içi IDF ağırlıklı trope/mood eşleştirmesi.
    - **Empirical Bayes Kalite & `matchPct` Kalibrasyonu (`bayes.rs`):** Dinamik katalog ortalamalarına Beta-Binomial büzüştürme, sürekli panel olgunluğu ve Z-score `%72–97` uyum kalibrasyonu.
    - **Kapalı Döngü 6D Contextual LinUCB + Gösterim Yorgunluğu (`bandit.rs`):** `global`, `new_reader`, `veteran_reader` segmentleri için saf Rust 6×6 Gauss-Jordan matris tersi, UCB keşif bonusu ve 14 günlük tıklanmamış gösterim rotasyonu.
    - **Dinamik Shannon Entropisi MMR (`mmr.rs`):** Tür entropisine göre dinamik $\lambda_u \in [0.65, 0.88]$, küme temsili dengesi ve 6. slot Wildcard.
  - **Canlı Debug Endpoint'leri (`http.rs`):** `GET /debug/simulate/{user_id}` ve `GET /debug/bandit`.
  - **Gemini Saf Türkçe Kuralı (`gemini.rs`):** Trope/mood/özet alanlarında İngilizce terim yasağı eklendi.

---

## [0.2.0] — 2027-01-01 02:55 – 04:25 (+01:00)

### Eklenenler (Added)
- **Adaptif 30 Görsel @ `768px` Örnekleme & Şerit Dilimleme (`68a8912` — `2027-01-01 02:55`):**
  - 1 kapak + 29 hikâye karesi (14 açılış + 15 gelişme), uzun dikey webtoon şeritleri (`h/w > 2.2`) için yatay ezmeden 2–3 parçaya kesme, `+18/+13` uyarı sayfası kuralı ve `SeriesCollaboration (ACCEPTED)` gerçek yaratıcı çözümlemesi.
- **GitHub Actions GHCR CI/CD (`16e9110` — `2027-01-01 03:32`):**
  - `linux/amd64` Docker imajı üretimi, `cargo test --locked` kapısı ve opsiyonel Dokploy webhook tetikleyicisi.
- **Canlı Runtime Telemetrisi (`c0ecb95` — `2027-01-01 03:15`):**
  - `GET /health/details` ile çalışma süresi, aktif in-flight işler, RAM cache durumu ve son 60 iş ring buffer'ı.

### Düzeltilenler (Fixed)
- **Prisma `NaiveDateTime` Uyumluluğu (`c0ecb95`):** PostgreSQL `TIMESTAMP(3) WITHOUT TIME ZONE` kolonları için tüm `sqlx` okumaları `NaiveDateTime` yapıldı.
- **RabbitMQ Retry Routing & Quorum Fallback (`c0ecb95`):** Seri ve kullanıcı retry kuyrukları ayrıldı, quorum fallback'te yeni kanal açılması sağlandı, `Semaphore`/`JoinSet` eşzamanlı prefetch ve Unix `SIGTERM` graceful shutdown eklendi.
- **Gemini Model & Header Auth (`95ef5ed` — `2027-01-01 04:11`):** Emekli olan `gemini-2.5-flash-lite` yerine `gemini-3.5-flash-lite` varsayılan yapıldı; API anahtarı `x-goog-api-key` başlığına taşındı; fiyatlandırma ve `maxOutputTokens` güncellendi.
- **UTF-8 Güvenli `VARCHAR` Kırpma (`b2a9252` — `2027-01-01 04:25`):** Gemini metinlerinin `VARCHAR(N)` limitlerini aşmasını engelleyen `truncate_chars` ve tam hata zinciri (`{err:#}`) loglaması eklendi.

---

## [0.1.0] — 2027-01-01 02:11 (+01:00)

### Eklenenler (Added)
- **İlk Rust Sürümü (`b0184f8` — `2027-01-01 02:11`):**
  - İlk RabbitMQ tüketicisi, PostgreSQL (`sqlx`), Redis bütçe/cache takibi, Gemini Vision + Embedding entegrasyonu, temel Rocchio skorlayıcısı ve `/health` + `/metrics` Axum sunucusu.
