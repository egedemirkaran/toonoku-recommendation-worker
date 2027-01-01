# Toonoku Yapay Zeka Öneri ve Okur DNA'sı Algoritması (`recsys-engine` v0.4.0)

Bu doküman, **`toonoku-discovery-engine`** Cargo workspace'i içindeki **`crates/recsys-engine`** ve **`crates/worker`** bileşenlerinin kişiselleştirilmiş seri önerilerini ve 5 eksenli **Okur DNA'sını** uçtan uca nasıl ürettiğini ayrıntılı olarak açıklar.

> **Temel Mimari İlke:** Kullanıcı başına öneri hesaplaması **%100 saf Rust'ta, `$0` LLM maliyetiyle ve ~10–25 ms içinde anlık** çalışır. Gemini yalnızca **tek seferlik seri profilleme** (görsel analiz + 768 boyutlu semantik vektör) aşamasında çağrılır.

---

## 1. Büyük Resim: Sistem Mimarisi

```mermaid
flowchart LR
    U["Okuyucu (Frontend / Reader)"] -->|Telemetri, Tıklama, Beğeni, Yer İmi, Kalibrasyon| API["Backend API (Bun / Elysia)"]
    API -->|Seri Profilleme & Debounced Okuma| OUT[("PostgreSQL<br/>RecommendationOutbox")]
    OUT -->|Outbox Relay| RMQ[["RabbitMQ (toonoku.domain)"]]
    RMQ -->|ai.series.profile.requested| DE["toonoku-discovery-engine<br/>(Rust Worker v0.4.0)"]
    RMQ -->|ai.user.recommend.requested| DE
    API -->|Anlık Senkron Hesaplama (~15ms)<br/>POST /compute/user/:id| DE
    API -->|Canlı Skor Simülatörü ($0)<br/>GET /debug/simulate/:id| DE
    DE -->|Tek Seferlik Seri Analizi<br/>30 Görsel @ 768px + Embedding| GEM["Gemini 3.5 Flash-Lite<br/>& gemini-embedding-001"]
    DE -->|SeriesAiProfile, Snapshot,<br/>BanditState| PG[("PostgreSQL")]
    DE -->|24s Snapshot Cache & Günlük Bütçe| RD[("Redis")]
    API -->|Anlık Okuma (<5ms)| RD
    API -->|Impression / Click / Read Reward| PG
```

### İlgili Kaynak Dosyaları
- Çekirdek kütüphane (`0 I/O`): [`crates/recsys-engine/src/`](../crates/recsys-engine/src/)
  - [`decay.rs`](../crates/recsys-engine/src/decay.rs), [`clustering.rs`](../crates/recsys-engine/src/clustering.rs), [`pagerank.rs`](../crates/recsys-engine/src/pagerank.rs), [`nlp.rs`](../crates/recsys-engine/src/nlp.rs), [`bayes.rs`](../crates/recsys-engine/src/bayes.rs), [`bandit.rs`](../crates/recsys-engine/src/bandit.rs), [`mmr.rs`](../crates/recsys-engine/src/mmr.rs), [`scorer.rs`](../crates/recsys-engine/src/scorer.rs)
- Worker çalışma zamanı: [`crates/worker/src/`](../crates/worker/src/)
  - [`db.rs`](../crates/worker/src/db.rs), [`image_prep.rs`](../crates/worker/src/image_prep.rs), [`gemini.rs`](../crates/worker/src/gemini.rs), [`processor.rs`](../crates/worker/src/processor.rs), [`http.rs`](../crates/worker/src/http.rs), [`rabbit.rs`](../crates/worker/src/rabbit.rs)

---

## 2. Faz A: Serilerin Yapay Zeka ile Analizi (`SeriesAiProfile`)

Öneri motoru yalnızca `ACTION` veya `FANTASY` gibi kaba tür etiketlerine güvenmez; her serinin **gerçek çizim tarzını, panel yoğunluğunu, karanlık/mizah/romantizm/aksiyon/duygu tonlarını, hikâye temalarını (trope) ve yaş sınırını** doğrudan görsellerden çıkarır.

### Ne Zaman Tetiklenir?
1. Yeni bir seri moderasyon tarafından onaylandığında.
2. Onaylanan yeni bölümlerde maliyet kontrollü dönüm noktalarında:
   - **1–5. bölümler:** Her yeni bölümde güncellenir.
   - **6–20. bölümler:** Her **5 yeni bölümde** bir.
   - **20+ bölüm:** Her **15 yeni bölümde** bir (veya başlık/özet/tür değişip `contentHash` farklılaştığında).
3. Admin panel (`/admin/developer/discovery-engine`) veya CLI (`backfill-series`) üzerinden manuel tetiklendiğinde.

### Adaptif 30 Görsel @ `768px` Örnekleme ve Şerit Dilimleme
Toonoku kataloğundaki 4 çizgi roman formatı (`PAGE_BY_PAGE_COMIC`, `VERTICAL_WEBTOON`, `SINGLE_PANEL_MINI`, `MIXED`) bozulmadan örneklenir:
- **30 Görsel Bütçesi:** Slot 0 seri kapağı/banner; kalan en fazla 29 slot hikâye karesi.
- Toplam hikâye görseli `<= 29` ise **%100'ü** gönderilir.
- `> 29` ise **14 slot açılış bölgesine** (ilk %35), **15 slot gelişme bölgesine** eşit aralıklarla yayılır.
- **Kapak / `+18` Uyarı Kuralı:** Bölüm 1 yalnızca kapak/duyuruysa atlanır. Çok görselli bölümlerde (`>= 3` görsel) ilk görsel (`imgs[0]`) yalnızca **ilk bölümde 1 kez** alınır (yaş uyarısını yakalamak için), sonraki bölümlerde tekrar alınmaz.
- **Uzun Dikey Şerit Kesme (`image_prep.rs`):** `h/w > 2.2` olan uzun webtoon şeritleri yatay ezilmeden en fazla `768px` genişlikte 2–3 dikey parçaya bölünüp JPEG (`q=75`) olarak kodlanır.

### Gemini Vision + Embedding Çıktıları (`gemini.rs`)
- **Vision (`gemini-3.5-flash-lite`, `x-goog-api-key` header):**
  - `visualFormat`, `estimatedPanelsPerImage` (`1.0..12.0`),
  - Saf Türkçe `tropes` (3–6) ve `moods` (2–4) — İngilizce terim yasağı prompt'ta zorunlu,
  - `artStyle`, `pacing`, `protagonistType`, `maturityLevel`,
  - **5 Ton Ekseni (`0..100`):** `darknessScore`, `humorScore`, `romanceScore`, `actionScore`, `emotionalScore`,
  - `spoilerFreeSummary`.
- **Embedding (`gemini-embedding-001`, `outputDimensionality = 768`):**
  - Başlık + Türkçe türler + tropes + moods + özet birleştirilip 768 boyutlu vektör (`SeriesAiProfile.embedding`) olarak PostgreSQL'e yazılır.
- **Güvenli Bütçe & Fallback:** Günlük harcama Redis `ai:budget:{YYYY-MM-DD}` üzerinden izlenir (`DAILY_AI_USD_CAP`, varsayılan `$2.00`). Limit dolarsa deterministik 768 boyutlu fallback vektörü devreye girer.

---

## 3. Faz B: Kullanıcı Sinyalleri (`db::fetch_user_signals`)

| Sinyal Kaynağı | Ağırlık / Etki | Açıklama |
| :--- | :--- | :--- |
| **Favori 3 Seri** (`User.favoriteSeriesIds`) | `+3.0` (`age = 0s`) | En güçlü vitrin sinyali |
| **Okuma Telemetrisi** (`ChapterReadTelemetry`) | `+0.85 .. +3.40` | Panel & dwell normalize tamamlama, kısmi okuma (`+0.60`), binge (`+0.45`), `earlyBounce` (`-1.2`) |
| **Geçmiş Görüntülemeler** (`View`) | Yedek okuma | Telemetri öncesi okuma geçmişini korur |
| **Yer İmleri / Takip** (`Bookmark`) | `+2.2` | Toonoku'da seri takibi = Bookmark |
| **Beğeni / Beğenmeme** (`Like`) | `LIKE: +1.6` / `DISLIKE: -2.5` | Negatif sinyaller küme merkezinden itilir |
| **Yorumlar** (`Comment`) | `+1.3` | Yüksek topluluk bağlılığı |
| **Öneri Geri Bildirimi** (`RecommendationFeedback`) | `NOT_INTERESTED: -3.0` (+14g engel) / `INTERESTED: +1.5` | Anında gizleme + negatif itme |
| **Tıklanmamış Gösterimler** (`RecommendationImpression`) | Son 14g sayısı | Gösterim Yorgunluğu rotasyonu |
| **Zevk Tercihleri** (`UserTastePreference`) | Mood/Trope `+2.0`, ArtStyle `+1.5`, Kaçınılan türler hariç | 15sn Cold-Start kalibrasyonu |

---

## 4. Faz C: 7 Katmanlı Dinamik Skorlama Motoru (`crates/recsys-engine`)

Worker 60 saniyede bir profilli kataloğu, Bipartite grafı ve LinUCB bandit modellerini RAM önbelleğine alır. Her kullanıcı isteğinde `score_and_explain` 7 katmanı ~5–15 ms'de yürütür:

### Katman 1 — Adaptif Çift Ufuklu Unutma + 3s Oturum Niyeti (`decay.rs`)
- **Panel-Adil Okuma Ağırlığı:**
  $$\text{base} = \text{clamp}\left(1.0 + 0.75 \cdot \ln\left(1 + \frac{\text{completed} \times \text{avg\_images} \times \text{panels\_per\_image}}{15}\right),\ 1.0,\ 3.0\right)$$
  - Kısmi okuma (`>= %30` scroll & `>= 20 sn`): `+0.60`.
  - Dwell kalitesi: `< 2.5 sn/bölüm` → `0.82×`; `>= 20 sn/bölüm` → `1.12×`.
  - 2 saat içinde `>= 3` bölüm bitirme (binge): `+0.45`.
- **Kişisel Yarı Ömür:** $T_{1/2}(u) = \text{clamp}(1.6 \times \text{median\_age\_days},\ 35,\ 180)$.
- **Hibrit Zaman × Sıra Unutması:** $\text{decay} = \text{clamp}(0.65 \cdot 0.5^{\text{age\_days}/T_{1/2}} + 0.35 \cdot 0.94^{\min(\text{rank}, 30)},\ 0.45,\ 1.0)$.
- **3 Saatlik Oturum Niyeti:** Son 3 saatteki okumalar `1.5 saat` yarı ömürlü kısa vadeli niyet vektörü üretir.

### Katman 2 — Çoklu İlgi Kümeleme: Spherical K-Means (`clustering.rs`)
- Kullanıcının okuduğu seriler tek bir ortalama vektörde ezilmez; kosinüs eşiği `0.62` ile **Spherical Leader-Follower + K-Means (`K = 1..3`)** çalıştırılarak en fazla 3 ayrı zevk kümesi (`TasteCluster`) oluşturulur.
- Negatif sinyaller (`DISLIKE`, `NOT_INTERESTED`, `earlyBounce`) her küme merkezinden `0.35` Rocchio katsayısıyla itilir.
- Aday serinin `vecSim` skoru en yakın küme merkezi + (varsa) 3s oturum niyeti vektörüyle hesaplanır.

### Katman 3 — Bipartite Personalized PageRank (`pagerank.rs`)
- Platform genelindeki `View (1.0)`, `Completed (1.8)`, `Bookmark (2.2)` ve `Like (1.5)` bağları RAM'de ağırlıklı User↔Series grafı olarak tutulur.
- Kullanıcının okuduğu serilerden başlayarak 8 iterasyonlu **Random Walk with Restart (`restart = 0.25`)** çalıştırılır.
- `1 / √deg(series)` popülerlik düzeltmesi ile mega-popüler tekelleşme önlenir ve **2-hop / 3-hop** gizli niş seriler bulunur.

### Katman 4 — Türkçe Kök TF-IDF Trope & Mood Eşleştirmesi (`nlp.rs`)
- Türkçe küçük harf normalizasyonu (`İ/I/Ö/Ü/Ş/Ç/Ğ`) + ek kırpma + katalog geneli **IDF** ağırlıklandırması.
- $\text{axisTrope} = 0.55 \cdot \text{axisSim}_{5D} + 0.35 \cdot \text{tropeMoodTfIdf} + \text{artStyleBonus}_{0.12}$.

### Katman 5 — Empirical Bayes Kalite, Panel Olgunluğu & Z-Score `%Uyum` (`bayes.rs`)
- Retention (`Ch1 → Ch2`, tek-görsel serilerde `Ch1 → Ch5`), Bookmark oranı ve Beğeni oranı dinamik katalog ortalamasına büzüştürülür:
  $$\hat{p} = \frac{k + m \cdot \mu_{\text{katalog}}}{n + m}$$
- Kataloğun 75. yüzdelik toplam panel sayısına göre sürekli olgunluk eğrisi uygulanır (yeni seriler havuzdan atılmaz).
- Aday havuzu içi **Z-Score kalibrasyonu** ile `matchPct` sezgisel `%72 – %97` bandına haritalanır.

### Katman 6 — Kapalı Döngü 6D Contextual LinUCB + Gösterim Yorgunluğu (`bandit.rs`)
6 özellik vektörü: `[vecSim (0.42), axisTrope (0.24), pageRank (0.14), bayesQuality (0.10), creatorAffinity (0.05), freshness (0.05)]`.
- 3 segment (`global`, `new_reader`, `veteran_reader`) için 6×6 saf Rust Gauss-Jordan matris tersi ile online Ridge/LinUCB öğrenimi.
- Ödüller: Bölüm Tamamlama `+1.0`, İlgileniyorum `+0.8`, Kart Tıklama `+0.35`, 72s+ tıklanmama `-0.05`, İlgilenmiyorum `-1.0`.
- `>= 15` örnek biriktiğinde ağırlıklar canlı olarak güncellenir ve `RecommendationBanditState` tablosuna yazılır; belirsiz adaylara maks `+0.12` UCB keşif bonusu eklenir.
- **Gösterim Yorgunluğu:** Son 14 günde tıklanmadan tekrar gösterilen serilerin skoru yumuşakça azaltılarak doğal rotasyon sağlanır.

### Katman 7 — Shannon Entropisi Dinamik MMR + 6. Slot Wildcard (`mmr.rs`)
- Tür dağılımı Shannon Entropisi $H \in [0, 1]$ üzerinden dinamik çeşitlilik parametresi:
  $$\lambda_u = \text{clamp}(0.86 - 0.20 \cdot H,\ 0.65,\ 0.88)$$
- İlk 5 slot açgözlü MMR + çoklu küme temsili + aynı gerçek yaratıcıdan en fazla 2 seri kuralıyla seçilir.
- 6. slot (`Wildcard / Sürpriz Keşif`), kullanıcının baskın 2 türünün dışından en yüksek 5D ton uyumlu seriyi seçer.

---

## 5. Depolama ve Senkron/Asenkron Çalışma

- **Anlık Senkron Yol (~15 ms, `$0`):** `POST /compute/user/{user_id}` — kullanıcı Yenile, Zevk Kalibrasyonu veya İlgilenmiyorum aksiyonlarında (veya snapshot eksik/bayatsa) backend doğrudan bu endpoint'i çağırır; sayfa yenilemeden (F5'siz) taze liste döner.
- **Asenkron Yol (RabbitMQ):** `ai.series.profile.requested` ve arka plan okuma telemetrisi (`ai.user.recommend.requested`) `RecommendationOutbox` üzerinden RabbitMQ ile işlenir.
- **Admin Simülatör:** `GET /debug/simulate/{user_id}` (Admin panel `/admin/developer/discovery-engine` → **Skor & Bandit Simülatörü**) sıfır maliyetle tüm 6 özellik, UCB, yorgunluk, küme ve MMR kararlarını şeffaf biçimde gösterir.
