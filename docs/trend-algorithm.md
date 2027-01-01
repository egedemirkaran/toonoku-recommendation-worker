# Toonoku Dinamik Trend Algoritması (`trend-engine` v0.4.0)

Bu doküman, Toonoku ana sayfasındaki **Trendler** rafını güçlendiren **7 Katmanlı Kendi Kendini Kalibre Eden Dinamik Trend Motoru**'nun (`toonoku-discovery-engine` workspace'i içindeki **`crates/trend-engine`** + **`crates/worker`**) matematiksel tasarımını, anti-manipülasyon kalkanlarını ve gerçek production yedeği üzerindeki karşılaştırma sonuçlarını ayrıntılı olarak açıklar.

> **Temel Prensip:**
> - **Popüler** = Uzun vadeli toplam büyüklük.
> - **Yeni Çıkanlar** = Bölüm yayın saati.
> - **Trendler** = Gerçek insanların **şu an**, kendi normal hızının üzerinde **ivmelenerek okuyup bağlandığı** seriler.
> - **AI Maliyeti:** **`$0.00`** · **Çalışma Sıklığı:** Her **15 dakikada bir** (Redis dağıtık kilitli) · **Süre:** ~10–25 ms.

---

## 1. Eski Sistem (`trending.ts`) ile Farklar

Eski `trending.ts` günde 1 kez (`00:00`) çalışıyor ve `trending.json`'daki statik katsayıları kullanıyordu. Gerçek production yedeği (`2026-12-29`, 153 seri, 36.175 görüntülenme) analizinde şu 6 kusur görüldü:

1. **%31,8 Bot Trafiği Skora Giriyordu:** Son 30 günde 6.858 görüntülenmenin 2.182'si Meta preview (`2a03:2880:`) ve arama botuydu.
2. **Bölüm Yaşı `gravity` Açığı:** `gravity = (sonBölümSaati + 2)^1.2` yüzünden viral olan `COMPLETED` seriler eziliyor; son 24 saatte `0` görüntülenme alan 3 seri sadece bölüm yaşı yeni diye Top-10'da kalıyordu.
3. **24 Saatlik Gecikme & `m1d` Bug'ı:** Sabah patlayan seri gece 00:00'a kadar trende giremiyor; `m1d` tarih penceresi cron saatinde 0 satır döndüğü için momentum çoğunlukla `1.0` sabitleniyordu.
4. **Tek-Kare Bölüm Spam'ı (`bingeRate`):** 10 adet tek-karelik kısa bölüm 10× binge alırken, 60 panellik tek bir dikey webtoon bölümü 1× kalıyordu.
5. **Troll Rapor Saldırısı:** `reportPenalty = 10` reddedilmiş (`REJECTED`) veya bekleyen (`PENDING`) raporları bile final skordan düşerek `#1` sıradaki seriyi tek sahte raporla `0.0000` yapabiliyordu.
6. **Statik Katsayılar:** Platform trafiği büyüdükçe elle ayar gerektiriyordu.

---

## 2. Mimari Akış

```mermaid
flowchart LR
    EV["Son 30 Gün Olayları<br/>(Bot-Filtreli View + Telemetry<br/>+ Bookmark + Like + Comment)"] --> L1["Katman 1 & 3<br/>Format-Adil EAU + 1/k√k<br/>+ 48s Aktör Entropisi<br/>+ Hawkes Üstel Sönümleme"]
    L1 --> L2["Katman 2<br/>Diurnal Normalize +<br/>Poisson-Gamma Burst Z-Score"]
    EV --> L4["Katman 4<br/>Empirical Bayes Retention<br/>+ Bounce Freni + Wilson %95 LB<br/>+ Sadece APPROVED Rapor"]
    L1 & L2 & L4 --> L5["Katman 5<br/>Robust Z-Score (Median+MAD)<br/>+ 4D Online LinUCB Bandit"]
    L5 --> L6["Katman 6<br/>Zirve Yorgunluğu + Histerezis<br/>+ Yumuşak Çeşitlilik"]
    L6 --> L7["Katman 7<br/>TrendingSeries (PG) + Redis<br/>+ 'Neden Trend?' Rozetleri"]
    L7 -->|GET /series/home| FE["Frontend (SeriesFeed.tsx)"]
    FE -->|POST /series/trending/click (+0.35)<br/>& Bölüm Tamamlama (+1.0)| IMP[("TrendingImpression")]
    IMP -->|Sonraki 15dk Çalışmada Öğrenir| L5
```

### İlgili Kaynak Dosyaları
- Çekirdek kütüphane (`0 I/O`): [`crates/trend-engine/src/`](../crates/trend-engine/src/)
  - [`attention.rs`](../crates/trend-engine/src/attention.rs), [`burst.rs`](../crates/trend-engine/src/burst.rs), [`quality.rs`](../crates/trend-engine/src/quality.rs), [`bandit.rs`](../crates/trend-engine/src/bandit.rs), [`slate.rs`](../crates/trend-engine/src/slate.rs), [`scorer.rs`](../crates/trend-engine/src/scorer.rs)
- Worker entegrasyonu: [`crates/worker/src/trend_db.rs`](../crates/worker/src/trend_db.rs), [`crates/worker/src/trend_runner.rs`](../crates/worker/src/trend_runner.rs), [`crates/worker/src/http.rs`](../crates/worker/src/http.rs)
- Offline benchmark örneği: [`crates/trend-engine/examples/bench_json.rs`](../crates/trend-engine/examples/bench_json.rs)

---

## 3. 7 Katmanlı Matematiksel Motor (`crates/trend-engine`)

### Katman 1 — Anti-Bot, Format-Adil Dikkat (`EAU`) & Brigading Kalkanı (`attention.rs`)
1. **Bot & Görünürlük Filtresi (`trend_db.rs`):**
   - Anonim `View` kayıtlarında `2a03:2880:%`, `66.249.%`, `2001:4860:4801:%`, `157.55.%`, `40.77.%` önekleri dışlanır.
   - Yalnızca `verified = true, unlisted = false, deletedAt IS NULL, chapters > 0, status != CANCELLED` seriler puanlanır.
2. **Format-Adil Panel Çarpanı:**
   $$F_{\text{format}} = \text{clamp}\left(\left(\frac{\text{avg\_images} \times \text{estimated\_panels\_per\_image}}{18.0}\right)^{0.35},\ 0.35,\ 1.65\right)$$
   Tek-kare mini bölüm `~0.38×`, referans 18 panellik bölüm `1.0×`, yoğun 60 panellik webtoon bölümü `~1.55×` katsayı alır.
3. **Temel Etkileşim Ağırlıkları (EAU):**
   - `ReadCompleted`: `1.45 × F_format × dwellBonus` · `ReadPartial`: `0.70 × F_format × scrollRatio` · `ReadView`: `0.85 × F_format`
   - `Bookmark`: `2.60` · `Comment`: `2.10` · `Like`: `1.50` · `EarlyBounce` & `Dislike`: `0.0`
4. **Tekil Aktör Spam Freni (`1 / k√k` + 48s Shannon Aktör Entropisi):**
   - Aynı aktörün aynı serideki tekrar eden olayları üst limitle (okuma maks 4, yorum maks 3, yer imi maks 1) ve $1 / (k\sqrt{k})$ azalan getiriyle sayılır.
   - Son 48 saatlik etkileşimlerin **Shannon Aktör Entropisi ($H \in [0, 1]$)** hesaplanır (`1 aktör → 0.40×`, `2 aktör → 0.60..0.80×`, `3+ eşit dağılımlı aktör → 0.70..1.0×`).

### Katman 2 — Diurnal Normalize Poisson-Gamma Patlama Z-Skoru (`burst.rs`)
- Günün saati farkı (gece 04:00 vs akşam 21:00) platform toplam 6s/14g oranı (`platform_ratio ∈ [0.5, 2.0]`) ile düzeltilir.
- 3 ufuklu EMA hızı ($6\text{s}, 36\text{s}, 14\text{g}$) karşılaştırılır:
  $$Z_{\text{burst}}(s) = \frac{\text{observed\_daily} - \text{expected\_daily}}{\sqrt{\text{expected\_daily} + 0.12 \cdot \text{expected\_daily}^2 + \kappa}}$$
- Katalog medyanından gelen prior $\kappa \ge 1.5$ küçük örneklem gürültüsünü (1→3 okur) bastırır.
- **Tek Aktör Kısıtı:** `unique_actors_24h <= 1` ise pozitif `burst_z` **`0.0`**'a sabitlenir (`2` aktörde `0.45×`).
- **Tekil Okur Büyümesi:** $\text{actorGrowth} = \ln\left(\frac{U_{7d} + 3}{U_{\text{prev7d}} + 3}\right) + 0.35 \cdot \ln(1 + U_{24h})$.

### Katman 3 — Hawkes Olay Bazlı Sönümleme (`attention.rs`)
- Her tekil etkileşim kendi yaşıyla üstel olarak söner:
  $$H(s, t) = \sum_{e \in \mathcal{E}_s} \text{EAU}(e) \cdot 2^{-\frac{t - t_e}{18\text{ saat}}}$$
- Eski tamamlanmış seriler bugün viral olursa `0 saat` yaşlı etkileşimlerle anında zirveye çıkabilir; kimsenin okumadığı boş duyuru bölümleri sıfır avantaj alır.

### Katman 4 — Clickbait Kalkanı & Wilson Güven Alt Sınırı (`quality.rs`)
- **Empirical Bayes Retention** (`Ch1 → Ch2/Ch5`), **Early Bounce Freni** (`1 - earlyBounceRate`), **7g Yer İmi Dönüşümü** ve **Wilson %95 Beğeni Alt Sınırı** birleştirilir:
  $$\text{stickiness} = 0.40 \cdot \text{retention} + 0.25 \cdot (1 - \text{bounce}) + 0.20 \cdot \text{bmConv} + 0.15 \cdot \text{wilsonLikeLB}$$
- **Moderasyon:** Yalnızca **`APPROVED`** raporlar yumuşak ceza uygular (`0.75^n`, taban `0.15`); `PENDING` ve `REJECTED` raporlar sıfır etki yapar.

### Katman 5 — Robust Z-Score (Median + MAD) & 4D Online LinUCB (`bandit.rs`)
- 4 özellik katalog içi `Median + max(1.4826 * MAD, 0.85 * σ)` ve $T = 1.85$ sigmoid ile ölçekten bağımsız `[0, 1]` aralığına çekilir.
- Başlangıç ağırlıkları: `[verifiedHeat: 0.34, burstZScore: 0.32, stickiness: 0.20, actorGrowth: 0.14]`.
- `TrendingImpression` tablosundaki ana sayfa tıklamaları (`+0.35`), bölüm tamamlamaları (`+1.0`) ve 48s+ tıklanmamalar (`-0.05`) `>= 20` örneğe ulaştığında 4×4 Gauss-Jordan **Online LinUCB** ağırlıkları otomatik öğrenip `RecommendationBanditState (segment="trending")` satırına yazar.

### Katman 6 & 7 — Zirve Yorgunluğu, Histerezis, Çeşitlilik & Rozetler (`slate.rs`)
- **Zirve Yorgunluğu:** 48 saatten uzun süredir kesintisiz Top-3'te kalan seri (`burst_z < 3.5`) yumuşak doygunluk çarpanı (`0.72..1.0`) alarak yeni yükselenlere yer açar.
- **EMA Histerezis:** `0.75 × yeni + 0.25 × önceki` — 15 dakikalık yenilemelerde sıra titremesini önler.
- **Yumuşak Çeşitlilik:** Top-5 içinde aynı yaratıcının 3+ serisi (`0.82×`), Top-10 içinde 4+ aynı tür (`0.92×`).
- **Açıklanabilir Rozetler:** `RISING_FAST` (Hızlı Yükseliş), `CLIMBING` (`↑ N Sıra`), `FRESH_CHAPTER` (Taze Bölüm), `HIGH_RETENTION` (Yüksek Tutma), `HOT` (Gündemde).

---

## 4. Production Backup Benchmark Özeti (`2026-12-29`)

Gerçek production yedeği üzerinde birebir çalıştırılan kıyaslama:

| Stres Testi / Metrik | Eski `trending.ts` | Yeni `crates/trend-engine` |
| :--- | :--- | :--- |
| **Son 24s'te `0` view alan serilerin Top-10 payı** | 3 seri (#3, #8, #10) | **0 seri** |
| **Meta Bot Saldırısı** (`+400` `2a03:2880::` view) | `#49 → #17` (32 sıra zıplama) | **`#26 → #26`** (`0` etki) |
| **90g Viral `COMPLETED` Seri** (`+55` okur, `+15` yer imi / 5s) | `#4` (gravity eziyor) | **`#1`** (`90.52`, `+12σ`, *Hızlı Yükseliş*) |
| **Troll Rapor Saldırısı** (`+2` `PENDING`/`REJECTED`) | **`#1 → #72`** (`0.0000` sıfırlandı!) | **`#1 → #1`** (sıfır zarar) |
| **Tek Kişilik Spam** (1 kişi 2s'de `40` view) | `bingeRate = 40x` ile şişti | `burst_z = 0.0` + `1/k√k` + 48s entropi ile bloklandı |
