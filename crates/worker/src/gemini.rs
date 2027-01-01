use crate::budget::BudgetTracker;
use crate::types::{CatalogSeriesEntry, StoredRecommendationItem, TasteDnaAxes};
use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};
use tracing::warn;

const GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";
pub const EMBEDDING_DIM: usize = 768;
pub const MAX_GEMINI_IMAGES: usize = 30;
const RETRY_BACKOFF_MS: [u64; 2] = [1500, 3500];

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiSeriesAnalysis {
    #[serde(default = "default_visual_format")]
    pub visual_format: String,
    #[serde(default = "default_panels_per_image")]
    pub estimated_panels_per_image: f64,
    #[serde(default)]
    pub tropes: Vec<String>,
    #[serde(default)]
    pub moods: Vec<String>,
    #[serde(default = "default_art_style")]
    pub art_style: String,
    #[serde(default = "default_pacing")]
    pub pacing: String,
    #[serde(default = "default_protagonist")]
    pub protagonist_type: String,
    #[serde(default = "default_maturity")]
    pub maturity_level: String,
    #[serde(default = "default_axis")]
    pub darkness_score: i32,
    #[serde(default = "default_axis")]
    pub humor_score: i32,
    #[serde(default = "default_axis")]
    pub romance_score: i32,
    #[serde(default = "default_axis")]
    pub action_score: i32,
    #[serde(default = "default_axis")]
    pub emotional_score: i32,
    #[serde(default)]
    pub spoiler_free_summary: String,
}

fn default_visual_format() -> String {
    "MIXED".to_string()
}
fn default_panels_per_image() -> f64 {
    2.5
}
fn default_art_style() -> String {
    "Modern Webtoon".to_string()
}
fn default_pacing() -> String {
    "Dengeli".to_string()
}
fn default_protagonist() -> String {
    "Gelişen Kahraman".to_string()
}
fn default_maturity() -> String {
    "Genel".to_string()
}
fn default_axis() -> i32 {
    50
}

pub fn normalize_visual_format(raw: &str) -> String {
    match raw.trim().to_uppercase().as_str() {
        "PAGE_BY_PAGE_COMIC" => "PAGE_BY_PAGE_COMIC".to_string(),
        "VERTICAL_WEBTOON" => "VERTICAL_WEBTOON".to_string(),
        "SINGLE_PANEL_MINI" => "SINGLE_PANEL_MINI".to_string(),
        _ => "MIXED".to_string(),
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiPersonalFeedback {
    pub reader_archetype: String,
    pub personal_feedback_text: String,
    pub discovery_tip: String,
    #[serde(default)]
    pub reasons: Vec<GeminiSeriesReason>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiSeriesReason {
    pub series_id: i32,
    pub reason_text: String,
}

#[derive(Debug, Deserialize)]
struct GenerateContentResponse {
    candidates: Option<Vec<Candidate>>,
    #[serde(rename = "usageMetadata")]
    usage_metadata: Option<UsageMetadata>,
}

#[derive(Debug, Deserialize)]
struct Candidate {
    content: Option<CandidateContent>,
}

#[derive(Debug, Deserialize)]
struct CandidateContent {
    parts: Option<Vec<ContentPart>>,
}

#[derive(Debug, Deserialize)]
struct ContentPart {
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UsageMetadata {
    #[serde(rename = "promptTokenCount")]
    prompt_token_count: Option<u64>,
    #[serde(rename = "candidatesTokenCount")]
    candidates_token_count: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct EmbedContentResponse {
    embedding: Option<EmbedValues>,
}

#[derive(Debug, Deserialize)]
struct EmbedValues {
    values: Vec<f64>,
}

#[derive(Clone)]
pub struct GeminiClient {
    http: Client,
    api_key: Option<SecretString>,
    model: String,
    embedding_model: String,
    budget: BudgetTracker,
}

impl GeminiClient {
    pub fn new(
        http: Client,
        api_key: Option<SecretString>,
        model: String,
        embedding_model: String,
        budget: BudgetTracker,
    ) -> Self {
        Self {
            http,
            api_key,
            model,
            embedding_model,
            budget,
        }
    }

    pub fn is_configured(&self) -> bool {
        self.api_key.is_some()
    }

    pub fn model_name(&self) -> &str {
        &self.model
    }

    async fn post_json_with_retry(
        &self,
        url: &str,
        api_key: &SecretString,
        body: &Value,
        timeout: Duration,
        op_name: &str,
    ) -> Result<reqwest::Response> {
        let mut attempt = 0usize;
        loop {
            let started = Instant::now();
            let send_res = self
                .http
                .post(url)
                .header("x-goog-api-key", api_key.expose_secret())
                .timeout(timeout)
                .json(body)
                .send()
                .await;

            match send_res {
                Ok(resp) => {
                    let status = resp.status();
                    metrics::histogram!("ai_gemini_latency_ms")
                        .record(started.elapsed().as_millis() as f64);
                    if status.is_success() {
                        return Ok(resp);
                    }
                    let retryable = matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504);
                    let err_text = resp.text().await.unwrap_or_default();
                    if retryable && attempt < RETRY_BACKOFF_MS.len() {
                        let delay_ms = RETRY_BACKOFF_MS[attempt];
                        attempt += 1;
                        warn!(
                            op = op_name,
                            status = %status,
                            retry_in_ms = delay_ms,
                            "Transient Gemini HTTP error; retrying"
                        );
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        continue;
                    }
                    metrics::counter!("ai_gemini_errors_total").increment(1);
                    return Err(anyhow!(
                        "Gemini {op_name} HTTP {status}: {}",
                        err_text.chars().take(300).collect::<String>()
                    ));
                }
                Err(err) => {
                    if attempt < RETRY_BACKOFF_MS.len() {
                        let delay_ms = RETRY_BACKOFF_MS[attempt];
                        attempt += 1;
                        warn!(
                            op = op_name,
                            error = %err,
                            retry_in_ms = delay_ms,
                            "Transient Gemini transport error; retrying"
                        );
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        continue;
                    }
                    metrics::counter!("ai_gemini_errors_total").increment(1);
                    return Err(anyhow!("Gemini {op_name} request failed: {err}"));
                }
            }
        }
    }

    pub async fn analyze_series(
        &self,
        title: &str,
        synopsis: &str,
        genres: &[String],
        chapter_titles: &[String],
        avg_images_per_chapter: f64,
        base64_jpegs: &[String],
    ) -> Result<Option<GeminiSeriesAnalysis>> {
        let Some(key) = &self.api_key else {
            return Ok(None);
        };
        if !self.budget.can_spend().await {
            warn!("Daily AI USD cap reached; skipping Gemini series vision analysis");
            return Ok(None);
        }

        let prompt = format!(
            "Sen Toonoku Türkçe webtoon ve manga platformunun baş editörüsün. Aşağıdaki seri bilgileri ve örnek sayfa/panelleri (en fazla 30 görsel) dikkatle analiz edip YALNIZCA geçerli bir JSON nesnesi döndür.\n\n\
            Seri: {title}\n\
            Türler: {}\n\
            Bölüm Başı Ortalama Görsel Sayısı: {:.1}\n\
            Özet: {synopsis}\n\
            Bölüm Başlıkları: {}\n\n\
            Önemli değerlendirme kuralları:\n\
            - DİL KURALI: tropes, moods, artStyle, protagonistType ve spoilerFreeSummary alanlarında KESİNLİKLE yalnızca saf Türkçe kullan; 'Amnesia', 'Found Family', 'Slice of Life', 'Dark Fantasy', 'Enemies to Lovers' gibi İngilizce terimler yazma (Türkçe karşılıklarını kullan: 'Hafıza Kaybı', 'Seçilmiş Aile', 'Günlük Yaşam', 'Karanlık Fantezi', 'Düşmandan Aşığa').\n\
            - Görsellerde +18 / +13 / Vahşet / Korku gibi içerik uyarısı görüyorsan maturityLevel alanını buna göre belirle.\n\
            - visualFormat: Tek bir görselde 3-6 panelli tam çizgi roman/manga sayfası varsa 'PAGE_BY_PAGE_COMIC', dikey kaydırmalı webtoon akışıysa 'VERTICAL_WEBTOON', her görsel gerçekten tek bir kare/eskiz/mini karikatürse 'SINGLE_PANEL_MINI', karma ise 'MIXED' seç.\n\
            - estimatedPanelsPerImage: Bir hikaye görselinde ortalama kaç panel/kare olduğunu 1.0 ile 10.0 arasında gerçekçi tahmin et (ör. 5 panelli çizgi roman sayfası için 4.5, tek kare için 1.0).\n\n\
            İstenen JSON şeması (tüm etiketler saf Türkçe ve kısa):\n\
            {{\n  \"visualFormat\": \"PAGE_BY_PAGE_COMIC | VERTICAL_WEBTOON | SINGLE_PANEL_MINI | MIXED\",\n  \"estimatedPanelsPerImage\": 3.0,\n  \"tropes\": [\"3-6 kısa Türkçe hikaye teması/trope (maks 40 karakter)\"],\n  \"moods\": [\"2-4 kısa Türkçe atmosfer etiketi (maks 30 karakter)\"],\n  \"artStyle\": \"kısa çizim tarzı tanımı (maks 80 karakter)\",\n  \"pacing\": \"Yavaş | Dengeli | Hızlı\",\n  \"protagonistType\": \"ana karakter arketipi (maks 60 karakter)\",\n  \"maturityLevel\": \"Genel | Genç (+13) | Yetişkin (+18)\",\n  \"darknessScore\": 0-100,\n  \"humorScore\": 0-100,\n  \"romanceScore\": 0-100,\n  \"actionScore\": 0-100,\n  \"emotionalScore\": 0-100,\n  \"spoilerFreeSummary\": \"2-3 cümlelik spoiler vermeyen, SEO ve öneri uyumlu Türkçe tanıtım özeti\"\n}}",
            genres.join(", "),
            avg_images_per_chapter,
            chapter_titles.join(" | ")
        );

        let mut parts = vec![json!({ "text": prompt })];
        for b64 in base64_jpegs.iter().take(MAX_GEMINI_IMAGES) {
            parts.push(json!({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": b64
                }
            }));
        }

        let url = format!("{}/{}:generateContent", GEMINI_API_BASE, self.model);
        let body = json!({
            "contents": [{ "role": "user", "parts": parts }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
                "maxOutputTokens": 1200
            }
        });

        let resp = self
            .post_json_with_retry(&url, key, &body, Duration::from_secs(60), "analyze_series")
            .await?;

        let parsed: GenerateContentResponse = resp
            .json()
            .await
            .context("Failed decoding Gemini generateContent JSON")?;

        if let Some(usage) = &parsed.usage_metadata {
            self.budget
                .record_flash_lite_usage(
                    usage.prompt_token_count.unwrap_or(0),
                    usage.candidates_token_count.unwrap_or(0),
                )
                .await;
        }

        let text = extract_candidate_text(&parsed)
            .ok_or_else(|| anyhow!("Gemini returned empty candidate text"))?;
        let cleaned = strip_markdown_fences(&text);
        let analysis: GeminiSeriesAnalysis =
            serde_json::from_str(cleaned).context("Failed parsing Gemini series JSON")?;

        Ok(Some(analysis))
    }

    pub async fn embed_text(&self, text: &str) -> Result<Option<Vec<f64>>> {
        let Some(key) = &self.api_key else {
            return Ok(None);
        };
        if !self.budget.can_spend().await {
            return Ok(None);
        }

        let url = format!("{}/{}:embedContent", GEMINI_API_BASE, self.embedding_model);
        let body = json!({
            "content": {
                "parts": [{ "text": text }]
            },
            "outputDimensionality": EMBEDDING_DIM
        });

        let resp = self
            .post_json_with_retry(&url, key, &body, Duration::from_secs(20), "embed_text")
            .await?;

        let approx_tokens = (text.len() / 4).max(1) as u64;
        self.budget.record_embedding_usage(approx_tokens).await;

        let parsed: EmbedContentResponse = resp
            .json()
            .await
            .context("Failed decoding Gemini embedContent response")?;
        Ok(parsed.embedding.map(|e| e.values))
    }

    pub async fn generate_personal_feedback(
        &self,
        taste_dna: &TasteDnaAxes,
        top_read_titles: &[String],
        dominant_genres: &[String],
        selected_items: &[StoredRecommendationItem],
        catalog_lookup: &std::collections::HashMap<i32, &CatalogSeriesEntry>,
    ) -> Result<Option<GeminiPersonalFeedback>> {
        let Some(key) = &self.api_key else {
            return Ok(None);
        };
        if !self.budget.can_spend().await {
            warn!("Daily AI USD cap reached; skipping Gemini personal feedback copy");
            return Ok(None);
        }

        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct CandidateBrief<'a> {
            series_id: i32,
            title: &'a str,
            status: &'a str,
            visual_format: &'a str,
            chapters_count: i64,
            is_wildcard: bool,
            match_pct: i32,
            tropes: &'a [String],
            moods: &'a [String],
            summary: &'a str,
        }

        let briefs: Vec<CandidateBrief<'_>> = selected_items
            .iter()
            .filter_map(|item| {
                let entry = catalog_lookup.get(&item.series_id)?;
                Some(CandidateBrief {
                    series_id: item.series_id,
                    title: &entry.meta.title,
                    status: &entry.meta.status,
                    visual_format: &entry.profile.visual_format,
                    chapters_count: entry.meta.chapters_count,
                    is_wildcard: item.is_wildcard,
                    match_pct: item.match_pct,
                    tropes: &entry.profile.tropes,
                    moods: &entry.profile.moods,
                    summary: &entry.profile.spoiler_free_summary,
                })
            })
            .collect();

        let context_json = serde_json::to_string(&json!({
            "tasteDnaAxes": taste_dna,
            "topReadSeries": top_read_titles,
            "dominantGenres": dominant_genres,
            "selectedRecommendations": briefs
        }))?;

        let prompt = format!(
            "Sen Toonoku'nun samimi, zeki ve spoiler vermeyen Türkçe okur danışmanısın.\n\
            Aşağıdaki kullanıcı okuma profili ve seçilmiş 6 öneri serisi için YALNIZCA geçerli JSON döndür:\n\
            - readerArchetype: 2-3 kelimelik akılda kalıcı Türkçe okur arketipi (ör. 'Karanlık Stratejist', 'Epik Dünya Gezgini')\n\
            - personalFeedbackText: 2-3 cümlelik sıcak, kişiselleştirilmiş Türkçe okuma analizi\n\
            - discoveryTip: 1 cümlelik kısa keşif önerisi\n\
            - reasons: her seriesId için 1-2 cümlelik (maks 160 karakter) kişiselleştirilmiş Türkçe neden cümlesi (isWildcard=true olan için 'konfor alanı dışı sürpriz' vurgusu yap; status='COMPLETED' ise tek oturuşta bitirilebilir olduğuna değinebilirsin)\n\n\
            Girdi JSON:\n{context_json}\n\n\
            Çıktı JSON şeması:\n\
            {{\"readerArchetype\":\"...\",\"personalFeedbackText\":\"...\",\"discoveryTip\":\"...\",\"reasons\":[{{\"seriesId\":1,\"reasonText\":\"...\"}}]}}"
        );

        let url = format!("{}/{}:generateContent", GEMINI_API_BASE, self.model);
        let body = json!({
            "contents": [{ "role": "user", "parts": [{ "text": prompt }] }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.45,
                "maxOutputTokens": 1400
            }
        });

        let resp = self
            .post_json_with_retry(
                &url,
                key,
                &body,
                Duration::from_secs(30),
                "personal_feedback",
            )
            .await?;

        let parsed: GenerateContentResponse = resp
            .json()
            .await
            .context("Failed decoding Gemini personal feedback JSON")?;

        if let Some(usage) = &parsed.usage_metadata {
            self.budget
                .record_flash_lite_usage(
                    usage.prompt_token_count.unwrap_or(0),
                    usage.candidates_token_count.unwrap_or(0),
                )
                .await;
        }

        let text = extract_candidate_text(&parsed)
            .ok_or_else(|| anyhow!("Gemini returned empty personal feedback text"))?;
        let cleaned = strip_markdown_fences(&text);
        let feedback: GeminiPersonalFeedback =
            serde_json::from_str(cleaned).context("Failed parsing Gemini feedback JSON")?;

        Ok(Some(feedback))
    }
}

pub fn deterministic_fallback_embedding(text: &str) -> Vec<f64> {
    let mut vec = vec![0.0_f64; EMBEDDING_DIM];
    for token in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
    {
        let digest = Sha256::digest(token.as_bytes());
        let idx = u16::from_be_bytes([digest[0], digest[1]]) as usize % EMBEDDING_DIM;
        let sign = if digest[2] % 2 == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign;
    }
    let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

fn extract_candidate_text(resp: &GenerateContentResponse) -> Option<String> {
    resp.candidates
        .as_ref()?
        .first()?
        .content
        .as_ref()?
        .parts
        .as_ref()?
        .iter()
        .find_map(|p| p.text.clone())
}

fn strip_markdown_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    let without_start = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    without_start
        .strip_suffix("```")
        .unwrap_or(without_start)
        .trim()
}
