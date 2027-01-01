#![allow(dead_code)]

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeriesProfileRequestedPayload {
    pub series_id: i32,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserRecommendRequestedPayload {
    pub user_id: i32,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub force_llm: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DomainEventEnvelope<T> {
    pub event_id: String,
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(rename = "type")]
    pub event_type: String,
    pub occurred_at: String,
    pub payload: T,
}

fn default_schema_version() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TasteDnaAxes {
    pub darkness: i32,
    pub humor: i32,
    pub romance: i32,
    pub action: i32,
    pub emotional: i32,
}

impl Default for TasteDnaAxes {
    fn default() -> Self {
        Self {
            darkness: 50,
            humor: 50,
            romance: 50,
            action: 50,
            emotional: 50,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoredRecommendationItem {
    pub series_id: i32,
    pub score: f64,
    pub match_pct: i32,
    pub is_wildcard: bool,
    pub reason_text: String,
    pub matched_tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserSnapshotCachePayload {
    pub status: String,
    pub reader_archetype: String,
    pub personal_feedback_text: String,
    pub discovery_tip: String,
    pub taste_dna_axes: TasteDnaAxes,
    pub items: Vec<StoredRecommendationItem>,
    pub model_used: String,
    pub generated_at: String,
    pub expires_at: String,
}

#[derive(Debug, Clone)]
pub struct SeriesMetadata {
    pub id: i32,
    pub slug: String,
    pub title: String,
    pub synopsis: Option<String>,
    pub genres: Vec<String>,
    pub status: String,
    pub author_id: i32,
    pub effective_creator_ids: Vec<i32>,
    pub cover_url: Option<String>,
    pub banner_url: Option<String>,
    pub chapters_count: i64,
    pub total_images_count: i32,
    pub avg_images_per_chapter: f64,
    pub latest_chapter_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
pub struct SeriesAiProfileData {
    pub series_id: i32,
    pub content_hash: String,
    pub sampled_chapters_count: i32,
    pub visual_format: String,
    pub estimated_panels_per_image: f64,
    pub avg_images_per_chapter: f64,
    pub total_images_count: i32,
    pub tropes: Vec<String>,
    pub moods: Vec<String>,
    pub art_style: String,
    pub pacing: String,
    pub protagonist_type: String,
    pub maturity_level: String,
    pub darkness_score: i32,
    pub humor_score: i32,
    pub romance_score: i32,
    pub action_score: i32,
    pub emotional_score: i32,
    pub spoiler_free_summary: String,
    pub embedding: Vec<f64>,
    pub model_version: String,
}

#[derive(Debug, Clone)]
pub struct CatalogSeriesEntry {
    pub meta: SeriesMetadata,
    pub profile: SeriesAiProfileData,
    pub retention_rate: f64,
    pub bookmark_ratio: f64,
    pub like_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct UserSignal {
    pub series_id: i32,
    pub weight: f64,
    pub age_days: f64,
    pub is_negative: bool,
}

#[derive(Debug, Clone)]
pub struct UserSeriesReadSummary {
    pub series_id: i32,
    pub completed_chapters: i32,
    pub total_dwell_seconds: i32,
    pub early_bounce_chapters: i32,
    pub latest_age_days: f64,
}

#[derive(Debug, Clone, Default)]
pub struct UserPreferencesRow {
    pub preferred_moods: Vec<String>,
    pub preferred_tropes: Vec<String>,
    pub preferred_art_styles: Vec<String>,
    pub avoided_genres: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct UserSignalBundle {
    pub user_id: i32,
    pub signals: Vec<UserSignal>,
    pub read_summaries: Vec<UserSeriesReadSummary>,
    pub read_series_ids: Vec<i32>,
    pub dismissed_series_ids: Vec<i32>,
    pub preferences: Option<UserPreferencesRow>,
}

/// Precomputed item-to-item reader co-occurrence cosine similarities: seriesId -> [(otherSeriesId, sim)]
pub type CoReadershipMap = HashMap<i32, Vec<(i32, f64)>>;
