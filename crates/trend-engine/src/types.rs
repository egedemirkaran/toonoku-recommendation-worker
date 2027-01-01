use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

pub const TREND_DIM: usize = 4;
pub const DEFAULT_TREND_WEIGHTS: [f64; TREND_DIM] = [0.34, 0.32, 0.20, 0.14];
pub const TREND_FEATURE_NAMES: [&str; TREND_DIM] = [
    "verifiedHeat",
    "burstZScore",
    "stickiness",
    "actorGrowth",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TrendEventKind {
    ReadCompleted,
    ReadPartial,
    ReadView,
    EarlyBounce,
    Bookmark,
    Like,
    Dislike,
    Comment,
}

/// A single bot-filtered interaction event over the trailing 30-day window.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendActorEvent {
    pub series_id: i32,
    /// Stable unique actor identifier ("u:42" for logged-in user, "ip:..." for hashed anonymous subnet)
    pub actor_key: String,
    pub kind: TrendEventKind,
    /// Hours elapsed since the event occurred (>= 0.0)
    pub age_hours: f64,
    /// Dwell time in seconds (for telemetry reads; 0 for legacy views/bookmarks/likes)
    #[serde(default)]
    pub dwell_seconds: i32,
    /// Scroll depth 0..100 (for telemetry reads)
    #[serde(default)]
    pub max_scroll_pct: i32,
}

/// Per-series metadata, format metrics, quality counters, and historical trend state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendSeriesInput {
    pub series_id: i32,
    pub slug: String,
    pub title: String,
    pub status: String,
    pub genres: Vec<String>,
    pub effective_creator_ids: Vec<i32>,
    pub chapters_count: i64,
    pub avg_images_per_chapter: f64,
    pub estimated_panels_per_image: f64,
    pub ch1_readers: f64,
    pub target_readers: f64,
    /// Count of APPROVED moderation reports only (never PENDING or REJECTED)
    pub approved_reports_count: i64,
    pub latest_chapter_age_hours: Option<f64>,
    pub previous_rank: Option<i32>,
    pub previous_score: Option<f64>,
    /// Consecutive hours this series has occupied Top-3 in recent snapshots
    #[serde(default)]
    pub consecutive_top3_hours: f64,
}

/// Historical homepage Trending impression reward used for online 4-dim LinUCB learning.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendBanditObservation {
    pub features: [f64; TREND_DIM],
    pub reward: f64,
}

/// Online 4-dim LinUCB state for self-calibrating Trending weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendBanditState {
    pub segment: String,
    pub sample_count: i32,
    pub positive_count: i32,
    pub negative_count: i32,
    pub learned_weights: [f64; TREND_DIM],
    pub matrix_a: [[f64; TREND_DIM]; TREND_DIM],
    pub vector_b: [f64; TREND_DIM],
    pub alpha: f64,
    pub avg_reward: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendReasonBadge {
    pub kind: String,
    pub label: String,
    pub metric: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendRankedItem {
    pub series_id: i32,
    pub slug: String,
    pub title: String,
    pub status: String,
    pub rank: i32,
    pub previous_rank: Option<i32>,
    pub rank_delta: Option<i32>,
    pub score: f64,
    pub raw_score: f64,
    pub badge: TrendReasonBadge,
    pub feature_vector: [f64; TREND_DIM],
    pub ucb_bonus: f64,
    pub verified_heat: f64,
    pub burst_z: f64,
    pub stickiness: f64,
    pub actor_growth: f64,
    pub unique_actors_24h: usize,
    pub unique_actors_7d: usize,
    pub actor_entropy: f64,
    pub early_bounce_rate: f64,
    pub wilson_like_lb: f64,
    pub retention_rate: f64,
    pub saturation_mult: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrendEngineOutput {
    pub computed_at: DateTime<Utc>,
    pub engine_version: String,
    pub active_weights: [f64; TREND_DIM],
    pub feature_names: Vec<String>,
    pub bandit_state: TrendBanditState,
    pub total_series_evaluated: usize,
    pub total_events_processed: usize,
    pub rankings: Vec<TrendRankedItem>,
}
