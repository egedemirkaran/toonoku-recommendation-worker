use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const BANDIT_DIM: usize = 6;
pub const DEFAULT_PRIOR_WEIGHTS: [f64; BANDIT_DIM] = [0.42, 0.24, 0.14, 0.10, 0.05, 0.05];
pub const FEATURE_NAMES: [&str; BANDIT_DIM] = [
    "vecSim",
    "axisTrope",
    "pageRank",
    "bayesQuality",
    "creatorAffinity",
    "freshness",
];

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
    #[serde(default)]
    pub feature_vector: Vec<f64>,
    #[serde(default)]
    pub ucb_bonus: f64,
    #[serde(default)]
    pub cluster_id: Option<usize>,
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
    pub ch1_readers: f64,
    pub target_readers: f64,
    pub bookmark_count: f64,
    pub chapter_like_count: f64,
}

#[derive(Debug, Clone)]
pub struct UserSignal {
    pub series_id: i32,
    pub weight: f64,
    pub age_hours: f64,
    pub is_negative: bool,
}

#[derive(Debug, Clone)]
pub struct UserSeriesReadSummary {
    pub series_id: i32,
    pub completed_chapters: i32,
    pub partial_engaged_chapters: i32,
    pub total_dwell_seconds: i32,
    pub early_bounce_chapters: i32,
    pub binge_chapters_2h: i32,
    pub latest_age_hours: f64,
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
    /// Count of unclicked recent impressions (last 14d) per series for Impression Fatigue rotation
    pub unclicked_impressions: HashMap<i32, u32>,
    pub preferences: Option<UserPreferencesRow>,
}

/// Edge in the global User <-> Series bipartite interaction graph
#[derive(Debug, Clone)]
pub struct BipartiteEdge {
    pub user_id: i32,
    pub series_id: i32,
    pub weight: f64,
}

/// Pre-built bipartite graph adjacency representation stored in RAM cache
#[derive(Debug, Clone, Default)]
pub struct BipartiteGraph {
    pub user_to_series: HashMap<i32, Vec<(i32, f64)>>,
    pub series_to_users: HashMap<i32, Vec<(i32, f64)>>,
}

/// A single rewarded historical impression used for online LinUCB fitting
#[derive(Debug, Clone)]
pub struct BanditRewardObservation {
    pub segment: String,
    pub features: [f64; BANDIT_DIM],
    pub reward: f64,
}

/// Persisted LinUCB state per segment ("new_reader" | "veteran_reader" | "global")
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BanditModelState {
    pub segment: String,
    pub sample_count: i32,
    pub positive_count: i32,
    pub negative_count: i32,
    pub learned_weights: [f64; BANDIT_DIM],
    pub matrix_a: [[f64; BANDIT_DIM]; BANDIT_DIM],
    pub vector_b: [f64; BANDIT_DIM],
    pub alpha: f64,
    pub avg_reward: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterDebugInfo {
    pub cluster_id: usize,
    pub share_pct: i32,
    pub label: String,
    pub member_series_ids: Vec<i32>,
    pub member_titles: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateDebugBreakdown {
    pub series_id: i32,
    pub slug: String,
    pub title: String,
    pub status: String,
    pub selection_state: String,
    pub exclusion_reason: Option<String>,
    pub vec_sim: f64,
    pub axis_trope: f64,
    pub page_rank: f64,
    pub bayes_quality: f64,
    pub creator_affinity: f64,
    pub freshness: f64,
    pub raw_linear_score: f64,
    pub ucb_bonus: f64,
    pub fatigue_multiplier: f64,
    pub final_score: f64,
    pub match_pct: i32,
    pub closest_cluster_id: Option<usize>,
    pub matched_tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserSimulationDebug {
    pub user_id: i32,
    pub segment: String,
    pub genre_entropy: f64,
    pub dynamic_mmr_lambda: f64,
    pub personal_half_life_days: f64,
    pub has_session_intent: bool,
    pub active_weights: [f64; BANDIT_DIM],
    pub feature_names: Vec<String>,
    pub taste_dna_axes: TasteDnaAxes,
    pub clusters: Vec<ClusterDebugInfo>,
    pub selected_series_ids: Vec<i32>,
    pub candidates: Vec<CandidateDebugBreakdown>,
}
