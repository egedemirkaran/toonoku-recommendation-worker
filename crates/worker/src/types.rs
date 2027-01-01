#![allow(dead_code)]

pub use recsys_engine::{
    BanditModelState, BanditRewardObservation, BipartiteEdge, BipartiteGraph, CatalogSeriesEntry,
    SeriesAiProfileData, SeriesMetadata, StoredRecommendationItem, TasteDnaAxes,
    UserPreferencesRow, UserSeriesReadSummary, UserSignal, UserSignalBundle, UserSimulationDebug,
    BANDIT_DIM,
};
use serde::{Deserialize, Serialize};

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
