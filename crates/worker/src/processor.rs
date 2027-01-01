use crate::db::{self, MAX_SAMPLED_IMAGES};
use crate::gemini::{deterministic_fallback_embedding, normalize_visual_format, GeminiClient};
use crate::image_prep::download_and_prepare_tiles;
use crate::telemetry::RuntimeTelemetry;
use crate::types::{
    BanditModelState, BipartiteGraph, CatalogSeriesEntry, SeriesAiProfileData,
    UserSimulationDebug, UserSnapshotCachePayload,
};
use anyhow::Result;
use chrono::{Duration, Utc};
use futures_util::stream::{self, StreamExt};
use recsys_engine::{fit_linucb_segment, genre_to_turkish, score_and_explain};
use redis::aio::ConnectionManager;
use redis::AsyncCommands;
use reqwest::Client;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;
use tracing::{info, warn};

const REDIS_USER_REC_PREFIX: &str = "ai:rec:user:";
const REDIS_USER_REC_TTL_SECONDS: u64 = 24 * 3600;
pub const CATALOG_CACHE_TTL_SECONDS: u64 = 60;
const IMAGE_DOWNLOAD_CONCURRENCY: usize = 6;
const BANDIT_SEGMENTS: [&str; 3] = ["global", "new_reader", "veteran_reader"];

struct CachedEngineContext {
    catalog: Arc<Vec<CatalogSeriesEntry>>,
    bipartite_graph: Arc<BipartiteGraph>,
    bandit_models: Arc<HashMap<String, BanditModelState>>,
    fetched_at: Instant,
}

#[derive(Clone)]
pub struct RecommendationProcessor {
    pool: PgPool,
    redis: ConnectionManager,
    http: Client,
    gemini: GeminiClient,
    telemetry: Arc<RuntimeTelemetry>,
    engine_cache: Arc<RwLock<Option<CachedEngineContext>>>,
}

impl RecommendationProcessor {
    pub fn new(
        pool: PgPool,
        redis: ConnectionManager,
        http: Client,
        gemini: GeminiClient,
        telemetry: Arc<RuntimeTelemetry>,
    ) -> Self {
        Self {
            pool,
            redis,
            http,
            gemini,
            telemetry,
            engine_cache: Arc::new(RwLock::new(None)),
        }
    }

    pub fn telemetry(&self) -> &Arc<RuntimeTelemetry> {
        &self.telemetry
    }

    async fn get_cached_engine_context(
        &self,
    ) -> Result<(
        Arc<Vec<CatalogSeriesEntry>>,
        Arc<BipartiteGraph>,
        Arc<HashMap<String, BanditModelState>>,
    )> {
        {
            let guard = self.engine_cache.read().await;
            if let Some(cached) = guard.as_ref() {
                if cached.fetched_at.elapsed().as_secs() < CATALOG_CACHE_TTL_SECONDS {
                    return Ok((
                        cached.catalog.clone(),
                        cached.bipartite_graph.clone(),
                        cached.bandit_models.clone(),
                    ));
                }
            }
        }

        let (catalog, bipartite_graph, observations) = tokio::try_join!(
            db::fetch_profiled_catalog(&self.pool),
            db::fetch_bipartite_graph(&self.pool),
            db::fetch_bandit_reward_observations(&self.pool)
        )?;

        // Fit online Contextual LinUCB bandit models per segment & persist snapshot to Postgres
        let mut bandit_models: HashMap<String, BanditModelState> = HashMap::new();
        for seg in BANDIT_SEGMENTS {
            let state = fit_linucb_segment(seg, &observations);
            db::upsert_bandit_model_state(&self.pool, &state).await;
            bandit_models.insert(seg.to_string(), state);
        }

        let catalog_arc = Arc::new(catalog);
        let graph_arc = Arc::new(bipartite_graph);
        let bandit_arc = Arc::new(bandit_models);

        self.telemetry
            .update_catalog_cache(catalog_arc.len(), graph_arc.series_to_users.len());

        let mut guard = self.engine_cache.write().await;
        *guard = Some(CachedEngineContext {
            catalog: catalog_arc.clone(),
            bipartite_graph: graph_arc.clone(),
            bandit_models: bandit_arc.clone(),
            fetched_at: Instant::now(),
        });
        Ok((catalog_arc, graph_arc, bandit_arc))
    }

    async fn invalidate_catalog_cache(&self) {
        let mut guard = self.engine_cache.write().await;
        *guard = None;
        self.telemetry.clear_catalog_cache();
    }

    /// Live read-only simulation of all 7 scoring layers for the Admin Score & Bandit Simulator UI.
    /// Zero LLM calls ($0), zero DB writes to user snapshot.
    pub async fn simulate_user(&self, user_id: i32) -> Result<Option<UserSimulationDebug>> {
        let (catalog, bipartite_graph, bandit_models) = self.get_cached_engine_context().await?;
        if catalog.is_empty() {
            return Ok(None);
        }
        let bundle = db::fetch_user_signals(&self.pool, user_id).await?;
        let res = score_and_explain(&bundle, &catalog, &bipartite_graph, &bandit_models);
        Ok(Some(res.debug))
    }

    /// Returns currently active LinUCB bandit states across all segments.
    pub async fn get_bandit_states(&self) -> Result<Vec<BanditModelState>> {
        let (_, _, bandit_models) = self.get_cached_engine_context().await?;
        let mut states: Vec<BanditModelState> = BANDIT_SEGMENTS
            .iter()
            .filter_map(|seg| bandit_models.get(*seg).cloned())
            .collect();
        if states.is_empty() {
            states = bandit_models.values().cloned().collect();
        }
        Ok(states)
    }

    pub async fn process_series_profile(&self, series_id: i32, force: bool) -> Result<bool> {
        let started = Instant::now();
        self.telemetry.inc_series_in_flight();
        let res = self
            .process_series_profile_inner(series_id, force, started)
            .await;
        self.telemetry.dec_series_in_flight();
        if let Err(err) = &res {
            self.telemetry.record_series_event(
                series_id,
                "error",
                started.elapsed().as_millis() as u64,
                self.gemini.model_name(),
                0,
                format!("{err:#}"),
            );
        }
        res
    }

    async fn process_series_profile_inner(
        &self,
        series_id: i32,
        force: bool,
        started: Instant,
    ) -> Result<bool> {
        let Some(sample) = db::fetch_series_for_profiling(&self.pool, series_id).await? else {
            info!(series_id, "Series not verified/visible; skipping AI profile");
            self.telemetry.record_series_event(
                series_id,
                "skipped",
                started.elapsed().as_millis() as u64,
                "-",
                0,
                "unverified_or_hidden",
            );
            return Ok(false);
        };

        let content_hash = compute_series_content_hash(
            &sample.meta.title,
            sample.meta.synopsis.as_deref().unwrap_or(""),
            &sample.meta.genres,
            &sample.sampled_image_urls,
            sample.meta.chapters_count,
        );

        if !force {
            if let Some((existing_hash, existing_sampled, existing_model)) =
                db::fetch_existing_profile_hash(&self.pool, series_id).await?
            {
                let needs_upgrade_from_fallback =
                    self.gemini.is_configured() && existing_model == "metadata-fallback";
                let is_incremental_milestone = sample.meta.chapters_count <= 5
                    || (sample.meta.chapters_count <= 20 && sample.meta.chapters_count % 5 == 0)
                    || (sample.meta.chapters_count > 20 && sample.meta.chapters_count % 15 == 0);
                if !needs_upgrade_from_fallback
                    && (existing_hash == content_hash
                        || (!is_incremental_milestone && existing_sampled >= 1))
                {
                    info!(series_id, "Series profile unchanged; skipping AI call ($0)");
                    metrics::counter!("ai_series_profile_skipped_total").increment(1);
                    self.telemetry.record_series_event(
                        series_id,
                        "skipped",
                        started.elapsed().as_millis() as u64,
                        &existing_model,
                        0,
                        "unchanged_hash",
                    );
                    return Ok(false);
                }
            }
        }

        let mut base64_jpegs: Vec<String> = Vec::new();
        if self.gemini.is_configured() {
            let total_urls = sample.sampled_image_urls.len();
            let http = self.http.clone();
            let allow_extra_slice = total_urls < MAX_SAMPLED_IMAGES;
            let tasks: Vec<(usize, String, usize)> = sample
                .sampled_image_urls
                .iter()
                .enumerate()
                .map(|(idx, url)| {
                    let max_tiles = if idx == 0 {
                        1
                    } else if allow_extra_slice && total_urls <= 12 {
                        3
                    } else {
                        2
                    };
                    (idx, url.clone(), max_tiles)
                })
                .collect();

            let fetched: Vec<Result<Vec<String>>> = stream::iter(tasks)
                .map(|(_idx, url, max_tiles)| {
                    let client = http.clone();
                    async move { download_and_prepare_tiles(&client, &url, max_tiles).await }
                })
                .buffered(IMAGE_DOWNLOAD_CONCURRENCY)
                .collect()
                .await;

            for item in fetched {
                if base64_jpegs.len() >= MAX_SAMPLED_IMAGES {
                    break;
                }
                match item {
                    Ok(tiles) => {
                        let remaining = MAX_SAMPLED_IMAGES.saturating_sub(base64_jpegs.len());
                        base64_jpegs.extend(tiles.into_iter().take(remaining));
                    }
                    Err(err) => warn!(series_id, error = %err, "Failed sampling image"),
                }
            }
        }

        let synopsis = sample.meta.synopsis.as_deref().unwrap_or("");
        let gemini_analysis = self
            .gemini
            .analyze_series(
                &sample.meta.title,
                synopsis,
                &sample.meta.genres,
                &sample.chapter_titles,
                sample.meta.avg_images_per_chapter,
                &base64_jpegs,
            )
            .await?;

        let (
            visual_format,
            estimated_panels_per_image,
            tropes,
            moods,
            art_style,
            pacing,
            protagonist_type,
            maturity_level,
            darkness_score,
            humor_score,
            romance_score,
            action_score,
            emotional_score,
            spoiler_free_summary,
            model_version,
        ) = if let Some(a) = gemini_analysis {
            let panels = if a.estimated_panels_per_image.is_finite() {
                a.estimated_panels_per_image.clamp(1.0, 12.0)
            } else {
                2.5
            };
            (
                normalize_visual_format(&a.visual_format),
                panels,
                a.tropes,
                a.moods,
                a.art_style,
                a.pacing,
                a.protagonist_type,
                a.maturity_level,
                a.darkness_score.clamp(0, 100),
                a.humor_score.clamp(0, 100),
                a.romance_score.clamp(0, 100),
                a.action_score.clamp(0, 100),
                a.emotional_score.clamp(0, 100),
                a.spoiler_free_summary,
                self.gemini.model_name().to_string(),
            )
        } else {
            build_fallback_series_profile(&sample.meta.genres, synopsis)
        };

        let embed_source = format!(
            "{} | {} | {} | {} | {}",
            sample.meta.title,
            sample
                .meta
                .genres
                .iter()
                .map(|g| genre_to_turkish(g))
                .collect::<Vec<_>>()
                .join(", "),
            tropes.join(", "),
            moods.join(", "),
            spoiler_free_summary
        );

        let embedding = match self.gemini.embed_text(&embed_source).await {
            Ok(Some(vec)) if !vec.is_empty() => vec,
            Ok(_) => deterministic_fallback_embedding(&embed_source),
            Err(err) => {
                warn!(series_id, error = %err, "Gemini embedding failed; using deterministic fallback vector");
                deterministic_fallback_embedding(&embed_source)
            }
        };

        let profile = SeriesAiProfileData {
            series_id,
            content_hash,
            sampled_chapters_count: sample.sampled_chapters_count,
            visual_format: visual_format.clone(),
            estimated_panels_per_image,
            avg_images_per_chapter: sample.meta.avg_images_per_chapter,
            total_images_count: sample.meta.total_images_count,
            tropes,
            moods,
            art_style,
            pacing,
            protagonist_type,
            maturity_level,
            darkness_score,
            humor_score,
            romance_score,
            action_score,
            emotional_score,
            spoiler_free_summary,
            embedding,
            model_version: model_version.clone(),
        };

        db::upsert_series_ai_profile(&self.pool, &profile).await?;
        self.invalidate_catalog_cache().await;
        metrics::counter!("ai_series_profile_updated_total").increment(1);
        self.telemetry.record_series_event(
            series_id,
            "ok",
            started.elapsed().as_millis() as u64,
            &model_version,
            base64_jpegs.len(),
            format!(
                "{} ({:.1} panel/img)",
                visual_format, estimated_panels_per_image
            ),
        );
        info!(
            series_id,
            model = %profile.model_version,
            format = %profile.visual_format,
            tiles = base64_jpegs.len(),
            "SeriesAiProfile upserted"
        );
        Ok(true)
    }

    pub async fn process_user_recommendations(
        &self,
        user_id: i32,
    ) -> Result<Option<UserSnapshotCachePayload>> {
        let started = Instant::now();
        self.telemetry.inc_user_in_flight();
        let res = self
            .process_user_recommendations_inner(user_id, started)
            .await;
        self.telemetry.dec_user_in_flight();
        if let Err(err) = &res {
            self.telemetry.record_user_event(
                user_id,
                "error",
                started.elapsed().as_millis() as u64,
                "recsys-engine-v2",
                format!("{err:#}"),
            );
        }
        res
    }

    async fn process_user_recommendations_inner(
        &self,
        user_id: i32,
        started: Instant,
    ) -> Result<Option<UserSnapshotCachePayload>> {
        let (catalog, bipartite_graph, bandit_models) = self.get_cached_engine_context().await?;
        if catalog.is_empty() {
            warn!(
                user_id,
                "No profiled series in catalog yet; skipping recommendation compute"
            );
            return Ok(None);
        }

        let bundle = db::fetch_user_signals(&self.pool, user_id).await?;
        let math_res = score_and_explain(&bundle, &catalog, &bipartite_graph, &bandit_models);

        let items = math_res.items;
        let reader_archetype = math_res.fallback_archetype;
        let personal_feedback_text = math_res.fallback_feedback;
        let discovery_tip = math_res.fallback_tip;
        let model_used = "recsys-engine-v2".to_string();
        let status = "READY".to_string();

        let now = Utc::now();
        let expires_at = now + Duration::hours(24);

        db::upsert_user_snapshot(
            &self.pool,
            user_id,
            &status,
            &reader_archetype,
            &personal_feedback_text,
            &discovery_tip,
            &math_res.taste_dna_axes,
            &items,
            &model_used,
            now,
            expires_at,
        )
        .await?;

        let cache_payload = UserSnapshotCachePayload {
            status,
            reader_archetype: reader_archetype.clone(),
            personal_feedback_text,
            discovery_tip,
            taste_dna_axes: math_res.taste_dna_axes,
            items,
            model_used: model_used.clone(),
            generated_at: now.to_rfc3339(),
            expires_at: expires_at.to_rfc3339(),
        };

        if let Ok(serialized) = serde_json::to_string(&cache_payload) {
            let mut conn = self.redis.clone();
            let key = format!("{}{}", REDIS_USER_REC_PREFIX, user_id);
            let _: Result<(), _> = conn
                .set_ex(key, serialized, REDIS_USER_REC_TTL_SECONDS)
                .await;
        }

        metrics::counter!("ai_user_recommendations_computed_total").increment(1);
        self.telemetry.record_user_event(
            user_id,
            "ok",
            started.elapsed().as_millis() as u64,
            &model_used,
            format!(
                "{} · {} öneri · {} küme · λ={:.2}",
                reader_archetype,
                cache_payload.items.len(),
                math_res.debug.clusters.len(),
                math_res.debug.dynamic_mmr_lambda,
            ),
        );
        info!(
            user_id,
            segment = %math_res.segment,
            clusters = math_res.debug.clusters.len(),
            mmr_lambda = math_res.debug.dynamic_mmr_lambda,
            model = %cache_payload.model_used,
            items = cache_payload.items.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "UserRecommendationSnapshot updated"
        );
        Ok(Some(cache_payload))
    }

    pub async fn backfill_series(&self, force: bool) -> Result<(usize, usize)> {
        let ids = db::list_verified_series_ids(&self.pool, !force).await?;
        info!(
            count = ids.len(),
            force, "Starting series AI profile backfill"
        );
        let mut updated = 0usize;
        let mut failed = 0usize;

        for sid in ids {
            match self.process_series_profile(sid, force).await {
                Ok(true) => updated += 1,
                Ok(false) => {}
                Err(err) => {
                    failed += 1;
                    warn!(series_id = sid, error = %err, "Backfill failed for series");
                }
            }
        }
        Ok((updated, failed))
    }
}

pub fn compute_series_content_hash(
    title: &str,
    synopsis: &str,
    genres: &[String],
    sampled_urls: &[String],
    chapters_count: i64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(title.as_bytes());
    hasher.update(b"|");
    hasher.update(synopsis.as_bytes());
    hasher.update(b"|");
    hasher.update(genres.join(",").as_bytes());
    hasher.update(b"|");
    hasher.update(sampled_urls.join(",").as_bytes());
    hasher.update(b"|");
    let bucket = if chapters_count <= 5 {
        chapters_count
    } else if chapters_count <= 20 {
        5 + ((chapters_count - 5) / 5) * 5
    } else {
        20 + ((chapters_count - 20) / 15) * 15
    };
    hasher.update(bucket.to_string().as_bytes());
    hex::encode(hasher.finalize())
}

fn build_fallback_series_profile(
    genres: &[String],
    synopsis: &str,
) -> (
    String,
    f64,
    Vec<String>,
    Vec<String>,
    String,
    String,
    String,
    String,
    i32,
    i32,
    i32,
    i32,
    i32,
    String,
    String,
) {
    let upper: Vec<String> = genres.iter().map(|g| g.to_uppercase()).collect();
    let has = |g: &str| upper.iter().any(|x| x == g);

    let darkness = if has("HORROR") || has("THRILLER") || has("PSYCHOLOGICAL") {
        80
    } else if has("DRAMA") || has("ACTION") {
        58
    } else {
        30
    };
    let humor = if has("COMEDY") || has("SLICE_OF_LIFE") {
        82
    } else if has("HORROR") {
        20
    } else {
        42
    };
    let romance = if has("ROMANCE") {
        85
    } else if has("DRAMA") || has("SLICE_OF_LIFE") {
        55
    } else {
        30
    };
    let action = if has("ACTION") || has("FANTASY") || has("SCIENCE_FICTION") {
        80
    } else {
        38
    };
    let emotional = if has("DRAMA") || has("ROMANCE") || has("PSYCHOLOGICAL") {
        78
    } else {
        52
    };

    let tropes: Vec<String> = genres
        .iter()
        .take(4)
        .map(|g| genre_to_turkish(g).to_string())
        .collect();
    let mut moods = Vec::new();
    if darkness >= 65 {
        moods.push("Karanlık & Gizemli".to_string());
    }
    if action >= 65 {
        moods.push("Epik & Aksiyon Dolu".to_string());
    }
    if emotional >= 65 {
        moods.push("Duygusal & Dramatik".to_string());
    }
    if humor >= 65 {
        moods.push("Komik & Eğlenceli".to_string());
    }
    if moods.is_empty() {
        moods.push("Sürükleyici".to_string());
    }

    let summary = synopsis
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(280)
        .collect::<String>();

    (
        "MIXED".to_string(),
        2.5,
        tropes,
        moods,
        "Modern Webtoon".to_string(),
        if action >= 70 {
            "Hızlı".to_string()
        } else {
            "Dengeli".to_string()
        },
        "Gelişen Kahraman".to_string(),
        if has("HORROR") || has("THRILLER") {
            "Genç (+13)".to_string()
        } else {
            "Genel".to_string()
        },
        darkness,
        humor,
        romance,
        action,
        emotional,
        summary,
        "metadata-fallback".to_string(),
    )
}
