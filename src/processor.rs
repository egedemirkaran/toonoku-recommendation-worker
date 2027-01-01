use crate::db::{self, MAX_SAMPLED_IMAGES};
use crate::gemini::{deterministic_fallback_embedding, normalize_visual_format, GeminiClient};
use crate::image_prep::download_and_prepare_tiles;
use crate::math::{genre_to_turkish, score_and_select_candidates};
use crate::types::{CatalogSeriesEntry, SeriesAiProfileData, UserSnapshotCachePayload};
use anyhow::Result;
use chrono::{Duration, Utc};
use redis::aio::ConnectionManager;
use redis::AsyncCommands;
use reqwest::Client;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use std::collections::HashMap;
use tracing::{info, warn};

const REDIS_USER_REC_PREFIX: &str = "ai:rec:user:";
const REDIS_USER_REC_TTL_SECONDS: u64 = 24 * 3600;

#[derive(Clone)]
pub struct RecommendationProcessor {
    pool: PgPool,
    redis: ConnectionManager,
    http: Client,
    gemini: GeminiClient,
}

impl RecommendationProcessor {
    pub fn new(
        pool: PgPool,
        redis: ConnectionManager,
        http: Client,
        gemini: GeminiClient,
    ) -> Self {
        Self {
            pool,
            redis,
            http,
            gemini,
        }
    }

    pub async fn process_series_profile(&self, series_id: i32, force: bool) -> Result<bool> {
        let Some(sample) = db::fetch_series_for_profiling(&self.pool, series_id).await? else {
            info!(series_id, "Series not verified/visible; skipping AI profile");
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
            if let Some((existing_hash, existing_sampled)) =
                db::fetch_existing_profile_hash(&self.pool, series_id).await?
            {
                // Re-profile on every chapter for first 5 chapters; every 5 chapters for 6..=20; every 15 after 20
                let is_incremental_milestone = sample.meta.chapters_count <= 5
                    || (sample.meta.chapters_count <= 20 && sample.meta.chapters_count % 5 == 0)
                    || (sample.meta.chapters_count > 20 && sample.meta.chapters_count % 15 == 0);
                if existing_hash == content_hash || (!is_incremental_milestone && existing_sampled >= 1) {
                    info!(series_id, "Series profile unchanged; skipping AI call ($0)");
                    metrics::counter!("ai_series_profile_skipped_total").increment(1);
                    return Ok(false);
                }
            }
        }

        // Download & prepare 768px JPEG tiles (slicing tall vertical strips into <= 3 tiles within the 30-image cap)
        let mut base64_jpegs: Vec<String> = Vec::new();
        if self.gemini.is_configured() {
            let total_urls = sample.sampled_image_urls.len();
            for (idx, url) in sample.sampled_image_urls.iter().enumerate() {
                let remaining_budget = MAX_SAMPLED_IMAGES.saturating_sub(base64_jpegs.len());
                if remaining_budget == 0 {
                    break;
                }
                // Slot 0 is cover (always 1 tile). For story frames, allow tall vertical strips up to 2-3 slices
                // so strips are never squashed while strictly staying within MAX_SAMPLED_IMAGES (30 tiles).
                let remaining_urls = total_urls.saturating_sub(idx);
                let spare_slots = remaining_budget.saturating_sub(remaining_urls);
                let max_tiles_for_url = if idx == 0 {
                    1
                } else if spare_slots >= 2 {
                    3.min(remaining_budget)
                } else {
                    2.min(remaining_budget)
                };

                match download_and_prepare_tiles(&self.http, url, max_tiles_for_url).await {
                    Ok(tiles) => base64_jpegs.extend(tiles),
                    Err(err) => warn!(series_id, url = %url, error = %err, "Failed sampling image"),
                }
            }
        }

        let synopsis = sample.meta.synopsis.as_deref().unwrap_or("");
        let gemini_analysis = match self
            .gemini
            .analyze_series(
                &sample.meta.title,
                synopsis,
                &sample.meta.genres,
                &sample.chapter_titles,
                sample.meta.avg_images_per_chapter,
                &base64_jpegs,
            )
            .await
        {
            Ok(val) => val,
            Err(err) => {
                warn!(series_id, error = %err, "Gemini series analysis failed; using deterministic metadata fallback");
                None
            }
        };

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
            visual_format,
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
            model_version,
        };

        db::upsert_series_ai_profile(&self.pool, &profile).await?;
        metrics::counter!("ai_series_profile_updated_total").increment(1);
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
        _force_llm: bool,
    ) -> Result<()> {
        let catalog = db::fetch_profiled_catalog(&self.pool).await?;
        if catalog.is_empty() {
            warn!(user_id, "No profiled series in catalog yet; skipping recommendation compute");
            return Ok(());
        }

        let (bundle, co_readership) = tokio::try_join!(
            db::fetch_user_signals(&self.pool, user_id),
            db::fetch_co_readership_matrix(&self.pool)
        )?;
        let math_res = score_and_select_candidates(&bundle, &catalog, &co_readership);

        let catalog_lookup: HashMap<i32, &CatalogSeriesEntry> =
            catalog.iter().map(|c| (c.meta.id, c)).collect();

        let top_read_titles: Vec<String> = bundle
            .read_series_ids
            .iter()
            .filter_map(|sid| catalog_lookup.get(sid).map(|c| c.meta.title.clone()))
            .take(6)
            .collect();

        let mut items = math_res.items;
        let mut reader_archetype = math_res.fallback_archetype;
        let mut personal_feedback_text = math_res.fallback_feedback;
        let mut discovery_tip = math_res.fallback_tip;
        let mut model_used = "math-fallback".to_string();
        let mut status = "FALLBACK".to_string();

        if !items.is_empty() {
            match self
                .gemini
                .generate_personal_feedback(
                    &math_res.taste_dna_axes,
                    &top_read_titles,
                    &math_res.dominant_genres,
                    &items,
                    &catalog_lookup,
                )
                .await
            {
                Ok(Some(copy)) => {
                    if !copy.reader_archetype.trim().is_empty() {
                        reader_archetype = copy.reader_archetype.trim().to_string();
                    }
                    if !copy.personal_feedback_text.trim().is_empty() {
                        personal_feedback_text = copy.personal_feedback_text.trim().to_string();
                    }
                    if !copy.discovery_tip.trim().is_empty() {
                        discovery_tip = copy.discovery_tip.trim().to_string();
                    }
                    let reason_by_id: HashMap<i32, String> = copy
                        .reasons
                        .into_iter()
                        .map(|r| (r.series_id, r.reason_text))
                        .collect();
                    for item in &mut items {
                        if let Some(r) = reason_by_id.get(&item.series_id) {
                            if !r.trim().is_empty() {
                                item.reason_text = r.trim().to_string();
                            }
                        }
                    }
                    model_used = self.gemini.model_name().to_string();
                    status = "READY".to_string();
                }
                Ok(None) => {
                    status = "READY".to_string();
                }
                Err(err) => {
                    warn!(user_id, error = %err, "Gemini personal feedback failed; serving deterministic Turkish copy");
                    status = "FALLBACK".to_string();
                }
            }
        }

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
            reader_archetype,
            personal_feedback_text,
            discovery_tip,
            taste_dna_axes: math_res.taste_dna_axes,
            items,
            model_used,
            generated_at: now.to_rfc3339(),
            expires_at: expires_at.to_rfc3339(),
        };

        if let Ok(serialized) = serde_json::to_string(&cache_payload) {
            let mut conn = self.redis.clone();
            let key = format!("{}{}", REDIS_USER_REC_PREFIX, user_id);
            let _: Result<(), _> = conn.set_ex(key, serialized, REDIS_USER_REC_TTL_SECONDS).await;
        }

        metrics::counter!("ai_user_recommendations_computed_total").increment(1);
        info!(user_id, model = %cache_payload.model_used, items = cache_payload.items.len(), "UserRecommendationSnapshot updated");
        Ok(())
    }

    pub async fn backfill_series(&self, force: bool) -> Result<(usize, usize)> {
        let ids = db::list_verified_series_ids(&self.pool, !force).await?;
        info!(count = ids.len(), force, "Starting series AI profile backfill");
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
    // Re-profile cadence buckets: <=5 every chapter, 6..=20 every 5 chapters, >20 every 15 chapters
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
