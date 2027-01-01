use crate::types::{
    BanditModelState, BanditRewardObservation, BipartiteEdge, BipartiteGraph, CatalogSeriesEntry,
    SeriesAiProfileData, SeriesMetadata, StoredRecommendationItem, TasteDnaAxes,
    UserPreferencesRow, UserSeriesReadSummary, UserSignal, UserSignalBundle, BANDIT_DIM,
};
use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDateTime, Utc};
use recsys_engine::build_bipartite_graph;
use sqlx::{PgPool, Row};
use std::collections::{HashMap, HashSet};
use tracing::warn;

/// Total image budget sent to Gemini Vision per series (1 cover + up to 29 story frames/tiles)
pub const MAX_SAMPLED_IMAGES: usize = 30;
const MAX_STORY_SLOTS: usize = MAX_SAMPLED_IMAGES - 1;
const OPENING_ZONE_SLOTS: usize = 14;

pub struct SeriesSampleInput {
    pub meta: SeriesMetadata,
    pub chapter_titles: Vec<String>,
    pub sampled_image_urls: Vec<String>,
    pub sampled_chapters_count: i32,
}

#[derive(Debug, Clone)]
pub struct ChapterImagesGroup {
    pub chapter_id: i32,
    pub title: String,
    pub urls: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ExistingUserSnapshot {
    pub status: String,
    pub reader_archetype: String,
    pub personal_feedback_text: String,
    pub discovery_tip: String,
    pub items: Vec<StoredRecommendationItem>,
    pub model_used: String,
}

fn elapsed_hours(now: DateTime<Utc>, dt: NaiveDateTime) -> f64 {
    let mins = (now - dt.and_utc()).num_minutes().max(0) as f64;
    mins / 60.0
}

pub async fn fetch_series_for_profiling(
    pool: &PgPool,
    series_id: i32,
) -> Result<Option<SeriesSampleInput>> {
    let row = sqlx::query(
        r#"
        SELECT
            s."id",
            s."slug",
            s."title",
            s."synopsis",
            s."status"::text AS status,
            ARRAY(SELECT unnest(s."genres")::text) AS genres,
            s."authorId",
            ARRAY(SELECT unnest(u."roles")::text) AS author_roles,
            ARRAY(
                SELECT sc."userId"
                FROM "SeriesCollaboration" sc
                WHERE sc."seriesId" = s."id" AND sc."status" = 'ACCEPTED'
            ) AS collaborator_ids,
            cv."url" AS cover_url,
            bn."url" AS banner_url,
            (
                SELECT COUNT(*)::bigint
                FROM "Chapter" c
                WHERE c."seriesId" = s."id"
                  AND c."deletedAt" IS NULL
                  AND c."verified" = true
                  AND c."isPublished" = true
            ) AS chapters_count,
            (
                SELECT COUNT(*)::bigint
                FROM "Image" im
                INNER JOIN "Chapter" c ON c."id" = im."chapterId"
                WHERE c."seriesId" = s."id"
                  AND c."deletedAt" IS NULL
                  AND c."verified" = true
                  AND c."isPublished" = true
            ) AS total_images_count,
            (
                SELECT MAX(c."createdAt")
                FROM "Chapter" c
                WHERE c."seriesId" = s."id"
                  AND c."deletedAt" IS NULL
                  AND c."verified" = true
                  AND c."isPublished" = true
            ) AS latest_chapter_at
        FROM "Series" s
        INNER JOIN "User" u ON u."id" = s."authorId"
        LEFT JOIN "Image" cv ON cv."id" = s."coverVerticalId"
        LEFT JOIN "Image" bn ON bn."id" = s."bannerImageId"
        WHERE s."id" = $1
          AND s."deletedAt" IS NULL
          AND s."verified" = true
          AND s."unlisted" = false
        "#,
    )
    .bind(series_id)
    .fetch_optional(pool)
    .await
    .context("Failed querying series metadata for profiling")?;

    let Some(row) = row else {
        return Ok(None);
    };

    let chapters_count: i64 = row.get("chapters_count");
    let total_images_count_i64: i64 = row.get("total_images_count");
    let total_images_count = total_images_count_i64.clamp(0, i32::MAX as i64) as i32;
    let avg_images_per_chapter = if chapters_count > 0 {
        (total_images_count as f64) / (chapters_count as f64)
    } else {
        0.0
    };

    let author_id: i32 = row.get("authorId");
    let author_roles: Vec<String> = row.get("author_roles");
    let collaborator_ids: Vec<i32> = row.get("collaborator_ids");
    let effective_creator_ids =
        resolve_effective_creators(author_id, &author_roles, &collaborator_ids);
    let latest_chapter_at = row
        .get::<Option<NaiveDateTime>, _>("latest_chapter_at")
        .map(|ndt| ndt.and_utc());

    let meta = SeriesMetadata {
        id: row.get("id"),
        slug: row.get("slug"),
        title: row.get("title"),
        synopsis: row.get("synopsis"),
        genres: row.get::<Vec<String>, _>("genres"),
        status: row.get("status"),
        author_id,
        effective_creator_ids,
        cover_url: row.get("cover_url"),
        banner_url: row.get("banner_url"),
        chapters_count,
        total_images_count,
        avg_images_per_chapter,
        latest_chapter_at,
    };

    let chapter_rows = sqlx::query(
        r#"
        SELECT "id", "title", "order"
        FROM "Chapter"
        WHERE "seriesId" = $1
          AND "deletedAt" IS NULL
          AND "verified" = true
          AND "isPublished" = true
        ORDER BY "order" ASC
        LIMIT 120
        "#,
    )
    .bind(series_id)
    .fetch_all(pool)
    .await
    .context("Failed querying chapters for profiling")?;

    let chapter_titles: Vec<String> = chapter_rows
        .iter()
        .take(40)
        .map(|r| {
            let order: f64 = r.get("order");
            let title: String = r.get("title");
            format!("Bölüm {}: {}", order, title)
        })
        .collect();

    let chapter_ids: Vec<i32> = chapter_rows.iter().map(|r| r.get::<i32, _>("id")).collect();

    let mut urls_by_chapter: HashMap<i32, Vec<String>> = HashMap::new();
    if !chapter_ids.is_empty() {
        let img_rows = sqlx::query(
            r#"
            SELECT "chapterId", "url"
            FROM "Image"
            WHERE "chapterId" = ANY($1)
            ORDER BY "chapterId" ASC, "order" ASC, "id" ASC
            "#,
        )
        .bind(&chapter_ids)
        .fetch_all(pool)
        .await
        .unwrap_or_default();

        for r in img_rows {
            let cid: i32 = r.get("chapterId");
            let url: String = r.get("url");
            urls_by_chapter.entry(cid).or_default().push(url);
        }
    }

    let chapter_groups: Vec<ChapterImagesGroup> = chapter_rows
        .iter()
        .map(|r| {
            let cid: i32 = r.get("id");
            ChapterImagesGroup {
                chapter_id: cid,
                title: r.get("title"),
                urls: urls_by_chapter.remove(&cid).unwrap_or_default(),
            }
        })
        .collect();

    let cover_url = meta.cover_url.as_deref().or(meta.banner_url.as_deref());
    let (sampled_image_urls, sampled_chapters_count) =
        select_adaptive_series_images(cover_url, &chapter_groups, MAX_SAMPLED_IMAGES);

    Ok(Some(SeriesSampleInput {
        meta,
        chapter_titles,
        sampled_image_urls,
        sampled_chapters_count,
    }))
}

pub fn resolve_effective_creators(
    author_id: i32,
    author_roles: &[String],
    collaborator_ids: &[i32],
) -> Vec<i32> {
    let is_platform_publisher = author_roles
        .iter()
        .any(|r| r.eq_ignore_ascii_case("OWNER") || r.eq_ignore_ascii_case("ADMIN"));

    let mut creators: Vec<i32> = Vec::new();
    let mut seen: HashSet<i32> = HashSet::new();

    for &cid in collaborator_ids {
        if seen.insert(cid) {
            creators.push(cid);
        }
    }
    if !is_platform_publisher && seen.insert(author_id) {
        creators.push(author_id);
    }
    creators
}

fn is_cover_or_announcement_chapter(chapter: &ChapterImagesGroup, cover_url: Option<&str>) -> bool {
    if chapter.urls.len() > 2 {
        return false;
    }
    if let (Some(cover), Some(first)) = (cover_url, chapter.urls.first()) {
        if chapter.urls.len() == 1 && first == cover {
            return true;
        }
    }
    let lower = chapter.title.to_lowercase();
    let keywords = ["kapak", "duyuru", "bilgilendirme", "önsöz", "onsoz"];
    keywords.iter().any(|kw| lower.contains(kw))
}

pub fn select_adaptive_series_images(
    cover_url: Option<&str>,
    chapters: &[ChapterImagesGroup],
    max_total: usize,
) -> (Vec<String>, i32) {
    let mut selected: Vec<String> = Vec::new();
    if let Some(cover) = cover_url {
        selected.push(cover.to_string());
    }

    let story_budget = max_total.saturating_sub(selected.len()).min(MAX_STORY_SLOTS);
    if story_budget == 0 || chapters.is_empty() {
        return (selected, 0);
    }

    let start_idx = if chapters.len() > 1
        && is_cover_or_announcement_chapter(&chapters[0], cover_url)
        && chapters[1..].iter().any(|c| !c.urls.is_empty())
    {
        1
    } else {
        0
    };

    let mut seen_multi_page_intro = false;
    let mut story_entries: Vec<(i32, String)> = Vec::new();

    for ch in &chapters[start_idx..] {
        if ch.urls.is_empty() {
            continue;
        }
        let slice = if ch.urls.len() >= 3 {
            if !seen_multi_page_intro {
                seen_multi_page_intro = true;
                &ch.urls[..]
            } else {
                &ch.urls[1..]
            }
        } else {
            &ch.urls[..]
        };

        for u in slice {
            story_entries.push((ch.chapter_id, u.clone()));
        }
    }

    if story_entries.is_empty() {
        return (selected, 0);
    }

    let chosen: Vec<(i32, String)> = if story_entries.len() <= story_budget {
        story_entries
    } else {
        let opening_budget = OPENING_ZONE_SLOTS.min(story_budget);
        let dev_budget = story_budget.saturating_sub(opening_budget);

        let opening_pool_end = ((story_entries.len() as f64 * 0.35).ceil() as usize)
            .max(opening_budget)
            .min(story_entries.len().saturating_sub(dev_budget));

        let opening_pool = &story_entries[..opening_pool_end];
        let dev_pool = &story_entries[opening_pool_end..];

        let mut out = sample_evenly_pairs(opening_pool, opening_budget);
        out.extend(sample_evenly_pairs(dev_pool, dev_budget));
        out
    };

    let mut sampled_chapter_ids: HashSet<i32> = HashSet::new();
    for (cid, url) in chosen {
        if selected.len() >= max_total {
            break;
        }
        sampled_chapter_ids.insert(cid);
        selected.push(url);
    }

    (selected, sampled_chapter_ids.len() as i32)
}

pub async fn fetch_existing_profile_hash(
    pool: &PgPool,
    series_id: i32,
) -> Result<Option<(String, i32, String)>> {
    let row = sqlx::query(
        r#"
        SELECT "contentHash", "sampledChaptersCount", "modelVersion"
        FROM "SeriesAiProfile"
        WHERE "seriesId" = $1
        "#,
    )
    .bind(series_id)
    .fetch_optional(pool)
    .await?;

    Ok(row.map(|r| {
        (
            r.get("contentHash"),
            r.get("sampledChaptersCount"),
            r.get("modelVersion"),
        )
    }))
}

pub fn truncate_chars(value: &str, max_chars: usize) -> String {
    let trimmed = value.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    trimmed.chars().take(max_chars).collect()
}

pub async fn upsert_series_ai_profile(pool: &PgPool, profile: &SeriesAiProfileData) -> Result<()> {
    let content_hash = truncate_chars(&profile.content_hash, 64);
    let visual_format = truncate_chars(&profile.visual_format, 48);
    let art_style = truncate_chars(&profile.art_style, 120);
    let pacing = truncate_chars(&profile.pacing, 64);
    let protagonist_type = truncate_chars(&profile.protagonist_type, 120);
    let maturity_level = truncate_chars(&profile.maturity_level, 64);
    let model_version = truncate_chars(&profile.model_version, 80);
    let tropes: Vec<String> = profile
        .tropes
        .iter()
        .map(|s| truncate_chars(s, 80))
        .filter(|s| !s.is_empty())
        .take(8)
        .collect();
    let moods: Vec<String> = profile
        .moods
        .iter()
        .map(|s| truncate_chars(s, 80))
        .filter(|s| !s.is_empty())
        .take(6)
        .collect();

    sqlx::query(
        r#"
        INSERT INTO "SeriesAiProfile" (
            "seriesId",
            "contentHash",
            "sampledChaptersCount",
            "visualFormat",
            "estimatedPanelsPerImage",
            "avgImagesPerChapter",
            "totalImagesCount",
            "tropes",
            "moods",
            "artStyle",
            "pacing",
            "protagonistType",
            "maturityLevel",
            "darknessScore",
            "humorScore",
            "romanceScore",
            "actionScore",
            "emotionalScore",
            "spoilerFreeSummary",
            "embedding",
            "modelVersion",
            "createdAt",
            "updatedAt"
        )
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,NOW(),NOW())
        ON CONFLICT ("seriesId") DO UPDATE SET
            "contentHash" = EXCLUDED."contentHash",
            "sampledChaptersCount" = EXCLUDED."sampledChaptersCount",
            "visualFormat" = EXCLUDED."visualFormat",
            "estimatedPanelsPerImage" = EXCLUDED."estimatedPanelsPerImage",
            "avgImagesPerChapter" = EXCLUDED."avgImagesPerChapter",
            "totalImagesCount" = EXCLUDED."totalImagesCount",
            "tropes" = EXCLUDED."tropes",
            "moods" = EXCLUDED."moods",
            "artStyle" = EXCLUDED."artStyle",
            "pacing" = EXCLUDED."pacing",
            "protagonistType" = EXCLUDED."protagonistType",
            "maturityLevel" = EXCLUDED."maturityLevel",
            "darknessScore" = EXCLUDED."darknessScore",
            "humorScore" = EXCLUDED."humorScore",
            "romanceScore" = EXCLUDED."romanceScore",
            "actionScore" = EXCLUDED."actionScore",
            "emotionalScore" = EXCLUDED."emotionalScore",
            "spoilerFreeSummary" = EXCLUDED."spoilerFreeSummary",
            "embedding" = EXCLUDED."embedding",
            "modelVersion" = EXCLUDED."modelVersion",
            "updatedAt" = NOW()
        "#,
    )
    .bind(profile.series_id)
    .bind(&content_hash)
    .bind(profile.sampled_chapters_count)
    .bind(&visual_format)
    .bind(profile.estimated_panels_per_image)
    .bind(profile.avg_images_per_chapter)
    .bind(profile.total_images_count)
    .bind(&tropes)
    .bind(&moods)
    .bind(&art_style)
    .bind(&pacing)
    .bind(&protagonist_type)
    .bind(&maturity_level)
    .bind(profile.darkness_score)
    .bind(profile.humor_score)
    .bind(profile.romance_score)
    .bind(profile.action_score)
    .bind(profile.emotional_score)
    .bind(&profile.spoiler_free_summary)
    .bind(&profile.embedding)
    .bind(&model_version)
    .execute(pool)
    .await
    .context("Failed upserting SeriesAiProfile")?;

    Ok(())
}

pub async fn list_verified_series_ids(pool: &PgPool, only_missing: bool) -> Result<Vec<i32>> {
    let query = if only_missing {
        r#"
        SELECT s."id"
        FROM "Series" s
        LEFT JOIN "SeriesAiProfile" p ON p."seriesId" = s."id"
        WHERE s."deletedAt" IS NULL
          AND s."verified" = true
          AND s."unlisted" = false
          AND p."seriesId" IS NULL
        ORDER BY s."id" ASC
        "#
    } else {
        r#"
        SELECT s."id"
        FROM "Series" s
        WHERE s."deletedAt" IS NULL
          AND s."verified" = true
          AND s."unlisted" = false
        ORDER BY s."id" ASC
        "#
    };

    let rows = sqlx::query(query).fetch_all(pool).await?;
    Ok(rows.into_iter().map(|r| r.get("id")).collect())
}

pub async fn fetch_profiled_catalog(pool: &PgPool) -> Result<Vec<CatalogSeriesEntry>> {
    let rows = sqlx::query(
        r#"
        SELECT
            s."id",
            s."slug",
            s."title",
            s."synopsis",
            s."status"::text AS status,
            ARRAY(SELECT unnest(s."genres")::text) AS genres,
            s."authorId",
            ARRAY(SELECT unnest(u."roles")::text) AS author_roles,
            ARRAY(
                SELECT sc."userId"
                FROM "SeriesCollaboration" sc
                WHERE sc."seriesId" = s."id" AND sc."status" = 'ACCEPTED'
            ) AS collaborator_ids,
            cv."url" AS cover_url,
            bn."url" AS banner_url,
            (
                SELECT COUNT(*)::bigint
                FROM "Chapter" c
                WHERE c."seriesId" = s."id"
                  AND c."deletedAt" IS NULL
                  AND c."verified" = true
                  AND c."isPublished" = true
            ) AS chapters_count,
            (
                SELECT MAX(c."createdAt")
                FROM "Chapter" c
                WHERE c."seriesId" = s."id"
                  AND c."deletedAt" IS NULL
                  AND c."verified" = true
                  AND c."isPublished" = true
            ) AS latest_chapter_at,
            p."contentHash",
            p."sampledChaptersCount",
            p."visualFormat",
            p."estimatedPanelsPerImage",
            p."avgImagesPerChapter",
            p."totalImagesCount",
            p."tropes",
            p."moods",
            p."artStyle",
            p."pacing",
            p."protagonistType",
            p."maturityLevel",
            p."darknessScore",
            p."humorScore",
            p."romanceScore",
            p."actionScore",
            p."emotionalScore",
            p."spoilerFreeSummary",
            p."embedding",
            p."modelVersion",
            (SELECT COUNT(*)::bigint FROM "Bookmark" b WHERE b."seriesId" = s."id") AS bookmark_count,
            (
                SELECT COUNT(*)::bigint
                FROM "Like" l
                INNER JOIN "Chapter" c ON c."id" = l."chapterId"
                WHERE c."seriesId" = s."id"
                  AND c."deletedAt" IS NULL
                  AND l."type" = 'LIKE'
            ) AS chapter_like_count
        FROM "Series" s
        INNER JOIN "User" u ON u."id" = s."authorId"
        INNER JOIN "SeriesAiProfile" p ON p."seriesId" = s."id"
        LEFT JOIN "Image" cv ON cv."id" = s."coverVerticalId"
        LEFT JOIN "Image" bn ON bn."id" = s."bannerImageId"
        WHERE s."deletedAt" IS NULL
          AND s."verified" = true
          AND s."unlisted" = false
        "#,
    )
    .fetch_all(pool)
    .await
    .context("Failed fetching profiled series catalog")?;

    // Compute bot-filtered Ch1, Ch2, and Ch5 unique readers for Empirical Bayes retention
    let retention_rows = sqlx::query(
        r#"
        WITH ch_views AS (
            SELECT
                c."seriesId",
                c."order",
                COUNT(DISTINCT COALESCE(v."userId"::text, v."ipAddress"))::float8 AS readers
            FROM "Chapter" c
            INNER JOIN "View" v ON v."chapterId" = c."id"
            WHERE c."deletedAt" IS NULL
              AND c."order" IN (1, 2, 5)
              AND (
                  v."userId" IS NOT NULL
                  OR (
                      COALESCE(v."ipAddress", '') NOT LIKE '2a03:2880:%'
                      AND COALESCE(v."ipAddress", '') NOT LIKE '66.249.%'
                      AND COALESCE(v."ipAddress", '') NOT LIKE '2001:4860:4801:%'
                  )
              )
            GROUP BY c."seriesId", c."order"
        )
        SELECT
            v1."seriesId",
            v1.readers AS ch1_readers,
            COALESCE(v2.readers, 0.0::float8) AS ch2_readers,
            COALESCE(v5.readers, 0.0::float8) AS ch5_readers
        FROM ch_views v1
        LEFT JOIN ch_views v2 ON v2."seriesId" = v1."seriesId" AND v2."order" = 2
        LEFT JOIN ch_views v5 ON v5."seriesId" = v1."seriesId" AND v5."order" = 5
        WHERE v1."order" = 1
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let mut retention_map: HashMap<i32, (f64, f64, f64)> = HashMap::new();
    for r in retention_rows {
        let sid: i32 = r.get("seriesId");
        retention_map.insert(
            sid,
            (
                r.get("ch1_readers"),
                r.get("ch2_readers"),
                r.get("ch5_readers"),
            ),
        );
    }

    let mut entries = Vec::with_capacity(rows.len());
    for r in rows {
        let series_id: i32 = r.get("id");
        let chapters_count: i64 = r.get("chapters_count");
        let bookmark_count: i64 = r.get("bookmark_count");
        let chapter_like_count: i64 = r.get("chapter_like_count");
        let avg_images_per_chapter: f64 = r.get("avgImagesPerChapter");
        let total_images_count: i32 = r.get("totalImagesCount");
        let author_id: i32 = r.get("authorId");
        let author_roles: Vec<String> = r.get("author_roles");
        let collaborator_ids: Vec<i32> = r.get("collaborator_ids");
        let effective_creator_ids =
            resolve_effective_creators(author_id, &author_roles, &collaborator_ids);
        let latest_chapter_at = r
            .get::<Option<NaiveDateTime>, _>("latest_chapter_at")
            .map(|ndt| ndt.and_utc());

        let (ch1, ch2, ch5) = retention_map
            .get(&series_id)
            .copied()
            .unwrap_or((0.0, 0.0, 0.0));

        let target_readers = if avg_images_per_chapter <= 2.0 && chapters_count >= 5 {
            ch5
        } else {
            ch2
        };

        entries.push(CatalogSeriesEntry {
            meta: SeriesMetadata {
                id: series_id,
                slug: r.get("slug"),
                title: r.get("title"),
                synopsis: r.get("synopsis"),
                genres: r.get("genres"),
                status: r.get("status"),
                author_id,
                effective_creator_ids,
                cover_url: r.get("cover_url"),
                banner_url: r.get("banner_url"),
                chapters_count,
                total_images_count,
                avg_images_per_chapter,
                latest_chapter_at,
            },
            profile: SeriesAiProfileData {
                series_id,
                content_hash: r.get("contentHash"),
                sampled_chapters_count: r.get("sampledChaptersCount"),
                visual_format: r.get("visualFormat"),
                estimated_panels_per_image: r.get("estimatedPanelsPerImage"),
                avg_images_per_chapter,
                total_images_count,
                tropes: r.get("tropes"),
                moods: r.get("moods"),
                art_style: r.get("artStyle"),
                pacing: r.get("pacing"),
                protagonist_type: r.get("protagonistType"),
                maturity_level: r.get("maturityLevel"),
                darkness_score: r.get("darknessScore"),
                humor_score: r.get("humorScore"),
                romance_score: r.get("romanceScore"),
                action_score: r.get("actionScore"),
                emotional_score: r.get("emotionalScore"),
                spoiler_free_summary: r.get("spoilerFreeSummary"),
                embedding: r.get("embedding"),
                model_version: r.get("modelVersion"),
            },
            ch1_readers: ch1,
            target_readers,
            bookmark_count: bookmark_count.max(0) as f64,
            chapter_like_count: chapter_like_count.max(0) as f64,
        });
    }

    Ok(entries)
}

/// Fetches the weighted global User <-> Series bipartite interaction graph for Personalized PageRank.
/// Combines logged-in Views (1.0), Completed Telemetry (1.8), Bookmarks (2.2), and Chapter Likes (1.5).
pub async fn fetch_bipartite_graph(pool: &PgPool) -> Result<BipartiteGraph> {
    let rows = sqlx::query(
        r#"
        SELECT uid, sid, SUM(w)::float8 AS total_w
        FROM (
            SELECT v."userId" AS uid, c."seriesId" AS sid, 1.0::float8 AS w
            FROM "View" v
            INNER JOIN "Chapter" c ON c."id" = v."chapterId"
            WHERE v."userId" IS NOT NULL AND c."deletedAt" IS NULL
            GROUP BY v."userId", c."seriesId"

            UNION ALL

            SELECT t."userId" AS uid, t."seriesId" AS sid, 1.8::float8 AS w
            FROM "ChapterReadTelemetry" t
            WHERE t."completed" = true
            GROUP BY t."userId", t."seriesId"

            UNION ALL

            SELECT b."userId" AS uid, b."seriesId" AS sid, 2.2::float8 AS w
            FROM "Bookmark" b

            UNION ALL

            SELECT l."userId" AS uid, c."seriesId" AS sid, 1.5::float8 AS w
            FROM "Like" l
            INNER JOIN "Chapter" c ON c."id" = l."chapterId"
            WHERE l."chapterId" IS NOT NULL AND l."type" = 'LIKE' AND c."deletedAt" IS NULL
            GROUP BY l."userId", c."seriesId"
        ) raw_edges
        INNER JOIN "Series" s ON s."id" = raw_edges.sid
        WHERE s."deletedAt" IS NULL AND s."verified" = true AND s."unlisted" = false
        GROUP BY uid, sid
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let edges: Vec<BipartiteEdge> = rows
        .into_iter()
        .map(|r| BipartiteEdge {
            user_id: r.get("uid"),
            series_id: r.get("sid"),
            weight: r.get("total_w"),
        })
        .collect();

    Ok(build_bipartite_graph(&edges))
}

pub async fn fetch_user_signals(pool: &PgPool, user_id: i32) -> Result<UserSignalBundle> {
    let now = Utc::now();
    let mut signals: Vec<UserSignal> = Vec::new();
    let mut read_series_set: HashSet<i32> = HashSet::new();
    let mut dismissed_series_ids: Vec<i32> = Vec::new();

    // 1. Favorite 3 series (+3.0)
    if let Some(fav_row) = sqlx::query(r#"SELECT "favoriteSeriesIds" FROM "User" WHERE "id" = $1"#)
        .bind(user_id)
        .fetch_optional(pool)
        .await?
    {
        let fav_ids: Vec<i32> = fav_row.try_get("favoriteSeriesIds").unwrap_or_default();
        for sid in fav_ids {
            read_series_set.insert(sid);
            signals.push(UserSignal {
                series_id: sid,
                weight: 3.0,
                age_hours: 0.0,
                is_negative: false,
            });
        }
    }

    // 2. Aggregated per-series ChapterReadTelemetry including partial engagement & 2h binge velocity
    let tel_rows = sqlx::query(
        r#"
        SELECT
            "seriesId",
            COUNT(*) FILTER (WHERE "completed" = true)::int AS completed_chapters,
            COUNT(*) FILTER (
                WHERE "completed" = false
                  AND "earlyBounce" = false
                  AND "maxScrollPct" >= 30
                  AND "dwellSeconds" >= 20
            )::int AS partial_engaged_chapters,
            COALESCE(SUM("dwellSeconds"), 0)::int AS total_dwell_seconds,
            COUNT(*) FILTER (WHERE "earlyBounce" = true)::int AS early_bounce_chapters,
            COUNT(*) FILTER (
                WHERE "completed" = true
                  AND "lastReadAt" >= NOW() - INTERVAL '2 hours'
            )::int AS binge_chapters_2h,
            MAX("lastReadAt") AS latest_read_at
        FROM "ChapterReadTelemetry"
        WHERE "userId" = $1
        GROUP BY "seriesId"
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    let mut telemetry_series_ids: HashSet<i32> = HashSet::new();
    let mut read_summaries: Vec<UserSeriesReadSummary> = Vec::with_capacity(tel_rows.len());
    for r in tel_rows {
        let sid: i32 = r.get("seriesId");
        let latest_read: NaiveDateTime = r.get("latest_read_at");
        read_series_set.insert(sid);
        telemetry_series_ids.insert(sid);
        read_summaries.push(UserSeriesReadSummary {
            series_id: sid,
            completed_chapters: r.get("completed_chapters"),
            partial_engaged_chapters: r.get("partial_engaged_chapters"),
            total_dwell_seconds: r.get("total_dwell_seconds"),
            early_bounce_chapters: r.get("early_bounce_chapters"),
            binge_chapters_2h: r.get("binge_chapters_2h"),
            latest_age_hours: elapsed_hours(now, latest_read),
        });
    }

    // 3. Historical Views (for series read before telemetry rollout)
    let view_rows = sqlx::query(
        r#"
        SELECT
            c."seriesId",
            COUNT(DISTINCT c."id")::int AS chapters_viewed,
            MAX(v."createdAt") AS last_seen
        FROM "View" v
        INNER JOIN "Chapter" c ON c."id" = v."chapterId"
        WHERE v."userId" = $1 AND c."deletedAt" IS NULL
        GROUP BY c."seriesId"
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in view_rows {
        let sid: i32 = r.get("seriesId");
        let chapters_viewed: i32 = r.get("chapters_viewed");
        let last_seen: NaiveDateTime = r.get("last_seen");
        read_series_set.insert(sid);
        if !telemetry_series_ids.contains(&sid) {
            read_summaries.push(UserSeriesReadSummary {
                series_id: sid,
                completed_chapters: chapters_viewed.max(1),
                partial_engaged_chapters: 0,
                total_dwell_seconds: 0,
                early_bounce_chapters: 0,
                binge_chapters_2h: 0,
                latest_age_hours: elapsed_hours(now, last_seen),
            });
        }
    }

    // 4. Bookmarks (= Series Follow on Toonoku, +2.2)
    let bookmark_rows = sqlx::query(
        r#"SELECT "seriesId", "createdAt" FROM "Bookmark" WHERE "userId" = $1"#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in bookmark_rows {
        let sid: i32 = r.get("seriesId");
        let created_at: NaiveDateTime = r.get("createdAt");
        signals.push(UserSignal {
            series_id: sid,
            weight: 2.2,
            age_hours: elapsed_hours(now, created_at),
            is_negative: false,
        });
    }

    // 5. Chapter Likes (+1.6) & Dislikes (-2.5)
    let like_rows = sqlx::query(
        r#"
        SELECT c."seriesId", l."type"::text AS like_type, MAX(l."createdAt") AS latest_at
        FROM "Like" l
        INNER JOIN "Chapter" c ON c."id" = l."chapterId"
        WHERE l."userId" = $1 AND l."chapterId" IS NOT NULL
        GROUP BY c."seriesId", l."type"
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in like_rows {
        let sid: i32 = r.get("seriesId");
        let like_type: String = r.get("like_type");
        let latest_at: NaiveDateTime = r.get("latest_at");
        let is_dislike = like_type == "DISLIKE";
        signals.push(UserSignal {
            series_id: sid,
            weight: if is_dislike { 2.5 } else { 1.6 },
            age_hours: elapsed_hours(now, latest_at),
            is_negative: is_dislike,
        });
    }

    // 6. Comments (+1.3 per series)
    let comment_rows = sqlx::query(
        r#"
        SELECT COALESCE(cm."seriesId", ch."seriesId") AS sid, MAX(cm."createdAt") AS created_at
        FROM "Comment" cm
        LEFT JOIN "Chapter" ch ON ch."id" = cm."chapterId"
        WHERE cm."authorId" = $1 AND cm."deletedAt" IS NULL
        GROUP BY COALESCE(cm."seriesId", ch."seriesId")
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in comment_rows {
        let sid: Option<i32> = r.get("sid");
        let created_at: NaiveDateTime = r.get("created_at");
        if let Some(series_id) = sid {
            signals.push(UserSignal {
                series_id,
                weight: 1.3,
                age_hours: elapsed_hours(now, created_at),
                is_negative: false,
            });
        }
    }

    // 7. RecommendationFeedback (NOT_INTERESTED = -3.0 + cooldown exclusion)
    let fb_rows = sqlx::query(
        r#"
        SELECT "seriesId", "action"::text AS action, "cooldownUntil", "updatedAt"
        FROM "RecommendationFeedback"
        WHERE "userId" = $1
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in fb_rows {
        let sid: i32 = r.get("seriesId");
        let action: String = r.get("action");
        let cooldown = r
            .get::<Option<NaiveDateTime>, _>("cooldownUntil")
            .map(|ndt| ndt.and_utc());
        let updated_at: NaiveDateTime = r.get("updatedAt");
        if action == "NOT_INTERESTED" {
            if cooldown.map(|dt| dt > now).unwrap_or(true) {
                dismissed_series_ids.push(sid);
            }
            signals.push(UserSignal {
                series_id: sid,
                weight: 3.0,
                age_hours: elapsed_hours(now, updated_at),
                is_negative: true,
            });
        } else if action == "INTERESTED" {
            signals.push(UserSignal {
                series_id: sid,
                weight: 1.5,
                age_hours: elapsed_hours(now, updated_at),
                is_negative: false,
            });
        }
    }

    // 8. Recent unclicked impressions for Impression Fatigue (graceful fallback if table not migrated yet)
    let mut unclicked_impressions: HashMap<i32, u32> = HashMap::new();
    match sqlx::query(
        r#"
        SELECT "seriesId", COUNT(*)::bigint AS cnt
        FROM "RecommendationImpression"
        WHERE "userId" = $1
          AND "clicked" = false
          AND "dismissed" = false
          AND "shownAt" >= NOW() - INTERVAL '14 days'
        GROUP BY "seriesId"
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await
    {
        Ok(imp_rows) => {
            for r in imp_rows {
                let sid: i32 = r.get("seriesId");
                let cnt: i64 = r.get("cnt");
                if cnt > 0 {
                    unclicked_impressions.insert(sid, cnt.min(u32::MAX as i64) as u32);
                }
            }
        }
        Err(err) => {
            warn!(error = %err, "RecommendationImpression table unavailable; skipping fatigue lookup");
        }
    }

    // 9. Explicit taste preferences
    let preferences = sqlx::query(
        r#"
        SELECT "preferredMoods", "preferredTropes", "preferredArtStyles", "avoidedGenres"
        FROM "UserTastePreference"
        WHERE "userId" = $1
        "#,
    )
    .bind(user_id)
    .fetch_optional(pool)
    .await?
    .map(|r| UserPreferencesRow {
        preferred_moods: r.get("preferredMoods"),
        preferred_tropes: r.get("preferredTropes"),
        preferred_art_styles: r.get("preferredArtStyles"),
        avoided_genres: r.get("avoidedGenres"),
    });

    Ok(UserSignalBundle {
        user_id,
        signals,
        read_summaries,
        read_series_ids: read_series_set.into_iter().collect(),
        dismissed_series_ids,
        unclicked_impressions,
        preferences,
    })
}

/// Loads recent rewarded (or aged unclicked) impressions for online LinUCB Bandit fitting.
/// Gracefully returns empty Vec if RecommendationImpression table is not yet migrated.
pub async fn fetch_bandit_reward_observations(
    pool: &PgPool,
) -> Result<Vec<BanditRewardObservation>> {
    let rows = match sqlx::query(
        r#"
        SELECT
            "segment",
            "featureVector",
            CASE
                WHEN "reward" IS NOT NULL THEN "reward"
                ELSE -0.05::float8
            END AS effective_reward
        FROM "RecommendationImpression"
        WHERE (
            "reward" IS NOT NULL
            OR (
                "clicked" = false
                AND "dismissed" = false
                AND "shownAt" <= NOW() - INTERVAL '72 hours'
            )
        )
        AND "shownAt" >= NOW() - INTERVAL '90 days'
        ORDER BY "shownAt" DESC
        LIMIT 5000
        "#,
    )
    .fetch_all(pool)
    .await
    {
        Ok(r) => r,
        Err(err) => {
            warn!(error = %err, "RecommendationImpression unavailable for LinUCB fitting; using priors");
            return Ok(Vec::new());
        }
    };

    let mut obs = Vec::with_capacity(rows.len());
    for r in rows {
        let segment: String = r.get("segment");
        let fv_val: serde_json::Value = r.get("featureVector");
        let reward: f64 = r.get("effective_reward");
        if let Ok(vec) = serde_json::from_value::<Vec<f64>>(fv_val) {
            if vec.len() == BANDIT_DIM && vec.iter().all(|v| v.is_finite()) && reward.is_finite() {
                let mut features = [0.0_f64; BANDIT_DIM];
                features.copy_from_slice(&vec);
                obs.push(BanditRewardObservation {
                    segment,
                    features,
                    reward,
                });
            }
        }
    }
    Ok(obs)
}

/// Persists fitted LinUCB segment weights to PostgreSQL so Admin Panel & backend can inspect them.
pub async fn upsert_bandit_model_state(pool: &PgPool, state: &BanditModelState) {
    let Ok(weights_json) = serde_json::to_value(state.learned_weights) else {
        return;
    };
    let Ok(matrix_a_json) = serde_json::to_value(state.matrix_a) else {
        return;
    };
    let Ok(vector_b_json) = serde_json::to_value(state.vector_b) else {
        return;
    };

    if let Err(err) = sqlx::query(
        r#"
        INSERT INTO "RecommendationBanditState" (
            "segment",
            "sampleCount",
            "positiveCount",
            "negativeCount",
            "learnedWeights",
            "matrixA",
            "vectorB",
            "alpha",
            "avgReward",
            "updatedAt"
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, NOW())
        ON CONFLICT ("segment") DO UPDATE SET
            "sampleCount" = EXCLUDED."sampleCount",
            "positiveCount" = EXCLUDED."positiveCount",
            "negativeCount" = EXCLUDED."negativeCount",
            "learnedWeights" = EXCLUDED."learnedWeights",
            "matrixA" = EXCLUDED."matrixA",
            "vectorB" = EXCLUDED."vectorB",
            "alpha" = EXCLUDED."alpha",
            "avgReward" = EXCLUDED."avgReward",
            "updatedAt" = NOW()
        "#,
    )
    .bind(truncate_chars(&state.segment, 40))
    .bind(state.sample_count)
    .bind(state.positive_count)
    .bind(state.negative_count)
    .bind(weights_json)
    .bind(matrix_a_json)
    .bind(vector_b_json)
    .bind(state.alpha)
    .bind(state.avg_reward)
    .execute(pool)
    .await
    {
        warn!(segment = %state.segment, error = %err, "Failed persisting RecommendationBanditState");
    }
}

pub async fn fetch_existing_user_snapshot(
    pool: &PgPool,
    user_id: i32,
) -> Result<Option<ExistingUserSnapshot>> {
    let row = sqlx::query(
        r#"
        SELECT
            "status"::text AS status,
            "readerArchetype",
            "personalFeedbackText",
            "discoveryTip",
            "items",
            "modelUsed"
        FROM "UserRecommendationSnapshot"
        WHERE "userId" = $1
        "#,
    )
    .bind(user_id)
    .fetch_optional(pool)
    .await?;

    let Some(r) = row else {
        return Ok(None);
    };
    let items_val: serde_json::Value = r.get("items");
    let items: Vec<StoredRecommendationItem> =
        serde_json::from_value(items_val).unwrap_or_default();

    Ok(Some(ExistingUserSnapshot {
        status: r.get("status"),
        reader_archetype: r.get("readerArchetype"),
        personal_feedback_text: r.get("personalFeedbackText"),
        discovery_tip: r.get("discoveryTip"),
        items,
        model_used: r.get("modelUsed"),
    }))
}

pub async fn upsert_user_snapshot(
    pool: &PgPool,
    user_id: i32,
    status: &str,
    reader_archetype: &str,
    personal_feedback_text: &str,
    discovery_tip: &str,
    taste_dna_axes: &TasteDnaAxes,
    items: &[StoredRecommendationItem],
    model_used: &str,
    generated_at: DateTime<Utc>,
    expires_at: DateTime<Utc>,
) -> Result<()> {
    let safe_archetype = truncate_chars(reader_archetype, 120);
    let safe_tip = truncate_chars(discovery_tip, 500);
    let safe_model = truncate_chars(model_used, 80);
    let axes_json = serde_json::to_value(taste_dna_axes)?;
    let items_json = serde_json::to_value(items)?;

    sqlx::query(
        r#"
        INSERT INTO "UserRecommendationSnapshot" (
            "userId",
            "status",
            "readerArchetype",
            "personalFeedbackText",
            "discoveryTip",
            "tasteDnaAxes",
            "items",
            "signalVersion",
            "modelUsed",
            "generatedAt",
            "expiresAt",
            "createdAt",
            "updatedAt"
        )
        VALUES ($1, $2::"RecommendationSnapshotStatus", $3, $4, $5, $6, $7, 1, $8, $9, $10, NOW(), NOW())
        ON CONFLICT ("userId") DO UPDATE SET
            "status" = EXCLUDED."status",
            "readerArchetype" = EXCLUDED."readerArchetype",
            "personalFeedbackText" = EXCLUDED."personalFeedbackText",
            "discoveryTip" = EXCLUDED."discoveryTip",
            "tasteDnaAxes" = EXCLUDED."tasteDnaAxes",
            "items" = EXCLUDED."items",
            "signalVersion" = "UserRecommendationSnapshot"."signalVersion" + 1,
            "modelUsed" = EXCLUDED."modelUsed",
            "generatedAt" = EXCLUDED."generatedAt",
            "expiresAt" = EXCLUDED."expiresAt",
            "updatedAt" = NOW()
        "#,
    )
    .bind(user_id)
    .bind(status)
    .bind(&safe_archetype)
    .bind(personal_feedback_text)
    .bind(&safe_tip)
    .bind(axes_json)
    .bind(items_json)
    .bind(&safe_model)
    .bind(generated_at.naive_utc())
    .bind(expires_at.naive_utc())
    .execute(pool)
    .await
    .context("Failed upserting UserRecommendationSnapshot")?;

    Ok(())
}

fn sample_evenly_pairs(items: &[(i32, String)], max_count: usize) -> Vec<(i32, String)> {
    if items.len() <= max_count {
        return items.to_vec();
    }
    if max_count == 0 {
        return Vec::new();
    }
    let step = items.len() as f64 / max_count as f64;
    (0..max_count)
        .map(|i| items[(i as f64 * step).floor() as usize].clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_sampler_takes_all_images_for_short_one_chapter_series() {
        let ch1 = ChapterImagesGroup {
            chapter_id: 1,
            title: "Başlangıç".into(),
            urls: (1..=10).map(|i| format!("https://cdn/ch1-{i}.webp")).collect(),
        };
        let (urls, ch_count) = select_adaptive_series_images(Some("https://cdn/cover.webp"), &[ch1], 30);
        assert_eq!(urls.len(), 11);
        assert_eq!(ch_count, 1);
    }

    #[test]
    fn adaptive_sampler_skips_cover_ch1_and_spreads_across_60_page_series() {
        let mut chapters = vec![ChapterImagesGroup {
            chapter_id: 1,
            title: "Bölüm 1: Kapak Resmi".into(),
            urls: vec!["https://cdn/ch1-cover.webp".into()],
        }];
        for i in 2..=60 {
            chapters.push(ChapterImagesGroup {
                chapter_id: i,
                title: format!("Bölüm 1: Sayfa {}", i - 1),
                urls: vec![format!("https://cdn/page-{i}.webp")],
            });
        }
        let (urls, ch_count) = select_adaptive_series_images(Some("https://cdn/cover.webp"), &chapters, 30);
        assert_eq!(urls.len(), 30);
        assert_eq!(ch_count, 29);
        assert!(!urls.iter().any(|u| u.contains("ch1-cover")));
        assert!(urls.iter().any(|u| u.contains("page-2")));
        assert!(urls.iter().any(|u| u.contains("page-5")));
        assert!(urls.iter().any(|u| u.contains("page-50") || u.contains("page-55") || u.contains("page-58")));
    }

    #[test]
    fn adaptive_sampler_keeps_disclaimer_page0_only_once_on_multi_image_series() {
        let chapters: Vec<ChapterImagesGroup> = (1..=6)
            .map(|c| ChapterImagesGroup {
                chapter_id: c,
                title: format!("Bölüm {c}"),
                urls: (0..10).map(|p| format!("https://cdn/ch{c}-p{p}.webp")).collect(),
            })
            .collect();
        let (urls, _) = select_adaptive_series_images(Some("https://cdn/cover.webp"), &chapters, 30);
        assert_eq!(urls.len(), 30);
        assert!(urls.iter().any(|u| u == "https://cdn/ch1-p0.webp"));
        assert!(!urls.iter().any(|u| u == "https://cdn/ch2-p0.webp"));
        assert!(!urls.iter().any(|u| u == "https://cdn/ch3-p0.webp"));
    }

    #[test]
    fn effective_creators_excludes_owner_publisher_account() {
        let owner_roles = vec!["USER".to_string(), "OWNER".to_string()];
        assert_eq!(resolve_effective_creators(2, &owner_roles, &[77]), vec![77]);
        assert!(resolve_effective_creators(2, &owner_roles, &[]).is_empty());
        let user_roles = vec!["USER".to_string()];
        assert_eq!(resolve_effective_creators(14, &user_roles, &[99]), vec![99, 14]);
    }

    #[test]
    fn truncate_chars_handles_multibyte_turkish_safely() {
        let s = "Çizgi roman tarzında karanlık, gotik ve detaylı gölgelendirme ağırlıklı özgün yerli çizim üslubu";
        let truncated = truncate_chars(s, 20);
        assert_eq!(truncated.chars().count(), 20);
        assert_eq!(truncate_chars("  Kısa  ", 64), "Kısa");
    }
}
