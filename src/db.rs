use crate::types::{
    CatalogSeriesEntry, SeriesAiProfileData, SeriesMetadata, StoredRecommendationItem,
    TasteDnaAxes, UserPreferencesRow, UserSignal, UserSignalBundle,
};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use sqlx::{PgPool, Row};
use std::collections::{HashMap, HashSet};

pub struct SeriesSampleInput {
    pub meta: SeriesMetadata,
    pub chapter_titles: Vec<String>,
    pub sampled_image_urls: Vec<String>,
    pub sampled_chapters_count: i32,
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
            ARRAY(SELECT unnest(s."genres")::text) AS genres,
            s."authorId",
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
            ) AS latest_chapter_at
        FROM "Series" s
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

    let meta = SeriesMetadata {
        id: row.get("id"),
        slug: row.get("slug"),
        title: row.get("title"),
        synopsis: row.get("synopsis"),
        genres: row.get::<Vec<String>, _>("genres"),
        author_id: row.get("authorId"),
        cover_url: row.get("cover_url"),
        banner_url: row.get("banner_url"),
        chapters_count: row.get("chapters_count"),
        latest_chapter_at: row.get("latest_chapter_at"),
    };

    // Fetch up to first 30 chapter titles for rolling context + sample pages from chapters 1..3
    let chapter_rows = sqlx::query(
        r#"
        SELECT "id", "title", "order"
        FROM "Chapter"
        WHERE "seriesId" = $1
          AND "deletedAt" IS NULL
          AND "verified" = true
          AND "isPublished" = true
        ORDER BY "order" ASC
        LIMIT 30
        "#,
    )
    .bind(series_id)
    .fetch_all(pool)
    .await
    .context("Failed querying chapters for profiling")?;

    let chapter_titles: Vec<String> = chapter_rows
        .iter()
        .map(|r| {
            let order: f64 = r.get("order");
            let title: String = r.get("title");
            format!("Bölüm {}: {}", order, title)
        })
        .collect();

    let first_three_ids: Vec<i32> = chapter_rows
        .iter()
        .take(3)
        .map(|r| r.get::<i32, _>("id"))
        .collect();

    let mut sampled_image_urls: Vec<String> = Vec::new();
    if let Some(cover) = &meta.cover_url {
        sampled_image_urls.push(cover.clone());
    } else if let Some(banner) = &meta.banner_url {
        sampled_image_urls.push(banner.clone());
    }

    for chap_id in &first_three_ids {
        let img_rows = sqlx::query(
            r#"
            SELECT "url"
            FROM "Image"
            WHERE "chapterId" = $1
            ORDER BY "order" ASC
            "#,
        )
        .bind(chap_id)
        .fetch_all(pool)
        .await
        .unwrap_or_default();

        let urls: Vec<String> = img_rows.into_iter().map(|r| r.get("url")).collect();
        // Evenly sample up to 4 pages per chapter (chapters 1..3 -> max 12 pages)
        for sampled in sample_evenly(&urls, 4) {
            if sampled_image_urls.len() < 12 {
                sampled_image_urls.push(sampled);
            }
        }
    }

    Ok(Some(SeriesSampleInput {
        meta,
        chapter_titles,
        sampled_image_urls,
        sampled_chapters_count: first_three_ids.len() as i32,
    }))
}

pub async fn fetch_existing_profile_hash(
    pool: &PgPool,
    series_id: i32,
) -> Result<Option<(String, i32)>> {
    let row = sqlx::query(
        r#"
        SELECT "contentHash", "sampledChaptersCount"
        FROM "SeriesAiProfile"
        WHERE "seriesId" = $1
        "#,
    )
    .bind(series_id)
    .fetch_optional(pool)
    .await?;

    Ok(row.map(|r| (r.get("contentHash"), r.get("sampledChaptersCount"))))
}

pub async fn upsert_series_ai_profile(pool: &PgPool, profile: &SeriesAiProfileData) -> Result<()> {
    sqlx::query(
        r#"
        INSERT INTO "SeriesAiProfile" (
            "seriesId",
            "contentHash",
            "sampledChaptersCount",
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
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,NOW(),NOW())
        ON CONFLICT ("seriesId") DO UPDATE SET
            "contentHash" = EXCLUDED."contentHash",
            "sampledChaptersCount" = EXCLUDED."sampledChaptersCount",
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
    .bind(&profile.content_hash)
    .bind(profile.sampled_chapters_count)
    .bind(&profile.tropes)
    .bind(&profile.moods)
    .bind(&profile.art_style)
    .bind(&profile.pacing)
    .bind(&profile.protagonist_type)
    .bind(&profile.maturity_level)
    .bind(profile.darkness_score)
    .bind(profile.humor_score)
    .bind(profile.romance_score)
    .bind(profile.action_score)
    .bind(profile.emotional_score)
    .bind(&profile.spoiler_free_summary)
    .bind(&profile.embedding)
    .bind(&profile.model_version)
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
            ARRAY(SELECT unnest(s."genres")::text) AS genres,
            s."authorId",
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
            (SELECT COUNT(*)::bigint FROM "Bookmark" b WHERE b."seriesId" = s."id") AS bookmark_count
        FROM "Series" s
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

    // Compute Ch1 -> Ch2 retention across series in one lightweight aggregate
    let retention_rows = sqlx::query(
        r#"
        WITH ch_views AS (
            SELECT
                c."seriesId",
                c."order",
                COUNT(DISTINCT COALESCE(v."userId"::text, v."ipAddress"))::float8 AS readers
            FROM "Chapter" c
            INNER JOIN "View" v ON v."chapterId" = c."id"
            WHERE c."deletedAt" IS NULL AND c."order" IN (1, 2)
            GROUP BY c."seriesId", c."order"
        )
        SELECT
            v1."seriesId",
            CASE WHEN v1.readers > 0 THEN LEAST(1.0, COALESCE(v2.readers, 0) / v1.readers) ELSE 0.38 END AS retention,
            v1.readers AS ch1_readers
        FROM ch_views v1
        LEFT JOIN ch_views v2 ON v2."seriesId" = v1."seriesId" AND v2."order" = 2
        WHERE v1."order" = 1
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let mut retention_map: HashMap<i32, (f64, f64)> = HashMap::new();
    for r in retention_rows {
        let sid: i32 = r.get("seriesId");
        let ret: f64 = r.get("retention");
        let ch1: f64 = r.get("ch1_readers");
        retention_map.insert(sid, (ret, ch1));
    }

    let mut entries = Vec::with_capacity(rows.len());
    for r in rows {
        let series_id: i32 = r.get("id");
        let bookmark_count: i64 = r.get("bookmark_count");
        let (retention, ch1_readers) = retention_map.get(&series_id).copied().unwrap_or((0.38, 10.0));
        let bookmark_ratio = if ch1_readers > 0.0 {
            (bookmark_count as f64 / ch1_readers).clamp(0.0, 1.0)
        } else {
            0.15
        };

        entries.push(CatalogSeriesEntry {
            meta: SeriesMetadata {
                id: series_id,
                slug: r.get("slug"),
                title: r.get("title"),
                synopsis: r.get("synopsis"),
                genres: r.get("genres"),
                author_id: r.get("authorId"),
                cover_url: r.get("cover_url"),
                banner_url: r.get("banner_url"),
                chapters_count: r.get("chapters_count"),
                latest_chapter_at: r.get("latest_chapter_at"),
            },
            profile: SeriesAiProfileData {
                series_id,
                content_hash: r.get("contentHash"),
                sampled_chapters_count: r.get("sampledChaptersCount"),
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
            ch1_to_ch2_retention: retention,
            bookmark_ratio,
        });
    }

    Ok(entries)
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
        let fav_ids: Vec<i32> = fav_row.get("favoriteSeriesIds");
        for sid in fav_ids {
            read_series_set.insert(sid);
            signals.push(UserSignal {
                series_id: sid,
                weight: 3.0,
                age_days: 0.0,
                is_negative: false,
            });
        }
    }

    // 2. ChapterReadTelemetry (completed +2.2, earlyBounce -1.2)
    let tel_rows = sqlx::query(
        r#"
        SELECT "seriesId", "completed", "earlyBounce", "lastReadAt"
        FROM "ChapterReadTelemetry"
        WHERE "userId" = $1
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in tel_rows {
        let sid: i32 = r.get("seriesId");
        let completed: bool = r.get("completed");
        let early_bounce: bool = r.get("earlyBounce");
        let last_read: DateTime<Utc> = r.get("lastReadAt");
        let age_days = (now - last_read).num_days().max(0) as f64;
        read_series_set.insert(sid);
        if completed {
            signals.push(UserSignal {
                series_id: sid,
                weight: 2.2,
                age_days,
                is_negative: false,
            });
        } else if early_bounce {
            signals.push(UserSignal {
                series_id: sid,
                weight: 1.2,
                age_days,
                is_negative: true,
            });
        }
    }

    // 3. Historical Views (completed/read signal +1.0)
    let view_rows = sqlx::query(
        r#"
        SELECT c."seriesId", MAX(v."createdAt") AS last_seen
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
        let last_seen: DateTime<Utc> = r.get("last_seen");
        read_series_set.insert(sid);
        signals.push(UserSignal {
            series_id: sid,
            weight: 1.0,
            age_days: (now - last_seen).num_days().max(0) as f64,
            is_negative: false,
        });
    }

    // 4. Bookmarks (+2.0)
    let bookmark_rows = sqlx::query(
        r#"SELECT "seriesId", "createdAt" FROM "Bookmark" WHERE "userId" = $1"#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in bookmark_rows {
        let sid: i32 = r.get("seriesId");
        let created_at: DateTime<Utc> = r.get("createdAt");
        signals.push(UserSignal {
            series_id: sid,
            weight: 2.0,
            age_days: (now - created_at).num_days().max(0) as f64,
            is_negative: false,
        });
    }

    // 5. Chapter Likes (+1.5) & Dislikes (-2.5)
    let like_rows = sqlx::query(
        r#"
        SELECT c."seriesId", l."type"::text AS like_type, l."createdAt"
        FROM "Like" l
        INNER JOIN "Chapter" c ON c."id" = l."chapterId"
        WHERE l."userId" = $1 AND l."chapterId" IS NOT NULL
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    for r in like_rows {
        let sid: i32 = r.get("seriesId");
        let like_type: String = r.get("like_type");
        let created_at: DateTime<Utc> = r.get("createdAt");
        let is_dislike = like_type == "DISLIKE";
        signals.push(UserSignal {
            series_id: sid,
            weight: if is_dislike { 2.5 } else { 1.5 },
            age_days: (now - created_at).num_days().max(0) as f64,
            is_negative: is_dislike,
        });
    }

    // 6. Comments (+1.3)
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
        let created_at: DateTime<Utc> = r.get("created_at");
        if let Some(series_id) = sid {
            signals.push(UserSignal {
                series_id,
                weight: 1.3,
                age_days: (now - created_at).num_days().max(0) as f64,
                is_negative: false,
            });
        }
    }

    // 7. Creator follows
    let follow_rows = sqlx::query(
        r#"SELECT "followeeId" FROM "Follower" WHERE "followerId" = $1"#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;
    let followed_creator_ids: Vec<i32> = follow_rows.into_iter().map(|r| r.get("followeeId")).collect();

    // 8. RecommendationFeedback (NOT_INTERESTED = -3.0 + cooldown exclusion)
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
        let cooldown: Option<DateTime<Utc>> = r.get("cooldownUntil");
        let updated_at: DateTime<Utc> = r.get("updatedAt");
        if action == "NOT_INTERESTED" {
            if cooldown.map(|dt| dt > now).unwrap_or(true) {
                dismissed_series_ids.push(sid);
            }
            signals.push(UserSignal {
                series_id: sid,
                weight: 3.0,
                age_days: (now - updated_at).num_days().max(0) as f64,
                is_negative: true,
            });
        } else if action == "INTERESTED" {
            signals.push(UserSignal {
                series_id: sid,
                weight: 1.5,
                age_days: (now - updated_at).num_days().max(0) as f64,
                is_negative: false,
            });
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
        read_series_ids: read_series_set.into_iter().collect(),
        dismissed_series_ids,
        followed_creator_ids,
        preferences,
    })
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
    .bind(reader_archetype)
    .bind(personal_feedback_text)
    .bind(discovery_tip)
    .bind(axes_json)
    .bind(items_json)
    .bind(model_used)
    .bind(generated_at)
    .bind(expires_at)
    .execute(pool)
    .await
    .context("Failed upserting UserRecommendationSnapshot")?;

    Ok(())
}

fn sample_evenly(items: &[String], max_count: usize) -> Vec<String> {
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
