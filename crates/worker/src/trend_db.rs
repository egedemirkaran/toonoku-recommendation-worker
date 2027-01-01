use crate::db::{resolve_effective_creators, truncate_chars};
use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDateTime, Utc};
use sqlx::{PgPool, Row};
use std::collections::HashMap;
use tracing::warn;
use trend_engine::{
    TrendActorEvent, TrendBanditObservation, TrendBanditState, TrendEngineOutput, TrendEventKind,
    TrendSeriesInput, TREND_DIM,
};

fn elapsed_hours(now: DateTime<Utc>, dt: NaiveDateTime) -> f64 {
    ((now - dt.and_utc()).num_minutes().max(0) as f64) / 60.0
}

/// Fetches all verified, public series metadata + format density + retention + APPROVED-only reports + prior trend history.
pub async fn fetch_trend_series_inputs(pool: &PgPool) -> Result<Vec<TrendSeriesInput>> {
    let now = Utc::now();

    let rows = sqlx::query(
        r#"
        SELECT
            s."id",
            s."slug",
            s."title",
            s."status"::text AS status,
            ARRAY(SELECT unnest(s."genres")::text) AS genres,
            s."authorId",
            ARRAY(SELECT unnest(u."roles")::text) AS author_roles,
            ARRAY(
                SELECT sc."userId"
                FROM "SeriesCollaboration" sc
                WHERE sc."seriesId" = s."id" AND sc."status" = 'ACCEPTED'
            ) AS collaborator_ids,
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
            ) AS latest_chapter_at,
            COALESCE(p."estimatedPanelsPerImage", 2.5::float8) AS estimated_panels_per_image,
            (
                SELECT COUNT(*)::bigint
                FROM "Report" r
                WHERE r."reportedSeriesId" = s."id"
                  AND r."status" = 'APPROVED'
            ) AS approved_reports_count
        FROM "Series" s
        INNER JOIN "User" u ON u."id" = s."authorId"
        LEFT JOIN "SeriesAiProfile" p ON p."seriesId" = s."id"
        WHERE s."deletedAt" IS NULL
          AND s."verified" = true
          AND s."unlisted" = false
        ORDER BY s."id" ASC
        "#,
    )
    .fetch_all(pool)
    .await
    .context("Failed fetching series inputs for trend engine")?;

    // Bot-filtered Ch1, Ch2, Ch5 unique readers for format-fair Empirical Bayes retention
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
                      AND COALESCE(v."ipAddress", '') NOT LIKE '157.55.%'
                      AND COALESCE(v."ipAddress", '') NOT LIKE '40.77.%'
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
        retention_map.insert(
            r.get("seriesId"),
            (r.get("ch1_readers"), r.get("ch2_readers"), r.get("ch5_readers")),
        );
    }

    // Fetch latest TrendingSeries snapshot (rank + score) + consecutive Top-3 streak over last 14 days
    let prev_snapshot_rows = sqlx::query(
        r#"
        WITH latest_ts AS (
            SELECT MAX("createdAt") AS ts FROM "TrendingSeries"
        )
        SELECT t."seriesId", t."rank", t."score"
        FROM "TrendingSeries" t
        INNER JOIN latest_ts l ON t."createdAt" = l.ts
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let mut prev_map: HashMap<i32, (Option<i32>, Option<f64>)> = HashMap::new();
    for r in prev_snapshot_rows {
        let sid: i32 = r.get("seriesId");
        let rank: Option<i32> = r.get("rank");
        let score: f64 = r.get("score");
        prev_map.insert(sid, (rank, Some(score)));
    }

    // Estimate consecutive Top-3 hours per series from recent snapshots
    let top3_history_rows = sqlx::query(
        r#"
        SELECT "seriesId", "rank", "createdAt"
        FROM "TrendingSeries"
        WHERE "createdAt" >= NOW() - INTERVAL '14 days'
        ORDER BY "seriesId" ASC, "createdAt" DESC
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let mut top3_hours_map: HashMap<i32, f64> = HashMap::new();
    let mut streak_broken: HashMap<i32, bool> = HashMap::new();
    let mut earliest_top3: HashMap<i32, NaiveDateTime> = HashMap::new();
    for r in top3_history_rows {
        let sid: i32 = r.get("seriesId");
        if *streak_broken.get(&sid).unwrap_or(&false) {
            continue;
        }
        let rank: Option<i32> = r.get("rank");
        let created_at: NaiveDateTime = r.get("createdAt");
        if rank.map(|rk| rk <= 3).unwrap_or(false) {
            earliest_top3.insert(sid, created_at);
        } else {
            streak_broken.insert(sid, true);
        }
    }
    for (sid, first_ts) in earliest_top3 {
        top3_hours_map.insert(sid, elapsed_hours(now, first_ts));
    }

    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let sid: i32 = r.get("id");
        let chapters_count: i64 = r.get("chapters_count");
        let total_images_count: i64 = r.get("total_images_count");
        let avg_images = if chapters_count > 0 {
            (total_images_count as f64) / (chapters_count as f64)
        } else {
            1.0
        };
        let author_id: i32 = r.get("authorId");
        let author_roles: Vec<String> = r.get("author_roles");
        let collab_ids: Vec<i32> = r.get("collaborator_ids");
        let effective_creator_ids = resolve_effective_creators(author_id, &author_roles, &collab_ids);
        let latest_ch_age = r
            .get::<Option<NaiveDateTime>, _>("latest_chapter_at")
            .map(|dt| elapsed_hours(now, dt));

        let (ch1, ch2, ch5) = retention_map.get(&sid).copied().unwrap_or((0.0, 0.0, 0.0));
        let target_readers = if avg_images <= 2.0 && chapters_count >= 5 {
            ch5
        } else {
            ch2
        };

        let (previous_rank, previous_score) = prev_map.get(&sid).copied().unwrap_or((None, None));
        let consecutive_top3_hours = top3_hours_map.get(&sid).copied().unwrap_or(0.0);

        out.push(TrendSeriesInput {
            series_id: sid,
            slug: r.get("slug"),
            title: r.get("title"),
            status: r.get("status"),
            genres: r.get("genres"),
            effective_creator_ids,
            chapters_count,
            avg_images_per_chapter: avg_images,
            estimated_panels_per_image: r.get("estimated_panels_per_image"),
            ch1_readers: ch1,
            target_readers,
            approved_reports_count: r.get("approved_reports_count"),
            latest_chapter_age_hours: latest_ch_age,
            previous_rank,
            previous_score,
            consecutive_top3_hours,
        });
    }

    Ok(out)
}

/// Fetches bot-filtered trailing 30-day interaction events (Telemetry, Views, Bookmarks, Likes, Comments).
pub async fn fetch_trend_events(pool: &PgPool) -> Result<Vec<TrendActorEvent>> {
    let now = Utc::now();
    let mut events: Vec<TrendActorEvent> = Vec::new();

    // 1. ChapterReadTelemetry (highest-fidelity reading signal: completed / partial / earlyBounce)
    let tel_rows = sqlx::query(
        r#"
        SELECT
            "seriesId",
            "userId",
            "maxScrollPct",
            "dwellSeconds",
            "completed",
            "earlyBounce",
            "lastReadAt"
        FROM "ChapterReadTelemetry"
        WHERE "lastReadAt" >= NOW() - INTERVAL '30 days'
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    for r in tel_rows {
        let sid: i32 = r.get("seriesId");
        let uid: i32 = r.get("userId");
        let scroll: i32 = r.get("maxScrollPct");
        let dwell: i32 = r.get("dwellSeconds");
        let completed: bool = r.get("completed");
        let early_bounce: bool = r.get("earlyBounce");
        let last_read: NaiveDateTime = r.get("lastReadAt");

        let kind = if completed {
            TrendEventKind::ReadCompleted
        } else if early_bounce {
            TrendEventKind::EarlyBounce
        } else if scroll >= 30 && dwell >= 20 {
            TrendEventKind::ReadPartial
        } else {
            continue;
        };

        events.push(TrendActorEvent {
            series_id: sid,
            actor_key: format!("u:{uid}"),
            kind,
            age_hours: elapsed_hours(now, last_read),
            dwell_seconds: dwell,
            max_scroll_pct: scroll,
        });
    }

    // 2. Bot-filtered Views (covers anonymous readers + chapters without telemetry)
    let view_rows = sqlx::query(
        r#"
        SELECT
            c."seriesId",
            CASE
                WHEN v."userId" IS NOT NULL THEN 'u:' || v."userId"::text
                ELSE 'ip:' || COALESCE(v."ipAddress", 'anon')
            END AS actor_key,
            v."createdAt"
        FROM "View" v
        INNER JOIN "Chapter" c ON c."id" = v."chapterId"
        WHERE v."createdAt" >= NOW() - INTERVAL '30 days'
          AND c."deletedAt" IS NULL
          AND (
              v."userId" IS NOT NULL
              OR (
                  COALESCE(v."ipAddress", '') NOT LIKE '2a03:2880:%'
                  AND COALESCE(v."ipAddress", '') NOT LIKE '66.249.%'
                  AND COALESCE(v."ipAddress", '') NOT LIKE '2001:4860:4801:%'
                  AND COALESCE(v."ipAddress", '') NOT LIKE '157.55.%'
                  AND COALESCE(v."ipAddress", '') NOT LIKE '40.77.%'
              )
          )
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    for r in view_rows {
        let sid: i32 = r.get("seriesId");
        let actor_key: String = r.get("actor_key");
        let created_at: NaiveDateTime = r.get("createdAt");
        events.push(TrendActorEvent {
            series_id: sid,
            actor_key,
            kind: TrendEventKind::ReadView,
            age_hours: elapsed_hours(now, created_at),
            dwell_seconds: 0,
            max_scroll_pct: 0,
        });
    }

    // 3. Bookmarks (series follows)
    let bm_rows = sqlx::query(
        r#"
        SELECT "seriesId", "userId", "createdAt"
        FROM "Bookmark"
        WHERE "createdAt" >= NOW() - INTERVAL '30 days'
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    for r in bm_rows {
        let sid: i32 = r.get("seriesId");
        let uid: i32 = r.get("userId");
        let created_at: NaiveDateTime = r.get("createdAt");
        events.push(TrendActorEvent {
            series_id: sid,
            actor_key: format!("u:{uid}"),
            kind: TrendEventKind::Bookmark,
            age_hours: elapsed_hours(now, created_at),
            dwell_seconds: 0,
            max_scroll_pct: 0,
        });
    }

    // 4. Chapter Likes & Dislikes
    let like_rows = sqlx::query(
        r#"
        SELECT c."seriesId", l."userId", l."type"::text AS like_type, l."createdAt"
        FROM "Like" l
        INNER JOIN "Chapter" c ON c."id" = l."chapterId"
        WHERE l."createdAt" >= NOW() - INTERVAL '30 days'
          AND l."chapterId" IS NOT NULL
          AND c."deletedAt" IS NULL
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    for r in like_rows {
        let sid: i32 = r.get("seriesId");
        let uid: i32 = r.get("userId");
        let like_type: String = r.get("like_type");
        let created_at: NaiveDateTime = r.get("createdAt");
        events.push(TrendActorEvent {
            series_id: sid,
            actor_key: format!("u:{uid}"),
            kind: if like_type == "DISLIKE" {
                TrendEventKind::Dislike
            } else {
                TrendEventKind::Like
            },
            age_hours: elapsed_hours(now, created_at),
            dwell_seconds: 0,
            max_scroll_pct: 0,
        });
    }

    // 5. Comments
    let comment_rows = sqlx::query(
        r#"
        SELECT COALESCE(cm."seriesId", ch."seriesId") AS sid, cm."authorId", cm."createdAt"
        FROM "Comment" cm
        LEFT JOIN "Chapter" ch ON ch."id" = cm."chapterId"
        WHERE cm."createdAt" >= NOW() - INTERVAL '30 days'
          AND cm."deletedAt" IS NULL
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    for r in comment_rows {
        let sid: Option<i32> = r.get("sid");
        let uid: i32 = r.get("authorId");
        let created_at: NaiveDateTime = r.get("createdAt");
        if let Some(series_id) = sid {
            events.push(TrendActorEvent {
                series_id,
                actor_key: format!("u:{uid}"),
                kind: TrendEventKind::Comment,
                age_hours: elapsed_hours(now, created_at),
                dwell_seconds: 0,
                max_scroll_pct: 0,
            });
        }
    }

    Ok(events)
}

/// Loads rewarded homepage Trending impressions for online 4-dim LinUCB learning.
/// Gracefully returns empty Vec if `TrendingImpression` is not yet migrated.
pub async fn fetch_trend_bandit_observations(pool: &PgPool) -> Result<Vec<TrendBanditObservation>> {
    let rows = match sqlx::query(
        r#"
        SELECT
            "featureVector",
            CASE
                WHEN "reward" IS NOT NULL THEN "reward"
                ELSE -0.05::float8
            END AS effective_reward
        FROM "TrendingImpression"
        WHERE (
            "reward" IS NOT NULL
            OR (
                "clicked" = false
                AND "shownAt" <= NOW() - INTERVAL '48 hours'
            )
        )
        AND "shownAt" >= NOW() - INTERVAL '60 days'
        ORDER BY "shownAt" DESC
        LIMIT 5000
        "#,
    )
    .fetch_all(pool)
    .await
    {
        Ok(r) => r,
        Err(err) => {
            warn!(error = %err, "TrendingImpression unavailable for Trend LinUCB; using priors");
            return Ok(Vec::new());
        }
    };

    let mut obs = Vec::with_capacity(rows.len());
    for r in rows {
        let fv_val: serde_json::Value = r.get("featureVector");
        let reward: f64 = r.get("effective_reward");
        if let Ok(vec) = serde_json::from_value::<Vec<f64>>(fv_val) {
            if vec.len() == TREND_DIM && vec.iter().all(|v| v.is_finite()) && reward.is_finite() {
                let mut features = [0.0_f64; TREND_DIM];
                features.copy_from_slice(&vec);
                obs.push(TrendBanditObservation { features, reward });
            }
        }
    }
    Ok(obs)
}

/// Returns age in seconds of the latest TrendingSeries snapshot, if any.
pub async fn latest_trend_snapshot_age_seconds(pool: &PgPool) -> Option<i64> {
    let row = sqlx::query(r#"SELECT MAX("createdAt") AS ts FROM "TrendingSeries""#)
        .fetch_optional(pool)
        .await
        .ok()??;
    let ts: Option<NaiveDateTime> = row.get("ts");
    ts.map(|ndt| (Utc::now() - ndt.and_utc()).num_seconds().max(0))
}

/// Persists a fresh TrendingSeries snapshot batch (up to 100 series) with ONE shared `createdAt`
/// so backend `/series/home` atomically reads the latest snapshot.
/// Falls back gracefully to the legacy 6-column insert if `badgeKind/badgeLabel/metrics` aren't migrated yet.
pub async fn persist_trend_snapshot(pool: &PgPool, output: &TrendEngineOutput) -> Result<()> {
    if output.rankings.is_empty() {
        return Ok(());
    }
    let batch_ts = output.computed_at.naive_utc();
    let top_rows = &output.rankings[..output.rankings.len().min(100)];

    // Try rich insert (with badgeKind, badgeLabel, metrics) inside a transaction first
    let mut tx = pool.begin().await?;
    let mut rich_ok = true;
    for item in top_rows {
        let metrics_json = serde_json::json!({
            "badgeMetric": item.badge.metric,
            "featureVector": item.feature_vector,
            "ucbBonus": item.ucb_bonus,
            "verifiedHeat": item.verified_heat,
            "burstZ": item.burst_z,
            "stickiness": item.stickiness,
            "uniqueActors24h": item.unique_actors_24h,
            "actorEntropy": item.actor_entropy,
        });
        let res = sqlx::query(
            r#"
            INSERT INTO "TrendingSeries" (
                "seriesId", "score", "rank", "previousRank",
                "badgeKind", "badgeLabel", "metrics",
                "createdAt", "updatedAt"
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $8)
            "#,
        )
        .bind(item.series_id)
        .bind(item.score)
        .bind(item.rank)
        .bind(item.previous_rank)
        .bind(truncate_chars(&item.badge.kind, 32))
        .bind(truncate_chars(&item.badge.label, 64))
        .bind(metrics_json)
        .bind(batch_ts)
        .execute(&mut *tx)
        .await;

        if let Err(err) = res {
            warn!(error = %err, "Rich TrendingSeries insert failed (columns not migrated yet?); falling back to classic columns");
            rich_ok = false;
            break;
        }
    }

    if rich_ok {
        tx.commit().await?;
    } else {
        let _ = tx.rollback().await;
        let mut fallback_tx = pool.begin().await?;
        for item in top_rows {
            sqlx::query(
                r#"
                INSERT INTO "TrendingSeries" ("seriesId", "score", "rank", "previousRank", "createdAt", "updatedAt")
                VALUES ($1, $2, $3, $4, $5, $5)
                "#,
            )
            .bind(item.series_id)
            .bind(item.score)
            .bind(item.rank)
            .bind(item.previous_rank)
            .bind(batch_ts)
            .execute(&mut *fallback_tx)
            .await
            .context("Failed inserting fallback TrendingSeries row")?;
        }
        fallback_tx.commit().await?;
    }

    // Prune snapshots older than 30 days so table stays compact
    let _ = sqlx::query(
        r#"DELETE FROM "TrendingSeries" WHERE "createdAt" < NOW() - INTERVAL '30 days'"#,
    )
    .execute(pool)
    .await;

    // Persist Trend LinUCB bandit state into RecommendationBanditState ("trending" segment)
    upsert_trend_bandit_state(pool, &output.bandit_state).await;

    Ok(())
}

async fn upsert_trend_bandit_state(pool: &PgPool, state: &TrendBanditState) {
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
            "segment", "sampleCount", "positiveCount", "negativeCount",
            "learnedWeights", "matrixA", "vectorB", "alpha", "avgReward", "updatedAt"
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
        warn!(error = %err, "Failed persisting Trend LinUCB state");
    }
}
