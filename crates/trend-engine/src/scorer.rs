use crate::attention::aggregate_series_attention;
use crate::bandit::{fit_trend_linucb, invert_4x4, robust_normalize_column, score_trend_linucb};
use crate::burst::compute_breakout_burst_scores;
use crate::quality::{compute_series_quality, TrendQualityPriors};
use crate::slate::{
    apply_hysteresis, apply_soft_slate_diversity, build_trend_badge,
    compute_peak_saturation_multiplier,
};
use crate::types::{
    TrendActorEvent, TrendBanditObservation, TrendEngineOutput, TrendRankedItem, TrendSeriesInput,
    TREND_DIM, TREND_FEATURE_NAMES,
};
use chrono::Utc;
use std::collections::HashMap;

/// Full 7-Layer Self-Calibrating Dynamic Trend Engine:
/// 1. Anti-Bot & Format-Fair Effective Attention Units (panel density + diminishing returns + actor entropy)
/// 2. Diurnal-Normalized Empirical Bayes Poisson-Gamma Breakout Z-Score
/// 3. Hawkes Event-Driven Exponential Decay (activity age, NOT chapter publication age)
/// 4. Anti-Clickbait Stickiness (EB Retention + Bounce Brake + Wilson 95% LB + APPROVED-only reports)
/// 5. Scale-Invariant Robust Z-Score (Median+MAD) Fusion + Online 4-dim Contextual LinUCB
/// 6. Peak Saturation Decay + EMA Hysteresis + Soft Creator/Genre Diversity
/// 7. Explainable "Neden Trend?" Badge Generation
pub fn compute_trending(
    series_list: &[TrendSeriesInput],
    events: &[TrendActorEvent],
    bandit_observations: &[TrendBanditObservation],
) -> TrendEngineOutput {
    let now = Utc::now();
    let bandit_state = fit_trend_linucb(bandit_observations);
    let a_inv = invert_4x4(&bandit_state.matrix_a);

    // Filter eligible public series (published chapters > 0 and not CANCELLED)
    let eligible: Vec<&TrendSeriesInput> = series_list
        .iter()
        .filter(|s| s.chapters_count > 0 && !s.status.eq_ignore_ascii_case("CANCELLED"))
        .collect();

    if eligible.is_empty() {
        return TrendEngineOutput {
            computed_at: now,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            active_weights: bandit_state.learned_weights,
            feature_names: TREND_FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
            bandit_state,
            total_series_evaluated: 0,
            total_events_processed: events.len(),
            rankings: Vec::new(),
        };
    }

    let series_map: HashMap<i32, &TrendSeriesInput> =
        eligible.iter().map(|&s| (s.series_id, s)).collect();

    // Layers 1 & 3: Verified Attention + Anti-Brigading + Hawkes Decay
    let attention_map = aggregate_series_attention(&series_map, events);

    // Layer 2: Diurnal-Normalized Poisson-Gamma Breakout Z-Score & Actor Growth
    let burst_map = compute_breakout_burst_scores(&attention_map);

    // Layer 4: Anti-Clickbait Stickiness & Quality Priors
    let quality_priors = TrendQualityPriors::compute(series_list);

    struct RawSeriesRow<'a> {
        series: &'a TrendSeriesInput,
        heat_log: f64,
        verified_heat: f64,
        burst_z: f64,
        stickiness: f64,
        actor_growth: f64,
        unique_actors_24h: usize,
        unique_actors_7d: usize,
        actor_entropy: f64,
        early_bounce_rate: f64,
        wilson_like_lb: f64,
        retention_rate: f64,
        moderation_mult: f64,
    }

    let mut rows: Vec<RawSeriesRow<'_>> = Vec::with_capacity(eligible.len());
    for &series in &eligible {
        let att = attention_map
            .get(&series.series_id)
            .cloned()
            .unwrap_or_default();
        let (burst_z, actor_growth) = burst_map
            .get(&series.series_id)
            .copied()
            .unwrap_or((0.0, 0.0));
        let qual = compute_series_quality(series, &att, &quality_priors);

        // Log-compress heat so mega-giants don't squash mid-size breakouts while preserving order
        let heat_log = att.heat_eau.ln_1p();

        rows.push(RawSeriesRow {
            series,
            heat_log,
            verified_heat: att.heat_eau,
            burst_z,
            stickiness: qual.stickiness,
            actor_growth,
            unique_actors_24h: att.unique_actors_24h,
            unique_actors_7d: att.unique_actors_7d,
            actor_entropy: att.actor_entropy,
            early_bounce_rate: qual.early_bounce_rate,
            wilson_like_lb: qual.wilson_like_lb,
            retention_rate: qual.retention_rate,
            moderation_mult: qual.moderation_multiplier,
        });
    }

    // Layer 5A: Scale-Invariant Robust Z-Score (Median + MAD -> [0, 1]) across the catalog
    let norm_heat = robust_normalize_column(&rows.iter().map(|r| r.heat_log).collect::<Vec<_>>());
    let norm_burst = robust_normalize_column(&rows.iter().map(|r| r.burst_z).collect::<Vec<_>>());
    let norm_stick =
        robust_normalize_column(&rows.iter().map(|r| r.stickiness).collect::<Vec<_>>());
    let norm_growth =
        robust_normalize_column(&rows.iter().map(|r| r.actor_growth).collect::<Vec<_>>());

    struct ScoredTemp<'a> {
        row: RawSeriesRow<'a>,
        feature_vector: [f64; TREND_DIM],
        ucb_bonus: f64,
        saturation_mult: f64,
        raw_score: f64,
        final_score: f64,
    }

    let mut scored: Vec<ScoredTemp<'_>> = Vec::with_capacity(rows.len());
    for (idx, r) in rows.into_iter().enumerate() {
        let features = [
            round4(norm_heat[idx]),
            round4(norm_burst[idx]),
            round4(norm_stick[idx]),
            round4(norm_growth[idx]),
        ];

        // Layer 5B: Online LinUCB linear fusion + UCB exploration bonus
        let (linear, ucb_bonus) = score_trend_linucb(&bandit_state, a_inv.as_ref(), &features);

        // Activity gate: series with 0 verified attention over trailing 7d cannot float to Top-10 via quality prior alone
        let activity_gate = if r.verified_heat <= 0.01 && r.unique_actors_7d == 0 {
            0.20
        } else if r.unique_actors_7d < 2 {
            0.65
        } else {
            1.0
        };

        // Layer 6A: Peak Saturation Decay + Moderation Multiplier
        let saturation_mult =
            compute_peak_saturation_multiplier(r.series.consecutive_top3_hours, r.burst_z);
        let raw_score =
            ((linear + ucb_bonus) * activity_gate * saturation_mult * r.moderation_mult) * 100.0;

        // Layer 6B: EMA Hysteresis (only apply when previous score is on the same 0..100 scale)
        let prev_compatible = r
            .series
            .previous_score
            .filter(|&p| p > 0.0 && p <= 120.0);
        let final_score = apply_hysteresis(raw_score, prev_compatible);

        scored.push(ScoredTemp {
            row: r,
            feature_vector: features,
            ucb_bonus,
            saturation_mult,
            raw_score,
            final_score,
        });
    }

    // Initial sort by final_score descending
    scored.sort_by(|a, b| {
        b.final_score
            .total_cmp(&a.final_score)
            .then_with(|| b.row.unique_actors_24h.cmp(&a.row.unique_actors_24h))
            .then_with(|| a.row.series.series_id.cmp(&b.row.series.series_id))
    });

    // Layer 6C: Soft Creator & Genre Diversity on Top-10
    let diversified = apply_soft_slate_diversity(
        scored,
        |s| &s.row.series.effective_creator_ids,
        |s| s.row.series.genres.first().map(|g| g.as_str()),
        |s| s.final_score,
    );

    // Layer 7: Assign final ranks, deltas, and explainable Turkish "Neden Trend?" badges
    let rankings: Vec<TrendRankedItem> = diversified
        .into_iter()
        .enumerate()
        .map(|(idx, item)| {
            let rank = (idx + 1) as i32;
            let prev_rank = item.row.series.previous_rank;
            let rank_delta = prev_rank.map(|pr| pr - rank);
            let badge = build_trend_badge(
                item.row.burst_z,
                item.row.stickiness,
                item.row.retention_rate,
                item.row.series.latest_chapter_age_hours,
                rank_delta,
                item.row.unique_actors_24h,
            );
            TrendRankedItem {
                series_id: item.row.series.series_id,
                slug: item.row.series.slug.clone(),
                title: item.row.series.title.clone(),
                status: item.row.series.status.clone(),
                rank,
                previous_rank: prev_rank,
                rank_delta,
                score: round4(item.final_score),
                raw_score: round4(item.raw_score),
                badge,
                feature_vector: item.feature_vector,
                ucb_bonus: round4(item.ucb_bonus),
                verified_heat: round4(item.row.verified_heat),
                burst_z: round4(item.row.burst_z),
                stickiness: round4(item.row.stickiness),
                actor_growth: round4(item.row.actor_growth),
                unique_actors_24h: item.row.unique_actors_24h,
                unique_actors_7d: item.row.unique_actors_7d,
                actor_entropy: round4(item.row.actor_entropy),
                early_bounce_rate: round4(item.row.early_bounce_rate),
                wilson_like_lb: round4(item.row.wilson_like_lb),
                retention_rate: round4(item.row.retention_rate),
                saturation_mult: round4(item.saturation_mult),
            }
        })
        .collect();

    TrendEngineOutput {
        computed_at: now,
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        active_weights: bandit_state.learned_weights,
        feature_names: TREND_FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
        bandit_state,
        total_series_evaluated: eligible.len(),
        total_events_processed: events.len(),
        rankings,
    }
}

#[inline]
fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TrendEventKind;

    fn make_series(
        id: i32,
        status: &str,
        latest_ch_age_h: f64,
        approved_reports: i64,
    ) -> TrendSeriesInput {
        TrendSeriesInput {
            series_id: id,
            slug: format!("series-{id}"),
            title: format!("Series {id}"),
            status: status.into(),
            genres: vec!["ACTION".into()],
            effective_creator_ids: vec![id],
            chapters_count: 10,
            avg_images_per_chapter: 12.0,
            estimated_panels_per_image: 3.0,
            ch1_readers: 100.0,
            target_readers: 55.0,
            approved_reports_count: approved_reports,
            latest_chapter_age_hours: Some(latest_ch_age_h),
            previous_rank: None,
            previous_score: None,
            consecutive_top3_hours: 0.0,
        }
    }

    #[test]
    fn completed_viral_series_beats_empty_fresh_chapter_and_cancelled_is_excluded() {
        let series = vec![
            make_series(1, "COMPLETED", 2160.0, 0), // 90 days old COMPLETED, going viral RIGHT NOW!
            make_series(2, "ONGOING", 1.0, 0),      // Just posted a chapter 1h ago, only 2 readers
            make_series(3, "ONGOING", 72.0, 0),     // Steady baseline series
            make_series(4, "CANCELLED", 2.0, 0),    // Cancelled -> must be excluded
        ];

        let mut events = Vec::new();
        // Series 1 (COMPLETED): 50 real distinct readers in last 5 hours!
        for i in 0..50 {
            events.push(TrendActorEvent {
                series_id: 1,
                actor_key: format!("u:viral_{i}"),
                kind: TrendEventKind::ReadCompleted,
                age_hours: 1.0 + (i % 5) as f64,
                dwell_seconds: 120,
                max_scroll_pct: 95,
            });
            if i % 3 == 0 {
                events.push(TrendActorEvent {
                    series_id: 1,
                    actor_key: format!("u:viral_{i}"),
                    kind: TrendEventKind::Bookmark,
                    age_hours: 1.5,
                    dwell_seconds: 0,
                    max_scroll_pct: 0,
                });
            }
        }
        // Series 2: only 2 readers
        for i in 0..2 {
            events.push(TrendActorEvent {
                series_id: 2,
                actor_key: format!("u:fresh_{i}"),
                kind: TrendEventKind::ReadView,
                age_hours: 0.5,
                dwell_seconds: 0,
                max_scroll_pct: 0,
            });
        }
        // Series 3: steady 15 readers spread over 14 days
        for i in 0..15 {
            events.push(TrendActorEvent {
                series_id: 3,
                actor_key: format!("u:steady_{i}"),
                kind: TrendEventKind::ReadView,
                age_hours: (i as f64) * 20.0 + 4.0,
                dwell_seconds: 0,
                max_scroll_pct: 0,
            });
        }

        let out = compute_trending(&series, &events, &[]);
        assert_eq!(out.rankings.len(), 3); // Cancelled #4 excluded
        assert_eq!(out.rankings[0].series_id, 1, "Viral COMPLETED must be #1!");
        assert_eq!(out.rankings[0].badge.kind, "RISING_FAST");
        assert!(out.rankings[0].burst_z >= 2.2);
    }
}
