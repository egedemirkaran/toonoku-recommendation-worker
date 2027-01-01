use crate::attention::SeriesAttentionStats;
use crate::types::TrendSeriesInput;

/// Catalog-wide Empirical Bayes priors for Trend Stickiness & Quality.
#[derive(Debug, Clone)]
pub struct TrendQualityPriors {
    pub mean_retention: f64,
    pub prior_readers_m: f64,
    pub mean_bookmark_conv: f64,
}

impl TrendQualityPriors {
    pub fn compute(series: &[TrendSeriesInput]) -> Self {
        let mut ret_sum = 0.0;
        let mut ret_cnt = 0.0;
        let mut readers: Vec<f64> = Vec::new();

        for s in series {
            if s.ch1_readers >= 3.0 {
                readers.push(s.ch1_readers);
                if s.chapters_count >= 2 {
                    ret_sum += (s.target_readers / s.ch1_readers).clamp(0.0, 1.0);
                    ret_cnt += 1.0;
                }
            }
        }
        readers.sort_by(|a, b| a.total_cmp(b));
        let prior_readers_m = if readers.is_empty() {
            15.0
        } else {
            readers[readers.len() / 2].clamp(8.0, 80.0)
        };

        Self {
            mean_retention: if ret_cnt > 0.0 {
                (ret_sum / ret_cnt).clamp(0.18, 0.80)
            } else {
                0.42
            },
            prior_readers_m,
            mean_bookmark_conv: 0.14,
        }
    }
}

/// Wilson score 95% confidence lower bound for positive ratio `pos / (pos + neg)`.
/// Smoothly handles low sample counts without arbitrary step thresholds (`dislike > 0.5`).
pub fn wilson_lower_bound(pos: f64, neg: f64) -> f64 {
    let n = pos + neg;
    if n <= 0.0 {
        return 0.65; // neutral prior when no votes yet
    }
    let z = 1.96_f64;
    let p = (pos / n).clamp(0.0, 1.0);
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    ((center - margin) / denom).clamp(0.0, 1.0)
}

#[derive(Debug, Clone)]
pub struct SeriesQualityResult {
    pub stickiness: f64,
    pub retention_rate: f64,
    pub early_bounce_rate: f64,
    pub wilson_like_lb: f64,
    pub moderation_multiplier: f64,
}

/// Computes anti-clickbait Stickiness (0..1) + Approved-Report moderation multiplier:
/// - Empirical Bayes Chapter Retention (Ch1 -> Ch2 / Ch5)
/// - Clickbait Early-Bounce Brake (1 - bounceRate)
/// - Empirical Bayes Recent Bookmark Conversion (bookmarks_7d / unique_actors_7d)
/// - Wilson 95% Lower Bound on Like/(Like + Dislike)
/// - Moderation penalty ONLY for APPROVED reports (never PENDING or REJECTED troll reports!)
pub fn compute_series_quality(
    series: &TrendSeriesInput,
    att: &SeriesAttentionStats,
    priors: &TrendQualityPriors,
) -> SeriesQualityResult {
    // 1. Empirical Bayes Retention
    let retention_rate = if series.chapters_count >= 2 && series.ch1_readers > 0.0 {
        let m = priors.prior_readers_m;
        ((series.target_readers.min(series.ch1_readers) + m * priors.mean_retention)
            / (series.ch1_readers + m))
            .clamp(0.0, 1.0)
    } else {
        priors.mean_retention * 0.92
    };

    // 2. Clickbait Bounce Brake (smoothed with 5 pseudo-reads so 1 bounce doesn't destroy a new series)
    let early_bounce_rate = if att.total_read_attempts_7d > 0.0 {
        (att.early_bounces_7d / (att.total_read_attempts_7d + 5.0)).clamp(0.0, 0.95)
    } else {
        0.0
    };
    let non_bounce_score = (1.0 - early_bounce_rate).clamp(0.15, 1.0);

    // 3. Recent Bookmark Conversion (Empirical Bayes with m = 8 actors)
    let actors_7d = att.unique_actors_7d as f64;
    let bm_conv = if actors_7d > 0.0 {
        ((att.bookmarks_7d + 8.0 * priors.mean_bookmark_conv) / (actors_7d + 8.0)).clamp(0.0, 1.0)
    } else {
        priors.mean_bookmark_conv
    };
    let bm_score = (bm_conv / 0.35).clamp(0.0, 1.0);

    // 4. Wilson 95% Lower Bound on Like vs Dislike (blended with neutral prior for 0-vote series)
    let wilson_like_lb = if att.likes_30d + att.dislikes_30d >= 2.0 {
        wilson_lower_bound(att.likes_30d, att.dislikes_30d)
    } else {
        0.65
    };

    let stickiness = (0.40 * retention_rate
        + 0.25 * non_bounce_score
        + 0.20 * bm_score
        + 0.15 * wilson_like_lb)
        .clamp(0.0, 1.0);

    // 5. Moderation multiplier: ONLY confirmed APPROVED reports penalize (smoothly, never instant zero on 1 troll)
    let moderation_multiplier = if series.approved_reports_count <= 0 {
        1.0
    } else {
        (0.75_f64.powi(series.approved_reports_count.min(6) as i32)).clamp(0.15, 1.0)
    };

    SeriesQualityResult {
        stickiness,
        retention_rate,
        early_bounce_rate,
        wilson_like_lb,
        moderation_multiplier,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_lower_bound_prefers_50_likes_0_dislikes_over_1_like_0_dislikes() {
        let one_vote = wilson_lower_bound(1.0, 0.0);
        let fifty_votes = wilson_lower_bound(50.0, 0.0);
        let heavy_dislikes = wilson_lower_bound(5.0, 20.0);
        assert!(fifty_votes > one_vote);
        assert!(one_vote > heavy_dislikes);
        assert!(heavy_dislikes < 0.15);
    }

    #[test]
    fn clickbait_high_bounce_series_loses_stickiness() {
        let s = TrendSeriesInput {
            series_id: 1,
            slug: "s".into(),
            title: "S".into(),
            status: "ONGOING".into(),
            genres: vec![],
            effective_creator_ids: vec![1],
            chapters_count: 5,
            avg_images_per_chapter: 10.0,
            estimated_panels_per_image: 3.0,
            ch1_readers: 100.0,
            target_readers: 50.0,
            approved_reports_count: 0,
            latest_chapter_age_hours: Some(12.0),
            previous_rank: None,
            previous_score: None,
            consecutive_top3_hours: 0.0,
        };
        let priors = TrendQualityPriors::compute(&[s.clone()]);
        let clean = compute_series_quality(
            &s,
            &SeriesAttentionStats {
                total_read_attempts_7d: 40.0,
                early_bounces_7d: 2.0,
                likes_30d: 20.0,
                ..Default::default()
            },
            &priors,
        );
        let clickbait = compute_series_quality(
            &s,
            &SeriesAttentionStats {
                total_read_attempts_7d: 40.0,
                early_bounces_7d: 32.0,
                likes_30d: 2.0,
                dislikes_30d: 10.0,
                ..Default::default()
            },
            &priors,
        );
        assert!(clean.stickiness > clickbait.stickiness + 0.22);
    }
}
