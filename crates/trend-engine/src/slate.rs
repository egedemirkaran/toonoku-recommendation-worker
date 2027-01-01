use crate::types::TrendReasonBadge;
use std::collections::HashMap;

/// Peak Saturation Decay:
/// A series occupying Top-3 continuously for > 48h gradually requires stronger fresh velocity
/// to hold #1, preventing permanent stagnation (the Popular shelf already holds evergreen giants!).
pub fn compute_peak_saturation_multiplier(consecutive_top3_hours: f64, burst_z: f64) -> f64 {
    if consecutive_top3_hours <= 48.0 || burst_z >= 3.5 {
        return 1.0;
    }
    let excess_days = (consecutive_top3_hours - 48.0) / 24.0;
    // Smooth exponential saturation with generous floor 0.72
    (0.72 + 0.28 * (-0.22 * excess_days).exp()).clamp(0.72, 1.0)
}

/// EMA Hysteresis between previous snapshot score and newly computed score
/// prevents annoying rank jitter on 15-30 minute refresh intervals when two series are within 0.01.
pub fn apply_hysteresis(new_score: f64, previous_score: Option<f64>) -> f64 {
    match previous_score {
        Some(prev) if prev.is_finite() && prev > 0.0 => 0.75 * new_score + 0.25 * prev,
        _ => new_score,
    }
}

/// Soft diversity re-ranking for Top-10 trending slate:
/// Ensures a single creator's multi-series catalog cannot lock > 2 slots in the Top-5,
/// and prevents 4+ consecutive identical primary genres in Top-10.
pub fn apply_soft_slate_diversity<T, FCreators, FGenre, FScore>(
    items: Vec<T>,
    get_creators: FCreators,
    get_primary_genre: FGenre,
    get_score: FScore,
) -> Vec<T>
where
    FCreators: Fn(&T) -> &[i32],
    FGenre: Fn(&T) -> Option<&str>,
    FScore: Fn(&T) -> f64,
{
    if items.len() <= 3 {
        return items;
    }
    let top_window = items.len().min(10);
    let mut pool: Vec<Option<T>> = items.into_iter().map(Some).collect();
    let mut ordered: Vec<T> = Vec::with_capacity(pool.len());
    let mut creator_counts: HashMap<i32, usize> = HashMap::new();
    let mut genre_counts: HashMap<String, usize> = HashMap::new();

    for slot in 0..top_window {
        let mut best_pos: Option<usize> = None;
        let mut best_adj = f64::NEG_INFINITY;

        for (idx, maybe_item) in pool.iter().enumerate() {
            let Some(item) = maybe_item else {
                continue;
            };
            let base = get_score(item);
            let creators = get_creators(item);
            let max_creator_used = creators
                .iter()
                .map(|c| creator_counts.get(c).copied().unwrap_or(0))
                .max()
                .unwrap_or(0);

            // Soft penalty if same real creator already has >= 2 series in Top-5
            let creator_penalty = if slot < 5 && max_creator_used >= 2 {
                0.82
            } else if max_creator_used >= 3 {
                0.85
            } else {
                1.0
            };

            let genre_penalty = if let Some(g) = get_primary_genre(item) {
                let g_used = genre_counts.get(g).copied().unwrap_or(0);
                if g_used >= 3 {
                    0.92
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let adj = base * creator_penalty * genre_penalty;
            if adj > best_adj {
                best_adj = adj;
                best_pos = Some(idx);
            }
        }

        if let Some(pos) = best_pos {
            if let Some(chosen) = pool[pos].take() {
                for &cid in get_creators(&chosen) {
                    *creator_counts.entry(cid).or_insert(0) += 1;
                }
                if let Some(g) = get_primary_genre(&chosen) {
                    *genre_counts.entry(g.to_string()).or_insert(0) += 1;
                }
                ordered.push(chosen);
            }
        }
    }

    // Append remaining series in original score order
    for maybe_item in pool {
        if let Some(item) = maybe_item {
            ordered.push(item);
        }
    }
    ordered
}

/// Generates an explainable Turkish "Neden Trend?" badge for the homepage Trending card.
pub fn build_trend_badge(
    burst_z: f64,
    stickiness: f64,
    retention_rate: f64,
    latest_chapter_age_hours: Option<f64>,
    rank_delta: Option<i32>,
    unique_actors_24h: usize,
) -> TrendReasonBadge {
    if burst_z >= 2.2 {
        return TrendReasonBadge {
            kind: "RISING_FAST".to_string(),
            label: "Hızlı Yükseliş".to_string(),
            metric: format!("+{:.1}σ ivme", burst_z),
        };
    }
    if let Some(delta) = rank_delta {
        if delta >= 3 {
            return TrendReasonBadge {
                kind: "CLIMBING".to_string(),
                label: format!("↑ {} Sıra", delta),
                metric: format!("{} aktif okur", unique_actors_24h),
            };
        }
    }
    if let Some(age_h) = latest_chapter_age_hours {
        if age_h <= 48.0 && unique_actors_24h >= 3 {
            return TrendReasonBadge {
                kind: "FRESH_CHAPTER".to_string(),
                label: "Taze Bölüm".to_string(),
                metric: format!("{}s önce", age_h.round() as i64),
            };
        }
    }
    if stickiness >= 0.68 && retention_rate >= 0.50 {
        return TrendReasonBadge {
            kind: "HIGH_RETENTION".to_string(),
            label: "Yüksek Tutma".to_string(),
            metric: format!("%{} devam", (retention_rate * 100.0).round() as i32),
        };
    }
    TrendReasonBadge {
        kind: "HOT".to_string(),
        label: "Gündemde".to_string(),
        metric: format!("{} okur / 24s", unique_actors_24h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_saturation_leaves_fresh_leaders_alone_and_decays_stale_top3() {
        assert_eq!(compute_peak_saturation_multiplier(24.0, 1.0), 1.0);
        assert_eq!(compute_peak_saturation_multiplier(120.0, 4.0), 1.0);
        assert!(compute_peak_saturation_multiplier(120.0, 0.5) < 0.90);
    }
}
