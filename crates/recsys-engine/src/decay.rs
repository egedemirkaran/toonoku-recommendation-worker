/// Computes a user's adaptive personal half-life (in days) from the spread of their interaction ages.
/// Heavy daily readers decay faster (~30-45d); occasional monthly readers retain older favorites (~120-180d).
pub fn compute_personal_half_life_days(age_hours_list: &[f64]) -> f64 {
    if age_hours_list.is_empty() {
        return 90.0;
    }
    let mut ages_days: Vec<f64> = age_hours_list
        .iter()
        .map(|h| (*h / 24.0).max(0.0))
        .collect();
    ages_days.sort_by(|a, b| a.total_cmp(b));
    let median_days = ages_days[ages_days.len() / 2];
    (median_days * 1.6).clamp(35.0, 180.0)
}

/// Hybrid long-term decay combining adaptive time half-life + interaction recency rank (`0.94^rank`).
/// Floor = 0.45 so foundational favorite genres never disappear completely.
pub fn compute_hybrid_decay(age_hours: f64, recency_rank: usize, personal_half_life_days: f64) -> f64 {
    let age_days = (age_hours / 24.0).max(0.0);
    let time_factor = 0.5_f64.powf(age_days / personal_half_life_days.max(15.0));
    let rank_factor = 0.94_f64.powi(recency_rank.min(30) as i32);
    let combined = 0.65 * time_factor + 0.35 * rank_factor;
    combined.clamp(0.45, 1.0)
}

/// Short-term session intent weight (last 3 hours, fast exponential half-life = 1.5h)
pub fn compute_session_intent_weight(age_hours: f64) -> f64 {
    if age_hours > 3.0 || age_hours < 0.0 {
        return 0.0;
    }
    0.5_f64.powf(age_hours / 1.5)
}

/// Logarithmic per-series reading weight normalized by estimated panels read, dwell quality,
/// partial engagement (+0.6), and binge velocity (+0.8 when >= 3 chapters read in 2h).
pub fn compute_normalized_series_read_weight(
    completed_chapters: i32,
    partial_engaged_chapters: i32,
    total_dwell_seconds: i32,
    binge_chapters_2h: i32,
    avg_images_per_chapter: f64,
    estimated_panels_per_image: f64,
) -> f64 {
    if completed_chapters <= 0 {
        return if partial_engaged_chapters > 0 { 0.60 } else { 0.0 };
    }

    let eff_images = avg_images_per_chapter.max(1.0);
    let eff_panels = estimated_panels_per_image.max(1.0);
    let estimated_panels_read = (completed_chapters as f64) * eff_images * eff_panels;
    let base = (1.0 + 0.75 * (1.0 + estimated_panels_read / 15.0).ln()).clamp(1.0, 3.0);

    // Dwell quality modulation: if telemetry dwell exists, gently penalize 1-second click-throughs
    // while rewarding genuine reading immersion (capped between 0.80x and 1.15x)
    let dwell_multiplier = if total_dwell_seconds > 0 {
        let secs_per_chapter = (total_dwell_seconds as f64) / (completed_chapters as f64);
        if secs_per_chapter < 2.5 {
            0.82
        } else if secs_per_chapter >= 20.0 {
            1.12
        } else {
            0.82 + ((secs_per_chapter - 2.5) / 17.5) * 0.30
        }
    } else {
        1.0
    };

    let binge_bonus = if binge_chapters_2h >= 3 { 0.45 } else { 0.0 };
    (base * dwell_multiplier + binge_bonus).clamp(0.85, 3.4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_half_life_differs_between_daily_and_occasional_readers() {
        let daily_ages = vec![2.0, 12.0, 24.0, 48.0, 72.0]; // median ~1 day
        let occasional_ages = vec![240.0, 1200.0, 2400.0, 3000.0]; // median ~100 days
        let hl_daily = compute_personal_half_life_days(&daily_ages);
        let hl_occ = compute_personal_half_life_days(&occasional_ages);
        assert!(hl_daily < hl_occ);
        assert!(hl_daily >= 35.0 && hl_occ <= 180.0);
    }

    #[test]
    fn partial_read_gives_mild_positive_and_binge_boosts_completed() {
        let partial_w = compute_normalized_series_read_weight(0, 1, 25, 0, 10.0, 3.0);
        assert!((partial_w - 0.60).abs() < 1e-6);

        let fast_click = compute_normalized_series_read_weight(6, 0, 6, 0, 1.5, 4.5);
        let immersed_binge = compute_normalized_series_read_weight(6, 0, 180, 5, 1.5, 4.5);
        assert!(immersed_binge > fast_click);
    }
}
