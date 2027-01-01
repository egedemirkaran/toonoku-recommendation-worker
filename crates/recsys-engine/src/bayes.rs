use crate::types::CatalogSeriesEntry;

#[derive(Debug, Clone)]
pub struct CatalogPriors {
    pub mean_retention: f64,
    pub mean_bookmark_ratio: f64,
    pub mean_like_ratio: f64,
    pub median_ch1_readers: f64,
    pub p75_total_panels: f64,
}

impl CatalogPriors {
    pub fn compute(catalog: &[CatalogSeriesEntry]) -> Self {
        if catalog.is_empty() {
            return Self {
                mean_retention: 0.40,
                mean_bookmark_ratio: 0.12,
                mean_like_ratio: 0.10,
                median_ch1_readers: 25.0,
                p75_total_panels: 60.0,
            };
        }

        let mut ret_sum = 0.0;
        let mut ret_cnt = 0.0;
        let mut bm_sum = 0.0;
        let mut like_sum = 0.0;
        let mut readers_vec: Vec<f64> = Vec::with_capacity(catalog.len());
        let mut panels_vec: Vec<f64> = Vec::with_capacity(catalog.len());

        for c in catalog {
            let r1 = c.ch1_readers.max(0.0);
            if r1 > 0.0 {
                readers_vec.push(r1);
                bm_sum += (c.bookmark_count / r1).clamp(0.0, 1.0);
                let like_denom = r1 * (c.meta.chapters_count.clamp(1, 5) as f64);
                like_sum += (c.chapter_like_count / like_denom.max(1.0)).clamp(0.0, 1.0);
                if c.meta.chapters_count >= 2 {
                    ret_sum += (c.target_readers / r1).clamp(0.0, 1.0);
                    ret_cnt += 1.0;
                }
            }
            panels_vec.push(estimate_total_panels(c));
        }

        readers_vec.sort_by(|a, b| a.total_cmp(b));
        panels_vec.sort_by(|a, b| a.total_cmp(b));

        let n_readers = readers_vec.len().max(1) as f64;
        let median_ch1_readers = if readers_vec.is_empty() {
            20.0
        } else {
            readers_vec[readers_vec.len() / 2].clamp(10.0, 150.0)
        };
        let p75_total_panels = if panels_vec.is_empty() {
            50.0
        } else {
            let p75_idx = (((panels_vec.len() as f64) * 0.75).floor() as usize)
                .min(panels_vec.len() - 1);
            panels_vec[p75_idx].clamp(20.0, 300.0)
        };

        Self {
            mean_retention: if ret_cnt > 0.0 {
                (ret_sum / ret_cnt).clamp(0.15, 0.85)
            } else {
                0.40
            },
            mean_bookmark_ratio: (bm_sum / n_readers).clamp(0.04, 0.60),
            mean_like_ratio: (like_sum / n_readers).clamp(0.04, 0.60),
            median_ch1_readers,
            p75_total_panels,
        }
    }
}

pub fn estimate_total_panels(entry: &CatalogSeriesEntry) -> f64 {
    if entry.profile.total_images_count > 0 {
        (entry.profile.total_images_count as f64)
            * entry.profile.estimated_panels_per_image.max(1.0)
    } else {
        (entry.meta.chapters_count.max(1) as f64) * 4.0
    }
}

/// Empirical Bayes Beta-Binomial shrinkage:
/// shrinks noisy small-sample ratios cleanly toward the dynamic catalog mean.
pub fn empirical_bayes_rate(successes: f64, trials: f64, prior_mean: f64, prior_strength: f64) -> f64 {
    let n = trials.max(0.0);
    let k = successes.clamp(0.0, n);
    let m = prior_strength.max(1.0);
    ((k + m * prior_mean) / (n + m)).clamp(0.0, 1.0)
}

/// Computes dynamically calibrated quality score (0.10..1.0) using Empirical Bayes + continuous panel maturity
pub fn compute_bayes_quality(entry: &CatalogSeriesEntry, priors: &CatalogPriors) -> f64 {
    let r1 = entry.ch1_readers.max(0.0);
    let m = (priors.median_ch1_readers * 0.5).clamp(8.0, 40.0);

    let eb_retention = if entry.meta.chapters_count >= 2 && r1 > 0.0 {
        empirical_bayes_rate(entry.target_readers, r1, priors.mean_retention, m)
    } else {
        priors.mean_retention
    };

    let eb_bookmark = empirical_bayes_rate(entry.bookmark_count, r1, priors.mean_bookmark_ratio, m);

    let like_trials = r1 * (entry.meta.chapters_count.clamp(1, 5) as f64);
    let eb_like = empirical_bayes_rate(entry.chapter_like_count, like_trials, priors.mean_like_ratio, m);

    // Normalize relative to catalog averages so strong series score ~0.75-0.95 instead of flat ~0.25
    let norm_ret = (eb_retention / (priors.mean_retention * 1.4).max(0.25)).clamp(0.0, 1.0);
    let norm_bm = (eb_bookmark / (priors.mean_bookmark_ratio * 2.0).max(0.15)).clamp(0.0, 1.0);
    let norm_like = (eb_like / (priors.mean_like_ratio * 2.0).max(0.15)).clamp(0.0, 1.0);

    let raw_quality = (0.48 * norm_ret + 0.34 * norm_bm + 0.18 * norm_like).clamp(0.12, 1.0);

    // Continuous maturity curve based on catalog's dynamic 75th-percentile panel count (all series stay in pool)
    let total_panels = estimate_total_panels(entry);
    let maturity_ratio = (total_panels / (priors.p75_total_panels * 0.45).max(12.0)).clamp(0.0, 1.0);
    let maturity_factor = 0.55 + 0.45 * maturity_ratio.sqrt();

    (raw_quality * maturity_factor).clamp(0.10, 1.0)
}

/// Calibrates raw candidate score against the user's candidate pool distribution (z-score + rank)
/// into an intuitive user-facing percentage (72%..97% for primary matches, 68%..89% for wildcards).
pub fn calibrate_match_pct(
    score: f64,
    pool_mean: f64,
    pool_std: f64,
    is_wildcard: bool,
) -> i32 {
    let z = if pool_std > 1e-4 {
        (score - pool_mean) / pool_std
    } else {
        0.0
    };
    // Smooth logistic mapping around user's pool distribution + absolute floor signal
    let sigmoid = 1.0 / (1.0 + (-0.95 * z).exp());
    let abs_component = ((score - 0.35) / 0.45).clamp(0.0, 1.0);
    let blended = 0.65 * sigmoid + 0.35 * abs_component;

    if is_wildcard {
        (68.0 + blended * 21.0).round().clamp(68.0, 89.0) as i32
    } else {
        (72.0 + blended * 25.0).round().clamp(72.0, 97.0) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empirical_bayes_shrinks_small_sample_towards_prior() {
        // 2 readers, 2 bookmarks (100% raw!) should shrink heavily toward 15% catalog mean
        let small = empirical_bayes_rate(2.0, 2.0, 0.15, 20.0);
        // 200 readers, 100 bookmarks (50% raw) should stay close to 47%
        let large = empirical_bayes_rate(100.0, 200.0, 0.15, 20.0);
        assert!(small < 0.25);
        assert!(large > 0.45);
        assert!(large > small);
    }

    #[test]
    fn match_pct_calibration_maps_top_candidates_to_intuitive_high_band() {
        // Top match at 0.61 when catalog pool mean is 0.48, std 0.07 -> should show ~90-95%, NOT 61%!
        let top = calibrate_match_pct(0.61, 0.48, 0.07, false);
        let mid = calibrate_match_pct(0.52, 0.48, 0.07, false);
        let wild = calibrate_match_pct(0.55, 0.48, 0.07, true);
        assert!(top >= 88 && top <= 97, "top={top}");
        assert!(mid >= 78 && mid < top, "mid={mid}");
        assert!(wild >= 74 && wild <= 89, "wild={wild}");
    }
}
