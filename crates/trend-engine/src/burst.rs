use crate::attention::{SeriesAttentionStats, HALF_LIFE_BASE_HOURS, HALF_LIFE_FAST_HOURS, HALF_LIFE_MED_HOURS};
use std::collections::HashMap;

/// Computes diurnal-normalized Poisson-Gamma (Negative Binomial) Breakout Z-Score for every series.
///
/// Why this works across 60 to 50,000+ series without magic thresholds:
/// 1. Normalizes each series' fast (6h) and med (36h) attention by platform total (share-of-attention),
///    eliminating 04:00 AM vs 21:00 PM diurnal traffic swings.
/// 2. Compares each series' current velocity against its own 14-day baseline expected rate `mu`.
/// 3. Uses a Negative Binomial variance `mu + phi * mu^2 + kappa` where `kappa` is derived from
///    the catalog median attention — preventing small-sample noise (1->3 views) from faking a breakout,
///    while letting genuine breakouts (including viral COMPLETED series!) spike cleanly.
pub fn compute_breakout_burst_scores(
    attention_by_series: &HashMap<i32, SeriesAttentionStats>,
) -> HashMap<i32, (f64, f64)> {
    // Convert exponential sums into comparable hourly rates using integral of 2^(-t/tau) = tau / ln(2)
    let ln2 = std::f64::consts::LN_2;
    let fast_norm = HALF_LIFE_FAST_HOURS / ln2; // ~8.66h effective window
    let med_norm = HALF_LIFE_MED_HOURS / ln2;   // ~51.94h effective window
    let base_norm = HALF_LIFE_BASE_HOURS / ln2; // ~484.7h effective window

    let total_fast_rate: f64 = attention_by_series
        .values()
        .map(|s| s.fast_eau / fast_norm)
        .sum();
    let total_base_rate: f64 = attention_by_series
        .values()
        .map(|s| s.base_eau / base_norm)
        .sum();

    // Platform diurnal scale factor: if right now (6h) platform traffic is 0.4x of 14d average (e.g., 4 AM),
    // scale observed fast rate up gently (bounded to [0.5, 2.0]) so late-night breakouts aren't suppressed
    let platform_ratio = if total_base_rate > 1e-6 && total_fast_rate > 1e-6 {
        (total_base_rate / total_fast_rate).clamp(0.5, 2.0)
    } else {
        1.0
    };

    // Catalog-adaptive prior kappa (median 24h-equivalent EAU) to damp tiny-count variance
    let mut base_daily_samples: Vec<f64> = attention_by_series
        .values()
        .map(|s| (s.base_eau / base_norm) * 24.0)
        .filter(|&v| v > 0.0)
        .collect();
    base_daily_samples.sort_by(|a, b| a.total_cmp(b));
    let median_daily_eau = if base_daily_samples.is_empty() {
        3.0
    } else {
        base_daily_samples[base_daily_samples.len() / 2].clamp(1.5, 30.0)
    };
    let kappa = (median_daily_eau * 0.65).max(1.5);
    let overdispersion_phi = 0.12;

    let mut result: HashMap<i32, (f64, f64)> = HashMap::with_capacity(attention_by_series.len());

    for (&sid, st) in attention_by_series {
        // Observed daily-equivalent current velocity: 65% immediate 6h burst + 35% 36h sustained wave
        let fast_daily = (st.fast_eau / fast_norm) * 24.0 * platform_ratio;
        let med_daily = (st.med_eau / med_norm) * 24.0;
        let observed_daily = 0.65 * fast_daily + 0.35 * med_daily;

        // Expected daily-equivalent baseline (blended with a small catalog floor so brand-new series
        // need genuine multi-reader volume before spiking)
        let own_base_daily = (st.base_eau / base_norm) * 24.0;
        let expected_daily = 0.80 * own_base_daily + 0.20 * median_daily_eau;

        // Negative Binomial / Poisson-Gamma Z-score
        let variance = expected_daily + overdispersion_phi * expected_daily * expected_daily + kappa;
        let raw_z = (observed_daily - expected_daily) / variance.sqrt().max(1e-6);

        // Require multiple distinct recent actors for positive breakout credit:
        // 1 actor spamming views can NEVER trigger a positive breakout Z-score!
        let burst_z = if st.unique_actors_24h <= 1 && raw_z > 0.0 {
            0.0
        } else if st.unique_actors_24h == 2 && raw_z > 0.0 {
            raw_z * 0.45
        } else {
            raw_z
        }
        .clamp(-3.0, 12.0);

        // Unique Actor Growth (7d vs previous 7d with Empirical Bayes smoothing)
        let cur = st.unique_actors_7d as f64;
        let prev = st.unique_actors_prev_7d as f64;
        let growth_ratio = ((cur + 3.0) / (prev + 3.0)).ln();
        // Combine log-growth with current 24h actor momentum so active series rank cleanly
        let actor_growth = (growth_ratio + 0.35 * (st.unique_actors_24h as f64).ln_1p()).clamp(-2.0, 6.0);

        result.insert(sid, (burst_z, actor_growth));
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genuine_viral_spike_produces_much_higher_burst_z_than_small_noise() {
        let mut map = HashMap::new();
        // Series 1: tiny noise (1 -> 2 readers)
        map.insert(
            1,
            SeriesAttentionStats {
                fast_eau: 1.5,
                med_eau: 2.0,
                base_eau: 3.0,
                unique_actors_24h: 1,
                unique_actors_7d: 2,
                ..Default::default()
            },
        );
        // Series 2: steady big series (no breakout)
        map.insert(
            2,
            SeriesAttentionStats {
                fast_eau: 10.0,
                med_eau: 60.0,
                base_eau: 560.0,
                unique_actors_24h: 25,
                unique_actors_7d: 140,
                unique_actors_prev_7d: 140,
                ..Default::default()
            },
        );
        // Series 3: genuine viral breakout (quiet baseline -> huge 6h surge!)
        map.insert(
            3,
            SeriesAttentionStats {
                fast_eau: 65.0,
                med_eau: 75.0,
                base_eau: 90.0,
                unique_actors_24h: 55,
                unique_actors_7d: 60,
                unique_actors_prev_7d: 5,
                ..Default::default()
            },
        );

        let scores = compute_breakout_burst_scores(&map);
        let (z_noise, _) = scores[&1];
        let (z_steady, _) = scores[&2];
        let (z_viral, growth_viral) = scores[&3];

        assert!(z_viral > 3.0, "z_viral={z_viral}");
        assert!(z_viral > z_steady + 2.5, "z_viral={z_viral}, z_steady={z_steady}");
        assert!(z_viral > z_noise + 2.5, "z_viral={z_viral}, z_noise={z_noise}");
        assert!(growth_viral > 2.0, "growth_viral={growth_viral}");
    }
}
