use crate::types::{
    TrendBanditObservation, TrendBanditState, DEFAULT_TREND_WEIGHTS, TREND_DIM,
};

const RIDGE_LAMBDA: f64 = 1.5;
const PRIOR_STRENGTH: f64 = 12.0;
const MIN_SAMPLES_FOR_LEARNED: i32 = 20;
const DEFAULT_UCB_ALPHA: f64 = 0.14;

/// Scale-invariant Robust Z-Score (Median + max(MAD, std_dev)) mapped smoothly to [0, 1].
/// Using a wide temperature (`T = 1.85`) and blending MAD with catalog std_dev prevents saturation
/// when >50% of a catalog has low/zero recent activity, preserving clear separation among top breakouts!
pub fn robust_normalize_column(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return vec![0.5; values.len()];
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];

    let mut abs_devs: Vec<f64> = sorted.iter().map(|v| (v - median).abs()).collect();
    abs_devs.sort_by(|a, b| a.total_cmp(b));
    let mad = abs_devs[abs_devs.len() / 2];

    let mean = sorted.iter().sum::<f64>() / (sorted.len() as f64);
    let var = sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (sorted.len() as f64);
    let std_dev = var.sqrt();

    // Prevent zero/tiny MAD collapse when most of the catalog is quiet
    let scale = (1.4826 * mad).max(std_dev * 0.85).max(1e-6);

    values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                0.5
            } else {
                let z = ((v - median) / scale).clamp(-6.0, 8.0);
                // Smooth wide-range sigmoid: z=0 -> 0.50, z=+2 -> 0.75, z=+4 -> 0.90, z=+6 -> 0.96
                1.0 / (1.0 + (-z / 1.85).exp())
            }
        })
        .collect()
}

pub fn default_trend_bandit_state() -> TrendBanditState {
    let mut a = [[0.0_f64; TREND_DIM]; TREND_DIM];
    let mut b = [0.0_f64; TREND_DIM];
    for i in 0..TREND_DIM {
        a[i][i] = RIDGE_LAMBDA + PRIOR_STRENGTH;
        b[i] = PRIOR_STRENGTH * DEFAULT_TREND_WEIGHTS[i];
    }
    TrendBanditState {
        segment: "trending".to_string(),
        sample_count: 0,
        positive_count: 0,
        negative_count: 0,
        learned_weights: DEFAULT_TREND_WEIGHTS,
        matrix_a: a,
        vector_b: b,
        alpha: DEFAULT_UCB_ALPHA,
        avg_reward: 0.0,
    }
}

/// Pure-Rust 4x4 Gauss-Jordan matrix inversion with partial pivoting.
pub fn invert_4x4(mat: &[[f64; TREND_DIM]; TREND_DIM]) -> Option<[[f64; TREND_DIM]; TREND_DIM]> {
    let mut aug = [[0.0_f64; TREND_DIM * 2]; TREND_DIM];
    for i in 0..TREND_DIM {
        for j in 0..TREND_DIM {
            aug[i][j] = mat[i][j];
        }
        aug[i][TREND_DIM + i] = 1.0;
    }

    for col in 0..TREND_DIM {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for row in (col + 1)..TREND_DIM {
            if aug[row][col].abs() > max_abs {
                max_abs = aug[row][col].abs();
                pivot_row = row;
            }
        }
        if max_abs < 1e-12 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let pivot = aug[col][col];
        for j in 0..(TREND_DIM * 2) {
            aug[col][j] /= pivot;
        }
        for row in 0..TREND_DIM {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            if factor.abs() > 1e-15 {
                for j in 0..(TREND_DIM * 2) {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }
    }

    let mut inv = [[0.0_f64; TREND_DIM]; TREND_DIM];
    for i in 0..TREND_DIM {
        for j in 0..TREND_DIM {
            inv[i][j] = aug[i][TREND_DIM + j];
        }
    }
    Some(inv)
}

/// Fits online Contextual LinUCB weights from homepage Trending impression rewards
/// (click = +0.35, completed Ch1 read = +1.0, ignored 48h+ = -0.05).
pub fn fit_trend_linucb(observations: &[TrendBanditObservation]) -> TrendBanditState {
    let mut state = default_trend_bandit_state();
    if observations.is_empty() {
        return state;
    }

    let mut reward_sum = 0.0;
    for obs in observations {
        if !obs.reward.is_finite() || obs.features.iter().any(|v| !v.is_finite()) {
            continue;
        }
        state.sample_count += 1;
        if obs.reward > 0.0 {
            state.positive_count += 1;
        } else if obs.reward < 0.0 {
            state.negative_count += 1;
        }
        reward_sum += obs.reward;

        for i in 0..TREND_DIM {
            state.vector_b[i] += obs.reward * obs.features[i];
            for j in 0..TREND_DIM {
                state.matrix_a[i][j] += obs.features[i] * obs.features[j];
            }
        }
    }

    if state.sample_count > 0 {
        state.avg_reward = reward_sum / (state.sample_count as f64);
    }

    if state.sample_count < MIN_SAMPLES_FOR_LEARNED {
        return state;
    }

    if let Some(a_inv) = invert_4x4(&state.matrix_a) {
        let mut raw_theta = [0.0_f64; TREND_DIM];
        for i in 0..TREND_DIM {
            let mut sum = 0.0;
            for j in 0..TREND_DIM {
                sum += a_inv[i][j] * state.vector_b[j];
            }
            raw_theta[i] = sum.clamp(0.04, 0.70);
        }
        let norm: f64 = raw_theta.iter().sum();
        if norm > 1e-9 {
            for i in 0..TREND_DIM {
                state.learned_weights[i] = ((raw_theta[i] / norm) * 10000.0).round() / 10000.0;
            }
        }
    }

    // Gently anneal exploration alpha as confidence grows
    state.alpha = (DEFAULT_UCB_ALPHA / (1.0 + (state.sample_count as f64) / 250.0).sqrt())
        .clamp(0.03, DEFAULT_UCB_ALPHA);
    state
}

pub fn score_trend_linucb(
    state: &TrendBanditState,
    a_inv: Option<&[[f64; TREND_DIM]; TREND_DIM]>,
    features: &[f64; TREND_DIM],
) -> (f64, f64) {
    let mut linear = 0.0;
    for i in 0..TREND_DIM {
        linear += state.learned_weights[i] * features[i];
    }

    let ucb_bonus = if state.sample_count >= MIN_SAMPLES_FOR_LEARNED {
        if let Some(inv) = a_inv {
            let mut quad = 0.0;
            for i in 0..TREND_DIM {
                let mut row_dot = 0.0;
                for j in 0..TREND_DIM {
                    row_dot += inv[i][j] * features[j];
                }
                quad += features[i] * row_dot;
            }
            (state.alpha * quad.max(0.0).sqrt()).clamp(0.0, 0.08)
        } else {
            0.0
        }
    } else {
        0.0
    };

    (linear, ucb_bonus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_normalize_is_scale_invariant() {
        let small = robust_normalize_column(&[1.0, 2.0, 3.0, 10.0, 50.0]);
        let large = robust_normalize_column(&[1000.0, 2000.0, 3000.0, 10000.0, 50000.0]);
        for (a, b) in small.iter().zip(large.iter()) {
            assert!((a - b).abs() < 1e-6, "a={a}, b={b}");
        }
    }

    #[test]
    fn trend_linucb_increases_weight_of_burst_when_burst_drives_reads() {
        let mut obs = Vec::new();
        for _ in 0..40 {
            obs.push(TrendBanditObservation {
                features: [0.3, 0.95, 0.5, 0.6],
                reward: 1.0,
            });
            obs.push(TrendBanditObservation {
                features: [0.95, 0.1, 0.5, 0.2],
                reward: -0.05,
            });
        }
        let fitted = fit_trend_linucb(&obs);
        assert!(
            fitted.learned_weights[1] > DEFAULT_TREND_WEIGHTS[1],
            "burst weight did not increase: {:?}",
            fitted.learned_weights
        );
    }
}
