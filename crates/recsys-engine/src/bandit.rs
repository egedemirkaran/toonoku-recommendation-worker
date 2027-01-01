use crate::types::{
    BanditModelState, BanditRewardObservation, BANDIT_DIM, DEFAULT_PRIOR_WEIGHTS,
};

/// Prior ridge strength: equivalent to ~20 pseudo-observations centered on domain prior weights.
/// Ensures LinUCB behaves safely on day 1 and smoothly adapts as real impressions accumulate!
const PRIOR_LAMBDA: f64 = 20.0;
const DEFAULT_ALPHA: f64 = 0.16;
const MAX_UCB_BONUS: f64 = 0.12;

pub fn default_bandit_state(segment: &str) -> BanditModelState {
    let mut matrix_a = [[0.0_f64; BANDIT_DIM]; BANDIT_DIM];
    let mut vector_b = [0.0_f64; BANDIT_DIM];
    for i in 0..BANDIT_DIM {
        matrix_a[i][i] = PRIOR_LAMBDA;
        vector_b[i] = PRIOR_LAMBDA * DEFAULT_PRIOR_WEIGHTS[i];
    }
    BanditModelState {
        segment: segment.to_string(),
        sample_count: 0,
        positive_count: 0,
        negative_count: 0,
        learned_weights: DEFAULT_PRIOR_WEIGHTS,
        matrix_a,
        vector_b,
        alpha: DEFAULT_ALPHA,
        avg_reward: 0.0,
    }
}

/// Pure-Rust 6x6 Gauss-Jordan matrix inversion (microsecond runtime, zero external BLAS deps).
pub fn invert_6x6(mat: &[[f64; BANDIT_DIM]; BANDIT_DIM]) -> Option<[[f64; BANDIT_DIM]; BANDIT_DIM]> {
    let mut aug = [[0.0_f64; BANDIT_DIM * 2]; BANDIT_DIM];
    for i in 0..BANDIT_DIM {
        for j in 0..BANDIT_DIM {
            aug[i][j] = mat[i][j];
        }
        aug[i][BANDIT_DIM + i] = 1.0;
    }

    for col in 0..BANDIT_DIM {
        // Partial pivoting for numerical stability
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for r in (col + 1)..BANDIT_DIM {
            if aug[r][col].abs() > max_abs {
                max_abs = aug[r][col].abs();
                pivot_row = r;
            }
        }
        if max_abs < 1e-12 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }

        let pivot = aug[col][col];
        for j in 0..(BANDIT_DIM * 2) {
            aug[col][j] /= pivot;
        }

        for r in 0..BANDIT_DIM {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor.abs() < 1e-15 {
                continue;
            }
            for j in 0..(BANDIT_DIM * 2) {
                aug[r][j] -= factor * aug[col][j];
            }
        }
    }

    let mut inv = [[0.0_f64; BANDIT_DIM]; BANDIT_DIM];
    for i in 0..BANDIT_DIM {
        for j in 0..BANDIT_DIM {
            inv[i][j] = aug[i][BANDIT_DIM + j];
        }
    }
    Some(inv)
}

/// Fits a regularized LinUCB / Ridge Regression model for a segment from rewarded historical impressions.
/// Weights are non-negatively clamped and normalized to sum to 1.0 so scoring stays interpretable and stable.
pub fn fit_linucb_segment(
    segment: &str,
    observations: &[BanditRewardObservation],
) -> BanditModelState {
    let mut state = default_bandit_state(segment);
    if observations.is_empty() {
        return state;
    }

    let mut reward_sum = 0.0;
    for obs in observations {
        let r = obs.reward.clamp(-1.5, 2.0);
        state.sample_count += 1;
        if r > 0.0 {
            state.positive_count += 1;
        } else if r < 0.0 {
            state.negative_count += 1;
        }
        reward_sum += r;

        for i in 0..BANDIT_DIM {
            state.vector_b[i] += obs.features[i] * r;
            for j in 0..BANDIT_DIM {
                state.matrix_a[i][j] += obs.features[i] * obs.features[j];
            }
        }
    }

    state.avg_reward = if state.sample_count > 0 {
        (reward_sum / state.sample_count as f64 * 1000.0).round() / 1000.0
    } else {
        0.0
    };

    if let Some(a_inv) = invert_6x6(&state.matrix_a) {
        let mut raw_w = [0.0_f64; BANDIT_DIM];
        for i in 0..BANDIT_DIM {
            let mut sum = 0.0;
            for j in 0..BANDIT_DIM {
                sum += a_inv[i][j] * state.vector_b[j];
            }
            // Keep weights strictly positive (floor 0.02) so no core signal can ever invert or vanish
            raw_w[i] = sum.clamp(0.02, 0.70);
        }
        let norm: f64 = raw_w.iter().sum::<f64>().max(1e-6);
        for i in 0..BANDIT_DIM {
            state.learned_weights[i] = ((raw_w[i] / norm) * 10000.0).round() / 10000.0;
        }
    }

    // Decay exploration alpha smoothly as sample count grows (0.16 -> 0.06)
    state.alpha = (DEFAULT_ALPHA / (1.0 + (state.sample_count as f64) / 250.0).sqrt()).clamp(0.05, 0.18);
    state
}

/// Evaluates linear score + UCB exploration bonus (`alpha * sqrt(x^T A^-1 x)`) for a candidate feature vector.
pub fn score_with_linucb(
    state: &BanditModelState,
    a_inv: Option<&[[f64; BANDIT_DIM]; BANDIT_DIM]>,
    features: &[f64; BANDIT_DIM],
) -> (f64, f64) {
    let mut linear = 0.0;
    for i in 0..BANDIT_DIM {
        linear += state.learned_weights[i] * features[i];
    }

    let ucb_bonus = if let Some(inv) = a_inv {
        let mut quad = 0.0;
        for i in 0..BANDIT_DIM {
            let mut row_dot = 0.0;
            for j in 0..BANDIT_DIM {
                row_dot += inv[i][j] * features[j];
            }
            quad += features[i] * row_dot;
        }
        (state.alpha * quad.max(0.0).sqrt()).clamp(0.0, MAX_UCB_BONUS)
    } else {
        0.0
    };

    (linear, ucb_bonus)
}

/// Impression Fatigue multiplier: gently decays score when user saw a series repeatedly without clicking.
/// 0 unclicked -> 1.00, 1 -> 0.96, 3 -> 0.88, 6+ -> 0.72 floor.
pub fn compute_impression_fatigue(unclicked_impressions: u32) -> f64 {
    if unclicked_impressions == 0 {
        return 1.0;
    }
    0.955_f64.powi(unclicked_impressions.min(8) as i32).clamp(0.70, 1.0)
}

pub fn classify_user_segment(read_series_count: usize) -> &'static str {
    if read_series_count >= 5 {
        "veteran_reader"
    } else {
        "new_reader"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_inversion_produces_identity() {
        let state = default_bandit_state("global");
        let inv = invert_6x6(&state.matrix_a).expect("invertible");
        for i in 0..BANDIT_DIM {
            for j in 0..BANDIT_DIM {
                let mut dot = 0.0;
                for k in 0..BANDIT_DIM {
                    dot += state.matrix_a[i][k] * inv[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn linucb_learns_higher_weight_for_rewarded_feature() {
        let mut obs = Vec::new();
        // Simulate 40 impressions where high PageRank (index 2) strongly predicts +1.5 reward!
        for _ in 0..40 {
            obs.push(BanditRewardObservation {
                segment: "veteran_reader".into(),
                features: [0.3, 0.3, 0.95, 0.3, 0.0, 0.3],
                reward: 1.5,
            });
            obs.push(BanditRewardObservation {
                segment: "veteran_reader".into(),
                features: [0.3, 0.3, 0.05, 0.3, 0.0, 0.3],
                reward: -0.5,
            });
        }

        let trained = fit_linucb_segment("veteran_reader", &obs);
        assert_eq!(trained.sample_count, 80);
        assert!(
            trained.learned_weights[2] > DEFAULT_PRIOR_WEIGHTS[2],
            "PageRank weight should increase from prior {} to {}",
            DEFAULT_PRIOR_WEIGHTS[2],
            trained.learned_weights[2]
        );
        let sum: f64 = trained.learned_weights.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    fn impression_fatigue_decays_smoothly_and_has_floor() {
        assert_eq!(compute_impression_fatigue(0), 1.0);
        assert!(compute_impression_fatigue(3) < 0.90);
        assert!(compute_impression_fatigue(20) >= 0.70);
    }
}
