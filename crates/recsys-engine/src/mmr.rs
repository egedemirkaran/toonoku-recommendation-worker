use crate::clustering::cosine_similarity;
use crate::types::CatalogSeriesEntry;
use std::collections::{HashMap, HashSet};

pub const RECOMMENDATION_COUNT: usize = 6;
const MAX_PER_CREATOR: usize = 2;

/// Computes normalized Shannon entropy (0.0..1.0) of a user's genre weight distribution.
/// Single-genre reader -> ~0.0; eclectic multi-genre explorer -> ~0.85..1.0.
pub fn compute_genre_entropy(genre_weights: &HashMap<String, f64>) -> f64 {
    let total: f64 = genre_weights.values().filter(|&&w| w > 0.0).sum();
    let k = genre_weights.values().filter(|&&w| w > 0.0).count();
    if total <= 1e-12 || k <= 1 {
        return 0.0;
    }
    let mut entropy = 0.0;
    for &w in genre_weights.values() {
        if w > 0.0 {
            let p = w / total;
            entropy -= p * p.ln();
        }
    }
    let max_entropy = (k as f64).ln().max(1e-9);
    (entropy / max_entropy).clamp(0.0, 1.0)
}

/// Maps user genre entropy to dynamic MMR lambda:
/// - Focused single-genre reader (entropy ~ 0) -> lambda = 0.86 (high relevance consistency)
/// - Eclectic explorer (entropy ~ 1)           -> lambda = 0.66 (rich slate diversity)
pub fn compute_dynamic_mmr_lambda(genre_entropy: f64) -> f64 {
    (0.86 - 0.20 * genre_entropy.clamp(0.0, 1.0)).clamp(0.65, 0.88)
}

/// Pairwise similarity between two candidate series combining embedding cosine + genre Jaccard + shared creator
pub fn series_pair_similarity(a: &CatalogSeriesEntry, b: &CatalogSeriesEntry) -> f64 {
    let emb_sim = if !a.profile.embedding.is_empty()
        && a.profile.embedding.len() == b.profile.embedding.len()
    {
        ((cosine_similarity(&a.profile.embedding, &b.profile.embedding) + 1.0) / 2.0)
            .clamp(0.0, 1.0)
    } else {
        0.5
    };

    let set_a: HashSet<&str> = a.meta.genres.iter().map(|s| s.as_str()).collect();
    let set_b: HashSet<&str> = b.meta.genres.iter().map(|s| s.as_str()).collect();
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count().max(1) as f64;
    let genre_jaccard = inter / union;

    let same_creator = !a.meta.effective_creator_ids.is_empty()
        && a.meta
            .effective_creator_ids
            .iter()
            .any(|cid| b.meta.effective_creator_ids.contains(cid));

    (0.62 * emb_sim + 0.28 * genre_jaccard + if same_creator { 0.10 } else { 0.0 }).clamp(0.0, 1.0)
}

#[derive(Debug, Clone)]
pub struct MmrCandidate<'a> {
    pub entry: &'a CatalogSeriesEntry,
    pub score: f64,
    pub axis_sim: f64,
    pub closest_cluster_id: Option<usize>,
    pub outside_top_genre: bool,
}

/// Selects 5 diverse primary matches using Greedy MMR with cluster-share balancing + 1 Wildcard slot (6th).
/// Enforces max 2 recommendations per real creator.
pub fn select_mmr_slate<'a>(
    candidates: &[MmrCandidate<'a>],
    mmr_lambda: f64,
    cluster_count: usize,
) -> Vec<(usize, bool)> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let primary_target = RECOMMENDATION_COUNT - 1;
    let mut selected_indices: Vec<usize> = Vec::with_capacity(RECOMMENDATION_COUNT);
    let mut selected_set: HashSet<usize> = HashSet::new();
    let mut creator_counts: HashMap<i32, usize> = HashMap::new();
    let mut cluster_selected_counts: HashMap<usize, usize> = HashMap::new();

    let can_pick = |entry: &CatalogSeriesEntry, counts: &HashMap<i32, usize>| -> bool {
        entry
            .meta
            .effective_creator_ids
            .iter()
            .all(|cid| counts.get(cid).copied().unwrap_or(0) < MAX_PER_CREATOR)
    };

    for _slot in 0..primary_target {
        let mut best_idx: Option<usize> = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for (idx, cand) in candidates.iter().enumerate() {
            if selected_set.contains(&idx) || !can_pick(cand.entry, &creator_counts) {
                continue;
            }

            let max_sim_to_selected = if selected_indices.is_empty() {
                0.0
            } else {
                selected_indices
                    .iter()
                    .map(|&s_idx| series_pair_similarity(cand.entry, candidates[s_idx].entry))
                    .fold(0.0_f64, f64::max)
            };

            // Gentle multi-interest cluster representation bonus when user has K >= 2 distinct clusters
            let cluster_diversity_bonus = if cluster_count >= 2 {
                if let Some(cid) = cand.closest_cluster_id {
                    let already = cluster_selected_counts.get(&cid).copied().unwrap_or(0);
                    if already == 0 && !selected_indices.is_empty() {
                        0.045
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let mmr_val = mmr_lambda * cand.score - (1.0 - mmr_lambda) * max_sim_to_selected
                + cluster_diversity_bonus;

            if mmr_val > best_mmr {
                best_mmr = mmr_val;
                best_idx = Some(idx);
            }
        }

        let Some(chosen) = best_idx else {
            break;
        };
        selected_set.insert(chosen);
        selected_indices.push(chosen);
        for &cid in &candidates[chosen].entry.meta.effective_creator_ids {
            *creator_counts.entry(cid).or_insert(0) += 1;
        }
        if let Some(cl_id) = candidates[chosen].closest_cluster_id {
            *cluster_selected_counts.entry(cl_id).or_insert(0) += 1;
        }
    }

    let mut result: Vec<(usize, bool)> = selected_indices.iter().map(|&i| (i, false)).collect();

    // 6th Slot: Wildcard surprise outside dominant genres with high mood/axis fit & low overlap with primary 5
    let wildcard_idx = candidates
        .iter()
        .enumerate()
        .filter(|(idx, c)| {
            !selected_set.contains(idx)
                && c.outside_top_genre
                && can_pick(c.entry, &creator_counts)
        })
        .max_by(|(_, a), (_, b)| {
            let wa = 0.60 * a.axis_sim + 0.40 * a.score;
            let wb = 0.60 * b.axis_sim + 0.40 * b.score;
            wa.total_cmp(&wb)
        })
        .map(|(i, _)| i)
        .or_else(|| {
            candidates
                .iter()
                .enumerate()
                .find(|(idx, c)| {
                    !selected_set.contains(idx) && can_pick(c.entry, &creator_counts)
                })
                .map(|(i, _)| i)
        });

    if let Some(w_idx) = wildcard_idx {
        result.push((w_idx, true));
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shannon_entropy_gives_lower_lambda_to_diverse_readers() {
        let mut single = HashMap::new();
        single.insert("HORROR".to_string(), 10.0);
        let mut diverse = HashMap::new();
        diverse.insert("HORROR".to_string(), 5.0);
        diverse.insert("COMEDY".to_string(), 5.0);
        diverse.insert("FANTASY".to_string(), 5.0);
        diverse.insert("ROMANCE".to_string(), 5.0);

        let e_single = compute_genre_entropy(&single);
        let e_diverse = compute_genre_entropy(&diverse);
        assert!(e_single < 0.01);
        assert!(e_diverse > 0.99);
        assert!(compute_dynamic_mmr_lambda(e_diverse) < compute_dynamic_mmr_lambda(e_single));
    }
}
