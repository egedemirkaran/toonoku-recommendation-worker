use crate::types::ClusterDebugInfo;

pub const MAX_CLUSTERS: usize = 3;
/// Minimum cosine similarity to join an existing taste cluster (below this -> spawns a distinct cluster!)
const CLUSTER_JOIN_THRESHOLD: f64 = 0.62;

#[derive(Debug, Clone)]
pub struct TasteCluster {
    pub id: usize,
    pub centroid: Vec<f64>,
    pub total_weight: f64,
    pub share: f64,
    pub member_series_ids: Vec<i32>,
    pub member_titles: Vec<String>,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct WeightedEmbeddingItem {
    pub series_id: i32,
    pub title: String,
    pub primary_genre_tr: String,
    pub weight: f64,
    pub embedding: Vec<f64>,
}

pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a <= 1e-12 || norm_b <= 1e-12 {
        return 0.0;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
}

fn normalize_vec(v: &mut [f64]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Spherical Leader-Follower + 2-pass K-Means refinement producing K = 1..=3 distinct user taste clusters.
/// Solves the single-centroid averaging trap (e.g. reader who loves BOTH Horror and Comedy gets 2 clusters!).
pub fn build_multi_interest_clusters(
    items: &[WeightedEmbeddingItem],
    neg_centroid: Option<&[f64]>,
    neg_penalty: f64,
) -> Vec<TasteCluster> {
    let valid: Vec<&WeightedEmbeddingItem> = items
        .iter()
        .filter(|it| !it.embedding.is_empty() && it.weight > 0.0)
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }

    let dim = valid[0].embedding.len();
    // Sort heaviest series first so core favorites seed the clusters deterministically
    let mut sorted = valid;
    sorted.sort_by(|a, b| b.weight.total_cmp(&a.weight));

    struct Accum {
        sum: Vec<f64>,
        centroid: Vec<f64>,
        weight: f64,
        ids: Vec<i32>,
        titles: Vec<String>,
        genres: Vec<String>,
    }

    let mut clusters: Vec<Accum> = Vec::new();
    for item in &sorted {
        if item.embedding.len() != dim {
            continue;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_sim = f64::NEG_INFINITY;
        for (idx, cl) in clusters.iter().enumerate() {
            let sim = cosine_similarity(&item.embedding, &cl.centroid);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }

        if best_sim >= CLUSTER_JOIN_THRESHOLD || clusters.len() >= MAX_CLUSTERS {
            let idx = best_idx.unwrap_or(0);
            let cl = &mut clusters[idx];
            for i in 0..dim {
                cl.sum[i] += item.embedding[i] * item.weight;
            }
            cl.weight += item.weight;
            cl.centroid = cl.sum.clone();
            normalize_vec(&mut cl.centroid);
            cl.ids.push(item.series_id);
            cl.titles.push(item.title.clone());
            cl.genres.push(item.primary_genre_tr.clone());
        } else {
            let mut centroid = item.embedding.clone();
            normalize_vec(&mut centroid);
            let sum: Vec<f64> = item.embedding.iter().map(|v| v * item.weight).collect();
            clusters.push(Accum {
                sum,
                centroid,
                weight: item.weight,
                ids: vec![item.series_id],
                titles: vec![item.title.clone()],
                genres: vec![item.primary_genre_tr.clone()],
            });
        }
    }

    // One spherical K-Means reassignment pass when K > 1 for tighter centroids
    if clusters.len() > 1 && sorted.len() > clusters.len() {
        let old_centroids: Vec<Vec<f64>> = clusters.iter().map(|c| c.centroid.clone()).collect();
        let mut next: Vec<Accum> = old_centroids
            .iter()
            .map(|c| Accum {
                sum: vec![0.0; dim],
                centroid: c.clone(),
                weight: 0.0,
                ids: Vec::new(),
                titles: Vec::new(),
                genres: Vec::new(),
            })
            .collect();

        for item in &sorted {
            if item.embedding.len() != dim {
                continue;
            }
            let best_idx = old_centroids
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    cosine_similarity(&item.embedding, a)
                        .total_cmp(&cosine_similarity(&item.embedding, b))
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let cl = &mut next[best_idx];
            for i in 0..dim {
                cl.sum[i] += item.embedding[i] * item.weight;
            }
            cl.weight += item.weight;
            cl.ids.push(item.series_id);
            cl.titles.push(item.title.clone());
            cl.genres.push(item.primary_genre_tr.clone());
        }
        next.retain(|c| c.weight > 0.0);
        for cl in &mut next {
            cl.centroid = cl.sum.clone();
            normalize_vec(&mut cl.centroid);
        }
        if !next.is_empty() {
            clusters = next;
        }
    }

    // Apply Rocchio negative repulsion to each cluster centroid and compute cluster shares
    clusters.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    let total_w: f64 = clusters.iter().map(|c| c.weight).sum::<f64>().max(1e-6);

    clusters
        .into_iter()
        .enumerate()
        .map(|(id, mut cl)| {
            if let Some(neg) = neg_centroid {
                if neg.len() == dim {
                    for i in 0..dim {
                        cl.centroid[i] -= neg_penalty * neg[i];
                    }
                    normalize_vec(&mut cl.centroid);
                }
            }
            let label = cl
                .genres
                .first()
                .cloned()
                .unwrap_or_else(|| format!("Küme {}", id + 1));
            TasteCluster {
                id,
                centroid: cl.centroid,
                total_weight: cl.weight,
                share: cl.weight / total_w,
                member_series_ids: cl.ids,
                member_titles: cl.titles,
                label,
            }
        })
        .collect()
}

/// Evaluates candidate similarity against user's multi-interest clusters (max-cluster match + optional session blend)
pub fn score_candidate_against_clusters(
    candidate_emb: &[f64],
    clusters: &[TasteCluster],
    session_vec: Option<&[f64]>,
) -> (f64, Option<usize>) {
    if candidate_emb.is_empty() || clusters.is_empty() {
        return (0.5, None);
    }

    let mut best_cluster_id: Option<usize> = None;
    let mut best_sim = f64::NEG_INFINITY;
    for cl in clusters {
        // Weight slightly by cluster share so dominant interest gently edges out tiny outlier clusters
        let raw_cos = cosine_similarity(candidate_emb, &cl.centroid);
        let mapped = ((raw_cos + 1.0) / 2.0).clamp(0.0, 1.0);
        let score = mapped * (0.92 + 0.08 * cl.share);
        if score > best_sim {
            best_sim = score;
            best_cluster_id = Some(cl.id);
        }
    }

    let long_term_sim = best_sim.clamp(0.0, 1.0);
    let final_sim = if let Some(svec) = session_vec {
        if svec.len() == candidate_emb.len() {
            let session_sim = ((cosine_similarity(candidate_emb, svec) + 1.0) / 2.0).clamp(0.0, 1.0);
            0.78 * long_term_sim + 0.22 * session_sim
        } else {
            long_term_sim
        }
    } else {
        long_term_sim
    };

    (final_sim.clamp(0.0, 1.0), best_cluster_id)
}

pub fn clusters_to_debug(clusters: &[TasteCluster]) -> Vec<ClusterDebugInfo> {
    clusters
        .iter()
        .map(|c| ClusterDebugInfo {
            cluster_id: c.id,
            share_pct: (c.share * 100.0).round() as i32,
            label: c.label.clone(),
            member_series_ids: c.member_series_ids.clone(),
            member_titles: c.member_titles.clone(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_orthogonal_horror_and_comedy_into_two_distinct_clusters() {
        let items = vec![
            WeightedEmbeddingItem {
                series_id: 1,
                title: "ONLAR".into(),
                primary_genre_tr: "Korku".into(),
                weight: 3.0,
                embedding: vec![1.0, 0.0, 0.0],
            },
            WeightedEmbeddingItem {
                series_id: 2,
                title: "Majesteleri".into(),
                primary_genre_tr: "Korku".into(),
                weight: 2.5,
                embedding: vec![0.96, 0.05, 0.0],
            },
            WeightedEmbeddingItem {
                series_id: 3,
                title: "Ecnebiler".into(),
                primary_genre_tr: "Komedi".into(),
                weight: 2.0,
                embedding: vec![0.0, 1.0, 0.0],
            },
        ];

        let clusters = build_multi_interest_clusters(&items, None, 0.35);
        assert_eq!(clusters.len(), 2);

        // Both a pure Horror candidate AND a pure Comedy candidate should score high (NOT averaged to ~0.7!)
        let (horror_sim, h_cid) = score_candidate_against_clusters(&[0.99, 0.0, 0.0], &clusters, None);
        let (comedy_sim, c_cid) = score_candidate_against_clusters(&[0.0, 0.99, 0.0], &clusters, None);
        assert!(horror_sim > 0.93);
        assert!(comedy_sim > 0.90);
        assert_ne!(h_cid, c_cid);
    }
}
