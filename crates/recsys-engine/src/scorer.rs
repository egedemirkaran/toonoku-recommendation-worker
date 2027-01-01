use crate::bandit::{
    classify_user_segment, compute_impression_fatigue, default_bandit_state, invert_6x6,
    score_with_linucb,
};
use crate::bayes::{calibrate_match_pct, compute_bayes_quality, CatalogPriors};
use crate::clustering::{
    build_multi_interest_clusters, clusters_to_debug, score_candidate_against_clusters,
    TasteCluster, WeightedEmbeddingItem,
};
use crate::decay::{
    compute_hybrid_decay, compute_normalized_series_read_weight, compute_personal_half_life_days,
    compute_session_intent_weight,
};
use crate::mmr::{
    compute_dynamic_mmr_lambda, compute_genre_entropy, select_mmr_slate, MmrCandidate,
};
use crate::nlp::{build_catalog_stem_idf, extract_turkish_stems, match_trope_mood_phrases};
use crate::pagerank::compute_personalized_pagerank;
use crate::types::{
    BanditModelState, BipartiteGraph, CandidateDebugBreakdown, CatalogSeriesEntry,
    StoredRecommendationItem, TasteDnaAxes, UserPreferencesRow, UserSignalBundle,
    UserSimulationDebug, BANDIT_DIM, FEATURE_NAMES,
};
use chrono::Utc;
use std::collections::{HashMap, HashSet};

const ROCCHIO_NEGATIVE_WEIGHT: f64 = 0.35;

pub struct MathRecommendationResult {
    pub segment: String,
    pub items: Vec<StoredRecommendationItem>,
    pub taste_dna_axes: TasteDnaAxes,
    pub dominant_genres: Vec<String>,
    pub fallback_archetype: String,
    pub fallback_feedback: String,
    pub fallback_tip: String,
    pub debug: UserSimulationDebug,
}

pub fn genre_to_turkish(genre: &str) -> &'static str {
    match genre.to_uppercase().as_str() {
        "ACTION" => "Aksiyon",
        "ROMANCE" => "Romantik",
        "FANTASY" => "Fantastik",
        "COMEDY" => "Komedi",
        "HORROR" => "Korku",
        "SCIENCE_FICTION" => "Bilim Kurgu",
        "DRAMA" => "Drama",
        "THRILLER" => "Gerilim",
        "HISTORICAL" => "Tarihi",
        "PSYCHOLOGICAL" => "Psikolojik",
        "SLICE_OF_LIFE" => "Günlük Yaşam",
        _ => "Çizgi Roman",
    }
}

/// Full 7-Layer Dynamic RecSys Pipeline:
/// 1. Dual-Horizon Adaptive Personal Half-Life + Short-Term 3h Session Intent
/// 2. Multi-Interest Spherical Clustering (K = 1..3)
/// 3. Bipartite User <-> Series Personalized PageRank (2-hop & 3-hop)
/// 4. Turkish Stem TF-IDF Trope & Mood Matching
/// 5. Empirical Bayes Quality + Continuous Catalog-Percentile Maturity + Z-Score Match% Calibration
/// 6. Closed-Loop Contextual Bandit (LinUCB learned weights + UCB exploration bonus + Impression Fatigue)
/// 7. Dynamic Shannon-Entropy MMR Slate Optimization (5 primary + 1 Wildcard)
pub fn score_and_explain(
    bundle: &UserSignalBundle,
    catalog: &[CatalogSeriesEntry],
    bipartite_graph: &BipartiteGraph,
    bandit_models: &HashMap<String, BanditModelState>,
) -> MathRecommendationResult {
    let catalog_by_id: HashMap<i32, &CatalogSeriesEntry> =
        catalog.iter().map(|c| (c.meta.id, c)).collect();

    let dim = catalog
        .iter()
        .find(|c| !c.profile.embedding.is_empty())
        .map(|c| c.profile.embedding.len())
        .unwrap_or(0);

    // 1. Combine explicit signals + panel/dwell/binge/partial normalized read summaries
    struct RawInteraction {
        series_id: i32,
        weight: f64,
        age_hours: f64,
        is_negative: bool,
    }

    let mut raw_interactions: Vec<RawInteraction> = Vec::new();
    for s in &bundle.signals {
        raw_interactions.push(RawInteraction {
            series_id: s.series_id,
            weight: s.weight,
            age_hours: s.age_hours.max(0.0),
            is_negative: s.is_negative,
        });
    }
    for rs in &bundle.read_summaries {
        if let Some(entry) = catalog_by_id.get(&rs.series_id) {
            let norm_w = compute_normalized_series_read_weight(
                rs.completed_chapters,
                rs.partial_engaged_chapters,
                rs.total_dwell_seconds,
                rs.binge_chapters_2h,
                entry.profile.avg_images_per_chapter,
                entry.profile.estimated_panels_per_image,
            );
            if norm_w > 0.0 {
                raw_interactions.push(RawInteraction {
                    series_id: rs.series_id,
                    weight: norm_w,
                    age_hours: rs.latest_age_hours.max(0.0),
                    is_negative: false,
                });
            } else if rs.early_bounce_chapters > 0 {
                raw_interactions.push(RawInteraction {
                    series_id: rs.series_id,
                    weight: 1.2,
                    age_hours: rs.latest_age_hours.max(0.0),
                    is_negative: true,
                });
            }
        }
    }

    // Sort interactions newest-first so recency_rank is exact
    raw_interactions.sort_by(|a, b| a.age_hours.total_cmp(&b.age_hours));
    let pos_ages: Vec<f64> = raw_interactions
        .iter()
        .filter(|i| !i.is_negative)
        .map(|i| i.age_hours)
        .collect();
    let personal_half_life_days = compute_personal_half_life_days(&pos_ages);

    let mut neg_vec = vec![0.0_f64; dim];
    let mut neg_weight_sum = 0.0_f64;
    let mut session_vec = vec![0.0_f64; dim];
    let mut session_weight_sum = 0.0_f64;

    let mut axis_acc = [0.0_f64; 5];
    let mut axis_weight_sum = 0.0_f64;
    let mut genre_weights: HashMap<String, f64> = HashMap::new();
    let mut user_stem_weights: HashMap<String, f64> = HashMap::new();
    let mut art_weights: HashMap<String, f64> = HashMap::new();
    let mut preferred_creators: HashSet<i32> = HashSet::new();
    let mut positive_series_weights: HashMap<i32, f64> = HashMap::new();

    let mut pos_rank = 0usize;
    for inter in &raw_interactions {
        let Some(entry) = catalog_by_id.get(&inter.series_id) else {
            continue;
        };
        let rank = if inter.is_negative { 0 } else { pos_rank };
        if !inter.is_negative {
            pos_rank += 1;
        }
        let decay = compute_hybrid_decay(inter.age_hours, rank, personal_half_life_days);
        let eff = inter.weight.abs() * decay;

        if inter.is_negative {
            if dim > 0 && entry.profile.embedding.len() == dim {
                for i in 0..dim {
                    neg_vec[i] += entry.profile.embedding[i] * eff;
                }
                neg_weight_sum += eff;
            }
        } else {
            *positive_series_weights.entry(inter.series_id).or_insert(0.0) += eff;

            // Short-term 3-hour session intent vector
            let sess_w = compute_session_intent_weight(inter.age_hours) * inter.weight.abs();
            if sess_w > 0.0 && dim > 0 && entry.profile.embedding.len() == dim {
                for i in 0..dim {
                    session_vec[i] += entry.profile.embedding[i] * sess_w;
                }
                session_weight_sum += sess_w;
            }

            axis_acc[0] += entry.profile.darkness_score as f64 * eff;
            axis_acc[1] += entry.profile.humor_score as f64 * eff;
            axis_acc[2] += entry.profile.romance_score as f64 * eff;
            axis_acc[3] += entry.profile.action_score as f64 * eff;
            axis_acc[4] += entry.profile.emotional_score as f64 * eff;
            axis_weight_sum += eff;

            for g in &entry.meta.genres {
                *genre_weights.entry(g.to_uppercase()).or_insert(0.0) += eff;
            }
            for phrase in entry.profile.tropes.iter().chain(entry.profile.moods.iter()) {
                for stem in extract_turkish_stems(phrase) {
                    *user_stem_weights.entry(stem).or_insert(0.0) += eff;
                }
            }
            if !entry.profile.art_style.is_empty() {
                for stem in extract_turkish_stems(&entry.profile.art_style) {
                    *art_weights.entry(stem).or_insert(0.0) += eff;
                }
            }
            if inter.weight >= 1.5 {
                for &cid in &entry.meta.effective_creator_ids {
                    preferred_creators.insert(cid);
                }
            }
        }
    }

    // Apply explicit cold-start / calibration preferences
    let mut avoided_genres: HashSet<String> = HashSet::new();
    if let Some(prefs) = &bundle.preferences {
        apply_preferences_to_axes(prefs, &mut axis_acc, &mut axis_weight_sum);
        for phrase in prefs
            .preferred_tropes
            .iter()
            .chain(prefs.preferred_moods.iter())
        {
            for stem in extract_turkish_stems(phrase) {
                *user_stem_weights.entry(stem).or_insert(0.0) += 2.0;
            }
        }
        for s in &prefs.preferred_art_styles {
            for stem in extract_turkish_stems(s) {
                *art_weights.entry(stem).or_insert(0.0) += 1.5;
            }
        }
        for g in &prefs.avoided_genres {
            avoided_genres.insert(g.to_uppercase());
        }
    }

    // 2. Build Multi-Interest Clusters (K = 1..3) + Optional Short-Term Session Vector
    let neg_centroid = if dim > 0 && neg_weight_sum > 0.0 {
        Some(neg_vec.iter().map(|v| v / neg_weight_sum).collect::<Vec<f64>>())
    } else {
        None
    };
    let has_session_intent = dim > 0 && session_weight_sum > 0.0;
    let norm_session_vec = if has_session_intent {
        Some(
            session_vec
                .iter()
                .map(|v| v / session_weight_sum)
                .collect::<Vec<f64>>(),
        )
    } else {
        None
    };

    let cluster_inputs: Vec<WeightedEmbeddingItem> = positive_series_weights
        .iter()
        .filter_map(|(&sid, &w)| {
            let entry = catalog_by_id.get(&sid)?;
            let primary_genre_tr = entry
                .meta
                .genres
                .first()
                .map(|g| genre_to_turkish(g).to_string())
                .unwrap_or_else(|| "Genel".to_string());
            Some(WeightedEmbeddingItem {
                series_id: sid,
                title: entry.meta.title.clone(),
                primary_genre_tr,
                weight: w,
                embedding: entry.profile.embedding.clone(),
            })
        })
        .collect();

    let clusters = build_multi_interest_clusters(
        &cluster_inputs,
        neg_centroid.as_deref(),
        ROCCHIO_NEGATIVE_WEIGHT,
    );

    // 3. Bipartite Personalized PageRank (2-hop & 3-hop)
    let pagerank_scores = compute_personalized_pagerank(bipartite_graph, &positive_series_weights);

    // 4. Catalog IDF for Turkish trope/mood matching + Empirical Bayes priors
    let catalog_terms: Vec<Vec<String>> = catalog
        .iter()
        .map(|c| {
            c.profile
                .tropes
                .iter()
                .chain(c.profile.moods.iter())
                .cloned()
                .collect()
        })
        .collect();
    let catalog_idf = build_catalog_stem_idf(&catalog_terms);
    let bayes_priors = CatalogPriors::compute(catalog);

    // 5. Select active LinUCB Bandit model for user's segment
    let segment = classify_user_segment(bundle.read_series_ids.len()).to_string();
    let bandit_state = bandit_models
        .get(&segment)
        .filter(|b| b.sample_count >= 15)
        .or_else(|| bandit_models.get("global").filter(|b| b.sample_count >= 15))
        .cloned()
        .unwrap_or_else(|| default_bandit_state(&segment));
    let bandit_a_inv = invert_6x6(&bandit_state.matrix_a);

    // 6. Compute Taste DNA axes, dominant genres, and Shannon-Entropy MMR lambda
    let taste_dna_axes = if axis_weight_sum > 0.0 {
        TasteDnaAxes {
            darkness: (axis_acc[0] / axis_weight_sum).round().clamp(0.0, 100.0) as i32,
            humor: (axis_acc[1] / axis_weight_sum).round().clamp(0.0, 100.0) as i32,
            romance: (axis_acc[2] / axis_weight_sum).round().clamp(0.0, 100.0) as i32,
            action: (axis_acc[3] / axis_weight_sum).round().clamp(0.0, 100.0) as i32,
            emotional: (axis_acc[4] / axis_weight_sum).round().clamp(0.0, 100.0) as i32,
        }
    } else {
        TasteDnaAxes::default()
    };

    let genre_entropy = compute_genre_entropy(&genre_weights);
    let dynamic_mmr_lambda = compute_dynamic_mmr_lambda(genre_entropy);

    let mut dominant_genres_sorted: Vec<(String, f64)> = genre_weights.into_iter().collect();
    dominant_genres_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let dominant_genres: Vec<String> = dominant_genres_sorted
        .iter()
        .take(3)
        .map(|(g, _)| g.clone())
        .collect();
    let top_genre_set: HashSet<String> = dominant_genres.iter().take(2).cloned().collect();

    let read_set: HashSet<i32> = bundle.read_series_ids.iter().copied().collect();
    let dismissed_set: HashSet<i32> = bundle.dismissed_series_ids.iter().copied().collect();
    let now = Utc::now();

    struct InternalCandidate<'a> {
        entry: &'a CatalogSeriesEntry,
        features: [f64; BANDIT_DIM],
        raw_linear: f64,
        ucb_bonus: f64,
        fatigue_mult: f64,
        final_score: f64,
        axis_sim: f64,
        closest_cluster_id: Option<usize>,
        matched_tags: Vec<String>,
        outside_top_genre: bool,
    }

    let mut eligible: Vec<InternalCandidate<'_>> = Vec::new();
    let mut excluded_debug: Vec<CandidateDebugBreakdown> = Vec::new();

    for entry in catalog {
        let exclusion_reason = if entry.meta.chapters_count <= 0 {
            Some("0 bölüm (yakında)".to_string())
        } else if entry.meta.status.eq_ignore_ascii_case("CANCELLED") {
            Some("İptal edildi".to_string())
        } else if dismissed_set.contains(&entry.meta.id) {
            Some("İlgilenmiyorum (14g cooldown)".to_string())
        } else if read_set.contains(&entry.meta.id) {
            Some("Zaten okundu".to_string())
        } else if entry
            .meta
            .genres
            .iter()
            .any(|g| avoided_genres.contains(&g.to_uppercase()))
        {
            Some("Kaçınılan tür".to_string())
        } else {
            None
        };

        // Compute all 6 features even for excluded rows so Admin Simulator shows full transparency!
        let (vec_sim, closest_cluster_id) = score_candidate_against_clusters(
            &entry.profile.embedding,
            &clusters,
            norm_session_vec.as_deref(),
        );

        let axis_dist = ((taste_dna_axes.darkness - entry.profile.darkness_score).abs()
            + (taste_dna_axes.humor - entry.profile.humor_score).abs()
            + (taste_dna_axes.romance - entry.profile.romance_score).abs()
            + (taste_dna_axes.action - entry.profile.action_score).abs()
            + (taste_dna_axes.emotional - entry.profile.emotional_score).abs())
            as f64
            / 500.0;
        let axis_sim = (1.0 - axis_dist).clamp(0.0, 1.0);

        let (trope_mood_sim, mut matched_tags) = match_trope_mood_phrases(
            &user_stem_weights,
            &catalog_idf,
            &entry.profile.tropes,
            &entry.profile.moods,
        );

        let art_stems = extract_turkish_stems(&entry.profile.art_style);
        let art_hit = art_stems.iter().any(|s| art_weights.contains_key(s));
        let art_bonus = if art_hit { 0.12 } else { 0.0 };
        let axis_trope = (0.55 * axis_sim + 0.35 * trope_mood_sim + art_bonus).clamp(0.0, 1.0);

        let page_rank = pagerank_scores.get(&entry.meta.id).copied().unwrap_or(0.0);
        let bayes_quality = compute_bayes_quality(entry, &bayes_priors);

        let creator_affinity = if entry
            .meta
            .effective_creator_ids
            .iter()
            .any(|cid| preferred_creators.contains(cid))
        {
            1.0
        } else {
            0.0
        };

        let freshness = if entry.meta.status.eq_ignore_ascii_case("COMPLETED") {
            0.82
        } else if entry.meta.status.eq_ignore_ascii_case("HIATUS") {
            0.25
        } else {
            match entry.meta.latest_chapter_at {
                Some(dt) => {
                    let days = (now - dt).num_days().max(0) as f64;
                    if days <= 30.0 {
                        1.0
                    } else if days <= 90.0 {
                        0.65
                    } else {
                        0.30
                    }
                }
                None => 0.15,
            }
        };

        let features = [
            vec_sim,
            axis_trope,
            page_rank,
            bayes_quality,
            creator_affinity,
            freshness,
        ];
        let (raw_linear, ucb_bonus) =
            score_with_linucb(&bandit_state, bandit_a_inv.as_ref(), &features);
        let unclicked_count = bundle
            .unclicked_impressions
            .get(&entry.meta.id)
            .copied()
            .unwrap_or(0);
        let fatigue_mult = compute_impression_fatigue(unclicked_count);
        let final_score = (raw_linear + ucb_bonus) * fatigue_mult;

        if matched_tags.is_empty() {
            matched_tags = entry
                .profile
                .moods
                .iter()
                .take(2)
                .cloned()
                .chain(
                    entry
                        .meta
                        .genres
                        .iter()
                        .take(2)
                        .map(|g| genre_to_turkish(g).to_string()),
                )
                .take(3)
                .collect();
        }

        if let Some(reason) = exclusion_reason {
            excluded_debug.push(CandidateDebugBreakdown {
                series_id: entry.meta.id,
                slug: entry.meta.slug.clone(),
                title: entry.meta.title.clone(),
                status: entry.meta.status.clone(),
                selection_state: "EXCLUDED".to_string(),
                exclusion_reason: Some(reason),
                vec_sim: round4(vec_sim),
                axis_trope: round4(axis_trope),
                page_rank: round4(page_rank),
                bayes_quality: round4(bayes_quality),
                creator_affinity: round4(creator_affinity),
                freshness: round4(freshness),
                raw_linear_score: round4(raw_linear),
                ucb_bonus: round4(ucb_bonus),
                fatigue_multiplier: round4(fatigue_mult),
                final_score: round4(final_score),
                match_pct: 0,
                closest_cluster_id,
                matched_tags,
            });
            continue;
        }

        let outside_top_genre = !top_genre_set.is_empty()
            && !entry
                .meta
                .genres
                .iter()
                .any(|g| top_genre_set.contains(&g.to_uppercase()));

        eligible.push(InternalCandidate {
            entry,
            features,
            raw_linear,
            ucb_bonus,
            fatigue_mult,
            final_score,
            axis_sim,
            closest_cluster_id,
            matched_tags,
            outside_top_genre,
        });
    }

    eligible.sort_by(|a, b| b.final_score.total_cmp(&a.final_score));

    // Pool statistics for z-score calibrated matchPct
    let pool_n = eligible.len().max(1) as f64;
    let pool_mean = eligible.iter().map(|c| c.final_score).sum::<f64>() / pool_n;
    let pool_var = eligible
        .iter()
        .map(|c| (c.final_score - pool_mean).powi(2))
        .sum::<f64>()
        / pool_n;
    let pool_std = pool_var.sqrt();

    // 7. Dynamic Shannon-Entropy MMR Slate Selection (5 primary + 1 Wildcard)
    let mmr_inputs: Vec<MmrCandidate<'_>> = eligible
        .iter()
        .map(|c| MmrCandidate {
            entry: c.entry,
            score: c.final_score,
            axis_sim: c.axis_sim,
            closest_cluster_id: c.closest_cluster_id,
            outside_top_genre: c.outside_top_genre,
        })
        .collect();

    let picked = select_mmr_slate(&mmr_inputs, dynamic_mmr_lambda, clusters.len());

    let mut selected_items: Vec<StoredRecommendationItem> = Vec::with_capacity(picked.len());
    let mut selection_state_by_idx: HashMap<usize, String> = HashMap::new();

    for (slot_pos, &(cand_idx, is_wildcard)) in picked.iter().enumerate() {
        let cand = &eligible[cand_idx];
        let match_pct = calibrate_match_pct(cand.final_score, pool_mean, pool_std, is_wildcard);
        let reason_text =
            build_deterministic_reason(cand.entry, &cand.matched_tags, match_pct, is_wildcard);
        selection_state_by_idx.insert(
            cand_idx,
            if is_wildcard {
                "WILDCARD_#6".to_string()
            } else {
                format!("SELECTED_#{}", slot_pos + 1)
            },
        );
        selected_items.push(StoredRecommendationItem {
            series_id: cand.entry.meta.id,
            score: round4(cand.final_score),
            match_pct,
            is_wildcard,
            reason_text,
            matched_tags: cand.matched_tags.clone(),
            feature_vector: cand.features.iter().map(|v| round4(*v)).collect(),
            ucb_bonus: round4(cand.ucb_bonus),
            cluster_id: cand.closest_cluster_id,
        });
    }

    // Build complete transparent debug matrix (eligible sorted by score + excluded)
    let mut debug_candidates: Vec<CandidateDebugBreakdown> = eligible
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let state = selection_state_by_idx
                .get(&idx)
                .cloned()
                .unwrap_or_else(|| "CANDIDATE".to_string());
            let is_wild = state == "WILDCARD_#6";
            CandidateDebugBreakdown {
                series_id: c.entry.meta.id,
                slug: c.entry.meta.slug.clone(),
                title: c.entry.meta.title.clone(),
                status: c.entry.meta.status.clone(),
                selection_state: state,
                exclusion_reason: None,
                vec_sim: round4(c.features[0]),
                axis_trope: round4(c.features[1]),
                page_rank: round4(c.features[2]),
                bayes_quality: round4(c.features[3]),
                creator_affinity: round4(c.features[4]),
                freshness: round4(c.features[5]),
                raw_linear_score: round4(c.raw_linear),
                ucb_bonus: round4(c.ucb_bonus),
                fatigue_multiplier: round4(c.fatigue_mult),
                final_score: round4(c.final_score),
                match_pct: calibrate_match_pct(c.final_score, pool_mean, pool_std, is_wild),
                closest_cluster_id: c.closest_cluster_id,
                matched_tags: c.matched_tags.clone(),
            }
        })
        .collect();
    debug_candidates.extend(excluded_debug);

    let (fallback_archetype, fallback_feedback, fallback_tip) =
        build_deterministic_persona(&taste_dna_axes, &dominant_genres, &clusters);

    let selected_series_ids: Vec<i32> = selected_items.iter().map(|i| i.series_id).collect();
    let debug = UserSimulationDebug {
        user_id: bundle.user_id,
        segment: segment.clone(),
        genre_entropy: round4(genre_entropy),
        dynamic_mmr_lambda: round4(dynamic_mmr_lambda),
        personal_half_life_days: (personal_half_life_days * 10.0).round() / 10.0,
        has_session_intent,
        active_weights: bandit_state.learned_weights,
        feature_names: FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
        taste_dna_axes: taste_dna_axes.clone(),
        clusters: clusters_to_debug(&clusters),
        selected_series_ids,
        candidates: debug_candidates,
    };

    MathRecommendationResult {
        segment,
        items: selected_items,
        taste_dna_axes,
        dominant_genres,
        fallback_archetype,
        fallback_feedback,
        fallback_tip,
        debug,
    }
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn apply_preferences_to_axes(
    prefs: &UserPreferencesRow,
    axis_acc: &mut [f64; 5],
    axis_weight_sum: &mut f64,
) {
    let pref_weight = 1.5;
    for mood in &prefs.preferred_moods {
        let m = mood.to_lowercase();
        let (d, h, r, a, e) = if m.contains("karanlık") || m.contains("gizem") {
            (85.0, 25.0, 35.0, 65.0, 70.0)
        } else if m.contains("aksiyon") || m.contains("epik") {
            (55.0, 40.0, 30.0, 90.0, 60.0)
        } else if m.contains("duygusal") || m.contains("dram") {
            (50.0, 30.0, 70.0, 40.0, 90.0)
        } else if m.contains("sıcak") || m.contains("rahat") {
            (15.0, 75.0, 65.0, 25.0, 65.0)
        } else if m.contains("gerilim") || m.contains("psikolojik") {
            (85.0, 20.0, 25.0, 60.0, 75.0)
        } else if m.contains("komik") || m.contains("eğlence") {
            (20.0, 90.0, 50.0, 45.0, 45.0)
        } else {
            (50.0, 50.0, 50.0, 50.0, 50.0)
        };
        axis_acc[0] += d * pref_weight;
        axis_acc[1] += h * pref_weight;
        axis_acc[2] += r * pref_weight;
        axis_acc[3] += a * pref_weight;
        axis_acc[4] += e * pref_weight;
        *axis_weight_sum += pref_weight;
    }
}

fn build_deterministic_reason(
    entry: &CatalogSeriesEntry,
    matched_tags: &[String],
    match_pct: i32,
    is_wildcard: bool,
) -> String {
    let tags_str = if matched_tags.is_empty() {
        entry
            .meta
            .genres
            .iter()
            .take(2)
            .map(|g| genre_to_turkish(g))
            .collect::<Vec<_>>()
            .join(" ve ")
    } else {
        matched_tags.iter().take(2).cloned().collect::<Vec<_>>().join(" ve ")
    };

    if is_wildcard {
        format!(
            "Alıştığın türlerin dışında ama {} tonuyla okuma ritmine şaşırtıcı derecede uyan bir keşif.",
            tags_str
        )
    } else if entry.meta.status.eq_ignore_ascii_case("COMPLETED") {
        format!(
            "{} odaklı zevkinle %{} uyum yakalayan, tek solukta bitirebileceğin tamamlanmış yerli seri.",
            tags_str, match_pct
        )
    } else {
        format!(
            "{} odaklı okuma zevkinle %{} uyum yakalayan, {} temposunda güçlü bir yerli seri.",
            tags_str,
            match_pct,
            entry.profile.pacing.to_lowercase()
        )
    }
}

fn build_deterministic_persona(
    axes: &TasteDnaAxes,
    dominant_genres: &[String],
    clusters: &[TasteCluster],
) -> (String, String, String) {
    let archetype = if axes.darkness >= 68 && axes.action >= 60 {
        "Gölge Avcısı"
    } else if axes.action >= 70 {
        "Adrenalin Okuru"
    } else if axes.emotional >= 70 && axes.romance >= 60 {
        "Duygu Yolcusu"
    } else if axes.humor >= 68 {
        "Neşeli Kaşif"
    } else if axes.darkness >= 65 {
        "Gizem Çözücü"
    } else if clusters.len() >= 2 {
        "Çok Yönlü Kaşif"
    } else {
        "Özgün Okur"
    };

    let genre_text = if dominant_genres.is_empty() {
        "farklı türlerdeki özgün yerli hikayelere".to_string()
    } else {
        dominant_genres
            .iter()
            .take(2)
            .map(|g| genre_to_turkish(g))
            .collect::<Vec<_>>()
            .join(" ve ")
            + " türüne"
    };

    let feedback = if clusters.len() >= 2 {
        let cluster_labels = clusters
            .iter()
            .take(2)
            .map(|c| c.label.as_str())
            .collect::<Vec<_>>()
            .join(" ve ");
        format!(
            "Okuma geçmişin {} odağında {} ayrı zevk ekseninde şekilleniyor. Aksiyon (%{}) ve duygusal derinlik (%{}) dengeni koruyarak iki dünyana da uyan serileri bir araya getirdik.",
            cluster_labels,
            clusters.len(),
            axes.action,
            axes.emotional
        )
    } else {
        format!(
            "Okuma geçmişin {} doğal bir ilgin olduğunu gösteriyor. Aksiyon (%{}) ve duygusal derinlik (%{}) dengesi güçlü hikayelerde çok daha uzun süre kaldığın için listeni bu ritme göre oluşturduk.",
            genre_text, axes.action, axes.emotional
        )
    };
    let tip = "Son slottaki 'Sürpriz Keşif' serisine şans vererek farklı türlerde yeni favoriler yakalayabilirsin.".to_string();

    (archetype.to_string(), feedback, tip)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pagerank::build_bipartite_graph;
    use crate::types::{BipartiteEdge, SeriesAiProfileData, SeriesMetadata, UserSignal};

    fn make_entry(
        id: i32,
        creators: Vec<i32>,
        genre: &str,
        status: &str,
        emb: Vec<f64>,
        darkness: i32,
        tropes: Vec<&str>,
    ) -> CatalogSeriesEntry {
        CatalogSeriesEntry {
            meta: SeriesMetadata {
                id,
                slug: format!("series-{id}"),
                title: format!("Series {id}"),
                synopsis: Some("Test".into()),
                genres: vec![genre.into()],
                status: status.into(),
                author_id: 2,
                effective_creator_ids: creators,
                cover_url: None,
                banner_url: None,
                chapters_count: 8,
                total_images_count: 80,
                avg_images_per_chapter: 10.0,
                latest_chapter_at: Some(Utc::now()),
            },
            profile: SeriesAiProfileData {
                series_id: id,
                content_hash: "abc".into(),
                sampled_chapters_count: 8,
                visual_format: "PAGE_BY_PAGE_COMIC".into(),
                estimated_panels_per_image: 4.0,
                avg_images_per_chapter: 10.0,
                total_images_count: 80,
                tropes: tropes.into_iter().map(|s| s.to_string()).collect(),
                moods: vec!["Karanlık".into(), "Gizemli".into()],
                art_style: "Siyah-beyaz manga".into(),
                pacing: "Hızlı".into(),
                protagonist_type: "Stratejist".into(),
                maturity_level: "Genç (+13)".into(),
                darkness_score: darkness,
                humor_score: 25,
                romance_score: 20,
                action_score: 80,
                emotional_score: 65,
                spoiler_free_summary: "Özet".into(),
                embedding: emb,
                model_version: "test".into(),
            },
            ch1_readers: 100.0,
            target_readers: 55.0,
            bookmark_count: 25.0,
            chapter_like_count: 60.0,
        }
    }

    #[test]
    fn full_dynamic_pipeline_selects_diverse_slate_with_calibrated_match_pct_and_debug() {
        let catalog = vec![
            make_entry(1, vec![10], "HORROR", "ONGOING", vec![1.0, 0.0, 0.0], 85, vec!["Karanlık Sırlar"]),
            make_entry(2, vec![11], "COMEDY", "ONGOING", vec![0.0, 1.0, 0.0], 15, vec!["Absürt Mizah"]),
            make_entry(3, vec![20], "HORROR", "ONGOING", vec![0.97, 0.05, 0.0], 82, vec!["Saray Sırları"]),
            make_entry(4, vec![20], "HORROR", "ONGOING", vec![0.95, 0.08, 0.0], 80, vec!["Karanlık Sirk"]),
            make_entry(5, vec![20], "HORROR", "ONGOING", vec![0.94, 0.09, 0.0], 78, vec!["Gizem"]), // 3rd from creator 20 -> capped
            make_entry(6, vec![30], "COMEDY", "COMPLETED", vec![0.05, 0.98, 0.0], 20, vec!["Absürt İş Yeri"]),
            make_entry(7, vec![40], "ACTION", "ONGOING", vec![0.75, 0.25, 0.2], 70, vec!["Hayatta Kalma"]),
            make_entry(8, vec![50], "FANTASY", "ONGOING", vec![0.60, 0.30, 0.5], 65, vec!["Büyü"]),
            make_entry(9, vec![60], "ROMANCE", "ONGOING", vec![0.35, 0.40, 0.8], 60, vec!["Aşk"]),
            make_entry(10, vec![70], "HORROR", "CANCELLED", vec![0.99, 0.0, 0.0], 90, vec!["İptal"]),
        ];

        let graph = build_bipartite_graph(&[
            BipartiteEdge { user_id: 1, series_id: 1, weight: 2.0 },
            BipartiteEdge { user_id: 2, series_id: 1, weight: 2.0 },
            BipartiteEdge { user_id: 2, series_id: 3, weight: 2.0 },
            BipartiteEdge { user_id: 3, series_id: 3, weight: 2.0 },
            BipartiteEdge { user_id: 3, series_id: 7, weight: 2.0 },
        ]);

        let bundle = UserSignalBundle {
            user_id: 1,
            signals: vec![
                UserSignal { series_id: 1, weight: 3.0, age_hours: 12.0, is_negative: false },
                UserSignal { series_id: 2, weight: 2.5, age_hours: 48.0, is_negative: false },
            ],
            read_summaries: vec![],
            read_series_ids: vec![1, 2],
            dismissed_series_ids: vec![],
            unclicked_impressions: HashMap::new(),
            preferences: None,
        };

        let res = score_and_explain(&bundle, &catalog, &graph, &HashMap::new());
        assert_eq!(res.items.len(), 6);
        // Should discover 2 distinct clusters (HORROR + COMEDY)
        assert_eq!(res.debug.clusters.len(), 2);
        // Top match should have calibrated matchPct >= 85 (NOT 61%)
        assert!(res.items[0].match_pct >= 85, "top match_pct={}", res.items[0].match_pct);
        // Cancelled series #10 excluded and creator 20 capped at max 2 of {3, 4, 5}
        assert!(!res.items.iter().any(|i| i.series_id == 10));
        let creator_20_selected = res
            .items
            .iter()
            .filter(|i| matches!(i.series_id, 3 | 4 | 5))
            .count();
        assert!(creator_20_selected <= 2, "creator_20_selected={creator_20_selected}");
        // Both cluster 0 (horror #3) and cluster 1 (comedy #6) represented in primary slate!
        assert!(res.items.iter().any(|i| i.series_id == 3));
        assert!(res.items.iter().any(|i| i.series_id == 6));
        // Every item carries its 6-dim feature vector for LinUCB closed-loop logging
        assert_eq!(res.items[0].feature_vector.len(), BANDIT_DIM);
        assert!(res.items.last().unwrap().is_wildcard);
    }
}
