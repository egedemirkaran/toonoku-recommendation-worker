use crate::types::{
    CatalogSeriesEntry, StoredRecommendationItem, TasteDnaAxes, UserPreferencesRow,
    UserSignalBundle,
};
use chrono::Utc;
use std::collections::{HashMap, HashSet};

pub const RECOMMENDATION_COUNT: usize = 6;
const MAX_PER_CREATOR: usize = 2;
const ROCCHIO_NEGATIVE_WEIGHT: f64 = 0.35;

pub struct MathRecommendationResult {
    pub items: Vec<StoredRecommendationItem>,
    pub taste_dna_axes: TasteDnaAxes,
    pub dominant_genres: Vec<String>,
    pub fallback_archetype: String,
    pub fallback_feedback: String,
    pub fallback_tip: String,
}

pub fn compute_time_decay(age_days: f64) -> f64 {
    if age_days <= 30.0 {
        1.0
    } else if age_days >= 90.0 {
        0.45
    } else {
        let t = (age_days - 30.0) / 60.0;
        1.0 - t * 0.55
    }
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

pub fn score_and_select_candidates(
    bundle: &UserSignalBundle,
    catalog: &[CatalogSeriesEntry],
) -> MathRecommendationResult {
    let catalog_by_id: HashMap<i32, &CatalogSeriesEntry> =
        catalog.iter().map(|c| (c.meta.id, c)).collect();

    let dim = catalog
        .iter()
        .find(|c| !c.profile.embedding.is_empty())
        .map(|c| c.profile.embedding.len())
        .unwrap_or(0);

    let mut pos_vec = vec![0.0_f64; dim];
    let mut neg_vec = vec![0.0_f64; dim];
    let mut pos_weight_sum = 0.0_f64;
    let mut neg_weight_sum = 0.0_f64;

    let mut axis_acc = [0.0_f64; 5]; // darkness, humor, romance, action, emotional
    let mut axis_weight_sum = 0.0_f64;
    let mut genre_weights: HashMap<String, f64> = HashMap::new();
    let mut trope_weights: HashMap<String, f64> = HashMap::new();
    let mut art_weights: HashMap<String, f64> = HashMap::new();
    let mut preferred_creators: HashSet<i32> =
        bundle.followed_creator_ids.iter().copied().collect();

    for signal in &bundle.signals {
        let Some(entry) = catalog_by_id.get(&signal.series_id) else {
            continue;
        };
        let decay = compute_time_decay(signal.age_days.max(0.0));
        let eff = signal.weight.abs() * decay;

        if signal.is_negative {
            if dim > 0 && entry.profile.embedding.len() == dim {
                for (i, val) in entry.profile.embedding.iter().enumerate() {
                    neg_vec[i] += val * eff;
                }
                neg_weight_sum += eff;
            }
        } else {
            if dim > 0 && entry.profile.embedding.len() == dim {
                for (i, val) in entry.profile.embedding.iter().enumerate() {
                    pos_vec[i] += val * eff;
                }
                pos_weight_sum += eff;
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
            for t in &entry.profile.tropes {
                *trope_weights.entry(t.to_lowercase()).or_insert(0.0) += eff;
            }
            if !entry.profile.art_style.is_empty() {
                *art_weights
                    .entry(entry.profile.art_style.to_lowercase())
                    .or_insert(0.0) += eff;
            }
            if signal.weight >= 1.5 {
                preferred_creators.insert(entry.meta.author_id);
            }
        }
    }

    // Apply cold-start / explicit preferences
    let mut avoided_genres: HashSet<String> = HashSet::new();
    if let Some(prefs) = &bundle.preferences {
        apply_preferences_to_axes(prefs, &mut axis_acc, &mut axis_weight_sum);
        for t in &prefs.preferred_tropes {
            *trope_weights.entry(t.to_lowercase()).or_insert(0.0) += 1.5;
        }
        for s in &prefs.preferred_art_styles {
            *art_weights.entry(s.to_lowercase()).or_insert(0.0) += 1.5;
        }
        for g in &prefs.avoided_genres {
            avoided_genres.insert(g.to_uppercase());
        }
    }

    // Rocchio taste vector: mean(pos) - 0.35 * mean(neg)
    let mut user_vec = vec![0.0_f64; dim];
    if dim > 0 && pos_weight_sum > 0.0 {
        for i in 0..dim {
            let p = pos_vec[i] / pos_weight_sum;
            let n = if neg_weight_sum > 0.0 {
                neg_vec[i] / neg_weight_sum
            } else {
                0.0
            };
            user_vec[i] = p - ROCCHIO_NEGATIVE_WEIGHT * n;
        }
    }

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

    let mut dominant_genres_sorted: Vec<(String, f64)> = genre_weights.into_iter().collect();
    dominant_genres_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let dominant_genres: Vec<String> = dominant_genres_sorted
        .iter()
        .take(3)
        .map(|(g, _)| g.clone())
        .collect();
    let top_genre_set: HashSet<String> = dominant_genres.iter().take(2).cloned().collect();

    let excluded_ids: HashSet<i32> = bundle
        .read_series_ids
        .iter()
        .chain(bundle.dismissed_series_ids.iter())
        .copied()
        .collect();

    let now = Utc::now();

    struct ScoredCandidate<'a> {
        entry: &'a CatalogSeriesEntry,
        total_score: f64,
        axis_match: f64,
        matched_tags: Vec<String>,
        outside_top_genre: bool,
    }

    let mut scored: Vec<ScoredCandidate<'_>> = Vec::new();
    for entry in catalog {
        if entry.meta.chapters_count <= 0 || excluded_ids.contains(&entry.meta.id) {
            continue;
        }
        if entry
            .meta
            .genres
            .iter()
            .any(|g| avoided_genres.contains(&g.to_uppercase()))
        {
            continue;
        }

        // 1. VecSim (50%)
        let vec_sim = if dim > 0 && pos_weight_sum > 0.0 && entry.profile.embedding.len() == dim {
            ((cosine_similarity(&user_vec, &entry.profile.embedding) + 1.0) / 2.0).clamp(0.0, 1.0)
        } else {
            0.5
        };

        // 2. AxisTropeMatch (25%)
        let axis_dist = ((taste_dna_axes.darkness - entry.profile.darkness_score).abs()
            + (taste_dna_axes.humor - entry.profile.humor_score).abs()
            + (taste_dna_axes.romance - entry.profile.romance_score).abs()
            + (taste_dna_axes.action - entry.profile.action_score).abs()
            + (taste_dna_axes.emotional - entry.profile.emotional_score).abs())
            as f64
            / 500.0;
        let axis_sim = (1.0 - axis_dist).clamp(0.0, 1.0);

        let mut matched_tags: Vec<String> = Vec::new();
        let mut trope_hits = 0.0_f64;
        for t in &entry.profile.tropes {
            if trope_weights.contains_key(&t.to_lowercase()) {
                trope_hits += 1.0;
                if matched_tags.len() < 3 {
                    matched_tags.push(t.clone());
                }
            }
        }
        let trope_sim = if entry.profile.tropes.is_empty() {
            0.4
        } else {
            (trope_hits / 3.0).min(1.0)
        };
        let art_bonus = if art_weights.contains_key(&entry.profile.art_style.to_lowercase()) {
            0.15
        } else {
            0.0
        };
        let axis_trope_match = (0.65 * axis_sim + 0.25 * trope_sim + art_bonus).clamp(0.0, 1.0);

        // 3. CreatorAffinity (10%)
        let creator_affinity = if preferred_creators.contains(&entry.meta.author_id) {
            1.0
        } else {
            0.0
        };

        // 4. QualityPrior (10%)
        let quality_prior =
            (0.65 * entry.ch1_to_ch2_retention.clamp(0.0, 1.0) + 0.35 * entry.bookmark_ratio.clamp(0.0, 1.0))
                .clamp(0.1, 1.0);

        // 5. Freshness (5%)
        let freshness = match entry.meta.latest_chapter_at {
            Some(dt) => {
                let days = (now - dt).num_days().max(0) as f64;
                if days <= 14.0 {
                    1.0
                } else if days <= 45.0 {
                    0.5
                } else {
                    0.15
                }
            }
            None => 0.1,
        };

        let total_score = 0.50 * vec_sim
            + 0.25 * axis_trope_match
            + 0.10 * creator_affinity
            + 0.10 * quality_prior
            + 0.05 * freshness;

        if matched_tags.is_empty() {
            matched_tags = entry
                .meta
                .genres
                .iter()
                .take(3)
                .map(|g| genre_to_turkish(g).to_string())
                .collect();
        }

        let outside_top_genre = !top_genre_set.is_empty()
            && !entry
                .meta
                .genres
                .iter()
                .any(|g| top_genre_set.contains(&g.to_uppercase()));

        scored.push(ScoredCandidate {
            entry,
            total_score,
            axis_match: axis_sim,
            matched_tags,
            outside_top_genre,
        });
    }

    scored.sort_by(|a, b| b.total_score.total_cmp(&a.total_score));

    // Pick 5 primary matches enforcing max 2 per creator
    let mut selected: Vec<StoredRecommendationItem> = Vec::with_capacity(RECOMMENDATION_COUNT);
    let mut selected_ids: HashSet<i32> = HashSet::new();
    let mut creator_counts: HashMap<i32, usize> = HashMap::new();

    for cand in &scored {
        if selected.len() >= RECOMMENDATION_COUNT - 1 {
            break;
        }
        let c_count = creator_counts.get(&cand.entry.meta.author_id).copied().unwrap_or(0);
        if c_count >= MAX_PER_CREATOR {
            continue;
        }
        *creator_counts.entry(cand.entry.meta.author_id).or_insert(0) += 1;
        selected_ids.insert(cand.entry.meta.id);

        let match_pct = (cand.total_score * 100.0).round().clamp(55.0, 98.0) as i32;
        let reason_text = build_deterministic_reason(cand.entry, &cand.matched_tags, match_pct, false);

        selected.push(StoredRecommendationItem {
            series_id: cand.entry.meta.id,
            score: (cand.total_score * 1000.0).round() / 1000.0,
            match_pct,
            is_wildcard: false,
            reason_text,
            matched_tags: cand.matched_tags.clone(),
        });
    }

    // Pick 6th slot: Wildcard surprise (outside dominant genres, high axis/mood fit)
    let wildcard_cand = scored
        .iter()
        .filter(|c| {
            !selected_ids.contains(&c.entry.meta.id)
                && c.outside_top_genre
                && creator_counts
                    .get(&c.entry.meta.author_id)
                    .copied()
                    .unwrap_or(0)
                    < MAX_PER_CREATOR
        })
        .max_by(|a, b| {
            let wa = 0.65 * a.axis_match + 0.35 * a.total_score;
            let wb = 0.65 * b.axis_match + 0.35 * b.total_score;
            wa.total_cmp(&wb)
        })
        .or_else(|| {
            scored.iter().find(|c| {
                !selected_ids.contains(&c.entry.meta.id)
                    && creator_counts
                        .get(&c.entry.meta.author_id)
                        .copied()
                        .unwrap_or(0)
                        < MAX_PER_CREATOR
            })
        });

    if let Some(wild) = wildcard_cand {
        let match_pct = (wild.total_score * 100.0).round().clamp(55.0, 95.0) as i32;
        let reason_text = build_deterministic_reason(wild.entry, &wild.matched_tags, match_pct, true);
        selected.push(StoredRecommendationItem {
            series_id: wild.entry.meta.id,
            score: (wild.total_score * 1000.0).round() / 1000.0,
            match_pct,
            is_wildcard: true,
            reason_text,
            matched_tags: wild.matched_tags.clone(),
        });
    }

    let (fallback_archetype, fallback_feedback, fallback_tip) =
        build_deterministic_persona(&taste_dna_axes, &dominant_genres);

    MathRecommendationResult {
        items: selected,
        taste_dna_axes,
        dominant_genres,
        fallback_archetype,
        fallback_feedback,
        fallback_tip,
    }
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
    } else {
        "Çok Yönlü Kaşif"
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

    let feedback = format!(
        "Okuma geçmişin {} doğal bir ilgin olduğunu gösteriyor. Aksiyon (%{}) ve duygusal derinlik (%{}) dengesi güçlü hikayelerde çok daha uzun süre kaldığın için listeni bu ritme göre oluşturduk.",
        genre_text, axes.action, axes.emotional
    );
    let tip = "Son slottaki 'Sürpriz Keşif' serisine şans vererek farklı türlerde yeni favoriler yakalayabilirsin.".to_string();

    (archetype.to_string(), feedback, tip)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{SeriesAiProfileData, SeriesMetadata, UserSignal};

    fn make_entry(id: i32, author_id: i32, genre: &str, emb: Vec<f64>, darkness: i32) -> CatalogSeriesEntry {
        CatalogSeriesEntry {
            meta: SeriesMetadata {
                id,
                slug: format!("series-{id}"),
                title: format!("Series {id}"),
                synopsis: Some("Test".into()),
                genres: vec![genre.into()],
                author_id,
                cover_url: None,
                banner_url: None,
                chapters_count: 5,
                latest_chapter_at: Some(Utc::now()),
            },
            profile: SeriesAiProfileData {
                series_id: id,
                content_hash: "abc".into(),
                sampled_chapters_count: 3,
                tropes: vec!["Gizem".into()],
                moods: vec!["Karanlık".into()],
                art_style: "Anime".into(),
                pacing: "Hızlı".into(),
                protagonist_type: "Stratejist".into(),
                maturity_level: "Genç".into(),
                darkness_score: darkness,
                humor_score: 30,
                romance_score: 30,
                action_score: 80,
                emotional_score: 70,
                spoiler_free_summary: "Özet".into(),
                embedding: emb,
                model_version: "test".into(),
            },
            ch1_to_ch2_retention: 0.6,
            bookmark_ratio: 0.2,
        }
    }

    #[test]
    fn selects_five_primary_plus_wildcard_and_respects_creator_cap() {
        let catalog = vec![
            make_entry(1, 10, "ACTION", vec![1.0, 0.0, 0.0], 80), // read
            make_entry(2, 20, "ACTION", vec![0.98, 0.1, 0.0], 80),
            make_entry(3, 20, "ACTION", vec![0.95, 0.1, 0.0], 78),
            make_entry(4, 20, "ACTION", vec![0.94, 0.1, 0.0], 77), // 3rd from author 20 -> must be capped
            make_entry(5, 30, "ACTION", vec![0.90, 0.2, 0.0], 75),
            make_entry(6, 40, "ACTION", vec![0.85, 0.2, 0.0], 75),
            make_entry(7, 50, "ACTION", vec![0.80, 0.2, 0.0], 72),
            make_entry(8, 60, "ROMANCE", vec![0.50, 0.8, 0.0], 79), // wildcard outside ACTION
        ];

        let bundle = UserSignalBundle {
            user_id: 1,
            signals: vec![UserSignal {
                series_id: 1,
                weight: 3.0,
                age_days: 5.0,
                is_negative: false,
            }],
            read_series_ids: vec![1],
            dismissed_series_ids: vec![],
            followed_creator_ids: vec![],
            preferences: None,
        };

        let result = score_and_select_candidates(&bundle, &catalog);
        assert_eq!(result.items.len(), 6);
        assert!(!result.items.iter().any(|i| i.series_id == 1));
        assert!(!result.items.iter().any(|i| i.series_id == 4)); // author 20 capped at 2
        assert!(result.items.last().unwrap().is_wildcard);
        assert_eq!(result.items.last().unwrap().series_id, 8);
    }

    #[test]
    fn time_decay_bounds_work() {
        assert_eq!(compute_time_decay(10.0), 1.0);
        assert_eq!(compute_time_decay(30.0), 1.0);
        assert_eq!(compute_time_decay(90.0), 0.45);
        assert_eq!(compute_time_decay(180.0), 0.45);
    }
}
