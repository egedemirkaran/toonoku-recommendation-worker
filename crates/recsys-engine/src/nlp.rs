use std::collections::{HashMap, HashSet};

const TR_STOP_WORDS: &[&str] = &[
    "ve", "ile", "bir", "bu", "şu", "o", "da", "de", "için", "gibi", "daha", "çok", "en",
    "ama", "fakat", "veya", "ya", "hem", "olan", "eden", "dolu", "tarzı", "tarz", "dünyası",
    "hikaye", "hikayesi", "karakter", "ana", "yeni", "eski", "büyük", "küçük", "içinde",
    "üzerine", "karşı", "doğru", "sonrası", "öncesi", "arasında", "kendi", "başka",
];

/// Normalizes Turkish lowercase + strips punctuation and applies light 6-char stem prefixing
/// so morphologically related Turkish words match ("karanlık" ~ "karanlığın", "sırlar" ~ "sırları").
pub fn extract_turkish_stems(text: &str) -> Vec<String> {
    let lowered = turkish_lowercase(text);
    let stop: HashSet<&str> = TR_STOP_WORDS.iter().copied().collect();
    let mut stems = Vec::new();

    for raw in lowered.split(|c: char| !c.is_alphanumeric()) {
        let token = raw.trim();
        let char_len = token.chars().count();
        if char_len < 3 || stop.contains(token) {
            continue;
        }
        // Light Turkish root approximation: keep first 6 Unicode chars for words >= 7 chars
        let stem: String = if char_len >= 7 {
            token.chars().take(6).collect()
        } else {
            token.to_string()
        };
        stems.push(stem);
    }
    stems
}

pub fn turkish_lowercase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'İ' => out.push('i'),
            'I' => out.push('ı'),
            'Ş' => out.push('ş'),
            'Ğ' => out.push('ğ'),
            'Ü' => out.push('ü'),
            'Ö' => out.push('ö'),
            'Ç' => out.push('ç'),
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Computes TF-IDF-like IDF weights across the catalog for trope + mood stems
pub fn build_catalog_stem_idf(catalog_terms: &[Vec<String>]) -> HashMap<String, f64> {
    let n = catalog_terms.len().max(1) as f64;
    let mut df: HashMap<String, usize> = HashMap::new();
    for terms in catalog_terms {
        let mut uniq: HashSet<String> = HashSet::new();
        for phrase in terms {
            for stem in extract_turkish_stems(phrase) {
                uniq.insert(stem);
            }
        }
        for s in uniq {
            *df.entry(s).or_insert(0) += 1;
        }
    }
    df.into_iter()
        .map(|(stem, count)| (stem, ((n + 1.0) / (count as f64 + 1.0)).ln() + 1.0))
        .collect()
}

/// Scores a candidate's tropes + moods against user's weighted stem profile and returns
/// (similarity 0..1, top human-readable matched Turkish phrases from the candidate).
pub fn match_trope_mood_phrases(
    user_stem_weights: &HashMap<String, f64>,
    catalog_idf: &HashMap<String, f64>,
    candidate_tropes: &[String],
    candidate_moods: &[String],
) -> (f64, Vec<String>) {
    if user_stem_weights.is_empty() {
        return (0.4, Vec::new());
    }

    let max_user_w = user_stem_weights
        .values()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-6);

    let mut phrase_scores: Vec<(String, f64)> = Vec::new();
    let mut total_hit_score = 0.0_f64;
    let mut total_possible = 0.0_f64;

    for (phrase, bonus) in candidate_tropes
        .iter()
        .map(|p| (p, 1.0))
        .chain(candidate_moods.iter().map(|p| (p, 0.85)))
    {
        let stems = extract_turkish_stems(phrase);
        if stems.is_empty() {
            continue;
        }
        let mut phrase_hit = 0.0_f64;
        let mut phrase_norm = 0.0_f64;
        for stem in &stems {
            let idf = catalog_idf.get(stem).copied().unwrap_or(1.5);
            phrase_norm += idf;
            if let Some(&uw) = user_stem_weights.get(stem) {
                phrase_hit += (uw / max_user_w) * idf;
            }
        }
        total_possible += bonus;
        if phrase_hit > 0.0 && phrase_norm > 0.0 {
            let normalized = (phrase_hit / phrase_norm).min(1.0) * bonus;
            total_hit_score += normalized;
            phrase_scores.push((phrase.clone(), normalized));
        }
    }

    phrase_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut matched_tags: Vec<String> = Vec::new();
    let mut seen_lower: HashSet<String> = HashSet::new();
    for (p, sc) in phrase_scores {
        if sc < 0.12 {
            continue;
        }
        let key = turkish_lowercase(&p);
        if seen_lower.insert(key) {
            matched_tags.push(p);
            if matched_tags.len() >= 3 {
                break;
            }
        }
    }

    let sim = if total_possible <= 0.0 {
        0.35
    } else {
        // Reaching ~35% weighted phrase overlap across tropes+moods saturates near 1.0
        (total_hit_score / (total_possible * 0.42)).clamp(0.0, 1.0)
    };

    (sim, matched_tags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turkish_stems_match_inflected_trope_phrases() {
        let mut user_stems = HashMap::new();
        for s in extract_turkish_stems("Karanlık Sırlar ve Hafıza Kaybı") {
            user_stems.insert(s, 3.0);
        }
        let idf = build_catalog_stem_idf(&[
            vec!["Karanlık Sırlar".into(), "Hafıza Kaybı".into()],
            vec!["Saray Sırları".into(), "Karanlık Sirk Atmosferi".into()],
            vec!["Absürt Komedi".into()],
        ]);

        let (sim, tags) = match_trope_mood_phrases(
            &user_stems,
            &idf,
            &["Saray Sırları".into(), "Karanlık Sirk Atmosferi".into()],
            &["Karanlık".into(), "Gizemli".into()],
        );
        assert!(sim > 0.55, "expected strong stem match, got {sim}");
        assert!(!tags.is_empty());
    }
}
