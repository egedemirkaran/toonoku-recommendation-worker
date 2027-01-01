use crate::types::{TrendActorEvent, TrendEventKind, TrendSeriesInput};
use std::collections::{HashMap, HashSet};

/// Exponential half-lives (in hours) for Hawkes event-driven decay:
/// - Fast (6h): captures immediate viral breakouts within the last quarter-day
/// - Heat (18h): primary recency-weighted verified attention heat
/// - Med (36h): 1.5-day sustained momentum
/// - Base (336h = 14d): series' own trailing baseline tempo
pub const HALF_LIFE_FAST_HOURS: f64 = 6.0;
pub const HALF_LIFE_HEAT_HOURS: f64 = 18.0;
pub const HALF_LIFE_MED_HOURS: f64 = 36.0;
pub const HALF_LIFE_BASE_HOURS: f64 = 336.0;

#[derive(Debug, Clone, Default)]
pub struct SeriesAttentionStats {
    pub fast_eau: f64,
    pub heat_eau: f64,
    pub med_eau: f64,
    pub base_eau: f64,
    pub unique_actors_6h: usize,
    pub unique_actors_24h: usize,
    pub unique_actors_7d: usize,
    pub unique_actors_prev_7d: usize,
    /// Normalized Shannon entropy of actor contributions (0..1); guards against brigading
    pub actor_entropy: f64,
    pub likes_30d: f64,
    pub dislikes_30d: f64,
    pub bookmarks_7d: f64,
    pub completed_reads_7d: f64,
    pub early_bounces_7d: f64,
    pub total_read_attempts_7d: f64,
}

#[inline]
pub fn exp_decay(age_hours: f64, half_life_hours: f64) -> f64 {
    if !age_hours.is_finite() || age_hours <= 0.0 {
        return 1.0;
    }
    2.0_f64.powf(-age_hours / half_life_hours.max(1e-6))
}

/// Format-fair panel factor so 10 single-panel mini chapters (~10 panels) cannot out-farm
/// one dense 50-panel vertical webtoon chapter via naive chapter-view counting.
pub fn chapter_panel_fairness_factor(series: &TrendSeriesInput) -> f64 {
    let avg_imgs = series.avg_images_per_chapter.max(1.0);
    let panels_per_img = series.estimated_panels_per_image.clamp(1.0, 12.0);
    let panels_per_ch = (avg_imgs * panels_per_img).clamp(1.0, 120.0);
    // Reference chapter ~ 18 panels => factor = 1.0; single-panel (~1.5) => ~0.38; dense 60-panel => ~1.55
    ((panels_per_ch / 18.0).powf(0.35)).clamp(0.35, 1.65)
}

/// Computes base Effective Attention Units (EAU) for a single verified event before diminishing returns.
pub fn base_event_eau(event: &TrendActorEvent, series: &TrendSeriesInput) -> f64 {
    let fmt = chapter_panel_fairness_factor(series);
    match event.kind {
        TrendEventKind::ReadCompleted => {
            let dwell_bonus = if event.dwell_seconds > 0 {
                let d = (event.dwell_seconds as f64 / 60.0).clamp(0.25, 3.0);
                0.75 + 0.25 * d.ln_1p()
            } else {
                1.0
            };
            1.45 * fmt * dwell_bonus
        }
        TrendEventKind::ReadPartial => {
            let scroll_ratio = (event.max_scroll_pct as f64 / 100.0).clamp(0.30, 0.85);
            0.70 * fmt * scroll_ratio
        }
        TrendEventKind::ReadView => {
            // Legacy/anonymous View without telemetry: format-normalized baseline attention
            0.85 * fmt
        }
        TrendEventKind::EarlyBounce => 0.0,
        TrendEventKind::Bookmark => 2.60,
        TrendEventKind::Like => 1.50,
        TrendEventKind::Dislike => 0.0,
        TrendEventKind::Comment => 2.10,
    }
}

/// Aggregates all bot-filtered events per series with:
/// - Format-fair Effective Attention Units (EAU)
/// - Anti-brigading per-actor diminishing returns (1 / sqrt(k) for repeated actions by same actor)
/// - Normalized Shannon Actor Entropy diversity multiplier (penalizes single-actor / small-cabal spam)
/// - Hawkes event-driven exponential decay across 4 horizons (6h, 18h, 36h, 14d)
pub fn aggregate_series_attention(
    series_map: &HashMap<i32, &TrendSeriesInput>,
    events: &[TrendActorEvent],
) -> HashMap<i32, SeriesAttentionStats> {
    let mut events_by_series: HashMap<i32, Vec<&TrendActorEvent>> = HashMap::new();
    for ev in events {
        if series_map.contains_key(&ev.series_id) && ev.age_hours.is_finite() && ev.age_hours >= 0.0
        {
            events_by_series.entry(ev.series_id).or_default().push(ev);
        }
    }

    let mut out: HashMap<i32, SeriesAttentionStats> = HashMap::with_capacity(series_map.len());

    for (&sid, &series) in series_map {
        let mut stats = SeriesAttentionStats::default();
        let Some(evs) = events_by_series.get(&sid) else {
            out.insert(sid, stats);
            continue;
        };

        // Sort newest-first so diminishing returns keep the actor's freshest interactions strongest
        let mut sorted = evs.clone();
        sorted.sort_by(|a, b| a.age_hours.total_cmp(&b.age_hours));

        let mut actor_kind_counts: HashMap<(&str, u8), usize> = HashMap::new();
        let mut actor_heat_mass: HashMap<&str, f64> = HashMap::new();
        let mut actors_6h: HashSet<&str> = HashSet::new();
        let mut actors_24h: HashSet<&str> = HashSet::new();
        let mut actors_7d: HashSet<&str> = HashSet::new();
        let mut actors_prev_7d: HashSet<&str> = HashSet::new();

        for ev in sorted {
            let age = ev.age_hours.max(0.0);
            let kind_disc = ev.kind as u8;
            let count_entry = actor_kind_counts
                .entry((ev.actor_key.as_str(), kind_disc))
                .or_insert(0);
            *count_entry += 1;
            let k = *count_entry as f64;

            // Diminishing returns: strong cap on repeated views by a single actor (max 4 views counted)
            // so 1 superfan/spammer cannot farm 40 chapters to fake a breakout
            let max_per_actor = match ev.kind {
                TrendEventKind::ReadView
                | TrendEventKind::ReadCompleted
                | TrendEventKind::ReadPartial => 4,
                TrendEventKind::Comment => 3,
                TrendEventKind::Like | TrendEventKind::Dislike => 4,
                TrendEventKind::Bookmark => 1,
                TrendEventKind::EarlyBounce => 3,
            };
            let dim_factor = if *count_entry > max_per_actor {
                0.0
            } else {
                1.0 / (k * k.sqrt())
            };

            // Track quality / conversion counters
            match ev.kind {
                TrendEventKind::Like => {
                    stats.likes_30d += dim_factor;
                }
                TrendEventKind::Dislike => {
                    stats.dislikes_30d += dim_factor;
                }
                TrendEventKind::Bookmark if age <= 168.0 => {
                    stats.bookmarks_7d += 1.0_f64.min(dim_factor);
                }
                TrendEventKind::ReadCompleted if age <= 168.0 => {
                    stats.completed_reads_7d += dim_factor;
                    stats.total_read_attempts_7d += dim_factor;
                }
                TrendEventKind::ReadPartial if age <= 168.0 => {
                    stats.total_read_attempts_7d += dim_factor;
                }
                TrendEventKind::EarlyBounce if age <= 168.0 => {
                    stats.early_bounces_7d += 1.0;
                    stats.total_read_attempts_7d += 1.0;
                }
                _ => {}
            }

            let raw_eau = base_event_eau(ev, series) * dim_factor;
            if raw_eau <= 0.0 {
                continue;
            }

            if age <= 6.0 {
                actors_6h.insert(ev.actor_key.as_str());
            }
            if age <= 24.0 {
                actors_24h.insert(ev.actor_key.as_str());
            }
            if age <= 168.0 {
                actors_7d.insert(ev.actor_key.as_str());
            } else if age <= 336.0 {
                actors_prev_7d.insert(ev.actor_key.as_str());
            }

            let d_fast = exp_decay(age, HALF_LIFE_FAST_HOURS);
            let d_heat = exp_decay(age, HALF_LIFE_HEAT_HOURS);
            let d_med = exp_decay(age, HALF_LIFE_MED_HOURS);
            let d_base = exp_decay(age, HALF_LIFE_BASE_HOURS);

            stats.fast_eau += raw_eau * d_fast;
            stats.heat_eau += raw_eau * d_heat;
            stats.med_eau += raw_eau * d_med;
            stats.base_eau += raw_eau * d_base;

            *actor_heat_mass.entry(ev.actor_key.as_str()).or_insert(0.0) += raw_eau * d_heat;
        }

        stats.unique_actors_6h = actors_6h.len();
        stats.unique_actors_24h = actors_24h.len();
        stats.unique_actors_7d = actors_7d.len();
        stats.unique_actors_prev_7d = actors_prev_7d.len();

        // Compute normalized Shannon entropy of RECENT (48h) actor heat contributions (0..1)
        // so 1 spammer farming an old series cannot hide behind 20-day-old historical actors!
        let mut recent_actor_mass: HashMap<&str, f64> = HashMap::new();
        for ev in evs {
            if ev.age_hours >= 0.0 && ev.age_hours <= 48.0 {
                let raw = base_event_eau(ev, series);
                if raw > 0.0 {
                    *recent_actor_mass.entry(ev.actor_key.as_str()).or_insert(0.0) +=
                        raw * exp_decay(ev.age_hours, HALF_LIFE_HEAT_HOURS);
                }
            }
        }
        let entropy_map = if !recent_actor_mass.is_empty() {
            &recent_actor_mass
        } else {
            &actor_heat_mass
        };
        let total_mass: f64 = entropy_map.values().sum();
        let n_actors = entropy_map.len();
        let entropy = if n_actors <= 1 || total_mass <= 1e-12 {
            0.0
        } else {
            let mut h = 0.0;
            for &m in entropy_map.values() {
                if m > 0.0 {
                    let p = m / total_mass;
                    h -= p * p.ln();
                }
            }
            (h / (n_actors as f64).ln()).clamp(0.0, 1.0)
        };
        stats.actor_entropy = entropy;

        // Brigading damper on recent burst & heat: single-actor spikes get heavily damped
        let actor_diversity_mult = if n_actors == 0 {
            0.0
        } else if n_actors == 1 {
            0.40
        } else if n_actors == 2 {
            (0.60 + 0.20 * entropy).clamp(0.60, 0.80)
        } else {
            (0.70 + 0.30 * entropy).clamp(0.70, 1.0)
        };

        stats.fast_eau *= actor_diversity_mult;
        stats.heat_eau *= actor_diversity_mult;
        stats.med_eau *= actor_diversity_mult;

        out.insert(sid, stats);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_series(id: i32, avg_imgs: f64, panels_per_img: f64) -> TrendSeriesInput {
        TrendSeriesInput {
            series_id: id,
            slug: format!("s-{id}"),
            title: format!("Series {id}"),
            status: "ONGOING".into(),
            genres: vec!["ACTION".into()],
            effective_creator_ids: vec![id],
            chapters_count: 10,
            avg_images_per_chapter: avg_imgs,
            estimated_panels_per_image: panels_per_img,
            ch1_readers: 100.0,
            target_readers: 50.0,
            approved_reports_count: 0,
            latest_chapter_age_hours: Some(24.0),
            previous_rank: None,
            previous_score: None,
            consecutive_top3_hours: 0.0,
        }
    }

    #[test]
    fn brigading_by_single_actor_loses_to_organic_diverse_readers() {
        let s1 = sample_series(1, 10.0, 3.0);
        let s2 = sample_series(2, 10.0, 3.0);
        let mut map = HashMap::new();
        map.insert(1, &s1);
        map.insert(2, &s2);

        let mut events = Vec::new();
        // Series 1: 1 spammer generating 15 views + 10 comments
        for i in 0..15 {
            events.push(TrendActorEvent {
                series_id: 1,
                actor_key: "u:spammer".into(),
                kind: TrendEventKind::ReadView,
                age_hours: 1.0 + i as f64 * 0.1,
                dwell_seconds: 0,
                max_scroll_pct: 0,
            });
        }
        // Series 2: 12 distinct real readers each reading 1 chapter
        for i in 0..12 {
            events.push(TrendActorEvent {
                series_id: 2,
                actor_key: format!("u:reader_{i}"),
                kind: TrendEventKind::ReadView,
                age_hours: 1.0,
                dwell_seconds: 0,
                max_scroll_pct: 0,
            });
        }

        let stats = aggregate_series_attention(&map, &events);
        assert!(
            stats[&2].heat_eau > stats[&1].heat_eau * 2.0,
            "organic={} vs spam={}",
            stats[&2].heat_eau,
            stats[&1].heat_eau
        );
        assert!(stats[&2].actor_entropy > 0.99);
        assert_eq!(stats[&1].actor_entropy, 0.0);
    }

    #[test]
    fn format_fairness_prevents_single_panel_mini_chapters_from_dominating_long_webtoons() {
        let mini = sample_series(1, 1.0, 1.2); // 1.2 panels/chapter
        let webtoon = sample_series(2, 20.0, 3.0); // 60 panels/chapter
        assert!(chapter_panel_fairness_factor(&webtoon) > chapter_panel_fairness_factor(&mini) * 3.0);
    }
}
