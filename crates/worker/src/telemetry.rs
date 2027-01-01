use chrono::{DateTime, Utc};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::RwLock;

const MAX_RECENT_EVENTS: usize = 60;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecentJobEvent {
    pub kind: String,
    pub target_id: i32,
    pub status: String,
    pub duration_ms: u64,
    pub model: String,
    pub tiles: usize,
    pub detail: String,
    pub finished_at: String,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogCacheSnapshot {
    pub cached_series_count: usize,
    pub co_readership_series_count: usize,
    pub refreshed_at: Option<String>,
    pub ttl_seconds: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerRuntimeSnapshot {
    pub version: &'static str,
    pub started_at: String,
    pub uptime_seconds: i64,
    pub in_flight_series: usize,
    pub in_flight_user: usize,
    pub series_completed: u64,
    pub series_skipped: u64,
    pub series_failed: u64,
    pub user_completed: u64,
    pub user_llm_reused: u64,
    pub user_failed: u64,
    pub catalog_cache: CatalogCacheSnapshot,
    pub recent_events: Vec<RecentJobEvent>,
}

pub struct RuntimeTelemetry {
    started_at: DateTime<Utc>,
    in_flight_series: AtomicUsize,
    in_flight_user: AtomicUsize,
    series_completed: AtomicU64,
    series_skipped: AtomicU64,
    series_failed: AtomicU64,
    user_completed: AtomicU64,
    user_llm_reused: AtomicU64,
    user_failed: AtomicU64,
    catalog_cache: RwLock<CatalogCacheSnapshot>,
    recent_events: RwLock<VecDeque<RecentJobEvent>>,
}

impl RuntimeTelemetry {
    pub fn new(catalog_ttl_seconds: u64) -> Self {
        Self {
            started_at: Utc::now(),
            in_flight_series: AtomicUsize::new(0),
            in_flight_user: AtomicUsize::new(0),
            series_completed: AtomicU64::new(0),
            series_skipped: AtomicU64::new(0),
            series_failed: AtomicU64::new(0),
            user_completed: AtomicU64::new(0),
            user_llm_reused: AtomicU64::new(0),
            user_failed: AtomicU64::new(0),
            catalog_cache: RwLock::new(CatalogCacheSnapshot {
                cached_series_count: 0,
                co_readership_series_count: 0,
                refreshed_at: None,
                ttl_seconds: catalog_ttl_seconds,
            }),
            recent_events: RwLock::new(VecDeque::with_capacity(MAX_RECENT_EVENTS)),
        }
    }

    pub fn inc_series_in_flight(&self) {
        self.in_flight_series.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_series_in_flight(&self) {
        self.in_flight_series.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn inc_user_in_flight(&self) {
        self.in_flight_user.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_user_in_flight(&self) {
        self.in_flight_user.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn record_series_event(
        &self,
        series_id: i32,
        status: &str,
        duration_ms: u64,
        model: &str,
        tiles: usize,
        detail: impl Into<String>,
    ) {
        match status {
            "ok" => {
                self.series_completed.fetch_add(1, Ordering::Relaxed);
            }
            "skipped" => {
                self.series_skipped.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.series_failed.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.push_event(RecentJobEvent {
            kind: "series".to_string(),
            target_id: series_id,
            status: status.to_string(),
            duration_ms,
            model: model.to_string(),
            tiles,
            detail: detail.into(),
            finished_at: Utc::now().to_rfc3339(),
        });
    }

    pub fn record_user_event(
        &self,
        user_id: i32,
        status: &str,
        duration_ms: u64,
        model: &str,
        detail: impl Into<String>,
    ) {
        match status {
            "ok" => {
                self.user_completed.fetch_add(1, Ordering::Relaxed);
            }
            "reused" => {
                self.user_completed.fetch_add(1, Ordering::Relaxed);
                self.user_llm_reused.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.user_failed.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.push_event(RecentJobEvent {
            kind: "user".to_string(),
            target_id: user_id,
            status: status.to_string(),
            duration_ms,
            model: model.to_string(),
            tiles: 0,
            detail: detail.into(),
            finished_at: Utc::now().to_rfc3339(),
        });
    }

    pub fn update_catalog_cache(&self, cached_series: usize, co_read_series: usize) {
        if let Ok(mut guard) = self.catalog_cache.write() {
            guard.cached_series_count = cached_series;
            guard.co_readership_series_count = co_read_series;
            guard.refreshed_at = Some(Utc::now().to_rfc3339());
        }
    }

    pub fn clear_catalog_cache(&self) {
        if let Ok(mut guard) = self.catalog_cache.write() {
            guard.refreshed_at = None;
        }
    }

    pub fn snapshot(&self) -> WorkerRuntimeSnapshot {
        let now = Utc::now();
        let cache = self
            .catalog_cache
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let events = self
            .recent_events
            .read()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();

        WorkerRuntimeSnapshot {
            version: env!("CARGO_PKG_VERSION"),
            started_at: self.started_at.to_rfc3339(),
            uptime_seconds: (now - self.started_at).num_seconds().max(0),
            in_flight_series: self.in_flight_series.load(Ordering::Relaxed),
            in_flight_user: self.in_flight_user.load(Ordering::Relaxed),
            series_completed: self.series_completed.load(Ordering::Relaxed),
            series_skipped: self.series_skipped.load(Ordering::Relaxed),
            series_failed: self.series_failed.load(Ordering::Relaxed),
            user_completed: self.user_completed.load(Ordering::Relaxed),
            user_llm_reused: self.user_llm_reused.load(Ordering::Relaxed),
            user_failed: self.user_failed.load(Ordering::Relaxed),
            catalog_cache: cache,
            recent_events: events,
        }
    }

    fn push_event(&self, event: RecentJobEvent) {
        if let Ok(mut guard) = self.recent_events.write() {
            if guard.len() >= MAX_RECENT_EVENTS {
                guard.pop_back();
            }
            guard.push_front(event);
        }
    }
}
