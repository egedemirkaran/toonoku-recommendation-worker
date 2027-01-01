use crate::trend_db;
use anyhow::Result;
use redis::aio::ConnectionManager;
use redis::AsyncCommands;
use sqlx::PgPool;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use trend_engine::{compute_trending, TrendEngineOutput};

const REDIS_TREND_CACHE_KEY: &str = "trend:latest:v1";
const REDIS_TREND_CACHE_TTL_SECONDS: u64 = 3600;
const REDIS_TREND_LOCK_KEY: &str = "trend:compute:lock";

#[derive(Clone)]
pub struct TrendService {
    pool: PgPool,
    redis: ConnectionManager,
    last_output: Arc<RwLock<Option<TrendEngineOutput>>>,
}

impl TrendService {
    pub fn new(pool: PgPool, redis: ConnectionManager) -> Self {
        Self {
            pool,
            redis,
            last_output: Arc::new(RwLock::new(None)),
        }
    }

    /// Runs the 7-layer dynamic trend engine (~10-25ms).
    /// When `persist_to_db` is true, atomically writes a new `TrendingSeries` snapshot + Redis cache.
    pub async fn run_once(&self, persist_to_db: bool) -> Result<TrendEngineOutput> {
        let started = Instant::now();
        let (series_inputs, events, bandit_obs) = tokio::try_join!(
            trend_db::fetch_trend_series_inputs(&self.pool),
            trend_db::fetch_trend_events(&self.pool),
            trend_db::fetch_trend_bandit_observations(&self.pool)
        )?;

        let output = compute_trending(&series_inputs, &events, &bandit_obs);

        if persist_to_db && !output.rankings.is_empty() {
            trend_db::persist_trend_snapshot(&self.pool, &output).await?;
            if let Ok(serialized) = serde_json::to_string(&output) {
                let mut conn = self.redis.clone();
                let _: Result<(), _> = conn
                    .set_ex(
                        REDIS_TREND_CACHE_KEY,
                        serialized,
                        REDIS_TREND_CACHE_TTL_SECONDS,
                    )
                    .await;
            }
            metrics::counter!("trend_snapshots_computed_total").increment(1);
        }

        {
            let mut guard = self.last_output.write().await;
            *guard = Some(output.clone());
        }

        let elapsed_ms = started.elapsed().as_millis() as u64;
        metrics::histogram!("trend_compute_latency_ms").record(elapsed_ms as f64);
        info!(
            series = output.total_series_evaluated,
            events = output.total_events_processed,
            top1 = output.rankings.first().map(|r| r.title.as_str()).unwrap_or("-"),
            persist_to_db,
            elapsed_ms,
            "Dynamic trend engine run completed"
        );
        Ok(output)
    }

    /// Live read-only explanation for Admin Trend Simulator (always computes fresh without mutating DB).
    pub async fn explain_live(&self) -> Result<TrendEngineOutput> {
        self.run_once(false).await
    }

    /// Acquires a short Redis distributed lock so multi-replica deployments never double-write snapshots.
    async fn try_acquire_lock(&self) -> bool {
        let mut conn = self.redis.clone();
        let res: Result<Option<String>, _> = redis::cmd("SET")
            .arg(REDIS_TREND_LOCK_KEY)
            .arg("1")
            .arg("NX")
            .arg("EX")
            .arg(120)
            .query_async(&mut conn)
            .await;
        matches!(res, Ok(Some(_)))
    }

    /// Background Tokio loop computing fresh trending rankings every `interval_seconds` (default 15m).
    pub fn spawn_periodic_loop(self, interval_seconds: u64, shutdown: CancellationToken) {
        tokio::spawn(async move {
            info!(
                interval_seconds,
                "Periodic dynamic trend engine scheduler active"
            );

            // Check on startup if latest snapshot is stale (older than interval_seconds)
            let age = trend_db::latest_trend_snapshot_age_seconds(&self.pool).await;
            if age.map(|s| s >= interval_seconds as i64).unwrap_or(true) {
                if self.try_acquire_lock().await {
                    if let Err(err) = self.run_once(true).await {
                        warn!(error = %format!("{err:#}"), "Initial startup trend run failed");
                    }
                }
            }

            let mut ticker = tokio::time::interval(Duration::from_secs(interval_seconds));
            ticker.tick().await; // skip immediate first tick

            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => {
                        info!("Periodic trend engine scheduler stopped");
                        break;
                    }
                    _ = ticker.tick() => {
                        if !self.try_acquire_lock().await {
                            continue;
                        }
                        if let Err(err) = self.run_once(true).await {
                            warn!(error = %format!("{err:#}"), "Scheduled trend run failed");
                        }
                    }
                }
            }
        });
    }
}
