mod budget;
mod config;
mod db;
mod gemini;
mod http;
mod image_prep;
mod math;
mod processor;
mod rabbit;
mod telemetry;
mod types;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use metrics_exporter_prometheus::PrometheusBuilder;
use secrecy::ExposeSecret;
use sqlx::postgres::PgPoolOptions;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "recommendation-worker",
    version,
    about = "Toonoku AI Recommendation & Series Profiling Worker (Rust)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run RabbitMQ consumers and HTTP health/metrics server
    Serve,
    /// Probe local HTTP liveness endpoint for Docker HEALTHCHECK
    Healthcheck,
    /// Backfill SeriesAiProfile for verified series
    BackfillSeries {
        /// Re-profile all verified series even if already profiled
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Recompute personalized recommendations for a single user
    RecomputeUser {
        #[arg(long)]
        user_id: i32,
        #[arg(long, default_value_t = false)]
        force_llm: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let cli = Cli::parse();

    // Fast path for Docker HEALTHCHECK: no DB/Redis/RabbitMQ required
    if matches!(cli.command, Command::Healthcheck) {
        let addr = std::env::var("HTTP_ADDR").unwrap_or_else(|_| "0.0.0.0:7010".to_string());
        let port = addr.rsplit(':').next().unwrap_or("7010");
        let url = format!("http://127.0.0.1:{port}/health/live");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()?;
        let resp = client.get(&url).send().await?;
        if resp.status().is_success() {
            return Ok(());
        }
        return Err(anyhow!("Healthcheck failed with HTTP {}", resp.status()));
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("recommendation_worker=info,lapin=warn")),
        )
        .json()
        .init();

    let cfg = config::Config::from_env()?;

    let pool = PgPoolOptions::new()
        .max_connections(10)
        .acquire_timeout(Duration::from_secs(10))
        .idle_timeout(Duration::from_secs(300))
        .connect(cfg.database_url.expose_secret())
        .await
        .context("Failed connecting to PostgreSQL")?;

    let redis_client =
        redis::Client::open(cfg.redis_url.expose_secret()).context("Invalid REDIS_URL")?;
    let redis_conn = redis::aio::ConnectionManager::new(redis_client)
        .await
        .context("Failed connecting to Redis")?;

    let http_client = reqwest::Client::builder()
        .user_agent("Toonoku-RecommendationWorker/0.2")
        .connect_timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(60))
        .build()?;

    let budget = budget::BudgetTracker::new(redis_conn.clone(), cfg.daily_ai_usd_cap);
    let gemini_client = gemini::GeminiClient::new(
        http_client.clone(),
        cfg.gemini_api_key.clone(),
        cfg.gemini_model.clone(),
        cfg.gemini_embedding_model.clone(),
        budget,
    );

    let runtime_telemetry = Arc::new(telemetry::RuntimeTelemetry::new(
        processor::CATALOG_CACHE_TTL_SECONDS,
    ));

    let processor = processor::RecommendationProcessor::new(
        pool.clone(),
        redis_conn.clone(),
        http_client,
        gemini_client,
        runtime_telemetry.clone(),
    );

    match cli.command {
        Command::Healthcheck => unreachable!(),
        Command::BackfillSeries { force } => {
            let (updated, failed) = processor.backfill_series(force).await?;
            info!(updated, failed, "Backfill completed");
            Ok(())
        }
        Command::RecomputeUser { user_id, force_llm } => {
            processor
                .process_user_recommendations(user_id, force_llm)
                .await?;
            info!(user_id, "User recommendation recompute completed");
            Ok(())
        }
        Command::Serve => {
            let prometheus = PrometheusBuilder::new()
                .install_recorder()
                .context("Failed installing Prometheus recorder")?;

            let shutdown = CancellationToken::new();
            let rabbit_ready = Arc::new(AtomicBool::new(false));

            spawn_shutdown_listener(shutdown.clone());

            let http_state = http::HttpState {
                pool,
                redis: redis_conn,
                rabbit_ready: rabbit_ready.clone(),
                gemini_configured: cfg.gemini_api_key.is_some(),
                gemini_model: cfg.gemini_model.clone(),
                daily_cap_usd: cfg.daily_ai_usd_cap,
                series_prefetch: cfg.series_prefetch,
                user_prefetch: cfg.user_prefetch,
                telemetry: processor.telemetry().clone(),
                prometheus,
            };

            let http_task = tokio::spawn(http::serve_http(
                cfg.http_addr,
                http_state,
                shutdown.clone(),
            ));

            rabbit::run_consumer_loop(cfg, processor, rabbit_ready, shutdown).await;
            let _ = http_task.await;
            Ok(())
        }
    }
}

fn spawn_shutdown_listener(shutdown: CancellationToken) {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut sigterm = match signal(SignalKind::terminate()) {
                Ok(s) => Some(s),
                Err(_) => None,
            };
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    info!("SIGINT received; shutting down gracefully");
                }
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    info!("SIGTERM received; shutting down gracefully");
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
            info!("Shutdown signal received");
        }
        shutdown.cancel();
    });
}
