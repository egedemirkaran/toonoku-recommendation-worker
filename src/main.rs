mod budget;
mod config;
mod db;
mod gemini;
mod http;
mod image_prep;
mod math;
mod processor;
mod rabbit;
mod types;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use metrics_exporter_prometheus::PrometheusBuilder;
use secrecy::ExposeSecret;
use sqlx::postgres::PgPoolOptions;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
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

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("recommendation_worker=info,lapin=warn")),
        )
        .json()
        .init();

    let cli = Cli::parse();
    let cfg = config::Config::from_env()?;

    let pool = PgPoolOptions::new()
        .max_connections(10)
        .connect(cfg.database_url.expose_secret())
        .await
        .context("Failed connecting to PostgreSQL")?;

    let redis_client = redis::Client::open(cfg.redis_url.expose_secret())
        .context("Invalid REDIS_URL")?;
    let redis_conn = redis::aio::ConnectionManager::new(redis_client)
        .await
        .context("Failed connecting to Redis")?;

    let http_client = reqwest::Client::builder()
        .user_agent("Toonoku-RecommendationWorker/0.1")
        .build()?;

    let budget = budget::BudgetTracker::new(redis_conn.clone(), cfg.daily_ai_usd_cap);
    let gemini_client = gemini::GeminiClient::new(
        http_client.clone(),
        cfg.gemini_api_key.clone(),
        cfg.gemini_model.clone(),
        cfg.gemini_embedding_model.clone(),
        budget,
    );

    let processor = processor::RecommendationProcessor::new(
        pool.clone(),
        redis_conn.clone(),
        http_client,
        gemini_client,
    );

    match cli.command {
        Command::BackfillSeries { force } => {
            let (updated, failed) = processor.backfill_series(force).await?;
            info!(updated, failed, "Backfill completed");
            Ok(())
        }
        Command::RecomputeUser { user_id, force_llm } => {
            processor.process_user_recommendations(user_id, force_llm).await?;
            info!(user_id, "User recommendation recompute completed");
            Ok(())
        }
        Command::Serve => {
            let prometheus = PrometheusBuilder::new()
                .install_recorder()
                .context("Failed installing Prometheus recorder")?;

            let shutdown = CancellationToken::new();
            let rabbit_ready = Arc::new(AtomicBool::new(false));

            let shutdown_signal = shutdown.clone();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                info!("Shutdown signal received");
                shutdown_signal.cancel();
            });

            let http_state = http::HttpState {
                pool,
                redis: redis_conn,
                rabbit_ready: rabbit_ready.clone(),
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
