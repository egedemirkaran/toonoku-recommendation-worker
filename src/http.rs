use crate::telemetry::RuntimeTelemetry;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use metrics_exporter_prometheus::PrometheusHandle;
use redis::aio::ConnectionManager;
use serde_json::json;
use sqlx::PgPool;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tracing::info;

#[derive(Clone)]
pub struct HttpState {
    pub pool: PgPool,
    pub redis: ConnectionManager,
    pub rabbit_ready: Arc<AtomicBool>,
    pub gemini_configured: bool,
    pub gemini_model: String,
    pub daily_cap_usd: f64,
    pub series_prefetch: u16,
    pub user_prefetch: u16,
    pub telemetry: Arc<RuntimeTelemetry>,
    pub prometheus: PrometheusHandle,
}

pub async fn serve_http(
    addr: SocketAddr,
    state: HttpState,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health_ready))
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/health/details", get(health_details))
        .route("/metrics", get(metrics_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, "HTTP health & metrics server listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown.cancelled().await;
        })
        .await?;

    Ok(())
}

async fn health_live() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn check_dependencies(state: &HttpState) -> (bool, bool, bool) {
    let db_ok = sqlx::query_scalar::<_, i32>("SELECT 1")
        .fetch_one(&state.pool)
        .await
        .is_ok();

    let mut conn = state.redis.clone();
    let redis_ok = redis::cmd("PING")
        .query_async::<String>(&mut conn)
        .await
        .is_ok();

    let rabbit_ok = state.rabbit_ready.load(Ordering::SeqCst);
    (db_ok, redis_ok, rabbit_ok)
}

async fn health_ready(State(state): State<HttpState>) -> impl IntoResponse {
    let (db_ok, redis_ok, rabbit_ok) = check_dependencies(&state).await;
    let all_ok = db_ok && redis_ok && rabbit_ok;
    let code = if all_ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };

    (
        code,
        Json(json!({
            "status": if all_ok { "ready" } else { "degraded" },
            "version": env!("CARGO_PKG_VERSION"),
            "checks": {
                "postgres": db_ok,
                "redis": redis_ok,
                "rabbitmq": rabbit_ok
            }
        })),
    )
}

async fn health_details(State(state): State<HttpState>) -> impl IntoResponse {
    let (db_ok, redis_ok, rabbit_ok) = check_dependencies(&state).await;
    let all_ok = db_ok && redis_ok && rabbit_ok;
    let runtime = state.telemetry.snapshot();

    (
        StatusCode::OK,
        Json(json!({
            "status": if all_ok { "ready" } else { "degraded" },
            "checks": {
                "postgres": db_ok,
                "redis": redis_ok,
                "rabbitmq": rabbit_ok
            },
            "config": {
                "geminiConfigured": state.gemini_configured,
                "geminiModel": state.gemini_model,
                "dailyCapUsd": state.daily_cap_usd,
                "seriesPrefetch": state.series_prefetch,
                "userPrefetch": state.user_prefetch,
                "maxSampledImages": 30,
                "maxTileDimension": 768
            },
            "runtime": runtime
        })),
    )
}

async fn metrics_handler(State(state): State<HttpState>) -> impl IntoResponse {
    (StatusCode::OK, state.prometheus.render())
}
