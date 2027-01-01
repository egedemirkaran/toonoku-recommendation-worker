use crate::processor::RecommendationProcessor;
use crate::telemetry::RuntimeTelemetry;
use crate::trend_runner::TrendService;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use metrics_exporter_prometheus::PrometheusHandle;
use redis::aio::ConnectionManager;
use serde_json::json;
use sqlx::PgPool;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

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
    pub processor: RecommendationProcessor,
    pub trend_service: TrendService,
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
        .route("/debug/simulate/{user_id}", get(debug_simulate_user))
        .route("/debug/bandit", get(debug_bandit_states))
        .route("/compute/user/{user_id}", post(compute_user_sync))
        .route("/trends/explain", get(trends_explain))
        .route("/trends/recompute", post(trends_recompute))
        .route("/metrics", get(metrics_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!(%addr, "HTTP health, metrics & debug server listening");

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
            "engine": "recsys-engine-v2-linucb-ppr-mmr",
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
    let bandit_states = state
        .processor
        .get_bandit_states()
        .await
        .unwrap_or_default();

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
                "maxTileDimension": 768,
                "engineVersion": env!("CARGO_PKG_VERSION")
            },
            "runtime": runtime,
            "banditStates": bandit_states
        })),
    )
}

async fn debug_simulate_user(
    State(state): State<HttpState>,
    Path(user_id): Path<i32>,
) -> impl IntoResponse {
    match state.processor.simulate_user(user_id).await {
        Ok(Some(sim)) => (StatusCode::OK, Json(json!({ "ok": true, "data": sim }))),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "Catalog has no profiled series yet" })),
        ),
        Err(err) => {
            warn!(user_id, error = %format!("{err:#}"), "User simulation failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("{err:#}") })),
            )
        }
    }
}

async fn debug_bandit_states(State(state): State<HttpState>) -> impl IntoResponse {
    match state.processor.get_bandit_states().await {
        Ok(states) => (StatusCode::OK, Json(json!({ "ok": true, "data": states }))),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("{err:#}") })),
        ),
    }
}

async fn compute_user_sync(
    State(state): State<HttpState>,
    Path(user_id): Path<i32>,
) -> impl IntoResponse {
    match state.processor.process_user_recommendations(user_id).await {
        Ok(Some(snapshot)) => (StatusCode::OK, Json(json!({ "ok": true, "data": snapshot }))),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "Catalog has no profiled series yet" })),
        ),
        Err(err) => {
            warn!(user_id, error = %format!("{err:#}"), "Sync user compute failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("{err:#}") })),
            )
        }
    }
}

async fn trends_explain(State(state): State<HttpState>) -> impl IntoResponse {
    match state.trend_service.explain_live().await {
        Ok(out) => (StatusCode::OK, Json(json!({ "ok": true, "data": out }))),
        Err(err) => {
            warn!(error = %format!("{err:#}"), "Trend explain failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("{err:#}") })),
            )
        }
    }
}

async fn trends_recompute(State(state): State<HttpState>) -> impl IntoResponse {
    match state.trend_service.run_once(true).await {
        Ok(out) => (StatusCode::OK, Json(json!({ "ok": true, "data": out }))),
        Err(err) => {
            warn!(error = %format!("{err:#}"), "Trend recompute failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("{err:#}") })),
            )
        }
    }
}

async fn metrics_handler(State(state): State<HttpState>) -> impl IntoResponse {
    (StatusCode::OK, state.prometheus.render())
}
