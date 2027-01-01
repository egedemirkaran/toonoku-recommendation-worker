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
    pub prometheus: PrometheusHandle,
}

pub async fn serve_http(
    addr: SocketAddr,
    state: HttpState,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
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

async fn health_ready(State(state): State<HttpState>) -> impl IntoResponse {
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
            "checks": {
                "postgres": db_ok,
                "redis": redis_ok,
                "rabbitmq": rabbit_ok
            }
        })),
    )
}

async fn metrics_handler(State(state): State<HttpState>) -> impl IntoResponse {
    (StatusCode::OK, state.prometheus.render())
}
