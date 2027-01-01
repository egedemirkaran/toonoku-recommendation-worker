use anyhow::{Context, Result};
use secrecy::SecretString;
use std::env;
use std::net::SocketAddr;

#[derive(Debug, Clone)]
pub struct Config {
    pub database_url: SecretString,
    pub redis_url: SecretString,
    pub rabbitmq_url: SecretString,
    pub rabbitmq_exchange: String,
    pub gemini_api_key: Option<SecretString>,
    pub gemini_model: String,
    pub gemini_embedding_model: String,
    pub daily_ai_usd_cap: f64,
    pub http_addr: SocketAddr,
    pub series_prefetch: u16,
    pub user_prefetch: u16,
    pub trend_interval_seconds: u64,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let database_url = SecretString::from(
            env::var("DATABASE_URL").context("DATABASE_URL environment variable is required")?,
        );
        let redis_url = SecretString::from(
            env::var("REDIS_URL").unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string()),
        );
        let rabbitmq_url = SecretString::from(
            env::var("RABBITMQ_URL").unwrap_or_else(|_| "amqp://guest:guest@127.0.0.1:5672".to_string()),
        );
        let rabbitmq_exchange =
            env::var("RABBITMQ_EXCHANGE").unwrap_or_else(|_| "toonoku.domain".to_string());

        let gemini_api_key = env::var("GEMINI_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(SecretString::from);

        let gemini_model =
            env::var("GEMINI_MODEL").unwrap_or_else(|_| "gemini-3.5-flash-lite".to_string());
        let gemini_embedding_model = env::var("GEMINI_EMBEDDING_MODEL")
            .unwrap_or_else(|_| "gemini-embedding-001".to_string());

        let daily_ai_usd_cap = env::var("DAILY_AI_USD_CAP")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| *v >= 0.0)
            .unwrap_or(2.0);

        let http_addr: SocketAddr = env::var("HTTP_ADDR")
            .unwrap_or_else(|_| "0.0.0.0:7010".to_string())
            .parse()
            .context("HTTP_ADDR must be a valid host:port socket address")?;

        let series_prefetch = env::var("SERIES_PREFETCH")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(2);

        let user_prefetch = env::var("USER_PREFETCH")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(5);

        let trend_interval_seconds = env::var("TREND_INTERVAL_SECONDS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v >= 60)
            .unwrap_or(900);

        Ok(Self {
            database_url,
            redis_url,
            rabbitmq_url,
            rabbitmq_exchange,
            gemini_api_key,
            gemini_model,
            gemini_embedding_model,
            daily_ai_usd_cap,
            http_addr,
            series_prefetch,
            user_prefetch,
            trend_interval_seconds,
        })
    }
}
