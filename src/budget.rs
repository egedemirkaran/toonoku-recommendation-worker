use chrono::Utc;
use redis::aio::ConnectionManager;
use redis::AsyncCommands;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::warn;

const BUDGET_KEY_PREFIX: &str = "ai:budget:";
const BUDGET_TTL_SECONDS: u64 = 48 * 3600;

// Gemini 3.5 Flash-Lite & gemini-embedding-001 pricing ($/1M tokens)
const FLASH_LITE_INPUT_PER_M: f64 = 0.30;
const FLASH_LITE_OUTPUT_PER_M: f64 = 2.50;
const EMBEDDING_INPUT_PER_M: f64 = 0.15;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DailyBudgetState {
    pub usd: f64,
    pub tokens: u64,
}

#[derive(Clone)]
pub struct BudgetTracker {
    redis: ConnectionManager,
    daily_cap_usd: f64,
    write_lock: Arc<Mutex<()>>,
}

impl BudgetTracker {
    pub fn new(redis: ConnectionManager, daily_cap_usd: f64) -> Self {
        Self {
            redis,
            daily_cap_usd,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    fn today_key() -> String {
        format!("{}{}", BUDGET_KEY_PREFIX, Utc::now().format("%Y-%m-%d"))
    }

    pub async fn can_spend(&self) -> bool {
        if self.daily_cap_usd <= 0.0 {
            return false;
        }
        let mut conn = self.redis.clone();
        let key = Self::today_key();
        let raw: Option<String> = match conn.get(&key).await {
            Ok(v) => v,
            Err(err) => {
                warn!(error = %err, "Failed reading daily AI budget from Redis; allowing call");
                return true;
            }
        };
        let state = raw
            .and_then(|s| serde_json::from_str::<DailyBudgetState>(&s).ok())
            .unwrap_or_default();
        state.usd < self.daily_cap_usd
    }

    pub async fn record_flash_lite_usage(&self, input_tokens: u64, output_tokens: u64) {
        let usd = (input_tokens as f64 / 1_000_000.0) * FLASH_LITE_INPUT_PER_M
            + (output_tokens as f64 / 1_000_000.0) * FLASH_LITE_OUTPUT_PER_M;
        self.record_spend(usd, input_tokens + output_tokens).await;
    }

    pub async fn record_embedding_usage(&self, input_tokens: u64) {
        let usd = (input_tokens as f64 / 1_000_000.0) * EMBEDDING_INPUT_PER_M;
        self.record_spend(usd, input_tokens).await;
    }

    async fn record_spend(&self, add_usd: f64, add_tokens: u64) {
        // Serialize read-modify-write across concurrent worker tasks so spend updates are never lost
        let _guard = self.write_lock.lock().await;
        let mut conn = self.redis.clone();
        let key = Self::today_key();
        let current = conn
            .get::<_, Option<String>>(&key)
            .await
            .ok()
            .flatten()
            .and_then(|s| serde_json::from_str::<DailyBudgetState>(&s).ok())
            .unwrap_or_default();

        let next = DailyBudgetState {
            usd: current.usd + add_usd,
            tokens: current.tokens.saturating_add(add_tokens),
        };

        if let Ok(serialized) = serde_json::to_string(&next) {
            let _: Result<(), _> = conn.set_ex(&key, serialized, BUDGET_TTL_SECONDS).await;
        }
        metrics::counter!("ai_tokens_total").increment(add_tokens);
    }
}
