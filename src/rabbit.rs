use crate::config::Config;
use crate::processor::RecommendationProcessor;
use crate::types::{
    DomainEventEnvelope, SeriesProfileRequestedPayload, UserRecommendRequestedPayload,
};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use lapin::options::{
    BasicAckOptions, BasicConsumeOptions, BasicNackOptions, BasicPublishOptions, BasicQosOptions,
    ExchangeDeclareOptions, QueueBindOptions, QueueDeclareOptions,
};
use lapin::types::{AMQPValue, FieldTable, LongString};
use lapin::{BasicProperties, Channel, Connection, ConnectionProperties, ExchangeKind};
use secrecy::ExposeSecret;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

const SERIES_QUEUE: &str = "toonoku.ai.series.profile.v1";
const USER_QUEUE: &str = "toonoku.ai.user.recommend.v1";
const DLQ_QUEUE: &str = "toonoku.ai.v1.dlq";
const RETRY_30S_QUEUE: &str = "toonoku.ai.retry.30s";
const RETRY_5M_QUEUE: &str = "toonoku.ai.retry.5m";
const RETRY_30M_QUEUE: &str = "toonoku.ai.retry.30m";

const SERIES_ROUTING_KEY: &str = "ai.series.profile.requested";
const USER_ROUTING_KEY: &str = "ai.user.recommend.requested";

pub async fn run_consumer_loop(
    config: Config,
    processor: RecommendationProcessor,
    rabbit_ready: Arc<AtomicBool>,
    shutdown: CancellationToken,
) {
    let mut backoff_secs = 2u64;
    while !shutdown.is_cancelled() {
        match run_once(&config, &processor, &rabbit_ready, &shutdown).await {
            Ok(()) => {
                info!("RabbitMQ consumer exited cleanly");
                break;
            }
            Err(err) => {
                rabbit_ready.store(false, Ordering::SeqCst);
                error!(error = %err, retry_in_secs = backoff_secs, "RabbitMQ consumer error; reconnecting");
                tokio::select! {
                    _ = shutdown.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                }
                backoff_secs = (backoff_secs * 2).min(30);
            }
        }
    }
    rabbit_ready.store(false, Ordering::SeqCst);
}

async fn run_once(
    config: &Config,
    processor: &RecommendationProcessor,
    rabbit_ready: &Arc<AtomicBool>,
    shutdown: &CancellationToken,
) -> Result<()> {
    let conn = Connection::connect(
        config.rabbitmq_url.expose_secret(),
        ConnectionProperties::default(),
    )
    .await
    .context("Failed connecting to RabbitMQ")?;

    let setup_ch = conn.create_channel().await?;
    declare_topology(&setup_ch, &config.rabbitmq_exchange).await?;
    drop(setup_ch);

    let series_ch = conn.create_channel().await?;
    series_ch
        .basic_qos(config.series_prefetch, BasicQosOptions::default())
        .await?;

    let user_ch = conn.create_channel().await?;
    user_ch
        .basic_qos(config.user_prefetch, BasicQosOptions::default())
        .await?;

    let mut series_consumer = series_ch
        .basic_consume(
            SERIES_QUEUE.into(),
            "recommendation-worker-series".into(),
            BasicConsumeOptions::default(),
            FieldTable::default(),
        )
        .await?;

    let mut user_consumer = user_ch
        .basic_consume(
            USER_QUEUE.into(),
            "recommendation-worker-user".into(),
            BasicConsumeOptions::default(),
            FieldTable::default(),
        )
        .await?;

    rabbit_ready.store(true, Ordering::SeqCst);
    info!(
        exchange = %config.rabbitmq_exchange,
        series_queue = SERIES_QUEUE,
        user_queue = USER_QUEUE,
        "RabbitMQ recommendation consumers active"
    );

    loop {
        tokio::select! {
            _ = shutdown.cancelled() => {
                return Ok(());
            }
            next = series_consumer.next() => {
                let Some(delivery) = next else {
                    return Err(anyhow::anyhow!("Series consumer stream ended"));
                };
                let delivery = delivery.context("Series delivery stream error")?;
                handle_series_delivery(&series_ch, processor, delivery).await;
            }
            next = user_consumer.next() => {
                let Some(delivery) = next else {
                    return Err(anyhow::anyhow!("User consumer stream ended"));
                };
                let delivery = delivery.context("User delivery stream error")?;
                handle_user_delivery(&user_ch, processor, delivery).await;
            }
        }
    }
}

async fn declare_topology(ch: &Channel, exchange: &str) -> Result<()> {
    ch.exchange_declare(
        exchange.into(),
        ExchangeKind::Topic,
        ExchangeDeclareOptions {
            durable: true,
            ..Default::default()
        },
        FieldTable::default(),
    )
    .await?;

    // DLQ
    declare_durable_queue(ch, DLQ_QUEUE, FieldTable::default()).await?;

    // Retry queues dead-lettering back to main topic exchange
    for (name, ttl_ms) in [
        (RETRY_30S_QUEUE, 30_000i32),
        (RETRY_5M_QUEUE, 300_000i32),
        (RETRY_30M_QUEUE, 1_800_000i32),
    ] {
        let mut args = FieldTable::default();
        args.insert("x-message-ttl".into(), AMQPValue::LongInt(ttl_ms));
        args.insert(
            "x-dead-letter-exchange".into(),
            AMQPValue::LongString(LongString::from(exchange)),
        );
        declare_durable_queue(ch, name, args).await?;
    }

    // Main queues (quorum where supported, fallback classic durable if single-node constraint)
    for (queue, routing_key) in [
        (SERIES_QUEUE, SERIES_ROUTING_KEY),
        (USER_QUEUE, USER_ROUTING_KEY),
    ] {
        let mut args = FieldTable::default();
        args.insert(
            "x-queue-type".into(),
            AMQPValue::LongString(LongString::from("quorum")),
        );
        if let Err(err) = declare_durable_queue(ch, queue, args).await {
            warn!(queue, error = %err, "Quorum queue declare failed; falling back to durable classic queue");
            declare_durable_queue(ch, queue, FieldTable::default()).await?;
        }
        ch.queue_bind(
            queue.into(),
            exchange.into(),
            routing_key.into(),
            QueueBindOptions::default(),
            FieldTable::default(),
        )
        .await?;
    }

    Ok(())
}

async fn declare_durable_queue(ch: &Channel, name: &str, args: FieldTable) -> Result<()> {
    ch.queue_declare(
        name.into(),
        QueueDeclareOptions {
            durable: true,
            ..Default::default()
        },
        args,
    )
    .await?;
    Ok(())
}

async fn handle_series_delivery(
    ch: &Channel,
    processor: &RecommendationProcessor,
    delivery: lapin::message::Delivery,
) {
    let parsed: Result<DomainEventEnvelope<SeriesProfileRequestedPayload>, _> =
        serde_json::from_slice(&delivery.data);
    match parsed {
        Ok(env) => {
            let sid = env.payload.series_id;
            let force = env.payload.force;
            match processor.process_series_profile(sid, force).await {
                Ok(_) => {
                    let _ = delivery.ack(BasicAckOptions::default()).await;
                }
                Err(err) => {
                    warn!(series_id = sid, error = %err, "Series profile job failed; routing to retry/DLQ");
                    route_retry_or_dlq(ch, &delivery, SERIES_ROUTING_KEY).await;
                }
            }
        }
        Err(err) => {
            error!(error = %err, "Malformed series event payload; sending to DLQ");
            let _ = publish_to_queue(ch, DLQ_QUEUE, &delivery.data, SERIES_ROUTING_KEY, 99).await;
            let _ = delivery.ack(BasicAckOptions::default()).await;
        }
    }
}

async fn handle_user_delivery(
    ch: &Channel,
    processor: &RecommendationProcessor,
    delivery: lapin::message::Delivery,
) {
    let parsed: Result<DomainEventEnvelope<UserRecommendRequestedPayload>, _> =
        serde_json::from_slice(&delivery.data);
    match parsed {
        Ok(env) => {
            let uid = env.payload.user_id;
            let force_llm = env.payload.force_llm;
            match processor.process_user_recommendations(uid, force_llm).await {
                Ok(_) => {
                    let _ = delivery.ack(BasicAckOptions::default()).await;
                }
                Err(err) => {
                    warn!(user_id = uid, error = %err, "User recommendation job failed; routing to retry/DLQ");
                    route_retry_or_dlq(ch, &delivery, USER_ROUTING_KEY).await;
                }
            }
        }
        Err(err) => {
            error!(error = %err, "Malformed user recommendation payload; sending to DLQ");
            let _ = publish_to_queue(ch, DLQ_QUEUE, &delivery.data, USER_ROUTING_KEY, 99).await;
            let _ = delivery.ack(BasicAckOptions::default()).await;
        }
    }
}

async fn route_retry_or_dlq(
    ch: &Channel,
    delivery: &lapin::message::Delivery,
    original_routing_key: &str,
) {
    let attempt = read_retry_attempt(&delivery.properties);
    let next_attempt = attempt + 1;
    let target_queue = match next_attempt {
        1 => RETRY_30S_QUEUE,
        2 => RETRY_5M_QUEUE,
        3 => RETRY_30M_QUEUE,
        _ => DLQ_QUEUE,
    };

    if publish_to_queue(ch, target_queue, &delivery.data, original_routing_key, next_attempt)
        .await
        .is_ok()
    {
        let _ = delivery.ack(BasicAckOptions::default()).await;
    } else {
        let _ = delivery
            .nack(BasicNackOptions {
                requeue: true,
                ..Default::default()
            })
            .await;
    }
}

fn read_retry_attempt(props: &BasicProperties) -> u32 {
    props
        .headers()
        .as_ref()
        .and_then(|h| h.inner().get("x-retry-attempt"))
        .and_then(|v| match v {
            AMQPValue::LongUInt(n) => Some(*n),
            AMQPValue::LongInt(n) => Some((*n).max(0) as u32),
            AMQPValue::ShortUInt(n) => Some(*n as u32),
            _ => None,
        })
        .unwrap_or(0)
}

async fn publish_to_queue(
    ch: &Channel,
    queue_name: &str,
    data: &[u8],
    original_routing_key: &str,
    attempt: u32,
) -> Result<()> {
    let mut headers = FieldTable::default();
    headers.insert("x-retry-attempt".into(), AMQPValue::LongUInt(attempt));
    headers.insert(
        "x-original-routing-key".into(),
        AMQPValue::LongString(LongString::from(original_routing_key)),
    );

    let props = BasicProperties::default()
        .with_delivery_mode(2)
        .with_content_type("application/json".into())
        .with_headers(headers);

    ch.basic_publish(
        "".into(),
        queue_name.into(),
        BasicPublishOptions::default(),
        data,
        props,
    )
    .await?
    .await?;

    Ok(())
}
