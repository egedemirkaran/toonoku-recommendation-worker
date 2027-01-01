use serde::Deserialize;
use std::env;
use std::fs;
use trend_engine::{compute_trending, TrendActorEvent, TrendSeriesInput};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BenchDataset {
    series: Vec<TrendSeriesInput>,
    events: Vec<TrendActorEvent>,
}

fn main() {
    let path = env::args()
        .nth(1)
        .expect("Usage: bench_json <dataset.json>");
    let raw = fs::read_to_string(&path).expect("Failed reading dataset JSON");
    let data: BenchDataset = serde_json::from_str(&raw).expect("Failed parsing dataset JSON");
    let out = compute_trending(&data.series, &data.events, &[]);
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
