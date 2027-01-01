use anyhow::{anyhow, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::GenericImageView;
use reqwest::Client;
use std::io::Cursor;
use std::time::Duration;

const MAX_DOWNLOAD_BYTES: usize = 12 * 1024 * 1024;
const MAX_DIMENSION: u32 = 512;
const JPEG_QUALITY: u8 = 60;

pub fn downscale_to_jpeg_base64(bytes: &[u8]) -> Result<String> {
    let img = image::load_from_memory(bytes).context("Failed to decode image bytes")?;
    let (w, h) = img.dimensions();
    let resized = if w > MAX_DIMENSION || h > MAX_DIMENSION {
        img.resize(MAX_DIMENSION, MAX_DIMENSION, FilterType::Triangle)
    } else {
        img
    };

    let rgb = resized.to_rgb8();
    let mut out = Cursor::new(Vec::with_capacity(32 * 1024));
    let mut encoder = JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
    encoder
        .encode_image(&rgb)
        .context("Failed to encode downscaled JPEG")?;

    Ok(BASE64.encode(out.into_inner()))
}

pub async fn download_and_downscale_base64(client: &Client, url: &str) -> Result<String> {
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(12))
        .send()
        .await
        .with_context(|| format!("Failed downloading image {url}"))?;

    if !resp.status().is_success() {
        return Err(anyhow!("Image fetch returned HTTP {}", resp.status()));
    }

    if let Some(len) = resp.content_length() {
        if len as usize > MAX_DOWNLOAD_BYTES {
            return Err(anyhow!("Image exceeds max size limit ({len} bytes)"));
        }
    }

    let bytes = resp.bytes().await.context("Failed reading image body")?;
    if bytes.len() > MAX_DOWNLOAD_BYTES {
        return Err(anyhow!("Image body exceeds max size limit"));
    }

    let vec_bytes = bytes.to_vec();
    tokio::task::spawn_blocking(move || downscale_to_jpeg_base64(&vec_bytes))
        .await
        .context("Image downscale blocking task panicked")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};

    #[test]
    fn downscales_large_png_to_compact_jpeg_base64() {
        let mut img = RgbImage::new(1024, 512);
        for pixel in img.pixels_mut() {
            *pixel = Rgb([240, 81, 35]);
        }
        let mut png_bytes = Cursor::new(Vec::new());
        img.write_to(&mut png_bytes, ImageFormat::Png).unwrap();

        let encoded = downscale_to_jpeg_base64(&png_bytes.into_inner()).unwrap();
        let decoded = BASE64.decode(encoded).unwrap();
        let loaded = image::load_from_memory(&decoded).unwrap();
        assert_eq!(loaded.dimensions(), (512, 256));
    }
}
