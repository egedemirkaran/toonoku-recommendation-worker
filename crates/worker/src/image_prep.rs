use anyhow::{anyhow, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use reqwest::Client;
use std::io::Cursor;
use std::time::Duration;

const MAX_DOWNLOAD_BYTES: usize = 16 * 1024 * 1024;
/// 768x768 is Gemini Vision's 1-tile sweet spot (258 tokens per tile)
pub const MAX_TILE_DIMENSION: u32 = 768;
const JPEG_QUALITY: u8 = 75;
/// Images taller than 2.2x their width (long vertical webtoon strips) are vertically sliced instead of squashed
const VERTICAL_STRIP_ASPECT_THRESHOLD: f64 = 2.2;
const MAX_SLICES_PER_STRIP: usize = 3;

fn encode_jpeg_base64(img: &DynamicImage) -> Result<String> {
    let rgb = img.to_rgb8();
    let mut out = Cursor::new(Vec::with_capacity(48 * 1024));
    let mut encoder = JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
    encoder
        .encode_image(&rgb)
        .context("Failed to encode JPEG tile")?;
    Ok(BASE64.encode(out.into_inner()))
}

/// Converts raw image bytes (WebP/PNG/JPEG) into 1..=max_tiles base64 JPEG tiles, each <= 768x768.
/// Tall vertical strips (h/w > 2.2, e.g. 400x5000 or 940x4300) are sliced vertically so speech bubbles stay legible.
pub fn prepare_jpeg_tiles(bytes: &[u8], max_tiles: usize) -> Result<Vec<String>> {
    if max_tiles == 0 {
        return Ok(Vec::new());
    }

    let img = image::load_from_memory(bytes).context("Failed to decode image bytes")?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(anyhow!("Image has zero dimension"));
    }

    let aspect = h as f64 / w as f64;
    if aspect > VERTICAL_STRIP_ASPECT_THRESHOLD {
        let target_w = w.min(MAX_TILE_DIMENSION);
        let scaled = if w > target_w {
            let target_h = ((h as f64) * (target_w as f64 / w as f64)).round().max(1.0) as u32;
            img.resize_exact(target_w, target_h, FilterType::Triangle)
        } else {
            img
        };

        let (sw, sh) = scaled.dimensions();
        let tile_h = MAX_TILE_DIMENSION.min(sh);
        let max_y = sh.saturating_sub(tile_h);

        if max_tiles == 1 {
            // Take a legible 768px-tall story slice (~20% down from top) rather than squashing strip width
            let y = ((max_y as f64) * 0.20).round() as u32;
            let crop = scaled.crop_imm(0, y, sw, tile_h);
            return Ok(vec![encode_jpeg_base64(&crop)?]);
        }

        let desired_slices = ((sh as f64 / tile_h as f64).ceil() as usize)
            .clamp(2, MAX_SLICES_PER_STRIP)
            .min(max_tiles);

        let mut encoded = Vec::with_capacity(desired_slices);
        for i in 0..desired_slices {
            let y = if desired_slices == 1 || max_y == 0 {
                0
            } else {
                ((max_y as f64) * (i as f64 / (desired_slices - 1) as f64)).round() as u32
            };
            let crop = scaled.crop_imm(0, y, sw, tile_h);
            encoded.push(encode_jpeg_base64(&crop)?);
        }
        return Ok(encoded);
    }

    let resized = if w > MAX_TILE_DIMENSION || h > MAX_TILE_DIMENSION {
        img.resize(MAX_TILE_DIMENSION, MAX_TILE_DIMENSION, FilterType::Triangle)
    } else {
        img
    };

    Ok(vec![encode_jpeg_base64(&resized)?])
}

pub async fn download_and_prepare_tiles(
    client: &Client,
    url: &str,
    max_tiles: usize,
) -> Result<Vec<String>> {
    if max_tiles == 0 {
        return Ok(Vec::new());
    }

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
    tokio::task::spawn_blocking(move || prepare_jpeg_tiles(&vec_bytes, max_tiles))
        .await
        .context("Image tile preparation blocking task panicked")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};

    #[test]
    fn downscales_comic_page_to_768_single_tile() {
        // Sunspell-like ~2:3 comic page (940x1329)
        let mut img = RgbImage::new(940, 1329);
        for pixel in img.pixels_mut() {
            *pixel = Rgb([240, 81, 35]);
        }
        let mut png_bytes = Cursor::new(Vec::new());
        img.write_to(&mut png_bytes, ImageFormat::Png).unwrap();

        let tiles = prepare_jpeg_tiles(&png_bytes.into_inner(), 3).unwrap();
        assert_eq!(tiles.len(), 1);
        let decoded = BASE64.decode(&tiles[0]).unwrap();
        let loaded = image::load_from_memory(&decoded).unwrap();
        let (w, h) = loaded.dimensions();
        assert_eq!(h, 768);
        assert!(w >= 540 && w <= 546);
    }

    #[test]
    fn slices_tall_vertical_strip_without_horizontal_squashing() {
        // Long vertical webtoon strip (400x3600 -> aspect 9.0)
        let mut img = RgbImage::new(400, 3600);
        for pixel in img.pixels_mut() {
            *pixel = Rgb([30, 120, 200]);
        }
        let mut png_bytes = Cursor::new(Vec::new());
        img.write_to(&mut png_bytes, ImageFormat::Png).unwrap();

        let tiles = prepare_jpeg_tiles(&png_bytes.into_inner(), 3).unwrap();
        assert_eq!(tiles.len(), 3);
        for tile in tiles {
            let decoded = BASE64.decode(tile).unwrap();
            let loaded = image::load_from_memory(&decoded).unwrap();
            assert_eq!(loaded.dimensions(), (400, 768));
        }
    }
}
