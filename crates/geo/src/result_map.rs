mod frame;
mod pin;
mod tile;

use bytes::Bytes;
use image::{RgbImage, RgbaImage};
use streakbot_core::Coord;
use streakbot_net::Net;
use tiny_skia::{Pixmap, Transform};

use tokio::task::spawn_blocking;

use crate::{Jpeg, Result};
use frame::Frame;
use pin::Pin;
use tile::{SCALE, TileLayer, TileXY};

/// The image a result is drawn on, in CSS pixels; it is encoded at [`SCALE`] times that.
const SIZE: [u32; 2] = [640, 400];
const PADDING: u32 = 60;
/// What shows where a tile could not be fetched: the roadmap's own land before it loads.
const GROUND: [u8; 3] = [0xe5, 0xe3, 0xdf];
const QUALITY: u8 = 88;

/// Google's roadmap with labels on top, the map a point round's result is shown on.
pub struct ResultMap {
    pub net: Net,
}

/// A fetched tile of one layer and where it lands, in CSS pixels.
struct Placed {
    layer: TileLayer,
    at: [i64; 2],
    bytes: Bytes,
}

impl ResultMap {
    /// The result of a round: the answer's flag pin and the guess's figure joined by a dashed line, both framed with
    /// room to spare, or the answer alone up close when there was no guess. Tiles that fail leave the ground showing.
    pub async fn reveal(&self, answer: &Coord, guess: Option<&Coord>) -> Result<Jpeg> {
        let frame = Frame::around(answer, guess, SIZE, PADDING);
        let tiles = frame
            .tiles()
            .flat_map(|(tile, at)| TileLayer::STACK.map(|layer| self.tile(layer, tile, at)));
        let placed: Vec<Placed> = futures_util::future::join_all(tiles)
            .await
            .into_iter()
            .flatten()
            .collect();
        let pins = [frame.pixel(answer), guess.map_or([0.0; 2], |guess| frame.pixel(guess))];
        let guessed = guess.is_some();
        spawn_blocking(move || draw(&frame, placed, pins, guessed)).await?
    }

    async fn tile(&self, layer: TileLayer, tile: TileXY, at: [i64; 2]) -> Option<Placed> {
        self.net
            .run(layer.tile(tile))
            .await
            .inspect_err(|error| tracing::warn!("Roadmap tile {tile:?}: {error}"))
            .ok()
            .map(|bytes| Placed { layer, at, bytes })
    }
}

fn draw(frame: &Frame, mut placed: Vec<Placed>, [answer, guess]: [[f64; 2]; 2], guessed: bool) -> Result<Jpeg> {
    let [width, height] = [frame.width * SCALE, frame.height * SCALE];
    let mut ground = RgbaImage::from_pixel(width, height, image::Rgba([GROUND[0], GROUND[1], GROUND[2], 255]));
    placed.sort_by_key(|placed| TileLayer::STACK.iter().position(|layer| *layer == placed.layer));
    for Placed { at, bytes, .. } in placed {
        match image::load_from_memory(&bytes) {
            Ok(tile) => {
                let scale = i64::from(SCALE);
                image::imageops::overlay(&mut ground, &tile.into_rgba8(), at[0] * scale, at[1] * scale);
            }
            Err(error) => tracing::warn!("Roadmap tile unreadable: {error}"),
        }
    }
    let mut canvas = Pixmap::from_vec(
        ground.into_raw(),
        tiny_skia::IntSize::from_wh(width, height).expect("a nonempty image"),
    )
    .expect("an RGBA buffer of the image's size");
    let ts = Transform::from_scale(SCALE as f32, SCALE as f32);
    let point = |[x, y]: [f64; 2]| [x as f32, y as f32];
    if guessed {
        pin::rope(&mut canvas, point(guess), point(answer), ts);
        Pin::Guess.draw(&mut canvas, point(guess), ts);
    }
    Pin::Answer.draw(&mut canvas, point(answer), ts);
    let rgb = RgbImage::from_fn(width, height, |x, y| {
        let pixel = canvas.pixel(x, y).expect("a pixel inside the canvas");
        image::Rgb([pixel.red(), pixel.green(), pixel.blue()])
    });
    Jpeg::encode(&rgb, QUALITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(color: [u8; 4]) -> Bytes {
        let mut png = Vec::new();
        RgbaImage::from_pixel(512, 512, image::Rgba(color))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png.into()
    }

    fn decoded(jpeg: &Jpeg) -> RgbImage {
        image::load_from_memory(&jpeg.0).unwrap().into_rgb8()
    }

    #[test]
    fn missing_tiles_leave_the_ground_and_labels_lie_over_the_roadmap() {
        let (answer, guess) = (Coord::new(55.7558, 37.6173), Coord::new(56.8587, 35.9176));
        let frame = Frame::around(&answer, Some(&guess), SIZE, PADDING);
        let first = frame.tiles().next().unwrap().1;
        let placed = vec![
            Placed {
                layer: TileLayer::Labels,
                at: first,
                bytes: tile([255, 0, 0, 255]),
            },
            Placed {
                layer: TileLayer::Roadmap,
                at: first,
                bytes: tile([0, 0, 255, 255]),
            },
        ];
        let pins = [frame.pixel(&answer), frame.pixel(&guess)];
        let image = decoded(&draw(&frame, placed, pins, true).unwrap());
        assert_eq!((image.width(), image.height()), (1280, 800));
        let near = |pixel: &image::Rgb<u8>, color: [u8; 3]| pixel.0.iter().zip(color).all(|(a, b)| a.abs_diff(b) < 12);
        assert!(near(image.get_pixel(2, 2), [255, 0, 0]));
        assert!(near(image.get_pixel(1277, 797), GROUND));
        let [x, y] = pins[0];
        let center = image.get_pixel((x * 2.0) as u32 + 16, (y * 2.0) as u32 + 16);
        assert!(near(center, [0x14, 0x14, 0x13]));
    }
}
