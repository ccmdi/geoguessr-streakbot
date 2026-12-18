use std::sync::LazyLock;

use bytes::Bytes;
use image::imageops::{self, FilterType};
use image::{ImageFormat, RgbImage, RgbaImage};
use tiny_skia::{FilterQuality, IntSize, Pixmap, PixmapPaint, Transform};

use crate::projection::FRAME;
use tokio::task::spawn_blocking;

use crate::Result;

/// The compass needle, north up, scaled once to each size it is drawn at.
pub(crate) struct Compass {
    badge: Pixmap,
    icon: Pixmap,
}

pub(crate) static COMPASS: LazyLock<Compass> = LazyLock::new(|| {
    let needle = image::load_from_memory_with_format(include_bytes!("../assets/compass.png"), ImageFormat::Png)
        .expect("the embedded compass decodes")
        .into_rgba8();
    let sized = |side| premultiplied(&imageops::resize(&needle, side, side, FilterType::Lanczos3));
    Compass {
        badge: sized(Compass::BADGE),
        icon: sized(Compass::ICON),
    }
});

impl Compass {
    const BADGE: u32 = FRAME.height * 15 / 100;
    const PADDING: u32 = Compass::BADGE * 20 / 100;
    const ICON: u32 = 100;

    /// Draws the badge bottom-left, north turned counter-clockwise by `heading` degrees.
    pub fn overlay(&self, frame: &mut RgbImage, heading: f64) {
        let badge = turned(&self.badge, heading);
        let [left, top] = [Compass::PADDING, FRAME.height - Compass::BADGE - Compass::PADDING];
        for (i, source) in badge.pixels().iter().enumerate() {
            let (x, y) = (i as u32 % Compass::BADGE, i as u32 / Compass::BADGE);
            let target = frame.get_pixel_mut(left + x, top + y);
            let under = |channel: u8| ((u16::from(channel) * u16::from(255 - source.alpha()) + 127) / 255) as u8;
            target.0 = [
                source.red() + under(target[0]),
                source.green() + under(target[1]),
                source.blue() + under(target[2]),
            ];
        }
    }

    fn icon(&self, heading: f64) -> RgbaImage {
        let icon = turned(&self.icon, heading);
        let pixels = icon.pixels().iter().flat_map(|pixel| {
            let color = pixel.demultiply();
            [color.red(), color.green(), color.blue(), color.alpha()]
        });
        RgbaImage::from_raw(Compass::ICON, Compass::ICON, pixels.collect()).expect("an RGBA buffer of the icon's size")
    }
}

fn premultiplied(image: &RgbaImage) -> Pixmap {
    let pixels = image.pixels().flat_map(|pixel| {
        let [r, g, b, a] = pixel.0;
        let times = |channel: u8| ((u16::from(channel) * u16::from(a) + 127) / 255) as u8;
        [times(r), times(g), times(b), a]
    });
    let size = IntSize::from_wh(image.width(), image.height()).expect("a nonempty image");
    Pixmap::from_vec(pixels.collect(), size).expect("an RGBA buffer of the image's size")
}

/// `needle` turned counter-clockwise by `heading` degrees about its center, on a transparent square of its size.
fn turned(needle: &Pixmap, heading: f64) -> Pixmap {
    let mut canvas = Pixmap::new(needle.width(), needle.height()).expect("a nonempty needle");
    let paint = PixmapPaint {
        quality: FilterQuality::Bicubic,
        ..PixmapPaint::default()
    };
    let center = needle.width() as f32 / 2.0;
    let turn = Transform::from_rotate_at(-heading as f32, center, center);
    canvas.draw_pixmap(0, 0, needle.as_ref(), &paint, turn, None);
    canvas
}

/// The 100x100 PNG compass `!compass` sends, rotated to `heading`.
pub async fn compass(heading: f64) -> Result<Bytes> {
    spawn_blocking(move || {
        let mut png = std::io::Cursor::new(Vec::new());
        COMPASS.icon(heading).write_to(&mut png, ImageFormat::Png)?;
        Ok(png.into_inner().into())
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the red tip of the needle sits, relative to the icon's center.
    fn tip(heading: f64) -> [f64; 2] {
        let icon = COMPASS.icon(heading);
        let red: Vec<[f64; 2]> = icon
            .enumerate_pixels()
            .filter(|(_, _, pixel)| pixel[3] > 128 && pixel[0] > 150 && pixel[1] < 100)
            .map(|(x, y, _)| [f64::from(x), f64::from(y)])
            .collect();
        let center = f64::from(Compass::ICON) / 2.0;
        let mean = |axis: usize| red.iter().map(|point| point[axis]).sum::<f64>() / red.len() as f64 - center;
        [mean(0), mean(1)]
    }

    #[test]
    fn north_turns_counter_clockwise_with_the_heading() {
        let [x, y] = tip(0.0);
        assert!(x.abs() < 1.0 && y < -10.0, "{x} {y}");
        let [x, y] = tip(90.0);
        assert!(x < -10.0 && y.abs() < 1.0, "{x} {y}");
        let [x, y] = tip(-90.0);
        assert!(x > 10.0 && y.abs() < 1.0, "{x} {y}");
        let [x, y] = tip(180.0);
        assert!(x.abs() < 1.0 && y > 10.0, "{x} {y}");
    }

    #[test]
    fn the_overlay_draws_only_inside_the_badge_square() {
        let grey = image::Rgb([90, 90, 90]);
        let mut frame = RgbImage::from_pixel(FRAME.width, FRAME.height, grey);
        COMPASS.overlay(&mut frame, 215.37);
        let left = Compass::PADDING..Compass::PADDING + Compass::BADGE;
        let top = FRAME.height - Compass::BADGE - Compass::PADDING;
        let rows = top..top + Compass::BADGE;
        let changed: Vec<(u32, u32)> = frame
            .enumerate_pixels()
            .filter(|(_, _, pixel)| **pixel != grey)
            .map(|(x, y, _)| (x, y))
            .collect();
        assert!(changed.len() > 1000);
        assert!(changed.iter().all(|(x, y)| left.contains(x) && rows.contains(y)));
    }
}
