use std::sync::Arc;

use image::imageops::FilterType;
use image::{DynamicImage, RgbaImage};
use tiny_skia::{IntSize, Pixmap};

use crate::ChartError;

/// A player's avatar, cropped square and kept small.
#[derive(Clone, Debug, PartialEq)]
pub struct Avatar(Arc<RgbaImage>);

impl Avatar {
    const SIDE: u32 = 128;

    /// The avatar in a PNG or JPEG, centered and cropped to a square.
    pub fn decode(bytes: &[u8]) -> Result<Avatar, ChartError> {
        Ok(Avatar::from(image::load_from_memory(bytes)?))
    }

    /// The avatar `side` pixels square, premultiplied for drawing.
    pub(crate) fn pixmap(&self, side: u32) -> Pixmap {
        let sized = image::imageops::resize(self.0.as_ref(), side, side, FilterType::CatmullRom);
        let premultiplied = sized
            .pixels()
            .flat_map(|pixel| {
                let [r, g, b, a] = pixel.0;
                let times = |channel: u8| ((u16::from(channel) * u16::from(a) + 127) / 255) as u8;
                [times(r), times(g), times(b), a]
            })
            .collect();
        Pixmap::from_vec(premultiplied, IntSize::from_wh(side, side).expect("a nonempty avatar"))
            .expect("an RGBA buffer of the avatar's size")
    }
}

impl From<DynamicImage> for Avatar {
    fn from(image: DynamicImage) -> Avatar {
        let square = image.resize_to_fill(Avatar::SIDE, Avatar::SIDE, FilterType::CatmullRom);
        Avatar(Arc::new(square.into_rgba8()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_picture_becomes_a_small_square() {
        let wide = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(300, 100, image::Rgb([200, 10, 10])));
        let avatar = Avatar::from(wide);
        assert_eq!(avatar.0.dimensions(), (Avatar::SIDE, Avatar::SIDE));
        let drawn = avatar.pixmap(40);
        assert_eq!((drawn.width(), drawn.height()), (40, 40));
        assert!(Avatar::decode(b"not a picture").is_err());
    }
}
