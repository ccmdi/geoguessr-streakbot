use bytes::Bytes;
use image::RgbImage;
use webp_animation::{
    AnimParams, ColorMode, Encoder, EncoderOptions, EncodingConfig, EncodingType, LossyEncodingConfig,
};

use crate::{GeoError, Result};

macro_rules! image_errors {
    ($($error:ty),* $(,)?) => {$(
        impl From<$error> for GeoError {
            fn from(error: $error) -> Self {
                GeoError::Image(error.to_string())
            }
        }
    )*};
}

image_errors!(image::ImageError, jpeg_encoder::EncodingError, webp_animation::Error);

/// An encoded JPEG still.
#[derive(Clone, Debug)]
pub struct Jpeg(pub Bytes);

/// An encoded animated WebP.
#[derive(Clone, Debug)]
pub struct Webp(pub Bytes);

impl Jpeg {
    /// Baseline JPEG with 4:2:0 chroma.
    pub(crate) fn encode(image: &RgbImage, quality: u8) -> Result<Jpeg> {
        let mut out = Vec::new();
        let mut encoder = jpeg_encoder::Encoder::new(&mut out, quality);
        encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_0);
        encoder.set_chroma_subsampling_method(jpeg_encoder::ChromaSubsamplingMethod::Average);
        encoder.encode(
            image,
            image.width() as u16,
            image.height() as u16,
            jpeg_encoder::ColorType::Rgb,
        )?;
        Ok(Jpeg(out.into()))
    }
}

/// The NM spin's animation: lossy keyframes shown 800 ms each, looping forever.
pub(crate) struct Animation {
    encoder: Encoder,
    frames: i32,
}

impl Animation {
    pub const SIZE: [u32; 2] = [1280, 720];
    const FRAME_MS: i32 = 800;

    pub fn new() -> Result<Animation> {
        let options = EncoderOptions {
            anim_params: AnimParams { loop_count: 0 },
            kmax: 1,
            color_mode: ColorMode::Rgb,
            encoding_config: Some(EncodingConfig {
                encoding_type: EncodingType::Lossy(LossyEncodingConfig {
                    segments: 4,
                    ..Default::default()
                }),
                quality: 85.0,
                method: 4,
            }),
            ..Default::default()
        };
        Ok(Animation {
            encoder: Encoder::new_with_options((Self::SIZE[0], Self::SIZE[1]), options)?,
            frames: 0,
        })
    }

    pub fn push(&mut self, frame: &RgbImage) -> Result<()> {
        self.encoder.add_frame(frame, self.frames * Self::FRAME_MS)?;
        self.frames += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<Webp> {
        Ok(Webp(Bytes::copy_from_slice(
            &self.encoder.finalize(self.frames * Self::FRAME_MS)?,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after<'a>(bytes: &'a [u8], marker: &[u8]) -> &'a [u8] {
        let at = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("marker present");
        &bytes[at + marker.len()..]
    }

    #[test]
    fn stills_are_baseline_420_at_full_quality() {
        let jpeg = Jpeg::encode(
            &RgbImage::from_fn(64, 32, |x, y| image::Rgb([x as u8, y as u8, 7])),
            100,
        )
        .unwrap()
        .0;
        let frame = after(&jpeg, &[0xff, 0xc0]);
        assert_eq!(frame[3..8], [0, 32, 0, 64, 3]);
        assert_eq!([frame[9], frame[12], frame[15]], [0x22, 0x11, 0x11]);
        assert!(after(&jpeg, &[0xff, 0xdb])[3..67].iter().all(|q| *q == 1));
    }

    #[test]
    fn spins_loop_forever_at_800_ms_a_frame() {
        let [width, height] = Animation::SIZE;
        let mut animation = Animation::new().unwrap();
        for seed in 0..3 {
            animation
                .push(&RgbImage::from_pixel(width, height, image::Rgb([seed * 80, 40, 200])))
                .unwrap();
        }
        let webp = animation.finish().unwrap().0;
        assert_eq!((&webp[..4], &webp[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
        assert_eq!(after(&webp, b"ANIM")[8..10], [0, 0]);
        let frames: Vec<&[u8]> = webp
            .windows(4)
            .enumerate()
            .filter(|(_, w)| w == b"ANMF")
            .map(|(at, _)| &webp[at + 8..])
            .collect();
        assert_eq!(frames.len(), 3);
        assert!(frames.iter().all(|frame| frame[12..15] == [0x20, 0x03, 0]));
    }
}
