/// A color in Oklab, where equal steps look equally far apart: lightness, then the green-red and blue-yellow axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Oklab {
    /// The color at `lightness` with `chroma` toward `hue` radians.
    pub fn polar(lightness: f32, chroma: f32, hue: f32) -> Oklab {
        Oklab {
            l: lightness,
            a: chroma * hue.cos(),
            b: chroma * hue.sin(),
        }
    }

    pub fn chroma(self) -> f32 {
        self.a.hypot(self.b)
    }

    pub fn hue(self) -> f32 {
        self.b.atan2(self.a).rem_euclid(std::f32::consts::TAU)
    }

    /// The color as sRGB, or `None` outside its gamut.
    pub fn srgb(self) -> Option<[u8; 3]> {
        let Oklab { l, a, b } = self;
        let l_ = (l + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
        let m_ = (l - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
        let s_ = (l - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
        let linear = [
            4.076_741_7 * l_ - 3.307_711_6 * m_ + 0.230_969_94 * s_,
            -1.268_438 * l_ + 2.609_757_4 * m_ - 0.341_319_38 * s_,
            -0.004_196_086_3 * l_ - 0.703_418_6 * m_ + 1.707_614_7 * s_,
        ];
        if linear.iter().any(|c| !(-1e-4..=1.0 + 1e-4).contains(c)) {
            return None;
        }
        Some(linear.map(|c| {
            let c = c.clamp(0.0, 1.0);
            let encoded = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (encoded * 255.0).round() as u8
        }))
    }
}

impl From<[u8; 3]> for Oklab {
    fn from(rgb: [u8; 3]) -> Oklab {
        let [r, g, b] = rgb.map(|channel| {
            let c = f32::from(channel) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        });
        let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
        let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
        let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
        Oklab {
            l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
            a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
            b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_round_trips_through_oklab() {
        for rgb in [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 57, 166],
            [12, 200, 90],
            [128, 128, 128],
        ] {
            assert_eq!(Oklab::from(rgb).srgb(), Some(rgb));
        }
        let white = Oklab::from([255, 255, 255]);
        assert!((white.l - 1.0).abs() < 1e-3 && white.chroma() < 1e-3);
        assert_eq!(Oklab::polar(0.7, 0.4, 0.5).srgb(), None);
    }
}
