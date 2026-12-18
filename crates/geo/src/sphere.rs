use std::f64::consts::PI;

use crate::{GeoError, Result};

/// The widest image side a provider is believed: past it, the size it reports is malformed.
const MOST_PIXELS: u32 = 1 << 16;

/// One tile of a pano's image, by column and row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    pub col: u32,
    pub row: u32,
}

/// One source pixel: the slot of the tile holding it and its offset inside that tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Texel {
    pub slot: usize,
    pub x: u32,
    pub y: u32,
}

/// A bilinear sample: its four texels row by row (`None` where nothing is imaged) and the weights between them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tap {
    pub corners: [Option<Texel>; 4],
    pub a: f32,
    pub b: f32,
}

impl Tap {
    /// The corner values weighted by their distance to the sample, rounded to the nearest level.
    pub fn blend(&self, [p00, p01, p10, p11]: [u8; 4]) -> u8 {
        let lerp = |from: u8, to: u8, t: f32| f32::from(from) + (f32::from(to) - f32::from(from)) * t;
        let (top, bottom) = (lerp(p00, p01, self.a), lerp(p10, p11, self.a));
        (top + (bottom - top) * self.b).round() as u8
    }
}

/// How a pano's tiled equirectangular image lies on the sphere around the camera: 360 degrees across its width,
/// its rows hanging down from the zenith. `size` and `tile` are `[width, height]` in pixels, and `height` is the
/// whole sphere's height at the image's scale; an image shorter than that stops above the nadir.
/// Rays are unit vectors with x right, y down and z toward the center of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sphere {
    pub size: [u32; 2],
    pub tile: [u32; 2],
    pub height: u32,
}

impl Sphere {
    /// An image that covers the whole sphere.
    pub fn whole(size: [u32; 2], tile: [u32; 2]) -> Result<Sphere> {
        Sphere::sized(size, tile, size[1])
    }

    /// An image of `tiles` tiles across and down that covers the whole sphere.
    pub fn grid(tiles: [u32; 2], tile: [u32; 2]) -> Result<Sphere> {
        let [cols, rows] = tiles;
        let [width, height] = tile;
        let size = cols.checked_mul(width).zip(rows.checked_mul(height));
        let (width, height) = size.ok_or(GeoError::Shape("a sane image size"))?;
        Sphere::whole([width, height], tile)
    }

    /// An image whose rows hang from the zenith at the scale of its width, however far down they reach.
    pub fn hanging(size: [u32; 2], tile: [u32; 2]) -> Result<Sphere> {
        Sphere::sized(size, tile, size[0] / 2)
    }

    /// Every side a real image has: tiles of at least a pixel, an image of at least two, none wider than the most.
    fn sized(size: [u32; 2], tile: [u32; 2], height: u32) -> Result<Sphere> {
        let sane = |side: u32, least: u32| (least..=MOST_PIXELS).contains(&side);
        match tile.iter().all(|side| sane(*side, 1)) && [size[0], size[1], height].iter().all(|side| sane(*side, 2)) {
            true => Ok(Sphere { size, tile, height }),
            false => Err(GeoError::Shape("a sane image size")),
        }
    }

    fn cols(&self) -> u32 {
        self.size[0].div_ceil(self.tile[0])
    }

    /// How many tiles the image has; a tile's slot is its index in `0..slots()`, row by row.
    pub fn slots(&self) -> usize {
        (self.cols() * self.size[1].div_ceil(self.tile[1])) as usize
    }

    pub fn tile(&self, slot: usize) -> Tile {
        let cols = self.cols() as usize;
        Tile {
            col: (slot % cols) as u32,
            row: (slot / cols) as u32,
        }
    }

    /// The texel of image pixel (`x`, `y`), if the image has that pixel.
    fn texel(&self, x: u32, y: u32) -> Option<Texel> {
        let ([width, height], [tw, th]) = (self.size, self.tile);
        (x < width && y < height).then(|| Texel {
            slot: ((y / th) * self.cols() + x / tw) as usize,
            x: x % tw,
            y: y % th,
        })
    }

    /// Where `ray` lands on the sphere's pixel plane, with pixel centers at whole numbers.
    fn point(&self, [x, y, z]: [f64; 3]) -> [f64; 2] {
        let longitude = x.atan2(z) / (2.0 * PI) + 0.5;
        let latitude = y.asin() / PI + 0.5;
        [
            longitude * f64::from(self.size[0]) - 0.5,
            latitude * f64::from(self.height) - 0.5,
        ]
    }

    /// The sample a unit `ray` reads.
    pub fn tap(&self, ray: [f64; 3]) -> Tap {
        self.tap_at(self.point(ray))
    }

    /// The sample at `[x, y]` on the sphere's pixel plane. Columns wrap around the seam; rows stop at the poles.
    pub fn tap_at(&self, [x, y]: [f64; 2]) -> Tap {
        let (x0, y0) = (x.floor(), y.floor());
        let column = |dx: i64| (x0 as i64 + dx).rem_euclid(i64::from(self.size[0])) as u32;
        let row = |dy: i64| (y0 as i64 + dy).clamp(0, i64::from(self.height) - 1) as u32;
        let texel = |dx, dy| self.texel(column(dx), row(dy));
        Tap {
            corners: [texel(0, 0), texel(1, 0), texel(0, 1), texel(1, 1)],
            a: (x - x0) as f32,
            b: (y - y0) as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{Camera, Perspective};

    #[test]
    fn sizes_no_image_has_are_refused() {
        assert!(Sphere::grid([16, 8], [0, 512]).is_err());
        assert!(Sphere::grid([u32::MAX, 8], [512, 512]).is_err());
        assert!(Sphere::whole([1 << 17, 1 << 16], [512, 512]).is_err());
        assert!(Sphere::hanging([1, 1], [256, 256]).is_err());
        assert_eq!(
            Sphere::grid([16, 8], [512, 512]).unwrap(),
            Sphere::whole([8192, 4096], [512, 512]).unwrap()
        );
    }

    #[test]
    fn rays_land_on_the_longitude_and_latitude_they_point_at() {
        let sphere = Sphere::whole([8192, 4096], [512, 512]).unwrap();
        assert_eq!(sphere.point([0.0, 0.0, 1.0]), [4095.5, 2047.5]);
        assert_eq!(sphere.point([1.0, 0.0, 0.0]), [6143.5, 2047.5]);
        assert_eq!(sphere.point([0.0, -1.0, 0.0])[1], -0.5);
        let degree = 8192.0 / 360.0;
        let seen =
            |yaw, pitch, [x, y]: [u32; 2]| sphere.point(Perspective::new(Camera { fov: 110.0, yaw, pitch }).ray(x, y));
        let near = |[x, y]: [f64; 2], [ex, ey]: [f64; 2]| (x - ex).abs() < 1.5 && (y - ey).abs() < 1.5;
        assert!(near(seen(90.0, 0.0, [960, 540]), [6143.5, 2047.5]));
        assert!(near(seen(0.0, 30.0, [960, 540]), [4095.5, 2047.5 - 30.0 * degree]));
        assert!(near(seen(0.0, 0.0, [0, 540]), [4095.5 - 55.0 * degree, 2047.5]));
        assert!(near(seen(-120.0, 0.0, [1919, 540]), [4095.5 - 65.0 * degree, 2047.5]));
    }

    #[test]
    fn samples_wrap_around_the_seam_and_stop_at_the_poles() {
        let sphere = Sphere::whole([8192, 4096], [512, 512]).unwrap();
        let behind = sphere.tap([0.0, 0.0, -1.0]);
        let [left, right, ..] = behind.corners.map(Option::unwrap);
        assert_eq!((left.slot % 16, left.x, right.slot % 16, right.x), (15, 511, 0, 0));
        assert_eq!(behind.a, 0.5);
        let top = sphere.tap_at([10.0, -0.5]);
        assert!(
            top.corners
                .iter()
                .flatten()
                .all(|texel| texel.slot < 16 && texel.y == 0)
        );
        let bottom = sphere.tap_at([10.0, 4095.5]);
        assert!(
            bottom
                .corners
                .iter()
                .flatten()
                .all(|texel| texel.slot >= 7 * 16 && texel.y == 511)
        );
    }

    #[test]
    fn spheres_count_partial_tiles_and_hang_short_images_from_the_zenith() {
        let gen3 = Sphere::whole([6656, 3328], [512, 512]).unwrap();
        assert_eq!(gen3.slots(), 13 * 7);
        assert_eq!(gen3.tile(90), Tile { col: 12, row: 6 });
        let yandex = Sphere::hanging([7168, 2478], [256, 256]).unwrap();
        assert_eq!((yandex.height, yandex.slots()), (3584, 28 * 10));
        assert_eq!(
            gen3.texel(6655, 3327),
            Some(Texel {
                slot: 90,
                x: 511,
                y: 255
            })
        );
        assert_eq!(yandex.texel(0, 2478), None);
    }

    #[test]
    fn blends_weigh_corners_by_distance_and_round_to_the_nearest_level() {
        let tap = |a, b| Tap {
            corners: [None; 4],
            a,
            b,
        };
        assert_eq!(tap(0.0, 0.0).blend([7, 100, 200, 40]), 7);
        assert_eq!(tap(0.25, 0.5).blend([0, 100, 200, 40]), 93);
        assert_eq!(tap(0.5, 0.0).blend([0, 1, 0, 1]), 1);
        assert_eq!(tap(0.9, 0.9).blend([255; 4]), 255);
    }
}
