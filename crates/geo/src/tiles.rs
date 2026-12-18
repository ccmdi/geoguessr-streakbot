use std::ops::BitOr;

use bytes::Bytes;
use image::RgbImage;
use rayon::prelude::*;

use crate::Result;
use crate::projection::{Camera, Perspective, Window};
use crate::sphere::{Sphere, Tap, Texel};

/// The tiles of a pano a render reads, by slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Footprint(Vec<bool>);

impl Footprint {
    fn empty(sphere: &Sphere) -> Footprint {
        Footprint(vec![false; sphere.slots()])
    }

    /// Every tile a camera's `window` samples, including all bilinear neighbors of every pixel.
    pub fn seen(sphere: &Sphere, camera: Camera, window: Window) -> Footprint {
        let perspective = Perspective::new(camera);
        (0..window.height)
            .into_par_iter()
            .fold(
                || Footprint::empty(sphere),
                |mut footprint, row| {
                    for tap in perspective.taps(window, row, sphere) {
                        for texel in tap.corners.iter().flatten() {
                            footprint.0[texel.slot] = true;
                        }
                    }
                    footprint
                },
            )
            .reduce(|| Footprint::empty(sphere), BitOr::bitor)
    }

    pub fn slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.0
            .iter()
            .enumerate()
            .filter(|(_, marked)| **marked)
            .map(|(slot, _)| slot)
    }
}

impl BitOr for Footprint {
    type Output = Footprint;

    fn bitor(mut self, other: Footprint) -> Footprint {
        self.0
            .iter_mut()
            .zip(other.0)
            .for_each(|(mine, theirs)| *mine |= theirs);
        self
    }
}

/// The decoded tiles of one pano, read through their sphere without ever stitching them.
/// Pixels of tiles that never arrived, and anything below the image, are black.
pub(crate) struct Mosaic {
    sphere: Sphere,
    tiles: Vec<Option<RgbImage>>,
}

impl Mosaic {
    pub fn decode(sphere: Sphere, fetched: Vec<(usize, Bytes)>, decode: fn(&[u8]) -> Result<RgbImage>) -> Mosaic {
        let mut tiles = vec![None; sphere.slots()];
        let decoded: Vec<(usize, Option<RgbImage>)> = fetched
            .into_par_iter()
            .map(|(slot, bytes)| {
                let tile = decode(&bytes)
                    .inspect_err(|error| tracing::warn!("Undecodable tile {:?}: {error}", sphere.tile(slot)))
                    .ok();
                (slot, tile)
            })
            .collect();
        for (slot, tile) in decoded {
            tiles[slot] = tile;
        }
        Mosaic { sphere, tiles }
    }

    fn pixel(&self, Texel { slot, x, y }: Texel) -> Option<[u8; 3]> {
        let tile = self.tiles[slot].as_ref()?;
        (x < tile.width() && y < tile.height()).then(|| tile.get_pixel(x, y).0)
    }

    fn sample(&self, tap: &Tap) -> [u8; 3] {
        let corners = tap
            .corners
            .map(|texel| texel.and_then(|texel| self.pixel(texel)).unwrap_or_default());
        std::array::from_fn(|channel| tap.blend(corners.map(|pixel| pixel[channel])))
    }

    /// The camera's view of `window`, one bilinear sample per pixel.
    pub fn render(&self, camera: Camera, window: Window) -> RgbImage {
        let perspective = Perspective::new(camera);
        let mut image = RgbImage::new(window.width, window.height);
        image
            .par_chunks_mut(3 * window.width as usize)
            .enumerate()
            .for_each(|(row, line)| {
                for (pixel, tap) in line
                    .chunks_exact_mut(3)
                    .zip(perspective.taps(window, row as u32, &self.sphere))
                {
                    pixel.copy_from_slice(&self.sample(&tap));
                }
            });
        image
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::FRAME;
    use crate::sphere::Sphere;

    #[test]
    fn a_still_reads_a_fraction_of_the_tiles() {
        let sphere = Sphere::whole([8192, 4096], [512, 512]).unwrap();
        let camera = |yaw| Camera {
            fov: 110.0,
            yaw,
            pitch: 0.0,
        };
        let still = Footprint::seen(&sphere, camera(0.0), FRAME);
        assert!(still.slots().count() < 64, "{}", still.slots().count());
        let spin = (0..8)
            .map(|turn| Footprint::seen(&sphere, camera(45.0 * f64::from(turn)), FRAME))
            .reduce(BitOr::bitor)
            .unwrap();
        assert_eq!(spin.clone() | still.clone(), spin);
    }

    /// `image` cut into `cell`-sized tiles of a whole sphere, as if fetched whole.
    fn mosaic(image: &RgbImage, cell: u32) -> Mosaic {
        let sphere = Sphere::whole([image.width(), image.height()], [cell; 2]).unwrap();
        let tiles = (0..sphere.slots())
            .map(|slot| {
                let tile = sphere.tile(slot);
                let (x, y) = (tile.col * cell, tile.row * cell);
                let (width, height) = (cell.min(image.width() - x), cell.min(image.height() - y));
                Some(image::imageops::crop_imm(image, x, y, width, height).to_image())
            })
            .collect();
        Mosaic { sphere, tiles }
    }

    fn pattern(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x * 2) as u8, (y * 4) as u8, ((x * y) % 256) as u8])
        })
    }

    #[test]
    fn a_pixel_center_reads_its_pixel_and_the_seam_blends_the_edge_columns() {
        let source = pattern(97, 53);
        let mosaic = mosaic(&source, 32);
        for (x, y, pixel) in source.enumerate_pixels() {
            let tap = mosaic.sphere.tap_at([f64::from(x), f64::from(y)]);
            assert_eq!(mosaic.sample(&tap), pixel.0, "({x}, {y})");
        }
        let seam = mosaic.sample(&mosaic.sphere.tap_at([96.5, 10.0]));
        let (last, first) = (source.get_pixel(96, 10), source.get_pixel(0, 10));
        let mean = |c: usize| (u16::from(last[c]) + u16::from(first[c])).div_ceil(2) as u8;
        assert_eq!(seam, [mean(0), mean(1), mean(2)]);
    }

    #[test]
    fn a_view_shows_the_part_of_the_pano_it_faces() {
        let source = RgbImage::from_fn(1024, 512, |x, y| image::Rgb([(x / 4) as u8, (y / 2) as u8, 0]));
        let mosaic = mosaic(&source, 256);
        let center = Window {
            x: 960,
            y: 540,
            width: 1,
            height: 1,
        };
        let seen = |yaw, pitch| {
            let pixel = mosaic.render(Camera { fov: 110.0, yaw, pitch }, center);
            let [red, green, _] = pixel.get_pixel(0, 0).0;
            [red, green]
        };
        let near = |[red, green]: [u8; 2], [x, y]: [u32; 2]| {
            red.abs_diff(source.get_pixel(x, y)[0]) <= 1 && green.abs_diff(source.get_pixel(x, y)[1]) <= 1
        };
        assert!(near(seen(0.0, 0.0), [512, 256]));
        assert!(near(seen(90.0, 0.0), [768, 256]));
        assert!(near(seen(-45.0, 0.0), [384, 256]));
        assert!(near(seen(0.0, 45.0), [512, 128]));
        assert!(near(seen(0.0, -60.0), [512, 426]));
    }

    #[test]
    fn a_view_behind_the_image_center_reads_both_edges_of_the_seam() {
        let sphere = Sphere::whole([8192, 4096], [512, 512]).unwrap();
        let behind = Camera {
            fov: 110.0,
            yaw: 180.0,
            pitch: 0.0,
        };
        let columns: Vec<u32> = Footprint::seen(&sphere, behind, FRAME)
            .slots()
            .map(|slot| sphere.tile(slot).col)
            .collect();
        assert!(columns.contains(&0) && columns.contains(&15));
        assert!(!columns.contains(&8));
    }

    #[test]
    fn missing_tiles_and_unimaged_pixels_are_black() {
        let sphere = Sphere {
            size: [4, 2],
            tile: [2, 2],
            height: 3,
        };
        let tile = RgbImage::from_pixel(2, 2, image::Rgb([9, 8, 7]));
        let mosaic = Mosaic {
            sphere,
            tiles: vec![Some(tile), None],
        };
        let texel = |slot, x, y| Texel { slot, x, y };
        assert_eq!(mosaic.pixel(texel(0, 1, 1)), Some([9, 8, 7]));
        assert_eq!(mosaic.pixel(texel(1, 0, 0)), None);
        assert_eq!(mosaic.sample(&sphere.tap_at([0.0, 2.0])), [0, 0, 0]);
    }
}
