use std::f64::consts::PI;

use streakbot_core::Coord;

use super::tile::{SIZE, TileXY};

/// Web Mercator stops short of the poles here, where the projection squares the world.
const MAX_LAT: f64 = 85.051_128_779_806_59;

/// A coordinate on the Web Mercator square, `0..1` from the antimeridian east and from the top down.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Unit {
    x: f64,
    y: f64,
}

impl From<&Coord> for Unit {
    fn from(coord: &Coord) -> Unit {
        let lat = coord.lat.clamp(-MAX_LAT, MAX_LAT).to_radians();
        Unit {
            x: (coord.lng + 180.0) / 360.0,
            y: 0.5 - (PI / 4.0 + lat / 2.0).tan().ln() / (2.0 * PI),
        }
    }
}

/// An image's view of the map in CSS pixels: its size, the zoom it is drawn at, and the world pixel at its top-left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub zoom: u8,
    origin: [i64; 2],
}

impl Frame {
    /// Where the camera rests when only the answer is shown.
    const ALONE: u8 = 10;
    const MAX_ZOOM: u8 = 18;

    /// `fitBounds` of both points with `padding` on every side, at the deepest whole zoom that holds them, the long
    /// way round never taken; with no guess, the answer alone at zoom 10.
    pub fn around(answer: &Coord, guess: Option<&Coord>, [width, height]: [u32; 2], padding: u32) -> Frame {
        let answer = Unit::from(answer);
        let (center, zoom) = match guess.map(Unit::from) {
            None => (answer, Frame::ALONE),
            Some(guess) => {
                let east = (guess.x - answer.x) - (guess.x - answer.x).round();
                let south = guess.y - answer.y;
                let room = |extent: u32| f64::from(extent.saturating_sub(2 * padding).max(1));
                let zoom = (0..=Frame::MAX_ZOOM)
                    .rev()
                    .find(|&zoom| {
                        let world = world(zoom);
                        east.abs() * world <= room(width) && south.abs() * world <= room(height)
                    })
                    .unwrap_or(0);
                let center = Unit {
                    x: answer.x + east / 2.0,
                    y: answer.y + south / 2.0,
                };
                (center, zoom)
            }
        };
        let world = world(zoom);
        let origin = [
            (center.x * world - f64::from(width) / 2.0).round() as i64,
            (center.y * world - f64::from(height) / 2.0).round() as i64,
        ];
        Frame {
            width,
            height,
            zoom,
            origin,
        }
    }

    /// Where `coord` lands in the image, in CSS pixels, taking whichever copy of the world lies nearest its middle.
    pub fn pixel(&self, coord: &Coord) -> [f64; 2] {
        let world = world(self.zoom);
        let unit = Unit::from(coord);
        let x = unit.x * world - self.origin[0] as f64;
        let x = x - world * ((x - f64::from(self.width) / 2.0) / world).round();
        [x, unit.y * world - self.origin[1] as f64]
    }

    /// Every tile the image shows, with the CSS pixel its top-left corner lands on.
    pub fn tiles(&self) -> impl Iterator<Item = (TileXY, [i64; 2])> + '_ {
        let size = i64::from(SIZE);
        let span =
            move |start: i64, extent: u32| start.div_euclid(size)..=(start + i64::from(extent) - 1).div_euclid(size);
        let rows = span(self.origin[1], self.height).filter(move |row| (0..1 << self.zoom).contains(row));
        rows.flat_map(move |y| {
            span(self.origin[0], self.width).map(move |x| {
                let tile = TileXY { zoom: self.zoom, x, y };
                (tile, [x * size - self.origin[0], y * size - self.origin[1]])
            })
        })
    }
}

/// The world's width in CSS pixels at `zoom`.
fn world(zoom: u8) -> f64 {
    f64::from(SIZE) * f64::from(1_u32 << zoom)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: [u32; 2] = [640, 400];

    fn inside(frame: &Frame, coord: &Coord, padding: f64) -> bool {
        let [x, y] = frame.pixel(coord);
        (padding - 0.5..=f64::from(frame.width) - padding + 0.5).contains(&x)
            && (padding - 0.5..=f64::from(frame.height) - padding + 0.5).contains(&y)
    }

    #[test]
    fn mercator_puts_the_origin_in_the_middle_and_squares_the_world() {
        assert_eq!(Unit::from(&Coord::new(0.0, 0.0)), Unit { x: 0.5, y: 0.5 });
        let corner = Unit::from(&Coord::new(MAX_LAT, -180.0));
        assert!(corner.x.abs() < 1e-12 && corner.y.abs() < 1e-9);
        assert_eq!(
            Unit::from(&Coord::new(90.0, 0.0)),
            Unit::from(&Coord::new(MAX_LAT, 0.0))
        );
    }

    #[test]
    fn both_pins_fit_inside_the_padding_at_the_deepest_zoom_that_holds_them() {
        let (moscow, tver) = (Coord::new(55.7558, 37.6173), Coord::new(56.8587, 35.9176));
        let frame = Frame::around(&moscow, Some(&tver), SIZE, 60);
        assert!(inside(&frame, &moscow, 60.0) && inside(&frame, &tver, 60.0));
        let deeper = Frame {
            zoom: frame.zoom + 1,
            ..frame
        };
        let [a, b] = [deeper.pixel(&moscow), deeper.pixel(&tver)];
        assert!((a[0] - b[0]).abs() > 520.0 || (a[1] - b[1]).abs() > 280.0);
        assert_eq!(frame.zoom, 7);
    }

    #[test]
    fn the_pair_is_centered() {
        let (a, b) = (Coord::new(10.0, 20.0), Coord::new(-10.0, 40.0));
        let frame = Frame::around(&a, Some(&b), SIZE, 60);
        let [pa, pb] = [frame.pixel(&a), frame.pixel(&b)];
        assert!(((pa[0] + pb[0]) / 2.0 - 320.0).abs() <= 1.0);
        assert!(((pa[1] + pb[1]) / 2.0 - 200.0).abs() <= 1.0);
    }

    #[test]
    fn a_pair_across_the_antimeridian_is_framed_the_short_way() {
        let (chukotka, alaska) = (Coord::new(65.0, 178.0), Coord::new(64.0, -170.0));
        let frame = Frame::around(&chukotka, Some(&alaska), SIZE, 60);
        assert!(inside(&frame, &chukotka, 60.0) && inside(&frame, &alaska, 60.0));
        assert!(frame.zoom >= 4);
        let columns: Vec<i64> = frame.tiles().map(|(tile, _)| tile.x).collect();
        assert!(columns.iter().any(|&x| x < 0 || x >= 1 << frame.zoom));
    }

    #[test]
    fn the_answer_alone_sits_in_the_middle_at_zoom_ten() {
        let answer = Coord::new(55.7558, 37.6173);
        let frame = Frame::around(&answer, None, SIZE, 60);
        assert_eq!(frame.zoom, 10);
        let [x, y] = frame.pixel(&answer);
        assert!((x - 320.0).abs() <= 0.5 && (y - 200.0).abs() <= 0.5);
    }

    #[test]
    fn the_same_spot_caps_the_zoom() {
        let spot = Coord::new(55.7558, 37.6173);
        assert_eq!(Frame::around(&spot, Some(&spot), SIZE, 60).zoom, Frame::MAX_ZOOM);
    }

    #[test]
    fn tiles_cover_the_image_and_skip_rows_off_the_world() {
        let frame = Frame::around(&Coord::new(55.0, 37.0), Some(&Coord::new(56.0, 38.0)), SIZE, 60);
        let tiles: Vec<_> = frame.tiles().collect();
        let size = i64::from(super::SIZE);
        assert!(
            tiles
                .iter()
                .all(|(_, [x, y])| *x > -size && *x < 640 && *y > -size && *y < 400)
        );
        let covered: i64 = tiles.len() as i64 * size * size;
        assert!(covered >= 640 * 400);
        let world = Frame::around(&Coord::new(80.0, 0.0), Some(&Coord::new(-80.0, 170.0)), SIZE, 60);
        assert_eq!(world.zoom, 0);
        assert!(world.tiles().all(|(tile, _)| tile.y == 0));
    }
}
