use std::ops::BitOr;

use image::RgbImage;
use image::imageops::{self, FilterType};
use streakbot_core::View;

use crate::compass::COMPASS;
use crate::encode::Animation;
use crate::imagery::Look;
use crate::projection::{Camera, FRAME, Window};
use crate::sphere::Sphere;
use crate::tiles::{Footprint, Mosaic};
use crate::{Jpeg, Pano, Result, Webp};

const FOV: f64 = 110.0;
const ANTENNA_FOV: f64 = 25.0;
const STILL_QUALITY: u8 = 95;
const SPIN_FRAMES: u32 = 8;

/// One render of a pano: the tiles it reads, and what it makes of them.
pub(super) trait Shot: Send + 'static {
    type Output: Send + 'static;

    fn footprint(&self, sphere: &Sphere) -> Footprint;

    fn develop(self, mosaic: Mosaic) -> Result<Self::Output>;
}

/// A camera on a pano and the compass heading drawn over what it sees, both read from one look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Aim {
    camera: Camera,
    compass: f64,
}

impl Aim {
    /// The round's still: wherever the pano's provider says a round of it faces.
    pub fn of(pano: &Pano, view: &View) -> Aim {
        Aim::at(pano, pano.look(view), FOV)
    }

    fn at(pano: &Pano, look: Look, fov: f64) -> Aim {
        Aim {
            camera: Camera {
                fov,
                yaw: look.heading - pano.heading(),
                pitch: look.pitch,
            },
            compass: look.heading,
        }
    }

    fn turned(self, degrees: f64) -> Aim {
        Aim {
            camera: Camera {
                yaw: self.camera.yaw + degrees,
                ..self.camera
            },
            compass: self.compass + degrees,
        }
    }

    fn turns(self) -> impl Iterator<Item = Aim> {
        let step = 360.0 / f64::from(SPIN_FRAMES);
        (0..SPIN_FRAMES).map(move |turn| self.turned(step * f64::from(turn)))
    }

    fn frame(self, mosaic: &Mosaic) -> RgbImage {
        let mut frame = mosaic.render(self.camera, FRAME);
        COMPASS.overlay(&mut frame, self.compass);
        frame
    }
}

pub(super) struct Still(pub Aim);

impl Shot for Still {
    type Output = Jpeg;

    fn footprint(&self, sphere: &Sphere) -> Footprint {
        Footprint::seen(sphere, self.0.camera, FRAME)
    }

    fn develop(self, mosaic: Mosaic) -> Result<Jpeg> {
        let frame = self.0.frame(&mosaic);
        drop(mosaic);
        Jpeg::encode(&frame, STILL_QUALITY)
    }
}

pub(super) struct Spin(pub Aim);

impl Shot for Spin {
    type Output = Webp;

    fn footprint(&self, sphere: &Sphere) -> Footprint {
        self.0
            .turns()
            .map(|aim| Still(aim).footprint(sphere))
            .reduce(BitOr::bitor)
            .expect("a spin has frames")
    }

    fn develop(self, mosaic: Mosaic) -> Result<Webp> {
        let [width, height] = Animation::SIZE;
        let frames: Vec<RgbImage> = self
            .0
            .turns()
            .map(|aim| imageops::resize(&aim.frame(&mosaic), width, height, FilterType::Triangle))
            .collect();
        drop(mosaic);
        let mut animation = Animation::new()?;
        for frame in &frames {
            animation.push(frame)?;
        }
        animation.finish()
    }
}

/// A narrow look at the car's roof antenna, cropped to the center fifth of the frame.
pub(super) struct Antenna(Camera);

impl Antenna {
    const WINDOW: Window = Window {
        x: FRAME.width * 2 / 5,
        width: FRAME.width / 5,
        ..FRAME
    };

    pub fn of(pano: &Pano) -> Option<Antenna> {
        let look = pano.antenna()?;
        Some(Antenna(Aim::at(pano, look, ANTENNA_FOV).camera))
    }
}

impl Shot for Antenna {
    type Output = Jpeg;

    fn footprint(&self, sphere: &Sphere) -> Footprint {
        Footprint::seen(sphere, self.0, Antenna::WINDOW)
    }

    fn develop(self, mosaic: Mosaic) -> Result<Jpeg> {
        let crop = mosaic.render(self.0, Antenna::WINDOW);
        drop(mosaic);
        Jpeg::encode(&crop, STILL_QUALITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pano(json: serde_json::Value) -> Pano {
        serde_json::from_value(json).unwrap()
    }

    fn view(heading: f64, pitch: f64) -> View {
        View {
            heading,
            pitch,
            zoom: 0.0,
        }
    }

    #[test]
    fn the_round_view_turns_from_the_image_center_and_the_compass_shows_it() {
        let google = pano(serde_json::json!({"provider": "google", "id": "x", "size": [8192, 4096], "heading": 100.0}));
        let aim = Aim::of(&google, &view(90.0, -2.0));
        assert_eq!(
            aim,
            Aim {
                camera: Camera {
                    fov: 110.0,
                    yaw: -10.0,
                    pitch: -2.0
                },
                compass: 90.0
            }
        );
        let turns: Vec<Aim> = aim.turns().collect();
        assert_eq!((turns.len(), turns[1].camera.yaw, turns[1].compass), (8, 35.0, 135.0));
    }

    #[test]
    fn the_antenna_window_is_the_center_fifth() {
        let gen3 = pano(serde_json::json!({"provider": "google", "id": "x", "size": [6656, 3328], "heading": 100.0}));
        assert_eq!(Antenna::of(&gen3).unwrap().0.yaw, 180.0);
        assert_eq!(
            Antenna::WINDOW,
            Window {
                x: 768,
                y: 0,
                width: 384,
                height: 1080
            }
        );
    }
}
