use crate::sphere::{Sphere, Tap};

/// The full 1920x1080 frame every view is rendered into.
pub(crate) const FRAME: Window = Window {
    x: 0,
    y: 0,
    width: 1920,
    height: 1080,
};

/// A pinhole camera at the pano's center: horizontal field of view, yaw from the center of the pano's image
/// (positive turns right) and pitch (positive looks up), all in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Camera {
    pub fov: f64,
    pub yaw: f64,
    pub pitch: f64,
}

/// A rectangle of the frame, in frame pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The ray each frame pixel of a camera looks along.
pub(crate) struct Perspective {
    focal: f64,
    rotation: [[f64; 3]; 3],
}

impl Perspective {
    pub fn new(camera: Camera) -> Perspective {
        let focal = 0.5 * f64::from(FRAME.width) / (0.5 * camera.fov.to_radians()).tan();
        let (sy, cy) = camera.yaw.rem_euclid(360.0).to_radians().sin_cos();
        let (sp, cp) = camera.pitch.to_radians().sin_cos();
        let rotation = [[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]];
        Perspective { focal, rotation }
    }

    /// The unit ray frame pixel (`x`, `y`) looks along.
    pub fn ray(&self, x: u32, y: u32) -> [f64; 3] {
        let center = |p: u32, size: u32| (f64::from(p) - f64::from(size - 1) / 2.0) / self.focal;
        let ray = [center(x, FRAME.width), center(y, FRAME.height), 1.0];
        let norm = (ray[0] * ray[0] + ray[1] * ray[1] + 1.0).sqrt();
        self.rotation
            .map(|row| (row[0] * ray[0] + row[1] * ray[1] + row[2] * ray[2]) / norm)
    }

    /// The samples of one window row, left to right.
    pub fn taps<'a>(&'a self, window: Window, row: u32, sphere: &'a Sphere) -> impl Iterator<Item = Tap> + 'a {
        (window.x..window.x + window.width).map(move |x| sphere.tap(self.ray(x, window.y + row)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_yaw_turn_moves_only_longitude() {
        let camera = |yaw| {
            Perspective::new(Camera {
                fov: 110.0,
                yaw,
                pitch: 7.0,
            })
        };
        let (base, turned) = (camera(10.0), camera(55.0));
        for (x, y) in [(0, 0), (1919, 0), (960, 540), (17, 1079)] {
            assert_eq!(base.ray(x, y)[1], turned.ray(x, y)[1]);
        }
    }

    #[test]
    fn rays_are_unit_and_the_center_looks_ahead() {
        let ray = Perspective::new(Camera {
            fov: 110.0,
            yaw: 0.0,
            pitch: 0.0,
        })
        .ray(0, 0);
        assert!((ray.iter().map(|c| c * c).sum::<f64>() - 1.0).abs() < 1e-12);
        let center = Perspective::new(Camera {
            fov: 90.0,
            yaw: 90.0,
            pitch: 0.0,
        })
        .ray(960, 540);
        assert!(center[0] > 0.999, "{center:?}");
    }
}
