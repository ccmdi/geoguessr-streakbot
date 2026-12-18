use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LinearGradient, Mask, Paint, Path, PathBuilder, Pixmap, Point,
    RadialGradient, Shader, SpreadMode, Stroke, StrokeDash, Transform,
};

/// The pins of a result map, in CSS pixels: a white-ringed disc with a soft shadow, so it lifts off any basemap, its
/// face clipped inside the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pin {
    /// A player with no avatar: a figure on a warm grey ground.
    Guess,
    /// A flag on a black ground, its cloth in the app's accent.
    Answer,
}

const RING: f32 = 2.5;
const INK: [u8; 3] = [0x14, 0x14, 0x13];
const PAPER: [u8; 3] = [0xff, 0xff, 0xff];
const GROUND: [u8; 3] = [0xa2, 0x9e, 0x92];
const SKIN: [u8; 3] = [0xf4, 0xf3, 0xef];
const ACCENT: [u8; 3] = [0x10, 0x98, 0xad];
const SHADOW_ALPHA: f32 = 0.45;
const SHADOW_BLUR: f32 = 5.0;
const SHADOW_DROP: f32 = 1.5;

fn rgb([r, g, b]: [u8; 3]) -> Color {
    Color::from_rgba8(r, g, b, 255)
}

impl Pin {
    fn radius(self) -> f32 {
        match self {
            Pin::Guess => 17.0,
            Pin::Answer => 19.0,
        }
    }

    /// Draws the pin centered on `at`, scaled by `ts` from CSS pixels to the canvas.
    pub fn draw(self, canvas: &mut Pixmap, at: [f32; 2], ts: Transform) {
        let ts = ts.pre_translate(at[0], at[1]);
        let radius = self.radius();
        shadow(canvas, radius, ts);
        fill(canvas, &disc(0.0, 0.0, radius), solid(rgb(PAPER)), ts, None);
        let inner = radius - RING;
        let Some(mut clip) = Mask::new(canvas.width(), canvas.height()) else {
            return;
        };
        clip.fill_path(&disc(0.0, 0.0, inner), FillRule::Winding, true, ts);
        match self {
            Pin::Guess => figure(canvas, inner, ts, &clip),
            Pin::Answer => flag(canvas, inner, ts, &clip),
        }
    }
}

fn figure(canvas: &mut Pixmap, radius: f32, ts: Transform, clip: &Mask) {
    let ground = rect(radius);
    fill(canvas, &ground, solid(rgb(GROUND)), ts, Some(clip));
    let skin = solid(rgb(SKIN));
    fill(
        canvas,
        &disc(0.0, -radius * 0.2, radius * 0.36),
        skin.clone(),
        ts,
        Some(clip),
    );
    let oval = tiny_skia::Rect::from_xywh(-radius * 0.68, radius * 0.3, radius * 1.36, radius * 1.12);
    let body = oval.and_then(PathBuilder::from_oval).expect("a finite oval");
    fill(canvas, &body, skin, ts, Some(clip));
}

/// The cloth and pole are drawn on a 17.75-unit inner radius and scaled to the pin's.
fn flag(canvas: &mut Pixmap, radius: f32, ts: Transform, clip: &Mask) {
    fill(canvas, &rect(radius), solid(rgb(INK)), ts, Some(clip));
    let k = radius / 17.75;
    let ts = ts.pre_scale(k, k).pre_translate(-1.5, 1.0);
    let mut cloth = PathBuilder::new();
    cloth.move_to(-5.5, -10.0);
    cloth.cubic_to(-1.5, -12.5, 2.5, -7.5, 9.0, -9.5);
    cloth.line_to(9.0, 0.0);
    cloth.cubic_to(2.5, 2.0, -1.5, -3.0, -5.5, -0.5);
    cloth.close();
    let sheen = ACCENT.map(|v| v + ((255 - v) as f32 * 0.22).round() as u8);
    let shader = LinearGradient::new(
        Point::from_xy(-5.5, 0.0),
        Point::from_xy(9.0, 0.0),
        vec![GradientStop::new(0.0, rgb(sheen)), GradientStop::new(1.0, rgb(ACCENT))],
        SpreadMode::Pad,
        Transform::identity(),
    )
    .expect("two distinct gradient points");
    fill(canvas, &cloth.finish().expect("a closed cloth"), shader, ts, Some(clip));
    let mut pole = PathBuilder::new();
    pole.move_to(-5.5, 10.0);
    pole.line_to(-5.5, -10.0);
    let stroke = Stroke {
        width: 2.2,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let paint = paint(solid(rgb(PAPER)));
    canvas.stroke_path(&pole.finish().expect("a pole"), &paint, &stroke, ts, Some(clip));
}

/// The dashed guess-to-answer line: 2.5 px wide in near-black, round-capped dashes four widths long and three apart.
pub fn rope(canvas: &mut Pixmap, from: [f32; 2], to: [f32; 2], ts: Transform) {
    const WIDTH: f32 = 2.5;
    let mut line = PathBuilder::new();
    line.move_to(from[0], from[1]);
    line.line_to(to[0], to[1]);
    let Some(line) = line.finish() else { return };
    let stroke = Stroke {
        width: WIDTH,
        line_cap: LineCap::Round,
        dash: StrokeDash::new(vec![3.0 * WIDTH, 4.0 * WIDTH], 0.0),
        ..Stroke::default()
    };
    let paint = paint(solid(Color::from_rgba8(25, 25, 25, 240)));
    canvas.stroke_path(&line, &paint, &stroke, ts, None);
}

/// A canvas `shadowBlur` of 5 below a disc: a Gaussian of sigma 2.5 smeared across its edge, sampled into gradient
/// stops.
fn shadow(canvas: &mut Pixmap, radius: f32, ts: Transform) {
    let sigma = SHADOW_BLUR / 2.0;
    let reach = radius + 3.0 * sigma;
    let stops = (0..=12)
        .map(|step| {
            let distance = radius - 3.0 * sigma + step as f32 * sigma / 2.0;
            let alpha = SHADOW_ALPHA * coverage((radius - distance) / sigma);
            GradientStop::new(
                distance / reach,
                Color::from_rgba(0.0, 0.0, 0.0, alpha).expect("alpha in range"),
            )
        })
        .collect();
    let center = Point::from_xy(0.0, SHADOW_DROP);
    let shader = RadialGradient::new(center, center, reach, stops, SpreadMode::Pad, Transform::identity())
        .expect("a positive radius");
    fill(canvas, &disc(0.0, SHADOW_DROP, reach), shader, ts, None);
}

/// The standard normal distribution function, from Abramowitz and Stegun 7.1.26.
fn coverage(z: f32) -> f32 {
    let x = z.abs() / std::f32::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t * (0.254_829_6 + t * (-0.284_496_7 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = 1.0 - poly * (-x * x).exp();
    0.5 * (1.0 + erf.copysign(z))
}

fn disc(x: f32, y: f32, radius: f32) -> Path {
    PathBuilder::from_circle(x, y, radius).expect("a positive radius")
}

fn rect(radius: f32) -> Path {
    let square = tiny_skia::Rect::from_xywh(-radius, -radius, radius * 2.0, radius * 2.0).expect("a positive radius");
    PathBuilder::from_rect(square)
}

fn solid(color: Color) -> Shader<'static> {
    Shader::SolidColor(color)
}

fn paint(shader: Shader<'_>) -> Paint<'_> {
    Paint {
        shader,
        anti_alias: true,
        ..Paint::default()
    }
}

fn fill(canvas: &mut Pixmap, path: &Path, shader: Shader<'_>, ts: Transform, clip: Option<&Mask>) {
    canvas.fill_path(path, &paint(shader), FillRule::Winding, ts, clip);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_is_the_normal_distribution() {
        assert!((coverage(0.0) - 0.5).abs() < 1e-6);
        assert!((coverage(1.0) - 0.841_344_7).abs() < 1e-5);
        assert!((coverage(-2.0) - 0.022_750_1).abs() < 1e-5);
    }

    #[test]
    fn a_pin_is_a_white_ring_around_its_face() {
        let mut canvas = Pixmap::new(100, 100).unwrap();
        canvas.fill(rgb([0x40, 0x80, 0x40]));
        Pin::Answer.draw(&mut canvas, [25.0, 25.0], Transform::from_scale(2.0, 2.0));
        let at = |x: u32, y: u32| canvas.pixel(x, y).unwrap();
        let ring = at(50, 50 - 36);
        assert_eq!((ring.red(), ring.green(), ring.blue()), (255, 255, 255));
        let ground = at(50 + 20, 50 + 20);
        assert_eq!((ground.red(), ground.green(), ground.blue()), (0x14, 0x14, 0x13));
        let away = at(2, 2);
        assert_eq!((away.red(), away.green(), away.blue()), (0x40, 0x80, 0x40));
    }
}
