use std::sync::LazyLock;

use ab_glyph::{Font, FontRef, GlyphId, PxScale, point};
use rustybuzz::ttf_parser::Tag;
use rustybuzz::{Feature, UnicodeBuffer};
use tiny_skia::Pixmap;
use unicode_normalization::UnicodeNormalization;

/// One bundled font, read once for shaping and once for outlines.
struct Typeface {
    shaper: rustybuzz::Face<'static>,
    outlines: FontRef<'static>,
    em: f32,
}

impl Typeface {
    fn new(bytes: &'static [u8]) -> Typeface {
        let shaper = rustybuzz::Face::from_slice(bytes, 0).expect("the bundled font parses");
        let outlines = FontRef::try_from_slice(bytes).expect("the bundled font parses");
        let em = outlines.units_per_em().expect("the bundled font has an em");
        Typeface { shaper, outlines, em }
    }

    fn covers(&self, c: char) -> bool {
        self.shaper.glyph_index(c).is_some()
    }
}

static FACES: LazyLock<[Typeface; 8]> = LazyLock::new(|| {
    [
        include_bytes!("../assets/Inter-Regular.ttf").as_slice(),
        include_bytes!("../assets/Inter-Medium.ttf"),
        include_bytes!("../assets/Inter-SemiBold.ttf"),
        include_bytes!("../assets/InterDisplay-SemiBold.ttf"),
        include_bytes!("../assets/InterDisplay-Bold.ttf"),
        crate::SANS,
        crate::SANS_BOLD,
        include_bytes!("../assets/NotoSansSC-Common.ttf"),
    ]
    .map(Typeface::new)
});

/// A weight of Inter, the Display cuts for large sizes; DejaVu Sans and Noto Sans SC fill in what Inter lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    Regular,
    Medium,
    SemiBold,
    Display,
    DisplayBold,
}

impl Weight {
    /// The faces tried in turn for each character, by index into `FACES`.
    fn chain(self) -> [usize; 3] {
        match self {
            Weight::Regular => [0, 5, 7],
            Weight::Medium => [1, 5, 7],
            Weight::SemiBold => [2, 6, 7],
            Weight::Display => [3, 6, 7],
            Weight::DisplayBold => [4, 6, 7],
        }
    }

    fn face_for(self, c: char) -> Option<usize> {
        self.chain().into_iter().find(|&face| FACES[face].covers(c))
    }
}

/// Type set in one weight at one em size, with `tracking` pixels between letters, figures of one width when
/// `tabular`, uppercase with case-fitted punctuation when `caps`, and its color as straight RGBA.
#[derive(Clone, Copy, Debug)]
pub struct TextStyle {
    pub weight: Weight,
    pub size: f32,
    pub tracking: f32,
    pub tabular: bool,
    pub caps: bool,
    pub color: [u8; 4],
}

/// A glyph placed on a line: its face, id, and pen offset from the line's start.
struct Placed {
    face: usize,
    id: u16,
    at: [f32; 2],
}

/// Text shaped into glyphs, and how far its pen travels.
struct Line {
    glyphs: Vec<Placed>,
    width: f32,
}

impl TextStyle {
    pub const fn new(weight: Weight, size: f32, color: [u8; 4]) -> TextStyle {
        TextStyle {
            weight,
            size,
            tracking: 0.0,
            tabular: false,
            caps: false,
            color,
        }
    }

    pub const fn tracked(self, tracking: f32) -> TextStyle {
        TextStyle { tracking, ..self }
    }

    pub const fn tabular(self) -> TextStyle {
        TextStyle { tabular: true, ..self }
    }

    pub const fn caps(self) -> TextStyle {
        TextStyle { caps: true, ..self }
    }

    pub const fn colored(self, color: [u8; 4]) -> TextStyle {
        TextStyle { color, ..self }
    }

    pub const fn sized(self, size: f32) -> TextStyle {
        TextStyle { size, ..self }
    }

    /// `text` as these faces can draw it: a character none has is replaced by its compatibility form (𝓐 as A) or
    /// left out, and the spaces that leaves are closed up.
    fn printable(&self, text: &str) -> String {
        let text = match self.caps {
            true => text.to_uppercase(),
            false => text.to_owned(),
        };
        let drawable = |c: char| c.is_whitespace() || self.weight.face_for(c).is_some();
        let kept: String = text
            .chars()
            .flat_map(|c| match drawable(c) {
                true => vec![c],
                false => c.nfkc().filter(|&c| drawable(c)).collect(),
            })
            .collect();
        kept.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn features(&self) -> Vec<Feature> {
        [(self.tabular, b"tnum"), (self.caps, b"case")]
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, tag)| Feature::new(Tag::from_bytes(tag), 1, ..))
            .collect()
    }

    /// Printable text split into runs of one face each, a space keeping the face before it.
    fn runs(&self, text: &str) -> Vec<(usize, String)> {
        let mut runs: Vec<(usize, String)> = Vec::new();
        for c in text.chars() {
            let face = match (c.is_whitespace(), runs.last()) {
                (true, Some(&(face, _))) => Some(face),
                _ => self.weight.face_for(c),
            };
            match (face, runs.last_mut()) {
                (Some(face), Some((last, run))) if *last == face => run.push(c),
                (Some(face), _) => runs.push((face, c.to_string())),
                (None, _) => {}
            }
        }
        runs
    }

    fn set(&self, text: &str) -> Line {
        let features = self.features();
        let mut pen = 0.0;
        let mut glyphs = Vec::new();
        for (face, run) in self.runs(&self.printable(text)) {
            let typeface = &FACES[face];
            let scale = self.size / typeface.em;
            let mut buffer = UnicodeBuffer::new();
            buffer.push_str(&run);
            let shaped = rustybuzz::shape(&typeface.shaper, &features, buffer);
            for (info, position) in shaped.glyph_infos().iter().zip(shaped.glyph_positions()) {
                if !glyphs.is_empty() && position.x_advance != 0 {
                    pen += self.tracking;
                }
                glyphs.push(Placed {
                    face,
                    id: info.glyph_id as u16,
                    at: [
                        pen + position.x_offset as f32 * scale,
                        -position.y_offset as f32 * scale,
                    ],
                });
                pen += position.x_advance as f32 * scale;
            }
        }
        Line { glyphs, width: pen }
    }

    pub fn width(&self, text: &str) -> f32 {
        self.set(text).width
    }

    /// `text` cut short with an ellipsis to fit `room` pixels.
    pub fn fit(&self, text: &str, room: f32) -> String {
        let text = self.printable(text);
        if self.width(&text) <= room {
            return text;
        }
        let mut chars: Vec<char> = text.chars().collect();
        while !chars.is_empty() {
            chars.pop();
            let cut = format!("{}…", chars.iter().collect::<String>().trim_end());
            if self.width(&cut) <= room {
                return cut;
            }
        }
        String::new()
    }

    /// Draws `text` with its baseline starting at `[x, y]` on an opaque canvas; answers where the pen stops.
    pub fn draw(&self, canvas: &mut Pixmap, text: &str, [x, y]: [f32; 2]) -> f32 {
        let line = self.set(text);
        let [r, g, b, a] = self.color;
        let (stride, height) = (canvas.width() as i32, canvas.height() as i32);
        let data = canvas.data_mut();
        for Placed { face, id, at: [dx, dy] } in line.glyphs {
            let font = &FACES[face].outlines;
            let scale = PxScale::from(self.size * font.height_unscaled() / FACES[face].em);
            let glyph = GlyphId(id).with_scale_and_position(scale, point(x + dx, y + dy));
            let Some(outline) = font.outline_glyph(glyph) else {
                continue;
            };
            let bounds = outline.px_bounds();
            outline.draw(|gx, gy, coverage| {
                let (px, py) = (bounds.min.x as i32 + gx as i32, bounds.min.y as i32 + gy as i32);
                if !(0..stride).contains(&px) || !(0..height).contains(&py) {
                    return;
                }
                let alpha = coverage.clamp(0.0, 1.0) * f32::from(a) / 255.0;
                let at = ((py * stride + px) * 4) as usize;
                for (channel, ink) in data[at..at + 3].iter_mut().zip([r, g, b]) {
                    *channel = (f32::from(ink) * alpha + f32::from(*channel) * (1.0 - alpha)).round() as u8;
                }
            });
        }
        x + line.width
    }

    /// Draws `text` ending at `x`.
    pub fn draw_right(&self, canvas: &mut Pixmap, text: &str, [x, y]: [f32; 2]) {
        self.draw(canvas, text, [x - self.width(text), y]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHITE: [u8; 4] = [255, 255, 255, 255];

    #[test]
    fn widths_grow_with_tracking_and_size() {
        let plain = TextStyle::new(Weight::Regular, 20.0, WHITE);
        let wide = plain.tracked(2.0);
        assert!((wide.width("abcd") - plain.width("abcd") - 6.0).abs() < 1e-3);
        assert!(plain.sized(40.0).width("abcd") > plain.width("abcd") * 1.9);
        assert_eq!(plain.width(""), 0.0);
    }

    #[test]
    fn tabular_figures_share_one_width() {
        let figures = TextStyle::new(Weight::Display, 40.0, WHITE).tabular();
        assert!((figures.width("1111") - figures.width("8888")).abs() < 1e-3);
        let proportional = TextStyle::new(Weight::Display, 40.0, WHITE);
        assert!(proportional.width("1111") < proportional.width("8888"));
    }

    #[test]
    fn long_text_is_cut_with_an_ellipsis() {
        let type_ = TextStyle::new(Weight::SemiBold, 20.0, WHITE);
        let fitted = type_.fit("Мария Константиновна Длинноимённая", 160.0);
        assert!(fitted.ends_with('…') && type_.width(&fitted) <= 160.0);
        assert_eq!(type_.fit("Ann", 160.0), "Ann");
    }

    #[test]
    fn every_script_a_name_may_use_is_drawn_or_dropped_cleanly() {
        let type_ = TextStyle::new(Weight::Regular, 20.0, WHITE);
        assert_eq!(
            type_.printable("Алёна Ελένη Łukasz 小明 ★"),
            "Алёна Ελένη Łukasz 小明 ★"
        );
        assert_eq!(type_.printable("𝓐𝓵𝓮𝓷𝓪"), "Alena");
        assert_eq!(type_.printable("🦊 Gus 🦊🦊"), "Gus");
        assert_eq!(type_.runs("Gus 小明").len(), 2);
        assert!(type_.width("小明") > 0.0);
    }

    #[test]
    fn caps_set_text_in_uppercase() {
        let caps = TextStyle::new(Weight::SemiBold, 14.0, WHITE).caps();
        assert_eq!(caps.printable("Best games · nm"), "BEST GAMES · NM");
    }

    #[test]
    fn drawing_inks_the_canvas() {
        let mut canvas = Pixmap::new(80, 40).unwrap();
        canvas.fill(tiny_skia::Color::BLACK);
        let end = TextStyle::new(Weight::SemiBold, 24.0, WHITE).draw(&mut canvas, "Hi", [4.0, 30.0]);
        assert!(end > 20.0);
        assert!(canvas.data().chunks(4).any(|pixel| pixel[0] > 200));
    }
}
