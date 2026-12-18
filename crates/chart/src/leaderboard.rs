use std::path::PathBuf;

use chrono::DateTime;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::imageops;
use image::{ImageEncoder, RgbImage};
use streakbot_core::{Format, Thousands};
use tiny_skia::{
    Color, FillRule, FilterQuality, Paint, Path, PathBuilder, Pattern, Pixmap, Shader, SpreadMode, Transform,
};

use crate::ChartError;
use crate::avatar::Avatar;
use crate::oklab::Oklab;
use crate::text_style::{TextStyle, Weight};

/// A leaderboard as one picture: the board, what it ranks, its top runs best first, and the board's backdrop picture.
#[derive(Clone, Debug, PartialEq)]
pub struct LeaderboardImage {
    pub board: String,
    pub heading: String,
    pub format: Format,
    pub entries: Vec<LeaderboardEntry>,
    pub backdrop: Option<PathBuf>,
}

/// One ranked run: its number, when it started (unix seconds), and who played it.
#[derive(Clone, Debug, PartialEq)]
pub struct LeaderboardEntry {
    pub number: i64,
    pub started: i64,
    pub players: Vec<Player>,
}

/// A player of a run: who they are and the rounds they counted in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Player {
    pub person: Person,
    pub rounds: i64,
}

/// A player as Discord shows them: their display name, and their avatar when it could be had.
#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    pub name: String,
    pub avatar: Option<Avatar>,
}

/// Inter's capital height, in ems.
const CAP: f32 = 0.73;

const WIDTH: u32 = 1200;
const SIDE: f32 = 64.0;
const RIGHT: f32 = WIDTH as f32 - SIDE;
const KICKER_AT: f32 = 86.0;
const TITLE_AT: f32 = 156.0;
const CAPTION_AT: f32 = 244.0;
const LEAD_AT: f32 = CAPTION_AT + 24.0 + LEAD.size * CAP;
const TABLE_AT: f32 = LEAD_AT + 64.0;
const TABLE_HEAD: f32 = 50.0;
const ROW: f32 = 84.0;
const ROW_BASELINE: f32 = 58.0;
const FOOT: f32 = 56.0;
const GLOW: u32 = 320;

const GROUND: [u8; 4] = [0x0f, 0x10, 0x13, 255];
const INK: [u8; 4] = [0xf3, 0xf4, 0xf6, 255];
const MUTED: [u8; 4] = [0x9a, 0x9f, 0xa8, 255];
const FAINT: [u8; 4] = [0x63, 0x68, 0x71, 255];
const RULE: [u8; 4] = [255, 255, 255, 0x16];
const NEUTRAL: [u8; 4] = [0xd4, 0xd8, 0xde, 255];
const SOFT: [u8; 4] = [0xc4, 0xc8, 0xcf, 255];
const BLANK: [u8; 4] = [0x2c, 0x2f, 0x36, 255];
const MORE: [u8; 4] = [0x1d, 0x1f, 0x24, 255];

const KICKER: TextStyle = TextStyle::new(Weight::SemiBold, 18.0, INK).tracked(2.6).caps();
const TITLE: TextStyle = TextStyle::new(Weight::DisplayBold, 64.0, INK).tracked(-1.2);
const LABEL: TextStyle = TextStyle::new(Weight::SemiBold, 15.0, FAINT).tracked(2.0).caps();
const LEAD: TextStyle = TextStyle::new(Weight::Display, 128.0, INK).tabular().tracked(-3.0);
const NAMES: TextStyle = TextStyle::new(Weight::Medium, 20.0, SOFT);
const SEPARATOR: TextStyle = TextStyle::new(Weight::Regular, 20.0, FAINT);
const INITIAL: TextStyle = TextStyle::new(Weight::SemiBold, 18.0, MUTED);
const NUMBER: TextStyle = TextStyle::new(Weight::Display, 42.0, INK).tabular();
const RANK: TextStyle = TextStyle::new(Weight::Medium, 22.0, FAINT).tabular();
const DATE: TextStyle = TextStyle::new(Weight::Regular, 21.0, MUTED).tabular();
const COUNT: TextStyle = TextStyle::new(Weight::Regular, 16.0, MUTED).tabular();
const NOTHING: TextStyle = TextStyle::new(Weight::Regular, 24.0, MUTED);

const ROW_AVATARS: Stack = Stack {
    diameter: 40.0,
    step: 30.0,
    ring: 2.5,
};
const LEAD_AVATARS: Stack = Stack {
    diameter: 72.0,
    step: 54.0,
    ring: 3.5,
};

impl LeaderboardImage {
    /// The leaderboard as a PNG: the board's name beside its backdrop, the leading run set large with its players, then
    /// a row per other run with its rank, players, date and number.
    pub fn render(&self) -> Result<Vec<u8>, ChartError> {
        let last = match self.entries.len() {
            0 => CAPTION_AT,
            1 => LEAD_AT,
            n => TABLE_AT + TABLE_HEAD + ROW * (n - 2) as f32 + ROW_BASELINE,
        };
        let mut canvas = Pixmap::new(WIDTH, (last + FOOT).round() as u32).expect("a nonempty canvas");
        canvas.fill(color(GROUND));
        let backdrop = self.backdrop.as_deref().and_then(Backdrop::open);
        let accent = backdrop.as_ref().and_then(Backdrop::accent).unwrap_or(NEUTRAL);
        match &backdrop {
            Some(backdrop) => backdrop.cover(&mut canvas),
            None => glow(&mut canvas, accent),
        }
        KICKER
            .colored(accent)
            .draw(&mut canvas, &self.heading, [SIDE, KICKER_AT]);
        TITLE.draw(&mut canvas, &TITLE.fit(&self.board, RIGHT - SIDE), [SIDE, TITLE_AT]);
        let Some((lead, rest)) = self.entries.split_first() else {
            let none = format!("No {}s yet", self.format.noun());
            NOTHING.draw(&mut canvas, &none, [SIDE, CAPTION_AT]);
            return png(&canvas);
        };
        self.lead(&mut canvas, lead, accent);
        if !rest.is_empty() {
            self.table(&mut canvas, rest);
        }
        png(&canvas)
    }

    /// The leading run: its number set large in the accent; beside it its players' avatars with the date after them,
    /// and their names under the avatars on the number's baseline.
    fn lead(&self, canvas: &mut Pixmap, entry: &LeaderboardEntry, accent: [u8; 4]) {
        LABEL.draw(canvas, unit(self.format), [SIDE, CAPTION_AT]);
        let number = Thousands(entry.number).to_string();
        let start = LEAD
            .colored(accent)
            .draw(canvas, &number, [SIDE - LEAD.size * 0.05, LEAD_AT])
            + 56.0;
        let avatars = LEAD_AT - NAMES.size * CAP - 16.0 - LEAD_AVATARS.diameter / 2.0;
        let end = LEAD_AVATARS.draw(canvas, &entry.players, [start, avatars]);
        DATE.draw(
            canvas,
            &date(entry.started),
            [end + 24.0, avatars + DATE.size * CAP / 2.0],
        );
        draw_line(canvas, &caption(&entry.players, RIGHT - start), [start, LEAD_AT]);
    }

    /// The runs after the lead as rows under a head naming each column.
    fn table(&self, canvas: &mut Pixmap, entries: &[LeaderboardEntry]) {
        let widest = |style: TextStyle, texts: &mut dyn Iterator<Item = String>| {
            texts.map(|text| style.width(&text)).fold(0.0, f32::max)
        };
        let numbers = widest(
            NUMBER,
            &mut entries.iter().map(|entry| Thousands(entry.number).to_string()),
        );
        let dates = RIGHT - numbers.max(LABEL.width(unit(self.format))) - 56.0;
        let players = SIDE + 52.0;
        let until = dates - widest(DATE, &mut entries.iter().map(|entry| date(entry.started))) - 40.0;
        let head = TABLE_AT + TABLE_HEAD - 18.0;
        LABEL.draw(canvas, "Players", [players, head]);
        LABEL.draw_right(canvas, "Date", [dates, head]);
        LABEL.draw_right(canvas, unit(self.format), [RIGHT, head]);
        for (index, entry) in entries.iter().enumerate() {
            let top = TABLE_AT + TABLE_HEAD + ROW * index as f32;
            let baseline = top + ROW_BASELINE;
            let middle = baseline - NUMBER.size * CAP / 2.0;
            fill(canvas, &rect([SIDE, top - 1.0, RIGHT, top]), solid(RULE));
            let centered = |style: TextStyle| middle + style.size * CAP / 2.0;
            RANK.draw(canvas, &(index + 2).to_string(), [SIDE, centered(RANK)]);
            let names = ROW_AVATARS.draw(canvas, &entry.players, [players, middle]) + 16.0;
            let line = caption(&entry.players, until - names);
            draw_line(canvas, &line, [names, centered(NAMES)]);
            DATE.draw_right(canvas, &date(entry.started), [dates, centered(DATE)]);
            NUMBER.draw_right(canvas, &Thousands(entry.number).to_string(), [RIGHT, baseline]);
        }
    }
}

fn date(started: i64) -> String {
    DateTime::from_timestamp(started, 0)
        .map(|at| at.format("%b %-d, %Y").to_string())
        .unwrap_or_default()
}

/// What a run's number counts, said once over the numbers.
fn unit(format: Format) -> &'static str {
    match format {
        Format::Streak => "Streak",
        Format::Hedge => "Rounds survived",
        Format::Game => "Points",
    }
}

/// A piece of a roster line: text in its style, set `gap` pixels after the piece before it.
#[derive(Clone, Debug)]
struct Span {
    text: String,
    style: TextStyle,
    gap: f32,
}

impl Span {
    fn width(&self) -> f32 {
        self.gap + self.style.width(&self.text)
    }
}

fn draw_line(canvas: &mut Pixmap, line: &[Span], [x, y]: [f32; 2]) {
    line.iter()
        .fold(x, |pen, span| span.style.draw(canvas, &span.text, [pen + span.gap, y]));
}

/// The players' names on one line of `room` pixels: an assisted run's players each followed by their rounds, the
/// players that do not fit left as an ellipsis, a name too long for the line cut short, and a name with nothing
/// printable shown as a question mark.
fn caption(players: &[Player], room: f32) -> Vec<Span> {
    let span = |text: String, style: TextStyle, gap: f32| Span { text, style, gap };
    let name = |player: &Player, room: f32| match NAMES.fit(&player.person.name, room) {
        fitted if fitted.is_empty() => "?".to_owned(),
        fitted => fitted,
    };
    if let [alone] = players {
        return vec![span(name(alone, room), NAMES, 0.0)];
    }
    let between = NAMES.size * 0.4;
    let width = |line: &[Span]| line.iter().map(Span::width).sum::<f32>();
    let mut line: Vec<Span> = Vec::new();
    for player in players {
        let rounds = span(player.rounds.to_string(), COUNT, NAMES.size * 0.3);
        let mut piece = match line.is_empty() {
            true => vec![span(name(player, room - rounds.width()), NAMES, 0.0)],
            false => vec![
                span("·".into(), SEPARATOR, between),
                span(name(player, room), NAMES, between),
            ],
        };
        piece.push(rounds);
        if !line.is_empty() && width(&line) + width(&piece) > room {
            let more = [span("·".into(), SEPARATOR, between), span("…".into(), NAMES, between)];
            while line.len() > 2 && width(&line) + width(&more) > room {
                line.truncate(line.len() - 3);
            }
            if width(&line) + width(&more) <= room {
                line.extend(more);
            }
            break;
        }
        line.extend(piece);
    }
    line
}

/// Players' avatars in a row, each `diameter` pixels across and `step` after the one before, overlapping with the
/// leftmost on top and each ringed `ring` pixels in the ground colour; past `SHOWN` players the rest are one disc
/// counting them.
#[derive(Clone, Copy, Debug)]
struct Stack {
    diameter: f32,
    step: f32,
    ring: f32,
}

/// What one disc of a stack shows.
enum Disc<'a> {
    Avatar(&'a Avatar),
    Initial(String),
    More(usize),
}

impl Stack {
    const SHOWN: usize = 4;

    /// Draws the stack from `x`, centered on `middle`; answers where it ends.
    fn draw(&self, canvas: &mut Pixmap, players: &[Player], [x, middle]: [f32; 2]) -> f32 {
        let shown = match players.len() > Stack::SHOWN {
            true => Stack::SHOWN,
            false => players.len(),
        };
        let discs: Vec<Disc> = players[..shown]
            .iter()
            .map(|player| match &player.person.avatar {
                Some(avatar) => Disc::Avatar(avatar),
                None => Disc::Initial(initial(&player.person.name)),
            })
            .chain((players.len() > shown).then(|| Disc::More(players.len() - shown)))
            .collect();
        let radius = self.diameter / 2.0;
        for (index, disc) in discs.iter().enumerate().rev() {
            let center = [x + radius + self.step * index as f32, middle];
            fill(canvas, &circle(center, radius + self.ring), solid(GROUND));
            self.disc(canvas, disc, center);
        }
        x + self.diameter + self.step * discs.len().saturating_sub(1) as f32
    }

    fn disc(&self, canvas: &mut Pixmap, disc: &Disc, [x, y]: [f32; 2]) {
        let radius = self.diameter / 2.0;
        let lettered = |canvas: &mut Pixmap, ground: [u8; 4], text: &str, style: TextStyle| {
            fill(canvas, &circle([x, y], radius), solid(ground));
            let at = [x - style.width(text) / 2.0, y + style.size * CAP / 2.0];
            style.draw(canvas, text, at);
        };
        match disc {
            Disc::Avatar(avatar) => {
                let side = self.diameter.round() as u32;
                let corner = [x - side as f32 / 2.0, y - side as f32 / 2.0].map(f32::round);
                let picture = avatar.pixmap(side);
                let placed = Transform::from_translate(corner[0], corner[1]);
                let pattern = Pattern::new(picture.as_ref(), SpreadMode::Pad, FilterQuality::Nearest, 1.0, placed);
                fill(canvas, &circle([x, y], radius), pattern);
            }
            Disc::Initial(letter) => lettered(canvas, BLANK, letter, INITIAL.sized(self.diameter * 0.44)),
            Disc::More(count) => lettered(canvas, MORE, &format!("+{count}"), INITIAL.sized(self.diameter * 0.38)),
        }
    }
}

/// The first letter of a name the bundled fonts can draw, as a capital; a question mark for a name with none.
fn initial(name: &str) -> String {
    let printable = INITIAL.fit(name, f32::INFINITY);
    printable
        .chars()
        .next()
        .map_or_else(|| "?".to_owned(), |first| first.to_uppercase().collect())
}

/// The board's picture: the whole canvas behind the text, and lending its hue.
struct Backdrop(RgbImage);

impl Backdrop {
    fn open(file: &std::path::Path) -> Option<Backdrop> {
        image::open(file).ok().map(|picture| Backdrop(picture.into_rgb8()))
    }

    /// The picture's most prominent hue at one lightness and strength, so it reads on the dark ground; `None` when it
    /// has no clear color.
    fn accent(&self) -> Option<[u8; 4]> {
        const BINS: usize = 24;
        let mut bins = [(0.0, Oklab { l: 0.0, a: 0.0, b: 0.0 }); BINS];
        for pixel in imageops::thumbnail(&self.0, 48, 32).pixels() {
            let color = Oklab::from(pixel.0);
            if color.chroma() < 0.05 || !(0.25..0.97).contains(&color.l) {
                continue;
            }
            let (weight, sum) = &mut bins[(color.hue() / std::f32::consts::TAU * BINS as f32) as usize % BINS];
            *weight += color.chroma();
            (sum.a, sum.b) = (sum.a + color.a, sum.b + color.b);
        }
        let (weight, sum) = bins.into_iter().max_by(|x, y| x.0.total_cmp(&y.0))?;
        if weight < 0.5 {
            return None;
        }
        let [r, g, b] = (0..=20)
            .rev()
            .find_map(|step| Oklab::polar(0.7, step as f32 * 0.0075, sum.hue()).srgb())?;
        Some([r, g, b, 255])
    }

    /// The picture filling the canvas edge to edge, cropped to cover it and softened, under a scrim of the ground
    /// colour: heaviest on the left where the text starts and over the table below, lightest at the top right, so the
    /// flag stays itself while the type reads.
    fn cover(&self, canvas: &mut Pixmap) {
        let [width, height] = [canvas.width() as usize, canvas.height() as usize];
        let [picture_w, picture_h] = [self.0.width() as usize, self.0.height() as usize];
        let scale = (width as f32 / picture_w as f32).max(height as f32 / picture_h as f32) / 2.0;
        let [half_w, half_h] = [picture_w, picture_h].map(|side| (side as f32 * scale).ceil() as usize);
        let picture: Vec<[f32; 3]> = self.0.pixels().map(|pixel| pixel.0.map(f32::from)).collect();
        let half = resample(
            &picture,
            picture_w,
            Tap::along(half_w, picture_w, scale, 0.0),
            Tap::along(half_h, picture_h, scale, 0.0),
        )
        .flatten()
        .collect::<Vec<_>>();
        let centered = |span: usize, side: usize| (span as f32 - side as f32 * 2.0) / 2.0;
        let whole = resample(
            &soften(&half, half_w),
            half_w,
            Tap::along(width, half_w, 2.0, centered(width, half_w)),
            Tap::along(height, half_h, 2.0, centered(height, half_h)),
        );
        let across: Vec<f32> = (0..width)
            .map(|x| 1.0 - ramp(&SCRIM_ACROSS, (x as f32 + 0.5) / width as f32))
            .collect();
        let ground = GROUND.map(f32::from);
        for (y, (row, picture)) in canvas.data_mut().chunks_exact_mut(width * 4).zip(whole).enumerate() {
            let lift = (y as f32 + 0.5 - SCRIM_DOWN[0]) / (SCRIM_DOWN[1] - SCRIM_DOWN[0]);
            let down = 1.0 - ramp(&[(0.0, 0.0), (1.0, 0.44)], lift);
            for ((pixel, sample), across) in row.chunks_exact_mut(4).zip(picture).zip(&across) {
                let kept = across * down;
                for (channel, (sample, ground)) in pixel.iter_mut().zip(sample.iter().zip(ground)) {
                    *channel = (ground + (sample - ground) * kept + 0.5) as u8;
                }
                pixel[3] = 255;
            }
        }
    }
}

/// The ground's opacity over the picture from the canvas's left edge to its right.
const SCRIM_ACROSS: [(f32, f32); 5] = [(0.0, 0.8), (0.25, 0.67), (0.5, 0.575), (0.75, 0.52), (1.0, 0.5)];
/// Where the scrim begins to darken over the table, and where it is done.
const SCRIM_DOWN: [f32; 2] = [CAPTION_AT - 40.0, CAPTION_AT + 120.0];

/// The value at `at` along straight lines between `stops`, held flat past either end.
fn ramp(stops: &[(f32, f32)], at: f32) -> f32 {
    let at = at.clamp(stops[0].0, stops[stops.len() - 1].0);
    let pair = stops
        .windows(2)
        .find(|pair| at <= pair[1].0)
        .unwrap_or(&stops[stops.len() - 2..]);
    let [(from, low), (to, high)] = [pair[0], pair[1]];
    low + (high - low) * (at - from) / (to - from)
}

/// Where one pixel of a resampled line reads from its source line: between two neighbours, `along` the way to the
/// second.
#[derive(Clone, Copy, Debug)]
struct Tap {
    near: usize,
    far: usize,
    along: f32,
}

impl Tap {
    /// The taps for `count` pixels over a source line of `side`, drawn `scale` times larger and shifted `offset`
    /// pixels, the source's edge held past its ends.
    fn along(count: usize, side: usize, scale: f32, offset: f32) -> Vec<Tap> {
        (0..count)
            .map(|at| {
                let source = ((at as f32 + 0.5 - offset) / scale - 0.5).clamp(0.0, (side - 1) as f32);
                let near = source as usize;
                Tap {
                    near,
                    far: (near + 1).min(side - 1),
                    along: source - near as f32,
                }
            })
            .collect()
    }

    fn read(&self, line: &[[f32; 3]]) -> [f32; 3] {
        lerp(line[self.near], line[self.far], self.along)
    }
}

/// A picture `width` wide read through `columns` and `rows`, first across and then down, row by row.
fn resample(
    picture: &[[f32; 3]],
    width: usize,
    columns: Vec<Tap>,
    rows: Vec<Tap>,
) -> impl Iterator<Item = Vec<[f32; 3]>> + use<> {
    let wide: Vec<Vec<[f32; 3]>> = picture
        .chunks_exact(width)
        .map(|line| columns.iter().map(|tap| tap.read(line)).collect())
        .collect();
    rows.into_iter().map(move |tap| {
        let [near, far] = [&wide[tap.near], &wide[tap.far]];
        near.iter()
            .zip(far)
            .map(|(near, far)| lerp(*near, *far, tap.along))
            .collect()
    })
}

fn lerp(near: [f32; 3], far: [f32; 3], along: f32) -> [f32; 3] {
    std::array::from_fn(|channel| near[channel] + (far[channel] - near[channel]) * along)
}

/// A picture `width` wide blurred by the seven-tap binomial kernel, near a Gaussian of 1.25 pixels, its edges held.
fn soften(picture: &[[f32; 3]], width: usize) -> Vec<[f32; 3]> {
    const KERNEL: [f32; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    let height = picture.len() / width;
    let pass = |source: &[[f32; 3]], step: [isize; 2]| -> Vec<[f32; 3]> {
        (0..source.len())
            .map(|at| {
                let [x, y] = [(at % width) as isize, (at / width) as isize];
                KERNEL.iter().enumerate().fold([0.0; 3], |sum, (tap, weight)| {
                    let off = tap as isize - 3;
                    let sx = (x + off * step[0]).clamp(0, width as isize - 1) as usize;
                    let sy = (y + off * step[1]).clamp(0, height as isize - 1) as usize;
                    let pixel = source[sy * width + sx];
                    std::array::from_fn(|channel| sum[channel] + pixel[channel] * weight / 64.0)
                })
            })
            .collect()
    };
    pass(&pass(picture, [1, 0]), [0, 1])
}

/// The accent rising faintly from the top of the canvas, strongest at the right, gone by the leading number.
fn glow(canvas: &mut Pixmap, [r, g, b, _]: [u8; 4]) {
    let across: Vec<f32> = (0..WIDTH)
        .map(|x| 0.4 + 0.6 * smoothstep(0.0, 1.0, x as f32 / WIDTH as f32))
        .collect();
    let rows = GLOW.min(canvas.height()) as usize;
    let data = canvas.data_mut();
    for (y, row) in data.chunks_exact_mut(WIDTH as usize * 4).take(rows).enumerate() {
        let down = 0.12 * (1.0 - smoothstep(0.0, 1.0, y as f32 / GLOW as f32));
        for (pixel, across) in row.chunks_exact_mut(4).zip(&across) {
            let strength = down * across;
            for (channel, ink) in pixel.iter_mut().zip([r, g, b]) {
                *channel = (f32::from(ink) * strength + f32::from(*channel) * (1.0 - strength) + 0.5) as u8;
            }
        }
    }
}

fn smoothstep(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn png(canvas: &Pixmap) -> Result<Vec<u8>, ChartError> {
    let rgb: Vec<u8> = canvas
        .data()
        .chunks_exact(4)
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let mut png = Vec::new();
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Adaptive).write_image(
        &rgb,
        canvas.width(),
        canvas.height(),
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(png)
}

fn color([r, g, b, a]: [u8; 4]) -> Color {
    Color::from_rgba8(r, g, b, a)
}

fn solid(rgba: [u8; 4]) -> Shader<'static> {
    Shader::SolidColor(color(rgba))
}

fn paint(shader: Shader<'_>) -> Paint<'_> {
    Paint {
        shader,
        anti_alias: true,
        ..Paint::default()
    }
}

fn fill(canvas: &mut Pixmap, path: &Path, shader: Shader<'_>) {
    canvas.fill_path(path, &paint(shader), FillRule::Winding, Transform::identity(), None);
}

fn circle([x, y]: [f32; 2], radius: f32) -> Path {
    PathBuilder::from_circle(x, y, radius).expect("a circle of some size")
}

fn rect([left, top, right, bottom]: [f32; 4]) -> Path {
    PathBuilder::from_rect(tiny_skia::Rect::from_ltrb(left, top, right, bottom).expect("an ordered rectangle"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn player(name: &str, rounds: i64) -> Player {
        Player {
            person: Person {
                name: name.into(),
                avatar: None,
            },
            rounds,
        }
    }

    fn sample(backdrop: Option<PathBuf>) -> LeaderboardImage {
        let entries = [
            (21_450, vec![player("Алёна", 5)]),
            (19_870, vec![player("Gus", 3), player("Marta", 2)]),
            (18_002, vec![player("Ivan the Terrible of All the Russias, Tsar", 5)]),
            (
                17_400,
                vec![
                    player("A", 1),
                    player("Bertrand", 1),
                    player("Chiara", 1),
                    player("Dmitri", 1),
                    player("Eun-ji", 1),
                ],
            ),
            (12_005, vec![player("Gus", 5)]),
        ];
        LeaderboardImage {
            board: "An Extensive Tula".into(),
            heading: "Best Games · NMPZ".into(),
            format: Format::Game,
            entries: entries
                .into_iter()
                .enumerate()
                .map(|(index, (number, players))| LeaderboardEntry {
                    number,
                    started: 1_767_611_648 - index as i64 * 86_400 * 9,
                    players,
                })
                .collect(),
            backdrop,
        }
    }

    #[test]
    fn the_picture_grows_with_its_runs_on_a_fixed_width() {
        let height = |entries: usize| {
            let board = LeaderboardImage {
                entries: sample(None).entries[..entries].to_vec(),
                ..sample(None)
            };
            let image = image::load_from_memory(&board.render().unwrap()).unwrap();
            assert_eq!(image.width(), WIDTH);
            image.height()
        };
        assert_eq!(height(5) - height(4), ROW as u32);
        assert_eq!(
            height(2) - height(1),
            (TABLE_AT + TABLE_HEAD + ROW_BASELINE - LEAD_AT).round() as u32
        );
        assert_eq!(height(0), (CAPTION_AT + FOOT) as u32);
    }

    #[test]
    fn a_backdrop_fills_the_picture_under_a_scrim_and_lends_its_hue() {
        let flag = std::env::temp_dir().join(format!("streakbot-flag-{}.png", std::process::id()));
        RgbImage::from_pixel(300, 200, image::Rgb([255, 0, 0]))
            .save(&flag)
            .unwrap();
        let image = image::load_from_memory(&sample(Some(flag.clone())).render().unwrap())
            .unwrap()
            .into_rgb8();
        std::fs::remove_file(flag).unwrap();
        let [top_right, top_left] = [image.get_pixel(WIDTH - 4, 4), image.get_pixel(4, 4)];
        assert!(top_right[0] > top_right[1] + 80, "{top_right:?}");
        assert!(top_left[0] < top_right[0], "{top_left:?} {top_right:?}");
        let [r, g, b, _] = Backdrop(RgbImage::from_pixel(30, 20, image::Rgb([255, 0, 0])))
            .accent()
            .unwrap();
        assert!(r > g + 60 && r > b + 60, "{:?}", [r, g, b]);
        let grey = Backdrop(RgbImage::from_pixel(30, 20, image::Rgb([128, 128, 128])));
        assert_eq!(grey.accent(), None);
        let missing = sample(Some("no/such/flag.jpg".into())).render().unwrap();
        assert!(image::load_from_memory(&missing).is_ok());
    }

    #[test]
    fn a_ramp_runs_straight_between_its_stops_and_holds_past_them() {
        assert_eq!(ramp(&SCRIM_ACROSS, -1.0), 0.8);
        assert_eq!(ramp(&SCRIM_ACROSS, 0.25), 0.67);
        assert!((ramp(&SCRIM_ACROSS, 0.125) - 0.735).abs() < 1e-6);
        assert_eq!(ramp(&SCRIM_ACROSS, 2.0), 0.5);
        let taps = Tap::along(4, 2, 2.0, 0.0);
        let read: Vec<f32> = taps.iter().map(|tap| tap.read(&[[0.0; 3], [1.0; 3]])[0]).collect();
        assert_eq!(read, [0.0, 0.25, 0.75, 1.0]);
    }

    #[test]
    fn a_crowd_is_cut_to_its_line_with_an_ellipsis() {
        let crowd: Vec<Player> = [
            "Anastasia",
            "Bartholomew",
            "Constantine",
            "Dorothea",
            "Evangeline",
            "Fyodor",
        ]
        .into_iter()
        .map(|name| player(name, 2))
        .collect();
        let width = |line: &[Span]| line.iter().map(Span::width).sum::<f32>();
        let texts = |line: &[Span]| line.iter().map(|span| span.text.clone()).collect::<Vec<_>>();
        let line = caption(&crowd, 420.0);
        assert!(width(&line) <= 420.0);
        assert_eq!(line[0].gap, 0.0);
        assert_eq!(texts(&line[..3]), ["Anastasia", "2", "·"]);
        assert_eq!(line.last().unwrap().text, "…");
        let roomy = caption(&crowd, 2000.0);
        assert_eq!(roomy.len(), crowd.len() * 3 - 1);
        assert!(roomy.iter().all(|span| span.text != "…"));
        let alone = caption(&crowd[..1], 420.0);
        assert_eq!(texts(&alone), ["Anastasia"]);
        let cramped = caption(&crowd[..2], 80.0);
        assert!(cramped[0].text.ends_with('…'), "{:?}", texts(&cramped));
        assert!(width(&cramped) <= 80.0 || cramped.len() == 2);
    }

    #[test]
    fn a_name_with_nothing_printable_is_a_question_mark() {
        let line = caption(&[player("🔥🔥", 3), player("Gus", 2)], 420.0);
        let texts: Vec<&str> = line.iter().map(|span| span.text.as_str()).collect();
        assert_eq!(texts, ["?", "3", "·", "Gus", "2"]);
        assert_eq!(initial("🔥🔥"), "?");
        assert_eq!(initial("алёна"), "А");
        assert_eq!(initial("🦊 小明"), "小");
    }

    #[test]
    fn a_stack_shows_four_avatars_then_counts_the_rest() {
        let mut canvas = Pixmap::new(400, 80).unwrap();
        let crowd: Vec<Player> = (0..6).map(|index| player(&format!("P{index}"), 1)).collect();
        let end = ROW_AVATARS.draw(&mut canvas, &crowd, [10.0, 40.0]);
        assert_eq!(end, 10.0 + ROW_AVATARS.diameter + ROW_AVATARS.step * 4.0);
        let pair = ROW_AVATARS.draw(&mut canvas, &crowd[..2], [10.0, 40.0]);
        assert_eq!(pair, 10.0 + ROW_AVATARS.diameter + ROW_AVATARS.step);
    }
}
