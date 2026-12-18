use std::sync::OnceLock;

use chrono::TimeDelta;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use plotters::coord::ranged1d::{KeyPointHint, Ranged};
use plotters::prelude::*;
use plotters::style::FontStyle;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use streakbot_core::Thousands;

use crate::{Accuracy, SANS, SANS_BOLD, WINDOW};

const SIZE: (u32, u32) = (1680, 840);
/// The chart is drawn this many times larger and scaled down, which anti-aliases every line and edge.
const SCALE: u32 = 3;
const FIGURE: RGBColor = RGBColor(0x2b, 0x2d, 0x31);
const AXES: RGBColor = RGBColor(0x1e, 0x1f, 0x22);
const LINE: RGBColor = RGBColor(0x58, 0x65, 0xf2);
const OVERALL: RGBColor = RGBColor(0x94, 0x9b, 0xa4);
const GRID: RGBColor = RGBColor(0x4e, 0x50, 0x58);
const NOTE: RGBColor = RGBColor(0xdb, 0xde, 0xe1);
const X_TICKS: usize = 8;
const Y_TICKS: [f64; 6] = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0];

const FONTS: [(&str, FontStyle, &[u8]); 2] = [
    ("sans-serif", FontStyle::Normal, SANS),
    ("sans-serif", FontStyle::Bold, SANS_BOLD),
];

#[derive(Debug, thiserror::Error)]
pub enum ChartError {
    #[error("bundled font rejected")]
    Font,
    #[error("drawing failed: {0}")]
    Draw(String),
    #[error(transparent)]
    Encode(#[from] image::ImageError),
}

impl<E: std::error::Error + Send + Sync> From<DrawingAreaErrorKind<E>> for ChartError {
    fn from(error: DrawingAreaErrorKind<E>) -> Self {
        ChartError::Draw(error.to_string())
    }
}

fn fonts() -> Result<(), ChartError> {
    static REGISTERED: OnceLock<bool> = OnceLock::new();
    let registered = REGISTERED.get_or_init(|| {
        FONTS
            .iter()
            .all(|&(family, style, bytes)| plotters::style::register_font(family, style, bytes).is_ok())
    });
    registered.then_some(()).ok_or(ChartError::Font)
}

impl Accuracy {
    /// The chart as a PNG, titled with the player's name.
    pub fn render(&self, name: &str) -> Result<Vec<u8>, ChartError> {
        fonts()?;
        let (width, height) = SIZE;
        let mut pixels = vec![0; (width * height * SCALE * SCALE * 3) as usize];
        self.draw(name, &mut pixels)?;
        let large =
            image::RgbImage::from_raw(width * SCALE, height * SCALE, pixels).expect("a buffer of the drawn size");
        let chart = image::imageops::resize(&large, width, height, image::imageops::FilterType::CatmullRom);
        let mut png = Vec::new();
        PngEncoder::new(&mut png).write_image(&chart, width, height, image::ExtendedColorType::Rgb8)?;
        Ok(png)
    }

    fn draw(&self, name: &str, pixels: &mut [u8]) -> Result<(), ChartError> {
        let x = |size: u32| size * SCALE;
        let root = BitMapBackend::with_buffer(pixels, (x(SIZE.0), x(SIZE.1))).into_drawing_area();
        root.fill(&FIGURE)?;
        let (first, last) = (self.times[0], self.times[self.times.len() - 1]);
        let span = match last - first {
            span if span < TimeDelta::hours(1) => (first - TimeDelta::hours(12))..(last + TimeDelta::hours(12)),
            _ => first..last,
        };
        let x_range = RangedDateTime::from(span.clone());
        let dates = match span.end - span.start > TimeDelta::days(120) {
            true => "%b %Y",
            false => "%b %-d",
        };
        let mut chart = ChartBuilder::on(&root)
            .margin(x(28))
            .caption(
                format!("{name}'s Accuracy Over Time"),
                ("sans-serif", x(27), FontStyle::Bold, &WHITE),
            )
            .x_label_area_size(x(70))
            .y_label_area_size(x(95))
            .build_cartesian_2d(RangedDateTime::from(span), 0f64..105f64)?;
        chart.plotting_area().fill(&AXES)?;
        chart
            .configure_mesh()
            .disable_mesh()
            .axis_style(WHITE)
            .x_labels(X_TICKS)
            .y_labels(Y_TICKS.len())
            .x_label_formatter(&|time| time.format(dates).to_string())
            .y_label_formatter(&|value| format!("{}%", *value as i64))
            .label_style(("sans-serif", x(17), &WHITE))
            .x_desc("Date")
            .y_desc("Accuracy (%)")
            .axis_desc_style(("sans-serif", x(20), FontStyle::Bold, &WHITE))
            .draw()?;

        let grid = GRID.mix(0.6).stroke_width(x(1));
        let (left, right) = (x_range.range().start, x_range.range().end);
        for time in x_range.key_points(KeyPointHint::max_num_points(&X_TICKS)) {
            chart.draw_series(DashedLineSeries::new([(time, 0.0), (time, 105.0)], x(5), x(4), grid))?;
        }
        for value in Y_TICKS {
            chart.draw_series(DashedLineSeries::new([(left, value), (right, value)], x(5), x(4), grid))?;
        }

        let points = || self.times.iter().copied().zip(self.smoothed.iter().copied());
        chart
            .draw_series(LineSeries::new(points(), LINE.stroke_width(x(4))))?
            .label(format!("{WINDOW}-round rolling average"))
            .legend(move |(left, y)| PathElement::new([(left, y), (left + x(20) as i32, y)], LINE.stroke_width(x(4))));
        chart.draw_series(points().map(|point| Circle::new(point, x(2), LINE.filled())))?;
        chart
            .draw_series(DashedLineSeries::new(
                [(left, self.overall), (right, self.overall)],
                x(10),
                x(6),
                OVERALL.mix(0.7).stroke_width(x(3)),
            ))?
            .label(format!("Overall: {:.1}%", self.overall))
            .legend(move |(left, y)| {
                PathElement::new(
                    [(left, y), (left + x(20) as i32, y)],
                    OVERALL.mix(0.7).stroke_width(x(3)),
                )
            });
        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .margin(x(10))
            .legend_area_size(x(30))
            .background_style(FIGURE.mix(0.8))
            .border_style(GRID)
            .label_font(("sans-serif", x(17), &WHITE))
            .draw()?;

        let note = chart.plotting_area().strip_coord_spec();
        let style = TextStyle::from(("sans-serif", x(15)).into_font())
            .color(&NOTE)
            .pos(Pos::new(HPos::Left, VPos::Top));
        let lines = [
            format!("Total Rounds: {}", Thousands(self.times.len() as i64)),
            format!("Recent ({WINDOW}): {:.1}%", self.rolling[self.rolling.len() - 1]),
        ];
        let widths = lines
            .iter()
            .map(|line| note.estimate_text_size(line, &style).map(|(w, _)| w));
        let widest = widths.collect::<Result<Vec<_>, _>>()?.into_iter().max().unwrap_or(0);
        let at = |size: u32| x(size) as i32;
        let corner = [(at(16), at(16)), (at(16 + 20) + widest as i32, at(16 + 2 * 20 + 14))];
        note.draw(&Rectangle::new(corner, FIGURE.mix(0.9).filled()))?;
        note.draw(&Rectangle::new(corner, GRID.stroke_width(x(1))))?;
        for (row, line) in lines.iter().enumerate() {
            note.draw(&Text::new(
                line.as_str(),
                (at(26), at(23 + row as u32 * 20)),
                style.clone(),
            ))?;
        }
        root.present()?;
        Ok(())
    }
}
