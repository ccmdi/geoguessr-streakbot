mod avatar;
mod draw;
mod leaderboard;
mod oklab;
mod text_style;

use chrono::{DateTime, NaiveDateTime, TimeDelta};

pub use avatar::Avatar;
pub use draw::ChartError;
pub use leaderboard::{LeaderboardEntry, LeaderboardImage, Person, Player};

const SANS: &[u8] = include_bytes!("../assets/DejaVuSans.ttf");
const SANS_BOLD: &[u8] = include_bytes!("../assets/DejaVuSans-Bold.ttf");

const WINDOW: usize = 50;

/// A player's accuracy over time: each scored round's time, the trailing 50-round accuracy, that line
/// smoothed for drawing, and the overall accuracy.
#[derive(Clone, Debug, PartialEq)]
pub struct Accuracy {
    times: Vec<NaiveDateTime>,
    rolling: Vec<f64>,
    smoothed: Vec<f64>,
    overall: f64,
}

impl Accuracy {
    /// Rounds as (unix seconds, correct), oldest first. Rounds sharing a second are spread a microsecond apart.
    /// There is no chart of nothing, so no rounds is `None`.
    pub fn new(rounds: impl IntoIterator<Item = (i64, bool)>) -> Option<Accuracy> {
        let rounds: Vec<_> = rounds.into_iter().collect();
        if rounds.is_empty() {
            return None;
        }
        let hits: Vec<f64> = rounds
            .iter()
            .map(|&(_, correct)| f64::from(u8::from(correct)))
            .collect();
        let rolling: Vec<f64> = (0..hits.len())
            .map(|end| {
                let window = &hits[end.saturating_sub(WINDOW - 1)..=end];
                window.iter().sum::<f64>() / window.len() as f64 * 100.0
            })
            .collect();
        let smoothed = match rolling.len() {
            0..=10 => rolling.clone(),
            n => gaussian(&rolling, (n / 50).max(3) as f64),
        };
        Some(Accuracy {
            times: spread(rounds.iter().map(|&(at, _)| at)),
            overall: hits.iter().sum::<f64>() / hits.len() as f64 * 100.0,
            rolling,
            smoothed,
        })
    }
}

fn spread(seconds: impl Iterator<Item = i64>) -> Vec<NaiveDateTime> {
    let mut previous = None;
    let mut repeats = 0;
    seconds
        .map(|second| {
            repeats = if previous == Some(second) { repeats + 1 } else { 0 };
            previous = Some(second);
            DateTime::from_timestamp(second, 0).unwrap_or_default().naive_utc() + TimeDelta::microseconds(repeats)
        })
        .collect()
}

/// A Gaussian blur of `sigma`, cut off at 4 sigma, that repeats the edge values past either end.
fn gaussian(values: &[f64], sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as isize;
    let raw: Vec<f64> = (-radius..=radius)
        .map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp())
        .collect();
    let total: f64 = raw.iter().sum();
    let last = values.len() as isize - 1;
    (0..values.len() as isize)
        .map(|at| {
            (-radius..=radius)
                .zip(&raw)
                .map(|(k, weight)| weight / total * values[(at + k).clamp(0, last) as usize])
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Accuracy {
        Accuracy::new((0..160).map(|i| (1_760_000_000 + i * 60, (i * 7 + i / 3) % 5 < 3))).unwrap()
    }

    #[test]
    fn rolling_is_a_trailing_fifty_round_mean() {
        let accuracy = sample();
        assert_eq!(accuracy.rolling[0], 100.0);
        assert_eq!(accuracy.rolling[2], 66.66666666666666);
        assert_eq!(accuracy.rolling[49], 60.0);
        assert_eq!(accuracy.rolling[159], 60.0);
        assert_eq!(accuracy.overall, 60.0);
    }

    #[test]
    fn smoothing_is_a_gaussian_blur() {
        let expected = [
            (0, 89.78267108902179),
            (1, 85.36148153163305),
            (2, 80.47147321859016),
            (49, 59.9810074122747),
            (50, 59.77409762400725),
            (80, 60.045959471180964),
            (158, 59.64813361851161),
            (159, 59.65102535651078),
        ];
        let accuracy = sample();
        for (index, expected) in expected {
            assert!(
                (accuracy.smoothed[index] - expected).abs() < 1e-9,
                "{index}: {}",
                accuracy.smoothed[index]
            );
        }
    }

    #[test]
    fn short_histories_are_not_smoothed() {
        let accuracy = Accuracy::new([(0, true), (60, false), (120, true)]).unwrap();
        assert_eq!(accuracy.smoothed, accuracy.rolling);
        assert!(Accuracy::new([]).is_none());
    }

    #[test]
    fn shared_seconds_spread_a_microsecond_apart() {
        let times = spread([5, 5, 5, 6, 6].into_iter());
        let micros: Vec<_> = times.iter().map(|time| time.and_utc().timestamp_micros()).collect();
        assert_eq!(micros, [5_000_000, 5_000_001, 5_000_002, 6_000_000, 6_000_001]);
    }

    #[test]
    fn renders_a_png_of_the_figure_size() {
        let png = sample().render("Alice").unwrap();
        let image = image::load_from_memory(&png).unwrap();
        assert_eq!((image.width(), image.height()), (1680, 840));
        assert!(Accuracy::new([(1_760_000_000, true)]).unwrap().render("Bob").is_ok());
    }
}
