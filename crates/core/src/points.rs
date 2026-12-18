use std::fmt;
use std::iter::Sum;
use std::ops::Add;

use crate::{Coord, Meters, Thousands};

/// A round's score as GeoGuessr gives it, 0 to 5,000; summed over rounds it is a game's or a window's total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Points(pub u32);

impl Points {
    pub const MAX: Points = Points(5000);

    /// A 5k: the most one round scores.
    pub fn perfect(self) -> bool {
        self == Points::MAX
    }
}

impl Add for Points {
    type Output = Points;

    fn add(self, other: Points) -> Points {
        Points(self.0 + other.0)
    }
}

impl Sum for Points {
    fn sum<I: Iterator<Item = Points>>(points: I) -> Points {
        points.fold(Points::default(), Add::add)
    }
}

impl fmt::Display for Points {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Thousands(self.0).fmt(f)
    }
}

#[cfg(feature = "sql")]
impl rusqlite::ToSql for Points {
    fn to_sql(&self, assign: rusqlite::types::Assign) -> rusqlite::Result<()> {
        i64::from(self.0).to_sql(assign)
    }
}

#[cfg(feature = "sql")]
impl rusqlite::types::FromSql for Points {
    fn column_result(value: rusqlite::types::ValueRef<'_>) -> rusqlite::types::FromSqlResult<Self> {
        let points = i64::column_result(value)?;
        u32::try_from(points)
            .map(Points)
            .map_err(|_| rusqlite::types::FromSqlError::OutOfRange(points))
    }
}

/// The box a map's locations lie in, as GeoGuessr reports it with every game. It sets how fast points fall off.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Bounds {
    pub min: Coord,
    pub max: Coord,
}

impl Bounds {
    const BASE: f64 = 0.998_660_17;
    const DIAGONAL_PER_SCALE: f64 = 7.458_421;
    const EXACT: Meters = Meters(25.0);

    /// What a guess `distance` from the answer scores on this map: 5,000 within 25 m, else decaying with the distance
    /// against the box's diagonal, exactly as GeoGuessr scores it.
    pub fn points(&self, distance: Meters) -> Points {
        if distance <= Self::EXACT {
            return Points::MAX;
        }
        let scale = self.min.distance(&self.max).0 / 1000.0 / Self::DIAGONAL_PER_SCALE;
        Points((f64::from(Points::MAX.0) * Self::BASE.powf(distance.0 / scale)).round() as u32)
    }
}

/// Stored as the JSON GeoGuessr sends.
#[cfg(feature = "sql")]
impl rusqlite::ToSql for Bounds {
    fn to_sql(&self, assign: rusqlite::types::Assign) -> rusqlite::Result<()> {
        serde_json::to_string(self)
            .map_err(|error| rusqlite::Error::ToSqlConversionFailure(error.into()))?
            .to_sql(assign)
    }
}

#[cfg(feature = "sql")]
impl rusqlite::types::FromSql for Bounds {
    fn column_result(value: rusqlite::types::ValueRef<'_>) -> rusqlite::types::FromSqlResult<Self> {
        serde_json::from_str(value.as_str()?).map_err(|error| rusqlite::types::FromSqlError::Other(error.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tula() -> Bounds {
        Bounds {
            min: Coord::new(52.9937941906446, 36.05174181494355),
            max: Coord::new(54.847405808562876, 38.89856084752048),
        }
    }

    fn russia() -> Bounds {
        Bounds {
            min: Coord::new(41.71812094046204, 19.916588085568588),
            max: Coord::new(69.59193527857768, 160.88342140575688),
        }
    }

    #[test]
    fn scores_match_geoguessr_on_a_region_and_a_country() {
        let samples = [
            (tula(), 68085.7176897692, 431),
            (tula(), 45251.9604420506, 981),
            (tula(), 56109.335254355, 664),
            (russia(), 2009090.6033989105, 311),
            (russia(), 2676097.95163506, 124),
            (russia(), 2126718.911138033, 265),
        ];
        for (bounds, meters, points) in samples {
            assert_eq!(bounds.points(Meters(meters)), Points(points), "{meters} m");
        }
    }

    #[test]
    fn a_5k_is_within_25_m_or_close_enough_to_round_up() {
        assert!(tula().points(Meters(25.0)).perfect());
        assert!(!tula().points(Meters(30.0)).perfect());
        assert!(russia().points(Meters(72.0)).perfect());
        assert!(!russia().points(Meters(73.0)).perfect());
    }

    #[test]
    fn a_5k_never_shrinks_below_25_m_and_widens_with_the_map() {
        let point = Coord::new(55.75, 37.61);
        let spot = Bounds {
            min: point.clone(),
            max: point,
        };
        assert!(spot.points(Meters(25.0)).perfect());
        assert_eq!(spot.points(Meters(26.0)), Points(0));
        let world = Bounds {
            min: Coord::new(-90.0, -180.0),
            max: Coord::new(90.0, 180.0),
        };
        assert!(world.points(Meters(190.0)).perfect());
        assert!(!world.points(Meters(210.0)).perfect());
    }

    #[test]
    fn points_never_rise_with_distance() {
        let bounds = tula();
        let scores: Vec<Points> = (0..400)
            .map(|step| bounds.points(Meters(f64::from(step) * 500.0)))
            .collect();
        assert!(scores.windows(2).all(|pair| pair[0] >= pair[1]));
        assert!(scores.iter().all(|points| *points <= Points::MAX));
    }

    #[test]
    fn points_add_up_and_print_grouped() {
        let total: Points = [Points(4200), Points(5000), Points(3100)].into_iter().sum();
        assert_eq!(total.to_string(), "12,300");
    }
}
