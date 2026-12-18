use std::fmt;
use std::str::FromStr;

use crate::Thousands;

const EARTH_RADIUS_M: f64 = 6_371_008.8;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Coord {
    pub lat: f64,
    pub lng: f64,
}

impl Coord {
    pub fn new(lat: f64, lng: f64) -> Self {
        Self { lat, lng }
    }

    pub fn distance(&self, other: &Coord) -> Meters {
        let (lat1, lat2) = (self.lat.to_radians(), other.lat.to_radians());
        let dlat = lat2 - lat1;
        let dlng = (other.lng - self.lng).to_radians();
        let h = (dlat / 2.0).sin().powi(2) + lat1.cos() * lat2.cos() * (dlng / 2.0).sin().powi(2);
        Meters(2.0 * EARTH_RADIUS_M * h.sqrt().asin())
    }
}

/// A coordinate typed as `lat, lng` or `lat lng`, optionally after a `!g` (as in `/w CHANNEL !g lat, lng`).
impl FromStr for Coord {
    type Err = ();

    fn from_str(text: &str) -> Result<Self, ()> {
        let text = text.to_lowercase();
        let tail = text.rsplit_once("!g").map_or(text.as_str(), |(_, after)| after).trim();
        let parts: Vec<&str> = match tail.contains(',') {
            true => tail.split(',').map(str::trim).collect(),
            false => tail.split_whitespace().collect(),
        };
        let [lat, lng] = parts[..] else { return Err(()) };
        let (lat, lng): (f64, f64) = (lat.parse().map_err(|_| ())?, lng.parse().map_err(|_| ())?);
        ((-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lng))
            .then(|| Coord::new(lat, lng))
            .ok_or(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Meters(pub f64);

/// `540m` under a kilometer, `2.4km` under ten, then whole kilometers: `1,234km`.
impl fmt::Display for Meters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let km = self.0 / 1000.0;
        match self.0.round() {
            meters if meters < 1000.0 => write!(f, "{meters:.0}m"),
            _ if km < 9.95 => write!(f, "{km:.1}km"),
            _ => write!(f, "{}km", Thousands(km.round())),
        }
    }
}

/// The camera GeoGuessr placed for a round.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct View {
    pub heading: f64,
    pub pitch: f64,
    pub zoom: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_coordinate_guesses() {
        let parse = |s: &str| s.parse::<Coord>().ok().map(|c| (c.lat, c.lng));
        assert_eq!(parse("55.75, 37.61"), Some((55.75, 37.61)));
        assert_eq!(parse("55.75 37.61"), Some((55.75, 37.61)));
        assert_eq!(parse("/w chan !g 10, 20"), Some((10.0, 20.0)));
        assert_eq!(parse("1e1, 2"), Some((10.0, 2.0)));
        assert_eq!(parse("91, 0"), None);
        assert_eq!(parse("nan, 0"), None);
        assert_eq!(parse("moscow"), None);
        assert_eq!(parse("1, 2, 3"), None);
    }

    #[test]
    fn distances_print_in_meters_then_kilometers() {
        let shown = |meters| Meters(meters).to_string();
        assert_eq!(shown(12.4), "12m");
        assert_eq!(shown(999.4), "999m");
        assert_eq!(shown(999.6), "1.0km");
        assert_eq!(shown(2449.0), "2.4km");
        assert_eq!(shown(18_250.0), "18km");
        assert_eq!(shown(1_234_400.0), "1,234km");
    }

    #[test]
    fn haversine_is_the_great_circle_distance() {
        let moscow = Coord::new(55.7558, 37.6173);
        let spb = Coord::new(59.9311, 30.3609);
        assert!((moscow.distance(&spb).0 - 631_740.823).abs() < 0.01);
        assert_eq!(moscow.distance(&moscow).0, 0.0);
    }
}
