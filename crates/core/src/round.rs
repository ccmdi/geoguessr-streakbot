use crate::{Coord, RegionId, Regions};

/// What a player typed after `!g`: exact coordinates (a 5k attempt) or a region name.
#[derive(Clone, Debug, PartialEq)]
pub enum Guess {
    Spot(Coord),
    Region(RegionId),
}

impl Guess {
    pub fn read(text: &str, regions: &Regions) -> Option<Guess> {
        text.parse::<Coord>()
            .map(Guess::Spot)
            .ok()
            .or_else(|| regions.resolve(text).map(Guess::Region))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regions() -> Regions {
        Regions::parse(r#"[{"id": "RU-MOW", "name": "Moscow", "aliases": ["MOW"]}]"#).unwrap()
    }

    #[test]
    fn guesses_read_coordinates_before_names() {
        let regions = regions();
        assert!(matches!(Guess::read("55.7, 37.6", &regions), Some(Guess::Spot(_))));
        assert!(matches!(Guess::read("MOW", &regions), Some(Guess::Region(_))));
        assert_eq!(Guess::read("atlantis", &regions), None);
    }
}
