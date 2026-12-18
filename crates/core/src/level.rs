/// What a map's answer names: the country a round is in, or its first-level subdivision (state, oblast, province).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Country,
    Subdivision,
}

impl Level {
    /// The OpenStreetMap `admin_level` of the boundary that names the answer.
    pub fn admin_level(self) -> u8 {
        match self {
            Level::Country => 2,
            Level::Subdivision => 4,
        }
    }
}
