use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use streakbot_core::{Bounds, Coord, MapId, View};
use streakbot_net::{Net, Policy, endpoint};

use crate::{Result, at};

const ROUNDS: usize = 5;
const GEOGUESSR: Policy = Policy {
    timeout: Duration::from_secs(15),
    ..Policy::named("GeoGuessr")
};

#[endpoint(POST "https://www.geoguessr.com/api/v3/games" -> Value, policy = GEOGUESSR)]
struct Create<'a> {
    #[header("cookie")]
    cookie: &'a str,
    #[json]
    game: Value,
}

#[endpoint(POST "https://www.geoguessr.com/api/v3/games/{token}", policy = GEOGUESSR)]
struct Guess<'a> {
    token: &'a str,
    #[header("cookie")]
    cookie: &'a str,
    #[json]
    guess: Value,
}

#[endpoint(GET "https://www.geoguessr.com/api/v3/games/{token}" -> Value, policy = GEOGUESSR)]
struct Fetch<'a> {
    token: &'a str,
    #[header("cookie")]
    cookie: &'a str,
}

/// The GeoGuessr account the bot plays with, authenticated by its `_ncfa` cookie.
pub struct GeoGuessr {
    pub net: Net,
    pub ncfa: String,
}

/// One GeoGuessr round location: GeoGuessr's id for its pano when it has one, where it is and the camera
/// GeoGuessr chose.
#[derive(Clone, Debug, Deserialize)]
pub struct GameRound {
    #[serde(rename = "panoId")]
    pub pano: Option<String>,
    #[serde(flatten)]
    pub coord: Coord,
    #[serde(flatten)]
    pub view: View,
}

/// A game played through: the box its map's locations lie in, and its five rounds.
#[derive(Clone, Debug, Deserialize)]
pub struct Game {
    pub bounds: Bounds,
    pub rounds: Vec<GameRound>,
}

impl GeoGuessr {
    /// Creates a game on `map` and plays it through, so all five of its rounds are known.
    pub async fn play(&self, map: &MapId) -> Result<Game> {
        let cookie = &format!("_ncfa={}", self.ncfa);
        let game = json!({
            "map": map,
            "type": "standard",
            "timeLimit": 0,
            "forbidMoving": true,
            "forbidZooming": true,
            "forbidRotating": true,
        });
        let mut raw = self.net.run(Create { cookie, game }).await?;
        let token: String = at(&raw, "/token", "a game token")?;
        let token = token.as_str();
        for _ in 0..ROUNDS {
            let guess = json!({"token": token, "lat": 0, "lng": 0, "timedOut": false, "stepsCount": 0});
            self.net.run(Guess { token, cookie, guess }).await?;
            raw = self.net.run(Fetch { token, cookie }).await?;
        }
        tracing::info!("Burned all {ROUNDS} rounds for game {token}");
        at(&raw, "", "rounds and bounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_played_game_has_its_bounds_and_rounds() {
        let raw = json!({
            "token": "abc", "map": "645fee824b5a2a4652553378", "mapName": "An Arbitrary Russia",
            "bounds": {"min": {"lat": 41.7, "lng": 19.9}, "max": {"lat": 69.6, "lng": 160.9}},
            "rounds": [
                {"panoId": "7069307a556b787948452d4f77494c34706770575067", "lat": 55.75, "lng": 37.6, "heading": 90, "pitch": 0.0, "zoom": 0},
                {"panoId": null, "lat": 1, "lng": 2, "heading": 3.5, "pitch": -1, "zoom": 0},
            ],
        });
        let Game { bounds, rounds } = at(&raw, "", "rounds and bounds").unwrap();
        assert_eq!(bounds.max, Coord::new(69.6, 160.9));
        assert_eq!(
            rounds[0].pano.as_deref(),
            Some("7069307a556b787948452d4f77494c34706770575067")
        );
        assert_eq!((rounds[0].view.heading, rounds[0].view.pitch), (90.0, 0.0));
        assert!(rounds[1].pano.is_none());
    }
}
