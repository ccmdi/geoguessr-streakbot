use serde::{Deserialize, Serialize};
use streakbot_core::{Bounds, Coord, Regions, View};
use streakbot_geo::{Pano, Round};
use streakbot_store::Location;

/// What a location needs beyond its place and answer to be shown again.
#[derive(Serialize, Deserialize)]
struct Scene {
    pano: Pano,
    view: View,
}

/// The location a round is played at, its region by stable id in its preset.
pub fn location(round: &Round, regions: &Regions) -> Location {
    let scene = Scene {
        pano: round.pano.clone(),
        view: round.view.clone(),
    };
    Location {
        id: None,
        provider: round.pano.provider(),
        pano: round.pano.id(),
        lat: round.coord.lat,
        lng: round.coord.lng,
        preset: regions.preset.clone(),
        region: regions[round.region].id.clone(),
        locality: round.locality.clone(),
        scene: serde_json::to_string(&scene).ok(),
    }
}

/// The round a stored location shows, scored within `bounds`, if it kept its scene and `regions` still know its
/// region.
pub fn round(location: &Location, bounds: &Bounds, regions: &Regions) -> Option<Round> {
    if location.preset != regions.preset {
        return None;
    }
    let Scene { pano, view } = serde_json::from_str(location.scene.as_deref()?).ok()?;
    Some(Round {
        pano,
        view,
        coord: Coord::new(location.lat, location.lng),
        region: regions.by_id(&location.region)?,
        locality: location.locality.clone(),
        bounds: bounds.clone(),
    })
}

#[cfg(test)]
mod tests {
    use streakbot_core::Provider;

    use super::*;
    use crate::game::state::tests::regions;

    #[test]
    fn a_location_names_its_provider_and_round_trips_through_text() {
        let regions = regions();
        let round = Round {
            pano: serde_json::from_value(serde_json::json!({
                "provider": "yandex", "id": "1310792942_684866860_23_1717916340", "key": "V6YEeBqL2yiz", "zoom": 1,
                "size": [7168, 2478], "origin": 155.88,
            }))
            .unwrap(),
            view: View {
                heading: 0.0,
                pitch: 0.0,
                zoom: 0.0,
            },
            coord: Coord::new(55.7558, 37.6173),
            region: regions.resolve("Moscow").unwrap(),
            locality: Some("Moscow".into()),
            bounds: crate::game::state::tests::bounds(),
        };
        let location = location(&round, &regions);
        assert_eq!(
            (location.provider, location.pano.as_str()),
            (Provider::Yandex, "1310792942_684866860_23_1717916340")
        );
        assert_eq!(super::round(&location, &round.bounds, &regions), Some(round.clone()));
        let elsewhere = Location {
            preset: "countries".into(),
            ..location
        };
        assert_eq!(super::round(&elsewhere, &round.bounds, &regions), None);
    }
}
