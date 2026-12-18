use serde::Deserialize;
use streakbot_core::{Coord, Level, Map, RegionId, Regions};
use streakbot_net::{Net, Policy, endpoint};

use crate::{GeoError, Result};

const BIGDATACLOUD: Policy = Policy::named("BigDataCloud");

#[endpoint(
    GET "https://api-bdc.net/data/reverse-geocode?latitude={lat}&longitude={lng}&key={key}" -> Reverse,
    policy = BIGDATACLOUD
)]
struct Lookup<'a> {
    lat: &'a f64,
    lng: &'a f64,
    key: &'a str,
}

/// BigDataCloud reverse geocoding, resolved to a region at a map's level by ISO code, then by Wikidata id.
pub struct Geocoder {
    pub net: Net,
    pub key: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub region: RegionId,
    pub locality: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Reverse {
    locality: Option<String>,
    country_code: Option<String>,
    principal_subdivision_code: Option<String>,
    #[serde(default)]
    locality_info: LocalityInfo,
}

#[derive(Deserialize, Default)]
struct LocalityInfo {
    #[serde(default)]
    administrative: Vec<Admin>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Admin {
    name: Option<String>,
    admin_level: Option<u8>,
    wikidata_id: Option<String>,
}

impl Reverse {
    /// The ISO code of the answer at `level`: ISO 3166-1 alpha-2 for a country, ISO 3166-2 for a subdivision.
    fn code(&self, level: Level) -> Option<&str> {
        match level {
            Level::Country => self.country_code.as_deref(),
            Level::Subdivision => self.principal_subdivision_code.as_deref(),
        }
    }

    fn boundaries(&self, level: Level) -> impl Iterator<Item = &Admin> {
        self.locality_info
            .administrative
            .iter()
            .filter(move |admin| admin.admin_level == Some(level.admin_level()))
    }

    fn place(self, regions: &Regions, level: Level) -> Result<Place> {
        let by_iso = self.code(level).and_then(|code| regions.by_iso(code));
        let by_wikidata = || {
            self.boundaries(level)
                .find_map(|admin| regions.by_wikidata(admin.wikidata_id.as_deref()?))
        };
        match by_iso.or_else(by_wikidata) {
            Some(region) => Ok(Place {
                region,
                locality: self.locality,
            }),
            None => Err(GeoError::Unresolved(format!(
                "{:?}",
                self.boundaries(level)
                    .map(|admin| (&admin.name, &admin.wikidata_id))
                    .collect::<Vec<_>>()
            ))),
        }
    }
}

impl Geocoder {
    /// The region of `map`'s preset a coordinate lies in, at the map's level.
    pub async fn place(&self, coord: &Coord, map: &Map) -> Result<Place> {
        let unauthorized = GeoError::Unauthorized(BIGDATACLOUD.name);
        if self.key.is_empty() {
            return Err(unauthorized);
        }
        let lookup = Lookup {
            lat: &coord.lat,
            lng: &coord.lng,
            key: &self.key,
        };
        match self.net.run(lookup).await {
            Err(streakbot_net::Error::Status { status: 401 | 403, .. }) => Err(unauthorized),
            reverse => reverse?.place(&map.preset.regions(), map.preset.level),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REGIONS: &str = r#"[
        {"id": "RU-RYA", "name": "Ryazan Oblast", "aliases": ["Ryazan"], "iso": "RU-RYA", "wikidata": "Q2753"},
        {"id": "RU-MOW", "name": "Moscow", "aliases": ["MOW"], "iso": "RU-MOW", "wikidata": "Q649"}
    ]"#;

    fn reverse(json: serde_json::Value) -> Reverse {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn resolves_by_iso_code_first() {
        let regions = Regions::parse(REGIONS).unwrap();
        let place = reverse(serde_json::json!({
            "locality": "Ryazan", "principalSubdivisionCode": "RU-RYA",
            "localityInfo": {"administrative": [{"name": "Moscow", "adminLevel": 4, "wikidataId": "Q649"}]}
        }))
        .place(&regions, Level::Subdivision)
        .unwrap();
        assert_eq!(
            place,
            Place {
                region: regions.resolve("ryazan").unwrap(),
                locality: Some("Ryazan".into())
            }
        );
    }

    #[test]
    fn falls_back_to_the_first_known_level_four_wikidata_id() {
        let regions = Regions::parse(REGIONS).unwrap();
        let place = reverse(serde_json::json!({
            "principalSubdivisionCode": "RU-XX",
            "localityInfo": {"administrative": [
                {"name": "Russia", "adminLevel": 2, "wikidataId": "Q2753"},
                {"name": "Nowhere", "adminLevel": 4, "wikidataId": "Q1"},
                {"name": "Moscow", "adminLevel": 4, "wikidataId": "Q649"}
            ]}
        }))
        .place(&regions, Level::Subdivision)
        .unwrap();
        assert_eq!(
            place,
            Place {
                region: regions.resolve("moscow").unwrap(),
                locality: None
            }
        );
    }

    #[test]
    fn unresolved_lists_the_level_four_candidates() {
        let regions = Regions::parse(REGIONS).unwrap();
        let error = reverse(serde_json::json!({
            "principalSubdivisionCode": "UA-43",
            "localityInfo": {"administrative": [{"name": "Crimea", "adminLevel": 4, "wikidataId": "Q7835"}]}
        }))
        .place(&regions, Level::Subdivision)
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            r#"no region matches [(Some("Crimea"), Some("Q7835"))]"#
        );
    }

    #[test]
    fn a_country_map_reads_the_country_code_then_the_level_two_wikidata_id() {
        let countries = Regions::parse(
            r#"[{"id": "RU", "name": "Russia", "iso": "RU", "wikidata": "Q159"}, {"id": "UA", "name": "Ukraine", "iso": "UA", "wikidata": "Q212"}]"#,
        )
        .unwrap();
        let at = |json| reverse(json).place(&countries, Level::Country).unwrap().region;
        assert_eq!(
            at(serde_json::json!({"countryCode": "RU", "principalSubdivisionCode": "RU-MOW"})),
            countries.resolve("russia").unwrap()
        );
        assert_eq!(
            at(serde_json::json!({"localityInfo": {"administrative": [
                {"name": "Moscow", "adminLevel": 4, "wikidataId": "Q159"},
                {"name": "Ukraine", "adminLevel": 2, "wikidataId": "Q212"}
            ]}})),
            countries.resolve("ukraine").unwrap()
        );
    }
}
