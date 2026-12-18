use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use streakbot_core::{Coord, View};
use streakbot_net::{Net, Policy, endpoint};

use super::{Imagery, lenient};
use crate::sphere::{Sphere, Tile};
use crate::{Result, at};

const METADATA: Policy = Policy::named("Kakao metadata");
const TILES: Policy = Policy::named("Kakao tiles");
const SEARCH_RADIUS_M: u32 = 35;
/// The HD level: 16x8 tiles of 512 pixels.
const COLS: u32 = 16;
const TILE: u32 = 512;

#[endpoint(
    GET "https://rv.map.kakao.com/roadview-search/v2/nodes?PX={lng}&PY={lat}&RAD={SEARCH_RADIUS_M}&PAGE_SIZE=1&INPUT=wgs&TYPE=w&SERVICE=glpano" -> Value,
    policy = METADATA
)]
struct Near {
    lat: f64,
    lng: f64,
}

#[endpoint(GET "https://rv.map.kakao.com/roadview-search/v2/node/{id}?SERVICE=glpano" -> Value, policy = METADATA)]
struct Named<'a> {
    id: &'a str,
}

#[endpoint(GET "https://map0.daumcdn.net/map_roadview{path}_HD1/{name}_HD1_{index:03}.jpg", policy = TILES)]
struct KakaoTile<'a> {
    path: &'a str,
    name: &'a str,
    index: u32,
}

/// A Kakao roadview pano: its id, the path its images are served under, and the heading the car drove, which
/// sits at the image's seam.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kakao {
    id: u64,
    #[serde(rename = "img_path")]
    path: String,
    #[serde(rename = "angle", deserialize_with = "lenient")]
    heading: f64,
}

impl Imagery for Kakao {
    async fn by_id(net: &Net, id: &str, _: &Coord) -> Result<Kakao> {
        at(&net.run(Named { id }).await?, "/street_view/street", "a roadview node")
    }

    async fn by_coords(net: &Net, coord: &Coord) -> Result<Kakao> {
        let (lat, lng) = (coord.lat, coord.lng);
        at(
            &net.run(Near { lat, lng }).await?,
            "/street_view/streetList/0",
            "a nearby roadview node",
        )
    }

    fn sphere(&self) -> Result<Sphere> {
        Sphere::grid([COLS, COLS / 2], [TILE; 2])
    }

    async fn tile(&self, net: &Net, Tile { col, row }: Tile) -> Result<Bytes> {
        let path = &self.path;
        let name = path.rsplit('/').next().unwrap_or(path);
        let index = row * COLS + col + 1;
        Ok(net.run(KakaoTile { path, name, index }).await?)
    }

    fn heading(&self) -> f64 {
        self.heading + 180.0
    }

    fn drove(&self) -> Option<f64> {
        Some(self.heading)
    }

    fn link(&self, _: &Coord, _: &View) -> String {
        format!(
            "https://map.kakao.com/?map_type=TYPE_MAP&map_attribute=ROADVIEW&panoid={}&pan={}",
            self.id, self.heading
        )
    }
}

impl fmt::Display for Kakao {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.id)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn reads_nodes_whether_angles_are_text_or_numbers() {
        let node = json!({"id": 1050215194, "angle": "270.2",
            "img_path": "/2015/09/1013588/2_100269_1013588_20150930032206", "wgsx": 126.978032177228});
        let kakao: Kakao = serde_json::from_value(node).unwrap();
        assert_eq!(kakao.heading, 270.2);
        assert_eq!(kakao.heading(), 450.2);
        let listed: Kakao = serde_json::from_value(json!({"id": 1, "angle": 179.6, "img_path": "/a/b"})).unwrap();
        assert_eq!(listed.heading, 179.6);
    }

    #[test]
    fn hd_tiles_count_from_one_row_by_row() {
        let sphere = Sphere::whole([8192, 4096], [512, 512]).unwrap();
        assert_eq!(sphere.slots(), 128);
        assert_eq!(sphere.tile(127), Tile { col: 15, row: 7 });
    }
}
