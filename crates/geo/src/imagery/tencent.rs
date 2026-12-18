use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use streakbot_core::{Coord, View};
use streakbot_net::{Net, Policy, endpoint};

use super::china::gcj02;
use super::{Imagery, lenient};
use crate::sphere::{Sphere, Tile};
use crate::{GeoError, Result, at};

const METADATA: Policy = Policy::named("Tencent metadata");
const TILES: Policy = Policy::named("Tencent tiles");
const SEARCH_RADIUS_M: u32 = 100;

#[endpoint(
    GET "https://sv.map.qq.com/xf?lat={lat:.6}&lng={lng:.6}&r={SEARCH_RADIUS_M}&output=json",
    policy = METADATA
)]
struct Near {
    lat: f64,
    lng: f64,
}

#[endpoint(GET "https://sv.map.qq.com/sv?svid={id}&output=json", policy = METADATA)]
struct Named<'a> {
    id: &'a str,
}

#[endpoint(GET "https://sv0.map.qq.com/tile?svid={id}&x={col}&y={row}&level={level}&from=web", policy = TILES)]
struct TencentTile<'a> {
    id: &'a str,
    level: u32,
    col: u32,
    row: u32,
}

#[derive(Deserialize)]
struct Basic {
    #[serde(deserialize_with = "lenient")]
    dir: f64,
    #[serde(deserialize_with = "lenient")]
    tile_width: f64,
    #[serde(deserialize_with = "lenient")]
    tile_height: f64,
    #[serde(deserialize_with = "lenient")]
    ln: f64,
    #[serde(flatten)]
    levels: serde_json::Map<String, Value>,
}

/// A Tencent street view scene: its id, the finest level it serves with that level's tile size and grid, and the
/// heading at the image's center, which faces the way the car drove.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tencent {
    id: String,
    level: u32,
    tile: [u32; 2],
    tiles: [u32; 2],
    heading: f64,
}

/// Tencent answers in GBK; the fields read here are ASCII, so anything else is dropped before parsing.
fn json(bytes: &[u8]) -> Result<Value> {
    serde_json::from_str(&String::from_utf8_lossy(bytes)).map_err(|_| GeoError::Shape("JSON"))
}

impl Tencent {
    fn read(id: &str, metadata: &Value) -> Result<Tencent> {
        let basic: Basic = at(metadata, "/detail/basic", "scene basics")?;
        let level = (basic.ln as u32).checked_sub(1).ok_or(GeoError::Shape("image levels"))?;
        let grid = basic.levels.get(&format!("level{level}")).and_then(Value::as_str);
        let [rows, cols] = grid
            .and_then(|grid| grid.split_once('*'))
            .and_then(|(rows, cols)| Some([rows.parse().ok()?, cols.parse().ok()?]))
            .filter(|counts: &[u32; 2]| counts.iter().all(|count| *count > 0))
            .ok_or(GeoError::Shape("a tile grid"))?;
        Ok(Tencent {
            id: id.to_owned(),
            level,
            tile: [basic.tile_width as u32, basic.tile_height as u32],
            tiles: [cols, rows],
            heading: basic.dir,
        })
    }
}

impl Imagery for Tencent {
    async fn by_id(net: &Net, id: &str, _: &Coord) -> Result<Tencent> {
        Tencent::read(id, &json(&net.run(Named { id }).await?)?)
    }

    async fn by_coords(net: &Net, coord: &Coord) -> Result<Tencent> {
        let [lng, lat] = gcj02(coord);
        let found = json(&net.run(Near { lat, lng }).await?)?;
        let id: String = at(&found, "/detail/svid", "a nearby scene")?;
        if id.is_empty() {
            return Err(GeoError::Shape("a nearby scene"));
        }
        Tencent::by_id(net, &id, coord).await
    }

    fn sphere(&self) -> Result<Sphere> {
        Sphere::grid(self.tiles, self.tile)
    }

    async fn tile(&self, net: &Net, Tile { col, row }: Tile) -> Result<Bytes> {
        let (id, level) = (&self.id, self.level);
        Ok(net.run(TencentTile { id, level, col, row }).await?)
    }

    fn heading(&self) -> f64 {
        self.heading
    }

    fn drove(&self) -> Option<f64> {
        Some(self.heading)
    }

    fn link(&self, coord: &Coord, _: &View) -> String {
        format!(
            "https://qq-map.netlify.app/#base=roadmap&zoom=18&center={}%2C{}&pano={}&heading={}&pitch=0&svz=0",
            coord.lat, coord.lng, self.id, self.heading
        )
    }
}

impl fmt::Display for Tencent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_finest_level_from_a_gbk_answer() {
        let mut answer = br#"{"detail":{"basic":{"svid":"10011059150713114537800","dir":"87","tile_width":"512",
            "tile_height":"512","level0":"4*8","level1":"8*16","ln":"2","append_addr":""#
            .to_vec();
        answer.extend_from_slice(&[0xb6, 0xab, 0xb3, 0xa4]);
        answer.extend_from_slice(br#""}}}"#);
        let tencent = Tencent::read("10011059150713114537800", &json(&answer).unwrap()).unwrap();
        assert_eq!(
            tencent,
            Tencent {
                id: "10011059150713114537800".into(),
                level: 1,
                tile: [512, 512],
                tiles: [16, 8],
                heading: 87.0,
            }
        );
        assert_eq!(tencent.sphere().unwrap(), Sphere::whole([8192, 4096], [512, 512]).unwrap());
    }
}
