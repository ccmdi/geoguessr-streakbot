use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use streakbot_core::{Coord, View};
use streakbot_net::{Net, Policy, endpoint};

use super::china::{bd09, bd09mc, gcj02};
use super::Imagery;
use crate::sphere::{Sphere, Tile};
use crate::{GeoError, Result, at};

const METADATA: Policy = Policy::named("Baidu metadata");
const TILES: Policy = Policy::named("Baidu tiles");
const TILE: u32 = 512;

#[endpoint(GET "https://mapsv0.bdimg.com/?qt=qsdata&x={x:.2}&y={y:.2}" -> Value, policy = METADATA)]
struct Near {
    x: f64,
    y: f64,
}

#[endpoint(GET "https://mapsv0.bdimg.com/?qt=sdata&pc=1&sid={id}" -> Value, policy = METADATA)]
struct Named<'a> {
    id: &'a str,
}

#[endpoint(GET "https://mapsv0.bdimg.com/?qt=pdata&sid={id}&pos={row}_{col}&z={z}", policy = TILES)]
struct BaiduTile<'a> {
    id: &'a str,
    z: u32,
    col: u32,
    row: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Record {
    heading: f64,
    img_layer: Vec<Layer>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Layer {
    block_x: u32,
    block_y: u32,
    img_level: u32,
}

/// A Baidu panorama: its id, the finest image level it serves with that level's tile grid, and the heading the car
/// drove, which sits a quarter turn right of the image's center.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Baidu {
    id: String,
    level: u32,
    tiles: [u32; 2],
    heading: f64,
}

impl Baidu {
    fn read(id: &str, metadata: &Value) -> Result<Baidu> {
        let record: Record = at(metadata, "/content/0", "a panorama record")?;
        let finest = record
            .img_layer
            .iter()
            .max_by_key(|layer| layer.img_level)
            .filter(|layer| layer.block_x > 0 && layer.block_y > 0)
            .ok_or(GeoError::Shape("image levels"))?;
        Ok(Baidu {
            id: id.to_owned(),
            level: finest.img_level,
            tiles: [finest.block_x, finest.block_y],
            heading: record.heading,
        })
    }
}

impl Imagery for Baidu {
    async fn by_id(net: &Net, id: &str, _: &Coord) -> Result<Baidu> {
        Baidu::read(id, &net.run(Named { id }).await?)
    }

    async fn by_coords(net: &Net, coord: &Coord) -> Result<Baidu> {
        let [x, y] = bd09mc(bd09(gcj02(coord)));
        let found = net.run(Near { x, y }).await?;
        let id: String = at(&found, "/content/id", "a nearby panorama")?;
        Baidu::by_id(net, &id, coord).await
    }

    fn sphere(&self) -> Result<Sphere> {
        Sphere::grid(self.tiles, [TILE; 2])
    }

    async fn tile(&self, net: &Net, Tile { col, row }: Tile) -> Result<Bytes> {
        let z = self.level + 1;
        Ok(net.run(BaiduTile { id: &self.id, z, col, row }).await?)
    }

    fn heading(&self) -> f64 {
        self.heading - 90.0
    }

    fn drove(&self) -> Option<f64> {
        Some(self.heading)
    }

    fn link(&self, _: &Coord, view: &View) -> String {
        format!(
            "https://map.baidu.com/?newmap=1&shareurl=1&panotype=street&l=21&tn=B_NORMAL_MAP&sc=0\
             &panoid={id}&pid={id}&heading={heading}&pitch={pitch}",
            id = self.id,
            heading = self.heading,
            pitch = view.pitch,
        )
    }
}

impl fmt::Display for Baidu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::Look;

    fn observed() -> Baidu {
        let metadata = json!({"content": [{"ID": "09002200122212301014578111C", "X": 1295817272, "Y": 482577473,
            "Heading": 267.4, "MoveDir": 267.4, "NorthDir": 2.6, "ImgLayer": [
                {"BlockX": 2, "BlockY": 1, "ImgFormat": "jpg", "ImgLevel": 1},
                {"BlockX": 16, "BlockY": 8, "ImgFormat": "jpg", "ImgLevel": 4},
                {"BlockX": 8, "BlockY": 4, "ImgFormat": "jpg", "ImgLevel": 3}]}], "result": {"error": 0}});
        Baidu::read("09002200122212301014578111C", &metadata).unwrap()
    }

    #[test]
    fn reads_the_finest_level_and_its_grid() {
        let baidu = observed();
        assert_eq!((baidu.level, baidu.tiles), (4, [16, 8]));
        assert_eq!(baidu.sphere().unwrap(), Sphere::whole([8192, 4096], [512, 512]).unwrap());
    }

    #[test]
    fn the_image_center_is_a_quarter_turn_left_of_the_drive() {
        let baidu = observed();
        assert!((baidu.heading() - 177.4).abs() < 1e-9);
        let view = View {
            heading: 0.0,
            pitch: 3.0,
            zoom: 0.0,
        };
        assert_eq!(baidu.look(&view), Look { heading: 267.4, pitch: 3.0 });
    }
}
