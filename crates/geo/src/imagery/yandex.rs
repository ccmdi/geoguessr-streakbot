use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use streakbot_core::{Coord, View};
use streakbot_net::{Net, Policy, endpoint};

use super::{Imagery, Look};
use crate::sphere::{Sphere, Tile};
use crate::{GeoError, Result, at};

const METADATA: Policy = Policy::named("Yandex metadata");
const TILES: Policy = Policy::named("Yandex tiles");
const TILE: u32 = 256;

#[endpoint(
    GET "https://api-maps.yandex.com/services/panoramas/1.x/?l=stv&lang=en_US&origin=userAction&provider=streetview&ll={lng}%2C{lat}" -> Value,
    policy = METADATA
)]
struct Near<'a> {
    lat: &'a f64,
    lng: &'a f64,
}

#[endpoint(
    GET "https://api-maps.yandex.com/services/panoramas/1.x/?l=stv&lang=en_US&origin=userAction&provider=streetview&oid={id}" -> Value,
    policy = METADATA
)]
struct Named<'a> {
    id: &'a str,
}

#[endpoint(GET "https://pano.maps.yandex.net/{key}/{zoom}.{col}.{row}", policy = TILES)]
struct YandexTile<'a> {
    key: &'a str,
    zoom: u8,
    col: u32,
    row: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Panorama {
    #[serde(rename = "panoramaId")]
    id: String,
    images: Images,
    equirectangular_projection: Projection,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Images {
    #[serde(rename = "imageId")]
    key: String,
    zooms: Vec<Zoom>,
}

#[derive(Deserialize)]
struct Zoom {
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Projection {
    origin: (f64, f64),
}

/// A Yandex panorama: its id, the key its tiles are served under, the zoom it renders at, the image size there
/// and the heading at the image's left edge. Its images hang from the zenith and stop short of the nadir.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Yandex {
    id: String,
    key: String,
    zoom: u8,
    size: [u32; 2],
    origin: f64,
}

impl Yandex {
    /// Reads the panorama at zoom 1 when Yandex offers more than four zoom levels, else at zoom 0.
    fn read(found: &Value) -> Result<Yandex> {
        let panorama: Panorama = at(found, "/data/Data", "panorama data")?;
        let zoom = u8::from(panorama.images.zooms.len() > 4);
        let level = panorama
            .images
            .zooms
            .get(usize::from(zoom))
            .filter(|level| level.width > 0 && level.height > 0)
            .ok_or(GeoError::Shape("zoom levels"))?;
        Ok(Yandex {
            id: panorama.id,
            key: panorama.images.key,
            zoom,
            size: [level.width, level.height],
            origin: panorama.equirectangular_projection.origin.0,
        })
    }
}

impl Imagery for Yandex {
    async fn by_id(net: &Net, id: &str, _: &Coord) -> Result<Yandex> {
        Yandex::read(&net.run(Named { id }).await?)
    }

    async fn by_coords(net: &Net, coord: &Coord) -> Result<Yandex> {
        Yandex::read(
            &net.run(Near {
                lat: &coord.lat,
                lng: &coord.lng,
            })
            .await?,
        )
    }

    fn sphere(&self) -> Result<Sphere> {
        Sphere::hanging(self.size, [TILE, TILE])
    }

    async fn tile(&self, net: &Net, Tile { col, row }: Tile) -> Result<Bytes> {
        let (key, zoom) = (&self.key, self.zoom);
        Ok(net.run(YandexTile { key, zoom, col, row }).await?)
    }

    fn heading(&self) -> f64 {
        self.origin + 180.0
    }

    /// Yandex rounds face the image's seam, a little up at zoom 1.
    fn look(&self, _: &View) -> Look {
        Look {
            heading: self.origin,
            pitch: if self.zoom == 1 { 5.0 } else { 0.0 },
        }
    }

    fn link(&self, coord: &Coord, _: &View) -> String {
        let (lat, lng, id) = (&coord.lat, &coord.lng, &self.id);
        format!(
            "https://yandex.com/maps/?l=stv%2Csta&ll={lng}%2C{lat}&panorama%5Bdirection%5D={direction}%2C0\
             &panorama%5Bfull%5D=true&panorama%5Bid%5D={id}&panorama%5Bpoint%5D={lng}%2C{lat}",
            direction = self.origin,
        )
    }
}

impl fmt::Display for Yandex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn observed(zooms: Value) -> Value {
        json!({"status": "success", "data": {"Data": {
            "panoramaId": "1310792942_684866860_23_1717916340",
            "EquirectangularProjection": {"Origin": [155.88, 27.7582]},
            "Images": {"imageId": "V6YEeBqL2yiz", "Zooms": zooms, "Tiles": {"width": 256, "height": 256}}}}})
    }

    #[test]
    fn reads_zoom_1_when_there_are_more_than_four() {
        let yandex = Yandex::read(&observed(json!([
            {"level": 0, "width": 17664, "height": 6108}, {"level": 1, "width": 7168, "height": 2478},
            {"level": 2, "width": 3584, "height": 1239}, {"level": 3, "width": 1792, "height": 619},
            {"level": 4, "width": 512, "height": 177}])))
        .unwrap();
        assert_eq!(
            yandex,
            Yandex {
                id: "1310792942_684866860_23_1717916340".into(),
                key: "V6YEeBqL2yiz".into(),
                zoom: 1,
                size: [7168, 2478],
                origin: 155.88,
            }
        );
        assert_eq!(yandex.sphere().unwrap(), Sphere { size: [7168, 2478], tile: [256, 256], height: 3584 });
        let zoom0 = Yandex::read(&observed(json!([{"width": 5632, "height": 1877}, {"width": 3584, "height": 1194}])));
        assert_eq!(zoom0.unwrap().size, [5632, 1877]);
        assert!(Yandex::read(&observed(json!([{"width": 0, "height": 0}]))).is_err());
    }

    #[test]
    fn rounds_face_the_seam_and_the_compass_agrees() {
        let yandex = Yandex::read(&observed(json!([{"width": 5632, "height": 1877}]))).unwrap();
        let view = View {
            heading: 90.0,
            pitch: -2.0,
            zoom: 0.0,
        };
        let look = yandex.look(&view);
        assert_eq!(look, Look { heading: 155.88, pitch: 0.0 });
        assert_eq!((look.heading - yandex.heading()).rem_euclid(360.0), 180.0);
        assert!(yandex.link(&Coord::new(55.0, 37.0), &view).contains("panorama%5Bdirection%5D=155.88%2C0"));
    }
}
