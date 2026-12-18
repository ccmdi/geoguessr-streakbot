use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use streakbot_core::{Coord, View};
use streakbot_net::{Net, Policy, endpoint};

use super::{Imagery, Look};
use crate::sphere::{Sphere, Tile};
use crate::{GeoError, Result, at};

const SEARCH_RADIUS_M: u32 = 100;
const ZOOM: u8 = 4;
const GEN3_WIDTH: u32 = 6656;
const METADATA: Policy = Policy::named("Street View metadata");
const TILES: Policy = Policy::named("Street View tiles");

#[endpoint(
    POST "https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1.MapsJsInternalService/{method}" -> Value,
    policy = METADATA,
    idempotent
)]
struct MapsJs {
    method: &'static str,
    #[body("application/json+protobuf")]
    body: String,
}

#[endpoint(
    GET "https://geo0.ggpht.com/cbk?cb_client=apiv3&panoid={pano}&output=tile&zoom={ZOOM}&x={col}&y={row}",
    policy = TILES
)]
struct GoogleTile<'a> {
    pano: &'a str,
    col: u32,
    row: u32,
}

/// A Street View pano: its id, its image size at zoom 4 and the heading at the image's center.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Google {
    id: String,
    size: [u32; 2],
    heading: f64,
}

impl Google {
    async fn metadata(net: &Net, id: &str) -> Result<Google> {
        let request = json!([
            ["apiv3", null, null, null, "US", null, null, null, null, null, [[0]]],
            ["en", "US"],
            [[[2, id]]],
            [[1, 2, 3, 4, 8, 6]]
        ]);
        let body = request.to_string();
        let metadata = net
            .run(MapsJs {
                method: "GetMetadata",
                body,
            })
            .await?;
        Google::read(id, &metadata)
    }

    fn read(id: &str, metadata: &Value) -> Result<Google> {
        let [height, width] = at::<[u32; 2]>(metadata, "/1/0/2/3/0/4/0", "zoom 4 dimensions")?;
        if height == 0 || width == 0 {
            return Err(GeoError::Shape("nonzero dimensions"));
        }
        Ok(Google {
            id: id.to_owned(),
            size: [width, height],
            heading: at(metadata, "/1/0/5/0/1/2/0", "a driving direction")?,
        })
    }
}

impl Imagery for Google {
    async fn by_id(net: &Net, id: &str, _: &Coord) -> Result<Google> {
        Google::metadata(net, id).await
    }

    async fn by_coords(net: &Net, coord: &Coord) -> Result<Google> {
        let body = format!(
            r#"[["apiv3"],[[null,null,{},{}],{SEARCH_RADIUS_M}],null,[[2,6]]]"#,
            coord.lat, coord.lng
        );
        let found = net
            .run(MapsJs {
                method: "SingleImageSearch",
                body,
            })
            .await?;
        let id: String = at(&found, "/1/1/1", "a pano id")?;
        Google::metadata(net, &id).await
    }

    fn sphere(&self) -> Result<Sphere> {
        Sphere::whole(self.size, [512, 512])
    }

    async fn tile(&self, net: &Net, Tile { col, row }: Tile) -> Result<Bytes> {
        Ok(net.run(GoogleTile { pano: &self.id, col, row }).await?)
    }

    fn heading(&self) -> f64 {
        self.heading
    }

    /// Gen 3 cars carry their antenna on a mast behind the camera, 30 degrees below the horizon.
    fn antenna(&self) -> Option<Look> {
        (self.size[0] == GEN3_WIDTH).then_some(Look {
            heading: self.heading + 180.0,
            pitch: -30.0,
        })
    }

    fn link(&self, coord: &Coord, view: &View) -> String {
        format!(
            "https://www.google.com/maps/@{lat},{lng},3a,90y,{heading}h,{tilt}t/data=!3m7!1e1!3m5!1s{id}!2e0\
             !6shttps:%2F%2Fstreetviewpixels-pa.googleapis.com%2Fv1%2Fpanoid%3D{id}%26!7i13312!8i6656",
            lat = coord.lat,
            lng = coord.lng,
            id = self.id,
            heading = view.heading,
            tilt = 90.0 - view.pitch,
        )
    }
}

impl fmt::Display for Google {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn google(width: u32) -> Google {
        Google {
            id: "abc".into(),
            size: [width, width / 2],
            heading: 100.0,
        }
    }

    #[test]
    fn metadata_reads_the_observed_response() {
        let levels = json!([
            [[256, 512]],
            [[512, 1024]],
            [[1024, 2048]],
            [[2048, 4096]],
            [[4096, 8192]],
            [[8192, 16384]]
        ]);
        let place = json!([
            [null, null, 55.0, 37.0],
            [150.0, null, 112.5],
            [156.37231, 90.35452, 359.16245],
            null,
            "RU"
        ]);
        let pano = json!([
            [1],
            null,
            [2, 2, [8192, 16384], [levels, [512, 512]]],
            null,
            null,
            [[null, place]]
        ]);
        let google = Google::read("abc", &json!([[0], [pano]])).unwrap();
        assert_eq!(google, Google {
            id: "abc".into(),
            size: [8192, 4096],
            heading: 156.37231
        });
    }

    #[test]
    fn empty_images_are_refused() {
        let empty = json!([[0], [[[1], null, [2, 2, [0, 0], [[[], [], [], [], [[0, 8192]]]]], null, null, [[null, [null, null, [1.0]]]]]]]);
        assert!(matches!(Google::read("abc", &empty), Err(GeoError::Shape(_))));
    }

    #[test]
    fn tiles_cover_each_generation() {
        assert_eq!(google(8192).sphere().unwrap(), Sphere::whole([8192, 4096], [512, 512]).unwrap());
        assert_eq!(google(6656).sphere().unwrap().slots(), 13 * 7);
    }

    #[test]
    fn only_gen3_shows_the_antenna_behind_the_car() {
        assert_eq!(google(6656).antenna(), Some(Look { heading: 280.0, pitch: -30.0 }));
        assert_eq!(google(8192).antenna(), None);
    }

    #[test]
    fn links_open_street_view_at_the_round_view() {
        let view = View {
            heading: 45.0,
            pitch: 0.0,
            zoom: 0.0,
        };
        let coord = Coord::new(55.7558, 37.6173);
        assert_eq!(
            google(8192).link(&coord, &view),
            "https://www.google.com/maps/@55.7558,37.6173,3a,90y,45h,90t/data=!3m7!1e1!3m5!1sabc!2e0\
             !6shttps:%2F%2Fstreetviewpixels-pa.googleapis.com%2Fv1%2Fpanoid%3Dabc%26!7i13312!8i6656"
        );
    }
}
