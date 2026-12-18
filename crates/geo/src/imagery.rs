use std::fmt;
use std::str::FromStr;

use bytes::Bytes;
use image::RgbImage;
use serde::{Deserialize, Serialize};
use streakbot_core::{Coord, Provider, View};
use streakbot_net::Net;

use crate::sphere::{Sphere, Tile};
use crate::{GeoError, Result};

/// Where a view faces on the compass, in degrees: heading clockwise from north, pitch up from the horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub heading: f64,
    pub pitch: f64,
}

/// Everything one street-level imagery service knows: finding a pano, its metadata, how its pixels lie on the
/// sphere and where to fetch them, which way it faces, and where to see it on the service's own map.
pub(crate) trait Imagery: fmt::Display + Sized {
    /// The pano the service calls `id`, which a GeoGuessr round placed `near` a coordinate.
    async fn by_id(net: &Net, id: &str, near: &Coord) -> Result<Self>;

    /// The pano nearest `coord`.
    async fn by_coords(net: &Net, coord: &Coord) -> Result<Self>;

    fn sphere(&self) -> Result<Sphere>;

    async fn tile(&self, net: &Net, tile: Tile) -> Result<Bytes>;

    fn decode(bytes: &[u8]) -> Result<RgbImage> {
        Ok(image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)?.into_rgb8())
    }

    /// The compass heading at the center of the pano's image.
    fn heading(&self) -> f64;

    /// The heading the car drove, for services whose rounds look that way.
    fn drove(&self) -> Option<f64> {
        None
    }

    /// Where a round's still faces: the way the car drove where the service says so, else the round's own view.
    fn look(&self, view: &View) -> Look {
        Look {
            heading: self.drove().unwrap_or(view.heading),
            pitch: view.pitch,
        }
    }

    /// Where to look for the roof antenna of the car that took this pano, if it shows one.
    fn antenna(&self) -> Option<Look> {
        None
    }

    fn link(&self, coord: &Coord, view: &View) -> String;
}

/// A number some services send as a JSON string.
pub(crate) fn lenient<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<f64, D::Error> {
    use serde::de::Error;
    match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::String(text) => text.trim().parse().map_err(D::Error::custom),
        value => value.as_f64().ok_or_else(|| D::Error::custom("a number")),
    }
}

/// Gives every provider its module, its pano type and the dispatch from a provider or a pano to its impl.
macro_rules! imagery {
    ($($name:ident: $kind:ident),* $(,)?) => {
        $(mod $name;)*
        $(pub use $name::$kind;)*

        /// A located pano: its provider's metadata, all a render, a compass and a link need.
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(tag = "provider", rename_all = "lowercase")]
        pub enum Pano {
            $($kind($kind),)*
        }

        impl Pano {
            pub(crate) async fn by_id(provider: Provider, net: &Net, id: &str, near: &Coord) -> Result<Pano> {
                match provider {
                    $(Provider::$kind => $kind::by_id(net, id, near).await.map(Pano::$kind),)*
                }
            }

            pub(crate) async fn by_coords(provider: Provider, net: &Net, coord: &Coord) -> Result<Pano> {
                match provider {
                    $(Provider::$kind => $kind::by_coords(net, coord).await.map(Pano::$kind),)*
                }
            }

            pub fn provider(&self) -> Provider {
                match self {
                    $(Pano::$kind(_) => Provider::$kind,)*
                }
            }

            pub(crate) fn sphere(&self) -> Result<Sphere> {
                match self {
                    $(Pano::$kind(pano) => pano.sphere(),)*
                }
            }

            pub(crate) async fn tile(&self, net: &Net, tile: Tile) -> Result<Bytes> {
                match self {
                    $(Pano::$kind(pano) => pano.tile(net, tile).await,)*
                }
            }

            pub(crate) fn decoder(&self) -> fn(&[u8]) -> Result<RgbImage> {
                match self {
                    $(Pano::$kind(_) => $kind::decode,)*
                }
            }

            /// The provider's own id for this pano.
            pub fn id(&self) -> String {
                match self {
                    $(Pano::$kind(pano) => pano.to_string(),)*
                }
            }

            /// The compass heading at the center of the pano's image.
            pub fn heading(&self) -> f64 {
                match self {
                    $(Pano::$kind(pano) => pano.heading(),)*
                }
                .rem_euclid(360.0)
            }

            /// Where a round's still of this pano faces.
            pub fn look(&self, view: &View) -> Look {
                match self {
                    $(Pano::$kind(pano) => pano.look(view),)*
                }
            }

            pub(crate) fn antenna(&self) -> Option<Look> {
                match self {
                    $(Pano::$kind(pano) => pano.antenna(),)*
                }
            }

            /// Where to see this pano on its provider's own map.
            pub fn link(&self, coord: &Coord, view: &View) -> String {
                match self {
                    $(Pano::$kind(pano) => pano.link(coord, view),)*
                }
            }
        }

        impl fmt::Display for Pano {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $(Pano::$kind(pano) => write!(f, "{} {pano}", stringify!($name)),)*
                }
            }
        }
    };
}

streakbot_core::providers!(imagery);

mod china;

/// A pano as a GeoGuessr round names it: the provider and that provider's own id.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PanoId {
    pub provider: Provider,
    pub id: String,
}

impl PanoId {
    /// GeoGuessr hands pano ids out hex-encoded; anything that does not decode is read as is.
    pub fn from_geoguessr(raw: &str) -> Result<PanoId> {
        let digit = |byte: &u8| char::from(*byte).to_digit(16);
        let decoded = raw
            .as_bytes()
            .chunks(2)
            .map(|pair| match pair {
                [high, low] => Some((digit(high)? * 16 + digit(low)?) as u8),
                _ => None,
            })
            .collect::<Option<Vec<u8>>>()
            .and_then(|bytes| String::from_utf8(bytes).ok());
        decoded.as_deref().unwrap_or(raw).parse()
    }
}

/// A decoded GeoGuessr id: `KAKAO:123` names its provider in a tag, an untagged id is Google's, and a tag naming
/// no provider is refused.
impl FromStr for PanoId {
    type Err = GeoError;

    fn from_str(text: &str) -> Result<PanoId> {
        let (provider, id) = match text.split_once(':') {
            Some((tag, id)) => (tag.parse().map_err(|()| GeoError::UnknownProvider(tag.to_owned()))?, id),
            None => (Provider::Google, text),
        };
        Ok(PanoId {
            provider,
            id: id.to_owned(),
        })
    }
}

impl fmt::Display for PanoId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.provider, self.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(text: &str) -> String {
        text.bytes().map(|b| format!("{b:02x}")).collect()
    }

    fn id(raw: &str) -> (Provider, String) {
        let id = PanoId::from_geoguessr(raw).unwrap();
        (id.provider, id.id)
    }

    #[test]
    fn decodes_geoguessr_hex_ids() {
        assert_eq!(id(&hex("pi0zUkxyHE-OwIL4pgpWPg")).1, "pi0zUkxyHE-OwIL4pgpWPg");
        assert_eq!(id("not-hex").1, "not-hex");
        for raw in ["aéb", "éé", "abc", "+f", "ff"] {
            assert_eq!(id(raw).1, raw);
        }
    }

    #[test]
    fn tags_name_the_provider_and_untagged_ids_are_google() {
        assert_eq!(
            id(&hex("pi0zUkxyHE-OwIL4pgpWPg")),
            (Provider::Google, "pi0zUkxyHE-OwIL4pgpWPg".into())
        );
        assert_eq!(
            id(&hex("YANDEX:1298152203_673262103_23_1343748054")),
            (Provider::Yandex, "1298152203_673262103_23_1343748054".into())
        );
        assert_eq!(id(&hex("kakao:1212371741")), (Provider::Kakao, "1212371741".into()));
    }

    #[test]
    fn tags_of_providers_we_do_not_render_are_refused() {
        for tagged in ["BING:1310447217", "APPLE:793517123087299304", "NOWHERE:abc"] {
            assert!(matches!(
                PanoId::from_geoguessr(&hex(tagged)),
                Err(GeoError::UnknownProvider(_))
            ));
        }
    }
}
