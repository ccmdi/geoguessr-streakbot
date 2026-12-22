mod compass;
mod encode;
mod geocode;
mod geoguessr;
mod imagery;
mod projection;
mod renderer;
mod result_map;
mod round;
mod sphere;
mod tiles;

pub use compass::compass;
pub use encode::{Jpeg, Webp};
pub use geocode::{Geocoder, Place};
pub use geoguessr::{Game, GameRound, GeoGuessr};
pub use imagery::{Look, Pano};
pub use renderer::{PanoRenderer, PanoView};
pub use result_map::ResultMap;
pub use round::Round;

#[derive(Debug, thiserror::Error)]
pub enum GeoError {
    #[error(transparent)]
    Net(#[from] streakbot_net::Error),
    #[error("response is missing {0}")]
    Shape(&'static str),
    #[error("{0} has no usable API key")]
    Unauthorized(&'static str),
    #[error("no region matches {0}")]
    Unresolved(String),
    #[error("unknown provider {0}")]
    UnknownProvider(String),
    #[error("image error: {0}")]
    Image(String),
    #[error("render task failed: {0}")]
    Worker(#[from] tokio::task::JoinError),
}

pub type Result<T> = std::result::Result<T, GeoError>;

/// The JSON value at `pointer`, deserialized, or a shape error naming what is `missing`.
fn at<T: serde::de::DeserializeOwned>(value: &serde_json::Value, pointer: &str, missing: &'static str) -> Result<T> {
    value
        .pointer(pointer)
        .and_then(|found| T::deserialize(found).ok())
        .ok_or(GeoError::Shape(missing))
}
