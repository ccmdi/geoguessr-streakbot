use streakbot_core::{Bounds, Coord, RegionId, View};

use crate::Pano;

/// A playable round: the pano to show, the camera GeoGuessr chose, the answer, and the bounds of the map it was
/// played on, which score a spot guess.
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    pub pano: Pano,
    pub view: View,
    pub coord: Coord,
    pub region: RegionId,
    pub locality: Option<String>,
    pub bounds: Bounds,
}

impl Round {
    /// Where to see this round's pano on its provider's own map.
    pub fn link(&self) -> String {
        self.pano.link(&self.coord, &self.view)
    }
}
