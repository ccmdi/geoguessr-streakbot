mod shot;

use bytes::Bytes;
use streakbot_core::{Provider, View};
use streakbot_net::Net;
use tokio::sync::Semaphore;

use crate::imagery::PanoId;
use crate::sphere::Sphere;
use crate::tiles::{Footprint, Mosaic};
use tokio::task::spawn_blocking;

use crate::{GameRound, Jpeg, Pano, Result, Webp};
use shot::{Aim, Antenna, Shot, Spin, Still};

/// Street-level panoramas of every provider: locating them and rendering what a player sees.
/// Rendering is CPU-bound and memory-heavy, so at most `concurrent` panos render at once.
pub struct PanoRenderer {
    net: Net,
    limit: Semaphore,
}

impl PanoRenderer {
    pub fn new(net: Net, concurrent: usize) -> Self {
        Self {
            net,
            limit: Semaphore::new(concurrent),
        }
    }

    /// The pano a GeoGuessr round shows. A round's pano id names its provider, and one naming a provider we do not
    /// render is refused; a round without one is searched for near its coordinates on `fallback`. A named pano that
    /// cannot be read gives way to the nearest one.
    pub async fn locate(&self, round: &GameRound, fallback: Provider) -> Result<Pano> {
        let Some(raw) = round.pano.as_deref().filter(|id| !id.is_empty()) else {
            return Pano::by_coords(fallback, &self.net, &round.coord).await;
        };
        let id = PanoId::from_geoguessr(raw)?;
        match Pano::by_id(id.provider, &self.net, &id.id, &round.coord).await {
            Ok(pano) => Ok(pano),
            Err(error) => {
                tracing::warn!("GeoGuessr pano {id} is unreadable ({error}), searching nearby");
                Pano::by_coords(id.provider, &self.net, &round.coord).await
            }
        }
    }

    pub fn pano<'a>(&'a self, pano: &'a Pano) -> PanoView<'a> {
        PanoView { renderer: self, pano }
    }
}

/// One located pano, ready to render. Every render fetches only the tiles it reads and keeps nothing.
pub struct PanoView<'a> {
    renderer: &'a PanoRenderer,
    pano: &'a Pano,
}

impl PanoView<'_> {
    /// The 1920x1080 view a round shows, with the compass overlay, as JPEG quality 95.
    pub async fn still(&self, view: &View) -> Result<Jpeg> {
        self.shoot(Still(Aim::of(self.pano, view))).await
    }

    /// The NM rotating view: 8 frames at 1280x720, 800 ms each, as animated WebP.
    pub async fn spin(&self, view: &View) -> Result<Webp> {
        self.shoot(Spin(Aim::of(self.pano, view))).await
    }

    /// The narrow crop that shows the roof antenna of the car that took the pano; `None` where none shows.
    pub async fn antenna(&self) -> Result<Option<Jpeg>> {
        match Antenna::of(self.pano) {
            Some(antenna) => Ok(Some(self.shoot(antenna).await?)),
            None => Ok(None),
        }
    }

    async fn shoot<S: Shot>(&self, shot: S) -> Result<S::Output> {
        let _permit = self
            .renderer
            .limit
            .acquire()
            .await
            .expect("the render limit is never closed");
        let sphere = self.pano.sphere()?;
        let (shot, sphere, footprint) = spawn_blocking(move || {
            let footprint = shot.footprint(&sphere);
            (shot, sphere, footprint)
        })
        .await?;
        let fetched = self.tiles(&sphere, &footprint).await;
        let decode = self.pano.decoder();
        spawn_blocking(move || shot.develop(Mosaic::decode(sphere, fetched, decode))).await?
    }

    async fn tiles(&self, sphere: &Sphere, footprint: &Footprint) -> Vec<(usize, Bytes)> {
        let fetched = footprint.slots().map(|slot| async move {
            let tile = sphere.tile(slot);
            self.pano
                .tile(&self.renderer.net, tile)
                .await
                .inspect_err(|error| tracing::warn!("Gave up on tile {tile:?} of {}: {error}", self.pano))
                .ok()
                .map(|bytes| (slot, bytes))
        });
        futures_util::future::join_all(fetched)
            .await
            .into_iter()
            .flatten()
            .collect()
    }
}
