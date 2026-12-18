use streakbot_core::{Bounds, Map, Mode};
use streakbot_geo::{Game, GameRound, GeoGuessr, Geocoder, Jpeg, PanoRenderer, ResultMap, Round, Webp};

/// Turns GeoGuessr games into rounds players can see: it locates each pano, renders it and names its region, and maps
/// where a guess landed.
pub struct RoundMaker {
    pub geoguessr: GeoGuessr,
    pub renderer: PanoRenderer,
    pub geocoder: Geocoder,
    pub result_map: ResultMap,
}

/// A round ready to show: the answer and its rendered picture.
#[derive(Clone, Debug)]
pub struct PreparedRound {
    pub round: Round,
    pub still: Jpeg,
    pub spin: Option<Webp>,
}

impl RoundMaker {
    /// One GeoGuessr game's worth of prepared rounds on `map`; rounds that fail to process are left out.
    pub async fn make(&self, map: &Map, mode: Mode) -> streakbot_geo::Result<Vec<PreparedRound>> {
        let Game { bounds, rounds } = self.geoguessr.play(&map.id).await?;
        let rounds = futures::future::join_all(
            rounds
                .iter()
                .map(|game_round| self.prepare(game_round, &bounds, map, mode)),
        )
        .await
        .into_iter()
        .filter_map(|prepared| {
            prepared
                .inspect_err(|error| tracing::warn!("Error processing round: {error}"))
                .ok()
        })
        .collect();
        Ok(rounds)
    }

    async fn prepare(
        &self,
        game_round: &GameRound,
        bounds: &Bounds,
        map: &Map,
        mode: Mode,
    ) -> streakbot_geo::Result<PreparedRound> {
        let (pano, place) = tokio::try_join!(
            self.renderer.locate(game_round, map.provider),
            self.geocoder.place(&game_round.coord, map)
        )?;
        let round = Round {
            pano,
            view: game_round.view.clone(),
            coord: game_round.coord.clone(),
            region: place.region,
            locality: place.locality,
            bounds: bounds.clone(),
        };
        self.render(round, mode).await
    }

    /// Renders a round's still, and its spin in NM. A spin that fails leaves the round without one.
    pub async fn render(&self, round: Round, mode: Mode) -> streakbot_geo::Result<PreparedRound> {
        let still = self.renderer.pano(&round.pano).still(&round.view).await?;
        let spin = match mode {
            Mode::Nm => self
                .spin(&round)
                .await
                .inspect_err(|error| tracing::warn!("Spin failed: {error}"))
                .ok(),
            Mode::Nmpz => None,
        };
        Ok(PreparedRound { round, still, spin })
    }

    pub async fn spin(&self, round: &Round) -> streakbot_geo::Result<Webp> {
        self.renderer.pano(&round.pano).spin(&round.view).await
    }
}
