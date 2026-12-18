use rusqlite::{Connection, OptionalExtension};
use streakbot_core::{Bounds, ChannelId, Format, LocationId, MapId, Mode, Points, RunId, UserId};

use crate::schema::{Channel, Guess, Location, Run, Timestamp, Verdict};
use crate::{Record, Result, Row, Store, Team};

/// One channel's record in the database: the rounds it settles, the run it keeps open, and its saved game.
#[derive(Clone)]
pub struct ChannelHistory {
    store: Store,
    channel: ChannelId,
}

impl Store {
    pub fn history(&self, channel: ChannelId) -> ChannelHistory {
        ChannelHistory {
            store: self.clone(),
            channel,
        }
    }
}

/// A settled round: what it did to the channel's open run, the format, map and mode it was played in, and the guess
/// that settled it (none for a streak given up).
#[derive(Clone, Debug)]
pub struct GuessRecord {
    pub change: RunChange,
    pub format: Format,
    pub map: MapId,
    pub mode: Mode,
    pub guess: Option<Guessed>,
}

/// What a settled round did to the channel's open run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunChange {
    /// The guess is round `round` of the run, which stands at `number` after it. Round 1 begins a run.
    Counts { round: i64, number: i64 },
    /// The guess is the run's last round, closing it at `number`.
    Finishes { round: i64, number: i64 },
    /// The round ends the run without counting in it.
    Ends,
}

impl RunChange {
    pub fn streak(number: i64) -> Self {
        Self::Counts { round: number, number }
    }
}

/// Who settled a round at which location, and how.
#[derive(Clone, Debug)]
pub struct Guessed {
    pub user: UserId,
    pub location: Location,
    pub settled: Settled,
}

/// How a guess settled its round: a region named in a streak, with its verdict (an exact one scores 5,000), the
/// points of a hedge or game round, or such a round skipped, which counts nothing for its run and has no points to
/// average.
#[derive(Clone, Debug, PartialEq)]
pub enum Settled {
    Named { guessed: String, verdict: Verdict },
    Scored(Points),
    Skipped,
}

impl Settled {
    fn columns(self) -> (Option<String>, Option<Verdict>, Option<Points>) {
        match self {
            Settled::Named { guessed, verdict } => {
                let points = (verdict == Verdict::Exact).then_some(Points::MAX);
                (Some(guessed), Some(verdict), points)
            }
            Settled::Scored(points) => (None, None, Some(points)),
            Settled::Skipped => (None, None, None),
        }
    }
}

#[derive(Row, Clone, Debug, PartialEq, Eq)]
pub struct Participant {
    pub user: UserId,
    pub guesses: i64,
}

/// Where a closed run ranks among runs of its format and mode on its board: its number, its place overall, and its
/// place among its team.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Standing {
    pub number: i64,
    pub team: Team,
    pub overall: u32,
    pub within: u32,
}

/// A channel's game between restarts: its map, format and mode, the streak it shows, the locations of its rounds in
/// hand, and the bounds that score them.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedGame {
    pub map: MapId,
    pub format: Format,
    pub mode: Mode,
    pub streak: i64,
    pub current: Option<Location>,
    pub next: Option<Location>,
    pub bounds: Option<Bounds>,
}

/// The channel's open run, and how many rounds it has gone: its number, except a game's, which counts once played.
#[derive(Row)]
struct Open {
    id: RunId,
    format: Format,
    map: MapId,
    rounds: i64,
}

const OPEN_RUN: &str = "SELECT id, format, map,
    CASE format WHEN 'game' THEN (SELECT COUNT(*) FROM guesses WHERE run = runs.id) ELSE number END
FROM runs
WHERE channel = ? AND ended IS NULL
ORDER BY id DESC LIMIT 1";

fn open_run(conn: &Connection, channel: ChannelId) -> rusqlite::Result<Option<Open>> {
    conn.query_row(OPEN_RUN, [channel], Open::from_row).optional()
}

fn close(conn: &Connection, run: Option<RunId>) -> rusqlite::Result<Option<RunId>> {
    if let Some(id) = run {
        conn.execute("UPDATE runs SET ended = ? WHERE id = ?", (Timestamp::now(), id))?;
    }
    Ok(run)
}

fn close_open_run(conn: &Connection, channel: ChannelId) -> rusqlite::Result<Option<RunId>> {
    close(conn, open_run(conn, channel)?.map(|run| run.id))
}

impl GuessRecord {
    fn join(&self, conn: &Connection, channel: ChannelId, round: i64, number: i64) -> rusqlite::Result<Option<RunId>> {
        if let Some(open) = open_run(conn, channel)? {
            if round > 1 && open.format == self.format && open.map == self.map && open.rounds + 1 == round {
                conn.execute("UPDATE runs SET number = ? WHERE id = ?", (number, open.id))?;
                return Ok(Some(open.id));
            }
            close(conn, Some(open.id))?;
        }
        if round != 1 {
            return Ok(None);
        }
        let run = Run {
            id: None,
            channel,
            format: self.format,
            map: self.map.clone(),
            number,
            started: Timestamp::now(),
            ended: None,
        };
        run.insert(conn).map(|id| Some(RunId(id)))
    }
}

fn saved_location(conn: &Connection, location: Option<&Location>) -> rusqlite::Result<Option<LocationId>> {
    location.map(|location| location.put(conn).map(LocationId)).transpose()
}

const STANDING: &str = "
WITH ranked AS (
    SELECT runs.id, runs.number, COUNT(*) AS players,
        RANK() OVER (ORDER BY runs.number DESC) AS overall,
        RANK() OVER (PARTITION BY COUNT(*) = 1 ORDER BY runs.number DESC) AS within_team
    FROM runs
    JOIN participants p ON p.run = runs.id
    WHERE runs.number > 0
      AND runs.format = (SELECT format FROM runs WHERE id = :run)
      AND runs.map IN (SELECT value FROM json_each(:maps))
      AND runs.id IN (
          SELECT run FROM guesses WHERE mode = (
              SELECT mode FROM guesses WHERE run = :run ORDER BY id DESC LIMIT 1
          )
      )
    GROUP BY runs.id
)
SELECT number, players, overall, within_team FROM ranked WHERE id = :run";

impl ChannelHistory {
    /// Records a settled round: the guess that settled it, in the open run it counts in (opening one if needed), and
    /// the count the channel shows after it. Answers the run the round closed, if it closed one.
    #[tracing::instrument(err, skip_all, fields(channel = %self.channel))]
    pub async fn log(&self, record: GuessRecord) -> Result<Option<RunId>> {
        let channel = self.channel;
        self.store
            .call(move |conn| {
                let tx = conn.transaction()?;
                let (run, closed, shown) = match record.change {
                    RunChange::Ends => (None, close_open_run(&tx, channel)?, 0),
                    RunChange::Counts { round, number } => (record.join(&tx, channel, round, number)?, None, round),
                    RunChange::Finishes { round, number } => {
                        let run = record.join(&tx, channel, round, number)?;
                        (run, close(&tx, run)?, 0)
                    }
                };
                if let Some(Guessed {
                    user,
                    location,
                    settled,
                }) = record.guess
                {
                    let (guessed, verdict, points) = settled.columns();
                    Guess {
                        id: None,
                        channel,
                        user,
                        spot: LocationId(location.put(&tx)?),
                        format: record.format,
                        guessed,
                        verdict,
                        points,
                        run,
                        map: Some(record.map),
                        mode: record.mode,
                        at: Timestamp::now(),
                    }
                    .insert(&tx)?;
                }
                tx.execute("UPDATE channels SET streak = ? WHERE id = ?", (shown, channel))?;
                tx.commit()?;
                Ok(closed)
            })
            .await
    }

    #[tracing::instrument(err, skip_all, fields(channel = %self.channel))]
    pub async fn close_run(&self) -> Result<()> {
        let channel = self.channel;
        self.store
            .call(move |conn| close_open_run(conn, channel).map(drop))
            .await
    }

    /// Ranks `run` among runs of its format on `maps` (its board's) with a guess in the mode of its latest guess. Ties
    /// share the higher place; a run at 0 has no place.
    #[tracing::instrument(err, skip_all, fields(channel = %self.channel, %run))]
    pub async fn standing(&self, run: RunId, maps: &[MapId]) -> Result<Option<Standing>> {
        let maps =
            serde_json::to_string(maps).map_err(|error| rusqlite::Error::ToSqlConversionFailure(error.into()))?;
        self.store
            .call(move |conn| {
                let standing = |row: &rusqlite::Row<'_>| {
                    Ok(Standing {
                        number: row.get(0)?,
                        team: Team::of(row.get::<_, u32>(1)? as usize),
                        overall: row.get(2)?,
                        within: row.get(3)?,
                    })
                };
                conn.prepare_cached(STANDING)?
                    .query_row(rusqlite::named_params! {":run": run, ":maps": maps}, standing)
                    .optional()
            })
            .await
    }

    /// The open run's participants, most rounds counted first.
    #[tracing::instrument(err, skip_all, fields(channel = %self.channel))]
    pub async fn participants(&self) -> Result<Vec<Participant>> {
        let channel = self.channel;
        self.store
            .call(move |conn| {
                conn.prepare(
                    "SELECT p.user, p.guesses
FROM participants p
JOIN runs ON runs.id = p.run
WHERE runs.channel = ? AND runs.ended IS NULL
ORDER BY p.guesses DESC, p.user",
                )?
                .query_map([channel], Participant::from_row)?
                .collect()
            })
            .await
    }

    /// What each round of the open run counted for it, in order, if it is of `format`: its points, nothing when skipped.
    #[tracing::instrument(err, skip_all, fields(channel = %self.channel, %format))]
    pub async fn played(&self, format: Format) -> Result<Vec<Points>> {
        let channel = self.channel;
        self.store
            .call(move |conn| {
                conn.prepare(
                    "SELECT COALESCE(g.points, 0)
FROM guesses g
JOIN runs ON runs.id = g.run
WHERE runs.channel = ? AND runs.ended IS NULL AND runs.format = ?
ORDER BY g.id",
                )?
                .query_map((channel, format), |row| row.get(0))?
                .collect()
            })
            .await
    }

    #[tracing::instrument(err, skip_all, fields(channel = %self.channel))]
    pub async fn save(&self, saved: SavedGame) -> Result<()> {
        let channel = self.channel;
        self.store
            .call(move |conn| {
                let tx = conn.transaction()?;
                Channel {
                    id: channel,
                    map: saved.map,
                    format: saved.format,
                    mode: saved.mode,
                    streak: saved.streak,
                    current: saved_location(&tx, saved.current.as_ref())?,
                    next: saved_location(&tx, saved.next.as_ref())?,
                    bounds: saved.bounds,
                }
                .put(&tx)?;
                tx.commit()
            })
            .await
    }

    /// The channel's saved game. A saved round whose location cannot be read is dropped, not the game.
    #[tracing::instrument(err, skip_all, fields(channel = %self.channel))]
    pub async fn restore(&self) -> Result<Option<SavedGame>> {
        let channel = self.channel;
        self.store
            .call(move |conn| {
                let Some(saved) = Channel::get(conn, &channel)? else {
                    return Ok(None);
                };
                let location = |id: Option<LocationId>| {
                    let id = id?;
                    Location::get(conn, &id)
                        .inspect_err(|error| {
                            tracing::warn!("{channel}: Saved location {id} could not be read: {error}")
                        })
                        .ok()
                        .flatten()
                };
                Ok(Some(SavedGame {
                    map: saved.map,
                    format: saved.format,
                    mode: saved.mode,
                    streak: saved.streak,
                    current: location(saved.current),
                    next: location(saved.next),
                    bounds: saved.bounds,
                }))
            })
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use streakbot_core::{Coord, Provider};

    use crate::stats::tests::maps;
    use crate::stats::{Profile, Scope, Whose};

    const CHANNEL: ChannelId = ChannelId(7);
    const ALICE: UserId = UserId(1);
    const BOB: UserId = UserId(2);
    const AAR: &str = "645fee824b5a2a4652553378";

    pub(crate) fn location(pano: &str, region: &str) -> Location {
        Location {
            id: None,
            provider: Provider::Google,
            pano: pano.into(),
            lat: 55.75,
            lng: 37.61,
            preset: "russia".into(),
            region: region.into(),
            locality: None,
            scene: Some(r#"{"view": {"heading": 0}}"#.into()),
        }
    }

    fn saved() -> SavedGame {
        SavedGame {
            map: MapId(AAR.into()),
            format: Format::Game,
            mode: Mode::Nm,
            streak: 4,
            current: Some(location("abc", "Moscow")),
            next: None,
            bounds: Some(Bounds {
                min: Coord::new(41.7, 19.9),
                max: Coord::new(69.6, 160.9),
            }),
        }
    }

    async fn history() -> ChannelHistory {
        let history = Store::memory(&maps()).unwrap().history(CHANNEL);
        history.save(saved()).await.unwrap();
        history
    }

    /// A region guess in a streak: a right one counts as the streak's `streak`th, a wrong one ends it.
    fn record(user: UserId, mode: Mode, verdict: Verdict, streak: i64) -> GuessRecord {
        let change = match verdict {
            Verdict::Wrong => RunChange::Ends,
            Verdict::Right | Verdict::Exact => RunChange::Counts {
                round: streak,
                number: streak,
            },
        };
        let settled = Settled::Named {
            guessed: "Moscow".into(),
            verdict,
        };
        GuessRecord {
            change,
            format: Format::Streak,
            map: MapId(AAR.into()),
            mode,
            guess: Some(Guessed {
                user,
                location: location("pano", "Moscow"),
                settled,
            }),
        }
    }

    /// A point round of `format` by Alice in NMPZ.
    fn scored(format: Format, change: RunChange, points: u32) -> GuessRecord {
        GuessRecord {
            change,
            format,
            map: MapId(AAR.into()),
            mode: Mode::Nmpz,
            guess: Some(Guessed {
                user: ALICE,
                location: location("pano", "Moscow"),
                settled: Settled::Scored(Points(points)),
            }),
        }
    }

    fn board() -> Vec<MapId> {
        vec![MapId(AAR.into())]
    }

    #[tokio::test]
    async fn standing_ranks_only_among_runs_on_the_board() {
        let history = history().await;
        play_streak(&history, &[ALICE], 9, Mode::Nmpz).await;
        miss(&history, Mode::Nmpz).await;
        play_streak(&history, &[ALICE], 4, Mode::Nmpz).await;
        let closed = miss(&history, Mode::Nmpz).await;
        assert_eq!(history.standing(closed, &board()).await.unwrap().unwrap().overall, 2);
        let elsewhere = [MapId("62e309bfac02fca31aa404b8".into())];
        assert_eq!(history.standing(closed, &elsewhere).await.unwrap(), None);
    }

    fn counts(round: i64, number: i64) -> RunChange {
        RunChange::Counts { round, number }
    }

    async fn scalar(history: &ChannelHistory, sql: &'static str) -> i64 {
        history
            .store
            .call(move |conn| conn.query_row(sql, [], |row| row.get(0)))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn right_guesses_extend_one_streak_and_a_wrong_one_closes_it() {
        let history = history().await;
        history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 1)).await.unwrap();
        history.log(record(BOB, Mode::Nmpz, Verdict::Right, 2)).await.unwrap();
        history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 3)).await.unwrap();
        assert_eq!(scalar(&history, "SELECT number FROM runs").await, 3);
        assert_eq!(
            history.participants().await.unwrap(),
            vec![
                Participant {
                    user: ALICE,
                    guesses: 2
                },
                Participant { user: BOB, guesses: 1 }
            ]
        );
        history.log(record(BOB, Mode::Nmpz, Verdict::Wrong, 0)).await.unwrap();
        assert_eq!(
            scalar(&history, "SELECT COUNT(*) FROM runs WHERE ended IS NOT NULL").await,
            1
        );
        assert_eq!(
            scalar(
                &history,
                "SELECT COUNT(*) FROM guesses WHERE run IS NULL AND verdict = 'wrong'"
            )
            .await,
            1
        );
        assert!(history.participants().await.unwrap().is_empty());
        history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 1)).await.unwrap();
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM runs").await, 2);
    }

    #[tokio::test]
    async fn a_location_played_again_is_stored_once() {
        let history = history().await;
        history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 1)).await.unwrap();
        history.log(record(BOB, Mode::Nmpz, Verdict::Wrong, 0)).await.unwrap();
        assert_eq!(
            scalar(&history, "SELECT COUNT(*) FROM spots WHERE pano = 'pano'").await,
            1
        );
        assert_eq!(scalar(&history, "SELECT COUNT(DISTINCT spot) FROM guesses").await, 1);
    }

    #[tokio::test]
    async fn a_five_k_is_one_exact_guess() {
        let history = history().await;
        history.log(record(ALICE, Mode::Nmpz, Verdict::Exact, 1)).await.unwrap();
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM scored WHERE correct").await, 1);
        assert_eq!(
            scalar(&history, "SELECT points FROM guesses WHERE verdict = 'exact'").await,
            5000
        );
        assert_eq!(scalar(&history, "SELECT number FROM runs").await, 1);
        assert_eq!(scalar(&history, "SELECT guesses FROM participants").await, 1);
    }

    #[tokio::test]
    async fn a_count_set_by_hand_never_ranks() {
        let history = history().await;
        play_streak(&history, &[ALICE], 3, Mode::Nmpz).await;
        history
            .log(record(ALICE, Mode::Nmpz, Verdict::Right, 51))
            .await
            .unwrap();
        history
            .log(record(ALICE, Mode::Nmpz, Verdict::Right, 52))
            .await
            .unwrap();
        assert_eq!(
            history.log(record(BOB, Mode::Nmpz, Verdict::Wrong, 0)).await.unwrap(),
            None
        );
        assert_eq!(scalar(&history, "SELECT MAX(number) FROM runs").await, 3);
        assert_eq!(
            scalar(&history, "SELECT COUNT(*) FROM guesses WHERE run IS NULL").await,
            3
        );
        let set = RunChange::Finishes {
            round: 5,
            number: 25_000,
        };
        assert_eq!(history.log(scored(Format::Hedge, set, 5000)).await.unwrap(), None);
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM runs").await, 1);
        assert_eq!(
            scalar(&history, "SELECT COUNT(*) FROM runs WHERE ended IS NULL").await,
            0
        );
    }

    async fn play_streak(history: &ChannelHistory, users: &[UserId], length: i64, mode: Mode) {
        for number in 1..=length {
            let user = users[number as usize % users.len()];
            history.log(record(user, mode, Verdict::Right, number)).await.unwrap();
        }
    }

    /// Ends the open streak with a wrong guess in `mode`, answering the run it closed.
    async fn miss(history: &ChannelHistory, mode: Mode) -> RunId {
        history
            .log(record(BOB, mode, Verdict::Wrong, 0))
            .await
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn standing_ranks_within_the_mode_and_ties_take_the_higher_place() {
        let history = history().await;
        play_streak(&history, &[ALICE], 5, Mode::Nmpz).await;
        miss(&history, Mode::Nmpz).await;
        play_streak(&history, &[ALICE, BOB], 8, Mode::Nmpz).await;
        miss(&history, Mode::Nmpz).await;
        play_streak(&history, &[ALICE], 50, Mode::Nm).await;
        miss(&history, Mode::Nm).await;

        play_streak(&history, &[BOB], 5, Mode::Nmpz).await;
        let closed = miss(&history, Mode::Nmpz).await;
        assert_eq!(
            history.standing(closed, &board()).await.unwrap(),
            Some(Standing {
                number: 5,
                team: Team::Solo,
                overall: 2,
                within: 1
            })
        );

        for (number, mode) in (1..=9).map(|number| (number, if number < 3 { Mode::Nmpz } else { Mode::Nm })) {
            history.log(record(ALICE, mode, Verdict::Right, number)).await.unwrap();
        }
        let closed = miss(&history, Mode::Nmpz).await;
        assert_eq!(
            history.standing(closed, &board()).await.unwrap(),
            Some(Standing {
                number: 9,
                team: Team::Solo,
                overall: 2,
                within: 2
            })
        );
    }

    #[tokio::test]
    async fn assisted_streaks_rank_among_assisted_ones() {
        let history = history().await;
        play_streak(&history, &[ALICE], 10, Mode::Nmpz).await;
        miss(&history, Mode::Nmpz).await;
        play_streak(&history, &[ALICE, BOB], 3, Mode::Nmpz).await;
        let closed = miss(&history, Mode::Nmpz).await;
        assert_eq!(
            history.standing(closed, &board()).await.unwrap(),
            Some(Standing {
                number: 3,
                team: Team::Assisted,
                overall: 2,
                within: 1
            })
        );
    }

    #[tokio::test]
    async fn a_streak_given_up_closes_without_a_guess_and_a_run_at_zero_has_no_place() {
        let history = history().await;
        play_streak(&history, &[ALICE], 2, Mode::Nmpz).await;
        let closed = history.log(given_up()).await.unwrap().unwrap();
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM guesses").await, 2);
        assert_eq!(history.standing(closed, &board()).await.unwrap().unwrap().number, 2);
        assert_eq!(history.log(given_up()).await.unwrap(), None);
    }

    fn given_up() -> GuessRecord {
        GuessRecord {
            guess: None,
            ..record(ALICE, Mode::Nmpz, Verdict::Wrong, 0)
        }
    }

    #[tokio::test]
    async fn a_game_counts_its_rounds_and_closes_at_its_total() {
        let history = history().await;
        for round in 1..=4 {
            let closed = history.log(scored(Format::Game, counts(round, 0), 4000)).await.unwrap();
            assert_eq!(closed, None);
        }
        assert_eq!(history.played(Format::Game).await.unwrap(), vec![Points(4000); 4]);
        assert!(history.played(Format::Hedge).await.unwrap().is_empty());
        assert_eq!(scalar(&history, "SELECT streak FROM channels").await, 4);
        let finish = RunChange::Finishes {
            round: 5,
            number: 20_500,
        };
        let closed = history.log(scored(Format::Game, finish, 4500)).await.unwrap().unwrap();
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM runs").await, 1);
        assert_eq!(
            scalar(
                &history,
                "SELECT COUNT(*) FROM guesses WHERE format = 'game' AND run IS NOT NULL"
            )
            .await,
            5
        );
        let standing = history.standing(closed, &board()).await.unwrap().unwrap();
        assert_eq!((standing.number, standing.overall), (20_500, 1));
        assert!(history.played(Format::Game).await.unwrap().is_empty());
        assert_eq!(scalar(&history, "SELECT streak FROM channels").await, 0);
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM scored").await, 0);
    }

    #[tokio::test]
    async fn a_skipped_round_counts_nothing_for_its_run_and_is_left_out_of_the_average() {
        let history = history().await;
        history.log(scored(Format::Game, counts(1, 0), 4000)).await.unwrap();
        let mut skipped = scored(Format::Game, counts(2, 0), 0);
        skipped.guess.as_mut().unwrap().settled = Settled::Skipped;
        history.log(skipped).await.unwrap();
        assert_eq!(history.played(Format::Game).await.unwrap(), [Points(4000), Points(0)]);
        let profile: Option<Profile> = history
            .store
            .report((Whose::Player(ALICE), Scope::default()))
            .await
            .unwrap();
        assert_eq!(profile.unwrap().points.unwrap().average, Some(4000.0));
        assert_eq!(scalar(&history, "SELECT guesses FROM participants").await, 2);
    }

    #[tokio::test]
    async fn a_game_round_out_of_turn_closes_the_game_and_counts_in_none() {
        let history = history().await;
        history.log(scored(Format::Game, counts(1, 0), 4000)).await.unwrap();
        history.log(scored(Format::Game, counts(3, 0), 4000)).await.unwrap();
        assert_eq!(
            scalar(&history, "SELECT COUNT(*) FROM runs WHERE ended IS NOT NULL").await,
            1
        );
        assert_eq!(
            scalar(&history, "SELECT COUNT(*) FROM guesses WHERE run IS NULL").await,
            1
        );
    }

    #[tokio::test]
    async fn a_hedge_that_sinks_closes_without_the_round_that_sank_it() {
        let history = history().await;
        play_streak(&history, &[ALICE], 3, Mode::Nmpz).await;
        for round in 1..=5 {
            history
                .log(scored(Format::Hedge, counts(round, round), 3900))
                .await
                .unwrap();
        }
        assert_eq!(
            scalar(
                &history,
                "SELECT COUNT(*) FROM runs WHERE format = 'streak' AND ended IS NOT NULL"
            )
            .await,
            1
        );
        assert_eq!(history.played(Format::Hedge).await.unwrap(), vec![Points(3900); 5]);
        let sunk = history
            .log(scored(Format::Hedge, RunChange::Ends, 100))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            scalar(
                &history,
                "SELECT COUNT(*) FROM guesses WHERE points = 100 AND run IS NULL"
            )
            .await,
            1
        );
        let standing = history.standing(sunk, &board()).await.unwrap().unwrap();
        assert_eq!((standing.number, standing.overall), (5, 1));
        assert_eq!(
            scalar(
                &history,
                "SELECT guesses FROM participants WHERE run = (SELECT id FROM runs WHERE format = 'hedge')"
            )
            .await,
            5
        );
    }

    #[tokio::test]
    async fn saved_games_round_trip_with_their_locations() {
        let store = Store::memory(&maps()).unwrap();
        let history = store.history(CHANNEL);
        assert_eq!(history.restore().await.unwrap(), None);
        history.save(saved()).await.unwrap();
        let restored = history.restore().await.unwrap().unwrap();
        assert_eq!(
            restored.current.as_ref().map(|location| location.id.is_some()),
            Some(true)
        );
        assert_eq!(
            SavedGame {
                current: restored.current.map(|location| Location { id: None, ..location }),
                ..restored
            },
            saved()
        );
        let moved = SavedGame {
            current: None,
            next: Some(location("abc", "Moscow")),
            ..saved()
        };
        history.save(moved).await.unwrap();
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM spots").await, 1);
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM channels").await, 1);
    }

    #[tokio::test]
    async fn a_streak_that_does_not_lead_to_the_guess_is_closed_not_continued() {
        let history = history().await;
        play_streak(&history, &[ALICE], 3, Mode::Nmpz).await;
        history.log(record(BOB, Mode::Nmpz, Verdict::Right, 1)).await.unwrap();
        assert_eq!(
            scalar(
                &history,
                "SELECT COUNT(*) FROM runs WHERE ended IS NOT NULL AND number = 3"
            )
            .await,
            1
        );
        assert_eq!(
            history.participants().await.unwrap(),
            vec![Participant { user: BOB, guesses: 1 }]
        );
        history.close_run().await.unwrap();
        assert!(history.participants().await.unwrap().is_empty());
        history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 1)).await.unwrap();
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM runs").await, 3);
    }

    #[tokio::test]
    async fn a_logged_guess_saves_the_channel_streak_with_it() {
        let history = history().await;
        history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 5)).await.unwrap();
        assert_eq!(scalar(&history, "SELECT streak FROM channels").await, 5);
        history.log(record(ALICE, Mode::Nmpz, Verdict::Wrong, 0)).await.unwrap();
        assert_eq!(scalar(&history, "SELECT streak FROM channels").await, 0);
    }

    #[tokio::test]
    async fn an_unreadable_saved_location_drops_its_round_not_the_game() {
        let history = history().await;
        history
            .store
            .call(|conn| conn.execute("UPDATE spots SET provider = 'gone'", []))
            .await
            .unwrap();
        let restored = history.restore().await.unwrap().unwrap();
        assert_eq!(
            restored,
            SavedGame {
                current: None,
                ..saved()
            }
        );
    }

    #[tokio::test]
    async fn a_guess_needs_its_channel_saved() {
        let history = Store::memory(&maps()).unwrap().history(CHANNEL);
        assert!(history.log(record(ALICE, Mode::Nmpz, Verdict::Right, 1)).await.is_err());
        assert_eq!(scalar(&history, "SELECT COUNT(*) FROM runs").await, 0);
    }
}
