use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::types::{FromSql, FromSqlResult, ToSql, ValueRef};
use streakbot_core::{Bounds, ChannelId, Format, GuessId, LocationId, MapId, Mode, Points, Provider, RunId, UserId};

use crate::{Record, Table};

/// A channel's game between restarts: the map, format and mode it plays, the streak it shows, the rounds in hand and
/// the bounds of the map they were played on.
#[derive(Record, Clone, Debug, PartialEq)]
#[record(table = "channels")]
pub(crate) struct Channel {
    #[key]
    pub id: ChannelId,
    pub map: MapId,
    pub format: Format,
    pub mode: Mode,
    pub streak: i64,
    #[refers(Location)]
    pub current: Option<LocationId>,
    #[refers(Location)]
    pub next: Option<LocationId>,
    pub bounds: Option<Bounds>,
}

/// A place a round was played at: its pano, coordinate and answer (a preset and its region's stable id there), and the
/// scene that shows it again (the pano and camera as JSON), which locations read from the legacy database lack.
#[derive(Record, Clone, Debug, PartialEq)]
#[record(table = "spots", unique(provider, pano, lat, lng, preset, region))]
pub struct Location {
    #[key]
    pub id: Option<LocationId>,
    pub provider: Provider,
    pub pano: String,
    pub lat: f64,
    pub lng: f64,
    pub preset: String,
    pub region: String,
    pub locality: Option<String>,
    pub scene: Option<String>,
}

/// A channel's run of one format on one map: a streak of right guesses, a hedge streak of rounds survived, or a game
/// whose number is its total once played. Open while `ended` is empty.
#[derive(Record, Clone, Debug, PartialEq)]
#[record(table = "runs", index(channel, ended))]
pub(crate) struct Run {
    #[key]
    pub id: Option<RunId>,
    #[refers(Channel)]
    pub channel: ChannelId,
    pub format: Format,
    pub map: MapId,
    pub number: i64,
    pub started: Timestamp,
    pub ended: Option<Timestamp>,
}

/// A guess that settled a round at a location, in the format the channel played. A region guess names its region and
/// has a verdict; a spot guess scores points (in a streak only a 5k settles, as an exact guess); a hedge or game round
/// skipped has neither. A guess that counted belongs to its run.
#[derive(Record, Clone, Debug, PartialEq)]
#[record(table = "guesses", index(user, at), index(run))]
pub(crate) struct Guess {
    #[key]
    pub id: Option<GuessId>,
    #[refers(Channel)]
    pub channel: ChannelId,
    pub user: UserId,
    #[refers(Location)]
    pub spot: LocationId,
    pub format: Format,
    pub guessed: Option<String>,
    pub verdict: Option<Verdict>,
    pub points: Option<Points>,
    #[refers(Run)]
    pub run: Option<RunId>,
    pub map: Option<MapId>,
    pub mode: Mode,
    pub at: Timestamp,
}

/// Every table, parents before the tables that refer to them.
const TABLES: [&Table; 4] = [&Location::TABLE, &Channel::TABLE, &Run::TABLE, &Guess::TABLE];

/// `scored` is every region guess with its answer, the shape each region statistic reads; `participants` is each
/// run's players and the rounds they counted in it, read by leaderboards, profiles, trophies and `!participants`.
const VIEWS: &str = "
CREATE VIEW scored AS
SELECT g.id, g.channel, g.user, g.spot, g.run, g.map, g.mode, g.at, s.region, g.guessed, g.verdict,
    g.verdict != 'wrong' AS correct
FROM guesses g
JOIN spots s ON s.id = g.spot
WHERE g.verdict IS NOT NULL;

CREATE VIEW participants AS
SELECT run, user, COUNT(*) AS guesses
FROM guesses
WHERE run IS NOT NULL
GROUP BY run, user;";

pub(crate) fn create(conn: &rusqlite::Connection) -> rusqlite::Result<()> {
    for table in TABLES {
        conn.execute_batch(&table.schema())?;
    }
    conn.execute_batch(VIEWS)
}

streakbot_core::named! {
    /// How a scored guess went: wrong, right, or right to the spot (a 5k).
    pub enum Verdict {
        Wrong = "wrong",
        Right = "right",
        Exact = "exact",
    }
}

streakbot_core::sql_named!(Verdict);

/// A moment, in whole seconds since the Unix epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Timestamp(pub i64);

impl Timestamp {
    pub fn now() -> Timestamp {
        Timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| since.as_secs() as i64),
        )
    }
}

impl ToSql for Timestamp {
    fn to_sql(&self, assign: rusqlite::types::Assign) -> rusqlite::Result<()> {
        self.0.to_sql(assign)
    }
}

impl FromSql for Timestamp {
    fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
        i64::column_result(value).map(Timestamp)
    }
}

#[cfg(test)]
mod tests {
    use rusqlite::Connection;
    use streakbot_core::Coord;

    use super::*;

    fn conn() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.pragma_update(None, "foreign_keys", true).unwrap();
        create(&conn).unwrap();
        conn
    }

    #[test]
    fn every_record_reads_back_what_it_wrote() {
        let conn = conn();
        let location = Location {
            id: Some(LocationId(1)),
            provider: Provider::Yandex,
            pano: "1310792942_684866860_23_1717916340".into(),
            lat: 55.7558,
            lng: 37.6173,
            preset: "russia".into(),
            region: "Moscow".into(),
            locality: Some("Moscow".into()),
            scene: Some("{}".into()),
        };
        assert_eq!(location.put(&conn).unwrap(), 1);
        assert_eq!(Location::get(&conn, &LocationId(1)).unwrap(), Some(location));
        let channel = Channel {
            id: ChannelId(10),
            map: MapId("645fee824b5a2a4652553378".into()),
            format: Format::Hedge,
            mode: Mode::Nm,
            streak: 3,
            current: Some(LocationId(1)),
            next: None,
            bounds: Some(Bounds {
                min: Coord::new(52.99, 36.05),
                max: Coord::new(54.85, 38.9),
            }),
        };
        channel.put(&conn).unwrap();
        assert_eq!(Channel::get(&conn, &ChannelId(10)).unwrap(), Some(channel));
        let run = Run {
            id: None,
            channel: ChannelId(10),
            format: Format::Hedge,
            map: MapId("645fee824b5a2a4652553378".into()),
            number: 3,
            started: Timestamp(1_759_343_351),
            ended: Some(Timestamp(1_759_347_406)),
        };
        let id = RunId(run.insert(&conn).unwrap());
        assert_eq!(Run::get(&conn, &id).unwrap(), Some(Run { id: Some(id), ..run }));
        let region = |verdict| (Some("Moscow".to_owned()), Some(verdict), None);
        let settled = [
            region(Verdict::Wrong),
            region(Verdict::Right),
            (Some("Moscow".into()), Some(Verdict::Exact), Some(Points::MAX)),
            (None, None, Some(Points(4312))),
        ];
        for (guessed, verdict, points) in settled {
            let guess = Guess {
                id: None,
                channel: ChannelId(10),
                user: UserId(1001),
                spot: LocationId(1),
                format: Format::Hedge,
                guessed,
                verdict,
                points,
                run: Some(id),
                map: None,
                mode: Mode::Nmpz,
                at: Timestamp(1_759_343_351),
            };
            let key = GuessId(guess.insert(&conn).unwrap());
            assert_eq!(Guess::get(&conn, &key).unwrap(), Some(Guess { id: Some(key), ..guess }));
        }
    }

    #[test]
    fn foreign_keys_refuse_unknown_parents() {
        let conn = conn();
        let channel = Channel {
            id: ChannelId(10),
            map: MapId("x".into()),
            format: Format::Streak,
            mode: Mode::Nmpz,
            streak: 0,
            current: Some(LocationId(9)),
            next: None,
            bounds: None,
        };
        assert!(channel.put(&conn).is_err());
        let run = Run {
            id: None,
            channel: ChannelId(10),
            format: Format::Streak,
            map: MapId("x".into()),
            number: 1,
            started: Timestamp(0),
            ended: None,
        };
        assert!(run.insert(&conn).is_err());
    }

    #[test]
    fn the_schema_is_what_the_records_declare() {
        assert_eq!(
            Guess::TABLE.schema(),
            "CREATE TABLE IF NOT EXISTS guesses (
    id INTEGER PRIMARY KEY,
    channel INTEGER NOT NULL,
    user INTEGER NOT NULL,
    spot INTEGER NOT NULL,
    format TEXT NOT NULL,
    guessed TEXT,
    verdict TEXT,
    points INTEGER,
    run INTEGER,
    map TEXT,
    mode TEXT NOT NULL,
    at INTEGER NOT NULL,
    FOREIGN KEY (channel) REFERENCES channels (id),
    FOREIGN KEY (spot) REFERENCES spots (id),
    FOREIGN KEY (run) REFERENCES runs (id)
);
CREATE INDEX IF NOT EXISTS guesses_user_at ON guesses (user, at);
CREATE INDEX IF NOT EXISTS guesses_run ON guesses (run)"
        );
    }
}
