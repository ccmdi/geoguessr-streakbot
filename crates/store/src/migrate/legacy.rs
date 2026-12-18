//! The one place that knows the legacy database: `game_state` with its JSON blobs, `maps`, `rounds`, `streaks`,
//! `streak_participants`, `five_k_guesses` and two views.

use rusqlite::{Connection, Transaction};

use crate::{Result, StoreError, schema};
use streakbot_core::Map;

const TABLES: [&str; 6] = [
    "game_state",
    "maps",
    "rounds",
    "streaks",
    "streak_participants",
    "five_k_guesses",
];

/// Every legacy table as the last legacy schema has it, for databases an older bot left without some of them.
const SHAPE: &str = "
CREATE TABLE IF NOT EXISTS game_state (
    channel_id INTEGER PRIMARY KEY, streak INTEGER, game_data TEXT, current_round TEXT, next_round TEXT
);
CREATE TABLE IF NOT EXISTS maps (map_id TEXT PRIMARY KEY, map_name TEXT);
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, user_id INTEGER, streak_id INTEGER, pano_id TEXT,
    actual_location TEXT, guessed_location TEXT, is_correct BOOLEAN, lat REAL, lng REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, map TEXT
);
CREATE TABLE IF NOT EXISTS streaks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, number INTEGER NOT NULL,
    start_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, end_timestamp DATETIME
);
CREATE TABLE IF NOT EXISTS streak_participants (
    streak_id INTEGER, user_id INTEGER, guesses_count INTEGER DEFAULT 1, PRIMARY KEY (streak_id, user_id)
);
CREATE TABLE IF NOT EXISTS five_k_guesses (id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INTEGER NOT NULL);
DROP VIEW IF EXISTS player_stats;
DROP VIEW IF EXISTS player_subdivision_stats;";

/// The legacy rounds worth keeping, in the new vocabulary. Rows a scheme before 5Ks were logged once wrote as
/// `'5k guess'`, and rows missing what a guess needs, are left behind. A 5K was also logged twice, as an exact row
/// then a right one: a correct row that repeats the channel's previous correct row (same user and pano) is the same
/// guess and is left behind too. Yandex ids were told apart by length.
const KEPT: &str = "
CREATE TEMP TABLE kept AS
WITH valid AS (
    SELECT id,
        channel_id AS channel,
        user_id AS user,
        CASE length(pano_id) WHEN 34 THEN 'yandex' ELSE 'google' END AS provider,
        COALESCE(pano_id, '') AS pano,
        lat,
        lng,
        actual_location AS region,
        guessed_location AS guessed,
        CASE
            WHEN NOT is_correct THEN 'wrong'
            WHEN id IN (SELECT round_id FROM legacy_five_k_guesses) THEN 'exact'
            ELSE 'right'
        END AS verdict,
        streak_id AS streak,
        map,
        CASE mode WHEN 'nm' THEN 'nm' ELSE 'nmpz' END AS mode,
        unixepoch(timestamp) AS at
    FROM legacy_rounds
    WHERE guessed_location IS NOT '5k guess'
        AND channel_id IS NOT NULL AND user_id IS NOT NULL AND is_correct IS NOT NULL
        AND actual_location IS NOT NULL AND guessed_location IS NOT NULL
        AND lat IS NOT NULL AND lng IS NOT NULL AND unixepoch(timestamp) IS NOT NULL
),
paired AS (
    SELECT *,
        LAG(user) OVER channel_order AS previous_user,
        LAG(pano) OVER channel_order AS previous_pano,
        LAG(verdict) OVER channel_order AS previous_verdict
    FROM valid
    WINDOW channel_order AS (PARTITION BY channel ORDER BY id)
)
SELECT id, channel, user, provider, pano, lat, lng, region, guessed, verdict, streak, map, mode, at
FROM paired
WHERE NOT COALESCE(
    verdict != 'wrong' AND previous_verdict != 'wrong'
    AND user = previous_user AND pano = previous_pano AND pano != '',
    FALSE
);";

/// Every kept spot, in order of first play, its region named by stable id in the preset `?1`; spots that differed
/// only by what a region was called are one.
const SPOTS: &str = "
INSERT INTO spots (provider, pano, lat, lng, preset, region)
SELECT k.provider, k.pano, k.lat, k.lng, ?1, r.id
FROM kept k
JOIN renamed r ON r.name = k.region
GROUP BY k.provider, k.pano, k.lat, k.lng, r.id
ORDER BY MIN(k.id)";

/// Every channel any table names, playing streaks: its map and mode out of the saved game JSON (else its newest
/// round's map, else the default map `?1`). The rounds a channel had in hand are not carried over.
const CHANNELS: &str = "
INSERT INTO channels (id, map, format, mode, streak)
SELECT ids.id,
    COALESCE(
        saved.map,
        (SELECT map FROM kept WHERE channel = ids.id AND map IS NOT NULL ORDER BY at DESC, id DESC LIMIT 1),
        ?1
    ),
    'streak',
    CASE saved.mode WHEN 'nm' THEN 'nm' ELSE 'nmpz' END,
    COALESCE(saved.streak, 0)
FROM (
    SELECT channel_id AS id FROM legacy_game_state
    UNION SELECT channel FROM kept
    UNION SELECT channel_id FROM legacy_streaks WHERE channel_id IS NOT NULL
) ids
LEFT JOIN (
    SELECT channel_id,
        streak,
        CASE WHEN json_valid(game_data) THEN game_data ->> '$.map' END AS map,
        CASE WHEN json_valid(game_data) THEN game_data ->> '$.streakbotMode' END AS mode
    FROM legacy_game_state
) saved ON saved.channel_id = ids.id";

/// Streaks that have a kept round become runs, dated by their first round when undated, on the map most of their
/// rounds were on (ties going to the one played last, else their channel's map); then every kept round is a guess, a
/// 5k scoring 5,000. A streak left open is ended at its last guess unless it is the one the channel's saved streak
/// still counts.
const HISTORY: &str = "
CREATE INDEX kept_streak ON kept (streak);

INSERT INTO runs (id, channel, format, map, number, started, ended)
SELECT s.id, s.channel_id, 'streak',
    COALESCE(
        (
            SELECT k.map FROM kept k
            WHERE k.streak = s.id AND k.map IS NOT NULL
            GROUP BY k.map
            ORDER BY COUNT(*) DESC, MAX(k.at) DESC, MAX(k.id) DESC
            LIMIT 1
        ),
        (SELECT map FROM channels WHERE id = s.channel_id)
    ),
    s.number, COALESCE(unixepoch(s.start_timestamp), played.first), unixepoch(s.end_timestamp)
FROM legacy_streaks s
JOIN (SELECT streak, MIN(at) AS first FROM kept GROUP BY streak) played ON played.streak = s.id
WHERE s.channel_id IS NOT NULL
ORDER BY s.id;

INSERT INTO guesses (id, channel, user, spot, format, guessed, verdict, points, run, map, mode, at)
SELECT k.id, k.channel, k.user, s.id, 'streak', guessed.id, k.verdict, CASE k.verdict WHEN 'exact' THEN 5000 END,
    (SELECT id FROM runs WHERE id = k.streak), k.map, k.mode, k.at
FROM kept k
JOIN renamed answer ON answer.name = k.region
JOIN renamed guessed ON guessed.name = k.guessed
JOIN spots s ON (s.provider, s.pano, s.lat, s.lng, s.region) = (k.provider, k.pano, k.lat, k.lng, answer.id)
ORDER BY k.id;

UPDATE runs SET ended = (SELECT MAX(at) FROM guesses WHERE run = runs.id)
WHERE ended IS NULL AND id IS NOT (
    SELECT open.id FROM runs open
    JOIN channels c ON c.id = open.channel
    WHERE open.channel = runs.channel AND open.ended IS NULL AND open.number = c.streak AND c.streak > 0
    ORDER BY open.id DESC LIMIT 1
);";

/// What the move must have produced: each count from the new tables against the same count taken from the old.
const CHECKS: [(&str, &str, &str); 5] = [
    ("guesses", "SELECT COUNT(*) FROM guesses", "SELECT COUNT(*) FROM kept"),
    (
        "spots",
        "SELECT COUNT(*) FROM spots",
        "SELECT COUNT(*) FROM (
            SELECT DISTINCT k.provider, k.pano, k.lat, k.lng, r.id FROM kept k JOIN renamed r ON r.name = k.region
        )",
    ),
    (
        "runs",
        "SELECT COUNT(*) FROM runs",
        "SELECT COUNT(*) FROM legacy_streaks WHERE channel_id IS NOT NULL AND id IN (SELECT streak FROM kept)",
    ),
    (
        "guesses in a run",
        "SELECT COUNT(*) FROM guesses WHERE run IS NOT NULL",
        "SELECT COUNT(*) FROM kept WHERE streak IN (SELECT id FROM legacy_streaks WHERE channel_id IS NOT NULL)",
    ),
    (
        "5ks",
        "SELECT COUNT(*) FROM guesses WHERE points = 5000",
        "SELECT COUNT(*) FROM kept WHERE verdict = 'exact'",
    ),
];

/// Legacy participant rows whose count of right guesses the guesses themselves do not bear out.
const DRIFT: &str = "
SELECT COUNT(*) FROM legacy_streak_participants lp
JOIN runs ON runs.id = lp.streak_id
WHERE lp.guesses_count IS NOT (
    SELECT p.guesses FROM participants p WHERE p.run = lp.streak_id AND p.user = lp.user_id
)";

pub(super) fn found(conn: &Connection) -> rusqlite::Result<bool> {
    let mut statement = conn.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1")?;
    for table in TABLES {
        if statement.exists([table])? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Moves a legacy database into the schema the records declare and drops every legacy table, failing if any count
/// disagrees. Regions are stored by the stable ids of the default map's preset; a name that preset does not know
/// stops the move, naming it, so it can be added as an alias first.
pub(super) fn lift(tx: &Transaction, default: &Map) -> Result<()> {
    tx.execute_batch(SHAPE)?;
    let has_mode = tx
        .prepare("SELECT 1 FROM pragma_table_info('rounds') WHERE name = 'mode'")?
        .exists([])?;
    if !has_mode {
        tx.execute_batch("ALTER TABLE rounds ADD COLUMN mode TEXT DEFAULT 'nmpz'")?;
    }
    for table in TABLES {
        tx.execute_batch(&format!("ALTER TABLE {table} RENAME TO legacy_{table}"))?;
    }
    schema::create(tx)?;
    tx.execute_batch(KEPT)?;
    let regions = default.preset.regions();
    let names = tx
        .prepare("SELECT region FROM kept UNION SELECT guessed FROM kept")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    tx.execute_batch("CREATE TEMP TABLE renamed (name TEXT PRIMARY KEY, id TEXT NOT NULL)")?;
    let mut rename = tx.prepare("INSERT INTO renamed (name, id) VALUES (?1, ?2)")?;
    let mut unknown = Vec::new();
    for name in names {
        match regions.resolve(&name) {
            Some(region) => drop(rename.execute((&name, &regions[region].id))?),
            None => unknown.push(format!("{name:?}")),
        }
    }
    if !unknown.is_empty() {
        return Err(StoreError::Migration(format!(
            "the {} preset has no region called {}",
            default.preset.name,
            unknown.join(", ")
        )));
    }
    tx.execute(SPOTS, [&default.preset.name])?;
    tx.execute(CHANNELS, [&default.id])?;
    tx.execute_batch(HISTORY)?;
    for (what, new, old) in CHECKS {
        let count = |sql: &str| tx.query_row(sql, [], |row| row.get::<_, i64>(0));
        let (moved, expected) = (count(new)?, count(old)?);
        if moved != expected {
            return Err(StoreError::Migration(format!(
                "moved {moved} {what}, expected {expected}"
            )));
        }
    }
    let left: i64 = tx.query_row(
        "SELECT (SELECT COUNT(*) FROM legacy_rounds) - (SELECT COUNT(*) FROM kept)",
        [],
        |row| row.get(0),
    )?;
    let drift: i64 = tx.query_row(DRIFT, [], |row| row.get(0))?;
    tracing::info!("Left {left} legacy rounds behind; {drift} legacy participant counts differ from their guesses");
    tx.execute_batch("DROP TABLE kept; DROP TABLE renamed")?;
    for table in TABLES.iter().rev() {
        tx.execute_batch(&format!("DROP TABLE legacy_{table}"))?;
    }
    Ok(())
}
