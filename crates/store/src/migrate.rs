mod legacy;

use std::path::{Path, PathBuf};

use rusqlite::{Connection, Transaction};
use streakbot_core::Map;

use crate::{Result, StoreError, schema};

/// A step is given the map a channel plays when nothing says otherwise, and with it the preset its answers are in.
type Step = fn(&Transaction, &Map) -> Result<()>;

/// Step `n` moves a database from version `n` (its `user_version`) to `n + 1`.
const STEPS: [Step; 1] = [first];

/// Version 1: the schema the records declare, filled from a legacy database when there is one.
fn first(tx: &Transaction, default: &Map) -> Result<()> {
    match legacy::found(tx)? {
        true => legacy::lift(tx, default),
        false => Ok(schema::create(tx)?),
    }
}

/// Brings the database up to the latest version. A database that already holds tables is first copied to
/// `<file>.<UTC time>.bak` beside it; then every pending step runs in one transaction, foreign keys checked at the end.
pub(crate) fn migrate(conn: &mut Connection, file: Option<&Path>, default: &Map) -> Result<()> {
    let version = conn.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))? as usize;
    if version > STEPS.len() {
        return Err(StoreError::Newer(version));
    }
    if version < STEPS.len() {
        if let Some(file) = file {
            if holds_tables(conn)? {
                let copy = backup(conn, file)?;
                tracing::info!("Backed up the database to {}", copy.display());
            }
        }
        conn.pragma_update(None, "foreign_keys", false)?;
        let tx = conn.transaction()?;
        for (from, step) in STEPS.iter().enumerate().skip(version) {
            step(&tx, default)?;
            tx.pragma_update(None, "user_version", (from + 1) as i64)?;
            tracing::info!("Database migrated to version {}", from + 1);
        }
        let broken: i64 = tx.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |row| row.get(0))?;
        if broken > 0 {
            return Err(StoreError::Migration(format!("{broken} rows break a foreign key")));
        }
        tx.commit()?;
    }
    conn.pragma_update(None, "foreign_keys", true)?;
    Ok(())
}

fn holds_tables(conn: &Connection) -> rusqlite::Result<bool> {
    conn.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table'")?
        .exists([])
}

fn backup(conn: &Connection, file: &Path) -> Result<PathBuf> {
    let stamp: String = conn.query_row("SELECT strftime('%Y%m%dT%H%M%SZ', 'now')", [], |row| row.get(0))?;
    let mut copy = file.as_os_str().to_owned();
    copy.push(format!(".{stamp}.bak"));
    let copy = PathBuf::from(copy);
    let target = copy
        .to_str()
        .ok_or_else(|| StoreError::Migration(format!("{} is not a UTF-8 path", copy.display())))?;
    conn.execute("VACUUM INTO ?1", [target])?;
    Ok(copy)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::Store;
    use crate::stats::tests::{FIXTURE, maps};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("streakbot-migrate-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn legacy_file(dir: &Path, sql: &str) -> PathBuf {
        let file = dir.join("game_state.db");
        Connection::open(&file).unwrap().execute_batch(sql).unwrap();
        file
    }

    fn backups(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.ends_with(".bak"))
            .collect()
    }

    fn rows(conn: &Connection, sql: &str) -> Vec<Vec<String>> {
        let mut statement = conn.prepare(sql).unwrap();
        let width = statement.column_count();
        statement
            .query_map([], |row| {
                (0..width)
                    .map(|index| {
                        row.get::<_, rusqlite::types::Value>(index).map(|value| match value {
                            rusqlite::types::Value::Null => "NULL".to_owned(),
                            rusqlite::types::Value::Integer(n) => n.to_string(),
                            rusqlite::types::Value::Real(n) => n.to_string(),
                            rusqlite::types::Value::Text(text) => text,
                            rusqlite::types::Value::Blob(_) => "blob".to_owned(),
                        })
                    })
                    .collect()
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    fn count(conn: &Connection, sql: &str) -> i64 {
        conn.query_row(sql, [], |row| row.get(0)).unwrap()
    }

    fn version(conn: &Connection) -> i64 {
        conn.pragma_query_value(None, "user_version", |row| row.get(0)).unwrap()
    }

    fn reopened(file: &Path) -> Connection {
        Store::open(file, &maps()).unwrap();
        Connection::open(file).unwrap()
    }

    #[test]
    fn a_legacy_database_moves_into_the_new_schema() {
        let dir = scratch("legacy");
        let file = legacy_file(&dir, FIXTURE);
        let conn = reopened(&file);
        assert_eq!(version(&conn), 1);
        assert_eq!(
            rows(
                &conn,
                "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
            ),
            [
                ["index", "guesses_run"],
                ["index", "guesses_user_at"],
                ["index", "runs_channel_ended"],
                ["table", "channels"],
                ["table", "guesses"],
                ["table", "runs"],
                ["table", "spots"],
                ["view", "participants"],
                ["view", "scored"],
            ]
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM guesses"), 799 - 4);
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM guesses WHERE guessed = '5k guess'"),
            0
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM guesses WHERE verdict = 'exact'"), 28);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM guesses WHERE points = 5000"), 28);
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM guesses WHERE format = 'streak'"),
            799 - 4
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM scored"), 799 - 4);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM spots"), 799 - 4);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM spots WHERE scene IS NOT NULL"), 0);
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM runs WHERE format = 'streak'"),
            194 - 2
        );
        assert_eq!(
            rows(&conn, "SELECT * FROM channels ORDER BY id"),
            [
                [
                    "10",
                    "645fee824b5a2a4652553378",
                    "streak",
                    "nmpz",
                    "1",
                    "NULL",
                    "NULL",
                    "NULL"
                ],
                [
                    "20",
                    "62e309bfac02fca31aa404b8",
                    "streak",
                    "nm",
                    "3",
                    "NULL",
                    "NULL",
                    "NULL"
                ],
                [
                    "30",
                    "62e309bfac02fca31aa404b8",
                    "streak",
                    "nmpz",
                    "0",
                    "NULL",
                    "NULL",
                    "NULL"
                ],
            ]
        );
        assert_eq!(
            rows(&conn, "SELECT * FROM guesses WHERE id = 1"),
            [[
                "1",
                "10",
                "1001",
                "1",
                "streak",
                "RU-NVS",
                "right",
                "NULL",
                "1",
                "645fee824b5a2a4652553378",
                "nm",
                "1759343351"
            ]]
        );
        assert_eq!(
            rows(&conn, "SELECT provider, pano, region FROM spots WHERE id = 1"),
            [["google", "pano0001", "RU-NVS"]]
        );
        assert_eq!(
            rows(
                &conn,
                "SELECT format, map, number, started, ended FROM runs WHERE id = 1"
            ),
            [["streak", "645fee824b5a2a4652553378", "1", "1759343351", "1759347406"]]
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM pragma_foreign_key_check"), 0);
    }

    #[test]
    fn the_legacy_file_is_backed_up_first_and_once() {
        let dir = scratch("backup");
        let file = legacy_file(&dir, FIXTURE);
        reopened(&file);
        let made = backups(&dir);
        assert_eq!(made.len(), 1);
        assert!(made[0].starts_with("game_state.db.") && made[0].ends_with("Z.bak"));
        let copy = Connection::open(dir.join(&made[0])).unwrap();
        assert_eq!(version(&copy), 0);
        assert_eq!(count(&copy, "SELECT COUNT(*) FROM rounds"), 799);

        let conn = reopened(&file);
        assert_eq!(backups(&dir), made);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM guesses"), 799 - 4);
    }

    #[test]
    fn a_fresh_database_starts_at_the_new_schema_without_a_backup() {
        let dir = scratch("fresh");
        let conn = reopened(&dir.join("game_state.db"));
        assert_eq!(version(&conn), 1);
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"),
            4
        );
        assert!(backups(&dir).is_empty());
    }

    #[test]
    fn an_older_legacy_database_without_modes_or_five_ks_moves_too() {
        let dir = scratch("older");
        let file = legacy_file(
            &dir,
            "CREATE TABLE rounds (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, user_id INTEGER,
                streak_id INTEGER, pano_id TEXT, actual_location TEXT, guessed_location TEXT, is_correct BOOLEAN,
                lat REAL, lng REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, map TEXT);
             CREATE TABLE streaks (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, number INTEGER NOT NULL,
                start_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, end_timestamp DATETIME);
             INSERT INTO streaks (channel_id, number) VALUES (5, 1);
             INSERT INTO rounds (channel_id, user_id, streak_id, pano_id, actual_location, guessed_location,
                is_correct, lat, lng, map)
             VALUES (5, 9, 1, '1310792942_684866860_23_1717916340', 'Moscow', 'Moscow', 1, 55.7, 37.6, NULL),
                    (5, 9, NULL, 'abc', 'Moscow', '5k guess', 0, 55.7, 37.6, NULL);",
        );
        let conn = reopened(&file);
        assert_eq!(
            rows(
                &conn,
                "SELECT g.mode, g.verdict, s.provider FROM guesses g JOIN spots s ON s.id = g.spot"
            ),
            [["nmpz", "right", "yandex"]]
        );
        assert_eq!(
            rows(&conn, "SELECT id, map, mode, streak FROM channels"),
            [["5", "645fee824b5a2a4652553378", "nmpz", "0"]]
        );
        assert_eq!(rows(&conn, "SELECT user, guesses FROM participants"), [["9", "1"]]);
    }

    #[test]
    fn only_the_streak_a_channel_still_counts_stays_open() {
        let dir = scratch("stale");
        let file = legacy_file(
            &dir,
            "CREATE TABLE game_state (channel_id INTEGER PRIMARY KEY, streak INTEGER, game_data TEXT,
                current_round TEXT, next_round TEXT);
             CREATE TABLE streaks (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, number INTEGER NOT NULL,
                start_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, end_timestamp DATETIME);
             CREATE TABLE rounds (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, user_id INTEGER,
                streak_id INTEGER, pano_id TEXT, actual_location TEXT, guessed_location TEXT, is_correct BOOLEAN,
                lat REAL, lng REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, map TEXT);
             INSERT INTO game_state (channel_id, streak) VALUES (5, 0), (6, 2);
             INSERT INTO streaks (channel_id, number) VALUES (5, 3), (6, 1), (6, 2);
             INSERT INTO rounds (channel_id, user_id, streak_id, pano_id, actual_location, guessed_location,
                is_correct, lat, lng, timestamp)
             VALUES (5, 9, 1, 'a', 'Moscow', 'Moscow', 1, 55.7, 37.6, '2025-01-01 10:00:00'),
                    (6, 9, 2, 'b', 'Moscow', 'Moscow', 1, 55.7, 37.6, '2025-01-01 11:00:00'),
                    (6, 9, 3, 'c', 'Moscow', 'Moscow', 1, 55.7, 37.6, '2025-01-01 12:00:00');",
        );
        let conn = reopened(&file);
        assert_eq!(
            rows(&conn, "SELECT id, ended FROM runs ORDER BY id"),
            [["1", "1735725600"], ["2", "1735729200"], ["3", "NULL"]]
        );
    }

    #[test]
    fn a_five_k_logged_twice_moves_as_one_exact_guess() {
        let dir = scratch("twins");
        let file = legacy_file(
            &dir,
            &format!(
                "{ROUNDS} (5, 9, 'abc', 'Moscow', 'Moscow', 1, 55.7, 37.6), (5, 9, 'abc', 'Moscow', 'Moscow', 1, 55.7, 37.6),
                    (5, 9, 'def', 'Moscow', 'Moscow', 1, 55.7, 37.6), (5, 8, 'def', 'Moscow', 'Moscow', 1, 55.7, 37.6),
                    (5, 8, '', 'Moscow', 'Moscow', 1, 55.7, 37.6), (5, 8, '', 'Moscow', 'Moscow', 1, 55.7, 37.6);
                 CREATE TABLE five_k_guesses (id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INTEGER NOT NULL);
                 INSERT INTO five_k_guesses (round_id) VALUES (1);"
            ),
        );
        let conn = reopened(&file);
        assert_eq!(
            rows(&conn, "SELECT id, user, verdict FROM guesses ORDER BY id"),
            [
                ["1", "9", "exact"],
                ["3", "9", "right"],
                ["4", "8", "right"],
                ["5", "8", "right"],
                ["6", "8", "right"]
            ]
        );
    }

    const ROUNDS: &str = "CREATE TABLE rounds (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER,
        user_id INTEGER, streak_id INTEGER, pano_id TEXT, actual_location TEXT, guessed_location TEXT,
        is_correct BOOLEAN, lat REAL, lng REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, map TEXT);
        INSERT INTO rounds (channel_id, user_id, pano_id, actual_location, guessed_location, is_correct, lat, lng)
        VALUES ";

    #[test]
    fn regions_become_stable_ids_and_spots_named_twice_become_one() {
        let dir = scratch("stable");
        let file = legacy_file(
            &dir,
            &format!(
                "{ROUNDS} (5, 9, 'abc', 'Moscow', 'Tver', 0, 55.7, 37.6), (5, 9, 'abc', 'Moskva', 'moscow', 1, 55.7, 37.6)"
            ),
        );
        let conn = reopened(&file);
        assert_eq!(rows(&conn, "SELECT id, region FROM spots"), [["1", "RU-MOW"]]);
        assert_eq!(
            rows(&conn, "SELECT spot, guessed, verdict FROM guesses ORDER BY id"),
            [["1", "RU-TVE", "wrong"], ["1", "RU-MOW", "right"]]
        );
    }

    #[test]
    fn a_region_the_preset_does_not_know_stops_the_migration_untouched() {
        let dir = scratch("unknown");
        let file = legacy_file(
            &dir,
            &format!("{ROUNDS} (5, 9, 'abc', 'Atlantis', 'Moscow', 0, 1.0, 2.0)"),
        );
        let error = Store::open(&file, &maps()).err().unwrap();
        assert_eq!(
            error.to_string(),
            r#"migration failed: the russia preset has no region called "Atlantis""#
        );
        let conn = Connection::open(&file).unwrap();
        assert_eq!(version(&conn), 0);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM rounds"), 1);
    }
    fn schema(conn: &Connection) -> Vec<Vec<String>> {
        rows(
            conn,
            "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name",
        )
    }

    #[test]
    fn fresh_and_migrated_databases_end_with_the_schema_the_records_declare() {
        let declared = Connection::open_in_memory().unwrap();
        schema::create(&declared).unwrap();
        let dir = scratch("schema");
        let migrated = reopened(&legacy_file(&dir, FIXTURE));
        let fresh = reopened(&dir.join("fresh.db"));
        assert_eq!(schema(&migrated), schema(&declared));
        assert_eq!(schema(&fresh), schema(&declared));
    }

    #[test]
    fn a_streak_becomes_a_run_on_the_map_most_of_its_rounds_were_on() {
        let dir = scratch("runs");
        let file = legacy_file(
            &dir,
            r#"CREATE TABLE game_state (channel_id INTEGER PRIMARY KEY, streak INTEGER, game_data TEXT,
                current_round TEXT, next_round TEXT);
             CREATE TABLE streaks (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, number INTEGER NOT NULL,
                start_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, end_timestamp DATETIME);
             CREATE TABLE rounds (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER, user_id INTEGER,
                streak_id INTEGER, pano_id TEXT, actual_location TEXT, guessed_location TEXT, is_correct BOOLEAN,
                lat REAL, lng REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, map TEXT, mode TEXT);
             CREATE TABLE five_k_guesses (id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INTEGER NOT NULL);
             INSERT INTO game_state (channel_id, streak, game_data) VALUES (5, 1, '{"map": "home"}');
             INSERT INTO streaks (channel_id, number, start_timestamp, end_timestamp)
             VALUES (5, 3, '1970-01-01 00:00:00', '1970-01-01 00:00:09'),
                    (5, 2, '1970-01-01 00:00:10', '1970-01-01 00:00:19'),
                    (5, 1, '1970-01-01 00:00:20', NULL);
             INSERT INTO rounds (channel_id, user_id, streak_id, pano_id, actual_location, guessed_location,
                is_correct, lat, lng, timestamp, map, mode)
             VALUES (5, 9, 1, 'a', 'Moscow', 'Moscow', 1, 55.7, 37.6, '1970-01-01 00:00:01', 'b', 'nmpz'),
                    (5, 9, 1, 'b', 'Moscow', 'Moscow', 1, 55.7, 37.6, '1970-01-01 00:00:02', 'a', 'nmpz'),
                    (5, 9, 1, 'c', 'Moscow', 'Moscow', 1, 55.7, 37.6, '1970-01-01 00:00:03', 'b', 'nmpz'),
                    (5, 9, NULL, 'd', 'Moscow', 'Tver', 0, 55.7, 37.6, '1970-01-01 00:00:04', 'b', 'nmpz'),
                    (5, 9, 2, 'e', 'Moscow', 'Moscow', 1, 55.7, 37.6, '1970-01-01 00:00:11', 'b', 'nm'),
                    (5, 9, 2, 'f', 'Moscow', 'Moscow', 1, 55.7, 37.6, '1970-01-01 00:00:12', 'a', 'nm'),
                    (5, 9, 3, 'g', 'Moscow', 'Moscow', 1, 55.7, 37.6, '1970-01-01 00:00:21', NULL, 'nmpz');
             INSERT INTO five_k_guesses (round_id) VALUES (3);"#,
        );
        let conn = reopened(&file);
        assert_eq!(
            rows(&conn, "SELECT id, format, map, number, ended FROM runs ORDER BY id"),
            [
                ["1", "streak", "b", "3", "9"],
                ["2", "streak", "a", "2", "19"],
                ["3", "streak", "home", "1", "NULL"]
            ]
        );
        assert_eq!(
            rows(
                &conn,
                "SELECT verdict, points, run FROM guesses WHERE at <= 4 ORDER BY id"
            ),
            [
                ["right", "NULL", "1"],
                ["right", "NULL", "1"],
                ["exact", "5000", "1"],
                ["wrong", "NULL", "NULL"]
            ]
        );
        assert_eq!(
            rows(&conn, "SELECT run, user, guesses FROM participants ORDER BY run"),
            [["1", "9", "3"], ["2", "9", "2"], ["3", "9", "1"]]
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM pragma_foreign_key_check"), 0);
    }

    #[test]
    fn a_point_guess_has_no_verdict_and_is_not_scored() {
        let store = Store::memory(&maps()).unwrap();
        let conn = store.conn.lock().unwrap();
        conn.execute_batch(
            "INSERT INTO spots (provider, pano, lat, lng, preset, region) VALUES ('google', 'abc', 55.7, 37.6, 'russia', 'RU-MOW');
             INSERT INTO channels (id, map, format, mode, streak) VALUES (5, 'm', 'hedge', 'nmpz', 0);
             INSERT INTO runs (channel, format, map, number, started) VALUES (5, 'hedge', 'm', 1, 0);
             INSERT INTO guesses (channel, user, spot, format, points, run, map, mode, at)
             VALUES (5, 9, 1, 'hedge', 4312, 1, 'm', 'nmpz', 0);",
        )
        .unwrap();
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM scored"), 0);
        assert_eq!(
            rows(&conn, "SELECT run, user, guesses FROM participants"),
            [["1", "9", "1"]]
        );
    }

    #[test]
    fn foreign_keys_hold_after_opening() {
        let store = Store::memory(&maps()).unwrap();
        let conn = store.conn.lock().unwrap();
        assert_eq!(count(&conn, "PRAGMA foreign_keys"), 1);
        let orphan = conn.execute(
            "INSERT INTO guesses (channel, user, spot, format, guessed, verdict, mode, at)
             VALUES (1, 1, 99, 'streak', 'Moscow', 'right', 'nmpz', 0)",
            [],
        );
        assert!(orphan.is_err());
    }

    #[test]
    fn a_newer_database_is_refused() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.pragma_update(None, "user_version", 9).unwrap();
        let maps = maps();
        assert!(matches!(
            migrate(&mut conn, None, maps.default_map()),
            Err(StoreError::Newer(9))
        ));
    }
}
