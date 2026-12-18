use rusqlite::Connection;
use streakbot_core::{Format, Maps, UserId};

use super::*;

pub(crate) const FIXTURE: &str = include_str!("fixture.sql");

/// The maps the bot ships with.
pub(crate) fn maps() -> Maps {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Maps::load(&repo.join("maps.toml"), &repo.join("presets")).unwrap()
}
const ALICE: UserId = UserId(1001);
const EVE: UserId = UserId(1005);

/// The legacy fixture, migrated.
pub(crate) fn fixture() -> Connection {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(FIXTURE).unwrap();
    crate::migrate::migrate(&mut conn, None, maps().default_map()).unwrap();
    conn
}

fn scope(words: &str) -> Scope {
    streakbot_core::Choice::read(words.split_whitespace(), &maps())
        .unwrap()
        .0
        .into()
}

fn profile(conn: &Connection, user: UserId, words: &str) -> Option<Profile> {
    Option::<Profile>::read(conn, &(Whose::Player(user), scope(words))).unwrap()
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |row| row.get(0)).unwrap()
}

#[test]
fn average_solo_streak_is_the_plain_mean_of_distinct_solo_streaks() {
    let conn = fixture();
    let solo = "SELECT AVG(runs.number) FROM runs JOIN participants p ON p.run = runs.id
        WHERE p.user = 1001 AND runs.id IN (SELECT run FROM participants GROUP BY run HAVING COUNT(*) = 1)
        AND runs.id IN (SELECT run FROM guesses WHERE mode != 'nm')";
    let expected: f64 = conn.query_row(solo, [], |row| row.get(0)).unwrap();
    let unfiltered = profile(&conn, ALICE, "").unwrap().average_solo;
    assert_eq!(unfiltered, Some(expected));
    assert_eq!(profile(&conn, ALICE, "mode:nmpz").unwrap().average_solo, unfiltered);
}

#[test]
fn recent_accuracy_respects_the_map() {
    let conn = fixture();
    let latest = "SELECT ROUND(SUM(correct) * 100.0 / 100, 1) FROM (SELECT correct FROM scored
        WHERE user = 1001 AND map = '645fee824b5a2a4652553378' AND mode != 'nm' ORDER BY at DESC LIMIT 100)";
    let expected: f64 = conn.query_row(latest, [], |row| row.get(0)).unwrap();
    assert_eq!(
        profile(&conn, ALICE, "map:aar")
            .unwrap()
            .personal
            .unwrap()
            .recent
            .unwrap()
            .last,
        expected
    );
    let abr_rounds = count(
        &conn,
        "SELECT COUNT(*) FROM guesses WHERE user = 1001 AND map = '62e309bfac02fca31aa404b8'",
    );
    assert!(abr_rounds < 100);
    assert_eq!(profile(&conn, ALICE, "map:abr").unwrap().personal.unwrap().recent, None);
}

#[test]
fn filters_never_fail_on_missing_streaks() {
    // Eve's streaks are all assisted, and the Yandex map has no solo streak at all.
    let conn = fixture();
    let eve = profile(&conn, EVE, "mode:nm").unwrap();
    assert_eq!((eve.personal.as_ref().unwrap().best_solo, eve.average_solo), (0, None));
    assert!(eve.personal.as_ref().unwrap().best_assisted > 0);
    assert_eq!(
        profile(&conn, UserId(1002), "map:yandex")
            .unwrap()
            .personal
            .unwrap()
            .record,
        0
    );
    assert_eq!(profile(&conn, UserId(9999), "map:aar"), None);
}

#[test]
fn global_stats_filter_by_map() {
    let conn = fixture();
    let aar = Option::<Profile>::read(&conn, &(Whose::Everyone, scope("map:aar")))
        .unwrap()
        .unwrap();
    let rounds = count(
        &conn,
        "SELECT COUNT(*) FROM guesses WHERE map = '645fee824b5a2a4652553378' AND mode != 'nm'",
    );
    assert_eq!(aar.totals.unwrap().guesses, rounds);
    assert_eq!(aar.points.unwrap().average, None);
    assert!(aar.average_solo.unwrap() > 0.0);
}

#[test]
fn chart_dates_are_inclusive_utc_days() {
    let conn = fixture();
    let window = |words: &[&str]| scope("").within(Window::parse(words).unwrap());
    let day = Vec::<Attempt>::read(&conn, &(ALICE, window(&["2025-10-02", "2025-10-02"]))).unwrap();
    let expected = count(
        &conn,
        "SELECT COUNT(*) FROM guesses WHERE user = 1001 AND mode != 'nm' AND date(at, 'unixepoch') = '2025-10-02'",
    );
    assert!(expected > 0);
    assert_eq!(day.len() as i64, expected);
    assert!(day.windows(2).all(|pair| pair[0].at <= pair[1].at));
    let everything = Vec::<Attempt>::read(&conn, &(ALICE, window(&["36500"]))).unwrap();
    assert_eq!(
        everything.len(),
        Vec::<Attempt>::read(&conn, &(ALICE, scope(""))).unwrap().len()
    );
    assert!(
        Vec::<Attempt>::read(&conn, &(ALICE, window(&["-1"])))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn leaderboard_lists_the_top_five_by_number() {
    let conn = fixture();
    let maps = maps();
    let board = |format| Leaderboard {
        board: std::sync::Arc::clone(&maps.default_map().board),
        format,
        filter: LeaderboardFilter {
            ranking: Ranking::All,
            team: Some(crate::Team::Solo),
        },
        scope: scope(""),
    };
    let all = Vec::<LeaderboardRow>::read(&conn, &board(Format::Streak)).unwrap();
    assert_eq!(all.len(), 5);
    assert!(all.windows(2).all(|pair| pair[0].number >= pair[1].number));
    assert!(
        Vec::<LeaderboardRow>::read(&conn, &board(Format::Hedge))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_preset_counts_only_the_rounds_it_names() {
    let conn = fixture();
    let guesses = |scope: Scope| {
        let profile = Option::<Profile>::read(&conn, &(Whose::Player(ALICE), scope)).unwrap();
        profile.unwrap().totals.unwrap().guesses
    };
    let named = |preset: &str| Scope {
        preset: Some(preset.into()),
        ..Scope::default()
    };
    let before = guesses(Scope::default());
    conn.execute_batch(
        "INSERT INTO spots (provider, pano, lat, lng, preset, region) VALUES ('google', 'far', 1.0, 2.0, 'countries', 'RU');
         INSERT INTO guesses (channel, user, spot, format, guessed, verdict, points, mode, at)
         SELECT 10, 1001, MAX(id), 'streak', 'RU', 'exact', 5000, 'nmpz', 0 FROM spots;",
    )
    .unwrap();
    assert_eq!(
        (
            guesses(named("russia")),
            guesses(named("countries")),
            guesses(Scope::default())
        ),
        (before, 1, before + 1)
    );
    let elsewhere = Vec::<FiveK>::read(&conn, &(ALICE, "countries".into())).unwrap();
    assert_eq!(
        elsewhere,
        [FiveK {
            location: "RU".into(),
            count: 1
        }]
    );
}

#[test]
fn five_ks_count_every_mode_and_map() {
    let conn = fixture();
    let five_ks = Vec::<FiveK>::read(&conn, &(ALICE, "russia".into())).unwrap();
    let total = count(
        &conn,
        "SELECT COUNT(*) FROM guesses WHERE verdict = 'exact' AND user = 1001",
    );
    assert_eq!(five_ks.iter().map(|row| row.count).sum::<i64>(), total);
    assert!(five_ks.windows(2).all(|pair| pair[0].count >= pair[1].count));
}

#[tokio::test]
async fn reports_run_through_the_store() {
    let store = Store {
        conn: std::sync::Arc::new(std::sync::Mutex::new(fixture())),
    };
    let masters = store
        .report::<Vec<Accuracy>>((RegionRanking::Records(Whose::Everyone), Scope::default()))
        .await
        .unwrap();
    let mine = store
        .report::<Vec<Accuracy>>((RegionRanking::Records(Whose::Player(ALICE)), Scope::default()))
        .await
        .unwrap();
    assert_eq!(
        mine,
        masters
            .into_iter()
            .filter(|master| master.user == ALICE)
            .collect::<Vec<_>>()
    );
}
