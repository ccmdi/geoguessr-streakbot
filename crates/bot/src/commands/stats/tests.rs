use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use streakbot_core::{ChannelId, Choice, Format, MapId, Maps, Mode, Points, Provider, Setup, UserId};
use streakbot_store::history::{GuessRecord, Guessed, RunChange, SavedGame, Settled};
use streakbot_store::rusqlite::Connection;
use streakbot_store::stats::{Leaderboard, LeaderboardRow};
use streakbot_store::{Location, Store, Verdict};

use super::Stat;
use super::show::Asker;
use crate::fixture::maps;
use crate::reply::Message;

const FIXTURE: &str = include_str!("../../../../store/src/stats/fixture.sql");

/// What each stats command posts on the fixture, one scenario per command, arguments and asker. Leaderboards are
/// pictures, so [`leaderboards_rank_the_expected_runs`] checks what they rank instead.
const GOLDEN: &str = include_str!("golden.json");

fn stat(command: &str) -> Stat {
    match command {
        "stats" => Stat::Profile,
        "stats chart" => Stat::Chart,
        "stats subdivisions" => Stat::Subdivisions,
        "stats global" => Stat::Global,
        "stats global subdivisions" => Stat::GlobalSubdivisions,
        "all" => Stat::All,
        "best" => Stat::Best,
        "best g" => Stat::BestGlobal,
        "5k" => Stat::FiveK,
        other => panic!("no stats command {other}"),
    }
}

fn normalized(message: Message) -> Value {
    let embed = |embed| {
        let raw = serde_json::to_value(embed).unwrap();
        let mut out = json!({
            "title": raw["title"],
            "color": raw["color"],
            "fields": raw.get("fields").cloned().unwrap_or(json!([])),
        });
        if let Some(description) = raw.get("description") {
            out["description"] = description.clone();
        }
        out
    };
    match message {
        Message::Text(text) => json!({ "text": text }),
        Message::Embed(inner) => json!({ "embed": embed(inner) }),
        Message::Pictured(inner, file) => {
            assert!(file.data.starts_with(b"\x89PNG"));
            let mut out = embed(inner);
            out["image"] = json!(format!("attachment://{}", file.filename));
            json!({ "embed": out, "file": file.filename })
        }
        Message::File(file) => {
            panic!("stats never send {} outside an embed", file.filename)
        }
    }
}

/// A player asking in a channel on the default map.
fn asker(maps: &Maps, name: String) -> Asker {
    Asker {
        name,
        preset: Arc::clone(&maps.default_map().preset),
    }
}

/// The legacy fixture as a database file, opened (and so migrated) like the bot opens its own.
fn fixture() -> Store {
    static OPENED: AtomicUsize = AtomicUsize::new(0);
    let copy = OPENED.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("streakbot-golden-{}-{copy}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game_state.db");
    Connection::open(&file).unwrap().execute_batch(FIXTURE).unwrap();
    Store::open(&file, &maps()).unwrap()
}

#[tokio::test]
async fn commands_post_what_the_fixture_expects() {
    let store = fixture();
    let maps = maps();
    let golden: Vec<Value> = serde_json::from_str(GOLDEN).unwrap();
    let mut failures = Vec::new();
    for case in &golden {
        let words: Vec<String> = serde_json::from_value(case["args"].clone()).unwrap();
        let user = UserId(case["user"].as_u64().unwrap());
        let name = case["name"].as_str().unwrap().to_owned();
        let posts = stat(case["command"].as_str().unwrap())
            .posts(&store, &maps, user, asker(&maps, name), &words)
            .await
            .unwrap();
        let actual: Vec<Value> = posts.into_iter().map(normalized).collect();
        if actual != case["posts"].as_array().unwrap().as_slice() {
            failures.push(format!(
                "{} {:?} as {}:\n  expected {}\n  actual   {}",
                case["command"],
                words,
                user,
                case["posts"],
                Value::from(actual)
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} scenarios differ:\n{}",
        failures.len(),
        golden.len(),
        failures.join("\n")
    );
}

#[test]
fn pages_split_before_the_line_that_would_pass_the_limit() {
    let line = |n: usize| format!("{}\n", "é".repeat(n - 1));
    assert_eq!(
        super::show::pages([line(1000), line(24), line(1)]),
        [line(1000) + &line(24), line(1)]
    );
    assert!(super::show::pages(Vec::<String>::new()).is_empty());
}

#[tokio::test]
async fn five_k_locations_stay_under_the_field_limit() {
    let store = Store::memory(&maps()).unwrap();
    let history = store.history(ChannelId(1));
    let map = MapId("645fee824b5a2a4652553378".into());
    let saved = SavedGame {
        map: map.clone(),
        format: Format::Streak,
        mode: Mode::Nmpz,
        streak: 0,
        current: None,
        next: None,
        bounds: None,
    };
    history.save(saved).await.unwrap();
    for index in 0..60 {
        let region = format!("Subdivision number {index:02} of the federation");
        let location = Location {
            id: None,
            provider: Provider::Google,
            pano: format!("pano{index}"),
            lat: 55.0,
            lng: 37.0,
            preset: "russia".into(),
            region: region.clone(),
            locality: None,
            scene: None,
        };
        let record = GuessRecord {
            change: RunChange::Counts {
                round: index + 1,
                number: index + 1,
            },
            format: Format::Streak,
            map: map.clone(),
            mode: Mode::Nmpz,
            guess: Some(Guessed {
                user: UserId(7),
                location,
                settled: Settled::Named {
                    guessed: region,
                    verdict: Verdict::Exact,
                },
            }),
        };
        history.log(record).await.unwrap();
    }
    let posts = Stat::FiveK
        .posts(&store, &maps(), UserId(7), asker(&maps(), "Gus".into()), &[])
        .await
        .unwrap();
    let embed = &normalized(posts.into_iter().next().unwrap())["embed"];
    let fields = embed["fields"].as_array().unwrap();
    assert_eq!(embed["description"], "Total: **60**");
    assert!(fields.len() > 1);
    assert_eq!(fields[1]["name"], "Locations (continued)");
    assert!(
        fields
            .iter()
            .all(|field| field["value"].as_str().unwrap().chars().count() <= 1024)
    );
    let lines: usize = fields
        .iter()
        .map(|field| field["value"].as_str().unwrap().lines().count())
        .sum();
    assert_eq!(lines, 60);
}

/// A store where user 7 played one game on the default map, its rounds scoring `points`.
async fn played_game(points: [u32; 5]) -> Store {
    let store = Store::memory(&maps()).unwrap();
    play_game(&store, UserId(7), &points).await;
    store
}

/// `user` plays one game on the default map in a channel of its own, its rounds scoring `points`: a game of fewer than
/// five is left unfinished.
async fn play_game(store: &Store, user: UserId, points: &[u32]) {
    let history = store.history(ChannelId(user.0));
    let map = MapId("645fee824b5a2a4652553378".into());
    let saved = SavedGame {
        map: map.clone(),
        format: Format::Game,
        mode: Mode::Nmpz,
        streak: 0,
        current: None,
        next: None,
        bounds: None,
    };
    history.save(saved).await.unwrap();
    let total: u32 = points.iter().sum();
    for (round, &points) in (1..).zip(points) {
        let change = match round {
            5 => RunChange::Finishes {
                round,
                number: total.into(),
            },
            _ => RunChange::Counts { round, number: 0 },
        };
        let location = Location {
            id: None,
            provider: Provider::Google,
            pano: format!("pano{round}"),
            lat: 55.0,
            lng: 37.0,
            preset: "russia".into(),
            region: ["RU-MOW", "RU-TVE"][round as usize % 2].into(),
            locality: None,
            scene: None,
        };
        let record = GuessRecord {
            change,
            format: Format::Game,
            map: map.clone(),
            mode: Mode::Nmpz,
            guess: Some(Guessed {
                user,
                location,
                settled: Settled::Scored(Points(points)),
            }),
        };
        history.log(record).await.unwrap();
    }
}

async fn ask(store: &Store, stat: Stat, words: &[&str]) -> Value {
    let words: Vec<String> = words.iter().map(|word| word.to_string()).collect();
    let posts = stat
        .posts(store, &maps(), UserId(7), asker(&maps(), "Gus".into()), &words)
        .await
        .unwrap();
    normalized(posts.into_iter().next().unwrap())
}

/// The leaderboard `words` ask for in a channel playing `format` on the default map: its title, heading and backdrop
/// file, and each run as `number started players`, an assisted run's players as `id:rounds`.
async fn leaderboard_image(
    store: &Store,
    format: Format,
    words: &[&str],
) -> (String, String, Option<String>, Vec<String>) {
    let maps = maps();
    let playing = Setup {
        map: maps.default_map().clone(),
        mode: Mode::Nmpz,
        format,
    };
    let (choice, rest) = Choice::read(words.iter().copied(), &maps).unwrap();
    let board = Leaderboard::read(choice, &rest, &maps, &playing);
    let rows = store.report::<Vec<LeaderboardRow>>(board.clone()).await.unwrap();
    let leaderboard_image = super::board::leaderboard_image(&board, &rows, &HashMap::new());
    let rows = leaderboard_image.entries.iter().map(|entry| {
        let players: Vec<String> = match entry.players.as_slice() {
            [alone] => vec![alone.person.name.clone()],
            players => players
                .iter()
                .map(|player| format!("{}:{}", player.person.name, player.rounds))
                .collect(),
        };
        format!("{} {} {}", entry.number, entry.started, players.join(" "))
    });
    let backdrop = leaderboard_image
        .backdrop
        .map(|file| file.file_name().unwrap().to_string_lossy().into_owned());
    (
        leaderboard_image.board,
        leaderboard_image.heading,
        backdrop,
        rows.collect(),
    )
}

#[tokio::test]
async fn leaderboards_rank_the_expected_runs() {
    let store = fixture();
    let best = [
        "24 1767611648 1001",
        "15 1759894822 1001:11 1002:4",
        "8 1766980600 1001:4 1002:3 1003:1",
        "6 1765125917 1002:1 1003:2 1004:3",
        "6 1760954194 1001:5 1003:1",
    ];
    let assisted = [
        "15 1759894822 1001:11 1002:4",
        "8 1766980600 1001:4 1002:3 1003:1",
        "6 1765125917 1002:1 1003:2 1004:3",
        "6 1760954194 1001:5 1003:1",
        "4 1764699034 1001:1 1002:2 1004:1",
    ];
    let all_solo = [
        "24 1767611648 1001",
        "5 1762714974 1001",
        "4 1767433548 1001",
        "4 1767117291 1001",
        "4 1760540759 1001",
    ];
    let cases: [(&[&str], &str, &[&str]); 8] = [
        (&[], "Best Streaks · NMPZ", &best),
        (
            &["solo"],
            "Best Solo Streaks · NMPZ",
            &[
                "24 1767611648 1001",
                "2 1766344974 1002",
                "1 1767624608 1006",
                "1 1766429076 1003",
                "1 1765890544 1004",
            ],
        ),
        (&["assisted"], "Best Assisted Streaks · NMPZ", &assisted),
        (
            &["all"],
            "All Streaks · NMPZ",
            &[
                "24 1767611648 1001",
                "15 1759894822 1001:11 1002:4",
                "8 1766980600 1001:4 1002:3 1003:1",
                "8 1762569778 1001:6 1002:1 1003:1",
                "6 1765125917 1002:1 1003:2 1004:3",
            ],
        ),
        (&["e", "solo"], "All Solo Streaks · NMPZ", &all_solo),
        (&["mode:nm"], "Best Streaks · NM", &assisted),
        (
            &["every", "assisted", "mode:nm"],
            "All Assisted Streaks · NM",
            &[
                "15 1759894822 1001:11 1002:4",
                "8 1766980600 1001:4 1002:3 1003:1",
                "8 1762569778 1001:6 1002:1 1003:1",
                "6 1765125917 1002:1 1003:2 1004:3",
                "6 1760954194 1001:5 1003:1",
            ],
        ),
        (&["Solo", "A"], "All Solo Streaks · NMPZ", &all_solo),
    ];
    for (words, heading, rows) in cases {
        let (board, shown, backdrop, ranked) = leaderboard_image(&store, Format::Streak, words).await;
        assert_eq!(
            (board.as_str(), shown.as_str(), backdrop.as_deref()),
            ("Russia", heading, Some("russia.jpg")),
            "{words:?}"
        );
        assert_eq!(ranked, rows, "{words:?}");
    }
    let one_map: [(&[&str], &str, &str, &[&str]); 3] = [
        (&["map:aar"], "An Arbitrary Russia", "Best Streaks · NMPZ", &best),
        (
            &["map:abr", "assisted"],
            "A Balanced Russia",
            "Best Assisted Streaks · NMPZ",
            &[
                "8 1762569778 1001:6 1002:1 1003:1",
                "5 1763665568 1001:3 1003:2",
                "4 1762941803 1001:3 1002:1",
                "3 1763441430 1002:2 1003:1",
                "3 1761952531 1001:2 1004:1",
            ],
        ),
        (
            &["rural"],
            "An Arbitrary Rural Russia",
            "Best Streaks · NMPZ",
            &[
                "3 1765752152 1002:2 1004:1",
                "3 1765363534 1001:2 1003:1",
                "2 1765827650 1001:1 1002:1",
                "2 1765496859 1002",
                "1 1765890544 1004",
            ],
        ),
    ];
    for (words, title, heading, rows) in one_map {
        let (board, shown, _, ranked) = leaderboard_image(&store, Format::Streak, words).await;
        assert_eq!((board.as_str(), shown.as_str()), (title, heading), "{words:?}");
        assert_eq!(ranked, rows, "{words:?}");
    }
    let (board, _, _, ranked) = leaderboard_image(&store, Format::Streak, &["map:yandex", "solo"]).await;
    assert_eq!((board.as_str(), ranked.len()), ("A Yandex Russia", 0));
}

#[tokio::test]
async fn game_boards_rank_finished_games_by_total_on_their_board_format_and_mode() {
    let store = played_game([4290; 5]).await;
    play_game(&store, UserId(8), &[5000; 4]).await;
    let (_, heading, _, ranked) = leaderboard_image(&store, Format::Streak, &["game"]).await;
    assert_eq!(heading, "Best Games · NMPZ");
    assert_eq!(ranked.len(), 1);
    assert!(ranked[0].starts_with("21450 ") && ranked[0].ends_with(" 7"));
    assert!(leaderboard_image(&store, Format::Game, &["nm"]).await.3.is_empty());
    assert!(leaderboard_image(&store, Format::Game, &["hedge"]).await.3.is_empty());
    assert!(leaderboard_image(&store, Format::Game, &["yandex"]).await.3.is_empty());
}

#[tokio::test]
async fn stats_add_point_rounds_and_5ks_count_every_format() {
    let store = played_game([5000, 3000, 5000, 1000, 0]).await;
    let profile = ask(&store, Stat::Profile, &[]).await;
    assert_eq!(profile["embed"]["description"], "**Average Points**: 2,800\n**5Ks**: 2");
    let global = ask(&store, Stat::Global, &["nm"]).await;
    assert_eq!(global, json!({ "text": "No stats recorded yet!" }));
    let five_ks = ask(&store, Stat::FiveK, &[]).await;
    assert_eq!(five_ks["embed"]["description"], "Total: **2**");
}

#[tokio::test]
async fn stat_filters_read_words_as_play_does() {
    let store = played_game([5000, 3000, 5000, 1000, 0]).await;
    for words in [
        &["arbitrary", "russia"][..],
        &["map:arbitrary", "russia", "nmpz"],
        &["AAR", "game"],
    ] {
        let profile = ask(&store, Stat::Profile, words).await;
        let title = profile["embed"]["title"].as_str().unwrap();
        assert!(
            title.starts_with("Stats for Gus - An Arbitrary Russia"),
            "{words:?}: {title}"
        );
    }
    let elsewhere = ask(&store, Stat::Profile, &["balanced", "russia"]).await;
    assert_eq!(elsewhere, json!({ "text": "No stats recorded yet!" }));
}

#[tokio::test]
async fn a_channel_on_another_preset_sees_none_of_these_rounds() {
    let store = played_game([5000, 3000, 5000, 1000, 0]).await;
    let maps = maps();
    let presets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets");
    let countries = Arc::new(streakbot_core::Preset::load(&presets.join("countries")).unwrap());
    for stat in [Stat::Profile, Stat::Global, Stat::FiveK] {
        let asker = Asker {
            name: "Gus".into(),
            preset: Arc::clone(&countries),
        };
        let posts = stat.posts(&store, &maps, UserId(7), asker, &[]).await.unwrap();
        let said = normalized(posts.into_iter().next().unwrap());
        let text = said["text"].as_str().unwrap();
        assert!(
            text.starts_with("No stats") || text.starts_with("You haven't"),
            "{stat:?}: {text}"
        );
    }
}

#[tokio::test]
async fn point_rounds_sit_beside_accuracy_in_stats() {
    let store = fixture();
    play_game(&store, UserId(1001), &[5000, 4000, 3000, 2000, 1000]).await;
    let posts = Stat::Profile
        .posts(&store, &maps(), UserId(1001), asker(&maps(), "Alice".into()), &[])
        .await
        .unwrap();
    let profile = normalized(posts.into_iter().next().unwrap());
    let lines: Vec<&str> = profile["embed"]["description"].as_str().unwrap().lines().collect();
    assert_eq!(
        lines[..7],
        [
            "**Guesses**: 199/276",
            "**Accuracy**: 72.1%",
            "**Last 100 Rounds**: 77.0%",
            "**Peak 100 Rounds**: 77.0%",
            "**Average Points**: 3,000",
            "**5Ks**: 14",
            "**Best Solo Streak**: 24",
        ]
    );
}
