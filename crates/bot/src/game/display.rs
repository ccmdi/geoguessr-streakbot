use super::run::{Outcome, Run};
use super::state::{Effect, GameState, send};
use crate::reply::{Color, Message, say};
use poise::serenity_prelude::CreateEmbed;
use streakbot_core::{Capitalized, Format, Ordinal, Points, Regions, Setup, Thousands, UserId};
use streakbot_geo::Round;
use streakbot_store::{Team, history::Standing};

fn answer(lead: &str, round: &Round, regions: &Regions) -> String {
    let locality = match round.locality.as_deref() {
        Some(locality) if !locality.is_empty() => format!("\n*Locality: {locality}*"),
        _ => String::new(),
    };
    format!("{lead} [{}]({}).{locality}", regions[round.region].name, round.link())
}

impl GameState {
    pub(super) fn header(&self) -> CreateEmbed {
        let (map, run) = (&self.map.name, &self.run);
        match run {
            Run::Streak(_) => say!(blue "{map}" => "{run}"),
            Run::Points(_) => {
                let assisted = if self.team() == Team::Assisted { "Assisted " } else { "" };
                let (mode, format) = (self.mode.as_str().to_uppercase(), run.format().title());
                say!(blue "{assisted}{map} {mode} {format}" => "{run}")
            }
        }
    }
}

impl Outcome {
    pub(super) fn announcements(&self, round: &Round, user: UserId, regions: &Regions) -> Vec<Effect> {
        let right = answer("✓ It was indeed", round, regions);
        match self {
            Outcome::Right { exact: None, .. } => vec![send(say!(green "{right}"))],
            Outcome::Right {
                exact: Some(distance), ..
            } => vec![
                send(say!(green "🐐 You guessed the exact location ({distance} away).")),
                send(say!(green "{right}")),
            ],
            Outcome::Wrong(_) => {
                let wrong = answer("✗ Unfortunately, it was", round, regions);
                vec![send(say!(red "{wrong}"))]
            }
            Outcome::Given => {
                let given = answer("The correct answer was", round, regions);
                vec![send(say!(red "{given}"))]
            }
            Outcome::Scored { points, guess, score } => {
                let sunk = score.sunk();
                let color = match (sunk, guess) {
                    (Some(_), _) => Color::Red,
                    (_, Some(_)) => Color::Green,
                    (_, None) => Color::LightGrey,
                };
                let played = match guess {
                    Some(guess) => format!("{} away, by <@{user}>.", guess.distance(&round.coord)),
                    None => format!("Skipped by <@{user}>."),
                };
                let unit = if *points == Points(1) { "point" } else { "points" };
                let link = round.link();
                let result = color
                    .embed()
                    .title(format!("{points} {unit}"))
                    .description(format!("{score} [Location]({link})\n{played}"));
                let ended = sunk.map(|survived| send(say!(red "Your hedge streak ended at {survived}.")));
                let map = Effect::ResultMap {
                    embed: Box::new(result),
                    answer: round.coord.clone(),
                    guess: guess.clone(),
                };
                [map].into_iter().chain(ended).collect()
            }
        }
    }
}

/// What a channel plays, in a line: `**A Balanced Russia** · NM · Streak`.
pub fn playing(setup: &Setup) -> String {
    let (map, mode, format) = (
        &setup.map.name,
        setup.mode.as_str().to_uppercase(),
        setup.format.title(),
    );
    format!("**{map}** · {mode} · {format}")
}

/// The message a channel shows while it makes new rounds.
pub(super) fn generating() -> Message {
    say!(purple "Generating...").into()
}

pub(super) fn game_over(number: i64) -> CreateEmbed {
    let total = Thousands(number);
    say!(blue "Game Over" => "Total: **{total}** points")
}

/// The gold embed for a run that ended in the top five of its format on its board, overall or among its team.
pub(super) fn trophy(format: Format, standing: Standing) -> Option<CreateEmbed> {
    let team = format!("in {}", standing.team);
    let places: Vec<(u32, &str)> = [(standing.overall, "overall"), (standing.within, &team)]
        .into_iter()
        .filter(|(place, _)| *place <= 5)
        .collect();
    if places.is_empty() {
        return None;
    }
    let (run, top) = (format.noun(), format.title());
    let title = match (standing.overall, standing.within) {
        (1, _) => "🏆 New World Record!".to_owned(),
        (_, 1) => format!("🏆 New {} Record!", Capitalized(standing.team.as_str())),
        _ => format!("🏆 New Top 5 {top}!"),
    };
    let made = places
        .iter()
        .map(|(place, board)| format!("{} place {board}", Ordinal(*place)))
        .collect::<Vec<_>>();
    let (made, number) = (made.join(" and "), Thousands(standing.number));
    Some(say!(gold "{title}" => "Your {run} of **{number}** made it to {made}!"))
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::run::Scorecard;
    use streakbot_core::{Coord, Meters};
    use streakbot_store::history::RunChange;

    use super::*;
    use crate::fixture::maps;
    use crate::game::state::tests::{prepared, regions};

    pub(in crate::game) fn announcement(effect: &Effect) -> (String, String) {
        match effect {
            Effect::ResultMap { embed, .. } => text(embed),
            Effect::Send(message) if let crate::reply::Message::Embed(embed) = message.as_ref() => text(embed),
            _ => panic!("unexpected announcement {effect:?}"),
        }
    }

    pub(in crate::game) fn text(embed: &CreateEmbed) -> (String, String) {
        let json = serde_json::to_value(embed).unwrap();
        let field = |name: &str| json[name].as_str().unwrap_or_default().to_owned();
        (field("title"), field("description"))
    }

    #[test]
    fn answers_link_the_region_and_name_the_locality() {
        let regions = regions();
        let mut round = prepared("Tver", 56.8).round;
        let link = round.link();
        assert_eq!(
            answer("The correct answer was", &round, &regions),
            format!("The correct answer was [Tver Oblast]({link}).")
        );
        round.locality = Some("Rzhev".into());
        assert!(answer("x", &round, &regions).ends_with(").\n*Locality: Rzhev*"));
        round.locality = Some(String::new());
        assert!(answer("x", &round, &regions).ends_with(")."));
    }

    #[test]
    fn a_five_k_posts_the_goat_before_the_check() {
        let regions = regions();
        let round = prepared("Moscow", 55.7).round;
        let result = Outcome::Right {
            streak: 3,
            exact: Some(Meters(12.4)),
        };
        let embeds: Vec<_> = result
            .announcements(&round, BOB, &regions)
            .iter()
            .map(announcement)
            .collect();
        assert_eq!(embeds[0].1, "🐐 You guessed the exact location (12m away).");
        assert!(embeds[1].1.starts_with("✓ It was indeed [Moscow]("));
        assert_eq!(embeds.len(), 2);
    }

    const BOB: UserId = UserId(42);

    fn scored(points: u32, north: Option<f64>, score: &Scorecard) -> Vec<(String, String)> {
        let round = prepared("Tver", 56.8).round;
        let guess = north.map(|meters| Coord::new(round.coord.lat + meters / 111_194.93, round.coord.lng));
        let outcome = Outcome::Scored {
            points: Points(points),
            guess,
            score: score.clone(),
        };
        assert_eq!(score.finished(), matches!(outcome.change(), RunChange::Finishes { .. }));
        outcome
            .announcements(&round, BOB, &regions())
            .iter()
            .map(announcement)
            .collect()
    }

    fn location() -> String {
        format!("[Location]({})", prepared("Tver", 56.8).round.link())
    }

    #[test]
    fn a_hedge_result_scores_the_window_and_names_the_guess() {
        let early = Scorecard::Hedge {
            survived: 3,
            window: [Points(3972); 3].into(),
            threshold: Points(20_000),
        };
        let shown = scored(4312, Some(18_250.0), &early);
        assert_eq!(
            shown,
            [(
                "4,312 points".into(),
                format!(
                    "Current score: 11,916 after 3 rounds. {}\n18km away, by <@42>.",
                    location()
                )
            )]
        );
        let full = Scorecard::Hedge {
            survived: 9,
            window: [Points(4084); 5].into(),
            threshold: Points(20_000),
        };
        let shown = scored(5000, Some(3.0), &full);
        assert!(
            shown[0]
                .1
                .starts_with("Current score: 20,420 over the last 5 rounds. [Location](")
        );
        let skipped = scored(0, None, &early);
        assert_eq!(skipped[0].0, "0 points");
        assert_eq!(scored(1, Some(900_000.0), &early)[0].0, "1 point");
        assert!(skipped[0].1.ends_with(")\nSkipped by <@42>."));
    }

    #[test]
    fn a_sunk_hedge_is_too_low_and_ends_at_its_count() {
        let sunk = Scorecard::Hedge {
            survived: 12,
            window: [Points(3684); 5].into(),
            threshold: Points(20_000),
        };
        let shown = scored(950, Some(205_000.0), &sunk);
        assert_eq!(shown[0].0, "950 points");
        assert!(
            shown[0]
                .1
                .starts_with("Current score: 18,420 over the last 5 rounds. [Location](")
        );
        assert!(shown[0].1.ends_with("205km away, by <@42>."));
        assert_eq!(shown[1], (String::new(), "Your hedge streak ended at 12.".into()));
    }

    #[test]
    fn a_game_result_counts_its_rounds_and_closes_on_its_total() {
        let first = Scorecard::Game {
            round: 1,
            total: Points(3000),
        };
        let shown = scored(3000, Some(950.0), &first);
        assert!(
            shown[0]
                .1
                .starts_with("Current score: 3,000 after 1 round. [Location](")
        );
        assert_eq!(shown.len(), 1);
        let fifth = Scorecard::Game {
            round: 5,
            total: Points(21_450),
        };
        let shown = scored(5000, Some(3.0), &fifth);
        assert_eq!(shown.len(), 1);
        let RunChange::Finishes { number, .. } = fifth.change() else {
            panic!("game must finish")
        };
        assert_eq!(
            text(&game_over(number)),
            ("Game Over".into(), "Total: **21,450** points".into())
        );
    }

    #[test]
    fn trophies_name_each_top_five_place() {
        let standing = |number, overall, within, team| Standing {
            number,
            team,
            overall,
            within,
        };
        assert_eq!(
            text(&trophy(Format::Streak, standing(42, 2, 1, Team::Solo)).unwrap()),
            (
                "🏆 New Solo Record!".into(),
                "Your streak of **42** made it to 2nd place overall and 1st place in solo!".into()
            )
        );
        assert_eq!(
            text(&trophy(Format::Streak, standing(7, 9, 4, Team::Assisted)).unwrap()),
            (
                "🏆 New Top 5 Streak!".into(),
                "Your streak of **7** made it to 4th place in assisted!".into()
            )
        );
        assert_eq!(
            text(&trophy(Format::Game, standing(21_450, 3, 3, Team::Solo)).unwrap()),
            (
                "🏆 New Top 5 Game!".into(),
                "Your game of **21,450** made it to 3rd place overall and 3rd place in solo!".into()
            )
        );
        assert_eq!(
            text(&trophy(Format::Hedge, standing(30, 1, 1, Team::Assisted)).unwrap()).0,
            "🏆 New World Record!"
        );
        assert!(trophy(Format::Hedge, standing(3, 6, 6, Team::Solo)).is_none());
    }

    #[test]
    fn the_header_shows_the_run() {
        let header = |run, team| {
            let mut state = GameState::new(maps().find("yandex").unwrap().clone());
            state.run = run;
            if team == Team::Assisted {
                state.players.extend([BOB, UserId(1)]);
            }
            state.header()
        };
        assert_eq!(
            text(&header(Run::Streak(4), Team::Assisted)),
            ("A Yandex Russia".into(), "Current Streak: 4".into())
        );
        let hedge = Run::restore(maps().default_map(), Format::Hedge, 6, vec![Points(4000), Points(3500)]);
        assert_eq!(
            text(&header(hedge, Team::Assisted)),
            (
                "Assisted A Yandex Russia NMPZ Hedge Streak".into(),
                "Current Streak: 6 (score 7,500, threshold 16,000)".into()
            )
        );
        assert_eq!(
            text(&header(Run::new(maps().default_map(), Format::Hedge), Team::Solo)).1,
            "Current Streak: 0 (score 0, threshold 16,000)"
        );
        assert_eq!(
            text(&header(Run::new(maps().default_map(), Format::Game), Team::Solo)),
            ("A Yandex Russia NMPZ Game".into(), "Round 1/5 (score 0)".into())
        );
        let game = Run::restore(maps().default_map(), Format::Game, 2, vec![Points(4000), Points(7200)]);
        assert_eq!(text(&header(game, Team::Solo)).1, "Round 3/5 (score 11,200)");
    }
}
