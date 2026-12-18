use std::collections::VecDeque;
use std::fmt;

use Scorecard::{Game, Hedge};
use streakbot_core::{Coord, Format, Guess, Map, Meters, Points, RegionId};
use streakbot_geo::Round;

#[derive(Debug, PartialEq)]
pub enum Refusal {
    Spent,
    Wide,
    Coordinates,
}

/// Rounds a hedge streak's window spans.
const WINDOW: usize = 5;
/// Rounds in a game.
const ROUNDS: usize = 5;
/// Spot guesses each player has per streak round.
pub const SPOT_ATTEMPTS: u8 = 5;

/// The run a channel is on, by the rules of its format.
#[derive(Clone, Debug, PartialEq)]
pub enum Run {
    /// Right guesses in a row.
    Streak(i64),
    Points(Scorecard),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Scorecard {
    /// Rounds survived, the points of the last rounds played (at most five), and what five must make on the map; the
    /// round that sinks them ends the streak without counting.
    Hedge {
        survived: i64,
        window: VecDeque<Points>,
        threshold: Points,
    },
    Game {
        round: usize,
        total: Points,
    },
}

/// How a round was settled.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// A streak's region named right, right to the spot (a 5k), or wrong.
    Right {
        streak: i64,
        exact: Option<Meters>,
    },
    Wrong(RegionId),
    /// A streak given up.
    Given,
    /// A hedge or game round: its points, the spot guessed (nothing when skipped), and where it left the run.
    Scored {
        points: Points,
        guess: Option<Coord>,
        score: Scorecard,
    },
}

impl Run {
    /// A fresh run of `format` on `map`, whose threshold a hedge streak keeps.
    pub fn new(map: &Map, format: Format) -> Run {
        Run::restore(map, format, 0, Vec::new())
    }

    pub fn restore(map: &Map, format: Format, count: i64, played: Vec<Points>) -> Run {
        match format {
            Format::Streak => Run::Streak(count),
            Format::Hedge => Run::Points(Hedge {
                survived: count,
                window: played[played.len().saturating_sub(WINDOW)..].iter().copied().collect(),
                threshold: map.threshold,
            }),
            Format::Game => Run::Points(Game {
                round: played.len(),
                total: played.into_iter().sum(),
            }),
        }
    }

    pub fn format(&self) -> Format {
        match self {
            Run::Streak(_) => Format::Streak,
            Run::Points(Hedge { .. }) => Format::Hedge,
            Run::Points(Game { .. }) => Format::Game,
        }
    }

    /// What the channel shows and saves: right guesses, rounds survived, or rounds played of the game.
    pub fn count(&self) -> i64 {
        match self {
            Run::Streak(count) | Run::Points(Hedge { survived: count, .. }) => *count,
            Run::Points(Game { round, .. }) => *round as i64,
        }
    }

    /// Sets a streak's or hedge streak's count. A game has none to set.
    pub fn renumber(&mut self, number: i64) -> bool {
        match self {
            Run::Streak(count) | Run::Points(Hedge { survived: count, .. }) => {
                *count = number;
                true
            }
            Run::Points(Game { .. }) => false,
        }
    }

    pub fn play(&self, guess: Option<Guess>, round: &Round, attempts: u8) -> Result<(Self, Outcome), Refusal> {
        match self {
            Self::Streak(count) => {
                let exact = match guess {
                    None => return Ok((Self::Streak(0), Outcome::Given)),
                    Some(Guess::Region(region)) if region != round.region => {
                        return Ok((Self::Streak(0), Outcome::Wrong(region)));
                    }
                    Some(Guess::Region(_)) => None,
                    Some(Guess::Spot(_)) if attempts >= SPOT_ATTEMPTS => return Err(Refusal::Spent),
                    Some(Guess::Spot(spot)) => {
                        let distance = spot.distance(&round.coord);
                        if !round.bounds.points(distance).perfect() {
                            return Err(Refusal::Wide);
                        }
                        Some(distance)
                    }
                };
                let streak = count + 1;
                Ok((Self::Streak(streak), Outcome::Right { streak, exact }))
            }
            Self::Points(card) => {
                let guess = match guess {
                    Some(Guess::Region(_)) => return Err(Refusal::Coordinates),
                    Some(Guess::Spot(spot)) => Some(spot),
                    None => None,
                };
                let points = guess
                    .as_ref()
                    .map_or(Points(0), |spot| round.bounds.points(spot.distance(&round.coord)));
                let score = card.clone().score(points);
                let next = Self::Points(score.next());
                Ok((next, Outcome::Scored { points, guess, score }))
            }
        }
    }
}

impl Scorecard {
    fn score(mut self, points: Points) -> Self {
        match &mut self {
            Hedge {
                survived,
                window,
                threshold,
            } => {
                if window.len() == WINDOW {
                    window.pop_front();
                }
                window.push_back(points);
                if !Self::below_threshold(window, *threshold) {
                    *survived += 1;
                }
            }
            Game { round, total } => {
                *round += 1;
                *total = *total + points;
            }
        }
        self
    }

    fn next(&self) -> Self {
        match self {
            Hedge { threshold, .. } if self.sunk().is_some() => Hedge {
                survived: 0,
                window: VecDeque::new(),
                threshold: *threshold,
            },
            Game { .. } if self.finished() => Game {
                round: 0,
                total: Points(0),
            },
            _ => self.clone(),
        }
    }

    fn below_threshold(window: &VecDeque<Points>, threshold: Points) -> bool {
        window.len() == WINDOW && window.iter().copied().sum::<Points>() < threshold
    }

    pub fn sunk(&self) -> Option<i64> {
        match self {
            Hedge {
                survived,
                window,
                threshold,
            } if Self::below_threshold(window, *threshold) => Some(*survived),
            _ => None,
        }
    }

    pub fn finished(&self) -> bool {
        matches!(self, Game { round, .. } if *round >= ROUNDS)
    }

    fn total(&self) -> Points {
        match self {
            Hedge { window, .. } => window.iter().copied().sum(),
            Game { total, .. } => *total,
        }
    }
}

impl fmt::Display for Run {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Run::Streak(count) => write!(f, "Current Streak: {count}"),
            Run::Points(
                card @ Hedge {
                    survived, threshold, ..
                },
            ) => {
                write!(
                    f,
                    "Current Streak: {survived} (score {}, threshold {threshold})",
                    card.total()
                )
            }
            Run::Points(Game { round, total }) => write!(f, "Round {}/{ROUNDS} (score {total})", round + 1),
        }
    }
}

impl fmt::Display for Scorecard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let total = self.total();
        let rounds = match self {
            Hedge { window, .. } if window.len() == WINDOW => {
                return write!(f, "Current score: {total} over the last {WINDOW} rounds.");
            }
            Hedge { window, .. } => window.len(),
            Game { round, .. } => *round,
        };
        let plural = if rounds == 1 { "" } else { "s" };
        write!(f, "Current score: {total} after {rounds} round{plural}.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::maps;
    use crate::game::state::tests::{prepared, regions};
    use streakbot_store::history::RunChange;

    fn round() -> Round {
        prepared("Moscow", 55.7).round
    }

    fn map() -> Map {
        maps().default_map().clone()
    }

    #[test]
    fn a_streak_counts_right_guesses_and_a_wrong_one_or_a_skip_ends_it() {
        let regions = regions();
        let run = Run::new(&map(), Format::Streak);
        let moscow = Guess::Region(regions.resolve("moscow").unwrap());
        let tver = regions.resolve("tver").unwrap();
        let (run, first) = run.play(Some(moscow.clone()), &round(), 0).unwrap();
        assert_eq!(first.change(), RunChange::streak(1));
        let (run, second) = run.play(Some(moscow), &round(), 0).unwrap();
        assert_eq!(second.change(), RunChange::streak(2));
        let (mut run, wrong) = run.play(Some(Guess::Region(tver)), &round(), 0).unwrap();
        assert_eq!((&wrong, wrong.change()), (&Outcome::Wrong(tver), RunChange::Ends));
        assert_eq!(run, Run::Streak(0));
        run.renumber(6);
        let (run, given) = run.play(None, &round(), 0).unwrap();
        assert_eq!(
            (&given, given.change(), run),
            (&Outcome::Given, RunChange::Ends, Run::Streak(0))
        );
    }

    #[test]
    fn a_streak_takes_a_spot_only_as_a_5k() {
        let run = Run::new(&map(), Format::Streak);
        let near = Guess::Spot(Coord::new(55.7004, 37.6));
        assert_eq!(run.play(Some(near), &round(), 0), Err(Refusal::Wide));
        let (_, exact) = run
            .play(Some(Guess::Spot(Coord::new(55.7, 37.6))), &round(), 1)
            .unwrap();
        assert!(matches!(exact, Outcome::Right { exact: Some(_), .. }));
        assert_eq!(exact.change(), RunChange::streak(1));
    }

    #[test]
    fn a_hedge_or_game_settles_on_a_spot_and_asks_regions_for_coordinates() {
        for format in [Format::Hedge, Format::Game] {
            let run = Run::new(&map(), format);
            let moscow = Guess::Region(regions().resolve("moscow").unwrap());
            assert_eq!(run.play(Some(moscow), &round(), 0), Err(Refusal::Coordinates));
            let spot = Coord::new(54.0, 37.6);
            let (run, far) = run.play(Some(Guess::Spot(spot.clone())), &round(), 0).unwrap();
            let Outcome::Scored { points, guess, .. } = far else {
                panic!("a spot scores")
            };
            assert_eq!(points, round().bounds.points(round().coord.distance(&spot)));
            assert_eq!(guess, Some(spot));
            assert!(points < Points(1000));
            assert_eq!(run.count(), 1);
        }
    }

    fn card(format: Format) -> Scorecard {
        let Run::Points(card) = Run::new(&map(), format) else {
            panic!("expected point format")
        };
        card
    }

    #[test]
    fn nothing_sinks_a_hedge_before_five_rounds() {
        let mut run = card(Format::Hedge);
        for survived in 1..=4 {
            run = run.score(Points(0));
            assert_eq!(run.change(), RunChange::streak(survived));
            assert!(matches!(&run, Hedge { window, .. } if window.len() == survived as usize));
            assert_eq!(run.total(), Points(0));
        }
        let score = run.score(Points(5000));
        assert_eq!(
            (score.sunk(), score.total(), score.change()),
            (Some(4), Points(5000), RunChange::Ends)
        );
        assert_eq!(score.next(), card(Format::Hedge));
    }

    #[test]
    fn a_hedge_rolls_its_last_five_rounds_against_the_maps_threshold() {
        let mut run = card(Format::Hedge);
        for points in [3700, 3200, 3200, 3200, 3200, 3200] {
            run = run.score(Points(points));
            assert!(matches!(run.change(), RunChange::Counts { .. }));
        }
        assert_eq!(Run::Points(run.clone()).count(), 6);
        let score = run.score(Points(3199));
        assert_eq!((score.sunk(), score.total()), (Some(6), Points(15_999)));
        assert_eq!(score.change(), RunChange::Ends);
        assert_eq!(score.next(), card(Format::Hedge));
    }

    #[test]
    fn a_skip_scores_a_hedge_or_game_round_nothing() {
        let run = Run::restore(&map(), Format::Hedge, 3, vec![Points(4000); 3]);
        let (_, skipped) = run.play(None, &round(), 0).unwrap();
        let Outcome::Scored { points, guess, score } = &skipped else {
            panic!("skip must score")
        };
        assert_eq!((*points, guess, score.total()), (Points(0), &None, Points(12_000)));
        assert!(matches!(score, Hedge {survived:4, window,..} if window.len() == 4));
        assert_eq!(skipped.change(), RunChange::streak(4));
        let game = Run::new(&map(), Format::Game);
        assert_eq!(
            game.play(None, &round(), 0).unwrap().1.change(),
            RunChange::Counts { round: 1, number: 0 }
        );
    }

    #[test]
    fn a_skip_can_sink_a_hedge_and_finish_a_game() {
        let hedge = Run::restore(&map(), Format::Hedge, 8, vec![Points(3900); 5]);
        let (hedge, sunk) = hedge.play(None, &round(), 0).unwrap();
        assert!(
            matches!(&sunk, Outcome::Scored {score,..} if score.sunk() == Some(8) && score.total() == Points(15_600))
        );
        assert_eq!(
            (sunk.change(), hedge),
            (RunChange::Ends, Run::new(&map(), Format::Hedge))
        );
        let game = Run::restore(&map(), Format::Game, 4, vec![Points(4000); 4]);
        let finished = RunChange::Finishes {
            round: 5,
            number: 16_000,
        };
        let (game, outcome) = game.play(None, &round(), 0).unwrap();
        assert_eq!(outcome.change(), finished);
        assert_eq!(game, Run::new(&map(), Format::Game));
    }

    #[test]
    fn a_game_closes_at_its_total_after_five_rounds_and_the_next_begins() {
        let mut run = card(Format::Game);
        for (round, points) in [4000, 3000, 5000, 4200].into_iter().enumerate() {
            run = run.score(Points(points));
            assert_eq!(
                run.change(),
                RunChange::Counts {
                    round: round as i64 + 1,
                    number: 0
                }
            );
        }
        let run = run.score(Points(4250));
        assert_eq!(
            run,
            Game {
                round: 5,
                total: Points(20_450)
            }
        );
        assert_eq!(
            run.change(),
            RunChange::Finishes {
                round: 5,
                number: 20_450
            }
        );
        let mut run = Run::Points(run.next());
        assert_eq!(run, Run::new(&map(), Format::Game));
        assert!(!run.renumber(3));
    }

    #[test]
    fn a_run_restores_from_its_count_and_its_rounds_points() {
        let played: Vec<Points> = (1..=7).map(|n| Points(n * 100)).collect();
        assert_eq!(
            Run::restore(&map(), Format::Hedge, 9, played.clone()),
            Run::Points(Hedge {
                survived: 9,
                window: played[2..].iter().copied().collect(),
                threshold: Points(16_000)
            })
        );
        assert_eq!(Run::restore(&map(), Format::Game, 2, played[..2].to_vec()).count(), 2);
        assert_eq!(Run::restore(&map(), Format::Streak, 12, played), Run::Streak(12));
    }
}
