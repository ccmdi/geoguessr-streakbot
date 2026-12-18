use super::display::{game_over, playing, trophy};
use super::round_maker::PreparedRound;
use super::run::{Outcome, Refusal, Run, Scorecard};
use super::stored;
use crate::reply::{Color, Message, Reaction, say};
use Reply::{React, Say};
use poise::serenity_prelude::{CreateAttachment, CreateEmbed};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use streakbot_core::{Board, Choice, Coord, Guess, Map, Mode, Points, RegionId, Regions, RunId, Setup, UserId};
use streakbot_geo::{Jpeg, Round, Webp};
use streakbot_store::{
    Team, Verdict,
    history::{GuessRecord, Guessed, RunChange, SavedGame, Settled, Standing},
};

/// Rounds kept ready per channel; the round queue makes another game's worth whenever fewer are upcoming.
const DEPTH: usize = 5;

/// Where a channel's current round stands. Guesses count only while it is `Open`.
enum RoundState {
    Waiting(Wait),
    Posting(PreparedRound),
    Open(PreparedRound, HashMap<UserId, u8>),
}

/// Why a channel has no round: its rounds ran out, a reset is making new ones with a notice up until the first is
/// posted, or making them failed and the channel was told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    Dry,
    Generating,
    Warned,
}

/// Which reset a channel's rounds are made for. Rounds, failures and notices of an earlier one are ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Generation(u64);

/// Which round of a channel is posted. A picture made for an earlier one is dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Serial(u64);

pub struct GameState {
    round: RoundState,
    upcoming: VecDeque<PreparedRound>,
    pub run: Run,
    pub(super) players: HashSet<UserId>,
    pub mode: Mode,
    pub map: Map,
    serial: Serial,
    generation: Generation,
}

pub enum Event<'a> {
    Restore {
        map: Map,
        saved: Box<SavedGame>,
        played: Vec<Points>,
        players: HashSet<UserId>,
    },
    Start {
        current: Option<Box<PreparedRound>>,
        next: Option<Box<PreparedRound>>,
    },
    Play(UserId, Option<&'a str>),
    Save,
    Logged(Option<RunId>, Outcome),
    Ranked(Option<Standing>, Option<i64>),
    Failed(Generation),
    Mapped(Box<CreateEmbed>, Option<Jpeg>),
    Spun(Serial, Option<Webp>),
    Received(Generation, Vec<PreparedRound>),
    Posted {
        serial: Serial,
        spin: Option<Webp>,
        uploaded: Result<(), ()>,
    },
    Reset(Reset),
    Renumber(i64),
    Encore,
}

#[derive(Debug)]
pub enum Reply {
    React(Reaction),
    Say(Color, String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Demand {
    Full,
    More,
    Dry,
}

#[derive(Debug)]
pub struct RoundPost {
    pub serial: Serial,
    pub file: CreateAttachment,
    pub spin: Option<Webp>,
}

#[derive(Debug)]
pub enum Effect {
    Reply(Reply),
    CloseRun,
    Recall {
        mode: Mode,
        current: Option<Box<Round>>,
        next: Option<Box<Round>>,
    },
    StartQueue(Generation, Map, Mode),
    Refill(Demand),
    Save(Box<SavedGame>),
    Send(Box<Message>),
    Spin(Serial, Box<Round>),
    Post(RoundPost),
    ResultMap {
        embed: Box<CreateEmbed>,
        answer: Coord,
        guess: Option<Coord>,
    },
    Log(Box<GuessRecord>, Outcome),
    Rank(RunId, Arc<Board>, Option<i64>),
    ShowNotice(Generation),
    ClearNotice(Generation),
}

pub(super) fn send(message: impl Into<Message>) -> Effect {
    Effect::Send(Box::new(message.into()))
}

/// What a new game changes besides its rounds: nothing (the run goes on), the run (it ends), or what the channel plays,
/// which ends the run too.
#[derive(Clone, Debug)]
pub enum Reset {
    Fix,
    Restart,
    Switch(Choice),
}

impl GameState {
    pub fn new(map: Map) -> GameState {
        GameState {
            round: RoundState::Waiting(Wait::Dry),
            upcoming: VecDeque::new(),
            run: Run::new(&map, map.format),
            players: HashSet::default(),
            mode: Mode::default(),
            map,
            serial: Serial::default(),
            generation: Generation::default(),
        }
    }

    pub fn transition(&mut self, event: Event<'_>) -> Vec<Effect> {
        use Demand::*;
        use Effect::*;
        let mut effects = Vec::new();
        let one = &self.map.preset.wording.noun.one;
        match event {
            Event::Save => return vec![self.save()],
            Event::Failed(generation) => {
                if let RoundState::Waiting(wait) = self.round
                    && wait != Wait::Warned
                    && generation == self.generation
                {
                    effects.extend((wait == Wait::Generating).then_some(ClearNotice(generation)));
                    self.round = RoundState::Waiting(Wait::Warned);
                    effects.push(send(
                        "New rounds failed to load. Retrying; a moderator can also `!fix`.",
                    ));
                }
                return effects;
            }
            Event::Logged(id, outcome) => {
                let total = match outcome.change() {
                    RunChange::Finishes { number, .. } => Some(number),
                    RunChange::Ends if outcome != Outcome::Given => None,
                    _ => return effects,
                };
                return match id {
                    Some(id) => vec![Rank(id, self.map.board.clone(), total)],
                    None => self.transition(Event::Ranked(None, total)),
                };
            }
            Event::Ranked(standing, total) => {
                return standing
                    .and_then(|s| trophy(self.run.format(), s))
                    .or_else(|| total.map(game_over))
                    .map(send)
                    .into_iter()
                    .collect();
            }
            Event::Mapped(embed, image) => {
                return vec![send(match image {
                    Some(map) => Message::Pictured(*embed, CreateAttachment::bytes(map.0.to_vec(), "result.jpg")),
                    None => (*embed).into(),
                })];
            }
            Event::Spun(serial, spin) => {
                if let Some(round) = self.current().filter(|_| self.serial == serial) {
                    effects.push(self.picture(round, spin));
                }
                return effects;
            }
            Event::Restore {
                map,
                saved,
                played,
                players,
            } => {
                *self = Self::new(map);
                self.mode = saved.mode;
                if self.map.id == saved.map && self.map.plays(saved.format) {
                    self.run = Run::restore(&self.map, saved.format, saved.streak, played);
                    self.players = players;
                } else {
                    effects.push(CloseRun);
                }
                if self.map.id == saved.map {
                    let regions = self.map.preset.regions();
                    let recall = |location| stored::round(location?, saved.bounds.as_ref()?, &regions).map(Box::new);
                    effects.push(Recall {
                        mode: self.mode,
                        current: recall(saved.current.as_ref()),
                        next: recall(saved.next.as_ref()),
                    });
                    return effects;
                }
                effects.push(self.queue());
            }
            Event::Start { current, next } => {
                effects.push(self.queue());
                self.upcoming.extend(next.map(|round| *round));
                if let Some(round) = current {
                    self.serial.0 += 1;
                    self.round = RoundState::Open(*round, HashMap::new());
                    return effects;
                }
            }
            Event::Reset(reset) => {
                let (setup, message) = match reset {
                    Reset::Fix => (None, None),
                    Reset::Restart => (Some(self.setup()), None),
                    Reset::Switch(choice) => {
                        let setup = self.setup().switched(choice);
                        let playing = playing(&setup);
                        if !setup.playable() {
                            let (name, one) = (&setup.map.name, &setup.map.preset.wording.noun.one);
                            let refusal = format!("{name} covers one {one}, so it has no streak.");
                            return vec![Reply(Say(Color::Red, refusal))];
                        }
                        if setup == self.setup() {
                            return vec![Reply(Say(Color::Blue, format!("Already playing {playing}")))];
                        }
                        (Some(setup), Some(format!("Now playing {playing}")))
                    }
                };
                self.generation.0 += 1;
                self.round = RoundState::Waiting(Wait::Generating);
                self.upcoming.clear();
                let notice = ShowNotice(self.generation);
                let Some(Setup { map, mode, format }) = setup else {
                    return vec![self.queue(), self.save(), notice];
                };
                (self.map, self.mode) = (map, mode);
                self.run = Run::new(&self.map, format);
                self.players.clear();
                effects.extend([CloseRun, self.queue(), self.save()]);
                effects.extend(message.map(|text| send(say!(green "{text}"))));
                effects.push(notice);
                return effects;
            }
            Event::Renumber(number) => {
                return vec![if self.run.renumber(number) {
                    self.save()
                } else {
                    Reply(Say(Color::Red, "A game has no streak to set.".into()))
                }];
            }
            Event::Encore => {
                return match self.round {
                    RoundState::Waiting(_) => vec![send("No round right now.")],
                    RoundState::Posting(_) => vec![],
                    RoundState::Open(ref round, _) => self.post(round),
                };
            }
            Event::Posted { serial, spin, uploaded } => {
                if uploaded.is_err() {
                    effects.push(send(say!(red "The picture failed to upload. Try `!pic`.")));
                }
                if self.serial != serial {
                    return effects;
                }
                let (mut round, attempts) = match std::mem::replace(&mut self.round, RoundState::Waiting(Wait::Dry)) {
                    RoundState::Posting(round) => (round, HashMap::new()),
                    RoundState::Open(round, attempts) => (round, attempts),
                    waiting @ RoundState::Waiting(_) => {
                        self.round = waiting;
                        return effects;
                    }
                };
                round.spin = spin.or(round.spin);
                self.round = RoundState::Open(round, attempts);
                return effects;
            }
            Event::Received(generation, rounds) => {
                if generation != self.generation {
                    return effects;
                }
                self.upcoming.extend(rounds);
            }
            Event::Play(user, text) => {
                let regions = self.map.preset.regions();
                let RoundState::Open(prepared, attempts) = &mut self.round else {
                    return effects;
                };
                let round = &prepared.round;
                let spent = attempts.get(&user).copied().unwrap_or_default();
                let coordinates = || send(say!(red "Guess the spot: `!g lat, lng`."));
                let guess = match text {
                    None => None,
                    Some(text) => match Guess::read(text, &regions) {
                        Some(guess) => Some(guess),
                        None if matches!(self.run, Run::Points(_)) => return vec![coordinates()],
                        None if text.is_empty() => return vec![send(say!(red "Guess with `!g <{one}>`."))],
                        None => return vec![send(say!(red "No {one} is called that. `!regions` lists them."))],
                    },
                };
                let (run, outcome) = match self.run.play(guess, round, spent) {
                    Ok(settled) => settled,
                    Err(Refusal::Wide) => {
                        attempts.insert(user, spent + 1);
                        return vec![Reply(React(Reaction::Cross))];
                    }
                    Err(Refusal::Spent) => return vec![Reply(React(Reaction::Stop))],
                    Err(Refusal::Coordinates) => return vec![coordinates()],
                };
                self.run = run;
                let record = GuessRecord {
                    change: outcome.change(),
                    format: self.run.format(),
                    map: self.map.id.clone(),
                    mode: self.mode,
                    guess: outcome.guessed(round, user, &regions),
                };
                if matches!(record.change, RunChange::Counts { .. }) {
                    self.players.insert(user);
                } else {
                    self.players.clear();
                }
                effects.extend(outcome.announcements(round, user, &regions));
                effects.push(Log(Box::new(record), outcome));
                self.round = RoundState::Waiting(Wait::Dry);
            }
        }
        let mut post = vec![];
        if self.current().is_none()
            && let Some(round) = self.upcoming.pop_front()
        {
            self.serial.0 += 1;
            post = self.post(&round);
            if matches!(self.round, RoundState::Waiting(Wait::Generating)) {
                post.push(ClearNotice(self.generation));
            }
            self.round = RoundState::Posting(round);
        }
        let demand = match self.current() {
            None => Dry,
            Some(_) if self.upcoming.len() < DEPTH => More,
            _ => Full,
        };
        effects.extend([Refill(demand), self.save()]);
        effects.extend(post);
        effects
    }

    pub fn setup(&self) -> Setup {
        Setup {
            map: self.map.clone(),
            mode: self.mode,
            format: self.run.format(),
        }
    }

    fn queue(&self) -> Effect {
        Effect::StartQueue(self.generation, self.map.clone(), self.mode)
    }

    fn save(&self) -> Effect {
        Effect::Save(Box::new(self.saved()))
    }

    fn post(&self, round: &PreparedRound) -> Vec<Effect> {
        let picture = match (self.mode, &round.spin) {
            (Mode::Nm, None) => Effect::Spin(self.serial, Box::new(round.round.clone())),
            (Mode::Nm, Some(spin)) => self.picture(round, Some(spin.clone())),
            (Mode::Nmpz, _) => self.picture(round, None),
        };
        vec![send(self.header()), picture]
    }

    fn picture(&self, round: &PreparedRound, spin: Option<Webp>) -> Effect {
        let file = match &spin {
            None => CreateAttachment::bytes(round.still.0.to_vec(), "round.jpg"),
            Some(webp) => CreateAttachment::bytes(webp.0.to_vec(), "round.webp"),
        };
        Effect::Post(RoundPost {
            serial: self.serial,
            file,
            spin,
        })
    }

    pub(super) fn team(&self) -> Team {
        Team::of(self.players.len())
    }

    pub fn current(&self) -> Option<&PreparedRound> {
        match &self.round {
            RoundState::Waiting(_) => None,
            RoundState::Posting(current) | RoundState::Open(current, _) => Some(current),
        }
    }

    fn saved(&self) -> SavedGame {
        let regions = self.map.preset.regions();
        let current = self.current().map(|post| &post.round);
        let next = self.upcoming.front().map(|post| &post.round);
        let location = |round| stored::location(round, &regions);
        SavedGame {
            map: self.map.id.clone(),
            format: self.run.format(),
            mode: self.mode,
            streak: self.run.count(),
            current: current.map(location),
            next: next.map(location),
            bounds: current.or(next).map(|round| round.bounds.clone()),
        }
    }
}

impl Scorecard {
    pub(super) fn change(&self) -> RunChange {
        match *self {
            Self::Hedge { .. } if self.sunk().is_some() => RunChange::Ends,
            Self::Hedge { survived, .. } => RunChange::streak(survived),
            Self::Game { round, total } if self.finished() => RunChange::Finishes {
                round: round as i64,
                number: total.0.into(),
            },
            Self::Game { round, .. } => RunChange::Counts {
                round: round as i64,
                number: 0,
            },
        }
    }
}

impl Outcome {
    pub(super) fn change(&self) -> RunChange {
        match *self {
            Outcome::Right { streak, .. } => RunChange::streak(streak),
            Outcome::Wrong(_) | Outcome::Given => RunChange::Ends,
            Outcome::Scored { ref score, .. } => score.change(),
        }
    }

    fn guessed(&self, round: &Round, user: UserId, regions: &Regions) -> Option<Guessed> {
        let named = |region: RegionId, verdict| Settled::Named {
            guessed: regions[region].id.clone(),
            verdict,
        };
        let settled = match *self {
            Outcome::Right { exact: None, .. } => Some(named(round.region, Verdict::Right)),
            Outcome::Right { exact: Some(_), .. } => Some(named(round.region, Verdict::Exact)),
            Outcome::Wrong(guessed) => Some(named(guessed, Verdict::Wrong)),
            Outcome::Given => None,
            Outcome::Scored { guess: None, .. } => Some(Settled::Skipped),
            Outcome::Scored { points, .. } => Some(Settled::Scored(points)),
        };
        settled.map(|settled| Guessed {
            user,
            location: stored::location(round, regions),
            settled,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use bytes::Bytes;
    use streakbot_core::{Bounds, ChannelId, Coord, Format, MapId, Regions, View};
    use streakbot_store::Store;

    use super::*;
    use crate::fixture::maps;
    use crate::game::run::SPOT_ATTEMPTS;

    pub(in crate::game) fn regions() -> Regions {
        maps().default_map().preset.regions().clone()
    }

    /// Tula's bounds: a 5k lands within about 30 m.
    pub(in crate::game) fn bounds() -> Bounds {
        Bounds {
            min: Coord::new(52.9937941906446, 36.05174181494355),
            max: Coord::new(54.847405808562876, 38.89856084752048),
        }
    }

    pub(in crate::game) fn prepared(region: &str, lat: f64) -> PreparedRound {
        let round = Round {
            pano: serde_json::from_value(
                serde_json::json!({"provider": "google", "id": format!("pano{lat}"), "size": [13312, 6656], "heading": 90.0}),
            )
            .unwrap(),
            view: View {
                heading: 0.0,
                pitch: 0.0,
                zoom: 0.0,
            },
            coord: Coord::new(lat, 37.6),
            region: regions().resolve(region).unwrap(),
            locality: None,
            bounds: bounds(),
        };
        PreparedRound {
            round,
            still: Jpeg(Bytes::from_static(b"jpeg")),
            spin: None,
        }
    }

    use crate::game::display::tests::{announcement, text};
    use Demand::*;
    use Effect::*;
    use Event::{Play, Posted, Received};

    fn restore(saved: SavedGame, played: Vec<Points>, players: HashSet<UserId>) -> (GameState, Vec<Effect>) {
        let mut state = GameState::new(maps().default_map().clone());
        let map = maps().resolve(&saved.map).clone();
        let effects = state.transition(Event::Restore {
            map,
            saved: Box::new(saved),
            played,
            players,
        });
        (state, effects)
    }

    fn logged(state: &mut GameState, user: UserId, guess: Option<&str>) -> Option<(GuessRecord, Outcome)> {
        for effect in state.transition(Play(user, guess)) {
            if let Log(record, outcome) = effect {
                return Some((*record, outcome));
            }
        }
        None
    }

    fn play(state: &mut GameState, user: UserId, guess: Option<&str>) -> Option<Outcome> {
        logged(state, user, guess).map(|(_, outcome)| outcome)
    }

    fn reaction(state: &mut GameState, user: UserId, guess: &str) -> Reaction {
        let [Reply(React(reaction))] = state.transition(Play(user, Some(guess)))[..] else {
            panic!()
        };
        reaction
    }

    fn refusal(state: &mut GameState, guess: &str) -> String {
        announcement(&state.transition(Play(ALICE, Some(guess)))[0]).1
    }

    fn switching(words: &str) -> Reset {
        Reset::Switch(Choice::exactly(words.split_whitespace(), &maps()).unwrap())
    }

    fn open_state() -> GameState {
        let mut state = GameState::new(maps().default_map().clone());
        state.transition(Received(
            Generation(0),
            vec![prepared("Moscow", 55.7), prepared("Tver", 56.8)],
        ));
        state.transition(Posted {
            serial: state.serial,
            spin: None,
            uploaded: Ok(()),
        });
        state
    }

    #[test]
    fn every_switch_ends_the_run_and_drops_the_rounds_made_before_it() {
        let switches = [
            (Reset::Restart, None),
            (
                switching("rural"),
                Some("**An Arbitrary Rural Russia** · NMPZ · Streak"),
            ),
            (switching("game"), Some("**An Arbitrary Russia** · NMPZ · Game")),
            (switching("nm"), Some("**An Arbitrary Russia** · NM · Streak")),
            (switching("tula nm"), Some("**An Extensive Tula** · NM · Game")),
        ];
        for (reset, playing) in switches {
            let mut state = open_state();
            state.transition(Event::Renumber(7));
            state.players = [ALICE, UserId(2)].into_iter().collect();
            let before = state.generation;
            let effects = state.transition(Event::Reset(reset));
            let [CloseRun, StartQueue(..), Save(_), said @ .., ShowNotice(shown)] = &effects[..] else {
                panic!("{effects:?}")
            };
            assert_eq!(*shown, state.generation);
            let said: Vec<String> = said.iter().map(|effect| announcement(effect).1).collect();
            let playing: Vec<String> = playing.map(|line| format!("Now playing {line}")).into_iter().collect();
            assert_eq!(said, playing);
            assert_eq!((state.run.count(), &state.players), (0, &HashSet::default()));
            assert!(state.current().is_none() && state.upcoming.is_empty());
            assert_eq!(play(&mut state, ALICE, Some("moscow")), None);
            state.transition(Received(before, vec![prepared("Tver", 56.8)]));
            assert!(state.upcoming.is_empty());
        }
    }

    const ALICE: UserId = UserId(1);

    #[test]
    fn a_waiting_channel_posts_the_first_round_before_accepting_guesses() {
        let mut state = GameState::new(maps().default_map().clone());
        assert!(state.current().is_none());
        assert!(state.transition(Play(ALICE, Some("moscow"))).is_empty());
        let effects = state.transition(Received(Generation(0), vec![prepared("Moscow", 55.7)]));
        let [Refill(More), Save(snapshot), Send(_), Post(post)] = &effects[..] else {
            panic!()
        };
        assert!(snapshot.current.is_some());
        assert_eq!(post.serial, state.serial);
        assert_eq!(
            text(&state.header()),
            ("An Arbitrary Russia".into(), "Current Streak: 0".into())
        );
        assert_eq!(state.mode, Mode::Nmpz);
        assert_eq!(state.team(), Team::Solo);
        assert!(matches!(state.round, RoundState::Posting(_)));
        let effects = state.transition(Received(Generation(0), vec![prepared("Tver", 56.8)]));
        assert!(matches!(effects[..], [Refill(More), Save(_)]));
        assert_eq!(state.upcoming.len(), 1);
        assert!(state.transition(Play(ALICE, Some("moscow"))).is_empty());
        state.transition(Posted {
            serial: state.serial,
            spin: None,
            uploaded: Ok(()),
        });
        assert!(play(&mut state, ALICE, Some("moscow")).is_some());
    }

    #[test]
    fn a_stale_picture_never_opens_a_newer_round() {
        let mut state = open_state();
        let first = state.serial;
        play(&mut state, ALICE, None).unwrap();
        let second = state.serial;
        assert!(state.transition(Event::Spun(first, None)).is_empty());
        state.transition(Posted {
            serial: first,
            spin: None,
            uploaded: Ok(()),
        });
        assert!(matches!(state.round, RoundState::Posting(_)));
        assert!(matches!(
            state.transition(Posted {
                serial: second,
                spin: None,
                uploaded: Err(())
            })[..],
            [Send(_)]
        ));
        assert!(matches!(state.round, RoundState::Open(..)));
    }

    #[test]
    fn right_guesses_grow_the_streak_and_a_wrong_one_ends_it() {
        let regions = regions();
        let mut state = open_state();
        let right = play(&mut state, ALICE, Some("MOW")).unwrap();
        assert_eq!(right, Outcome::Right { streak: 1, exact: None });
        assert_eq!(right.change(), RunChange::Counts { round: 1, number: 1 });
        state.transition(Posted {
            serial: state.serial,
            spin: None,
            uploaded: Ok(()),
        });
        let effects = state.transition(Play(ALICE, Some("moscow")));
        let [Send(_), Log(_, wrong), Refill(Dry), Save(_)] = &effects[..] else {
            panic!("expected a ranked loss")
        };
        assert!(matches!(
            state.transition(Event::Logged(Some(RunId(1)), wrong.clone()))[..],
            [Rank(RunId(1), _, None)]
        ));
        assert!(state.transition(Event::Ranked(None, None)).is_empty());
        let fallback = state.transition(Event::Ranked(None, Some(42)));
        assert_eq!(announcement(&fallback[0]).0, "Game Over");
        assert_eq!(*wrong, Outcome::Wrong(regions.resolve("moscow").unwrap()));
        assert_eq!((wrong.change(), state.run.clone()), (RunChange::Ends, Run::Streak(0)));
    }

    #[test]
    fn refusals_keep_the_round_open() {
        let mut state = open_state();
        assert!(refusal(&mut state, "").starts_with("Guess with"));
        assert!(refusal(&mut state, "atlantis").starts_with("No "));
        assert_eq!(reaction(&mut state, ALICE, "0, 0"), Reaction::Cross);
        assert!(matches!(state.round, RoundState::Open(..)));
    }

    #[test]
    fn a_point_format_asks_anything_but_a_spot_for_coordinates() {
        let mut state = open_state();
        state.transition(Event::Reset(switching("game")));
        next(&mut state);
        for text in ["", "atlantis", "moscow", "55.7 37.6 1"] {
            assert!(refusal(&mut state, text).starts_with("Guess the spot"));
        }
        assert!(matches!(state.round, RoundState::Open(..)));
    }

    #[test]
    fn five_spot_attempts_per_player_per_round() {
        let mut state = open_state();
        for _ in 0..SPOT_ATTEMPTS {
            assert_eq!(reaction(&mut state, ALICE, "0, 0"), Reaction::Cross);
        }
        assert_eq!(reaction(&mut state, ALICE, "55.7, 37.6"), Reaction::Stop);
        let reposted = state.transition(Event::Encore);
        assert!(matches!(reposted[..], [Send(_), Post(_)]));
        state.transition(Posted {
            serial: state.serial,
            spin: None,
            uploaded: Ok(()),
        });
        assert_eq!(reaction(&mut state, ALICE, "55.7, 37.6"), Reaction::Stop);
        assert_eq!(reaction(&mut state, UserId(2), "0, 0"), Reaction::Cross);
        assert!(matches!(state.round, RoundState::Open(..)));
    }

    #[test]
    fn a_spot_that_scores_five_thousand_is_an_exact_right_guess() {
        let mut state = open_state();
        assert_eq!(reaction(&mut state, ALICE, "!g 55.7004, 37.6"), Reaction::Cross);
        let result = play(&mut state, ALICE, Some("!g 55.7002, 37.6")).unwrap();
        assert!(matches!(result, Outcome::Right { exact: Some(distance), .. } if distance.0 < 25.0));
        assert_eq!(result.change(), RunChange::Counts { round: 1, number: 1 });
    }

    #[test]
    fn a_settled_round_takes_no_second_guess_or_skip() {
        let mut state = open_state();
        play(&mut state, ALICE, Some("moscow")).unwrap();
        assert_eq!(play(&mut state, UserId(2), Some("moscow")), None);
        assert_eq!(play(&mut state, ALICE, Some("55.7, 37.6")), None);
        assert!(play(&mut state, UserId(2), None).is_none());
        assert_eq!(state.run, Run::Streak(1));
        next(&mut state);
        play(&mut state, ALICE, None).unwrap();
        assert_eq!(play(&mut state, ALICE, Some("tver")), None);
        assert_eq!(state.run, Run::Streak(0));
    }

    #[test]
    fn skip_needs_an_open_round() {
        let mut state = open_state();
        state.transition(Event::Renumber(7));
        let given = play(&mut state, ALICE, None).unwrap();
        assert_eq!((&given, given.change()), (&Outcome::Given, RunChange::Ends));
        assert_eq!(state.run, Run::Streak(0));
        state.transition(Event::Renumber(3));
        assert!(play(&mut state, ALICE, None).is_none());
        assert_eq!(state.run, Run::Streak(3));
    }

    #[test]
    fn a_point_format_settles_on_the_first_spot_and_asks_regions_for_coordinates() {
        let mut state = open_state();
        state.transition(Event::Reset(switching("hedge")));
        next(&mut state);
        assert!(refusal(&mut state, "moscow").starts_with("Guess the spot"));
        let result = play(&mut state, ALICE, Some("55.7, 37.6")).unwrap();
        assert!(matches!(result, Outcome::Scored { points, .. } if points.perfect()));
        assert_eq!(state.saved().streak, 1);
    }

    #[test]
    fn running_dry_waits_and_a_restart_drops_the_upcoming_rounds() {
        let mut state = open_state();
        let effects = state.transition(Play(ALICE, None));
        assert!(matches!(
            effects[..],
            [Send(_), Log(_, Outcome::Given), .., Save(_), Send(_), Post(..)]
        ));
        next(&mut state);
        let effects = state.transition(Play(ALICE, None));
        assert!(matches!(effects[..], [Send(_), Log(..), Refill(Dry), Save(_)]));
        assert!(state.current().is_none());
        state.transition(Received(
            Generation(0),
            vec![prepared("Moscow", 55.7), prepared("Tver", 56.8)],
        ));
        let old = state.generation;
        assert!(matches!(
            state.transition(Event::Reset(Reset::Fix))[..],
            [StartQueue(..), Save(_), ShowNotice(_)]
        ));
        state.transition(Received(old, vec![prepared("Tver", 56.8)]));
        assert!(state.current().is_none() && state.upcoming.is_empty());
    }

    fn clears(effects: &[Effect]) -> bool {
        effects.iter().any(|effect| matches!(effect, ClearNotice(_)))
    }

    #[test]
    fn a_reset_shows_a_notice_until_the_first_round_it_makes_is_posted() {
        let mut state = open_state();
        assert!(matches!(
            state.transition(Event::Reset(Reset::Fix))[..],
            [StartQueue(..), Save(_), ShowNotice(Generation(1))]
        ));
        assert!(matches!(
            state.transition(Event::Reset(Reset::Restart)).last(),
            Some(ShowNotice(Generation(2)))
        ));
        assert!(state.transition(Event::Failed(Generation(1))).is_empty());
        assert!(!clears(
            &state.transition(Received(Generation(1), vec![prepared("Tver", 56.8)]))
        ));
        let effects = state.transition(Received(
            Generation(2),
            vec![prepared("Moscow", 55.7), prepared("Tver", 56.8)],
        ));
        assert!(matches!(
            effects[..],
            [Refill(More), Save(_), Send(_), Post(_), ClearNotice(Generation(2))]
        ));
        state.transition(Posted {
            serial: state.serial,
            spin: None,
            uploaded: Ok(()),
        });
        assert!(!clears(&state.transition(Play(ALICE, None))));
    }

    #[test]
    fn a_reset_in_nm_clears_its_notice_after_the_spin() {
        let mut state = open_state();
        let effects = state.transition(Event::Reset(switching("nm")));
        let generation = state.generation;
        assert!(matches!(effects.last(), Some(ShowNotice(shown)) if *shown == generation));
        let effects = state.transition(Received(generation, vec![prepared("Moscow", 55.7)]));
        assert!(matches!(
            &effects[..],
            [Refill(More), Save(_), Send(_), Spin(..), ClearNotice(cleared)] if *cleared == generation
        ));
    }

    #[test]
    fn failing_to_make_rounds_replaces_the_notice_with_the_warning() {
        let mut state = open_state();
        state.transition(Event::Reset(Reset::Restart));
        assert!(matches!(
            state.transition(Event::Failed(Generation(1)))[..],
            [ClearNotice(Generation(1)), Send(_)]
        ));
        assert!(state.transition(Event::Failed(Generation(1))).is_empty());
        assert!(!clears(
            &state.transition(Received(Generation(1), vec![prepared("Moscow", 55.7)]))
        ));
    }

    #[test]
    fn each_dry_spell_warns_once() {
        let mut state = GameState::new(maps().default_map().clone());
        for _ in 0..2 {
            assert!(matches!(state.transition(Event::Failed(Generation(0)))[..], [Send(_)]));
            assert!(state.transition(Event::Failed(Generation(0))).is_empty());
            next(&mut state);
            assert!(state.transition(Event::Failed(Generation(0))).is_empty());
            play(&mut state, ALICE, None).unwrap();
        }
    }

    #[test]
    fn the_queue_tops_up_below_depth() {
        let mut state = open_state();
        let batch = vec![prepared("Tver", 50.0); DEPTH - 1];
        assert!(matches!(
            state.transition(Received(Generation(0), batch))[0],
            Refill(Full)
        ));
        assert!(matches!(state.transition(Play(ALICE, None))[2], Refill(More)));
    }

    #[test]
    fn saved_state_holds_the_current_round_and_the_next_one() {
        let regions = regions();
        let state = open_state();
        let saved = state.saved();
        let bounds = saved.bounds.as_ref().unwrap();
        let recall = |location| stored::round(location, bounds, &regions).unwrap();
        assert_eq!(recall(saved.current.as_ref().unwrap()), prepared("Moscow", 55.7).round);
        assert_eq!(recall(saved.next.as_ref().unwrap()), prepared("Tver", 56.8).round);
        assert_eq!(GameState::new(state.map.clone()).saved().current, None);
    }

    #[test]
    fn a_reset_ends_the_run_unless_it_fixes_and_a_map_brings_its_format() {
        let mut state = open_state();
        state.transition(Event::Renumber(4));
        state.transition(Event::Reset(Reset::Fix));
        assert_eq!(state.run, Run::Streak(4));
        state.transition(Event::Reset(switching("game")));
        assert_eq!((state.run.count(), state.saved().format), (0, Format::Game));
        let rural = maps().find("rural").unwrap().clone();
        let effects = state.transition(Event::Reset(switching("rural")));
        assert!(matches!(&effects[2],Save(saved) if saved.map==rural.id && saved.current.is_none()));
        assert_eq!(state.run, Run::Streak(0));
        state.transition(Event::Reset(switching("tula hedge")));
        assert_eq!(state.setup().format, Format::Hedge);
    }

    #[test]
    fn a_switch_that_changes_nothing_keeps_the_run_and_its_rounds() {
        let mut state = open_state();
        state.transition(Event::Renumber(4));
        let generation = state.generation;
        for words in ["aar", "streak nmpz", "arbitrary russia mode:nmpz"] {
            let effects = state.transition(Event::Reset(switching(words)));
            assert!(
                matches!(&effects[..], [Reply(Say(Color::Blue, text))] if text == "Already playing **An Arbitrary Russia** · NMPZ · Streak")
            );
        }
        assert_eq!((state.generation, state.run.count()), (generation, 4));
        assert!(matches!(state.round, RoundState::Open(..)));
    }

    #[test]
    fn the_header_names_the_map() {
        let state = GameState::new(maps().find("yandex").unwrap().clone());
        assert_eq!(text(&state.header()).0, "A Yandex Russia");
    }

    /// Opens the next round of `state`, adding one when none is upcoming.
    fn next(state: &mut GameState) {
        if state.current().is_none() {
            state.transition(Received(state.generation, vec![prepared("Moscow", 55.7)]));
        }
        state.transition(Posted {
            serial: state.serial,
            spin: None,
            uploaded: Ok(()),
        });
    }

    #[test]
    fn a_second_player_makes_the_run_assisted_until_it_ends() {
        let mut state = open_state();
        state.transition(Event::Reset(switching("hedge")));
        next(&mut state);
        play(&mut state, ALICE, Some("55.7, 37.6")).unwrap();
        assert_eq!(state.team(), Team::Solo);
        next(&mut state);
        let (skipped, _) = logged(&mut state, UserId(2), None).unwrap();
        assert_eq!(skipped.guess.unwrap().settled, Settled::Skipped);
        assert_eq!(state.team(), Team::Assisted);
        state.transition(Event::Reset(Reset::Fix));
        assert_eq!(state.team(), Team::Assisted);
        state.transition(Event::Reset(Reset::Restart));
        assert_eq!(state.team(), Team::Solo);
        state.run = Run::Streak(2);
        state.players = [ALICE, UserId(2)].into_iter().collect();
        next(&mut state);
        play(&mut state, ALICE, Some("tver")).unwrap();
        assert_eq!(state.team(), Team::Solo);
    }

    /// Plays `guesses` by Alice on the default map in `format`, logging each as the channel does, then rebuilds the
    /// game from what was stored, as a restart does, with the round in play when it stopped.
    async fn played_and_restored(format: Format, guesses: &[&str]) -> (GameState, GameState) {
        let maps = maps();
        let history = Store::memory(&maps).unwrap().history(ChannelId(1));
        let mut state = GameState::new(maps.default_map().clone());
        state.transition(Event::Reset(Reset::Switch(Choice {
            format: Some(format),
            ..Choice::default()
        })));
        history.save(state.saved()).await.unwrap();
        for guess in guesses {
            next(&mut state);
            history
                .log(logged(&mut state, ALICE, Some(guess)).unwrap().0)
                .await
                .unwrap();
        }
        next(&mut state);
        history.save(state.saved()).await.unwrap();
        let mut restored = GameState::new(maps.default_map().clone());
        let effects = restored.transition(crate::game::load(&history, &maps).await);
        assert!(matches!(effects[..], [Recall { .. }]));
        let effects = restored.transition(Event::Start {
            current: Some(Box::new(prepared("Moscow", 55.7))),
            next: None,
        });
        assert!(matches!(effects[..], [StartQueue(..)]));
        (state, restored)
    }

    #[tokio::test]
    async fn a_streak_hedge_or_game_restored_mid_run_goes_on_exactly() {
        let spots = [
            "55.7, 37.6",
            "55.5, 37.6",
            "55.62, 37.6",
            "55.7, 37.6",
            "55.4, 37.6",
            "55.66, 37.6",
        ];
        let runs = [
            (Format::Streak, &["moscow", "MOW", "55.7, 37.6"][..], "tver"),
            (Format::Hedge, &spots[..], "55.3, 37.6"),
            (Format::Game, &spots[..3], "55.6, 37.6"),
        ];
        for (format, guesses, then) in runs {
            let (mut state, mut restored) = played_and_restored(format, guesses).await;
            assert_eq!(
                (&restored.run, &restored.players, restored.mode, &restored.map.id),
                (&state.run, &state.players, state.mode, &state.map.id),
                "{format}"
            );
            let (after, restarted) = (
                play(&mut state, ALICE, Some(then)).unwrap(),
                play(&mut restored, ALICE, Some(then)).unwrap(),
            );
            assert_eq!(after, restarted, "{format}");
        }
    }

    #[test]
    fn a_run_saved_on_a_map_that_is_gone_starts_over_on_the_default_map() {
        let saved = SavedGame {
            map: MapId("gone".into()),
            mode: Mode::Nm,
            streak: 9,
            ..open_state().saved()
        };
        let (restored, effects) = restore(saved, vec![Points(5000)], [ALICE].into_iter().collect());
        assert!(matches!(effects[0], CloseRun));
        assert_eq!(restored.map.id, maps().default_map().id);
        assert_eq!(restored.run, Run::Streak(0));
        assert!(restored.players.is_empty());
        assert_eq!(restored.mode, Mode::Nm);
    }

    #[test]
    fn a_run_saved_in_a_format_its_map_no_longer_plays_starts_over_in_the_maps_format() {
        let tula = maps().find("tula").unwrap().clone();
        let saved = SavedGame {
            map: tula.id.clone(),
            format: Format::Streak,
            streak: 9,
            ..open_state().saved()
        };
        let (mut restored, effects) = restore(saved, Vec::new(), [ALICE].into_iter().collect());
        for words in ["streak", "nm streak", "tula streak"] {
            let refused = restored.transition(Event::Reset(switching(words)));
            assert!(
                matches!(&refused[..], [Reply(Say(Color::Red,t))] if t=="An Extensive Tula covers one subdivision, so it has no streak.")
            );
        }
        assert_eq!(restored.generation, Generation(0));
        assert!(matches!(
            restored.transition(Event::Renumber(7))[..],
            [Reply(Say(Color::Red, _))]
        ));
        assert!(matches!(effects[0], CloseRun));
        assert_eq!(restored.map.id, tula.id);
        assert_eq!(
            (restored.run, restored.players),
            (Run::new(&tula, tula.format), HashSet::default())
        );
    }
}
