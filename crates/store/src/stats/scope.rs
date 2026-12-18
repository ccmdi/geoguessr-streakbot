use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use streakbot_core::{Board, Choice, Format, Map, Maps, Mode, Setup, UserId};

use super::sql::Sql;
use crate::Team;

/// Which rounds a statistic counts: one map or all, one mode or everything but NM, a date window, and only those a
/// preset names when the answer speaks that preset's words.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scope {
    pub preset: Option<String>,
    pub map: Option<Map>,
    pub mode: Option<Mode>,
    pub window: Option<Window>,
}

/// The rounds on the map and in the mode a player's words choose.
impl From<Choice> for Scope {
    fn from(choice: Choice) -> Scope {
        Scope {
            preset: None,
            map: choice.map,
            mode: choice.mode,
            window: None,
        }
    }
}

impl Scope {
    pub(super) fn rounds(&self, sql: &str, whose: Whose) -> Sql {
        Sql::new(sql).scoped(self).whose(whose, "r.user")
    }

    pub(super) fn filters(&self) -> impl Iterator<Item = Sql> {
        let mode = match self.mode {
            Some(mode) => Sql::new("r.mode = :mode").bind(":mode", mode.as_str().to_owned()),
            None => Sql::new("r.mode != 'nm'"),
        };
        let map = self
            .map
            .as_ref()
            .map(|map| Sql::new("r.map = :map").bind(":map", map.id.0.clone()));
        let preset = self.preset.as_ref().map(|preset| {
            Sql::new("r.spot IN (SELECT id FROM spots WHERE preset = :preset)").bind(":preset", preset.clone())
        });
        std::iter::once(mode)
            .chain(map)
            .chain(self.window.map(Window::filter))
            .chain(preset)
    }

    pub fn within(self, window: Option<Window>) -> Scope {
        Scope { window, ..self }
    }

    /// ` (NM)` / ` (NMPZ)`, or nothing when the mode is unfiltered.
    pub fn mode_suffix(&self) -> String {
        self.mode
            .map(|mode| format!(" ({})", mode.as_str().to_uppercase()))
            .unwrap_or_default()
    }
}

/// The title suffix: map, then mode, then date window.
impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(map) = &self.map {
            write!(f, " - {}", map.name)?;
        }
        f.write_str(&self.mode_suffix())?;
        self.window.map_or(Ok(()), |window| window.fmt(f))
    }
}

/// A chart's date range: the last N days up to now, or whole UTC days from one date to another, both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Days(i64),
    Between(Day, Day),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("Invalid date format. Use YYYY-MM-DD or number of days.")]
pub struct DateError;

impl Window {
    fn filter(self) -> Sql {
        match self {
            Self::Days(days) => {
                Sql::new("r.at >= unixepoch('now', :since)").bind(":since", format!("{} days", days.saturating_neg()))
            }
            Self::Between(from, to) => Sql::new("date(r.at, 'unixepoch') BETWEEN :from AND :to")
                .bind(":from", from.to_string())
                .bind(":to", to.to_string()),
        }
    }

    /// One word is a day count (anything else is ignored), two words are dates, other counts mean no window.
    pub fn parse(words: &[&str]) -> Result<Option<Window>, DateError> {
        match words {
            [days] => Ok(days.parse().ok().map(Window::Days)),
            [from, to] => Ok(Some(Window::Between(from.parse()?, to.parse()?))),
            _ => Ok(None),
        }
    }
}

impl fmt::Display for Window {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Window::Days(days) => write!(f, " (Last {days} days)"),
            Window::Between(from, to) => write!(f, " ({from} to {to})"),
        }
    }
}

/// A calendar date written `YYYY-MM-DD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Day {
    year: u16,
    month: u8,
    day: u8,
}

impl FromStr for Day {
    type Err = DateError;

    fn from_str(text: &str) -> Result<Day, DateError> {
        let number = |part: &str, width| {
            (part.len() == width && part.bytes().all(|b| b.is_ascii_digit()))
                .then(|| part.parse().ok())
                .flatten()
        };
        let mut parts = text.split('-');
        let (Some(year), Some(month), Some(day), None) = (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(DateError);
        };
        let day = Day {
            year: number(year, 4).ok_or(DateError)?,
            month: number(month, 2).ok_or(DateError)? as u8,
            day: number(day, 2).ok_or(DateError)? as u8,
        };
        (day.year >= 1 && (1..=day.month_length()).contains(&day.day))
            .then_some(day)
            .ok_or(DateError)
    }
}

impl Day {
    fn month_length(&self) -> u8 {
        let leap = self.year % 4 == 0 && (self.year % 100 != 0 || self.year % 400 == 0);
        match self.month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 if leap => 29,
            2 => 28,
            _ => 0,
        }
    }
}

impl fmt::Display for Day {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// Whose rounds a statistic ranks: one player's, or everyone's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Whose {
    Player(UserId),
    Everyone,
}

impl Whose {
    pub(super) fn filter(self, column: &str) -> Sql {
        match self {
            Self::Player(user) => Sql::new(&format!(" AND {column} = :player")).bind(":player", user.0 as i64),
            Self::Everyone => Sql::new(""),
        }
    }
}

/// Which runs a leaderboard ranks: one format's, on one board's maps, in one mode, listed as it asks.
#[derive(Clone, Debug, PartialEq)]
pub struct Leaderboard {
    pub board: Arc<Board>,
    pub format: Format,
    pub filter: LeaderboardFilter,
    pub scope: Scope,
}

impl Leaderboard {
    /// The leaderboard a channel's words ask for where `playing` is played: a chosen map ranks alone on its board, a
    /// board named among `rest` ranks all its maps (else the board played); the format is the one chosen, else the one
    /// the named map or board is played in, else the one played; the mode is the one chosen, else the one played; the
    /// other words of `rest` filter.
    pub fn read(choice: Choice, rest: &[&str], maps: &Maps, playing: &Setup) -> Leaderboard {
        let mut named = choice.map.as_ref().map(|map| Arc::clone(&map.board));
        let mut filter = LeaderboardFilter::default();
        for word in rest {
            match maps.board(word) {
                Some(board) if named.is_none() => named = Some(Arc::clone(board)),
                _ => {
                    let word = word.to_lowercase();
                    if matches!(word.as_str(), "all" | "a" | "e" | "every") {
                        filter.ranking = Ranking::All;
                    }
                    filter.team = filter.team.or_else(|| word.parse().ok());
                }
            }
        }
        let brought = choice
            .map
            .as_ref()
            .map(|map| map.format)
            .or(named.as_ref().map(|board| board.format));
        Leaderboard {
            board: named.unwrap_or_else(|| Arc::clone(&playing.map.board)),
            format: choice.format.or(brought).unwrap_or(playing.format),
            filter,
            scope: Scope {
                mode: choice.mode.or(Some(playing.mode)),
                ..Scope::from(choice)
            },
        }
    }
}

/// Which runs a leaderboard lists: each player group's best or every run, of any size, solo or assisted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeaderboardFilter {
    pub ranking: Ranking,
    pub team: Option<Team>,
}

streakbot_core::named! {
    #[derive(Default)]
    pub enum Ranking {
        #[default]
        Best = "best",
        All = "all",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::tests::maps;

    fn scope(text: &str) -> Scope {
        Choice::read(text.split_whitespace(), &maps()).unwrap().0.into()
    }

    #[test]
    fn renders_titles() {
        assert_eq!(scope("").to_string(), "");
        let scope = scope("map:aar mode:nm").within(Some(Window::Days(30)));
        assert_eq!(scope.to_string(), " - An Arbitrary Russia (NM) (Last 30 days)");
    }

    #[test]
    fn windows_parse_like_the_chart_arguments() {
        assert_eq!(Window::parse(&["30"]), Ok(Some(Window::Days(30))));
        assert_eq!(Window::parse(&["+7"]), Ok(Some(Window::Days(7))));
        assert_eq!(Window::parse(&["soon"]), Ok(None));
        assert_eq!(Window::parse(&[]), Ok(None));
        assert_eq!(Window::parse(&["1", "2", "3"]), Ok(None));
        assert_eq!(Window::parse(&["2025-12-01", "tomorrow"]), Err(DateError));
        let window = Window::parse(&["2025-12-01", "2026-01-01"]).unwrap().unwrap();
        assert_eq!(window.to_string(), " (2025-12-01 to 2026-01-01)");
    }

    #[test]
    fn days_are_real_calendar_dates() {
        for good in ["2024-02-29", "2000-02-29", "2025-12-31", "0001-01-01"] {
            assert_eq!(good.parse::<Day>().unwrap().to_string(), good);
        }
        for bad in [
            "2025-02-29",
            "1900-02-29",
            "2025-13-01",
            "2025-04-31",
            "2025-1-01",
            "25-01-01",
            "2025-01-01-01",
        ] {
            assert_eq!(bad.parse::<Day>(), Err(DateError), "{bad}");
        }
    }

    #[test]
    fn filters_read_ranking_and_team() {
        assert_eq!(leaderboard("").filter, LeaderboardFilter::default());
        assert_eq!(
            leaderboard("E assisted solo").filter,
            LeaderboardFilter {
                ranking: Ranking::All,
                team: Some(Team::Assisted)
            }
        );
        assert_eq!(leaderboard("solo").filter.team, Some(Team::Solo));
    }

    fn leaderboard(text: &str) -> Leaderboard {
        let maps = maps();
        let playing = Setup {
            map: maps.find("yandex").unwrap().clone(),
            mode: Mode::Nmpz,
            format: Format::Hedge,
        };
        let (choice, rest) = Choice::read(text.split_whitespace(), &maps).unwrap();
        Leaderboard::read(choice, &rest, &maps, &playing)
    }

    #[test]
    fn a_leaderboard_reads_its_board_format_mode_and_filter() {
        let here = leaderboard("");
        assert_eq!(
            (here.board.title.as_str(), here.format),
            ("A Yandex Russia", Format::Hedge)
        );
        assert_eq!(
            (here.filter, here.scope.clone()),
            (
                LeaderboardFilter::default(),
                Scope {
                    mode: Some(Mode::Nmpz),
                    ..Scope::default()
                }
            )
        );
        let named = leaderboard("solo aar game nm all");
        assert_eq!(named.board, maps().find("aar").unwrap().board);
        assert_eq!((named.format, named.scope.mode), (Format::Game, Some(Mode::Nm)));
        assert_eq!(
            named.scope.map.as_ref().map(|map| map.id.clone()),
            Some(maps().find("aar").unwrap().id.clone())
        );
        assert_eq!(
            named.filter,
            LeaderboardFilter {
                ranking: Ranking::All,
                team: Some(Team::Solo)
            }
        );
        assert_eq!(leaderboard("map:rural").board, maps().find("rural").unwrap().board);
        let maps = maps();
        let playing = Setup {
            map: maps.default_map().clone(),
            mode: Mode::Nm,
            format: Format::Streak,
        };
        let nm = Leaderboard::read(Choice::default(), &[], &maps, &playing);
        assert_eq!(nm.scope.mode, Some(Mode::Nm));
    }

    #[test]
    fn a_named_board_ranks_the_format_its_maps_are_played_in() {
        assert_eq!(leaderboard("aar nm").format, Format::Streak);
        assert_eq!(leaderboard("russia").format, Format::Streak);
        assert_eq!(leaderboard("tula").format, Format::Game);
        assert_eq!(leaderboard("tula hedge").format, Format::Hedge);
    }

    #[test]
    fn a_named_map_ranks_alone_and_a_named_board_ranks_together() {
        let maps = maps();
        let one = leaderboard("abr");
        assert_eq!(one.board, maps.find("abr").unwrap().board);
        assert_eq!(
            one.scope.map.as_ref().map(|map| map.name.as_str()),
            Some("A Balanced Russia")
        );
        let all = leaderboard("russia");
        assert_eq!(all.board, maps.find("abr").unwrap().board);
        assert_eq!(all.scope.map, None);
    }
}
