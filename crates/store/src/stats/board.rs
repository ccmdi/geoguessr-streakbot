use rusqlite::Connection;
use streakbot_core::UserId;

use super::sql::Sql;
use super::{Leaderboard, Ranking, Report};
use crate::{Row, Team};

/// A leaderboard run: its number, start (unix seconds), and its participants' ids and counted rounds as
/// comma-joined lists, both in id order.
#[derive(Row, Clone, Debug, PartialEq)]
pub struct LeaderboardRow {
    pub number: i64,
    pub started: i64,
    pub users: String,
    pub guesses: String,
}

impl LeaderboardRow {
    /// Who played the run, each with the rounds they counted, in id order.
    pub fn players(&self) -> impl Iterator<Item = (UserId, i64)> + '_ {
        self.users
            .split(',')
            .zip(self.guesses.split(','))
            .filter_map(|(user, rounds)| Some((UserId(user.parse().ok()?), rounds.parse().ok()?)))
    }
}

/// The runs of a format on a board's maps with a round in scope.
const RUNS: &str = "
valid_runs AS (
    SELECT DISTINCT r.run
    FROM guesses r
    JOIN runs ON runs.id = r.run
    WHERE runs.format = :format AND runs.map IN (SELECT value FROM json_each(:maps)) AND {scope}
)";

const GROUPS: &str = "
run_counts AS (
    SELECT
        p.run,
        COUNT(DISTINCT p.user) as participant_count,
        GROUP_CONCAT(p.user ORDER BY p.user) as participant_group
    FROM participants p
    JOIN valid_runs v ON p.run = v.run
    GROUP BY p.run
)
SELECT runs.number, runs.started,
    GROUP_CONCAT(p.user ORDER BY p.user) as users,
    GROUP_CONCAT(p.guesses ORDER BY p.user) as guesses
FROM runs
JOIN participants p ON runs.id = p.run
JOIN run_counts c ON runs.id = c.run
WHERE runs.number > 0 {team}{best}
GROUP BY runs.id
ORDER BY runs.number DESC, runs.started DESC
LIMIT 5";

const BEST_OF_GROUP: &str = "
AND runs.number = (
    SELECT MAX(other.number)
    FROM runs other
    JOIN run_counts oc ON other.id = oc.run
    WHERE oc.participant_group = c.participant_group
)
AND (c.participant_group, runs.number, runs.started) IN (
    SELECT lc.participant_group, latest.number, MAX(latest.started)
    FROM runs latest
    JOIN run_counts lc ON latest.id = lc.run
    GROUP BY lc.participant_group, latest.number
)";

impl Team {
    fn condition(self) -> &'static str {
        match self {
            Team::Solo => "AND c.participant_count = 1",
            Team::Assisted => "AND c.participant_count > 1",
        }
    }
}

impl Ranking {
    fn condition(self) -> &'static str {
        match self {
            Ranking::Best => BEST_OF_GROUP,
            Ranking::All => "",
        }
    }
}

impl Report for Vec<LeaderboardRow> {
    type Query = Leaderboard;

    fn read(conn: &Connection, board: &Leaderboard) -> rusqlite::Result<Self> {
        let text = format!("WITH {RUNS},{GROUPS}")
            .replace("{team}", board.filter.team.map_or("", Team::condition))
            .replace("{best}", board.filter.ranking.condition());
        let maps = serde_json::to_string(&board.board.maps)
            .map_err(|error| rusqlite::Error::ToSqlConversionFailure(error.into()))?;
        Sql::new(&text)
            .scoped(&board.scope)
            .bind(":format", board.format.as_str().to_owned())
            .bind(":maps", maps)
            .rows(conn)
    }
}
