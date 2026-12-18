use rusqlite::Connection;
use streakbot_core::UserId;

use super::sql::Sql;
use super::{Report, Scope, Whose};
use crate::Row;

/// Guesses, correct guesses and accuracy (percent, one decimal) over a scope's rounds.
#[derive(Row, Clone, Debug, PartialEq)]
pub struct Totals {
    pub guesses: i64,
    pub correct: i64,
    pub accuracy: f64,
}

/// When a scored round happened (unix seconds) and whether it was right.
#[derive(Row, Clone, Copy, Debug, PartialEq)]
pub struct Attempt {
    pub at: i64,
    pub correct: bool,
}

/// Accuracy over the latest and the best run of 100 consecutive rounds.
#[derive(Row, Clone, Copy, Debug, PartialEq)]
pub struct RecentAccuracy {
    pub last: f64,
    pub peak: f64,
}

/// Rounds that scored points: the average of those a spot settled in a hedge or a game, and how many scored 5,000 in
/// any format.
#[derive(Row, Clone, Debug, PartialEq)]
pub struct PointStats {
    pub average: Option<f64>,
    pub perfect: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub totals: Option<Totals>,
    pub points: Option<PointStats>,
    pub average_solo: Option<f64>,
    pub personal: Option<Personal>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Personal {
    pub recent: Option<RecentAccuracy>,
    pub best_solo: i64,
    pub best_assisted: i64,
    pub record: i64,
}

const TOTALS: &str = "
SELECT COUNT(*), SUM(r.correct), ROUND(AVG(100.0 * r.correct), 1)
FROM scored r
WHERE {scope}{player}
HAVING COUNT(*) > 0";

const POINT_STATS: &str = "
SELECT AVG(r.points) FILTER (WHERE r.verdict IS NULL), SUM(r.points = 5000)
FROM guesses r
WHERE r.points IS NOT NULL AND {scope}{player}
HAVING COUNT(*) > 0";

const RECENT_ACCURACY: &str = "
WITH windows AS (
    SELECT r.at, SUM(r.correct) OVER w AS hits, COUNT(*) OVER w AS rounds
    FROM scored r
    WHERE {scope}{player}
    WINDOW w AS (ORDER BY r.at ROWS BETWEEN 99 PRECEDING AND CURRENT ROW)
)
SELECT hits, MAX(hits) OVER ()
FROM windows WHERE rounds = 100
ORDER BY at DESC LIMIT 1";

const STREAKS: &str = "
WITH streaks AS (
    SELECT runs.number, COUNT(*) = 1 AS solo, MAX(p.user = :player) AS played
    FROM runs JOIN participants p ON p.run = runs.id
    WHERE runs.id IN (SELECT r.run FROM scored r WHERE {scope} AND r.run IS NOT NULL)
    GROUP BY runs.id
)
SELECT COALESCE(MAX(CASE WHEN solo THEN number ELSE 0 END) FILTER (WHERE played), 0),
       COALESCE(MAX(CASE WHEN solo THEN 0 ELSE number END) FILTER (WHERE played), 0),
       COALESCE(MAX(CASE WHEN solo THEN number ELSE 0 END), 0),
       AVG(number) FILTER (WHERE played AND solo)
FROM streaks";

const WEIGHTED_SOLO: &str = "
WITH teams AS (
    SELECT run, COUNT(*) = 1 AS solo FROM participants GROUP BY run
)
SELECT ROUND(AVG(CASE WHEN t.solo THEN runs.number ELSE 0 END), 2)
FROM participants p
JOIN runs ON p.run = runs.id
JOIN teams t ON t.run = runs.id
JOIN scored r ON r.run = runs.id
WHERE {scope}";

const ATTEMPTS: &str = "
SELECT r.at, r.correct
FROM scored r
WHERE {scope}{player}
ORDER BY r.at ASC";

impl Report for Option<Profile> {
    type Query = (Whose, Scope);

    fn read(conn: &Connection, (whose, scope): &Self::Query) -> rusqlite::Result<Self> {
        let totals = scope.rounds(TOTALS, *whose).optional(conn)?;
        let points = scope.rounds(POINT_STATS, *whose).optional(conn)?;
        if totals.is_none() && points.is_none() {
            return Ok(None);
        }
        let (average_solo, personal) = match whose {
            Whose::Everyone => (Sql::new(WEIGHTED_SOLO).scoped(scope).row(conn, |row| row.get(0))?, None),
            Whose::Player(user) => {
                let recent = scope.rounds(RECENT_ACCURACY, *whose).optional(conn)?;
                Sql::new(STREAKS)
                    .scoped(scope)
                    .bind(":player", user.0 as i64)
                    .row(conn, |row| {
                        let personal = Personal {
                            recent,
                            best_solo: row.get(0)?,
                            best_assisted: row.get(1)?,
                            record: row.get(2)?,
                        };
                        Ok((row.get(3)?, Some(personal)))
                    })?
            }
        };
        Ok(Some(Profile {
            totals,
            points,
            average_solo,
            personal,
        }))
    }
}

impl Report for Vec<Attempt> {
    type Query = (UserId, Scope);

    fn read(conn: &Connection, (user, scope): &(UserId, Scope)) -> rusqlite::Result<Self> {
        scope.rounds(ATTEMPTS, Whose::Player(*user)).rows(conn)
    }
}
