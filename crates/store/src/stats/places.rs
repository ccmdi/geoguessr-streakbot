use rusqlite::Connection;
use streakbot_core::UserId;

use super::sql::Sql;
use super::{Report, Scope, Whose};
use crate::Row;

/// How often a subdivision came up in scope and how often it was named right.
#[derive(Row, Clone, Debug, PartialEq)]
pub struct Seen {
    pub location: String,
    pub seen: i64,
    pub correct: i64,
    pub accuracy: f64,
}

/// A subdivision guessed as another one, and how many times.
#[derive(Row, Clone, Debug, PartialEq)]
pub struct Mistake {
    pub actual: String,
    pub guessed: String,
    pub count: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionRanking {
    All(UserId),
    Records(Whose),
}

#[derive(Row, Clone, Debug, PartialEq)]
pub struct Accuracy {
    pub location: String,
    pub user: UserId,
    pub accuracy: f64,
    pub seen: i64,
}

/// How many 5Ks a player got in one of a preset's regions, in any format.
#[derive(Row, Clone, Debug, PartialEq)]
pub struct FiveK {
    pub location: String,
    pub count: i64,
}

/// The subdivisions hardest and easiest for a player or everyone, and the mistakes made most often.
#[derive(Clone, Debug, PartialEq)]
pub struct Subdivisions {
    pub hardest: Vec<Seen>,
    pub easiest: Vec<Seen>,
    pub mistakes: Vec<Mistake>,
}

const SEEN: &str = "
SELECT
    r.region,
    COUNT(*) as times_seen,
    SUM(CASE WHEN r.correct THEN 1 ELSE 0 END) as times_correct,
    ROUND(AVG(CASE WHEN r.correct THEN 100.0 ELSE 0 END), 1) as accuracy_rate
FROM scored r
WHERE {scope}{player}
GROUP BY r.region
HAVING times_seen >= :least";

const MISTAKES: &str = "
SELECT r.region, r.guessed,
    COUNT(*) as mistake_count
FROM scored r
WHERE NOT r.correct
    AND {scope}{player}
GROUP BY r.region, r.guessed
HAVING mistake_count >= :least
ORDER BY mistake_count DESC
LIMIT :limit";

const ACCURACIES: &str = "
SELECT r.region, r.user, ROUND(AVG(100.0 * r.correct), 1) AS accuracy,
       COUNT(*) AS seen,
       ROUND(AVG(100.0 * r.correct) * (1.0 * COUNT(*) / (COUNT(*) + 3))) AS adjusted
FROM scored r
WHERE {scope}";

const FIVE_KS: &str = "
SELECT s.region, COUNT(*) as count
FROM guesses r
JOIN spots s ON s.id = r.spot
WHERE r.points = 5000 AND s.preset = :preset{player}
GROUP BY s.region
ORDER BY count DESC";

impl Report for Subdivisions {
    type Query = (Whose, Scope);

    fn read(conn: &Connection, (whose, scope): &Self::Query) -> rusqlite::Result<Self> {
        let ranked = |order: &str| {
            let (least, sql) = match whose {
                Whose::Player(_) => (
                    3,
                    format!(
                        "WITH seen AS ({SEEN})
                    SELECT * FROM (
                        SELECT *, RANK() OVER (ORDER BY accuracy_rate {order}, times_seen DESC) AS position FROM seen
                    ) WHERE position <= 10 ORDER BY position"
                    ),
                ),
                Whose::Everyone => (10, format!("{SEEN} ORDER BY accuracy_rate {order} LIMIT 10")),
            };
            scope.rounds(&sql, *whose).bind(":least", least).rows(conn)
        };
        let (least, limit) = match whose {
            Whose::Player(_) => (2, 5),
            Whose::Everyone => (3, 10),
        };
        Ok(Subdivisions {
            hardest: ranked("ASC")?,
            easiest: ranked("DESC")?,
            mistakes: scope
                .rounds(MISTAKES, *whose)
                .bind(":least", least)
                .bind(":limit", limit)
                .rows(conn)?,
        })
    }
}

impl Report for Vec<Accuracy> {
    type Query = (RegionRanking, Scope);

    fn read(conn: &Connection, (ranking, scope): &Self::Query) -> rusqlite::Result<Self> {
        let sql = match *ranking {
            RegionRanking::All(user) => Sql::new(&format!(
                "{ACCURACIES}{{player}} GROUP BY r.region HAVING seen >= 5 ORDER BY adjusted DESC"
            ))
            .whose(Whose::Player(user), "r.user"),
            RegionRanking::Records(whose) => Sql::new(&format!(
                "WITH scores AS ({ACCURACIES} GROUP BY r.user, r.region HAVING seen >= 5 AND accuracy > 0),
                ranked AS (
                    SELECT *, RANK() OVER (PARTITION BY region ORDER BY adjusted DESC, seen DESC) AS position
                    FROM scores
                )
                SELECT * FROM ranked WHERE position = 1{{player}} ORDER BY adjusted DESC"
            ))
            .whose(whose, "user"),
        };
        sql.scoped(scope).rows(conn)
    }
}

impl Report for Vec<FiveK> {
    type Query = (UserId, String);

    fn read(conn: &Connection, (user, preset): &Self::Query) -> rusqlite::Result<Self> {
        Sql::new(FIVE_KS)
            .bind(":preset", preset.clone())
            .whose(Whose::Player(*user), "r.user")
            .rows(conn)
    }
}
