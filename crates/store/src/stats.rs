mod board;
mod places;
mod profile;
mod scope;
mod sql;
#[cfg(test)]
pub(crate) mod tests;

use rusqlite::Connection;

pub use board::LeaderboardRow;
pub use places::{Accuracy, FiveK, Mistake, RegionRanking, Seen, Subdivisions};
pub use profile::{Attempt, Personal, PointStats, Profile, RecentAccuracy, Totals};
pub use scope::{DateError, Day, Leaderboard, LeaderboardFilter, Ranking, Scope, Whose, Window};

use crate::{Result, Store};

/// A statistics answer, read whole from the database for one query.
pub trait Report: Sized + Send + 'static {
    type Query: Send + 'static;

    fn read(conn: &Connection, query: &Self::Query) -> rusqlite::Result<Self>;
}

impl Store {
    pub async fn report<R: Report>(&self, query: R::Query) -> Result<R> {
        self.call(move |conn| R::read(conn, &query)).await
    }
}
