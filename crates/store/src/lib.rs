extern crate self as streakbot_store;

pub mod history;
mod migrate;
mod record;
mod schema;
pub mod stats;

pub use record::{Column, Record, Row, SqlType, Table};
pub use rusqlite;
pub use schema::{Location, Verdict};

use std::path::Path;
use std::sync::{Arc, Mutex};

use rusqlite::Connection;
use streakbot_core::Maps;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error(transparent)]
    Sql(#[from] rusqlite::Error),
    #[error("database task panicked")]
    Panicked,
    #[error("the database is version {0}, which is newer than this version of the bot supports")]
    Newer(usize),
    #[error("migration failed: {0}")]
    Migration(String),
}

pub type Result<T> = std::result::Result<T, StoreError>;

/// The bot's SQLite database, migrated to the latest schema on open. Every query runs on the blocking pool, one at
/// a time, with foreign keys enforced.
#[derive(Clone)]
pub struct Store {
    conn: Arc<Mutex<Connection>>,
}

impl Store {
    /// Opens the database file, backing it up beside itself before any migration.
    pub fn open(path: impl AsRef<Path>, maps: &Maps) -> Result<Store> {
        Store::new(Connection::open(&path)?, Some(path.as_ref()), maps)
    }

    pub fn memory(maps: &Maps) -> Result<Store> {
        Store::new(Connection::open_in_memory()?, None, maps)
    }

    fn new(mut conn: Connection, file: Option<&Path>, maps: &Maps) -> Result<Store> {
        migrate::migrate(&mut conn, file, maps.default_map())?;
        Ok(Store {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub async fn call<T, F>(&self, work: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> rusqlite::Result<T> + Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let mut conn = conn.lock().map_err(|_| StoreError::Panicked)?;
            Ok(work(&mut conn)?)
        })
        .await
        .map_err(|_| StoreError::Panicked)?
    }
}

streakbot_core::named! {
    /// Who played a run: one player alone, or more than one.
    pub enum Team {
        Solo = "solo",
        Assisted = "assisted",
    }
}

impl Team {
    /// The team of a run `players` played; a run nobody has played yet counts as solo.
    pub fn of(players: usize) -> Team {
        match players {
            0 | 1 => Team::Solo,
            _ => Team::Assisted,
        }
    }
}
