use rusqlite::types::ToSql;
use rusqlite::{Connection, OptionalExtension};
use streakbot_core::{Bounds, ChannelId, Format, GuessId, LocationId, MapId, Mode, Points, Provider, RunId, UserId};

use crate::schema::{Timestamp, Verdict};

pub use streakbot_macros::{Record, Row};

/// A value read from a query row. Derive it on a struct whose fields are the selected columns, in order.
pub trait Row: Sized {
    fn from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self>;
}

/// A type stored as one table, one column per field. Derive it with `#[record(table = "...")]`.
pub trait Record: Row {
    type Key;
    const TABLE: Table;
    const INSERT: &'static str;
    const PUT: &'static str;
    const SELECT: &'static str;

    fn values(&self) -> Vec<&dyn ToSql>;
    fn key(key: &Self::Key) -> Vec<&dyn ToSql>;

    /// Adds the row and answers its rowid.
    fn insert(&self, conn: &Connection) -> rusqlite::Result<i64> {
        conn.prepare_cached(Self::INSERT)?.execute(&*self.values())?;
        Ok(conn.last_insert_rowid())
    }

    /// Adds the row, or updates the row it collides with on its unique columns (else its key), and answers
    /// that row's rowid.
    fn put(&self, conn: &Connection) -> rusqlite::Result<i64> {
        conn.prepare_cached(Self::PUT)?
            .query_row(&*self.values(), |row| row.get(0))
    }

    fn get(conn: &Connection, key: &Self::Key) -> rusqlite::Result<Option<Self>> {
        conn.prepare_cached(Self::SELECT)?
            .query_row(&*Self::key(key), Self::from_row)
            .optional()
    }
}

/// A record's table: its columns in field order, the columns unique together, and the indexes it declares.
#[derive(Debug)]
pub struct Table {
    pub name: &'static str,
    pub columns: &'static [Column],
    pub unique: &'static [&'static str],
    pub indexes: &'static [&'static [&'static str]],
}

#[derive(Debug)]
pub struct Column {
    pub name: &'static str,
    pub sql_type: &'static str,
    pub nullable: bool,
    pub key: bool,
    pub refers: Option<&'static Table>,
}

impl Table {
    /// The statements that create the table and its indexes, when missing.
    pub fn schema(&self) -> String {
        let keys: Vec<&str> = self.keys().collect();
        let mut lines: Vec<String> = self
            .columns
            .iter()
            .map(|column| {
                let null = if column.nullable { "" } else { " NOT NULL" };
                let key = if column.key && keys.len() == 1 {
                    " PRIMARY KEY"
                } else {
                    ""
                };
                format!("{} {}{null}{key}", column.name, column.sql_type)
            })
            .collect();
        if keys.len() > 1 {
            lines.push(format!("PRIMARY KEY ({})", keys.join(", ")));
        }
        if !self.unique.is_empty() {
            lines.push(format!("UNIQUE ({})", self.unique.join(", ")));
        }
        lines.extend(self.columns.iter().filter_map(|column| {
            let target = column.refers?;
            Some(format!(
                "FOREIGN KEY ({}) REFERENCES {} ({})",
                column.name,
                target.name,
                target.keys().collect::<Vec<_>>().join(", ")
            ))
        }));
        let mut statements = vec![format!(
            "CREATE TABLE IF NOT EXISTS {} (\n    {}\n)",
            self.name,
            lines.join(",\n    ")
        )];
        statements.extend(self.indexes.iter().map(|columns| {
            format!(
                "CREATE INDEX IF NOT EXISTS {}_{} ON {} ({})",
                self.name,
                columns.join("_"),
                self.name,
                columns.join(", ")
            )
        }));
        statements.join(";\n")
    }

    fn keys(&self) -> impl Iterator<Item = &'static str> {
        self.columns
            .iter()
            .filter(|column| column.key)
            .map(|column| column.name)
    }
}

/// The SQLite type a column of this Rust type declares, and whether it may hold NULL.
pub trait SqlType {
    const NAME: &'static str;
    const NULLABLE: bool = false;
}

impl<T: SqlType> SqlType for Option<T> {
    const NAME: &'static str = T::NAME;
    const NULLABLE: bool = true;
}

macro_rules! sql_types {
    ($($name:literal: $($ty:ty),*;)*) => {$($(
        impl SqlType for $ty {
            const NAME: &'static str = $name;
        }
    )*)*};
}

sql_types! {
    "INTEGER": i64, bool, ChannelId, UserId, GuessId, LocationId, RunId, Points, Timestamp;
    "REAL": f64;
    "TEXT": String, MapId, Format, Mode, Provider, Verdict, Bounds;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Record, Clone, Debug, PartialEq)]
    #[record(table = "players")]
    struct Player {
        #[key]
        user: UserId,
        name: String,
        rating: Option<f64>,
    }

    #[derive(Record, Clone, Debug, PartialEq)]
    #[record(table = "badges", index(map, earned))]
    struct Badge {
        #[key]
        #[refers(Player)]
        user: UserId,
        #[key]
        map: MapId,
        earned: i64,
    }

    #[derive(Record, Debug, PartialEq)]
    #[record(table = "notes")]
    struct Note {
        #[key]
        id: Option<i64>,
        text: String,
    }

    #[derive(Record, Debug, PartialEq)]
    #[record(table = "places", unique(name, country))]
    struct Place {
        #[key]
        id: Option<i64>,
        name: String,
        country: String,
        visits: i64,
    }

    #[derive(Row, Debug, PartialEq)]
    struct Count {
        name: String,
        count: i64,
    }

    fn conn() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON").unwrap();
        for table in [Player::TABLE, Badge::TABLE, Note::TABLE, Place::TABLE] {
            conn.execute_batch(&table.schema()).unwrap();
        }
        conn
    }

    fn alice() -> Player {
        Player {
            user: UserId(1),
            name: "alice".into(),
            rating: None,
        }
    }

    #[test]
    fn a_record_declares_its_table() {
        assert_eq!(
            Player::TABLE.schema(),
            "CREATE TABLE IF NOT EXISTS players (
    user INTEGER NOT NULL PRIMARY KEY,
    name TEXT NOT NULL,
    rating REAL
)"
        );
        assert_eq!(
            Badge::TABLE.schema(),
            "CREATE TABLE IF NOT EXISTS badges (
    user INTEGER NOT NULL,
    map TEXT NOT NULL,
    earned INTEGER NOT NULL,
    PRIMARY KEY (user, map),
    FOREIGN KEY (user) REFERENCES players (user)
);
CREATE INDEX IF NOT EXISTS badges_map_earned ON badges (map, earned)"
        );
    }

    #[test]
    fn schemas_apply_twice() {
        let conn = conn();
        conn.execute_batch(&Badge::TABLE.schema()).unwrap();
    }

    #[test]
    fn rows_round_trip_by_key() {
        let conn = conn();
        assert_eq!(Player::get(&conn, &UserId(1)).unwrap(), None);
        alice().insert(&conn).unwrap();
        assert_eq!(Player::get(&conn, &UserId(1)).unwrap(), Some(alice()));
        assert!(alice().insert(&conn).is_err());
    }

    #[test]
    fn put_replaces_the_row_under_its_key() {
        let conn = conn();
        alice().put(&conn).unwrap();
        let rated = Player {
            rating: Some(4.5),
            ..alice()
        };
        rated.put(&conn).unwrap();
        assert_eq!(Player::get(&conn, &UserId(1)).unwrap(), Some(rated));
    }

    #[test]
    fn composite_keys_select_one_row_and_foreign_keys_hold() {
        let conn = conn();
        let badge = Badge {
            user: UserId(1),
            map: MapId("abc".into()),
            earned: 3,
        };
        assert!(badge.insert(&conn).is_err());
        alice().insert(&conn).unwrap();
        badge.insert(&conn).unwrap();
        let key = (UserId(1), MapId("abc".into()));
        assert_eq!(Badge::get(&conn, &key).unwrap(), Some(badge));
        assert_eq!(Badge::get(&conn, &(UserId(1), MapId("x".into()))).unwrap(), None);
    }

    #[test]
    fn an_optional_integer_key_is_assigned_on_insert() {
        let conn = conn();
        let note = |text: &str| Note {
            id: None,
            text: text.into(),
        };
        assert_eq!(note("a").insert(&conn).unwrap(), 1);
        assert_eq!(note("b").insert(&conn).unwrap(), 2);
        assert_eq!(
            Note::get(&conn, &2).unwrap(),
            Some(Note {
                id: Some(2),
                text: "b".into()
            })
        );
    }

    #[test]
    fn put_updates_the_row_its_unique_columns_name() {
        let conn = conn();
        assert!(Place::TABLE.schema().contains("    UNIQUE (name, country)\n"));
        let place = |name: &str, visits| Place {
            id: None,
            name: name.into(),
            country: "RU".into(),
            visits,
        };
        assert_eq!(place("Tver", 1).put(&conn).unwrap(), 1);
        assert_eq!(place("Perm", 1).put(&conn).unwrap(), 2);
        assert_eq!(place("Tver", 5).put(&conn).unwrap(), 1);
        assert_eq!(
            Place::get(&conn, &1).unwrap(),
            Some(Place {
                id: Some(1),
                ..place("Tver", 5)
            })
        );
    }

    #[test]
    fn rows_read_columns_in_field_order() {
        let conn = conn();
        let count = conn.query_row("SELECT 'alice', 3", [], Count::from_row).unwrap();
        assert_eq!(
            count,
            Count {
                name: "alice".into(),
                count: 3
            }
        );
    }
}
