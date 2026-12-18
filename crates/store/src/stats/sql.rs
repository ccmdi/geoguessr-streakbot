use rusqlite::types::Value;
use rusqlite::{CachedStatement, Connection, Row};

use super::{Scope, Whose};

/// A statement under construction: `{scope}` and `{player}` holes filled by a scope and whose rows count, with every
/// named parameter they bring. Parameters the text does not mention are not bound.
pub(crate) struct Sql {
    text: String,
    params: Vec<(&'static str, Value)>,
}

impl Sql {
    pub fn new(text: &str) -> Sql {
        Sql {
            text: text.to_owned(),
            params: Vec::new(),
        }
    }

    pub fn scoped(self, scope: &Scope) -> Sql {
        self.fill("{scope}", scope.filters())
    }

    pub fn whose(self, whose: Whose, column: &str) -> Sql {
        self.fill("{player}", [whose.filter(column)])
    }

    fn fill(mut self, slot: &str, filters: impl IntoIterator<Item = Sql>) -> Sql {
        let mut clauses = Vec::new();
        for filter in filters {
            clauses.push(filter.text);
            self.params.extend(filter.params);
        }
        self.text = self.text.replace(slot, &clauses.join(" AND "));
        self
    }

    pub fn bind(mut self, name: &'static str, value: impl Into<Value>) -> Sql {
        self.params.push((name, value.into()));
        self
    }

    fn prepare<'c>(&self, conn: &'c Connection) -> rusqlite::Result<CachedStatement<'c>> {
        let mut statement = conn.prepare_cached(&self.text)?;
        for (name, value) in &self.params {
            if let Some(index) = statement.parameter_index(name)? {
                statement.raw_bind_parameter(index, value)?;
            }
        }
        Ok(statement)
    }

    pub fn rows<T: crate::Row>(&self, conn: &Connection) -> rusqlite::Result<Vec<T>> {
        self.prepare(conn)?.raw_query().mapped(T::from_row).collect()
    }

    pub fn optional<T: crate::Row>(&self, conn: &Connection) -> rusqlite::Result<Option<T>> {
        self.prepare(conn)?.raw_query().next()?.map(T::from_row).transpose()
    }

    pub fn row<T>(&self, conn: &Connection, read: impl FnOnce(&Row<'_>) -> rusqlite::Result<T>) -> rusqlite::Result<T> {
        let mut statement = self.prepare(conn)?;
        let mut rows = statement.raw_query();
        read(rows.next()?.ok_or(rusqlite::Error::QueryReturnedNoRows)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{Window, tests::maps};
    use streakbot_core::Choice;

    #[test]
    fn scope_binds_only_its_filters() {
        let sql = Sql::new("{scope}").scoped(&Scope::default());
        assert_eq!(sql.text, "r.mode != 'nm'");
        assert!(sql.params.is_empty());

        let (choice, _) = Choice::read(["map:aar", "mode:nm"], &maps()).unwrap();
        let sql = Sql::new("{scope}").scoped(&Scope::from(choice).within(Some(Window::Days(-3))));
        assert_eq!(
            sql.text,
            "r.mode = :mode AND r.map = :map AND r.at >= unixepoch('now', :since)"
        );
        assert_eq!(sql.params.len(), 3);
        assert!(sql.params.contains(&(":since", Value::Text("3 days".into()))));
    }
}
