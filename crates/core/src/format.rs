use crate::Capitalized;

crate::named! {
    /// What a channel plays: a streak of regions named right, a hedge streak kept alive by points, or five-round games
    /// scored in points.
    #[derive(Default, serde::Serialize, serde::Deserialize)]
    #[serde(rename_all = "lowercase")]
    pub enum Format {
        #[default]
        Streak = "streak",
        Hedge = "hedge",
        Game = "game",
    }
}

#[cfg(feature = "sql")]
crate::sql_named!(Format);

impl Format {
    /// What one run of the format is called: `hedge streak`.
    pub fn noun(self) -> &'static str {
        match self {
            Format::Hedge => "hedge streak",
            other => other.as_str(),
        }
    }

    pub fn title(self) -> Capitalized<'static> {
        Capitalized(self.noun())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_read_back_what_they_print() {
        for format in Format::ALL {
            assert_eq!(format.to_string().parse(), Ok(format));
        }
        assert_eq!(" Hedge ".parse(), Ok(Format::Hedge));
        assert_eq!("games".parse::<Format>(), Err(()));
        assert_eq!(Format::default(), Format::Streak);
    }
}
