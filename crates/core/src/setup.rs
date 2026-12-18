use crate::{Format, Map, Maps, Mode};

/// What a channel plays: a map, in a mode, as a format.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    pub map: Map,
    pub mode: Mode,
    pub format: Format,
}

/// What a player's words choose, to play or to look at: any of a map, a mode and a format.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    pub map: Option<Map>,
    pub mode: Option<Mode>,
    pub format: Option<Format>,
}

/// A word that was to name a map, a mode or a format and names none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("Nothing is called `{0}`. `!play` lists the maps.")]
pub struct Unread<'t>(pub &'t str);

impl Choice {
    /// Reads a player's words in any order: each is a map (the longest run of words naming one), a mode or a format,
    /// and `map:`, `mode:` or `format:` before a word forces the reading, refusing a word that then names none. The
    /// first of each wins. Returns the choice with the words that name nothing, in order.
    pub fn read<'t>(
        words: impl IntoIterator<Item = &'t str>,
        maps: &Maps,
    ) -> Result<(Choice, Vec<&'t str>), Unread<'t>> {
        let words: Vec<&str> = words.into_iter().collect();
        let mut choice = Choice::default();
        let mut rest = Vec::new();
        let mut at = 0;
        while let Some(&word) = words.get(at) {
            let after = &words[at + 1..];
            at += 1;
            let (key, named) = match word.split_once(':') {
                Some((key, named)) => (key.to_lowercase(), named),
                None => (String::new(), word),
            };
            match key.as_str() {
                "map" => {
                    let (map, more) = longest(maps, named, after).ok_or(Unread(word))?;
                    choice.map.get_or_insert_with(|| map.clone());
                    at += more;
                }
                "mode" => {
                    choice.mode.get_or_insert(named.parse().map_err(|()| Unread(word))?);
                }
                "format" => {
                    choice.format.get_or_insert(named.parse().map_err(|()| Unread(word))?);
                }
                _ => match (longest(maps, word, after), word.parse::<Mode>(), word.parse::<Format>()) {
                    (Some((map, more)), _, _) => {
                        choice.map.get_or_insert_with(|| map.clone());
                        at += more;
                    }
                    (None, Ok(mode), _) => {
                        choice.mode.get_or_insert(mode);
                    }
                    (None, _, Ok(format)) => {
                        choice.format.get_or_insert(format);
                    }
                    (None, Err(()), Err(())) => rest.push(word),
                },
            }
        }
        Ok((choice, rest))
    }

    /// Reads words that must all name something.
    pub fn exactly<'t>(words: impl IntoIterator<Item = &'t str>, maps: &Maps) -> Result<Choice, Unread<'t>> {
        let (choice, rest) = Choice::read(words, maps)?;
        rest.first().map_or(Ok(choice), |word| Err(Unread(word)))
    }
}

/// The map named by `first` and the most of the words after it, with how many of those it took.
fn longest<'m>(maps: &'m Maps, first: &str, after: &[&str]) -> Option<(&'m Map, usize)> {
    (0..=after.len()).rev().find_map(|more| {
        let name = [first]
            .into_iter()
            .chain(after[..more].iter().copied())
            .collect::<Vec<_>>()
            .join(" ");
        maps.find(&name).map(|map| (map, more))
    })
}

impl Setup {
    /// The setup with `choice` applied. A new map brings its own format unless the choice names one.
    pub fn switched(&self, choice: Choice) -> Setup {
        let brought = choice.map.as_ref().map(|map| map.format);
        Setup {
            format: choice.format.or(brought).unwrap_or(self.format),
            mode: choice.mode.unwrap_or(self.mode),
            map: choice.map.unwrap_or_else(|| self.map.clone()),
        }
    }

    /// Whether a channel can play it: a map covering one region has no streak.
    pub fn playable(&self) -> bool {
        self.map.plays(self.format)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn maps() -> Maps {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        Maps::load(&repo.join("maps.toml"), &repo.join("presets")).unwrap()
    }

    fn exactly<'t>(text: &'t str, maps: &Maps) -> Result<Choice, Unread<'t>> {
        Choice::exactly(text.split_whitespace(), maps)
    }

    fn named(maps: &Maps, text: &str) -> Option<String> {
        exactly(text, maps).unwrap().map.map(|map| map.name)
    }

    #[test]
    fn each_word_reads_as_a_map_a_mode_or_a_format() {
        let maps = maps();
        let read = |text| exactly(text, &maps).unwrap();
        assert_eq!(named(&maps, "abr").as_deref(), Some("A Balanced Russia"));
        assert_eq!(read("tula").map.unwrap().name, "An Extensive Tula");
        assert_eq!(read("NM").mode, Some(Mode::Nm));
        assert_eq!(read("hedge").format, Some(Format::Hedge));
        assert_eq!(read(""), Choice::default());
    }

    #[test]
    fn a_prefix_forces_the_reading() {
        let maps = maps();
        let read = |text| exactly(text, &maps);
        assert_eq!(
            read("MAP:abr mode:nmpz format:game").unwrap(),
            Choice {
                map: maps.find("abr").cloned(),
                mode: Some(Mode::Nmpz),
                format: Some(Format::Game),
            }
        );
        assert_eq!(read("mode:abr"), Err(Unread("mode:abr")));
        assert_eq!(read("map:nm"), Err(Unread("map:nm")));
        assert_eq!(read("format:nm"), Err(Unread("format:nm")));
        assert_eq!(read("kind:nm"), Err(Unread("kind:nm")));
        assert_eq!(
            named(&maps, "map:moscow oblast").as_deref(),
            Some("An Extensive Moscow")
        );
    }

    #[test]
    fn a_map_takes_the_longest_run_of_words_naming_one() {
        let maps = maps();
        assert_eq!(named(&maps, "moscow").as_deref(), Some("An Extensive Moscow City"));
        assert_eq!(named(&maps, "moscow oblast").as_deref(), Some("An Extensive Moscow"));
        assert_eq!(named(&maps, "Balanced Russia").as_deref(), Some("A Balanced Russia"));
    }

    #[test]
    fn words_come_in_any_order() {
        let maps = maps();
        let expected = Choice {
            map: maps.find("aar").cloned(),
            mode: Some(Mode::Nm),
            format: Some(Format::Hedge),
        };
        for text in [
            "arbitrary russia nm hedge",
            "nm hedge arbitrary russia",
            "hedge arbitrary russia NM",
        ] {
            assert_eq!(exactly(text, &maps).unwrap(), expected, "{text}");
        }
    }

    #[test]
    fn words_that_name_nothing_are_handed_back_in_order_and_the_first_of_each_wins() {
        let maps = maps();
        let (choice, rest) = Choice::read(
            "solo MAP:AAR 30 mode:nm yandex NMPZ 2025-12-01".split_whitespace(),
            &maps,
        )
        .unwrap();
        assert_eq!(choice.map.unwrap().name, "An Arbitrary Russia");
        assert_eq!((choice.mode, choice.format), (Some(Mode::Nm), None));
        assert_eq!(rest, ["solo", "30", "2025-12-01"]);
        let (quoted, _) = Choice::read(["map:balanced russia"], &maps).unwrap();
        assert_eq!(quoted.map.unwrap().name, "A Balanced Russia");
        let unread = Choice::read(["mode:Moving"], &maps).unwrap_err();
        assert_eq!(
            unread.to_string(),
            "Nothing is called `mode:Moving`. `!play` lists the maps."
        );
    }

    #[test]
    fn a_word_nothing_reads_is_named() {
        let maps = maps();
        assert_eq!(exactly("abr atlantis nm", &maps), Err(Unread("atlantis")));
        assert_eq!(exactly("balanced russia nmz", &maps), Err(Unread("nmz")));
    }

    #[test]
    fn a_map_brings_its_format_unless_one_is_named() {
        let maps = maps();
        let setup = Setup {
            map: maps.find("aar").unwrap().clone(),
            mode: Mode::Nmpz,
            format: Format::Hedge,
        };
        let switched = |text| setup.switched(exactly(text, &maps).unwrap());
        assert_eq!(switched("tula").format, Format::Game);
        assert_eq!(switched("abr").format, Format::Streak);
        assert_eq!(switched("tula hedge").format, Format::Hedge);
        assert_eq!(
            switched("nm"),
            Setup {
                mode: Mode::Nm,
                ..setup.clone()
            }
        );
        assert_eq!(switched(""), setup);
        assert!(!switched("tula streak").playable());
        assert!(switched("tula").playable());
    }
}
