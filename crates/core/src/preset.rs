use std::fmt::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{RwLock, RwLockReadGuard};

use serde::Deserialize;

use crate::config::{self, ConfigError, ConfigProblem};
use crate::{AliasError, Level, Regions};

/// The answers a family of maps shares and how the bot talks about them, read from a folder: `places.json` lists its
/// regions, `preset.toml` the level they are at and the wording. Aliases added while the bot runs are written back to
/// `places.json`.
#[derive(Debug)]
pub struct Preset {
    pub name: String,
    pub level: Level,
    pub wording: Wording,
    places: PathBuf,
    regions: RwLock<Regions>,
}

/// A preset's `preset.toml`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Declared {
    level: Level,
    wording: Wording,
}

/// What players read: the help title, the `!map` link, the `!regions` title, and what one answer is called.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wording {
    pub title: String,
    pub link: Option<String>,
    pub listing: String,
    pub noun: Noun,
}

/// What players call one answer and several: `subdivision`, `subdivisions`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Noun {
    pub one: String,
    pub many: String,
}

/// Text printed with each word's first letter in upper case, for titles: `Hedge Streak`.
pub struct Capitalized<'a>(pub &'a str);

impl fmt::Display for Capitalized<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut starts = true;
        for c in self.0.chars() {
            match starts {
                true => write!(f, "{}", c.to_uppercase())?,
                false => f.write_char(c)?,
            }
            starts = c.is_whitespace();
        }
        Ok(())
    }
}

impl Preset {
    pub fn load(dir: &Path) -> Result<Preset, ConfigError> {
        let declared = dir.join("preset.toml");
        let places = dir.join("places.json");
        let Declared { level, wording } =
            toml::from_str(&config::read(&declared)?).map_err(|error| ConfigProblem::from(error).at(&declared))?;
        let mut regions = Regions::parse(&config::read(&places)?).map_err(|problem| problem.at(&places))?;
        let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        regions.preset.clone_from(&name);
        Ok(Preset {
            name,
            level,
            wording,
            places,
            regions: RwLock::new(regions),
        })
    }

    pub fn regions(&self) -> RwLockReadGuard<'_, Regions> {
        self.regions.read().expect("regions lock")
    }

    /// Gives the region `place` names another name, and saves the preset's places with it.
    pub fn add_alias(&self, place: &str, alias: &str) -> Result<(), AliasError> {
        let mut regions = self.regions.write().expect("regions lock");
        let id = regions.resolve(place).ok_or(AliasError::Unknown)?;
        regions.add_alias(id, alias)?;
        let staged = self.places.with_extension("json.tmp");
        std::fs::write(&staged, regions.to_json())?;
        Ok(std::fs::rename(staged, &self.places)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn added_aliases_are_saved_to_the_preset_folder() {
        let dir = std::env::temp_dir().join(format!("streakbot-preset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("places.json"), r#"[{"id": "RU-MOW", "name": "Moscow"}]"#).unwrap();
        let declared = "level = \"subdivision\"\n[wording]\ntitle = \"T\"\nlisting = \"L\"\nnoun = { one = \"city\", many = \"cities\" }";
        std::fs::write(dir.join("preset.toml"), declared).unwrap();
        let preset = Preset::load(&dir).unwrap();
        preset.add_alias("moscow", "Msk").unwrap();
        assert!(matches!(preset.add_alias("narnia", "x"), Err(AliasError::Unknown)));
        let again = Preset::load(&dir).unwrap();
        assert_eq!(again.regions().resolve("msk"), again.regions().resolve("Moscow"));
        assert!(again.regions().resolve("msk").is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_shipped_presets_load() {
        let presets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let russia = Preset::load(&presets.join("russia")).unwrap();
        assert_eq!(
            (russia.name.as_str(), russia.regions().preset.as_str()),
            ("russia", "russia")
        );
        assert_eq!(russia.level, Level::Subdivision);
        assert_eq!(russia.wording.noun.many, "subdivisions");
        assert_eq!(Capitalized(&russia.wording.noun.many).to_string(), "Subdivisions");
        assert_eq!(Capitalized("hedge streak").to_string(), "Hedge Streak");
        let groups: Vec<String> = russia
            .regions()
            .groups()
            .iter()
            .map(|(group, names)| format!("{} {}", group.unwrap_or_default(), names.len()))
            .collect();
        assert_eq!(
            groups,
            [
                "Republics 21",
                "Krais 9",
                "Oblasts 46",
                "Autonomous Okrugs 4",
                "Federal Cities 2",
                "Autonomous Oblast 1"
            ]
        );
    }

    #[test]
    fn the_countries_preset_answers_to_iso_codes_and_common_names() {
        let countries = Preset::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets/countries")).unwrap();
        let regions = countries.regions();
        let russia = regions.by_iso("RU").unwrap();
        assert_eq!(regions[russia].id, "RU");
        assert_eq!(regions[russia].name, "Russia");
        for name in ["rus", "ru", "Russian Federation"] {
            assert_eq!(regions.resolve(name), Some(russia), "{name}");
        }
        assert_eq!(regions.resolve("south korea"), regions.by_iso("KR"));
        assert_eq!(regions.iter().count(), 249);
        assert_eq!(countries.wording.link, None);
        assert_eq!(countries.level, Level::Country);
    }
}
