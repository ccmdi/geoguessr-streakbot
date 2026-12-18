use std::path::{Path, PathBuf};

/// Why the bot's config could not be loaded, and the file it was reading.
#[derive(Debug, thiserror::Error)]
#[error("{}: {problem}", file.display())]
pub struct ConfigError {
    pub file: PathBuf,
    pub problem: ConfigProblem,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigProblem {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Toml(#[from] toml::de::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0:?} names two maps")]
    TwoMaps(String),
    #[error("{0:?} is a {1}, so it cannot name a map")]
    Reserved(String, &'static str),
    #[error("the board {0:?} is named after a map on another board")]
    BoardName(String),
    #[error("{0:?} names two regions")]
    TwoRegions(String),
    #[error("the {1} preset has no region {0:?}")]
    UnknownRegion(String, String),
    #[error("no preset is called {0:?}")]
    UnknownPreset(String),
    #[error("the default map {0:?} is not listed")]
    UnknownDefault(String),
    #[error("{0:?} covers one region, so it cannot be played as a streak")]
    OneRegion(String),
    #[error("no backdrop at {}", .0.display())]
    MissingBackdrop(PathBuf),
}

impl ConfigProblem {
    pub fn at(self, file: &Path) -> ConfigError {
        ConfigError {
            file: file.to_owned(),
            problem: self,
        }
    }
}

/// The text of `file`, or why it could not be read.
pub(crate) fn read(file: &Path) -> Result<String, ConfigError> {
    std::fs::read_to_string(file).map_err(|error| ConfigProblem::from(error).at(file))
}
