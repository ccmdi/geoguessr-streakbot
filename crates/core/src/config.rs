use std::path::{Path, PathBuf};

/// A config file that failed to load, and why.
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
    #[error("{0:?} is used by two maps")]
    TwoMaps(String),
    #[error("{0:?} is a {1}, so a map can't use it as a name")]
    Reserved(String, &'static str),
    #[error("the board {0:?} has the same name as a map on another board")]
    BoardName(String),
    #[error("{0:?} is used by two regions")]
    TwoRegions(String),
    #[error("the {1} preset has no region {0:?}")]
    UnknownRegion(String, String),
    #[error("no preset named {0:?}")]
    UnknownPreset(String),
    #[error("the default map {0:?} doesn't exist")]
    UnknownDefault(String),
    #[error("{0:?} only covers one region, so it can't be played as a streak")]
    OneRegion(String),
    #[error("backdrop not found: {}", .0.display())]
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

pub(crate) fn read(file: &Path) -> Result<String, ConfigError> {
    std::fs::read_to_string(file).map_err(|error| ConfigProblem::from(error).at(file))
}
