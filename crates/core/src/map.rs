use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;

use crate::config::{self, ConfigError, ConfigProblem};
use crate::region::normalize;
use crate::{Capitalized, Format, Mode, Points, Preset, Provider, RegionId};

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct MapId(pub String);

impl fmt::Display for MapId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(feature = "sql")]
impl rusqlite::ToSql for MapId {
    fn to_sql(&self, assign: rusqlite::types::Assign) -> rusqlite::Result<()> {
        self.0.to_sql(assign)
    }
}

#[cfg(feature = "sql")]
impl rusqlite::types::FromSql for MapId {
    fn column_result(value: rusqlite::types::ValueRef<'_>) -> rusqlite::types::FromSqlResult<Self> {
        String::column_result(value).map(MapId)
    }
}

/// A GeoGuessr map the bot plays: its id, display name, the extra names players can type, the region it covers if it
/// covers one (it then also answers to every name the preset gives that region), what its answers name and the preset
/// that lists them, the imagery its rounds are searched on when GeoGuessr gives no pano, the format a
/// channel plays when it switches to the map, the board its runs rank on, and the series it is listed under, if any.
#[derive(Clone, Debug)]
pub struct Map {
    pub id: MapId,
    pub name: String,
    pub aliases: Vec<String>,
    pub region: Option<RegionId>,
    pub provider: Provider,
    pub preset: Arc<Preset>,
    pub format: Format,
    pub threshold: Points,
    pub board: Arc<Board>,
    pub series: Option<String>,
}

/// Maps whose runs rank together on one leaderboard, by name: the name `maps.toml` gives, else the first alias (or
/// name) of its one map. Its title is its map's name, or the name capitalized when it holds several. Its backdrop is
/// its first map's picture, if that map names one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    pub name: String,
    pub title: String,
    pub format: Format,
    pub maps: Vec<MapId>,
    pub backdrop: Option<PathBuf>,
}

/// One `[[map]]` of the maps file, its preset by folder name and its backdrop by path within that folder.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Declared {
    id: MapId,
    name: String,
    #[serde(default)]
    aliases: Vec<String>,
    region: Option<String>,
    provider: Provider,
    preset: String,
    backdrop: Option<PathBuf>,
    #[serde(default)]
    format: Format,
    threshold: Option<u32>,
    board: Option<String>,
    series: Option<String>,
}

impl Declared {
    fn backdrop(&self, presets: &Path) -> Option<PathBuf> {
        self.backdrop.as_ref().map(|file| presets.join(&self.preset).join(file))
    }

    fn board(&self) -> String {
        let name = self.board.as_ref().or(self.aliases.first()).unwrap_or(&self.name);
        normalize(name)
    }
}

impl Board {
    /// Every board the maps declare, by name, their backdrops found under `presets`.
    fn gather(declared: &[Declared], presets: &Path) -> HashMap<String, Arc<Board>> {
        let mut boards = HashMap::new();
        for map in declared {
            let board = boards.entry(map.board()).or_insert_with_key(|name| Board {
                name: name.clone(),
                title: map.name.clone(),
                format: map.format,
                maps: Vec::new(),
                backdrop: map.backdrop(presets),
            });
            if board.maps.len() == 1 {
                board.title = Capitalized(&board.name).to_string();
            }
            board.maps.push(map.id.clone());
        }
        boards
            .into_iter()
            .map(|(name, board)| (name, Arc::new(board)))
            .collect()
    }
}

/// A map is the GeoGuessr map its id names.
impl PartialEq for Map {
    fn eq(&self, other: &Map) -> bool {
        self.id == other.id
    }
}

impl Eq for Map {}

impl Map {
    /// Every name the map answers to, display name first.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        [self.name.as_str()]
            .into_iter()
            .chain(self.aliases.iter().map(String::as_str))
    }

    /// Maps that cover one region can't be played as a streak, since there's only one answer.
    pub fn plays(&self, format: Format) -> bool {
        format != Format::Streak || self.region.is_none()
    }

    pub fn answers_to(&self, text: &str) -> bool {
        let normalized = normalize(text);
        self.names().any(|name| normalize(name) == normalized)
            || self
                .region
                .is_some_and(|region| self.preset.regions().resolve(text) == Some(region))
    }
}

/// The maps the bot plays, in listing order, the one a fresh channel starts on, and the boards they rank on.
#[derive(Clone, Debug)]
pub struct Maps {
    list: Vec<Map>,
    default: usize,
    boards: HashMap<String, Arc<Board>>,
}

/// The maps file: `default` names the starting map, each `[[map]]` declares one map.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MapsFile {
    default: String,
    map: Vec<Declared>,
}

impl Maps {
    /// The maps `file` declares, each with its preset loaded from its folder under `presets`.
    pub fn load(file: &Path, presets: &Path) -> Result<Maps, ConfigError> {
        let MapsFile { default, map } =
            toml::from_str(&config::read(file)?).map_err(|error| ConfigProblem::from(error).at(file))?;
        let mut loaded: HashMap<String, Arc<Preset>> = HashMap::new();
        if let Some(missing) = map
            .iter()
            .filter_map(|map| map.backdrop(presets))
            .find(|file| !file.is_file())
        {
            return Err(ConfigProblem::MissingBackdrop(missing).at(file));
        }
        let boards = Board::gather(&map, presets);
        let mut list = Vec::with_capacity(map.len());
        for declared in map {
            let board = Arc::clone(&boards[&declared.board()]);
            let preset = match loaded.get(&declared.preset) {
                Some(preset) => Arc::clone(preset),
                None => {
                    let dir = presets.join(&declared.preset);
                    if !dir.is_dir() {
                        return Err(ConfigProblem::UnknownPreset(declared.preset).at(file));
                    }
                    let preset = Arc::new(Preset::load(&dir)?);
                    loaded.insert(declared.preset, Arc::clone(&preset));
                    preset
                }
            };
            let region = match &declared.region {
                Some(id) => Some(
                    preset
                        .regions()
                        .by_id(id)
                        .ok_or_else(|| ConfigProblem::UnknownRegion(id.clone(), preset.name.clone()).at(file))?,
                ),
                None => None,
            };
            list.push(Map {
                id: declared.id,
                name: declared.name,
                aliases: declared.aliases,
                region,
                provider: declared.provider,
                preset,
                format: declared.format,
                threshold: Points(declared.threshold.unwrap_or(20_000)),
                board,
                series: declared.series,
            });
        }
        Maps::new(list, default, boards).map_err(|problem| problem.at(file))
    }

    fn new(list: Vec<Map>, default: String, boards: HashMap<String, Arc<Board>>) -> Result<Maps, ConfigProblem> {
        if let Some(map) = list.iter().find(|map| !map.plays(map.format)) {
            return Err(ConfigProblem::OneRegion(map.name.clone()));
        }
        let mut seen = HashSet::new();
        let names = list
            .iter()
            .flat_map(|map| [map.id.0.as_str()].into_iter().chain(map.names()));
        let names: Vec<String> = names.map(normalize).collect();
        if let Some(twice) = names.iter().find(|name| !seen.insert(*name)) {
            return Err(ConfigProblem::TwoMaps(twice.clone()));
        }
        for (covering, other) in list.iter().flat_map(|a| list.iter().map(move |b| (a, b))) {
            let shared = covering.region.is_some() && other.region == covering.region && other.id != covering.id;
            let claimed = (other.id != covering.id)
                .then(|| other.names().find(|name| covering.answers_to(name)))
                .flatten();
            match (shared, claimed) {
                (true, _) => return Err(ConfigProblem::TwoMaps(other.name.clone())),
                (false, Some(name)) => return Err(ConfigProblem::TwoMaps(normalize(name))),
                (false, None) => {}
            }
        }
        let reserved = |name: &String| match (name.parse::<Mode>(), name.parse::<Format>()) {
            (Ok(_), _) => Some(ConfigProblem::Reserved(name.clone(), "mode")),
            (_, Ok(_)) => Some(ConfigProblem::Reserved(name.clone(), "format")),
            _ => None,
        };
        if let Some(problem) = names.iter().find_map(reserved) {
            return Err(problem);
        }
        for map in list.iter().filter(|map| map.board.maps.first() == Some(&map.id)) {
            let board = &map.board;
            if let Some(problem) = reserved(&board.name) {
                return Err(problem);
            }
            let named = list.iter().find(|map| map.answers_to(&board.name));
            if named.is_some_and(|map| !Arc::ptr_eq(&map.board, board)) {
                return Err(ConfigProblem::BoardName(board.name.clone()));
            }
        }
        let default = list
            .iter()
            .position(|map| map.answers_to(&default))
            .ok_or(ConfigProblem::UnknownDefault(default))?;
        Ok(Maps { list, default, boards })
    }

    pub fn default_map(&self) -> &Map {
        &self.list[self.default]
    }

    pub fn get(&self, id: &MapId) -> Option<&Map> {
        self.list.iter().find(|map| &map.id == id)
    }

    /// The map a stored id names, or the default when config no longer has it.
    pub fn resolve(&self, id: &MapId) -> &Map {
        self.get(id).unwrap_or_else(|| self.default_map())
    }

    pub fn find(&self, text: &str) -> Option<&Map> {
        self.list.iter().find(|map| map.answers_to(text))
    }

    /// The board `text` names, or the board of the map it names.
    pub fn board(&self, text: &str) -> Option<&Arc<Board>> {
        let name = normalize(text);
        self.boards.get(&name).or_else(|| self.find(text).map(|map| &map.board))
    }

    pub fn iter(&self) -> impl Iterator<Item = &Map> {
        self.list.iter()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    const TWO: &str = r#"
        default = "second"

        [[map]]
        id = "aaa"
        name = "First Map"
        aliases = ["first", "one"]
        provider = "google"
        preset = "russia"

        [[map]]
        id = "bbb"
        name = "Second Map"
        aliases = ["second"]
        provider = "yandex"
        preset = "russia"
        format = "hedge"
    "#;

    fn repo(path: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(path)
    }

    fn parse(text: &str) -> Result<Maps, ConfigError> {
        static FILES: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "streakbot-maps-{}-{}.toml",
            std::process::id(),
            FILES.fetch_add(1, Ordering::Relaxed)
        );
        let file = std::env::temp_dir().join(name);
        std::fs::write(&file, text).unwrap();
        let maps = Maps::load(&file, &repo("presets"));
        std::fs::remove_file(file).unwrap();
        maps
    }

    #[test]
    fn reads_maps_in_order_with_their_provider_preset_and_default() {
        let maps = parse(TWO).unwrap();
        let names: Vec<&str> = maps.iter().map(|map| map.name.as_str()).collect();
        assert_eq!(names, ["First Map", "Second Map"]);
        assert_eq!(maps.default_map().id, MapId("bbb".into()));
        assert_eq!(maps.find(" ONE ").unwrap().provider, Provider::Google);
        assert_eq!(maps.find("second map").unwrap().provider, Provider::Yandex);
        assert_eq!(maps.find("second").unwrap().format, Format::Hedge);
        assert_eq!(maps.find("first").unwrap().format, Format::Streak);
        assert_eq!(maps.resolve(&MapId("gone".into())).name, "Second Map");
        let [first, second] = [&maps.list[0].preset, &maps.list[1].preset];
        assert!(Arc::ptr_eq(first, second) && first.name == "russia");
    }

    #[test]
    fn a_map_covering_a_region_answers_to_its_names_and_claims_them() {
        let covering = TWO.replace("format = \"hedge\"", "format = \"hedge\"\n        region = \"RU-TUL\"");
        let maps = parse(&covering).unwrap();
        let tula = maps.find("Tula Oblast").unwrap();
        assert_eq!(tula.name, "Second Map");
        assert!(tula.plays(Format::Hedge) && tula.plays(Format::Game) && !tula.plays(Format::Streak));
        assert!(maps.find("first").unwrap().plays(Format::Streak));
        let problem = |text: &str| parse(text).unwrap_err().problem.to_string();
        assert_eq!(
            problem(&covering.replace("\"one\"", "\"tula\"")),
            r#""tula" is used by two maps"#
        );
        assert_eq!(
            problem(&covering.replace("region = \"RU-TUL\"", "region = \"RU-XX\"")),
            r#"the russia preset has no region "RU-XX""#
        );
        assert_eq!(
            problem(&covering.replace("format = \"hedge\"", "format = \"streak\"")),
            r#""Second Map" only covers one region, so it can't be played as a streak"#
        );
        assert_eq!(
            problem(&covering.replace("format = \"hedge\"\n", "")),
            r#""Second Map" only covers one region, so it can't be played as a streak"#
        );
    }

    #[test]
    fn refuses_what_it_cannot_play() {
        let problem = |text: &str| parse(text).unwrap_err().problem.to_string();
        assert!(problem(&TWO.replace("\"yandex\"", "\"bing\"")).contains("unknown variant `bing`"));
        assert!(
            problem(&TWO.replace("\"one\"", "\"one\", \"NM\""))
                .contains(r#""nm" is a mode, so a map can't use it as a name"#)
        );
        assert_eq!(
            problem(&TWO.replace("\"one\"", "\"Game\"")),
            r#""game" is a format, so a map can't use it as a name"#
        );
        assert!(problem(&TWO.replace("\"hedge\"", "\"bet\"")).contains("unknown variant `bet`"));
        assert_eq!(
            problem(&TWO.replace("\"one\"", "\"Second\"")),
            r#""second" is used by two maps"#
        );
        assert_eq!(
            problem(&TWO.replace("\"bbb\"", "\"aaa\"")),
            r#""aaa" is used by two maps"#
        );
        assert_eq!(
            problem(&TWO.replace("default = \"second\"", "default = \"third\"")),
            r#"the default map "third" doesn't exist"#
        );
        assert_eq!(
            problem(&TWO.replacen("\"russia\"", "\"narnia\"", 1)),
            r#"no preset named "narnia""#
        );
        assert!(problem(&TWO.replace("provider = \"google\"", "")).contains("missing field `provider`"));
    }

    #[test]
    fn maps_rank_on_the_board_they_name_or_their_own() {
        let shared = TWO.replace("preset = \"russia\"\n", "preset = \"russia\"\nboard = \"both\"\n");
        let maps = parse(&shared).unwrap();
        let both = maps.board("Both").unwrap();
        assert_eq!(both.maps, [MapId("aaa".into()), MapId("bbb".into())]);
        assert_eq!(both.title, "Both");
        assert!(Arc::ptr_eq(both, maps.board("one").unwrap()));
        let maps = parse(TWO).unwrap();
        let first = maps.board("first map").unwrap();
        assert_eq!((first.name.as_str(), first.title.as_str()), ("first", "First Map"));
        assert_eq!(maps.board("second").unwrap().maps, [MapId("bbb".into())]);
        assert!(maps.board("third").is_none());
    }

    #[test]
    fn a_board_cannot_take_another_maps_name() {
        let problem = |text: &str| parse(text).unwrap_err().problem.to_string();
        let stolen = TWO.replacen(
            "preset = \"russia\"\n",
            "preset = \"russia\"\nboard = \"Second Map\"\n",
            1,
        );
        assert_eq!(
            problem(&stolen),
            r#"the board "second map" has the same name as a map on another board"#
        );
        let reserved = TWO.replacen("preset = \"russia\"\n", "preset = \"russia\"\nboard = \"hedge\"\n", 1);
        assert_eq!(
            problem(&reserved),
            r#""hedge" is a format, so a map can't use it as a name"#
        );
    }

    #[test]
    fn the_shipped_maps_load() {
        let maps = Maps::load(&repo("maps.toml"), &repo("presets")).unwrap();
        assert_eq!(maps.default_map().name, "An Arbitrary Russia");
        assert_eq!(maps.find("yandex").unwrap().provider, Provider::Yandex);
        let russia = maps.board("russia").unwrap();
        assert_eq!((russia.title.as_str(), russia.maps.len()), ("Russia", 3));
        assert!(Arc::ptr_eq(russia, &maps.find("rural").unwrap().board));
        assert_eq!(maps.board("yandex").unwrap().title, "A Yandex Russia");
        let extensive: Vec<&Map> = maps
            .iter()
            .filter(|map| map.series.as_deref() == Some("extensive"))
            .collect();
        assert_eq!(extensive.len(), 82);
        assert!(
            extensive
                .iter()
                .all(|map| (map.format, map.threshold) == (Format::Game, Points(10_000)))
        );
        assert_eq!(maps.find("aar").unwrap().threshold, Points(16_000));
        let named = |text: &str| maps.find(text).unwrap().name.as_str();
        assert_eq!(named("tula"), "An Extensive Tula");
        assert_eq!(named("Moscow"), "An Extensive Moscow City");
        assert_eq!(named("moscow oblast"), "An Extensive Moscow");
        assert_eq!(named("altai krai"), "An Extensive Altai");
        assert_eq!(named("altai republic"), "An Extensive Gorno-Altai");
        assert_eq!(named("tul"), "An Extensive Tula");
        assert_eq!(named("kuban"), "An Extensive Krasnodar");
        assert_eq!(named("stalingrad"), "An Extensive Volgograd");
        assert_eq!(maps.find("tula").unwrap().board.title, "An Extensive Tula");
        let backdrop = |text: &str| {
            maps.board(text)
                .unwrap()
                .backdrop
                .as_ref()
                .map(|file| file.file_name().unwrap().to_owned())
        };
        assert_eq!(backdrop("russia"), Some("russia.jpg".into()));
        assert_eq!(backdrop("yandex"), Some("russia.jpg".into()));
        assert_eq!(backdrop("tula"), Some("tula.jpg".into()));
        assert_eq!(backdrop("moscow"), Some("moscow_city.jpg".into()));
        assert_eq!(backdrop("nenets"), None);
        assert!(
            maps.iter()
                .all(|map| map.board.backdrop.as_ref().is_none_or(|file| file.is_file()))
        );
    }

    #[test]
    fn a_board_takes_its_first_maps_backdrop_and_refuses_a_missing_one() {
        let shared = TWO
            .replace("preset = \"russia\"\n", "preset = \"russia\"\nboard = \"both\"\n")
            .replacen(
                "board = \"both\"\n",
                "board = \"both\"\nbackdrop = \"backdrops/tula.jpg\"\n",
                1,
            );
        let maps = parse(&shared).unwrap();
        let backdrop = maps.board("both").unwrap().backdrop.clone().unwrap();
        assert!(backdrop.ends_with("russia/backdrops/tula.jpg") && backdrop.is_file());
        let problem = parse(&shared.replace("tula.jpg", "atlantis.jpg"))
            .unwrap_err()
            .problem
            .to_string();
        assert!(problem.starts_with("backdrop not found: ") && problem.ends_with("atlantis.jpg"));
    }
}
