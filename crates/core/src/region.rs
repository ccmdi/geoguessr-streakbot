use std::collections::HashMap;
use std::ops::Index;

use serde::{Deserialize, Serialize};

use crate::ConfigProblem;

/// A region's place in its preset's list, valid for as long as the preset is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegionId(u16);

/// One answer a preset offers: the stable id every round stores, the name players see, the other names they may
/// type, the ISO and Wikidata ids the geocoder matches, and the group `!regions` lists it under.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iso: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wikidata: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

impl Region {
    /// Every name the region answers to, display name first.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        [self.name.as_str()]
            .into_iter()
            .chain(self.aliases.iter().map(String::as_str))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AliasError {
    #[error("alias is empty")]
    Empty,
    #[error("alias is already used by {0:?}")]
    Taken(RegionId),
    #[error("unknown region")]
    Unknown,
    #[error("failed to save the alias: {0}")]
    Unsaved(#[from] std::io::Error),
}

/// A preset's regions, every name, stable id, ISO code and Wikidata id resolved to one, in file order, and the name
/// of the preset, which a stable id is only an id within.
#[derive(Clone, Debug, Default)]
pub struct Regions {
    pub preset: String,
    list: Vec<Region>,
    by_id: HashMap<String, RegionId>,
    by_name: HashMap<String, RegionId>,
    by_iso: HashMap<String, RegionId>,
    by_wikidata: HashMap<String, RegionId>,
}

/// Names are trimmed and lowercased before they're compared.
pub(crate) fn normalize(text: &str) -> String {
    text.trim().to_lowercase()
}

impl Regions {
    /// Regions from their JSON list. A stable id or a name given to two regions is refused.
    pub fn parse(json: &str) -> Result<Regions, ConfigProblem> {
        let list: Vec<Region> = serde_json::from_str(json)?;
        let mut regions = Regions::default();
        for region in list {
            let id = RegionId(regions.list.len() as u16);
            if regions.by_id.insert(region.id.clone(), id).is_some() {
                return Err(ConfigProblem::TwoRegions(region.id));
            }
            for name in region.names().map(normalize) {
                if regions.by_name.insert(name.clone(), id).is_some() {
                    return Err(ConfigProblem::TwoRegions(name));
                }
            }
            regions
                .by_iso
                .extend(region.iso.as_deref().map(|iso| (normalize(iso), id)));
            regions
                .by_wikidata
                .extend(region.wikidata.clone().map(|wikidata| (wikidata, id)));
            regions.list.push(region);
        }
        Ok(regions)
    }

    pub fn resolve(&self, text: &str) -> Option<RegionId> {
        self.by_name.get(&normalize(text)).copied()
    }

    pub fn by_id(&self, id: &str) -> Option<RegionId> {
        self.by_id.get(id).copied()
    }

    /// The display name of the region a stable id names; an id the preset does not know reads as itself.
    pub fn name_of<'a>(&'a self, id: &'a str) -> &'a str {
        self.by_id(id).map_or(id, |region| &self[region].name)
    }

    pub fn by_iso(&self, code: &str) -> Option<RegionId> {
        self.by_iso.get(&normalize(code)).copied()
    }

    pub fn by_wikidata(&self, id: &str) -> Option<RegionId> {
        self.by_wikidata.get(id).copied()
    }

    pub fn iter(&self) -> impl Iterator<Item = (RegionId, &Region)> {
        self.list
            .iter()
            .enumerate()
            .map(|(index, region)| (RegionId(index as u16), region))
    }

    /// Display names by group, groups in the order the list first names them, names sorted.
    pub fn groups(&self) -> Vec<(Option<&str>, Vec<&str>)> {
        let mut groups: Vec<(Option<&str>, Vec<&str>)> = Vec::new();
        for region in &self.list {
            let group = region.group.as_deref();
            match groups.iter_mut().find(|(name, _)| *name == group) {
                Some((_, names)) => names.push(&region.name),
                None => groups.push((group, vec![&region.name])),
            }
        }
        groups.iter_mut().for_each(|(_, names)| names.sort());
        groups
    }

    pub fn add_alias(&mut self, id: RegionId, alias: &str) -> Result<(), AliasError> {
        let alias = alias.trim();
        match self.resolve(alias) {
            _ if alias.is_empty() => Err(AliasError::Empty),
            Some(owner) => Err(AliasError::Taken(owner)),
            None => {
                self.list[id.0 as usize].aliases.push(alias.to_owned());
                self.by_name.insert(normalize(alias), id);
                Ok(())
            }
        }
    }

    /// The list as JSON text, two-space indented, non-ASCII kept as is.
    pub fn to_json(&self) -> String {
        let mut json = serde_json::to_string_pretty(&self.list).unwrap_or_default();
        json.push('\n');
        json
    }
}

impl Index<RegionId> for Regions {
    type Output = Region;

    fn index(&self, id: RegionId) -> &Region {
        &self.list[id.0 as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"[
        {"id": "RU-AD", "name": "Republic of Adygea", "aliases": ["Adygea", "AD"], "iso": "RU-AD", "wikidata": "Q3734",
            "group": "Republics"},
        {"id": "RU-MOW", "name": "Moscow", "aliases": ["MOW", "Moskva"], "iso": "RU-MOW", "wikidata": "Q649",
            "group": "Federal Cities"},
        {"id": "RU-AL", "name": "Altai Republic", "group": "Republics"},
        {"id": "atlantis", "name": "Atlantis"}
    ]"#;

    #[test]
    fn resolves_every_name_case_insensitively() {
        let regions = Regions::parse(SAMPLE).unwrap();
        let adygea = regions.resolve("Republic of Adygea").unwrap();
        assert_eq!(regions.resolve("  adygea "), Some(adygea));
        assert_eq!(regions.by_id("RU-AD"), Some(adygea));
        assert_eq!(regions.by_iso("ru-ad"), Some(adygea));
        assert_eq!(regions.by_wikidata("Q3734"), Some(adygea));
        assert_eq!(regions[adygea].name, "Republic of Adygea");
        assert_eq!(regions.name_of("RU-AD"), "Republic of Adygea");
        assert_eq!(regions.name_of("RU-XX"), "RU-XX");
        assert_eq!(regions.resolve("ru-ad"), None);
        assert_eq!(regions.resolve("narnia"), None);
    }

    #[test]
    fn a_name_or_id_given_twice_is_refused() {
        let twice = |json: &str| Regions::parse(json).unwrap_err().to_string();
        assert_eq!(
            twice(r#"[{"id": "a", "name": "One", "aliases": ["x"]}, {"id": "b", "name": "Two", "aliases": [" X "]}]"#),
            r#""x" is used by two regions"#
        );
        assert_eq!(
            twice(r#"[{"id": "a", "name": "One"}, {"id": "a", "name": "Two"}]"#),
            r#""a" is used by two regions"#
        );
        assert!(twice(r#"[{"id": "a", "name": "One", "capital": "x"}]"#).contains("unknown field `capital`"));
    }

    #[test]
    fn groups_keep_file_order_and_sort_their_names() {
        let regions = Regions::parse(SAMPLE).unwrap();
        assert_eq!(
            regions.groups(),
            [
                (Some("Republics"), vec!["Altai Republic", "Republic of Adygea"]),
                (Some("Federal Cities"), vec!["Moscow"]),
                (None, vec!["Atlantis"]),
            ]
        );
    }

    #[test]
    fn add_alias_refuses_names_another_region_owns() {
        let mut regions = Regions::parse(SAMPLE).unwrap();
        let moscow = regions.resolve("moscow").unwrap();
        let adygea = regions.resolve("adygea").unwrap();
        assert!(matches!(regions.add_alias(moscow, "AD"), Err(AliasError::Taken(owner)) if owner == adygea));
        assert!(matches!(regions.add_alias(moscow, "  "), Err(AliasError::Empty)));
        assert!(regions.add_alias(moscow, "Msk").is_ok());
        assert_eq!(regions.resolve("msk"), Some(moscow));
    }

    #[test]
    fn json_round_trips_in_file_order() {
        let regions = Regions::parse(SAMPLE).unwrap();
        let again = Regions::parse(&regions.to_json()).unwrap();
        assert_eq!(regions.list, again.list);
        assert!(
            regions
                .to_json()
                .starts_with("[\n  {\n    \"id\": \"RU-AD\",\n    \"name\": \"Republic of Adygea\"")
        );
    }
}
