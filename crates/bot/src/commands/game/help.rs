use poise::serenity_prelude::CreateEmbed;
use streakbot_core::{Format, Map, Maps, Preset};
use streakbot_macros::command;

use crate::data::{Context, Error, game};
use crate::reply::{Color, say};

#[command(alias(h))]
pub async fn help(ctx: Context<'_>) -> Result<(), Error> {
    let game = game(ctx)?;
    let (preset, playing) = (game.preset().await, game.playing().await);
    say!(ctx, embed(&preset, &ctx.data().maps, playing.format));
    Ok(())
}

/// The commands a player reaches for, grouped and commonest first, in the preset's words and the channel's format.
fn embed(preset: &Preset, maps: &Maps, format: Format) -> CreateEmbed {
    let (one, many) = (&preset.wording.noun.one, &preset.wording.noun.many);
    let example = maps
        .iter()
        .filter(|map| map.series.is_none())
        .find_map(word)
        .unwrap_or("map");
    let guess = match format {
        Format::Streak => format!("`!g <{one}>` - Guess the round\n`!g lat, lng` - Go for the 5k"),
        Format::Hedge | Format::Game => "`!g lat, lng` - Guess the spot".to_owned(),
    };
    let play = format!(
        "{guess}
`!skip` - Skip the round
`!pic` - Post the picture again
`!play <map> <nm|nmpz> <streak|hedge|game>` - Change any of them, or list maps"
    );
    let link = match preset.wording.link {
        Some(_) => "\n`!map` - Link to the map",
        None => "",
    };
    let look = format!(
        "`!s` - The current run
`!c` - Compass
`!p` - Who's playing
`!a <{one}>` - Every name for a {one}
`!regions` - All {many}{link}"
    );
    let stats = format!(
        "`!stats` - Your stats (`!stats global` for everyone)
`!lb` - Leaderboard (`!lb solo`, `!lb game`, `!lb <map>`)
`!stats chart` - Your accuracy over time (`!stats chart 30` for 30 days)
`!stats subdivisions` - Your best and worst {many}
`!best` - The {many} you lead (`!best g` for every leader)
`!all` - Your accuracy in every {one}
`!5k` - Your 5Ks"
    );
    let filters = format!(
        "`{example}` or `map:{example}` - One map
`nm`, `nmpz` or `mode:nm` - One mode (without one, NM is left out)
`solo` or `assisted` - Only solo or only team runs
`all` - Every run, not just each team's best"
    );
    let admin = format!(
        "`!start` - Start over, ending the run
`!fix` - Unstick the game, keeping the run
`!setstreak <n>` - Set the streak (never ranked)
`!addalias <{one}> <name>` - Add a name for a {one}"
    );
    Color::Blue
        .embed()
        .title(&preset.wording.title)
        .field("Play", play, false)
        .field("Look", look, false)
        .field("Stats", stats, false)
        .field("Filters", filters, false)
        .field("Admin", admin, false)
}

/// A single word a stats filter can name the map by: its first such alias, else its name if that is one word.
fn word(map: &Map) -> Option<&str> {
    map.aliases
        .iter()
        .chain([&map.name])
        .map(String::as_str)
        .find(|name| !name.contains(char::is_whitespace))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::maps;

    fn fields(preset: &Preset, format: Format) -> Vec<(String, String)> {
        let json = serde_json::to_value(embed(preset, &maps(), format)).unwrap();
        let text = |field: &serde_json::Value, key: &str| field[key].as_str().unwrap().to_owned();
        json["fields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|field| (text(field, "name"), text(field, "value")))
            .collect()
    }

    #[test]
    fn help_groups_short_lines_in_the_preset_words() {
        let maps = maps();
        let preset = &maps.default_map().preset;
        let json = serde_json::to_value(embed(preset, &maps, Format::Streak)).unwrap();
        assert_eq!(json["title"], "Russia Streaks");
        let fields = fields(preset, Format::Streak);
        let names: Vec<&str> = fields.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["Play", "Look", "Stats", "Filters", "Admin"]);
        assert!(
            fields[0]
                .1
                .starts_with("`!g <subdivision>` - Guess the round\n`!g lat, lng` - Go for the 5k\n")
        );
        assert!(
            fields[1]
                .1
                .ends_with("`!regions` - All subdivisions\n`!map` - Link to the map")
        );
        assert!(fields[2].1.ends_with("`!5k` - Your 5Ks"));
        assert!(fields[3].1.starts_with("`abr` or `map:abr` - One map\n"));
        let lines: Vec<&str> = fields.iter().flat_map(|(_, value)| value.lines()).collect();
        assert!(lines.len() <= 30);
        assert!(lines.iter().all(|line| line.chars().count() <= 80), "a line runs long");
    }

    #[test]
    fn a_point_format_asks_for_spots_only() {
        let maps = maps();
        let preset = &maps.default_map().preset;
        for format in [Format::Hedge, Format::Game] {
            assert!(
                fields(preset, format)[0]
                    .1
                    .starts_with("`!g lat, lng` - Guess the spot\n`!skip`")
            );
        }
    }

    #[test]
    fn help_leaves_out_the_map_link_a_preset_does_not_have() {
        let presets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let preset = Preset::load(&presets.join("countries")).unwrap();
        let look = &fields(&preset, Format::Streak)[1].1;
        assert!(look.ends_with("`!regions` - All countries"));
    }
}
