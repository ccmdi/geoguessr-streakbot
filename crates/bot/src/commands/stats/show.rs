use std::sync::Arc;

use poise::serenity_prelude::CreateAttachment;
use streakbot_chart::Accuracy as Chart;
use streakbot_core::{Capitalized, Preset, Thousands, UserId};
use streakbot_store::stats::{
    Accuracy, Attempt, FiveK, Profile, RegionRanking, Report, Scope, Seen, Subdivisions, Whose,
};

use crate::data::Error;
use crate::reply::{Color, Message, say};

/// Discord's limit on an embed description or field value, counted in characters.
const PAGE: usize = 1024;

/// Who a stats answer is for: the player's display name, and the preset whose words it speaks.
pub(super) struct Asker {
    pub name: String,
    pub preset: Arc<Preset>,
}

impl Asker {
    /// The player's name, and what one answer and several are called.
    fn words(&self) -> (&str, &str, &str) {
        let noun = &self.preset.wording.noun;
        (&self.name, &noun.one, &noun.many)
    }
}

/// A stats report turned into the messages that answer the command for its asker.
pub(super) trait Show: Report {
    fn show(self, query: &Self::Query, asker: &Asker) -> Result<Vec<Message>, Error>;
}

fn text(text: &str) -> Result<Vec<Message>, Error> {
    Ok(vec![text.into()])
}

impl Show for Option<Profile> {
    fn show(self, (_, scope): &(Whose, Scope), asker: &Asker) -> Result<Vec<Message>, Error> {
        let Some(profile) = self else {
            return text("No stats recorded yet!");
        };
        let title = match profile.personal {
            Some(_) => format!("Stats for {}", asker.name),
            None => "Global Stats".to_owned(),
        };
        let lines = profile_lines(&profile);
        Ok(vec![say!(blue "{title}{scope}" => "{lines}").into()])
    }
}

fn profile_lines(profile: &Profile) -> String {
    let totals = profile.totals.as_ref();
    let player = profile.personal.as_ref();
    let recent = player.and_then(|p| p.recent);
    let points = profile.points.as_ref();
    let best = |team, count: i64| (count > 0).then(|| format!("**Best {team} Streak**: {count}"));
    [
        totals.map(|t| format!("**Guesses**: {}/{}", t.correct, t.guesses)),
        totals.map(|t| format!("**Accuracy**: {:.1}%", t.accuracy)),
        recent.map(|r| format!("**Last 100 Rounds**: {:.1}%", r.last)),
        recent.map(|r| format!("**Peak 100 Rounds**: {:.1}%", r.peak)),
        points
            .and_then(|p| p.average)
            .map(|average| format!("**Average Points**: {}", Thousands(average))),
        points.map(|p| format!("**5Ks**: {}", Thousands(p.perfect))),
        player.and_then(|p| best("Solo", p.best_solo)),
        player.and_then(|p| best("Assisted", p.best_assisted)),
        profile
            .average_solo
            .filter(|n| *n > 0.0)
            .map(|n| format!("**Average Solo Streak**: {n:.2}")),
        record_odds(profile),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join("\n")
}

fn record_odds(profile: &Profile) -> Option<String> {
    let totals = profile.totals.as_ref()?;
    let record = profile.personal.as_ref()?.record;
    let hit = (totals.accuracy / 100.0).powf((record + 1) as f64);
    let expected = (1.0 / hit).trunc();
    if record <= 0 || totals.accuracy <= 0.0 || hit <= 0.0 || !expected.is_finite() {
        return None;
    }
    let chances = (totals.guesses - record).max(1) as f64;
    let beaten = (1.0 - (1.0 - hit).powf(chances)) * 100.0;
    let precision = if beaten > 0.01 { 2 } else { 4 };
    Some(format!(
        "Expected rounds to beat WR: {}\nProbability you've already beaten it: {beaten:.precision$}%",
        Thousands(expected)
    ))
}

impl Show for Subdivisions {
    fn show(self, (whose, scope): &(Whose, Scope), asker: &Asker) -> Result<Vec<Message>, Error> {
        let (name, one, many) = asker.words();
        let regions = asker.preset.regions();
        let (title, hardest, easiest) = match whose {
            Whose::Player(_) if self.hardest.is_empty() && self.easiest.is_empty() => {
                return text(&format!(
                    "Not enough data yet! You need at least 3 guesses for a {one} to be ranked."
                ));
            }
            Whose::Everyone if self.hardest.is_empty() && self.easiest.is_empty() && self.mistakes.is_empty() => {
                return text("No stats recorded yet!");
            }
            Whose::Player(_) => (
                format!("{} for {name}{scope}", Capitalized(many)),
                "💀 Hardest".to_owned(),
                "🎯 Easiest".to_owned(),
            ),
            Whose::Everyone => (
                format!("Global {} Statistics{scope}", Capitalized(one)),
                format!("💀 Hardest {}", Capitalized(many)),
                format!("🎯 Easiest {}", Capitalized(many)),
            ),
        };
        let seen = |rows: &[Seen]| -> Vec<String> {
            rows.iter()
                .map(|row| {
                    format!(
                        "**{}** - {}/{} ({:.1}%)",
                        regions.name_of(&row.location),
                        row.correct,
                        row.seen,
                        row.accuracy
                    )
                })
                .collect()
        };
        let mistakes = self.mistakes.iter().map(|row| {
            format!(
                "**{}** mistaken for **{}** ({} times)",
                regions.name_of(&row.actual),
                regions.name_of(&row.guessed),
                row.count
            )
        });
        let fields = [
            (hardest, seen(&self.hardest)),
            (easiest, seen(&self.easiest)),
            ("❌ Common Mistakes".to_owned(), mistakes.collect()),
        ];
        let fields = fields.into_iter().filter(|(_, lines)| !lines.is_empty());
        let embed = Color::Blue
            .embed()
            .title(title)
            .fields(fields.map(|(field, lines)| (field, lines.join("\n"), false)));
        Ok(vec![embed.into()])
    }
}

/// Lines (each ending in a newline) packed in order into pages of at most [`PAGE`] characters.
pub(super) fn pages(lines: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut pages = Vec::new();
    let (mut page, mut length) = (String::new(), 0);
    for line in lines {
        let size = line.chars().count();
        if length + size > PAGE {
            pages.push(std::mem::take(&mut page));
            length = 0;
        }
        page.push_str(&line);
        length += size;
    }
    if !page.is_empty() {
        pages.push(page);
    }
    pages
}

/// One embed per page, titled with ` (continued)` after the first.
fn paged(color: Color, title: &str, pages: Vec<String>) -> Vec<Message> {
    let continued = |index| if index > 0 { " (continued)" } else { "" };
    pages
        .into_iter()
        .enumerate()
        .map(|(index, page)| {
            color
                .embed()
                .title(format!("{title}{}", continued(index)))
                .description(page)
                .into()
        })
        .collect()
}

impl Show for Vec<Accuracy> {
    fn show(self, (ranking, scope): &(RegionRanking, Scope), asker: &Asker) -> Result<Vec<Message>, Error> {
        use RegionRanking::{All, Records};
        let (name, one, many) = asker.words();
        let regions = asker.preset.regions();
        if self.is_empty() {
            return match ranking {
                All(_) => text(&format!("You need at least 5 guesses on a {one} to see stats!")),
                Records(Whose::Player(_)) => text(&format!("You aren't the best at any {many} yet!")),
                Records(Whose::Everyone) => text("No rankings available yet!"),
            };
        }
        let mut pages = pages(self.iter().map(|row| {
            let location = regions.name_of(&row.location);
            let seen = row.seen;
            let accuracy = row.accuracy;
            match ranking {
                Records(Whose::Everyone) => format!("**{location}** ({seen}): <@{}> ({accuracy:.1}%)\n", row.user),
                _ => format!("**{location}** ({seen}): {accuracy:.1}%\n"),
            }
        }));
        let (color, title) = match ranking {
            All(_) => (Color::Blue, format!("All {} for {name}{scope}", Capitalized(many))),
            Records(Whose::Everyone) => (Color::Gold, format!("{} Masters{scope}", Capitalized(one))),
            Records(Whose::Player(_)) => {
                let held = self.len();
                let plural = if held == 1 { "" } else { "s" };
                if let Some(last) = pages.last_mut() {
                    last.push_str(&format!("\nYou hold **{held}** {one} record{plural}."));
                }
                (Color::Blue, format!("Best {} for {name}{scope}", Capitalized(many)))
            }
        };
        Ok(paged(color, &title, pages))
    }
}

impl Show for Vec<FiveK> {
    fn show(self, _: &(UserId, String), asker: &Asker) -> Result<Vec<Message>, Error> {
        let name = &asker.name;
        let regions = asker.preset.regions();
        if self.is_empty() {
            return text("You haven't gotten any 5Ks yet!");
        }
        let total: i64 = self.iter().map(|row| row.count).sum();
        let pages = pages(
            self.iter()
                .map(|row| format!("**{}**: {}\n", regions.name_of(&row.location), row.count)),
        );
        let fields = pages.iter().enumerate().map(|(index, page)| {
            let field = if index == 0 {
                "Locations"
            } else {
                "Locations (continued)"
            };
            (field, page.trim_end_matches('\n'), false)
        });
        Ok(vec![
            say!(blue "5Ks for {name}" => "Total: **{total}**")
                .fields(fields)
                .into(),
        ])
    }
}

impl Show for Vec<Attempt> {
    fn show(self, (_, scope): &(UserId, Scope), asker: &Asker) -> Result<Vec<Message>, Error> {
        let name = &asker.name;
        let Some(chart) = Chart::new(self.iter().map(|attempt| (attempt.at, attempt.correct))) else {
            let map = scope
                .map
                .as_ref()
                .map(|map| format!(" on {}", map.name))
                .unwrap_or_default();
            let mode = scope.mode_suffix();
            return Ok(vec![say!("No stats available{map}{mode}.").into()]);
        };
        let embed = Color::Blue.embed().title(format!("{name}'s Accuracy Chart{scope}"));
        let png = CreateAttachment::bytes(chart.render(name)?, "chart.png");
        Ok(vec![Message::Pictured(embed, png)])
    }
}
