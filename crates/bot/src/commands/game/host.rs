use std::time::Duration;

use streakbot_core::{Choice, Map, Maps};
use streakbot_macros::command;

use crate::cooldown::Cooldown;
use crate::data::{Context, Error, game};
use crate::game::{Event, Reply, Reset, playing};
use crate::reply::say;

async fn change(ctx: Context<'_>, event: Event<'_>) -> Result<(), Error> {
    if let Some(Reply::Say(color, text)) = game(ctx)?.dispatch(event).await {
        say!(ctx, color.embed().description(text));
    }
    Ok(())
}

#[command(admin, alias(reset))]
pub async fn start(ctx: Context<'_>) -> Result<(), Error> {
    change(ctx, Event::Reset(Reset::Restart)).await
}

#[command(moderator)]
pub async fn fix(ctx: Context<'_>) -> Result<(), Error> {
    tracing::info!("{}: Fix requested by {}", ctx.channel_id(), ctx.author().name);
    change(ctx, Event::Reset(Reset::Fix)).await
}

#[command(admin)]
pub async fn setstreak(ctx: Context<'_>, streak: u32) -> Result<(), Error> {
    change(ctx, Event::Renumber(streak.into())).await
}

const SWITCH_COOLDOWN: Cooldown = Cooldown::channel(Duration::from_secs(30));

#[command(alias(switchmap, mode))]
pub async fn play(ctx: Context<'_>, #[rest] words: Option<String>) -> Result<(), Error> {
    let game = game(ctx)?;
    let maps = &ctx.data().maps;
    let Some(words) = words else {
        let (playing, listed) = (playing(&game.playing().await), listing(maps));
        say!(ctx, blue "Maps" => "Playing {playing}\n\n{listed}");
        return Ok(());
    };
    let choice = match Choice::exactly(words.split_whitespace(), maps) {
        Ok(choice) => choice,
        Err(unread) => {
            say!(ctx, red "{unread}");
            return Ok(());
        }
    };
    if !SWITCH_COOLDOWN.admit(ctx).await {
        return Ok(());
    }
    change(ctx, Event::Reset(Reset::Switch(choice))).await
}

/// Every map outside a series by name, then a line per series on how to pick one of its maps.
fn listing(maps: &Maps) -> String {
    let mut lines = Vec::new();
    let mut series: Vec<(&str, Vec<&Map>)> = Vec::new();
    for map in maps.iter() {
        match map.series.as_deref() {
            None => lines.push(format!("• {}", map.name)),
            Some(name) => match series.iter_mut().find(|(listed, _)| *listed == name) {
                Some((_, members)) => members.push(map),
                None => series.push((name, vec![map])),
            },
        }
    }
    lines.extend(series.into_iter().map(|(_, members)| {
        let one = &members[0].preset.wording.noun.one;
        let mut names = members
            .iter()
            .map(|map| map.name.split_whitespace().collect::<Vec<_>>());
        let first = names.next().unwrap_or_default();
        let shared = names.fold(first.len(), |shared, words| {
            first
                .iter()
                .zip(&words)
                .take(shared)
                .take_while(|(a, b)| a == b)
                .count()
        });
        let lead = first[..shared].join(" ");
        format!("• {lead} <{one}>: `!play <{one}>` ({} maps)", members.len())
    }));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::maps;

    #[test]
    fn the_map_list_names_each_series_once() {
        let listed = listing(&maps());
        let lines: Vec<&str> = listed.lines().collect();
        assert_eq!(lines[0], "• A Balanced Russia");
        assert_eq!(
            lines.last(),
            Some(&"• An Extensive <subdivision>: `!play <subdivision>` (82 maps)")
        );
        assert_eq!(lines.len(), 9);
    }
}
