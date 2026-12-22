use poise::serenity_prelude::{CreateMessage, MessageFlags};
use streakbot_core::{AliasError, Capitalized};
use streakbot_macros::command;

use crate::data::{Context, Error, game};
use crate::reply::{Color, Reaction, say};

#[command(cooldown = user(0.5s))]
pub async fn map(ctx: Context<'_>) -> Result<(), Error> {
    let preset = game(ctx)?.preset().await;
    let Some(link) = &preset.wording.link else {
        say!(ctx, "This map doesn't have a link.");
        return Ok(());
    };
    let link = CreateMessage::new()
        .content(format!("Here you go!\n{link}"))
        .flags(MessageFlags::SUPPRESS_EMBEDS);
    ctx.channel_id().send_message(ctx, link).await?;
    Ok(())
}

#[command(alias(oblasts, subdivisions), cooldown = user(5s))]
pub async fn regions(ctx: Context<'_>) -> Result<(), Error> {
    let preset = game(ctx)?.preset().await;
    let wording = &preset.wording;
    let embed = preset.regions().groups().into_iter().fold(
        Color::Blue.embed().title(&wording.listing),
        |embed, (group, names)| {
            let heading = group.map_or_else(|| Capitalized(&wording.noun.many).to_string(), str::to_owned);
            embed.field(format!("{heading} ({})", names.len()), names.join("\n"), false)
        },
    );
    say!(ctx, embed);
    Ok(())
}

#[command(alias(a), cooldown = user(0.5s))]
pub async fn aliases(ctx: Context<'_>, #[rest] place: Option<String>) -> Result<(), Error> {
    let preset = game(ctx)?.preset().await;
    let (one, many) = (&preset.wording.noun.one, &preset.wording.noun.many);
    let embed = match place {
        None => say!(red "Please provide a {one} to look up. Use `!regions` to see all {many}."),
        Some(place) => {
            let regions = preset.regions();
            match regions.resolve(&place) {
                None => say!(red "Invalid {one}. Use `!regions` to see all {many}."),
                Some(id) => {
                    let name = &regions[id].name;
                    let others = regions[id].aliases.join(", ");
                    say!(blue "{name}" => "{others}")
                }
            }
        }
    };
    say!(ctx, embed);
    Ok(())
}

#[command(alias(newalias), moderator)]
pub async fn addalias(ctx: Context<'_>, place: String, #[rest] new_alias: String) -> Result<(), Error> {
    let preset = game(ctx)?.preset().await;
    let reaction = match preset.add_alias(&place, &new_alias) {
        Ok(()) => Reaction::Check,
        Err(AliasError::Unsaved(error)) => {
            tracing::error!("Error saving the {} preset: {error}", preset.name);
            Reaction::Cross
        }
        Err(_) => Reaction::Cross,
    };
    reaction.on(ctx).await;
    Ok(())
}
