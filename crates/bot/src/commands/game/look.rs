use poise::serenity_prelude::CreateAttachment;
use streakbot_core::Mode;
use streakbot_macros::command;

use crate::access::Permission;
use crate::data::{Context, Error, game};
use crate::reply::{Reaction, say};

#[command(alias(c), cooldown = user(1s))]
pub async fn compass(ctx: Context<'_>) -> Result<(), Error> {
    let Some(prepared) = game(ctx)?.prepared().await else {
        say!(ctx, "No round right now.");
        return Ok(());
    };
    let png = streakbot_geo::compass(prepared.round.pano.look(&prepared.round.view).heading).await?;
    say!(ctx, CreateAttachment::bytes(png.to_vec(), "compass.png"));
    Ok(())
}

#[command(cooldown = user(5s))]
pub async fn antenna(ctx: Context<'_>) -> Result<(), Error> {
    let game = game(ctx)?;
    if Permission::of(ctx) < Permission::Mod && game.playing().await.mode != Mode::Nm {
        Reaction::Lock.on(ctx).await;
        return Ok(());
    }
    let Some(prepared) = game.prepared().await else {
        say!(ctx, "No round right now.");
        return Ok(());
    };
    let renderer = &ctx.data().round_maker.renderer;
    match renderer.pano(&prepared.round.pano).antenna().await? {
        Some(crop) => {
            say!(ctx, CreateAttachment::bytes(crop.0.to_vec(), "antenna.jpg"));
        }
        None => Reaction::Cross.on(ctx).await,
    }
    Ok(())
}
