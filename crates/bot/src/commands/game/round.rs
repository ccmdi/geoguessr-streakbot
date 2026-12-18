use streakbot_macros::command;

use crate::data::{Context, Error, game};
use crate::game::{Event, Reply};
use crate::reply::say;

#[command(alias(g), cooldown = user(0.5s))]
pub async fn guess(ctx: Context<'_>, #[rest] guess_text: Option<String>) -> Result<(), Error> {
    let text = guess_text.unwrap_or_default();
    let event = Event::Play(ctx.author().id.get().into(), Some(text.trim()));
    if let Some(Reply::React(reaction)) = game(ctx)?.dispatch(event).await {
        reaction.on(ctx).await;
    }
    Ok(())
}

#[command(cooldown = user(0.5s))]
pub async fn skip(ctx: Context<'_>) -> Result<(), Error> {
    let event = Event::Play(ctx.author().id.get().into(), None);
    game(ctx)?.dispatch(event).await;
    Ok(())
}

#[command(alias(picture), cooldown = user(5s))]
pub async fn pic(ctx: Context<'_>) -> Result<(), Error> {
    game(ctx)?.dispatch(Event::Encore).await;
    Ok(())
}

#[command(alias(s), cooldown = user(1s))]
pub async fn streak(ctx: Context<'_>) -> Result<(), Error> {
    say!(ctx, game(ctx)?.header().await);
    Ok(())
}

#[command(alias(p))]
pub async fn participants(ctx: Context<'_>) -> Result<(), Error> {
    let participants = game(ctx)?.history().participants().await?;
    if participants.is_empty() {
        say!(ctx, "Nobody has played this run yet.");
        return Ok(());
    }
    let listed = participants
        .iter()
        .map(|participant| format!("<@{}> ({})", participant.user, participant.guesses))
        .collect::<Vec<_>>()
        .join(", ");
    say!(ctx, light_grey "Participants" => "{listed}");
    Ok(())
}
