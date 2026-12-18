use std::collections::HashMap;

use poise::serenity_prelude::CreateAttachment;
use streakbot_chart::{LeaderboardEntry, LeaderboardImage, Person, Player};
use streakbot_core::{Capitalized, Choice, UserId};
use streakbot_macros::command;
use streakbot_store::stats::{Leaderboard, LeaderboardRow};

use crate::data::{Context, Error, game};
use crate::reply::say;

/// The top runs of the channel's board, format and mode, or of the board, format, mode and filter its words name, drawn.
#[command(alias(lb, record, records, top), cooldown = user(1s))]
async fn leaderboard(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    let game = game(ctx)?;
    let playing = game.playing().await;
    let maps = &ctx.data().maps;
    let board = match Choice::read(args.iter().map(String::as_str), maps) {
        Ok((choice, rest)) => Leaderboard::read(choice, &rest, maps, &playing),
        Err(unread) => {
            say!(ctx, red "{unread}");
            return Ok(());
        }
    };
    let rows = ctx.data().store.report::<Vec<LeaderboardRow>>(board.clone()).await?;
    let players = rows.iter().flat_map(|row| row.players().map(|(user, _)| user));
    let people = ctx.data().discord_users.of(ctx, players).await;
    let image = leaderboard_image(&board, &rows, &people);
    let png = tokio::task::spawn_blocking(move || image.render()).await??;
    say!(ctx, CreateAttachment::bytes(png, "leaderboard.png"));
    Ok(())
}

/// What the leaderboard picture shows: the board's title, what it ranks, and each run with its players as Discord
/// shows them, or by id and no avatar where Discord gave nothing.
pub(super) fn leaderboard_image(
    board: &Leaderboard,
    rows: &[LeaderboardRow],
    people: &HashMap<UserId, Person>,
) -> LeaderboardImage {
    let ranking = Capitalized(board.filter.ranking.as_str());
    let team = board
        .filter
        .team
        .map(|team| format!("{} ", Capitalized(team.as_str())))
        .unwrap_or_default();
    let mode = board
        .scope
        .mode
        .map(|mode| format!(" · {}", mode.as_str().to_uppercase()))
        .unwrap_or_default();
    let entries = rows.iter().map(|row| LeaderboardEntry {
        number: row.number,
        started: row.started,
        players: row
            .players()
            .map(|(user, rounds)| Player {
                person: people.get(&user).cloned().unwrap_or_else(|| Person {
                    name: user.to_string(),
                    avatar: None,
                }),
                rounds,
            })
            .collect(),
    });
    LeaderboardImage {
        board: board
            .scope
            .map
            .as_ref()
            .map_or_else(|| board.board.title.clone(), |map| map.name.clone()),
        heading: format!("{ranking} {team}{}s{mode}", board.format.title()),
        format: board.format,
        entries: entries.collect(),
        backdrop: board.board.backdrop.clone(),
    }
}
