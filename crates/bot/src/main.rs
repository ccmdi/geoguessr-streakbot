mod access;
mod commands;
mod cooldown;
mod data;
mod discord_users;
#[cfg(test)]
mod fixture;
mod game;
mod reply;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use poise::serenity_prelude::{self as serenity, ChannelId, GatewayIntents};
use streakbot_core::Maps;
use streakbot_geo::{GeoGuessr, Geocoder, PanoRenderer, ResultMap};
use streakbot_net::Net;
use streakbot_store::Store;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use crate::cooldown::Cooldowns;
use crate::data::{Data, Error};
use crate::discord_users::DiscordUsers;
use crate::game::{ChannelGame, Event, RoundMaker};
use crate::reply::Reaction;

const DATABASE: &str = "game_state.db";
const CONCURRENT_PANOS: usize = 3;

#[tokio::main]
async fn main() -> Result<(), Error> {
    dotenvy::dotenv().ok();
    log_to_stdout_and_file();
    let env = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    let token = env("DISCORD_TOKEN").ok_or("DISCORD_TOKEN is not set")?;
    let channels = env("ALLOWED_CHANNELS")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(|id| id.parse().map(ChannelId::new))
        .collect::<Result<Vec<_>, _>>()?;
    let path = |name: &str, default: &str| env(name).unwrap_or_else(|| default.to_owned());
    let maps = Maps::load(
        Path::new(&path("MAPS_PATH", "maps.toml")),
        Path::new(&path("PRESETS_PATH", "presets")),
    )?;

    let store = Store::open(DATABASE, &maps)?;
    let net = Net::default();
    let round_maker = Arc::new(RoundMaker {
        geoguessr: GeoGuessr {
            net: net.clone(),
            ncfa: env("NCFA").unwrap_or_default(),
        },
        renderer: PanoRenderer::new(net.clone(), CONCURRENT_PANOS),
        geocoder: Geocoder {
            net: net.clone(),
            key: env("BIGDATACLOUD_API_KEY").unwrap_or_default(),
        },
        result_map: ResultMap { net: net.clone() },
    });
    let framework = poise::Framework::builder()
        .options(poise::FrameworkOptions {
            commands: commands::registry(None),
            prefix_options: poise::PrefixFrameworkOptions {
                prefix: None,
                dynamic_prefix: Some(|ctx| {
                    Box::pin(async move {
                        let allowed = ctx.framework.user_data.games.contains_key(&ctx.channel_id);
                        Ok(allowed.then_some("!".into()))
                    })
                }),
                mention_as_prefix: false,
                case_insensitive_commands: true,
                ..Default::default()
            },
            command_check: Some(|ctx| Box::pin(cooldown::check(ctx))),
            on_error: |error| Box::pin(on_error(error)),
            ..Default::default()
        })
        .setup(move |ctx, ready, framework| {
            Box::pin(async move {
                tracing::info!("Logged in as {}", ready.user.name);
                let games: HashMap<ChannelId, Arc<ChannelGame>> = channels
                    .into_iter()
                    .map(|channel| {
                        let game =
                            ChannelGame::new(channel, Arc::clone(&ctx.http), &store, Arc::clone(&round_maker), &maps);
                        (channel, game)
                    })
                    .collect();
                for game in games.values() {
                    let (game, maps) = (Arc::clone(game), maps.clone());
                    tokio::spawn(async move { game.open(&maps).await });
                }
                let (saved, shards) = (games.clone(), Arc::clone(framework.shard_manager()));
                tokio::spawn(async move {
                    shutdown_requested().await;
                    tracing::info!("Shutting down, saving every channel");
                    futures::future::join_all(saved.values().map(|game| game.dispatch(Event::Save))).await;
                    shards.shutdown_all().await;
                });
                Ok(Data {
                    store,
                    maps,
                    games,
                    round_maker,
                    cooldowns: Cooldowns::default(),
                    discord_users: DiscordUsers::default(),
                    net,
                })
            })
        })
        .build();

    let intents = GatewayIntents::non_privileged() | GatewayIntents::MESSAGE_CONTENT;
    let discord = reqwest::Client::builder().use_rustls_tls().http1_only().build()?;
    let http = serenity::HttpBuilder::new(&token).client(discord).build();
    serenity::ClientBuilder::new_with_http(http, intents)
        .framework(framework)
        .await?
        .start()
        .await?;
    Ok(())
}

fn log_to_stdout_and_file() {
    let file = tracing_appender::rolling::Builder::new()
        .rotation(tracing_appender::rolling::Rotation::DAILY)
        .filename_prefix("streaks")
        .filename_suffix("log")
        .max_log_files(5)
        .build(".")
        .inspect_err(|error| eprintln!("Logging to stdout only: {error}"))
        .ok();
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer())
        .with(file.map(|file| tracing_subscriber::fmt::layer().with_ansi(false).with_writer(file)))
        .init();
}

async fn shutdown_requested() {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await.ok();
}

async fn on_error(error: poise::FrameworkError<'_, Data, Error>) {
    match error {
        poise::FrameworkError::MissingUserPermissions { ctx, .. } => Reaction::Lock.on(ctx).await,
        poise::FrameworkError::ArgumentParse { ctx, .. } => Reaction::Cross.on(ctx).await,
        poise::FrameworkError::UnknownCommand { msg, .. } => tracing::info!("Command not found: {}", msg.content),
        error => tracing::warn!("Command error: {error}"),
    }
}
