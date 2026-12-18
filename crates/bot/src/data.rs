use std::collections::HashMap;
use std::sync::Arc;

use poise::serenity_prelude::ChannelId;
use streakbot_core::Maps;
use streakbot_net::Net;
use streakbot_store::Store;

use crate::cooldown::Cooldowns;
use crate::discord_users::DiscordUsers;
use crate::game::{ChannelGame, RoundMaker};

/// Everything commands share: the database, the maps and their presets, the live channels, and who players are.
pub struct Data {
    pub store: Store,
    pub maps: Maps,
    pub games: HashMap<ChannelId, Arc<ChannelGame>>,
    pub round_maker: Arc<RoundMaker>,
    pub cooldowns: Cooldowns,
    pub discord_users: DiscordUsers,
    pub net: Net,
}

/// The game of the channel a command was sent in.
pub fn game(ctx: Context<'_>) -> Result<&Arc<ChannelGame>, Error> {
    let channel = ctx.channel_id();
    ctx.data()
        .games
        .get(&channel)
        .ok_or_else(|| format!("{channel} is not an allowed channel").into())
}

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Context<'a> = poise::Context<'a, Data, Error>;
