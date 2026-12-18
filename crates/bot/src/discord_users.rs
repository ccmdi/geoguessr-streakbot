use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use poise::serenity_prelude as serenity;
use streakbot_chart::{Avatar, Person};
use streakbot_core::UserId;
use streakbot_net::{Policy, endpoint};

use crate::data::Context;

/// Person players are on Discord: each one's display name and avatar, asked of Discord at most once an hour, with an
/// avatar fetched again only once it changes, and one that failed to load not tried again until the next hour.
#[derive(Default)]
pub struct DiscordUsers(Mutex<HashMap<UserId, Known>>);

/// What Discord last said of a player: who they are, where their avatar is and whether it would not load, and when it
/// said so.
struct Known {
    person: Person,
    avatar_url: String,
    fetch: Fetch,
    at: Instant,
}

/// Where fetching a player's avatar stands until the next hourly lookup.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fetch {
    Due,
    Done,
    Failed,
}

const AVATARS: Policy = Policy {
    attempts: 1,
    timeout: Duration::from_secs(3),
    ..Policy::named("Discord avatars")
};

#[endpoint(GET "{url}", policy = AVATARS)]
struct AvatarFile<'a> {
    url: &'a str,
}

impl DiscordUsers {
    const FRESH: Duration = Duration::from_secs(60 * 60);

    /// Who each of `users` is that Discord could name, now or before: their nickname in the asking server, else their
    /// own, and their avatar there when it could be fetched.
    pub async fn of(&self, ctx: Context<'_>, users: impl IntoIterator<Item = UserId>) -> HashMap<UserId, Person> {
        let users: HashSet<UserId> = users.into_iter().collect();
        let stale: Vec<UserId> = {
            let known = self.0.lock().expect("discord users lock");
            let fresh = |user: &UserId| {
                known
                    .get(user)
                    .is_some_and(|known| known.at.elapsed() < DiscordUsers::FRESH)
            };
            users.iter().filter(|user| !fresh(user)).copied().collect()
        };
        let found = futures::future::join_all(stale.iter().map(|user| lookup(ctx, *user))).await;
        let due: Vec<(UserId, String)> = {
            let mut known = self.0.lock().expect("discord users lock");
            for (user, (name, avatar_url)) in stale
                .into_iter()
                .zip(found)
                .filter_map(|(user, found)| Some((user, found?)))
            {
                let avatar = known
                    .remove(&user)
                    .filter(|before| before.avatar_url == avatar_url)
                    .and_then(|before| before.person.avatar);
                let fetch = match avatar {
                    Some(_) => Fetch::Done,
                    None => Fetch::Due,
                };
                known.insert(
                    user,
                    Known {
                        person: Person { name, avatar },
                        avatar_url,
                        fetch,
                        at: Instant::now(),
                    },
                );
            }
            users
                .iter()
                .filter_map(|user| Some((*user, known.get(user)?)))
                .filter(|(_, known)| known.fetch == Fetch::Due)
                .map(|(user, known)| (user, known.avatar_url.clone()))
                .collect()
        };
        let net = &ctx.data().net;
        let avatars = futures::future::join_all(due.iter().map(|(_, url)| async move {
            let bytes = net.run(AvatarFile { url }).await.map_err(|error| error.to_string())?;
            Avatar::decode(&bytes).map_err(|error| error.to_string())
        }))
        .await;
        let mut known = self.0.lock().expect("discord users lock");
        for ((user, url), avatar) in due.into_iter().zip(avatars) {
            let Some(known) = known.get_mut(&user).filter(|known| known.avatar_url == url) else {
                continue;
            };
            match avatar {
                Ok(avatar) => (known.person.avatar, known.fetch) = (Some(avatar), Fetch::Done),
                Err(error) => {
                    tracing::info!("No avatar for {user}: {error}");
                    known.fetch = Fetch::Failed;
                }
            }
        }
        users
            .into_iter()
            .filter_map(|user| Some((user, known.get(&user)?.person.clone())))
            .collect()
    }
}

/// The player's display name and where their avatar is: as a member of the asking server, else as themselves.
async fn lookup(ctx: Context<'_>, user: UserId) -> Option<(String, String)> {
    let id = serenity::UserId::new(user.0);
    if let Some(guild) = ctx.guild_id() {
        if let Ok(member) = guild.member(ctx, id).await {
            return Some((member.display_name().to_owned(), small(&member.face())));
        }
    }
    id.to_user(ctx)
        .await
        .inspect_err(|error| tracing::info!("No name for {user}: {error}"))
        .ok()
        .map(|user| (user.display_name().to_owned(), small(&user.face())))
}

/// Discord's address for an avatar, asked for as a still 128-pixel PNG.
fn small(avatar: &str) -> String {
    let path = avatar.split_once('?').map_or(avatar, |(path, _)| path);
    let stem = path.rsplit_once('.').map_or(path, |(stem, _)| stem);
    format!("{stem}.png?size=128")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_avatar_is_asked_for_small_and_still() {
        assert_eq!(
            small("https://cdn.discordapp.com/avatars/1/a_f00.gif?size=1024"),
            "https://cdn.discordapp.com/avatars/1/a_f00.png?size=128"
        );
        assert_eq!(
            small("https://cdn.discordapp.com/guilds/2/users/1/avatars/b4r.webp?size=1024"),
            "https://cdn.discordapp.com/guilds/2/users/1/avatars/b4r.png?size=128"
        );
        assert_eq!(
            small("https://cdn.discordapp.com/embed/avatars/3.png"),
            "https://cdn.discordapp.com/embed/avatars/3.png?size=128"
        );
    }
}
