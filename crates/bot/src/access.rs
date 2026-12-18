use crate::data::{Context, Error};
use crate::reply::Reaction;

const MOD_ROLE: &str = "Mod";

/// How much a command's author may do: mods repair games and add aliases, admins also skip cooldowns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Permission {
    Member,
    Mod,
    Admin,
}

impl Permission {
    pub fn of(ctx: Context<'_>) -> Permission {
        let poise::Context::Prefix(prefix) = ctx else {
            return Permission::Member;
        };
        let (message, cache) = (prefix.msg, &ctx.serenity_context().cache);
        if message
            .author_permissions(cache)
            .is_some_and(|permissions| permissions.administrator())
        {
            return Permission::Admin;
        }
        let guild = message.guild_id.and_then(|id| cache.guild(id));
        let moderates = guild.zip(message.member.as_ref()).is_some_and(|(guild, member)| {
            member
                .roles
                .iter()
                .any(|role| guild.roles.get(role).is_some_and(|role| role.name == MOD_ROLE))
        });
        match moderates {
            true => Permission::Mod,
            false => Permission::Member,
        }
    }
}

/// Command check: a mod or an admin. Anyone else gets a lock.
pub async fn moderator(ctx: Context<'_>) -> Result<bool, Error> {
    let allowed = Permission::of(ctx) >= Permission::Mod;
    if !allowed {
        Reaction::Lock.on(ctx).await;
    }
    Ok(allowed)
}
