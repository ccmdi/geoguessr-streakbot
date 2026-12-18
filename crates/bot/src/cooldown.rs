use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::access::Permission;
use crate::data::{Context, Error};
use crate::reply::Reaction;

/// A command's rate limit: one use per `per`, counted per user or per channel. Admins are never held back,
/// and a refused use gets an hourglass reaction. Declare it with `#[command(cooldown = user(1s))]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cooldown {
    per: Duration,
    bucket: Bucket,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bucket {
    User,
    Channel,
}

impl Cooldown {
    pub const fn user(per: Duration) -> Cooldown {
        Cooldown {
            per,
            bucket: Bucket::User,
        }
    }

    pub const fn channel(per: Duration) -> Cooldown {
        Cooldown {
            per,
            bucket: Bucket::Channel,
        }
    }

    pub async fn admit(self, ctx: Context<'_>) -> bool {
        if Permission::of(ctx) == Permission::Admin {
            return true;
        }
        let holder = match self.bucket {
            Bucket::User => ctx.author().id.get(),
            Bucket::Channel => ctx.channel_id().get(),
        };
        let used = Use {
            command: ctx.command().qualified_name.to_string(),
            bucket: self.bucket,
            holder,
        };
        let admitted = ctx.data().cooldowns.take(used, self.per, Instant::now());
        if !admitted {
            Reaction::Hourglass.on(ctx).await;
        }
        admitted
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Use {
    command: String,
    bucket: Bucket,
    holder: u64,
}

/// When each command, per holder, may be used again.
#[derive(Default)]
pub struct Cooldowns(Mutex<HashMap<Use, Instant>>);

impl Cooldowns {
    fn take(&self, used: Use, per: Duration, now: Instant) -> bool {
        let mut ready_at = self.0.lock().expect("cooldowns lock");
        ready_at.retain(|_, at| *at > now);
        if ready_at.contains_key(&used) {
            return false;
        }
        ready_at.insert(used, now + per);
        true
    }
}

struct Admitted(bool);

/// The framework-wide command check: enforces the cooldown a command declares, once per invocation.
pub async fn check(ctx: Context<'_>) -> Result<bool, Error> {
    if let Some(admitted) = ctx.invocation_data::<Admitted>().await.map(|admitted| admitted.0) {
        return Ok(admitted);
    }
    let admitted = match ctx.command().custom_data.downcast_ref::<Cooldown>() {
        Some(cooldown) => cooldown.admit(ctx).await,
        None => true,
    };
    ctx.set_invocation_data(Admitted(admitted)).await;
    Ok(admitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn used(command: &str, holder: u64) -> Use {
        Use {
            command: command.into(),
            bucket: Bucket::User,
            holder,
        }
    }

    #[test]
    fn one_use_per_window_per_holder_and_command() {
        let cooldowns = Cooldowns::default();
        let (start, per) = (Instant::now(), Duration::from_millis(500));
        assert!(cooldowns.take(used("guess", 1), per, start));
        assert!(!cooldowns.take(used("guess", 1), per, start + Duration::from_millis(499)));
        assert!(cooldowns.take(used("guess", 2), per, start));
        assert!(cooldowns.take(used("skip", 1), per, start));
        assert!(cooldowns.take(used("guess", 1), per, start + per));
    }

    #[test]
    fn refused_uses_do_not_extend_the_window() {
        let cooldowns = Cooldowns::default();
        let (start, per) = (Instant::now(), Duration::from_secs(1));
        assert!(cooldowns.take(used("pic", 1), per, start));
        assert!(!cooldowns.take(used("pic", 1), per, start + Duration::from_millis(900)));
        assert!(cooldowns.take(used("pic", 1), per, start + Duration::from_millis(1000)));
    }
}
