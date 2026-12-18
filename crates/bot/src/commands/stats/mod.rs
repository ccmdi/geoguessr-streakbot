mod board;
mod show;
#[cfg(test)]
mod tests;

use streakbot_core::{Choice, Maps, UserId};
use streakbot_macros::command;
use streakbot_store::Store;
use streakbot_store::stats::{Accuracy, Attempt, FiveK, Profile, RegionRanking, Scope, Subdivisions, Whose, Window};

use self::show::{Asker, Show};
use crate::data::{Context, Error, game};
use crate::reply::{Message, say};

/// One statistics command: what it asks the store and how the answer is shown.
#[derive(Clone, Copy, Debug)]
enum Stat {
    Profile,
    Chart,
    Subdivisions,
    Global,
    GlobalSubdivisions,
    All,
    Best,
    BestGlobal,
    FiveK,
}

impl Stat {
    async fn posts(
        self,
        store: &Store,
        maps: &Maps,
        user: UserId,
        asker: Asker,
        words: &[String],
    ) -> Result<Vec<Message>, Error> {
        let preset = &asker.preset.name.clone();
        let scope = Choice::read(words.iter().map(String::as_str), maps)
            .map(|(choice, rest)| {
                let scope = Scope {
                    preset: Some(preset.clone()),
                    ..choice.into()
                };
                (scope, rest)
            })
            .map_err(|unread| vec![say!(red "{unread}").into()]);
        match self {
            Stat::Profile => {
                answer::<Option<Profile>>(store, asker, scope.map(|(scope, _)| (Whose::Player(user), scope))).await
            }
            Stat::Chart => {
                let query = scope.and_then(|(scope, rest)| {
                    let window = Window::parse(&rest).map_err(|error| vec![error.to_string().into()])?;
                    Ok((user, scope.within(window)))
                });
                answer::<Vec<Attempt>>(store, asker, query).await
            }
            Stat::Subdivisions => {
                answer::<Subdivisions>(store, asker, scope.map(|(scope, _)| (Whose::Player(user), scope))).await
            }
            Stat::Global => {
                answer::<Option<Profile>>(store, asker, scope.map(|(scope, _)| (Whose::Everyone, scope))).await
            }
            Stat::GlobalSubdivisions => {
                answer::<Subdivisions>(store, asker, scope.map(|(scope, _)| (Whose::Everyone, scope))).await
            }
            Stat::All => {
                answer::<Vec<Accuracy>>(store, asker, scope.map(|(scope, _)| (RegionRanking::All(user), scope))).await
            }
            Stat::Best => {
                answer::<Vec<Accuracy>>(
                    store,
                    asker,
                    scope.map(|(scope, _)| (RegionRanking::Records(Whose::Player(user)), scope)),
                )
                .await
            }
            Stat::BestGlobal => {
                answer::<Vec<Accuracy>>(
                    store,
                    asker,
                    scope.map(|(scope, _)| (RegionRanking::Records(Whose::Everyone), scope)),
                )
                .await
            }
            Stat::FiveK => answer::<Vec<FiveK>>(store, asker, Ok((user, preset.clone()))).await,
        }
    }

    async fn reply(self, ctx: Context<'_>, words: Vec<String>) -> Result<(), Error> {
        let preset = game(ctx)?.preset().await;
        let name = match ctx.author_member().await {
            Some(member) => member.display_name().to_owned(),
            None => ctx.author().display_name().to_owned(),
        };
        let user = UserId(ctx.author().id.get());
        for message in self
            .posts(
                &ctx.data().store,
                &ctx.data().maps,
                user,
                Asker { name, preset },
                &words,
            )
            .await?
        {
            say!(ctx, message);
        }
        Ok(())
    }
}

async fn answer<R>(store: &Store, asker: Asker, query: Result<R::Query, Vec<Message>>) -> Result<Vec<Message>, Error>
where
    R: Show,
    R::Query: Clone,
{
    let query = match query {
        Ok(query) => query,
        Err(refusal) => return Ok(refusal),
    };
    let report = store.report::<R>(query.clone()).await?;
    tokio::task::spawn_blocking(move || report.show(&query, &asker)).await?
}

#[command(alias(acc, accuracy), cooldown = user(1s))]
async fn stats(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::Profile.reply(ctx, args).await
}

/// Generate an accuracy over time chart
#[command(parent = stats, alias(graph, c), cooldown = user(5s))]
async fn chart(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::Chart.reply(ctx, args).await
}

#[command(parent = stats, alias(subs, subdivision, s))]
async fn subdivisions(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::Subdivisions.reply(ctx, args).await
}

#[command(parent = stats, alias(g))]
async fn global(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::Global.reply(ctx, args).await
}

/// Show global subdivision statistics
#[command(parent = global, name = "subdivisions", alias(subs, subdivision, s))]
async fn global_subdivisions(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::GlobalSubdivisions.reply(ctx, args).await
}

/// Show your accuracy on all subdivisions
#[command(name = "all", cooldown = user(1s))]
async fn accuracies(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::All.reply(ctx, args).await
}

/// Show which subdivisions you are the best at globally
#[command(cooldown = user(1s))]
async fn best(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::Best.reply(ctx, args).await
}

/// Show which player has the highest accuracy for each subdivision
#[command(parent = best, name = "g", cooldown = user(1s))]
async fn best_global(ctx: Context<'_>, args: Vec<String>) -> Result<(), Error> {
    Stat::BestGlobal.reply(ctx, args).await
}

/// Show user's 5K statistics
#[command(name = "5k", cooldown = user(1s))]
async fn five_k(ctx: Context<'_>, ignored: Vec<String>) -> Result<(), Error> {
    Stat::FiveK.reply(ctx, ignored).await
}
