mod display;
mod round_maker;
mod round_queue;
mod run;
mod state;
mod stored;

use std::sync::Arc;

use poise::serenity_prelude::{self as serenity, CreateEmbed, CreateMessage, Http};
use streakbot_core::{Maps, Preset, Setup};
use streakbot_geo::Round;
use streakbot_store::{Store, history::ChannelHistory};
use tokio::sync::{Mutex, MutexGuard, watch};

use crate::reply::Message;
pub use display::playing;
use futures::future::RemoteHandle;
pub use round_maker::{PreparedRound, RoundMaker};
use state::{Effect, GameState, Generation};
pub use state::{Event, Reply, Reset};

pub struct ChannelGame {
    channel: serenity::ChannelId,
    http: Arc<Http>,
    history: ChannelHistory,
    round_maker: Arc<RoundMaker>,
    demand: watch::Sender<state::Demand>,
    session: Mutex<Session>,
}

struct Session {
    state: GameState,
    queue: Option<RemoteHandle<()>>,
    notice: Option<(Generation, serenity::MessageId)>,
}

impl ChannelGame {
    pub fn new(
        channel: serenity::ChannelId,
        http: Arc<Http>,
        store: &Store,
        round_maker: Arc<RoundMaker>,
        maps: &Maps,
    ) -> Arc<ChannelGame> {
        Arc::new(ChannelGame {
            channel,
            http,
            history: store.history(channel.get().into()),
            round_maker,
            demand: watch::Sender::new(state::Demand::Dry),
            session: Mutex::new(Session {
                state: GameState::new(maps.default_map().clone()),
                queue: None,
                notice: None,
            }),
        })
    }

    pub async fn open(self: &Arc<Self>, maps: &Maps) {
        let session = self.session.lock().await;
        self.perform(session, load(&self.history, maps).await).await;
    }

    pub async fn dispatch(self: &Arc<Self>, event: Event<'_>) -> Option<Reply> {
        self.perform(self.session.lock().await, event).await
    }

    async fn perform<'a>(self: &'a Arc<Self>, mut session: MutexGuard<'a, Session>, event: Event<'_>) -> Option<Reply> {
        use Effect::*;
        let mut reply = None;
        let maker = &self.round_maker;
        let history = &self.history;
        let mut effects = session.state.transition(event);
        effects.reverse();
        while let Some(effect) = effects.pop() {
            let mut feedback = None;
            match effect {
                Reply(value) => reply = Some(value),
                CloseRun => {
                    history.close_run().await.ok();
                }
                Recall { mode, current, next } => {
                    let render = async |round: Option<Box<Round>>| {
                        maker
                            .render(*round?, mode)
                            .await
                            .inspect_err(|error| tracing::warn!("{}: {error}", self.channel))
                            .ok()
                            .map(Box::new)
                    };
                    let (current, next) = tokio::join!(render(current), render(next));
                    feedback = Some(Event::Start { current, next });
                }
                StartQueue(generation, map, mode) => {
                    drop(session.queue.take());
                    session.queue = Some(round_queue::start(self.clone(), generation, map, mode));
                }
                Refill(demand) => {
                    self.demand.send_replace(demand);
                }
                Save(saved) => {
                    history.save(*saved).await.ok();
                }
                Send(message) => {
                    self.send(*message).await.ok();
                }
                ShowNotice(generation) => {
                    if let Some((_, shown)) = session.notice.take() {
                        self.delete(shown).await;
                    }
                    session.notice = self.send(display::generating()).await.ok().map(|id| (generation, id));
                }
                ClearNotice(generation) => {
                    if let Some((_, shown)) = session.notice.take_if(|(shown, _)| *shown == generation) {
                        self.delete(shown).await;
                    }
                }
                Log(record, outcome) => {
                    feedback = Some(Event::Logged(history.log(*record).await.ok().flatten(), outcome))
                }
                Rank(id, board, total) => {
                    let standing = history.standing(id, &board.maps).await.ok().flatten();
                    feedback = Some(Event::Ranked(standing, total));
                }
                ResultMap { embed, answer, guess } => {
                    let image = maker
                        .result_map
                        .reveal(&answer, guess.as_ref())
                        .await
                        .inspect_err(|error| tracing::warn!("{}: Result map failed: {error}", self.channel));
                    feedback = Some(Event::Mapped(embed, image.ok()));
                }
                Spin(serial, round) => {
                    drop(session);
                    let spin = maker
                        .spin(&round)
                        .await
                        .inspect_err(|e| tracing::warn!("{}: Spin failed: {e}", self.channel))
                        .ok();
                    session = self.session.lock().await;
                    feedback = Some(Event::Spun(serial, spin));
                }
                Post(post) => {
                    drop(session);
                    let mut uploaded = self.send(post.file.clone().into()).await;
                    if uploaded.is_err() {
                        uploaded = self.send(post.file.into()).await;
                    }
                    session = self.session.lock().await;
                    feedback = Some(Event::Posted {
                        serial: post.serial,
                        spin: post.spin,
                        uploaded: uploaded.map(drop),
                    });
                }
            }
            if let Some(event) = feedback {
                effects.extend(session.state.transition(event).into_iter().rev());
            }
        }
        reply
    }

    pub fn history(&self) -> &ChannelHistory {
        &self.history
    }

    pub async fn preset(&self) -> Arc<Preset> {
        Arc::clone(&self.session.lock().await.state.map.preset)
    }

    pub async fn playing(&self) -> Setup {
        self.session.lock().await.state.setup()
    }

    pub async fn header(&self) -> CreateEmbed {
        self.session.lock().await.state.header()
    }

    pub async fn prepared(&self) -> Option<PreparedRound> {
        self.session.lock().await.state.current().cloned()
    }

    async fn send(&self, message: Message) -> Result<serenity::MessageId, ()> {
        self.channel
            .send_message(&self.http, CreateMessage::from(message))
            .await
            .inspect_err(|error| tracing::warn!("{}: Failed to post: {error:?}", self.channel))
            .map(|sent| sent.id)
            .map_err(|_| ())
    }

    async fn delete(&self, message: serenity::MessageId) {
        if let Err(error) = self.channel.delete_message(&self.http, message).await {
            tracing::warn!("{}: Failed to delete: {error:?}", self.channel);
        }
    }
}

async fn load(history: &ChannelHistory, maps: &Maps) -> Event<'static> {
    match history.restore().await.ok().flatten() {
        None => Event::Start {
            current: None,
            next: None,
        },
        Some(saved) => {
            let (played, players) = tokio::join!(history.played(saved.format), history.participants());
            let players = players.unwrap_or_default().into_iter().map(|p| p.user).collect();
            let map = maps.resolve(&saved.map).clone();
            Event::Restore {
                map,
                saved: Box::new(saved),
                played: played.unwrap_or_default(),
                players,
            }
        }
    }
}
