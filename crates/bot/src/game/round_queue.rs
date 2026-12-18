use std::sync::Arc;
use std::time::Duration;

use super::ChannelGame;
use super::{Event, state::Demand, state::Generation};
use futures::future::{FutureExt, RemoteHandle};
use streakbot_core::{Map, Mode};

/// Retry delays after failed games: 5 s, doubling up to 5 min.
const FIRST_RETRY: Duration = Duration::from_secs(5);
const LAST_RETRY: Duration = Duration::from_secs(300);

fn retry_after(failed: Duration) -> Duration {
    (failed * 2).min(LAST_RETRY)
}

pub(super) fn start(game: Arc<ChannelGame>, generation: Generation, map: Map, mode: Mode) -> RemoteHandle<()> {
    game.demand.send_replace(Demand::More);
    let (task, handle) = run(game, generation, map, mode).remote_handle();
    tokio::spawn(task);
    handle
}

async fn run(game: Arc<ChannelGame>, generation: Generation, map: Map, mode: Mode) {
    let mut backoff = FIRST_RETRY;
    let mut demand = game.demand.subscribe();
    while demand.wait_for(|d| *d != Demand::Full).await.is_ok() {
        match game.round_maker.make(&map, mode).await {
            Ok(rounds) if !rounds.is_empty() => {
                backoff = FIRST_RETRY;
                game.dispatch(Event::Received(generation, rounds)).await;
            }
            outcome => {
                match outcome {
                    Err(error) => tracing::warn!("{}: Failed to make rounds on {}: {error}", game.channel, map.name),
                    Ok(_) => tracing::warn!("{}: Every round of a game on {} failed", game.channel, map.name),
                }
                let waiting = *demand.borrow_and_update();
                game.dispatch(Event::Failed(generation)).await;
                let delay = backoff;
                backoff = retry_after(backoff);
                tokio::select! {
                    () = tokio::time::sleep(delay) => {}
                    _ = demand.wait_for(|d| *d==Demand::Dry), if waiting!=Demand::Dry => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_wait_five_seconds_doubling_up_to_five_minutes() {
        let delays: Vec<u64> = std::iter::successors(Some(FIRST_RETRY), |delay| Some(retry_after(*delay)))
            .take(9)
            .map(|delay| delay.as_secs())
            .collect();
        assert_eq!(delays, [5, 10, 20, 40, 80, 160, 300, 300, 300]);
    }
}
