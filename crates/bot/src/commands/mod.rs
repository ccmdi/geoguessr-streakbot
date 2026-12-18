mod game;
mod stats;

use crate::data::{Data, Error};

type Command = poise::Command<Data, Error>;

/// A command, registered by `#[command]` where it is declared. Its path and its parent's are module paths.
pub struct Registered {
    pub path: &'static str,
    pub parent: Option<&'static str>,
    pub build: fn() -> Command,
}

inventory::collect!(Registered);

/// Every command registered under `parent` with its subcommands under it, each level in name order.
pub fn registry(parent: Option<&str>) -> Vec<Command> {
    let mut commands: Vec<Command> = inventory::iter::<Registered>
        .into_iter()
        .filter(|registered| registered.parent == parent)
        .map(|registered| {
            let mut command = (registered.build)();
            command.subcommands = registry(Some(registered.path));
            command
        })
        .collect();
    commands.sort_by(|a, b| a.name.cmp(&b.name));
    commands
}
