# Deploying
The bot is one binary plus `maps.toml` and `presets/`. It reads `.env` and keeps `game_state.db` in the folder it runs from.

## Building on the server
Install Rust once ([rustup](https://rustup.rs), the minimal profile is enough; a C compiler such as gcc must be there too), then in a checkout of the repository:

```
cargo build --release
```

The binary is `target/release/streakbot`. The build folder can be deleted afterwards to free space (`cargo clean`).

## Upgrading from the Python version
1. Stop the Python bot
2. Copy the binary, `maps.toml` and `presets/` into the bot's folder. The existing `.env` and `game_state.db` stay
3. Add `ALLOWED_CHANNELS=<id>,<id>` to `.env` (the Python bot kept them in `config.py`)
4. Start `./streakbot` from that folder, however you kept the Python bot running

On its first start the bot backs the database up to `game_state.db.<UTC time>.bak`, upgrades it, and logs in.

Aliases added to the Python bot are not read. Add them to the preset's `places.json`, or with `!addalias`.

To go back, stop the new bot, restore the `.bak` over `game_state.db`, and start the Python bot again. The upgrade is one-way, so the Python bot can't read an upgraded database.
