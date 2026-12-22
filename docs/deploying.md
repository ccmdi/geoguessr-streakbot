# Deploying
The bot is one binary plus `maps.toml` and `presets/`. It reads `.env` and keeps `game_state.db` in the folder it runs from.

## Building on the server
You will need [Rust](https://rustup.rs) (the minimal profile is fine) and a C compiler (e.g. gcc). Then, from the repository folder:

```
cargo build --release
```

The binary is `target/release/streakbot`. Once you've copied it out, you can run `cargo clean` to free up space.

## Upgrading from the Python version
1. Stop the Python bot
2. Copy the binary, `maps.toml` and `presets/` into the bot's folder. Keep the existing `.env` and `game_state.db`
3. Add `ALLOWED_CHANNELS=<id>,<id>` to `.env` (these were in `config.py` before)
4. Run `./streakbot` from that folder

On first run, the bot backs up the database to `game_state.db.<UTC time>.bak` and then upgrades it.

Aliases you added to the Python bot don't carry over. Add them to the preset's `places.json` or use `!addalias`.

To go back, stop the new bot, restore the `.bak` over `game_state.db`, and start the Python bot again. The Python bot can't read an upgraded database.
