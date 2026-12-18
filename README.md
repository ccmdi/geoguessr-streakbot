# GeoGuessr Streakbot
A Discord bot for playing GeoGuessr with friends. Players are shown Street View images and guess the subdivision or country to maintain their streak.

![](img/example.png)

The bot includes:
* Streaks, hedge streaks and 5-round games
* NM and NMPZ
* Solo and assisted runs
* Leaderboards and personal stats
* 5Ks
* Compass overlay
* Maps and aliases as config, with countries and Russia out of the box
* Street View from Google, Yandex, Baidu, Tencent and Kakao

# Setup
1. Clone the repository
2. Build it (requires [Rust](https://rustup.rs)):
```
cargo build --release
```

3. Copy `SAMPLE.env` to `.env` and set:

* `DISCORD_TOKEN` - Your Discord bot token
* `NCFA` - GeoGuessr authentication cookie
* `BIGDATACLOUD_API_KEY` - API key for reverse geocoding
* `ALLOWED_CHANNELS` - Channel IDs the bot plays in, comma separated

4. Run the bot from the repository folder:

```
./target/release/streakbot
```

# More
* [Commands](docs/commands.md)
* [Maps and presets](docs/maps.md)
* [Deploying](docs/deploying.md)
