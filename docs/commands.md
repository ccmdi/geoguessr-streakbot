# Commands
`!help` shows a shorter version of this list, using the channel's preset (subdivisions, countries, etc.) and format.

## Game
* `!guess <subdivision>` or `!g` - Guess the current round
* `!g lat, lng` - Guess the exact location. In streaks it's a 5k attempt (5 per player per round)
* `!skip` - Skip the current round (ends a streak, scores 0 in a hedge streak or game)
* `!pic` - Show the picture again
* `!play <map> <mode> <format>` - Change the game format, which ends the run. Without parameters, it shows the current game and lists all maps
  * Parameters can go in any order: a map (`abr`, `arbitrary russia`, or `tula` for An Extensive Tula), `nm` or `nmpz`, and `streak`, `hedge` or `game`. So `!play abr nm` or `!play hedge`
  * `map:`, `mode:` or `format:` can be put in front of a parameter if it's ambiguous (e.g. `map:abr`)

## Utility
* `!streak` or `!s` - Show the current run
* `!compass` or `!c` - Show the compass direction
* `!participants` or `!p` - Show all participants in the current run
* `!aliases <subdivision>` or `!a` - Show all aliases for a subdivision
* `!regions` - List all subdivisions
* `!map` - Get a link to the map (if the preset has one)
* `!antenna` - Show the car's antenna for the current round (NM only, unless you're a moderator)

## Stats
* `!stats` or `!acc` - Your stats. `!stats global` for everyone
* `!stats chart` - Your accuracy over time. Add `30` for the last 30 days, or two dates `YYYY-MM-DD`
* `!stats subdivisions` - Your best and worst subdivisions. `!stats global subdivisions` for everyone
* `!best` - The subdivisions you're the best at. `!best g` for the best player in each
* `!all` - Your accuracy in every subdivision
* `!leaderboard` or `!lb` - Show the top 5 runs for the current map, mode and format. Some maps share a leaderboard
  * Add a map to only see that map (`!lb abr`, `!lb tula`), or a board to see all of its maps together (`!lb russia`). These use the map's default format unless you add one
  * Add `streak`, `hedge` or `game` for another format, and `nm` or `nmpz` for another mode
  * Add `solo` or `assisted` to filter
  * Add `all` to show all runs (not just top per player)
* `!5k` - Your 5Ks

Most stat commands can be filtered by map (`map:abr` or just `abr`) and mode (`nm`, `nmpz`, or `mode:nm`). NM is left out of stats by default. Leaderboards use the current mode.

## Moderation
Admins are anyone with Discord's Administrator permission. Moderators are anyone with a role named `Mod`.

The bot reacts with a lock if you don't have permission to use a command, and a cross if the arguments are invalid.

* `!start` or `!reset` - Start a new game (resets the run). Admins only
* `!setstreak <n>` - Set the current streak. It won't count for the leaderboard. Admins only
* `!fix` - If something breaks, get a new round (doesn't reset the run)
* `!addalias <subdivision> <alias>` - Add an alias for a subdivision
