# Commands
`!help` in a channel shows the short list, in the words of that channel's preset (subdivisions, countries and so on) and for the format it plays.

## Playing
* `!guess <subdivision>` or `!g` - Guess the round
* `!g lat, lng` - Guess the exact location. In streaks it's a 5k attempt (5 per player per round)
* `!skip` - Skip the round (ends a streak, scores 0 in a hedge streak or game)
* `!pic` - Post the round's picture again
* `!play <map> <mode> <format>` - Change the game format, which ends the run. Without parameters it shows what's played and lists the maps.
  * Parameters can go in any order: a map (`abr`, `arbitrary russia`, or `tula` for An Extensive Tula), `nm` or `nmpz`, and `streak`, `hedge` or `game`. So `!play abr nm` or `!play hedge`
  * `map:`, `mode:` or `format:` in front forces how a parameter is read

## Looking
* `!streak` or `!s` - The current run
* `!compass` or `!c` - The compass direction
* `!participants` or `!p` - Everyone playing the current run
* `!aliases <subdivision>` or `!a` - Every name a subdivision answers to
* `!regions` - Every subdivision
* `!map` - Link to the map, when the preset has one
* `!antenna` - The car's antenna for the current round (NM only, unless you're a moderator)

## Stats
* `!stats` or `!acc` - Your stats. `!stats global` for everyone
* `!stats chart` - Your accuracy over time. Add `30` for the last 30 days, or two dates `YYYY-MM-DD`
* `!stats subdivisions` - Your best and worst subdivisions. `!stats global subdivisions` for everyone
* `!best` - The subdivisions you lead. `!best g` for who leads each
* `!all` - Your accuracy in every subdivision
* `!leaderboard` or `!lb` - The top 5 runs on this map's board, in the format and mode played here
  * Name a map to rank that map alone (`!lb abr`, `!lb tula`), or a board to rank its maps together (`!lb russia`); either shows the format it is played in
  * Add `streak`, `hedge` or `game` for another format, `nm` or `nmpz` for another mode, `solo` or `assisted` to filter, `all` to list every run rather than each group's best
* `!5k` - Your 5Ks

Most stat commands take filters: a map (`map:abr` or just `abr`) and a mode (`nm`, `nmpz`, or `mode:nm`). By default stats leave NM out, and leaderboards show the mode played here.

## Running the game (admins and moderators)
Admins have Discord's Administrator permission. Moderators have a role named `Mod`.

A command you may not use gets a lock reaction, and one whose arguments can't be read gets a cross.

* `!start` or `!reset` - Start over, ending the run
* `!setstreak <n>` - Set the current streak. A set streak never makes the leaderboard
* `!fix` - Unstick the game with a new round, keeping the run
* `!addalias <subdivision> <alias>` - Teach a subdivision a new name
