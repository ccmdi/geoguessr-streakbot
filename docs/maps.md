# Maps and presets
Maps live in `maps.toml`, and what they're guessed against lives in a preset under `presets/`. Both paths can be moved with `MAPS_PATH` and `PRESETS_PATH`.

## A map
```toml
[[map]]
id = "645fee824b5a2a4652553378"    # from geoguessr.com/maps/<id>
name = "An Arbitrary Russia"
aliases = ["aar", "arbitrary"]      # other names for !play and stat filters
provider = "google"                 # google, yandex, baidu, tencent or kakao
preset = "russia"                   # a folder under presets/
board = "russia"                    # optional: maps on one board share a leaderboard
backdrop = "backdrops/russia.jpg"   # optional: the leaderboard's background, inside the preset folder
format = "streak"                   # optional: streak (default), hedge or game, what !play starts on the map
threshold = 16000                   # optional: what a hedge streak's last 5 rounds must make
```

`default = "<map>"` at the top of the file picks the map a new channel starts on.

The provider is only a fallback: when GeoGuessr gives a round's pano, its id already says whose imagery it is.

A map without a `board` gets its own leaderboard. Put maps on one board when their runs are fair to compare, like the three whole-country Russia maps.

### Maps that cover one subdivision
```toml
region = "RU-TUL"     # the preset's id for it
format = "game"
series = "extensive"  # optional: !play lists a series in one line
```
A map with a `region` answers to every name the preset gives that subdivision, so `!play tula` and `!play kuban` both work. Such a map can't be played as a streak (there's only one answer), so it has to name another format.

## A preset
A folder with two files:

* `places.json` - every answer: a stable `id`, a `name`, `aliases`, and optionally `iso`, `wikidata` and a `group` for `!regions`. `!addalias` writes here.
* `preset.toml` - `level` (`subdivision` or `country`, what the answers are) and the `[wording]` players see: the help title, the `!map` link, what one answer is called.

Two presets ship: `russia` (federal subjects) and `countries` (every country, ISO 3166-1). To play another country's subdivisions, make a preset for it and point its maps at it.

Rounds are named by reverse geocoding (BigDataCloud), matched to the preset by ISO code or Wikidata id, so a preset should carry those where it can.
