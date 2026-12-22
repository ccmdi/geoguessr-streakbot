# Maps and presets
Maps are in `maps.toml`. Each map uses a preset from `presets/`, which has the list of possible answers (e.g. countries). You can change both paths with `MAPS_PATH` and `PRESETS_PATH`.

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
format = "streak"                   # optional: default format, streak (default), hedge or game
threshold = 16000                   # optional: minimum score over the last 5 rounds in a hedge streak
```

`default = "<map>"` at the top of the file sets the map new channels start on.

`provider` is only a fallback. It's used when GeoGuessr doesn't give a pano ID for the round.

A map without a `board` gets its own leaderboard. Maps of similar difficulty can share one, like the three Russia maps on the `russia` board.

### Maps that cover one subdivision
```toml
region = "RU-TUL"     # the preset's id for it
format = "game"
series = "extensive"  # optional: groups maps into one line in !play
```
You can `!play` these maps with any alias of the subdivision, e.g. `!play tula` or `!play kuban`. They can't be played as a streak (there's only one answer), so you have to set `format` to something else.

## A preset
A preset is a folder with two files:

* `places.json` - All possible answers. Each has an `id` (don't change it later, rounds are saved with it), `name` and `aliases`, and optionally `iso`, `wikidata` and a `group` for `!regions`. `!addalias` saves here
* `preset.toml` - `level` (`subdivision` or `country`) and `[wording]`, which is the text players see (the help title, the `!map` link, what to call an answer)

The bot comes with `russia` (federal subjects) and `countries` (ISO 3166-1). To play another country's subdivisions, make a preset for it and set it as the `preset` of your maps.

The answer for a round comes from reverse geocoding (BigDataCloud), and is matched to the preset by ISO code or Wikidata ID. Make sure to include at least one of those for each answer.
