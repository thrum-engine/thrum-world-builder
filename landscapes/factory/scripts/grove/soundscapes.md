# Give a Grove world a soundscape

In a new public SDK walk, add `"soundscape": {"preset":"mangrove"}` alongside `marks` in the relevant world in `world/production.json`. Run `grove sdk`, then `thrum check --cook`. Change the recipe and repeat. Grove preserves the game's controls and screen code.

The first bake uses the sibling Craft environment. With a standalone Grove install, point `THRUM_CRAFT` at a Craft checkout with its Python environment, NumPy and SciPy installed. The game ships ordinary mono WAV files. The compiler calls only the local offline foley package and uses no external sound library or service.

| Preset | Background | Local emitters |
| --- | --- | --- |
| `mangrove` | Sheltered water, wind, rain | Insects, frogs and waterbirds |
| `harbour` | Breaking wash, wind, rain | Waterbirds and activity at the market |
| `river` | Sheltered water, wind, rain | Insects and waterbirds |
| `forest` | Wind and rain | Insects |

The first listening area is around the `start` mark. The compiler searches a small set of positions using the site's wet fraction and flood connectivity when surveyed. A `market` mark attracts harbour activity. Without that mark or a survey, the fallback is a directional placement near arrival. For a long route, add sources at its other stops.

## Place a sound in the scene

This example moves the colony to a named landing and adds a second one farther down the bank. Use `[x,z]` in survey metres to follow the ground, `[x,y,z]` for an absolute point, or an existing anchor with an offset in its local frame.

```json
{
  "soundscape": {
    "preset": "mangrove",
    "sources": [
      {"cue":"frogs","at":{"anchor":"pier","offset":[-2,0,1]},"radius":22,"gain":0.33},
      {"cue":"frogs","at":[21,-13],"lift":0.4,"radius":30}
    ]
  }
}
```

A named source replaces that preset emitter. Additional sources of the same kind share one file and have slightly different playback speeds. Set `pitch` between 0.65 and 1.55 to choose a particular speed. A source's `radius` is the distance in metres at which it goes quiet.

Set `layers` to replace the entire background. For example, `"layers":["water",{"cue":"wind","gain":0.17},"rain"]` keeps the local emitters. Omit the preset to author everything directly. Stock cue names are `water`, `harbour-wash`, `wind`, `rain`, `frogs`, `insects`, `waterbirds`, `port-activity`, `cart` and `skiff`. The last two are fixed loops suitable for a distant road or marina. A moving or throttled motor belongs on the vehicle itself.

## Make another sound without writing a mixer

Give a cue a new lowercase name with optional digits or internal hyphens. Here a low mechanical beat and wind through a vent suggest a pump house.

```json
{
  "soundscape": {
    "layers": ["wind","rain"],
    "cues": {
      "pump": {
        "seconds": 8.7,
        "layers": [
          {"voice":"skiff","params":{"motor":0.42}},
          {"voice":"wind","params":{"foliage":0.27},"gain":0.35}
        ]
      }
    },
    "sources": [{"cue":"pump","at":[-15,4],"lift":1.2,"radius":38,"gain":0.31}]
  }
}
```

A custom loop combines up to eight Craft voices for 1–32 seconds. Voice gain balances the parts before normalization. The cue's optional `level` sets the target RMS from −42 to −12 dBFS, default −25. The separate playback `gain` on a source or background runs from 0 to 1. See Craft's `docs/foley.md` for voices and controls. Set a scene's `soundscape.seed` to choose another repeatable performance.

Use `response` on a background or source to control how it reacts. `steady` is the default for new cues. `wind` follows local gusts, `water` follows nearby connected water and the listener's height above it, `quiet` recedes in rain and `active` grows in rain. `rain` is reserved for a single background cue. The SDK places it on the ground and on roofs with separate positions and muffling, and supplies its own drops on leaves and water. Broad roof cover softens and muffles the background. Spatial emitters retain wall and door occlusion. A scene may have up to eight background layers and 24 specified sources, 32 in total including automatic sources.

## Review and reuse

From the game folder, listen without speakers or a window. Start in the first scene or pass `--scene` with its Rust name. Edit the timing for your approach to a doorway.

```sh
export THRUM_OFFLINE=1
mkdir -p build/audio
printf '%s\n' '{"seconds":14,"script":[{"key":"R","at":3},{"key":"W","at":6,"for":5}]}' > build/audio/storm.json
thrum listen --plan build/audio/storm.json --all --out build/audio/storm.wav --message-format json > build/audio/storm-report.json
```

Compare a dry walk with a squall and a covered interior. Use **Shift + R** on a surveyed waterway to step through water stages. Listen for clicks at loop joins and for one voice drowning out the rest. Inspect `content.report.worlds[].staging.sounds` in `assets/world/.grove.json` for cue names, positions, gain, response, frame count, asset paths and SHA-256 digests. The same receipt protects generated files under `assets/world/ambience/`. Changing placement, radius, pitch or gain reuses the PCM. A new performance, recipe or generator revision can bake new bytes.

Current starters include the listener and mixer even if the first recipe is silent. For an older or custom game, compare a fresh starter with your own code. Bring over the `Walker` shore fields, `hear_water` and its conditional scene hook from `src/rules.rs`, expose `pub mod world`, then install the `soundscape` frame function and acoustics in `src/lib.rs`. Keep your own camera and controls. The generated data adapter lives in `src/rules/world.rs`. In a custom game, the SDK still plays the placed loops at their base volume until you wire the responsive mixer.
