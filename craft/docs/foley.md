# Procedural foley and soundscapes

The [foley package](../thrum_pipeline/foley/) turns a JSON cue list into original MIT sound effects. NumPy and SciPy run offline in the Craft environment. Rendering and inspecting a bank needs no sound device. A game cooks ordinary WAVs and decides when, where and how loudly to play each one.

## Try a small scene

From `world-builder/craft`, build the four cues and a stereo audition in [Covered Walk](../examples/foley/covered_walk.json).

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m thrum_pipeline.foley examples/foley/covered_walk.json --out workspace/covered-walk
.venv/bin/python -m thrum_pipeline.foley --verify --out workspace/covered-walk
.venv/bin/python -m unittest tests/test_foley.py
```

Compare `workspace/covered-walk/preview/passage.wav` with `workspace/covered-walk/sounds/shelter.wav`. The audition adds three distinct stone footfalls over a wind and rain loop. The stereo pan is a sketch of the scene. The separate mono files retain the freedom to place sources in 3D.

## Design a bank

Start with `format` 1, an `id`, a nonempty string `seed` and an array of `cues`. Use lowercase identifiers with an initial letter, then letters, numbers or underscores, up to 63 characters. Each expanded cue has its own random stream. Editing the start of the list leaves unrelated cues stable. To vary a single field recording, change the cue ID or adjust that voice's parameters.

| Cue field | Meaning |
| --- | --- |
| `id`, `takes` | One file named after the cue, or 2–16 variations suffixed `_1`, `_2` and so on. |
| `seconds`, `loop` | Duration from 0.1 to 60 seconds. A loop needs at least 0.25 seconds. The bank may contain up to 600 seconds across takes. |
| `level` | Target RMS in dBFS from −42 to −12. The peak ceiling may lower the result. Inspect the measured file levels in the manifest. |
| `volume` | Linear gain from 0 to 1 in review mixes and a suggested starting gain for the game. The WAV keeps its own level. |
| `voice`, `params` | One source with optional controls. |
| `layers` | In place of a single source, give 1–8 objects with `voice`, optional `params` and relative `gain` from 0.001 to 4. Each layer starts at unit RMS. |

Use the [stock voices](../thrum_pipeline/foley/voices.py) or register a callable with `build(recipe, output_path, voices={**VOICES, "my_sound": my_sound})`. A voice receives the sample count and a seeded NumPy generator and returns a finite, non-silent mono vector of that length at 48 kHz. Keyword-only defaults define its controls. Stock numeric controls span 0 to 1.

| Source | Controls |
| --- | --- |
| `water`, `wind`, `rain` | `swell` and `density` for water, `foliage` for wind, `density` and `canopy` for rain |
| `insects`, `frog`, `heron`, `colony` | `activity` for insects, `size` for individual calls, `birds` (boolean) and `density` for a chorus |
| `skiff`, `cart`, `workyard` | `motor`, `speed`, `bustle` respectively |
| `bell`, `door`, `creak`, `rope`, `ratchet`, `latch` | `weight` for bell and door, `tension` for wood and rope, `speed` for ratchet. The latch has no controls. |
| `foot` | `surface` accepts `wood`, `stone`, `mud` or `water`. |

An optional `mixes` array contains a review `id`, `seconds` and `tracks`. Each track names an expanded `cue`. Set `at` in seconds, `pan` from −1 (left) to 1 (right), and `gain` from 0 to 2. Looping tracks repeat for the rest of the mix. A clipping sum fails the build.

## Install and review

Add `--install path/to/game/assets/sounds` to a build or verification command. The installer copies only mono 48 kHz PCM16 WAVs. Keep each output directory paired with one game. Its `installed.json` records ownership so a subsequent install removes obsolete takes, preserves unrelated files and refuses to overwrite a modified delivery. Use the manifest as the inventory of active files when reviewing an existing build.

The manifest records SHA-256 digests, frame counts, peak and RMS, onset, boundary jump and total mono PCM bytes. Verification rereads every listed file. It catches corruption, silence, clipping, DC drift, loop discontinuities or untrimmed one-shot ends. The PCM byte count excludes the stereo auditions and any memory the running mixer may allocate.

The [Lowwater recipe](../examples/foley/lowwater.json) demonstrates two locations sharing sounds. From the studio root with Showcases mounted, run the following commands.

```sh
eval "$(./ws env)"
export THRUM_OFFLINE=1 CARGO_NET_OFFLINE=true
export THRUM_HOME="$PWD/projects/showcases/tmp/thrum-home"
cd projects/showcases/lowwater
./sound.sh
thrum check --cook
thrum listen --scene Reach --for 14 --all --out build/foley/reach.wav
thrum listen --scene Port --for 14 --all --out build/foley/port.wav
```

The generated manifest and two reference mixes live under `build/foley`. The game mounts local wildlife, dock activity and vehicle loops on world entities. Screen code changes their levels with weather, motion and shelter. Separate controls trigger footfalls, door use, boarding and the winch. To inspect an interaction, substitute `--plan file.json` for `--for 14`. A plan such as `{"seconds":10,"script":[{"key":"R","at":1},{"key":"W","at":2,"for":5}]}` walks into a squall. Compare clear and rainy takes. The listener reports clipping, inaudible events and masking. Use `--only sounds/step_mud_1` to isolate a suspect cue at its actual in-game level.

Synthetic calls suggest a habitat and do not identify a particular animal from a field recording. Listen to both the quiet sections and the busiest interactions before accepting a new bank. For one-shots, judge the onset and release. For loops, check repeated wraps as well as the first pass.
