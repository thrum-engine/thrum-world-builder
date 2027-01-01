# Bitterroot Gorge

Survey a 144 × 180 m sloping valley. The river drops 4.86 m from north to south. The store and haul road lie in a bend. Compare ordinary weathering, three spring floods, a stronger flash flood and an engineered refuge on the same banks.

## Run the study

In a landscapes checkout with the factory dependencies installed, use Node 24 and rustc. No engine, game checkout, asset library, provider keys or network are needed for this study.

```sh
export THRUM_OFFLINE=1
GROVE=factory/scripts/grove/cli.mjs
DEMO=factory/examples/flood
node "$GROVE" describe schema flood
node "$GROVE" --game "$DEMO" flood gorge "$DEMO/river-cases.json" --out tmp/runs/gorge
```

With a game-local install, run the underlying CLI directly so the sample can use its own game profile.

```sh
export THRUM_OFFLINE=1
KIT=".grove/runtime/$(node -p "require('./.grove/installed.json').revision")/factory/scripts/grove"
DEMO="$KIT/../../examples/flood"
node "$KIT/cli.mjs" --game "$DEMO" flood gorge "$DEMO/river-cases.json" --out build/grove
```

Read the returned `map` for the overall comparison. Each case has a `map` with low, mean, high and surge extents plus scour, deposition, debris stranding and ordinary-cycle wet fraction. Read the linked `report` for measurements and named local coordinates. The flash flood should cover the store and haul road. The raised case should clear both dry-access failures while retaining the same bank history. The low-stage berth warning remains.

Copy the cases file to change an event or add a branch. Keep `after` to continue a previous bed. Omit it to start from the original terrain and try a different channel. The site, viewpoints and layout stay untouched. To keep the example read-only, place `--out` outside its folder.

## Compare a seasonal river mouth

The same gorge can stand in for the final reach above a tidal inlet. Run this independent study from the landscapes checkout. For a game-local install, use the same `KIT` and `DEMO` as above and replace `"$GROVE"` with `"$KIT/cli.mjs"`.

```sh
node "$GROVE" --game "$DEMO" flood gorge "$DEMO/gorge-estuary.json" --out tmp/runs/gorge
```

Open `estuaryMap` to compare depth, current speed and the rise caused by the outlet height. In each `cases[].estuary.map`, follow the violet surface upstream until it meets the dashed low-sea surface. Both use the same inflow. In the high-sea case, the difference reaches 2 cm about 131 m from the mouth. After autumn runoff the influence shrinks to about 124 m even as total wet area increases. The extreme stress case reaches the store and cuts off the haul road. Check the coordinates and target height in `report.json` under that case's `estuary.recommendations`.

These are steady design studies for a single +Z channel. The `sea` value is absolute world Y, including on river terrain. Specify either a flow in m³/s or an upstream catchment. The latter spreads a fraction of rainfall evenly across the given hours. Holding the terrain fixed separates fresh runoff from tide, erosion and grading. `map` continues to show the four historical stages. None of these scenarios changes a running game's water.

## Walk the same valley with the public SDK

With the studio engine and verified landscape stock available, start in the studio root and choose an empty game folder. This creates a standalone first-person game. The study above still works without the SDK.

```sh
export THRUM_OFFLINE=1 THRUM_HOME="$PWD/projects/showcases/tmp/thrum-home"
eval "$(./ws env)"
GROVE="$PWD/world-builder/landscapes/factory/scripts/grove/cli.mjs"
GAME="$PWD/projects/showcases/tmp/bitterroot"
mkdir -p "$GAME"
node "$GROVE" init thrum gorge --game "$GAME"
node "$GROVE" sdk --game "$GAME"
(cd "$GAME" && thrum check --cook)
```

Walk with WASD, look with the mouse, use R to toggle rain and Shift+R to cycle high water, surge, low water and natural flow. In natural flow a river responds to catchment rainfall. The starter uses the three spring events of the `freshet` case. Its surface drops 3.591 m between the `spring` and `outlet` marks. At full surge the `start` mark on the store pad lies 0.49 m under water.

Grove emits `Water::channel` over the eroded elevation grid. Stations are local to the centred terrain in X and Z. Y is the surface at gauge zero. Stages are offsets in metres, so the river can flood its connected banks while retaining the fall of the valley. Keep this as the only water in the scene. The channel follows one continuous north–south profile. Split a longer or more complex course into reaches when the required station count exceeds 256.

The optional `worlds.gorge.horizon` in `world/production.json` continues the boundary in the picture only. `distance` controls the outer extent in metres, `relief` sets the ridge height scale in metres, and `forest` multiplies the observed tree density. Set `forest` to 0 for bare hills or omit `horizon` to skip the backdrop. `colour` optionally supplies the base soil reflectance as three linear RGB values from 0 to 1. The inner edge shares every delivered terrain height. The outer slopes and the trees beyond it have no collision or navigation. The SDK receipt reports triangle counts, species and bytes under `terrain.horizon`.

## Check a coastal game

The following recipes target the Lowwater showcase when it is mounted. From the landscapes checkout, run the comparisons against the live world recipes. The independent shallow channel should strand the skiff at low tide.

```sh
GAME=../../projects/showcases/lowwater
node "$GROVE" --game "$GAME" flood lowwater "$DEMO/reach-cases.json" --out tmp/runs/reach
node "$GROVE" --game "$GAME" flood lowwater "$DEMO/estuary-cases.json" --out tmp/runs/reach
```

In the seasonal study, compare `skiff` with `creek` just 5 m inland. Keep the deeper skiff berth usable at low tide. The creek point misses the specified 0.38 m combined draft and margin in two scenarios. The raised slip toe stays above storm water while the corduroy ford is too deep to wade. The 45 m³/s stress case exceeds the game's current-speed limit. Compare `flowM3s` and `deliveredM3s` before using that velocity field.

Ground may flood beneath a piled ferryhouse. After a current `grove sdk` delivery, check the actual walking surface using the named start and door anchors, the deck treads, a 0.10 m dry margin and a 1 m separation from the warden’s patrol.

```sh
node "$GROVE" --game "$GAME" drywalk lowwater "$DEMO/ferry-walk.json" --out tmp/runs/reach
```

A dry-walk failure still writes the report and side profile, then exits with status 1. Inspect the first failed site before changing the board heights or moving the patrol.
