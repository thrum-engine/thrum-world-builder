# Small craft, street vehicles and jointed props

The authoring recipes make original glTF geometry and PBR finishes. The kit is the source of dimensions, names and attachment transforms for the route and mechanism probes. Coordinates are metres, +Y up, local −Z forward. Pivot positions are local to the body, or to the moving part when listed on that part. Quaternion components are in XYZW order. Positive yaw rotates about +Y.

| Kit | Origin and moving parts | Useful sockets and limits |
|---|---|---|
| `skiff` | Waterline datum. A 4.2 × 1.6 m two-seat launch with fixed outboard, tether, cleat and tiller | `seat-helm`, `seat-passenger`, `helm`, `boarding`, `transom`, `propeller`. Draft 0.20 m. Design clearance depth 0.38 m includes the lower unit. |
| `delivery-cart` | Suspended body at rest 0.50 m above the road. Four independent instances of `wheel.glb` with radius 0.29 m. Wheelbase 1.96 m and track 1.24 m | `seat-driver`, `seat-passenger`, `steering`, `cargo`, `step`, four named hubs. Front steering, rear drive, 0.144 m suspension travel. |
| `dock-winch` | Fixed base with separate `rotor.glb` at `drum`. Revolute joint `crank` | `bearing-left`, `bearing-right`, `handle`, `fairlead`. Read `joints[0].axis` and the rotor-local grip. Maximum 2.8 rad/s. |

## Build and review

From the landscapes checkout, generate the family in a temporary directory, inspect each six-view `preview.png` and verify a local staging library. The generator accepts a single ID or `all`. Change `seed` for the timber grain. Change `palette` with sRGB colours from the finish names in `finish.mjs`. Levels 0–2 are individual builds, each with the same sockets. Give each alternate build its own directory.

```sh
export THRUM_OFFLINE=1
GROVE=factory/scripts/grove
OUT=tmp/runs/harbour
node "$GROVE/machines/index.mjs" all --out "$OUT/kits"
node "$GROVE/machines/index.mjs" skiff --out "$OUT/variant" --recipe '{"seed":105,"palette":{"teal":"#435e84"},"lod":1}'
for id in skiff delivery-cart dock-winch
do
  node "$GROVE/kit.mjs" publish "$OUT/kits/$id/kit.json" --out "$OUT/library"
done
node "$GROVE/kit.mjs" verify "$OUT/library"
node "$GROVE/machines/cycle.mjs" --kit dock-winch --assets "$OUT/library" --turns 2 --out "$OUT/crank.json"
```

The local publisher and its schemas live in the workspace. A portable Grove runtime can generate a package and run the probes against an existing verified library. A mechanism sweep compares each triangle’s projected intervals along and around the actual bearing axis, including between sampled angles. A separated interval proves clearance. Overlap is a conservative warning. Check `sweep`, shaft runout and `travel` in metres with the sampled grip path.

## Check a route

Give the game a `world/routes.json` or use `--requests FILE`. A named deck ends in a berth, with its last centre point at the landing. The planner uses actual hull and boarding socket positions. Speed is m/s. Optional `yaw` and `endYaw` are radians. Set dock `maxStep` and `wadingDepth` to the boarding action's tolerances. The defaults are 0.23 m and zero. The horizontal boarding gap limit is 0.75 m.

```json
{
  "schema": 1,
  "worlds": {
    "lowwater": [{
      "name": "reach", "kit": "skiff", "speed": 4.7,
      "start": [2.4,-3.5], "end": [-4,-56], "yaw": 0,
      "dock": {"id":"ferry-pier","which":"start","maxStep":1.15,"wadingDepth":0.68}
    }],
    "port": [{
      "name":"customs","kit":"delivery-cart","speed":6,
      "start":[-22,20],"end":[33,61]
    }]
  }
}
```

```sh
GAME=../../projects/showcases/lowwater
for stage in low mean high surge
do
  node "$GROVE/machines/routes.mjs" --game "$GAME" --assets ../../assets --tide "$stage" --out "$OUT/$stage"
done
```

Use `--world ID` for one site. Use `--survey` to try an early layout before delivery. This early pass knows the authored deck envelopes and building plots but lacks the delivered kit shapes and planted obstacles. Once the SDK has delivered a site, the default probe verifies the receipt, reads the 0.1 mm fixed-point height grid and placements, and resamples flood connectivity on those triangles. The cart follows the connected street graph. The boat searches for a channel with sufficient depth around the hull.

Each `*.routes.json` includes the accepted stations and controls, socket positions at both ends, nearest hazards, minimum clearance, failure coordinates and a matching PNG. The route runs at 60 fixed steps per second using pure pursuit. Solid clearance uses conservative oriented envelopes and is capped at 4 m. These checks guide steering and siting. Rehearse the accepted trip with the actual game motor and its controls.

After checking `ok`, pass `--waypoints FILE.rs` to write the public SDK playtest's world-space targets. Use a fresh or generated path. A failed route does not emit a new waypoint set.

## Form studies

The study used the [Skaneateles skiff](https://www.woodenboat.com/register-wooden-boats/skaneateles-1900), [early electric delivery vehicles](https://www.oldclassiccar.co.uk/electricvehicles.htm) and [a ship’s hand winch](https://commons.wikimedia.org/wiki/File%3AShip%27s_hand_winch_%2824802243654%29.jpg) as visual references. Geometry, materials, texture maps and preview images are generated locally. No reference pixels are included.
