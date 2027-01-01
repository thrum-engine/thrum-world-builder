# Build a landing or port street

Start with the intended use and the ground survey. The [reference pack](reference-packs.md) can pin a silhouette, facade colours and the clearance to preserve in front of an entrance. A coding agent chooses the recipe and compares the release pictures with those inputs. The tools below need no provider credentials.

## Review a lot

From `world-builder/craft`, run the same asset CLI used for [other building families](asset-production.md). Each output directory belongs to a single job.

```sh
export THRUM_OFFLINE=1
python=.venv/bin/python
jobs=workspace/waterside
"$python" thrum.py asset waterside examples/assets/quayside.json "$jobs/draft" --draft
"$python" thrum.py asset waterside examples/assets/quayside.json "$jobs/quayside"
"$python" thrum.py asset waterside examples/assets/ferryhouse.json "$jobs/ferryhouse"
"$python" thrum.py asset frontage examples/assets/merchant-row.json "$jobs/merchant-row"
"$python" thrum.py asset frontage examples/assets/belltower.json "$jobs/belltower"
"$python" thrum.py asset wharf examples/assets/wharf.json "$jobs/wharf"
"$python" thrum.py asset rigging examples/assets/harbour-rig.json "$jobs/harbour-rig"
"$python" thrum.py asset shelter examples/assets/shelter.json "$jobs/shelter"
```

`--draft` still produces geometry and runs export gates. It omits beauty renders and the release receipt. For a fast lighting pass try `--size 256 --samples 4` in another directory. The regular job uses six 512 px panels at 16 samples each. Every run fingerprints the selected recipe, generator and relevant shared inputs, then checks the recorded output bytes before reusing a complete job. Keep existing work and choose a new directory when inputs change.

Review `kit/preview.png`, the full frames in `review/` and the editable Blender masters in `master/`. For a playable lot also inspect `access.json`, `adaptation.json` and `review/street-variants.png` when present. The access check sweeps the leaf through 91 poses, checks the closed obstruction, traces the clear opening and walks a body probe through the reopened stage. The arcade includes a 17-riser stair route. In-game colliders, navigation and sightlines still need a gameplay check.

## Choose an export

The examples share a 6.4 × 5.6 m site in XZ. The origin is at the centre of the finished floor. Y is up, the front faces +Z, the entrance is [0, 0, 2.8] and the approach target is [0, 0, 4.15]. Preserve room for roof edges and frontage projections separately from the wall footprint. Store these poses with the lot and transform every child by the same yaw. Recentering a mesh at its bounding box moves the door, piles and lights.

| Recipe | Runtime choice | Use |
| --- | --- | --- |
| [Ferryhouse](../examples/assets/ferryhouse.json) | `ferryhouse.glb` or `ferryhouse-raised.glb` plus `door.glb` | Timber ticket office, tide board, shutters, stove, benches and counter. The raised model adds piles, bracing and a gauge. |
| [Quayside](../examples/assets/quayside.json) | `quayside.glb` plus `door.glb` | Enterable shop with an upper floor. Alter awning, limewash, roof tile, balcony and eave in the recipe. |
| Same two recipes | `<id>.level.glb` | Alternative level export with light and room marks. Avoid loading the same architecture or door twice. |
| Same two recipes | `<id>-shell.glb`, `quayside-coral.glb`, `quayside-indigo.glb` | Sealed, single-draw alternatives. Each street variant has the same plot and an independent appearance. |
| [Merchant row](../examples/assets/merchant-row.json) | `merchant-row.glb`, `customs.glb` | Sealed sail loft with a balcony, planters and dormers or a lower customs hall with striped awnings. |
| [Bell tower](../examples/assets/belltower.json) | `belltower.glb` | Sealed civic landmark. Set its static clock with 24-hour `time`. Use the exported bell and lamp positions for spatial sound and light. |
| [Wharf](../examples/assets/wharf.json) | `stall.glb`, `stall-tea.glb`, `stall-sailcloth.glb`, `mooring.glb`, `crate.glb`, `keg.glb`, `rope.glb`, `fender.glb`, `lantern.glb` | Place ground pivots on the deck. Snap hook pivots to sockets. |
| [Harbour rig](../examples/assets/harbour-rig.json) | `schooner.glb`, `cutter.glb`, `signal.glb`, `festoon.glb`, `net.glb`, `trade.glb` | Two sailing vessels with furled sails, a signal mast, overhead lights, drying net and a wall sign. |
| [Storm shelter](../examples/assets/shelter.json) | `board-light.glb`, `barometer.glb`, `dispatch.glb`, `vest-rail.glb`, `refuge.glb`, `radio.glb`, `tea.glb`, `bedroll.glb`, `mat.glb` | Five wall fittings and four surface pieces. Includes mounting points, a warm light, a radio channel and a dial pressure. |

Use the authoritative `manifest.semantics` after publication. Place the closed leaf at its bottom centre in `doors[].at`. The physical hinge in `doors[].hinge` lies at [−0.7, 0, 2.8] with a +90° inward turn. The two main levels share a 1.4 × 2.25 m door size. Names such as `door.glb` are relative to their owning kit. `street` maps variant filenames to style and height. Sealed fronts have `enterable: false`. Use separate simple collision for blocked walls.

### Fit an elevated landing

Read the site once and reserve a new kit name. From `world-builder/craft`, use one of the following sources. The first uses an existing SDK anchor, the second surveys coordinates directly in the current world, and the third uses a [bed range and local river levels](../../landscapes/examples/foundations/river.json) before the game exists.

```sh
grove=../landscapes/factory/scripts/grove
game=../../projects/showcases/lowwater
node "$grove/kit.mjs" fit ferryhouse --as wharf-landing --assets ../../assets \
  --game "$game" --world lowwater --anchor ferry --out "$jobs/landing" --build
node "$grove/kit.mjs" fit ferryhouse --as other-landing --assets ../../assets \
  --game "$game" --world lowwater --at 14,-10 --yaw 0 --out "$jobs/other"
node "$grove/kit.mjs" fit ferryhouse --as river-landing --assets ../../assets \
  --survey ../landscapes/examples/foundations/river.json --out "$jobs/river" --build
```

The [fitter](../../landscapes/factory/scripts/grove/fit-foundation.mjs) writes `site.json`, `recipe.json` and a proof of their hashes. Repeating an unchanged job verifies the existing bytes. `--build` also invokes the offline Craft compiler, verifies the resulting survey profile, and for game sites checks the release against the SDK's foundation solver. Inspect `job/review/gauge.png`, `job/kit/preview.png` and `job/access.json` before publishing `job/kit/kit.json`. These commands leave the source kit and the game unchanged. The portable tool can plan without a Craft installation.

The floor clears the peak surge across the footprint and every pile by `hydrology.freeboard`. This timber frame accepts 1–5 m posts, at least 0.37 m of freeboard for the beam and gauge, and at least 0.72 m of bed clearance for cross-bracing. Use `--embed` and `--clearance` in metres to tune the bearing and brace requirements. The fitter rounds the pile cut up to a centimetre after adding the required embedment below the lowest sample. Shorter buried lengths leave the visible floor height unchanged. For example, 1.41 m from floor to bed and 0.40 m of embedment call for 1.81 m posts.

Real surveys use the gauge position for its water marks and test each bearing's flood threshold and local levels before adding wet wood, moss and mineral or salt staining. This avoids marking sheltered piles behind a levee. Where the bank covers a water mark the staff ends at the bank. For a planning range, `bed_m` gives the lowest and highest heights in world metres. Coastal stages are absolute. River stages are offsets from `datum_m`. Range planning assumes an exposed column at the deepest bed and uses the highest bed to limit bracing. Survey individual positions before release on sloping water or behind barriers.

### Author a fixed water envelope

Convert world levels to local heights by subtracting the proposed floor. With the floor at 1.93 m, water at −0.50, 0, 0.62 and 1.55 m becomes `low_m=-2.43`, `mean_m=-1.93`, `high_m=-1.31` and `surge_m=-0.38`. These levels belong to the example brief. The generator uses that envelope to build the scale, colour bands and cross-bracing. Omit `tide` for ordinary supports. With a tide envelope, specify positive `embed_m` and provide enough `pier_depth` for the low water and embedment.

Read `semantics.tide` or the authoring job's `scene.json` under `site.tide`. Transform every `piles_xz_m` into world space and sample the bed at each of those points. Subtract the finished floor from each sample. Require all values to lie between `bed_min_m` and `bed_max_m`. The 4.2 m example piles allow −3.8 to −0.34 m and leave 0.38 m freeboard at the specified surge. Fit stairs or a gangway to the surveyed approach independently. These bounds test visual seating and clearance for the game.

### Replay water marks

The [ferryhouse](../examples/assets/ferryhouse.json) and [mooring](../examples/assets/wharf.json) recipes contain `water_history`. Heights are metres relative to the model pivot. The raised model wears a 17-year finish fitted to nine pile bearings. The dry control is `ferryhouse-piles-dry.glb`. The wharf's clean `mooring`, `mooring-port` and `mooring-estuary` share a pivot and fender socket. The latter two put the peak storm line at +0.20 m and +0.63 m.

Run from `world-builder/craft` with the published library. Each command writes a fresh review folder. The source models stay unchanged.

```sh
export THRUM_OFFLINE=1
for part in landing mooring
do
  .venv/bin/python -m thrum_pipeline.buildings.city.exposure "examples/exposure/$part.json" \
    "workspace/waterside/inspect-$part" --assets ../../assets
done
THRUM_TEST_KITS="$PWD/../../assets" .venv/bin/python -m unittest tests/test_exposure.py -v
```

Inspect `comparison.png`, `dry.glb`, `weathered.glb` and `report.json`. The report records each local water column, source SHA, measured topology, vertical resolution and validation results. The supplied landing brief reproduces the release. Change age, shelter or splash reach in a copy to compare a different history. Use `--measure-only` to skip rendering. To replace the recorded column with a current survey, append `--game ../../projects/showcases/lowwater --world lowwater --anchor ferry` on the landing run. For a bollard, use the actual deployed member name in the copied brief and the matching world and anchor. The SDK receipt must match the current kit and terrain.

The finish samples stationary, upright faces on rectangular or turned stock. Each strip specifies its material, size, height interval and source material or atlas tile. Only full rectangular sides accept `focus`, which reallocates buried pixels to the ordinary high-water fringe. The example uses 624 samples per metre at that fringe and 21 underground. A covered bearing can have a separate shelter value. The pass limits persistent shell clusters to connected coastal water between the bed and ordinary high water. River deposits, short storm marks and contact abrasion use separate masks. Colour, normals and roughness are baked. The wear remains fixed as live water rises. To publish changes, update the original asset recipe and repeat the normal Craft build, access and preview checks. A fitted foundation's measured bearings supersede the fixed bank.

### Furnish and check a room

The [keeper's office plan](../../landscapes/examples/frontages/keepers-office.json) adds nine fittings to the `ferry` building anchor. Append its `worlds.lowwater.props` array to a game with that building. Each fixture travels with the building's floor and yaw. A wide covered task light above the tide board supplements the existing desk lamp. The instrument needles and radio channel are static design choices. To change the enamel, light output, pressure reading or channel, edit a copy of the [shelter recipe](../examples/assets/shelter.json) and rebuild the family. Each compact model packs the individual metal and roughness values, including the enamel and brass, in a single draw.

Run the following checks from `world-builder/craft` with the published library. They work with a standalone plan or a game's current `world/production.json`.

```sh
export THRUM_OFFLINE=1
.venv/bin/python thrum.py asset room examples/rooms/keeper.json workspace/waterside/room-review \
  --production ../landscapes/examples/frontages/keepers-office.json --assets ../../assets
THRUM_TEST_KITS="$PWD/../../assets" .venv/bin/python -m unittest tests/test_room.py -v
```

The [room brief](../examples/rooms/keeper.json) selects the building kit and one access-checked model, fixture ids, a floor route, an optional minimum `lane_m` and camera poses. Use local SDK coordinates throughout. A wall pivot faces +Z with the back at Z=0. Ground pivots include desktop and bench pieces with the bottom at Y=0. Each member's `bearings_m` records local witness points on that support. The installer uses the same SDK resolver and release pins as the game.

Open `sheet.png` for the six offline views and `room.json` for mounting gaps and clearance. The inspection reloads the actual exported GLBs. It checks each fixture against the other objects and the building, verifies the support witnesses within 2 mm, sweeps each leaf in steps of at most one degree and samples walking clearance every 7 cm. The central route must retain at least 1.2 m of width at the sampled heights and 2 m of headroom. The keeper's office retains 1.224 m at the narrowest sampled cross-section, with 2.272 m of headroom. Add `--measure-only` for a faster pass during layout.

Start with rough depths on a wall or approximate heights on furniture. Add `--fit-mounts` to snap them. The default reach is 18 cm in either direction. A value such as `--fit-mounts 0.06` limits the search to 6 cm. Each selected fitting must have a direct local building anchor and no attached children. Yaw and lateral placement stay as authored. Wall pieces move perpendicular to the back face. Bench and floor pieces move vertically.

The fitter checks every bearing, including support between ray samples such as proud seams under a mat. It serialises the offsets, validates the SDK schema again, reloads the result and repeats the room tests. On success it writes a candidate `production.json` alongside the review and records each shift in `room.json`. A failed fit leaves no candidate. The original source stays untouched. Review the diff before adopting the candidate.

Use individual, building-relative props with recorded bearings on fixed building geometry. The room check covers the selected interior. Recheck animated fixtures, the actual outdoor approach, characters and screen exposure in the game. The offline camera uses studio lighting and a neutral exterior.

#### Transfer the fittings upstairs

The [chart desk draft](../examples/rooms/chart-draft.json) uses the same shelter kit in the quayside shop. Its four pieces face the opposite way and start a few centimetres from their mounts. From `world-builder/craft`, run the fitter in a fresh directory, then check the saved coordinates without snapping.

```sh
export THRUM_OFFLINE=1
job=workspace/waterside/chart-review
.venv/bin/python thrum.py asset room examples/rooms/chart.json "$job" \
  --production examples/rooms/chart-draft.json --assets ../../assets --fit-mounts --size 592 --samples 8
.venv/bin/python thrum.py asset room examples/rooms/chart.json "${job}-replay" \
  --production "$job/production.json" --assets ../../assets --measure-only
```

Inspect `sheet.png` and both `room.json` reports. The desk pieces move down 43.8 mm and the wall pieces move toward the window piers by 71.8 mm. The route covers the upper room. The building's own access check covers the stairs. After review, append the **fitted** `worlds.port.props` array to an existing production file. Keep `customs-r04` open with the enterable `quayside` kit or change the building anchor in both inputs and refit. The example contains only the room additions. It does not define the district.

### Populate a market

Use the [settling tool](../../landscapes/docs/settling.md) for controlled gravity, stacked cargo, reserved paths, and contact previews on surveyed decks and terrain.

Place the stall on the widest level pad, keeping its `shopper` and `vendor` sockets clear. Transform the stall's `lamp` socket into world space, hang the lantern at that point and use its local `point_light` anchor. At the quay edge, snap a fender to `mooring.sockets.fender` at [0.319, 0.852, 0] relative to the mooring post. Move the next cargo crate up by `crate.sockets.stack`. Each member records its support type, local bounds, clearance radius and triangle cost.

The [market and mooring example](../../landscapes/examples/frontages/quay-market.json) is a small `world/production.json` recipe. Its 3 m row alternates the same 2.6 × 2.462 × 1.35 m bay across three trades. The canvas, valance, sign and goods vary. A 6 m string of lights runs from the first signal mast's `line` socket to its own `end` socket, with the second mast offset down by 4.408 m. Adapt the coordinates and decking height to your site.

### Berth a vessel

The cutter and schooner have waterline pivots, with the bow on −Z. Give the SDK the surveyed coast and an XZ location. It checks clearance across the hull at low tide and places the hull and its attached props at the local waterline. The cutter needs 1.08 m of connected depth and the schooner 1.42 m. Leave room for bowsprits, rigging and boarding using the conservative `berth_m` envelope and local `bounds_m`. A `port-fender-aft` or `starboard-fender-bow` socket accepts a wharf fender. Lanterns and cargo use `lamp`, `cargo-port` and `cargo-starboard`. These are moored scenery vessels. Use the mechanical skiff kit for a driven boat.

## Publish a reviewed job

The [v2 publisher](../../contracts/README.md) consumes only `kit/kit.json` and its declared payload. The following example writes to a review library from the same Craft working directory.

```sh
publisher=../landscapes/factory/scripts/grove/kit.mjs
library=../landscapes/tmp/review-library
node "$publisher" publish "$jobs/ferryhouse/kit/kit.json" --out "$library"
node "$publisher" resolve ferryhouse --kind building --out "$library"
node "$publisher" verify "$library"
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_waterside.py -v
```

For a new design, copy the published `recipe.json` to an authoring directory and run the same command with the edited recipe and a new job path. Source geometry, working files and private references stay outside the release.
