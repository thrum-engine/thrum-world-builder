# Thrum Environments · game guide

Grove is a headless toolchain for making and revising places in an existing game. A fresh agent can pick up that game by reading its brief and inspecting the project. Let the developer choose what the player should experience. Use the scripts to make, check, cache and deliver it. The game owns its decisions. Rebuilding the samples needs no chat transcript, paid API keys or editor plug-in. The engine sections describe the separate runtime requirements.

## Install into an existing game

Extract the archive. From the extracted folder run the commands below with an **existing game directory**. Use Node 24 and npm. The installer writes an isolated runtime, a launcher, three short agent skills and this guide. It verifies the package and checks for local edits before replacing its own files. Install from a trusted source and check the archive digest separately.

```sh
node install.mjs "/path/to/game" --dry-run
node install.mjs "/path/to/game"
cd "/path/to/game"
node tools/grove.mjs doctor
node tools/grove.mjs --help
KIT=".grove/runtime/$(node -p "require('./.grove/installed.json').revision")/factory/scripts/grove"
```

npm needs access to its registry on the first install or a warm cache with `--offline`. The lock, platform-specific libraries and receipt live in the game's own `.grove` directory. Reinstalling the same release is safe. Updates are versioned. Keep the installer available for a teammate or a clean machine. The ignored runtime directory is regenerated on install. Keep `grove.json`, the game's `world` files, overrides, picked IDs and referenced art under the game's revision control. Treat `build/grove` as disposable, retaining the review evidence you need.

From the Thrum Environments checkout use `node factory/scripts/grove/cli.mjs --game /path/to/game` in place of the launcher. `npm run bundle` creates an installer in `dist/` using the pinned sources and starter templates. The archive excludes third-party engines, downloaded dependencies, API credentials, captures, prior builds and stock reference photos.

## Start from a playable landscape

Run `init` once in a game without a Grove profile. Select a single world, `both` for the original pair or `all` for all four. Omitting the selection keeps the original pair. Choose `thrum`, `godot` or `preview` for the host. A preview project can plan and build without an engine.

| Selection | World | First thing to try |
| --- | --- | --- |
| `river-bend` | River Bend | Retain the marked fir while changing the stand around it. |
| `cinder` | Cinder Reach | Inspect the route between basalt columns and the thermal collectors. |
| `canyon` | Sundial Canyon | Follow the dry wash. Look for beavertail cactus on the warm slope and take the spur beneath the rock face. |
| `alpine` | Kestrel Tarn | Walk the lake shore. Turn uphill to a level camp above the meltwater. |

```sh
node tools/grove.mjs init thrum all
node tools/grove.mjs blueprint canyon
node tools/grove.mjs edit canyon show
node tools/grove.mjs craft species beavertail
node tools/grove.mjs blueprint alpine
```

The two trail worlds install their own `world/biomes/<id>.json`, terrain, layout and trial files. The canyon also installs `world/species/beavertail.mjs`, a solid surface in `world/art` and its provenance in `world/rights/species`. The module runs as game code when building or inspecting the species. Keep the files together in version control. The original pair installs no game-local species.

With the Thrum checkout and cooker configured, run the following from the same game.

```sh
node tools/grove.mjs deliver alpine
node tools/grove.mjs native alpine physics --walk
node tools/grove.mjs native alpine stills --light golden
node tools/grove.mjs native alpine play --light golden
```

In either new world, `camp-spur` connects the main path to the centre of an empty 6 × 5 m pad. Edit `world/grove/<id>.layout.json` to move the camp and its trail endpoint together. The game owns their positions. Check `paths`, `pads` and `conflicts` on the blueprint, then check the delivered ground. Replace the pad with an `embed` to fit a building and an approach.

The automatic walking check prefers a long authored path when the first 68 m clear the player, water and camera tests. It tries other paths and searches the banks and interior if needed. The settings file `world/<id>.thrum.json` or `world/<id>.godot.json` controls a directed camera visit independently. Revise its opening, visit and look targets when moving the route.

### Check a directed walk

The `visit` array in a camera settings file names places the player must reach in order. For example, use the alpine starter after `deliver alpine`.

```sh
node tools/grove.mjs describe schema visit
node tools/grove.mjs native alpine physics --settings world/alpine.thrum.json --walk --map
node tools/grove.mjs browser alpine measure --benchmark 1320
```

In a Godot game, run `node tools/grove.mjs native alpine physics --settings world/alpine.godot.json --walk --map`. Without `--settings`, Godot tests landmark contact and an automatic walk. Thrum defaults to the world's Thrum settings. Omit `--walk` to sprint. These headless checks allow up to 120 simulated seconds per route.

Add `--map` to either directed run for `visit.png` in the reported `out` directory. The orange line follows the measured foot. Rings mark the requested areas and the numbered dots mark actual arrivals. Read the foot height below the table to see how a crossing or steep step affected the player. The background shows the terrain and water level beneath structures. The distance uses the engine's odometer. Thrum measures horizontal travel and Godot includes height changes.

The array in `steps.json` records `[x,y,z]` metres at tick zero and at every fixed step. Index it with `arrival.tick`. Compare its digest to `summary.stepsHash` and each numbered map to `summary.sheets[].hash`. Longer visits keep the whole track on each sheet and label up to 12 stops at a time.

```json
{
  "opening": {"name": "Opening", "yaw": -15, "pitch": 11, "fov": 61},
  "visit": [[15,11,0.36], [13,3,0.85], [8,-4,0.85], [13,3,0.85], [15,11,0.36]]
}
```

Use 1–128 stops in `[x,z]` or `[x,z,radius]` metres. The default radius is 1.5 m and the minimum is 0.36 m. Leave at least one stop outside the opening radius. The path solver tries a half-metre grid and retries difficult passages at 25 cm and 12.5 cm. It checks clearance, water, visible obstacles and footing on each leg. Smoothing keeps each required turn inside its circle. Two stops can share a point. Crossing the finish on an earlier leg of a loop does not complete the walk.

Check `summary.checkpoints` after native physics. Each entry gives the requested `target` and `tolerance`, the point index `knot` and the measured `arrival`. Its `at` is the foot's horizontal position on the recorded `tick` and `offset` is the distance from the target in metres. A stop at the opening can have tick zero. In a browser measurement, `stops` gives the reached and total counts. Inspect `measure.json` for each measured position. Pending stops have `arrival: null`. Use a longer measurement to finish the route before comparing it.

On failure, the zero-based path `visit/2/2` identifies the third stop's radius. `VISIT_UNREACHABLE` reports the closest searched position and distance. Inspect the slope and the gap between obstacles before changing the route. Search limits can miss a passage. Keep the game's chosen trees and authored terrain intact.

## What a fresh chat can do

In a chat at the game root, ask for a location, show a reference or specify a change. The installed skills are `build-game-world`, `build-asset-family` and `review-game-asset`. For example, “I want to hear the water before I see it. Keep the old leaning fir and open a view to the opposite bank when I come around it.” Inspect the game’s camera height, handling, speed, art and texture scale. `doctor` suggests local evidence and reports tool availability. Check actual controller and art sources before adopting any sample values.

| Intention | Useful entry point |
| --- | --- |
| Find something the game already has | `node tools/grove.mjs list evergreen`. Set `GROVE_LIBRARY` to an optional second library root. |
| Bring a reference | `node tools/grove.mjs reference /path/to/image.png "Cold morning, deep water and a warm opening"`. Local analysis captures identity, intent, colour and composition cues. The agent interprets the scene. No image is silently sent to a service. |
| Create a family | `node tools/grove.mjs asset fir` or `asset ./my-family.json`. Look at the GLBs and their reduction data. |
| Save it for reuse | `node tools/grove.mjs adopt ./my-family.json`. Searchable game recipes live under `world/families`. A world can name a relative `canopyBrief`. |
| Screen a family's LODs | `node tools/grove.mjs outlines fir fir-2,fir-4`. Add `--world river-bend` to inspect the assembled family, including distance cards. |
| Bring ground materials | `node tools/grove.mjs material gravel ./base.png ./normal.png ./orm.png` prints a surface entry for the game. |
| Inspect in 3D | `node tools/grove.mjs review fir fir-2,fir-4`. Use `--world ID` after a build to see the in-world kit from low, high and close views in the review studio. |
| Start from an example | `node tools/grove.mjs init godot both` or `node tools/grove.mjs init thrum river-bend` in a game without a Grove profile. This adds sample data and keeps the host's own main scene. |
| Use the site's survey | `node tools/grove.mjs terrain river-bend`. Generate relief or supply a hashed elevation grid. |
| Populate and validate | `node tools/grove.mjs build river-bend`, then `check river-bend`. `deliver` includes the checks. |
| Check a habitat or find sites for the game | `field river-bend` surveys the world. `why river-bend 26 16` explains a point. `place river-bend ./visits.json --map` publishes game-owned points and a review map. |
| Test outside the game | `preview` and `evidence` use Three.js. `portable` writes a static glTF patch. |
| Ship to the game under test | `deliver` follows the game profile. `attach` supplies a Rust or Godot binding. `browser … export` supplies a WebGPU package. Verify with the game’s actual controller. |

Each command prints JSON or a result path. Use `--out` to isolate alternatives and `--reverse` to challenge build-order dependence. Retain the output directory from a run if you need to compare it later. The same seeds, inputs, code, platform and locked tools are the replication boundary. Reuse retained provider bytes. External model generation itself is not deterministic.

### Discover the installed contracts

```sh
node tools/grove.mjs describe
node tools/grove.mjs describe command blueprint
node tools/grove.mjs describe schema terrain
node tools/grove.mjs describe schema feature
node tools/grove.mjs describe biomes
node tools/grove.mjs describe species cedar
node tools/grove.mjs describe assets cedar
node tools/grove.mjs describe tools
```

Each call prints one JSON value. It works before `init`, runs no game modules or external programs and writes no game files. A command record gives its forms, examples as argument arrays, related schemas and flag types. A boolean is a switch. A string consumes one argument, even for a numeric setting. Substitute your actual files, world IDs and edition keys. `game` signals a required Grove profile. `writesProject` includes optional changes to game inputs or active bindings and excludes disposable build outputs. `mayImportSpecies` marks commands that can run selected game JavaScript. Only build trusted modules.

`describe schema` returns a dictionary of Draft 7 JSON Schemas. A single named schema is directly consumable by an editor or validator. The `species` and `atlasGroups` contracts cover data exports. The `blueprint` contract describes the output. The other contracts describe inputs. Each feature example stands alone. Check names, relative files, terrain, collisions and budgets through the actual commands. Coordinates are `[x,z]` metres, north toward negative Z, except for `[z,x]` river knots. Enter yaw in degrees. Saved tree choices use radians.

`describe assets` separates procedural families, [rock and log stamps](#take-a-rock-or-fallen-log), [trail props](#take-a-trail-prop), game paths and the local MIT library. Set `THRUM_ASSETS` to the library directory when it isn't beside the generator checkout. `hit` checks the current generator fingerprint and loads every variant or prop level. `fallback` means the cached asset cannot be used. `standalone` is a checked independent kit. `unresolved` needs a species definition from outside the stock registry. No library is needed to generate stock content. Tool paths indicate installed files. Test the actual adapter before promising a working target.

### Handle a failed command

On failure the CLI exits nonzero. Read the last JSON error on stderr. Progress and report paths already printed on stdout can still be useful. `describe schema error` defines the record. In process, `run` rejects and `diagnostic(error)` in `problems.mjs` returns the same fields.

```json
{
  "code": "PATH_WATER",
  "path": "paths/ford-trial",
  "actual": 0.14346130586862565,
  "limit": 0,
  "suggestion": "Reroute onto land or mark a shallow ford and check the player wading limit.",
  "at": [-8, -11],
  "unit": "m",
  "message": "ford-trial enters water at -8,-11; mark a ford or reroute"
}
```

`path` identifies a file, an argument or a logical ID such as `features/jetty/support`. Logical IDs survive array reordering. `at` is the measured position in `[x,z]` metres. A value or limit may be `null` when the command has no measurement. For device limits the unit can be bytes even when the profile stores MiB. Grade is rise divided by run. Read `more` for additional failures from the same check and `report` for the retained evidence. Keep the game's chosen limits in force while correcting the content.

A successful `blueprint` can still contain `issues` or `conflicts`. Use these to revise the plan. A failing `check` blocks delivery even when the coarser survey was clean.

## Improve a family, then replace it across a world

A world and a single-family build share the same compiler, sources and review. Fix the recipe, generator or locked input where the defect starts. Build at the game's scale. Keep the chosen range of variants, world seed and deliberate edits alongside the brief. The runtime can replace every occurrence through the registry. Hand changes to the generated meshes or placement pages disappear on rebuild.

Run `node tools/grove.mjs asset alder` to export one plant family. Open `family.json` in the printed `family` folder. Each species level lists the self-contained GLB size in `glbBytes`, the geometry size in `bytes` and Thrum's estimated distant image payload in `cost.viewBytes`. Count that payload once per distinct model. The GLB keeps the embedded textures at their source texel density and trims unused atlas strips when safe. Preserve the normalized `_WIND` bytes when importing it. Motion comes from the game at runtime.

Add `--motion` to a standalone species build to inspect the exported GLBs in wind. Open the printed `motion` page in a local WebGL 2 browser. Keep its `models` folder beside it. Pause and scrub the cycle, change the wind and switch source levels without moving the camera. Choose **Auto** on a compatible species and zoom out to check the handover from middle to far. Zoom back in to reverse it. Use the Surface menu to check the painted weights at a root or a joint. This optional review stores its own copies under `review/`. Only the GLBs go into the game.

For playback in Blender or a standard glTF animation viewer, try `node tools/grove.mjs asset ladyfern --wind-loop 12`. The printed `loop.dir` contains separate animated GLBs in a fixed 12 m/s wind. See the [wind loop notes](../../../docs/plant-performance.md#export-a-portable-wind-loop) for the controls, file cost and limitations. Use the original `family` files for live weather and body contact.

`asset` prints a `shared` folder. `build` prints a `production` path and a family cache summary. A world assembles verified family products, shares maps and regenerates shared distant views where needed. Recipe, module, source and variant identities govern reuse. A change to a shared module can rebuild several families. Cached drawings and topology are reused only when the relevant levels and materials agree. Population has a separate cache. Changes in root support, size, spacing or reach can require new positions even when a name survives.

Tree and shrub sky exposure uses the opacity mask of each spray and leaf. Cropping empty space or changing a quad diagonal can reduce rendering work without reducing the shade on the plants below. The estimate uses the resting mesh and a metre-scale grid. Direct sunlight and moving shadows belong to the renderer.

The shared folder contains `production.md` for triage, `production.json` for mesh, material and attachment checks, and `profiles.json` for individual projections. The geometry review uses the exported buffers. A disconnected piece of solid wood or reversed shading is a production error. A thin or disappearing cutout needs an inspection of the image and the attachment in motion. Silhouette comparisons cover several elevations, including directly overhead. Distinct near, middle and far representations need not have equal costs.

A game can set `delivery.families` in `grove.json`, `familyBudgets` on a world, or `limits` on one family brief. World and game limits are maps from family name or `*` to limits. A brief takes the limits directly. Set the thresholds from the target and the visual aim. They apply before placement, including when a kit comes from cache.

```json
{
  "delivery": {
    "families": {
      "*": { "maxTriangles": 70000 },
      "maple": { "maxPierced": 0 },
      "fir": { "maxTriangles": 32000, "minMeanOverlap": 0.62 },
      "stump": {
        "levels": {
          "0": { "maxFacingAway": 0.01 },
          "1": { "maxNormalJump": 0.11, "minViewOverlap": 0.96 },
          "last": { "maxTriangles": 620, "maxVertices": 800, "minMeanOverlap": 0.95 }
        }
      }
    }
  }
}
```

`maxTriangles`, `maxVertices` and `maxParts` apply to the largest level. `maxMeshBytes` and `maxTextureBytes` include all variants and levels in a family, counting shared images once within the family at RGBA8 with mips. Other checks include `maxStretchP95`, `maxEmptyFraction`, `minMeanOverlap`, `minArea`, `maxArea`, `maxPierced` and `maxJoins`. `minForkInsetMm` checks how far the least embedded surveyed fork enters its parent. `maxBladeShiftMm` bounds the measured displacement when simplifying a leaf. Metrics without a relevant test are omitted. Use the actual target inventory for shared textures and the live renderer for memory.

Lighting can flash even when two silhouettes agree. For each tier, `maxFacingAway` limits the fraction of visible surface normals turned away from the viewer beyond a grazing tolerance of 0.05 in dot product. `maxNormalJump` limits the fraction turning more than 30° at a detail change. The latter uses pixels both shapes cover and includes newly exposed surfaces. Both pool the visible samples from eleven directions, including above and below, then take the worst tier in each family. Set limits from the material and the intended use. A distant crossed card will have different normals from the leaves it represents.

`levels` checks each variant separately. Level 0 is the closest. Use `last` when a generator can decline a cheaper model. A missing numbered level fails. Per-level limits include triangles, vertices, parts, mesh bytes, empty fraction, UV stretch, facing and transition metrics. Keep shared texture limits on the family. For transitions into a level, `minMeanOverlap` checks the average silhouette intersection over union and `minViewOverlap` protects the weakest view. Level 0 has no incoming transition. These are source levels. A target can replace distant meshes with an atlas, so inspect its actual switches too.

A distant version must earn its place. Fir crowns keep terminal shoots and fit the other panels to the real opacity mask. Intermediate crowns can shed overlapping panels only within a small projected area allowance around the entire tree. The stump keeps the procedural wood nearby and tests a sealed Blender mesh with six newly baked charts against the middle model. To regenerate that candidate use `node factory/scripts/grove/fuse.mjs stump <cache> <destination>` in the source checkout. Keep its reviewed hash with the recipe. A normal rebuild uses the locked sculpt offline. The builder fits normals between levels and limits the influence of narrow slivers at sharp folds. An asset can pass those checks and still show a shading defect in the game.

In the Thrum quality profile, `browser.exitPixels` and `metal.exitPixels` control the maximum reference area at which a non-canopy mesh may disappear. The default is 48 pixels of projected area, using the largest of the sampled silhouettes and retaining existing height and distance floors. Lower values retain more instances. Check the actual walk because oblique views, occlusion and changing render scale affect what the player sees.

### Compare old and new work

```sh
node tools/grove.mjs revisions "$OLD_KIT" "$NEW_KIT" fir,rock --out checks/shape
node tools/grove.mjs workload "$WALK" 27
node tools/grove.mjs workload "$WALK" 27 --against "$NEW_TAKE"
node tools/grove.mjs continuity "$WALK" --pixels --against "$NEW_TAKE"
node tools/grove.mjs retakes "$TREE_TRACE" "$STONE_TRACE"
```

`revisions` compares a family or variant across overlapping distance ranges with a shared origin and scale. The take directories are retained Thrum recordings under the same output root. `workload` samples the recorded path and reconciles the main camera estimate against available counters. With `--against`, it replays the second delivery at the first recording's exact eyes, resolution and lenses. Positive deltas in `report.md` mean the candidate does more of that work. Check `report.json` for individual prototypes and `frames.json` for peaks. Estimates exclude wind, shadows, reflections, water, sky, streamed ground cover and distant impostors. Ground cover counters from the original capture are reported separately when present. An image losing foliage can be cheaper. Inspect it. Measure the live game to judge frame time.

For a visible pop in Thrum, `continuity --pixels` compares the old and new detail choices from one camera at a time. It checks every submitted pair at game resolution. `switches.json` ranks the changes by family and level. `crown` is a distant tree reconstructed from its colour and depth maps. `none` means the placement was absent from that pass. This test estimates visibility at rest, including neighbouring geometry. Lighting, wind, ground scatter, waves and temporal reconstruction can change the result. Inspect the ordinary recording first. Replay the two generated `<family>-before.json` and `<family>-after.json` files as Thrum stills to hold just that placement in its earlier and later forms. Reuse those files on the candidate build if the site and mesh names still exist. A changed set of neighbours can affect the comparison.

`retakes` combines the shots from one or more `trace` directories in one world. Pass each listed review file to both builds with `--views`. Revisit the stress files separately. The camera lists retain the original placement, target, purpose, angle and trace index, even if a plant moved or disappeared in the next build. Check `retakes.json` for visibility risks and unresolved sections. A bank may have forced a low angle above the joint. Where terrain blocks a view, inspect the underside in the asset studio as well.

## Surface detail

`material basalt art/stone.png --crop=416,340,1440` keeps a square starting at pixel 416,340. Apply the printed layer under `materials.layers`. Roles include `duff`, `needles`, `moss`, `gravel`, `gneiss` and `basalt`. A retained source can use the same `crop` array. The crop and both seam cuts follow the same pixels across base colour, tangent normal and occlusion/roughness/metallic maps. Supply `-` for a missing normal. Use `--flip-y` for a negative green convention. Use `--tileable` only if the resulting swatch already repeats.

The receipt and kit's `maps.json` compare the tile edge with adjacent texels and search the original and the final tile for repeated features. A large `period.tile.peak` indicates similar patches at the given fractional shift, even if the seam is invisible. The thumbnail can miss thin features. Inspect a tiling and the shaded material at its intended scale. Check changes in apparent stone, twig or leaf size when cropping.

### Share a biome and its materials

A world or biome with `"canopy": null` can use a rock and ground plant palette on its own. Leave at least one family in `understory`. A missing canopy still needs a biome default or brief. For a regional colour grade, `{"source":"cleft","gain":1.1,"tint":[1.35,0.93,0.62]}` multiplies the three source colour channels before clamping. Each tint value runs from 0.1 to 3. Relief and occlusion come from the original pixels. Grade both `gneiss` for exposed ground and rounded stones and `riverstone` for the broken slabs in rock variants 6–9. The slab image is baked into the rock atlas.

Use `node tools/grove.mjs list` or `doctor` to inventory the game's `world/biomes/*.json`, `world/materials/*.json`, `world/props/*.glb` and `world/species/*.mjs`. This reads directory entries without running a species module or opening a prop. A name is the filename without its extension. Use lower-case letters, digits and hyphens, starting with a letter.

For example, save this layer in `world/materials/strand.json`. It uses a retained ingredient that ships with the installer.

```json
{"source":"alluvial","gain":0.98,"depth":1.046,"roughness":0.814}
```

Or use `node tools/grove.mjs material gravel art/bed.png --as strand` to pin the game's image with its SHA-256. A repeated command reuses identical files and protects independent edits. Image paths are relative to the game root. The kit checks pinned bytes even on a warm build.

Put the following defaults in `world/biomes/estuary.json`. On a copy of River Bend, add `"biome":"estuary"` to the world recipe. Remove its inline `climate`, `materials.layers.gravel` and the matching `tuft` entries in `understory` and `floor.density` to inherit those values.

```json
{
  "label":"Tidal flats",
  "climate":{"moisture":0.08,"sun":188,"cover":0.85},
  "understory":{"tuft":[3,4,5]},
  "density":{"tuft":2.4},
  "layers":{"gravel":"strand"}
}
```

- Each field is optional. `canopy` can supply a default canopy family. A world can override individual climate settings, families, densities and layers. Variant arrays replace the entire selection. Use `null` on a family to remove it and its density. A density of zero keeps that family in the kit. Use a `null` layer to return to the stock material. A layer name also works directly in any world's `materials.layers`.
- `climate.moisture` offsets the local moisture field, `sun` is the direction in degrees used to sample exposure, and `cover` scales canopy shade. The game still owns its terrain, seed, zones, cameras, placements, deliberate edits and device budgets.
- `paletteBudget` can limit registered botanical families with `remainingMeshMiB`, `remainingMetalTextureMiB`, `remainingChromeTextureMiB` and `maxNewDraws`. Omitted limits are open. This conservative plan counts all variants of each requested species and charges shared atlases once. An excess stops the build and identifies the families. Use `check` for the measured cost of the selected variants, canopy, materials, game props and terrain.

### Grow a game-local species

Put a self-contained JavaScript module in `world/species`. Only use modules you trust. Selected modules run as Node code when building the family or world. `list`, `doctor` and `blueprint` do not import species code. A delivered kit records its own metadata for replay.

Try this small fixture in `world/species/ashmat.mjs`. It reuses the geometry rules, inspection cameras and retained atlas of the built-in cushion moss. It is a test of the pipeline. Choose art, dimensions and a habitat for your game before populating it at scale.

```js
export const spec = {
  id: 'ashmat', template: 'cushionmoss', biome: 'badlands',
  label: 'Cinder cushion', scientific: 'Caldera mat',
  variants: [0, 1], pitch: 0.79,
  forms: [
    {lobes: 6, radius: 0.28, height: 0.09},
    {lobes: 9, radius: 0.39, height: 0.13}
  ],
  niche: {dy:[0.15,32], slope:[0,0.94], moisture:[0.12,0.94], sun:[0.13,0.97], shade:[0,0.9], trail:0.15}
}
```

```sh
node tools/grove.mjs list ashmat
node tools/grove.mjs asset ashmat
node tools/grove.mjs review ashmat ashmat-0
```

- The filename and `spec.id` must agree. Use 2–63 lower-case letters or digits, starting with a letter. Hyphens separate family, variant and detail level in the output. Choose a new ID so the game never shadows a stock family.
- With a stock `template`, each property overrides the corresponding default. Individual `niche` ranges can be overridden. Provide the full array when changing `forms`. Without a template export a complete species definition as in [the extending guide](../../../docs/extending.md). Use one of the ten archetypes or export `grow(species, variant, lod, environment, helpers)`. The helpers include `Model` and `math`. Keep the module self-contained. Relative imports into the installer are unavailable.
- A module can export `atlasGroups` with a named cutout, for example `{lichen: {source: {file: 'art/lichen.png', sha256: '…'}, windGrid: 2}}`. Use the actual 64-character lowercase SHA-256. Set `spec.atlas` to `['lichen']` and `foliageMat` to `'lichen'`. Keep any other required groups, such as a bark atlas. Use a square RGBA PNG of 16–4096 pixels per side, a power of two. Optional `traceGrid` and `windGrid` give cells per side.
- For a solid surface, set `cutout: false` in its atlas group. Supply an RGB or fully opaque RGBA PNG. Solid parts are checked for physical contact and use no silhouette mask. Only cutouts accept `traceGrid`. Both types can set `side` to bake a smaller power-of-two map from a square source, for example `{skin: {source, cutout: false, side: 1024}}` for a 1254 px master. The pin covers the original bytes. The palette charges for the baked dimensions and all mip levels.
- Add `"ashmat":[0,1]` to `understory` and `"ashmat":0.075` to `floor.density` or a local biome’s `density`. Run `check` and inspect `counts`, the admitted `palette`, actual device bytes and saved choices. The family and world caches include the module hash. Niche or spacing changes must also invalidate placements. The game retains its own module and images.
- Model the crown at local ground level, with the supporting roots below it. The Thrum and portable ground bakes estimate diffuse contact shading from the lowest 34 cm of the most detailed understory mesh, respecting the delivered alpha test. Each instance turns and scales that pattern in the existing terrain tiles. This is a static estimate on the plant's local plane. Check physical support separately, especially below overhanging leaves on a slope.

## Inspect an asset offline

Start from the game root. Only run species modules you trust. These examples use existing game files and need no API key.

```sh
node tools/grove.mjs craft family rock
node tools/grove.mjs craft species ashmat
node tools/grove.mjs craft prop shelter --size 512
node tools/grove.mjs craft material rust gravel
node tools/grove.mjs craft leaves summer art/four-leaves.png
node tools/grove.mjs craft bark pine art/trunk.png
```

Look in the returned `directory` under `build/grove/craft` or `--out DIR`. The JSON result points to `product.json` and the sheets. Each review has a content key. Keep a previous review to compare the same shots after a change. `--size` adjusts each panel from 128 to 1536 pixels without changing the model or textures. Review is local. It never writes to the shared asset library.

- **Family** accepts a built-in generator or a named `world/families/<id>.json` brief. Check the registry for the cost and topology of every exported tier. Each form has a sheet of its nearest model. Use `asset` to keep the standalone GLBs.
- **Species** checks every form and all three detail levels, including bearing, rooted wind weights, collars and silhouette continuity. Look for an unexpected gap in the foliage-stripped wood. Read `misses` before accepting the close-ups. The middle of an open canopy can be empty, so an unavailable camera falls back to a visible surface.
- **Prop** reads `world/props/<id>.glb`. The ground contact polygon uses referenced vertices within 0.1 mm of the lowest surface. The verifier traces connected parts to those feet and rejects reversed faces, degenerate triangles and collapsed UVs on textured materials. Open edges and non-manifold joins are reported. Set `closed` to require sealed parts. Use `embed` afterwards to verify the site, including the doorway and terrain.
- **Material** reads `world/materials/<id>.json` and takes the intended terrain role as its last argument. Inspect the base colour, tangent normals, packed occlusion, roughness and metalness, a two-by-two repeat and the relief under left and right light.
- **Leaves** takes a square two-by-two study with white or transparent gutters. Leave room around each organ. Inspect the cutouts on dark and light backgrounds before using the RGBA atlas. The four enlarged cells show the opaque coverage at the game cutout threshold. Copy the selected sheet to a stable game path and pin its SHA-256 from `files` when registering an atlas.
- **Bark** prepares a repeating colour tile, tangent normal and packed surface channels as lossless PNGs. Inspect the wraps and ridges under both lights. A strong repeat in a small tile may need a larger field photograph. The reported period is a comparison cue.

An optional `world/props/shelter.json` beside the GLB sets the label, camera direction, up to three details and any lower-detail meshes to check. The initial level is always the selected GLB. The following example also requires `world/props/shelter-far.glb`. Omit `lods` for a single model.

```json
{
  "label": "Ridge shelter",
  "front": "-z",
  "closed": true,
  "inspect": [
    { "name": "Door jamb", "point": [0.95, 0.36, -1.89], "eye": [0.35, 0.61, -3.45], "width": 1.04 }
  ],
  "lods": [{ "id": "shelter-far", "distance": 28 }]
}
```

Distances and widths are in metres. Cameras use the placement frame with the origin at the centre of the base. Choose `+z`, `-z`, `+x` or `-x` as the front. Each subsequent GLB must save resident mesh bytes and triangles, preserve the pivot within 1 mm and keep dimensions within 5% or 1 mm. Match light nodes in the same order with identical colour, intensity and range. Their positions can vary by at most 1 mm. A world still embeds the GLB selected in its layout.

The prop sheet uses two broad studio lights. Turn the model to see the response of tangent normals, occlusion, metal and rough surfaces. The sheet includes emissive paint and keeps the prop's point lights off. Inspect the falloff, glare and cast shadows in the receiving game.

### Keep review and release separate

The verifier checks retained stock ingredients against the approved source records. For game files it returns `license: null` and a path under `world/rights/<kind>/<id>.json` until the owner records a release decision. A private game needs no such file. For an approved MIT release, record `"decision": "approved"`, `"license": "MIT"`, the actual `copyright` line and `source`, plus `files` copied exactly from `provenance.files`. Check permission for every ingredient first. The verifier checks the declaration and byte hashes. A changed input invalidates that decision. Retire the outdated record before reviewing a new revision. Never promote a private study solely because the geometry passed.

Species reports include a 96-pixel silhouette and one scaled to the first detail transition at a 720-pixel reference height and 60° vertical field of view. See `continuity.warnings` for the form, angle and coverage lost when faint edges disappear. Inspect those stems against bright sky and move across the switch in the game. [The release guide](../../../docs/extending.md#package-a-reviewed-asset) covers the separate publication step. The public notice includes `copyright` and `source`, so use a public credit without private paths or credentials.

## What belongs to the project

`grove.json` records the engine, intent, player dimensions, speed, stepping and wading limits, target device budgets and world paths. Each world's recipe names its terrain and species. The engine-specific files under `world` control camera, route, weather and runtime presentation. A route is a review of a finished world. It never increases detail, smooths terrain or plants extra flowers near a camera.

Surveys use metres, right-handed Y up, north along negative Z. Rows start at the grid origin with X changing fastest. An imported `surface` has a `file` relative to the world recipe, `sha256` and optional `detail`. It holds one little-endian float32 height at each lattice vertex, including both endpoints. A grid of 512 by 768 one-metre intervals has 513 by 769 samples. The mesh diagonal connects 00 to 11. Optional finer soil supports contacts and local rises. Continuous source fields and height registration are tested independently. `hinterland` adds a welded, non-playable range with its own strike, downstream height scale, snowline and optional `woods` beyond the survey. Keep a gameplay boundary in the host.

On a generated survey, `strata` shapes bedding with `strike` and `dip` in degrees, `spacing` in metres and `above` in metres over the local water level. Its optional `talus` routes sediment downstream and settles loose material across slopes. `resistance` and `runoff` range from 0 to 2. `passes` sets 0–96 rounds of slope adjustment. Only the transport pass conserves mass. Compare its reported gain, loss and rounding error. `fracture` from 0 to 2 adds smaller rock breaks on steep, refined terrain. The game, placement and rendering share that ground. River Bend protects the low valley up to 28 m. Cinder starts at 21 m and has a separate columnar rock treatment. Check the effect at the game's scale.

To cut gullies into the high ground, add `"incision": {"depth": 6, "span": 18}` to `strata` in the world recipe. Follow the same view through a few settings, starting with `depth` at zero. At each step inspect the skyline, the shoulders below the cut and the route grades.

- `depth` caps this pass at 0–16 m. `span` sets the typical distance between joints in metres, from 6 to 64, default 18. Omit `incision` or use zero depth to leave the existing relief intact. A zero `strata.strength` also switches off the cuts.
- Runoff traces converge along weaker joints, then follow the newly cut slopes a second time. Cuts fade out near the survey boundary, low ground, the survey trail and terrain edits. Authored layout paths and pads are graded afterwards. Imported heightfields stay locked.
- Read `incision.peak` in metres and `incision.removedM3` in cubic metres from `blueprint` or `check`. These measure this cut before settling and talus. The later grading for paths and features has its own `earthwork` report. A channel can be dry. Use a stream feature to add flowing water at the shared water level.

Canopy, gaps, runoff, substrate, slope, undergrowth and debris use stable world-space IDs. Near detail adjusts to support points, trunk flare, roots, fallen wood, moisture and the local river surface. Density responds to local ecology. The game loads detailed pages around its observer. Per-site stream keys are stored independently from detail and visual batches. An agent should inspect a bank, a steep cross-slope, a dark interior and an exposed silhouette from a player-controlled camera.

For Thrum, `projection.scatter.mineral` picks `riverstone`, `gneiss` or `basalt` as the source for four gravel patches. `grainSize` sets the sheet width to 64, 128 or 256 pixels. The default is 256 with gravel and 64 without. The game rounds the closest chips and relaxes each new edge to its coarser counterpart before switching meshes.

The allocator reserves both live cover textures and their mipmaps before sizing ground pages. Read `textures.total` in `projection.json` for the ASTC4x4 payload plus that reserve. Native Thrum stills and films report the actual texture profile, `budget.texturePayloadWithCover` and `budget.geometryWithCover` in bytes. The geometry total includes the peak live pages and fixed cover buffers. `copyUpperBound` adds the largest scene and cover uploads, even if they occurred on different frames. These are asset budgets. They exclude render targets, the framebuffer and driver overhead.

Gravel is grouped by location and size as each page arrives. Thrum skips groups beyond their fade range or outside the view. Joining short runs can be cheaper than issuing another draw. The recorded `workload` table includes these extra stones in the totals and breaks them out as `stonePadding`. The `runBytes` counter is CPU storage for the live run tables, separate from the page data.

### Grow a landscape in order

Think about which features survive the next change. Start with the catchment, bedding and eroded ground. Establish rock faces, mobile fragments and river armour. A boulder excludes roots from its footprint and can retain soil on one side. The pre-forest survey estimates soil depth, exposure of bedrock, wetness and fertility. A tree can draw only on ground connected to its stem. Shallow soil, steep grade, narrow support, a small reservoir or a nearby rock can each cap the tree's size. The generator tries a younger form when one fits. The canopy then changes light and litter for later plants. Fresh gravel, deadfall and recent flood deposits can respond to the stand.

Use `forest.cohorts` and `hinterland.woods.cohorts` to vary age and density across stands. The strength runs from 0 to 1 and defaults to 0.84. Neighbouring groups can share a recruitment history while individuals still vary. Zero returns to independent ages. Soil, space, game decisions and the planting rules still limit growth.

`floor.mats` links soil colour, fern growth, sorrel and grass through moisture, shade and decay. It defaults to 1 with fern or sorrel recipes and 0 otherwise. Reduce it towards zero for a drier, more open floor. These controls are independent of the player's path.

Use `why river-bend 26 16` to see the limiting factor, sampled area, height ceiling and any nearby old stone. These are adjustable art models with finite sample resolution. They cannot infer actual root paths through hidden cracks. `check` re-reads the packed trees, their clearance against rock colliders and their height limits. It reports authored exceptions separately. For a forest-only edit, check `diff` → `history`. The old mineral transforms, footprints, pre-forest relief (`terrain`) and soil should stay identical. The packed counts include every older fragment, including pieces too small to block a player. Light, litter and recent deposits can change. Change the terrain, geology or an explicit reservation if the older layers really should move.

Cinder records its fractured ledges in the terrain recipe under `ground.plates`, with spacing `pitch` in metres and `strike` in degrees. One bit per cell records the pre-forest decision. The Thrum adapter bevels or buries faces for the local relief and player step. The rooting exclusion stays fixed as the amount of visible detail changes. Legacy `projection.escarpment.bed` by itself only affects rendering. Promote its settings into the terrain when the exposure should guide growth.

Try `why cinder 22.1593 -17.1364` on the supplied game. A mature tree formerly crossed this ledge. Now the query names the rock and returns zero usable soil. The spread of each visible root also matters. Both tiers sweep the shoulder against the reserved stones. In Thrum the test includes exposed rock from the delivered formations and major rubble. Roots taper below grade before an obstruction. The far side cannot sprout an unrelated tip. From an extracted archive, run `node runtime/factory/scripts/grove/integration/root-stone.mjs "$PROJECTION"` beside the game's products to sample the exported meshes. A reservation can be wider than the visible rock. The report separates these cases. Also run `root-clearance.mjs` there to check step height and buried edges. Small loose pebbles can cover roots.

To try a different generation on the same relief, give `forest.seed` a new integer. This redraws tree candidates, standing deadwood and fallen trees. Hold important specimens first. `floor.seed` varies the low plants and leaf scatter while leaving the trees intact. Both default to the biome seed. Keeping the same seed while changing density reuses the candidate positions. Rock formation, the climate field and the timing of river deposits keep their own inputs.

River Bend uses `forest.disturbance` to break up even-aged stands. The windthrow pattern affects new firs, pioneer maples, stumps and fallen wood. Its `spacing` and `radius` are in metres, with radius at most 40% of spacing. `bearing` is degrees from +X towards +Z. `recovery` runs from fresh damage at 0 to the undisturbed stand at 1. Set a separate `seed` to change only the storm. The sample holds one bank fir (`fir/-6/-8`) in `river-bend.choices.json` next to the recipe. A held tree follows its changing ground and keeps its horizontal position, species, size and heading.

To see the stages together use `field river-bend --history --bounds=-36,-48,20,8`. The output includes an aligned `history.png` showing relief and older rock, estimated support, and the resulting main canopy. `history.json` lists individual trees, their height, estimated limit, connected area and nearest older stone within the search radius. Use `why` for precise coordinates. Its `history` compares the original survey, the refined mineral surface and the current ground in metres. `vegetationDelta` measures the last change in elevation. It can be negative, for example beside a root mound. Soil depth is a separate estimate. The map resamples for display. A newly generated tree exceeding its local limit or colliding with a rock fails the game checks.

For seasonal deposits, set `ground.wrack` in the biome to a density from 0 to 3. River Bend uses 1.04. Earlier water levels leave broken bands of leaves, twigs and cones. Their position follows the water surface and the actual triangles of the shore, even at a tile edge. Both levels of a stick help determine its support. The Thrum adapter checks the more restricted instance transform and keeps the tilt on the hardest sites.

For short understory in a Thrum projection, set `projection.scatter.woodland` from 0 to 2. At zero the layer is off. Damp, sheltered shoulders can support short clumps above the cut-off for meadow grass. The layer yields to existing tillers, occupied ground, worn trails, reservations and the biome's `tuft` density zones. Shallow herbs can grow closer to an exposed stone face than a trunk. The short grass grows in patches along the slope and collects in sheltered seams. Proximity pages use the same material and record format as the meadow.

### Placement for a game's own content

Population here means choosing what belongs where. Trees, rocks and deadfall are placed instances. A game can also ask for a deer watering site or a trader's stall. The site's stable identifier and local conditions let the game choose an animal, character or prop, remember its state and decide what it does. Character creation and runtime behaviour have separate owners.

`build` generates terrain and plant communities. `place` finds additional sites for a game asset, interaction or spawn. For example, save this layer as `visits.json` and run `node tools/grove.mjs place river-bend visits.json`. The output is a set of places to visit. The game decides whether to put a heron, an encounter or nothing there.

```json
{
  "schema": 1, "id": "bank-visits", "asset": "game/waterside-encounter",
  "radius": 0.52, "spacing": 9, "face": "water",
  "filters": {
    "aboveWater": [0.03,1.05], "trail": [0.65,5000], "moisture": [0.4,1],
    "grade": [0,0.39], "rise": [0,0.32]
  }
}
```

The same seeded layer can cover the whole map or a half-open crop such as `--bounds=-20,-32,20,20`. Neighbours across the boundary still compete. Keep the layer ID stable. `pins` take an ID, x, z and optional yaw in degrees. `omit` excludes IDs. `avoid` reserves circles with x, z and radius. Pins must pass the same checks. Spacing applies within this layer. Pass other systems’ exclusions explicitly.

`aboveWater` takes the smallest signed clearance above the local water surface across the sampled footprint. `rise` is the difference between high and low samples in metres. `grade` is rise over run at the centre. `trail` estimates lateral clearance. Other filters include elevation, shelter, sunlight and debris. The ground samples and solid footprints screen candidates. Have the receiving game check its own collision and navigation before spawning.

For a worked example, use `integration/ranger-camps.json` in the installed kit. It references prefabs owned by the game. A camp can support a larger tent only on sufficiently level ground. Markers need an earlier camp to face.

```sh
KIT=".grove/runtime/$(node -p "require('./.grove/installed.json').revision")/factory/scripts/grove"
node tools/grove.mjs place river-bend "$KIT/integration/ranger-camps.json" --bounds=-40,-40,40,48 --map
node tools/grove.mjs why river-bend 26 16 "$KIT/integration/ranger-camps.json" rest
```

- `filters` are inclusive requirements. `prefer` pairs go from poor to ideal in either direction. They rank neighbouring candidates, with 20% seeded variation. `forms` tries alternate assets, radii and additional filters in order before falling back to the layer's base asset. The base filters apply to every form.
- A `patch` has a radius in metres, 2–32 `rings` per radius and optional filters for usable ground. `clear` excludes occupied samples. Only connected samples count towards `area` in m², `coverage`, `balance`, `soilVolume` in m³ and `reserve` weighted by fertility and wetness. Thin strips have low balance. Centre and patch filters can use `soilDepth` in metres, `bedrock`, `wetness` and `fertility`. The last three range from 0 to 1.
- For ordered placement, put layers in a schema 1 plan with `id` and `layers`. Each reserves its actual footprints before the next. `near` takes a `layer` listed earlier or a `family` of world solids such as `fir`, plus `range` in metres from the candidate centre to the nearest parent's edge. Use `face: "parent"` for orientation. A parent can be outside the delivery crop. Its stable ID remains available.
- `seek cinder 8.6 13.4 4 parasol-5 1.17` checks a sapling at the given scale and suggests sites within four metres. `seek river-bend 22 -21 8 "$KIT/integration/ranger-camps.json" rest` does the same for a game layer, including earlier layers and pins. Distances are in metres and the coordinates use the game's X and Z convention. The result includes the original point and up to four alternatives. It is a read-only sample. Keep the saved work until an alternative passes creative and gameplay review. A failed search can also mean that a narrow pocket fell between samples.
- `why` reports local fit, individual attempts, blocking IDs and failed ranges before density and spacing. Omit the last argument to inspect every layer. The published plan uses schema 2 with per-site layer, asset and radius. A standalone layer keeps its schema 1 header.

Serve the layer directory, including `index.json`, its hashed pages and `sites.mjs`, together. In a browser game, import `openSites` from that module. The stream supports multiple observers, de-duplicates overlaps and retains a margin on exit.

```js
const layer = await openSites()
if (layer.world !== world.id || layer.area !== world.area) throw Error('Rebuild this layer for the current terrain')
const change = await layer.update([[player.x, player.z]], 32, 6)
if (!change.stale) {
  for (const site of change.leave) despawn(site.id)
  for (const site of change.arrive) spawn(site.asset ?? layer.asset, site)
}
```

Store gameplay state by world, layer and site ID. Passing an empty list releases the active sites. The index also describes the coordinate system for non-JavaScript consumers. Authoring a character, the ecology of a herd and persistent behaviour remain separate responsibilities.

### Give a game character somewhere useful to stand

A water-facing encounter can use `waterAccess` to require a clear dry approach, actual water within reach, a local drop from the feet and a water depth at the point of contact. The four values are in metres. The search starts down the local slope and checks alternative bearings. A pin with a yaw must work at that exact angle.

The example in `integration/water-access.json` asks for a 1.7 m approach and water 1.13 m ahead. Its `access.from` is the starting position. `access.target` is on the water surface. The two coordinates and the site position are in world space. Check the character's own rig, navigation and changing water level before playing an interaction. The search tests the generated bed, sampled support, placement obstacles and mean water level. It cannot certify access from a distant spawn.

For a walk into the shallows, set `waterAccess.wadingDepth` to the player's maximum depth in metres. The example in `integration/wade.json` uses the sample game's 0.24 m radius and 0.36 m depth. The layer's maximum grade then applies along the route, including the wet part. The search checks the bed under the player's centre at the terrain triangle crossings, so a shallow endpoint beyond a deep channel fails. Follow `access.from` through the site to `access.target` and turn back. At the target the bed is `access.depth` below the surface. Verify both directions with the game's controller before use. Omit the option for a character reaching out from the bank.

For a close shoreline walk in Thrum, use `"waterStep": 0.25` in the world's `projection` settings to sample the water bed at the sample game's collision spacing. The renderer interpolates a grid and the controller follows triangles, so the two can still disagree slightly. Halving the spacing costs about four times as many chart cells. Limit the reach with `waterBounds` if needed. The supported spacings are 0.25, 0.5 and 1 metre. Omit the setting for automatic sizing.

A Thrum project with `thrum-npc` and `thrum-sim3d` can enable the `npc` feature on the generated `grove-worlds` dependency. Deserialize a verified cell into `Vec<grove_worlds::sites::Site>`. Calling `site.spot(&ground, tag)` checks standing room, both directions of travel and water contact before returning a pose and spot. The host chooses owner IDs and tags. Thrum's `Spots` handles competing claims. Keep the ID mapping stable across page reloads. See `integration/spots.rs` for a small example exercising handover, release, eviction and reload.

```sh
# KIT is the installed factory/scripts/grove directory, LAYER is the output printed by place.
node tools/grove.mjs attach river-bend
node tools/grove.mjs place river-bend "$KIT/integration/water-access.json"
node "$KIT/integration/spots.mjs" build/grove river-bend "$LAYER"
```

The example verifies the current play area. A larger survey can have many valid interaction sites outside it. The browser test in `integration/ranger.mjs` uses the WebAssembly ground, matching layer identity, approaching and backing out of each local site. It leaves NPC behaviour to the host.

## Edit a world without rewriting its survey

The optional `<id>.layout.json` lives beside the world recipe. It adds paths, features and density zones to that world. Two worlds can use the same terrain with different layouts. Grove reads additions before surveying, planting or delivering and keeps `<id>.choices.json` and existing zone files independent.

```sh
node tools/grove.mjs edit river-bend show
node tools/grove.mjs edit river-bend link spur 2 25 18 32 14 --dry-run --map
node tools/grove.mjs edit river-bend link spur 2 25 18 32 14
node tools/grove.mjs edit river-bend carve camp 35 15 5
node tools/grove.mjs edit river-bend thin view 32 14 7 0.4
node tools/grove.mjs blueprint river-bend --bounds=16,3,46,26
node tools/grove.mjs check river-bend
```

`link` takes width followed by two or more X Z pairs. `carve` takes X Z and radius. Clearings keep deliberate trees and low cover. `thin` adds a circular zone for the world's primary canopy. The last number is the density fraction to retain, from zero to one. The final count depends on available sites.

Use `edit WORLD embed ID GLB X Z WIDTH DEPTH [YAW]` for a solid object with a level base. As in the terrain recipe, GLB paths are relative to the terrain file and must stay in the game. Use `apply` for a doorway, a wall or a crossing. It takes one file conforming to `describe schema layout`. A single batch can reference a path it defines and can include all three sections.

```json
{
  "schema": 1,
  "id": "river-bend",
  "paths": [{"id":"spur","kind":"footpath","width":2,"points":[[25,18],[32,14]]}],
  "features": [{"id":"camp","kind":"clearing","center":[35,15],"radius":5}],
  "zones": [{"id":"view","center":[32,14],"radius":7,"density":{"fir":0.4}}]
}
```

```sh
node tools/grove.mjs edit river-bend apply changes.json --dry-run --map
node tools/grove.mjs edit river-bend apply changes.json
node tools/grove.mjs edit river-bend remove camp --dry-run
```

Read `changes` before saving. Existing additions omitted from a batch stay intact. To replace a row, supply that whole row with the same ID. Replacing or removing requires `--expect` and the exact `before` value from the reviewed dry run. The value is the SHA-256 of the current file, or `new` for a first edit. Repeating identical input returns `saved: false`. Hand edits are allowed. A save formats the layout with one point per line.

`--dry-run` skips the source write. `--map` explicitly creates a review map under `build/grove` or `--out DIR`. Without a supplied `--bounds`, the detail panel follows the changes. Grove checks the proposed layout on survey triangles, fits referenced GLBs, checks paths and reports conflicts with held centres, anchors and logs. A failed operation leaves the original layout intact. The survey cannot see every final branch, packed rock or refined ground triangle. Run `check` and inspect movement in the game after the edit.

## Shape a valley from cross sections

The second example in `describe schema terrain` gives a complete dry wash. Replace the terrain file in the game to change the shape, then use `blueprint` before building a population. A terrain can use the original relief model, imported float32 metre heights or `transects`. Keep the import and transects separate.

```json
{
  "profiles": [
    {"z": -48, "knots": [[-62,41],[-26,35],[-19,7],[-5,0.6],[0,0],[12,0.9],[24,4],[58,33]]},
    {"z": 32, "knots": [[-64,25],[-14,3],[0,1],[9,1.8],[29,7],[37,25],[62,29]]}
  ],
  "warp": 3.1, "scale": 28, "grain": 0.25,
  "spurs": [{"points": [[-36,-19],[-21,-33]], "rise": 18, "radius": 12, "crest": 0.3}],
  "beds": {"interval": 3.7, "strength": 0.8, "above": 3, "strike": 16, "dip": 2.5}
}
```

Set `transects` to this object. Give one or more sections in increasing Z. Each `knots` list rises in offset, from west to east, with pairs of `[offset, height]` in metres. The surface joins knots linearly, eases between sections, and holds the last value beyond each end. Set warp, grain and bed strength to zero for exact control at each station.

- A dry profile uses absolute heights and offsets from the middle of the grid. To bend the wash, add `"river":{"enabled":false,"course":[[-96,-17],[-31,4],[12,-3],[64,17]]}` to the terrain. The centre follows the given `[z,x]` knots. The water surface stays disabled.
- For a river, set width, depth and optionally fall, datum and course. Offsets measure from each bank. Both sides must have positive heights above water and meet at `[0,0]`. For example, `[[-32,17],[-4,0.9],[0,0],[5,0.6],[38,6]]` gives a steep west bank and a gentle east bank. The course must cover the grid's full Z range.
- `warp` shifts contours sideways over a wavelength of `scale` metres. `grain` adds vertical variation. A spur follows `[x,z]` points. Give a signed rise to lift or carve the ground and a crest fraction for a level top. Bed spacing uses metres. Strike runs from +X toward +Z in degrees. Positive dip lowers the bed to the right of that direction.

The generator applies local edits, optional strata and shoals, then the open layout. Check route grade, water and moved soil in the survey and again on the final ground.

## Survey a watershed before planting

Put `erosion` in the **world recipe** next to `terrain`. It operates on the original generated terrain, on `transects` with optional dipping `beds`, or on an imported little-endian float32 DEM with explicit `surface.detail: true`. The unmodified source stays on disk. A locked import still supports read-only field queries. The first call compiles a dependency-free CPU worker with stable `rustc` on PATH, cached under the local factory's `tmp/erosion`.

```json
{
  "erosion": {
    "passes": 3, "rain": 1.2, "repose": 34, "coast": 0.25,
    "floodplain": { "width": 33, "relief": 0.32, "braids": 3, "depth": 0.63 }
  }
}
```

Use the game's actual world ID in these commands.

```sh
node tools/grove.mjs describe schema erosion
node tools/grove.mjs terrain delta
node tools/grove.mjs blueprint delta
node tools/grove.mjs field delta --survey
node tools/grove.mjs why delta 2 17 --survey
node tools/grove.mjs seek delta 2 17 42 '{"shore":[0.12,1.1],"slope":[0,0.12],"wetness":[0.45,1],"spacing":6,"limit":5}' --survey
```

- Start with a river and spline course. `floodplain.width` measures outward from the bank. Hummocks use `relief`, side arms use `armWidth` and `depth` in metres. The solver tries the opposite bank to avoid dry routes, held trees, pads and edits. Inspect `erosion.arms[].minDepth` along the complete joins after grading. Reduce the arm count or change the river when an arm is dry.
- For a trough add `"glacier":{"width":80,"depth":12}` before routing runoff. For a dry scarp omit coastal and floodplain controls, then try `"erosion":{"passes":6,"rain":0.2,"repose":30,"wind":2,"bearing":65}`. The bearing is clockwise from north. `rain`, `wind`, `coast` and `erodibility` scale transport per pass. The angle of repose is in degrees.
- D8 follows the steepest descent, accumulating contributing area in square metres. Level cells retain flow. Rain drives stream-power scour and downstream deposition. Abrasion concentrates at the waterline, and slope failure transfers material above the repose angle. `survey.json` records eroded, deposited, exported and suspended volumes, slope and wind transfers, numerical discrepancy in m³, and SHA-256 hashes before and after each stage. The storm budget excludes preparatory carving, bank events and subsequent site grading.
- `heights.f32` carries exact elevations. `terrain.height.png` and seven `*.map.png` fields are 16-bit greyscale. Read `fields.json` for units, origin, range, encoding, resolution and hashes. For a sample `s` and bounds `[lo,hi]` compute `lo + inverse((s / 65535) * transfer(hi - lo))`. The pairs are identity, square root/square, and log1p/expm1. Rows run from north to south with X fastest. `fields.png` shows the eight measured plates. Slope is rise/run, insolation is incidence at a 45° source at `climate.sun`, and wetness and exposure are normalized suitability estimates.
- `--survey` takes the current recipe before tree and prop placement. `why` interpolates the actual triangle. `shore` is elevation above local stage in metres, negative under water. `seek` accepts a JSON file or inline closed ranges and searches metre samples, nearest first. Recheck the delivered ground and collisions after population.

To isolate the worker's cost in the source checkout, run these from `landscapes/`. The timing separates erosion and final field sampling and excludes transport, terrain synthesis, PNG encoding and disk publication. Grove accepts up to 2048 one-metre intervals per side.

```sh
mkdir -p tmp/erosion
rustc --edition 2021 -C opt-level=3 -C codegen-units=1 factory/scripts/grove/erosion/main.rs -o tmp/erosion/bench
tmp/erosion/bench --bench 2048 3
tmp/erosion/bench --bench-water 2048 3
```

## Survey tides, surges and floodplains

Put `hydrology` next to `terrain` in the world recipe. Begin with the existing heights and `events: 0` to see which entrances, roads and marshes are exposed. Enable bank events, look at the new shore, then choose which features belong above the flood. A locked imported DEM is surveyed without modification. Enable `surface.detail` to change it.

```json
{
  "hydrology": {
    "kind": "coast",
    "low": -0.5, "mean": 0, "high": 0.62, "surge": 1.55,
    "period": 240, "freeboard": 0.38, "events": 3, "strength": 1
  }
}
```

Coastal levels are absolute Y in metres. Only cells with a path to the perimeter flood. The ordinary tide follows unequal half-sines above and below mean. A river uses the local channel profile as its datum. Try `{"kind":"river","low":-0.2,"mean":0,"high":0.75,"surge":2.25,"period":900}` for a flash flood. The channel centreline feeds each row, and the rising limb occupies 6% of the period, followed by 16% returning to mean and 78% draining to low water. `period` is in seconds. The usual cycle excludes exceptional surge.

The worker finds the lowest saddle connecting each sample to the source along the terrain's six mesh edges. Every event rechecks access. Ordinary high-water events precede one exceptional surge. Moving shallows cut the bank toe, carry coarse material downslope and deposit suspended fines toward flooded margins. Rock resistance and protected layout features limit transport. Exported sediment and numerical error appear separately in `survey.json`. This is a reduced model for constructing terrain and habitats. A full fluid simulation would also resolve local momentum, waves and hydraulic structures.

To lift a pad and its landward approach, add `"raise":{"pads":["shelter"],"paths":["access"],"to":"surge"}` inside `hydrology`. Use existing layout IDs. The target is high water or surge plus freeboard. Fords and elevated boardwalks retain their underlying channels. A named path gets a continuous supporting berm through junctions. For a building that should flood beneath the floor, use a pile foundation in the SDK design instead. `blueprint.json` lists the worst high and surge depths, worst point and required lift in `hydrology.access`. Pads are sampled across the footprint, paths and decks on the centreline. The plan shades the connected extents and the path profile shows nearby stage heights with dashed lines.

| Survey field | Units and meaning |
|---|---|
| `wet_fraction` | Fraction of an ordinary cycle connected to the water |
| `connected` | 1 when surge reaches this cell, 0 otherwise |
| `high_water`, `surge_water` | Absolute surface Y in metres, including the river gradient |
| `flood_threshold` | Minimum absolute stage for a connected path to this cell |
| `drift` | Relative stranding potential from 0 to 1 along both high-water edges |
| `scour`, `accretion` | Cumulative metres removed and deposited during bank events before grading |

Use the threshold to exclude low hollows behind levees. Water depths in the atlas preview show connected water only. The exported `high_water.map.png` and `surge_water.map.png` retain the absolute water heights. Areas are sample estimates with half weight along edges and quarter weight in corners. `waterHistory(data, world, x, z)` in `hydrology.mjs` accepts a survey or a landscape source and adds mean, high and surge depth in metres. The submerged portion of each triangle is connected if any submerged corner can reach a source. The height hashes follow weathering, bank history, shoals, engineered fill and final grade in that order.

```sh
node tools/grove.mjs describe schema hydrology
node tools/grove.mjs field estuary --survey
node tools/grove.mjs why estuary 9 -3 --survey
node tools/grove.mjs seek estuary 9 -3 45 '{"drift":[0.6,1],"connected":[1,1],"spacing":5}' --survey
node tools/grove.mjs blueprint estuary
```

### Keep the surveyed river and its skyline in the SDK

The public SDK compiler reads `hydrology.kind` directly. A river uses `Water::channel` over the delivered heights. A coast uses `Water::tidal`. Give the scene one surveyed water source. For each river station the compiler samples local X and Z and retains the absolute Y at gauge zero. It checks every delivered row and keeps enough stations to follow a bend within one tenth of a cell. On a slope, high water is an offset above each section's own datum. The current runs downstream and weakens on the flooded margins.

To keep a finite world from ending in sight, set `horizon` on its entry in `world/production.json`. This is optional.

```json
{
  "schema": 1,
  "worlds": {
    "gorge": {
      "horizon": { "distance":174, "relief":38, "forest":1 },
      "marks": [{ "id":"start", "at":[23,-20] }]
    }
  }
}
```

The distant ground shares every height on the survey boundary. It coarsens into ridges, maintains an open shelf under low tide on wet coastlines, and draws tree crowns from the local stock. A short reach of the sloping water continues into the hills. The playable surface, roads, navigation, actor positions and collisions all end at their original coordinates.

`distance` ranges from 24 to 480 m. `relief` scales the outer hills from 0 to 240 m. `forest` multiplies observed tree density from 0 to 4, with up to 1,600 crowns. An optional `colour` sets the linear RGB reflectance using three values between 0 and 1. Check the SDK receipt's `terrain.horizon` for the actual species, byte count and geometry cost. See [Bitterroot Gorge](../../examples/flood/README.md) for a complete offline survey and SDK walk.

### Plant a patch from a species kit

List patches in `worlds.<id>.patches` in `world/production.json`. A patch can use a published species such as `ladyfern` directly. Give the patch a stable name, bounds in metres and a spacing. Put trees first so later patches with `habitat: true` see their shade. Use `gust` for clearance around reserved areas and `bendAway: true` for flexible growth that parts as bodies pass.

Omit `lod` or set it to `"auto"` for a species patch. Thrum uses the middle mesh and, where available and useful, the far mesh. It chooses for each plant by its size in the picture. Wind, ground contact and the distant views stay with the original. A number pins one source mesh, for example `"lod": 0` for a specimen close to the camera. Recompile existing worlds with an SDK that supports `Plants::distant` to use automatic selection.

See [Planting and measuring a stand](../../../docs/plant-performance.md) for a complete recipe, contact rules, scene budgets, wind tests and how to read the cost of distant views.

## Compare floods on one site

`flood WORLD CASES.json` compares two to eight physical scenarios without grading the author's files or importing a population. It also accepts inline JSON. The first case sets the baseline for all height differences. Every independent case starts with the game's terrain and can override `erosion`, `terrain.river` (width, depth, fall or course), `terrain.transects` or `hydrology`. A case with `after` inherits that earlier case's natural bed, sediment, rock and water controls. It can change the water stages and event count. Set `events` explicitly to specify how many more events to run. Use zero to compare engineering on an unchanged flood history. Road grading, shoals, pads and embankments are applied after the events.

Try a sloping river and two successive flood seasons from the landscapes checkout. See `factory/examples/flood/README.md` for the installed-runtime commands and the Lowwater coastal example.

```sh
export THRUM_OFFLINE=1
DEMO=factory/examples/flood
node factory/scripts/grove/cli.mjs --game "$DEMO" flood gorge "$DEMO/river-cases.json" --out tmp/runs/gorge
```

In an existing game, use this pattern for a seasonal survey, flash flood and an independent channel alternative.

```json
{
  "schema": 1,
  "cases": [
    {"id":"existing","hydrology":{"kind":"river","events":0}},
    {"id":"spring","after":"existing","hydrology":{"events":3}},
    {"id":"flash","after":"spring","hydrology":{"events":1,"surge":3.35,"strength":1.9}},
    {"id":"shallow","terrain":{"river":{"depth":0.76}},"hydrology":{"kind":"river","events":3}}
  ],
  "points":{"shelter":[18,-7]},
  "berths":{"landing":{"at":[5,7],"draft":0.45,"margin":0.14}}
}
```

The comparison map separates total terrain change from net movement of natural banks. Per-case maps show the four connected extents, scour, deposition, ordinary wet fraction and the strongest debris lines. The report preserves both the last event group and the full `cumulative` sediment budget. Each `sites` entry uses an existing local ID or an additional named probe and records its position, height change, thresholds and depths. `dryFailures` excludes deliberate fords. `blocked` includes every path and pad exceeding the player's wading limit. `stranded` flags point depths below a berth's draft plus margin. Use the vehicle route probe for hull and propeller clearance along a passage.

`baseline.f32` and every case's `raw` files share the registered grid in `report.json`. Values are little-endian float32 in metres with X fastest, Z increasing and the 00–11 diagonal. Add `delta` to the baseline height. A positive change raises the land. For a dependent case `step` measures height change from its immediate parent. `scour` and `accretion` are cumulative before grading. `threshold` is the minimum absolute water elevation needed for connection.

## Compare discharge and tide on the same banks

Add an optional `estuary` to one or more `flood` cases. Run the [portable gorge study](../../examples/flood/README.md#compare-a-seasonal-river-mouth) for a complete example. Use a single north–south channel flowing towards +Z with banks on both sides. Use independent cases to change season while holding the bed and works fixed. `after` continues to advance the natural bed when events are requested.

```json
{
  "schema":1,
  "cases":[
    {"id":"dry","estuary":{"sea":-0.5,"flow":2}},
    {"id":"rain","estuary":{"sea":-0.5,"roughness":0.04,"catchment":{"areaKm2":32,"rainMm":45,"hours":12,"runoff":0.55,"baseM3s":2}}}
  ]
}
```

The outlet `sea` is absolute Y in metres, even for a sloping river. Supply `flow` in m³/s or a catchment. Rainfall in mm × area in km² × 1,000 × runoff fraction gives the volume in m³. Divide it evenly over the stated hours and add the optional base flow. The upper bound is 5,000 m³/s.

The study integrates upstream from the greater of sea level and an approximate critical outlet depth. Parallel strips of a wide channel use Manning friction with default roughness 0.04. A connected flood fill over the same terrain triangles determines wet cells. Only through channels carry current. The maximum downstream velocity is 2.5 m/s, reduced in shallow water. `limited` means the tightest cross section carries less than requested. The velocity field uses that reduced discharge at all sections and the stage estimate retains the requested forcing. `openRows` counts clipped side boundaries. Extend the survey if either bank is incomplete. Use the result for scenario comparisons. It omits flood timing, waves, reversing tides, salinity and channel migration.

Open `estuaryMap` for the seasonal sheets. The original `map` covers the historical stages. The full report preserves `cases[].estuary.profile` with bed Y, water Y, reference at the lower of this sea and the authored low outlet, and distance upstream. `backwaterM` gives the farthest wet centreline station with at least 2 cm of rise at equal inflow. The case's `raw` layers on the shared grid contain `depth` and `backwater` in metres and `flowX` and `flowZ` in m/s, all zero on dry land. Inspect named `sites`, `recommendations`, point berth clearances and dry-route failures before changing the terrain. Decks and hulls need their own probes.

## Walk above a flooded site

The ground below an elevated approach can be underwater. After `sdk` delivers the game, ask `drywalk` about the finished route. Use `points` with X/Z pairs or named scene anchors. Choose the water `stage`, minimum dry `freeboard` and optional actor IDs with centreline separation in metres.

```sh
node tools/grove.mjs describe schema drywalk
node tools/grove.mjs drywalk lowwater '{"schema":1,"id":"lodging","stage":"surge","freeboard":0.1,"points":["start",[13.52,11],[13.52,-4.55],[14,-5.7],"ferry-door0"],"avoid":{"landward":1}}'
```

This checks the delivered terrain triangles, individual deck treads, dry margin, wading limit, steps, guards and obstacle envelopes. It samples every centimetre at the route centre and at the player's two lateral offsets. The dry target defaults to zero at surge. An optional patrol clearance applies for every sampled position along the actor's route. Door access follows the published deck-to-door joins. The side profile follows the centreline. Its worst values include both offsets. Failures still write JSON and PNG evidence, with status 1. Run `sdk` after changing the game before relying on a check. Use a game playtest to check moving bodies, input response and door interaction.

The companion `machines/README.md` covers procedural watercraft, road vehicles and jointed props, their named attachments, fixed-step route maps and mechanism sweeps.

## Grade streets and divide a block

Add a `settlement` to the **world recipe**. Existing paths, plazas and authored footprints stay in the terrain or layout. Ask `describe schema settlement` for the controls.

```json
{
  "settlement": {
    "streets": [
      {
        "id": "quay", "points": [[-15,45],[-19,7],[-12,-37]], "width": 5.8, "speed": 6,
        "lots": {
          "side": "right", "frontage": 11, "depth": 13, "setback": 4.2,
          "footprint": [6.4,5.6], "porch": 1.2, "kit": ["shop","house"], "omit": ["quay/R02"]
        }
      },
      { "id": "lane", "kind": "footpath", "points": [[-19,7],[20,12]], "width": 2.4 }
    ]
  }
}
```

1. Choose dry road endpoints. A two-point mountain road can add switchbacks to hold a rise/run of at most 1/8. Extra points give direct control over the route. Vehicle speed is in m/s. Driveway limits are measured along both wheel tracks, with minimum crest and dip radii of `speed²/10` and `speed²/17` metres. The final detail pass preserves tread elevation and adds material wear. Inspect `settlement.issues` on the blueprint and rerun `check` for the delivered triangles.
2. A frontage can be a single specification or a list of uniquely named ranges with `from` and `to` in metres along the street. Right and left follow the listed points. Width variation comes from the seed. Grading protects the porch, checks cut and fill against `maxCut`, skips conflicts without renumbering, and trims overlapping gardens along the gap between houses. `rejected` identifies water, occupied pads, corners, road conflicts and omitted addresses.
3. Read `settlement.lots` from `blueprint.json` or `survey.json`. Use `[center[0], elevation, center[1]]` for the floor origin. The local front faces +Z. Apply `-yaw * Math.PI / 180` for a right-handed Y-axis rotation. `entry` and `approach` give the door centre and kerb in XZ. A 1.2 m corridor meets the pad. The game resolves optional kit IDs and owns the building style and interior.
4. `settlement.graph.nodes` contains XYZ positions, and `edges` gives bidirectional links by integer `from` and `to`, width and plan length. `doors[address]` and `plazas[id]` locate the entrances. Check connected components before planning a patrol. Paths crossing underneath an elevated deck stay separate. This graph precedes furnishing, so recheck clearance with the game's obstacles.
5. To fit stairs or span a stream, add `"deck":{"asset":"tread.glb","tread":0.26,"support":{"asset":"pile.glb","spacing":2,"inset":0.2}}` to a footpath without lots. Use actual game-local board and pile files. Grove fits a level span or flights against complete board footprints, respecting game grade and step height at both landings. A failed fit reports the first offending position. Supply a bend, a shorter tread or different landings and inspect the `walkways` section. The stream bed stays untouched.

## Block out paths and features

Run `node tools/grove.mjs blueprint all` from the game before building any assets. For a closer look at a fork, use `node tools/grove.mjs blueprint river-bend --bounds=-15,-55,75,5`. The bounds select the detail panel in metres. The overview, route checks and JSON still cover the whole survey.

The command prints one JSON record per world. Follow `map` for the PNG, `summary` for the spatial report and `schema` for its JSON Schema. Each folder under `build/grove/blueprints` holds a verified, content-addressed revision. The map shows elevation contours, the water surface against the bed, worn routes, features, held trees and camera rays. The dashed rays stop at the first ground or water intersection or the map boundary. They cannot see future foliage or buildings. The detail panel uses a quarter of the overview contour interval, with a 0.5 m minimum.

Add these two fields to the **terrain JSON** named by a world's `terrain` field. In the River Bend starter that file is `world/grove/world.json`. This example leaves the existing riverside trail in place. A dirt road branches off at the second point of the lookout walk.

```json
{
  "paths": [
    {"id":"lookout","width":2.4,"points":[[25,-24],[30,-22],[33,-26],[35,-35],[39,-41],[42,-38],[40,-24]]},
    {"id":"spur","kind":"road","width":3.4,"points":[[30,-22],[31,-13],[29,-5]]}
  ],
  "features": [
    {"id":"shelf","kind":"pad","center":[40,-24],"size":[6,5],"yaw":18,"feather":5},
    {"id":"glade","kind":"meadow","center":[31,-11],"radius":5},
    {"id":"vista","kind":"sightline","points":[[40,-24],[22,-33]],"width":3}
  ]
}
```

All layout coordinates use `[x,z]` in metres. The older river recipe uses `[z,x]`. Give each path and feature a distinct lowercase ID. The name `trail` belongs to the original trail. Set `trail: false` in the terrain to use only the open network. The `--wild` revision also removes open paths.

- **Paths** follow the listed points in order. Use at least two points, a full width from 1 to 64 m and an optional `shoulder` in (0, 64] m. The default shoulder is 2 m for a `footpath` and 4 m for a `road`. Paths sample the terrain after pads, blend at junctions and feather the cut or fill back into the hillside. A path entering water needs `"crossing":"ford"`. The bed stays submerged and the game still checks wading depth.
- **Pads, terraces and plazas** take `center`, `size` in local X and Z, optional `yaw` in degrees from +X towards +Z, and optional absolute `elevation`. The centre height is the default. Keep all corners inside the survey. Every terrain triangle entering the footprint must be level, so leave space between pads for separate supporting vertices. The `pads` array in `blueprint` and `check` reports the level, area and maximum vertical error across the surface and its edges. Delivery checks the refined ground to 1 mm. A `parcel` reserves the same footprint without levelling. These footprints exclude new plants. They do not generate buildings.
- **Ledges** raise a shelf along a polyline. Try `{"kind":"ledge","id":"rim","points":[[37.6,-18],[36.8,-12],[38.1,-4]],"width":3.8,"face":"right","rise":2.6,"feather":5}` in River Bend. Follow the points in order on the map. Short brown strokes mark the steep face on the specified left or right side. The shelf follows local elevation, tapers into the hill on the other side and leaves submerged ground alone. Use a width of 2–64 m, rise in (0, 24] m and feather of 1–64 m. Add a pad on top if a level footprint is needed.
- **Clearings and meadows** take `center` and `radius`. Both open the canopy. Meadows also favour tufts and flowers over salal and willow where the game already grows those families. A `sightline` takes `points` and full `width` to open a corridor through the canopy. Terrain, low growth, held trees and explicit anchors can still interrupt the view. Feature `feather` defaults to 3 m outside each footprint.
- **Boulders** use the world's `understory.rock` variants. Add `{"kind":"boulders","id":"narrows","center":[20.85,-14],"radius":7.6,"count":7,"scale":1.75,"yaw":78}` to River Bend's `features` for a riverside outcrop. The radius bounds the whole group. Choose 1–64 main stones (default 5), a largest stone scale of 0.3–3 (default 32% of the radius, capped at 1.6) and optional bedding direction in degrees. Smaller pieces settle down the slope. The generator reports when it cannot place the full count. Increase the radius or reduce scale before removing a protected feature. The final `boulders` report counts main stones and loose talus separately.
- **Protected surveys** remain unchanged on disk. Imported heights need `surface.detail: true` for grading. Keep racing courses and open layouts on separate surveys. Resolve conflicts with a held tree by adjusting the layout. The generator never releases a choice.

### Seat a game GLB

Put a static glTF 2.0 binary in the game. Replace the `shelf` pad in the River Bend example with this entry in `features`. The approach ends at `[40,-24]` facing an open doorway. Use your own wall dimensions and a clear side of the building.

```json
{
  "kind": "embed",
  "id": "refuge",
  "asset": "../props/shelter.glb",
  "center": [39.48, -20.4],
  "size": [5.4, 4],
  "yaw": 8,
  "feather": 4,
  "talus": 1,
  "entry": {"side": "-z", "width": 1.6, "depth": 2.85}
}
```

```sh
node tools/grove.mjs blueprint river-bend --bounds=24,-44,50,-10
node tools/grove.mjs embed river-bend
node tools/grove.mjs check river-bend
node tools/grove.mjs deliver river-bend
```

- Resolve `asset` relative to the terrain file. Here the GLB lives at `world/props/shelter.glb`. Keep it inside the game without symlinks. The loader reads opaque triangle meshes in the active scene, applies child transforms and accounts for mirrored nodes. Bake vertex colours and texture transforms into the source. Rigs, morphs, animation and external files fail import.
- Embed PNG or JPEG images on `TEXCOORD_0`. Use repeating UVs. Base colour and emission use sRGB. Tangent normals, occlusion (red), roughness (green) and metalness (blue) use linear data. A single packed image or separate occlusion and metallic-roughness images work. Grove packs them at the larger width and height, applies the authored occlusion strength and retains the roughness and metalness factors. Equal maps are shared across repeated posts, rails and boards.
- Use `emissiveFactor` for the colour of a luminous surface, an optional `emissiveTexture` to mask it and `KHR_materials_emissive_strength` for intensity from 0 to 65504. An emissive surface alone casts no light onto the trail. Inspect the result in the receiving game at its intended exposure. The blockout view uses flat materials.
- Use metres, +Y up, and the same yaw convention as a pad. The lowest contact vertices determine the base centre. Overhanging eaves can extend past the footprint. Set optional uniform `scale` before measuring the final `size` in local X and Z, 0.3–48 m per side. The floor takes the centre height or an absolute `elevation`. A level margin supports corners between grid vertices. Choose a `feather` of 1–64 m for the surrounding slope.
- On steep banks, blocks settle on the first supporting shelf and fragments fan out below them. Use `talus` from 0 to 2 to vary the amount (default 1). Zero leaves the bank bare of these deposits. Flat ground, an empty rock palette or a zero local rock density also suppresses them. Existing boulders, held trees, reservations, paths and the apron take precedence. Read `embeds[].skirt` in the check report for the delivered block and fragment counts.
- Omit `entry` for closed walls. Otherwise set the local side to `+x`, `-x`, `+z` or `-z`, a clear width greater than the player diameter, and an apron depth of 0.5–16 m. A positive `offset` moves the door towards local +X on a Z wall, or +Z on an X wall. The opening must fit between the corners. End the path on the apron so its full width clears both jambs. The collision model covers the perimeter with one optional opening. The terrain remains the walking surface. Supply gameplay collision separately for interior furniture or a second floor.
- `blueprint` previews the footprint, aperture and approach without loading meshes. `embed` tests the real triangles against the opening and publishes the original GLB bytes beside `embeds.json`. Its `matrix` places the original GLB using four column vectors. The `cooked` transform places geometry already centred on the base. The 1 cm seat keeps the lower edge buried. Repeated copies share mesh and image storage.
- The site build tests corner, jamb, apron and base contacts on the delivered triangles to 1 mm. Look for `embeds` in the check report, including counts for wall-side ground cover from the active palette. Review `shared`, device limits and saved edits. Inspect the slope and test player passage after delivery. Thrum, Godot and the portable GLB tile all use the same placement. A portable tile includes structures whose base centre is in its bounds.
- To review the source mesh in place, run `node tools/grove.mjs preview river-bend` and open the local address it prints. Right-click a visible surface to record a field note with the placement ID and material. Confirm the lighting, movement and silhouette again in the receiving engine.

### Take a rock or fallen log

```sh
node tools/grove.mjs describe assets rock
node tools/grove.mjs stamp rock
node tools/grove.mjs stamp windthrow 5
node tools/grove.mjs craft family windthrow
```

`stamp rock` returns the complete family under `build/grove/stamps` or `--out DIR`. Open the returned `gltf` and select one scene. Keep the `.bin`, `textures`, `manifest.json` and `LICENSE` beside it. All variants share the same maps. The manifest maps `registry["rock-7"].levels[1].scene` to the middle model of rock 7. Positions use metres, Y points up and the normal and tangent directions use `KHR_mesh_quantization`.

Give a variant number to get three self-contained GLBs, `family.json` and the licence. Use one level at a time. Each GLB contains the maps it uses, so choose the shared kit for a collection. The `bytes` per level count geometry alone. The hash covers the complete GLB.

| Family | Variants | Change detail at | End of last range |
|---|---|---|---|
| `rock` | 0–5 rounded stones, 6–9 jointed rock | 8 and 23 m | 68 m |
| `windthrow` | 0–3 forest floor, 4–5 washed timber | 6.5 and 18 m | 46 m |

Use the numbers in `understory` to grow these forms on terrain. A log follows local X. Its centreline lies above its supporting contacts, so check the pitch and contact at both ends after placement. For a named game brief use `asset <name>`. The `stamp` command reads only the stock definitions and leaves game inputs untouched.

`craft family rock` and `craft family windthrow` inspect the packed geometry and lossless maps. Check each macro sheet and [compare levels](#compare-prop-levels), especially logs viewed along their axis. A stock kit must retain at least 95% silhouette overlap at all 11 angles on both changes. Also look at the lighting on the grain, the bark edge and the ridges of the rock as you move.

### Take a trail prop

```sh
node tools/grove.mjs list lantern
node tools/grove.mjs describe assets waylamp
node tools/grove.mjs prop waylamp
node tools/grove.mjs prop waylamp --as waylamp
node tools/grove.mjs craft prop waylamp
```

Start with `prop <id>`. Inspect the returned `preview` and the three `levels` in `build/grove/props/` or under `--out DIR`. The mesh byte counts exclude textures. A library hit extracts each scene as a separate GLB with its own materials and any lights. A missing, older or damaged kit rebuilds from the approved local inputs. Both paths use the same packed geometry.

Add `--as name` to copy `name.glb`, `name-mid.glb`, `name-far.glb`, the inspection cameras in `name.json` and `name.LICENSE.txt` into `world/props`. Keep the notice with copies. Grove refuses to replace an edited file. Pick another name to keep both. The installed meshes are game inputs and follow the same private review process as your own work.

Use the returned `asset` in a layout beside `world/grove` recipes. Each placement uses the GLB you specify. The review distances are suggestions for a host choosing its own levels. The waylamp is 2.398 m tall and casts light toward local +Z, with suggested changes at 13 m and 34 m. Compare the lens, badge and base at each distance before choosing.

| Stock ID | Use | Suggested switches |
|---|---|---|
| `waylamp` | 2.398 m trail light, two points facing +Z | 13 and 34 m |
| `waymark` | Double-sided arrow, 1.88 m high | 12 and 32 m |
| `trail-post` | Upright guard, 1.359 m high | 11 and 27 m |
| `trail-rail` | Handrail, 2 m on X before fitting | 11 and 27 m |
| `trail-pile` | 3.2 m upright with a 164 mm square section, also used for stringers and braces | 12 and 37 m |
| `trail-board`, `trail-board-dark`, `trail-board-pale` | 320 mm treads, 1.76 m on Z, with three grain cuts and flush ironwork | 9 and 25 m |

For the [walkway](#cross-water-with-a-boardwalk-and-stairs), take the pile as `pile`, the guard as `post` and the handrail as `rail`. Give the treads distinct names and pass their GLBs as an array in `asset`. Check the slope, underside and both ends of a turn in the game. A game can mix its own GLBs with stock fixtures.

### Compare prop levels

Run `craft prop <name>` with `lods` in the inspection plan. Each `transitions` sheet shows the worst of 11 angles at the proposed distance. The upper row compares adjacent levels. The lower row magnifies the area of greatest change. Red means a pixel lost coverage and teal means it gained coverage. Colour marks any change, including a fraction of a pixel. Read `transitions[].views` in the report for the equivalent whole pixels gained or lost.

The test projects both meshes about one origin at a common scale. It uses orthographic silhouettes with 4 × 4 samples per pixel and the pixel density of a 720 px high view at 60° vertical field of view. The overlap is the sum of the lesser coverage at each pixel divided by the sum of the greater coverage. Empty pairs have no score. The report flags a projection capped at 640 px. Comparison panels expand to fit the grid if necessary. Check texture, shading and motion separately in the host.

### Light a trail

Put a [glTF point light](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md) in the active GLB scene with `KHR_lights_punctual`. Give it a finite `range` above zero and up to 128 m, linear RGB `color` in [0, 1] and non-negative `intensity` in candela. Each channel after multiplication may reach 10,000 cd. Grove supports points. Give directional lighting to the game.

For a row of lamps, use a `line` with a game-owned GLB. The following example replaces the two markers on the [spur](#dress-a-path-with-posts-and-rails). Its light exits towards local +Z, facing the trail from this shoulder.

```json
{
  "kind": "line", "id": "markers", "path": "spur",
  "asset": "../props/waylamp.glb", "radius": 0.33,
  "offset": -2.16, "spacing": 5.5, "start": 3.14, "end": 13.9
}
```

Run `craft prop waylamp`, then `embed`. Read `levels[].lights` in the review for offsets from the foot and `placements[].lights` in `embeds.json` for world positions. The socket follows the fitted post, pitched rail or skew board. Placement scale changes the position while range and intensity stay fixed. For an opaque lantern, place the source just clear of the glass and stays. A source inside a sealed case can light only its interior.

Thrum adds fitted points to the world's `lights`. To isolate their contribution, copy the lighting preset and set `"propLights": false` on the copy. Take both sets of stills using `--light` with the same cameras. The glass should still glow, distant sky and weather should match, and there should be a clear difference on nearby ground. Check close reflections and walk past each fixture. For a Rust host, combine `environment.local_lights()` with the game's own lights and pass the result to `SkyGame::with_local_lights` before attaching scenery. The host chooses which lights to use.

The portable tile and released glTF keep the light nodes. Godot places an [OmniLight3D](https://docs.godotengine.org/en/4.5/classes/class_omnilight3d.html) per active point with inverse-square attenuation. With [physical light units](https://docs.godotengine.org/en/4.5/classes/class_light3d.html), the intensity in lumens is 4π times the candela value. Otherwise Grove uses the authored intensity as Godot energy. Check exposure in the host project.

### Step the ground beside a building

On a bank, add a `terraces` object to the [embed feature](#seat-a-game-glb). This example cuts two shelves into the slope on the building's local −X side. The first is 0.6 m below the floor and the second is 1.2 m below it.

```json
{
  "feather": 7,
  "terraces": { "side": "-x", "width": 2.5, "rise": -0.6, "count": 2 }
}
```

Choose `+x`, `-x`, `+z` or `-z` in the same frame as the entry. Leave the entrance side free. Width is the outward run of one shelf, at least 1.5 m. Use a positive rise uphill or a negative one downhill, at least 1 cm per step and at most 24 m of total relief. The default count is one. Leave at least a metre of feather after the last shelf to return to the surrounding terrain.

The floor and doorway keep their level bearing margin. Steps begin outside it, span the length of the wall and taper at both ends. The ground between levels follows the survey triangles. Use a separate [retaining wall](#fit-a-stepped-masonry-wall) for a vertical face. Low plants and loose stone can still settle on the shelves.

Compare `terraces[].tiers` in the blueprint with `embeds[].terraces` in the delivered check. Each `areaM2` counts only complete flat survey triangles before dressing. Rotation and grid alignment affect that area. The check rejects an empty step, contact error over 1 mm, an occupied tread or submerged shelf. Inspect the result from below and across the slope. These shelves have no automatic stairs or railings.

### Dress a path with posts and rails

Add these entries to `features` beside the [spur road](#block-out-paths-and-features). The rail follows the right shoulder and leaves an opening down to the river. The two markers stand on the opposite side. Supply the game's own [static GLBs](#seat-a-game-glb). For an example with generated test meshes, run the [layout study](../../../docs/verification.md#repeat-the-layout-study) with `--lines`.

```json
[
  {
    "kind":"line","id":"river-rail","path":"spur","offset":2,
    "asset":"../props/post.glb","radius":0.16,"spacing":2.35,
    "start":2.65,"end":14.25,"gaps":[[8.3,10.75]],
    "rail":{"asset":"../props/rail.glb","heights":[0.53,1.005]}
  },
  {
    "kind":"line","id":"markers","path":"spur","offset":-2.16,
    "asset":"../props/marker.glb","radius":0.33,"spacing":11,
    "start":3.14,"end":13.9
  }
]
```

- Follow a named `path` or provide your own `points` in metres, for example `[[31.28,-26.4],[33.5,-35.4],[37.6,-41.6]]`. Positive `offset` is right of travel on the +Z-down map. Inside bends shorten the line. Outside bends lengthen it. `--wild` removes the fixtures attached to paths and retains independent runs.
- Measure `start`, `end` and every pair in `gaps` from the start of the **offset line**, in plan. By default the whole line is used. Gaps are clear openings. End posts stand one radius outside each opening. Allow room for the player's full diameter. At a bend or a diagonal crossing, check the actual passage from both sides.
- Model a flat-bottomed upright post in metres. Its local +X points along the line. Optional `yaw` turns it in degrees towards local +Z. Apply a uniform `scale` if needed. The `radius` must cover the whole scaled post including any sign, with a minimum of 0.025 m. Set maximum centre spacing greater than twice that radius and at most 16 m.
- Leave out `rail` for separate signs or lamp posts. With rails, each bend gets a post. Model the beam along +X. The fitter centres the ends of its bounding box on the post axes, stretches along X, and pitches between the two ground elevations. The optional `rail.scale` changes the cross section. Give increasing centre heights above local ground. Keep the beam below the post tops and clear of the slope. Each connected run blocks walking along its full length.
- Run `blueprint` to see stations, gaps and conflicts, then `embed` to test the meshes against the survey. The finished `check` measures post burial and rail clearance on the final triangles. Read `lines[].maxError` in metres for the worst seat or joint error (limit 0.001). If a rail cuts a hump, reduce spacing or raise the rail. If a post stands too near a corner, move the opening. The generator leaves the terrain and held placements intact.

For a repeating sequence, give `asset` an ordered array of paths. Posts advance once per station. The `rail.asset` or `wall.asset` sequence advances once per span, so both rails of a single span use the same beam. The sequence continues across a gap. Each distinct file has its own bearing and dimensions. Repeated entries reuse the mesh and let the game choose a rhythm such as two plain posts followed by a lamp.

### Fit a stepped masonry wall

This River Bend feature follows the downhill side of the shelter. Use `--walls` in the [layout study](../../../docs/verification.md#fit-and-traverse-the-rails) to generate the example modules. Supply any solid pier and panel that meet the same dimensions and contact rules.

```json
{
  "kind":"line","id":"buttress",
  "points":[[35.9854,-26.6471],[34.2538,-23.8105],[33.5859,-19.6328],[33.8849,-16.2281]],
  "asset":["../props/pier.glb","../props/gatepost.glb"],
  "radius":0.405,"spacing":2.5,
  "wall":{
    "asset":["../props/panel.glb","../props/returns.glb","../props/bond.glb"],
    "height":0.31,"step":0.27,"cap":0.08
  }
}
```

Give each line either `rail` or `wall` for connected runs. A wall stays level between piers. Model the panel along X with a flat bottom and horizontal coping. Keep its full depth including overhang within both pier bases. The fitter stretches only X. The other dimensions use `wall.scale`, default 1. Each pier should enclose the end of the panel at every turn.

- `wall.height` is the minimum visible height in metres above the highest ground under a panel and its two piers. The top rounds up to the next whole `step` from the optional absolute `datum` (default 0). Use the rise of one masonry course, at least 0.01 m. `cap` is the pier projection above the higher neighbouring panel (default 0.08 m).
- Set `wall.maxCourseChange` to 1 to limit a change in coping height to one course per joint. A value of 0 keeps the top level across each uninterrupted run. A gate lets the next run start at a different height. Omit the limit to let each panel follow the ground independently. Raising the coping may require taller modules.
- The full height of each module must span the exposed face plus at least 1 cm of buried stone on the lowest side. An insufficient section fails with the required height. Inspect `lines[].minSeat`, `minExposure`, `maxBurial` and `maxError`. These values cover the site triangles under the whole section. Check the road view and the return around each corner. The wall follows the existing bank. It does not change elevations.
- Ground cover keeps clear of the whole wall. The game’s stone, litter and plant palette supplies small pockets along it. `wallCover` in the check report counts delivered pieces by kind. Zero local density suppresses a family. Rooted growth needs soil. Inspect the result after rotating the line or changing terrain resolution.

### Cross water with a boardwalk and stairs

Choose the two landings first. Use `blueprint` to read the bank heights, water level and held placements, then grade a small `pad` on each bank if needed. The [crossing study](../../../docs/verification.md#walk-across-a-side-channel) makes the following pieces for Cinder Reach. The terrain recipe owns both the route and the height at each turn.

```json
{
  "kind": "walkway", "id": "crossing",
  "points": [[-24.5,-22],[-22.55,-22.25],[-16.55,-21.55],[-14,-22]],
  "levels": [0.72,1.31,1.31,0.45],
  "width": 1.76, "tread": 0.32, "boardGap": 0.008,
  "asset": ["../props/board-0.glb","../props/board-1.glb","../props/board-2.glb"],
  "support": {"asset":"../props/pile.glb","spacing":2.08,"inset":0.24,"braces":true},
  "guard": {
    "side":"both","inset":0.19,"radius":0.115,"asset":"../props/post.glb","scale":0.82,
    "rail":{"asset":"../props/rail.glb","scale":0.78,"heights":[0.43,0.963]}
  }
}
```

- Give `points` or reference a named `path`. A named route follows the deck for its full length and leaves the ground underneath intact. Use separate paths to approach the ends. For a level dock replace `levels` with a single absolute `elevation`. Both ends must be walkable from the ground, so a dock needs a landing at its far end as well.
- Each change of level becomes a flight of stairs with a horizontal board at each end. `tread` gives the maximum centreline depth in metres. The fitter divides each run into equal intervals and mitres the boards at a bend. Allow at least 0.15 m per board on the inside and enough room for both post bases. Open a tight turn or add length to reduce the grade.
- For drainage, set `boardGap` to 0.001–0.012 m. Zero or omission keeps boards flush. The example cuts 18 openings of 8 mm measured along the level span. Turns, landings and stair flights stay closed. The 0.15 m minimum applies after trimming. The guard posts move to whole boards and the walking surface remains continuous. Compare `boardGap` and `joints` in the blueprint and the delivered check.
- Model a flat board in metres with X along the path, Z across the deck and +Y up. The fitter scales Z to `width` (0.7–12 m), scales thickness in proportion, and fits X to each interval. Use one GLB or a repeating sequence of the same fitted thickness, at least 25 mm. Model piles as upright timbers long enough to reach 1 cm into the bed on the lowest side. The same timber forms the sloping beams and optional cross ties and knee braces. `support.inset` measures inward from either edge. `spacing` limits the distance between supports to 0.5–8 m. `support.scale` defaults to 1.
- Omit `guard` for an open deck. For `left`, `right` or `both` use an upright post and a rail along X. Looking along the path, right is positive local Z. Keep the entire scaled post inside `radius`. Give rail centre heights above the walking surface. The guard follows the support spacing limit, seats on whole treads and blocks the player. Leave the player radius plus 0.11 m clear on each side of the centreline.
- Run `blueprint` for footprint, steps and landing heights. Run `embed` to fit the meshes and `check` to measure the final terrain. Read `walkways[]` for `grade`, `maxStep`, `entries`, `freeWidth`, `minClearance` above soil, `minSeat` below soil and `maxError` at the assembled tread tops. Each crossing ships as one GLB. Inspect both approaches, the underside, the turns and the view back across the water.

The Thrum player, automated walker and field reviewer use one walking surface at each XZ position. Keep the underside out of other routes. There is no underpass or stacked navigation. Godot gets physical treads. Use `standing_height` for spawn points and `move_across_decks` as in [the example controller](godot/run.gd) for a grounded capsule. `height_at` still measures the soil.

### Cut a pond and a side channel

These two entries in `features` join the river in two places and leave a separate pool on River Bend's west bank. Inspect with `blueprint river-bend --bounds=-38,-39,12,8`. The dashed lines show the design. Shaded water follows the graded triangles.

```json
[
  {"kind":"pond","id":"oxbow","center":[-24,-4],"size":[8.6,13.8],"yaw":-19,"depth":1.16,"feather":4},
  {"kind":"stream","id":"braid","points":[[-2,-34],[-10,-31],[-17,-28],[-20,-21],[-16,-16],[-6,-12]],"width":4.7,"depth":0.74,"feather":3.5}
]
```

Give a pond a `radius` of at least 2 m or a full `size` of at least 4 m per axis. Optional `yaw` uses degrees like a pad. Use a stream width of 3–64 m. Both take a `depth` of 0.12–12 m and a bank `feather` of 1–64 m (default 3). The deepest bed wins at a junction. This pass only excavates. An existing deep reach can exceed the requested depth.

The whole reach shares one surface at `river.datum - z * river.fall`. Datum defaults to zero. A datum shift moves procedural relief with the river. Imported elevations remain absolute. Water needs an enabled river with width, depth and a course covering the survey. Set `fall` and `speed` to zero for a level, still lake. A perched lake at a second elevation needs a separate reach.

Read `water.profiles` on the map report, then `waterProfiles` on the finished check. These measure the pond centre and every triangle crossing along the stream axis. A dry crossing fails delivery. The current model follows channels connected upstream and downstream along +Z. A closed pool keeps its water without taking river discharge. Keep both junctions and a dry margin around isolated ponds inside custom water bounds. Check `water.velocity.disconnectedSamples` and `water.flow` in the projection. Surface waves and reflections come from the engine.

### See the survey from the ground

Use `blueprint WORLD --perspective` to check a bend, a horizon or a door before planting. It adds 1024 × 576 PNGs to the usual map and requires no engine. In a Thrum game it reads `projection.views` from `world/<id>.thrum.json` when present. Otherwise it uses the terrain's `views`. A later host opening can use a different shot or a generated landmark.

`--settings FILE` selects a Thrum settings file with `projection.views` or a JSON camera array. For example, save this array as `camp-views.json` in the game folder.

```json
[
  {"name":"Clearing","x":35,"z":22,"yaw":0,"pitch":-45,"height":7,"fov":58}
]
```

```sh
node tools/grove.mjs blueprint river-bend --perspective --settings camp-views.json
node tools/grove.mjs edit river-bend carve camp 35 15 5 --dry-run --perspective --settings camp-views.json
```

Compare `perspective.images[0].file` in the two results. The draft includes the map and leaves the layout unchanged. The camera stands on the surveyed surface, including treads. Set `eyeY` instead of `height` for a fixed absolute elevation. Yaw turns from −Z toward +X. Positive pitch looks up. Enter angles and vertical field of view in degrees. The default field of view is 58°. `--bounds` changes the map inset only.

The lines mark a 10 m grid. Blue shows water, ochre marks paths, red marks footprints and brown shows fitted meshes. Pale green indicates openings and the dark green line traces a density or maturity zone. Inspect the map and recipe for the exact zone and strength. The survey uses the one-metre terrain triangles and a fixed light. It omits generated vegetation, animated water and terrain outside the grid. Check the finished level for fine ground changes, actual materials and occlusion by plants.

The ordinary map can outline proposed structures without their assets. A perspective loads and fits the game's GLBs, including walls, raked rails and assembled boardwalks. The result gives visible placement IDs and covered pixel centres after depth testing. A zone count measures the outline. Edge smoothing can reveal thinner features between pixel centres. `blueprint.json` stores the camera poses and relative image names. The CLI returns absolute paths. All images are covered by the same product receipt.

### Review the layout

Footpaths wear fastest along the centre. Roads at least 2.4 m wide develop two compacted tracks. The ground recipe's `sweep` controls pockets of gravel and litter beside the tread. Set it to zero to disable the sweep. Open paths default to 0.74 when the recipe omits it. The game must already allow those families and floor densities. The procedure uses world coordinates so crossing paths share a single deposit.

The `earthwork` report measures the combined survey edit before fine ground detail. `areaM2` counts triangles with any changed vertex. `cutM3` and `fillM3` integrate the removed and added material separately, even across a single triangle. `maxCutM` and `maxFillM` measure the largest vertical changes. A layout without grading returns `null`.

Read `conflicts` and each path's `issues` before building. The blueprint checks held and anchored positions and the full lengths of authored logs against paths and reserved footprints. Tree radii and rock hulls need the finished kit. Grade is absolute rise divided by horizontal run. The stricter of `player.maxGrade` (default 1) and the path's optional `maxGrade` applies. The profile follows the centreline. Peak grade and depth also include probes one player radius to either side. A separate `footing` issue reports where the slope under the player's foot exceeds the game limit, even on a level traverse. The chart profiles the first path with a warning, otherwise the longest named open path, then the original trail. Red segments mark excessive grade or depth. Red pins locate warnings. The detail window includes ground-level cameras, paths, sites and water features. Set `--bounds=x0,z0,x1,z1` for a closer view. Diagonal hatching marks density and maturity zones.

Run `node tools/grove.mjs check river-bend` after population. It tests open paths again on detailed terrain, checks width, wading depth and solid footprints, and preserves the game's budgets. The pre-build preview cannot certify the motor or clearance under branches. Inspect the result at player height in the target renderer.

## Change a site without repainting the map

Pick an existing canopy tree or vine maple. Preserve a specific ID by copying it from the result. `move river-bend maple/6/9 17.65 21.3 144` transplants the sample maple and keeps its identity. The optional last value is yaw in degrees. Use `omit` to remove one or `release` to let it follow subsequent regrowth. The durable decision stores the selected tree. Editing a camera or a review marker alone does not author a world change.

```sh
node tools/grove.mjs pick river-bend 26 16 1
node tools/grove.mjs keep river-bend fir/5/3
node tools/grove.mjs zone river-bend ./glade.json
node tools/grove.mjs build river-bend
node tools/grove.mjs diff river-bend area-0123456789abcdef0123
```

The example ID is from the forest sample. Replace the last argument to `diff` with the previous build’s actual area key. A glade file can look like this.

```json
{
  "id": "field-station",
  "intent": "Open a gap around the marker and keep the leaning tree.",
  "center": [26,16],
  "radius": 19,
  "feather": 6,
  "density": {"fir": 0, "fern": 1.8, "salal": 0.55}
}
```

Inspect the site in motion, compare the fine height pages as well as placements and verify that the host's own changes remain. A move checks the new support and obstacles before changing the recipe. Preserve edits through game decisions and authored zones. A hand edit to a generated mesh, packed page or imported cache will be lost on regeneration.

### Driving and structures

`node tools/grove.mjs circuit /path/to/empty-folder` creates a separate Delta test project with a vehicle profile and a reservoir. Point `--game` at that folder. `route delta` checks the driving line against the handling model. `build delta` cuts the land and builds districts, viaducts, tunnels and the spillway. Edit the course in the game and repeat. Godot's `native delta lap` checks a timed run. This example tests a designed line with a simplified vehicle. General city grammar, traffic and drivable structure collision in Thrum are still open.

## Replace a world in a game

A retained edition records the validated build, delivered content and the game binding used to load it. `attach` prepares and selects an edition. To inspect a replacement before the game sees it, keep the current edition installed and use `stage`. Take the edition IDs from the JSON output.

```sh
node tools/grove.mjs editions river-bend
node tools/grove.mjs stage river-bend
node tools/grove.mjs changes river-bend "$CANDIDATE"
node tools/grove.mjs activate river-bend "$CANDIDATE" --dry-run
node tools/grove.mjs activate river-bend "$CANDIDATE"
node tools/grove.mjs activate river-bend "$PREVIOUS"
```

`changes` compares with the active edition or a final explicit source edition. Its report separates exported mesh data, resolved materials, detail ranges and physical support for each library variant. It also lists changed maps and compares placements on matching grids. `affectedInstances` counts all placements of revised variants before and after the edit, including those outside the camera. Additions and removals are separate. A shared texture can affect more than one family. The Thrum binding comparison identifies changes to scene data, plants, ground, water, cover and publication. A filter, a light or a shader can change the image even with identical meshes and locations. Use matched views and walks to assess the actual result.

Staging updates the working build used for review and export. The selected game mount stays in place. Activation checks the retained files again and switches the mount for the next load. Run the actual game after the switch. Restoring an earlier edition leaves today's recipes, choices and host code intact, even during an unfinished recipe edit. Keep the corresponding build folders, adapter and engine dependencies for as long as rollback matters. Each world has its own switch. A browser export is a standalone package, so keep its previous archive to roll back a web deployment.

## Deliver to Godot

Set `GODOT_BIN` to a Godot 4 executable with the required texture codecs. The demonstration uses Forward+ on Metal. Keep the existing game's physics, camera, environment, authored meshes, input and main scene. The standalone host exercises the delivered content. `attach` places a reusable scene in the game and reports the entry point. Inspect the dry run for conflicts. The game must supply the observer and any project-specific lighting and water setup. Check the actual host's script as well as the standalone views.

```sh
node tools/grove.mjs deliver river-bend
node tools/grove.mjs attach river-bend --dry-run
node tools/grove.mjs attach river-bend
node tools/grove.mjs native river-bend physics
node tools/grove.mjs native river-bend play
node tools/grove.mjs native river-bend measure
node tools/grove.mjs native river-bend film --duration 45
```

Godot’s terrain and foliage use [ArrayMesh](https://docs.godotengine.org/en/stable/classes/class_arraymesh.html) and [MultiMesh](https://docs.godotengine.org/en/stable/classes/class_multimesh.html). Geometry winding converts at the boundary. [HeightMapShape3D](https://docs.godotengine.org/en/stable/classes/class_heightmapshape3d.html) and independent obstacles support the character. A [worker](https://docs.godotengine.org/en/stable/classes/class_thread.html) prepares immutable page data. Rendering resources stay on the main thread. The standalone river has reflected scenery, wind and a time-varying current deflected by exposed stones. Its velocity field and wakes are visual approximations. The [rendering server](https://docs.godotengine.org/en/stable/classes/class_renderingserver.html) reports allocations that are distinct from process memory.

## Deliver to Thrum

The game uses a local Thrum checkout, Rust toolchain, locked engine dependencies and compatible `thrum-cook`. Set `THRUM_ROOT` to the checkout and `THRUM_COOK` to the executable. Optionally point `GROVE_CARGO_TARGET` at a shared local compilation cache. The consumer builds outside Thrum, runs Cargo offline and records the revision. The sample can pin a tested checkout through `revision` in its world-specific Thrum settings. The four-starter study uses the lower-level crates at [Thrum 822bd8f](https://github.com/thrum-engine/thrum/commit/822bd8fe4f97d0acee6c1136e00b633a391b15ee). Treat a change of engine revision as an integration change. A released game SDK is still needed.

A verified cook can reuse compatible prior actions and content. To test independence, choose a new `--out` and set `GROVE_COLD_COOK=1`. Rebuilding with `--reverse` changes the processing order. Compare actual content digests. A compilation cache and a world cache serve different purposes.

```sh
node tools/grove.mjs deliver river-bend
node tools/grove.mjs attach river-bend --dry-run
node tools/grove.mjs attach river-bend
node tools/grove.mjs native river-bend physics --walk
node tools/grove.mjs native river-bend reach
node tools/grove.mjs native river-bend stills --diagnose --light golden
node tools/grove.mjs native river-bend measure --benchmark 480 --diagnose
node tools/grove.mjs native river-bend pace --benchmark 720 --no-timing
node tools/grove.mjs native river-bend window --benchmark 300 --record
node tools/grove.mjs native river-bend film --duration 70 --light golden
node tools/grove.mjs native river-bend play
```

A successful cook proves the source publication. The Mac player and WebGPU host use the same Rust scene, collision heightfield, input, sky, mapped water, wind and detail bands. Use WASD, arrows or mouse, Shift to sprint and R to reset. For browser mouse look click the canvas. The playtest supports free movement within the supplied study. The sample keeps the main landscape and tree batches resident around `projection.rect` with distant scenery beyond. The supported areas measure 80 × 88 m in River Bend and 76 × 89 m in Cinder Reach. Ground detail streams in 6 m cells. The wider authored landscape has its own pages and IDs. Loading an entire travelling world through the game SDK remains open.

`attach --dry-run` prepares and checks builds while leaving the game binding alone. `attach` publishes the binding and bridge. Use the returned path in the host's Cargo dependencies, usually `grove-worlds = { path = "build/grove/bridge" }`. The `cargoPatches` field lists the engine’s local Cargo patches relative to the game root. If the game has its own Cargo workspace, merge those entries into the root manifest’s `[patch.crates-io]` and adjust the paths if the workspace is higher up. Keep any unrelated game patches. Use the same `Cargo.lock` as the engine for a fresh offline build. Open with `Environment::open(base, id)` where base is the build root. `split()` gives the host a `Ground` for `support` and `advance` and scenery to `attach` to its own `SkyGame`. The observer reports streaming. Keep the host clock, camera and movement. A host supplying its own weather or grade can opt out with `without_weather()` or `without_grading()` before splitting. See `integration/connected.rs` and `integration/station.rs` alongside the tool sources.

`reach` explores connected ground by moving the actual controller across sampled edges. Its sampling can miss narrow openings. `pace` measures uncapped offscreen work. `window` runs the Mac game on a bounded display and needs an active desktop. A window recording samples presented images. The separate `film` path steps the simulation at a fixed rate for inspection. Use `--walk` for normal walking in a timing run. The review route otherwise uses sprint speed. `--light golden` selects a game lighting preset and preserves the map.

`surfaces` exports registered terrain layers. `appearance` and `appearance --against` test a proposed terrain path and replacement cost. Their numbers describe a different configuration from the fixed game. The resident study uses baked colour plates with local detail, real engine atmosphere, surface currents, a game material hook and projected tree LODs. `--final` on delivery asks the cooker for its final profile. Keep test and release receipts distinct.

A named lighting preset or the base settings can include `"daylight": {"brokenSky": 1, "softMist": 1, "coolShade": 0.9}`. Each control ranges from zero to one and is off when omitted. They adjust partial cloud, the shape of the existing mist banks and the shadow grade. Check a view looking away from the sun as well as towards it. Quality detail requests High water on both devices unless the profile selects economy or the game explicitly sets `river.lean`. A profile's texture ceiling remains in force.

### Use weather over dry ground

Set `"weather": {"coverage": 0.69, "kind": 0.12, "haze": 17900, "seed": 191}` in the Thrum settings to enable the sky in a dry valley. Omission or `false` keeps a dry scene clear. A device's economy switch alone leaves that choice alone. A game with a water chart uses it for the weather and retains its default sky.

Dry scenes give the atmosphere a regular field of measured elevations, up to 129 × 129 samples. This is the ground for pooling haze and cloud shadows. The walkable floor stays at full resolution. The manifest has `weather.ground`, `water: null` and no river stage. The optional `weather.banks` list can include local haze with `affinity: "land"`. Inspect the same view at noon and low sun, then check a wet game to confirm currents still work.

### Carry materials into the mountains

Set `projection.uplands` in a Thrum settings file to shade the distant terrain from the same material sources as the play area. A single map covers the outer survey and mountain range. Ground pages blend into it over the last eight metres. Keep the apron enabled.

```json
{"side": 2048, "turf": 0.9, "rock": 0.51, "bands": 0, "weathering": 1, "snow": {"line": 46, "fade": 19, "hold": 0.29}}
```

- `side` can be 512, 1024, 1536 or 2048 pixels. The default is 1536. At 2048, allow 5.34 MiB for ASTC4x4 with mips. The allocator reserves this before distributing texture space to ground pages. Inspect `stats.uplands` and `textures` in `projection.json`.
- `turf` mixes the moss and duff maps. Higher `rock` exposes gneiss on gentler slopes. `bands` adds stripes following the direction and spacing of `transects.beds`. It defaults to their strength, otherwise zero. Each takes a value from zero to one.
- `weathering` ranges from zero (default) to one. The bake compares opposing slopes at 1, 4 and 12 metres. Recesses collect darker stains and hold snow longer than exposed ridges. Sedimentary bands vary in strength and thickness along the face. The shelter effect fades out at the survey edge. It uses existing ground textures and adds no runtime map.
- Omit `snow` to keep rock exposed. `line` sets elevation in metres and `fade` the width of the transition. A higher `hold` restricts snow to flatter ledges. This is a material treatment. It leaves ground height, footing and the tree population intact.
  With `weathering` enabled, the ground and outer chart share a wider range for snow. The bake compensates bare colours in linear light. Inspect the result after texture compression, including a worn trail, a cliff and the join between near and distant ground.

On both Thrum targets the detail pass projects rock grain in metres over the standing faces. It follows `transects.beds` across the edges of the ground pages. Bands without an explicit bed use horizontal layers spaced 4.2 m apart. With both bands and beds absent, the grain follows `strata`. Set `strata.fracture` to vary the broken joints, or omit it for unbroken stone. A worn path retains its own surface. The upright grain adds no texture allocation.

Check the full scene in backlight and side light. A surface can meet the budget and still show a change of scale at the edge of a detailed tile.

### Thrum browser

Install the Rust `wasm32-unknown-unknown` target and a wasm-bindgen CLI matching the checkout's lock. Set `WASM_BINDGEN` for another location. Set `PLAYWRIGHT_PATH` to a Playwright package and use Chrome with hardware WebGPU for automated inspection. The local server binds to loopback, reads the verified product stores and exposes the game and its required files only. It stops with the command. The package staging directory references those stores and is not a self-contained website.

```sh
node tools/grove.mjs browser river-bend serve
node tools/grove.mjs browser river-bend inspect --diagnose
node tools/grove.mjs browser river-bend measure --benchmark 1490 --fallback --light golden
node tools/grove.mjs browser river-bend measure --benchmark 1490 --fallback --light golden --record
node tools/grove.mjs browser river-bend film --duration 44 --diagnose
node tools/grove.mjs browser river-bend export --fallback
```

`export` writes a private, standalone Thrum playtest and a reproducible archive with a digest. Extract it anywhere, run `node serve.mjs` there and open the printed URL in Chrome. Only Node and a hardware WebGPU browser are needed to play. The export selects RGBA8 and compresses the game files for transport. It omits unused GPU profiles, source art, account data and the engine checkout. Rehearse this exact package with `browser river-bend inspect --against /path/to/extracted-folder` or substitute `measure` or `film`. The receipt separates compressed HTTP body bytes from decoded bytes and GPU costs.

Each new export includes `THRUM-ASSETS-LICENSE.txt` from the verified source pack, beside its play guide. Opening the package checks the notice against the receipt. The local server only exposes game payloads. Review your engine, game and third-party notices before distributing a build.

For an existing Node host import `openPackage` from the export's `serve.mjs`. Call `openPackage(dir).mount('/levels/field-station/')` once. The result handles a request when `handler(req,res)` returns true. In the client, import `openWorld` from `/levels/field-station/world.js` and await `openWorld(canvas)`. Read `opening`, query `ground.support(x,z)`, call `ground.advance(foot,dx,dz)` and drive `camera(eye,target,verticalFovDegrees)` and `frame(elapsedMs)` on the returned object. A busy frame returns false. Call `close()` on exit. The export's README and `integration/ranger.mjs` show the boundary.

The Chrome budget is in the receiving game's `delivery.devices.chrome`. Count all mips, shared sampled textures, wind weights, mesh buffers and transfer ceilings. Reserve replacement overlap for a future live swap. The quality sample allows 112 MiB for Chrome textures and 4 MiB of uploads per frame. Metal allows 64 MiB and 8 MiB respectively. The portable device profile uses the verified RGBA8 set. When matching adjacent floor tile densities frees enough memory, the fitter restores a full mip of the most visible leaf, rock and root charts. The charge includes every mip and leaves the wind and crown lookup grids intact. Keep `preferCompressed` off until the runtime can enable the adapter's actual format. Probing adapter features alone is insufficient. The `browser` settings take `percent` in 50, 67, 75, 85 or 100 and `detail` in full, quality, balanced or lean. Quality extends small-object visibility according to projected size. The latter two reduce decorative density and detail distance at every site independent of the route. Compare silhouettes, ground cover, wave motion and frame pacing before choosing.

`measure` records animation callbacks, attempted work, skipped slots, observed submission intervals and capacity. These are browser counters, including any scheduling delays. A callback is only an opportunity to submit. Report submitted frames per elapsed second and the long tail. A fixed-step movie records consecutive submitted images at a chosen simulation rate and can take much longer to capture than to play. Its playback rate proves nothing about live performance. WebAssembly memory capacity, GPU resources, staging high water and host RSS measure different things and must not be added.

For a browser change, run the archived deliveries in A B B A order on one machine with the same route. Use `node tools/grove.mjs compare runA runB repeatB repeatA`. It rechecks the timing trace, matches actual player and camera poses by tick throughout the walk and excludes the opening and stopped tail from its moving comparison. Inspect quality levels and repeat variation before attributing a difference to content. A withheld adapter name cannot establish that two runs used the same hardware. Older captures without a checksum report `verifiedHash: false`.

On new browser measurements, `measure.json` records the start and every fixed simulation tick in `physics`. The controller checks each foot position against its immutable support surface after the timed callbacks finish. These positions include steps between displayed views. The browser only collects this trace in measurement mode. A run that exceeds 65,536 recorded positions fails explicitly.

When both runs contain these steps, `compare` verifies each observation against its own controller, then matches every step through arrival including the eye, target, field of view, foot and distance. `physicsByQuarter` counts those matching steps. `sharedTicksByQuarter` separately counts presentations that coincided on the same simulation tick. If either measurement lacks the trace, at least two matching submissions per quarter are required. Fixed render percentages appear as `fixed-100`, `fixed-75` and so on. Older measurements can report only `fixed`. Check each run’s `render` settings and foliage detail as well as `singleQuality`.

## Evidence

For a full-frame reference, capture the same camera at its game size and at a larger output size. Keep the aspect ratio fixed for the same framing.

```sh
node tools/grove.mjs native canyon stills
node tools/grove.mjs native canyon stills --extent 3840x2160
```

Thrum accepts integer widths and heights from 240 to 4096 pixels here. The override applies only to a new native still run. The PNG dimensions must match the submitted frame. Read `summary.extent` and `summary.requestedPercent` together. A 4K output can still use the game's reconstruction and internal render scale. The override leaves the settings file, camera, fixed lighting and device limits intact. Matched comparisons and retained runs use their original extent.

Judge the entire frame at normal viewing size first. Use an unmodified screenshot as a composition guide, name the biome, and describe how the site developed. For example, a receding channel leaves open silt between raised deposits and cuts into one bank. Look for repeating shapes, noisy surfaces and inconsistent scale at the same display width. Keep a generated interpretation and its prompt separate from engine evidence and real field photographs. A generated image can move a bank, invent another trail or change the weather. The game owns the layout and the original camera.

For a motion recording, `workload RUN 42` compares estimated draws and triangles with the engine’s counters in 42 sampled frames. `continuity RUN` counts changes in the dominant detail level. Add `--pixels` to compare adjacent selections at the same pose, including blended shapes. Inspect both frames around a peak. A held before/after pair shows the full difference between the two models.

To recheck a single tree, copy its decimal placement key from `trace` or `switches.json`. Preserve every digit. Use the same recording for both versions.

```sh
node tools/grove.mjs continuity "$TAKE" --pixels --frames 144 --site "$KEY"
node tools/grove.mjs continuity "$TAKE" --pixels --frames 120-167 --site "$KEY" --against "$NEW_TAKE"
```

`--frames` uses the original zero-based frame numbers, including both ends of a range. It also reads the preceding submission to measure the change into the first requested frame. Browser callbacks without a new submission are skipped. `selection` reports the actual pair count and source frame numbers. Keep `--pixels` for `--site`. The surrounding scene still participates in depth tests. `tracked` summarises that placement’s visible changes and `timeline[].sitePixels` in `switches.json` records the individual counts. A missing placement fails the check. A zero count can also mean the placement was hidden.

For `foliageReplay: "radial-720-v1"`, selection uses distance to the plant pivot at a reference height of 720 pixels. Turning in place or changing render resolution alone leaves that distance unchanged. `trace` tests the screen pixel's share of the blend and the plant's fade toward its planted base. Older untagged scenes use the original depth and resolution estimate unless the recorded engine revision identifies the radial model. These offline measurements omit wind, temporal reconstruction and shading.

When `projection.crowns` is enabled on that engine, the outer mesh and its directional atlas share a transition centred on their fitted distance. The default width is 15% of the projected height at the handoff. At a 200-pixel threshold, both draw from 185 to 215 reference pixels. Thrum gives them complementary sets of screen pixels. Check `draw.impostorOverlap` for the number of crowns inside the transition when the engine reports it.

Set `crownBlend` between 0 and 0.5 in the Thrum settings or override it in `metal` or `browser`. Zero restores the immediate handoff for a comparison. Retained scenes without a transition and checkouts without the recognised radial selector keep the original behaviour. A game that changes device settings should check the motion and cost on both devices.

Use `node tools/grove.mjs match BEFORE AFTER --out checks` on two Thrum still runs. Inspect accepted pairs at matching camera, time, lighting and resolution, and check the reported engine revisions. `browser river-bend inspect --views FILE` locks the configured percentage for controlled views. Ordinary gameplay and timing runs still follow the adaptive setting. The comparison rejects older adaptive shots even when their final frame happened to use the same scale. Check `sameFormation` separately to see whether the projected early rock transforms and cliff mesh agreed. To separate a renderer change from a world change, retain the original output tree. `native river-bend stills --against RUN --views FILE` renders its published scene with the current engine. `native river-bend film --against RUN --duration 37` replays the beginning of a retained native walk and checks the motion. Choose a duration within the original recording.

Run `node tools/grove.mjs playback <film-directory>` on engine captures. Compare the attention sheet with full-size frames on either side of a jump, then watch the motion. Look for thinning at the edge of the camera, false light through solid ridges, contact gaps, hard LOD bands, frozen branches and water or shadows that follow the observer. To revisit Godot views, give `native river-bend revisit --settings file.json` a motion file and frame numbers. Change height, tilt and bearing to inspect the underside or the ground contact. A fixed bearing and a new yaw can still hide a joint.

```json
{"motion":"path/to/motion.json","frames":[355,{"frame":355,"raise":0.4,"turn":-32,"tilt":-17}],"mirror":true}
```

To compare an old and new delivery from a newly discovered angle, use `native river-bend stills --against <native-run> --views views.json` on both runs. Retain the native run and its exhibit, store and scatter data. Lighting, wind and quality come from the selected run. The player is compiled from today's source. Check `reference.sameBinary` before attributing a visible difference to content alone.

For a Thrum run, use `streaming <run>` to check active page keys against the camera and `lens <run>` to find foliage close to the eye. Use `compare` only with matching replays. Compare repeated stills in identical light with and without `--still-air` using `sway <wind-run> <still-run>`. Inspect the moving water independently.

`trace <run> 12.33s 0.46 0.52` targets a point in the image using fractions from the left and top. Use a saved frame number in place of elapsed time for stills. The tool estimates hits from the recorded camera, delivered meshes, detail selection and alpha. The result can identify vegetation, a transformed boulder, a log, roots or a ground tile. For recordings that retain the gravel template and live page keys, the same query identifies a specific chip, its page, row, triangle, texture swatch and UV. Streamed grass and needles are still excluded. A separate chart sample reports water depth and velocity before the solid hit, ignoring waves and refraction. Ambiguous edges need visual confirmation. Revisit the resulting `views.json` with `native river-bend stills --views FILE` or `browser river-bend inspect --views FILE` on the corresponding build. When available, `cutaway.json` removes neighbours and `closest.json` holds the nearest detail level. Those are diagnostic views. Confirm any issue again in the complete scene. For plants, `visibility.json` records how much of the target the geometry would hide and any replacement camera. For plants, `primary.json` collects the clearer views. Where a close view was obstructed, `stress.json` keeps the difficult angles for comparison. An eye inside a trunk can make the tree vanish. Close views respect Thrum’s 10 cm near plane by moving back and narrowing the lens. For plants up to 1.5 m, `attachment.json` reports a separate search for adjacent samples on the stem and its support near the base. It rejects views through the backs of solid supports. Inspect the close shot and its wider framing together. The frame numbers are zero-based in `inspection.json`. Check the image list for the corresponding browser file. A missing candidate means unresolved visibility. Visible contact in a picture cannot establish the absence of gaps or intersections.

`retakes` accepts a mixture of plant, stone and terrain picks in one world. Surface cameras aim at the selected point. Gravel views look across the bank and down at the soil contact. The audit checks the corners of the near plane for terrain intrusion. Ground views consider other chips that were resident at the original frame. These are geometric estimates. Check the actual capture for changing detail, moving blades, refraction and any obstruction. Legacy terrain traces are labelled when they lack visibility checks.

Artist-defined plant features also have two lists. `sections` keeps the supplied cameras exactly. `focus` offers a second set at the same target size when a view clips, looks through ground, loses the plant to the projected detail test or mainly hits a neighbour. Inspect the original and the alternative. The estimated obstruction, pivot depth and change of angle are in `sightlines.json`. Check any frame listed in `unresolved` before trusting the contact sheet. Moving the camera cannot resolve an engine defect.

For a rigid rock, `contact.json` describes crossings sampled along mesh edges against the delivered ground. Low and elevated views target the exposed seam. The lowest sample is explicitly marked if the search finds no crossing. Use `node "$KIT/integration/stones.mjs" "$EXHIBIT"` with the projection directory for a full rock audit. It checks rigid and batched vertices against the game floor and foot clearance at each tier, then measures crowding in plan view above 12 cm. Projected overlaps can include objects at different elevations. Review them in the game before judging a defect.

Cinder Reach’s `projection.escarpment.bed` turns steep groups of standing columns into weathered ledges. Set `pitch` in metres (0.51 to 2) and `strike` in degrees to control the shared pattern of fractures. The crests fit the existing collision volumes. The lower plates fit the triangle floor and the game's step limit. A world-space contact pass darkens soil at actual exposed footprints. This is a Thrum projection of the site's geological anchors. The Godot adapter still uses the original column assets.

Use `node "$KIT/integration/root-clearance.mjs" "$EXHIBIT" scarp` to check the delivered cliff faces. Substitute `roots` for trunks and rhizomes or `holdfast` for the clinging roots on exposed hosts. The check clips triangles against the play bounds, terrain and circular player exclusions. It measures the maximum protrusion outside obstructions. For roots, `crests` also counts unique edges with both ends over 6 mm above ground that dip more than 2 mm below a ridge. The reverse count covers edges that rise over 2 mm out of a hollow while both ends are buried by over 1 mm. Follow up with close inspection. Roots can legitimately emerge from the earth more than once. It cannot certify that an entire valley is connected or a particular shape looks convincing.

### Does the river move?

Hold a camera over a boulder, a bright reflection and a sheltered reach. In `views.json` repeat each frame index at least three times. With a fixed scale and identical lighting, record Thrum stills normally and again with `--no-flow-bands`. Use `ripples <normal> <control>` for the extra response due to current-driven surface detail. A still riverbank is a useful check on the comparison. The control keeps the water level, chart, wind waves and sky.

For leaves and grass, use `--still-air` and `sway <normal> <control>`. This affects vegetation wind. For either comparison, the image on the right shows the range over time of the difference from the simultaneous control. A static colour shift vanishes. Moving shadows, reflections, reconstruction and secondary lighting can contribute. Watch gameplay to decide whether the motion looks natural.

### Walk somewhere new

`explore` uses Thrum's measured reachable ground and player recordings to suggest a walk through the parts that have had little attention. It favours dry, off-trail ground. The proposed settings and preview have no influence on the world. The controller still needs to try the route.

```sh
node tools/grove.mjs native river-bend reach
node tools/grove.mjs explore "$REACH" "$WALK" --duration 40
node tools/grove.mjs native river-bend physics --walk --settings "$PLAN/settings.json"
node tools/grove.mjs native river-bend film --walk --settings "$PLAN/settings.json" --duration 40
node tools/grove.mjs explore "$REACH" "$WALK" "$NEW_WALK"
```

Use the reach run's `out` for `REACH`, the exploration result's `path` for `PLAN` and actual recording directories for walks. With no walks, planning starts from spawn. For an inexpensive preview give `$PLAN/views.json` to `stills --views`. Camera previews, straight-line estimates and the navigation probe never count as a recorded walk. Add `--no-timing` to `physics` or `reach` if system process counters are unavailable.

`coverage.png` and `product.json` count reachable cell centres within 3 m horizontally of a submitted player sample once. Occlusion, direction of view and full map visibility are outside this metric. Off-trail distance uses a margin of 3 m beyond the authored trail’s lateral edge. A walk needs the same area, terrain and controller. Recompute the reach map after world changes. Movement from Godot uses its own controller.

### Ground contact across levels of detail

A Thrum candidate can be checked without switching the game. Use its edition ID from `stage` or `editions`. A retained take of the same world and output dimensions also lets you predict changes from a previous walk without starting the renderer.

```sh
node tools/grove.mjs contacts river-bend "$CANDIDATE"
node tools/grove.mjs workload "$TAKE" 24 --edition "$CANDIDATE"
node tools/grove.mjs continuity "$WALK" --pixels --edition "$CANDIDATE"
```

`contacts` returns JSON and exits nonzero for an uncertain or exposed base, a broken outer join, a root crossing or an obstacle above the player's step height. It combines the staging report with checks on the actual mounted plant bank, exported meshes and the triangular walking floor. It also checks the joints on reduced roots and every outer survey seam, including mixed detail levels. A missing optional layer is reported as null. It covers supported stem materials, clumps and needles at rest. Inspect cards, bent leaves, moving shadows, distant floor simplifications and actual play separately. A pass cannot guarantee that a shot looks good.

`--edition` uses that staged Thrum mount on the recorded camera and resolution sequence. Estimates exclude lighting, wind and time taken on the device. Match real Metal and browser takes before accepting a change.

The source, full projection and device profile can have different counts. Inspect each separately. `EXHIBIT` is the projection for this run under `$BASE/exhibit`. A browser package names its exhibit in `product.json`. `KIT` points at the installed `factory/scripts/grove` directory.

```sh
node "$KIT/integration/litter.mjs" "$BASE/products" river-bend
node "$KIT/integration/strandline.mjs" "$EXHIBIT" all
node "$KIT/integration/strandline.mjs" "$EXHIBIT" all "$BASE/products" "$RUN"
```

Choose `all` for twigs, `washed` for water-deposited twigs or `cones` for cones. The last check reads the instance data retained for the capture, including the quality setting. A missing instance can reflect deliberate thinning. A lowest vertex over 3 mm above grade or more than 25 mm below it fails contact. A half over 20 mm clear is worth a closer look. These are vertex samples of static meshes against the terrain. A stone, root or moving surface may still intersect them.

For multi-stem shrubs, `node "$KIT/integration/shoots.mjs" "$EXHIBIT" "$RUN"` separates the shoots by mesh connectivity and checks each cut end against the game floor. Omit the run to test the full projection. A stem may have soil contact with part of its cut end exposed. The check reports both conditions using a 3 mm tolerance for the four salal tiers within player bounds.

### Do the fallen leaves sit on the riverbank?

In a draped Thrum build, the stone and wood placements and the gravel pages come first. Loose leaves can turn, bend over a support or slip a short distance. Pinned and authored leaves keep their heading and horizontal anchor. The build tests both wood tiers, the stone tiers and the two gravel topologies, then stacks leaves in stable order. `stats.leafFall.fit` records corrections and remaining conflicts. `maxSoilGap` measures height above soil even when a leaf rests on wood or rock. Inspect high values from the side.

`node "$KIT/integration/drape-check.mjs" "$EXHIBIT"` reads the finished GLBs and placement buffers independently. Compare `bladePairs`, `stalkPairs`, `againstWood`, `againstRocks` and `againstGravel` across builds. Counts describe intersecting triangle pairs and include the transparent edges of cards. The test checks open edge crossings at rest. It cannot certify containment, wind, coplanar overlap or intermediate shapes during a detail transition.

`trace` can recover an individual leaf and petiole by triangle from `drifts.json` in the retained exhibit. This lookup stays out of the shipped game. It records any shift from the seed and the amount of bend, so a grouped draw can be inspected without separating the plants into thousands of calls.

### Is the downhill edge buried?

`check` measures the bottom edges of every solid fir and parasol trunk against the full map, including the places where an edge crosses a terrain triangle. It reports the least cover and location under `fits`. Each trunk uses the same elevation through every detail change. Tree cards have no solid foot. Thrum checks the footprint again when it converts the stretch to a uniform scale.

`node tools/grove.mjs footing river-bend` frames the downhill side at greatest risk, even beyond the usual play area. Add a tree ID to revisit a specific placement. The reported `rawGap` predicts the opening before fitting. Use the resulting files to inspect the actual fit. The last view uses an accessible nearby position for the player. The detail views check the line of sight from several heights and can move under a covering canopy.

```sh
node tools/grove.mjs native river-bend stills --settings "$SETTINGS" --views "$VIEWS"
node tools/grove.mjs browser river-bend inspect --settings "$SETTINGS" --views "$VIEWS"
node "$KIT/integration/shoots.mjs" "$EXHIBIT" "$RUN" trunks
```

The last command checks the retained instances against their own game floor in the player bounds. It fails on an exposed edge over 3 mm. A root, a stump or another tree can still hide a join. Use the low cross-slope and elevated views together with a wider one. The cameras can be above ground the player cannot climb.

### Where stem meets canopy

On the Cinder Reach umbrella trees, the smooth stem and pleated gills share a ring. The Thrum projection fits a common tint and roughness to the join, carries fibres onto the first gill rows and tries to preserve angular texture resolution on the browser. Inspect it looking up into the crown and across the stem at close range.

Use `node "$KIT/integration/joint-light.mjs" "$EXHIBIT" "$RUN"` for each target. This checks the actual UVs, positions, shading normals, tints and colour plates at matching vertices in three levels of detail. It estimates the largest RGB change before lighting, in 8-bit display units, with bilinear level-zero sampling. Compression, mips, occlusion, animation and back-face lighting still need a rendered view.

### Fitting a broad plant on a steep site

Thrum's Cinder Reach projection seats each rosette on the exposed surface of the ground, rock or tree root. The three shared poses use inclinations of 0°, 20° and 39°. The solver can vary heading and growth. A procedural seed can find a better site inside its existing space by trading size for reach. The competition disc stays within the original reservation. Other identifiers have no permission to shift horizontally. The fitted stem may be off centre in its original page. Trace by ID. The scene keeps the same wind charts, placement IDs and detail counts.

The projection stores solved poses in `seating` next to `exhibit`. This small cache can serve different graphics targets that have matching terrain, solid geometry, seeds, plant shapes and solver inputs. The target still generates its own batches, materials and textures. In `projection.json` compare `stats.inclination.poses` and the bank digest across projections.

Run `node "$KIT/integration/crowns.mjs" "$EXHIBIT" "$OUT"` to read the finished meshes back. Inspect `audit.json` and replay `views.json` with `native cinder stills --views "$OUT/views.json"` or `browser cinder inspect --fallback --views "$OUT/views.json"`. Reuse those views after a change. The cameras include low and overhead views even if every severe warning has cleared.

Each tier reports outer leaf samples more than 3 mm beneath the highest surface, plants with a tip more than 26 mm under it, and plants that exceed 4.6% of their own reach bounded between 3 and 26 mm. A separate shoulder test looks for a hanging base. The upper surface can overstate burial under an overhang. Samples can miss intersections between vertices, small stones, or collisions during motion. The fine roots are excluded as supports for their own plants.

## Visual review

The camera runner needs local Chrome and Playwright. Set `PLAYWRIGHT_PATH` to an installed Playwright module if needed. Run from the asset library root.

```sh
node factory/scripts/grove/review.mjs <products> cinder parasol-4 <out>
node factory/scripts/grove/review.mjs --glb specimen.glb <out> sections.json
```

Open `turn.jpg`, `sections.jpg` and the full-size PNGs. The camera targets are in the exported model's coordinates, with Y up. A model can describe its inspection points in `extras.inspect`. The optional JSON file is a list of the same points. Use a meaningful section name, a three-component `point` and a frame `width` in metres. Angles describe the camera position. Zero yaw looks from +Z. Negative pitch puts the camera under the target. An explicit `eye` puts a perspective camera inside the silhouette. Use `requires` to check for visible surfaces with the given glTF material names at the joint. Frame the junction from a grazing and a steep angle when it is hidden.

The Three.js studio imports the real GLB under neutral lighting. It records camera poses, file hashes, triangle counts and silhouette comparisons in `capture.json`. Automatic divisions are scouting views. Check what is visible and supply better target points if needed. Revisit movement, light, scale and changes in detail in the actual scene. A completed capture still needs visual judgment.

## Reproduce the clean installation

From a trusted unpacked installer, use a new temporary directory for each run. After setting the engine variables above, run the exercise without opening an editor.

```sh
node runtime/factory/scripts/grove/integration/exercise.mjs "$PWD" /path/to/empty-run --thrum --both --cold --browser
```

The exercise starts a small separate game, installs Grove, connects the environment, keeps a tree and clears part of a glade. It stages a replacement while the first edition remains active, switches editions, restores and runs the previous one with a broken draft recipe, then switches forward. It compares the rebuilt site's pages and controller contacts, challenges the result with a reversed clean build and loads the other biome. Its logs and `proof.json` are written beside the test game. Use `--offline` with a warm npm cache. For the separate Godot exercise omit both `--thrum` and `--browser`. A successful exercise proves the fixture on the tested host. Real projects still need their own art and movement review.

## Sources and review intent

The stock image in the original conversation establishes composition and mood. It is not part of this package. The forest palette and growth rules draw on [Douglas fir](https://landscapeplants.oregonstate.edu/plants/pseudotsuga-menziesii), [vine maple](https://landscapeplants.oregonstate.edu/plants/acer-circinatum), [western sword fern](https://landscapeplants.oregonstate.edu/plants/polystichum-munitum), [redwood sorrel](https://burkeherbarium.org/imagecollection/taxon.php?Taxon=Oxalis+oregana) and [riparian willow](https://www.riversedgewest.org/sites/default/files/resource-center-documents/Field_Guide_Common_Riparian_Plants_Intermtn_West.pdf#page=38). The [large-leaved lupine](https://burkeherbarium.org/imagecollection/taxon.php?Taxon=Lupinus+polyphyllus) and the [UC Davis flower guide](https://tahoe.ucdavis.edu/sites/g/files/dgvnsk4286/files/inline-files/Docent%20Manual%20Chapter%203_complete.pdf#page=38) informed the folded petals. [Philadelphia fleabane](https://burkeherbarium.org/imagecollection/taxon.php?Taxon=Erigeron+philadelphicus) inspired the white ray florets. [USGS bed material observations](https://pubs.usgs.gov/sir/2011/5041/pdf/sir20115041.pdf#page=82) inform the scale of gravel bars. Additional references include [fir cones](https://www.portland.gov/trees/pseudotsuga-menziesii), [salal](https://gardenecology.pdx.edu/plants/gaultheria-shallon-salal/index.html) and [columnar jointing](https://www.nps.gov/subjects/volcanoes/columnar-jointing.htm). The scene is an authored habitat. It does not assert a surveyed location or botanical census.

Preserve a provider's output and prompt, model, date, usage rights and hash when adopting generated sources. The kit retains Nano Banana colour and silhouette studies, a procedural stump and headless Blender unions. Judge their geometry and masks independently. Generated depth or normals need a known physical scale, seam checks and inspection under raking light. Use a baked reference when precision matters. Keep colour in sRGB, normal and scalar channels linear, cutout coverage stable in mips and tangents consistent with the [glTF convention](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html). The runtime owns animation and material behaviour. Weather, breakage and growth require explicit game integration for each family.

## Thrum Assets licensing

The public pack is [MIT](https://github.com/ryannel/thrum-assets/blob/v0.2.0/LICENSE). Include the complete notice with copies or substantial portions, including in distributed games using those assets. The installer places it at `.grove/THRUM-ASSETS-LICENSE.txt`. Copy it to the shipped product’s third-party notices when applicable.

Only pin a release that passed the [source review](https://github.com/ryannel/thrum-assets/blob/main/CONTRIBUTING.md). The lock binds the source inventory, review records, generator metadata and notice. New material requires a rights review before inclusion. Game-owned content keeps its own terms.
