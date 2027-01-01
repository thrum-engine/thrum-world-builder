# Planting and measuring a stand

Use the same model for many plants. Give the nearest bank the detail that reads at walking distance. Spend the remaining budget on the range of shapes and ages visible from the path.

## Site a patch

In `world/production.json`, place bounds inside the surveyed world, in metres ordered west, north, east, south (minimum X and Z first). For example, a small stream bank in a world named `creek` could use the following recipe.

```json
{
  "schema": 1,
  "worlds": {
    "creek": {
      "patches": [
        {
          "id": "bank", "kit": "alder", "members": ["v0", "v2"],
          "bounds": [-12, -9, 12, 4], "spacing": 4.5, "lod": "auto",
          "habitat": true, "gust": 22, "maximum": 10
        },
        {
          "id": "fronds", "kit": "ladyfern", "members": ["v1", "v2"],
          "bounds": [-10, -8, 10, 4], "spacing": 0.75, "density": 0.8,
          "scale": [0.85, 1.15], "lod": 0, "maximum": 96,
          "habitat": true, "bendAway": true, "gust": 22
        }
      ],
      "plantBudget": {
        "viewMiB": 32, "glbMiB": 12, "instances": 120,
        "largestModelTriangles": 7100, "allMeshTriangles": 400000
      }
    }
  }
}
```

These are example limits for a small scene. The compiler counts **all** the world's plant groups, including earlier procedural populations. Change the limits for the game. A cap violation fails the build with the measured cost. It never silently thins a requested stand.

- Use a stable patch `id`. Density extends a ranked set of sites. Species members use the kit's variant numbers, such as `v0`. Omit `members` for all forms. A published species starts at level 1 and trees default to solid trunks. A Craft family uses its named members and starts at level 0.
- Place the canopy first. `habitat` uses published growing conditions, soil depth, moisture, light, slope, trail clearance and available inundation history. Later patches see earlier canopies. Suitability can leave a patch empty. Read `patches[].rejected` in the SDK receipt before setting a required `minimum`.
- `ranges` filters named survey fields. The default `flood` setting, `dry`, rejects high water. `periodic` tests mean water. `wet` allows submerged sites. Give a wetland species a suitable elevation or depth range too. A wet patch alone does not require water.
- The fitter checks the delivered terrain at the transformed support points of plants with several roots. A cushion of moss needs an explicit mat footprint with a pinned skirt. It has no rigid trunk. A steep lip, paving or water at the rim can rule out a site that looks fine at its centre. Host-dependent fungi belong on a host.
- `gust` reserves space around authored obstacles for the painted crown at the chosen **peak** wind speed in m/s. Include the game's gusts. This setting does not set the weather. Neighbouring crowns can still overlap.
- `shelter` lets plants in the lee of a ridge, building or windbreak move less. Use it with a site surveyed with `weatherHistory`, as described below.
- `bendAway` lets soft plants part along moving bodies' tracks and spring back. It requires positive reach on painted growth. Root weights stay fixed. Brush reach scales with the plant and adds no collision shape. Use `solid` separately. For an existing procedural group use `worlds.creek.plants.ladyfern.bendAway`. In Rust use `Plants::of(model).bend_away(radius)` with a positive unscaled radius in metres.

The options `habitat`, `gust`, `shelter` and `bendAway` on a patch require a published species. Check the current library with `describe assets <id>`. Older kits can lack site or contact measurements. Rebuild them from reviewed ingredients.

Brush contact uses the same recent tracks as the grass, even on bare soil. The authored radius controls when the stem moves. The renderer measures the actual span of the model so that a passing body can fold the tip of a long frond while its stem stays put. Both recover over 1.8 seconds. Use this on soft ground cover around paths. It approximates the space a body occupies, so a leaf can still clip through it. For a solid obstacle use a separate collision shape. The GPU instance stays at 64 bytes.

The compiler splits large groups into plantings of at most 20,000. The renderer tracks motion in nearby squares, including plants just outside the picture that can cast a shadow. Allow eight CPU bytes per occupied square for the offsets into two frames of motion. Each nearby plant uses another 16 bytes for wind, eight more with contact enabled and two for automatic mesh selection. These figures cover the values stored in motion history. The arrays retain capacity between frames.

## Choose contact and clearance

The stock catalogue supports the following combinations. Check the delivered kit for a custom plant. A rigid plant can still sway in the wind.

| Planting | Body response at unit scale | Ground check |
| --- | --- | --- |
| Trillium, foamflower, bleeding heart | 0.18, 0.20, 0.24 m | Stalk bases |
| Deer fern, lady fern, leather fern | 0.28, 0.38, 0.51 m | Crown or individual frond bases |
| Sawgrass | 0.37 m | Foot of every tiller, including non-flowering ones |
| Huckleberry, salmonberry, dogwood | 0.45, 0.52, 0.55 m | Separate cane bases |
| Alder, cedar, hemlock, palmetto, mangrove | Use trunk collision | Roots, trunk rim or stilt tips |
| Cushion moss | None | Outer skirt of the mat |
| Polypore | None | Attach to a host surface |

These are interaction radii. To keep a plant clear of a wall, take the larger of its measured horizontal reach and root radius, add the movement allowance, multiply by the instance scale and add `clearance` (0.08 m by default). Use the full peak gust even for a sheltered site, since the wind can turn. The [wind sampler](../factory/scripts/grove/sdk/bend.mjs) also provides the horizontal allowance. Pass the maximum stem and flutter weights as fractions, using the bytes of the selected level divided by 255.

For example, the middle mesh of stock salmonberry `v1` at unit scale needs about 1.04 m from a reserved structure at a 22 m/s peak gust. With body contact enabled, reserve about 1.92 m. The plant can fold much farther under a body than it sways in that wind.

On a bank, keep an eye on `patches[].rejected.supports` and `groups[].contact.shallowest`. A patch can turn or lower a plant to seat all its supports. If a foot would hang over the bank, reach paving or fall outside the survey, the fitter can reject that candidate. A held placement keeps its original pose and fails the check if the ground no longer reaches its feet.

## Let a windbreak shelter the understory

The site survey records the direction the wind **travels** in `weatherHistory.gust`, in metres per second along east and south. For example, `[22, 0]` blows east. A site with a matching `wind_exposure` field can use `"shelter": true` on either a species patch or a procedural population such as `worlds.creek.plants.ladyfern`. Rebuild the survey after moving a windbreak. The storm's past effects on growth and the game's live weather remain separate.

The compiler samples the ground wind shadow at each plant and estimates the wind reaching 65% of its standing height. High crowns can clear a low bank. At runtime a wind along the survey bearing gets the full effect of the shelter. Protection fades with the squared cosine of the angle and disappears at a right angle or beyond. Budget the full gust even for a sheltered site. A passing body can reach a sheltered plant.

The report's `groups[].wind` records the bearing vector, number of protected sites, byte range and storage cost. A group with shelter uses one extra byte per placement in the same order as the transform page. A fully exposed group uses no extra page. A picked plant reports its exposure between 0 and 1. In Rust, `Plants::at_with_wind((1, 0), sites)` takes rows of name, transform and exposure byte from 0 (still) to 255 (open). The model and its distant views are shared.

## Choose detail for each plant

Leave out `lod` or write `"lod": "auto"` on the patch. In the example the alders can use the middle and far files of each variant. Two neighbours at the same distance can use different meshes if one is taller. A narrow lens keeps the larger plants detailed farther out. Each fern in the example uses the pinned level 0. Use a numeric `lod` to load only that file, including for a memory limit or a controlled comparison. All choices retain Thrum's distant views.

For generated populations set `worlds.creek.plants.alder.lod` in the same way. Their first model still follows the population budget. A generated species or a Craft member can use up to two measured reductions. Each must save at least a quarter of the preceding mesh's triangles. Check the same foot, units, facing, canopy and wind weights across files. The engine can skip an unsuitable mesh. Recompile the world with a version of the SDK that includes `Plants::distant`.

In the SDK receipt, `groups[].level` is the original. Each optional `distant[]` entry names a cheaper file and gives its size, triangle count and nominal `blendPixels720` interval, smaller height first. Follow a plant on retreat from the high end to the low end. A stable variation of up to six percent separates neighbouring plants. A wide plant or a larger drop in detail keeps its finer mesh longer. A separate threshold on approach prevents small camera movements from reversing a settled choice. During a change the two draws divide the pixels between them. The placement, shade, motion and wind exposure belong to one plant. Picking reports the available levels.

The distances in the receipt assume a stationary camera aimed at the plant. At the edge of a wide picture, a crown can count as up to 25% larger between meshes. After two consecutive advances the renderer allows for the distance the camera will cover during a fade. This helps on a fast approach without extending the outer distance for meshes. A stop, retreat or cut cancels the prediction. Test a fast pass at the edge of the frame as well as a slow walk down the centre.

On an open crown the bare wood can account for most of the triangles. When two levels share a leaf map and height, the engine can keep the original moving leaves on the simpler wood. This needs one solid part and one two-sided cutout with wind paint. It still saves at least four ninths of the original triangles and spends at most a third more than the cheaper file. In that case `drawTriangles` counts both parts in the draw. `triangles` and `glb` always describe the file. The two parts use existing buffers and materials.

## Budget geometry and distant views separately

For an individual species in a game with Grove installed, run `node tools/grove.mjs asset alder`. Open the printed `family` directory and follow `family.json` → `registry` → `alder-0` → `levels`. Compare `glbBytes`, `cost.viewBytes` and `cost.lampShadows` there before choosing a source level. The `bytes` field counts just the mesh. Keep the exported `_WIND` attribute. A static viewer displays the rest pose.

The compiler emits one self-contained GLB per selected model and placement data per group. Standalone exports keep the used strips of shared bark and flower atlases when the UVs, gutters and image sizes allow it. The kit keeps the original shared sheets. Check `groups` for each model and `wood` for the whole scene.

| Receipt value | What it counts | First adjustment |
| --- | --- | --- |
| `instances` | All planted copies | Reduce density or set a patch maximum |
| `models` and `meshFiles` | Distinct originals and all distinct mesh files respectively | Reuse variants across patches |
| `triangles` and `glbBytes` | Each distinct file once, including reductions | Share variants or pin a source |
| `allMeshTriangles` | Conservative sum if every plant drew its most expensive adjacent pair together | Check the budget again after enabling automatic selection |
| `largestModelTriangles` | Largest selected mesh | Inspect `withoutLampShadows` above 24,000 triangles |
| `views` and `viewBytes` | Distant images per distinct original | Check the next threshold before adding geometry |

The original model sets the band for the final switch to stored views. It spans 72% to 100% of `clamp(sqrt(0.9 × triangles), 20, 150)` pixels of projected plant height. Automatic selection settles on one side of the band and retains the original's wind lean at least until the last mesh fades. The runtime generates 36 views with two RGBA8 images each and six mip levels. The [cost model](../factory/scripts/grove/sdk/wood-budget.mjs) estimates this image payload. Source maps, scratch memory, allocation padding, visibility and overdraw affect the actual frame.

The renderer uses 720 reference pixels at every output resolution. A cheaper mesh can stay on screen further away. At the same viewpoint a stand of far models can submit **more mesh triangles** than a stand of middle models that have already switched to their stored views. Measure the actual approach and retreat, including the region where both are drawn. A distant ridge, a lake seen at a shallow angle and a path inside the canopy put different loads on the GPU.

In a [species performance report](#check-an-authored-species), each level's `distances` gives two intervals for that level **pinned on its own**, in metres from the eye to the centre of the model's rest height. They assume full detail, a 50° vertical field of view and unit scale.

- `meshToViewsM` gives the start and end of the handover. Projection includes the part below the root. A zero means the corresponding threshold is closer than the renderer's 10 cm minimum projection distance.
- `leanFadeM` gives the start and end of the reduction in wind lean. It depends on the height above the root and stays the same across lenses. A rigid model with no moving weights reports null.

For example, salmonberry v0 hands over to stored views at about 16.52–22.94 m with the middle mesh and 33.11–45.99 m with the far mesh. Both keep full lean to 24.62 m and finish fading at 35.18 m. Automatic selection can switch to the far mesh around 6.42–8.02 m and still use the middle source's stored views. To check a different perspective lens or plant size use `woodDistances(triangles, {low, top, verticalFov, scale, moves})` in the cost model. Supply the lowest and highest local Y in metres before scaling and the vertical field of view in degrees.

| Source triangles | Image side | Approximate cost per distinct model |
| ---: | ---: | ---: |
| 1–1,440 | 64 px | 1.50 MiB |
| 1,441–7,111 | 128 px | 6.00 MiB |
| 7,112 and above | 256 px | 23.99 MiB |

Automatic groups share one set of distant images per original, even when the last mesh comes from another file. Sum only what a particular scene loads. The registry's `estMeshKiB` plans the near mesh set. `libraryMeshKiB` covers the three stored levels.

For a path through a forest, start with level 1 for the canopy, level 0 for flowers and ferns within reach and level 2 for a distant bank. Keep the same few models in adjacent patches. Review a slope from below as well as from above. A low Sun can expose gaps between branches that a top-down preview hides. In dense patches check the cost of drawing overlapping cutouts before adding leaf layers.

Thrum finds the closest cutouts and distant views in a depth pass. It can skip lighting wood behind them. Each distant view keeps its coverage, depth and leaf fraction together, so its shadow or silhouette can use just one of the two images. Keep both images when budgeting memory. Lighting still needs the colour and surface normal.

For example, thirteen different 128 px models use about 78 MiB for their distant images, whether planted once or hundreds of times. Moving seven of them to 256 px raises that estimate to 204 MiB. Removing a few hidden sprays from a model close to a threshold can save more memory than simplifying every tree in the stand. Keep the outline, flowering tips and branch attachments in view when making that choice.

## Export a portable wind loop

For tools that play glTF animations, run the following command from Studio.

```sh
THRUM_OFFLINE=1 node world-builder/landscapes/factory/scripts/grove/cli.mjs \
  asset ladyfern --wind-loop 12 --out projects/fern-study
```

In the printed `loop.dir`, open a GLB and play its Wind action on repeat. The number sets a constant wind speed in m/s from 0.05 to 150 along local +X. Use 12 for a breezy bank. Motion repeats after 64 seconds. Match the clock when switching detail. Offset neighbouring instances along the timeline for variation.

The clip takes up to eight position morph targets, within the [glTF 2.0 implementation recommendation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#_morph_targets). A single weight track drives stem lean, crosswind and three pairs of oscillations. Positions at the base stay fixed. The exporter approximates the small vertical sag over one gust, interpolates 32 keys per second and retains the original normals. Rigid models pass through unchanged. `loops.json` lists the size, number of targets and hashes of each source and playback file.

These copies cost extra vertex storage. They play one weather condition. For live wind, shelter or body response, ship the smaller models in `family`. Those files carry the original rest positions and `_WIND` paint. Both outputs can be requested together with `--motion --wind-loop 12`.

The viewer and loop exporter also accept `fir`, `fern`, `maple`, `willow`, `salal`, `sorrel`, `flower`, `tuft` and `parasol`. Some of these families have a fourth level labelled Distant. Its sheet can extend past the shoot tips. Each form uses the near model's height for motion at every level so the clock stays in phase. The measured height shown in the viewer still belongs to the selected mesh.

## Check an authored species

For an interactive check, run this from Studio with an output path outside the game assets.

```sh
THRUM_OFFLINE=1 node world-builder/landscapes/factory/scripts/grove/cli.mjs \
  asset alder --motion --out projects/alder-study
```

Open the printed `motion` page in a browser with WebGL 2. Everything loads locally. The review stores a copy of each GLB under `models/` so it can also work from disk without a server. Ship the original models from `family`. At rest, compare the tips across levels. Then use an 18 m/s wind, pause mid-sway and inspect a fork in backlight. The Surface menu shows the stem, branch and flutter weights separately. A fixed root should be dark on all three. The shadow uses the same deformation. The viewer tests the actual exported meshes. Thrum's runtime transition, weather, local shelter and contact need an in-game check.

Choose **Auto** on a species with a compatible middle and far pair. Zoom out and back in. The readout shows the current mesh and the plant's height in a 720 px reference view. The camera is orthographic, so zoom sets the apparent size. The viewer changes detail even when wind is paused. It reports both files' combined size, the triangles currently drawn and one set of distant views. It only renders meshes. Choose a fixed level to save that GLB.

For a WebGL game, the portable [wind sampler and vertex helper](../factory/scripts/grove/sdk/bend.mjs) share a 64-second cycle. `windFrame` writes two `vec4` uniforms for one model at unit scale. Supply the speed the plant feels, its stable phase in turns and the local wind angle in radians from +X towards +Z. Apply `groveBend` to the original local position before transforming to world space. Pass `_WIND` as four normalized bytes. Use the same result for colour, depth and shadows. For a large stand use Thrum's instanced plant path.

Run from `landscapes/` with the local ingredients installed.

```sh
THRUM_OFFLINE=1 node factory/scripts/grove/verify-species.mjs alder \
  --performance --all-variants --out tmp/plant-review
```

Inspect the sheets and the atlas. Read `performance.variants` in `alder-report.json`. For each adjacent pair, `overlap.worst` identifies the lowest intersection over union of their visible silhouettes, with angle and seconds. The comparison shares a frame across 11 views at rest and at two moments in an 18 m/s wind. Look for an unsupported fork, a severed stalk, missing leaf tips and changing height or wind cycles. The stock regression floor of 0.70 is a review aid. A high score can still hide a disconnected flower.

Each form's `automatic` field estimates the middle-to-far choice before packing. It is null if the meshes do not fit or save enough work. Read `meshToMeshM` for the nominal distances at unit scale with a 50° lens and `blendPixels720` for the projected size. Compare `automatic.overlap` with `overlap[1]`. The automatic calculation uses the middle crown on simpler wood when `keepMiddleLeaves` is set and adjusts the mask threshold when `leafCutoff` is present. For example, alder v0 uses 692 triangles on the far draw, including the original moving sprays. The two raw meshes have 1,402 and 623 triangles. The compiler checks the actual packed maps before sharing a crown. Use the SDK receipt for the final count.

Use the same branch plan and growth seed at all levels. Preserve terminal height, root contacts and the wind phase of each attachment before removing hidden sprays. Paint `_WIND` as four normalized bytes for stem bend, branch motion, flutter and local phase. Keep the first three zero at fixed roots. Fit folded blades to their alpha edges with a filter margin.

Grove plans the three levels of an alder or cane shrub together. A single level requested on its own follows the same decisions. The reduction tests shoot cover from seven directions, including the most exposed view, and checks again after each removal. On alder, a spray retired at middle distance stays retired. A surviving shoot keeps its tip and phase as its fold flattens. A bend that could set the crown height keeps its full shape. Flowering canes set fruit and blossoms below permanent shoots so the loss of a flower cannot change the whole plant's sway period.

The branch reducer keeps every fork and restores knots where a straight segment would displace the centreline or change the taper too far. It fits the ring side count to the stem radius relative to the plant's height. For individual blades, the middle row can go only if the curl stays close to its chord and the traced cutout stays tight. Test this with a new seed, varied height and reach, uneven soil and a neighbour on one side. A stock form may never exercise the highest bend or the most exposed gap.

Check the free edges of thin shoots from eye level and above. On the far canes, each lateral keeps its line of attachment and wind weights. Its free edge slopes down so an eye-level view still sees a thread of bark. The first pair of vertices must fit inside the parent socket. Check the bud at the junction in motion.

On mangroves, change the seed and fit the roots to a sloping bank. The near mesh adds rings at the high-water line. On a tight bend the generator limits the inside edge against the neighbouring ring planes, keeping the root centres and buried tips in place. Check the packed bark for inverted faces. Above the roots, the middle mesh carries solid wood up to each hanging fruit. The smallest stalks share two-sided pigment with the shoots. At all three levels, compare the highest leaf position and its four wind bytes as well as the feet.

Compare `performance.totals[1].alpha` and `performance.totals[2].alpha` for the whole species at middle and far detail. The `worst.variant` identifies which form to inspect under `performance.variants`. Each form contributes once. Counts include all views and poses, and the ratios use those sums. A scene with many copies of one form can have a different mix.

Use each level's `alpha` report to find overdraw in the source mesh. Compare like poses, angles and framing. Each view uses 96 × 96 pixels with 4 × 4 samples per pixel and a half-alpha cut.

| Field | What it counts |
| --- | --- |
| `tested`, `empty`, `discard` | All mask tests, those that missed, and the fraction that missed |
| `covered` | Distinct samples where at least one mask passed, even over opaque wood |
| `layers` | Passing layers per covered sample, including those hidden by other leaves |
| `testsPerCovered` | All tests, including misses, divided by covered samples |
| `worst` | Angle, wind time and counts for the view with the most tests. A null time means still air |

A ratio per covered sample is null when no mask passes. A mesh with no mask tests has no worst view. A large gap between `testsPerCovered` and `layers` points to empty margins or gaps within a spray. High values for both suggest overlapping leaves. Inspect the busiest view at both transitions before tightening a blade or changing a cluster. The projection includes hidden surfaces and can count both triangles at a shared edge. It does not simulate hardware depth rejection, texture filtering, the in-game distant views or GPU time.

Finish in the game. Approach and retreat in wind and backlight with `Look::standard().adapt_to_view(false)` for comparable exposures. Test both sides of each runtime transition, the silhouette against sky, hidden roots on sloping terrain and recovery after a moving body passes. Compare identical placements and camera cuts on each target, warm the scene, and report frame times separately from mesh and texture sizes.
