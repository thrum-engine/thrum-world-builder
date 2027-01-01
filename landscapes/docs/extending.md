# Extending Thrum Environments (Biomes, Species & Assets)

Thrum Environments separates reusable generators and lossless MIT raw ingredients (`thrum-environments`, stored in Git LFS) from finished, ready-to-use asset kits (`../thrum-assets`). Adding a new species or biome requires no edits to the shared rendering, wind, glTF, or packaging pipeline.

See [VISION.md](plans/VISION.md) for the long-term direction and [ROADMAP.md](plans/ROADMAP.md) for game-local plugins, structures and `grove describe`.

Inspect the [installed contracts](../factory/scripts/grove/README.md#discover-the-installed-contracts) with `node tools/grove.mjs describe schema`. Use `describe species <id>` for the stock ranges and atlas groups, `describe biomes` for defaults and `describe assets <id>` to check a local library against the current generator.

When several worlds share terrain, [add a layout to just one world](../factory/scripts/grove/README.md#edit-a-world-without-rewriting-its-survey). Use `edit <world> apply <file> --dry-run --map` to fit the proposed paths, structures and zones together.

For steeper generated terrain, [channel incision](../factory/scripts/grove/incision.mjs) shares the bed orientation and protected cells with [strata](../factory/scripts/grove/strata.mjs). Keep the cut before settling, grading and planting. [The survey tests](../factory/scripts/grove/strata.test.mjs) integrate removed volume over the delivered triangle diagonal and check the depth bound on both sides of zero elevation.

For complete examples, [Sundial Canyon](../examples/starters/canyon) combines a dry section survey, treeless biome, planting zones and a game-local cactus. [Kestrel Tarn](../examples/starters/alpine) widens a stream into a lake and thins the forest above the meadow. Both connect an authored trail to an empty camp pad. The [starter guide](../factory/scripts/grove/README.md#start-from-a-playable-landscape) explains how to work with a copy. A game can use these conventions without adding an entry to the installer.

---

## 1. Add a new botanical species

Read [Planting and measuring a stand](plant-performance.md) for the placement, support, wind and texture contracts. Test each form with `verify-species.mjs <id> --performance --all-variants --out tmp/evidence/<id>`. Compare the measured mesh size with the palette estimate and check both detail transitions in motion.

For a game-owned species, follow [Grow a game-local species](../factory/scripts/grove/README.md#grow-a-game-local-species). [The loader](../factory/scripts/grove/game-species.mjs) imports only requested modules into a registry scoped to the current asynchronous build. Run `node factory/scripts/grove/verify-species.mjs <id> --game <game-root> --out <review-dir>` for a local model. Keep the source in the game. A template can share stock art and geometry. Game-owned images need their own provenance before any public release.

[Understory contact shading](../factory/scripts/grove/plant-contact.mjs) uses the exported LOD 0 triangles and alpha masks. It samples 24 sky directions once per form and bakes the result into existing Thrum and portable ground textures. Keep buried roots below local Y zero. Check the lowest branches under bright side light. [The regression tests](../factory/scripts/grove/plant-contact.test.mjs) cover transparent holes, overlapping foliage, placement transforms and terrain tile seams.

Every species owns one self-contained module under `factory/scripts/grove/species/<id>.mjs` and is exported from `factory/scripts/grove/species/index.mjs`. Use [salmonberry.mjs](../factory/scripts/grove/species/salmonberry.mjs) as the reference example.

1. **Create `factory/scripts/grove/species/<id>.mjs`** exporting:
   - `spec`: declarative species metadata (`id`, `label`, `scientific`, `biome` or `biomes`, `archetype`, `layer`, `variants`, `atlas`, `foliageMat`, optional `accentMat`/`woodMat`, `ranges` `[lod0, lod1, lod2]`, `pitch`, `crownRadius`, `stemRadius`, `soilDepth`, `niche`, `wind`, `transmission`, `roughness`, `forms`, `estMeshKiB`, optional `sources`).
   - `atlasGroups` *(optional)*: custom photographic cutout or bark atlas entries registered automatically into `ATLAS_GROUPS`:
     - `file`, `width`, `height`, `rgba8Mips`, `blockMips`, `cutout`, `compile(dir)`
     - `traceGrid` (e.g. `2` for a 2×2 multi-stage leaf sheet traced into `env.leafForms`)
     - `windGrid` (defaults to `traceGrid`; set `0` or `false` to use vertex `_WIND` tip weights when non-axial 3D organ UVs share the sheet)
     - `sources` (MIT source IDs from `factory/environments/grove/sources/inputs.json`)
     - `priority`, `material`, `rough`, `transmission` (optional overrides)
   - `grow(species, variant, lod, env, helpers)` *(optional)*: bespoke growth function receiving `SHARED_HELPERS` (`barkTube`, `growWoodStem`, `emitStalk`, `emitCurvedPedicel`, `sprayFrame`, `windTuple`, `slotRect`, `halfSlotRect`, `quarterSlotRect`, `defaultFourPanelForms`) plus reusable 3D sculptors from [organ-mesh.mjs](../factory/scripts/grove/organ-mesh.mjs). If omitted, `archetypes.mjs` dispatches to one of the 10 universal biome archetypes (`conifer`, `broadleaf-tree`, `palm-rosette-tree`, `shrub`, `fern`, `forb`, `graminoid`, `succulent`, `fungi`, `bryophyte`).
2. **Register it** by adding `import * as <id> from './<id>.mjs'` to [species/index.mjs](../factory/scripts/grove/species/index.mjs) (or dynamically at runtime via `registerAtlasGroup()` + `registerSpecies()` from [species-registry.mjs](../factory/scripts/grove/species-registry.mjs)).
   - The shared pipeline (`gltf.mjs`, `catalog.mjs`, `wind.mjs`, `banks.mjs`, `exhibit.mjs`, `in-situ.mjs`, `browser-fit.mjs`, `recipe.mjs`, `components.mjs`) discovers your species' materials, wind masks, transmission, priorities, and MIT source fingerprints automatically.
3. **Verify geometry, continuity, and close-up craft**:
   ```sh
   node factory/scripts/grove/verify-species.mjs <id> --out tmp/evidence/<id>
   ```
   Inspect `<id>-v0.png`, `<id>-v1.png`, and `<id>-atlas.png` side-by-side against [docs/references/](references/README.md) following [skills/review-game-asset/SKILL.md](../../skills/review-game-asset/SKILL.md).
   Add `--all-variants` for a sheet and continuity test per form. Geometry checks always run on every level. Sheets read back the exported LOD 0. Put the three most important details first in `tags.inspect`. Each sheet records three full silhouettes, three details and their field widths at the target. Check `sheets[].misses` for empty authored views replaced with a measured surface detail. A fallback cannot prove that the intended joint looks right.
4. **Publish ready-to-use kit to `thrum-assets`** (once reviewed):
   ```sh
   node factory/scripts/grove/publish-asset.mjs <id> --out ../thrum-assets
   ```
   This validates glTF, topology, bearing, wood collars, and continuity, optimizes lossless PNG-9 textures, writes `assets/<biome>/<id>/` (`<id>.gltf`, `<id>.bin`, `textures/`, `manifest.json`, `preview.png`), and rebuilds `../thrum-assets/index.json`. `catalog.mjs` automatically uses `../thrum-assets` (or `THRUM_ASSETS`) as a verified pre-built cache and falls back to procedural generation whenever `thrum-assets` is absent or stale.

### A family from one mangrove template

Choose `mangrove` in the biome’s `understory` for the stock pioneer, fringe and canopy trees. All three share the same 512 px cutout and the existing wood material. For a windward bank, a game-local species can keep a pioneer and grow two different fringe trees. Run from `world-builder/landscapes` with the local MIT sources present.

```sh
export THRUM_OFFLINE=1
mkdir -p tmp/runs
run=$(mktemp -d "$PWD/tmp/runs/saltbank.XXXXXX")
mkdir -p "$run/game/world/species"
cat > "$run/game/world/species/saltbank.mjs" <<'EOF'
export const spec={
  id:'saltbank',template:'mangrove',label:'Windward red mangroves',
  family:{seed:'outer-cay',leafLength:.14,tidemark:.22},
  variants:[0,1,2],estMeshKiB:7400,
  forms:[
    {role:'pioneer',seed:18,sweep:0,radius:.087,reach:1.46},
    {role:'fringe',seed:25,lean:.16,span:1.74,radius:.164,reach:2.37},
    {role:'fringe',seed:84,lean:.29,span:2.08,radius:.164,reach:2.37}
  ]
}
EOF
node factory/scripts/grove/verify-species.mjs saltbank --game "$run/game" \
  --out "$run/study" --all-variants
node factory/scripts/grove/cli.mjs craft species saltbank --game "$run/game" \
  --out "$run/private-craft"
node --test factory/scripts/grove/mangrove.test.mjs
```

Open the three `saltbank-v*.png` sheets and `saltbank-report.json` in the study directory. Check the high view for isolated crown tips, the root fork for sharp joins and the shoot for a continuous blade base. The report covers all nine meshes. To use the result, place that same species file in the game and add `"saltbank":[0,1,2]` to the biome’s `understory`. The local craft report stays private. A shared release of this custom species needs its own rights record under `world/rights/species/`. To stage only the approved stock species in a scratch library, run `node factory/scripts/grove/publish-asset.mjs species mangrove --out "$run/library"`.

| Control | Interpretation |
| --- | --- |
| `role` | `pioneer`, `fringe` or `canopy` supplies the architectural defaults. |
| `seed` | A string or integer on the family or member. A member seed preserves identity when slots are reordered. The detail level never affects the seed. |
| `height`, `radius`, `reach`, `span` | Metres for nominal stature, trunk, crown reach and prop-root reach. Set `radius` and `reach` explicitly when replacing the forms array so the placement catalogue sees each role’s dimensions. Actual extents vary by growth and lean. |
| `roots`, `branches`, `lean` | Count of primary knees, count of boughs and lateral displacement as a fraction of height. Secondary roots and branch braces grow from those supports. |
| `sweep` | Optional local heading in degrees from +X towards +Z. In-situ light direction takes precedence. Instancing can rotate the whole specimen. |
| `leafLength`, `density` | Typical blade length in metres and a multiplier for the number of shoot fans. Terminal leaves carry individual curved blades. Folded sprays reuse a fourth atlas cell to fill the inner crown. At very close range some leaves in a spray share a surface. |
| `tidemark` | Height of the persistent bark stain above the local planting point in metres. Choose it from site history. It stays fixed as the water moves. |

`leafLength`, `density`, `sweep` and `tidemark` can apply to the family or to one form. Use the same slot seed when comparing a change in growth. Keep the three material atlas entries for mature, flush and aged leaves together with their shoot cell. Their cuticles use existing MIT salal studies reprofiled for this exercise. They are approximations of mangrove foliage.

The public SDK selects one level for each member. For this template, reserve the combined near mesh bytes in `estMeshKiB` and check the full nine-model bundle separately if loading all levels into an authoring tool. The example uses 6,821 KiB for the three near meshes. Recheck the report after changing density, branch count or number of members.

For a bespoke bank, `growSpecies('mangrove', 1, 0, {supportFloor:(x,z)=>.08*x-.03*z})` fits every foot against a local height function in metres. The stock instanced route uses the stored `supports` under the trunk and prop roots for seating. All tiers keep those same bearings. The tests reopen the exported buffers and check the wind bytes, the opacity under each leaf attachment, tier drift and the buried toes. Dynamic terrain adaptation and water levels belong to the receiving world.

---

## 2. Add a new biome

For one game, start with [a local biome and named materials](../factory/scripts/grove/README.md#share-a-biome-and-its-materials). Use `world/biomes/<id>.json` with the game's `climate`, `understory`, `density` and `layers` defaults. A world selects it with `biome`. Use `material <role> <base> --as <id>` to pin an image. [The resolver](../factory/scripts/grove/game-data.mjs) expands the defaults before the terrain survey and kit assembly. It passes requested botanical limits to `planPalette`. The game's sun direction is an angle in degrees. The library taxonomy below uses normalized climate descriptors for species selection.

Nine world biome profiles are already registered in [species-registry.mjs](../factory/scripts/grove/species-registry.mjs) (`temperate`, `boreal`, `alpine`, `arid`, `tropical`, `wetland`, `savanna`, `chaparral`, `volcanic`). To add a new biome or tailor one for a game:

1. **Register the biome profile** with `registerBiome(id, { label, climate, archetypes })` in `species-registry.mjs` (or from your species/biome module), declaring climate defaults (`moisture`, `temperature`, `sun`, `canopyCover`) and target archetypes.
2. **Add or assign species** whose `biome` / `biomes` and `niche` (`dy`, `slope`, `moisture`, `sun`, `shade`, `trail`) match the biome's micro-habitats, reusing the 10 universal archetypes or bespoke `grow()` functions.
3. **Budget the biome palette** using `planPalette(speciesIds, budgets)` in `species-registry.mjs` so combined kit + terrain textures fit within target device limits (Mac Metal `64 MiB` ASTC4x4, `96 MiB` mesh; Chrome WebGPU RGBA8 budgets).
4. **Author terrain, ground materials, and world recipes**:
   - Define ground material layers via `grove material <role> <base> [normal|-] [orm]` (see [factory/scripts/grove/README.md](../factory/scripts/grove/README.md)).
   - Use [cross sections](../factory/scripts/grove/README.md#shape-a-valley-from-cross-sections) to shape either bank, dry channels, tilted beds and ridges. Set `canopy` to `null` for a world without canopy stamps. An RGB `tint` on a material grades the albedo independently of surface relief.
   - Configure relief, drainage/river, trail, sky, climate, `understory` species selection, and `zones` in the game's `world/*.json` files (use `examples/world/stand.json` and `examples/world/cinder.json` as contrasting templates).
5. **Prove in-engine in a temporary run**:
   - Follow [skills/build-game-world/SKILL.md](../../skills/build-game-world/SKILL.md) and [docs/verification.md](verification.md) using `npm run scratch`, checking `build`, `check`, `deliver`, and Thrum Metal / WebGPU stills, and verify no regression in an existing contrasting biome (e.g., River Bend or Cinder Reach).

---

## 3. Add raw procedural source ingredients (MIT only)

Raw macro scans, bark/moss/rock tiles, and Blender unions used by procedural generators belong in `factory/environments/grove/sources/` inside **`thrum-environments`** (tracked via Git LFS in `.gitattributes`), never in `../thrum-assets`:

1. Keep every input MIT-compatible and losslessly compressed (`compressionLevel: 9, adaptiveFiltering: true` PNG verified pixel-exact).
2. Record its provenance, SHA-256, and review decision in `factory/environments/grove/sources/inputs.json` and `rights.json`, then update `assets.lock.json` and verify with `npm run assets && node --test cli/rights.test.mjs`.

---

## 4. Extend a layout

Read [Block out paths and features](../factory/scripts/grove/README.md#block-out-paths-and-features) for a working fork, road, meadow, sightline and rotated pad. Run `blueprint` before population and `check` after it. Use [layout.mjs](../factory/scripts/grove/layout.mjs) for metre-based footprints, grading and clearance. [path-profile.mjs](../factory/scripts/grove/path-profile.mjs) measures movement on both survey and finished triangles. Extend the [report schema](../factory/scripts/grove/blueprint-schema.mjs) with the output and exercise both starter biomes.

The [outcrop generator](../factory/scripts/grove/outcrop.mjs) uses a game's existing rock palette. A `boulders` group enters the mineral pass before new vegetation. Keep its stable IDs and footprint checks when extending the generator. Test both a crowded bank where the requested count fails and a successful layout with a held tree and a reserved parcel.

[Landforms](../factory/scripts/grove/landforms.mjs) shape the underlying relief before pads and paths. Compare the resulting cut and fill in `earthwork`. For a directed ledge, reverse the point sequence and exchange left and right to verify that the same cliff remains on the same side.

[Ponds and streams](../factory/scripts/grove/README.md#cut-a-pond-and-a-side-channel) use the reach's shared stage. Preserve deeper beds where features meet. Test a rotated basin, a ford and a split channel on both the survey and the delivered ground. [Through flow](../factory/scripts/grove/current.mjs) follows the 00–11 diagonal in both directions. Keep [both water outputs](../factory/scripts/grove/wake.mjs) in agreement on current, wakes and disconnected water.

## 5. Fit game meshes to the ground

- **Structure and prop embedding**. [Seat a game GLB](../factory/scripts/grove/README.md#seat-a-game-glb) with `embed`. A game provides its mesh, footprint and doorway. [The importer](../factory/scripts/grove/prop.mjs) bakes node transforms, verifies the doorway against triangles and budgets unique images. [The foundation](../factory/scripts/grove/foundation.mjs) supplies the same local axes for survey, collision, contact checks and fine cover. Keep paint out of the population key. A wall change must invalidate the affected pages. Verify both with [the two-biome study](verification.md#repeat-the-layout-study).
- **Prop materials**. Keep the GLB's base colour and emission in sRGB and its tangent normals and surface maps linear. The shared `propMaterial` writer in [prop.mjs](../factory/scripts/grove/prop.mjs) serves fitted boardwalks, portable tiles, released kits and Thrum model draws. [The material tests](../factory/scripts/grove/prop-material.test.mjs) exercise separate and packed channels, emission, Godot bindings, texture sharing, browser reductions and readback after assembly.
- **Lanterns and fitted lights**. [Light a trail](../factory/scripts/grove/README.md#light-a-trail) with point nodes in the active GLB scene. [The fitter](../factory/scripts/grove/prop-light.mjs) follows the mesh through its bearing transform and keeps the photometry in world units. [The studio](../factory/scripts/grove/prop-studio.mjs) isolates the material. [The paired dusk captures](verification.md#check-a-lantern-line) measure how much light reaches the ground with emission held fixed.
- **Stepped pads**. [Grade a building's side](../factory/scripts/grove/README.md#step-the-ground-beside-a-building) with `embed.terraces`. The [foundation code](../factory/scripts/grove/foundation.mjs) measures complete survey triangles and checks the finer ground inside them. Keep the doorway level and clear of the steps.
- **Bank deposits**. [Bank talus](../factory/scripts/grove/bank-talus.mjs) reads cross sections of the graded bank. The same stone hulls, exposure checks and zone densities apply here as around a natural outcrop. Keep the four wall samples in their local frame and the downslope search in world space so turning the building cannot reverse gravity.
- **Path fixtures**. [Dress a path](../factory/scripts/grove/README.md#dress-a-path-with-posts-and-rails) with a game post and optional rail. [The dresser](../factory/scripts/grove/dresser.mjs) measures stations and leaves gaps in plan. [Surface checks](../factory/scripts/grove/line-seat.mjs) sample the full rotated base and the pitched beam over the actual triangles. Test bends, cell boundaries, crests and a gap in both the blueprint and the delivered collision shapes. Thrum [bakes the fitted length](../factory/scripts/grove/prop-fit.mjs) into shared geometry so each draw keeps uniform scale. Include each distinct shape in the mesh budget.

- **Stepped masonry**. For [solid spans](../factory/scripts/grove/README.md#fit-a-stepped-masonry-wall), the [wall fitter](../factory/scripts/grove/wall-seat.mjs) measures the terrain under a panel and both piers, then chooses a whole number of courses from a shared datum. It checks height against the full bearing face. Use [the same triangle sampling](../factory/scripts/grove/support.mjs) at both survey and delivery resolution. Panels keep fine cover out along the full span. [Wall-side growth](../factory/scripts/grove/collar.mjs) follows the soil, slope and game palette.

- **Boardwalks and stairs**. [Build a crossing](../factory/scripts/grove/README.md#cross-water-with-a-boardwalk-and-stairs) from game boards and timbers. The [deck coordinates](../factory/scripts/world/deck.mjs) define the skew cut, inverse station and standing height. Keep these calculations in step with the Thrum and Godot controllers. [Fit the meshes](../factory/scripts/grove/walkway-mesh.mjs) and raycast the assembled triangles. [Check clearance](../factory/scripts/grove/walkway-check.mjs) over the whole tread, the landing under the player and the lowest point of each pile footprint. Exercise both directions with [the crossing study](verification.md#walk-across-a-side-channel).
  - `boardGap` cuts only the interior joints of level runs. Trim each board along the local run axis. Keep the two mitres flush, recalculate the longitudinal normal correction and transform any light sockets with the board. The fitted GLB must admit nine probes into each opening to at least half the board thickness. The movement surface spans each gap.

## 6. Inspect a game asset

The [game guide](../factory/scripts/grove/README.md#inspect-an-asset-offline) describes `craft`. The repository entry point accepts the same arguments, for example `node factory/scripts/grove/verify-asset.mjs prop shelter --game /path/to/game --out /path/to/reviews`. Both run the [same verifier](../factory/scripts/grove/verify-asset.mjs). Reproduce the [installed test](verification.md#review-a-games-art) before changing any results.

### Package a reviewed asset

Use the [publisher](../factory/scripts/grove/publish-asset.mjs) only for a deliberate release after inspecting the sheets, continuity warnings, in-game views and permissions. First exercise it in a temporary library. The explicit form takes the same kind, id and optional source or terrain role as `craft`. Game files also require `--game`, `--out` and [a release decision](../factory/scripts/grove/README.md#keep-review-and-release-separate) pinned to the current input hashes.

```sh
node factory/scripts/grove/publish-asset.mjs family rock --out "$THRUM_RUN/kits"
node factory/scripts/grove/publish-asset.mjs prop shelter --game "$GAME" --out "$THRUM_RUN/kits"
```

The original `publish-asset.mjs cedar alder` form still accepts a list of stock species. Only select a shared library as the output when those assets are ready for release. Publishing writes files locally. It never pushes to another repository.

The [release step](../factory/scripts/grove/release-asset.mjs) packages the verified interchange. Species go under `assets/<biome>/<id>`. Other types use `families`, `props`, `leaves`, `bark` or `materials` in place of the biome. A mesh has one selectable glTF scene per level, referenced textures, a preview, a licence and a manifest of SHA-256 hashes. A prop retains metre positions and quantizes the normal and tangent directions. Texture studies supply only their finished maps and records. Existing JPEG channels retain their reviewed encoding. The source GLB and private photographs remain in the game.

The [library writer](../factory/scripts/grove/kit-library.mjs) verifies the staged files, checks the previous kit against its manifest and rebuilds the index under a short writer lock. It refuses to overwrite an edited kit or unrelated index. If indexing fails it restores the prior kit. If a process stops during replacement, inspect `.grove-publish` for the previous kit before recovering the library.

### Build a rock or timber kit

Run `node factory/scripts/grove/publish-asset.mjs family windthrow --out "$THRUM_RUN/kits"` and repeat with `rock`. These are the two stock families available to [`stamp`](../factory/scripts/grove/README.md#take-a-rock-or-fallen-log). Each scene has an exact GLB digest, a range in metres and the same contact data as its procedural counterpart. The [packer](../factory/scripts/grove/stamp-release.mjs) retains position, UV and colour values and packs direction vectors as signed, normalised 16-bit components. The [map writer](../factory/scripts/grove/stamp-maps.mjs) compares the decoded PNGs with the original pixels.

Set `THRUM_ASSETS` to the directory containing `index.json`. The [reader](../factory/scripts/grove/stamp-cache.mjs) verifies the generator, inputs, files, level order and [coverage](../factory/scripts/grove/stamp-source.mjs) before reuse. `cache.families.stamps` in a world build lists newly imported families. An existing local product can be reused without consulting the library. Timber variants can be selected in any order. Stone subsets need their own texture layout. Either family rebuilds when the game overrides one of its terrain layers. Compare the [game files and independent exports](verification.md#compare-stone-and-fallen-timber) after changing the reader or generator.

### Build a trail prop kit

Start with the [game command](../factory/scripts/grove/README.md#take-a-trail-prop) to take an independent copy. For a library release of the original stock model, run `node factory/scripts/grove/publish-asset.mjs prop waylamp --out "$THRUM_RUN/kits"`. Omit `--game` only for the built-in generator. An identically named game GLB always needs its own rights review.

[The catalogue](../factory/scripts/grove/props/index.mjs) records facing, review cameras and suggested distances. [The generator](../factory/scripts/grove/props/stock.mjs) builds from scratch and fingerprints the approved timber source, implementation and pinned dependencies. [The reader](../factory/scripts/grove/prop-kit.mjs) checks the library index, hashes, notice and generator before extracting GLBs. [The level writer](../factory/scripts/grove/prop-level.mjs) copies packed geometry without another quantization step. The publisher reopens each result and pins its digest in `lods[].sha256`. [The tests](../factory/scripts/grove/prop-kit.test.mjs) compare cached and procedural builds, damage the cache and check that user edits survive.

The [timber fixtures](../factory/scripts/grove/props/timbers.mjs) share the lamp's [metalwork](../factory/scripts/grove/props/metalwork.mjs). Both ends of a beam use the same cut. The [grain mapper](../factory/scripts/grove/props/timber-grain.mjs) follows the perimeter of each bevel. The far tier retains a chamfer to match the diagonal profile. Check [all three timber axes](../factory/scripts/grove/timber.test.mjs), then inspect [the transition sheets](../factory/scripts/grove/README.md#compare-prop-levels). The stock release gate requires 95% overlap or better on all 11 views at every change. Game props receive the measurements without this stock threshold.

## 7. Extend a command or a movement check

Add the command to [discovery](../factory/scripts/grove/describe.mjs) and its input examples to the [schemas](../factory/scripts/grove/input-schema.mjs). Run the [contract tests](../factory/scripts/grove/describe.test.mjs). Include [structured diagnostics](../factory/scripts/grove/README.md#handle-a-failed-command) with the failing input path and a suggested correction.

For [directed walks](../factory/scripts/grove/README.md#check-a-directed-walk), retain the stop order, radii and original game coordinates. [Route generation](../factory/scripts/grove/ramble.mjs) checks the fitted terrain. [Arrival checks](../factory/scripts/grove/visit.mjs) use the measured foot position. Verify narrow passages and return trips with `--visits` in the [starter study](verification.md#compare-the-four-starters).

When adding an adapter, record the starting foot and each fixed movement step in `[x,y,z]` metres for `physics --map`. The [route map](../factory/scripts/grove/visit-map.mjs) checks the arrival coordinates against those indices and samples the delivered terrain behind the measured track. Keep the engine's collision and odometer conventions in the receipt.

Town and city generation remains [parked](plans/ROADMAP.md#parked-future-scope-not-in-active-execution).
