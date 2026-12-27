# Shared Dynamic Per-Species Atlas & Material Pipeline — Design

Eliminate all `salmonberry` / `salmonberry-leaves` hardcoding across the shared grove pipeline so any **species module** (`factory/scripts/grove/species/<id>.mjs`, or runtime caller of `registerAtlasGroup()` / `registerSpecies()`) can declare its own photographic cutout **atlas group**, cutout material IDs, `traceGrid` leaf silhouettes, PBR roughness, backlit transmission, wind mask behavior, browser-fit texture priority, and MIT source dependencies with zero edits outside `species/<id>.mjs`.

## Declarative `species/<id>.mjs` contract

Each **species module** exports `spec`, optional `atlasGroups`, and optional `grow(species, variant, lod, env, helpers)`:

- `atlasGroups[groupId]` (**atlas group** entry registered into `ATLAS_GROUPS`):
  - `file`: output texture filename in the kit directory (for example `'<id>.cutout.png'`).
  - `width`, `height`, `rgba8Mips`, `blockMips`, `cutout`: dimensions and mip-chain byte budgets (for a 512×512 POT RGBA cutout: `width: 512`, `height: 512`, `rgba8Mips: 1398101`, `blockMips: 349525` ≈ 0.33 MiB ASTC4x4, `cutout: true`).
  - `compile(dir)`: async compiler writing `join(dir, file)` strictly from MIT sources in `factory/environments/grove/sources/`.
  - `traceGrid` (optional positive integer, e.g. `2` for a 2×2 multi-stage leaf sheet): instructs `catalog.mjs`, `verify-species.mjs`, `thrum-assets.mjs`, `in-situ.mjs`, and tests to trace `leafForms` (`traceLeafAtlas(join(dir, file), traceGrid)`) into `env.leafForms`, and acts as the default `windGrid` when `windGrid` is omitted (`undefined`).
  - `windGrid` (optional positive integer, or `0` / `false`): UV grid subdivision for `wind.mjs` per-tile leaf-axis wind intervals. Defaults to `traceGrid` when omitted; setting `windGrid: 0` or `windGrid: false` explicitly opts a `traceGrid` cutout **atlas group** out of `intervals()` into `_WIND` vertex tip weights (`w[i*4+2]/255`) whenever non-axial or pendant **3D organ** UVs share the cutout sheet.
  - `sources` (optional `string[]`): MIT source IDs from `factory/environments/grove/sources/inputs.json` read by `compile(dir)` (may also be listed on `spec.sources`). Validated for MIT provenance by `sourceIndex()` and fingerprinted into `kit-<stamp>` without triggering `catalog.mjs` `tileSizes`, `mapleAtlas`, or `swordPigment` texture bakes.
  - `priority` (optional number): texture downscaling priority for `browser-fit.mjs` (defaults to `3.55` for cutout **atlas groups** and `3.65` for opaque **atlas groups**).
  - `material` (optional string): explicit glTF material key when different from `file.replace(/\.cutout\.png$/, '')` and `spec.foliageMat`.
  - `rough` (optional number) and `transmission` (optional `[r, g, b, strength]`): per-atlas overrides when distinct from `spec.roughness` / `spec.transmission`.
- `spec`:
  - `atlas`: ordered list of `ATLAS_GROUPS` keys (with `spec.atlas[0]` as primary foliage **atlas group**).
  - `foliageMat` (plus optional `accentMat`, `woodMat`): glTF material IDs emitted on `Model` parts.
  - `roughness`: `{ foliage, wood?, accent? }`.
  - `transmission`: `[r, g, b, strength]` backlit foliage transmission tuple.
  - `sources` (optional `string[]`): additional MIT source IDs required when building the species family.

Migrate `factory/scripts/grove/species/salmonberry.mjs` onto this contract (`traceGrid: 2` and `sources: ['salal', 'flush', 'patina', 'notch']` on `atlasGroups['salmonberry-leaves']`) so `salmonberry` requires zero special cases in shared files.

## Shared pipeline mechanisms to generalize

1. **`factory/scripts/grove/gltf.mjs`**:
   - Remove hardcoded `salmonberry: 'salmonberry'` from `cutouts`.
   - In `describe(material)`, dynamically resolve any cutout material declared in `ATLAS_GROUPS` (`cutout: true`, matching `group.material`, `group.file.replace(/\.cutout\.png$/, '')`, or `groupId`) or referenced as `sp.foliageMat` / cutout `sp.accentMat` in `SPECIES` (including species added at runtime via `registerAtlasGroup()` / `registerSpecies()`) to `{ base: group.file, sides: true, mask: true, rough: (material === sp?.accentMat ? (sp.roughness?.accent ?? sp.roughness?.foliage) : sp?.roughness?.foliage) ?? group.rough ?? 0.84 }`. Continue throwing `Missing material <id>` for unknown materials.

2. **`factory/scripts/grove/catalog.mjs`** (aligned with `recipe.mjs`, `verify-species.mjs`, and `thrum-assets.mjs`):
   - Remove `salmonForms` and hardcoded `'salmonberry-leaves'` / `kind === 'salmonberry'`.
   - When `worldLayers` is passed to per-family sub-builds (`compile(out, familySpec(request), root, layers)`), compute `required` as the deduplicated union of `[...includes.map(k => layers[k]?.source ?? k)]` and `prepared.sources` (all species-declared MIT `sources` from `recipe.mjs`) so `sourceIndex(required)` verifies MIT provenance and `input.sources` fingerprints every source file into `kit-<stamp>` in both standalone family builds and world `combine()` builds, without putting raw species `sources` into `includes`.
   - Tighten line 187's `mapleAtlas` trigger from `if (!need('maple') && includes.includes('maple'))` to `if (!need('maple') && understory.litter?.some(v => v >= 9))` so species declaring `'maple'` (or any `tileSizes` key such as `'wax'`, `'needles'`, `'heartwood'`, or `'swordpair'`) in `sources` never bake a conflicting untrimmed `maple.cutout.png` or unused `<id>.jpg` / `.normal.jpg` / `.orm.jpg` maps against the 64 MiB ASTC4x4 ceiling.
   - After compiling `missingPnw` atlases, trace `traceLeafAtlas(join(dir, primary.file), primary.traceGrid ?? 2)` once per unique `(file, grid)` for every species whose primary **atlas group** declares `traceGrid` (or `sp.compound === 'trifoliate'`), and pass `env = { leafForms }` into `growSpecies(kind, id, lod, env)`.

3. **`factory/scripts/grove/wind.mjs`**:
   - Remove `'salmonberry'` from `free` and `intervals()`.
   - Dynamically admit all species cutout materials from live `SPECIES` / `ATLAS_GROUPS` in `motionMasks()` (including runtime-registered species).
   - In `intervals(name, uv)`:
     - Resolve `side` as `2` for `'salal'`, `1` for `'willow'`, and for dynamic species cutout materials: return `undefined` if `group?.windGrid === 0 || group?.windGrid === false`, otherwise `side = group?.windGrid ?? group?.traceGrid` (returning `undefined` when `!side`).
     - Clamp tile lookup indices to `[0, side - 1]` (`clamp(Math.floor(uv[2*i] * side), 0, side - 1) + side * clamp(Math.floor(uv[2*i + 1] * side), 0, side - 1)`) so vertices at `u = 1.0` or `v = 1.0` never index outside their tile.
     - Return `0` when `!b || hi <= lo` instead of asserting `hi > lo`, so constant-V caps or swatches never crash `motionMasks()`.
   - In `weight(name, type, a, i, station)`, return `[0, 0]` whenever a vertex's `_WIND` bend and flutter bytes are all zero (`!w[i*4] && !w[i*4+1] && !w[i*4+2]`) even when `station` is active, keeping pinned **3D organ** sockets anchored to motionless `pnwbark` pedicels while preserving `salal`, `willow`, and `salmonberry` blade flex (whose `t = 0` bases already have `v === hi` -> `0` and whose `t > 0` rows have `w[i*4+2] > 0`).

4. **`factory/scripts/grove/banks.mjs`**:
   - Remove `salmonberry: .79` from the static `rough` table in `residentStand()`.
   - Keep static shared material roughness values (`pnwbark: .86`, `pnwleaves: .79`, `pnwforbs: .74`, etc.) intact, and resolve species-specific materials dynamically from `SPECIES` (`sp.roughness?.foliage`, `sp.roughness?.accent`, `sp.roughness?.wood`) before falling back to `.87`.

5. **`factory/scripts/grove/exhibit.mjs` and `factory/scripts/grove/in-situ.mjs`**:
   - In `exhibit.mjs`, remove `salmonberry: [.34, .66, .86, .28]` from static `foliageTransmission`; extract and export a pure helper (e.g. `foliageTransmissions()`) returning the map of shared defaults (`'pnw-leaves'`, `'pnw-forbs'`, `'salal'`, `'maple'`, etc.) merged with dynamic per-species cutout texture keys (`identify(group.file)`) from `group.transmission ?? sp.transmission`, and call it in `projection()`.
   - In `in-situ.mjs`, ensure `growInSituHeroTree()`, `growInSitu()`, and `emitSpatialBatches()` dynamically support species-declared `foliageMat` / cutout `accentMat` on hero trees (any `SPECIES[id]` with `layer === 'tree'`) and nurse flora: verify the hero tree's actual primary foliage texture (`existsSync(join(root, primaryGroup.file))`) rather than requiring `pnw-leaves.cutout.png`, trace and supply `leafForms` in `treeEnv` when the hero tree's primary **atlas group** declares `traceGrid`, auto-create `parts[surf.material]` for every emitted surface, and derive dynamic `style[mat]` in `emitSpatialBatches` from `SPECIES` / `ATLAS_GROUPS` (`color: identify(group.file)`, `rough` matching `accentMat` vs `foliageMat`, `cutout: !!group.cutout`, `mask: mat + '-breeze'`, `transmission: group.transmission ?? sp.transmission`, `far: sp.layer === 'tree' ? 96 : 36`).

6. **`factory/scripts/grove/browser-fit.mjs`**:
   - Remove `'salmonberry': 3.55` from static `priority`.
   - Dynamically resolve priority for live `ATLAS_GROUPS` entries by `identify(group.file)` as `group.priority ?? (group.cutout ? 3.55 : 3.65)` while preserving static shared entries (`'pnw-leaves'`, `'pnw-forbs'`, `'pnw-bark'`, `'pnw-bark-normal'`).

7. **`factory/scripts/grove/recipe.mjs` and `factory/scripts/grove/components.mjs`**:
   - Remove `s.id === 'salmonberry' ? ...` from `recipe.mjs`. Resolve `families` dynamically against `families.json` (`baseFamilies`) and live `SPECIES` (e.g. via a `Proxy` or live lookup supporting `families[id]`, `Object.hasOwn(families, id)`, `Object.keys(families)`, `Object.entries(families)`, `search()`, `assembly()`, and `familySpec()`) so both on-disk **species modules** and runtime `registerSpecies()` / `delete SPECIES[id]` entries work seamlessly.
   - Keep `families[id].assets` strictly for kit material/bake roles (`baseFamilies[id]?.assets ?? []`) and expose species-declared MIT source IDs separately (`families[id].sources`: deduplicated union of `s.sources ?? []` and `(s.atlas ?? []).flatMap(a => ATLAS_GROUPS[a]?.sources ?? [])`). In `assembly()`, keep `prepared.includes` free of raw species `sources`, expose `prepared.sources`, and union `prepared.sources` into `prepared.inputs`.
   - In `components.mjs`, replace hardcoded per-species entries in `recipes` with dynamic `SPECIES` resolution in `catalogFiles(kinds)`: include `'species-registry'`, `'species/index'`, `'botanical-atlas'`, `'archetypes'`, plus `'species/' + kind` only when `existsSync(join(tools, 'species', `${kind}.mjs`))` is true (`'organ-mesh'` is already in `common`), so on-disk species edits invalidate `kit-<stamp>` while runtime `registerSpecies()` entries pass `catalogFiles([id])` and `fingerprint()` without `ENOENT`.

8. **`factory/scripts/grove/species-pipeline.test.mjs`, `botanical-archetypes.test.mjs`, and `botanical-atlas.mjs` cleanup**:
   - Remove unused `compileSalmonberryAtlas` from `botanical-atlas.mjs`, and replace hardcoded atlas lists (`['pnw-bark', 'pnw-forbs', 'pnw-leaves', 'salmonberry-leaves']`), `id === 'salmonberry' ? { leafForms: salmonForms } : null`, and `treeParts.pnwleaves` assertions in `botanical-archetypes.test.mjs` with dynamic discovery from `SPECIES` and `ATLAS_GROUPS`.
   - Add `factory/scripts/grove/species-pipeline.test.mjs` registering a temporary 512×512 cutout **atlas group** + species (`traceGrid: 2`, MIT `sources: ['maple', 'wax', 'salal', 'flush']`, custom `foliageMat`, custom cutout `accentMat` with `roughness.accent`, `roughness.foliage`, `transmission`, `priority`) and testing end-to-end across every generalized shared module so any delete-only fake fails:
     - `recipe.mjs`, `components.mjs`, and `catalog.mjs`: runtime `familySpec`, `assembly`, `catalogFiles`, and `catalog()` (both standalone and combined alongside `understory: { maple: [0] }`) fingerprint `'maple'` and `'wax'` in `inputs.json` (`sources`) without baking `maple.cutout.png` or `wax.jpg` into `maps.json` (`textures`) or colliding on `maple.cutout.png`, and pass traced `env.leafForms` into `grow()`;
     - `gltf.mjs`: `describe()` resolves both `foliageMat` (`roughness.foliage`) and cutout `accentMat` (`roughness.accent`);
     - `wind.mjs`: `motionMasks()` and `field()` emit `<mat>-breeze.linear.png`, handle `u = 1.0` / `v = 1.0` and constant-V (`hi === lo`) UVs without throwing, keep `[0, 0, 0, *]` pinned **3D organ** sockets at `[0, 0]` under `traceGrid: 2`, and honor `windGrid: 0` / `false` opt-out to `_WIND` tip weights;
     - `banks.mjs`: `residentStand()` emits species foliage and accent draws with `roughness.foliage` / `roughness.accent` instead of `.87`;
     - `exhibit.mjs` and `in-situ.mjs`: `foliageTransmissions()` maps `identify(group.file)` to `sp.transmission`, and `growInSitu()` promotes a hero tree with custom `foliageMat` (without `pnw-leaves.cutout.png` in `source/`), passes traced `leafForms`, and emits spatial batches via `emitSpatialBatches` with dynamic `color`, `rough`, `cutout`, `mask`, and `transmission`;
     - `browser-fit.mjs`: `webFit()` honors dynamic **atlas group** `priority` (and `3.55` cutout default) over lower-priority sheets instead of falling back to `1.55`.

## Constraints and boundaries
- Do not modify `../thrum-engine`.
- Do not raise the 64 MiB ASTC4x4 texture ceiling or 96 MiB mesh ceiling.
- Keep all source assets strictly MIT-compatible (`assets.lock.json` / `factory/environments/grove/sources/inputs.json`).
- Do not modify the 8 target species files (`huckleberry.mjs`, `dogwood.mjs`, `alder.mjs`, `cedar.mjs`, `hemlock.mjs`, `bleedingheart.mjs`, `trillium.mjs`, `foamflower.mjs`) in this module so parallel species builders start from a clean baseline.
