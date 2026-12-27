# Thrum Engine Issues for Procedural & In-Situ Vegetation

Tracked gaps discovered while proving AAA procedural & in-situ plant growth in `thrum-environments` against the local Thrum engine checkout (`thrum-engine`). Engine fixes belong in Thrum; `thrum-environments` works around them in its adapter until resolved.

## Open issues

### TE-01 · Per-vertex `COLOR_0` on cooked foliage and static plant meshes
- **Observed in:** `thrum-asset-gpu` (`CookedMaterial.base_colour` applies one constant tint per draw; `COLOR_0` is not shaded on cooked meshes).
- **Current workaround:** [pigment.mjs](../factory/scripts/grove/pigment.mjs) reprojects vertex colors into baked pigment atlases, and [banks.mjs](../factory/scripts/grove/banks.mjs) averages `COLOR_0` into a single tint per draw.
- **Impact on procedural / in-situ flora:** Procedural generators author rich per-vertex AO, basal bark darkening, spent-frond russet tips, and new-flush highlights. Without `COLOR_0`, spatially batched in-situ plants (ferns, shrubs, creepers) lose fine per-frond / per-leaf color modulation unless split into many extra draws or extra atlases.
- **Requested capability:** Optional linear vertex-color multiplier (`COLOR_0`) on cooked rigid and `FoliageBatch` meshes.

### TE-02 · Per-vertex `_WIND` attribute (bend, tip, phase) on `FoliageBatch`
- **Observed in:** `thrum-asset-gpu/src/foliage.rs` (`FoliageBatch.wind_mask` samples R/G only from UV0).
- **Current workaround:** [wind.mjs](../factory/scripts/grove/wind.mjs) projects wind weights into UV-space textures and freezes woody canes (`cane`) to avoid tearing leaf/stem joints; [thrum.mjs](../factory/scripts/grove/thrum.mjs) already emits proposed `v07` `FLOAT VEC2 _WIND` buffers.
- **Impact on procedural / in-situ flora:** Multi-species atlases and spatially batched in-situ tiles pack many stems, fronds, and leaves into shared UV rectangles. UV-only masks cannot represent branch hierarchy, stem stiffness, or independent plant sway pivots inside a merged spatial tile.
- **Requested capability:** Per-vertex `_WIND` (`VEC2` bend/tip + optional per-vertex phase or pivot) supported natively on `FoliageBatch`, allowing stems and attached leaves to move as one coherent skeleton.

### TE-03 · Per-instance tilt (pitch/roll or quaternion) and linear tint on `FoliageInstance`
- **Observed in:** `thrum-asset-gpu/src/foliage.rs` (`FoliageInstance { id, root, scale, yaw_degrees }`).
- **Current workaround:** [slope-batches.mjs](../factory/scripts/grove/slope-batches.mjs) bakes extra leaned mesh variants, [light-banks.mjs](../factory/scripts/grove/light-banks.mjs) splits instanced banks into separate draws per light pocket, and [banks.mjs](../factory/scripts/grove/banks.mjs) promotes tilted rocks/twigs to individual rigid draws.
- **Impact on stamp-vs-grow balance:** Stamped populations could cover steep banks and varied sun/shade pockets with far fewer draws and less mesh duplication if each `FoliageInstance` carried optional tilt and RGB tint, reserving unique in-situ geometry purely for true obstacle/surface morphogenesis.
- **Requested capability:** Extended `FoliageInstance` (or opt-in wide instance record) with pitch/roll (or quaternion) and linear RGB tint multiplier.

### TE-04 · Tangent-space normal / `detail_normal` support on `FoliageBatch`
- **Observed in:** `thrum-asset-gpu/src/placement.rs` and `foliage.rs` explicitly reject `detail_normal` on any `FoliageBatch`, even at zero relief strength.
- **Current workaround:** Bark, canes, and leaf batches omit normal maps on Thrum (`banks.mjs`), while rigid terrain/boulders/roots keep them.
- **Impact on AAA visual quality:** Close-up walking inspection of instanced trunks, shrubs, and in-situ foliage batches looks flatter under grazing golden-hour light than adjacent boulders and root buttresses.
- **Requested capability:** Support tangent-space normal maps and/or `detail_normal` on `FoliageBatch` (at minimum on LOD 0 near draws).

### TE-05 · `thrum-cook` `plan_maps` overhead for externally-bound GLB meshes
- **Observed in:** `thrum-cook/src/cooker/models.rs` (`plan_maps` cooks 3 KTX2 profiles for every image referenced inside a `.glb`, even when the game uses `MeshPlacement::new(mesh, texture)` rather than `MeshPlacement::model()`).
- **Current workaround:** [thrum.mjs](../factory/scripts/grove/thrum.mjs) strips external texture references from per-part `.glb` files (emitting geometry-only GLBs like [exhibit.mjs](../factory/scripts/grove/exhibit.mjs)) and binds textures explicitly via `bindings.json`.
- **Impact:** Without stripping, River Bend's cook expanded from 486 to 2,175 cooked entries, inflating cook time and risk of duplicate texture payloads.
- **Requested capability:** Deduplicate model-referenced external images against top-level source textures using identical cutout/linear classification, or provide an explicit mesh-only cook mode for games managing material bindings externally.

### TE-06 · Multi-archetype GPU ground-cover scatter API
- **Observed in:** `thrum-game/scatter.rs` + `scatter.wgsl` implements streaming 6 m cells via a bespoke `SceneContribution` with 3 hardcoded particle types (gravel, grass, needles).
- **Impact on plant variety:** Scaling forest floor carpets to 10+ micro-flora species (oxalis carpets, cushion moss, small wildflowers, alien lichen) without exceeding mesh budgets requires either an engine-supported multi-archetype instanced ground-scatter path or documented shader hooks for custom scatter geometries sharing Thrum's shadows, wind, and lighting.

### TE-07 · Interactive character-touch foliage deflection & gust-field uniforms
- **Observed in:** `thrum-asset-gpu/src/foliage.rs` animates foliage with global wind speed/direction only; there is no player/actor bend sphere uniform or spatial gust field passed to the foliage vertex shader.
- **Current workaround:** [archetypes.mjs](../factory/scripts/grove/archetypes.mjs) exports `model.tags.animation = { wind, touchRadius, height, reach }` and continuous 4-channel `_WIND` weights so every shrub, fern, and wildflower is pre-rigged for radial touch bending and travelling wind gusts as soon as the renderer consumes them.
- **Impact on AAA feel:** Brushing past riverside salmonberry, dogwood, ferns, and wildflowers while walking is one of the strongest first-person immersion cues in dense woodland biomes.
- **Requested capability:** Pass a small array of actor/player bend capsules (position, velocity, radius) plus a travelling world-space gust wave into the `FoliageBatch` vertex shader, scaling deflection by the vertex's `_WIND` stem/branch flexibility.

## Engine features verified & adopted in this milestone
- **`MeshPlacement::transmission(amount, colour)`** — Already supported by `thrum-asset-gpu` (including `FoliageBatch`); wired through [composition.rs](../factory/scripts/grove/thrum-game/composition.rs), [exhibit.mjs](../factory/scripts/grove/exhibit.mjs), and [in-situ.mjs](../factory/scripts/grove/in-situ.mjs) for backlit translucent foliage across all 21 Pacific Northwest species.
- **Rigid normal-mapped hero trunks (`pnwbark`)** — [in-situ.mjs](../factory/scripts/grove/in-situ.mjs) emits promoted landmark hero tree trunks as rigid placements with `pnw-bark-normal`, giving riverbank cedars, alders, and hemlocks full tangent-space bark relief today while `TE-04` remains open.
