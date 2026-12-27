# In-Situ Procedural Plant Growth & Stamp-vs-Grow Balance

`thrum-environments` combines **instanced stamping**, **streamed GPU micro-flora**, and **in-situ world-space morphogenesis** so a landscape stays inside desktop and WebGPU budgets while delivering AAA close-up believability where rigid instancing breaks.

## Practical stamp-vs-grow balance

You cannot bake 10,000 unique full-LOD trees on a 64–96 MiB mesh budget, nor do you need to. Each tier owns the ecological role it solves best:

| Tier | What goes here | Share of map | Cost model | Why |
| --- | --- | --- | --- | --- |
| **1 · Instanced stamping (`FoliageBatch`)** | Bulk canopy trees (`fir`, `parasol`), understory trees (`maple`, `willow`), level-ground ferns/shrubs/flowers/tufts, rocks | ~95%+ of placed plants | 28 B/instance, shared LOD meshes + crown impostors | GPU-culled, projected-pixel LODs, scales to 100k+ plants effortlessly |
| **2 · Streamed GPU scatter (`scatter.rs`)** | Dense meadow grass tillers, woodland sedges, gravel clasts, fallen needles | 100k+ micro-particles in 6 m cells | 28 B/record, procedural WGSL vertex deformation, 0 mesh bloat | Dense carpets and smooth distance fade right around the walker |
| **3 · In-situ world-space growth (`in-situ.mjs`)** | **High-salience promoted ferns & shrubs** (steep banks, boulder/log seams, canopy light edges) + **geodesic surface-crawling vines/tendrils** (boulders, buttress roots, windthrow logs, exposed cutbanks) | ~50–150 hero specimens inside the resident play area | Explicit byte cap (`3–4 MiB` default), `0.00 MiB` extra textures, spatially batched via `spatialBatches` | Eliminates hillside/boulder piercing and creates rock/log-hugging flora that stamping cannot represent |

## How in-situ growth runs

[in-situ.mjs](../factory/scripts/grove/in-situ.mjs) runs during Thrum projection ([exhibit.mjs](../factory/scripts/grove/exhibit.mjs)) **after** terrain refinement, rock/log/root placement, and 3D raymarched sky-aperture analysis (`aperture.mjs`):

1. **Unified `environmentField()`** queries:
   - Fine triangulated ground height & slope (`floor.f32`),
   - Composite 3D solid surfaces via [substrate.mjs](../factory/scripts/grove/substrate.mjs) (boulders, basalt scarps, windthrow logs, stumps, buttress roots),
   - Canopy trunk cylinders (`solids`),
   - Pre-forest soil (`land.rgba`: depth, bedrock, wetness, fertility),
   - Post-canopy habitat (`habitat.rgba`: moisture, sun, shelter, organic debris),
   - 3D raymarched sky openings (`openings.linear.png`: horizontal light vector + sky visibility),
   - Trail clearance and player `stepHeight` (`walkable()`).
2. **Deterministic world-space salience selection** (never camera-dependent):
   - Scores resident `fern` and `salal` placements by bank grade, nearby solid obstacle rise (rocks/logs/roots), and directional sky openings.
   - Promotes the highest-salience sites within proportional per-class byte budgets (`28%` ferns, `32%` shrubs, `40%` creepers on woodland biomes; `100%` tendrils on Cinder).
   - Retires every promoted instance key from `plants.bin` via prefix-sum compaction (`retirePromoted`) so zero double-planted meshes remain.
   - Colonizes steep banks, boulder seams, root shoulders, and fallen timber with geodesic surface-crawling creepers (`cane` + `salal` in woodland; `stipe` + `wax` in Cinder).
3. **Budgeted spatial batching & Thrum delivery**:
   - Partitions generated meshes by material into centroid-local spatial batches (`spatialBatches`) emitted as `FoliageBatch` draws with frustum bounds, distance retirement bands, existing UV wind masks, and Thrum thin-leaf `transmission`.
   - Reuses the kit's existing high-resolution botanical cutouts (`sword.cutout.png`, `salal.cutout.png`, `cane.png`, `stipe.jpg`, `wax.jpg`) for **+0.00 MiB texture cost**.

## Enabling in a world projection

Add `inSitu` under `projection` in `<world>.thrum.json`:

```json
"projection": {
  "inSitu": {
    "maxFern": 64,
    "maxShrub": 32,
    "maxCreeper": 64,
    "maxMeshMiB": 4,
    "maxBatches": 12
  }
}
```

## Measured Thrum Metal proof (26 Dec 2026)

| World | Species & In-situ specimens grown | Mesh cost | Texture payload | Clipped pixels |
| --- | --- | ---: | ---: | ---: |
| **River Bend baseline + in-situ** (`golden`, `b13215d`) | 8 base species + 36 ferns (982 fronds, 492 deflected), 8 shrubs (67 canes, 1,072 leaves), 22 woodland creepers (89 runners, 1,570 leaves, 393 solid-hugging steps); 44 retired | 3.98 MiB / 4.00 MiB in-situ | 63.77 / 64 MiB ASTC4x4 | 0 across 7/7 views |
| **River Bend full 21-species PNW biome + in-situ** (`golden`, `da9bfeb`) | 8 base + **13 new procedural PNW species** (`cedar`, `alder`, `hemlock`, `salmonberry`, `huckleberry`, `dogwood`, `ladyfern`, `deerfern`, `bleedingheart`, `trillium`, `foamflower`, `polypore`, `cushionmoss`; 2,054,993 world instances) + 6 in-situ hero trees (37 boughs pruned, normal-mapped rigid trunks), 38 nurse-log flora (4 polypore, 34 cushion moss), 30 ferns, 6 shrubs, 16 creepers; 42 retired | 41.90 / 96 MiB shared kit + 4.49 / 4.50 MiB in-situ | 63.91 / 64 MiB ASTC4x4 | 0 across 7/7 views (`flow: true`) |
| **Cinder Reach** (`b13215d`) | 48 volcanic tendrils (215 runners, 2,980 wax scales, 1,423 solid-hugging steps) | 2.92 MiB / 3.00 MiB in-situ | 63.92 / 64 MiB ASTC4x4 | 0 across 5/5 views |

## Multi-species procedural library & map-creation budget choice

The reusable generator now ships **6 parametric AAA botanical archetypes** driven by a single declarative species catalogue:

- [species-registry.mjs](../factory/scripts/grove/species-registry.mjs): Declares 13 Pacific Northwest species across every forest layer (conifers, broadleaf trees, woody shrubs, dimorphic/lacy ferns, herbaceous wildflowers, deadwood fungi & bryophytes) with ecological niche `suitability()`, backlit `transmission`, 4-channel hierarchical wind profiles, and `planPalette(requestedIds, budgets)` to select the richest subset that fits a map's device mesh/texture/draw headroom at map creation time.
- [botanical-atlas.mjs](../factory/scripts/grove/botanical-atlas.mjs) & per-species modules under `factory/scripts/grove/species/`: Each of the 13 registered Pacific Northwest species compiles a dedicated `512×512` POT MIT photographic cutout texture sheet (`<id>.cutout.png`, ~0.333 MiB ASTC4x4 each) alongside the shared `2048×1024` bark PBR maps (`pnw-bark.jpg` + `.normal.jpg` + `.orm.jpg`, and `pnw-forbs.cutout.png` where shared forb/berry parts are referenced). `in-situ.mjs` gates hero trees and deadwood nurse flora (`polypore`, `cushionmoss`) per species on each species' own atlas texture so subset maps never emit missing-texture batches.
- [archetypes.mjs](../factory/scripts/grove/archetypes.mjs): Generates multi-LOD (`0`, `1`, `2`) wind-rigged, solid-collared meshes for `growConifer`, `growBroadleafTree`, `growWoodyShrub`, `growFernArchetype`, `growForbArchetype`, and `growDeadwoodAndBryophyte` — and accepts an optional live `env` hook so `in-situ.mjs` grows site-adapted hero trees with real light lean, crown shyness, and normal-mapped rigid trunks using the exact same generator.
- Any map opts into any subset of species simply by listing their IDs in `understory` and `floor.density` (zero overhead for maps that do not select them).

See [Thrum Engine Issues](thrum-issues.md) for the engine-side capabilities (`COLOR_0`, per-vertex `_WIND`, per-instance tilt/tint, foliage `detail_normal`, multi-archetype GPU scatter, interactive character-touch deflection) that will push visual quality and motion even further.
