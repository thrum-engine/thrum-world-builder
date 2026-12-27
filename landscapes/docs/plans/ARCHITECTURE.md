# Architecture — Procedural AAA Botanical Species

| # | Module | What it's for | Needs |
|---|---|---|---|
| 1 | SPECIES-PIPELINE | Shared grove pipeline discovers per-species photographic leaf atlases, cutout materials, wind, PBR traits, and MIT sources automatically from each species module | |
| 2 | HUCKLEBERRY | Red huckleberry shrub reads as airy green zig-zag canes with delicate photographic foliage and glossy 3D ruby berries | SPECIES-PIPELINE |
| 3 | DOGWOOD | Red-osier dogwood reads as glossy crimson riparian canes with opposite photographic leaves and 3D creamy-white flower cymes | SPECIES-PIPELINE |
| 4 | ALDER | Red alder tree reads as pale lenticel-barked multi-order branching with photographic serrated leaves and woody catkins/cones | SPECIES-PIPELINE |
| 5 | CEDAR | Western redcedar reads as fluted cinnamon-barked trunks with collared drooping boughs and lush braided photographic scale foliage | SPECIES-PIPELINE |
| 6 | HEMLOCK | Western hemlock reads as scaly dark-barked trunks with a nodding leader and feathery flat-ranked needle sprays | SPECIES-PIPELINE |
| 7 | BLEEDINGHEART | Pacific bleeding heart reads as arching racemes of real 3D heart-shaped pink blossoms over lacy blue-green divided leaves | SPECIES-PIPELINE |
| 8 | TRILLIUM | Western trillium reads as crisp three-bract whorls topped by sculpted 3D three-petal white/blush flowers and golden stamens | SPECIES-PIPELINE |
| 9 | FOAMFLOWER | Three-leaf foamflower reads as scalloped mottled basal rosettes with airy racemes of 3D starry white florets | SPECIES-PIPELINE |
| 10 | LADYFERN | Lady fern reads as arching bright yellow-green lacy doubly-pinnate fronds on slender 3D stipes from a dark scaly rhizome crown | SPECIES-PIPELINE |
| 11 | DEERFERN | Deer fern reads as a spreading evergreen rosette of glossy ladder-pinnate sterile fronds surrounding tall erect spore-bearing fertile fronds | SPECIES-PIPELINE |
| 12 | POLYPORE | Red-belted bracket fungus reads as sculpted 3D tiered hoof shelves with a dark crust, lacquer-red belt, white growing rim, and pored underside | SPECIES-PIPELINE |
| 13 | CUSHIONMOSS | Forest cushion moss reads as velvety multi-layered bryophyte cushions with 3D feathery gametophyte tufts and upright sporophytes | SPECIES-PIPELINE |
| 14 | PNW-INTEGRATION | Full 21-species River Bend and Cinder Reach build, deliver, and render on Thrum Metal within 64 MiB ASTC4x4 and 96 MiB mesh budgets | HUCKLEBERRY, DOGWOOD, ALDER, CEDAR, HEMLOCK, BLEEDINGHEART, TRILLIUM, FOAMFLOWER, LADYFERN, DEERFERN, POLYPORE, CUSHIONMOSS |

## Module ownership and boundaries

`SPECIES-PIPELINE` runs first and owns removing every `salmonberry` / `salmonberry-leaves` special case from the shared grove runtime and test suite (`gltf.mjs`, `catalog.mjs`, `wind.mjs`, `banks.mjs`, `exhibit.mjs`, `in-situ.mjs`, `browser-fit.mjs`, `recipe.mjs`, `components.mjs`, `species/salmonberry.mjs`, and `botanical-archetypes.test.mjs`) so all shared files discover per-species `atlasGroups`, cutout materials, `traceGrid` leaf silhouettes, roughness, transmission, wind behavior, browser-fit priority, and MIT source inputs dynamically from `SPECIES` and `ATLAS_GROUPS`.

Each **species module** (`HUCKLEBERRY` through `CUSHIONMOSS`) depends on `SPECIES-PIPELINE:WP1` and owns:
- Its isolated per-species file `factory/scripts/grove/species/<id>.mjs`: declarative `spec`, dedicated POT MIT photographic cutout **atlas group** (`file: '<id>.cutout.png'`, `cutout: true`, `sources: [...]` naming bare MIT inputs in `factory/environments/grove/sources/inputs.json` without `.png` suffixes, `512×512` with `rgba8Mips: 1398101` / `blockMips: 349525` ≈ 0.33 MiB ASTC4x4 — or `256×256` with `rgba8Mips: 349525` / `blockMips: 87381` ≈ 0.08 MiB ASTC4x4 on compact `POLYPORE` / `CUSHIONMOSS` sheets — plus `traceGrid` / `windGrid` metadata), bespoke `grow(species, variant, lod, env, helpers)` override, and all species-specific **3D organ**, frond, shelf, or bryophyte helpers.
- Minimizing parallel merge conflicts: keep all species-specific geometry and atlas helpers inside `factory/scripts/grove/species/<id>.mjs`, making zero edits to sibling `species/*.mjs` files, shared pipeline files, `examples/`, or `../thrum-engine`. For the final 4 parallel modules (`LADYFERN`, `DEERFERN`, `POLYPORE`, `CUSHIONMOSS`), edits are strictly confined to `factory/scripts/grove/species/<id>.mjs`.

Shared interfaces and fixed budgets across parallel builders:
- `factory/scripts/grove/species-registry.mjs`: `SPECIES`, `ATLAS_GROUPS`, `registerAtlasGroup()`, `registerSpecies()`, `planPalette()`.
- `factory/scripts/grove/archetypes.mjs`: `SHARED_HELPERS` passed to any `species.grow()` override (`barkTube`, `growWoodStem`, `emitStalk`, `emitCurvedPedicel`, `sprayFrame`, `windTuple`, `slotRect`, `halfSlotRect`, `quarterSlotRect`, `defaultFourPanelForms`).
- `factory/scripts/grove/organ-mesh.mjs`: reusable cross-species primitives (`extractBotanicalSheet`, `prepareBarkStudy`, `composePhotographicLeafSheet`, `sculptFlower`, `sculptAggregateBerry`, `sculptTrifoliateLeaf`).
- `factory/scripts/grove/in-situ.mjs`: `growInSituHeroTree()` for `layer: 'tree'` species and `growInSituNurseFlora()` (`in-situ.mjs:770-795`) for `polypore` and `cushionmoss` on 3D fallen logs, stumps, and boulders — which invokes `growSpecies(kind, variant, 0)` with `env === undefined`, rotates `polypore` shelves outward along `+Z` from a `z ≈ 0` attachment heel, and drapes `cushionmoss` vertices onto underlying 3D surfaces via `wy = env.surface(wx, wz) + py` within a `471,859`-byte (`10%` of `4.5 MiB`) nurse-flora in-situ mesh budget.
- `factory/scripts/grove/verify-species.mjs` & `macro-inspect.mjs`: deterministic **species gate** validation and 6-panel **macro sheet** capture contract (`inspect.slice(0, 3)` close-up panels).
- Texture & shared-kit mesh budget discipline:
  - Moving `ladyfern` and `deerfern` off `pnw-leaves` (`1024×1024`, `1.333 MiB` ASTC4x4 + `0.083 MiB` breeze = `1.42 MiB`) onto dedicated `512×512` POT cutout **atlas groups** (`2 × 0.333 MiB` + `2 × 0.083 MiB` = `0.83 MiB`) eliminates `pnw-leaves` from River Bend completely, freeing `~0.58 MiB` ASTC4x4 to absorb `polypore` (`<= 0.333 MiB`, `windGrid: 0`, zero breeze mask) and `cushionmoss` (`<= 0.333 MiB` + `<= 0.083 MiB` breeze) comfortably under the fixed `64.00 MiB` ASTC4x4 ceiling.
  - Because 21-species River Bend `sharedMeshBytes` after `PNW-INTEGRATION:WP1` sits at `63.01 / 64.00 MiB` (`1,013 KiB` remaining under `examples/grove.json`'s `64 MiB` Chrome cap, with the 4 placeholders totaling `293.2 KiB`), the final 4 modules cap total serialized glTF mesh bytes (all variants × 3 LODs combined) at `LADYFERN <= 360 KiB` (9 models), `DEERFERN <= 360 KiB` (9 models), `POLYPORE <= 280 KiB` (6 models), and `CUSHIONMOSS <= 280 KiB` (6 models) so the net shared-kit mesh delta stays `<= +987 KiB` and River Bend stays strictly `<= 64.00 MiB` without retuning sibling species.
  - All source textures stay MIT-compatible (`assets.lock.json` / `factory/environments/grove/sources/inputs.json`), and `examples/` and `../thrum-engine` are never modified.

`PNW-INTEGRATION` (`WP1` Done for the first 8 upgraded modules; `WP2` waiting on `LADYFERN:WP1`, `DEERFERN:WP1`, `POLYPORE:WP1`, and `CUSHIONMOSS:WP1`) owns cross-species multi-biome verification on native Thrum Metal — proving full 21-species River Bend (with all 13 upgraded **species modules** and `pnw-leaves` eliminated from River Bend) and unmodified Cinder Reach within `64.00 MiB` ASTC4x4, `64.00 MiB` shared-kit mesh, and `96.00 MiB` total mesh (`0` clipped pixels, `flow: true`).
