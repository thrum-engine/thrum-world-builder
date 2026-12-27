# Red huckleberry (Vaccinium parvifolium) — Design

Upgrade red huckleberry in `factory/scripts/grove/species/huckleberry.mjs` (reusing `SHARED_HELPERS` and `organ-mesh.mjs`, keeping huckleberry-specific 3D berry/leaf helpers inside `species/huckleberry.mjs`).

Botanical anatomy to capture:
- Slender, angular, bright green-olive zig-zagging primary canes and fine airy lateral twigs with collared forks and continuous bark texture (woody brown only at older lower root collar, fresh green above).
- Small, delicate, translucent bright-green deciduous oval leaves on fine 3D petioles with natural LeafSpace spacing (photographic macro cuticle derived from MIT scans in `factory/environments/grove/sources/`, not synthetic Math.sin curves).
- Single plump glossy translucent ruby-red 3D berries (with 5-point calyx crown at the distal end, not aggregate drupelets) hanging individually on delicate curved 3D pedicels from twig undersides.
- Grounded crooked multi-stem stool (no bare chopstick bundle).

## Interfaces and constraints
- Own file: `factory/scripts/grove/species/huckleberry.mjs` (keep sibling species files and shared pipeline files untouched; keep huckleberry-specific 3D organ and sheet helpers inside `species/huckleberry.mjs`, only placing genuinely cross-species primitives in `factory/scripts/grove/organ-mesh.mjs` to avoid parallel merge conflicts).
- Per-species photographic atlas (`SPECIES-PIPELINE`): may declare a dedicated 512×512 POT cutout `atlasGroups` entry in `species/huckleberry.mjs` (`file: 'huckleberry.cutout.png'`, `width: 512`, `height: 512`, `rgba8Mips: 1398101`, `blockMips: 349525` ≈ 0.33 MiB ASTC4x4, `cutout: true`, `sources: [...]` naming MIT inputs in `factory/environments/grove/sources/`, and `traceGrid: 2` when using traced 2×2 `env.leafForms`) with `foliageMat: 'huckleberry'`, keeping full 21-species River Bend well within 64 MiB ASTC4x4 and 96 MiB mesh on Mac Metal without touching `../thrum-engine`.
- Keep all sources strictly MIT-compatible (derive photographic detail from `factory/environments/grove/sources/`).
- Always record at least 3 targeted `model.tags.inspect` close-up cameras (including bare-wood collar close-ups on woody species and unobstructed 3D organ close-ups on flowering/fruiting species).
