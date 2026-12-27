# Red-osier dogwood (Cornus sericea) — Design

Upgrade red-osier dogwood in `factory/scripts/grove/species/dogwood.mjs` (reusing `SHARED_HELPERS` and `organ-mesh.mjs`, keeping dogwood-specific 3D cyme and leaf helpers inside `species/dogwood.mjs`).

Botanical anatomy to capture:
- Glossy crimson-red arching riparian canes with pale transverse lenticels and collared opposite lateral forks.
- Strictly opposite pairs of photographic ovate leaves with deep arcuate curving veins and subtle autumn-crimson tip blush on real 3D petioles, staged via LeafSpace.
- True 3D flat-topped creamy-white flower cymes (replacing the current 2-card X-crossed cyme cutout!) composed of branched 3D pedicels topped with clustered tiny 4-petal 3D florets and golden stamens.
- Grounded spreading riparian thicket stool with low leafy suckers.

## Interfaces and constraints
- Own file: `factory/scripts/grove/species/dogwood.mjs` (keep sibling species files and shared pipeline files untouched; keep dogwood-specific 3D cyme and sheet helpers inside `species/dogwood.mjs`, only placing genuinely cross-species primitives in `factory/scripts/grove/organ-mesh.mjs` to avoid parallel merge conflicts).
- Per-species photographic atlas (`SPECIES-PIPELINE`): may declare a dedicated 512×512 POT cutout `atlasGroups` entry in `species/dogwood.mjs` (`file: 'dogwood.cutout.png'`, `width: 512`, `height: 512`, `rgba8Mips: 1398101`, `blockMips: 349525` ≈ 0.33 MiB ASTC4x4, `cutout: true`, `sources: [...]` naming MIT inputs in `factory/environments/grove/sources/`, and `traceGrid: 2` when using traced 2×2 `env.leafForms`) with `foliageMat: 'dogwood'`, keeping full 21-species River Bend well within 64 MiB ASTC4x4 and 96 MiB mesh on Mac Metal without touching `../thrum-engine`.
- Keep all sources strictly MIT-compatible (derive photographic detail from `factory/environments/grove/sources/`).
- Always record at least 3 targeted `model.tags.inspect` close-up cameras (including bare-wood collar close-ups on woody species and unobstructed 3D organ close-ups on flowering/fruiting species).
