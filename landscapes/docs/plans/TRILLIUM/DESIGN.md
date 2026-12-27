# Western trillium (Trillium ovatum) — Design

Upgrade western trillium in `factory/scripts/grove/species/trillium.mjs` (reusing `SHARED_HELPERS` and `sculptFlower` from `organ-mesh.mjs`, keeping trillium-specific 3-merous blossom and bract helpers inside `species/trillium.mjs`).

Botanical anatomy to capture:
- Smooth upright fleshy green-burgundy 3D stem emerging from grounded soil/duff collar.
- A crisp 3-fold whorl of broad diamond-ovate photographic green bracts radiating at 120 degrees directly from the upper stem node, with realistic pleated arcuate venation and organic surface droop.
- A real 3D sculpted blossom seated above the bract whorl on a short 3D pedicel: 3 pointed green calyx sepals alternating with 3 silky undulating white (or rose-blushed on older variant 1!) 3D petals, plus 6 connected 3D golden-yellow stamens and central pale pistil.

## Interfaces and constraints
- Own file: `factory/scripts/grove/species/trillium.mjs` (keep sibling species files and shared pipeline files untouched; keep trillium-specific 3D organ and sheet helpers inside `species/trillium.mjs`, only placing genuinely cross-species primitives in `factory/scripts/grove/organ-mesh.mjs` to avoid parallel merge conflicts).
- Per-species photographic atlas (`SPECIES-PIPELINE`): may declare a dedicated 512×512 POT cutout `atlasGroups` entry in `species/trillium.mjs` (`file: 'trillium.cutout.png'`, `width: 512`, `height: 512`, `rgba8Mips: 1398101`, `blockMips: 349525` ≈ 0.33 MiB ASTC4x4, `cutout: true`, `sources: [...]` naming MIT inputs in `factory/environments/grove/sources/`, and `traceGrid: 2` when using traced 2×2 `env.leafForms`) with `foliageMat: 'trillium'`, keeping full 21-species River Bend well within 64 MiB ASTC4x4 and 96 MiB mesh on Mac Metal without touching `../thrum-engine`.
- Keep all sources strictly MIT-compatible (derive photographic detail from `factory/environments/grove/sources/`).
- Always record at least 3 targeted `model.tags.inspect` close-up cameras (including bare-wood collar close-ups on woody species and unobstructed 3D organ close-ups on flowering/fruiting species).
