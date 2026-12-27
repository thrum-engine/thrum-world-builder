# Western redcedar (Thuja plicata) — Design

Upgrade western redcedar in `factory/scripts/grove/species/cedar.mjs` (reusing `SHARED_HELPERS` and `organ-mesh.mjs`, keeping cedar-specific photographic scale-spray and cone helpers inside `species/cedar.mjs`).

Botanical anatomy to capture:
- Deeply fluted, buttressed root-flared trunks with fibrous reddish-cinnamon stringy bark transitioning smoothly into collared J-sweeping drooping boughs.
- Lush, drooping braided flat sprays of scale-like cedar foliage with photographic macro texture depth (warm golden-lime sunlit outer tips over deep emerald inner sprays), clothing boughs cleanly all the way to the tips and apex without pancake tiers or bare needle spikes.
- Optional subtle small 3D cedar seed cones along upper outer sprays at LOD 0.

## Interfaces and constraints
- Own file: `factory/scripts/grove/species/cedar.mjs` (keep sibling species files and shared pipeline files untouched; keep cedar-specific 3D cone and spray-sheet helpers inside `species/cedar.mjs`, only placing genuinely cross-species primitives in `factory/scripts/grove/organ-mesh.mjs` to avoid parallel merge conflicts).
- Per-species photographic atlas (`SPECIES-PIPELINE`): may declare a dedicated 512×512 POT cutout `atlasGroups` entry in `species/cedar.mjs` (`file: 'cedar.cutout.png'`, `width: 512`, `height: 512`, `rgba8Mips: 1398101`, `blockMips: 349525` ≈ 0.33 MiB ASTC4x4, `cutout: true`, `sources: [...]` naming MIT inputs in `factory/environments/grove/sources/`, plus `traceGrid: 2` or `windGrid` as appropriate) with `foliageMat: 'cedar'`, keeping full 21-species River Bend well within 64 MiB ASTC4x4 and 96 MiB mesh on Mac Metal without touching `../thrum-engine`.
- Keep all sources strictly MIT-compatible (derive photographic detail from `factory/environments/grove/sources/`).
- Always record at least 3 targeted `model.tags.inspect` close-up cameras (including bare-wood collar close-ups on woody species and unobstructed 3D organ close-ups on flowering/fruiting species).
