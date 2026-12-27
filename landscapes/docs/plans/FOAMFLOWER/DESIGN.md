# Three-leaf foamflower (Tiarella trifoliata) — Design

Upgrade three-leaf foamflower in `factory/scripts/grove/species/foamflower.mjs` (reusing `SHARED_HELPERS` and `organ-mesh.mjs`, keeping foamflower-specific 3D starry floret and 3-lobed leaf helpers inside `species/foamflower.mjs`).

Botanical anatomy to capture:
- Grounded basal rosette of scalloped, deeply 3-lobed (maple-like) photographic green leaves with dark bronze-purple central vein blotches on hairy-looking slender 3D petioles.
- Slender upright 3D flower stalks rising cleanly out of the rosette center.
- Airy, frothy panicles/racemes of real 3D tiny starry cream-white florets with delicate stamens on fine branched 3D pedicels (replacing flat painted spray cards) so close-ups show genuine 3D feathery sparkle just like gold-flower.png.

## Interfaces and constraints
- Own file: `factory/scripts/grove/species/foamflower.mjs` (keep sibling species files and shared pipeline files untouched; keep foamflower-specific 3D floret and sheet helpers inside `species/foamflower.mjs`, only placing genuinely cross-species primitives in `factory/scripts/grove/organ-mesh.mjs` to avoid parallel merge conflicts).
- Per-species photographic atlas (`SPECIES-PIPELINE`): may declare a dedicated 512×512 POT cutout `atlasGroups` entry in `species/foamflower.mjs` (`file: 'foamflower.cutout.png'`, `width: 512`, `height: 512`, `rgba8Mips: 1398101`, `blockMips: 349525` ≈ 0.33 MiB ASTC4x4, `cutout: true`, `sources: [...]` naming MIT inputs in `factory/environments/grove/sources/`, and `traceGrid: 2` when using traced 2×2 `env.leafForms`) with `foliageMat: 'foamflower'`, keeping full 21-species River Bend well within 64 MiB ASTC4x4 and 96 MiB mesh on Mac Metal without touching `../thrum-engine`.
- Keep all sources strictly MIT-compatible (derive photographic detail from `factory/environments/grove/sources/`).
- Always record at least 3 targeted `model.tags.inspect` close-up cameras (including bare-wood collar close-ups on woody species and unobstructed 3D organ close-ups on flowering/fruiting species).
