# Inspection

## Fast macro & bare-wood close-up sheets (offline, deterministic)

Use `factory/scripts/grove/macro-inspect.mjs` (or export `inspectAssetSheets` from it) to render multi-angle whole views, foliage-stripped bare-wood collar close-ups and every `model.tags.inspect` close-up target straight from the generated meshes and textures, alongside silhouette-island (`detached`) counts. Save sheets under a temporary run or `tmp/evidence/` and visually inspect them before scaling a family into a world.

## Studio & engine replay

Run `node tools/grove.mjs review sorrel sorrel-1` from the game, substituting a family name or brief and the model IDs. The Three.js studio imports the actual GLBs. It saves viewpoints, silhouettes and close inspection frames under `build/grove/review`.

Camera yaw alone cannot show an underside. The [manual](../../../landscapes/factory/scripts/grove/README.md) describes custom inspection points (`model.tags.inspect`) and the separate game replay. For a suspect plant, stone or surface in Thrum, `trace` turns a frame and a point into an ID estimate and suggested views. `retakes` separates review and stress cameras for comparing builds. `footing` finds a tree at risk of floating on a slope.

Every woody family should record `model.tags.junctions` (from `shoot-junction.mjs`) and `model.tags.inspect` close-up cameras so automated tests catch unverified forks and macro review can frame every seam deterministically.
