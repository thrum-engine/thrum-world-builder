# HUCKLEBERRY plan

## WP1 Upgrade Red huckleberry (Vaccinium parvifolium) to AAA botanical craft
Work isolated inside `factory/scripts/grove/species/huckleberry.mjs` (keeping huckleberry-specific 3D organ sculptors and any 512×512 photographic `atlasGroups` compiler inside `species/huckleberry.mjs` to avoid parallel merge conflicts). Run `node factory/scripts/grove/verify-species.mjs huckleberry --out .orchestrate/evidence/huckleberry` to iterate on macro sheets and compare side by side against docs/references/gold-salmonberry.png (for 3D berry & shrub craft) and docs/references/gold-salal.png (for photographic leaf fidelity and grounded stool volume).
