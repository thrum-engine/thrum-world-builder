# DOGWOOD plan

## WP1 Upgrade Red-osier dogwood (Cornus sericea) to AAA botanical craft
Work isolated inside `factory/scripts/grove/species/dogwood.mjs` (keeping dogwood-specific 3D organ sculptors and any 512×512 photographic `atlasGroups` compiler inside `species/dogwood.mjs` to avoid parallel merge conflicts). Run `node factory/scripts/grove/verify-species.mjs dogwood --out .orchestrate/evidence/dogwood` to iterate on macro sheets and compare side by side against docs/references/gold-salmonberry.png (for shrub canes, collars, and 3D blossoms) and docs/references/gold-salal.png (for photographic leaf craft).
