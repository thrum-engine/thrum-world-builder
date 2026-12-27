# FOAMFLOWER plan

## WP1 Upgrade Three-leaf foamflower (Tiarella trifoliata) to AAA botanical craft
Work isolated inside `factory/scripts/grove/species/foamflower.mjs` (keeping foamflower-specific 3D organ sculptors and any 512×512 photographic `atlasGroups` compiler inside `species/foamflower.mjs` to avoid parallel merge conflicts). Run `node factory/scripts/grove/verify-species.mjs foamflower --out .orchestrate/evidence/foamflower` to iterate on macro sheets and compare side by side against docs/references/gold-flower.png (for delicate vertical racemes of 3D florets) and docs/references/gold-salal.png (for photographic leaf cuticle).
