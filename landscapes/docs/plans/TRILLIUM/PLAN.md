# TRILLIUM plan

## WP1 Upgrade Western trillium (Trillium ovatum) to AAA botanical craft
Work isolated inside `factory/scripts/grove/species/trillium.mjs` (keeping trillium-specific 3D organ sculptors and any 512×512 photographic `atlasGroups` compiler inside `species/trillium.mjs` to avoid parallel merge conflicts). Run `node factory/scripts/grove/verify-species.mjs trillium --out .orchestrate/evidence/trillium` to iterate on macro sheets and compare side by side against docs/references/gold-flower.png (for 3D sculpted petals & stamens) and docs/references/gold-salal.png (for photographic broad leaves).
