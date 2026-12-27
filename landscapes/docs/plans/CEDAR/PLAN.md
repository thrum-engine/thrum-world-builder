# CEDAR plan

## WP1 Upgrade Western redcedar (Thuja plicata) to AAA botanical craft
Work isolated inside `factory/scripts/grove/species/cedar.mjs` (keeping cedar-specific 3D organ sculptors and any 512×512 photographic `atlasGroups` compiler inside `species/cedar.mjs` to avoid parallel merge conflicts). Run `node factory/scripts/grove/verify-species.mjs cedar --out .orchestrate/evidence/cedar` to iterate on macro sheets and compare side by side against docs/references/gold-maple.png (for wood collar craft and bark continuity) and docs/references/gold-salal.png (for photographic foliage crispness).
