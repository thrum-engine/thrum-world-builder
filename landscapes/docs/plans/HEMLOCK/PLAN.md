# HEMLOCK plan

## WP1 Upgrade Western hemlock (Tsuga heterophylla) to AAA botanical craft
Work inside the `factory/scripts/grove/species/hemlock.mjs` species module (keeping hemlock-specific spray-atlas and pendant 3D organ cone helpers inside `species/hemlock.mjs` to avoid parallel merge conflicts). Run the species gate with `node factory/scripts/grove/verify-species.mjs hemlock --out .orchestrate/evidence/HEMLOCK --max-detached 0.04` and compare the macro sheets (`hemlock-v0.png`, `hemlock-v1.png`) and raw atlas (`hemlock-atlas.png`) side by side against the gold references `docs/references/gold-maple.png`, `docs/references/gold-salal.png`, and `docs/references/gold-salmonberry.png`.
