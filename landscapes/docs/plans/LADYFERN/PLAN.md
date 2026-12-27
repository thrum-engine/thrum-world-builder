# LADYFERN plan

## WP1 Upgrade Lady fern (Athyrium filix-femina) to AAA botanical craft
Work strictly inside `factory/scripts/grove/species/ladyfern.mjs` (moving `ladyfern` off `pnw-leaves` onto its dedicated `512×512` MIT-backed `ladyfern-leaves` cutout atlas group while keeping total serialized glTF mesh across all 9 variant-LOD models `<= 360 KiB`). Iterate with `node factory/scripts/grove/verify-species.mjs ladyfern --out .orchestrate/evidence/ladyfern --max-detached 0` and inspect `ladyfern-v0.png`, `ladyfern-v1.png`, and `ladyfern-atlas.png` side by side against `docs/references/gold-salal.png` and `docs/references/gold-salmonberry.png`.
