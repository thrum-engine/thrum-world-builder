# DEERFERN plan

## WP1 Upgrade Deer fern (Struthiopteris spicant) to AAA botanical craft
Work strictly inside `factory/scripts/grove/species/deerfern.mjs` (moving `deerfern` off `pnw-leaves` onto its dedicated `512×512` MIT-backed `deerfern-leaves` cutout atlas group while keeping total serialized glTF mesh across all 9 variant-LOD models `<= 360 KiB`). Iterate with `node factory/scripts/grove/verify-species.mjs deerfern --out .orchestrate/evidence/deerfern --max-detached 0` and inspect `deerfern-v0.png`, `deerfern-v1.png`, and `deerfern-atlas.png` side by side against `docs/references/gold-salal.png` and `docs/references/gold-salmonberry.png`.
