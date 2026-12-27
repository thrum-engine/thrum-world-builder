# POLYPORE plan

## WP1 Upgrade Red-belted bracket fungus (Fomitopsis pinicola) to AAA mycological craft
Work strictly inside `factory/scripts/grove/species/polypore.mjs` (moving `polypore` off `pnw-forbs` onto a dedicated `512×512` or `256×256` POT MIT-backed cutout atlas group with `windGrid: 0`, keeping total serialized glTF mesh across all 6 variant-LOD models `<= 280 KiB`, and preserving `growSpecies('polypore', v, 0)` with `env === undefined` for `growInSituNurseFlora()`). Iterate with `node factory/scripts/grove/verify-species.mjs polypore --out .orchestrate/evidence/polypore --max-detached 0` and inspect `polypore-v0.png`, `polypore-v1.png`, and `polypore-atlas.png` side by side against `docs/references/gold-salmonberry.png` and `docs/references/gold-salal.png`.
