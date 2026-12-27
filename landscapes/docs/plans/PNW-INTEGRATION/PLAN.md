# PNW-INTEGRATION plan

## WP1 Prove full 21-species River Bend and Cinder Reach on Thrum Metal: done
[review](.orchestrate/evidence/PNW-INTEGRATION/WP1-review.md)

## WP2 Re-verify 21-species River Bend and Cinder Reach on Thrum Metal with all 13 upgraded species
Reuse `factory/scripts/grove/verify-pnw-integration.mjs --out .orchestrate/evidence/PNW-INTEGRATION/WP2` after `LADYFERN`, `DEERFERN`, `POLYPORE`, and `CUSHIONMOSS` merge to prove the complete 21-species River Bend world (now with all 13 `SPECIES` modules upgraded onto dedicated MIT cutout atlas groups, `pnw-leaves` eliminated from River Bend, and `inSitu` growing upgraded `polypore` and `cushionmoss` nurse flora alongside hero trees) and unmodified Cinder Reach on native Thrum Metal within `64.00 MiB` ASTC4x4, `64.00 MiB` shared-kit mesh, and `96.00 MiB` total mesh (`0` clipped pixels, `flow: true`). If `sharedMeshBytes` or cell budgets need slight fine-tuning after all 4 modules merge, keep every species passing its `verify-species.mjs` gate (`--max-detached 0` on `ladyfern`, `deerfern`, `polypore`, and `cushionmoss`).
