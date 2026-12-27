# PNW Integration — Multi-Biome Thrum Metal Proof

Verify all 21 Pacific Northwest botanical species integrated together in River Bend and confirm zero regressions in Cinder Reach on Thrum Metal (`thrum-metal`) using isolated temporary runs (`npm run scratch`), without mutating starter templates in `examples/` or `../thrum-engine`.

## Owned files and entry points

- `factory/scripts/grove/verify-pnw-integration.mjs`: deterministic multi-biome Thrum Metal verification CLI (`node factory/scripts/grove/verify-pnw-integration.mjs [--out <dir>]`).
- `factory/scripts/grove/verify-pnw-integration.test.mjs`: fast offline unit tests covering 21-species recipe assembly and budget/receipt validation helpers (picked up by `npm test` under `Test command lock: none`, so it must not invoke `thrum-cook` or GPU rendering).
- Cross-species budget tuning in `factory/scripts/grove/species/<id>.mjs` only if needed after all 12 upgraded upstream **species modules** (all 13 registered `SPECIES` modules including reference `salmonberry`) merge to keep the combined 21-species build within device limits while continuing to pass every `verify-species.mjs` **species gate**.

## Temporary Thrum project & 21-species River Bend recipe

1. **Isolated scratch project (`examples/` untouched)**:
   - Execute inside `process.env.THRUM_RUN` when launched via `npm run scratch` (falling back to a self-cleaned `mkdtempSync` directory under `tmp/runs/` if invoked directly).
   - Resolve `process.env.THRUM_ROOT` (default `/Users/ryannel/Workspace/thrum-engine`) and `process.env.THRUM_COOK` (default `${THRUM_ROOT}/target.noindex/release/thrum-cook`) when unset, asserting both exist.
   - Initialize a clean Thrum game project with both starter worlds via `init(gameDir, 'thrum', 'both')` (`factory/scripts/grove/project.mjs`).
   - Keep `examples/` completely untouched, keep `<gameDir>/grove.json` `delivery` budgets unmodified from `examples/grove.json` (`mac: { meshMiB: 96, textureMiB: 64, uploadMiBPerFrame: 8 }`, `chrome: { meshMiB: 64, textureMiB: 112, uploadMiBPerFrame: 4 }`, `maxInstances: 8192`, `maxPlacementKiB: 512`, `maxShapes: 256`), and preserve `<gameDir>/world/grove/river-bend.choices.json` (pinned `fir/-6/-8` `keep`).

2. **21-species River Bend recipe (`<gameDir>/world/grove/stand.json` & `<gameDir>/world/river-bend.thrum.json`)**:
   - Preserve all 8 starter botanical species (`canopy: "fir"` plus `willow`, `fern`, `sorrel`, `salal`, `tuft`, `flower`, `maple`) and all 4 non-botanical starter families (`litter`, `rock`, `windthrow`, `stump`), terrain, seed, forest parameters, marks, sky, materials, strata, and shoals.
   - Extend `stand.json` `understory` with `SPECIES[id].variants` and positive `floor.density[id]` entries for all 13 registered **species modules** (`cedar`, `alder`, `hemlock`, `salmonberry`, `huckleberry`, `dogwood`, `ladyfern`, `deerfern`, `bleedingheart`, `trillium`, `foamflower`, `polypore`, `cushionmoss`). Start from calibrated ecological densities (`cedar: 0.014`, `alder: 0.028`, `hemlock: 0.016`, `salmonberry: 0.24`, `huckleberry: 0.20`, `dogwood: 0.30`, `ladyfern: 0.34`, `deerfern: 0.38`, `bleedingheart: 0.65`, `trillium: 0.38`, `foamflower: 0.85`, `polypore: 0.35`, `cushionmoss: 0.90`), tuning `floor.density` if needed so all 21 botanical species populate in both world and resident study counts while passing `check` cell and device caps.
   - Enable `projection.inSitu` in `<gameDir>/world/river-bend.thrum.json` (`{ maxTrees: 6, maxNurse: 38, maxFern: 64, maxShrub: 32, maxCreeper: 64, maxMeshMiB: 4.5, maxBatches: 12 }`, matching `docs/in-situ-growth.md`) so site-adapted hero trees (`cedar`, `alder`, `hemlock` with per-species **atlas groups**), nurse-log and boulder `polypore` and `cushionmoss` (`inSitu.nurse.polypore > 0` and `inSitu.nurse.cushionmoss > 0`), promoted ferns/shrubs, and woodland creepers run on Thrum Metal and count toward total mesh memory.
   - In `WP2` (once `LADYFERN`, `DEERFERN`, `POLYPORE`, and `CUSHIONMOSS` merge), all 13 registered **species modules** declare dedicated POT MIT photographic cutout **atlas groups** (`<id>.cutout.png`) at `spec.atlas[0]`, and zero species reference `pnw-leaves` (`pnwleaves`), eliminating `pnw-leaves.cutout.png` and `pnwleaves-breeze.linear.png` (`1.42 MiB` ASTC4x4) from River Bend completely.

3. **Unmodified Cinder Reach baseline (`<gameDir>/world/grove/cinder.json` & `<gameDir>/world/cinder.thrum.json`)**:
   - Leave Cinder Reach's recipe and Thrum projection settings completely unmodified as initialized from `examples/` (`projection.inSitu` unset) to test the starter Cinder Reach volcanic world directly against `docs/images/cinder-metal.png`.

## Verification pipeline, exact budget metrics, and evidence output

1. **Build, check, deliver, and render**:
   - Run `build`, `check`, and `deliver` (`cli.mjs --game <gameDir> --out <buildDir> deliver all`) for both `river-bend` and `cinder`.
   - Render River Bend golden-hour Metal stills via `thrumRun(gameDir, 'river-bend', buildDir, 'stills', { light: 'golden' })` — all `7` cameras (`00000.png` `East3`, `00001.png` `Opening`, `00002.png` `Trail`, `00003.png` `Shingle`, `00004.png` `Woodland`, `00005.png` `Bank`, `00006.png` `Bend`) at `1280×720`.
   - Render Cinder Reach Metal stills via `thrumRun(gameDir, 'cinder', buildDir, 'stills', {})` using Cinder Reach's authored warm low-angle default daylight (`sun: [319, 23.5]` with `light` omitted, because `cinder.thrum.json` defines only `gloaming` under `lighting`) — all `5` cameras in `projection.views` (`00000.png` `Opening`, `00001.png` `Trail`, `00002.png` `Garden`, `00003.png` `Collectors`, `00004.png` `Island`) at `1280×720`.

2. **Exact budget and population assertions**:
   - `checks/<world>.json` (`checkReport`):
     - `checkReport.ok === true`, `checkReport.budget.ok === true`, and `checkReport.budget.failures.length === 0`.
     - `checkReport.shared.meshBytes <= 64 * 1024 * 1024` (satisfying unmodified `grove.json` `chrome` `64 MiB` and `mac` `96 MiB` shared-kit caps).
     - On `river-bend`: `checkReport.choices.kept` retains `fir/-6/-8`, and `checkReport.counts[id] > 0` for all `21` botanical species (`fir`, `willow`, `fern`, `sorrel`, `salal`, `tuft`, `flower`, `maple`, `cedar`, `alder`, `hemlock`, `salmonberry`, `huckleberry`, `dogwood`, `ladyfern`, `deerfern`, `bleedingheart`, `trillium`, `foamflower`, `polypore`, `cushionmoss`).
   - `exhibit/<receipt.projection>/projection.json` (`projectionReport`):
     - `projectionReport.publication.profiles.ASTC4x4.payload <= 64 * 1024 * 1024` (`67,108,864` bytes = `64.00 MiB`). Note: `exhibit.mjs` writes `bed-*.jpg` study ground tiles into `source/` before `cook()`, so `projection.json`'s `ASTC4x4.payload` already sums kit textures, per-species **atlas groups**, wind breeze masks, `fine-soil`, crown impostors, and all `bed-*` study ground tiles (never double-add `bed-*.jpg` on top of `ASTC4x4.payload`, and never read kit-only `thrum/<world>-<key>/publication.json` in place of `projection.json`).
     - `totalMeshBytes = checkReport.shared.meshBytes + (projectionReport.stats.inSitu?.meshBytes ?? 0) <= 96 * 1024 * 1024` (`100,663,296` bytes = `96.00 MiB` Mac Metal mesh ceiling), with `projectionReport.stats.inSitu.meshBytes > 0` (and in `WP2`, `inSitu.nurse.polypore > 0` and `inSitu.nurse.cushionmoss > 0`) on `river-bend`.
     - On `river-bend`, summing `projectionReport.stats.types` by species prefix (`type.split('-')[0]`) yields resident count `> 0` for every one of the `21` botanical species inside the Thrum study area.
   - `native/.../stills-*/receipt.json` (`receipt`):
     - `receipt.consumer.modified === false` (`../thrum-engine` unmodified).
     - `river-bend`: `7` images (`00000.png`..`00006.png` at `1280×720`), each with `clipped === 0` and `flow === true`.
     - `cinder`: `5` images (`00000.png`..`00004.png` at `1280×720`), each with `clipped === 0`.

3. **Saved `--out <dir>` evidence (`WP1` in `.orchestrate/evidence/PNW-INTEGRATION`, `WP2` in `.orchestrate/evidence/PNW-INTEGRATION/WP2`)**:
   - Copy `river-bend/00000.png`..`00006.png` and `cinder/00000.png`..`00004.png` into `<dir>/river-bend/` and `<dir>/cinder/`.
   - Write `<dir>/report.json` containing `{ engine: { revision, modified }, worlds: { 'river-bend': { checkOk, sharedMeshBytes, inSitu, totalMeshBytes, astc4x4PayloadBytes, counts, resident, images }, cinder: { checkOk, sharedMeshBytes, inSitu, totalMeshBytes, astc4x4PayloadBytes, counts, resident, images } } }` before the scratch run cleans up.
   - In `WP2`, also verify ready-to-use MIT kit export via `publish-asset.mjs` for `ladyfern`, `deerfern`, `polypore`, and `cushionmoss` inside an isolated scratch directory (and publish into `../thrum-assets` when writable outside sandboxed checks).

## Constraints and boundaries

- Do not edit `examples/` or `../thrum-engine` (record any engine renderer findings in `docs/thrum-issues.md`).
- Do not raise Mac Metal (`64 MiB` ASTC4x4, `96 MiB` mesh), Chrome WebGPU, or per-cell budgets in `grove.json`.
- Keep all source textures strictly MIT-compatible (`assets.lock.json` / `factory/environments/grove/sources/inputs.json`).
- Keep slow GPU cooking/rendering in `verify-pnw-integration.mjs` out of `package.json`'s `npm test`.
