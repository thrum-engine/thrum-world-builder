# Project settings: Thrum Environments — Botanical Craft

- **Purpose:** docs/plans/VISION.md
- **Quality bar:** Match real-world photographs of each subject for anatomy, proportions, colour, and weathering (per `skills/review-game-asset/SKILL.md`) and meet or beat the technical bar in docs/references/gold-salal.png, docs/references/gold-maple.png, docs/references/gold-flower.png, and docs/references/gold-salmonberry.png: photographic or studio-grade foliage textures (no synthetic Math.sin vector leaves), real 3D sculpted blossoms and fruit (no X-crossed billboards), collared wood joins with continuous grain, grounded multi-stem/root geometry, and clean budgets on Mac Metal (64 MiB ASTC4x4, 96 MiB mesh) and Chrome WebGPU.
- **References:** docs/references
- **Plans:** docs/plans
- **Evidence:** .orchestrate/evidence
- **Worktrees:** .orchestrate/worktrees
- **Graded examples:** .orchestrate/evidence/graded-examples.md
- **Test command:** npm test
- **Setup command:** npm run setup
- **Merge:** local
- **Branch:** main
- **Remote:** origin
- **Builders:** two Antigravity builders
- **Lead check-in:** 3h
- **Lead wake:** auto
- **Default host:** antigravity
- **Review host:** antigravity

## Agents

| Role            | Antigravity          |
|-----------------|----------------------|
| Planner         | gemini-4-carbon high |
| Builder         | gemini-4-neon high   |
| Reviewer        | gemini-4-carbon high |
| Design reviewer | gemini-4-carbon high |

## Routing

| Work       | Goes to     | When |
|------------|-------------|------|
| Everything | antigravity |      |

## Starting from a clean clone

Run `npm run setup` to install `factory/node_modules` and materialize the pinned MIT source pack under `factory/environments/grove/sources/`. Run `npm test` to verify all unit and geometry tests. Single-species verification and macro close-up sheets run with `node factory/scripts/grove/verify-species.mjs <species-id> --out <dir>`. Native Thrum Metal renders require `THRUM_ROOT=/Users/ryannel/Workspace/thrum-engine` and `THRUM_COOK=/Users/ryannel/Workspace/thrum-engine/target.noindex/release/thrum-cook` inside a temporary run (`npm run scratch`).

## Targets

| Target | What it is | Run | Capture | Edge conditions |
|---|---|---|---|---|
| `species-macro` | Offline deterministic 6-panel close-up & bare-wood renderer + glTF/topology/bearing/continuity gate | `node factory/scripts/grove/verify-species.mjs <id> --out <dir>` | `<dir>/<id>-v0.png`, `<dir>/<id>-v1.png`, `<dir>/<id>-atlas.png`, `<dir>/<id>-report.json` | Side, elevated 3/4, underside, bare-wood collar close-up, organ close-ups, LOD 0/1/2 monotonic drop |
| `thrum-metal` | Native Thrum Metal renderer on macOS | `npm run scratch -- ...` (`build`, `check`, `deliver`, `native <world> stills --light golden`) | 7 golden-hour stills (`00000.png`..`00006.png`) and delivery budget report | 64 MiB ASTC4x4 texture ceiling, 96 MiB mesh ceiling, 0 clipped pixels, `flow: true`, cross-biome River Bend + Cinder Reach |

## Rules
- **Exclusive resources:** none
- **Shared resources:** gpu: 1
- **Pre-queue check:** none
- **Test command lock:** none
- **Lock hold limit:** 30 minutes
- **Main-branch check metal-biomes:** `THRUM_ROOT=/Users/ryannel/Workspace/thrum-engine THRUM_COOK=/Users/ryannel/Workspace/thrum-engine/target.noindex/release/thrum-cook npm test`; every 30m; lock gpu; timeout 30m
- **Human decides:** Raising Mac Metal (64 MiB ASTC4x4) or mesh (96 MiB) device budgets; adding non-MIT or third-party licensed textures; changing engine renderer behavior in `../thrum-engine`
- **Licences and paths not to touch:** All generated and source assets must stay MIT-compatible (see `assets.lock.json`); raw procedural ingredients stay in `thrum-environments` (Git LFS) and only verified ready-to-use assets are published to `../thrum-assets` via `publish-asset.mjs`; never edit `../thrum-engine` from this repo (log renderer gaps in `docs/thrum-issues.md`); keep temporary runs inside `npm run scratch` and save evidence under `.orchestrate/evidence/`

## Project guidance
- Building a species or asset family: `skills/build-asset-family/SKILL.md`
- Reviewing exported 3D assets close up: `skills/review-game-asset/SKILL.md`
- Populating and verifying game worlds: `skills/build-game-world/SKILL.md`
- Repository layout and temporary runs: `docs/development.md`
- Verification and capture contracts: `docs/verification.md`
