# Thrum World Builder — Agent Guide

Read [VISION.md](VISION.md) first, then follow the subproject instructions for the domain you are working in:

- **Landscapes, biomes, foliage, props & world layout:** [`landscapes/AGENTS.md`](landscapes/AGENTS.md)
- **Characters, Playground, sculpting, hair & buildings:** [`craft/AGENTS.md`](craft/AGENTS.md)
- **Shared contracts & schemas:** [`docs/CONTRACTS.md`](docs/CONTRACTS.md) and [`contracts/`](contracts/)
- **Roadmap & active handoffs:** [`docs/ROADMAP.md`](docs/ROADMAP.md)

## Unified `skills/` (11 Active Skills)

All skills live at the repository root under [`skills/`](skills/) (and are symlinked into `.agents/skills/` when mounted inside [`thrum-studio`](https://github.com/thrum-engine/thrum-studio)):

| Domain | Skill | Purpose |
| --- | --- | --- |
| Landscapes | [`skills/build-game-world/SKILL.md`](skills/build-game-world/SKILL.md) | Shape terrain, plan routes, embed GLBs, populate biomes, revisit edits |
| Landscapes | [`skills/build-asset-family/SKILL.md`](skills/build-asset-family/SKILL.md) | Author species/props/variants and publish kits to `thrum-assets` |
| Landscapes | [`skills/review-game-asset/SKILL.md`](skills/review-game-asset/SKILL.md) | Inspect 6-view macro sheets, collars, wind motion, and LODs |
| Craft | [`skills/thrum-sculpt-build/SKILL.md`](skills/thrum-sculpt-build/SKILL.md) | Build/debug GNM pure-quad Catmull-Clark & shell sculpts |
| Craft | [`skills/thrum-visual-inspection/SKILL.md`](skills/thrum-visual-inspection/SKILL.md) | Run `audit_cli` and multi-angle bare-clay visual inspection |
| Craft | [`skills/thrum-surface-review/SKILL.md`](skills/thrum-surface-review/SKILL.md) | Evaluate skin surface, microdetail, pores, and delit response |
| Craft | [`skills/thrum-face-review/SKILL.md`](skills/thrum-face-review/SKILL.md) | Review facial likeness, skull alignment, pupils, and expressions |
| Craft | [`skills/thrum-hair-review/SKILL.md`](skills/thrum-hair-review/SKILL.md) | Review hair cards, strand roots, silhouette, and wind inertia |
| Craft | [`skills/thrum-motion-inspection/SKILL.md`](skills/thrum-motion-inspection/SKILL.md) | Inspect oral seals, jaw articulation, and motion deformation |
| Craft | [`skills/thrum-building-build/SKILL.md`](skills/thrum-building-build/SKILL.md) | Author architectural shop houses/streets from concept to package |
| Craft | [`skills/thrum-building-review/SKILL.md`](skills/thrum-building-review/SKILL.md) | Independent visual & access verification for building packages |

## Runtimes & Local Viewers

- **`landscapes/` (Node 24):** `npm --prefix landscapes/factory ci --ignore-scripts --no-fund --no-audit`, `npm --prefix landscapes test`, `npm --prefix landscapes run assets`, `node landscapes/factory/scripts/grove/cli.mjs describe`. Resolves `thrum-assets` automatically via `THRUM_ASSETS`, `../../assets` (studio layout), or `../../thrum-assets`.
- **`craft/` (Python 3.13 + `bpy` + Node 24):** `uv venv --python 3.13 craft/.venv && uv pip install --python craft/.venv/bin/python -r craft/requirements.txt`, `npm --prefix craft ci --ignore-scripts --no-fund --no-audit`.
  - Character Creation Playground: `craft/.venv/bin/python -m thrum_pipeline.playground` (`http://127.0.0.1:5210`, set `THRUM_OFFLINE=1` for free offline simulator).
  - Sculpt / Character Viewer: `npm --prefix craft run dev -- --port 5173 --strictPort`.
  - System Blender (`5.2.3 LTS`): `/opt/homebrew/bin/blender --background --factory-startup ...`.

## Non-Negotiable Guardrails

- **Holdouts:** Never tune, fit, or inspect sealed holdouts (`sanaa`, `lev`, `holdout_unseen_a`, `holdout_unseen_b`) during development.
- **Offline replay:** Set `THRUM_OFFLINE=1` for all automated tests and cached rebuilds so paid image/GPU providers are never called unintentionally.
- **Git LFS:** MIT landscape sources (`landscapes/factory/environments/grove/sources/*` and docs PNGs) are tracked in root [`.gitattributes`](.gitattributes). Verify with `git lfs ls-files` before publishing.
- **Keep active resume handoffs intact:** Always check [`craft/docs/handoff-mara-stage0.md`](craft/docs/handoff-mara-stage0.md), [`craft/docs/handoff-playground.md`](craft/docs/handoff-playground.md), and [`craft/docs/asset-production.md`](craft/docs/asset-production.md) before modifying `craft/`.
