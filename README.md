# Thrum World Builder

**AI-first, headless 3D world and asset authoring toolchain for [Thrum](https://github.com/thrum-engine/thrum) and any glTF 2.0 engine.**

Thrum World Builder unifies two open-source creation pipelines under one roof:

- **[`landscapes/`](landscapes/README.md)** (Node 24 + Git LFS) — Procedural biomes, terrain grading, path/road/water layout (`blueprint`, `edit`, `embed`), 13 Pacific Northwest botanical species, rocks, logs, trail props, and cache-first publishing to [Thrum Assets](https://github.com/thrum-engine/thrum-assets).
- **[`craft/`](craft/README.md)** (Python 3.13/`bpy` + FastAPI + Vite/Three.js) — High-craft character authoring, the 5-stage Character Creation Playground, `GNM Body v4` Catmull-Clark sculpting (`thrum_pipeline/`), hair/skin/oral rigs, and architectural shop-house/street packages.
- **[`skills/`](skills/)** — All 11 active agent skills (`build-game-world`, `build-asset-family`, `review-game-asset`, and the 8 `thrum-*` craft/review skills).
- **[`contracts/`](contracts/) & [`docs/CONTRACTS.md`](docs/CONTRACTS.md)** — Canonical coordinates, units, `GNM`/`M0-C` interchange schemas, `thrum-assets` lock pins, and holdout/provenance rules.

Read [VISION.md](VISION.md) for the repository's north star, [AGENTS.md](AGENTS.md) for agent entrypoints, and [docs/ROADMAP.md](docs/ROADMAP.md) for active milestones and handoffs.

---

## Repository Layout

```text
thrum-world-builder/
├── VISION.md               # North-star purpose, ambitions, and non-goals
├── AGENTS.md               # Unified agent routing and guardrails
├── LICENSE                 # Root MIT notice (see craft/ & landscapes/ for component terms)
├── .gitattributes          # Git LFS patterns for landscapes/ MIT raw sources
├── contracts/              # Canonical JSON contracts & thrum-assets lock mirror
├── docs/
│   ├── ROADMAP.md          # Unified milestones + active resume handoffs
│   └── CONTRACTS.md        # Coordinates, units, asset-vs-engine boundary, holdouts
├── skills/                 # Unified 11 active agent skills
├── landscapes/             # Procedural environments & botanical generators (ex-thrum-environments)
└── craft/                  # Characters, Playground, sculpt & building tools (ex-thrum-characters)
```

---

## Quickstarts

### 1. Landscapes (`landscapes/`, Node 24 + Git LFS)

```sh
git lfs pull
cd landscapes
npm run setup          # installs factory/ deps & verifies SHA-256 of all MIT LFS sources
npm test               # runs all 139 test files
node factory/scripts/grove/cli.mjs describe
npm run scratch -- node factory/scripts/grove/cli.mjs --game examples blueprint river-bend
```

When mounted inside [`thrum-studio`](https://github.com/thrum-engine/thrum-studio) (or alongside a sibling `thrum-assets` checkout), `landscapes/` automatically resolves pre-built species and prop kits via `THRUM_ASSETS`, `../../assets`, or `../../thrum-assets`, falling back seamlessly to offline procedural generation.

### 2. Craft (`craft/`, Python 3.13 + `bpy` + Node 24)

```sh
cd craft
npm ci
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Offline test suites
npm test
THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli --help

# Launch Character Creation Playground (http://127.0.0.1:5210)
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.playground
```

Active work-in-progress resume handoffs are preserved in:
- [`craft/docs/handoff-mara-stage0.md`](craft/docs/handoff-mara-stage0.md) — Mara 10-view `GNM v12` Stage 0 sculpt status
- [`craft/docs/handoff-playground.md`](craft/docs/handoff-playground.md) — Character Creation Playground & RunPod MiniMax H3 handoff
- [`craft/docs/asset-production.md`](craft/docs/asset-production.md) — Architectural building & street asset pipeline resume notes

---

## Historical Archives & Dec-18 Reference

This repository starts from a clean single-commit root. Full Git commit history and pruned historical study dumps remain preserved in the archived legacy repositories:

- **Environments history:** [`ryannel/thrum-environments`](https://github.com/ryannel/thrum-environments)
- **Characters & Buildings history:** [`ryannel/thrum-characters`](https://github.com/ryannel/thrum-characters)
  - **Dec-18 Portrait Head POC reference:** commit [`a77f71c`](https://github.com/ryannel/thrum-characters/commit/a77f71c) (`archive/dec18-head-poc`)
  - **Dec 18–20 Connected Surface Solver reference:** [`craft/proof/80-surface/`](craft/proof/80-surface/) (unpruned `proof/80-surface/checks/`, CSV dumps, `proof/79-turntable/`, `proof/72-reconstruction/`, and `proof/78-depth/` study dumps remain archived in `ryannel/thrum-characters`)
