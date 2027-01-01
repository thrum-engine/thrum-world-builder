# Thrum World Builder

**Turn a conversation, brief, or reference image into playable 3D landscapes, expressive characters, and walkable buildings — headlessly, repeatably, and without a monolithic GUI editor.**

Traditional 3D world and character creation traps teams in weeks of manual foliage painting, sculpting, re-rigging, and
rework every time direction shifts — while one-click AI mesh generators produce melted triangle soups with baked
lighting that break the moment a player walks close. **Thrum World Builder** solves both problems with an open-source,
AI-first authoring toolchain that pairs **agent-driven creative exploration** (skills, interviews, local review viewers)
with **deterministic, offline-replayable build scripts and verification gates** — producing editable Blender masters
and portable `glTF` 2.0 packages for [Thrum](https://github.com/thrum-engine/thrum), Godot, Blender, and Three.js.

![Sunlight cuts through mist above a forested river bend, reflected in the water around exposed stones](landscapes/docs/images/river-bend.png)

*River Bend at sunset · built with `landscapes/` and rendered in Thrum on Chrome WebGPU.*

Read **[VISION.md](VISION.md)** for the repository's north star and boundaries, **[AGENTS.md](AGENTS.md)** for agent
entrypoints and guardrails, and **[docs/ROADMAP.md](docs/ROADMAP.md)** for active milestones.

---

## Two Authoring Pillars, One Shared Backbone

### 1. Landscapes, Ecology & Spatial Layout (`landscapes/`)

Shape terrain, drainage, trails, clearings, and stepped building pads (`blueprint`, `edit`, `embed`), grow procedural
botanical species, rocks, logs, and trail props to macro close-up parity, and publish verified drop-in kits straight to
[**Thrum Assets**](https://github.com/thrum-engine/thrum-assets) — all within strict Mac Metal and WebGPU memory
ceilings.

| Before | After |
| --- | --- |
| ![Shrubs and dense canopy obscure the marked tree](landscapes/docs/images/host-before-metal.png) | ![An opening reveals the retained tree above the ferns](landscapes/docs/images/host-after-metal.png) |

*"Keep the leaning fir beside the survey marker. Open the canopy around it and let the ferns take over." — Same camera and simulation tick in Thrum Metal; 6 of 384 world pages rebuilt while deliberate edits stayed pinned.*

| Sundial Canyon · dry wash | Kestrel Tarn · alpine meadow |
| --- | --- |
| ![A pale trail winds past cactus and red sandstone fins](landscapes/docs/images/sundial-canyon.png) | ![Sunlight on a mountain lake beside a trail through the meadow](landscapes/docs/images/kestrel-tarn.png) |
| **River Bend · temperate forest** | **Cinder Reach · volcanic basin** |
| ![Ferns, soil, gravel and exposed bedrock on a sloping forest path](landscapes/docs/images/bank-metal.png) | ![A shallow river crosses a volcanic basin below thermal collectors](landscapes/docs/images/host-cinder-webgpu.png) |

*One declarative toolchain across four contrasting ecologies — see [`landscapes/README.md`](landscapes/README.md) for the full guide.*

### 2. Characters, Hero Sculpts & Walkable Buildings (`craft/`)

Take a concept or portrait through the 5-stage **Character Creation Playground**, 10-point turnaround compiler, and
pure-quad `GNM Body v4` Catmull-Clark sculpting solver (`thrum_pipeline/`) — alongside our multi-storey architectural
building and street pipeline (walkable interiors, hinged doors, room lighting, 3 LODs, and native Thrum packages).

<p>
  <img src="craft/docs/images/orla-turn.jpg" width="49%" alt="Orla in three-quarter view with light catching loose curls">
  <img src="craft/docs/images/orla-smile.jpg" width="49%" alt="Orla smiling with raised cheeks and eye creases">
</p>
<p>
  <img src="craft/docs/images/ivar-smile.jpg" width="32%" alt="Ivar smiling in a mustard jacket">
  <img src="craft/docs/images/mara-smile.jpg" width="32%" alt="Mara smiling beneath a dark curly bob">
  <img src="craft/docs/images/ren-smile.jpg" width="32%" alt="Close-up of Ren smiling">
</p>

*Real-time facial performances from the shared 52-control rig — see [`craft/README.md`](craft/README.md) for the full sculpting, playground, and building documentation.*

---

## How to Use

### Inside Thrum Studio (Recommended)

Clone [`thrum-engine/thrum-studio`](https://github.com/thrum-engine/thrum-studio) recursively to work with `engine/`,
`world-builder/`, and `assets/` wired together with project-local skills and MCP (zero global agent pollution):

```sh
git clone --recursive https://github.com/thrum-engine/thrum-studio.git
cd thrum-studio
./ws setup
```

### Standalone Quickstarts

#### Landscapes (`landscapes/`, Node 24 + Git LFS)

```sh
git lfs pull
cd landscapes
npm run setup          # installs factory/ deps & verifies SHA-256 of all MIT LFS sources
npm test               # runs all 139 test files (696 tests)
node factory/scripts/grove/cli.mjs describe
npm run scratch -- node factory/scripts/grove/cli.mjs --game examples blueprint river-bend
```

`landscapes/` automatically resolves pre-built species and prop kits via `THRUM_ASSETS`, `../../assets`, or
`../../thrum-assets`, falling back seamlessly to offline procedural generation when `thrum-assets` is absent.

#### Craft (`craft/`, Python 3.13 + `bpy` + Node 24)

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

---

## Repository Layout & Agent Skills

```text
thrum-world-builder/
├── VISION.md               # North-star purpose, ambitions, and non-goals
├── AGENTS.md               # Unified agent routing, runtimes, and guardrails
├── contracts/              # Canonical JSON contracts & thrum-assets lock mirror
├── docs/
│   ├── ROADMAP.md          # Unified milestones & active resume handoffs
│   └── CONTRACTS.md        # Coordinates, units, asset-vs-engine boundary, holdouts
├── skills/                 # All 13 active agent skills (landscapes + craft)
├── landscapes/             # Procedural worlds, biomes & botanicals (Node 24 + Git LFS)
└── craft/                  # Characters, Playground, sculpt & buildings (Python 3.13/bpy + Three.js)
```

All **13 active agent skills** live under [`skills/`](skills/) (`build-game-world`, `build-asset-family`,
`review-game-asset`, `thrum-sculpt-build`, `thrum-visual-inspection`, `thrum-surface-review`, `thrum-face-review`,
`thrum-hair-review`, `thrum-likeness-pass`, `thrum-motion-inspection`, `minimax-h3-image`, `thrum-building-build`,
`thrum-building-review`) — see
[`AGENTS.md`](AGENTS.md) for the full skill map.

### Active Resume Handoffs
- [`craft/docs/handoff-mara-stage0.md`](craft/docs/handoff-mara-stage0.md) — Mara 10-view `GNM v12` Stage 0 sculpt
- [`craft/docs/handoff-playground.md`](craft/docs/handoff-playground.md) — Character Creation Playground & RunPod MiniMax H3
- [`craft/docs/asset-production.md`](craft/docs/asset-production.md) — Architectural building & street asset pipeline

---

## Ecosystem & Historical Archives

- **Engine & Game SDK:** [`thrum-engine/thrum`](https://github.com/thrum-engine/thrum)
- **Unified studio workspace:** [`thrum-engine/thrum-studio`](https://github.com/thrum-engine/thrum-studio)
- **Finished drop-in MIT/CC0 kits:** [`thrum-engine/thrum-assets`](https://github.com/thrum-engine/thrum-assets)
- **AAA SDK showcases:** [`thrum-engine/thrum-showcases`](https://github.com/thrum-engine/thrum-showcases)

This repository starts from a clean single-commit root. Full Git commit history and pruned historical study dumps
remain preserved in the archived legacy repositories:
- **Environments history:** [`ryannel/thrum-environments`](https://github.com/ryannel/thrum-environments)
- **Characters & Buildings history:** [`ryannel/thrum-characters`](https://github.com/ryannel/thrum-characters)
  - **Dec-18 Portrait Head POC reference:** commit [`a77f71c`](https://github.com/ryannel/thrum-characters/commit/a77f71c) (`archive/dec18-head-poc`)
  - **Dec 18–20 Connected Surface Solver reference:** [`craft/proof/80-surface/`](craft/proof/80-surface/) (unpruned `proof/` dumps remain archived in `ryannel/thrum-characters`)

## License

MIT at the repository root — see [LICENSE](LICENSE) and per-component provenance notes in
[`docs/CONTRACTS.md`](docs/CONTRACTS.md) and [`craft/docs/provenance.md`](craft/docs/provenance.md).
