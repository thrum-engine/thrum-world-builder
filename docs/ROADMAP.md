# Roadmap — Thrum World Builder

This roadmap synthesizes the active tracks across [`landscapes/`](../landscapes/docs/plans/ROADMAP.md) and
[`craft/`](../craft/docs/milestones.md), preserving the exact resume checkpoints for ongoing work.

---

## 0. Unified World-Building & Asset Architecture (Cross-Stack Plan)

Master blueprint: [`WORLD-BUILDING-ARCHITECTURE.md`](WORLD-BUILDING-ARCHITECTURE.md) — unites terrain/erosion, sloped cities/buildings, beings (with modular `overlay`/`groom`/`wardrobe`/`equipment` kits), non-human races, animals/monsters, motions/speech, vehicles/boats, and jointed mechanisms across `world-builder/`, `assets/`, `engine/`, and `projects/showcases/`. Keeps zero embedded LLMs inside tools/UIs (intelligence stays in the coding harness; `:5210` Reference Studio, `thrum view`/`:5173`, and `thrum tools` `F1` remain deterministic instruments).

- **Phase 1:** Universal Kit Contract v2 (`manifest.json`/`index.json` across all 6 kit categories) & public-SDK World Compiler (retiring `grove-thrum-probe`).
- **Phase 2:** Fast Rust/`wgpu` geomorphology & physical erosion kernel + terrain-adaptive sloped city/road/parcel solver + physics-settled dressing & `edits.json` ID round-trip via `pixel`.
- **Phase 3:** Multi-archetype `:5210` Reference Studio (external Midjourney intake, dressed→bare peeling, `Tab` blink-compare) + `GNM Body v4` sculpt → `.character.glb` + `faces.md`/`cloth.md`/runtime `wear()` + 5-layer loadouts & motion retargeting.
- **Phase 4:** Non-human humanoid races, taxonomic/custom creatures & monsters (non-human `Figure` gaits & slope alignment), vehicles/boats, and `.mechanism.ron` jointed machines with headless probes.
- **Phase 5:** Project-local `thrum-world` MCP, 4 new specialist skills, and flagship eroded-valley + sloped-town playable showcase in `projects/showcases/`.

---

## 1. Landscapes Track (`landscapes/`)

Detailed historical phase notes live in [`landscapes/docs/plans/ROADMAP.md`](../landscapes/docs/plans/ROADMAP.md).

- **Completed Foundations (Phases 1–5):**
  - Declarative spatial building blocks (`blueprint`, `paths`, `features`, ponds/streams).
  - Universal GLB structure/prop embedding (`embed`), spline fixtures, boardwalks/stairs, and lantern lines.
  - Zero-fork game-local `world/` extensions (`species/*.mjs`, `biomes/*.json`, `materials/*.json`, `props/*.glb`) and `grove craft` / `verify-asset.mjs`.
  - AI-first introspection (`grove describe`), structured errors, and high-level spatial `edit` verbs.
  - 13 Pacific Northwest species, 8 trail prop kits, 10 rocks, 6 fallen logs, and 4 contrasting starter landscapes (River Bend, Cinder Reach, Sundial Canyon, Kestrel Tarn).
- **Active Focus:**
  - Keep `thrum-assets` cache integration (`defaultAssetsRoot()` -> `../../assets` / `../../thrum-assets`) verified across all species and stamps.
  - Expand forest-stamping tree variations (6–10 diverse stamps per canopy species) and continue closing visual detail transitions in young firs and smooth exposed banks.
  - Maintain strict Thrum Metal budgets (`<= 64 MiB` ASTC4x4, `<= 96 MiB` mesh) and keep renderer-only defects logged for `thrum-engine/thrum`.

---

## 2. Craft Track (`craft/`)

Detailed milestone gates (`M0-A` through `M4`) live in [`craft/docs/milestones.md`](../craft/docs/milestones.md).

- **Active Resume Handoffs:**
  1. **Mara 10-View `GNM` Stage 0 Sculpt ([`craft/docs/handoff-mara-stage0.md`](../craft/docs/handoff-mara-stage0.md)):**
     - Leading candidate: `GNM v12` on pure-quad Catmull-Clark `GNM Body v4` (`507,970` verts, `0` inverted tris, front interior median `4.08°`, `IoU = 0.970`).
     - Next: resolve inner elbow-crook crease and `audit_cli` self-occlusion normal-step masking, lock Stage 0 (`0.000 mm` drift), and advance sequentially through the remaining 9 views before moving to 4K `HeadSkin`, groom, and draped cloth.
  2. **Character Creation Playground ([`craft/docs/handoff-playground.md`](../craft/docs/handoff-playground.md)):**
     - Working 5-stage FastAPI/Three.js studio (`127.0.0.1:5210`) with Blank-Slate prompt flow, Wave 1→2 10-point turnaround compiler, RunPod MiniMax H3 lease controller, and `workspace/sculpt-ready/<id>/` export.
     - Next: live Nano Banana 3 and RunPod A40 end-to-end trials, separate sculpt vs. lookbook turnaround slots, and 1-click sculpt solver trigger from Stage 5.
  3. **Buildings & Street Assets ([`craft/docs/asset-production.md`](../craft/docs/asset-production.md)):**
     - Working Rook & Reed (`341bc31285c99f97b4dd`) and frozen Ivy Loom transfer baseline.
     - Next: evaluate Ivy Loom reverse views, solve multi-row vertical floor constraints jointly, improve design fidelity, and promote door/stair probes to SDK regressions.
- **Holdout Gate (`M4`):** Sealed holdouts (`sanaa`, `lev`, `holdout_unseen_a`, `holdout_unseen_b`) remain untouched until the frozen full pipeline clears all dev-set visual and likeness gates.

---

## 3. Historical Archives & Dec-18 Reference

Pruned study artifacts and full commit history remain archived in the legacy repositories:

- **Archived `ryannel/thrum-characters`:** [`https://github.com/ryannel/thrum-characters`](https://github.com/ryannel/thrum-characters)
  - **Dec-18 Portrait Head POC reference:** commit [`a77f71c`](https://github.com/ryannel/thrum-characters/commit/a77f71c) (`archive/dec18-head-poc`)
  - **Dec 18–20 Connected Surface Solver reference:** [`craft/proof/80-surface/`](../craft/proof/80-surface/) (full unpruned `checks/`, CSV dumps, `proof/79-turntable/`, `proof/72-reconstruction/`, and `proof/78-depth/` dumps are preserved in `ryannel/thrum-characters`)
- **Archived `ryannel/thrum-environments`:** [`https://github.com/ryannel/thrum-environments`](https://github.com/ryannel/thrum-environments)
