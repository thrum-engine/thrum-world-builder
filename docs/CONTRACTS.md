# Shared Contracts — Thrum World Builder

This document defines the invariants shared between `landscapes/`, `craft/`, [`thrum-assets`](https://github.com/thrum-engine/thrum-assets), and [`thrum-engine/thrum`](https://github.com/thrum-engine/thrum). Machine-readable schemas live in [`contracts/`](../contracts/).

---

## 1. Units, Coordinates, and Asset Interchange

- **Units:** `metre` for length/displacement, `radian` for angles, `60 fps` for animation clips.
- **Coordinate frames (`contracts/interchange.json`):**
  - **Blender authoring:** right-handed, `+Z` up, `-Y` forward.
  - **glTF 2.0 runtime:** right-handed, `+Y` up, `+Z` forward (`blender_to_gltf_matrix_3x3`: `[[1,0,0],[0,0,1],[0,-1,0]]`).
  - **Textures & normals:** OpenGL `+Y` tangent-space normal maps (`opengl_y_up_mikktspace`), sRGB albedo decoded linear in shader, runtime UVs strictly within `[0.0, 1.0]` (no UDIMs in runtime `.glb`).
- **Portability tiers:**
  1. Portable baseline (`.glb` + standard PBR textures + skinned/rigid fallback) works standalone in Thrum, Three.js, Godot, and Blender.
  2. Companion data (`face.json`, strain/wrinkle atlases, `hair_roots.npz`, `garment_physics.json`, wind/footprint metadata) unlocks engine-enhanced deformation, hair dynamics, and cloth simulation without breaking the baseline GLB.

## 2. Asset-vs-Engine Boundary

- `thrum-world-builder` is an **offline build-time authoring suite**. It emits `.blend` masters, `.glb` packages, textures, and JSON/NPZ companion metadata.
- **Thrum (`thrum-engine/thrum`)** owns runtime cooking, rendering, physics stepping, gameplay simulation, and playback. No shipped game imports `landscapes/` or `craft/` at runtime.

## 3. Cache-First `thrum-assets` Contract

- **`thrum-assets`** holds finished MIT/CC0 kits. The [v2 kit contract and commands](../contracts/README.md) cover self-contained GLBs, Grove glTF and buffers, tileable soils and companion data. Read `entry` and `semantics` from the checked manifest. Each kit under `assets/<biome>/<id>/` contains `manifest.json`, `preview.png`, `LICENSE` and a hashed payload. The library root has `index.json`.
- **`landscapes/`** owns the procedural generators and lossless MIT raw ingredients (`landscapes/factory/environments/grove/sources/`, pinned in [`contracts/thrum-assets.lock.json`](../contracts/thrum-assets.lock.json) and [`landscapes/assets.lock.json`](../landscapes/assets.lock.json)).
- `defaultAssetsRoot()` in [`landscapes/factory/scripts/grove/thrum-assets.mjs`](../landscapes/factory/scripts/grove/thrum-assets.mjs) resolves in order:
  1. `THRUM_ASSETS` environment variable
  2. `../../assets` (when mounted inside `thrum-studio/world-builder/landscapes`)
  3. `../../thrum-assets` (sibling `thrum-assets` beside `thrum-world-builder`)
  4. `../thrum-assets` (legacy fallback)
- Botanical cache misses fall back to procedural generation. Species fingerprints cover the selected registration and atlas groups, the module, its helper dependencies and approved inputs. Registering another species leaves unrelated geometry reusable. An explicit SDK kit pin fails if its release or bytes have changed.

## 4. Character & Sculpt Schemas (`contracts/`)

- [`contracts/interchange.json`](../contracts/interchange.json) (canonical mirror of `craft/assets/contract/interchange.json`) — coordinates, part hierarchy, semantic landmarks, verification thresholds, and holdout IDs.
- [`contracts/gnm_schema.json`](../contracts/gnm_schema.json) (canonical mirror of `craft/assets/contract/gnm_schema.json`) — `Google GNM Body v4` topology (`31,750` skin verts / `31,748` quads, `89` 1-segment deform joints including `jaw`, `<= 96` body morphs, `<= 2048²` POT textures).
- [`contracts/m0c_schema.json`](../contracts/m0c_schema.json) (canonical mirror of `craft/assets/contract/m0c_schema.json`) — `M0-C` baseline schema (`ICT-FaceKit Light + SOMA-X + 24mm eyes`, 78 joints).
- Keep the files in `craft/assets/contract/` intact in place and keep `contracts/` synchronized when updating a schema.

## 5. Provenance, Licensing, and Holdout Guardrails

- **Holdouts:** `sanaa`, `lev`, `holdout_unseen_a`, and `holdout_unseen_b` are strictly reserved (`contracts/interchange.json`). Never inspect, fit, or tune on holdout identities.
- **Provider gating:** Production-eligible providers vs. restricted R&D adapters (`minimax_h3`) are enforced in `interchange.json` and `craft/docs/provider-terms.md`.
- **Offline determinism:** Automated suites and cached rebuilds run with `THRUM_OFFLINE=1`.
