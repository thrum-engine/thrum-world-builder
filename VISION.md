# Vision for Thrum World Builder

## The goal

> Thrum World Builder is an open, AI-first, headless world- and asset-creation toolchain — uniting playable
> landscapes, ecology, and spatial layout (`landscapes/`) with high-craft characters, faces, hair, wardrobe, and
> buildings (`craft/`) so agents and creators can take any world from a rough brief or reference image to editable
> Blender masters and engine-ready runtime packages without ever touching a monolithic GUI editor.

Companion to [Thrum](https://github.com/thrum-engine/thrum) and [Thrum Assets](https://github.com/thrum-engine/thrum-assets),
Thrum World Builder stays open-source, engine-agnostic, and strictly an offline build-time authoring suite — never a
runtime dependency for shipped games.

## Why AI-first changes everything

Traditional 3D world and character creation locks teams inside slow manual editors and brittle one-off pipelines.
Small creative changes—rerouting a creek path, swapping a biome palette, changing a character's haircut, or revising a
building facade—ripple into weeks of rework. Thrum World Builder starts from a different premise:

- **Build for AI discoverability and deterministic replay.** Every terrain generator, spatial layout verb, botanical
  species builder, sculpting solver, Playground provider adapter, and verification CLI exposes machine-readable schemas,
  structured failure JSON, and offline-replayable receipts alongside focused [agent skills](skills/).
- **Raise the fidelity ceiling, then automate the scale.** Spend build-time compute where it unlocks AAA craft—collared
  3D botanical organs, pure-quad Catmull-Clark character masters, calibrated delit skin/bark materials, and articulated
  building packages—then stamp, cache, and verify thousands of instances cleanly inside target device budgets.
- **Keep creative taste in charge and preserve every deliberate edit.** Designers approve concepts, turnarounds,
  spatial edits (`keep`, `move`, `omit`), and visual comparisons in lightweight local viewers while deterministic scripts
  rebuild only what moved.
- **Share the backbone, never the runtime.** Landscapes, foliage, characters, and buildings converge on shared
  contracts—metres, right-handed glTF 2.0 coordinates, PBR textures, LOD hierarchies, collision affordances, and strict
  MIT/Apache-2.0 provenance—while staying cleanly decoupled from any shipped game binary.

## The ambitions

1. **AI discoverability and headless authoring.**
   *Self-describing, scriptable, offline-replayable.*
   Every workflow—from `grove describe` and `blueprint` in `landscapes/` to `thrum.py`, `audit_cli`, and the Character
   Creation Playground in `craft/`—runs headlessly with inspectable JSON contracts, cached provider receipts, and
   reusable skills so an agent can operate both toolchains without tribal knowledge.

2. **Playable landscapes, ecology, and spatial layout (`landscapes/`).**
   *Grounded, ecological, budget-proven.*
   Give agents composable primitives for terrain cross-sections, drainage, trails, clearings, pads, stepped masonry,
   bridges, and biome palettes—populating worlds with procedural species, rocks, logs, and in-situ hero growths that
   embed physically into slopes and hold strict Mac Metal and WebGPU memory ceilings.

3. **Editable hero characters and buildings (`craft/`).**
   *Fidelity ceiling first, real articulation, zero baked lighting.*
   Pair the 5-stage Character Creation Playground and 10-point turnaround compiler with pure-quad `GNM Body v4`
   Catmull-Clark sculpting, oral/ocular anatomy, moving strand/card hair, draped cloth companion data, and
   measured-elevation architectural kits—producing editable Blender `.blend` masters alongside portable GLBs.

4. **Cache-first ecosystem with procedural fallback.**
   *Consume verified kits fast; rebuild from MIT sources anytime.*
   Reuse verified pre-built species, stamp, and prop kits from [Thrum Assets](https://github.com/thrum-engine/thrum-assets)
   whenever fingerprints match, while retaining the lossless MIT raw ingredients in `landscapes/` Git LFS so any kit
   can always be regenerated offline.

5. **Independent visual, physical, and holdout verification.**
   *Prove transfer and catch defects before human review.*
   Automated gates—`verify-species.mjs`, `gltf-validator`, `audit_cli`, Blender-to-Three.js reload parity, and Godot
   import checks—block inverted triangles, floating foundations, striping artifacts, and budget overruns, while reserving
   sealed holdout subjects (`sanaa`, `lev`) strictly for frozen evaluation.

6. **Clean commercial provenance and engine portability.**
   *Open standards, explicit rights, zero lock-in.*
   Enforce strict separation between commercial-safe MIT/CC0/Apache-2.0 assets and restricted R&D adapters, target
   Thrum first while testing Three.js and Godot portability, and document clear boundaries in
   [CONTRACTS](docs/CONTRACTS.md) and [contracts/](contracts/).

## Who it is for

- **AI agents and technical directors** building complete, walkable 3D worlds, casts, and architectural kits from
  natural-language briefs and reference images.
- **Game developers** on Thrum, Godot, Three.js, Unity, or Unreal who want open, inspectable authoring pipelines and
  editable Blender masters rather than opaque cloud generators.
- **Asset and pipeline researchers** advancing botanical proceduralism, multi-view character reconstruction, and
  automated visual verification gates.

## What Thrum World Builder will not become

- **Not a runtime engine dependency.** Shipped games consume cooked GLBs, textures, and companion metadata—never Node
  24, Python 3.13, `bpy`, FastAPI, or external generative APIs.
- **Not a curated drop-in asset showcase.** Finished, verified MIT game kits live in
  [Thrum Assets](https://github.com/thrum-engine/thrum-assets); raw scans, solvers, templates, and work-in-progress
  studies live here.
- **Not an unverified one-click mesh generator.** Melted silhouettes, baked shadows, uneditable triangle soups, and
  silently unreviewed holdouts fail our bar regardless of generation speed.
- **Not a monolithic GUI editor.** Local viewers (`playground`, `sculpt.html`, `grove` preview) exist strictly to
  inspect, compare, and guide deterministic scripts—never to trap state inside binary project files.

---

*Only the owner changes this vision. Active milestones live in [docs/ROADMAP.md](docs/ROADMAP.md), shared rules in
[docs/CONTRACTS.md](docs/CONTRACTS.md), and schema pins in [contracts/](contracts/).*
