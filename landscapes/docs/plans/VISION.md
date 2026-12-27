# Vision for Thrum Environments

## The goal

> Thrum Environments is an AI-first, headless environment-building toolchain and open procedural ecosystem — giving AI agents and game developers the building blocks, ecological and spatial scripts, asset-creation tools, and verification gates to take a world from a rough spatial layout to an embedded, AAA-calibre playable environment at extraordinary speed, across wilderness biomes, towns, cities, and any style a game imagines.

Companion to [Thrum Engine](https://github.com/ryannel/Thrum) and [Thrum Assets](https://github.com/ryannel/thrum-assets), Thrum Environments stays open, engine-agnostic, and never a runtime dependency for shipped games.

---

## Why AI-first environment building changes everything

Building believable 3D game worlds traditionally takes months of manual sculpting, kit-bashing, foliage painting, street dressing, LOD hand-tuning, and collision fixing inside heavy GUI editors. Even small creative changes — widening a clearing, rerouting a trail or street, adjusting a town square, switching a biome's palette — force days of tedious rework.

Thrum Environments approaches world-building from a different premise:

- **Give agents high-leverage spatial building blocks, not raw polygons.** An agent should be able to lay down the structure of a scene quickly — relief, ridges, rivers, clearings, paths, roads, streets, parcels, districts, town plazas, cliffs, zones, landmarks, and gameplay encounters — using clean, inspectable, declarative inputs rather than fighting a GUI.
- **Let deterministic scripts populate and lift the world to AAA.** Once the layout exists, deterministic ecological and spatial scripts populate thousands of trees, layered undergrowth, rocks, fallen wood, shore deposits, streetscapes, and surface transitions — and make every element look genuinely *embedded* in the ground, light, water, and neighbouring geometry rather than stamped on top of a heightmap.
- **Keep human taste in charge and preserve every deliberate edit.** A designer can say *"keep that leaning fir, open the view to the river, wear the trail deeper around the boulders, widen the market square"* and rebuild only the affected area while every intentional decision stays pinned.
- **Extend cleanly for any game's world.** No environment tool can ship every biome, architectural style, urban prop, or alien ecology a game might imagine. The core must stay small, modular, and openly extensible so a developer — or their AI agent — can add new species, materials, terrain grammars, urban layouts, structures, and asset generators without forking the toolchain.

---

## The ambitions

1. **AI-first discoverability and headless authoring.**
   *Self-describing, scriptable, zero GUI bottlenecks.*
   Every capability — querying a site (`why`, `field`, `seek`), shaping terrain, routing paths and streets, authoring materials, growing asset families, inspecting close-ups, checking budgets, and delivering to an engine — is a clean, deterministic CLI command with structured JSON output and game-local skills. A fresh agent can understand and modify any game world simply by reading its recipes and running its tools.

2. **Fast spatial building blocks for wilderness, towns, and cities.**
   *Expressive, composable, editable.*
   Give agents clean primitives to sketch and revise the bones of any environment in minutes: terrain & height surveys, drainage and watercourses, walkable trails, roads, and street networks, clearings, parcels, districts, plazas, rock formations and banks, landmark & encounter placement, and local density/maturity zones.

3. **Ecological population and physical embedding.**
   *Grounded, cohesive, alive — never "pasted on".*
   Populate worlds at scale (thousands of stamped instances paired with unique in-situ hero growths where the player looks closest) so every piece — natural or built — belongs to its site: trunks flared and rooted into slopes with zero floating bases, paths and roads worn or curbed naturally into terrain with graded shoulders, gravel and stones sorted by water and grade, canopy shade governing understory ferns and moss, hero plants growing around specific rocks and logs, and buildings, ruins, bridges, walls, and street fixtures grounded onto graded pads with natural foundation skirts and edge-clinging flora.

4. **AAA-calibre asset craft at scale — cache-first, procedural-always.**
   *Photographic craft, real 3D organs, seamless wood joins, zero shortcuts.*
   Every asset holds up both at play distance and in macro close-up: photographic or studio-grade foliage and bark (never flat vector curves), real 3D sculpted flowers, fruit, and props (never X-crossed billboards), collared wood joins with continuous grain, believable wind motion, and smooth LOD transitions.
   - **`thrum-environments`** owns the procedural generators and the lossless MIT raw ingredients (macro scans, base tiles) in Git LFS so any asset can always be built offline.
   - **`thrum-assets`** serves as a curated library and fast verified cache of **ready-to-use** game assets (e.g., 6–10 stamped tree variations with LODs, shared lossless PBR textures, wind/footprint metadata, and macro previews) that any game developer can drop straight into a project and `thrum-environments` pulls automatically with seamless procedural fallback.

5. **Built for extension, not walled-in coverage.**
   *Easy to add what your game actually needs.*
   Because no library can cover every world a developer wants to make, every domain boundary is a clean plugin surface:
   - **Species & morphologies**: one self-contained module per species (`species/<id>.mjs`) built on reusable archetypes and 3D organ primitives (`organ-mesh.mjs`), plus provider bridges (Nano Banana, Blender, Tripo, or studio scans) for bespoke ingredients.
   - **Biomes & ecological rules**: declarative biome profiles, habitat suitability functions, and budget-aware palette planners (`planPalette`).
   - **Ground, paths, towns & structures**: composable terrain/surface layers, path/road/street carvers, parcel/district layout hooks, and extensible structural/prop placement layers so games can scale from pure wilderness to trails, camps, ruins, villages, towns, and cities.
   - **Engine adapters**: Thrum first, Godot and portable glTF alongside, with zero runtime lock-in.

6. **Automated visual, physical, and budget verification.**
   *Prove it before the human looks.*
   Agents never guess whether an asset or map is ready. Deterministic gates catch broken topology, inverted normals, unverified wood collars, floating roots or foundations, disconnected silhouettes, trail or street obstructions, missing ground pages, and device memory overruns (e.g., Mac Metal 64 MiB ASTC4x4 / 96 MiB mesh and Chrome WebGPU limits) automatically — and emit deterministic multi-angle macro sheets and real-engine stills compared side-by-side against committed gold references.

7. **Scalable multi-agent craft.**
   *Focused scope, independent review, calibrated taste.*
   Support orchestrated, isolated agent workflows where each builder gives full attention to one species, biome feature, or world tool, proves it through automated gates and macro sheets, and passes an independent visual review calibrated to the owner's graded examples.

8. **Extreme iteration speed with preserved human intent.**
   *Change one thing, rebuild only what moved.*
   Content-addressed caching separates family builds, population pages, and terrain plates so tweaking a clearing, swapping a species, or refining a trail or street rebuilds only affected pages while keeping every deliberate `keep`, `move`, and `omit` edit intact.

---

## Who it is for

- **AI agents and designers** collaborating to go from a concept or reference image to a richly populated, walkable, AAA-quality 3D world — wilderness, town, or city — in hours instead of months.
- **Game developers** on Thrum, Godot, or any glTF-capable engine who want either ready-to-use MIT assets from `thrum-assets` or a headless, extensible world-building pipeline inside their game.
- **Environment tool builders** extending the open ecosystem with new biomes, architectural kits, and procedural generators.

---

## What Thrum Environments will not become

- **Not a heavy monolithic GUI world editor.** Spatial design flows through declarative layouts, clean CLI primitives, agent skills, and real-engine preview views.
- **Not a closed biome or style pack.** If a game needs a desert ruin, an alien geothermal basin, a coastal fishing village, a dense city block, or a custom tree species, adding it should be a clean local extension — never waiting on upstream support.
- **Not a dumping ground for raw unusable files in `thrum-assets`.** Raw procedural ingredients stay inside `thrum-environments`; `thrum-assets` holds only finished, verified, drop-in assets.
- **Not a runtime dependency.** Shipped games consume cooked meshes, textures, and placement data — never Node scripts, authoring providers, or API keys.

---

## Parked future scope (explicitly deferred)

- **City and town asset pipelines**: Procedural architectural generators, modular building facades, interiors, and urban prop asset packs (buildings, street furniture, vehicles, signage) are part of the long-term vision above, but **parked for now**. Current layout and structure-embedding tools should keep clean hooks for pads, streets, parcels, and external game-provided building GLBs without starting urban asset pipelines yet.

---

## Current release scope & how work is judged

*(Active milestone contract for `ORCHESTRATE.md`)*

### What the current milestone delivers
1. **Per-species craft & `thrum-assets` cache pipeline**: Self-contained species modules (`factory/scripts/grove/species/<id>.mjs`), dynamic pipeline discovery (`SPECIES-PIPELINE`), deterministic `verify-species.mjs` macro gates, lossless local MIT ingredients in Git LFS, and `publish-asset.mjs` exporting finished kits to `thrum-assets` with automatic procedural fallback.
2. **AAA Pacific Northwest botanical library**: Bring all remaining Pacific Northwest `SPECIES` modules up to the visual craft bar proven by `docs/references/gold-salal.png`, `gold-maple.png`, `gold-flower.png`, and `gold-salmonberry.png` — first the 8 canopy, shrub, and forb species (`huckleberry`, `dogwood`, `alder`, `cedar`, `hemlock`, `bleedingheart`, `trillium`, `foamflower`), and *(added 2026-12-27 per owner request: "Let's get the remaining pnw species in")* the final 4 fern, fungus, and moss species (`ladyfern`, `deerfern`, `polypore`, `cushionmoss`), publishing each finished ready-to-use kit into `../thrum-assets`.
3. **Budget-proven multi-biome integration**: Prove the combined 21-species River Bend world (with all 13 upgraded `SPECIES` modules integrated) on Thrum Metal strictly within 64 MiB ASTC4x4 and 96 MiB mesh ceilings (64 MiB shared kit, 0 clipped pixels, `flow: true`), and confirm zero regressions on Cinder Reach.

### How work is judged
- **No synthetic shortcuts**: Flat `Math.sin` vector leaf silhouettes, X-crossed flower/berry billboards, pipe-stabbed wood forks, floating petioles/pedicels, or bare chopstick bases fail review.
- **Side-by-side macro parity**: Every species is judged from its deterministic 6-panel macro sheet (`v0`, `v1`, and raw atlas) opened beside the matching reference in `docs/references/`. Passing automated checks is necessary but never sufficient if the silhouette or close-up parts do not read as the real plant.
- **Engine & budget discipline**: Full worlds cook and render cleanly within target device budgets. Engine gaps belong in `docs/thrum-issues.md`, never worked around by weakening visual gates.
- **MIT provenance**: Every source scan and generated asset remains MIT-compatible and reproducible offline.

---

*Only the owner changes this vision. Prioritized upcoming milestones live in [ROADMAP.md](ROADMAP.md); active build modules and status live in [ARCHITECTURE.md](ARCHITECTURE.md) and [STATUS.md](STATUS.md); architectural contracts, extending guides, and temporary-run conventions live in [docs/development.md](../development.md), [docs/extending.md](../extending.md), and [docs/verification.md](../verification.md).*
