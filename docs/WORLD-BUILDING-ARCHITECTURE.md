# Unified World-Building & Asset Architecture

This document is the authoritative cross-stack architecture and phased build plan uniting landscapes and physical erosion, sloped cities and enterable buildings, humans and non-human races with modular wardrobe/hair/makeup/equipment, animals and monsters, retargeted animations and speech, drivable vehicles and boats, and jointed machines across `thrum-studio`:

- [`world-builder/`](../) — offline build-time authoring suite, Reference Studio (`:5210`), Sculpt Inspector (`:5173`), asset builders, geomorphology/erosion kernel, urban/parcel solver, dressing/population compilers, and project-local `thrum-world` MCP
- [`assets/`](../../assets/) — verified, drop-in MIT/CC0 kit catalogue (`index.json` + per-kit `manifest.json` v2)
- [`engine/`](../../engine/) — thin native-first Rust 2D/3D engine, public `thrum` Game SDK, `thrum view`, `thrum tools` (`F1`), and `thrum mcp`
- [`projects/showcases/`](../../projects/showcases/) — public-SDK proving ground worlds and visual batteries

This architecture builds directly on the existing working tree — including `craft/thrum_pipeline/playground/` (`1. Casting`, `1b. In-Place Candidate Workbench` with `POST /candidates/:id/peel`, `2. Looks`, `3. Turnaround Review`, `reference_audit.py`, and [`craft/docs/ux-map.md`](../craft/docs/ux-map.md)) and the asset-agnostic Stage-0 quad-mesh multires sculpt backbone in [`craft/thrum_pipeline/sculpt/universal_sculpt.py`](../craft/thrum_pipeline/sculpt/universal_sculpt.py) and [`sparse_multires.py`](../craft/thrum_pipeline/sculpt/sparse_multires.py). Active resume handoffs live in [`ROADMAP.md`](ROADMAP.md).

---

## 1. Purpose & Core Design Laws

1. **Zero embedded LLMs in tools or UIs.**
   No local web app, CLI, or solver calls an LLM API. All intelligence lives in the human and the coding harness (Claude Code, Codex, Antigravity), guided by `.agents/skills/`. Local apps (`:5210` Reference Studio, `:5173` `sculpt.html`, `thrum view`, `thrum tools` `F1`) are 100% deterministic, non-intelligent instruments operating over plain files on disk.

2. **Sharp human-versus-agent split.**
   - **Human surfaces (minimal, taste-first):**
     - **Reference Studio (`:5210`)** for fast direct rolling against image models (100+ drafts with zero chat-LLM latency), dropping external Midjourney/sketch/photo imports, peeling dressed concepts down to bare construction states, `Tab` blink-comparing drift, and locking multi-view reference folders (`workspace/refs/<id>/`).
     - **`thrum view` & `:5173` `sculpt.html`** (plus optional Blender `.blend` masters) for inspecting bare clay, error heatmaps, PBR lighting across times of day, clips, cloth swing, and joint limits.
     - **Live `thrum run` + `thrum tools` (`F1`)** for playing the real world, pointing at anything with `pixel`, dropping `F2` tick markers, tuning sliders (`Keep`), and steering changes in conversation. No monolithic Unreal/Unity-style human 3D gizmo/terrain-brush level-editor GUI bloat.
   - **Agent arsenal (deep headless engineering):**
     - Geomorphology and physical erosion, semantic terrain queries (`seek`, `field`, `why`), sloped road/street/stair-lane/bridge routing, cut-and-fill earthworks, irregular polygon parcel subdivision, multi-style building compilation, relational and physics-settled asset laying, ecosystem/cast population, and automated visual/physical/budget verification are headless CLIs, libraries, and MCP tools designed specifically for coding agents.

3. **Public `thrum` Game SDK only, zero runtime lock-in.**
   Retire `landscapes/factory/scripts/grove/thrum-game/Cargo.in` (`grove-thrum-probe` private engine-crate harness). Every world compiles strictly to public `thrum` SDK primitives and standard glTF 2.0 + companion files. Shipped games never depend on Node, Python, `bpy`, FastAPI, or generative APIs, and every automated check/replay runs with `THRUM_OFFLINE=1`.

4. **Editable masters & cache-first verified kits.**
   Every authored asset retains a layered `.blend` master, exports a portable `.glb` baseline plus Thrum companion metadata, clears automated verification gates, and promotes reusable MIT/CC0 kits into `assets/` (`thrum-assets`). Shared rules in [`CONTRACTS.md`](CONTRACTS.md) (metres, `+Y` up glTF 2.0, OpenGL `+Y` normals, `[0,1]²` runtime UVs, holdout guards) apply across every kit family.

---

## 2. Architecture Overview

```mermaid
flowchart TB
    subgraph Human["Human (Minimal, Taste-First Surfaces)"]
        REF["Reference Studio (:5210)<br/>Direct batch rolls · Midjourney drop<br/>· dressed->bare peel · Tab blink-compare"]
        VIEW["thrum view & :5173 sculpt.html<br/>Clay · error heatmaps · relighting · clips"]
        LIVE["thrum run + thrum tools (F1)<br/>Play · pixel pick · F2 markers · Keep"]
    end

    subgraph Disk["Shared Plain Files on Disk"]
        REFS["workspace/refs/&lt;id&gt;/<br/>Locked state PNGs + manifest.json"]
        KITS["assets/ & game/world/kits/<br/>manifest.json v2 · .blend · .glb · companions"]
        WORLD["projects/&lt;game&gt;/world/&lt;map&gt;/<br/>terrain · city · edits.json · population.json"]
    end

    subgraph Harness["Coding Harness (Claude Code / Codex / Antigravity)"]
        AGENT["Zero embedded LLMs in tools<br/>Reads .agents/skills/ · calls thrum-world & thrum MCP"]
        ENG["Headless World & Asset Builders<br/>Erosion kernel · Urban/parcel solver · bpy/sculpt<br/>· Loadouts/motions · physics settle · gates"]
    end

    REF <--> REFS
    REFS <--> AGENT
    AGENT --> ENG
    ENG --> KITS
    KITS --> WORLD
    AGENT <--> WORLD
    WORLD -->|"Compile to public thrum SDK"| LIVE
    LIVE -.->|"pixel logical ID / F2 / Keep"| AGENT
    KITS --> VIEW
```

---

## 3. Universal Asset Kit Contract (`manifest.json` & `index.json` v2)

Expand [`assets/index.json`](../../assets/index.json) (currently botanical `species` only) and `world-builder/contracts/` to one unified **Manifest v2** schema shared between global `assets/` and game-local `projects/<game>/world/kits/`. Every kit carries:
- `kind`, `id`, `version`, `license` (`MIT`/`CC0` for `assets/`), provenance receipts, and SHA-256 checksums for every file
- `fingerprint` for cache-first resolution with deterministic offline fallback
- `preview.png` deterministic 6-panel visual inspection sheet
- `budgets` (triangle counts, vertex counts, mesh/texture bytes across LODs)
- `rig_family` / `socket` / `surface` / `footprint` semantic metadata specific to its category

### The Six Universal Kit Categories

| Kit `kind` | Editable Master | Runtime Payload | Semantic Metadata in `manifest.json` |
| --- | --- | --- | --- |
| `flora` & `prop` | Procedural recipe / `.blend` | Multi-variant LOD 0–2 `.gltf`/`.glb` + shared lossless PBR textures | Biome, layer, trunk/footprint radius, `_WIND` profile, LOD switch ranges; `spline-kit` span, max grade, clearance (walls, fences, rails, boardwalks, stairs, lantern lines) |
| `soil` & `material` | High-res delit source | `1024²`+ sRGB Color, OpenGL `+Y` Normal, ORM, Height | Physical repeat size (`m`), acoustic/grip tags (`grass`, `mud`, `gravel`, `rock`, `wood`, `metal`, `snow`) |
| `building` | Layered `.blend` | Exterior / Furnished / Far `.glb`s + Thrum `.level.glb` + detached hinged `Door3d` leaf `.glb`s (`craft/thrum_pipeline/asset/engine.py`) | Lot polygon footprint, entrance apron pose, max foundation skirt depth, hinge sweeps, room marks, punctual lights, architectural style tags |
| `being` *(+ `overlay`, `groom`, `wardrobe`, `equipment` sub-types)* | Watertight base `.blend` (`Armature → Multires`) + independent modular kit masters | Unified `*.character.glb` + `.figure.ron` + modular companion `.glb`/`.cloth.ron` | `rig_family` (`gnm_v4_89`, `quadruped_*`, custom), proportions/PCA dims, `68` OpenXR/FACS shapes, bone `Socket`s, layer/drape/physics fields |
| `motion` | Retargetable `.blend` / clip source | Skeleton-only `.glb` clip packs + morph speech tracks | Compatible `rig_family`, gaits (`pace` m/s, `< 10 mm` foot-slide proof), stances, upper-body actions, prop-grip sockets, `figure.say()` lip/jaw/tongue morph clips |
| `vehicle` & `mechanism` | Part-separated `.blend` | Hollow `Collider3d::compound` hull/chassis + detached wheels/doors/links `.glb`s + `vehicle.json` or `.mechanism.ron` | Measured `track`, `wheelbase`, `wheel_radius`, suspension travel, draft/freeboard, `SEAT_DRIVER`/`SEAT_PASSENGER_*`, walkable `Rider` deck colliders, or declarative joint/motor/spring/stop/`breaks_at` graph |

---

## 4. The 5-Layer Composable Character & Creature Stack (`being` Kits)

Every living entity — human, non-human humanoid race, animal, or monster — follows one modular architecture so outfits, hair, makeup, pelts, gear, and animations stay reusable and the body underneath stays continuous (preserving limb collision cones for `thrum-deformables`):

```mermaid
flowchart TB
    L4["Layer 4 · equipment — Interactive rigid/articulated prefabs on named bone Sockets<br/>Weapons · Shields · Bows · Firearms (Spot3d) · Tools · Torches (Light3d) · Glasses · Helmets · Packs · Saddles"]
    L3["Layer 3 · wardrobe — Skinned + layered cloth kits & outfit presets<br/>Tight base (L1) · Mid/shirts (L2) · Outer coats/cloaks/skirts/armor/barding (L3)"]
    L2["Layer 2 · groom — Canonical barycentric UV-bound hair, brows, lashes, beards, manes, fur, feathers<br/>Fabric::HAIR / VRMC_springBone physics + headgear crown_crush masks"]
    L1["Layer 1 · overlay — Non-destructive canonical-UV RGBA / Roughness / Metallic / Micro-Normal layers<br/>Makeup · Warpaint · Tattoos · Scars · Freckles · Animal pelt markings · Dynamic dirt/wetness/wounds"]
    L0["Layer 0 · Naked Base being — Watertight continuous body, eyes, oral anatomy, deform rig, delit PBR<br/>Humans (GNM Body v4 89-joint) · Non-human humanoids (proportion morphs + grafts) · Animals & Monsters"]

    L4 --> L3 --> L2 --> L1 --> L0
```

- **Layer 0 — Naked Base `being`:**
  - *Humans:* `GNM Body v4` pure-quad watertight skin + `89` 1-segment deform joints (`88` GNM + rigid TMJ `jaw`), eyes/corneas, teeth/gums/tongue, `352` identity PCA dims, `165` FACS expressions (aligned with [`gnm_schema.json`](../contracts/gnm_schema.json)).
  - *Non-human humanoid races (elves, dwarves, orcs, beastfolk, cyborgs, humanoid aliens):* Keep the canonical humanoid deform core so all humanoid `Figure` gaits, `look_at`, `aim_at`, hand sockets, and seats transfer unchanged. Unlock extreme skeletal proportion morphs (e.g., `0.9 m`–`3.2 m`) plus grafted appendage sockets (`tail_01..N`, `wing_l/r`, `ear_l/r`, `horns`, `mandibles`, secondary arms, digitigrade hock legs).
  - *Animals & monsters:* Combine taxonomic pure-quad base cages + canonical skeletons (`quadruped_carnivore`, `quadruped_ungulate`, `ursid`, `avian`, `piscine`, `multi_leg`) for instant motion reuse with a **composable `bpy` anatomical blockout → symmetric quad-remesh → `universal_sculpt.py` / `sparse_multires.py`** path for novel monsters (wyverns, six-armed beasts, bosses). Declare locomotion mode (`legged`, `serpentine`, `aerial`, `aquatic`) and gameplay sockets (`MOUNT_SADDLE`, `ATTACK_JAW`, `CLAW_L`, `TAIL_TIP`, per-limb `LimbRecord` hurtboxes).
- **Layer 1 — `overlay` Kits:** Independent canonical-UV layers for cosmetics, identity marks, animal coat/pelt variations (turning one wolf sculpt into a varied pack), and dynamic gameplay overlays (sweat, mud, frost, soot, wounds).
- **Layer 2 — `groom` Kits:** Bound via canonical scalp/body barycentric UV tables (never brittle vertex indices) so grooms transfer across builds and jaw/brow deformation. Includes `.cloth.ron` dynamics for long locks/tails/manes/plumes and `crown_crush` masks for hats/helmets.
- **Layer 3 — `wardrobe` Kits:** Individual pieces plus Outfit Presets. Cross-body cage-warp + offline rest-drape fitting adapts garments to varied builds and non-human proportions. Generates non-destructive hidden-skin visibility masks (keeping limb collision geometry intact) and `.cloth.ron` multi-layer fields (`layer_index` `1..3`, `thickness_mm`, `_hold` weights, `Fabric`).
- **Layer 4 — `equipment` Kits:** Real game prefabs attached to bone `Socket`s (`RIGHT_HAND`, `LEFT_HAND`, `HEAD`, `NOSE_BRIDGE`, `EAR_L/R`, `BACK`, `BELT_L/R`, `CHEST`, `MOUNT_SADDLE`, `JAW`), carrying `keep_local` socket offsets, grip stances (`CARRY`, `AIM`), and dropped `Body3d` collider/mass metadata.
- **Dual Runtime Delivery from One Loadout JSON:**
  - *Live Modular Mode (player characters, RPG parties, inventory swaps):* Socket-attached `equipment` + public-SDK runtime skinned binding (`entities.wear()`) to swap outfits, grooms, armor, and overlays live with zero re-cooking.
  - *Pre-Baked Assembly Mode (townsfolk, enemies, large crowds):* World Compiler merges occluded skin removal, flattens `overlays`, combines `grooms` + `wardrobe` into one multi-LOD `.character.glb` + `.cloth.ron` + `.figure.ron`, and spawns `equipment` on sockets for maximum instancing/batch speed.

---

## 5. Non-Intelligent Reference Studio (`:5210` Evolution)

Build directly on the existing FastAPI + vanilla JS studio in [`craft/thrum_pipeline/playground/`](../craft/thrum_pipeline/playground/) (documented in [`craft/docs/ux-map.md`](../craft/docs/ux-map.md)). Preserve the existing working flows (`Casting`, `In-Place Candidate Workbench` with `Dressed | Studio Grey | Bare Anatomy | Bald Sculpt Ref` via `POST /candidates/:id/peel`, key angle checks, high-res confirm/master, auto Face Crop `<Picture 2>`, `Looks`, `Turnaround Review`, `reference_audit.py`, and RunPod `stopAt` leases). Keep zero LLMs inside `:5210`.

### Generalizations Needed
1. **Multi-Archetype Slot Presets (static JSON templates, not AI):**
   - `Being`: `Dressed Hero` → `Clean Bald Head` / `Studio Grey` / `Bare Anatomy` → `10-View Turnaround` + `Macro Skin/Iris Swatches`. Split `sculpt_slots` (hairless) from `lookbook_slots` (clothed) so both sets persist without overwriting.
   - `Wardrobe / Equipment`: `On-Wearer / Hero` → `Isolated Ghost-Mannequin / Uncropped Item` → `4–8 View Turnaround`.
   - `Creature / Monster`: `Hero Action/Mood` → `Neutral Spread-Stance` (wings/limbs unfolded clear of torso) + `Open Maw` → `10-View + Top/Belly Turnaround` + `Macro Scale/Hide/Membrane Swatches`.
   - `Plant / Species`: `In-Situ Biome Hero` → `Isolated Delit Specimen` → `Bare Branching Skeleton` + `Macro Organ Plates (Bark, Leaf Top/Bottom, 3D Flower/Fruit/Spore)`.
   - `Building`: `Hero Concept` → `Rectified Frontage & Obliques` + `Interior Room` + `Close Surface/Stock Panels`.
   - `Vehicle / Machine`: `Hero 3/4` → `6-View Closed Orthographic Blueprint` → `Open/Actuated Interior & Isolated Sub-Parts (Wheel, Door, Turret)`.
   - `World / District Moodboard`: Biome, geological, and street-style plates.
2. **External Intake & Messy-Reference Prep Tools:**
   - Drag-and-drop Midjourney renders, phone sketches, or photos into *any* state slot or the Reference Tray.
   - Client-side crop/pad/aspect-ratio framing with an optional physical metre ruler overlay (`1.80 m` human silhouette reference).
   - Reference role tagging (`Identity`, `Build`, `Outfit`, `Material`, `Pose Guide`) driving deterministic `<Picture N>` / `Image N` bindings.
   - Canvas brush mask for in-place region re-rolls (fixing hands, hilts, wheels without discarding a good roll) plus deterministic image-to-image `Delight / Studio-ize` and `Uncrop` templates.
3. **Deterministic Model Craft Lenses & Darkroom Eyeballing:**
   - `(Provider × Style × Slot)` template/parameter presets — e.g. `MiniMax H3 · Studio Photoreal` sets `SamplerLCM`, `CFG = 1.0`, `6 steps`, `16–48 MP → 0.5× Lanczos`, `85 mm f/8` / `105 mm f/5.6`, symmetrical wrap-around off-camera diffuse light, and per-view seed offsets; switching providers adapts syntax without overwriting user subject text.
   - Surface existing regex checks (`_H3_POISON_RE`, negative clauses in positive prompt, directional-shadow terms) as non-blocking inline chips alongside a `Raw Prompt` toggle.
   - Landmark/pupil-aligned `Tab` rapid-blink and onion-skin loupe (click two anchor points once to spot jawline/shoulder/proportion drift between dressed and peeled layers), quiet per-card provenance/licence badges (`Nano Banana`, `OpenAI`, `Qwen-Image`, `MiniMax H3 R&D`, `User Upload`), and universal export to `workspace/refs/<id>/manifest.json` gated by generalized `reference_audit.py`.

---

## 6. Agent-Native Headless World-Engineering Suite (`world-builder` → Public `thrum` SDK)

### A. Geomorphology & Physical Erosion Kernel (Rust/`wgpu` CLI & Library)
Replace plain noise and 1D cross-sections (`transects.mjs`) with a fast, deterministic geomorphology engine targeting `< 2 s` for `2048²`–`4096²` eroded landscapes:
- **Authorable macro inputs:** Ridge/valley/coastline splines, fault scarps, basins/lakes, real-world DEM heightmap imports, and 3D dipping rock strata hardness layers (carving real stepped cliffs, ledges, and waterfalls).
- **Physical simulation passes:** Hydraulic stream-power & shallow-water erosion, dendritic drainage routing, sediment transport & alluvial fan/delta deposition, thermal weathering & talus/scree slumping at angle of repose, plus glacial (U-shaped valleys/tarns), coastal (wave-cut cliffs/beaches), and aeolian (dunes) modes.
- **Physical outputs & semantic agent queries:** Emits `16-bit .height.png` plus `flow`, `wetness`, `sediment_depth`, `talus`, `bedrock_exposure`, `slope`, and `insolation` field maps — feeding Thrum `Soil` `.map.png` splatmaps, exact `Water::lake` / `Water::river_from` beds, rockfall scree, and flora/fauna suitability. Exposes agent queries (`field`, `why`, `seek` — e.g., locating sheltered low-grade harbour or camp benches without guessing raw coordinates).

### B. Terrain-Adaptive City, Road & Settlement Solver
Replace flat `42 m` square grids (`craft/docs/quarters.md`) with a sloped-terrain urban and settlement compiler supporting everything from a wilderness logging camp to a terraced harbour city:
- **Multi-modal transport network:** Foot trails, vehicle roads (enforcing `<= 1:8` grade and vertical crest/dip curves `>= v²/17` per [`engine/book/cars.md`](../../engine/book/cars.md)), automatic stepped pedestrian **stair-lanes** on steep grades, bridges/viaducts, waterfront quays, and plazas.
- **Coupled earthworks:** Roadbeds, pavements/kerbs, embankments, stepped masonry retaining walls, and flat/terraced building pads baked directly back into the terrain so zero buildings float.
- **District zoning & irregular polygon parcels:** Subdivide curved and angled blocks into irregular and corner lots with courtyards, service alleys, stable logical addresses (`N02/M03`), and a connected pavement navigation graph.
- **Pluggable multi-style architectural grammar:** Expand beyond English shop houses to timber-and-stone villages, coastal docks/warehouses, masonry keeps/towns, and modern/sci-fi compounds. Compile full walkable multi-floor interiors, stairs, and hinged `Door3d` leaves for `enterable: true` addresses, and batch surrounding lots into instanced exterior shells + window parallax + `meshopt` far-skyline stand-ins (`Place` streaming per [`engine/docs/plans/next/worlds.md`](../../engine/docs/plans/next/worlds.md)).

### C. Relational & Physics-Settled Asset Laying + Living Population
- **Erosion-field ecological scatter:** Canopy, shade/moisture understory, shoreline driftwood, talus scree, and wildlife habitat zones derived directly from the physical field maps.
- **Relational urban & interior dressing:** High-level verbs (`along street:N02 kerb`, `around lot:N02/M03 apron`, `furnish room:N02/M03/shop as bakery`) checked automatically against `>= 1.2 m` navmesh clearance corridors.
- **Headless rigid-body `settle` pass:** Steps offline gravity and collision so rockfalls, logjams, cargo crates, and tabletop props rest cleanly with zero floating or interpenetration before baking into `edits.json` / `.level.glb`.
- **Gap-aware `population.json` orchestrator:** Inventories required kits (pulling hits from `assets/`, listing missing bespoke kits to queue in `:5210` / subagents), synthesizes parametric crowds/herds (`GNM` 352-PCA + overlays + grooms + wardrobe + equipment + motions), and binds NPCs, wildlife, vehicles, boats, and machines to semantic world markers (`shop_counter`, `anvil`, `patrol`, `road_lane`, `mooring`, `grazing_meadow`, `cliff_roost`) across `Walker3d`, `Senses3d`, `Car`, `Boat`, and `Place` wake/sleep folding.
- **Non-destructive `world/<map>/edits.json`:** Every parcel, building, hero tree, prop cluster, and NPC carries a stable logical ID (`keep`, `move`, `replace`, `omit`, `thin`). Re-running erosion, road grading, or ecology never destroys pinned human or agent edits.

### D. Unified CLI, Project-Local `thrum-world` MCP & Skills
- Add a project-local **`thrum-world` MCP server** in `.mcp.json` and `.codex/config.toml` beside `thrum` (`./ws mcp`) exposing uniform `--json` verbs: `describe`, `asset`, `terrain`, `city`, `lay`, `populate`, `check`, and `deliver`, with Draft-7 schemas and structured actionable refusals (`{code, id, at, actual, limit, suggestion}`).
- **Built-in "Agent Eyes":** Every world/city build emits an annotated contour/parcel/conflict `blueprint.png` + `thrum map`, paired with automated offscreen ground-eye camera-scout sheets (`thrum mcp` / `thrum shot`) and walker + vehicle `thrum playtest --explore`.
- **New specialist skills in `world-builder/skills/`** (synced via `./ws sync-skills`): `build-wardrobe-equipment`, `build-creature`, `build-vehicle-mechanism`, and `build-city-and-world`.

---

## 7. Targeted `engine/` Public-SDK Slices

| Area | Source Spec | What Lands in `engine/` |
| --- | --- | --- |
| Large streamed worlds | [`engine/docs/plans/next/worlds.md`](../../engine/docs/plans/next/worlds.md) | `Terrain::image`, `Road`, `flatten`/`dig`/`open`, streamed waking/folding `Place`s, `thrum map` |
| Characters & faces | [`engine/docs/plans/next/faces.md`](../../engine/docs/plans/next/faces.md) (`TER-001`–`TER-007`) | Unified multi-mesh + shape-key `.character.glb` cooking, GPU vertex-gathered morph deltas, joint-angle pose correctives, clearcoat eyes, subsurface skin, dithered hair, `thrum view --cameras` |
| Layered cloth & modular wear | [`engine/docs/plans/next/cloth.md`](../../engine/docs/plans/next/cloth.md) Slices 2 & 10 | Multi-layer garment stacking (`layer_index`, `thickness_mm`), joint chains, `.cloth.ron`, `_hold`, plus runtime modular skinned binding (`entities.wear()`) |
| Non-human `Figure`s | Extends `thrum-cook/src/figure.rs` & `thrum-animation` | `4+` bone digitigrade & `N`-legged gaits, ground-normal pitch/roll alignment for quadrupeds/long creatures, secondary bone-chain inertia, aerial/aquatic/serpentine mover helpers |
| Vehicles & mechanisms | Extends [`engine/book/cars.md`](../../engine/book/cars.md), [`joints.md`](../../engine/book/joints.md), [`next/joints.md`](../../engine/docs/plans/next/joints.md) | 2-wheel & multi-axle rigs, physical buoyant `Boat` (`ride_waves` + thrust), `Hover`, `Rider` decks, declarative `.mechanism.ron` multi-body joint prefab spawning |
| Materials & live IDs | `shade3d` & `thrum-link` / `thrum tools` | Transparent glass, car-paint/chitin clearcoat (`KHR_materials_clearcoat`), world-recipe logical IDs (`lot:N02/M03`, `tree:...`) surfaced directly in `pixel` picking inside `thrum tools` (`F1`) |

---

## 8. Phased Execution Order & Verification Gates

Every phase ships vertical slices proved inside `projects/showcases/` without leaving any submodule broken:

1. **Phase 1 — Universal Kit Contract v2 & Public-SDK World Compiler**
   - Define `manifest.json` v2 and `index.json` v2 JSON schemas in `world-builder/contracts/`.
   - Publish existing verified rock/log/trail-prop kits plus 1–2 verified buildings into `assets/` (`gltf-validator` 0 errors/0 warnings, SHA-256 digests, 6-panel `preview.png`, Git LFS).
   - Build the public-SDK World Compiler targeting `projects/showcases/` and retire `grove`'s private-crate `thrum-game/Cargo.in` harness.
   - *Gate:* `npm --prefix world-builder/landscapes test`, `git -C assets lfs ls-files`, and `thrum check --cook` + offscreen capture in `projects/showcases/`.

2. **Phase 2 — Physical Erosion Kernel & Terrain-Adaptive City/Parcel Solver**
   - Build the Rust/`wgpu` geomorphology & hydraulic/thermal/alluvial/glacial/coastal erosion CLI (`< 2 s` at `2048²`) emitting `.height.png`, physical field maps, and semantic `field`/`why`/`seek` queries.
   - Build the sloped road/switchback/stair-lane/bridge/earthwork and irregular polygon parcel solver, multi-style architectural exterior + selective interior compiler, relational + rigid-body `settle` dressing, `edits.json` ID round-trip, and `pixel` logical ID exposure in `engine/`.
   - *Gate:* Validated heightmaps/field maps, annotated `blueprint.png`, zero floating foundations or blocked doors/vehicle crests, `npm --prefix world-builder/landscapes test`, and `engine/dev check`.

3. **Phase 3 — Multi-Archetype Reference Studio (`:5210`) & Modular Beings/Loadouts/Motions**
   - Generalize `playground` (`:5210`) and `reference_audit.py` across all archetype slot presets (`sculpt_slots` vs `lookbook_slots`), Midjourney/external drag-and-drop intake, crop/pad/metre-ruler framing, mask brush re-rolls, deterministic Craft Lenses + regex linter + `Raw Prompt`, and `Tab` blink-compare loupe.
   - Connect Stage 5 / locked `workspace/refs/<id>/` to `GNM Body v4` full-body sculpt (`universal_sculpt.py` / `sparse_multires.py`) → `.character.glb` + `.figure.ron`.
   - Land `faces.md`, `cloth.md` Slices 2 & 10, and runtime `entities.wear()` in `engine/`.
   - Build 5-layer modular loadouts (`overlay`, `groom`, `wardrobe`, `equipment`) and `gnm_v4_89` motion retargeting + `figure.say()` speech clips.
   - *Gate:* `npm --prefix world-builder/craft test`, `THRUM_OFFLINE=1` full Python unit suite, `thrum figure` foot-slide `< 10 mm`, and `engine/dev check` + `gpu-tests --changed`.

4. **Phase 4 — Non-Human Races, Creatures, Vehicles & Jointed Mechanisms**
   - Add humanoid proportion morphs + grafted appendage sockets (`tail`, `wing`, `horns`, `ear`, extra arms, digitigrade).
   - Add taxonomic animal rigs + composable `bpy` monster blockout → quad-remesh → `universal_sculpt.py`, paired with non-human `Figure` engine slices (digitigrade/`N`-leg, slope pitch/roll, aerial/aquatic/serpentine).
   - Build part-separated `vehicle` and `mechanism` pipelines + declarative `.mechanism.ron` prefab loader + headless 5-second drive/float/actuation gates (suspension clearance, torque `>= 1.5 × gravity_torque`, zero self-jamming, clean sleep at rest).
   - *Gate:* Automated headless `thrum` physics/figure/vehicle/mechanism probes passing with `THRUM_OFFLINE=1` plus multi-angle visual proof sheets.

5. **Phase 5 — `thrum-world` MCP, Skills & Flagship Living Valley-and-Town Showcase**
   - Register project-local `thrum-world` MCP in `.mcp.json` / `.codex/config.toml` and author/sync the 4 new specialist skills (`build-wardrobe-equipment`, `build-creature`, `build-vehicle-mechanism`, `build-city-and-world`).
   - Build and verify one flagship playable showcase in `projects/showcases/`: an eroded valley, river, and coast feeding a sloped multi-style harbour/hill town with enterable shops, flora, wildlife/monsters, drivable vehicles and boats, working jointed machines, and a scheduled living cast.
   - *Gate:* `thrum check --cook`, walker + vehicle `thrum playtest --explore` with zero reachability traps, Mac Metal (`>= 60 FPS`) and Chrome WebGPU visual batteries within memory budgets, and updated `ROADMAP.md` entries across `world-builder/` and `engine/`.

---

## 9. Guardrails & Non-Goals

- **No edits to any `VISION.md`** (owner-only across every repository).
- **Zero global host pollution:** All skills, MCP servers, and settings stay project-local under `thrum-studio/`.
- **Sealed holdouts:** Never inspect, fit, or tune on `sanaa`, `lev`, `holdout_unseen_a`, or `holdout_unseen_b`.
- **Offline determinism:** Automated verification and replays always run with `THRUM_OFFLINE=1`; never trigger paid external image APIs or RunPod GPU pods unattended.
- **No unrequested foreground windows:** Use `thrum mcp` (`offscreen`), `thrum shot`, or `engine/scripts/background_launch.py`.
- **No monorepo collapse:** Changes land inside their owning submodule (`world-builder/`, `assets/`, `engine/`) and `thrum-studio` pointers advance only intentionally via `./ws pin`.
