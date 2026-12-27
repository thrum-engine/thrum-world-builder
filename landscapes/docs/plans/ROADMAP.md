# Roadmap — Delivering the Vision for Thrum Environments

Prioritized milestones following the active Pacific Northwest AAA botanical library milestone ([ARCHITECTURE.md](ARCHITECTURE.md) / [STATUS.md](STATUS.md)). Each phase updates the corresponding skills, [docs/extending.md](../extending.md), and [AGENTS.md](../../AGENTS.md) pointers alongside the code so agents discover new capabilities immediately.

---

## Active Milestone (In Flight): PNW AAA Botanical Library & Dynamic Species Pipeline
- **Scope**: Complete the dynamic zero-hardcode per-species pipeline (`SPECIES-PIPELINE`), finish upgrading all 8 remaining PNW species to gold-reference macro parity, prove 21-species River Bend + Cinder Reach on Thrum Metal (`<= 64 MiB` ASTC4x4, `<= 96 MiB` mesh), and publish verified ready-to-use kits into `../thrum-assets`.
- **Gate**: `verify-species.mjs` + macro-sheet review per species, `npm test`, and golden-hour Thrum Metal stills (`0` clipped, `flow: true`).

---

## Phase 1: Declarative Spatial Building Blocks (`blueprint`, `paths`, `features`)
**Repo**: `thrum-environments`

**Implemented.** [The layout guide](../../factory/scripts/grove/README.md#block-out-paths-and-features) covers open paths and roads, wear and edge dressing, fords, pads, terraces, clearings, meadows, sightlines, boulder clusters, cliff ledges, parcels, plazas and the pre-build map. [Ponds and streams](../../factory/scripts/grove/README.md#cut-a-pond-and-a-side-channel) use the reach's shared water surface. The survey and delivered checks measure grades and water depths independently.

Give agents fast, composable spatial primitives to sketch and iterate on the bones of any map before populating millions of instances:
- **Open path & road networks (`paths`)**: Arbitrary branching footpaths, switchbacks, dirt roads, and creek crossings with automatic terrain shoulder grading, worn tread + feathered verge surface blending, trunk clearing, and stone/litter/undergrowth edge dressing.
- **Landform & clearing features (`features`)**: Declarative metres-based clearings, flat pads/terraces, meadows, ponds/streams, boulder clusters, cliff ledges, sightline corridors, and placeholder parcel/plaza footprints (cleanly extensible to future town/city layouts).
- **Fast blockout preview (`grove blueprint <world>`)**: ~2-second top-down annotated map (contours, drainage, paths, features, grades, sightlines) + JSON spatial summary.
- **Verification gates**: Deterministic unit tests for heightfield grading, shoulder blending, walkability grades, and trail clearance; golden blueprint PNG + JSON schema validation; zero regressions on River Bend and Cinder Reach (`npm test`).
- **Docs & skills**: Update `skills/build-game-world/SKILL.md`, `references/game.md`, and `docs/extending.md`.

---

## Phase 2: Universal Structure & Prop Embedding + Spline Dressers
**Repo**: `thrum-environments`

**Implemented for static opaque GLBs.** [Seat a game GLB](../../factory/scripts/grove/README.md#seat-a-game-glb) covers level pads and [stepped foundations](../../factory/scripts/grove/README.md#step-the-ground-beside-a-building), one optional entrance, collision, edge growth, slope-dependent talus, contact checks and delivery to Thrum, Godot and portable glTF. [Path fixtures](../../factory/scripts/grove/README.md#dress-a-path-with-posts-and-rails) add upright signs, posts and fitted rails with gates on named paths or independent polylines. [Stepped masonry](../../factory/scripts/grove/README.md#fit-a-stepped-masonry-wall) follows sloped banks in whole courses. [Boardwalks and stairs](../../factory/scripts/grove/README.md#cross-water-with-a-boardwalk-and-stairs) fit boards, timbers and guards to the game's route and levels. [The two-biome study](../verification.md#walk-across-a-side-channel) tests the crossings in Thrum and Godot. [Lantern lines](../../factory/scripts/grove/README.md#light-a-trail) fit GLB point sources to the game geometry. [The dusk comparison](../verification.md#check-a-lantern-line) tests for light on the path. Game-authored materials keep their tangent normals, occlusion, metallic roughness and emission. [The material tests](../../factory/scripts/grove/prop-material.test.mjs) cover local kits, portable tiles and host delivery. Stacked navigation remains outside this support.

Make any game-provided GLB (cabin, bridge, ruin, camp, dock, lamppost, future town building) look grounded and lived-in on real sloped terrain:
- **Structure/prop embedder (`embed`)**: Grades level or stepped foundation pads with blended embankment/talus skirts, clears interior and entry-apron collisions, and grows edge-clinging collar flora (moss, ferns, tufts, pebbles, litter) right along foundations and abutments.
- **Spline dressers**: Terrain-following fences, stone walls, boardwalks, stairs, signposts, and lantern lines laid along any path or contour with grounded posts.
- **Verification gates**: Automated contact/grounding checks (`0` floating corners or ungrounded posts on steep slopes), collision clearance tests on doorways/crossings, and close-up Thrum Metal stills verifying foundation-to-soil transitions.
- **Docs & skills**: Update `skills/build-game-world/SKILL.md` and `docs/extending.md`.

---

## Phase 3: Zero-Fork Game-Local Extensions & Generalized Asset Studio
**Repo**: `thrum-environments` (with publishing hooks into `../thrum-assets`)

**Implemented.** [Game-owned biome and material recipes](../../factory/scripts/grove/README.md#share-a-biome-and-its-materials) supply defaults, per-world overrides and a botanical allowance. [Local species](../../factory/scripts/grove/README.md#grow-a-game-local-species) can extend a template, use a custom growth routine or bring their own pinned cutout atlas. `doctor` and `list` discover local files without executing species code. [Game GLBs](../../factory/scripts/grove/README.md#seat-a-game-glb) participate in measured device budgets. [The installed study](../verification.md#load-extensions-in-the-receiving-game) combines all four types.

[`grove craft` and `verify-asset.mjs`](../../factory/scripts/grove/README.md#inspect-an-asset-offline) inspect exported families, species, game props, named layers, leaf studies and bark. The [installed study](../verification.md#review-a-games-art) combines all six with a playable crossing. [Publishing](../extending.md#package-a-reviewed-asset) runs the same checks and requires approved inputs. Species, [stone and timber](../../factory/scripts/grove/README.md#take-a-rock-or-fallen-log) and [stock trail props](../../factory/scripts/grove/README.md#take-a-trail-prop) can use the shared geometry cache. Prop levels can be inspected and packaged together. Each embedded instance uses the GLB named by the game.

Extend `SPECIES-PIPELINE`'s dynamic discovery from built-in `factory/scripts/grove/species/` out to any host game directory:
- **Game-local plugins (`world/` extensions)**: Drop custom `world/species/*.mjs`, `world/biomes/*.json`, `world/materials/*.json`, or `world/props/*.glb` inside a game repo and have `grove` discover, budget (`planPalette`), verify, cache, and deliver them with zero edits to `thrum-environments`.
- **Generalized asset studio (`grove craft` + `verify-asset.mjs`)**: Unify procedural species, Nano Banana organ/material studies (`extractBotanicalSheet`, `prepareBarkStudy`), and imported Blender/Tripo prop meshes behind one deterministic verification gate (topology, bearing, LODs, 6-panel macro sheets, MIT provenance) and `publish-asset.mjs` into `../thrum-assets`.
- **Verification gates**: End-to-end test in a temporary game checkout adding a custom game-local species, biome, and prop GLB without touching `thrum-environments`, plus `verify-asset.mjs` + `npm test`.
- **Docs & skills**: Update `skills/build-asset-family/SKILL.md`, `skills/review-game-asset/SKILL.md`, `docs/extending.md`, and `AGENTS.md`.

---

## Phase 4: AI-First Discoverability & High-Level Spatial Editing
**Repo**: `thrum-environments`

[Discovery](../../factory/scripts/grove/README.md#discover-the-installed-contracts) is implemented. The [contract tests](../../factory/scripts/grove/describe.test.mjs) load each starter, trial and brief through the CLI schemas and test library hits, damage and an unfinished game module.

[Structured failures](../../factory/scripts/grove/README.md#handle-a-failed-command) now share an error contract across the installed and workspace CLIs. [Regression tests](../../factory/scripts/grove/problems.test.mjs) cover invalid inputs, route grades, deck and GLB contact, palette estimates and measured device limits.

[Spatial edits](../../factory/scripts/grove/README.md#edit-a-world-without-rewriting-its-survey) support carving, linking, embedding, canopy thinning, batch application and removal with a reviewed revision. [The editor tests](../../factory/scripts/grove/edit.test.mjs) cover conflicting writers, dry runs, choice preservation, cross-biome canopy selection and failure before commit. The layout study accepts `--edit` for a full installed run.

[Perspective previews](../../factory/scripts/grove/README.md#see-the-survey-from-the-ground) show the same camera before and after a draft edit. The blueprint includes fitted game geometry, surface coverage and visible placement IDs. [The installed study](../verification.md#compare-survey-views) checks that the original map and measurements survive the extra pass.

[Directed walks](../../factory/scripts/grove/README.md#check-a-directed-walk) retain each stop through smoothing. [Arrival tests](../../factory/scripts/grove/visit.test.mjs) cover overlapping stops, tight bends, circuits and unreachable legs. Thrum and Godot [map the measured route](../verification.md#check-every-requested-stop) with arrival offsets and a foot height profile. Browser comparisons check the foot against the fixed simulation tick even between displayed frames.

Remove tribal knowledge so a fresh agent can inspect capabilities and edit worlds accurately in one turn:
- **Self-describing introspection (`grove describe [command|schema|biomes|species|assets]`)**: Machine-readable JSON Schemas, minimal valid examples, live `../thrum-assets` catalogue hits, and detected local tools (`thrum-cook`, `blender`, `godot`, `nano-banana`).
- **Structured actionable errors**: Validation, grade, contact, and budget failures return `{code, path, actual, limit, suggestion}` JSON alongside exit codes.
- **High-level spatial edit verbs**: Declarative CLI operations (e.g., carve clearing, link path, place embedded structure, thin canopy) that write clean, diffable recipe files and preserve `keep`/`move`/`omit` edits.
- **Verification gates**: Schema round-trip tests validating every starter world and brief against `grove describe schema`, structured error contract tests, and `npm test`.
- **Docs & skills**: Update `skills/build-game-world/SKILL.md` and `AGENTS.md`.

---

## Phase 5: `thrum-assets` Forest Stamp Library & Contrasting Multi-Biome Templates
**Repos**: `thrum-environments` and `../thrum-assets`

**The contrasting starter worlds are implemented.** [Sundial Canyon](../../examples/starters/canyon) and [Kestrel Tarn](../../examples/starters/alpine) use game-owned terrain sections, biomes, trail layouts and level camp pads. [The installed study](../verification.md#compare-the-four-starters) checks both routes in Thrum and Godot and measures device costs including live ground cover. [The cache study](../verification.md#compare-published-kits-with-procedural-builds) compares fresh and cached species. [Stock trail kits](../extending.md#build-a-trail-prop-kit) include eight fixtures with three levels apiece. [The installed comparison](../verification.md#compare-a-trail-kit-with-an-offline-build) covers the wood grain, hardware and silhouette changes. [The extraction tests](../../factory/scripts/grove/prop-kit.test.mjs) compare cached and procedural files, including fitted lights and textures. [Ten rocks and six fallen logs](../../factory/scripts/grove/README.md#take-a-rock-or-fallen-log) have three packed levels each. [The study](../verification.md#compare-stone-and-fallen-timber) tests their shared maps, measurements and automatic fallback with game-local overrides. The canopy expansion and publication into `thrum-assets` remain separate work.

Scale reusable ready-to-use assets and prove generalizability beyond River Bend and Cinder Reach:
- **Forest-stamping variant packs (`../thrum-assets`)**: Expand canopy trees (`fir`, `cedar`, `hemlock`, `alder`, `maple`) to 6–10 diverse stamp variations each (paired with `in-situ.mjs` for unique hero foreground trees), plus ready-to-use rock, log, and trail-prop kits — all quantized glTF 2.0 + shared lossless PBR textures + `manifest.json` + `preview.png`.
- **2nd & 3rd contrasting biome starter templates (`thrum-environments`)**: Add contrasting biome templates (e.g., arid canyon and alpine meadow with embedded trails and camp pads) built purely from declarative biome specs, layout blueprints, and game-local extension hooks.
- **Verification gates**: `publish-asset.mjs` + `loadPrebuiltSpecies` cache-hit and procedural-fallback tests across every published species, plus Thrum Metal stills and device budget checks (`<= 64 MiB` ASTC4x4, `<= 96 MiB` mesh) on every starter template.

---

## Parked Future Scope (Not in Active Execution)
- **Cities, towns, and architectural asset pipelines**: Street-grid/parcel generators, procedural building facades, roofs, interiors, and urban prop asset packs in `../thrum-assets`. Kept explicitly parked while Phases 1–5 solidify the spatial layout, pad/street embedding, and zero-fork plugin foundations that towns and cities will build upon.
