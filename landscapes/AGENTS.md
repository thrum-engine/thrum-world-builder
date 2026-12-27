# Thrum Environments (`thrum-world-builder/landscapes`)

Read the unified [World Builder vision](../VISION.md) and [landscapes vision](docs/plans/VISION.md) first. The developer directs the experience. Let their game own the map, intentional edits and budgets. Improve the reusable generator, then judge the change in more than one biome.

## Core pointers

- **Movement** · [Check a directed walk](factory/scripts/grove/README.md#check-a-directed-walk) through the game's stops at both speeds. The [starter study](docs/verification.md#compare-the-four-starters) accepts `--visits`.

- **Stone and fallen timber** · Use [`stamp`](factory/scripts/grove/README.md#take-a-rock-or-fallen-log) to extract a stock kit or one variant. Compare [fresh and cached results](docs/verification.md#compare-stone-and-fallen-timber) including the end views of logs.

- **Landscapes**. [Cross sections](factory/scripts/grove/README.md#shape-a-valley-from-cross-sections) support dry channels and wet banks. [Local biome defaults](factory/scripts/grove/README.md#share-a-biome-and-its-materials) include optional treeless palettes and material tint.

- **Spatial layout**: [Block out paths and features](factory/scripts/grove/README.md#block-out-paths-and-features) · Run `blueprint <world>` before growing assets and `check` on the finished terrain.
- **Game meshes**: [Seat a game GLB](factory/scripts/grove/README.md#seat-a-game-glb) · Use `embed <world>` to test the base and doorway before building. Walk through the opening and inspect the downhill corners after delivery.
- **Stepped pads** · [Grade shelves beside a building](factory/scripts/grove/README.md#step-the-ground-beside-a-building). Compare the measured flat area in the blueprint and the delivered ground.
- **Stock props**. [Inspect or install a fixture](factory/scripts/grove/README.md#take-a-trail-prop) with `prop`. Compare the [library and procedural builds](factory/scripts/grove/prop-kit.test.mjs) and inspect [each detail change](factory/scripts/grove/README.md#compare-prop-levels) before releasing a kit.
- **Lanterns**. [Fit point lights](factory/scripts/grove/README.md#light-a-trail) to the mesh and [compare the same dusk views](docs/verification.md#check-a-lantern-line) with `--lamps`. Inspect the luminous material and the light cast on the path separately.
- **Path fixtures** · [Posts, signs and rails](factory/scripts/grove/README.md#dress-a-path-with-posts-and-rails) · [Stepped walls](factory/scripts/grove/README.md#fit-a-stepped-masonry-wall). Walk through the gaps and inspect both sides of each turn. Repeat the [layout study](docs/verification.md#repeat-the-layout-study) with `--lines` or `--walls`.
- **Vision & roadmap**: [Vision](docs/plans/VISION.md) · [Roadmap](docs/plans/ROADMAP.md) · [Development map](docs/development.md) · [Verification notes](docs/verification.md)
- **Starter games**: [World selection and trail edits](factory/scripts/grove/README.md#start-from-a-playable-landscape) · [Canyon and alpine recipes](examples/starters/) · [Installed game checks](factory/scripts/grove/integration/starter-study.mjs)
- **Adding biomes, species & assets**: [Extending guide](docs/extending.md) (per-species modules under `factory/scripts/grove/species/`, `verify-species.mjs`, `publish-asset.mjs`, `registerBiome()` / `planPalette()`, and local Git LFS MIT ingredients)
- **Crossings**. [Walk both banks](docs/verification.md#walk-across-a-side-channel) after changing route search, terrain sampling, fitted meshes or player movement. Use `--stock` for [drainage gaps](factory/scripts/grove/README.md#cross-water-with-a-boardwalk-and-stairs). Keep the soil survey and standing height distinct.
- **Local extensions**. Use `doctor` or `list` for discovery. [Game defaults](factory/scripts/grove/README.md#share-a-biome-and-its-materials) live in `world/biomes` and `world/materials`. A repaint should leave the population intact.
- **Local species**. [Build only selected modules](factory/scripts/grove/README.md#grow-a-game-local-species) from trusted game code. Run [the local study](docs/verification.md#load-extensions-in-the-receiving-game) after changing registry scope or kit identity.
- **Asset review**. [Run `craft`](factory/scripts/grove/README.md#inspect-an-asset-offline) on a family, species, prop, layer or study. Inspect all six views and any missed targets. Keep game inputs private unless their exact release is approved.
- **Repo skills**: [Build a game world](../skills/build-game-world/SKILL.md) · [Build an asset family](../skills/build-asset-family/SKILL.md) · [Review a game asset](../skills/review-game-asset/SKILL.md)
- **Repository split**: `thrum-world-builder/landscapes/` owns procedural generators and lossless MIT raw ingredients (`factory/environments/grove/sources/` in Git LFS) so any asset can always be built offline. `thrum-engine/thrum-assets` (mounted at `../../assets` in `thrum-studio`, or `../../thrum-assets` standalone) holds only finished, verified ready-to-use asset kits (quantized glTF 2.0 + shared lossless PBR textures + `manifest.json` + `preview.png`) used directly by game developers and as a cache-first / procedural-fallback store by `catalog.mjs`.

Apply the `prompting-agents` skill before handing a prompt to another agent.

Use [temporary runs](docs/development.md#temporary-runs) for experiments, clean games and review renders. Save selected evidence outside the run before it ends.

Use `node factory/scripts/grove/cli.mjs --game <dir> describe` for the installed vocabulary, units and flags. `describe schema feature` includes examples. `describe assets <id>` checks live library bytes. Discovery doesn't import game code. Treat selected species modules as executable code when building.

Start with `edit <world> show` and `blueprint <world>`. Review a proposed batch with `edit <world> apply <file> --dry-run --map`. Use the reviewed revision when changing an existing addition. Run `check` against the resulting ground and the game's own budgets.

## TODO · Resume visual work

- [ ] Keep renderer issues with Thrum. The Delivery Lead acknowledged the Medium waterline, shadows, clouds and haze findings.
