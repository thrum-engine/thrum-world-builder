# Thrum Environments

**Build a playable landscape from a conversation, a reference image or an existing game world.**

[Install](#install-in-your-game) · [Showcases](https://github.com/thrum-engine/thrum-showcases) · [Explore the assets](https://github.com/thrum-engine/thrum-assets) · [Read the guide](factory/scripts/grove/README.md)

![Sunlight cuts through mist above a forested river bend, reflected in the water around exposed stones](docs/images/river-bend.png)

*River Bend at sunset · Thrum on Chrome WebGPU · [Watch the 29-second walk](https://github.com/ryannel/thrum-environments/releases/download/v0.1.0/river-bend-webgpu.mp4)*

### A change you can walk through

> Keep the leaning fir beside the survey marker. Open the canopy around it and let the ferns take over. Leave the old boulders where they are.

| Before | After |
| --- | --- |
| ![Shrubs and dense canopy obscure the marked tree](docs/images/host-before-metal.png) | ![An opening reveals the retained tree above the ferns](docs/images/host-after-metal.png) |

*Same player position, camera and simulation tick in Thrum Metal. The developer’s tree kept its position, rotation and scale. Six of 384 world pages changed.*

Thrum Environments gives an agent the tools to make that edit inside your game. You choose the experience. The agent reads the project, proposes an approach and inspects the result. Deterministic scripts handle the repeated work. Each revision can be staged, compared and rolled back.

## How a world takes shape

|  |  |
| --- | --- |
| **01 · Read the game** | Start with the camera, movement, art direction, existing content and device limits. A river bank that looks good from a ridge still has to work at walking height. |
| **02 · Shape the ground** | Generate a landscape or use an existing survey. [Draw paths, clearings and pads](factory/scripts/grove/README.md#block-out-paths-and-features), then run `blueprint` to see the terrain and check grades before planting. |
| **03 · Grow the families** | Search the [finished asset library](https://github.com/thrum-engine/thrum-assets), grow variants and prepare their materials, collision and levels of detail. Blender, Nano Banana and Tripo can help create missing source material. |
| **04 · Populate the landscape** | Place older features first. Check soil depth, moisture, spacing and support across the map. A tree can survive beside a boulder where it would fail on top of it. |
| **05 · Play and refine** | Inspect from above and below, leave the trail and measure streaming during movement. Keep intentional edits, rebuild affected areas and compare the same views. |

![A riverside clearing in warm mist seen from the grassy bank](docs/images/woodland.png)

*River Bend · Chrome WebGPU. The settings for the light, weather and visit belong to the game.*

## One toolchain, four ecologies

| Sundial Canyon · dry wash | Kestrel Tarn · alpine meadow |
| --- | --- |
| [![A pale trail winds past cactus and red sandstone fins](docs/images/sundial-canyon.png)](examples/starters/canyon) | [![Sunlight on a mountain lake beside a trail through the meadow](docs/images/kestrel-tarn.png)](examples/starters/alpine) |
| A 92 m trail through layered sandstone. A side path leads to a camp under the western wall. | An 84 m lakeside trail. Take the uphill branch to camp above the water. |

*Thrum Metal · Opening views from two starters in a clean game. [Read the canyon map](docs/images/sundial-map.png) or [compare the walks and device budgets](docs/verification.md#compare-the-four-starters).*

| River Bend · temperate forest | Cinder Reach · volcanic basin |
| --- | --- |
| ![Ferns, soil, gravel and exposed bedrock on a sloping forest path](docs/images/bank-metal.png) | ![Thermal collectors growing between basalt ledges](docs/images/cinder-metal.png) |
| Fir, vine maple and salal above a gravel bank. | Basalt columns, glass rosettes and thermal collectors. |

![A shallow river crosses an alien basin below a stand of thermal collectors](docs/images/host-cinder-webgpu.png)

*Cinder Reach · Thrum on Chrome WebGPU. All four landscapes use the same walking controller and terrain checks.*

## Install in your game

For **Sundial Canyon and Kestrel Tarn**, [build the installer from main](#build-from-source). These starters arrived after v0.2.0. Choose [one or all four](factory/scripts/grove/README.md#start-from-a-playable-landscape) when you initialise a new project.

Use Node.js 24 and npm. The archived [v0.2.0 release](https://github.com/ryannel/thrum-environments/releases/tag/v0.2.0) includes a verified source pack, three game-local skills and the headless CLI (for current work, [build from source](#build-from-source) below or use [`thrum-studio`](https://github.com/thrum-engine/thrum-studio)). Rebuilding the supplied worlds needs no provider account. The CLI keeps the original `grove` command for compatibility.

```sh
GAME=/absolute/path/to/your/game
RELEASE=https://github.com/ryannel/thrum-environments/releases/download/v0.2.0
KIT=grove-cf74195a5a707b22cee5-1901d197
curl -fLO "$RELEASE/$KIT.tar.gz"
curl -fLO "$RELEASE/$KIT.tar.gz.sha256"
shasum -a 256 -c "$KIT.tar.gz.sha256"
tar -xzf "$KIT.tar.gz"
node "$KIT/install.mjs" "$GAME"
cd "$GAME"
node tools/grove.mjs doctor
```

The [Thrum Assets library](https://github.com/thrum-engine/thrum-assets) is MIT licensed. Include `.grove/THRUM-ASSETS-LICENSE.txt` in your distribution’s notices when shipping copies or substantial portions of those assets. This grant applies to Thrum Assets only.

Open a fresh chat in the game and describe the place or attach a reference. Start with a single asset if that is all you need.

> Make a family of wind-shaped firs for the exposed ridge. Keep a few old trees with broken crowns. Show me the silhouettes against the sky and the root joints from below.

| Installed skill | When it helps |
| --- | --- |
| [Build a game world](../skills/build-game-world/SKILL.md) | Shape terrain, plan routes, populate a biome and revisit a change. |
| [Build an asset family](../skills/build-asset-family/SKILL.md) | Create variants and optimize the family for the intended camera. |
| [Review a game asset](../skills/review-game-asset/SKILL.md) | Inspect close details, attachment points, motion and transitions. |

## Engine support

**Thrum** is the primary target. The Mac Metal and Chrome WebGPU adapters use a compatible engine checkout and cooker. New clean-slate SDK showcases live in [`thrum-engine/thrum-showcases`](https://github.com/thrum-engine/thrum-showcases) (the earlier prototype lives in archived [`ryannel/valley-showcase`](https://github.com/ryannel/valley-showcase)). The **Godot 4** adapter was exercised with a separate game's movement and collision in headless mode. Unity and Unreal adapters are still prospective.

The images above are real Thrum captures. In the original forest and basin study, two measured walks had no missing ground pages in 16,884 checks. The recorded Chrome run averaged 8.68 submissions per second. Detail transitions in young firs and smooth exposed banks still need work. [See the measurement notes](docs/verification.md).

## Build from source

```sh
git clone https://github.com/thrum-engine/thrum-world-builder.git
cd thrum-world-builder/landscapes
npm run setup
npm test
npm run bundle
```

Use the installer directory printed by `npm run bundle`. In a new game with the launcher installed, try `node tools/grove.mjs init thrum all` and `node tools/grove.mjs blueprint canyon`. The map and height checks work without an engine checkout. [The game guide](factory/scripts/grove/README.md#install-into-an-existing-game) covers installation and delivery.

The [source lock](assets.lock.json) pins the local MIT ingredients. Install Git LFS before cloning. To limit LFS transfers, use a full clone with `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/thrum-engine/thrum-world-builder.git`, enter `landscapes/`, and run `npm run setup -- --recover`. [Recovery](docs/development.md#recover-a-checkout-with-limited-lfs-downloads) uses the historical archive and Git history where possible. Newer files need the local LFS cache or a working LFS endpoint. Packaging uses Python 3 and writes to `dist/`.

[Development map](docs/development.md) · [Full command guide](factory/scripts/grove/README.md) · [Thrum engine](https://github.com/thrum-engine/thrum)
