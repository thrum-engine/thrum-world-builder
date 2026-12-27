# Development map

A game owns its recipes, placement overrides and movement budgets. This repository owns the reusable procedural logic and the raw MIT source ingredients (macro scans, bark/moss tiles) stored via Git LFS so it can always generate any asset offline. [Thrum Assets](https://github.com/ryannel/thrum-assets) holds only finished, ready-to-use pre-built assets (quantized glTF 2.0 + shared lossless PBR textures) usable directly by game developers and as a fast cache by `thrum-environments`. [Valley Showcase](https://github.com/ryannel/valley-showcase) consumes a released installer. The engine is a separate build dependency for runtime review.

## Where to change behavior

| Capability | Start here |
| --- | --- |
| CLI and game discovery | [Command router](../factory/scripts/grove/cli.mjs) · [Project](../factory/scripts/grove/project.mjs) |
| Agent guidance | [Game-local skills](../../skills) |
| Starter worlds | [Template inventory](../factory/scripts/grove/starters.mjs) · [Trail worlds](../examples/starters) · [Installed checks](verification.md#compare-the-four-starters) |
| Source packs | [Resolver](../cli/assets.mjs) · [Version lock](../assets.lock.json) |
| Families and material production | [Recipes](../factory/environments/grove/recipes) · [Catalogue](../factory/scripts/grove/catalog.mjs) · [Materials](../factory/scripts/grove/materials.mjs) |
| Stock trail props | [Catalogue](../factory/scripts/grove/props/index.mjs) · [Offline construction](../factory/scripts/grove/props/stock.mjs) · [Kit reader and installer](../factory/scripts/grove/prop-kit.mjs) · [Extraction](../factory/scripts/grove/prop-level.mjs) |
| Terrain and structures | [Survey](../factory/scripts/grove/survey.mjs) · [Terrain](../factory/scripts/world/terrain.mjs) · [Earthworks](../factory/scripts/grove/earthworks.mjs) |
| Paths, water and layout checks | [Layout](../factory/scripts/grove/layout.mjs) · [Landforms](../factory/scripts/grove/landforms.mjs) · [Blueprint](../factory/scripts/grove/blueprint.mjs) · [Profiles](../factory/scripts/grove/path-profile.mjs) |
| Game meshes and path fixtures | [Import](../factory/scripts/grove/prop.mjs) · [Placement](../factory/scripts/grove/embed-plan.mjs) · [Footings](../factory/scripts/grove/foundation.mjs) · [Rails](../factory/scripts/grove/dresser.mjs) · [Two-biome study](verification.md#repeat-the-layout-study) |
| Biomes and population | [Habitat](../factory/scripts/world/habitat.mjs) · [Ecology](../factory/scripts/grove/ecology.mjs) · [Placement](../factory/scripts/grove/placement.mjs) |
| Optimization and review | [Budget checks](../factory/scripts/grove/production.mjs) · [Contacts](../factory/scripts/grove/contacts.mjs) · [Motion](../factory/scripts/grove/continuity.mjs) |
| Providers | [Nano Banana](../factory/scripts/nano_banana) · [Blender](../factory/scripts/grove/fuse.py) · [Stump mesh import](../factory/scripts/grove/windbreak.mjs) |
| Adapters | [Thrum](../factory/scripts/grove/thrum-game) · [Godot](../factory/scripts/grove/godot) |
| Distribution | [Packager](../factory/scripts/grove/bundle.mjs) · [Installer](../factory/scripts/grove/distribution/install.mjs) |

The internal `factory/scripts/grove` path and `grove.json` format keep existing project launchers and recipes compatible. The example recipes are a fixed starter set. Editing a showcase game does not change the templates.

## Make a release

Use Node 24, npm, Git, curl, tar and Python 3. Run `npm run setup`, `npm test` and `npm run bundle`. The latter prints the installer path, archive path, revision and SHA-256. The packaged runtime includes the pinned source material for offline reuse. A game needs no checkout of this repository or of the source library.

Run the [clean host tests](verification.md#repeat-the-host-exercise). Keep engine-specific evidence labelled. Publish the archive and its checksum beside a version tag. Update the game’s version lock only after verification. Do not commit generated runtime directories, captured provider requests, private references or credentials.

## Recover a checkout with limited LFS downloads

To recover the original source pack without transferring it through LFS, use a full checkout with Git LFS installed and the smudge step skipped. This keeps the committed pointers in place.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ryannel/thrum-environments.git
cd thrum-environments
npm run setup -- --recover
git lfs fsck --objects --dry-run HEAD
```

Recovery matches exact pointers against the original 47 files. It reads the 11 reference images from Git history and the 36 MIT inputs from the [pinned 198 MiB v0.2.0 archive](https://github.com/ryannel/thrum-assets/releases/download/v0.2.0/woodland-and-cinder-v0.2.0.tar.gz). To reuse a download, pass `--recover --archive /path/to/woodland-and-cinder-v0.2.0.tar.gz`. New or revised files such as `beavertail.png` use the local LFS cache and download from LFS only on a miss. Shallow checkouts missing the historical commit require LFS for every missing object.

With dependencies installed and newer objects cached, `npm run assets -- --recover --archive /path/to/woodland-and-cinder-v0.2.0.tar.gz` works offline.

The archive must match its published SHA-256. The script reproduces the lossless PNG packing where needed, checks sizes and hashes against `HEAD`, populates the local LFS cache and replaces only unchanged pointer files. It stops on local changes or a newer revision the archive cannot reproduce. The usual asset and licence checks still apply. The normal setup path never downloads this archive.

## Temporary runs

Use one run per experiment. From this checkout, build and check both worlds in a shared temporary folder with the game’s installed tools.

```sh
npm run scratch -- sh -ec '
  cd ../valley-showcase
  node tools/grove.mjs build all --out "$THRUM_RUN/worlds"
  node tools/grove.mjs check all --out "$THRUM_RUN/worlds"
'
```

For one command, pass a literal placeholder as an argument.

```sh
npm run scratch -- node factory/scripts/grove/cli.mjs --game ../valley-showcase build all --out '{run}/worlds'
```

The runner creates a private directory under ignored `tmp/runs/`. Set `THRUM_SCRATCH_ROOT` to move it to another disk. The child inherits `THRUM_RUN` and the standard temp variables. Use `$THRUM_RUN` inside shell scripts. The working directory stays the same, so explicit paths and ordinary game builds still persist. Commands can still write outside the run.

Keep dependent commands together and wait for every renderer to finish. Copy selected reports or encoded clips out before exit. Success and failure both remove the run. A hard kill or power loss can leave a folder behind. Check that its process has stopped before removing it. The runner never sweeps other runs. See the [host exercise](verification.md#repeat-the-host-exercise) for a working example.

## Thrum Assets licensing

The public pack is [MIT](https://github.com/ryannel/thrum-assets/blob/v0.2.0/LICENSE). Include the complete notice with copies or substantial portions, including in distributed games using those assets. The installer places it at `.grove/THRUM-ASSETS-LICENSE.txt`. Copy it to the shipped product’s third-party notices when applicable.

Only pin a release that passed the [source review](https://github.com/ryannel/thrum-assets/blob/main/CONTRIBUTING.md). The lock binds the source inventory, review records, generator metadata and notice. New material requires a rights review before inclusion. Game-owned content keeps its own terms.
