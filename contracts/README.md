# Contracts Index

Canonical schema and lock pins for `thrum-world-builder` (see [`../docs/CONTRACTS.md`](../docs/CONTRACTS.md) for narrative rules):

| File | Canonical Source | Scope |
| --- | --- | --- |
| [`manifest.v2.schema.json`](manifest.v2.schema.json) | This directory | One kit, its approval, entry, files, measured costs and placement data |
| [`index.v2.schema.json`](index.v2.schema.json) | This directory | Searchable library, including untouched version 1 species |
| [`interchange.json`](interchange.json) | [`craft/assets/contract/interchange.json`](../craft/assets/contract/interchange.json) | Units, Blender↔glTF transforms, parts, UVs, landmarks, verification thresholds, holdouts |
| [`gnm_schema.json`](gnm_schema.json) | [`craft/assets/contract/gnm_schema.json`](../craft/assets/contract/gnm_schema.json) | `GNM Body v4` topology, 89-joint deform skeleton, runtime rules |
| [`m0c_schema.json`](m0c_schema.json) | [`craft/assets/contract/m0c_schema.json`](../craft/assets/contract/m0c_schema.json) | Archived `M0-C` baseline schema (78 joints) |
| [`thrum-assets.lock.json`](thrum-assets.lock.json) | [`landscapes/assets.lock.json`](../landscapes/assets.lock.json) | Pinned SHA-256 checksums for MIT raw botanical/terrain sources in Git LFS |

Keep mirrors of the original Craft contracts and the raw source lock in sync. The two v2 kit schemas are read directly from this directory.

## Find a kit

To try a placement after a search, see the [room mounting and replay commands](../craft/docs/waterside.md#furnish-and-check-a-room) or [gravity checks for cargo](../landscapes/docs/settling.md). The room examples need the published kits and Craft's offline Python environment. The cargo examples also use a compiled SDK site for deck or terrain measurements.

Run these commands from the studio root with the World Builder dependencies installed.

```sh
export THRUM_OFFLINE=1
grove=world-builder/landscapes/factory/scripts/grove
node "$grove/kit-search.mjs" describe
node "$grove/kit-search.mjs" search --assets assets --json '{"biome":"urban","sockets":["vendor","lamp"],"max_size_m":[2.6,null,1.35]}'
node "$grove/kit-search.mjs" search --assets assets --json '{"kind":"building","access":"enterable","max_footprint_m":[6.4,5.6],"min_opening_m":[1.2,2]}'
node "$grove/kit-search.mjs" search --assets assets --json '{"low_tide_m":1.2}'
node "$grove/kit-search.mjs" search --assets assets --json '{"kind":"soil","surface":"mud"}'
node "$grove/kit.mjs" resolve ferryhouse --kind building --biome temperate --out assets
node "$grove/kit.mjs" verify assets --lfs
THRUM_TEST_KITS="$PWD/assets" node --test "$grove/kit-search.test.mjs"
```

For discovery, [kit-search.mjs](../landscapes/factory/scripts/grove/kit-search.mjs) exports synchronous `searchKits(root, criteria)`, `describeKitSearch()` and `kitSearchSchema`. The workspace publisher accepts the same `search` and `describe` commands. Every filter must match the **same member**. A socket list requires all names, including case. Use `scope: "part"` to find detached doors, wheels or rotors. The default `assembly` returns placeable variants. The output has `schema`, `total`, `offset` and `results`. Results are sorted by biome, id and member, in pages of 12 by default. Keep the chosen `id`, `biome`, `kind` and `fingerprint` together for resolution. The manifest digest, licence and preview path support a quick review without copying entire payloads.

Dimensions are metres in local axes. A null constraint skips one axis. `size_m` includes overhangs and socket-mounted equipment in its rest pose. It uses glTF position extrema, conservatively transformed for rotated nodes. For species, the query returns each variant's nearest LOD. Triangle counts include repeated instances in an assembly. Skinning, wind and moving-part sweeps need their own checks. `footprint_m` measures the declared plot or support, so a 6.4 m lot may carry more than 6.4 m of roof. `opening_m` uses the proven aperture. Unknown values never satisfy a required measurement. For soils the original courses and silt profiles support stone/rock and mud searches respectively. Low-water queries compare available depth with required clearance, including the keel margin. At 1.2 m the skiff and cutter qualify. The SDK still has to verify that water is connected over the entire berth.

In Node, import `resolveKit` from [kit-library.mjs](../landscapes/factory/scripts/grove/kit-library.mjs) and call `resolveKit(root, id, {biome, kind, fingerprint})`. Options are optional pins. Ambiguous names need a biome. The result includes `assetDir`, the absolute `entry` path and the parsed `manifest`. Resolve a companion relative to that directory, after confirming its name is a key in `manifest.files`. A building may have a separate door and several sealed variants. Choose the member that the world will actually load.

The shared root and an isolated game library use the same structure, `index.json` beside `assets/<biome>/<id>/`. The top-level index stores library-relative paths. Each row pins the SHA-256 of the entire manifest. Its `files` table in turn hashes every kit file except the manifest itself. Lookup checks directory names, refuses linked paths, compares index data to the selected manifest and verifies every payload digest. A v1 index remains readable. Publishing builds a v2 index while preserving any v1 kit directories byte for byte.

## Produce and approve

For static families, use the [support solver](../landscapes/docs/settling.md) to measure where a kit fits before adopting its poses in a game.

An assembly with `semantics.members` as a map can record each GLB's `pivot`, `size_m`, `bounds_m`, `centre_m`, `footprint_m`, `sockets` and `point_light`. Positions use metres. A point light specifies `position`, linear RGB `color`, `intensity` in candela and `range` in metres. For [room fixtures](../craft/docs/waterside.md#furnish-and-check-a-room), add one or more local contact points in `bearings_m`. They lie on Y=0 for `ground` mounts or Z=0 for `wall` mounts. The publisher checks the declared plane and bounds. Craft's room check tests those contacts against the exported meshes.

The native Grove path runs the existing botanical or prop tests and renders the inspection cameras. The export path consumes a completed [Craft job](../craft/docs/waterside.md) or an equivalent generator receipt. Both use the same installer. Review the pictures, silhouettes and close-ups before installing in a shared library. A scratch library is useful for CI.

```sh
library=world-builder/landscapes/tmp/review-library
node "$grove/publish-asset.mjs" salmonberry --out "$library"
node "$grove/publish-asset.mjs" family rock --out "$library"
node "$grove/publish-asset.mjs" prop trail-board --out "$library"
node "$grove/kit.mjs" publish world-builder/craft/workspace/waterside/ferryhouse/kit/kit.json --out "$library"
node "$grove/kit.mjs" verify "$library"
```

For a new generator, write `kit.json` next to the delivered files. Include `id`, `kind`, `label`, `biome`, semantic `version`, `license`, a relative `entry`, a `semantics` object and the exact list of filenames in `payload`. The `rights` object records `source`, `generator`, a portable `rebuild` command, `decision: "approved"` and `files` mapping each payload name to a SHA-256 digest. If using reviewed Grove inputs include their names and approved hashes in `rights.stock`. Retain the MIT notice for that stock. Supply an explicit `LICENSE` for CC0 or when another copyright notice must be retained. Omitted notices default to the studio stock MIT licence. Keep reference photos, source scans, private paths, caches and masters outside the library.

For Craft, `preview.png` must hold six distinct square panels in a 3 × 2 grid. Native Grove sheets retain their own camera checks and gutters. All glTF files pass the Khronos validator with zero warnings and errors. The review also checks model links, declared sockets, hinged leaves and skin data. `budgets.models` records per-file costs with per-mesh detail for LODs. Totals describe stored payloads, including alternatives. Estimate a scene separately using the chosen meshes, textures, instancing and device formats.

The installer checks an existing kit before a swap, rejects concurrent writers, updates the index and restores the prior kit if the index cannot be replaced. Preserve an interrupted `.grove-publish` directory for inspection before recovery. After staging only the intended assets in their own repository, add `--lfs` to verification to compare every hydrated binary with its Git LFS object ID.

## Generate a soil

```sh
job=world-builder/landscapes/tmp/peat-study
node "$grove/kit.mjs" soil world-builder/landscapes/examples/soils/tidal-peat.json --out "$job"
node "$grove/kit.mjs" publish "$job/kit.json" --out "$library"
```

Start with [silt](../landscapes/examples/soils/tidal-peat.json) or [stone courses](../landscapes/examples/soils/quaystone.json). Both use a seed, repeat distance in metres, three tint gains and dampness. Silt takes shell, leaf and reed densities per square metre. Paving takes a row count, joint width in millimetres and wear. A repeat with identical inputs validates and reuses the saved job. Preserve changed jobs and use a new directory.

Copy the four files in `semantics.maps` together. They are 1024² PNGs with sRGB colour, OpenGL +Y normal, linear occlusion/roughness/metallic and single-channel height. Relief spans 32 mm. The SDK examples use 2.5 m repeats. `tile.json` checks the exported pixels, edge-to-interior variation on both axes, physical normals against the quantised height and material range. The sheet includes repeats and grazing light so a human can review visible seams and scale.
