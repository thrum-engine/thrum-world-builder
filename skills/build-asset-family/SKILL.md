---
name: build-asset-family
description: Turn a real-world reference, biome brief or art direction into a reproducible family of game assets. Use when authoring or upgrading a species module, procedural family, rock/timber kit, or reusable material.
---

# Build an asset family

A creator should be able to say "make this forest older" or switch to an arid, alpine, tropical, or alien biome and get a believable family from the same reusable generators. Thrum comes first, sources stay portable, and every family is proved from the player's perspective.

## Start from real-world references before authoring

Before writing geometry or compiling texture sheets, study real-world photographs of the actual species, stone, timber, or prop (both the full silhouette in habitat and close-up anatomy such as leaf margins, undersides, bark, or joins). Record the concrete diagnostic traits you are aiming for — growth habit, proportions, stipe/branch thickness, colour values, surface roughness, and ground or substrate contact — rather than copying an older procedural species from memory.

Keep third-party or web-fetched reference photographs strictly in temporary runs (`tmp/runs/` or `.orchestrate/evidence/`) as visual study material. Never commit them to the repository or feed them into texture builders; public Thrum Assets require verified MIT provenance in `assets.lock.json` and `factory/environments/grove/sources/rights.json`.

## AAA botanical craft standards

Match real-world anatomy and meet or beat the technical bar in [docs/references/](../../landscapes/docs/references/README.md) (`gold-salal.png`, `gold-maple.png`, `gold-flower.png`, `gold-salmonberry.png`) before scaling a family into a world:

- **Use photographic or studio organ studies, not code-painted leaves**: texture sheets need genuine micro-venation, matte cuticle grain, and 3–4 natural age/damage variants (mature, young flush, aged patina, insect-notched) with clean background matting and edge bleed (`organ-mesh.mjs`). Do not ship `Math.sin()` vector-drawn leaves or flat tint-multiplied pipes for hero flora.
- **Sculpt real 3D organs**: build flowers with cupped 3D petals, 3D calyx sepals, and stamens (`organ-mesh.mjs` `sculptFlower`), aggregate berries with clustered 3D drupelets (`sculptAggregateBerry`), and curved multi-row traced blades (`broadleaf.mjs` + `LeafSpace`) matching the real species' botany. Do not use X-crossed billboard cards for hero blossoms, fruit, or fungi.
- **Grow organic, connected structure**: connect woody branches through `shoot-junction.mjs` collared joins (normal-blended and swollen, not raw pipes poked into cylinders), match bark grain scale across forks (`taperUV`) using gnarled bark textures, and give canes crooked internode rhythm rather than straight radiating bundles. Ground non-woody ferns, fungi, and bryophytes cleanly into rhizome crowns, attachment heels, or feathered skirts with zero floating islands.
- **Prove one species close up before multiplying**: isolate each species in `factory/scripts/grove/species/<id>.mjs` (see the [extending guide](../../landscapes/docs/extending.md)), record `model.tags.inspect` close-up cameras and `model.tags.junctions`, run `node factory/scripts/grove/verify-species.mjs <id> --out <dir>`, and run the [asset review process](../review-game-asset/SKILL.md) comparing the exported macro panels side by side against both real-world photographs and [docs/references/](../../landscapes/docs/references/README.md).

## Workspace workflows and stock kits

Choose the approach — judgment for art direction, scripts for repetition. Open [references/tools.md](references/tools.md) when you need the exact `list`, `asset`, `review`, `revisions`, `workload`, or `continuity` commands and external generator notes.

- **Local extensions and ground materials**: check `doctor` and `list` for existing game extensions. For reusable ground art, [pin a named material](../../landscapes/factory/scripts/grove/README.md#share-a-biome-and-its-materials) in `world/materials`, inspect it on two slopes, and confirm a paint edit preserves placements.
- **Offline craft studies**: use [`craft`](../../landscapes/factory/scripts/grove/README.md#inspect-an-asset-offline) to prepare a square four-organ study, inspect a tile under opposing lights, or test a prop before embedding. Check exported levels and support, and keep selected sheets alongside a player view. Private iteration needs no release record; never infer a licence from a filename or an image generator.
- **Stone and fallen timber**: take the shared collection with `stamp rock` or one form with `stamp windthrow 5` ([guide](../../landscapes/factory/scripts/grove/README.md#take-a-rock-or-fallen-log)). Keep the licence, and use `craft family` to examine packed outputs and detail changes.
- **Stock trail props**: use `prop <id>` for a standalone product ([guide](../../landscapes/factory/scripts/grove/README.md#take-a-trail-prop)), review its six panels, all three levels, and [both silhouette changes](../../landscapes/factory/scripts/grove/README.md#compare-prop-levels), and check the licence. Use `--as name` only to add a game-owned copy.

## Reproducibility and publishing

Another agent must be able to rebuild and vary the asset offline from local Git LFS ingredients in `factory/environments/grove/sources/`. Leave the selected inputs, recipe, seeds, versions, rebuild command, and evidence with the asset. Once verified, publish finished ready-to-use kits (quantized glTF 2.0 + shared lossless PBR textures + preview sheet + MIT notice) to `../thrum-assets` with:

```sh
node factory/scripts/grove/publish-asset.mjs <id> --out ../thrum-assets
```

Keep raw procedural ingredients out of `../thrum-assets`, keep uncertain-provenance material out of public libraries, and carry the MIT notice into distributions using the pack.
