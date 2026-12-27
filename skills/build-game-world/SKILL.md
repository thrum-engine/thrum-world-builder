---
name: build-game-world
description: Create or change a playable environment in this game from a conversation, reference images or a gameplay idea. Use for terrain, biomes, placement, routes, structures and in-engine review.
---

# Build a world for this game

The developer directs the experience. Own the production work. Let their game’s movement, art, existing content and device limits shape the result. A fast vehicle and a curious walker reveal different flaws.

Use the [local toolchain](references/game.md) to do repeatable work cheaply. Select biome species within the target device's mesh, texture and draw budgets (`species-registry.mjs` `planPalette`), and [build missing families](../build-asset-family/SKILL.md) to gold-standard close-up parity before multiplying them across the map. To add new biomes, species, or custom materials without modifying core pipeline files, follow the [extending guide](../../landscapes/docs/extending.md). Protect deliberate edits and let the landscape grow beyond the obvious route.

Read `describe` before editing an unfamiliar game. Use `describe schema feature` for placement examples and `describe command blueprint` for argument lists. Inspect game biome defaults before changing individual worlds.

In a new game without a Grove profile, `init` can start from `river-bend`, `cinder`, `canyon` or `alpine`. Use `both` for the first two or `all` for all four. See [the trail examples](references/game.md) for a camp on a dry wash and one beside a mountain lake.

Start layout work with `blueprint <world>`. Check sightlines, route warnings and `pads`. Inspect the companion layout and the terrain recipe before editing `paths` and `features`. Keep chosen trees and authored anchors intact. Run `check` on the populated terrain before delivery.

For a ground view, use `blueprint <world> --perspective` or add `--perspective` to `edit … --dry-run`. Pass the same `--settings FILE` camera array to compare the saved layout and the draft. Inspect `perspective.images` for visible placement IDs and pixel counts. These views fit actual GLBs on the one-metre survey. Check vegetation, materials, player contact and motion in the finished game.

Test a [directed walk](../../landscapes/factory/scripts/grove/README.md#check-a-directed-walk) with `native <world> physics --settings FILE --map` at a sprint and again with `--walk`. Compare `visit.png` and `summary.checkpoints` to the requested stops. A film can end early. Confirm the final arrival and inspect contact separately.

For gullies on a generated slope, try `strata.incision` with `{"depth":6,"span":18}` in the world recipe. Compare `incision.peak` and `removedM3` before settling with the separate `earthwork` for layout grading. Keep imported surveys intact.

Select [rocks and fallen logs](../../landscapes/factory/scripts/grove/README.md#take-a-rock-or-fallen-log) through `understory`. Use `stamp` for a standalone copy. The game controls the terrain materials and the selected variants. Review the uphill and downhill contacts in the delivered scene.

For [stock trail fixtures](../../landscapes/factory/scripts/grove/README.md#take-a-trail-prop), use `describe assets`, then `prop waylamp --as waylamp` to take an independent copy. Use the returned `asset` in a `line` and test the spacing and path clearance. For a crossing, alternate the three tread finishes and check the rail joins after fitting.

Use `edit <world> show` to find existing additions. Preview a clearing, path, structure or thinning zone with `--dry-run --map`. Combine related changes in one `edit <world> apply FILE`. Read the proposed diff before using `--expect` to replace any existing addition. Preserve designer choices when resolving a conflict.

For a game-owned GLB, measure the wall line and doorway in local metres. End a path on the approach and run `embed <world>` before planting. Check the soil at every corner, cross the doorway in play, and review both the approach and the view back out. Inspect steep cuts from below. Tune `talus` (0–2) and confirm the delivered counts in `embeds[].skirt`.

Use the [opaque GLB material contract](../../landscapes/factory/scripts/grove/README.md#seat-a-game-glb) for normal maps, occlusion, metallic roughness and emission. Inspect fitted members under grazing light and check the receiving device budget after adding a map. To [light a trail](../../landscapes/factory/scripts/grove/README.md#light-a-trail), give the GLB a finite-range point light. Compare the same camera at dusk with and without fitted lights. Check the soil and nearby wall for light escaping the housing.

Use a `line` feature for a run of signs, fence posts or rails. Place openings in plan after offsetting the line. Read `lines` and `conflicts` in the blueprint. Check the deepest burial, lowest rail and worst joint in the finished report. Walk through each opening from both sides.

On steep banks, use `line.wall` for level masonry between piers. Set the step to one course. Inspect the lowest exposed face, the deepest seat and soil contact below the wall. Repeat with `--walls` in the layout study.

To step a pad, put `terraces` on a side away from the door. Check how much flat ground survives on each tier in `blueprint` and compare it with `embeds[].terraces` after delivery. Keep the tread and the apron clear.

For water crossings, survey both landings first. Use `walkway` with game boards, support timber and optional guards. Check every change of level and the shortest inside tread after any `boardGap` cut. Compare `walkways[]` against the player's limits and walk both ways. Keep other routes clear of the underside.

For water edits, check the reach's datum and slope, mark intentional crossings as fords and compare pond and stream depths on the survey and final ground. Review both banks from the player's eye height.

Judge generator improvements in more than one biome. Show what changed in play, including the awkward places and close-up joints. Name the renderer, measure the cost and say what still needs judgment.
