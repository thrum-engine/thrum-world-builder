---
name: review-game-asset
description: Review exported 3D game assets visually against real-world photographs and internal gold sheets before scaling a family or signing off a revision. Use when inspecting a species, prop, material, stone/timber kit, or diagnosing an asset screenshot.
---

# Review a game asset

Find what breaks the illusion for a player standing next to the asset before you multiply it across a world. Judge every asset against real-world photographs of the actual subject first, then against the repository's internal gold sheets for engine craft.

## Compare against real-world references first, then internal gold sheets

Comparing a new procedural asset only against older procedural assets lets the whole library drift away from nature. Use two references with distinct jobs:

1. **Real-world photographs of the actual subject** (whole silhouette in habitat plus close-up anatomy such as leaf margins, underside, bark grain, or join). Use these as the ground truth for growth habit, proportions, branch/stipe thickness, surface texture, colour value and saturation, and weathering.
2. **Internal gold sheets** in [docs/references/](../../landscapes/docs/references/README.md) (`gold-salal.png` for shrubs, `gold-maple.png` or `fir` for trees, `gold-flower.png` for blossoms/forbs, `gold-salmonberry.png` for compound foliage and sculpted fruit). Use these as the ground truth for Thrum's technical bar: cutout sharpness, collared wood joins, texel density, and exposure.

To get real-world photographs:
- Check first for local reference photos supplied with the task or raw MIT scans in `factory/environments/grove/sources/`.
- If no local real-world photo exists for this subject and your session has web access, gather 2–3 clear real photographs covering both the full silhouette and the diagnostic close-up anatomy, and save them inside the temporary run (`tmp/runs/` or `.orchestrate/evidence/`) so you can inspect them side by side with the exported panels.
- Keep web-fetched or third-party reference photos out of committed repository files and out of texture generators. Public Thrum Assets require verified MIT provenance in `assets.lock.json` and `factory/environments/grove/sources/rights.json`.
- If your session is offline or sandboxed and no local real-world photo exists for this subject, do not silently pass realism. Report the missing real-world comparison explicitly under unverified gaps so an online pass or the developer can judge it against reality.

## Identify the failure seams before inspecting

Before opening a verdict, list the concrete places where this subject fails most often in 3D:

- **Silhouette and growth habit**: check side, elevated three-quarter, and underside views against the real-world silhouette for natural rhythm, tapering, and layered volume rather than chopsticks in a vase, flat turtle shells, or cards collapsing edge-on.
- **Ground or substrate contact**: trunk flare, buttress roots, sprawling stool base, rhizome crown, cushioned skirt, or rear deadwood attachment heel meeting sloped ground or timber — flag flat saw-cut tube ends or hovering bases.
- **Wood-to-wood collars**: inspect trunk-to-bough and cane-to-shoot forks **with foliage stripped** so collar swell, normal blending, facet count, and bark grain continuity across the join cannot hide behind leaves.
- **Surface texture and colour value**: compare cuticle grain, venation, bark ridges, lenticels, crust zones, roughness, and saturation directly against the real photographs. Flag synthetic vector-painted curves, plastic sheen, oversaturated greens, scale jumps, or blocky pixels.
- **Diagnostic organs and attachments**: trace every leaf blade, compound leaflet, frond, blossom, berry, cone, sporophyte, or bracket shelf back to the stem or substrate through real 3D geometry (petiole, rachis, pedicel, scape, or callus). Flag X-crossed billboard cards, floating islands, or stems piercing thick wood.
- **LOD transitions and motion**: check detail steps, normal response, lighting, and wind motion in the target renderer rather than trusting software previews alone.

## Run falsifiable checks and report defects first

Do not ask a broad question such as "does this look ok?" Broad questions invite vague approval and hide broken seams behind good lighting.

1. Inspect the exported whole views and every close-up (`model.tags.inspect` or explicit 0.2–1.2 m frames) side by side with the real-world photographs and closest gold sheet.
2. Test each close-up against one falsifiable question tied to the real reference (for example: *"Compared to the real Athyrium filix-femina photo, do the pinnae read as delicate doubly-pinnate lacy blades on slender stipes, or chunky once-pinnate strips?"* or *"Are the blossoms sculpted 3D cupped petals with a calyx, or flat intersecting quads?"*).
3. Lead the report with confirmed defects: name the candidate image path, the real-world reference used, what the real photo shows versus what the candidate shows, and the code file and line driving the defect. Keep confirmed findings separate from unverified angles, hidden joints, or missing real-world references. Never pass a joint you could not see.

When handing a review to another agent, supply the candidate sheets, the real-world reference paths, the closest gold sheet, and the falsifiable questions — never your own conclusion that the asset looks good. State explicitly that reporting a failure is as expected as reporting a pass.

## Asset-type checks

- **Species**: request [all variants](../../landscapes/docs/extending.md) and check the measured width under each panel. Revisit every joint listed in `sheets[].misses`; a fallback detail aims at the nearest visible surface and can miss the intended organ. Software sheets show base colour, vertex tint, and cutout coverage — confirm normal response, wind, and grounding in the game.
- **Game materials and extensions**: use `doctor` to locate game-owned materials and props. Confirm that edits to [named material recipes](../../landscapes/factory/scripts/grove/README.md#share-a-biome-and-its-materials) leave placements intact, check surfaces on two slopes including a seam, and compare selected variants against the device's measured budget.
- **Props and embedded meshes**: run [`craft prop`](../../landscapes/factory/scripts/grove/README.md#inspect-an-asset-offline) before placing a game mesh. Read the contact polygon, check disconnected parts, and compare the pivot and silhouette across all supplied levels. Inspect foliage over both background colours; inspect ground and bark at the repeat seam under both light directions. Review roughness, normal direction, and emission under the fixed studio lights, and keep geometry acceptance, visual review, and rights decisions separate.
- **Lanterns**: for [trail lights](../../landscapes/factory/scripts/grove/README.md#light-a-trail), confirm every detail level keeps identical light positions, colour, intensity, and range. Inspect cast light on the nearest wall and ground in play, and compare a second view with `propLights` off in Thrum to isolate glare and shadows.
- **Rocks and fallen timber**: for [stone and logs](../../landscapes/factory/scripts/grove/README.md#take-a-rock-or-fallen-log), check `packed` in the `craft family` report for support at every level. Look end-on at fallen timber and along main rock ridges, compare both silhouette changes, and verify lighting and contact in motion.
- **Stock props**: compare [stock fixtures](../../landscapes/factory/scripts/grove/README.md#take-a-trail-prop) across recommended distances with `craft prop <name>`, including far silhouettes, light positions, and [transition sheets](../../landscapes/factory/scripts/grove/README.md#compare-prop-levels), then inspect the lowest-overlap angle in the game. A stock name alone does not establish rights to a game copy.

Open [references/tools.md](references/tools.md) when you need the exact offline sheet commands (`macro-inspect.mjs`), studio review CLI (`review`), or Thrum frame-tracing tools (`trace`, `retakes`, `footing`).
