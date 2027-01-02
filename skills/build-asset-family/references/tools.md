# Sources and production

Keep a [local species module](../../../landscapes/factory/scripts/grove/README.md#grow-a-game-local-species) in `world/species/<id>.mjs`. Choose a new alphanumeric ID, model every variant at three decreasing detail levels and pin any custom cutout. Use `asset <id>` and `review <id> <id>-0` on trusted game code. Check the first form before extending the family.

Search with `node tools/grove.mjs list`. `asset fir` or `asset my-brief.json` produces standalone GLBs at several detail levels. `review fir fir-2` inspects the actual interchange. The [manual](../../../landscapes/factory/scripts/grove/README.md) explains the recipes, costs and delivery.

Fix a recurring issue in the source or recipe so all placements benefit. The kit’s `production.md` identifies weak spots. A game can set `familyBudgets` down to one detail level so a bad replacement fails even on a cache hit. `revisions` compares rebuilt shapes and `workload` tests their cost across a Thrum walk. `continuity --pixels` finds abrupt switches and gives you matched views for the game.

Use local geometry, Blender and the game’s existing assets where they fit. Nano Banana can supply a pigment study, transparent silhouette or reference variation. Tripo can provide a useful starting mesh from text or images. Generated surfaces need scale, material and geometry checks. Estimated relief is a visual approximation.

`doctor` reports local capabilities. Connected Tripo Studio access depends on this session. Keep paid generation intentional, private inputs local unless authorised, and selected outputs with their prompt, provider, rights and job identity. A rebuild should reuse them without credentials.

## Looking closely

- `factory/scripts/grove/macro-inspect.mjs` renders whole views, bare-wood joins and every `model.tags.inspect` close-up offline from the generated meshes and textures, and counts detached pieces.
- Its sheets show base colour, tint and cutouts only. Judge normals, wind and grounding in the game.
- For something suspect in Thrum, `trace` turns a frame and a point into an ID estimate and suggested views, `retakes` separates review and stress cameras for comparing builds, and `footing` finds a tree at risk of floating on a slope.
