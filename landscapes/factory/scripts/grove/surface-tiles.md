# Bake textures for procedural views

Use these two offline commands from `landscapes/factory/scripts/grove` to make texture layers for Thrum's
`Game::view_stream` or any consumer of linear RGBA8. Each command reads a JSON recipe, writes a raw binary
file and prints a JSON receipt to standard output. Failed jobs return a nonzero exit code.

## Make surfaces

```sh
node surface-tiles.mjs describe
echo '{"side":256,"seed":912,"tiles":["alloy","rock","ripples","cascade","foliage","glass","bark","cloud"]}' > surfaces.json
node surface-tiles.mjs surfaces.json surfaces.rgba > surfaces.receipt.json
```

Alloy, rock, ripples, cascade, foliage and bark give greyscale masks for tinting. Glass gives coloured windows.
Cloud has a soft transparent boundary for particles. Coordinates wrap, with samples taken at texel centres.
The seed is a safe integer and defaults to 1. Sides are powers of two up to 2048.

## Make foliage from a published kit

Install the dependencies locked in `factory/package-lock.json`. Set `THRUM_ASSETS` to the catalogue root
or use the standard adjacent checkout. The command reads the source kits without changing them.

```sh
echo '{"side":256,"tiles":[{"id":"cedar","variant":1,"view":3},{"id":"hemlock","variant":2,"view":5}]}' > trees.json
node kit-tiles.mjs trees.json trees.rgba > trees.receipt.json
```

The loader checks the published files against their manifest. By default the local species generator must
also match the kit. To keep shipping the same revision after a tool changes, set each tile's
`kitSHA256` to the digest in a previous receipt. The `kitSHA256(manifest)` helper also computes this
digest from the kit ID, licence and sorted file hashes. An updated catalogue may add metadata while
retaining identical files. A changed file or missing kit fails the bake. The receipt includes the digest
and the source licence. Keep each kit's licence with
the game.

Each layer uses the highest-detail model, the crown renderer's cutout integration and a fixed diffuse
light from the upper left. Set `view` to 0 through 7 for 45-degree steps from +Z towards +X. Variant and view
default to 0. Sides range from 32 to 512 in powers of two. Use `extent_m[0] / extent_m[1]` as the width to
height ratio of a rectangular card and `pivot_m` as its centre relative to the original model origin. Put
two cards at different angles for parallax, or use the full crown atlas for a relightable moving view.

## Upload or concatenate

Layers are square, in recipe order, with rows from the top. They have straight alpha, four bytes per texel
and no header or padding. Layer `i` begins at `i * side * side * 4`. Append either output to another of the
same side. Check that the **combined** array stays within the SDK limit of 64 layers and 32 MiB. Keep
the receipts with the recipe so a rebuilt game can check the length, SHA-256 and source revision.

```sh
node --test surface-tiles.test.mjs kit-tiles.test.mjs impostor.test.mjs
```
