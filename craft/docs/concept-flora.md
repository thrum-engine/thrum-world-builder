# Grow a plant family from a reference leaf

Start with one isolated, face-on blade. The primary view constrains its shape, colour, stalk, surface grain and vein placement. Choose a growth form and a scale. A second construction view can constrain the silhouette of the whole specimen. The recipe grows one or more plants, each with a ground pivot, three mesh detail levels and painted wind weights.

## Run the offline examples

Run from the Craft checkout with the usual Craft virtual environment and Grove factory dependencies. The three source files are SHA-pinned, approved MIT concept studies from the Grove source library. Their records identify them as generated studies. The new candidates remain private in the concept workspace.

```sh
export THRUM_OFFLINE=1
D=workspace/concepts-plants/replay
mkdir -p "$D"
.venv/bin/python thrum.py asset recipes flora
for NAME in salal willow maple
do
  .venv/bin/python thrum.py asset make "examples/concepts/flora-$NAME.json" "$D" \
    --stage review --size 384 --samples 6 > "$D/$NAME-review.json"
  .venv/bin/python thrum.py asset make "examples/concepts/flora-$NAME.json" "$D" \
    --stage verify > "$D/$NAME-verify.json"
done
.venv/bin/python -m unittest tests.test_concept_flora -v
```

Open the returned `preview` and `comparison` first. The review reopens the Blender master and final GLB. The result also reports triangles, texture pixels, draws, bytes, cache keys, hit flags, timings and any exceeded budget. Change the budget without refitting. Change the review size or samples to rerender the same geometry.

### Look closely and check movement

```sh
NAME=willow
BUILD=$(node -p "require('path').dirname(require('./$D/$NAME-review.json').kit)")
.venv/bin/python -m thrum_pipeline.asset.concepts.flora.study "$BUILD" \
  --out "$D/$NAME-motion" --member a --size 448 --samples 5 --wind-frames 42
```

Open `review.png` for the whole plant, two grazing lights on the same blade, a gust and two reduced meshes. The optional `gust.webp` is a loop of independently posed and rendered GLB frames. Omit `--wind-frames` for the fast check. `wind.json` reports fixed root vertices and the largest measured blade-to-stalk gap over nine sampled poses for every detail level. It uses a prescribed lean, branch nod and tip flutter as an offline preview of the painted vertex weights. Check the actual SDK scene for runtime wind amplitude, switching distance, terrain penetration and shadows.

## Prepare a new reference

An input can be a single local PNG or a locked Reference Studio folder. For a lock, select `leaf-top`, `leaf` or `hero` as the primary slot. Include `"use": ["specimen"]` only if a separate whole-plant view is present. The specimen should be upright and isolated against transparency or a plain backdrop. Its sixteen horizontal width bands guide the crown. The leaf should fill the image with a little room around the margin, petiole below the blade, tip at the top. Do not include a ruler or a second organ inside the crop.

```json
{
  "schema": 1,
  "id": "bank-thicket",
  "family": "flora",
  "source": "references/blade.png",
  "span_m": 0.075,
  "size_m": [0.94, 0.74, 0.85],
  "options": {
    "form": "shrub",
    "arrangement": "alternate",
    "variants": 2,
    "texture": 512,
    "seed": 41
  }
}
```

| Input | Interpretation |
| --- | --- |
| `span_m` | Maximum blade width in metres, excluding the stalk. This is the scale anchor for the traced blade, even when the plant has a separate target height. |
| `size_m` | Target plant width, height and depth. The builder adjusts spacing between joints while preserving organ size. The adjustment is bounded between 0.68 and 1.42 times the grown spacing. Use the actual member dimensions when placing it. |
| `height_m` | Optional target height when there is no `size_m`. A rosette grows directly from the measured blade length with a short basal crown. |
| `form` | `tree` for a buttressed trunk with divided leaders, `shrub` for canes rising from a low stool, `rosette` for a basal cluster. |
| `tip` and `crop` | Use `up`, `right`, `down`, `left` or `auto`. Crop order is left, top, width, height in original pixels. A crop can select one blade in a contact sheet. |
| `arrangement` | `alternate` or `opposite` at each shoot. |
| `droop` | Controls downward curvature of the terminal shoots and blade tips. |
| `density`, `seed`, `variants` | Adjust bounded shoot density, reproduce a family, and choose one to five members. |
| `texture` | Square edge of the complete four-state atlas, 256, 512 or 1024 pixels. Each state uses half that edge length. |
| `delight`, `roughness` | Amount of broad illumination removal and base surface roughness. Reduce `delight` if a painted pigment gradient should survive. |

Use `--stage fit` for a cheap stop before growing branches. Check `measurements.json`, `source.png`, `gain.png`, `blade.png`, `blade-normal.png` and `blade-orm.png` together. The gain plate shows the applied logarithmic correction, neutral at mid-grey. Verify the stalk attachment at the first flare, fine teeth, holes and any lobes that extend below the attachment. Estimate failures usually improve with a tighter crop, corrected orientation or a simpler isolated reference. The plugin cannot infer botanical identity from prose, resolve an occluded leaf or reliably remove severe cast shadows.

## Inspect the delivered member

The Blender source is `master.blend`, with a collection per variant. Wood, petioles and blades are separate editable meshes. Select linked geometry to edit one organ. Stem bend, branch bend, flutter and phase appear as vertex groups. The embedded growth record preserves the dimensions and inferred assumptions.

In `kit/scene.json`, each member links its primary model and progressively lighter `lods`. Heights, bounds, root radius, crown base and conservative planting radius are metres. The three levels use one branching plan. Distant variants retain fewer shoot leaves, relax silhouette detail and enlarge selected remaining leaves to preserve coverage. The per-member `plant-study.json` entries beside the master include tier costs, collar verification and spacing scores. The spacing score is a placement heuristic. It cannot certify every leaf intersection.

Each GLB embeds base colour, tangent normals, occlusion, roughness and stalk or bark materials. Blades are curved, twisted and folded along a traced ridge. Fine serrations and perforations use an alpha mask. The underside shares its cuticle with the upper surface. Estimated vein height, age colour changes, insect damage, crown depth and motion remain authored approximations. The branch and leaf geometry comes from Grove's measured blade envelopes, wood collars and leaf spacing. The original source image, its illumination and the fitted materials remain separate.

The fitter samples stalk colour from opaque interior pixels before removing the stalk from the blade. It estimates stalk diameter from the median occupied row width. Check `petiole_srgb` and `petiole_diameter_m` under `observations.blade`. A thin or missing stalk gets an explicit fallback note. A blade that would intersect level ground turns at its bud. Check `studies.<member>.ground` in `plant-study.json` for bends and stalk extensions required to clear all three levels.

Every primitive has normalized byte `_WIND` values in stem, branch, flutter and phase order. Blade and stalk share the same position and wind paint at an attachment inside the visible cutout. Use the SDK's wind-aware foliage path. A generic glTF viewer will show a static specimen.

### Reference run

These are measured local costs for member `a` with the supplied recipes. Texture changes and alternate seeds can move the totals.

| Study | Height | Near leaves | Near triangles | Middle | Far | Draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Salal | 0.74 m | 339 | 30,526 | 9,084 | 5,271 | 3 |
| Willow | 3.30 m | 2,000 | 95,834 | 39,344 | 16,906 | 3 |
| Maple | 2.40 m | 888 | 81,934 | 21,112 | 12,238 | 3 |

The three sample recipes build five variants and fifteen models. Each standalone GLB contains its own textures for portability. Use fewer variants or a smaller atlas when storage dominates. Surface detail benefits from the 1024-pixel atlas at arm's length. Reserve the high tier for close views and inspect the far canopy at its intended screen size.
