# Timber reference studies

Run from `world-builder/craft` with `THRUM_OFFLINE=1`. No provider is needed.
Use a close, flat crop with a clear grain direction and estimate the physical
width covered by the whole image. Give a width in metres even for a generated
reference. Keep objects, seams, sky and cast shadows out of the crop.

```sh
export THRUM_OFFLINE=1
module=thrum_pipeline.buildings.city.waterside
work=workspace/waterside/study-01
.venv/bin/python -m "$module.stock_study" \
  ../landscapes/factory/environments/grove/sources/drift.png "$work/swatch" \
  --span-m 1.48 --length-m 2.4 --face-m .16 --paint 245365 --age-years 17 --shelter .28
```

The example assumes the source covers 1.48 m. `--span-m` controls the scale of
the fibres. `--length-m` and `--face-m` describe the resulting cut. Omit
`--paint` to use the sample's median sRGB colour. An empty or incoherent crop
fails before it creates a job. Start a fresh directory for each study.

`study.json` records the source digest, dominant axis, directional coherence,
scale, seed and output hashes. The fresh and aged cuts share the same fibres
and fastener locations. Base colour uses sRGB. Normals and ORM use linear
channels, with roughness in green and metallic in blue. The maps describe a
finite board with dressed edges. They are unsuitable for tiling across walls.
Age, shelter, grain warp at knots and contact wear are procedural assumptions.
Only the orientation and fine variation come from the reference.

## Build and inspect

Swatch studies stay private. Production uses a separate path bound to the
approved Grove source and its SHA-256. A study cannot change the approved
sample. Timber buildings use the same fitting algorithm, assigning a metric
cut to each board before export. `master/building.json` reports stock hashes,
atlas budgets and the measured compression error of shared textures.

```sh
.venv/bin/python thrum.py asset waterside examples/assets/ferryhouse.json "$work/house"
.venv/bin/python -m "$module.porch_review" \
  ../../assets/assets/temperate/ferryhouse "$work/original"
.venv/bin/python -m "$module.porch_review" \
  "$work/house/kit" "$work/current" --against "$work/original"
.venv/bin/python -m "$module.porch_review" \
  "$work/house/kit" "$work/piles" --piles
THRUM_TEST_KITS="$PWD/../../assets" .venv/bin/python -m unittest \
  tests.test_waterside_timber tests.test_waterside tests.test_exposure
```

The matched views reopen the delivered GLBs, including the moving leaf.
`views.json` records the fixed cameras, sun, exposure, seed and input hashes.
`compare.jpg` shows both sides of each review. Add `--draft` to the build
command for geometry checks without the six-panel preview or publication
specification.

## Move a house to another water level

Use `site.unmarked` from `kit/scene.json` or `semantics.unmarked` from a v2
manifest when the gauge would be wrong at a new site. Both provide
`unmarked_limits`. Translate bed and high-water measurements into metres
relative to the finished floor. Check each surveyed pile in `tide.piles_xz_m`.
The bed must stay within `bed_min_m` and `bed_max_m`, and the peak water
must stay below `max_water_m`. These limits cover embedment and the existing
lowest brace and deck clearance. A different bed range needs a refitted
foundation. Always use the same detached door and hinge record.

The marked raised member retains the surveyed tide and its marine weathering.
`water_history.control` keeps the ruler for reproducible weathering replays.
The unmarked member omits datum-specific markings and growth. A landing also
has two available `unmarked_board` rows behind the desk. Use each `at` anchor
and `normal` in building coordinates to lay out current times within its
`size_m` box. There is no tide simulation inside the GLB.
