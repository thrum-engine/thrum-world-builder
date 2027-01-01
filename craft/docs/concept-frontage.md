# A street elevation to a playable building

The `frontage` family takes one near-frontal reference and the real width of its facade. It measures the visible openings and compiles solid walls, recessed windows, an occupied ground floor, independent hinged doors and two closed street models. It runs locally on CPU. The output is a **private reference study**. It reuses surface detail from the input, including a legible shop sign where available. Keep the candidate out of the public catalogue.

## Reproduce the checked study

Start in `world-builder/craft` with the Craft virtual environment and Landscapes factory dependencies installed. The Ashwick recipe reads only the checked-in elevation JPEG. No modelling files, other views or provider are needed.

```sh
export THRUM_OFFLINE=1
job=workspace/concepts-street/my-terrace
brief=examples/concepts/frontage-ashwick.json
mkdir -p "$job"
.venv/bin/python thrum.py asset recipes frontage
.venv/bin/python thrum.py asset make "$brief" "$job" --stage fit > "$job/fit-result.json"
.venv/bin/python thrum.py asset make "$brief" "$job" --stage review --size 448 --samples 5 > "$job/review-result.json"
.venv/bin/python thrum.py asset make "$brief" "$job" --stage verify
.venv/bin/python -m unittest discover -s tests -p 'test_concept_frontage*.py' -v
```

For a single pass, run just the review command after creating the job. Review automatically completes missing stages. Verify checks a matching saved build, including the hashes and runtime audit. A changed recipe or builder needs a fresh build before verification. Work in a copy of the packed master when editing by hand. Changing a cached file in place invalidates its receipt.

The second recipe, [frontage-chandlery.json](../examples/concepts/frontage-chandlery.json), uses the original local waterside study at `workspace/waterside/quay5/review/street.png`. That private render is absent on a clean checkout. Use a different job directory when running it. The tests include an independent skewed two-storey control which needs no private cache.

## Start a new elevation

A minimal recipe can sit beside its image.

```json
{
  "schema": 1,
  "id": "market-hall",
  "family": "frontage",
  "source": "front.png",
  "span_m": 12.6
}
```

For a locked Reference Studio pack, set `source` to the pack folder and use a front construction slot such as `frontage`, `front` or `hero`. This builder uses only its selected primary image. The common workflow checks the reference digest and preserves any additional images separately. Use the width of the wall, measured between its two ends. Omit projecting trim and empty sky. Without a physical dimension the fit assumes a 10 m ridge and flags scale for review.

Use a clear upright view with sky or a flat contrasting background, visible grade, and repeating dark window openings. A minimum of 11 pixels per metre is required. Start nearer 50 pixels per metre for legible small trim. Before building, look at `openings.png` next to the returned `measurements.json`. Check the yellow bounds, numbered bays, storey and party lines, cyan sashes, green doors and pink stacks. Measurements live in `observations`. The metric cut list under `construction` includes the inferred `returns`. Review the assumptions before accepting the clearance and furnishing choices.

| Control | Interpretation |
| --- | --- |
| `span_m` or `size_m` | Physical wall width, or [width, height to main roof, depth] in metres. Chimneys may rise higher. |
| `options.crop` | [left, top, right, bottom] as fractions of the source. Keep all four limits of the building visible. |
| `options.quad` | Four normalized points, clockwise from the upper left. Use this in place of crop for perspective correction. |
| `options.door_columns` | One-based bay numbers from the left. A single override such as [2] moves the entrance without another image. |
| `options.depth_m` | Known lot depth between 3.2 and 32 m. |
| `options.roof`, `options.arcade`, `options.leaf` | Pitched or parapet, projecting arcade on or off, and panelled, planked or flush leaves. |
| `options.texture_px` | Width of the near atlas, 512, 1024 or 2048. Each more distant shell uses a smaller atlas. |

The estimator looks for repeated window rows, independent vertical boundaries and signed semicircular arch edges. It tolerates a hidden pane by borrowing the row and column evidence. Strong obliquity, glazed curtain walls, occluding trees, irregular bays and disconnected buildings can confuse it. Split the input into separate coherent frontages or mark its plane and entrance bays. The front opening centres come from the image. Rear windows, return walls, roof depth, inner partitions, joinery profile, desk or counter, and lighting are design inferences. Sky, strong highlights, cast shade and outlines of replaced details are suppressed during surface preparation. Inspect any residual baked contrast in the relights.

## What to place

The `kit` folder contains a v2 building candidate. The grounded local origin is at the centre of its floor, +Y up, +Z to the street. Grove reads `scene.json` for `site.footprint`, projected frontage, entrance, lights, detached leaves and access. Use `frontage.glb` with its leaves for entry. Keep the sealed `street.glb` and `distance.glb` for non-interactive sites. Avoid switching a live room to a closed shell. Glazing is opaque and upstairs is exterior scenery. A lot solver should use the measured entrance offset and allow the additional side mouldings and rear pipes visible in the model bounds.

Each building shell uses one indexed draw. Each movable leaf is one further draw. The material atlas packs diffuse colour, tangent-space normals, roughness and metalness. The hero includes a small light mask on the opal diffusers. The far shell projects the rebuilt trim back onto reconstructed masonry without scene lighting. The packed Blender master retains separate objects for wall sections, sashes, rails, interior fittings and door hinges.

| Input | Storeys × bays | Doors | Hero / street / far triangles | Hero bytes | Front silhouette overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ashwick, 32.2 m | 4 × 13 | 5 | 31,694 / 9,364 / 320 | 4,889,276 | 99.2% |
| Chandlery, 6.4 m | 2 × 3 | 1 | 7,146 / 1,962 / 84 | 1,369,464 | 93.8% |

These are local offline measurements from a 448 px, five-sample review. The terrace adds five 840-triangle leaves. The shop adds one 232-triangle leaf. Fitting and compilation together took about 3.7 and 2.4 seconds respectively on this machine, excluding photographs. A second verification reused both fit and build. Silhouette overlap measures only the aligned outer outline. It gives no assurance about detail, depth or lighting.

`proof.json` beside `master.blend` records GLB costs, room lights and direct geometry samples. Both buildings passed a two-degree sweep from 0 to 90 degrees, closed and open rays through a 0.64 × 1.86 m body envelope and walking support samples. The test covers the immediate entry path. Check the actual SDK character controller, full room, outside terrain and door swing in the game. Scans through 47 and 5 window openings measured 144 mm glazing depth. Median centre displacement from the fitted image boxes was 20 and 16 mm at 20 mm sampling. This measures how accurately the fit transfers into runtime geometry. The true building dimensions remain unknown.

Each terrace unit has two hanging diffusers and a reading lamp. The SDK converts their 370 and 31.8 candela to approximately 4,650 and 400 lumens per fixture. Studio illumination is approximate. Test the transition from sunlight through the door with the target game's exposure settings.

## Check the doors, interior and two sun directions

This optional inspection uses only the saved candidate, its fitted front image and CPU Cycles. It produces a contact sheet and an independent two-way edge-distance report at the calibrated scale. Orange edges in `lines.png` come from the source, blue from the mesh and white from both. The service and right views photograph the inferred geometry. Use a new empty destination name for each run.

```sh
.venv/bin/python - "$job/review-result.json" "$job/angles" <<'PY'
import json
from pathlib import Path
import sys
from thrum_pipeline.asset.concepts.frontage.relight import render

report = json.loads(Path(sys.argv[1]).read_bytes())
measurements = Path(report["measurements"])
render(json.loads(measurements.read_bytes()), Path(report["kit"]).parent,
       Path(sys.argv[2]), size=832, samples=5, source=measurements.parent / "front.png")
PY
```
