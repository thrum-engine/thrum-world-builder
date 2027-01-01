# Reusable background cast

Use an existing **being** kit directly when an outfit and gait already fit the scene. The source recipes are small, validated JSON files under [examples/cast](../examples/cast). All work is local. This path leaves the portrait studio, sculpting pipeline and their workspaces alone.

## Drop into a public SDK project

Look up the kit by ID in the shared assets index. Copy the GLB and, if present, its sibling *.figure.ron* into the game's assets folder. The asset ID determines the generated art constant. One metre is one model unit, +Y is up, +Z is the authored forward axis and the origin is at the soles.

| ID | Body and gear | Walk speed | SDK gait drift |
| --- | --- | --- | --- |
| guide | Short sleeves, field glasses, waders, sun hat | 1.08 m/s | 3.22 mm |
| docker | Short sleeves, deck shoes, sun hat | 1.16 m/s | 3.07 mm |
| warden | Shell, field glasses, waders, watch cap | 1.11 m/s | 3.29 mm |
| boatman | Oilskin, scarf, waders, storm hat | 1.17 m/s | 3.10 mm |

Workers use the public Figure component. The entity's movement drives the gait. The GLB contains Idle (4.5 s), Walk (1 s), and Wave (2.5 s). Use the generated WAVE clip for a greeting. Both hands and head use the standard sockets. The sidecar names BACK on Spine2 and BELT on Hips for attached props. See [SDK Figures](../../../engine/book/figures.md) and [acting](../../../engine/book/acting.md).

Heron and egret use the public animated Model with Watch (5 s), Fish (3.5 s) or Fly (0.6 s). For a model travelling down local −Z use a 180° yaw. A fish strike reaches approximately 53 mm above the heron's footing and 28 mm above the egret's. Try a shallow shelf with 7–10 cm of water. Open wings span about 1.87 m and 1.57 m respectively. Game rules control the route and altitude.

## Change a loadout or reproduce a kit

Run from the studio checkout. In a separate Craft checkout set the SDK path explicitly for gait verification.

~~~sh
export THRUM_OFFLINE=1 CARGO_NET_OFFLINE=true
export THRUM_HOME="$PWD/projects/showcases/tmp/thrum-home"
export THRUM_BIN="$PWD/engine/target/debug/thrum"
cd world-builder/craft
.venv/bin/python -m thrum_pipeline.cast describe
.venv/bin/python -m thrum_pipeline.cast describe --family worker
.venv/bin/python -m thrum_pipeline.cast build workspace/marsh-cast
.venv/bin/python -m thrum_pipeline.cast verify workspace/marsh-cast --thrum "$THRUM_BIN"
.venv/bin/python -m unittest discover -s tests -p test_cast.py -v
~~~

Copy a preset, change the ID and edit its fields. The builder reads **--recipe** as an explicit path to the new JSON or to a published v2 being manifest containing the recipe. Repeat **--recipe** for a batch. Alternatively repeat **--only** with built-in IDs. Supplying neither selects all six presets.

~~~sh
.venv/bin/python -m thrum_pipeline.cast build workspace/port-cast \
  --recipe ../../assets/assets/wetland/docker/manifest.json
.venv/bin/python -m thrum_pipeline.cast review workspace/port-cast \
  --only docker --thrum "$THRUM_BIN" --cycle --master
~~~

The source recipe controls pigment, overlay, groom, headwear, shell cut, material colours, scarf, footwear and binoculars. The worker builder fits two bundled MakeHuman patterns to the measured body, hides covered skin and stitches the assembly into one skinned file. It solves the same gait targets for each actor's measured limb lengths. A changed height or stride must pass the contact gates again.

The wader recipe controls scale, neck, bill, legs, crest and plumage. Both species use the same wing and neck setup. The only importable builders are registered in [recipes.py](../thrum_pipeline/cast/recipes.py). A new family supplies a schema, a builder returning an Actor, source dependencies, family-specific movement checks and review views. The [skinned exporter](../thrum_pipeline/export/skinned.py) and [pose reader](../thrum_pipeline/verify/pose.py) share no assumptions about a worker, bird, scene or biome. The reader accepts the exporter's single-skin, translation-bind and shared linear-clock profile.

## Inspect and release

- A build writes a runtime payload and **build.json** under one directory per ID. Recipe, program and source digests control reuse. If a local file was edited, choose another folder or explicitly replace generated files with **--replace**.
- A review reopens the encoded GLB in Three.js and Blender, runs Khronos validation, compares dense vertices, and records joint, texture and mesh costs. The independent pose reader samples each key and the halfway point between keys. Checks cover loop closure, contact drift, sole clearance, the fishing strike and flight span. The public SDK probe runs in its own temporary asset folder and enforces a walk drift under 10 mm on level ground.
- Inspect **preview.png**, the six-panel catalogue sheet. **--cycle** adds **motion.png** with eight poses. **--master** saves an editable, packed **master.blend** and checks for Blender hygiene problems. Keep artist changes in a separate master before using **--replace**. Only runtime files, a preview and the licence are packaged.
- Compare the review and the input provenance before release. Supply the printed review SHA-256 for the inspected ID. A changed recipe, authored input or payload invalidates approval. A worker release requires a successful SDK probe. Grove revalidates the package and writes the canonical v2 manifest, budgets and index.

~~~sh
.venv/bin/python -m thrum_pipeline.cast release workspace/port-cast \
  --only docker --expect "$REVIEW_SHA256"
node ../landscapes/factory/scripts/grove/kit.mjs publish \
  workspace/port-cast/docker/kit.json --out workspace/port-catalogue
node ../landscapes/factory/scripts/grove/kit.mjs verify workspace/port-catalogue
~~~

The original generator, movement, textures and assembly use the Craft MIT licence. Worker recipes also rely on the checked-in CC0 HM08 data, MakeHuman system garments and faceunits01 described in the [source register](provenance.md). The release pins their individual SHA-256 values. No portrait captures, third-party motion clips or external generation services are used.

## Scope

These are dressed, game-scale population assets. Clothing, hair and pigment changes are baked before export. Rigid socket props can change in game. The worker rig is the 54-joint HM08 layout with eyes. Full character rig conversion, arbitrary animation retargeting, runtime garment layers, speech and close-up facial performances remain separate work. The bird clips do not provide ground navigation or takeoff physics. The gait checks cover a flat floor and do not certify slope or crowd behaviour.
