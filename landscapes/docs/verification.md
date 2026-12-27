# What the screenshots show

The [gallery](../README.md) uses actual 1280 × 720 Thrum output. The original River Bend and Cinder Reach captures predate the repository split. The two trail views come from the starter study below.

| Capture | Host | Point of comparison |
| --- | --- | --- |
| [River](images/river-bend.png) and [bank at dusk](images/woodland.png) | Chrome WebGPU | Live river walk, captured with the sunset study |
| [Before](images/host-before-metal.png) and [after](images/host-after-metal.png) | Metal offscreen | Same controller at tick 60, in a clean host |
| [Bank](images/bank-metal.png) and [Cinder](images/cinder-metal.png) | Metal offscreen | Forest frame 450 and basin frame 477 |
| [Cinder basin](images/host-cinder-webgpu.png) | Chrome WebGPU | Clean host at tick 60 |
| [Sundial Canyon](images/sundial-canyon.png) | Metal offscreen | Opening view on the dry wash, default light |
| [Kestrel Tarn](images/kestrel-tarn.png) | Metal offscreen | Opening view from the meadow, `--light golden` |

## Keep concurrent captures independent

Two games can share `GROVE_CARGO_TARGET`. Their native players, browser modules and publication readers have distinct Cargo targets for distinct builds. [The build helper](../factory/scripts/grove/thrum-cargo.mjs) retains a private copy under the program's SHA-256 before preparing the scene or running `wasm-bindgen`. The digest on a native still receipt is `consumer.binary`. Compare its `sources` map as well as the compiled digest when investigating a change.

To check isolation, use separate temporary games with a common build cache. Change one shader in the second game. Build both players before rendering either. Render the same submitted scene with the first player, then the second, then the first again. The first and last should agree on a deterministic host. Confirm that the middle view actually changes. [The automated checks](../factory/scripts/grove/thrum-cargo.test.mjs) also replace the shared output after compilation and check that the retained copy stays intact.

For [larger stills](../factory/scripts/grove/README.md#evidence) the offscreen runner returns each frame to the engine before submitting the next. One staging slot and one image lease fit a 3840 × 2160 capture within the default readback allowance. Compare `summary.extent` with the requested size. Image dimensions alone cannot establish frame rate or internal shading resolution.

## Compare the four starters

The [starter study](../factory/scripts/grove/integration/starter-study.mjs) creates a new game from the installed templates. By default it exercises the canyon and lake. Use `--all` for all four worlds. The short pass below needs no external engine and retains the maps and survey measurements, including [the canyon blueprint](images/sundial-map.png).

```sh
mkdir -p tmp/evidence/starters
npm run scratch -- sh -ec '
  node factory/scripts/grove/integration/starter-study.mjs "$THRUM_RUN/study" --plan --all
  cp -R "$THRUM_RUN/study/proof/." tmp/evidence/starters/
'
```

To exercise the installed version, set `KIT` from the [game guide](../factory/scripts/grove/README.md#install-into-an-existing-game) in the receiving game, then run `export KIT="$PWD/$KIT"` before returning to this checkout. Substitute `"$KIT/integration/starter-study.mjs"` for the script above. Replace `--plan --all` with the desired test. Use a fresh directory per run.

| Flags | What is exercised |
| --- | --- |
| `--metal --all` | Cook and check every world. Capture the developer’s viewpoints. Walk to each new camp and repeat the route through the fork to the far end. |
| `--browser` | Open each new world on Chrome WebGPU, inspect its cameras and move with simulated keyboard input. Can run alongside `--metal`. |
| `--godot` | Build a separate Godot game. Run its stock character and terrain checks, then traverse each new trail and camp spur in both directions. |
| `--visits` | Test the [game's ordered stops](../factory/scripts/grove/README.md#check-a-directed-walk) with the actual player at a sprint and a walk. Use `--all` for all four worlds, adding `--godot` for the separate Godot game. |

With [Grove 3276589](https://github.com/ryannel/thrum-environments/commit/3276589e4357a102d61761100aac0ea67ec0a69b) and [Thrum d947b9d](https://github.com/thrum-engine/thrum/commit/d947b9d449db29845bc44a2c4049d27a7ff822bc), all 29 Metal images had zero clipped pixels. The river and lake simulations were active in all 20 wet views. The nine canyon views used no water. The following figures are MiB. The texture totals include all ASTC4x4 levels and both live cover textures. Geometry includes peak live pages and fixed cover buffers. The upload column adds the largest scene and cover transfers even if they occurred on different frames. River Bend's upper bound had just 2,888 bytes to spare.

| Starter | Metal views | Textures / 64 | Geometry / 96 | Upload upper bound / 8 |
| --- | ---: | ---: | ---: | ---: |
| River Bend | 7 | 63.930 | 56.236 | 7.997 |
| Cinder Reach | 5 | 63.770 | 42.254 | 7.832 |
| Sundial Canyon | 9 | 61.307 | 22.831 | 7.841 |
| Kestrel Tarn | 8 | 63.936 | 30.419 | 7.968 |

These are asset costs. They exclude render targets, driver allocations and the rest of the game. Chrome 159 WebGPU passed 41 inspector views and 2.85 m of keyboard movement in each world. The RGBA8 and cover textures used 110.308, 109.114, 107.400 and 110.714 MiB respectively, against 112 MiB. Chrome logged a warning about a draw with zero instances. The inspection measures correctness and memory. Use a [timed walk](#compare-live-webgpu-walks) to judge playback speed.

| Walk | To camp in Thrum | Via camp to the trail end in Thrum | Out and back in Godot | Grounded movement ticks in Godot |
| --- | ---: | ---: | ---: | ---: |
| Sundial Canyon | 51.59 m | 124.09 m | 270.77 m | 9,164 / 9,164 |
| Kestrel Tarn | 58.32 m | 89.89 m | 202.25 m | 6,834 / 6,834 |

Thrum starts at the opening camera and plans a walk through the supplied waypoints. Both circuits completed with zero blocked steps or wading. The [Godot 4.5.1 test](../factory/scripts/grove/integration/host/trail.gd) follows each knot from the trailhead, visits camp on both legs, then returns to the start. All 324 physical rays across the pads met the expected surface within 1 mm, with 25 terrain pages resident at peak. These walks cover the authored trails. Off-trail play still needs visual and physical review.

### Check every requested stop

The installed `--visits` test runs `physics --map` at both speeds. Open `proof/<world>-walk-visit.png` and `proof/<world>-sprint-visit.png`. Read `steps.json` under the same world and speed prefix. It holds the initial foot followed by one entry per fixed tick. Check that the measured line stays on the intended side of each obstacle and reaches the right bank on the return. The [map tests](../factory/scripts/grove/visit-map.test.mjs) cover a circuit over raised ground, repeated stops, pagination and changed heights.

The camp walks above include the corrections to route smoothing. The standard `visit` lists exercise a different contract. The player has to enter each disc in order. Check the horizontal distance from `arrival.at` to `target` against `tolerance`, then look at `arrival.tick` in the physics trace. Keep the final stop even if it returns to the opening. A stop with `arrival: null` is outstanding.

Run `--metal --all --visits` and `--godot --all --visits` in separate fresh runs. The Thrum starter runs on d947b9d reached all 32 stops at both speeds with zero blocked steps. At a sprint, each recorded arrival tick and both coordinates matched Chrome 159 WebGPU exactly, including the final ticks below. Match the fixed physics steps. The number of frames displayed can differ.

| Thrum walk | Stops | Sprint ticks | Walk ticks | Sprint distance |
| --- | ---: | ---: | ---: | ---: |
| River Bend | 6 | 1,447 | 4,030 | 119.63 m |
| Cinder Reach | 6 | 1,470 | 4,075 | 121.02 m |
| Sundial Canyon | 10 | 1,022 | 2,837 | 84.18 m |
| Kestrel Tarn | 10 | 921 | 2,555 | 75.83 m |

The sample Godot player reads its own `.godot.json` stops. On a sharp change in slope, the round foot can hit a steep triangle while standing on walkable ground. The player checks all contacts in the slide, the next foot grade and the configured step height. It tests the upward and forward sweeps before climbing a low terrain lip. Downhill it can use the contact angle for a single floor snap on the height map. Decks and props keep their own collision behavior.

## Check detail transitions against Thrum

The [tier study](../factory/scripts/grove/integration/tier-study.mjs) compiles the tier selector from a trusted local Thrum checkout in a temporary directory. It supplies known projected heights to the Rust selector and the offline replay. Run it from the tools checkout with `THRUM_ROOT` and `rustc` set up.

```sh
npm run scratch -- node factory/scripts/grove/integration/tier-study.mjs
```

Against [Thrum 822bd8f](https://github.com/thrum-engine/thrum/commit/822bd8fe4f97d0acee6c1136e00b633a391b15ee), all 112,000 admission decisions agreed. The maximum difference in the three normalised 16-bit values for coverage and root fade was one unit. This exercises shared geometry tiers, shorter banks of close plants, overlapping blends, instant and gradual transitions to a crown atlas and distant trees with only an atlas. It isolates the selector from camera matrices, GPU clipping and wind.

For a real camera path, run `node tools/grove.mjs workload "$TAKE" 42` with the directory from a native film. The tool matches the motion to its original counters by file hash, submission number, eye and target. On the 48-second Kestrel Tarn walk and the 54-second Sundial Canyon walk, the sum of absolute errors divided by the recorded foliage triangle total at the same 42 frames per game was as follows.

| Replay model | Kestrel Tarn | Sundial Canyon |
| --- | ---: | ---: |
| Previous camera-depth estimate | 7.50% | 13.80% |
| Radial estimate with tier blending | 0.38% | 0.43% |

These are triangle estimates for the main camera. A frame's visual error and rendering time need separate measurements. `continuity "$TAKE" --pixels` estimates how many pixels changed their nearest placement as the selected geometry changed. Inspect the corresponding frames. The generated held views isolate complete meshes and can exaggerate the change between consecutive frames.

### Recheck a specific transition

For the original measurement, use [Grove 80b9e50](https://github.com/ryannel/thrum-environments/commit/80b9e50c7a44424b6fc5e7a9140e064ad7b411eb) with Thrum 822bd8f. Later starters have a different mountain survey. In the Kestrel Tarn starter, record `native alpine film --duration 48 --walk --light golden`. Repeat with `--settings` pointing to a copy of the same Thrum settings with `metal.crownBlend` set to 0. Keep the two output directories as `BLEND` and `CUT`. The following comparison keeps the recorded camera and the surrounding scene in the test.

```sh
KEY=9869124302949784516
node tools/grove.mjs continuity "$CUT" --pixels --frames 144 --site "$KEY"
node tools/grove.mjs continuity "$CUT" --pixels --frames 144 --site "$KEY" --against "$BLEND"
```

On the 1280 × 720 walk at 30 captured frames per second, the estimated change at this site fell from 1,097 pixels to 6 at frame 144. Over the entire walk, the largest single step from a crown atlas to a mesh fell from 1,097 to 13 pixels. The blend spreads the change over more frames. The total across all detail changes rose from 869,789 to 870,759 pixels. All 1,440 camera poses matched. The engine reported 0.29% more foliage triangles on average and at most 12 crowns drawing both versions in one view. Live throughput needs a separate browser or native measurement.

### Compare live WebGPU walks

Use the same physical machine and Chrome build. Finish the route on each run. Give the four capture directories to `compare` in run order. For example, when comparing two extracted playtests of Kestrel Tarn, run these commands from the game with the installed tools.

```sh
node tools/grove.mjs browser alpine measure --against "$BEFORE" --benchmark 1250
node tools/grove.mjs browser alpine measure --against "$AFTER" --benchmark 1250
node tools/grove.mjs browser alpine measure --against "$AFTER" --benchmark 1250
node tools/grove.mjs browser alpine measure --against "$BEFORE" --benchmark 1250
node tools/grove.mjs compare "$RUN1" "$RUN2" "$RUN3" "$RUN4"
```

The default pace is a sprint. Use `--walk` with a larger callback count for the normal walking pace. Callbacks depend on the machine. Increase the count if the controller does not reach the final knot.

In the Kestrel Tarn sprint on Chrome 159 and Thrum 822bd8f, the player travelled 75.53 m. Each of six pairings matched all 917 fixed steps through arrival. Some quarters of the old recordings had no common submissions at all. The new [comparison tests](../factory/scripts/grove/browser-compare.test.mjs) cover disjoint submissions, altered cameras between submissions, missing steps and lost contact. Only submitted frames contribute to measured throughput. Inspect `paired` and repeat variation before drawing conclusions about performance.

### Compare fixed render settings

These are observed Chrome 159.0.8154.113 WebGPU submissions per second over the moving 15–97% of a sprint at 1280 × 720, with Thrum d947b9d, RGBA8 and recording disabled. Chrome withheld the device name. These measurements predate the change to retain tight stops. All 15 pairs matched 917 fixed steps at Kestrel Tarn and 1,022 at Sundial Canyon. Repeat the test on the target hardware.

| Browser settings in run order | Kestrel Tarn | Sundial Canyon |
| --- | ---: | ---: |
| Full detail at 100% | 11.21 | 20.02 |
| Economy sky at 100% | 13.78 | 21.90 |
| Economy sky at 75% | 16.47 | 25.19 |
| Economy sky at 50% | 20.83 | 29.68 |
| Economy sky at 67% with balanced foliage | 19.28 | 27.45 |
| Full detail at 100% again | 11.29 | 20.00 |

Set `browser.adaptive` to `false`, vary `browser.economy` and `browser.percent` and keep `browser.detail` at `"quality"` except for the `"balanced"` run. The two full-detail repeats bracket a single pass at each other setting. The faster 50% pass lost fine grass detail. These runs do not establish a sustained 30 Hz profile. Offline films sample a fixed simulation clock.

## Compare survey views

Use `--plan --all --perspective` in the starter study and `--plan --edit --crossing --perspective` in the layout study. Each run times the ordinary blueprint separately. The [perspective study](../factory/scripts/grove/integration/perspective.mjs) compares the map bytes and all non-camera measurements, checks the specified camera order, reconciles the pixel counts and verifies the retained files in `proof/<world>-survey`.

The four installed starters yielded 4, 5, 9 and 8 views respectively. River Bend uses its four terrain cameras at this stage. The game can select additional landmarks after population. Both crossing layouts had 37 survey cameras each. Every fitted placement appeared in at least one view, including the assembled walkway in each game (66 placements at River Bend, 63 at Cinder Reach).

`visible` counts a placement when it owns a pixel centre after depth testing. A single visible fragment doesn't establish access or prove that the entire structure is clear. Review a player's approach and the ground contacts, then repeat in the host. For a small edit, supply just the affected cameras in [a settings file](../factory/scripts/grove/README.md#see-the-survey-from-the-ground).

## Repeat the layout study

The [layout study](../factory/scripts/grove/integration/layout-study.mjs) creates a disposable Thrum game with River Bend and Cinder Reach. A switchback reaches a rotated pad above a meadow. A road follows the cliff past a group of seven boulders. Across the river, a stream splits around a gravel bar beside an isolated pond.

Run the blueprint pass after `npm run setup`. This example saves the two maps before the temporary game closes.

```sh
mkdir -p tmp/evidence/layout
npm run scratch -- sh -ec '
  node factory/scripts/grove/integration/layout-study.mjs "$THRUM_RUN/study"
  cp -R "$THRUM_RUN/study/proof/." tmp/evidence/layout/
'
```

Add `--check` to the study command for the delivered terrain, contact and device budgets. Use `--cold` to shift just the pond by 1.5 m, require both reused and rebuilt pages, then compare every product file with a clean build in reverse page order. With the [Thrum prerequisites](../factory/scripts/grove/README.md) configured, `--metal` delivers both games and checks the rendered stills for clipping. The saved folder includes the recipes, cameras, maps, results and any requested captures. Every mode verifies that the held tree file is unchanged.

At [72bf816](https://github.com/ryannel/thrum-environments/commit/72bf816) with [Thrum 822bd8f](https://github.com/thrum-engine/thrum/commit/822bd8fe4f97d0acee6c1136e00b633a391b15ee), `--cold --metal` produced these results. The command timed each blueprint in a fresh Node process. The two sets of eight stills had zero clipped pixels and active water in every shot.

| Study | Blueprint | Reused pages | Rebuilt pages | Clean reverse build | Shallowest stream centre |
| --- | ---: | ---: | ---: | --- | ---: |
| River Bend | 1.43 s | 366 | 18 | Byte-identical | 0.672 m |
| Cinder Reach | 1.24 s | 250 | 30 | Byte-identical | 0.667 m |

To preview a richer layout without making a kit, use `--plan --embed`, `--plan --lines` or `--plan --walls`. These produce both maps, the surveys and the Thrum camera and route settings. The cameras use the surveyed pad elevation. Omit `--plan` to import the actual meshes and check contact.

### Check a game-owned structure

Add `--embed` to replace the pad with a [test shelter](../factory/scripts/grove/integration/refuge.mjs). The study builds one textured GLB from local ingredients, saves it under the game, and runs `embed` and `check` for both worlds. The 5.4 × 4 m wall line leaves a 1.6 m door. Try moving the path end through a jamb or lowering the lintel across the opening to exercise rejection. The GLB and placement manifests are retained with the proof.

With `--embed --metal`, inspect the approach, footings, threshold, interior and back wall. The study also plans a path ending inside and checks packed grass, gravel and fallen needle records against the footprint and apron. The first paired run with Thrum 822bd8f had zero clipped pixels across 32 views. Each model had 788 distinct contact positions within 1 mm of the delivered ground. The texture column counts the actual Metal projection. The mesh column is the shared preflight estimate. Each game retains its own budget.

| World | Shared mesh bytes | ASTC4x4 bytes | Wall-side plants and debris | Fine placements crossing the footprint or entry |
|---|---:|---:|---:|---:|
| River Bend | 44,355,512 | 67,019,088 | 189 | 0 of 195,814 |
| Cinder Reach | 15,010,596 | 67,042,480 | 178 | 0 of 59,835 |

One view in each game kept the water simulation idle with the water offscreen. The camera check found no missed visible water. On Godot 4.5.1 headless, nine rays crossed the opening and twelve stopped on the jambs and walls in each map. This tests physics separately from visual review.

### Fit and traverse the rails

Use `--lines --cold --metal` on the same command to include the shelter, a two-rail fence beside the road, another following the contours and a pair of freestanding signs. The command keeps the GLBs and the blueprint stations alongside the delivered transforms. It compares post and rail counts to the plan, verifies ground and joint tolerances, checks fine cover at every base and routes a player through the riverside opening into the shelter.

In the paired study with Thrum 822bd8f the results were as follows. Clearance is a lower bound over the full pitched section of each beam. Burial measures the deepest corner of an upright post, including the 1 cm seat on the low side.

| World | Posts including signs | Rails | Deepest burial | Least clearance | Shared mesh bytes | ASTC4x4 bytes |
|---|---:|---:|---:|---:|---:|---:|
| River Bend | 19 | 26 | 90 mm | 322 mm | 45,249,096 | 67,019,088 |
| Cinder Reach | 20 | 28 | 141 mm | 392 mm | 15,954,500 | 67,042,480 |

The installed, offline run produced 22 unclipped Metal views per game. Its reverse cold builds matched byte for byte. The pond edit reused 366 of 384 pages in River Bend and 250 of 280 in Cinder Reach. None of the 194,822 and 60,017 fine placements respectively crossed a post, wall or apron. Both planned routes were just over 62 m long.

Separate review runs with extra close cameras checked 27 Metal stills and 30 Chrome WebGPU views per game. No Metal view clipped. In Godot 4.5.1 headless, 108 rail ends reconstructed from the engine mesh bounds and transforms met their target positions within 0.006 mm. All 81 rays across rail sections hit collision and 12 rays through the openings passed. For a different game, repeat on both sides of each gap, at the tightest turn and where the slope changes fastest.

### Check a stepped retaining wall

Use `--walls --cold --metal` for the same route with a retaining wall below the shelter. The fixture alternates two pier meshes and three panel meshes. Inspect the base at the low corner, the joint where the direction changes and the view over the coping. A taller pier should finish above both adjoining panels. The minimum seat measures the shallowest burial across the entire base. Exposure measures the least height above the ground under a module.

| World | Piers | Panels | Minimum seat | Minimum exposure | Shared mesh bytes | ASTC4x4 bytes |
|---|---:|---:|---:|---:|---:|---:|
| River Bend | 7 | 6 | 940 mm | 411 mm | 49,306,632 | 66,838,928 |
| Cinder Reach | 6 | 5 | 606 mm | 318 mm | 19,369,412 | 67,026,288 |

The offline study on Thrum 822bd8f captured 26 unclipped views per map. Both cold builds matched. None of the 194,851 and 60,049 fine placements crossed a base or the entrance. A separate Chrome WebGPU pass with extra cameras reported no issues in 36 views per game.

For physics, set `GODOT_BIN` to a Godot 4 editor and run the study in a new directory with `--godot`. It includes the walls, rails and shelter. The [headless check](../factory/scripts/grove/integration/host/footing.gd) reads back the engine meshes and transforms. It compares the joints, checks ground along both edges and the centre of each panel, and casts rays from both sides. A collision with the adjacent panel fails the check even if it would block the player. The first paired run on Godot 4.5.1 found 66 correct panel hits, 81 rail hits, 24 wall hits beside the door and 30 clear rays through doors and gates.

### Measure a stepped pad

Use `--plan --terraces` for the outline and approach. Use `--terraces --cold --metal` for the shelf, shelter and retaining wall, with a second build in reverse page order. Use `--terraces --godot` in a separate run for physics. The fixture steps down outside the western wall of the shelter, turns the retaining wall back into the bank at both ends and limits adjacent panels to one course of height change.

| World | Shelf width | Below floor | Full triangles | Checked positions | Wall panels | Minimum seat | Minimum exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| River Bend | 2.05 m | 1.35 m | 3 m² | 65 | 9 | 745 mm | 673 mm |
| Cinder Reach | 1.50 m | 1.73 m | 3 m² | 65 | 6 | 1,136 mm | 1,034 mm |

The two layouts have different yaw and alignment with the survey grid. Area counts complete level triangles before placing the masonry and ground cover. Across both games Godot 4.5.1 checked 315 base positions, 30 wall joints and 90 panel rays. All rays hit their intended panel. All 12 gate rays and 18 doorway rays passed through.

The offline installation reproduced both edited worlds byte for byte with page order reversed. It reused 366 of 384 pages at River Bend and 250 of 280 at Cinder Reach. None of the 58 Metal views clipped. Shared meshes used 52,802,664 and 21,124,004 bytes respectively. ASTC textures used 66,838,928 and 67,026,288 bytes.

### Walk across a side channel

Use `--crossing --plan` to survey both banks. Use `--crossing --cold --metal` to build and check the same crossing in two installed games, including a player route over both flights. Use `--crossing --godot` in a separate run with `GODOT_BIN` set. [The game recipe](../factory/scripts/grove/integration/crossing.mjs) places the bridge 2.6 m farther downstream in River Bend to leave room for a retained tree. [The timber generator](../factory/scripts/grove/integration/refuge.mjs) supplies five boards and an upright timber. The guard reuses the fence post and rail.

Each deck is 10.596 m long with 35 boards, 14 piles, 14 guard posts and 24 rails. The clear width is 1.15 m. The greatest rise between treads is 107.5 mm. The three vertical probes per tread on the assembled GLB found at most 0.501 mm difference from the player surface, including the raised nail heads.

| World | Ground samples | Smallest gap over soil | Least pile burial | West step | East step | Godot grounded ticks |
|---|---:|---:|---:|---:|---:|---:|
| River Bend | 1,745 | 99.4 mm | 1.449 m | 100 mm | 130.5 mm | 833 / 833 |
| Cinder Reach | 1,746 | 100 mm | 1.539 m | 100 mm | 130.0 mm | 833 / 833 |

Godot 4.5.1 cast 105 rays at the physical treads per world and drove a capsule from bank to bank in both directions. The Thrum physics runs each travelled 13.50 m from the west bank with zero blocked steps or wading. Check movement using the fitted guards. A half-metre navigation grid alone misses the first bend. The solver now connects the deck centreline to the grid and applies the same collision and footing tests to every edge.

Reversing the page build order in a fresh offline install reproduced all checked files byte for byte. The pond edit reused 366 of 384 pages at River Bend and 250 of 280 at Cinder Reach. All 74 Metal views were clear of clipping. Shared meshes used 56,392,200 and 24,713,540 bytes respectively. ASTC textures used 66,838,928 and 67,026,288 bytes. Both standalone WebGPU exports passed 35 captures each after unpacking, including two manual movement checks apiece. The browser chose RGBA8 on Apple silicon. These texture sizes apply to ASTC only.

### Compare stone and fallen timber

```sh
node --test factory/scripts/grove/stamps.test.mjs
node cli/scratch.mjs sh -c 'node factory/scripts/grove/integration/stamp-study.mjs "$THRUM_RUN/study"'
```

Add `--against DIR` after the study directory for a read-only comparison with an existing library. The [study](../factory/scripts/grove/integration/stamp-study.mjs) also accepts `rock` or `windthrow` to check just one family. Save selected evidence from `proof` before the temporary run ends.

The installed study compared all 48 packed GLBs with fresh exports, including their tangent frames and embedded textures. All 96 views hit the intended surfaces. Every level had one connected assembly. The [silhouette test](../factory/scripts/grove/README.md#compare-prop-levels) measured 32 changes at 11 angles each. The minimum overlap was 95.387% for rocks and 95.381% for logs. Review the end views at 18 m. A small change in branch width can account for much of the remaining difference.

The combined geometry occupies 808,580 bytes for stone and 3,225,544 bytes for timber. Compare `proof/stamps.json` and the individual product receipts. Check the complete families, reversed stone order, two log selections, a single stone and a world with its own gneiss gain. All seven cases must produce identical files and reports with and without the library. The last two must use the game's own bake.

### Compare a trail kit with an offline build

Run `node --test factory/scripts/grove/prop-kit.test.mjs`. The test publishes a temporary three-level lamp, compares every game GLB with the offline result and checks edited files, stale generators, a damaged texture and conflicting names. Run `craft prop` on the game copy to check the actual extracted mesh, including the coordinates on pieces with no current texture.

The lantern uses 153,824, 43,128 and 24,400 bytes of packed geometry. Each level has one supported assembly, two points and no open or non-manifold edges. The studio inspects six views at each level. The layout study takes the lamp from `prop waylamp --as waylamp` and keeps the product receipt with its captures.

Run the [stock study](../factory/scripts/grove/integration/prop-study.mjs) in a new directory. It compares all 40 installed files for eight props, reopens all 24 levels and inspects 16 [silhouette changes](../factory/scripts/grove/README.md#compare-prop-levels). The smallest overlap was 96.15% for the handrail viewed end on at 27 m. The wireframe and shader are outside the coverage measurement.

```sh
node cli/scratch.mjs sh -c 'node factory/scripts/grove/integration/prop-study.mjs "$THRUM_RUN/study"'
```

Supply `--against DIR` after the study directory for a read-only check of an existing asset library. Look in `proof/props.json` and the individual review folders. Pass `--stock --edit --cold --metal` to the layout study to fit the guard posts, rails, marker, piles and three treads to both biomes. Repeat with `--stock --edit --lamps --godot` for ground and light checks. The layout study retains the standalone receipts alongside the assembled GLBs.

The stock crossing adds 18 drainage joints between the 19 boards of the level span. Check for `boardGap: 0.008` and `joints: 18` on the survey and in `walkways[]` after delivery. Each assembly checks the 105 board heights and casts 162 additional rays into the openings. Inspect the joint, landing and stringer cameras. Check both player journeys with a continuous collision surface. The [fitting tests](../factory/scripts/grove/walkway.test.mjs) measure both edges of a skew joint on the exported mesh and check for byte equality when gaps are disabled.

### Check a lantern line

Run the layout study with `--lamps --crossing --edit --cold --metal` and repeat in a fresh directory with `--lamps --crossing --edit --godot`. Add `--craft` for the local plant, material and prop reviews. [The lantern](../factory/scripts/grove/props/waylamp.mjs) uses a wood post, a metal boot, a raised enamel marker, a fluted luminous lens and a folded copper cap. Each of the three posts carries two 20 cd sources with 6.4 m range on the trail side. The three supplied levels use 3,944, 896 and 484 triangles. The study seats the nearest level.

[The paired capture test](../factory/scripts/grove/integration/lamplight.mjs) runs the same cameras at dusk. The control keeps the glowing lens and removes just the fitted point lights. It checks matching scene data, poses, simulation times and resolution before comparing pixels. For `Boot` and `Lane`, a pixel in the lower third counts when red rises by at least 15 levels out of 255 and its rise exceeds the blue change by at least 15. More than 1% of that region must respond. This catches a trapped source inside an opaque housing. Judge the material, glare and shadow shape separately.

The ten-camera lighting check on [Thrum d947b9d](https://github.com/thrum-engine/thrum/commit/d947b9d449db29845bc44a2c4049d27a7ff822bc) included the two flights of stairs, shelter and retaining wall with the stock planting. All 20 Metal frames had active water and zero clipped pixels. Chrome 159 WebGPU inspected 13 captures in each world and walked 2.85 m by keyboard. The inspector reported no failures. Chrome also logged the zero-instance draw warning seen in the starter test. The totals below include live cover and use MiB.

| World | Metal ASTC4x4 | Metal geometry | Metal upload bound | Chrome RGBA8 | Chrome geometry |
|---|---:|---:|---:|---:|---:|
| River Bend | 63.920 | 61.609 | 7.978 | 110.266 | 61.610 |
| Cinder Reach | 63.765 | 45.290 | 7.828 | 109.093 | 45.297 |

The Rust Field Station with its own controller, configured for a 1.65 m eye and 1.78 m/s walk, recorded five views and 120 ground contacts over 3.56 m in each world. Godot 4.5.1 read back all six light nodes per world. The largest position difference from the fit was under 0.002 mm. This headless check covers position, range, colour and energy. It does not measure rendered brightness.

### Load extensions in the receiving game

Run the layout study with `--local --crossing --cold --metal` and in a new directory with `--local --crossing --godot`. [The fixture](../factory/scripts/grove/integration/local-garden.mjs) moves the inline climate, family selection, density and a material into game-owned files. It adds two forms of a local ground plant, an unfinished module that throws if executed, and the same game-provided structures and bridge. `--local --plan` exercises discovery and both surveys without loading the species or a mesh.

Look for `local` in `layout.json`. The build must admit the requested family, use the SHA-256 of the selected module in the final kit and place the plant in both games. `game-species.test.mjs` covers concurrent games with different definitions of the same name, failed builds, cache invalidation, image pins and replay with unavailable source code.

The installed tool placed 3,112 local plants at River Bend and 868 at Cinder. Both cold builds produced identical files in reverse page order. All 74 Metal views passed the clipping check. On each crossing the native player followed 31 knots over 13.50 m in 455 ticks, with no blocks or wading. The measured texture costs were 67,041,568 and 67,037,632 bytes in ASTC 4×4. Both are close to the 64 MiB ceiling. The plant is a test of registration and placement using an existing template.

### Review a game's art

Use `--craft --crossing --cold --metal` in the [layout study](../factory/scripts/grove/integration/layout-study.mjs). It includes `--local`. [The studio exercise](../factory/scripts/grove/integration/studio.mjs) generates a four-organ study from retained photographs. It runs the CLI on both terrain recipes, a bark image, the leaf sheet, a local plant, the rock family and each game GLB. Inspect `proof/craft.json`. Every review file must match its hash, contain no game checkout path and include six views with no missed cameras. Game files in this fixture have no release record. Only the stock family can report MIT.

The structure fixtures must have one supported assembly each. The check rejects even a single collapsed UV triangle, open edge or non-manifold join. Look at the shelter from above for trim protruding through the roof and from below for space between the brace and beam. Repeat the walk after a change to the mesh.

The installed exercise completed 21 asset reviews, including 15 game GLBs, with 31 six-view sheets. Both cold builds matched byte for byte. All 74 Metal views passed the clipping check. Each crossing covered 13.498 m in 455 ticks, with no blocks or wading. The River Bend fixture retained the game's held fir. These fixtures measure the geometry and the route. They still need a lighting review from inside the shelter.

For silhouettes, measure the area of connected regions with at least four of 16 samples covered per pixel. The first pass reports what the player can lose when a thin stem fades. The second follows any visible subpixel samples between those same regions. A faint edge contributes no extra area and an empty pixel breaks the connection. The 5% detached-area limit applies to the traced result in all four views at both scales. Keep first-pass exceedances as review warnings. Both measurements use static projections. Neither proves physical attachment or wind behaviour.

The publisher tests also import an approved local species, check the licence and all mesh levels, verify that an unrelated file prevents replacement and force an index failure after a kit swap to check rollback.

### Compare published kits with procedural builds

Run the [cache study](../factory/scripts/grove/integration/cache-study.mjs) with `node cli/scratch.mjs sh -c 'node factory/scripts/grove/integration/cache-study.mjs "$THRUM_RUN/kits"'`. Append species IDs inside the quotes for a subset. This publishes into the temporary run only. It checks every requested level, forces an empty library and a verified cache hit in separate output directories and compares the SHA-256 of every resulting kit file.

The first full comparison matched 288 files across 13 registered species, 37 variants and 111 levels. A colour regression test also compares the stored attributes and indices after reloading every level of salmonberry. Stored normalized byte colours must remain bytes, and generated atlases must use the same lossless PNG encoding on either path. Missing file entries, changed contents and missing packs must fall back to procedural generation.

## Replay an edit in both engines

Use `--edit --local --crossing --cold --metal` in the [layout study](../factory/scripts/grove/integration/layout-study.mjs), then `--edit --local --crossing --godot` in another temporary game. The study keeps the original recipe, choices and survey separate, previews a batch and applies it twice. Only `oxbow` should change when moving the pond 1.5 m. Check the companion file and the two maps before looking at the populated results.

The installed runs reused 366 of 384 terrain pages in River Bend and 250 of 280 in Cinder. Both matched independent cold builds byte for byte. All 74 Metal views were free of clipping. Each Metal walk covered 13.498 m in 455 ticks with no blocking or wading. In each Godot game, all 105 board rays hit, both directions stayed grounded for all 833 ticks and the door and gate remained open. GPU captures can vary slightly between runs. Across the same 74 cameras on inline layouts, 59 PNGs matched exactly. At worst, 24 of 921,600 pixels changed by four or more levels in a colour channel.

## Check the failure path

In a disposable installed Thrum game, initialise Cinder and add a single path `{"id":"climb","points":[[34,-12],[47,-12]],"width":2,"maxGrade":0.001}`. Set `delivery.devices.mac.meshMiB` to 1 and `textureMiB` to 2 for this test only. Run `blueprint cinder --bounds=30,-18,53,-5`, then `deliver cinder`.

The map must expose the steep segment. Delivery must exit nonzero, leave the check report, and stop before creating a Thrum receipt. In the installed test the survey peaked at 1.1682 rise/run. At four terrain samples per metre the delivery check measured 1.239952 at `[41.5,-12.24]`. It returned `PATH_GRADE` plus `PATH_FOOTING`, `BUDGET_MESH` and `BUDGET_BLOCKS` in `more`. Read the [error format](../factory/scripts/grove/README.md#handle-a-failed-command) before consuming the values.

## The glade edit

In the [host exercise](../factory/scripts/grove/integration/exercise.mjs), a developer keeps one tree, opens a 19 m glade and increases the local fern density. The original host reused 348 of 384 pages. Of the 36 pages rebuilt, six changed. The chosen fir retained its ID, pose and scale. The exercise replays the previous version while the input recipe is incomplete and compares generated files in a cold build.

## Performance baseline

The walks below were measured on Apple silicon at 1280 × 720 on [Thrum 62af44b](https://github.com/ryannel/Thrum/commit/62af44b2911156cc0bdcb1c0f3a9118574b0c987). The machine was doing other work. The routes, clocks and memory counters differ. Rerun each in isolation for optimization decisions.

| Counter | Metal offscreen | Chrome WebGPU with recording |
| --- | ---: | ---: |
| Walk distance | 42.73 m | 52.27 m |
| Required ground page checks | 12,935 | 3,949 |
| Missing pages | 0 | 0 |
| Median interval | 96.01 ms | 66.70 ms |
| 95th percentile | 169.78 ms | 200.00 ms |
| Mean rate | 9.69 completions/s | 8.68 submissions/s |
| Memory | 4.65 GiB process footprint | 329.81 MiB WebAssembly capacity |

Chrome recorded 251 video frames. Zero missing pages can coexist with a visible detail switch. Inspect the young fir at frame 374 and salal at 539 in the showcase’s separate 960-frame forest walk. The bank still looks too smooth. The host checks cover Godot 4.8 headless motion and collision. Visual parity with Godot remains unverified.

## Repeat the host exercise

From the tools checkout, set BUNDLE to the absolute path of an extracted installer. Configure the [engine prerequisites](../factory/scripts/grove/README.md) first. Use `--offline` with a warm npm cache.

```sh
CHECKS="$BUNDLE/runtime/factory/scripts/grove/integration"
npm run scratch -- node "$CHECKS/install-check.mjs" "$BUNDLE"
mkdir -p tmp/evidence
npm run scratch -- sh -ec '
  node "$1/exercise.mjs" "$2" "$THRUM_RUN/thrum" --thrum --both --cold --browser
  cp "$THRUM_RUN/thrum/proof.json" tmp/evidence/thrum.json
' host "$CHECKS" "$BUNDLE"
npm run scratch -- sh -ec '
  node "$1/exercise.mjs" "$2" "$THRUM_RUN/godot" --both --cold
  cp "$THRUM_RUN/godot/proof.json" tmp/evidence/godot.json
' host "$CHECKS" "$BUNDLE"
```

Compare preserved edits, changed pages, rollback, cold parity and measured paths in the two saved reports. Each rerun replaces its previous report. The temporary games and captures expire when their command exits.
