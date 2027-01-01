# Set upright loads on measured surfaces

The [settling tool](../factory/scripts/grove/settle.mjs) turns a placement brief into checked poses and a visual review. It reads a [verified kit library](../../contracts/README.md) and, when needed, the last public SDK delivery. It writes only the requested inspection directory. A successful result contains the SDK's `props` and `pins` data. A failed result always has an empty `props` array.

## Try a measured landing

From the studio root, use a game with its current SDK delivery present. Choose an empty output location for each new plan.

```sh
export THRUM_OFFLINE=1
base=world-builder/landscapes
grove=$base/factory/scripts/grove
game=projects/showcases/lowwater
node "$grove/settle.mjs" describe
node "$grove/settle.mjs" "$base/examples/settle/port-dry.json" \
  --assets assets --game "$game" --world port --out "$base/tmp/upper-quay"
node "$grove/settle.mjs" "$base/examples/settle/lowwater.json" \
  --assets assets --game "$game" --world lowwater --out "$base/tmp/ferry-pier"
```

Open `preview.png` and review `result.json`. The top view shows the occupied boxes, contact hulls and reserved paths. The oblique view uses the loaded GLB geometry. Terrain and measured planes use a metre grid. A proof directory also contains the original plan and the output digests. Reusing the directory checks the digests and rejects a different result.

| Brief | Check |
| --- | --- |
| [Dry cargo](../examples/settle/port-dry.json) | Five loads on the high end of a wooden pier. Leave the boarding end free. Require dry support in surge and report margins to bollards, masts, light strings and moored vessels. |
| [Low landing](../examples/settle/port.json) | A high-water-only alternative on the lower run. The same run sees 0.20 m of surge over its surface in the example survey. Changing `dry_at` to `surge` rejects the arrangement. |
| [Quay apron](../examples/settle/apron.json) | A keg and a coiled line on measured terrain. Use `--world port`. |
| [Wetland](../examples/settle/lowwater.json) | A signal mast on a narrow pier and a line on a separate porch. Reserve the paths to the ferry. |

## Plan a layout

A freestanding review needs only a library. Save the example as a JSON file and run the same command with `--assets` and `--out`, omitting the game and world. Here the upper box inherits the lower box's yaw, with a small local rotation.

```json
{
  "schema": 1,
  "surfaces": [
    {"id": "pad", "plane": {"at": [0, 1.5, 0], "size_m": [3, 2]}}
  ],
  "items": [
    {"id": "lower", "kit": "wharf", "member": "crate", "on": "pad", "at": [0, 0], "yaw": 17},
    {"id": "upper", "kit": "wharf", "member": "crate", "on": "lower", "at": [0, 0], "yaw": -8}
  ]
}
```

* **Surfaces** can specify a measured `plane` with XYZ centre, width, depth and optional yaw, an SDK `deck` id, or `ground: true`. Deck supports come from the fitted GLB, including board gaps, screw heads and mitres. Terrain uses the signed height samples and the actual triangle diagonal. Use an explicit plane for an isolated known support such as a flat warehouse pad.
* **Items** select a static GLB family member with a ground pivot. Check available members with `kit-search.mjs search --json '{"pivot":"ground"}'`. Give each instance a unique id. On a surface, `at` is world [X, Z] in metres, with positive Y up. On a prior item, `at` is an offset in the parent's XZ frame. Yaw is in degrees, relative to the parent for a stack. Give children a parent that appears earlier in the file.
* **Rows** take `{"count":3,"step_m":[0.68,0]}` under an item's `row`. Step in the item's local frame. Optional `members` cycles through a list. A row called `case` produces `case-0`, `case-1` and `case-2` for later loads to refer to.
* **Search** is off unless an item specifies `search_m`. The solver first attempts the requested point, then six concentric rings in a fixed order up to that radius. The first passing point wins. Earlier poses stay fixed.
* **Lanes** reserve a polyline of XZ `points` and `width_m` of at least 1.2 m. The whole load envelope must clear that strip and the existing SDK colliders. Visible kit attachments such as suspended lights also reserve their projected bounds. `gap_m` adds a 1 cm gap by default. Check routes with the walker in game, including pre-existing obstacles.
* **Water** can require `dry_at` of `mean`, `high` or `surge` on a surveyed game site. The solver checks connected water at the bearing centre and corners. Each contact includes the water over the base for all three stages when a flood survey is available. The tool does not simulate buoyancy or wave run-up.
* **Clearance evidence** is available by listing SDK item or anchor names under `check`. The `separation` report gives the closest load, a conservative lower bound on the horizontal gap, and whether the measurement used an envelope or a point.

## Keep a plan in the game

Put a full plan at `worlds.<id>.settle` in `world/production.json`. The first SDK build measures terrain and fitted decks in memory, after ordinary props and before markers and actors. A marker can refer to a settled id or one of its sockets. Existing props, door approaches and protected vegetation remain fixed. Other plants follow the compiler's ordinary clearing rules. An invalid layout fails the build with `SETTLE_FAILED`. The delivery report retains the proof at `staging.settled`.

Use the plan once. Copying its computed poses into `props` as well creates conflicting anchors. To freeze the poses, remove `settle`, append the result's `props` and merge its release `pins` at the production root. Recheck after changes to terrain, decks or stock.

The compiler imports `settlePlanSchema` and calls `await settleStage(plan, {source, grid, stock, stage, items, decks, siteWater, ground, outputs})`. Pass the current stock, anchors, clearances, delivered height sampler and emitted buffer map. This call returns the same JSON report as a standalone probe. The caller dresses accepted props. It needs no game directory or prior delivery.

## Read the result

The solver holds yaw and pitch fixed while moving the rigid load vertically under gravity. It clips every overlapping pair of projected support and load triangles. The maximum difference between the two surface heights gives the exact first-contact translation along this axis. A pose rounds upward to a micrometre. `drop_m` defaults to 0.75 m above that contact and determines the reported impact time in seconds.

Contact witnesses within `tolerance_m` of first touch form the support polygon. The default 1 mm accounts for small bevels and tessellation. The load line uses the recorded centre or measured box centre. It must lie at least 2 mm inside this polygon at every tier. Each descendant must independently pass the same test. This conservative rule avoids guessing a stack's mass distribution. A sloping or edge-only contact that would need a free rotation, rolling or a friction model is rejected.

The inspection report gives the stable margin, residual vertical gap, support polygon, number of search attempts and selected displacement. On a replay the same SDK ids must retain the same release pin, mesh, collision policy and measured pose. A human-adjusted pose blocks automatic reuse. The tool never rewrites those objects.

| Error | Action |
| --- | --- |
| `OFF_EDGE`, `NO_CONTACT` | Measure the deck or pad again, move inward or choose a smaller item. |
| `COLLISION`, `OCCUPIED`, `ROUTE` | Change the spacing or allow a small search. Inspect the reported neighbour. |
| `UNSTABLE`, `STACK_TIP`, `STACK_CLIP` | Centre the load, reduce the stack, or use a wider level support. |
| `WET` | Choose higher ground or a supported deck suitable for the requested stage. |
| `UNKNOWN_SUPPORT`, `SUPPORT_REJECTED` | Fix ordering or resolve the failed lower tier first. |
| `RETAINED_POSE` | Keep the prior placed pose and review the plan before changing it. |

The CLI returns 0 for a complete layout, 2 for a measured rejection and 1 for invalid inputs or changed proof bytes. Library users can import `settleSchema`, `describeSettle()` and `await settleLayout(plan, {assets, game, world, out})`. Omit `out` for a JSON-only probe.

## Verify

```sh
THRUM_OFFLINE=1 THRUM_TEST_KITS="$PWD/assets" THRUM_TEST_BERTH="$PWD/projects/showcases/lowwater" \
  node --test world-builder/landscapes/factory/scripts/grove/settle.test.mjs
```

Omitting both optional test paths runs just the geometric and input validation fixtures.
