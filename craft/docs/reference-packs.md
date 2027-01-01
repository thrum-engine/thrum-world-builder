# World and kit references in Reference Studio

Use this route to agree on a build before generating geometry. A pack conveys intent, placement, physical dimensions and selected pictures to the coding agent. All files remain private reference material. A lock records approval of the chosen inputs. It grants no redistribution rights.

## Start a session

From `world-builder/craft`, launch the existing character library with the additional reference routes. The launcher binds to loopback on 5210 by default, disables provider activity and watches no files. If a studio session is already running, give this command a separate workspace and append `--port 5212`.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.reference_studio \
  --workspace workspace/refs-session --game ../../projects/showcases/lowwater
```

Open [Worlds & kits](http://127.0.0.1:5210/references) or click its link in the character library. Use [port 5212](http://127.0.0.1:5212/references) for the parallel session. The **Characters** tab returns to the library. Omit `--game` to disable game exports. The server accepts no destination path from a browser.

### Optional integration with the existing launcher

The [character launcher](ux-map.md) can be watching its own Python files for changes. Applying a change during a live session may restart the server. The command above needs no changes to that launcher. To add the same offline session as an option on the next launch, apply [the small launcher patch](reference-studio-5210.patch) once from `world-builder/` when the character session is closed. The patch targets the version with `--no-reload`.

```sh
git apply --check craft/docs/reference-studio-5210.patch
git apply craft/docs/reference-studio-5210.patch
cd craft
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.playground \
  --references workspace/refs-session --reference-game ../../projects/showcases/lowwater
```

Omitting `--references` preserves the usual character startup. In an existing FastAPI integration, the corresponding call before serving requests is

```python
from thrum_pipeline.reference_studio import mount_references
from thrum_pipeline.reference_studio.routes import link_library

mount_references(app, workspace, game)  # pathlib.Path roots, game may be None
link_library(app)
```

The optional link helper only adds a link to the returned library HTML. Once the header has a permanent `<a href="/references">Worlds &amp; kits</a>`, omit the helper.

## Work with a pack

1. Choose a world, district, building, plant, creature, vehicle, machine, item of equipment, prop or material. Each template suggests distinct views and a construction brief. Add a title and an intent in the artist's words.
2. Drop a PNG, JPEG or WebP on a slot. Dropping several pictures fills later empty slots in order. **View details** records its role, source, attribution, label and optional width in metres. Only enter the span when calibrated for the image plane. The viewer derives a zoom-aware scale bar.
3. **Copy peel brief** prepares text for the artist to use with a chosen model or another tool. Import the resulting isolated view into its matching slot. There is no model request, no character project creation and no generated image claim.
4. Choose **Compare with**. Wipe or blend the views. **Align** takes two landmarks per picture, in matching order. It estimates translation, rotation and uniform scale for review. The stored pixels remain untouched. Hold **Blink** or focus the canvas and hold Tab. Escape leaves the canvas. Drag to pan, scroll to zoom, and use **1:1** for a physical device pixel per source pixel.
5. Under **Brief**, record the X, Y, Z dimensions together or omit them. Add clearance in metres, placement constraints and exclusions. Save or switch views to persist. A stale browser revision is rejected.
6. **Lock pack** requires written intent and at least one usable image. The importer validates dimensions, opacity and detail, strips camera metadata, applies EXIF orientation, records the source digest and keeps a canonical PNG. The nonhuman check shares the turnaround audit's linear luminance calculation. Low resolution and low contrast are warnings, which accommodates rough sketches. **New version** preserves the original and opens a separate draft.
7. **Export to game** writes a checked copy under the configured game's `world/refs/<id>/`. Existing copies must already match byte for byte. **Copy handoff** includes the lock path, SHA-256, intent and dimensions. Approve redistribution separately before committing any imported material to a shared repository.

## Plain files

| Path | Contents |
| --- | --- |
| `<workspace>/reference-drafts/<id>/` | Mutable `draft.json`, content-addressed PNGs and small UI thumbnails |
| `<workspace>/refs/<id>/` | Immutable `manifest.json` plus one PNG for each selected slot |
| `<game>/world/refs/<id>/` | Same bytes as the lock, exported only on request |

The manifest has `schema: 1`, `kind: "references"`, `locked: true`, `license: "reference-only"`, `id`, `archetype`, `title`, `intent`, `constraints`, `views` and `files`. The latter maps each `<slot>.png` name to its SHA-256 hex digest. Each view repeats that name and digest and records the source hash, role, origin, notes, image width and height in pixels, optional `span_m` and audit. Constraints store `size_m` as [width, height, depth] or null, `clearance_m`, `placement` and `avoid`. Pin the SHA-256 of the entire manifest file, including its trailing newline. No absolute paths, working revision numbers or export times enter the lock.

## Repeat the checks

These commands exercise the same studio in temporary directories, using a local Chrome installation for the browser pass. The last two images can be any pair of approved PNGs. The example uses the [waterside builder](waterside.md).

```sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_environment_refs.py -v
THRUM_OFFLINE=1 npm test
THRUM_OFFLINE=1 PYTHONPATH="$PWD" .venv/bin/python -P scripts/inspect_reference_studio.py \
  workspace/waterside/quay4/review/quayside-shell.glb.png \
  workspace/waterside/quay4/review/quayside-indigo.glb.png \
  --check-main --channel chrome --out workspace/reference-proof
```

Choose a new proof directory on each run. With `--check-main`, the script applies the launcher patch to a temporary copy only and exercises the main function with and without the new flags. It intercepts the bind request, checks the default port and serves the resulting app on a temporary loopback socket. Without that flag the script calls the same app factory directly. It uses a scratch character store and game, blocks nonlocal requests, clicks through from the library, imports through upload and drop, aligns and blinks, inspects above 14×, compares both lock copies by hash and saves desktop and phone views. It closes the browser and server on exit.
