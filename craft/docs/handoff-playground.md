# Character Creation Playground — Resume Handoff

**Status:** Working local studio on `main` (`http://127.0.0.1:5210`), tested offline (`tests/test_playground.py`, `tests/test_sheet*.py`) and verified in a live browser across all stages plus read-only live RunPod v2 account/catalog reads. Ready for live generation trials and further UX/workflow polish.

---

## 1. Quick Resume Commands

```sh
# Launch the Character Creation Playground locally (binds 127.0.0.1:5210)
.venv/bin/python -m thrum_pipeline.playground

# Run the offline unit & API test suite (zero paid API or RunPod spend)
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests.test_playground tests.test_sheet_studio tests.test_sheet_maps tests.test_sheets tests.test_trial tests.test_gpu_guard tests.test_watchdog -v

# The whole studio with a made-up card and made-up machines: no GPU, no RunPod, no cost. Port 5218, a run through all seven sheets in about three minutes
.venv/bin/python -m thrum_pipeline.playground.trial
# The same played through in a headless browser, with a picture of every state in the folder; it ends with 1 if the page has a fault
.venv/bin/python -m thrum_pipeline.playground.trial --check /tmp/trial

# Run viewer JS test suite
npm test
```

**Local workspace data (all gitignored under `workspace/`):**
- Projects, receipts, uploaded references, and generations: `workspace/playground/<character_id>/`
- Local RunPod SSH keypair (`id_ed25519`, `chmod 600`) & `known_hosts`: `workspace/playground/_runpod/`
- Saved provider settings (custom URLs, steps, sampler): `workspace/playground/_providers.json`
- Exported 3D sculpt handoff packages: `workspace/sculpt-ready/<character_id>/`

---

## 2. Architecture Map

| File | Responsibility |
| --- | --- |
| `thrum_pipeline/playground/models.py` | Data models (`CharacterProject`, `CharacterDNA`, `LookPreset`, `ReferenceAsset`, `GenerationRecord`), canonical 10-view turntable specs (`VIEWS_10`, `ORBIT_RING_ORDER`), pose presets, coverage modes, and starter templates (`blank_slate` default). |
| `thrum_pipeline/playground/prompt_engine.py` | Prompt-first compiler that takes the user's landed Concept prompt and weaves optional persistent Variables, Looks (Stages 3 & Clothed Stage 4), provider-specific reference bindings (MiniMax H3 `<Picture N>` / `<Subject 1>` vs. Nano Banana `Image N`), Wave 1→2 two-angle bracketing, and native vs. woven negative prompts. |
| `thrum_pipeline/playground/providers.py` | Pluggable `ImageProvider` adapters: `nano_banana` (`gemini-nano-banana-3` + Normal/Depth perception maps), `minimax_h3` (zero-node-graph ComfyUI API graph compiler using `proof/83-body/h3-models.json`), `openai_imagegen` (`gpt-image-1`), `custom_http`, and `mock_studio` (offline dry-run preview using real MakeHuman 10-view silhouettes). |
| `thrum_pipeline/playground/runpod_client.py` | RunPod REST v2 client (`https://api.runpod.io/v2`) for live prepaid balance (`billing/balance`), spend-rate limits (`account/limits`), today/30d billing (`billing`), H3-capable GPU catalog (`catalog/gpus`), bounded pod create with server-side `stopAt` lease, start/stop/restart/terminate (`POST pods/{id}/action`, `DELETE pods/{id}`), remote pinned ComfyUI + MiniMax H3 weight bootstrapper, live SSH log tailing, and managed encrypted SSH tunnel (`127.0.0.1:18188 -> pod 127.0.0.1:8188`). |
| `thrum_pipeline/playground/storage.py` | Atomic PNG + JSON provenance persistence, reference upload normalization, MakeHuman pose guide resolution (`mono_*`, `stick_*`, `guide_*`), holdout enforcement (`sanaa`/`lev`), and `export_sculpt_package()`. |
| `thrum_pipeline/playground/server.py` | FastAPI backend, async job queue (`ThreadPoolExecutor`), silhouette IoU QC check against `guide_<view>_mask.png`, RunPod & perception map endpoints, and static asset serving. |
| `web/playground.{html,css,js}` | 5-stage dark-studio UI (`1 Concept` → `2 High-Res` → `3 Looks` → `4 10-Pt Turnaround` → `5 3D Export`), unified top-right `MODEL` popover + `RunPod` balance/burn pill, context-aware left rail per stage, side-by-side 2-roll comparison, 1:1 High-Res zoom/pan loupe, 360° turntable + 2×5 contact sheet, and RunPod GPU Control Center drawer. |
| `thrum_pipeline/playground/sheets/`, `sheet_studio.py`, `sheet_routes.py`, `web/studio/sheets.{js,css}` | Stage 3, **Sheets**: see section 3a. |
| `tests/test_playground.py` | Offline unit & FastAPI integration tests covering holdout guards, prompt compilation, H3 ComfyUI graph building, blank-slate-to-10-pt flow, full 5-stage export, and RunPod summary math. |

---

## 3. UX & Information Model Decisions (Don't Regress These!)

These were iterated directly with the user — preserve them when extending the Playground:

1. **Blank-slate, prompt-first Stage 1 (`Concept`)**:
   - Creating a new character defaults to **Blank Slate** (`0` pre-baked Looks, `0` pre-filled variables, empty `PROMPT` textarea).
   - Never put a `"Select a Look"` dropdown or forced pre-filled Character DNA card above the prompt box in Stage 1.
   - Optional persistent character traits live in the **`Variables`** tab and stay hidden on Stage 1 until the user fills any in.
   - Whatever prompt the user lands on in Concept/High-Res automatically feeds into Stage 4's 10-point turnaround (overriding hair/clothing cleanly when a hairless sculpt coverage mode is chosen).
2. **One unified Model Switcher, zero patronizing banners**:
   - Model selection lives in ONE top-right **MODEL** pill + compact non-scrolling popover grouped cleanly into **Image Models** (`Nano Banana 3`, `MiniMax H3`), **Needs Configuration** (`OpenAI`, `Custom HTTP`), and **Dry-Run / Testing** (`Studio Simulator`).
   - Never show a banner suggesting `"Use Nano Banana Instead"` when the user selects MiniMax H3.
   - When the active model is not ready (e.g., MiniMax H3 GPU stopped or API key missing), **disable** Generate buttons + `⌘↵` and surface the direct contextual prerequisite right above the footer (`▶ Start NVIDIA A40 (60m)` / `Launch GPU Pod…` / `Configure Provider…`).
3. **Honest, stage-adapted controls**:
   - Portrait framing hides full-body Pose options and never attaches a full-body pose guide on the backend.
   - Resolution labels dynamically match active framing (`1024×1024` Portrait vs. `768×1152` Full Body on H3; `1:1` vs. `2:3` on Nano Banana).
   - Stage 2 (`High-Res`) hides the redundant Resolution dropdown; its two footer buttons dynamically reflect the active provider's real `confirm` and `master` presets.
   - Stage 3 (`Looks`) has its own `Portrait (Hair)` / `Full Body (Outfit)` framing toggle and handles `0` looks cleanly (`CREATE FIRST LOOK`).
   - Stage 5 (`3D Export`) hides the left rail for a clean full-width dashboard with clickable jump buttons on incomplete checklist items.
4. **Safety & Provenance Guardrails**:
   - Never commit anything under `workspace/playground/` or `.env`; never copy `.env` or API keys to a RunPod pod.
   - Every RunPod pod creation or start sets a server-side `stopAt` safety lease (15–360 min).
   - Reserved holdouts (`sanaa`, `lev`) remain strictly blocked.

---

## 3a. Sheets: every view of a character in one picture (since 30 December 2026)

The ten-view turnaround of section 5 drew its pictures one by one, and they contradicted each other. A sheet is one MiniMax H3 pass with all its views, so light, freckles, build and hair agree. It replaces the turnaround for new characters.

**How to run it, without an LLM:** open `http://127.0.0.1:5210/characters/<id>/sheets`, start a GPU, press *Make everything*. Or sheet by sheet: draft (about a cent), full size, *Accept*, *Make* normals and depth. Everything is kept under `workspace/playground/<id>/sheets/`.

| Step | Where | What it decides |
| --- | --- | --- |
| Master | `sheet_studio.master_picture` | The locked roll's **bare** picture (always created first in Casting; Studio Grey is derived *from* Bare strictly for SFW previews). Every sheet uses the locked bare master as its canonical reference so face, hair, proportions, normals, depth and skin agree. |
| Proportions | `sheets/figure.py` | The body model is fitted to the locked bare picture (outline, surface directions, face, hands), about a minute on the Mac. MiniMax copies the clay's build to the pixel, so an average mannequin would hand its shoulders and waist to the character. |
| Clay | `sheets/clay.py` | The figure in the scanning stance as **unpainted bare clay** for Sheet 1 (`body`), seen from every side of the sheet. It gives place, direction and size without baking underwear into normals or depth. |
| Even light | `sheets/light.py` | Takes a lamp or window out of the reference. Words do not: the light of a sheet follows its reference. |
| Order | `sheets/sheets.py`, `graph.py` | Seven sheets in `SHEETS`: words, references, fields, sizes. Sheet 1 (`body`) is the bare sculpt & skin source (kept internal to `sheets/body/`, SFW-shielded in UI, defaulting to Normals once mapped); Sheet 2 (`hair`) masks its crop strictly to head+hair on white with a grey T-shirt on the clay; Sheets 3–7 are hands/feet/face/expressions/skin/hair close-ups. A draft proves cheaply that places, words and references work; full size (Sheet 1: 61 MP) is then drawn anew and in one go. |
| Skin close up | `sheets/grow.py` | Sheet 6 is no new picture. The accepted views are drawn again, larger, from the character's own casting words: the view's own pixels, noise put back up to sigma .75, then finished by the model. That keeps the person and gives real pores; a close-up drawn with the sheet as a reference comes out retouched and pink. |
| Close-ups | `sheets/closeups.py` | Sheets 4, 5 and 7 get their layout from pieces of the accepted sheets, each as large as it will be drawn. The words name only what changes: eyes shut, teeth bared, a smile, no freckles. |
| Checks | `sheets/checks.py`, `cover.py` | Bare skin (no clothing baked into Sheet 1), in place, right way round, the same woman, no hair on Sheet 1, same skin and light, no lamp, build, height, sharp, no blown spots, no 16-pixel lines, white ground. |
| Normals and depth | `sheets/maps.py`, `parts.py` | Sapiens2 1b per field from the bare Sheet 1, on the rented card or on the Mac (about 5 and 10 minutes for sheet 1). Checked against the mirrored picture, against each other and against the clay. |

**How a rented machine ends (since 1 January 2027).** Both stops are kept by the machine itself, so the Mac may sleep. `watchdog.py` is its first program: it looks every 20 seconds at the card, the processor and the network, and ends the machine through RunPod's own key for that machine after the idle time (15 minutes) or at the latest end (12 hours unless chosen otherwise, 3 days at most). `gpu_guard.py` tells it once a minute what is set, and that the studio still has work. It ends a machine from here only if the watchdog is four minutes overdue. RunPod's own stop time lies ten minutes behind the latest end, as a last net; until the watchdog has shown that it can reach RunPod it is two hours. Machines that the studio did not start are watched from the Mac until somebody presses *Let it end itself*.

**Rules the studio enforces (`sheet_studio.py`), not to be loosened:** a candidate must have a validated **bare** front render before locking identity; full size only after a draft that passed; accepted only when every check passes, with no override; a later sheet needs the accepted earlier ones; a new master or a newly accepted sheet marks what was drawn from it as out of date; bare Sheet 1 images stay strictly inside local gitignored `workspace/playground/<id>/sheets/body/` for normals, depth and skin extraction and are never exported downstream as display art. Failed pictures are drawn again with the next seeds up to the number of tries; "Make everything" also stops at the dollar limit.

**One card for several people:** a picture waits its turn for up to 45 minutes, and only its own drawing counts against the time limit (`providers.py`). *Stop* ends that one picture by its number and never clears the queue. Normals and depth wait until nothing is being drawn, because both at once do not fit on 48 GB.

**What the page says while it works:** `telling.py` keeps, for every sheet of a job, its steps (proportions, draft, full size, grey version, normals and depth), when each began, how long it usually takes on this card, and what became of every try: which checks failed and a picture of it. `sheet_studio.py` only calls `say(...)`; `web/studio/sheet-progress.js` turns it into words. A step that waits for memory on this Mac says so. Learned times lie in `_machines.json` under `times`, those of the Mac's own steps under `this Mac`.

**Try changes on the made-up card, never on a rented one:** `trial.py` runs the real pages, routes, queue, order of work, provider and watchdog against a small ComfyUI that paints grey figures. `--story` chooses what goes wrong: `rough` (tries fail, one sheet never passes), `lost` (the card stops answering), `smooth`. `tests/test_trial.py` plays the same runs in seconds.

**Changed code and running work:** the studio starts again by itself when its Python files change, but only once nothing is being drawn, and only if the new code starts at all (`__main__.py`).

**Keep pictures, not seeds:** the same words, seed and size on another rented machine give another picture.

**When a check is wrong:** set its limit from sheets that were looked at (`LIMITS` in `checks.py` and `maps.py`), and add the bad sheet to `tests/test_sheets.py` or `tests/test_sheet_maps.py`.

## 3b. From the accepted sheets to the finished character (since 31 December 2026)

```sh
npm --prefix world-builder/craft run dev -- --port 5173 --strictPort          # the page: the last steps look at the character on it
cd world-builder/craft
.venv/bin/python -m thrum_pipeline.sculpt.joint.from_studio ciara --list      # what is there, what is missing
.venv/bin/python -m thrum_pipeline.sculpt.joint.from_studio ciara --to sculpt # her shape alone: needs nothing but Sheet 1, so it can run while the others are drawn
.venv/bin/python -m thrum_pipeline.sculpt.joint.from_studio ciara             # about 90 minutes on an M-series Mac, longer beside other work; no graphics card rented
```

It needs Sheet 1 with its normals and depth, Sheet 6 (skin) and Sheet 2 (hair), all accepted. The result is `http://127.0.0.1:5173/lab/playground.html?c=<who>-new-v1`; work and logs lie in `workspace/joint/<who>-new/v1/`. A step runs again only when what it reads has changed; `--from <step>` forces it.

| Step | Module | What it does |
| --- | --- | --- |
| views | `from_sheets.py` | Cuts Sheet 1 into views with known cameras. What others may look at comes from its dressed copy, or, as long as there is none, from the sheet with flat grey clothing laid over it. |
| sculpt | `run.py` | The body: all views at once, every head turned to where it really stands (`stand.py`), then ears, nails, creases, detail. |
| pictures | `from_studio.py` | Cuts out the pictures in which her eyes, face and hair are measured: her face as cast, the large shaved head, the nine views with hair. |
| form | `form.py` | Only for people without a casting picture of the head; with one, `onto` does this. The model draws a shaved head rounder than the same person with hair. This step reads the face in the three portraits with hair and gives the sculpt their hollows and cheekbones, up to 2 mm. Pictures of the shaved head are still compared with the shape they show (`shaved.bin`, `head=shaved` on the page) |
| actor | `actor.py` | Bones, eyes, teeth, one file for the page. |
| skin | `skin_sheets.py` | Every picture is lined up with the sculpt first, or it lies up to a millimetre beside it. Then colour straight from the pictures with their light taken out, split into melanin, blood and lightness; pores and lines by our own reader (`skin_reader.py`), which ignores freckles. Lashes are told from the folds of the lids by the way they run: lashes go, folds stay. |
| eyes | `eyes_make.py` | Lids, irises, every lash along its stroke, brows. |
| hair, locks, waves | `hair.py`, `hair_lay.py`, `hair_form.py` | Hairline and fine hairs at its edge, and the outside of the hair as the portraits show it. Views without a face are placed by their outline, never further than 9 degrees from where a turnaround has them (`hair_round.py`). |
| onto | `onto_cast.py`, `onto_side.py`, `smoothly.py` | Lays the face onto the casting sheet and makes the eyes again on it. The front of her head decides how high and how far to the side each place lies, her profile on the same sheet how deep. Cameras, places and form are all read from the sculpt itself, never from the form that is published, so a second run gives the same head. Depth is never read from shading. From here on every step of the face is measured against that sheet and no other. |
| strands | `hair_groom.py` | Her own hair from the roots up: roots inside the hairline, length and volume from the outlines (`hair_outline.py`), sections curled as one and wisps in them, then the comb (`hair_brush.py`): an off-centre parting, back from the forehead, down with its weight. Pictures give the cut, volume, colour and size of the curls, not where a strand lies. `RECIPE` holds the few settings, `workspace/studies/hair/<id>/recipe.json` those of one person. `hair_hang.py` hangs every wisp on 640 guides that the page solves, and notes the ways a finger takes behind an ear or over a shoulder. |
| light, lamps | `portrait.py`, `skin_light_page.py` | Camera and light of the character's own pictures, found with the page itself. Skin says nothing about light from behind, so the wall is taken from the picture (`wall_behind`): without it hair was a third too dark at its outline. |
| heads, tents, white | the same with `--book close_ups`, `white.py --noted` | The same for the six large heads of Sheet 6, which show the skin best. What tint their lamps share goes into the skin. |
| shine | `skin_shine.py` | How strongly the skin mirrors, whole and place by place; lips and upper lids by themselves. |
| down | `down.py` | Peach fuzz: how it lies and how strong it is, read from the large heads. |
| tone | `skin_meter.py` | Begins with the colours the sheets gave. The page as a light meter: what all large heads ask for alike, place by place, goes into the colour of the skin, and pores are set as strong as in the pictures, the ready-made ones for skin that no picture shows as well. |
| mirror, colours | `eye_mirror.py`, `settle_face.py` | The lamp in the eyes; then irises, whites, brows, lashes and lids are corrected until photograph and character agree. On the lids each picture is asked by itself what the skin between its own lashes looks like. |
| traced | `face_traced.py` | Freckles, fine lines, lids and every stroke of the brows, pixel by pixel from the casting picture. Where hair hides her skin there, the large heads go on, with their freckles made as strong as hers are right beside. Skin under a brow goes on from the skin round it (`brow_skin.py`); the strokes lie in a stain of their own. |
| dyed | `hair_groom.py --colour` | The colour of every strand in the light as it is now. |
| loose, lustre, count | `hair_stray.py`, `hair_shine.py` | Only for somebody without a casting picture in the page's own light: loose single hairs, pigment and shine of the laid locks. |

`--from <step>` makes a step and all after it again. `--done form,skin` takes what you made by hand for those steps as made. Afterwards `python -m thrum_pipeline.sculpt.joint.whole <id>` draws every portrait beside the page and changes one part after another over, so that you see which part gives the head away.

**How to judge it:** `http://127.0.0.1:5173/lab/beside.html?c=<id>&photo=<picture>&light=Photograph&only=skin,eyes,hair` shows photograph and character through the same camera in the same light. `settle_face <id> --check` gives the same in numbers. For a close look, `close_ups <id>` puts every area of the head beside its full-size picture, with the maps it was drawn from below it, and `light_truth <id>` compares the page's light with a path tracer. The skill `create-character` says how to get from a difference to the step that makes it.

**Proven** on a dressed test person (`rehearsal`), sheets drawn at full size. **Not yet** on a bare master. Not part of the command: clothing, mouth colours, motion, soft body.

---

## 4. What Is Verified vs. Next Steps on Resume

**Verified so far:**
- Full 5-stage offline workflow end-to-end (`mock_studio` + unit tests `6/6` passing + `npm test` `195/195` passing).
- Live read-only RunPod REST v2 integration confirmed against `api.runpod.io/v2`: live prepaid balance, active burn vs. hourly spend-rate limit, today/30-day GPU+disk spend, 20-GPU live catalog pricing, and existing stopped pod listing (`orla-turn-cdb5a5e6b1e7`, `EXITED` — zero pods running at pause time).
- Live browser verification of blank-slate creation, grouped Model Switcher, contextual H3 footer readiness, Side-by-Side Compare, anchor cards, 2×5 contact sheet, and RunPod Control Center.

**Untested live / good next steps when resuming:**
1. **Live Nano Banana 3 trial**: Create a fresh Blank Slate character in the UI and run a real 4× Draft Concept roll → 2K/4K Confirm → Lock Hero → Look test → 10-point Cobalt Pigment turnaround + Normal/Depth maps.
2. **Live RunPod MiniMax H3 end-to-end trial**: Launch or start an A40 pod from the RunPod drawer, verify remote `bootstrap_h3.py` progress/logs, SSH tunnel on `127.0.0.1:18188`, 6-step LCM Concept roll + Wave 1→2 10-point turnaround, and clean pod termination.
3. **Separate Hairless vs. Clothed turnaround slots** (if needed): Currently `turnaround_slots` stores one active 10-view set per character; splitting `sculpt_slots` (hairless) and `lookbook_slots` (clothed) would let a user keep both 10-point sheets simultaneously without overwriting.
4. **Direct 1-click trigger from Stage 5 (`3D Export`) to the sculpt solver**: Currently exports `workspace/sculpt-ready/<id>/` cleanly; wiring an optional button to invoke the GNM/MakeHuman sculpt pipeline directly from that exported folder is the natural next bridge.

---

## 5. Ten-view turnarounds: why sets failed, and the rule that replaces it

Runner: `scripts/run_cohort_mannequin_turnarounds.py`. Mannequin: `scripts/build_turnaround_mannequin.py`. Gate: `thrum_pipeline/playground/turnaround_check.py`.

Measured on the nine dev sets on 30 December 2026:

1. **The front never took the mannequin's pose.** With `--front-source baseline`, H3 returns the baseline almost unchanged (outline within about 1 mm), while the rotated views follow the mannequin. The two stances differed by 10 to 37 mm (median outline gap), so `front_vs_back` and the limb heights could not pass.
2. **The limb-height reading failed a perfect body.** One MediaPipe reading of a rigid mannequin wandered by up to 30 mm between views, which is the whole limit.

What the code does now:

- The mannequin takes the character's stance (`fit_mannequin_to_front`), and nobody is re-posed. Median gap after the fit: 1 to 3 mm. Files are in `refs/mannequin_posed/`; the old ones in `refs/mannequin/` are untouched, and `--fixed-pose` brings the old behaviour back.
- `read_limb_heights` takes the median of twelve framings and removes the known bias of each view. **The limits did not change.**
- `--underwear` runs an experiment in grey base underwear, in a project of its own (`cohort_<slug>_underwear`), never exported and never on a holdout. Final sets keep the nude formula, word for word.
- The runner only reuses pods made for turnarounds. Before, it took any running pod and stopped it on exit.

First GPU test (four characters, underwear, draft tier): `front_vs_back` and the elbows passed in 4 of 4, but no set passed everything. Three causes, all changed since:

- The mannequin fit let the legs move out of the picture plane, which the front cannot show, so side views got a walking stride (Henrik 398 mm at the feet instead of 273). Legs are now held side by side.
- The head tilt of the photo was not matched, so the front chin sat about 20 mm off the other views. The fit now matches the chin height.
- Re-rolls were scored on the worst pair only, so a better view was thrown away while another pair was worse. They now go to the view furthest from its own mannequin (`mannequin_gap_mm`) and are scored on the total miss (`mirror_excess`).

Second GPU test (six characters, underwear, draft tier): the pose gate passed for Henrik and Inti; Henrik also passed the full audit. Soraya missed by one wrist (36 mm, limit 30). Zuri, Tane and Akiko still failed on views that H3 drew away from their mannequin. Changed since:

- When a re-roll swapped back to an earlier picture, the project's slot kept pointing at the other one, so the audit and the export saw a different set from the one that was checked. `_use` now does both.
- After each round, `best_combination` picks the set that agrees best out of all candidates, instead of swapping one view at a time.
- Inti's remaining audit failures are lighting (left/right balance, neck shadow), not pose.

Third GPU test (Soraya, Tane, Zuri, Akiko; underwear, `confirm` tier, three re-roll rounds, 30 December 2026): no full pass, but every limb height passed and each set missed only on outlines. About $4 to $5 of balance a character, on an account other pods were also drawing on.

| Set | Pair that fails | Median / p90 mm (limits 3 / 12) | After one scale and shift |
| --- | --- | --- | --- |
| Soraya | `front_west_vs_back_east` | 4.0 / 8.0 | 2.0 / 6.8 |
| Zuri | `front_vs_back` | 4.0 / 8.0 | 2.6 / 7.1 |
| Akiko | `front_vs_back` | 4.0 / 11.0 | 2.2 / 8.0 |
| Tane | `front_vs_back` | 5.0 / 13.0 | 2.0 / 15.3 |
| Tane | `front_west_vs_back_east` | 3.0 / 14.0 | 3.0 / 14.4 |

- The mannequins mirror to 0.0 mm, so none of this comes from them. In these pairs the back view is 1 to 1.5% larger than the front once both are scaled crown to sole: the crown and soles are drawn slightly closer together. More re-rolls did not remove it.
- Tane fails either way: his `back_east` feet are about 13 mm out, and no mix of his saved pictures passes.
- The joint sculpt fit solves a scale and shift for every view (`sculpt/joint/fit.py`, `camera`), so it can absorb a size difference like this. Not yet tested on these sets.
- Tane, Zuri, Akiko and Inti also fail the audit on lighting, starting with the front picture itself.

**Size alignment (the owner's decision, 30 December 2026).** `compare_mirrored_outlines` first measures a pair as drawn. Only if that misses does it fit one size and one shift for the whole figure, then applies the same 3 / 12 mm limits. If the best fit needs more than 2% in size or 15 mm up or down, no alignment is applied and the pair fails as drawn. Reports keep the `drawn_*` figures beside the aligned ones, with `size_pct` and `lift_mm`. What it gives up: a view whose body is up to about 4 mm too wide on each side now passes; 5 mm still fails.

Re-check of the saved sets with this rule: the pose and body checks pass for Soraya, Zuri, Akiko (`confirm`), Henrik and Inti (draft), and fail for Tane. The full audit passes for Soraya and Henrik; Zuri, Akiko and Inti fail on lighting only. All nine old nude sets still fail.

### Lighting: where the audit failures came from (30 December 2026)

Measured on saved pictures of every step (casting, baseline, framed baseline, all ten views) of the nine dev sets and six underwear sets:

1. **The side light is copied, not relit.** A key light in the casting picture reaches the baseline and then every view, from the same side of the frame, even from behind (Idris +0.84 stops in the casting picture, +1.1 in front, back, above and below). The prompt asks for symmetrical light; the picture wins. Zuri is the exception: her side light first appears in the baseline.
2. **Our own colour match deepened the shadows.** `_calibrate_png_bytes_to_hero_skin` took a constant off the lightness, which darkens shadows more than lit skin: up to 0.2 stops at the framed baseline, and it runs again on every view.

Changed in `run_cohort_mannequin_turnarounds.py`; the prompts and the audit limits are untouched:

- The colour match now multiplies the light, like exposure and white balance. Shadow depth stays as H3 drew it.
- `_even_side_light` lights the framed baseline from both sides alike before it becomes `<Picture 1>` of the front. It blurs at 3% of body height, so detail and small skin marks stay. Larger uneven marks (vitiligo) can lose a little contrast.

Fronts that pass the per-view audit, out of 14 framed baselines (Ciara not included): 5 before, 12 after. Both Akiko fronts still fail on the shadow under the chin (1.96 dressed, 2.04 nude, limit 1.95); H3 deepens it in the baseline, so she needs another baseline seed.

**Not yet proven:** no view has been rendered from an evened front. Existing sets keep the old light until front and views are rendered again (`--force-all`). In the underwear sets, grey cloth on dark skin adds to `skin_shadow_depth` (Zuri: 1.43 with cloth, 0.91 on skin alone), so judge that figure on the nude set.

### Nude prompts and Ciara (30 December 2026)

- The nude and underwear prompts differ in the clothing words only; `test_nude_and_underwear_prompts_differ_in_clothing_only` holds them together. The posed mannequin, colour match, evened light, re-roll scoring and size alignment are shared code, so nude sets get them too.
- `--sampler euler` is new. The default stays `lcm`, which made every set so far: Euler has only been compared on pictures made from words alone, not on turnarounds.
- Ciara's set (`cohort_ciara`) misses by little: elbow heights 23.8 mm front to side (limit 20) and 26.0 mm on the right (limit 25), and `above` is 0.45 stops uneven (limit 0.42). No mix of her saved pictures passes everything; the one that passes on pose uses an `east` from before the colour match (10.8 ΔE off).
- She was **not** rendered again. Her source picture (`gen-e505fe9b`) was prompted as an unclothed 18-year-old with sexualised body wording, while the manifest says 22. She needs a new source picture first: 22, plain wording, base underwear, arms in the scan pose. The dressed picture `gen-8bc18887` shows her face and build, but with raised hands.

### Lighting fix proven on a full set (30 December 2026)

Tane, underwear, `confirm`, same seeds and same base picture as before, all ten views rendered again from the evened front (`--force-all`, one re-roll round, $2.12 of balance):

| View | Left/right before | After (limit 0.42) |
| --- | --- | --- |
| front | 0.55 | 0.09 |
| back | 0.47 | 0.35 |
| above | 0.68 | 0.32 |
| below | 0.58 | 0.16 |

No lighting check fails any more, and shadow depth fell in all ten views. H3 still adds a little side light of its own in `back` and `above`. The set fails on pose only: `front_vs_back` p90 14.0 mm, `front_east_vs_back_west` 6.0 / 17.0 mm, elbow and wrist heights. Underwear sets are tests only and never feed normals, depth or the sculpt: the cloth would be baked in.

### Ciara's new source picture: candidates (30 December 2026)

`scripts/make_source_picture.py` redraws a dressed picture of a character in base underwear, in the scan pose and even light. Six candidates (three seeds, LCM and Euler, about $1) are in `workspace/playground/cohort_ciara/source_candidates/` with `prompt.txt`, `report.json` and `choice.png`. All six hold the pose, and left/right light is 0.17 to 0.27 stops. The audit's `neck_shadow_depth` failure on them (4 stops) is hair beside the neck. Nothing uses them until the owner picks one; `CIARA_HERO_PATH` in the runner then has to point at it, and her baseline has to be made again.

## What was measured for the sheets (1 January 2027)

48 paid pictures of one character on an RTX PRO 6000. They decide how the sheets are wired and when one is drawn again by itself (`sheets.RIGHT`).

| Question | Result | What was done |
| --- | --- | --- |
| Does the hair sheet need her hair from behind? | Without it 2 of 5 had flat clay for hair and the other 3 loose waves; with it 5 of 5 had her curls | It is sent as the fourth picture |
| Should the clay hair be as long as in the photograph from behind? | One picture: flat clay hair again, on a seed that was right before | Not done |
| Shave her first, or shave and turn in one step? | Face shape off by 1.4 % against 2.6 % (medians of five) | Shaved portraits first, then the body sheet. Not yet drawn as a real body sheet |
| Can words alone shave her on a locked seed? | Face 0.39 to 0.50 alike: another person, 3 of 3 | Never done |
| Do hands and feet get better when the sides are drawn apart? | 0 of 5 right; together 3 of 7 | Left together |
| Do they when the side cameras are turned a little, and the words say what is seen from each side? | 7 of 7 right, among them three seeds that had failed | Done. Each row has to be spelled out: with "in the same four ways" for the right hand, its palm came out as its back |

A sheet is drawn again by itself once where at least 8 of 10 came out right, twice where at least half did, and not at all below that or where nobody measured. Count anew when its words or references change.
