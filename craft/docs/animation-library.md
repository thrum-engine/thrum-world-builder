# Moving a second rig from the same recordings

A calibrated take contains one film with simultaneous views. The starting pose gives camera placement, landmark names and body scale. The solver produces the joint motion at the original rate and the support of the feet on that clock. Freeze the solve after inspecting the views. The recording can then travel without the original performer’s mesh, tracking models or solver caches.

## Create the library once

Start in `world-builder/craft`. The library below is an example of a directory under `workspace/studies/motion`. It must have a `takes.json`, with one MP4 and a same-named calibration JSON per take. Its measured tracks are in `solve/<film>/performance.npz` beside the directory. Use the original rig and the existing motion stage to make them.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m thrum_pipeline.sculpt.joint.mocap.archive \
  workspace/studies/motion/performances workspace/studies/motion/reviewed \
  Walk Jog Wave
```

Name the takes you want to keep. Without names it saves all the takes. Keep rejected films outside the approved library. The command creates a new directory, refuses to replace an existing one and verifies the source model, camera sheet, film, clip type, motion channels, support and exposure indices before it publishes. For a pickup, keep the wrist-marker observations and the calibrated object visible in at least two cameras during the grasp. The freeze step records the contact interval in source exposures, before retargeting. The original source solver version stays in the recording. The manifest binds each track to its SHA-256 digest. The copy keeps the film for review and the calibrated props. A directory that contains all the files is sufficient to move to a new machine with the toolchain installed.

To solve a new or previously frozen set again from the cameras, keep the original calibration actor installed. Run the measurement once on the Mac through the shared queue.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.sculpt.joint.turn --gb 8 --name camera-check -- \
  .venv/bin/python -m thrum_pipeline.sculpt.joint.mocap.archive \
  workspace/studies/motion/performances workspace/studies/motion/reviewed --measure
```

This command reuses current measurements, refits obsolete ones and refuses a changed original track. It first replays the saved rotations on the calibration skeleton. Each camera gets the projected centre of every wrist and ankle cuff, including frames where the pose detector lost an elbow. An excursion above 1.5 marker widths for two or more consecutive exposures at 24 fps blocks publication. If two other independent views support the joint throughout that interval, the report lists a camera conflict for review instead. Inspect `solve/<film>/projection.json` even after a failure. A successful library also contains `<film>.projection.json` beside each motion track.

Hand articulation is fitted in a second pass. A crop can move all 21 landmarks together. Each hand in each retained view gets a separate translation, removed analytically from the pixel errors and their derivatives. The wrist marker still locates the joint. Only forearm rotation about the wrist axis, hand rotation and finger joints can change. If a thumb contact alternates across solver iterations, the fit bisects the step. An unsettled fit stops the recording.

A small residual leaves several questions open. Check fingers, torso, foot contacts, transitions and playback speed on each receiving rig in the viewer. Inspect the corresponding recorded views of the same instant, including the panels the solver could not use.

## Run one command for a new subject

A subject starts as a completed dressed studio sculpt with its own face and expression sheets. Put the reviewed body library under `workspace/studies/motion/reviewed`. Provide this subject’s own approved talking films and recordings under `workspace/studies/speech/capture/<subject>` for captured dialogue. A motion library contains no face, identity or voice overrides.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m thrum_pipeline.sculpt.joint.person "workspace/joint/$subject" \
  --tag "$tag" --id "$subject-$tag" --animate --performer reviewed \
  --sheets "$sheets" --here 1
```

Use the actual subject, version (such as `v1`) and accepted sheets directory. Each local stage enters the shared Mac queue. For a body-only transfer to an already published rig replace `--animate` with `--only motion` and omit `--sheets`. Keep the animation checklist for a complete build. The separate `--only` test skips that checklist.

The receiving character supplies its own leg span, limb axes, support patches, hands, body mass distribution and starting stance. The object and the grip share an exposure clock. The solver fits the fingers to the object and floor using the target's posed tissue, including the shape corrections used by the viewer. The transfer scales root travel and treadmill motion by measured leg length. It keeps the original joint angles and support observations as starting data, then solves the contacts, balance, action timing and transitions. Each final binary names the target body in its clip index. The index and the pose log both identify the original track. Never pass `fresh` on a frozen library. If a tracker improves, measure the original captures again, compare both versions and freeze a new library.

## Replay the local rehearsal

Use the frozen library at `workspace/studies/motion/multiview`. It contains Walk, Jog, Run, Jump, Wave, PickUp and Turn. The generator also builds an idle pose, starts, stops, transitions and a range-of-motion clip. The older `rehearsal-reviewed` directory is retained for reproducing the six-take build. Use this dry run in a shared tree to inspect the requested step without replacing the actor's current motions.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.sculpt.joint.person \
  workspace/joint/rehearsal-new --id rehearsal-new-v1 --tag v1 \
  --only motion --performer multiview --list
```

Omit `--list` only for a target whose motions you intend to rebuild. A saved library includes its own film and editable calibration. Changing one of them requires another freeze from source. Copy the complete directory, including every `.performance.npz` file. No model download or cloud call is required for the frozen body recordings. Fitting a face for the first time requires the local landmark and segmentation models.

The same workspace contains the rehearsal's expression and face sheets under `workspace/performance/sheets/rehearsal-new` and her recorded dialogue and measured landmarks under `workspace/studies/speech/capture/rehearsal-new`. They are local files. The following command lists every step of the dressed rehearsal build, including the final checks.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.sculpt.joint.person \
  workspace/joint/rehearsal-new --id rehearsal-new-v2 --tag v2 \
  --animate --performer multiview \
  --sheets workspace/performance/sheets/rehearsal-new --here 1 --list
```

Removing `--list` rebuilds the rig and any missing or changed animation stages in the specified actor folder. Use a separate working copy while another artist is working on the same actor. Keep the queue shared on the Mac. A clean run needs the dressed sculpt and approved studio inputs mentioned above, including the shared face basis and local build tools. It can start without previously fitted speech tracks, motion clips, clothing or facial expression files.

## Choose the actor the viewers open

The registered cast lives in [animation_pool.json](../thrum_pipeline/sculpt/joint/animation_pool.json). Use `featured` on at most one member. The member’s `subject` and `tag` identify the published build. Declare former actor ids in `aliases` to keep bookmarks working and replace previous versions in the menus. The publisher leaves other actors and the old export files alone. After editing the list, refresh an existing installation with `.venv/bin/python -m thrum_pipeline.sculpt.joint.cast_index`.

Open `/showcase.html` for the live character, `/lab/playground.html` for motion controls and `/sculpt.html` for the dressed sculpt. In a studio without the older portrait gallery, `/` opens the featured actor. For a registered actor the inspector verifies the model against the same SHA-256 digest. It reuses the studio's front and profile portraits when available. It never needs a body reference photograph. Publishing a new studio mesh retires the previous animation binding. Rebuild the fitted group after changing the sculpt.

## Add actors to the transfer test

`thrum_pipeline/sculpt/joint/animation_pool.json` lists the actors and the recordings they share. Each member needs a distinct `subject`, its version `tag` such as `v1`, and the path to its own approved `sheets` within this working copy. Give it a short display `label`. Set `speech` to true once the speaker has an approved capture archive. The flag makes missing speech fail the test. A silent member still gets the motion, clothing, expression and mouth checks. Use `--pool path/to/cast.json` for another group.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m thrum_pipeline.sculpt.joint.animation_pool --list --showcase .
.venv/bin/python -m thrum_pipeline.sculpt.joint.animation_pool --build --showcase .
```

The second command builds the cast in `workspace/animation-build`, calling `person.py` sequentially through the Mac queue. It keeps the studio's source actors intact. Use `--check --showcase .` to recheck the same inputs or `--build --showcase .` after a change. Omitting `--showcase` operates directly on the working copy and is intended for a separate build directory.

The transfer checks require different bodies, rest skeletons, faces and mouths, the same expression and clip names, and the same measured movement, timing and cameras. They reject a second export of the first skeleton. Inside the build directory, see `workspace/joint/<subject>/<tag>/person/animation/receipt.json` for the file and track fingerprints.

Set `showcase` to `false` on a comparison actor to keep it in the transfer checks without offering its fitted files in the viewer. Every offered actor needs a matching studio sculpt, a dressed mesh, fitted eyelids and a verified set of animation files. The loopback viewer switches via `web/.local-reference/showcase/index.json` only after all checks pass. An open tab keeps its version through every change of outfit or line. Reload to see the new one. All fitted files, portraits and comparison films stay local.

The recording describes the performer’s action. The receiver’s bone lengths, hands, contacts, face and clothes must be fitted afresh. Watch the same moments across all actors before accepting changes. Check the approach to each gait separately from its steady cycles. Missing transition clips can cause a collision that never happens at steady speed.

## Save measured speech

Keep the speaker's multiview movies and camera slates, the approved WAV recordings and their exposure clocks together. Start with a directory containing `speech.json` and the WAVs. The choice file is an array of objects with `id`, `voice`, `movie` and `calibration`. The two paths are relative to that file. The first entry for a line is its primary reading. Supply a separate entry if a different reading changes the words.

After the films have been measured and reviewed, create a **new** capture directory. Run this from Craft. Set `recordings`, `choices` and `destination` to the input directory, choice file and new output directory. The operation reads the original camera caches and stays offline.

```sh
THRUM_OFFLINE=1 .venv/bin/python workspace/studies/tools/turn.py --gb 2 --name speech-archive -- \
  .venv/bin/python -m thrum_pipeline.sculpt.joint.speech.archive \
  "$recordings" "$choices" "$destination" --with-measurements
```

Move the complete resulting folder to `workspace/studies/speech/capture/<subject>` in the receiving build. The included observations contain the camera solve, face markers, shoulder track where available, expression trajectory and mouth masks. The receiver checks the movie, calibration and measurement digests, verifies agreement between views and fits the performance to its own rest mesh. It does this without another landmark or segmentation pass. The local GNM model, landmark definitions, expression basis and actor's own sheets are still required.

A missing or changed member of a declared measurement bundle stops the build. If the films have never been measured, omit `--with-measurements` to archive only the source material. First-time tracking then uses a separate queue slot per film. A new performance still needs review from both directions, including consonants, the visible tongue, lip closure, tooth clearance, eye blinks and the return to rest.

### First line without an existing voice

Use the approved, clothed portrait sheet to prepare a calibrated plate. Write a JSON array with one direction per take. Include `id`, a unique film `name`, the exact `text`, `seconds` including pauses, a `moment` that describes an everyday task, `"audio": "camera"` and `"style": "routine"`. Keep the task near eye level so the lips remain visible. Review each performance. A still eyeline alone does not ensure a conversational reading.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m thrum_pipeline.sculpt.joint.speech.direct \
  --new "$subject" "$plate" "$directions" "$unused_job_folder"
```

This prepares the video jobs without renting a machine. After production, watch all views and listen to the actual words. For an accepted take, the choice file entry contains `id`, `movie`, `calibration` and the checked `transcript`. Use the original film and its matching JSON from the job’s `inputs` directory. Paths are relative to the choice file.

```sh
.venv/bin/python workspace/studies/tools/turn.py --gb 3 --name first-dialogue -- \
  .venv/bin/python -m thrum_pipeline.sculpt.joint.speech.archive \
  --new "$subject" "$choices" "$destination"
```

This preserves the film and derives the WAV and word times from the recorded voice. Review the head agreement and the expression on the actual receiver. Keep temporary preview output separate from the archive so the original reading stays reproducible. Once measurements are complete, repeat the import to a new directory with `--with-measurements`. Each actor uses its own face sources, even when two actors say the same words.

### Use the same face for the film and the neutral mouth

When a paired slate was made from the master, include the original directory containing `head.png` and `profile.png`. Its name must be the master ID on the slate. For example, after measuring the accepted films, archive the camera readings with the two source portraits in a fresh directory.

Choose `workspace/studies/speech/from-master/<subject>` to keep a previous recording session in place. The actor build, speech playback export, comparison films and verification all read this directory when it exists. An incomplete archive stops the build. Actors without this directory continue to read `workspace/studies/speech/capture/<subject>`.

```sh
destination="workspace/studies/speech/from-master/$subject"
THRUM_OFFLINE=1 .venv/bin/python workspace/studies/tools/turn.py --gb 4 --name freeze-dialogue -- \
  .venv/bin/python -m thrum_pipeline.sculpt.joint.speech.archive \
  --new "$subject" "$choices" "$destination" --with-measurements --master "$master"
```

All readings, including alternates, must identify those exact images. The measurement bundle and the source pair stay in the private capture directory. The ordinary animation build checks both portraits before using cached observations. Earlier libraries without a pair retain the previous behaviour.

The mouth step reads the line of contact, the extent of the red and the fine creases directly from the front master. The crown step uses a calibrated exposure of that same pair to register the visible line and the profile on the exported mesh. Both arches move together once, using clear views of the upper incisors from each film. A missing, conflicting or out-of-range height estimate stops that fit.

The `registration` entry in `fitted.json` records which exposure was used, the bite shift, the front error and the profile depth error. Check `profile_offset_px` separately. It is the vertical difference between the two views at contact and is excluded from the depth error. Watch the original and the dressed viewer from both angles, including rest, full closure, opening and release. A small depth error alone can still conceal a visible height mismatch.

## Resume a build

Run the same command with `--list` to see which stages need attention. Omit `--list` to build them and run the final file check. An unchanged build should list all stages as current and run the file check. The build record lives under `workspace/joint/<subject>/<tag>/person/animation`. Check its individual logs when a stage fails.

A captured build visits `speech folds` before `living`. It reads each measured front panel once, including when several readings share that performance. The fitting step compares the relaxed and speaking face in the same take so that a compressed patch above the lip need not inherit a crease seen only in a held expression. The build measures lid opening on each frame to choose sharp views and uses the original actor's exposure clock throughout. A build without captured films explicitly uses photographs alone, even if an old speech study is on disk.

Each version of a face gets its own fitted tracks under `web/public/lab/speech/<subject>-<tag>/`. The index records the actor ID and the digest of the final rest surface. The companion films and clocks stay local under `web/.local-reference/<subject>-<tag>/`. Older characters can still use an unversioned folder if no versioned index exists. A mismatched index needs a new fit. Keep the original speaker’s archive intact.

The resume check looks inside the generated indexes. For example, losing a face track invalidates captured speech and the crowns that use its dental observations. It leaves body motion and clothing in place. Losing a numbered motion binary or the receiving skeleton's measured track invalidates motion. Each rebuilt package still goes through the file check. An individual clip rebuild keeps its prior position in the viewer. Rebuilding the full library removes superseded actions from the index. The active files are the ones named in the index, since a page can still be reading a previous version while the files change.

### Compare builds

The final check writes `receipt.json` next to `state.json` on success. Keep the receipt with the build it describes. Save a copy before rebuilding the same folder. It inventories the viewer files used by the build, including the active motion tracks, mandatory clothing and any captured dialogue. Portrait settings, extra outfits and unused files from earlier fits are outside the comparison.

```sh
.venv/bin/python -m thrum_pipeline.sculpt.joint.mocap.receipt "$first" "$second"
.venv/bin/python -m thrum_pipeline.sculpt.joint.mocap.receipt "$first" "$second" --transfer
```

Set `first` and `second` to the two receipt paths. Use the first command for two runs with the same inputs. It reports changed, added or missing products. Use the second for a different skeleton. It checks the source recording, retained views, exposure count and hand timing for every measured movement. It allows stride scale and output motion to change. It rejects a change of identity or appearance alone when the joint hierarchy and local rest offsets match. Both commands compare snapshots from successful checks. Run the final check again to describe current files.

## Review on the Mac

For captured speech, visit `http://127.0.0.1:5173/showcase.html?c=<subject>-<tag>&open=voice&choice=reference&keep=1&wear=sport` on the Mac and select **Side by side**. Pause at a consonant, drag the time control, then switch between **Front** and the recorded angle. Use the same actor version throughout. Install the matching studio portrait package with the build for visual comparisons. Its `targets.json` supplies the portrait framing and lighting. With no portrait the viewer opens on its general view, which can change the apparent head angle.

Open the character in `showcase.html?c=<subject>-<tag>&open=move&wear=sport`. Compare the front and side on the original clock. When a third view is present, check an occluded hand or foot against that view. In particular inspect support during approach, planted feet through a turn, the release of a hand, the peak and landing of a jump, and transitions back to idle. The animation file check catches binding, provenance and format errors. It cannot certify plausible movement, clothing clearance or convincing acting.
