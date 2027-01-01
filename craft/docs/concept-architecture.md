# Reference images to town and castle modules

Private prototype, 31 December 2026. Start in world-builder/craft. The local
[Vale study](../workspace/vale-study/) holds the generated study, five recipes
and cached checks. It is intentionally outside Git and has no release approval.

1. Agree on a mood image, materials and what the player can enter. Pick
   representative modules before drawing every address. For the Vale, one
   construction sheet supplied a gabled house, hip-roof hall, watchtower and
   gate. A solid curtain wall reuses the gate's masonry and merlon spacing.
2. Ask for isolated straight-on elevations under diffuse light, plain margins
   and visible grade. Leave the backdrop visible through a gateway. Keep an
   oblique view for independent inspection. A cinematic image needs this
   construction pass if it has perspective, shadows or occlusion.
3. Give each module an editable recipe and physical wall width. Use a single
   image or a Reference Studio lock. For sheets, use the Python helper
   thrum_pipeline.asset.concepts.architecture.measure.components(path) with
   a pathlib.Path to propose normalized crop boxes in reading order. Specify
   one crop per recipe. The production CLI currently processes one at a time.
4. Fit first. Inspect openings.png in the measurements folder. Check amber
   wall limits, cyan openings, green entries and pink merlons. Correct the
   crop, scale or openings in the recipe. Override boxes are normalized to the
   tight silhouette after cropping. The unobserved walls, room depth, roof
   returns, timber detail, normals and roughness are inferred.
5. Build and verify. Keep the hero and leaves for an active room. Place sealed
   street or distance models elsewhere. A passage must use mesh collision and
   stay open at all three levels. A curtain uses coverage wall and optional
   bays. Change depth_m, texture_px, mirror, finish, seed, coverage or bays
   without refitting. Budget changes do not rebuild. Reuse models for repeats.
   Keep the packed Blender masters and evidence in the job. Ship only checked
   runtime members into a private project via the existing asset make --mount.

Minimal recipe beside a front image

```json
{"schema":1,"id":"watch","family":"architecture","source":"front.png","span_m":5.8,
 "options":{"coverage":"enterable","depth_m":5.2}}
```

Local replay

```sh
export THRUM_OFFLINE=1
D=workspace/vale-study
py=.venv/bin/python
$py thrum.py asset recipes architecture
for id in tenement hall tower arch wall; do
  for stage in fit review verify; do
    $py thrum.py asset make "$D/$id.json" "$D/jobs/$id" --stage "$stage" --size 384 --samples 5 || break
  done
done
```

The example widths are assumptions. Review front.png in the fit directory
against the reloaded front in the review directory. The generic comparison
includes the full source sheet. Silhouette IoU is inappropriate for the
intentionally altered curtain. Geometry probes check entries and passages on
level ground. Only a ground-floor room is usable. No stairs or playable wall
walks are implied. The biggest visual issue is repetitive projected masonry
on reverse faces. Next, test a second unseen sheet, obtain side material
samples and check doors and traversal with the native player before release.
For regularly spaced urban windows use [frontage](concept-frontage.md).
