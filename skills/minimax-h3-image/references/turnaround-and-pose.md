# MiniMax H3 Image turnarounds and pose separation

Contents: [All views in one picture](#all-views-in-one-picture) · [Two-wave 10-view protocol](#two-wave-10-view-protocol) · [Separating pose from appearance](#separating-pose-from-appearance) · [Structured JSON retention prompts](#structured-json-retention-prompts) · [Coverage, lighting, and multi-view texture limits](#coverage-lighting-and-multi-view-texture-limits)

## All views in one picture

Draw the views of one person as one sheet whenever you can. They then share light, skin and proportions: freckles in the front and three-quarter views agree at 61–75% on a sheet, and at 38% when the views are drawn one by one. A sculpt fitted to a sheet came out as good as or better than one fitted to ten single pictures. The studio does this in `world-builder/craft/thrum_pipeline/playground/` (`casting_sheet.py`, `sheets/`), with its own checks for every view.

- **Casting sheet, words and seed only, `11008×5504`:** three whole figures side by side (front, left side, back) and two large portraits (front, left profile), described photograph by photograph in one brief. A pixel covers about 0.13 mm on the portraits and 0.33 mm on the figures. Its skin has been through no redraw, so read skin from here first.
- **Sculpting sheet, three references, `6400×9600`:** eight whole figures and ten heads without hair. The references are a clay render of the whole layout in the person's own proportions, the chosen picture, and their head cut out of it. A pixel covers about 0.6 mm on the figures and 0.2 mm on the heads.
- **The clay decides the build.** H3 copies a mannequin's proportions to the pixel, so a generic one changes the body. `sheets/figure.py` reads the proportions from the chosen picture first.
- **The light has to be right in the chosen picture.** Every sheet copies its lamp.
- **Pores and fine lines need a picture of their own.** With 18 views in one picture there are too few pixels per millimetre for them. Regrow each view larger from the person's own words, see [Regrowing a view](comfyui-recipes.md#regrowing-a-view-larger).
- **Name every place on the sheet.** With twelve faces on one sheet, one line for each place ("second row, third picture: …") keeps them in order. A list of expressions alone slips by one or two places.
- **Say where hair hangs.** Without a word about it, the front view shows hair before the shoulders and the side views show it behind them. "All her hair hangs behind her shoulders in every picture" settles it.

Use the two-wave way below when single pictures are needed, or for repairing one view.

## Two-wave 10-view protocol

1. **Lock the hero front first.** Generate and approve the front photograph at 48 MP before spending GPU time on the remaining nine angles.
2. **Wave 1 (Cardinals — `front`, `west`, `east`, `back`):**
   - `west` (+90°), `east` (−90°), and `back` (180°) place the locked `front` anchor in `<Picture 1>`, add a close-up face crop in `<Picture 2>` whenever the face is visible (`west`, `east`), and place the pose guide last.
3. **Wave 2 (Obliques and pitch — `front_west`, `front_east`, `back_west`, `back_east`, `above`, `below`):**
   - Each 45° or 135° oblique binds both adjacent Wave 1 cardinals first (for example `front` + `west` for `front_west`, `back` + `east` for `back_east`), adds the close-up face crop on frontal obliques, places the pose guide last, and explicitly instructs: `"Take the camera exactly halfway between the two anchor angles."`
   - `above` (+28°) and `below` (−22°) bind the locked full-body `front` anchor first and the pitched pose guide last, omitting any frontal direct-eye-contact close-up portrait so giant lens-staring eyes do not pull gaze toward the pitched camera.

## Separating pose from appearance

Evidence from `world-builder/craft/proof/83-body/POSE.md` and `REALISM.md`:

- **Do not put a shaded grey 3D mannequin in `<Picture 1>` alone.** A shaded dummy in slot 1 yields >98% silhouette overlap because H3 copies its generic build, rigid shading, and blank face. Always anchor `<Picture 1>` with a real/hero photograph once available, and relegate the pose guide to the final slot with an explicit exclusion clause.
- **Swap to a joint-line guide if dummy proportions still bleed.** A clean line drawing retaining shoulder, elbow, wrist, pelvis, knee, ankle, hand/foot silhouettes, and coarse head bearing — while omitting torso shading and facial features — preserves the subject's true widths and open eyes better than a shaded mannequin.
- **State open eyes explicitly on hairless/bald sculpt prep.** Requesting a bald scalp and bare brows without writing `"both eyes open with visible irises, pupils, whites, and natural lid folds"` can cause H3 to render closed eyes.
- **Hold one frozen statue pose and gaze across every view.** Thrum's validated pose is MakeHuman Forward-W / Open hands (elbows gently bent forward so side profiles keep the ribcage and waist unobstructed, palms forward with separated fingers). Only the camera orbits around the subject — her head, neck, limbs, and gaze never turn or tilt to follow the lens:
  - On pitched views (`above` +28°, `below` −22°), state the actual elevated or steep upward camera position in the optics clause (never leave `"camera level at waist height"` or an opaque floor on `below`), omit any frontal direct-eye-contact close-up portrait (let the full-body `front` anchor supply identity so giant lens-staring eyes don't override text), omit `"visible irises, pupils, whites"` and `"wet corneas"` on pitched views, and phrase gaze strictly positively (no `"NEVER looking up/down"` at CFG = 1.0):
    - On **`above` (+28°)**, describe gaze in **image-space / camera-relative visual terms** rather than `"gazing straight ahead"` or `"facing straight forward"` (which Qwen3-VL interprets as looking straight into the overhead lens): state that *because the camera is high above her level head, her eyes are cast downward toward the lower edge of the photograph with lowered upper eyelids and dark lashes softly veiling the tops of her irises as her gaze points horizontally out far below the camera lens*.
    - On **`below` (−22°)**, never mention `"glass floor plate"` or `"floor shadow"` (which either draws a reflective tabletop or triggers a dark heel cast shadow that makes the subject look tipped back on her heels). Describe the upright figure standing flat on an invisible horizontal plane suspended in an empty uninterrupted pure white void, with relaxed 90-degree standing ankles and uncurled flat toes so **both flat bare soles (heels, arches, balls of feet, toes) and the full underside of her chin, submental jawline, and nostrils** are unobstructed while her head remains level gazing horizontally well above the low camera.
  - On rear obliques (`back_west` +135°, `back_east` −135°), instruct that her head stays rigidly aligned with her torso facing 135° away, never glancing back over her shoulder toward the camera.

## Structured JSON retention prompts

When conditioning on 4–7 heterogeneous references (multi-angle anchors + face crop + wardrobe + pose guide), Qwen3-VL also accepts a structured JSON prompt declaring per-slot retention (`fully preserved`, `partially preserved`, `weak reference`), a one-sentence `summary`, and a detailed `expanded_caption`:

```json
{
  "subject_1": "(woman from <Picture 1>): partially preserved - keep exact facial identity, build, complexion, and skin marks while rotating the camera to front-left three-quarter.",
  "subject_2": "(face close-up from <Picture 2>): partially preserved - preserve exact eye shape, iris colour, lips, and left-right asymmetry; exclude its lighting and background.",
  "subject_3": "(pose guide from <Picture 3>): weak reference - match only camera angle, height, bent-elbow arms, and open fingers; exclude its grey surface and generic proportions.",
  "summary": "Unretouched full-length colour studio photograph of <Subject 1> from the front-left three-quarter angle matching <Subject 3>'s camera and stance.",
  "expanded_caption": "Camera level at waist height, 85 mm lens at f/8, sharp crown to soles. Soft neutral overcast daylight from slightly in front of the camera with diffuse white wall bounce filling the opposite side and beneath the chin. Matte cheeks with natural uneven skin warmth, subtle nose sheen, short soft floor contact shadows on plain off-white seamless paper.",
  "target_aspect_ratio": "2:3"
}
```

Use crisp prose by default for 1–3 inputs; reach for the JSON shape when 4+ references start bleeding attributes across slots.

## Coverage, lighting, and multi-view texture limits

- **Lighting balance & pre-sculpt audit gate:** aim for left-vs-right backdrop and body symmetry within ≤ 0.25 stops, body core shadow depth ≤ 1.05 stops, under-chin/neck shadow ≤ 1.35 stops, zero foreign studio equipment/edges in the backdrop, and ≤ 0.16 stops below-heel shadow on `below`. Run the automated pre-sculpt gate and inspect its stop-deviation shadow heatmap and zoomed defect sheet before exporting into the 3D sculpt pipeline:
  ```sh
  THRUM_OFFLINE=1 world-builder/craft/.venv/bin/python -m thrum_pipeline.playground.reference_audit <char_id> --sheet
  ```
  `POST /api/projects/{char_id}/export-sculpt` enforces this gate automatically (returning HTTP 422 on blocking failures unless `override_gate=true` is explicitly recorded).
- **Opaque privacy coverage (`feathered_blue_pigment`):** request flush matte cobalt-blue pigment with softly feathered edges and zero straps, rims, or compression. Hard dark colour borders induce 2–4° false normal steps in downstream Sapiens2 depth/normal predictors (`world-builder/craft/proof/83-body/DIRECT.md`).
- **Multi-view micro-texture caveat:** H3 synthesizes skin micro-texture independently per view (projected 64×64 fine-band correlation across angles measured `−0.038` to `0.024` in `world-builder/craft/proof/83-body/H3-TURN.md`). Use multi-view H3 photographs for macro shape, broad colour placement, and anatomical correspondence, never by averaging independent angles into a pore displacement map.
