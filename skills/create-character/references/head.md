# Which step makes which fault in a head

Use this once you have seen a difference from the casting picture. The modules are in
`craft/thrum_pipeline/sculpt/joint/`, each with a docstring that says what it reads, writes and measures. The page's own
code is in `craft/web/lab/`.

## Find out whether it is real

- **The map or the page?** If a map under the close-up already shows the fault, a step of the build made it. If all maps
  are right, the page's shading did.
- **One picture or several?** Each picture has its own light and small errors. A difference that only one sheet shows
  belongs to that sheet. The casting picture is the exception, because the face follows it alone.
- **Is the picture simply softer?** Blur the page to the picture's sharpness before you call pores or lashes too strong.
  Compare with the full-size picture that `close_ups.json` names. The copies in `targets/` are too small for it.
- **Which part carries it?** Give the skin one colour, switch off relief or shine, or hide one part of the page.

## Contents

- [Colour and light](#colour-and-light)
- [Skin detail](#skin-detail)
- [Form, eyes and brows](#form-eyes-and-brows)
- [Hair](#hair)

## Colour and light

| What you see | Where it comes from | Where to mend it |
|---|---|---|
| The whole person tinted, or right in one light and wrong in others | Redrawn sheets are tinted, and the lamps make up for it | `sheet_colour.py`, then on from `pictures`. Open a sheet with `sheet_colour.picture` |
| The head tinted although the sheets agree | The average includes pictures in another light | `white.py --noted` |
| One place too light, dark or red in every picture | Bounced light and shade were left in the colour | `skin_meter.py` |
| Cheeks, nose or lips in another colour than in the casting picture | The redrawn heads blush elsewhere | `as_cast()` in `skin_meter.py` |
| Ears, nostrils or mouth corners oddly tinted | The page lights hollows wrongly, and the colour was then corrected for it | Compare with a path tracer: `light_truth.py`. Mend `web/lab/skin/`, then measure the colour again |
| Dark stripes beside the nose or on the lids | A shape is a little off, and its shade was painted into the colour | The shape first, then `SHADE_ALL` in `skin_meter.py` |
| Shade under the chin or beside the nose far too dark | The lamp was found without asking that place | `skin_light_page.py --look <folder>` marks what it asked |
| Lips or lids too shiny | Shine by place | `skin_shine.py` |
| Lines across chest, arm or thigh that no map has | Two pieces of the page's light maps meet there | `skinInside` and `skinSkyAt` in `web/lab/skin/shader.js` |

## Skin detail

| What you see | Where it comes from | Where to mend it |
|---|---|---|
| Marks beside their place, double edges | The picture lay beside the sculpt when it was read | `beside()` in `skin_sheets.py` |
| Freckles missing or elsewhere | They were read from a redrawn head | `skin_spots.py`, `face_traced.py` |
| Pores and lines all too strong or too weak | The colour already holds their shade, and relief adds to it | `face_shade` in `skin_meter.py` |
| Skin like wax | Relief was measured on heads softer than the person | `settle_grain` in `skin_meter.py`. Check the shaded cheek, where too much turns pores into pits |
| Pores in another pattern than the person's | They were read from a redrawn head | `skin_pores.py` |
| Creases flat, as if cut off | The relief ran out of range | `relief_files()` in `skin_sheets.py`. The bake prints how much goes beyond |
| Folds of the lids gone | They were taken for lashes | `Hairy._lashes` in `skin_sheets.py` |
| A fold that is there twice | It is in the colour and in the shape | Keep it out of the colour |
| Leathery patches where no picture shows the skin | Ready-made pores, drawn too strongly | `relief` in `skin.json`, which `skin_meter.py` sets |

## Form, eyes and brows

| What you see | Where it comes from | Where to mend it |
|---|---|---|
| Every part passes and it is somebody else | The pictures were bent onto the sculpt before they were compared | `onto_cast.py` lays the sculpt onto the casting picture |
| Lumpy cheeks, eyes too wide, a face that gets worse with every run | A step matched skin with skin, though freckles differ on every sheet, or went on from its own last result | `onto_cast.py` uses a few sure places (nose, lips, eye corners, outline) and reads camera, places and form from the sculpt itself every time. Keep both |
| Nose, lips, chin or jaw wrong from the side while the front agrees | The depth came from something other than the sculpt and the profile, such as shading | `onto_side.py`. `onto_cast <id> --check` says how far the outline is off |
| Cheeks too round, no hollow below the bone | Shaved heads are drawn rounder than the same person with hair | `onto_cast.py` reads the outline of the casting picture. Without one, `form.py`. Compare shaved heads with `head=shaved` |
| Eyes open too little | The opening was read from a shaved head | `lids_open.py`, `opened()` in `eyelids.py` |
| Irises, lashes or brows that are somebody else's | They were matched to a redrawn head | `cast()` in `from_studio.py`, `settle_face.py --cast` |
| A lid without its crease, or with a coloured line | The fold is flat where the picture has a line | `creases()` in `settle_face.py`, `lidCrease` in `web/lab/eyes/lids.js` |
| A lash line like a painted band | Too many short hairs between the strokes | `BEHIND` and `UNDER` in `lashes.py` |
| Lower lashes lost, a bright rim round the eye | Matched to a redrawn head, whose lashes are paler | `under_lashes` in `settle_face.py` |
| Lashes thin and pale, brows like combed lines | Settled under an older lamp, or the strokes were drawn again | `settle_face.py` after the lamps, `OWN_STROKES` in `brow_hairs.py` |
| A pale arc along a brow, a smudge at its end | The skin under the brow was read from the brow | `beside_brows` and `_thin_ends` in `skin_sheets.py` |

## Hair

| What you see | Where it comes from | Where to mend it |
|---|---|---|
| Lies like a cap, no roll at the forehead | Strokes and outline are known, the rise and fall of the surface isn't | `hair_form.py` |
| Combed straight, or waves in step | Locks hide one another's waves, so they are read too small | `hair_waves.py <id> --ours`, then `HIDDEN` and `table()` there |
| Lighter in one portrait, darker in another | The lamps were found from skin alone | `skin_light_page.py` after the hair is laid |
| Dark scratches all over | Loose hairs have the shade of the hair they lie on | `LOOSE` in `web/lab/hair/long.js` |
| Ends like a thin dark net | Every lock ends by itself | `tress` in `web/lab/hair/lay.mjs` |
| Hair on jaw or neck that the pictures show bare | Each portrait hangs the hair differently | `bare` in `web/lab/hair/lay.mjs`, `off_bare_skin` in `hair_form.py` |
| Soft hair or ears beside a sharp face | The page's lens is open wider than the photograph's | `WIDE` in `web/lab/lens.js`. Judge strands with `&lens=0` |

## Try a change before it goes live

A bake takes about ten minutes, so make it beside the live skin: run `skin_sheets` with `--as <id>-try --like <id>`, then
`skin_meter <id> --skin <id>-try` and `close_ups <id> --skin <id>-try`. Delete the trial afterwards. Don't save files
under `web/lab` while a step is reading the page, because the page reloads in the middle of the measurement.
