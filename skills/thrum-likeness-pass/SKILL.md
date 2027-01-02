---
name: thrum-likeness-pass
description: Bring the head of a character built from the studio's sheets as close to its reference pictures as it will go, area by area - lips, nose, eyes, ears, chin, forehead, cheeks, neck. Use when asked for a facial pass or a skin pass, or when skin colour, pores, creases, shine or lids on the page look wrong or have lost detail beside the photograph. Not for expressions and moving mouths (thrum-face-review), hair (thrum-hair-review) or the shape of a sculpt (thrum-sculpt-build).
---

# Likeness pass

The aim is a head that a person would take for the photograph at every distance. The pictures are the truth, and the pipeline is what gets mended: a difference is corrected in the step that brings it
in, so that the next character comes out right without you. There is no step for painting on a map or adding detail that no picture shows, and none is wanted. If a place can't be mended in a step, say so in the report.

Commands run from `world-builder/craft` with `.venv/bin/python` and `THRUM_OFFLINE=1`, through the queue of this Mac (`python3 thrum_pipeline/sculpt/joint/turn.py --gb 6 --name <what> -- <command>`),
because other sessions share its memory. The page has to be running on port 5173.

## What done looks like

`python -m thrum_pipeline.sculpt.joint.close_ups <id>` writes a sheet for every area in every large picture of the head, and `report.json`. You are done when you have looked at the sheets of all areas
at full size, each area is within the limits or its remaining difference has a named cause, and the whole portraits hold up as well, in their own light and in one the head was never fitted to
(`/lab/playground.html?c=<id>`, another light, turned). Report the numbers before and after, and what is still off.

Judge whole portraits first and last. All areas can be close and the head still look made: that happened here, and the owner saw it at a glance while every sheet looked fine.

With pictures of an unclothed person use `--check`, which prints numbers and writes no picture. Don't open those pictures.

## Reading a sheet

The left half is the picture, the right half the page, at the same millimetres a pixel. The tiles below are the maps the page drew it from: colour without light, relief, roughness, shine, how far
light gets through, and where the relief comes from a picture. If a fault is in a map, a step of the build made it. If all maps are right, the page's shaders make it.

The numbers follow the docstring of `close_ups.py`. Three things they don't tell you:

- **A difference counts when several pictures show it.** Each picture was drawn with its own light and its own small untruths. What only one of them asks for belongs to that picture. Correcting it makes the other views worse.
- **The pictures are soft.** Even the large ones show nothing finer than about a tenth of a millimetre. Before you call lashes or pores too sharp, blur the page to the same softness.
- **Contrast can be right while the look is wrong.** Numbers have passed hair that looked matted and lips that looked painted. What a person sees beside the photograph outranks them.

Compare with the full-size picture named under `from` in `web/public/actors/<id>/close_ups.json`. The files in `targets/` are copies 1600 pixels high, and judging detail against them has gone wrong more than once.

## When the areas are close and the head still looks made

`python -m thrum_pipeline.sculpt.joint.whole <id>` draws every portrait with hair beside the page, and `swapped_<photograph>.jpg` with one part after another changed over: the photograph with our eyes, ours
with hers, and so on for brows, nose, mouth, skin and hair. Mend the part that makes the photograph look made and ours look real. For something inside one part, such as dark lines all over the hair, hide the page's
objects one at a time.

Compare a face with the picture it was built from, and with no other. That is the one somebody was cast with (`<who>_cast.png`, first in the showcase's list of photographs): skin colour, freckles, pores, brows,
lashes, irises and how far the eyes open all come from it. Every time the model draws a head again these come out a little different, so a difference beside another picture says nothing about the build. The owner
has compared with the hair sheet and rightly asked why anybody would. The pictures of the hair are for the hair alone, and its colour too comes from the casting picture. The portraits with hair are the truth for the
form of the face, since a shaved head comes out rounder. The large shaved heads show the skin all round, but with a quarter to half of the grain and freckles.

A sheet drawn from a picture is also tinted, by the same share everywhere: about 4% too much red and 6% too much blue light on both people so far. `sheet_colour.py` measures it in the step "pictures", and whoever opens
a picture of a sheet has to open it with `sheet_colour.picture`.

Compare with the picture itself and not with the 1600-pixel copy in the actor's folder, and soften ours to its size first (`close_ups.full`, `close_ups.softer`). Beside a soft photograph thin dark lashes and pores
seem too strong, and a step that fits them takes them away.

Test a cause before you believe it, and before you tell anyone: change only that one thing and see whether the difference goes. Shade by slope on the nose against the same slope on the cheek, or the page against the
path tracer, rules out a guess in minutes.

## Where a fault comes from

| What you see | What makes it | Where to mend it |
|---|---|---|
| The same place too light, dark or red in all pictures | The bake takes light out by which way skin faces, so bounced light and the shade in hollows stay in the colour | `skin_meter.py`: the page itself measures what all pictures ask for alike |
| The whole person tinted, or right beside one photograph and too pink or orange in any other light | The sheets are tinted beside the casting picture, and the lamps make up for it | `colour.json` beside each sheet, written by `sheet_colour.py`; then from `pictures` on |
| The whole head tinted although the sheets agree | The average was taken over pictures with another light, such as those with hair | `white.py --noted`, which asks the large heads |
| Marks in the right shape but beside their place, double edges | A picture lay up to a millimetre beside the sculpt when it was read | `beside()` in `skin_sheets.py`; the bake prints how far each picture lay off |
| Pores and lines all too strong or too weak | The colour already holds their shade, and relief and shine add to it | `face_shade`, which `skin_meter.py` sets from the pictures |
| Skin like wax in the portrait, though it agrees with the large heads close up | The relief was measured by heads that are softer than she is, and `relief_in_light` went to nothing | `settle_grain` in `skin_meter.py` measures by the cast picture; look at the shaded cheek too, where too much of it turns pores into pits |
| Cheeks, nose, lips or chin in another colour, while the shaved heads agree | Their colour there is not hers as cast: they blush in other places | `as_cast()` in `skin_meter.py`: the casting picture alone decides the face. Its broad differences in red light are light, the rest is skin |
| Pores and fine lines weak, or strong but in another pattern | No head that was drawn again has hers | `skin_pores.py` takes them from the casting picture, and carries pieces of them on to where it does not see her |
| Brows like combed lines, or a third as contrasty as hers | Hairs were read one by one and drawn again | `brow_hairs.py`: her own strokes as they are (`OWN_STROKES`), and a few thin hairs over them |
| Eyes open less than hers | The opening was read in a shaved head | `opened()` in `eyelids.py` takes it from the casting picture |
| A lid without its crease, or with a coloured line | The fold is flat where the picture has a dark line | `creases()` in `settle_face.py`, `lidCrease` in `web/lab/eyes/lids.js` |
| A lash line like a painted band | Too many short hairs between the strokes | `BEHIND` and `UNDER` in `lashes.py`. Count how much the light changes along the lid, and not only how dark it is |
| Lines across chest, arm or thigh that are in no map | Two pieces of the page's light maps meet there | `skinInside` and `skinSkyAt` in `web/lab/skin/shader.js`. Look with the page's own camera: one moved by a script shows old light |
| Hair darker in one portrait and lighter in another | The lamps were found from skin alone, which never sees the light from above and behind | `skin_light_page.py` asks the hair too, so it runs after the hair is laid; then `hair_shine.py` |
| Hair reads as frizz, as a cap, as wire, or as far too much hair | It was copied from a picture, or its settings are off | `RECIPE` in `hair_groom.py`: sections curled as one, few strays, density. `hair_brush.py` combs it. Judge whether it reads as hair, not whether it covers the picture |
| Eyes without a frame: lower lashes lost, a bright rim | Lid and lashes were matched to a head drawn again, whose lashes are paler | `settle_face.py` asks the cast picture; `under_lashes` there counts lashes and the skin between them together |
| Creases flat, as if cut off | The relief reached the end of its range | The bake prints how much goes beyond; `relief_files()` in `skin_sheets.py` chooses the range |
| Lids smooth, lines under the eyes gone | The mask that hides lashes took folds for lashes | `Hairy._lashes` in `skin_sheets.py`; it tells them apart by which way they run |
| A fold or groove that is there twice | It is painted in the colour and also built as shape | Keep it out of the colour where the page has the shape |
| The shade under the chin or beside the nose far too dark in a portrait | The lamp was found without asking that place: only skin that both pictures show as skin is asked | `skin_light_page.py … --look <folder>` marks the places it asked, in the last column |
| Lashes thin and pale, brows like combed lines | They were settled under an older lamp, or thick pale hairs lie on skin that is tinted too dark | `settle_face.py`, always after the lamps; `THICKER` and `STAIN` keep the two apart |
| Lips or lids too shiny | Shine by place | `skin_shine.py` |
| Round cheeks without the hollow below the bone, though the sculpt agrees with its sheet | The sheet shows a shaved head, and the model draws those rounder than the same person with hair | `form.py`, which takes the form from the portraits with hair. Pictures of the shaved head are compared with `head=shaved` |
| Brows, lashes or irises that are somebody else's | They were matched to a head that was drawn again | `cast()` in `from_studio.py`; `eyes_make.py` and `settle_face.py --cast` read that picture |
| Dark stripes beside the nose or on lids in the portraits, while the shaved heads agree | `skin_meter.py` painted the shade of a shape that is a little off | `SHADE_ALL` there says how much shade it may paint; mend the shape first |
| A pale arc along a brow, a dark smudge at its end | The mask of the brow was too small, and the colour under it was read from the brow | `Hairy._read`, `_thin_ends` and `beside_brows` in `skin_sheets.py` |
| A fault that grows with every run, or two layers that are wrong alone and right together | Two steps paint the same skin, each making up for the other | Look at every layer by itself (`Maps` in `close_ups.py`). Give the skin to one step, and let each start from what the sheets gave: `brow_skin.py`, `heads/` and `baked/` beside the skin |
| Grooves or lines in the same places on everybody | The layout changes its scale there, and a small tilt in the slopes is summed up | `level()` in `skin_sheets.py` |
| Coarse pits round the sides of the face | A correction was carried there instead of her pores | `pores()` in `skin_pores.py` |
| Orange or yellow skin beside hair that lies on it in the picture | Light hair was read as skin | `no_hair()` in `skin_spots.py`, which goes by how yellow it is for its lightness |
| Leathery patches where no picture shows the skin, behind the ears or on the body | The page draws ready-made pores there | `relief` in `skin.json`, which `skin_meter.py` sets so that they are nowhere stronger than hers |
| Freckles missing, or in other places than on the picture she was cast with | The large heads were drawn again, and freckles come out differently every time | `face_traced.py` takes them from the cast picture pixel by pixel; `--check` says how well they agree |
| Freckles that end in a line on the cheek, or are paler or darker beyond it | The cast picture shows her only up to her hair, and heads that were drawn again have weaker ones | `beside()` in `face_traced.py`: it goes over within `FADE` mm and makes theirs as strong as hers over the last `LAST` mm |
| A step writes its result into another build's folder | Two builds of one person differ in the face alone | `origin()` in `eyes_make.py` finds the build of a published body; ask it before you start |
| Hair or ears soft beside a sharp face, strands that run together | The page's lens was opened wider than that of the photograph | `WIDE` in `web/lab/lens.js`. Look at the page with `&lens=0` before you judge strands |
| A dark line round the wings of the nose, in every portrait | The lamp on a shape that is right: the image model paints noses softer than light allows | Nothing yet. Painted out of the colour it would show as a pale line in any other light |
| Ears, nostrils or mouth corners too light, too dark or oddly tinted | The page lights a hollow wrongly, and `skin_meter.py` then paints that into the colour, so it is wrong under every other lamp | `light_truth.py` compares the page with a path tracer on skin of one colour. Mend `web/lab/skin/`, then measure the colour again |

A cause that isn't in the table is found the same way: take away one thing at a time (one colour for the whole skin, relief off, shine off, or one part of the page hidden with
`beside.stage.scene.getObjectByName(…).visible=false`) and see which of them carries the difference.

## Trying a change

A bake takes about ten minutes, so try it beside the live skin: `skin_sheets … --as <id>-try --like <id>`, then `skin_meter <id> --skin <id>-try` and `close_ups <id> --skin <id>-try --areas … --pictures …`.
Page files under `web/lab` must not be saved while a step is reading the page, because the server reloads it in the middle of a measurement.

When a change holds, run the steps again from the first one it touches: `from_studio <who> --from skin` (or `eyes`, `heads`, `shine`, …). Later steps write into the files of earlier ones: a new bake alone
loses the white, the shine and the measured colour, and a new `eyes` step loses the settled colours of lids, lashes and irises. Add a test for a step you changed, and delete the trial skin.
