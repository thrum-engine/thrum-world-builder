"""The stills of a person's head: at rest, from the sides, with hair, in every mood, the eyes, the teeth.

    ask --person <name> [--only a,b] [--euler] [--tail _x] [--dry]     what anybody needs (STILLS). Some of them are cut out of others that somebody has to choose first, so run it again
                                                                       after every choice; it says what is still missing. Pictures that are only built on a choice wait for it in the queue.
                                                                       --euler: draw them the way everything else is drawn, see ways.py; nobody has tried that yet for a changed face.
                                                                       --tail: under other names, beside those that exist
    ask [--upto 1]                                                     what the studies want beyond that, from workspace/studies/<study>/pictures.json; 1 is the most urgent
    ask --clips <part of a name> [...]                                 the studies' films without a sound track. Everything with a voice comes from talk
"""

from __future__ import annotations

import json
import re
import sys
import zlib

import numpy as np
from PIL import Image

from . import PICTURES, crops, people
from . import queue_ as q
from .ways import SHOWN, SQUARE, WIDE

STUDIES = PICTURES.parent
TOPICS = ("mouth", "expressions", "eyes", "hair", "skin", "speech", "softbody")
WHO = people.Words("ask")

MOODS = {  # what the face does, in movements and not in feelings: that is what the model draws
    "smile_soft": "Both mouth corners drawn back and slightly up, lips still closed. Cheeks lifted a little, so the lower lids rise and narrow the eyes slightly. Brows level and loose",
    "smile_teeth": "Mouth corners pulled well back and up, lips parted so the upper teeth show along their width, lower teeth hidden. Cheeks raised and rounded, lower lids pushed up, small creases at the outer corners of the eyes",
    "laugh": "Jaw dropped about two fingers, corners far back and up, upper teeth and the tip of the tongue visible, cheeks bunched high, eyes creased nearly shut, head still",
    "surprise": "Both brows lifted high and held apart, skin between them smooth, long level creases high on the forehead. Upper lids lifted so a little white shows above the iris. Jaw dropped slightly, lips loose and parted",
    "sad": "Inner ends of the brows pulled up and together, outer ends low. Upper lids a little heavy. Mouth corners pulled down, lower lip pushed up slightly, chin dimpled",
    "worry": "Inner ends of the brows raised and drawn together, eyes a little wider than usual, lips parted and stretched slightly sideways",
    "anger": "Brows pulled down and together with a short upright crease between them. Upper lids tense, eyes narrowed and steady. Lips pressed together, corners level, jaw set",
    "disgust": "Nose wrinkled so creases cross its bridge, upper lip raised toward the nose showing the edge of the upper teeth, cheeks pushed up, brows lowered",
    "doubt": "Left brow raised well above the right. Lips closed and pushed slightly to one side",
    "smirk": "Only the left mouth corner pulled back and up, a dimple beside it, right corner level, lips closed. Lids slightly lowered",
    "pucker": "Lips pushed forward and gathered into a small closed kiss, cheeks drawn in slightly",
    "jaw_open": "Jaw dropped straight down about three fingers with relaxed lips, tongue lying low behind the lower teeth, both tooth edges just visible. Brows and eyes unchanged",
    "eyes_closed": "Both eyes gently closed as if resting, lids smooth, lashes down. Everything else as in the neutral picture",
    "pressed": "Lips pressed firmly together and rolled in so the red of the lips nearly disappears. Everything else relaxed",
}
BARED = "The lips are pulled back and apart as far as they go, as if showing the teeth to a dentist, with the upper and lower teeth lightly closed together. Both rows are visible back to the premolars, with a thin line of pink gum above the upper teeth and below the lower teeth. The eyes stay relaxed."
WIDE_OPEN = "The jaw is dropped wide open as at the dentist, the tongue lying low and flat behind the lower teeth, the lips relaxed. The lower front teeth and the edges of the upper teeth are clearly visible."
TEETH = {  # from where, and what the mouth does
    "bared_front_free": ("straight in front of the face", BARED),
    "bared_left45": ("from the same three-quarter angle as <Picture 1>, the left ear towards the camera", BARED),
    "bared_right45": ("from the same three-quarter angle as <Picture 1>, the right ear towards the camera", BARED),
    "bared_below": ("from the same low angle as <Picture 1>, looking up", BARED),
    "open_front": ("straight in front of the face", WIDE_OPEN),
}
# Everything that the later steps read of a person, by the function below that finds the words. `_34` from their left, `_34r` from their right, `_s2` drawn once more.
STILLS = {
    "expressions": ("neutral", *(m for m in MOODS if m != "pressed"), "neutral_34", "laugh_s2", *(f"{m}_34" for m in ("laugh", "smile_teeth", "anger", "sad", "disgust", "surprise"))),
    "hair": ("hair_front", "hair_left45", "hair_left90", "hair_right90", "hair_back", "hair_backleft45"),
    "skin": ("head_side",),
    "eyes": ("eye_macro_open", "eyes_look_down", "eyes_look_up", "eyes_look_left", "eye_macro_profile"),
    "mouth": tuple(TEETH),
}
LIGHT = "Soft, even, neutral daylight from all around, equally strong from left, right, above and below, bare skin without make-up, on an empty, uniformly bright pure white seamless background."
CLOSE = "Soft, even, neutral daylight from all around, equally strong from left, right, above and below. Bare skin without make-up fills the whole photograph from edge to edge, continuing out of the frame on every side."
SHIRT = "a plain mid-grey round-neck cotton T-shirt"
LENS = "105 mm lens at f/11, everything from the tip of the nose to the ears in sharp focus."
ONE = "a single sharp unretouched colour photograph"


def ref(person: str, name: str, **k) -> dict:
    return {"file": f"{person}/refs/{name}.png", **k}


def pick(name: str, **k) -> dict:
    return {"pick": name, **k}


def seed(name: str, n: int = 0) -> int:
    return zlib.crc32(name.encode()) % 900_000_000 + n


def part(person: str, name: str, what: str) -> list[float] | None:
    """A square (or 3:2) part of a chosen picture, as fractions, from the face points. None until the picture is chosen."""
    f = q.read(q.PICKS, {}).get(name)
    if not f:
        return None
    im = Image.open(PICTURES / f).convert("RGB")
    im.thumbnail((1024, 1024), Image.LANCZOS)
    p = crops.face(np.asarray(im)) / im.width
    out, inn = p[263], p[362]  # the person's left eye: outer and inner corner
    if what == "eye":  # corner to corner about half the frame
        w = np.linalg.norm(out - inn) * 2.0
        c = (out + inn) / 2 + [0, .02 * w]
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 2, c[0] + w / 2, c[1] + w / 2)]
    if what == "eyes":  # both eyes, 3:2
        w = np.linalg.norm(p[263] - p[33]) * 1.42
        c = (p[263] + p[33]) / 2 + [0, .02 * w]
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 3, c[0] + w / 2, c[1] + w / 3)]
    if what == "mid":  # brows to upper lip across the whole face, 3:2: skin and eyes without the outline of the head
        w = np.linalg.norm(p[263] - p[33]) * 1.62
        c = (p[263] + p[33]) / 2 + [0, .13 * w]
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 3, c[0] + w / 2, c[1] + w / 3)]
    if what == "features":  # brows to chin inside the outline of the face, square
        w = abs(p[454][0] - p[234][0]) * .98
        c = np.array([(p[454][0] + p[234][0]) / 2, (p[9][1] + p[152][1]) / 2])
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 2, c[0] + w / 2, c[1] + w / 2)]
    if what == "mouth":  # the lips and a little around them, 3:2
        w = np.linalg.norm(p[291] - p[61]) * 1.45
        c = (p[0] + p[17]) / 2
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 3, c[0] + w / 2, c[1] + w / 3)]
    if what == "brow":
        b = p[[276, 283, 282, 295, 285, 300, 293, 334, 296, 336]]
        w = (b[:, 0].max() - b[:, 0].min()) * 1.7
        c = (b.max(0) + b.min(0)) / 2
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 2, c[0] + w / 2, c[1] + w / 2)]
    if what == "cheek":  # 3 cm of bare skin in the middle of the left cheek, clear of eye, nose, mouth and ear
        w = np.linalg.norm(p[263] - p[33]) / 90 * 30
        c = p[[330, 280, 425, 266]].mean(0)
        return [float(v) for v in (c[0] - w / 2, c[1] - w / 2, c[0] + w / 2, c[1] + w / 2)]
    raise KeyError(what)


def job(row: dict, study: str, prompt: str, sources: list[dict], n: int = 0, many: bool = False, size=SQUARE, base: str | None = None, order: int = 50, **k) -> dict:
    name = row["name"] + (f"_s{n + 1}" if many else "")
    return {"name": name, "person": row["person"].lower(), "study": study, "answers": f"{study}/{row['name']}", "priority": row.get("priority", 2), "order": order, "prompt": " ".join(prompt.split()), "sources": sources, "size": list(size), "seed": seed(row["name"], n), "base": base, **k}


def expressions(r: dict) -> list[dict]:
    if r["kind"] != "still":
        return []
    p = r["person"].lower()
    w = WHO[p]
    name = r["name"][len(p) + 1:]
    if name == "neutral":
        return neutral(r, "expressions")
    if name == "neutral_34":
        # Seeds 1 and 2 used the whole front picture as the second source and came out frontal. Now only a close-up goes in, and the text says where the nose points.
        jobs = [turned_head(r, p, w, "front_west", n) for n in (2, 3)]
        jobs += [turned_head(dict(r, name=f"{p}_neutral_34r"), p, w, "front_east", n) for n in (0, 1)]  # the other side: the base for the teeth from the right
        return [j for j in jobs if j]
    if name == "neutral_shoulders":
        t = f"""<Picture 1> is <Subject 1>, {w['who']} (the person, face, expression, light, T-shirt and background stay exactly as they are). The target image is the same moment photographed from further away: head and shoulders, the head centred in the upper half of the square and about half as tall as the frame, both shoulders and the upper chest in {SHIRT} fully inside the picture.
        {ONE.capitalize()}, camera at the same height, facing the lens, eyes open and on the lens, lips closed. {LENS} {LIGHT}"""
        return [job(r, "expressions", t, [pick(f"{p}_neutral")], order=30)]
    turned, side = name.endswith(("_34", "_34r")), "front_east" if name.endswith("_34r") else "front_west"
    face_ = name.removesuffix("_34r").removesuffix("_34")
    change = r["what must change"].split(". The same instant as")[0]
    change = w["changes"].get(face_, change)  # words that worked better for this person
    look = "The eyes keep looking where the head faces, past the camera." if turned else ("" if face_ in ("eyes_closed", "squeezed") else "The eyes look into the lens.")
    base = f"{p}_neutral" + name[len(face_):]
    src = [pick(base)]
    if turned:
        box = part(p, f"{p}_{face_}", "features")
        if not box:
            return []
        src.append(pick(f"{p}_{face_}", part=box))
        look += f" In the target image {direction(side, w['their'])}."
    t = f"""<Picture 1> is <Subject 1>, {w['who']} (the same person, head size, head position and angle, camera, light, skin colour, {w['marks']}, bare scalp, ears, neck, T-shirt and white background stay exactly as they are; only the parts of the face named below move).
    {"<Picture 2> is a close-up of the features of <Subject 1> at the same instant from the front (used only for how far the brows, lids, cheeks, lips and jaw have moved)." if turned else ""}
    The target image is the next frame of the same sitting, {ONE} framed exactly as <Picture 1>, in which the face has changed like this: {change}. {look}
    The skull, ears, neck and shirt are in the same place as in <Picture 1>. {LENS} {LIGHT}"""
    return [job(r, r.get("study", "expressions"), t, src, base=base, order=20 if face_ in ("smile_teeth", "jaw_open", "eyes_closed") else 40, **({"face": False} if turned else {}))]


def speech(r: dict) -> list[dict]:
    """Mouth shapes of speech: edits of the neutral like the expressions. The talking clips are made by clips.py."""
    if r["kind"] != "still":
        return []
    return expressions(dict(r, study="speech", priority=2, **{"what must change": r["what must change"].rstrip(".")}))


def direction(side: str, their: str) -> str:
    """A 45 degree head in terms of the picture itself."""
    ear, edge, other = ("left", "left", "right") if side == "front_west" else ("right", "right", "left")
    return f"the head is turned 45 degrees so that it faces towards the {edge} edge of the photograph: the tip of the nose points to the {edge} edge, {their} {ear} cheek faces the camera, {their} {ear} ear is in full view in the {other} half of the head, the other ear is hidden, and the far cheek is only a narrow strip beyond the nose"


def turned_head(r: dict, p: str, w: dict, side: str, n: int) -> dict | None:
    box = part(p, f"{p}_neutral", "mid")
    if not box:
        return None
    t = f"""<Picture 1> is <Subject 1>, {w['who']}, in three-quarter view (the exact head shape, face shape, features, ear and neck, the exact direction the head faces and its exact position and size in the frame stay unchanged).
    <Picture 2> is a close-up of the skin and eyes of <Subject 1> (used only for the {w['iris']}, the brows, the lashes, the skin colour, the skin texture and {w['marks']}).
    The target image is {ONE} of <Subject 1>, head and neck, in the same three-quarter view and framing as <Picture 1>: {direction(side, w['their'])}. The clean-shaven bare scalp has the same colour as the forehead. {w['they']} wears {SHIRT}. The face is at rest: lips closed and relaxed, brows level, eyes open and looking the way the head faces, out past the {'left' if side == 'front_west' else 'right'} edge of the photograph. {LENS} {LIGHT}"""
    return job(r, "expressions", t, [ref(p, side), pick(f"{p}_neutral", part=box)], n, True, base=f"{p}/refs/{side}.png", order=5, face=False)


def neutral(r: dict, study: str) -> list[dict]:
    p = r["person"].lower()
    w = WHO[p]
    t = f"""<Picture 1> is <Subject 1>, {w['who']}: the exact head shape, face shape, features, ears, neck and the exact position, size and angle of the head in the frame stay unchanged.
    <Picture 2> is an earlier photograph of <Subject 1> with hair: take from it the exact eyes with {w['iris']}, the brows, lashes, lips, skin colour, skin texture and {w['marks']}; exclude its hair, clothing, light and background.
    The target image is {ONE} of <Subject 1>, head and neck, framed exactly as <Picture 1>, with a clean-shaven bare scalp in the same colour as the forehead, both ears bare, wearing {SHIRT}. The face is at rest: lips closed and relaxed, brows level, both eyes open and looking straight into the lens. {LENS} {LIGHT}"""
    return [job(r, study, t, [ref(p, "front"), ref(p, "portrait")], n, True, base=f"{p}/refs/front.png", order=1) for n in range(3)]


def mouth(r: dict) -> list[dict]:
    if r["kind"] != "still":
        return []
    p = r["person"]
    name = r["name"][len(p) + 1:]
    view = name.split("_")[1]
    t = re.sub(r"<Picture 1> is the \d+-year-old (woman|man),", f"<Picture 1> is {WHO[p]['who']},", r["prompt"])
    t = t.replace("skin and the exact position", "skin, bare scalp and the exact position") + " Bare skin without make-up."
    many = r.get("seeds", 1) > 1
    anchor = [] if name.endswith("_free") else [pick(f"{p}_bared_front")]
    if name == "smile_front":  # with the whole bared-teeth picture as second source the jaw stayed shut
        box = part(p, f"{p}_bared_front", "mouth")
        if not box:
            return []
        t = t.replace("<Picture 2> shows the teeth of <Subject 1>", "<Picture 2> is a close-up of the teeth of <Subject 1>")
        t = t.replace("upper teeth fully visible and the jaw very slightly open.", "upper teeth fully visible. The jaw has dropped a little: a narrow dark gap, about half as high as a front tooth, separates the edges of the upper teeth from the lower teeth, the lower lip hides most of the lower teeth, and the lips cover the gums.")
        src, anchor, base = [pick(f"{p}_neutral")], [pick(f"{p}_bared_front", part=box)], f"{p}_neutral"
    elif view == "front":
        src, base = [pick(f"{p}_neutral")], f"{p}_neutral"
    elif view in ("left45", "right45"):  # the same turned head, only the mouth moves; the teeth come from a close-up of the chosen front picture
        side = {"left45": "front_west", "right45": "front_east"}[view]
        base = f"{p}_neutral_34" + ("r" if view == "right45" else "")
        box = part(p, f"{p}_bared_front", "mouth")
        if not box:
            return []
        t = t.replace("<Picture 2> shows the teeth of <Subject 1>", "<Picture 2> is a close-up of the teeth of <Subject 1> from the front")
        t += f" In the target image {direction(side, WHO[p]['their'])}."
        src, anchor = [pick(base)], [pick(f"{p}_bared_front", part=box)]
    else:
        box, skin_ = part(p, f"{p}_bared_front", "mouth"), part(p, f"{p}_neutral", "mid")
        if not box or not skin_:
            return []
        t = t.replace("<Picture 2> shows the teeth of <Subject 1>", "<Picture 2> is a close-up of the teeth of <Subject 1> from the front")
        t += (" <Picture 3> is a close-up of the skin and eyes of <Subject 1> (used only for the skin colour, skin texture and iris colour)."
              " In the target image the camera is low and looks up at the face exactly as in <Picture 1>: the underside of the chin and jaw is in full view, both nostrils are open to the camera, the forehead is foreshortened, and the biting edges and the underside of the upper teeth are visible. The eyes look straight ahead, high above the camera.")
        src, base = [ref(p, view)], f"{p}/refs/{view}.png"
        anchor = [pick(f"{p}_bared_front", part=box), pick(f"{p}_neutral", part=skin_)]
    first = name == "bared_front_free"
    return [job(r, "mouth", t, src + anchor, n, many, base=base, order=8 if first else 25) for n in range(r.get("seeds", 1))]


def eye_in_profile(p: str) -> list[float] | None:
    """Where the left eye lies in the head from the side, in shares: read off the picture by somebody (words.json), or worked out by bodyparts. A face finder sees nothing there."""
    f = PICTURES / p / "parts/parts.json"
    return people.own(p, "ask").get("eye_in_profile") or (json.loads(f.read_text()).get("left_eye_in_profile") if f.is_file() else None)


def eyes(r: dict) -> list[dict]:
    if r["kind"] != "still":
        return []
    p = r["person"].lower()
    w = WHO[p]
    name = r["name"][len(p) + 1:]
    n0 = f"{p}_neutral"
    glint = "One soft window-shaped highlight on each cornea." if name.startswith("eyes") else "One soft window-shaped highlight on the cornea."
    detail = f"{w['iris'].capitalize()} with fine radial fibres, the wet edge of the lids, the pink inner corner, faint veins in the white and every single lash are in focus."
    if name in ("eye_macro_open", "eye_macro_shut"):
        box = part(p, n0, "eye")
        if not box:
            return []
        if name.endswith("open"):
            t = f"""<Picture 1> is a close crop of the left eye of <Subject 1>, {w['who']} (the eye shape, lid folds, lashes, brow, skin and the framing stay exactly as they are). <Picture 2> is the whole face of <Subject 1> (identity and skin colour).
            The target image is {ONE.replace('photograph', 'macro photograph')} of that same left eye alone, framed exactly as <Picture 1>, from the brow to the cheekbone, open and looking straight into the lens. The nose is on the left of the photograph and the temple on the right: the pink inner corner of the eye and the thick inner end of the brow are at the left, the outer corner, the longest lashes and the thin tail of the brow are at the right. {detail} 100 mm macro lens at f/16, camera level with the pupil and square to the face. {glint} {CLOSE}"""
            return [job(r, "eyes", t, [pick(n0, part=box), pick(n0)], face=False, order=15)]
        return [job(r, "eyes", shut(w), [pick(f"{p}_eye_macro_open")], face=False)]
    if name == "eye_macro_profile":
        return [job(r, "eyes", f"""<Picture 1> is a close crop of the left eye of <Subject 1>, {w['who']}, in exact profile (the outline of brow, nose bridge, lids and eyeball and the framing stay exactly as they are). <Picture 2> is the face of <Subject 1> from the front (eye colour, lashes, skin colour and skin texture).
            The target image is {ONE.replace('photograph', 'macro photograph')} of that same left eye in exact profile, framed exactly as <Picture 1>, camera at 90 degrees to the face. The eye is open and looks straight ahead along the face, towards the left edge of the picture. The clear dome of the cornea stands out in front of the {w['iris'].replace('irises', 'iris')}, and the thickness of both lid edges, the wet line along them and every single lash are in focus. 100 mm macro lens at f/16. {glint} {CLOSE}""",
                    [pick(f"{p}_head_side", part=eye_in_profile(p)), pick(n0)], face=False, order=16)] if eye_in_profile(p) else []
    box = part(p, n0, "eyes")
    if not box:
        return []
    # The first tries said "look 25 degrees down" and kept a whole face looking into the lens as second source: the eyes stayed on the lens.
    # What the lids and irises look like in the picture works better than the direction, and one source pulls less.
    down = f"""{w['they']} is looking down at {w['their']} own hands in {w['their']} lap, far below the camera. The upper lids have followed the eyes down: they cover more than half of each eyeball as smooth, wide, curved surfaces with the crease almost unfolded, and the upper lashes point downwards. In the low, narrow opening that is left, each iris sits at the very bottom against the lower lid, its upper half hidden under the upper lid, and the pupils point down"""
    up = f"""{w['they']} is looking up at the ceiling above the camera. Each iris has moved to the top of the eye opening and is partly hidden under the raised upper lid, a clear band of white shows below each iris above the lower lid, and the pupils point up"""
    left = f"""{w['they']} is looking far to {w['their']} own left, past the right edge of the photograph. In both eyes the iris has moved to the right end of the eye opening: in the eye on the right of the picture it touches the outer corner, in the eye on the left of the picture it touches the inner corner by the nose, and a wide area of white is left on the left side of each iris"""
    gaze = {"eyes_look_down": down, "eyes_look_up": up, "eyes_look_left": left}
    if name in gaze:
        t = f"""<Picture 1> shows both eyes and the bridge of the nose of <Subject 1>, {w['who']} (the person, eye shape, brows, skin, light, framing and the exact position of the head stay as they are; only the eyeballs turn and the lids move with them).
        The target image is the next frame of the same sitting, {ONE.replace('photograph', 'macro photograph')} of the same two eyes, framed exactly as <Picture 1>. {gaze[name]}. {detail} 100 mm macro lens at f/16, camera level and square to the face. {glint} {CLOSE}"""
        return [job(r, "eyes", t, [pick(n0, part=box)], size=WIDE, face=False, order=18)]
    if name == "eyes_below":
        mid = part(p, n0, "mid")
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, seen from below (head shape and camera angle). <Picture 2> is a close-up of the eyes and skin of <Subject 1> from the front (used only for the {w['iris']}, the lashes, the brows, the skin colour and the skin texture).
        The target image is {ONE.replace('photograph', 'macro photograph')} of both eyes and the bridge of the nose of <Subject 1> taken from 35 degrees below, each eye about a fifth of the picture wide. The camera is low and looks up: the tip of the nose with both nostrils rises into the bottom of the picture, the brows are high and foreshortened, and the underside of both upper lids is in view. The eyes are open and look straight ahead, high over the lens, so each iris sits high in the eye opening. The wet underside edge of the upper lids, the roots of the upper lashes and the {w['iris']} are in focus. 100 mm macro lens at f/16. {glint} {CLOSE}"""
        return [job(r, "eyes", t, [ref(p, "below"), pick(n0, part=mid)], size=WIDE, face=False)]
    return []


def shut(w: dict) -> str:
    return f"""<Picture 1> is the left eye of <Subject 1>, {w['who']} (the skin, brow, lashes, light, camera and framing stay exactly as they are; only the lids move). The target image is the next frame of the same sitting, {ONE.replace('photograph', 'macro photograph')} framed exactly as <Picture 1>, in which the eye is gently shut as in a slow blink. The upper lid has come all the way down to the lower lid and is smooth, its crease has unfolded, and the upper lashes lie clear against the skin of the cheek so that every single lash can be counted. 100 mm macro lens at f/16. {CLOSE}"""


HAIR_VIEW = {"front": ("front", "straight in front"), "left90": ("west", "exact left profile"), "right90": ("east", "exact right profile"), "back": ("back", "straight behind"), "left45": ("front_west", "the front left at 45 degrees"), "backleft45": ("back_west", "the back left at 135 degrees")}


def hair(r: dict) -> list[dict]:
    if r["kind"] != "still":
        return []
    p = r["person"].lower()
    w = WHO[p]
    name = r["name"][len(p) + 1:]
    n0 = f"{p}_neutral"
    if name == "lashes_shut":
        return [job(r, "hair", shut(w), [pick(f"{p}_eye_macro_open")], face=False, order=22)]
    if name == "brow":
        box = part(p, n0, "brow")
        if not box:
            return []
        t = f"""<Picture 1> is a close crop of the left eyebrow of <Subject 1>, {w['who']} (the shape, colour, density and direction of growth of the brow, the skin and the framing stay exactly as they are). <Picture 2> is an earlier photograph of <Subject 1> (the same brow, and the skin colour).
        The target image is {ONE.replace('photograph', 'macro photograph')} of that same left eyebrow on the skin of the face, framed exactly as <Picture 1>, with {w['brow']} hairs and the same skin tone as <Picture 1>: the thick inner end, next to the nose, is at the left of the photograph and the thin tail, towards the temple, is at the right. Every single brow hair is sharp from root to tip, growing out of real skin with visible pores, with fine pale hairs at the edges and bare skin between them. The forehead above the brow and the upper lid below it are part of the picture. 100 mm macro lens at f/16, camera square to the brow. {CLOSE}"""
        return [job(r, "hair", t, [pick(n0, part=box), ref(p, "portrait")], face=False, order=24)]
    look = w["hair"]
    if name == "hair_wet_front":
        t = f"""<Picture 1> is <Subject 1>, {w['who']} (the person, face, head position, camera, light, T-shirt, parting and hair length stay exactly as they are). The target image is {ONE} framed exactly as <Picture 1>, just out of the shower: the hair is soaked, much darker, lying flat to the skull and gathered into narrow pointed strings, a few of them stuck to the neck. {LENS} {LIGHT}"""
        return [job(r, "hair", t, [pick(f"{p}_hair_front")], base=None)]
    view = name.removeprefix("hair_")
    if view == "above":
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, with bare scalp, seen from above and in front (head shape). <Picture 2> is <Subject 1> from the front with {w['their']} own hair (the exact hair: colour, length, wave, parting; and the T-shirt).
        The target image is {ONE} of <Subject 1> with that same hair, taken from high above and slightly in front, the camera 75 degrees up and looking down on the crown of the head. The head fills the middle of the square, the tip of the nose points to the bottom edge, and the crown and the whole parting line are in full view: {look}. The scalp shows as a thin pale line along the parting and the hair turns in a whorl at the crown. Shoulders in {SHIRT} below. 105 mm lens at f/11, every strand on top of the head in sharp focus. {LIGHT}"""
        return [job(r, "hair", t, [ref(p, "above_wide"), pick(f"{p}_hair_front")], face=False, order=35)]
    if view not in HAIR_VIEW:
        return []
    file, where = HAIR_VIEW[view]
    keep = f"(the exact head shape and the exact position, size and angle of the head, neck and shoulders in the frame stay unchanged; the bare scalp becomes covered with hair that lies on it without making the skull any larger)"
    if view == "front":
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, with bare scalp {keep}. <Picture 2> is an earlier photograph of <Subject 1> with {w['their']} own hair (the exact hair: colour, length, wave, hairline and parting). <Picture 3> is the face of <Subject 1> in this sitting (the exact face, eyes with {w['iris']}, skin and T-shirt).
        The target image is {ONE} of <Subject 1>, head and shoulders, framed exactly as <Picture 1>, with {w['their']} own hair: {look}. Face at rest, lips closed, eyes open and on the lens, wearing {SHIRT}. 105 mm lens at f/11, camera level with the eyes, every strand in sharp focus from the hairline to the ends. {LIGHT}"""
        return [job(r, "hair", t, [ref(p, "front_wide"), ref(p, "portrait_wide"), pick(n0)], n, True, base=None, order=12) for n in range(2)]
    facing = {"west": "The head is in pure profile: the tip of the nose points to the left edge of the photograph, one eye and the left ear are visible and the back of the head is on the right",
              "east": "The head is in pure profile: the tip of the nose points to the right edge of the photograph, one eye and the right ear are visible and the back of the head is on the left",
              "back": "The camera is behind the head: the picture shows only the back of the head, the nape and the backs of the shoulders, and the face points away from the camera and is out of sight",
              "back_west": "The camera is behind and to the left: the picture shows the back of the head and the left ear, and only the edge of the left cheek beyond the ear"}.get(file) or "In the target image " + direction(file, w["their"])
    t = f"""<Picture 1> is <Subject 1>, {w['who']}, with bare scalp, seen from {where} {keep}. <Picture 2> shows the hair of <Subject 1> from the front (used only for the hair's colour, length, wave and parting, and for the skin colour and the T-shirt).
    The target image is {ONE} of <Subject 1>, head and shoulders, framed exactly as <Picture 1> and seen from {where}, with that same hair: {look}. {facing}. Face at rest, lips closed, wearing {SHIRT}. 105 mm lens at f/11, every strand in sharp focus from the hairline to the ends. {LIGHT}"""
    return [job(r, "hair", t, [ref(p, f"{file}_wide"), pick(f"{p}_hair_front")], face=False, order=33)]


def skin(r: dict) -> list[dict]:
    p = r["person"].lower()
    w = WHO[p]
    name = r["name"][len(p) + 1:]
    n0 = f"{p}_neutral"
    if name == "neutral":
        return neutral(r, "skin")
    if name == "neutral_34":
        return [dict(j, study="skin", answers=f"skin/{r['name']}", priority=r["priority"]) for j in expressions(dict(r, kind="still"))]
    if name in ("hand_back", "hand_palm"):
        back = name == "hand_back"
        t = f"""<Picture 1> is the left hand of <Subject 1>, {w['who']}, seen from its {'back' if back else 'palm side'} (the same hand: finger lengths, thickness, nails, skin). <Picture 2> is the face of <Subject 1> (skin colour, age and skin texture).
        The target image is {ONE.replace('photograph', 'close-up photograph')} of that same left hand alone, {w['hands']}, lying flat with the {'palm down and its back' if back else 'back down and its palm'} to the camera, five fingers straight and slightly spread, fingers pointing to the top of the frame, thumb on the {'right' if back else 'left'} side, wrist at the bottom edge, filling the frame from wrist to fingertips. The camera is straight above. {'The creases over each knuckle, the veins, tendons and nails' if back else 'The palm lines, the finer creases of the finger joints and the ridges of the fingertips'} are in focus. 100 mm lens at f/11. {LIGHT}"""
        return [job(r, "skin", t, [ref(p, name), ref(p, "portrait")], face=False, order=2)]
    if name == "cheek_macro":
        box = part(p, n0, "cheek")
        if not box:
            return []
        # Naming nose, eye and mouth, or sending the whole face along, made the model draw them. Now only skin goes in and only skin is named.
        t = f"""<Picture 1> is a blurred crop of bare skin from the middle of the cheek of <Subject 1>, {w['who']}. The target image is {ONE.replace('photograph', 'macro photograph')} of that same small patch of skin, about 3 cm wide, framed exactly as <Picture 1>: skin and nothing else fills the whole photograph from edge to edge.
        It is calm, healthy, ordinary skin as a dermatologist photographs it. The surface is covered by a fine net of shallow lines that cross each other in tiny irregular diamonds. This grain is the same everywhere, and the pores are so small, so shallow and so exactly the colour of the skin that they can hardly be made out. Short, downy, translucent hairs lie flat in one direction. The colour is slightly uneven: {w['cheek']}. 100 mm macro lens at life size, f/11, camera square to the skin. {CLOSE}"""
        return [job(r, "skin", t, [pick(n0, part=box)], face=False, order=28)]
    if name in ("head_side", "head_back"):
        file, where = ("west", "exact left profile, the left ear towards the lens") if name == "head_side" else ("back", "exactly behind")
        # A whole front picture as second source turned Henrik's profile into a front view, so only a close-up of the skin goes in.
        box = part(p, n0, "mid")
        if not box:
            return []
        facing = ("The head is in pure profile: the tip of the nose points to the left edge of the photograph, exactly one eye and the left ear are visible, and the back of the skull is on the right. Face at rest, lips closed, eye open and looking the way the head faces, out past the left edge."
                  if name == "head_side" else "The camera is behind the head: only the back of the scalp, the nape and the backs of both ears are visible, and the face points away and is out of sight. They show their natural skin colour.")
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, seen from {where} (the exact head shape, ear and neck, the exact direction the head faces and its exact position and size in the frame stay unchanged). <Picture 2> is a close-up of the skin of <Subject 1> (used only for the skin colour, the skin texture, {w['marks']} and the {w['iris']}).
        The target image is {ONE} of <Subject 1>, head and neck, framed exactly as <Picture 1> and seen from {where}, with a clean-shaven bare scalp in the same colour as the face, wearing {SHIRT}. {facing} {LENS.split(',')[0]}, everything in sharp focus. {LIGHT}"""
        return [job(r, "skin", t, [ref(p, file), pick(n0, part=box)], face=False, base=f"{p}/refs/{file}.png", order=10 if name == "head_side" else 50)]
    if name.startswith("light_"):
        light = r["what must stay"] and r["framing"].split("Face turned about 20 degrees to the right. ")[1].rstrip(".")
        t = f"""<Picture 1> is <Subject 1>, {w['who']} (the same person, face, head size, {w['marks']}, skin colour, bare scalp and T-shirt; the light and the background change). The target image is {ONE} of <Subject 1>, head and neck, the same size in the frame as in <Picture 1>, the face at rest and turned about 20 degrees towards the right edge of the picture, eyes open. The light: {light[0].lower() + light[1:]}. 105 mm lens at f/5.6, exposure set for the face, bare skin without make-up."""
        return [job(r, "skin", t, [pick(n0)])]
    return []


def frames(seconds: float) -> int:
    """The video model only makes 17k + 5 frames, at 24 a second."""
    n = max(5, round(seconds * 24))
    return n + (5 - n % 17) % 17


def clip(topic: str, r: dict) -> list[dict]:
    """The clips, for the video model. One [Shot 1] block without times in it, or it cuts to another shot; 'while' for things that happen together, 'then' for what follows."""
    p = r["person"].lower()
    w, name = WHO[p], r["name"][len(p) + 1:]
    she, her = w["they"], w["their"]
    one_ = "woman" if she == "She" else "man"
    words = str(r["kind"]).split(",")
    secs = r.get("seconds") or (int(words[1].split()[0]) if len(words) > 1 else 5)
    keep = f"<Picture 1> remains the first frame, preserving {her} exact face, {w['iris']}, {w['marks']}, teeth, {'hair' if topic == 'hair' else 'bare shaved head'}, plain grey T-shirt, the empty pure white background, the light and the framing throughout."
    open_ = f"[Shot 1] Live-action studio footage, photorealistic, one continuous take. A locked-off {'head and shoulders shot' if topic in ('expressions', 'hair') else 'close-up of the head and neck'} of {w['who']} against an empty, evenly lit pure white background. {keep}"
    end = "The camera stands on a tripod and is completely still from the first frame to the last. Everything from the nose to the ears stays in sharp focus."
    quiet = "Audio: silence. No speech, no music."
    still = f"Throughout, {her} head faces the lens and moves only a few millimetres."
    first, last, sound, wide = pick(f"{p}_neutral"), None, False, False
    if topic == "speech":
        line = r["prompt"].split('"')[1]
        how = r["prompt"].split("Then the person says ")[1].split(': "')[0].rstrip(",")
        body = (f"For the first half second the {one_} (S1) is silent with {her} lips closed. Then the {one_} (S1), {w['voice']}, looks into the lens and says {how} <d>[English] {line}</d>. "
                f"{she} pronounces every word clearly: the lips press fully together on every m, b and p, and the lower lip touches the edges of the upper front teeth on every f and v, while the jaw, cheeks and tongue move naturally with the voice. The head moves a few degrees, as it does in ordinary talk. After the last word the lips close and {her} face comes to rest.")
        quiet, sound, still = f"Audio: only the voice of the {one_} (S1), close and dry, in a quiet studio. No music, no other sounds.", True, ""
    elif topic == "expressions" and name.startswith("clip_"):
        first = pick(f"{p}_neutral_shoulders")
        body = {"idle": f"The {one_} listens quietly to someone beside the camera and does not speak. {her.capitalize()} lips stay closed and nearly still. {she} blinks four times at uneven intervals, and one of the blinks is slow. Between the blinks {her} eyes make small quick shifts between the lens and a point just beside it, then rest on something to one side for a moment, then come back to the lens. {she} swallows once. All the while {her} shoulders rise and fall gently with calm breaths.",
                "smile": f"For the first second {her} face is completely at rest with the lips closed. Then the corners of {her} mouth draw back and up slowly, while {her} cheeks lift and {her} lower eyelids rise a moment later, until the upper teeth show. {she} holds this smile for two seconds while it wavers slightly. Then the smile lets go slowly, the eyes relaxing before the mouth, until the lips are closed and the face is at rest again.",
                "moods": f"{she} starts with {her} face at rest. Then both eyebrows lift high while the eyes open wide, and after a second they settle back. Then the inner ends of the eyebrows rise and draw together while the corners of the mouth sink, and after two seconds they settle back. Then the eyebrows drop and draw together while the lips press against each other, and after two seconds everything settles back to rest. The lips stay closed throughout.",
                }.get(name.removeprefix("clip_"))
        if name == "clip_idle":
            last = first
        if name == "clip_laugh":
            sound, still = True, ""
            quiet = f"Audio: only the {one_}'s own breath and laugh, close and dry, in a quiet studio. No speech, no music."
            body = f"For the first second {her} face is at rest with the lips closed. Then something strikes {'her' if she == 'She' else 'him'} as funny: a short breath goes out through {her} nose, then {her} mouth opens into a real laugh that shakes in three quick pulses, while {her} cheeks lift, {her} eyes crease nearly shut and {her} shoulders shake a little. Then the laugh dies away slowly into a soft smile."
        if name == "clip_speech":
            sound, still = True, ""
            quiet = f"Audio: only the voice of the {one_} (S1), close and dry, in a quiet studio. No music, no other sounds."
            body = (f"For the first half second the {one_} (S1) is silent with {her} lips closed. Then the {one_} (S1), {w['voice']}, looks into the lens and says warmly and calmly, at an ordinary pace: <d>[English] Maybe we can help. Let me show you.</d>. "
                    f"{her.capitalize()} eyebrows lift slightly on the word help, and {she.lower()} blinks once between the two sentences. The lips press fully together on every m, b and p. The head faces the lens and moves only a few millimetres. After the last word the lips close and {her} face comes to rest.")
    elif topic == "eyes" and name == "clip_gaze":
        box = part(p, f"{p}_neutral", "eyes")
        if not box:
            return []
        first, still, wide = pick(f"{p}_neutral", part=box), "", True
        open_ = (f"[Shot 1] Live-action studio footage, photorealistic, one continuous take. A locked-off extreme close-up of both eyes and the bridge of the nose of {w['who']}. <Picture 1> remains the first frame, preserving {her} exact eyelids, {w['iris']}, brows, lashes, skin, the light and the framing throughout.")
        body = f"The head is completely still and only the eyes and eyelids move. First {she.lower()} blinks once, quickly and naturally. Then {her} eyes turn up and rest there for half a second, then turn down and rest there while the upper lids follow them down, then turn to the left edge of the picture and rest there, then turn to the right edge of the picture and rest there, then come back to the lens. Each turn of the eyes is one quick jump, and both eyes always move together."
    elif topic == "mouth" and name == "clip_range":
        last = first
        body = f"For the first second {her} lips are closed. Then the lips part slightly. Then {she.lower()} smiles broadly and shows the upper teeth. Then {she.lower()} closes the teeth together while drawing the lips back so that both rows of teeth show. Then {she.lower()} opens the jaw wide with the tongue lying low. Then {she.lower()} closes the mouth and presses the lips softly together. The movement is slow and even, and the skull, the ears and the neck do not move at all."
        still = ""
    elif topic == "mouth" and name == "clip_turn":
        first, last = pick(f"{p}_bared_left45"), pick(f"{p}_bared_right45")
        keep2 = keep.replace("remains the first frame", "is the first frame and <Picture 2> is the last frame")
        open_ = open_.replace(keep, keep2)
        body = f"{she} holds {her} lips drawn back so that both rows of teeth show, lightly closed together, and keeps this mouth shape completely frozen while {her} head turns slowly and evenly, from facing the left edge of the picture, through facing straight into the lens, to facing the right edge of the picture. {her.capitalize()} neck turns with the head while the shoulders stay where they are."
        still = ""
    elif topic == "hair":
        first, still = pick(f"{p}_hair_front"), ""
        body = {"hair_turn_clip": f"{she} turns {her} head towards the right edge of the picture, then turns it quickly all the way to the left edge of the picture and stops. {her.capitalize()} long loose hair swings out with the turn, overshoots, swings back and settles in soft waves on the shoulders, and {she.lower()} holds still while the last strands come to rest.",
                "hair_wind_clip": f"{she} stands still with {her} eyes open and looks into the lens. A steady breeze blows from the left edge of the picture: it lifts {her} long loose hair away from the neck and carries the strands towards the right edge, where they flutter. Then the breeze stops, and the hair falls back and settles on the shoulders."}.get(name)
    else:
        body = None
    if not body:
        return []
    t = " ".join(f"{open_} {body} {still} {end} {quiet}".split())
    src = [first] + ([last] if last else [])
    return [{"name": r["name"] + (f"_s{n + 1}" if r.get("seeds", 1) > 1 else ""), "person": p, "study": topic, "answers": f"{topic}/{r['name']}", "kind": "clip", "priority": 1 if topic == "speech" else r["priority"], "order": 60 + n * 5, "prompt": t, "sources": src,
             "size": [1152, 768] if wide else [1024, 1024] if topic in ("mouth", "speech") else [768, 768], "frames": frames(secs), "sound": sound, "seed": seed(r["name"], n), "base": None} for n in range(r.get("seeds", 1))]


def softbody(r: dict) -> list[dict]:
    """Clothed arms, legs and trunk. Made from the hand, foot and head pictures only, never from a full-length photograph, so length and girth come from those and from words."""
    if r["kind"] != "still":
        return []
    p, w = r["person"].lower(), WHO[r["person"].lower()]
    name, they, their, build = r["name"][len(p) + 1:], w["they"], w["their"], w["build"]
    skin_box = part(p, f"{p}_neutral", "mid")
    vest, shorts = "a plain mid-grey fitted sports vest with broad shoulder straps", "plain mid-grey fitted sports shorts"
    face = f"<Picture 2> is a close-up of the face of <Subject 1> (used only for the colour and the age of the skin)."
    end = f"The skin is smooth, natural and hairless. 105 mm lens at f/11, everything in sharp focus. {LIGHT}"
    side = f"The camera stands at {their} left side and the person faces the left edge of the photograph."
    size = SQUARE
    if name == "elbow_90":  # with the hand alone as source the model drew the other arm from the front; the head in profile fixes the direction
        src = [pick(f"{p}_head_side"), {"file": f"{p}/closeup/left_hand_front.png"}]
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, in exact left profile, facing the left edge of the picture (the person, the direction of the camera, the skin colour, the light and the white background stay exactly as they are). <Picture 2> is the left hand and forearm of <Subject 1> from the palm side (the same hand and forearm: length and thickness of the fingers, the wrist and the forearm).
        The target image is {ONE} of <Subject 1> from exactly the same direction, still in exact left profile and facing the left edge of the picture, with the camera lowered to the height of the elbow: the frame reaches from the throat at the top edge to the waist at the bottom edge, and the head is above the picture. The build is {build}.
        The left arm is nearest to the camera, in front of the side of the body, and its outer side faces the camera. The upper arm hangs straight down from the shoulder in the right half of the picture. The elbow is bent to an exact right angle, so that the forearm points straight forward, level, to the left edge of the picture, palm up, the hand open with relaxed fingers and the thumb nearest to the camera. The right arm is hidden behind the body. There is empty white space around the forearm and the fingertips, and nothing touches the arm.
        The bony point of the elbow, the crease on the inside of the elbow and the swell of the forearm against the upper arm are clearly seen. {they} wears {vest} and long, plain mid-grey sports shorts from the waist to the knee. {end}"""
    elif name == "elbow_140":
        src = [pick(f"{p}_elbow_90")]
        t = f"""<Picture 1> is the left arm of <Subject 1>, {w['who']}, seen from its outer side (the same person, shoulder, upper arm, skin, vest, camera, light, white background and size in the frame stay exactly as they are). The target image is the next frame of the same sitting, {ONE} framed exactly as <Picture 1>, in which only the elbow has moved: it is now bent as far as it can go.
        The upper arm still hangs straight down in the same place. The forearm is folded all the way up against the upper arm, and the fingertips almost touch the front of the shoulder. Forearm and upper arm press against each other: the crease on the inside of the elbow is deep, soft flesh swells out at both ends of the crease, and the bony point of the elbow stands out sharply at the bottom. {end}"""
    elif name == "arm_up_front":
        src = [pick(f"{p}_neutral_shoulders")]
        t = f"""<Picture 1> is <Subject 1>, {w['who']} (the person, face, bare scalp, skin, light and white background stay exactly as they are). The target image is the same person at the same sitting, photographed from further away: {ONE} from exactly the front, reaching from just above the head to the waist, with the head about a quarter as tall as the picture.
        The build is {build}. {their.capitalize()} left arm, on the right side of the picture, is stretched straight up beside the head, close to the ear, with the palm turned inwards, and {their} forearm runs out of the top edge. {their.capitalize()} right arm, on the left side of the picture, hangs down loosely beside the body.
        {they} wears {vest}, so that both arms, both shoulders and the collar bones are bare. The raised shoulder is higher than the other, its collar bone slants upwards, the skin in the armpit is stretched, and the folds of muscle in front of and behind the armpit are clearly seen. Face at rest, lips closed, eyes on the lens. {end}"""
    elif name == "arm_up_back":
        src = [pick(f"{p}_arm_up_front"), pick(f"{p}_head_back")]
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, from the front, with the left arm stretched straight up (the same person, build, pose, vest, light and white background). <Picture 2> is the back of the head of <Subject 1> (the same head from behind).
        The target image is {ONE} of the same person at the same instant from exactly behind, reaching from just above the head to the waist, with the head about a quarter as tall as the picture. Only the back is seen: the back of the bare scalp, the nape, the shoulders and the back of the vest; the face points away and is out of sight.
        Seen from behind, {their} left arm is on the left side of the picture: it is stretched straight up beside the head and the forearm runs out of the top edge. {their.capitalize()} right arm hangs down loosely on the right side of the picture. The left shoulder blade has turned outwards and slid up round the ribs under the skin, while the right one lies flat, and the back fold of the left armpit is clearly seen. {they} wears {vest} and long, plain mid-grey sports shorts from the waist to the knee. {end}"""
    elif name == "knee_120":
        src = [pick(f"{p}_head_side"), {"file": f"{p}/closeup/left_foot_west.png"}]
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, in exact left profile, facing the left edge of the picture (the person, the direction of the camera, the skin colour, the light and the white background stay exactly as they are). <Picture 2> is the left foot and ankle of <Subject 1> from the outer side (the same foot and ankle).
        The target image is {ONE} of the legs of <Subject 1> from exactly the same direction, still in exact left profile with the knees towards the left edge of the picture, with the camera lowered to the height of the knee: the frame reaches from the waist at the top edge to the floor at the bottom edge. The build is {build}.
        {they} stands upright on the straight right leg, whose bare foot is flat on the white floor. The left leg is nearest to the camera, and its outer side faces the camera. The left thigh hangs straight down beside the right one, the left knee is strongly bent, and the left heel is lifted high behind towards the seat: the left shin points to the right edge of the picture and a little upwards, with the bare foot hanging relaxed at its end. The leg is held up by its own strength and nothing touches it. The squared front of the kneecap at the left, the two tendons behind the knee and the calf close to the back of the thigh are clearly seen.
        {they} wears {shorts} that end at mid thigh and {vest} that covers the waist completely. {end}"""
    elif name == "squat_side":
        size = [SQUARE[0] * 3 // 4, SQUARE[1]]
        src = [pick(f"{p}_head_side")]
        t = f"""<Picture 1> is <Subject 1>, {w['who']}, in exact left profile (the person, head, bare scalp, skin, light and white background stay exactly as they are). The target image is {ONE} of the same person, full length, from the crown of the head to the soles of the feet with white space all around, seen from exact left profile, facing the left edge of the picture.
        The build is {build}. {they} holds a deep, steady squat as if sitting on an invisible chair: both feet flat on the white floor, the seat exactly as low as the knees, the thighs exactly horizontal, the back straight and leaning a little forward, and both arms stretched straight forward at shoulder height for balance. The crease at the front of the hip, the thigh spreading under the weight, the belly above the waistband and the loaded knee are clearly seen.
        {they} wears {vest} that is long enough to cover the whole belly and reaches down over the waistband, and {shorts} that end just above the knee, and bare feet. The camera is level with the hips. {end}"""
    elif name == "biceps_pair":
        slack = f"""<Picture 1> is the left arm of <Subject 1>, {w['who']}, seen from its outer side (the same arm: thickness, skin colour). {face}
        The target image is {ONE} of the left upper arm of <Subject 1>, whose build is {build}, from the shoulder to the elbow, seen from the front and filling the height of the picture. The upper arm hangs down with its inner side turned a little to the camera, the elbow is bent to a right angle, and the forearm comes towards the camera and rests with its full weight on a plain white ledge at the bottom of the picture, palm up. The whole arm is completely slack and the muscle on the front of the upper arm lies soft and flat. {they} wears {vest}. The head is above the top edge. {end}"""
        tense = f"""<Picture 1> is the left upper arm of <Subject 1>, {w['who']}, hanging slack with the forearm resting on a white ledge (the same arm, pose, elbow angle, vest, ledge, camera, light and size in the frame stay exactly as they are). The target image is the next frame of the same sitting, {ONE} framed exactly as <Picture 1>, in which only one thing has changed: the arm is now tensed as hard as possible. The hand is closed to a fist, and the muscle on the front of the upper arm has drawn together into a firm, round bulge with its tendon standing out at the inside of the elbow. {end}"""
        a = job(r, "softbody", slack, [pick(f"{p}_elbow_90"), pick(f"{p}_neutral", part=skin_box)], face=False, order=45)
        b = job(r, "softbody", tense, [pick(f"{p}_biceps_slack")], face=False, order=46, base=f"{p}/{p}_biceps_slack.png")
        return [dict(a, name=f"{p}_biceps_slack", seed=seed(f"{p}_biceps_slack")), dict(b, name=f"{p}_biceps_tense", seed=seed(f"{p}_biceps_tense"))]
    elif name == "fist_forearm":
        src = [{"file": f"{p}/closeup/left_hand_front.png"}, pick(f"{p}_neutral", part=skin_box)]
        t = f"""<Picture 1> is the open left hand and forearm of <Subject 1>, {w['who']}, from the palm side (the same hand and forearm: thickness of the fingers, the wrist and the forearm, the skin colour). {face}
        The target image is {ONE} of the same left forearm and hand from the palm side, from the elbow at the bottom edge to the hand at the top, standing upright in the middle of the picture. The hand is closed to a tight fist with the thumb across the fingers, and the wrist is bent slightly towards the camera, so that two tendons stand out side by side in the middle of the wrist and run down under the skin of the forearm. {end}"""
    elif name == "finger_press":
        src = [{"file": f"{p}/closeup/left_hand_front.png"}, {"file": f"{p}/closeup/right_hand_back.png"}]
        t = f"""<Picture 1> is the left hand and forearm of <Subject 1>, {w['who']}, from the palm side (the same forearm: thickness, skin colour). <Picture 2> is the right hand of the same person from the back (the same forefinger and nail).
        The target image is {ONE.replace('photograph', 'close-up photograph')} of a 15 cm long piece of the soft inner side of that left forearm, lying level across the picture from the left edge to the right edge. The tip of {their} own right forefinger comes in from the top edge and presses straight down into the middle of the forearm, about one centimetre deep. The skin sinks in a smooth, round dent around the fingertip, is stretched tight at the bottom of the dent, and rises again softly on both sides; the fingernail is a little paler from the pressure. 100 mm macro lens at f/11, everything in sharp focus. {LIGHT}"""
    else:
        return []
    return [job(r, "softbody", t, src, size=size, face=False, order={"elbow_90": 40, "arm_up_front": 40, "knee_120": 41, "squat_side": 42}.get(name, 43))]


def row(p: str, topic: str, what: str) -> dict:
    """One line of STILLS in the form in which the studies ask for pictures."""
    r = {"person": p, "name": f"{p}_{what}", "kind": "still", "priority": 0}
    if topic == "mouth":
        seen, does = TEETH[what]
        first = "" if what.endswith("_free") else " <Picture 2> shows the teeth of <Subject 1> (preserve the exact shape, size, spacing, order and colour of every tooth and the exact place of the upper teeth in the head; exclude its expression)."
        r["prompt"] = (f"<Picture 1> is {WHO[p]['who']}, <Subject 1> (preserve the exact face, head shape, ears, skin and the exact position and angle of the head).{first} The target image is a single unretouched colour photograph of <Subject 1>, head and neck, wearing a plain grey crew-neck T-shirt, photographed {seen}. {does} "
                       f"{WHO[p]['teeth']}. Camera at mouth height, 105 mm lens at f/11, everything from the front teeth to the ears in sharp focus. Even, soft, neutral studio light from all around, bright enough to reach the back teeth, on a pure white seamless background.")
        r["seeds"] = 3 if what.endswith("_free") else 1
    else:
        r["what must change"] = MOODS.get(re.sub(r"(_34r?|_s\d)$", "", what), "")
    return r


def everything(p: str, only: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """The jobs for STILLS that can be asked for now, and the names of those that need a choice first."""
    jobs, not_yet = [], []
    for topic, names in STILLS.items():
        for what in names:
            if only and what not in only:
                continue
            made = globals()[topic](row(p, topic, what))
            jobs += made
            if not made:
                not_yet.append(what)
    return jobs, not_yet


def other_way(jobs: list[dict], euler: bool, tail: str) -> list[dict]:
    return [{**j, "name": j["name"] + tail, **({"how": dict(SHOWN)} if euler else {})} for j in jobs]


def main() -> None:
    a = sys.argv[1:]
    given = lambda k, else_=None: a[a.index(k) + 1] if k in a else else_
    if "--person" in a:
        jobs, not_yet = everything(given("--person"), given("--only", "").split(",") if "--only" in a else None)
        jobs = other_way(jobs, "--euler" in a, given("--tail", ""))
        if "--dry" in a:
            for j in jobs:
                print(j["name"], j["size"], j["sources"], "\n  ", j["prompt"], "\n")
        else:
            print(q.add(jobs), "added of", len(jobs), [j["name"] for j in jobs])
        if not_yet:
            print("not yet, they are cut out of pictures that nobody has chosen:", ", ".join(not_yet))
    elif "--clips" in a:
        want = a[a.index("--clips") + 1:]
        jobs = [j for topic in TOPICS if topic != "softbody" for r in wanted(topic) if str(r.get("kind", "")).startswith("clip") for j in clip(topic, r) if not want or any(x in j["name"] for x in want)]
        print(q.add(jobs), "clips added of", len(jobs), [j["name"] for j in jobs])
    else:
        upto, jobs, silent = int(given("--upto", 1)), [], []
        for topic in TOPICS:
            for r in wanted(topic):
                if r["name"].endswith("_head_side"):
                    r["priority"] = 1  # the eye in profile is cut from it
                if (2 if topic == "speech" else r.get("priority", 2)) > upto:
                    continue
                made = globals()[topic](dict(r, kind=(r.get("kind") or "still").split(",")[0]))
                jobs += made
                if not made:
                    silent.append(f"{topic}/{r['name']}")
        print(q.add(jobs), "added of", len(jobs))
        print("no job (yet):", ", ".join(silent))


def wanted(topic: str) -> list[dict]:
    """What a study has asked for, of people we have words for."""
    f = STUDIES / topic / "pictures.json"
    return [r for r in (json.loads(f.read_text()) if f.is_file() else []) if r.get("person", "").lower() in WHO]


if __name__ == "__main__":
    main()
