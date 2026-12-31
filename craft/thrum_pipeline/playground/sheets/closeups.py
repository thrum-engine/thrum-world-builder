"""Sheets 4 to 7: her face, her expressions, her skin and her hair, much larger than on the first two.

Their layout is made of photographs: pieces of the accepted sheets, each in its place and as large as it is to be drawn. So place, direction and light are known, and the
words name only what changes: the eyes shut, the teeth bared, a smile. For skin and hair nothing changes at all; the same photograph is asked for in perfect focus.
Beside the layout lies what the clay says of the same places, as for every other sheet.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import clay as C
from .parts import IS
from .sheets import BASE, LCM, Field, Order, her, keep, layout


class Accepted:
    """A sheet that passed: the picture, and where each view stands in it."""

    def __init__(self, said: dict) -> None:
        self.picture = str(said["picture"])
        self.rgb = np.asarray(Image.open(self.picture).convert("RGB"))
        self.order = json.loads(Path(said["order"]).read_text())
        self.fields = {f["id"]: f for f in self.order["fields"]}

    def view(self, id_: str) -> np.ndarray:
        f = self.fields[id_]
        return self.rgb[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"]]

    def spot(self, id_: str, p: np.ndarray) -> np.ndarray:
        """Where a point of the clay stands within a view, in its pixels."""
        f = self.fields[id_]
        right, up, _ = C.axes(f["yaw"], f["pitch"], f.get("roll", 0))
        q = (np.asarray(p) - f["at"]) * 1000 / f["mm_per_px"]
        return np.array([f["cx"] + q @ right - f["x"], f["cy"] - q @ up - f["y"]])

    def alone(self, id_: str, only: tuple) -> np.ndarray:
        """A view with nothing in it but some parts of the body, on white."""
        from . import checks as K
        im = self.view(id_)
        k = min(1, 1024 / max(im.shape[:2]))
        parts = K.reader().read(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), fine=False)
        there = np.isin(parts, [IS[n] for n in only]).astype(np.float32)
        there = cv2.GaussianBlur(cv2.resize(there, im.shape[1::-1], interpolation=cv2.INTER_LINEAR), (0, 0), .8 / k)
        return (255 - (255 - im.astype(np.float32)) * there[..., None].clip(0, 1) + .5).astype(np.uint8)

    def piece(self, id_: str, spot: np.ndarray, w: int, h: int, mm: float, turn: float = 0.0, only: tuple = ()) -> np.ndarray:
        """w x h pixels of `mm` millimetres round that spot, turned by `turn` degrees (the camera to its left). Outside the view it is white."""
        im, s, r = self.alone(id_, only) if only else self.view(id_), mm / self.fields[id_]["mm_per_px"], np.radians(turn)
        M = s * np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
        M = np.hstack([M, (np.asarray(spot) - M @ [w / 2, h / 2])[:, None]])
        if s > 1.3:
            im = cv2.GaussianBlur(im, (0, 0), .45 * s)
        return cv2.warpAffine(im, M, (w, h), flags=(cv2.INTER_LINEAR if s > 1 else cv2.INTER_CUBIC) | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def face_spots(a: Accepted, c: C.Clay) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """The middle of eyes, mouth and ears: on the clay, and in the views of the accepted sheet, where the face itself says it."""
    from . import checks as K
    eyes, mouth = c.v[c.eyes:].mean(0) + [0, 0, .012], c.v[np.isin(c.part, K.LIPS)].mean(0)
    got = {}
    for view in ("head_front", "head_front_left", "head_front_right"):
        f = K.face(a.view(view))
        p = f["points"] if f else None
        got["eyes", view] = eyes, p[[33, 133, 362, 263]].mean(0) if f else a.spot(view, eyes)
        got["mouth", view] = mouth, p[[61, 291]].mean(0) if f else a.spot(view, mouth)
    for side in ("left", "right"):
        for view in (f"head_{side}", f"head_back_{side}"):
            got["ear", view] = c.ear[side], a.spot(view, c.ear[side])
    return got


def pasted(a: Accepted, c: C.Clay, fields: list[tuple[Field, str, np.ndarray]], width: int, height: int, folder: Path, name: str, inputs: dict) -> dict:
    """The layout out of pieces, and what the clay says of the same places. fields: each with the view it is taken from and the spot in it that stands at cx, cy."""
    of = {"figure": inputs.get("figure"), "frame": inputs.get("frame")}
    said = layout(c, [f for f, _, _ in fields], width, height)
    sheet, cut_from = np.full((height, width, 3), 255, np.uint8), {}
    for f, view, spot in fields:
        v = a.fields[view]
        k, r = f.mm_per_px / v["mm_per_px"], np.radians(f.roll)
        x, y = f.x + f.w / 2 - f.cx, f.y + f.h / 2 - f.cy
        mid = spot + np.array([np.cos(r) * x + np.sin(r) * y, -np.sin(r) * x + np.cos(r) * y]) * k
        sheet[f.y:f.y + f.h, f.x:f.x + f.w] = a.piece(view, mid, f.w, f.h, f.mm_per_px, f.roll, f.only)
        cut_from[f.id] = {"picture": a.picture, "view": [v[n] for n in ("x", "y", "w", "h")], "at": [round(float(n), 2) for n in (*(mid - np.array([f.w, f.h]) * k / 2), f.w * k, f.h * k)]}
    said["rgb"] = sheet
    return {**keep(said, folder, name), **of, "cut_from": cut_from}


# ---- 4: eyes, teeth, mouth, ears

EYES = (("open", "eyes open", "front"), ("shut", "eyes shut", "front"), ("open_left", "eyes open, from the front and her left", "front_left"), ("shut_left", "eyes shut, from the front and her left", "front_left"))
THREE = (("", "", "front"), ("_left", ", from the front and her left", "front_left"), ("_right", ", from the front and her right", "front_right"))
EARS = (("left", "left ear, from the side", "left"), ("left_back", "left ear, from behind", "back_left"), ("right", "right ear, from the side", "right"), ("right_back", "right ear, from behind", "back_right"))
TURN = {"front": 0, "front_left": 45, "front_right": -45, "left": 90, "right": -90, "back_left": 135, "back_right": -135}

FACE = ("<Picture 1> is a sheet with parts of the face of <Subject 1>, whose head is shaved bald. <Picture 2> is the head of <Subject 1>, larger.\n"
        "The target image is the same sheet, a moment later in the same sitting: sharp studio photographs, every part in the same place, at the same size, from the same side and in the same light. "
        "In the first row, from left to right: both eyes open, looking straight ahead; both eyes gently shut; then from the front and her left, the eyes open; and the eyes gently shut. "
        "In the second row the mouth three times, from the front, from the front and her left, from the front and her right: the lips are drawn back as if to show the teeth to a dentist, upper and lower teeth lightly closed together, "
        "both rows seen as far as the premolars, with a thin line of pink gum above the upper and below the lower teeth. "
        "In the third row the mouth from the same three sides, wide open as at the dentist, the tongue lying low and flat, the lower and the upper teeth seen. "
        "In the fourth row the ears as they are. Plain white background.")


def face_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"))
    a = Accepted(inputs["body"]["body"])
    spots = face_spots(a, c)
    s, out, y = 4.32, [], 0
    rows = [(268, [(f"eyes_{i}", l, "eyes", v, 605 if v == "front" else 419, 0) for i, l, v in EYES]),
            (432, [(f"teeth{i}", f"teeth bared{l}", "mouth", v, 2048 / 3, 4) for i, l, v in THREE]),
            (528, [(f"mouth_open{i}", f"mouth open{l}", "mouth", v, 2048 / 3, 14) for i, l, v in THREE]),
            (436, [(f"ear_{i}", l, "ear", v, 512, 0) for i, l, v in EARS])]
    for high, row in rows:
        x = 0.0
        for id_, label, group, view, wide, low in row:
            x0, x1 = round(x), round(x + wide)
            at, spot = spots[group, f"head_{view}"]
            aside = {45: 16, -45: -16}.get(TURN[view], 0) * (group != "ear")  # towards the ear there is more to see
            out.append((Field(id_, label, group, x0 + 6, y + 6, x1 - x0 - 12, high - 12, 1 / s, TURN[view], 0, 0, (x0 + x1) / 2 - aside * s, y + high / 2 - low * s, tuple(np.round(at, 6).tolist())), f"head_{view}", spot))
            x += wide
        y += high
    clay = pasted(a, c, out, BASE, 1664, folder, "face", inputs)
    _, head = her(inputs, folder)
    return [Order("face", "face", 0, 0, seed, FACE, [
        {"label": "layout", "path": clay["layout"], "why": "parts of her head, cut out of the accepted sheet without hair: what stands where, and from which side"},
        {"label": "her head", "path": str(head), "why": "her head, cut out of the locked picture: her face, large"}], {**LCM, "clay": clay}, [f for f, _, _ in out])]


# ---- 5: calm and eleven feelings

FEEL = (("neutral", "calm", "stays exactly as it is in <Picture 1>, the face at rest"),
        ("smile_soft", "soft smile", "smiling softly, both corners of the mouth drawn back and up, lips closed, cheeks lifted a little"),
        ("smile_teeth", "smile with teeth", "smiling broadly, lips parted so that the upper teeth show along their width, cheeks raised, small creases beside the eyes"),
        ("laugh", "laugh", "laughing, jaw dropped, corners far back and up, upper teeth seen, cheeks bunched high, eyes nearly shut"),
        ("surprise", "surprise", "surprised, both brows lifted high, long level creases on the forehead, eyes wide, jaw dropped, lips loose and parted"),
        ("sad", "sad", "sad, inner ends of the brows pulled up and together, corners of the mouth pulled down, lower lip pushed up"),
        ("worry", "worry", "worried, inner ends of the brows raised and drawn together, eyes a little wide, lips parted and stretched slightly sideways"),
        ("anger", "anger", "angry, brows pulled down and together with a short upright crease between them, eyes narrowed, lips pressed together"),
        ("disgust", "disgust", "disgusted, nose wrinkled, upper lip raised so that the edge of the upper teeth shows, brows lowered"),
        ("doubt", "doubt", "doubtful, her left brow raised well above the right one, lips closed and pushed slightly to one side"),
        ("smirk", "smirk", "smirking, only the left corner of her mouth pulled back and up, lips closed"),
        ("pucker", "kiss", "with the lips pushed forward and gathered into a small closed kiss"))

EXPRESSIONS = ("<Picture 1> is a sheet that shows the same photograph of the head of <Subject 1>, shaved bald, twelve times. <Picture 2> is the head of <Subject 1>, larger.\n"
               "The target image is the same sheet with twelve photographs of one sitting: every head in the same place, at the same size, straight from the front, in the same light. "
               "The first head of the first row {0}. In the others only the face moves. In the rest of the first row, from left to right, she is {1}; {2}; {3}. In the second row she is {4}; {5}; {6}; {7}. In the third row she is {8}; {9}; {10}; {11}. "
               "In all of them she looks into the lens. Plain white background.")


def expressions_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"))
    a = Accepted(inputs["body"]["body"])
    mid = np.array([0, float(c.v[:, 1].max()) - .118, .02])
    spot, s, out = a.spot("head_front", mid), 2.56, []
    for k, (id_, label, _) in enumerate(FEEL):
        x0, y0, y1 = 512 * (k % 4), round(2048 * (k // 4) / 3), round(2048 * (k // 4 + 1) / 3)
        out.append((Field(f"feel_{id_}", label, "feel", x0 + 6, y0 + 6, 500, y1 - y0 - 12, 1 / s, 0, 0, 0, x0 + 256, y0 + (118 + 16) * s, tuple(mid.tolist())), "head_front", spot))
    clay = pasted(a, c, out, BASE, 2048, folder, "expressions", inputs)
    _, head = her(inputs, folder)
    return [Order("expressions", "expressions", 0, 0, seed, EXPRESSIONS.format(*(w for _, _, w in FEEL)), [
        {"label": "layout", "path": clay["layout"], "why": "her head from the front, cut out of the accepted sheet without hair, twelve times"},
        {"label": "her head", "path": str(head), "why": "her head, cut out of the locked picture: her face, large"}], {**LCM, "clay": clay}, [f for f, _, _ in out])]


# ---- 6: the skin, with its freckles and without

SHARPER = ("<Picture 1> is a soft photograph, without fine detail, of <Subject 1>: {what}.\n"
           "The target image is the very same photograph in perfect focus and at very high resolution: a single sharp unretouched colour photograph, taken at the same instant from the same camera and framed exactly as <Picture 1>. "
           "The outline, every proportion and feature, the light, and the place and size of everything in the frame are exactly those of <Picture 1>.{but} "
           "Taken by an experienced photographer on a medium-format camera with a 120 mm macro lens at f/16, everything in sharp focus from edge to edge, straight from the camera and not retouched. Natural colour, plain white background.")
CLEAR = " Only the freckles, the moles and the spots are gone: the skin is clear and of one even colour."
SKIN_FACE = (("front", "face", "the face, seen straight from the front"), ("front_left", "face, from the front and her left", "the face, seen from the front and her left"),
             ("front_right", "face, from the front and her right", "the face, seen from the front and her right"))
LIMB = {"arms": (("upper_arm", "lower_arm"), "the arms, each cut out alone: from left to right the left arm from the front and from behind, the right arm from the front and from behind"),
        "legs": (("upper_leg", "lower_leg"), "the legs, each cut out alone: from left to right the left leg from the front and from behind, the right leg from the front and from behind")}


def skin_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"))
    a = Accepted(inputs["body"]["body"])
    out = []
    mid = np.array([0, float(c.v[:, 1].max()) - .118, .02])
    for id_, label, what in SKIN_FACE:
        s = BASE / 236
        aside = {"front": 0, "front_left": 12, "front_right": -12}[id_]
        f = Field(f"skin_{id_}", label, "skin", 0, 0, BASE, BASE, 1 / s, TURN[id_], 0, 0, BASE / 2 + aside * s, 114 * s, tuple(mid.tolist()))
        clay = pasted(a, c, [(f, f"head_{id_}", a.spot(f"head_{id_}", mid))], BASE, BASE, folder, f.id, inputs)
        for name, but, more in ((f.id, "", ""), (f"{f.id}_clear", CLEAR, ", without freckles")):
            cut = {**clay, "cut_from": {name: clay["cut_from"][f.id]}}
            out.append(Order("skin", name, 0, 0, seed, SHARPER.format(what=what, but=but), [
                {"label": "layout", "path": clay["layout"], "why": "the same view, cut out of the accepted sheet without hair and enlarged"}], {**LCM, "clay": cut}, [Field(**{**f.__dict__, "id": name, "label": label + more})]))
    for name, (parts, what) in LIMB.items():  # hands and feet have a sheet of their own
        F, V = [], []
        for k, (side, seen) in enumerate((s, v) for s in ("left", "right") for v in ("front", "back")):
            only = tuple(f"{side}_{p}" for p in parts)
            p = c.v[np.isin(c.part, [IS[n] for n in only])]
            yaw = 0 if seen == "front" else 180
            right, up, toward = C.axes(yaw, 0)
            x, y = p @ right, p @ up
            low, high = (np.array([x[m].mean(), y[m].mean()]) for m in (y < np.quantile(y, .06), y > np.quantile(y, .94)))
            roll = -float(np.degrees(np.arctan2(*(high - low))))  # the limb stands upright
            r, u, _ = C.axes(yaw, 0, roll)
            at = r * (np.ptp(p @ r) / 2 + (p @ r).min()) + u * (np.ptp(p @ u) / 2 + (p @ u).min()) + toward * float((p @ toward).mean())
            V.append((side, seen, only, yaw, roll, at, np.ptp(p @ r) * 1040, np.ptp(p @ u) * 1040))
        s = float(min(BASE / max(v[7] for v in V), BASE / 4 / max(v[6] for v in V)))
        for k, (side, seen, only, yaw, roll, at, _, _) in enumerate(V):
            f = Field(f"skin_{side}_{name[:-1]}_{seen}", f"{side} {name[:-1]}, from {'the front' if seen == 'front' else 'behind'}", "skin", BASE * k // 4 + 6, 6, BASE // 4 - 12, BASE - 12, 1 / s, yaw, 0, roll,
                      BASE * (k + .5) / 4, BASE / 2, tuple(np.round(at, 6).tolist()), only)
            F.append((f, f"body_{seen}", a.spot(f"body_{seen}", at)))
        clay = pasted(a, c, F, BASE, BASE, folder, f"skin_{name}", inputs)
        out.append(Order("skin", f"skin_{name}", 0, 0, seed, SHARPER.format(what=what, but=""), [
            {"label": "layout", "path": clay["layout"], "why": "the limbs, each cut out of the accepted sheet and enlarged"}], {**LCM, "clay": clay}, [f for f, _, _ in F]))
    return out


# ---- 7: the hair

HAIR_SIDES = (("front", "from the front"), ("left", "from her left"), ("back", "from behind"), ("right", "from her right"))


def hair_close_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"))
    a = Accepted(inputs["hair"]["hair"])
    out = []
    for id_, seen in HAIR_SIDES:
        v = a.fields[f"hair_{id_}"]
        s = BASE / (max(v["w"], v["h"]) * v["mm_per_px"])
        w = round(v["w"] * v["mm_per_px"] * s)
        x0 = (BASE - w) // 2
        spot = np.array([v["cx"] - v["x"], v["cy"] - v["y"]])
        f = Field(f"hair_close_{id_}", f"hair, {seen}", "hair", 0, 0, BASE, BASE, 1 / s, v["yaw"], 0, 0, x0 + spot[0] * v["mm_per_px"] * s, spot[1] * v["mm_per_px"] * s, tuple(v["at"]))
        clay = pasted(a, c, [(f, f"hair_{id_}", spot)], BASE, BASE, folder, f.id, inputs)
        out.append(Order("hair_close", f.id, 0, 0, seed, SHARPER.format(what=f"the head and the hair, seen {seen}", but=""), [
            {"label": "layout", "path": clay["layout"], "why": "the same view, cut out of the accepted sheet with hair and enlarged"}], {**LCM, "clay": clay}, [f]))
    return out
