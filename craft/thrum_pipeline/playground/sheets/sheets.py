"""The sheets of a character: what stands on each, and everything needed to draw it.

A sheet is one picture with many views, so that they are of one moment: one light, one skin, one person. It is drawn from a layout, which says where each view
stands, which way it faces and where the cloth is, and from her picture, which says who she is. The words only say what to make of the two.

`orders(sheet, size, seed, inputs, folder)` writes the layouts into `folder` and returns what to draw, plain enough for JSON. `inputs`:
  master   the locked bare picture, from the front
  cast     the other photographs of the casting sheet it was cut from, if it is one: "side", "back", "head", "profile"
  shaved   "head" and "profile": the two portraits without hair, drawn from them first (shave.py)
  figure   the body model fitted to it (figure.py)
  frame    "female", "male" or anything else: the words follow it, and what is painted on the clay
  hold     true where the sheet with the hair shall keep the two portraits as they are (hold.py)
  body ..  {"<order name>": {"picture": path, "order": path}} for every accepted sheet this one needs

A draft shows cheaply that layout and words work. The full size is drawn anew, in one go, with its own seed: another size is another picture in any case.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...sculpt.normal_depth import encode_normal_map
from . import clay as C, hair
from .parts import IS

BASE = 2048  # width in pixels for which the fields are laid out; every size is this one enlarged
WEAR = "a plain, opaque, matte mid-grey seamless two-piece as it is worn for body scans: a small bra top with thin straps and low-cut briefs"
WEAR_HE = "plain, opaque, matte mid-grey seamless low-cut briefs as they are worn for body scans"
LCM = {"sampler": "lcm", "scheduler": "simple", "steps": 6, "s_noise": 1.1, "s_noise_end": 0.9}


@dataclass
class Field:
    id: str
    label: str
    group: str
    x: float
    y: float
    w: float
    h: float
    mm_per_px: float
    yaw: float  # 0 the front, 90 the camera at her left, 180 the back
    pitch: float  # above zero the camera looks down on her
    roll: float = 0.0  # the camera turned to its left
    cx: float = 0.0  # where in the sheet the point `at` stands
    cy: float = 0.0
    at: tuple = (0.0, 0.0, 0.0)  # metres, on the clay
    only: tuple = ()  # the parts of the clay that are drawn; empty is everything

    def times(self, k: float) -> dict:
        d = dict(self.__dict__)
        for n in ("x", "y", "w", "h"):
            d[n] = int(round(d[n] * k))
        return {**d, "cx": round(self.cx * k, 2), "cy": round(self.cy * k, 2), "mm_per_px": round(self.mm_per_px / k, 5), "at": list(self.at), "only": list(self.only)}


@dataclass
class Order:
    sheet: str
    name: str
    width: int
    height: int
    seed: int
    prompt: str
    references: list  # {label, path, why}, in the order they are sent
    settings: dict
    fields: list = field(default_factory=list)


@dataclass
class Sheet:
    id: str
    title: str
    what_for: str
    needs: list
    fields: list  # their names; where they stand comes with an order
    single: bool
    sizes: dict
    checks: dict = field(default_factory=dict)
    drawn: dict = field(default_factory=dict)  # the size of every picture, where they are not all of the one in `sizes`
    share: float = 1.0  # of the time that a picture of this size usually takes
    holds: bool = False  # the portraits of the casting sheet stand in their two places and are not drawn again, see hold.py


ROUND = (("front", "front", 0), ("front_left", "front and her left", 45), ("left", "her left", 90), ("back_left", "back and her left", 135),
         ("back", "back", 180), ("back_right", "back and her right", -135), ("right", "her right", -90), ("front_right", "front and her right", -45))
SEEN = {"front": "from the front", "front_left": "from the front and her left", "left": "from her left", "back_left": "from behind and her left", "back": "from behind",
        "back_right": "from behind and her right", "right": "from her right", "front_right": "from the front and her right", "above": "from above", "below": "from below"}


# How often a sheet came out right, of how many drawn with the words and pictures it is drawn with now. Drawing it again by itself is only worth its money where the setup is right and a seed is unlucky.
# Measured on 1 January 2027; count anew when the words or the references of a sheet change. What is not in here was never measured.
RIGHT = {"hair": (5, 5), "hands_feet": (7, 7)}  # hands and feet: 3 of 7 while the sides were seen straight from the side


def tries(sheet: str) -> tuple[int, str]:
    """How many pictures of a sheet may be drawn before somebody has to look, and why."""
    if sheet not in RIGHT or getattr(SHEETS.get(sheet), "holds", False):  # what holds the portraits is drawn in another way than what was counted
        return 1, "How often this sheet comes out right was never measured, so it is not drawn again by itself."
    right, of = RIGHT[sheet]
    said = f"{right} of {of} came out right when it was measured"
    if right >= .8 * of:
        return 2, f"{said}, so an unlucky one is drawn again once."
    if right >= .5 * of:
        return 3, f"{said}, so it is drawn again twice at most."
    return 1, f"Only {said}. More seeds are no cure for that: the setup has to become better, so it is not drawn again by itself."


def turned(id_: str) -> str:
    return SEEN[id_.split("_", 1)[1]]


def spoken(text: str, frame: str | None) -> str:
    """All words here are written for a woman; for a man, and for somebody of whom it is not known, they are turned."""
    if frame == "female":
        return text
    swap = {WEAR: WEAR_HE, "she": "he", "her": "his"} if frame == "male" else {"she is": "they are", "she looks": "they look", "her": "their"}
    for a, b in swap.items():
        text = re.sub(rf"\b{re.escape(a)}\b", b, text)
    return text


# ---- 1: the body and the head, without hair

def body_fields(c: C.Clay) -> list[Field]:
    """Two rows of whole figures, two rows of heads three times as large, on 2048 x 3072."""
    out, low, high = [], float(c.v[:, 1].min()), float(c.v[:, 1].max())
    s, head = 940 / 1000 / (high - low), 1.6  # pixels a millimetre
    mid = (low + high) / 2
    for row in range(2):
        views = ROUND[4 * row:4 * row + 4]
        ends = [(float(p.min()), float(p.max())) for p in (c.v @ C.axes(yaw, 0)[0] * 1000 * s for _, _, yaw in views)]
        gap = (BASE - sum(b - a for a, b in ends)) / 4
        x = 0.0
        for (id_, label, yaw), (a, b) in zip(views, ends):
            w = b - a + gap
            x0, x1 = round(x), round(x + w)
            out.append(Field(f"body_{id_}", f"whole figure, {label}", "body", x0, 1024 * row, x1 - x0, 1024, 1 / s, yaw, 0, 0, x + gap / 2 - a, 1024 * row + 508, (0.0, mid, 0.0)))
            x += w
    views = [(f"head_{i}", f"head, {l}", y, 0) for i, l, y in ROUND] + [("head_above", "head from above", 0, 40), ("head_below", "head from below", 0, -30)]
    for k, (id_, label, yaw, pitch) in enumerate(views):
        x0, x1 = round(BASE * (k % 5) / 5), round(BASE * (k % 5 + 1) / 5)
        y0 = 2048 + 512 * (k // 5)
        aside = {0: 0, 45: 30, 90: 28, 135: 14, 180: 0, -135: -14, -90: -28, -45: -30}[yaw]  # mm; the nose sticks out to one side
        out.append(Field(id_, label, "head", x0 + 8, y0 + 8, x1 - x0 - 16, 496, 1 / head, yaw, pitch, 0, (x0 + x1) / 2 + aside * head, y0 + 16 + (118 if pitch > 0 else 128) * head, (0.0, high - .118, .02)))
    return out


BODY = ("<Picture 1> is a sheet of clay figures that shows the places, the sizes, the directions and the light. <Picture 2> is a photograph of <Subject 1>, <Picture 3> is the head of <Subject 1>, larger.\n"
        "The target image is the same sheet with studio photographs of <Subject 1> in place of the clay figures, all taken at the same moment, in the light of <Picture 1>. The clay only says where each view "
        "stands and which way it faces: the face is the face of <Picture 3>, and the build is the build of <Picture 2>. "
        "In the first row, from left to right, she is seen {row1}; in the second row {row2}; in the third row the head {row3}; in the fourth row {row4}. "
        "In all of them the head is shaved bald, bare unobstructed natural skin across the entire body with bare feet, zero clothing or jewelry. Plain white background.")


# The same with a casting sheet, where the build and the head are seen from more than one side.
CAST = (("<Picture 2> is a photograph of <Subject 1>, <Picture 3> is the head of <Subject 1>, larger.", "<Picture 2> shows <Subject 1> from the front, from the left side and from behind, <Picture 3> is the head of <Subject 1>, larger, <Picture 4> the same head in profile."),
        ("the face is the face of <Picture 3>, and", "the face is the face of <Picture 3> and <Picture 4>, and"))


def body_words(fields: list[Field], cast: bool = False) -> str:
    rows, text = [fields[:4], fields[4:8], fields[8:13], fields[13:]], BODY
    for a, b in CAST if cast else ():
        text = text.replace(a, b)
    return text.format(**{f"row{k + 1}": ", ".join(turned(f.id) for f in r) for k, r in enumerate(rows)})


# ---- writing down what is sent

def layout(c: C.Clay, fields: list[Field], width: int, height: int, over=None, skin=None) -> dict[str, np.ndarray]:
    """The clay sheet: rgb, and what the clay itself says: normal, depth, fabric, parts. `over(view, field, at)` may paint on each view, such as a shirt or the place of the hair."""
    out = {"rgb": np.full((height, width, 3), 255, np.uint8), "normal": np.zeros((height, width, 3), np.float32), "depth": np.full((height, width), np.nan, np.float32),
           "fabric": np.zeros((height, width), bool), "parts": np.zeros((height, width), np.uint8)}
    for f in fields:
        right, up, _ = C.axes(f.yaw, f.pitch, f.roll)
        at = np.array(f.at) + right * (f.x + f.w / 2 - f.cx) * f.mm_per_px / 1000 - up * (f.y + f.h / 2 - f.cy) * f.mm_per_px / 1000
        got = C.view(c, f.yaw, f.pitch, f.w, f.h, f.mm_per_px, at, np.isin(c.part, [IS[n] for n in f.only]) if f.only else None, f.roll, skin)
        if over:
            over(got, f, at)
        for k in out:
            out[k][f.y:f.y + f.h, f.x:f.x + f.w] = got[k]
    return out


def keep(said: dict[str, np.ndarray], folder: Path, name: str) -> dict[str, str]:
    """The layout, and beside it what the clay says at the same size, for the checks here and for maps.py."""
    at = {"layout": folder / f"{name}_layout.png", "normal": folder / f"{name}_normal.png", "depth": folder / f"{name}_depth.npy", "fabric": folder / f"{name}_fabric.png", "parts": folder / f"{name}_parts.png"}
    Image.fromarray(said["rgb"]).save(at["layout"])
    Image.fromarray(encode_normal_map(said["normal"], mask=said["parts"] > 0)).save(at["normal"])
    np.save(at["depth"], said["depth"])
    Image.fromarray((said["fabric"] * 255).astype(np.uint8)).save(at["fabric"])
    Image.fromarray(said["parts"]).save(at["parts"])
    return {k: str(p) for k, p in at.items()}


def side_by_side(pictures: list, tall: int = 3072) -> Image.Image:
    """Whole figures next to each other, as large as they were."""
    parts = []
    for p in pictures:
        im = Image.open(p).convert("RGB")
        on = np.flatnonzero((np.abs(np.asarray(im, np.int16) - np.asarray(im.getpixel((2, 2)), np.int16)).sum(2) > 24).any(0))
        pad = im.height // 50
        parts.append(im.crop((max(0, on[0] - pad), 0, min(im.width, on[-1] + pad), im.height)) if len(on) else im)
    parts = [p.resize((round(p.width * tall / p.height), tall), Image.LANCZOS) for p in parts]
    out, x = Image.new("RGB", (sum(p.width for p in parts), tall), (255, 255, 255)), 0
    for p in parts:
        out.paste(p, (x, 0))
        x += p.width
    return out


def her(inputs: dict, folder: Path) -> tuple[Path, Path]:
    """Her locked picture as it is sent, with the same light on both sides, and her head cut out of it. From a casting sheet: her whole figure from three sides, and her portrait, nothing changed in either,
    since such a sheet is only locked when its light is even. Her portrait in profile then lies beside them as `her_profile.png`."""
    from . import checks as K, light
    whole, head, seen = folder / "her.png", folder / "her_head.png", folder / "her.json"
    cast = inputs.get("cast") or {}
    said = json.dumps({"master": hashlib.sha256(Path(inputs["master"]).read_bytes()).hexdigest(), "light": hashlib.sha256(Path(light.__file__).read_bytes()).hexdigest(), **({"cast": 1} if cast else {})})
    if all(p.is_file() for p in (whole, head, seen, folder / "her_read.npz")) and seen.read_text() == said:
        return whole, head
    rgb = K.load(inputs["master"])
    x, y, side = K.head_box(rgb)
    small = Image.fromarray(rgb).resize((round(rgb.shape[1] * 1600 / rgb.shape[0]), 1600), Image.LANCZOS)
    face = K.face(rgb[y:y + side, x:x + side])["points"] + [x, y]
    parts = K.reader().read(np.asarray(small))
    if cast:
        np.savez_compressed(folder / "her_read.npz", rgb=np.asarray(small), parts=parts, face=face * small.height / rgb.shape[0])
        side_by_side([inputs["master"], cast["side"], cast["back"]]).save(whole)
        for name, path in (("head", head), ("profile", folder / "her_profile.png")):
            im = Image.open(cast[name]).convert("RGB")
            im.thumbnail((3072, 3072), Image.LANCZOS)
            im.save(path)
        seen.write_text(said)
        return whole, head
    rgb = light.even(rgb, parts, face)
    np.savez_compressed(folder / "her_read.npz", rgb=np.asarray(Image.fromarray(rgb).resize(small.size, Image.LANCZOS)), parts=parts, face=face * small.height / rgb.shape[0])
    Image.fromarray(rgb[y:y + side, x:x + side]).resize((BASE, BASE), Image.LANCZOS).save(head)
    im = Image.fromarray(rgb)
    im.thumbnail((3072, 3072), Image.LANCZOS)
    im.save(whole)
    seen.write_text(said)
    return whole, head


def her_read(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What `her` found out: the picture 1600 pixels high, the class of every pixel, and the points of her face."""
    d = np.load(folder / "her_read.npz")
    return d["rgb"], d["parts"], d["face"]


def body_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"), clothed=False)
    F = body_fields(c)
    whole, head = her(inputs, folder)
    clay = {**keep(layout(c, F, BASE, 3072), folder, "body"), "figure": inputs.get("figure"), "frame": inputs.get("frame")}
    shaved = inputs.get("shaved") or {}
    cast = [{"label": "her profile", "path": shaved.get("profile") or str(folder / "her_profile.png"), "why": "her head in profile, from the same sheet: her nose, her chin and her ear"}] if inputs.get("cast") else []
    return [Order("body", "body", 0, 0, seed, body_words(F, bool(cast)), [
        {"label": "layout", "path": clay["layout"], "why": "bare clay figures in her proportions: where each view stands, how large it is and which way it faces"},
        {"label": "her", "path": str(whole), "why": "the locked bare master: her build and her skin"},
        {"label": "her head", "path": shaved.get("head") or str(head), "why": "her portrait with the hair taken off first: her face" if shaved else "her head, cut out of the locked bare master: her face"}, *cast], {**LCM, "clay": clay}, F)]


# ---- 2: the head with its hair

def hair_fields(c: C.Clay, long: float) -> list[Field]:
    """Three by three, on 1792 x 2048: eight sides and from above."""
    mid = hair.middle(c)
    tall = long + 118 + 45  # the longest hair decides how large everything is
    s = min(2048 / 3 / tall, 1792 / 3 / 415)
    out = []
    for k, (id_, label, yaw) in enumerate((*ROUND, ("above", "above", 0))):
        x0, x1, y0, y1 = (round(v) for v in (1792 * (k % 3) / 3, 1792 * (k % 3 + 1) / 3, 2048 * (k // 3) / 3, 2048 * (k // 3 + 1) / 3))
        aside = {45: 14, 90: -12, 135: -14, -135: 14, -90: 12, -45: -14}.get(yaw, 0)  # the hair hangs behind her
        out.append(Field(f"hair_{id_}", f"head with hair, {label}", "head", x0 + 6, y0 + 6, x1 - x0 - 12, y1 - y0 - 12, 1 / s, yaw, 45 if id_ == "above" else 0, 0,
                         (x0 + x1) / 2 + aside * s, y0 + (118 + 30) * s + (20 if id_ == "above" else 0) * s, tuple(mid.tolist())))
    return out


HAIR = ("<Picture 1> is a sheet of clay heads that shows the places, the directions and the light, with flat brown shapes for the place of the hair. <Picture 2> is a photograph of <Subject 1>.\n"
        "The target image is the same sheet with studio photographs of <Subject 1> in place of the clay heads, all taken at the same moment, in a plain grey T-shirt, in the light of <Picture 1>, with the hair of <Picture 2>. "
        "In the first row, from left to right, she is seen {row1}; in the second row {row2}; in the third row {row3}. Plain white background.")
# Said as well where the two portraits are held in the sheet. The layout still shows clay in their places, because photographs in it would be copied as a layout.
HELD = ("Two of the nine photographs are there already: the first in the first row is <Picture 2>, the {nth} row is <Picture 3>. "
        "The other seven show <Subject 1> at that same moment, in the same light and with the same hair, from the other sides. ")


def hold_portraits(c: C.Clay, fields: list[Field], face: np.ndarray, inputs: dict, size: str, folder: Path) -> tuple[dict | None, str]:
    """The two portraits laid into the empty sheet, for the order, or why that cannot be done. `face`: the points of the clay's face, in millimetres from the middle of its head."""
    from . import hold
    (w, h), wide = SHEETS["hair"].sizes[size], 1792
    clay = layout(c, [f for f in fields if f.id in ("hair_front", "hair_left", "hair_right")], wide, 2048, lambda got, f, at: hair.shirt(got, c, f.yaw, f.pitch, f.mm_per_px, at))
    try:
        return hold.lay(inputs, 1000 * float(np.ptp(c.v[:, 1])), [f.times(w / wide) for f in fields], face, clay, (w, h), folder), ""
    except hold.Unread as why:
        return None, f"The two portraits are drawn anew with the rest of the sheet: {why}."


def hair_from_behind(back: str | Path, out: Path) -> Path:
    """Her hair out of the photograph from behind, alone on white. Without it nothing says how the back looks, and the sheet makes it up."""
    from . import checks as K
    rgb = K.load(back)
    small = np.asarray(Image.fromarray(rgb).resize((round(rgb.shape[1] * 1600 / rgb.shape[0]), 1600), Image.LANCZOS))
    n, label, stats, _ = cv2.connectedComponentsWithStats((K.reader().read(small) == IS["hair"]).astype(np.uint8))
    if n < 2:
        raise RuntimeError("No hair is found in the photograph from behind.")
    on = (label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
    k, (ys, xs) = rgb.shape[0] / 1600, np.nonzero(on)
    soft = cv2.GaussianBlur(cv2.resize(on, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR), (0, 0), .8 * k)[..., None].clip(0, 1)
    alone = (255 - (255 - rgb.astype(np.float32)) * soft + .5).astype(np.uint8)
    m = .05 * np.ptp(ys)
    part = Image.fromarray(alone).crop([round(v * k) for v in (max(0, xs.min() - m), max(0, ys.min() - m), xs.max() + m, ys.max() + m)])
    part.resize((round(part.width * BASE / part.height), BASE), Image.LANCZOS).save(out)
    return out


def hair_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"))
    her(inputs, folder)
    rgb, parts, face = her_read(folder)
    mid = hair.middle(c)
    front = C.view(c, 0, 0, 640, 640, .55, mid)["rgb"]
    from . import checks as K, light
    clay_face = K.face(front)["points"]
    h = hair.shape(c, rgb, parts, face, clay_face, .55, 320)  # made longer after the photograph from behind, the clay came back as flat clay (seed 510101)
    F = hair_fields(c, h.long)

    def over(got, f, at):
        hair.shirt(got, c, f.yaw, f.pitch, f.mm_per_px, at)
        hair.paint(got, h, f.yaw, f.pitch, f.mm_per_px, at)
    clay = {**keep(layout(c, F, 1792, 2048, over), folder, "hair"), "figure": inputs.get("figure"), "frame": inputs.get("frame")}
    held, why = hold_portraits(c, F, (clay_face - 320) * .55, inputs, size, folder) if inputs.get("hold") else (None, "")
    settings = {**LCM, "clay": clay, **({"held": held} if held else {}), **({"not_held": why} if why else {})}
    y, x = np.nonzero(parts == IS["hair"])
    m = .06 * np.ptp(y)
    box = [max(0, x.min() - m), max(0, y.min() - m), min(rgb.shape[1], x.max() + m), min(rgb.shape[0], y.max() + m)]
    if inputs.get("cast"):  # her portraits show the hair larger, and from two sides
        rows = [", ".join(turned(f.id) for f in F[i:i + 3]) for i in (0, 3, 6)]
        words = HAIR.replace("<Picture 2> is a photograph of <Subject 1>.", "<Picture 2> is a photograph of <Subject 1>, <Picture 3> shows her in profile, <Picture 4> shows her hair from behind.").replace("the hair of <Picture 2>", "the hair of <Picture 2>, <Picture 3> and <Picture 4>")
        if held:
            nth = "third in the first" if "hair_left" in held["places"] else "first in the third"
            words = words.replace("shows her in profile", "shows <Subject 1> in profile").replace("In the first row, from", HELD.format(nth=nth) + "In the first row, from")
        return [Order("hair", "hair", 0, 0, seed, words.format(row1=rows[0], row2=rows[1], row3=rows[2]), [
            {"label": "layout", "path": clay["layout"], "why": "clay heads in her proportions, with one flat shape for the hair, as wide and as long as in her picture"},
            {"label": "her hair", "path": str(folder / "her_head.png"), "why": "her portrait from the casting sheet: her face and her hair"},
            {"label": "her profile", "path": str(folder / "her_profile.png"), "why": "her portrait in profile from the same sheet: how the hair falls behind the ear"},
            {"label": "her hair from behind", "path": str(hair_from_behind(inputs["cast"]["back"], folder / "her_hair_back.png")), "why": "her hair from behind, cut out of the same sheet: its length, its curl and its colour at the back"}], settings, F)]
    with_hair, master = folder / "her_hair.png", K.load(inputs["master"])
    k = master.shape[0] / rgb.shape[0]
    lit = light.even(master, parts, face * k, alone=True)
    # Keep only head, face/neck, lips, and hair from the bare master so long hair crops stay strictly head+hair on white.
    keep_head = np.isin(parts, [IS["hair"], IS["face_neck"], IS["upper_lip"], IS["lower_lip"]]).astype(np.float32)
    keep_head = cv2.GaussianBlur(cv2.resize(keep_head, master.shape[1::-1], interpolation=cv2.INTER_LINEAR), (0, 0), max(1.0, .8 * k))
    head_only = (255 - (255 - lit.astype(np.float32)) * keep_head[..., None].clip(0, 1) + .5).astype(np.uint8)
    part = Image.fromarray(head_only).crop([round(v * k) for v in box])
    part.resize((round(part.width * BASE / max(part.size)), round(part.height * BASE / max(part.size))), Image.LANCZOS).save(with_hair)
    rows = [", ".join(turned(f.id) for f in F[i:i + 3]) for i in (0, 3, 6)]
    return [Order("hair", "hair", 0, 0, seed, HAIR.format(row1=rows[0], row2=rows[1], row3=rows[2]), [
        {"label": "layout", "path": clay["layout"], "why": "clay heads in her proportions, with one flat shape for the hair, as wide and as long as in her picture"},
        {"label": "her hair", "path": str(with_hair), "why": "her head with all her hair, cut out of the locked picture, on white"}], settings, F)]


# ---- 3: hands and feet

HAND = (("palm", "palm"), ("back", "back of the hand"), ("thumb", "side of the thumb"), ("little", "side of the little finger"))
FOOT = (("above", "from above"), ("sole", "sole"), ("inner", "inner side"), ("outer", "outer side"), ("front", "from the front"))


def limb_fields(c: C.Clay) -> list[Field]:
    """Four rows on 2048 x 2560: left hand, right hand, left foot, right foot. Fingers point up; feet stand, seen from above the toes point down.
    The sides are not seen quite from the side: there the outer side of one foot has the outline of the inner side of the other, as the two sides of a hand have, and four of seven pictures had one in
    place of the other. Turned a little, toes, nails and palm say which it is."""
    out = []
    for row, side in enumerate(("left", "right")):
        along, across, palm = C.hand_axes(c, side)
        on = np.isin(c.part, [IS[f"{side}_hand"]])
        s = 2.75
        for k, (id_, label) in enumerate(HAND):
            to = {"palm": palm, "back": -palm, "thumb": across - .5 * palm, "little": -across + .5 * palm}[id_]
            to = to / np.linalg.norm(to)
            cam = C.looking(to, along)
            right, up, _ = C.axes(*cam)
            x, y = c.v[on] @ right, c.v[on] @ up
            mid = right * (x.min() + x.max()) / 2 + up * (y.max() + y.min() - .035) / 2 + to * float((c.v[on] @ to).mean())
            out.append(Field(f"{side}_hand_{id_}", f"{side} hand, {label}", "hand", 512 * k + 6, 700 * row + 6, 500, 688, 1 / s, *cam, 512 * k + 256, 700 * row + 350, tuple(mid.tolist()),
                             (f"{side}_hand", f"{side}_lower_arm")))
    wide = {"above": 300, "sole": 300, "inner": 556, "outer": 556, "front": 336}
    for row, side in enumerate(("left", "right")):
        ahead, out_ = C.foot_axes(c, side)
        high = np.array([0, 1.0, 0])
        on = np.isin(c.part, [IS[f"{side}_foot"]])
        low = float(c.v[on, 1].min())
        x0, s = 0, 2.0
        for id_, label in FOOT:
            to, up = {"above": (high + .5 * ahead, high - ahead), "sole": (-high, ahead), "inner": (-out_ + .5 * ahead + .25 * high, high), "outer": (out_ + .5 * ahead + .35 * high, high), "front": (ahead, high)}[id_]
            cam = C.looking(to, up)
            right, up, _ = C.axes(*cam)
            x, y = c.v[on] @ right, c.v[on] @ up
            to = to / np.linalg.norm(to)
            mid = right * (x.min() + x.max()) / 2 + (up * (y.min() + .5 * 568 / s / 1000 - .012) if id_ in ("above", "inner", "outer") else up * (y.min() + y.max()) / 2 if id_ == "sole" else high * (low + .135)) + to * float((c.v[on] @ to).mean())
            out.append(Field(f"{side}_foot_{id_}", f"{side} foot, {label}", "foot", x0 + 6, 1400 + 580 * row + 6, wide[id_] - 12, 568, 1 / s, *cam, x0 + wide[id_] / 2, 1400 + 580 * row + 290, tuple(mid.tolist()),
                             (f"{side}_foot",) if id_ == "sole" else (f"{side}_foot", f"{side}_lower_leg")))
            x0 += wide[id_]
    return out


LIMBS = ("<Picture 1> is a sheet of clay hands and feet that shows the places, the sizes, the directions and the light. <Picture 2> shows the hands and the feet of <Subject 1>, <Picture 3> is <Subject 1>.\n"
         "The target image is the same sheet with studio photographs of the hands and feet of <Subject 1> in place of the clay ones, all taken at the same moment, in the light of <Picture 1>. "
         "In the first row, from left to right, her left hand is seen from the palm, from its back, from the side of the thumb, from the side of the little finger; in the second row her right hand is seen from the palm, from its back, from the side of the thumb, from the side of the little finger. "
         "From the side of the thumb, the thumb is nearest and shows its nail, and the back of the hand is seen beside it; from the side of the little finger, the little finger is nearest, and the palm and the soft inside of the thumb are seen behind it, without the nail of the thumb. "
         "In the third row her left foot is seen from above, its sole, its inner side, its outer side, from the front; in the fourth row her right foot is seen from above, its sole, its inner side, its outer side, from the front. "
         "The inner side has the big toe nearest and the hollow of the arch; the outer side has the little toe nearest, the other toes in a row behind it up to the big toe, and lies flat on the ground. Plain white background.")


def limb_orders(size: str, seed: int, inputs: dict, folder: Path) -> list[Order]:
    c = C.clay(inputs.get("figure"), inputs.get("frame"))
    F = limb_fields(c)
    whole, _ = her(inputs, folder)
    clay = {**keep(layout(c, F, BASE, 2560), folder, "hands_feet"), "figure": inputs.get("figure"), "frame": inputs.get("frame")}
    _, parts, _ = her_read(folder)
    im = Image.open(whole)
    k = im.height / parts.shape[0]
    strip, x0 = Image.new("RGB", (2048, 1024), (255, 255, 255)), 0
    for n, w in (("right_hand", 512), ("left_hand", 512), ("feet", 1024)):  # as they stand in her picture
        y, x = np.nonzero(np.isin(parts, [IS["left_foot"], IS["right_foot"]]) if n == "feet" else parts == IS[n])
        side = max(np.ptp(x) * 1024 / w, np.ptp(y)) * 1.12 * k
        cx, cy = (x.min() + x.max()) / 2 * k, (y.min() + y.max()) / 2 * k
        box = [round(v) for v in (cx - side * w / 1024 / 2, cy - side / 2, cx + side * w / 1024 / 2, cy + side / 2)]
        part = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), im.getpixel((min(max(box[0], 0), im.width - 1), im.height - 1)))
        part.paste(im.crop((max(box[0], 0), max(box[1], 0), min(box[2], im.width), min(box[3], im.height))), (max(-box[0], 0), max(-box[1], 0)))
        strip.paste(part.resize((w, 1024), Image.LANCZOS), (x0, 0))
        x0 += w
    strip.save(folder / "her_limbs.png")
    return [Order("hands_feet", "hands_feet", 0, 0, seed, LIMBS, [
        {"label": "layout", "path": clay["layout"], "why": "clay hands and feet in her proportions: which one stands where, and from which side"},
        {"label": "her hands and feet", "path": str(folder / "her_limbs.png"), "why": "her hands and feet, cut out of the locked picture"},
        {"label": "her", "path": str(whole), "why": "the locked picture: whose skin it is"}], {**LCM, "clay": clay}, F)]


GROWN = {"head": ("front", "front_left", "front_right", "left", "right", "below"), "body": tuple(i for i, _, _ in ROUND)}  # what sheet 6 draws once more; the rest is scalp
SHEETS: dict[str, Sheet] = {
    "body": Sheet("body", "Body and head", "The whole figure from eight sides and the head from ten, bare and without hair. Shape and skin are read from it.", [],
                  [f"body_{i}" for i, _, _ in ROUND] + [f"head_{i}" for i, _, _ in ROUND] + ["head_above", "head_below"], False, {"draft": (1664, 2496), "final": (6400, 9600)},
                  {"bare": ("body",), "direction": True, "person": {"head_front": .50, "head_front_left": .30, "head_front_right": .30}, "bald": True, "skin": True,
                   "lamp": True, "height": True, "build": "body_front", "tone": "body_front"}),
    # holds: the two portraits stand in the sheet and the other seven are drawn around them (2 January 2027; tried on the made-up card only). With holds=False all nine are drawn, as before.
    "hair": Sheet("hair", "Head with hair", "The hair from eight sides and from above.", ["body"],
                  [f"hair_{i}" for i, _, _ in ROUND] + ["hair_above"], False, {"draft": (1792, 2048), "final": (6272, 7168)},
                  {"direction": True, "person": {"hair_front": .75, "hair_front_left": .50, "hair_front_right": .50}, "shape": {"hair_front": "head_front"}, "hairy": .15, "skin": True, "lamp": True, "limits": {"place": .75, "mouth": 25.0, "skin": 18.0, "lamp": 9.0, "turned": 16.0}}, holds=True),  # ten heads from above that were all right read 12 to 14 off; locks lie as they like, and shade the face; the groom is made from the hair alone
    "hands_feet": Sheet("hands_feet", "Hands and feet", "Each hand from four sides and each foot from five.", ["body"],
                        [f"{s}_hand_{i}" for s in ("left", "right") for i, _ in HAND] + [f"{s}_foot_{i}" for s in ("left", "right") for i, _ in FOOT], False, {"draft": (1792, 2240), "final": (6144, 7680)},
                        {"direction": True, "limits": {"direction": .32}}),  # which foot it is can be read less surely than which leg: .35 to 1 where it is right, 0 to .30 where not
    "face": Sheet("face", "Eyes, teeth, mouth, ears", "Eyes open and shut, teeth, open mouth and both ears, from several sides.", ["body"],
                  ["eyes_open", "eyes_shut", "eyes_open_left", "eyes_shut_left", "teeth", "teeth_left", "teeth_right", "mouth_open", "mouth_open_left", "mouth_open_right", "ear_left", "ear_left_back", "ear_right", "ear_right_back"],
                  False, {"draft": (2048, 1664), "final": (7168, 5824)}, {"moves": True, "limits": {"place": .80}}),
    "expressions": Sheet("expressions", "Expressions", "The calm face and eleven feelings, from the front.", ["body"],
                         [f"feel_{i}" for i in ("neutral", "smile_soft", "smile_teeth", "laugh", "surprise", "sad", "worry", "anger", "disgust", "doubt", "smirk", "pucker")],
                         False, {"draft": (2048, 2048), "final": (6912, 6912)}, {"moves": True, "limits": {"place": .80}}),
    "skin": Sheet("skin", "Skin close up", "The accepted views of head and body once more, much larger, drawn on from the description. Pores, freckles and fine lines come from here.", ["body"],
                  [f"{g}_{i}" for g, ids in GROWN.items() for i in ids], True, {"draft": (3840, 4352), "final": (6912, 8704)}, {},
                  {"draft": [(3840, 4352)], "final": [(6912, 8704)] * len(GROWN["head"]) + [(3520, 6720)] * len(GROWN["body"])}, .45),  # three steps of six, and no reference to look at
    "hair_close": Sheet("hair_close", "Hair close up", "The hair from four sides, large enough to follow single strands.", ["hair"],
                        [f"hair_close_{i}" for i in ("front", "left", "back", "right")], True, {"draft": (2048, 2048), "final": (4096, 4096)}, {"same": True, "limits": {"place": .93}}),
}
MAKERS = {"body": body_orders, "hair": hair_orders, "hands_feet": limb_orders}


def orders(sheet_id: str, size: str, seed: int, inputs: dict, folder) -> list[Order]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w, h = SHEETS[sheet_id].sizes[size]
    from . import closeups, grow
    out = (MAKERS.get(sheet_id) or getattr(closeups if sheet_id != "skin" else grow, f"{sheet_id}_orders"))(size, seed, inputs, folder)
    for o in out:
        if o.width:  # it has a size of its own, and its fields stand in pixels of the picture already
            o.fields = [f.times(1) for f in o.fields]
            o.prompt = spoken(o.prompt, inputs.get("frame"))
            continue
        o.width, o.height = w, h
        wide = Image.open(o.references[0]["path"]).width  # the fields stand in pixels of the layout until here
        o.fields = [f.times(w / wide) for f in o.fields]
        o.prompt = spoken(o.prompt, inputs.get("frame"))
        for a in (*o.fields, *o.references):
            a.update({k: spoken(a[k], inputs.get("frame")) for k in ("label", "why") if k in a and a[k] not in ("her", "her head", "her profile", "her hair", "her hair from behind", "her hands and feet")})
    return out


def cut(order, picture, folder) -> dict[str, str]:
    """Every field as its own picture."""
    from .checks import load, plain
    o, rgb, folder = plain(order), load(picture), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in o["fields"]:
        p = folder / f"{o['name']}_{f['id']}.png" if not f["id"].startswith(o["name"]) else folder / f"{f['id']}.png"
        Image.fromarray(rgb[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"]]).save(p, compress_level=3)
        out[f["id"]] = str(p)
    return out
