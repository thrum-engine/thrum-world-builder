"""The two portraits of the casting sheet, held in the sheet with the hair.

A photograph that is drawn again from a reference is another photograph: the same person with other locks. The hair in 3D is built from the portraits and from this sheet together, and there
every lock that differs costs likeness. Two of the nine places show what the portraits show, the head from the front and from the side of the profile. So nothing is drawn there: the portraits are laid
into the empty sheet, as large as the sheet is and with the face where the clay has it, and the card draws the other seven around them in the same pass.

    lay(...)        before: reads the portraits, finds their places and writes the files below. `Unread` says why it cannot; then all nine are drawn, as before
    write(...)      the part of it that needs no reading: `<sheet>_held.png`, the sheet with nothing on it but the portraits; `_held_mask.png`, what the card draws (white) and holds (black);
                    `_held_soft.png`, what is laid back in
    put_back(...)   after: the held part once more from the portraits themselves, because the card's own copy of them has been through its encoder and has lost the finest hairs
    there(...), alike(...)   the checks: whether the portraits are still in the sheet, and whether the heads drawn around them have the same hair

What is held is the head with its hair, no shoulders: on the sheet everybody wears a grey T-shirt, on the portraits nobody does. The held part ends above the collar, and where hair lies on the
shoulders it ends inside the hair, so that the card draws the ends of the locks on the cloth itself and no bare skin comes along.

The card reads the mask in squares of 16 x 16 pixels, one for each of its latents. So the held part has two rims: the outer one, `RIM` pixels inside everything that may be held, is the card's; the
inner one, two squares further in, is where the portrait itself begins. Between the two lies the card's copy of the portrait, so that nothing is ever laid against something that was drawn anew.
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ...receipts import atomic_write_bytes
from .hair import SHIRT, ramp
from .parts import IS

Image.MAX_IMAGE_PIXELS = None
SQUARE = 16  # pixels of the picture to one of the card's latents
RIM, INNER, SOFT = 8, 32, 16  # pixels: from the border of what may be held to what the card holds, to where the portrait begins, and over how many pixels it comes in
AIR, COLLAR = 6.0, 6.0  # millimetres of paper that stay around the hair, for the hairs that fly; and of the neck that are left to the card above the shirt of the clay
CHIN = 20.0  # millimetres below the lips: above it there is nothing but head and hair, whatever a reader says
THROAT = 30.0  # millimetres: a throat that lies so far before the collar of the clay ends at the same height
BEYOND = 64  # pixels over which a portrait goes on as its edge is, where the edge cuts somebody off: the card's encoder looks around what it holds
HEAD = [IS[n] for n in ("hair", "face_neck", "upper_lip", "lower_lip", "upper_teeth", "lower_teeth", "tongue", "eyeglass")]
LIGHT, MOST = 20.0, .06  # millimetres over which the light is compared, and how much lighter or darker the portrait is made at most
NOTE = "thrum_held"  # where the picture itself says that the portraits are back in it, and how far the card's copies of them were off
# Set on thirteen sheets of one head with the portraits laid in (2 January 2027). A copy of a portrait that lost its detail, or is 5 % darker, is up to 3.3 off, a portrait drawn anew 6.7 to 11.6.
# On the eleven where the hair came out right its colour was up to 5.1 off, its locks at least .64 as strong, its ends up to 8 mm apart and the outlines at least .94 alike. Twice it came back flat
# and brown as the clay from behind: 7.5 to 9 off, and 0 to .39 as strong.
LIMITS = {"held": 5.0, "hue": 6.5, "locks": .50, "ends": 25.0, "outline": .88}


class Unread(RuntimeError):
    """Why the portraits cannot be held."""


@dataclass
class Photo:
    """A portrait and its place in the sheet: the point `at` of it, in its own pixels, lies at `to`, in pixels of the sheet."""
    rgb: np.ndarray
    parts: np.ndarray  # the classes of parts.py, at any size
    mm: float  # millimetres a pixel
    at: tuple[float, float]
    to: tuple[float, float]
    lips: float  # the height of the mouth, in its own pixels


# ---- before the sheet is drawn

def lay(inputs: dict, tall: float, fields: list[dict], clay_face: np.ndarray, clay: dict[str, np.ndarray], size: tuple[int, int], folder: Path, name: str = "hair") -> dict:
    """Both portraits in their places. `tall`: the height of the clay in millimetres; `clay_face`: the points of its face, in millimetres to the right of and below the middle of the head;
    `clay`: its parts and its shirt (`fabric`) in the whole sheet without the hair, at any size; `fields` stand in pixels of the sheet. What comes back goes into the order as `held`."""
    from . import checks as K, identity
    from .sheets import SHEETS
    cast = {"front": inputs["master"], **(inputs.get("cast") or {})}
    gone = [said for n, said in (("head", "portrait from the front"), ("profile", "portrait in profile")) if not (cast.get(n) and Path(cast[n]).is_file())]
    if gone:
        raise Unread(f"there is no {' and no '.join(gone)}")
    rgb = {n: K.load(cast[n]) for n in ("head", "profile")}
    face = K.face(rgb["head"])
    if face is None:
        raise Unread("no face can be read in the portrait from the front")
    turn, most = max(abs(face["yaw"]), abs(face["pitch"])), SHEETS["hair"].checks["limits"]["turned"]
    if turn > most:
        raise Unread(f"the head in the portrait from the front is turned by {turn:.0f} degrees, and the sheet allows {most:.0f}")
    if K.face(K.head_of(K.load(cast["front"]))) is None:
        raise Unread("no face can be read on the whole figure, which says how large the portraits are")
    known = identity.facts(tuple(sorted(cast.items())), tall)
    if not known["head"]["at"] or not known["profile"]["at"]:
        raise Unread("no mouth can be read in one of the portraits")
    if not known["profile"]["measured"]:
        raise Unread("how large the portrait in profile is drawn cannot be read")
    parts = {}
    for n, im in rgb.items():
        k = min(1.0, 1600 / max(im.shape[:2]))
        parts[n] = K.reader().read(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    by_id = {f["id"]: f for f in fields}
    front, side = by_id["hair_front"], by_id[f"hair_{facing(parts['profile'])}"]
    # From the front every point of the face says where it belongs; in profile only the mouth does.
    there = clay_face / front["mm_per_px"] + [front["cx"], front["cy"]]
    here, scale = face["points"][:len(there)], known["head"]["mm"] / front["mm_per_px"]
    apart = np.linalg.norm((here - here.mean(0)) * scale - (there - there.mean(0)), axis=1) * front["mm_per_px"]
    if np.median(apart) > 9:
        raise Unread("the face in the portrait does not lie like the face of the clay")
    k = size[0] / clay["parts"].shape[1]
    y, x = np.nonzero(np.isin(clay["parts"][tuple(slice(round(side[a] / k), round((side[a] + side[b]) / k)) for a, b in (("y", "h"), ("x", "w")))], K.LIPS))
    mouth = ((x.mean() + .5) * k + side["x"], (y.mean() + .5) * k + side["y"])
    return write({front["id"]: Photo(rgb["head"], parts["head"], known["head"]["mm"], tuple(here.mean(0)), tuple(there.mean(0)), known["head"]["at"][1]),
                  side["id"]: Photo(rgb["profile"], parts["profile"], known["profile"]["mm"], known["profile"]["at"], mouth, known["profile"]["at"][1])}, fields, clay["fabric"], size, folder, name)


def facing(parts: np.ndarray) -> str:
    """The side a profile shows, as the views of a sheet are named: a face that looks to the left edge of the picture is seen from the left."""
    _, x = np.nonzero(np.isin(parts, [IS["hair"], IS["face_neck"]]))
    _, mouth = np.nonzero(np.isin(parts, [IS["upper_lip"], IS["lower_lip"]]))
    across = (mouth.mean() - x.min()) / max(np.ptp(x), 1) if len(x) and len(mouth) else .5
    if .3 < across < .7:
        raise Unread("the lower portrait is not in profile")
    return "left" if across < .5 else "right"


def place(f: dict) -> tuple[slice, slice]:
    return tuple(slice(int(f[a]), int(f[a]) + int(f[b])) for a, b in (("y", "h"), ("x", "w")))


def write(photos: dict[str, Photo], fields: list[dict], shirt: np.ndarray, size: tuple[int, int], folder: Path, name: str = "hair") -> dict:
    """`photos`: for every field that is held, its portrait. `shirt`: where the clay wears its T-shirt, in the whole sheet, at any size."""
    w, h = size
    picture, soft, held, places = np.full((h, w, 3), 255, np.uint8), np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32), {}
    k = shirt.shape[1] / w
    for f in fields:
        if f["id"] not in photos:
            continue
        p, at = photos[f["id"]], place(f)
        cloth = cv2.warpAffine(shirt.astype(np.float32), np.float32([[k, 0, (f["x"] + .5) * k - .5], [0, k, (f["y"] + .5) * k - .5]]), (int(f["w"]), int(f["h"])), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .5
        picture[at], deep, head = placed(p, f, cloth)
        held[at], soft[at] = deep > RIM, (255 * ramp(INNER, INNER + SOFT, deep) + .5).astype(np.uint8)
        share = float((deep > RIM)[head].mean()) if head.any() else 0.0
        if share < .2:
            raise Unread(f"hardly anything of the portrait can be held in the place “{f['label']}”")
        places[f["id"]] = {"mm_per_px": round(p.mm, 5), "at": [round(float(v), 1) for v in p.at], "to": [round(float(v), 1) for v in p.to], "share": round(share, 2)}
    out = {"picture": folder / f"{name}_held.png", "mask": folder / f"{name}_held_mask.png", "soft": folder / f"{name}_held_soft.png"}
    Image.fromarray(picture).save(out["picture"], compress_level=3)
    drawn = 1 - cv2.resize(held, (w // SQUARE, h // SQUARE), interpolation=cv2.INTER_AREA)
    Image.fromarray(np.repeat((255 * drawn + .5).astype(np.uint8)[..., None], 3, 2)).save(out["mask"])  # in three colours: the card reads a grey file through another conversion
    Image.fromarray(soft).save(out["soft"], compress_level=3)
    return {**{k: str(p) for k, p in out.items()}, "places": places}


def placed(p: Photo, f: dict, cloth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One field with a portrait in it: the picture, how many pixels deep every one of its pixels lies inside what may be held, and where head and hair are. `cloth`: the shirt of the clay there."""
    w, h, mm = int(f["w"]), int(f["h"]), f["mm_per_px"]
    k = p.mm / mm  # pixels of the sheet to one of the portrait
    tall, wide = p.rgb.shape[:2]
    s = p.parts.shape[1] / wide  # pixels of the classes to one of the portrait
    low = np.arange(len(p.parts))[:, None] / s > p.lips + CHIN / p.mm
    skin = np.isin(p.parts, HEAD) & (p.parts != IS["hair"])
    body = (p.parts > 0) & ~np.isin(p.parts, HEAD) & low
    lock = (p.parts > 0) & ~skin & ~body
    small = cv2.resize(p.rgb, p.parts.shape[1::-1], interpolation=cv2.INTER_AREA)
    paper = np.float32(np.median(small[p.parts == 0], 0) if (p.parts == 0).any() else (255, 255, 255))

    left, top = p.to[0] - f["x"] - k * p.at[0], p.to[1] - f["y"] - k * p.at[1]  # where the portrait begins in the field
    more = math.ceil(BEYOND / k)
    x0, y0, x1, y1 = max(0, math.ceil(left - k * more)), max(0, math.ceil(top - k * more)), min(w, math.floor(left + k * (wide + more))), min(h, math.floor(top + k * (tall + more)))
    rgb = np.tile(paper, (h, w, 1))
    larger = Image.fromarray(cv2.copyMakeBorder(p.rgb, more, more, more, more, cv2.BORDER_REPLICATE))
    rgb[y0:y1, x0:x1] = np.asarray(larger.resize((x1 - x0, y1 - y0), Image.LANCZOS, box=tuple((v - o) / k + more for v, o in ((x0, left), (y0, top), (x1, left), (y1, top)))))
    to = np.float32([[s / k, 0, (.5 - left) / k * s - .5], [0, s / k, (.5 - top) / k * s - .5]])
    look = lambda m, edge=cv2.BORDER_REPLICATE: cv2.warpAffine(m.astype(np.float32), to, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=edge) > .5
    reached = np.zeros((h, w), bool)
    reached[y0:y1, x0:x1] = True
    lock, skin, body, inside = look(lock) & reached, look(skin) & reached, look(body) & reached, look(np.ones(p.parts.shape), cv2.BORDER_CONSTANT)

    soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    empty = soft(~(lock | skin | body)) * np.clip(1.125 - np.abs(rgb - paper).max(2) / 48, 0, 1)
    rgb += (255 - paper) * empty[..., None]  # the paper of a sheet is white, that of a portrait may be a light grey
    rgb += (np.float32(SHIRT) - rgb) * soft((cloth & ~lock) | body)[..., None]
    near = cv2.dilate(cloth.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(COLLAR / mm)) + 1,) * 2))
    if f["yaw"]:
        ahead = np.ones((1, round(THROAT / mm)), np.uint8)
        near = cv2.dilate(near, ahead, anchor=(0 if f["yaw"] > 0 else ahead.shape[1] - 1, 0))
    known = np.arange(h)[:, None] < top + k * tall  # below the lower edge of the portrait the hair may go on to any side; beyond the others there is only paper
    head = (lock | (skin & (near == 0))) & inside
    air = ~(lock | skin | body) & (near == 0) & known & (cv2.distanceTransform((~head).astype(np.uint8), cv2.DIST_L2, 5) < INNER + SOFT + AIR / mm)
    deep = cv2.distanceTransform(cv2.copyMakeBorder((head | air).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return (rgb.clip(0, 255) + .5).astype(np.uint8), deep, head


# ---- after the sheet is drawn

def put_back(order: dict, picture: Path) -> dict:
    """The portraits once more over the card's copies of them, in the light the card gave the sheet. Says how far every copy was off. Where one is no copy at all, because the card drew over it, nothing
    is laid on it and the check refuses the sheet. The picture itself notes that this was done, so it may be asked for twice."""
    from .checks import load
    said = order["settings"]["held"]
    with Image.open(picture) as im:
        if done := im.info.get(NOTE):
            return json.loads(done)
        rgb, told = np.array(im.convert("RGB")), {k: v for k, v in im.info.items() if isinstance(v, str)}
    own, soft = load(said["picture"]), np.asarray(Image.open(said["soft"]))
    if own.shape != rgb.shape:
        raise RuntimeError(f"The portraits are laid out for {own.shape[1]} x {own.shape[0]} pixels, the sheet has {rgb.shape[1]} x {rgb.shape[0]}.")
    off = {}
    for f in order["fields"]:
        if f["id"] not in said["places"]:
            continue
        at, mm = place(f), f["mm_per_px"]
        v = copied(rgb[at], own[at], soft[at], mm)
        off[f["id"]] = round(v, 2)
        if v <= LIMITS["held"]:
            drawn, mine, much = rgb[at].astype(np.float32), own[at].astype(np.float32), soft[at].astype(np.float32)[..., None] / 255
            rgb[at] = (drawn + (mine * light(drawn, mine, much, mm) - drawn) * much + .5).clip(0, 255).astype(np.uint8)
    text, out = PngInfo(), io.BytesIO()
    for k, v in {**told, NOTE: json.dumps({"off": off})}.items():
        text.add_text(k, v)
    Image.fromarray(rgb).save(out, "PNG", pnginfo=text, compress_level=3)
    atomic_write_bytes(Path(picture), out.getvalue())
    return {"off": off}


def copied(drawn: np.ndarray, own: np.ndarray, soft: np.ndarray, mm: float) -> float:
    """How far the card's copy of a portrait is from it, in colour, where the portrait will lie: the mean over pieces of two millimetres, since single hairs come through no encoder."""
    k = min(1.0, mm / 2)
    small = lambda a: cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lab = lambda a: cv2.cvtColor(small(a).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    on = small(soft) > 127
    return float(np.linalg.norm(lab(drawn) - lab(own), axis=2)[on].mean()) if on.any() else 0.0


def light(drawn: np.ndarray, own: np.ndarray, much: np.ndarray, mm: float) -> np.ndarray:
    """How much lighter or darker the card's copy is, in each colour, over some centimetres. Exactly one where the two agree."""
    k = min(1.0, mm / 2)
    broad = lambda a: cv2.GaussianBlur(cv2.resize(a * much, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), LIGHT / mm * k) + .05
    return cv2.resize((broad(drawn) / broad(own)).clip(1 - MOST, 1 + MOST), drawn.shape[1::-1], interpolation=cv2.INTER_LINEAR)


# ---- is it a good sheet?

def there(order: dict, picture: Path, say: Callable) -> None:
    """Are the portraits still in the sheet?"""
    with Image.open(picture) as im:
        off = json.loads(im.info.get(NOTE) or "{}").get("off", {})
    for f in order["fields"]:
        if f["id"] in order["settings"]["held"]["places"]:
            v = off.get(f["id"])
            say("held", "The portrait is still there", f["id"], v, LIMITS["held"], v is not None and v <= LIMITS["held"],
                f"{f['label']}: " + ("the portrait was not laid back in." if v is None else f"what the card gave back was {v:.1f} off in colour from the portrait that lies there. Drawn anew it is 7 to 12 off."))


def alike(order: dict, looks: list, say: Callable) -> None:
    """Has every head that was drawn around the portraits their hair: its colour, its locks, its length and its outline? `looks`: the fields as checks.py has read them."""
    from . import identity
    kept = [l for l in looks if l.id in order["settings"]["held"]["places"]]
    hair, core = {l.id: l.parts == IS["hair"] for l in looks}, {}
    for l in looks:
        m = cv2.erode(hair[l.id].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if m.sum() * l.mm ** 2 > 1000:  # ten square centimetres; of less there is mostly a rim
            k = l.f["mm_per_px"] / .8
            small = cv2.resize(l.native, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            core[l.id] = np.median(l.lab[m], 0), identity.locks(small, cv2.resize(hair[l.id].astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0)
    own = [core[l.id] for l in kept if l.id in core]
    for l in looks:
        if l in kept or abs(l.f["pitch"]) > 20:  # from above hair is lighter, and no portrait shows it
            continue
        name = l.f["label"]
        if own and l.id in core:
            v = float(np.linalg.norm(core[l.id][0] - np.mean([c for c, _ in own], 0)))
            say("hue", "The hair colour of the portraits", l.id, v, LIMITS["hue"], v <= LIMITS["hue"], f"{name}: the colour of the hair is {v:.1f} off from the two portraits.")
            if (strong := np.mean([s for _, s in own])) > 1.5:  # less is smooth or short hair, without locks that could be compared
                v = float(core[l.id][1] / strong)
                say("locks", "The locks of the portraits", l.id, v, LIMITS["locks"], v >= LIMITS["locks"], f"{name}: the locks stand out {100 * v:.0f} % as strongly as on the two portraits. Flat hair has less than 50.")
        side = next((q for q in kept if abs(q.f["yaw"]) == 90), None)
        if side and l.f["yaw"] in (180, -side.f["yaw"]) and None not in (ends := (end(l, hair[l.id]), end(side, hair[side.id]))):
            v = ends[0] - ends[1]
            say("ends", "Hair as long as on the portraits", l.id, abs(v), LIMITS["ends"], abs(v) <= LIMITS["ends"], f"{name}: behind the head the hair ends {abs(v):.0f} mm {'lower' if v > 0 else 'higher'} than beside the portrait in profile.")
        across = next((q for q in kept if abs(q.f["yaw"] - l.f["yaw"]) == 180), None)
        if across:
            v = outline(l, across)
            say("outline", "The outline of the portraits", l.id, v, LIMITS["outline"], v >= LIMITS["outline"], f"{name}: {100 * v:.0f} % of the outline is that of the portrait from the opposite side, mirrored.")


def _middle(l) -> tuple[float, float]:
    """The middle of the head in a field, in pixels of its small picture."""
    k = l.f["mm_per_px"] / l.mm
    return (l.f["cx"] - l.f["x"]) * k, (l.f["cy"] - l.f["y"]) * k


def end(l, hair: np.ndarray) -> float | None:
    """How far below the middle of the head the hair behind it ends, in millimetres. Only the hair behind it: a beard ends elsewhere, and so do the locks that fall forward."""
    cx, cy = _middle(l)
    x = (np.arange(hair.shape[1]) + .5 - cx) * l.mm
    rows = np.flatnonzero(hair[:, x * np.sign(l.f["yaw"]) > 15 if abs(l.f["yaw"]) == 90 else abs(x) < 80].sum(1) * l.mm > 10)
    return float((rows.max() + .5 - cy) * l.mm) if len(rows) else None


def outline(a, b, low: float = 90.0, far: float = 12.0) -> float:
    """How much of two outlines is the same, where `b` is seen from the side opposite to `a`: head and hair down to `low` millimetres below the middle of the head, shifted by up to `far` to fit best."""
    from .checks import overlap
    n, reach = round(420 / a.mm), round(far / a.mm)

    def put(l, s: int, dx: int = 0, dy: int = 0) -> np.ndarray:
        cx, cy = _middle(l)
        return cv2.warpAffine(l.on.astype(np.uint8), np.float32([[s, 0, n / 2 - s * cx + dx], [0, 1, n / 2 - cy + dy]]), (n, round(n / 2 + low / l.mm))) > 0
    here = put(a, 1)
    return max(overlap(here, put(b, -1, dx, dy)) for dy in range(-reach, reach + 1, 3) for dx in range(-reach, reach + 1, 3))
