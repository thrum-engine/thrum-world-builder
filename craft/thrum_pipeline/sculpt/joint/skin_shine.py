"""How strongly somebody's skin shines, read from their own pictures with the page itself.

    python -m thrum_pipeline.sculpt.joint.skin_shine <id> [--check]

Published measurements say how much light an average face throws back from its surface, place by place, and skin_sheets.py begins with that. A person can shine twice as much. Their pictures show it, but
only together with the light: a sheen lies where the lamp mirrors, is white, and moves when the head turns, and the colour of the skin does none of that. So this comes after the lamps (skin_light_page.py)
and after the skin has its own colour (white.py). The page then draws the person through the camera of every picture and in its light with more and more shine, and what is counted is how far
light and colour still lie apart from place to place. Taken is the least shine that explains the pictures as well as the best does: skin that shines too much looks oily in any other light.

It goes into `shine` of the person's skin.json, for face and body alike. In even light a picture hardly shows how sharp a mirror the skin is, so that stays as measured on others.

Then place by place. What the lamp mirrors is white and what comes out of the skin has the skin's colour, so between two colours of a picture every error of the lamp and every shade falls out, and only
two things are left: a fault in the colour of the skin, which is the same in all pictures, and light off its surface, which each picture has somewhere else. All portraits together tell the two apart.
It goes into the fourth colour of face.webp (the second of face_gloss.webp in older skins), where a forehead and cheekbones shine and a jaw does not. Lips have one number for themselves, and
so have the upper lids: they are the first to look like porcelain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .settle_face import WEB, Face, replaced
from .skin_light_page import Places
from .skin_tone import undone
from .skin_page_colour import LOBES, MM, N, onto_layout

SHARES = np.array([0.42, 0.30, 0.11, 0.07])  # SHINE in web/lab/skin/shader.js
TRIED = (0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)  # times the usual
ALIKE = 0.02  # so much further off is still as good
WIDE = 7.0  # millimetres of skin over which neighbours are asked together
STILL = 2.5e-5  # how much the light off the surface has to change across a place for its pictures to say anything: below that it keeps what it has
PART = 0.7  # of the way from the usual to what the portraits ask for: all of it is right beside them and looks like oil in even daylight
# All shine of skin and lips so many times as strong as it is; lips wear a film that the four parts (LOBES) know nothing of.
GLOSS = """k=>{const f=[...beside.features.list.values()].find(f=>f.topic==='skin'),u=(f.uniforms??f.api?.uniforms??f.made?.uniforms??Object.values(f).find(v=>v?.uniforms?.skinOwn)?.uniforms).skinDial.value;
  window.gloss0??=u.w;u.w=window.gloss0*k}"""
LIPS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185), (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
LIDS = ((130, 247, 30, 29, 27, 28, 56, 190, 243), (33, 246, 161, 160, 159, 158, 157, 173, 133)), ((359, 467, 260, 259, 257, 258, 286, 414, 463), (263, 466, 388, 387, 386, 385, 384, 398, 362))  # crease and lashes
RANGE = (0.45, 2.0)  # how much less and more than the usual a place may shine: no skin is without, and the second is what the file can hold


def off(photo: np.ndarray, ours: np.ndarray, skin: np.ndarray, mm: float) -> float:
    """How far apart two pictures of one face are from place to place, in Lab, once the one difference they have everywhere is taken out."""
    lab = lambda im: cv2.GaussianBlur(cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), 2.0 / mm)
    d = (lab(photo) - lab(ours))[skin]
    return float(np.sqrt(((d - d.mean(0)) ** 2).sum(1).mean()))


def least(tried: np.ndarray, far: np.ndarray, alike: float = ALIKE) -> float:
    """The least shine that is as good as the best, between those that were tried."""
    x = np.linspace(tried[0], tried[-1], 400)
    y = np.interp(x, tried, far)
    return float(x[np.flatnonzero(y <= y.min() * (1 + alike))[0]])


def lips(ours: np.ndarray, places: Places, finder) -> np.ndarray:
    """Where the lips are, without their edges."""
    from . import finished

    q, out = finished.points(ours, finder), []
    for line in LIPS:
        m = np.zeros(ours.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.rint(q[list(line)]).astype(np.int32)], 1)
        out.append(m)
    k = np.ones((round(places.size / 118 * 1.6) | 1,) * 2, np.uint8)
    return (cv2.erode(out[0], k) > 0) & (cv2.dilate(out[1], k) == 0)


def lids(ours: np.ndarray, places: Places, finder) -> np.ndarray:
    """The upper lids between crease and lashes."""
    from . import finished

    q, out = finished.points(ours, finder), np.zeros(ours.shape[:2], bool)
    k = lambda mm: np.ones((round(2 * places.size / 118 * mm) | 1,) * 2, np.uint8)
    for crease, lash in LIDS:
        lid, edge = np.zeros(out.shape, np.uint8), np.zeros(out.shape, np.uint8)
        cv2.fillPoly(lid, [np.rint(np.vstack([q[list(crease)], q[list(lash)][::-1]])).astype(np.int32)], 1)
        cv2.polylines(edge, [np.rint(q[list(lash)]).astype(np.int32)], False, 1)
        out |= (cv2.erode(lid, k(0.3)) > 0) & (cv2.dilate(edge, k(0.8)) == 0)
    return out


def one(s: np.ndarray) -> tuple[float, float, np.ndarray]:
    """One number for all of a small part of the face: how much its shine has to change, how much the light on it says about that, and where it is on the layout."""
    w, x, y, xx, xy = np.maximum(s[..., 0], 1e-6)[..., None], s[..., 1:3], s[..., 3:5], s[..., 5:7], s[..., 7:9]
    up, down = float((xy - x * y / w).sum()), float((xx - x * x / w).sum())
    return up / max(down, 1e-9), down, np.clip(2 * cv2.GaussianBlur(np.clip(s[..., 0], 0, 1), (0, 0), 1.0 / MM), 0, 1)


def parts(photo: np.ndarray, ours: np.ndarray, bare: np.ndarray, at: np.ndarray, places: Places, where: np.ndarray | None = None) -> np.ndarray:
    """What one portrait says at every texel of the head: sums of 1, x, y, xx and xy for the two pairs of colours. x is what the page mirrors there, y what the photograph has beyond the page's
    skin without shine, each as the difference between two colours, relative to the skin's own light."""
    mm = 118 / places.size
    m = cv2.erode(places.areas[0].astype(np.uint8), np.ones((round(2 / mm) | 1,) * 2, np.uint8)).astype(np.float32) if where is None else where.astype(np.float32)
    s = (1.5 if where is None else 0.7) / mm
    broad = lambda im: cv2.GaussianBlur(undone(im).astype(np.float32) * m[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)[..., None]
    hers, skin, both = broad(photo), np.maximum(broad(bare), 1e-3), broad(ours)
    y, x = hers / skin, np.maximum(both - skin, 0) / skin
    whole = y.mean(-1, keepdims=True)
    y, x = y / whole, x / np.maximum((both / skin).mean(-1, keepdims=True), 1e-3)
    y, x = (np.stack([v[..., 2] - v[..., 0], v[..., 1] - v[..., 0]], -1) for v in (y, x))
    ok = (m > 0.5) & (np.abs(y).max(-1) < (0.35 if where is None else 0.7))
    v, w = onto_layout(at, np.concatenate([x, y, x * x, x * y], -1), ok.astype(np.float32))
    w = np.minimum(w, 3)  # a place a portrait shows from close counts no more than one it shows from afar
    return np.dstack([w, v * w[..., None]])


def by_place(all_: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """By how much the shine of every texel of the head has to change, and how surely that is known."""
    s = cv2.GaussianBlur(sum(all_), (0, 0), WIDE / MM, borderType=cv2.BORDER_CONSTANT)
    w, x, y, xx, xy = np.maximum(s[..., 0], 1e-6), s[..., 1:3], s[..., 3:5], s[..., 5:7], s[..., 7:9]
    up, down = ((xy - x * y / w[..., None]) / w[..., None]).sum(-1), ((xx - x * x / w[..., None]) / w[..., None]).sum(-1)
    return (up + STILL) / (down + STILL), np.clip(w / 0.5, 0, 1) * down / (down + STILL)


def onto_gloss(gloss: np.ndarray, k: np.ndarray, colour: int) -> np.ndarray:
    """The map of the face, in one colour of which stands its shine, with every place `k` times as strong."""
    from .skin import CLOSE, HEAD

    (left, top, side), size = CLOSE, gloss.shape[0]
    r = side / HEAD * len(k) / size
    at = np.float32([[r, 0, left / HEAD * len(k) - 0.5 + r / 2], [0, r, top / HEAD * len(k) - 0.5 + r / 2]])
    much = cv2.warpAffine(k.astype(np.float32), at, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    out = gloss.copy()
    out[..., colour] = np.clip(np.rint(np.clip(gloss[..., colour] / 255 * 2.0 * much, 0.1, RANGE[1]) / 2.0 * 255), 0, 255)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("--check", action="store_true", help="say it, change nothing")
    a = p.parse_args()
    from .skin import _faces

    who, finder = a.character, _faces()[1]
    book = {k: v for k, v in json.loads((WEB / "actors" / who / "targets.json").read_text()).items() if v.get("lamp")}
    file = WEB / "lab" / "skin" / who / "skin.json"
    about, high, far = json.loads(file.read_text()), 1000, []
    if about.get("shine_by_place") and not a.check:  # read before: it starts from what is usual again
        written(who, about, lambda im, colour: usual(im, colour))
        about.pop("shine_by_place")
    now, page = float(about.get("shine", 1.0)), Face(who, None, "targets", 1000, next(iter(book)))
    try:
        for name, shot in book.items():
            photo, ours = page.draw(name, shot["lamp"], 0.8)
            places = Places(photo, ours, finder)
            mm = 2e3 * shot["camera"]["metres_away"] * np.tan(np.radians(shot["camera"]["fov_y_deg"]) / 2) / high
            skin = cv2.erode(places.areas[0].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(3 / mm))) > 0
            row = []
            for s in TRIED:  # the page shows `now` times the usual already
                page.page.evaluate(LOBES, (SHARES * s / now).tolist())
                row.append(off(places.photo, page.draw(name, shot["lamp"], 0.25)[1], skin, mm))
            page.page.evaluate(LOBES, None)
            far.append(row)
            print(f"[shine] {name}: " + ", ".join(f"x{s:g} {v:.2f}" for s, v in zip(TRIED, row)), flush=True)
    finally:
        said = page.close()
    far = np.sqrt((np.array(far) ** 2).mean(0))
    best = least(np.array(TRIED), far)
    print(f"[shine] all pictures: " + ", ".join(f"x{s:g} {v:.3f}" for s, v in zip(TRIED, far)) + f"; taken x{best:.2f}, it had x{now:.2f}" + (f"; the page complains: {said}" if said else ""), flush=True)
    if not a.check:
        replaced(file, json.dumps({**about, "shine": round(best, 2)}, ensure_ascii=False).encode())
    if about.get("face_light"):
        place(who, book, finder, a.check)
    return 0


def usual(im: np.ndarray, colour: int) -> np.ndarray:
    out = im.copy()
    out[..., colour] = 128
    return out


def written(who: str, about: dict, change) -> None:
    import io

    from PIL import Image

    file, out = WEB / "lab" / "skin" / who / about["face"], io.BytesIO()
    Image.fromarray(change(np.asarray(Image.open(file)), 3)).save(out, "WEBP", method=4, exact=True, lossless=True, quality=90)
    replaced(file, out.getvalue())


def place(who: str, book: dict, finder, check: bool) -> None:
    file = WEB / "lab" / "skin" / who / "skin.json"
    about, page, all_, small = json.loads(file.read_text()), Face(who, None, "targets", 1000, next(iter(book))), [], {"lips": [], "lids": []}
    try:
        for name, shot in book.items():
            photo, ours = page.draw(name, shot["lamp"], 0.8)
            at, places = page.where(), Places(photo, ours, finder)
            page.page.evaluate(GLOSS, 0)
            bare = page.draw(name, shot["lamp"], 0.3)[1]
            page.page.evaluate(GLOSS, 1)
            all_.append(parts(places.photo, ours, bare, at, places))
            for what, find in (("lips", lips), ("lids", lids)):
                small[what].append(parts(places.photo, ours, bare, at, places, find(ours, places, finder)))
    finally:
        said = page.close()
    k, sure = by_place(all_)
    k = np.clip(k, 0.0, 3.0)
    k = cv2.GaussianBlur(k * sure, (0, 0), 4 / MM) / np.maximum(cv2.GaussianBlur(sure, (0, 0), 4 / MM), 1e-3)
    known = np.clip(cv2.GaussianBlur(np.clip(sum(v[..., 0] for v in all_), 0, 1), (0, 0), 4 / MM), 0, 1)
    k = np.clip(1 + (k - 1) * known, *RANGE) ** PART
    seen, say = known > 0.5, []
    say.append(f"a tenth of the face below x{np.quantile(k[seen], 0.1):.2f}, half below x{np.median(k[seen]):.2f}, a tenth above x{np.quantile(k[seen], 0.9):.2f} of what it had")
    for what, all_of in small.items():
        much, _, where = one(sum(all_of))
        say.append(f"the {what} ask for x{much:.2f}")
        much = float(np.clip(much, 0.1, RANGE[1]))
        k = k * (1 - where) + min(much, much**PART) * where
    print("[shine] place by place: " + "; ".join(say) + (f"; the page complains: {said}" if said else ""), flush=True)
    if not check:
        written(who, about, lambda im, colour: onto_gloss(im, k, colour))
        replaced(file, json.dumps({**json.loads(file.read_text()), "shine_by_place": True}, ensure_ascii=False).encode())


if __name__ == "__main__":
    raise SystemExit(main())
