"""Whether the skin of a finished character has as much going on as the person's photograph, in every place of the face and in every size.

    python -m thrum_pipeline.sculpt.joint.skin_even ciara-v8 [--photo face] [--out workspace/filmed/even]
    python -m thrum_pipeline.sculpt.joint.skin_even photo.png ours.png [--map map.jpg]

Two pictures can vary equally much and still one of them looks like plastic: ours once had all of its pattern in brown specks and only half of the relief. So every change of the
picture is taken apart first, by what it does to the three colours:

    relief  all colours alike: lines, pores, shine, fine hair
    brown   blue loses most: freckles
    blood   green loses most: the mottled red under the skin

Telling them apart weighs the three colours against each other, and that makes the colour noise of a photograph larger (2.8 times in "relief", see `noise`): in the finest sizes a
photograph seems to have more relief than it has, and ours is judged too kindly. So the first row is the plain lightness of the picture, L*, with nothing taken apart: what an eye sees first.
It decides; the others say where a fault comes from.

They are counted on the picture as shown, where the film curve squeezes red in bright skin. So the shade of a fold is not quite grey there (.6, 1 and 1.2 for red, green and blue) and part of
it counts as brown. Both pictures went through the same curve, so what is compared stays comparable; only don't read "brown" as freckles alone.

Each is then compared in six sizes and 26 places. Lashes and brow hairs are left out, and one strong mark counts no more than a weak one. The map shows the photograph above and ours below,
small sizes on the left; yellow is much, blue is little.

The strong ones are counted by themselves: how dark the darkest hundredth of each place is against the skin round it. A cheek with a few hard specks can have as much brown as one with many soft
freckles, and only the first looks diseased.

It ends with 1 if a place is smoother or rougher than `LIMITS` allow. It says nothing about whether a line is where it should be: look at the pictures as well.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator

BANDS = (0.12, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # wave lengths in mm
PLACE = 2.5  # mm, how wide a place is looked at, as a sigma
KINDS = ("relief", "brown", "blood", "lightness")
AXES = np.array([[1.0, 1.0, 1.0], [-0.36, -0.64, -1.0], [-0.10, -0.85, -0.55]])  # what each does to the logarithm of red, green and blue
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
BROWS = ((70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 295, 282, 283, 276))
EYES = ((33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7), (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249))
LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
PLACES = {
    "forehead": 151, "temple, right": 162, "temple, left": 389, "over the brow, right": 105, "over the brow, left": 334, "lid, right": 159, "lid, left": 386, "under the eye, right": 230,
    "under the eye, left": 450, "bridge of the nose": 197, "side of the nose, right": 126, "side of the nose, left": 355, "cheek, right": 205, "cheek, left": 425, "outer cheek, right": 123,
    "outer cheek, left": 352, "smile line, right": 203, "smile line, left": 423, "beside the mouth, right": 57, "beside the mouth, left": 287, "above the lip": 164, "chin": 199,
    "side of the chin, right": 170, "side of the chin, left": 395, "jaw, right": 172, "jaw, left": 397,
}  # fmt: skip
# Shares of the photograph's contrast: the whole face, and the least and most of any single place. The two finest sizes of a photograph are partly its noise, the broadest partly its light.
LIMITS = {"lightness": ((0.80, 1.12), (0.65, 1.35)), "relief": ((0.85, 1.10), (0.70, 1.30)), "brown": ((0.80, 1.15), (0.60, 1.50)), "blood": ((0.80, 1.15), (0.55, 1.50))}
JUDGED = slice(1, 5)  # .25 to 4 mm
MARKS = (1.4, 0.012)  # the darkest hundredth of a place may be so many times as deep as the photograph's, or as shallow, and so much more in logarithms of light
HAIRY = ("temple", "lid", "over the brow")  # there the darkest are hairs


def logs(im: np.ndarray) -> np.ndarray:
    a = im.astype(np.float32)
    return np.log(np.maximum(np.where(a <= 10.31475, a / 3294.6, ((a / 255 + 0.055) / 1.055) ** 2.4), 2e-3)).astype(np.float32)


def apart(im: np.ndarray) -> np.ndarray:
    """How much relief, brown and blood explain each point's colour. Only differences between neighbours mean something."""
    return logs(im) @ weights().T.astype(np.float32)


def weights() -> np.ndarray:
    return np.linalg.inv((AXES / np.linalg.norm(AXES, axis=1, keepdims=True)).T)


def noise() -> float:
    """How many times larger noise that differs from colour to colour is in "relief" than in the plain mean of the three."""
    return float(np.linalg.norm(weights()[0]) / np.linalg.norm(np.full(3, np.linalg.norm(AXES[0]) / 3)))


def lightness(im: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., :1]


def round_(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def skin(im: np.ndarray, q: np.ndarray, mm: float) -> np.ndarray:
    """1 where the picture shows bare skin of the face: no eye, brow or lip, and no hair in front."""
    shape = im.shape[:2]
    oval, m = q[list(OVAL)].copy(), np.zeros(shape, np.uint8)
    mid = oval.mean(0)
    up = oval[:, 1] < mid[1]
    oval[up] = mid + (oval[up] - mid) * (1.0, 1.12)  # the finder's outline ends below the hair
    cv2.fillPoly(m, [np.rint(oval).astype(np.int32)], 1)
    for ids, grow in ((BROWS[0], 1.5), (BROWS[1], 1.5), (EYES[0], 1.0), (EYES[1], 1.0), (LIPS, 1.0)):
        a = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(a, cv2.convexHull(np.rint(q[list(ids)]).astype(np.int32)), 1)
        m[cv2.dilate(a, round_(max(1, int(grow / mm)))) > 0] = 0
    full = cv2.GaussianBlur(cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), max(0.4 / mm, 0.5))
    m[cv2.dilate(((full[..., 2] > 36) | (full[..., 0] < 26)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
    return m


def lashes(log: np.ndarray, q: np.ndarray, mm: float) -> np.ndarray:
    """Thin strokes round the eyes that are much darker than what lies beside them."""
    near = np.zeros(log.shape[:2], np.uint8)
    for ids in EYES:
        cv2.fillConvexPoly(near, cv2.convexHull(np.rint(q[list(ids)]).astype(np.int32)), 1)
    near = cv2.dilate(near, round_(int(7 / mm)))
    dark = cv2.morphologyEx(log[..., 1], cv2.MORPH_CLOSE, round_(max(1, int(0.6 / mm)))) - log[..., 1] > 0.55
    return cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)) & near


def laid(p: np.ndarray, r: np.ndarray, shape: tuple[int, int], step: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Where each point of our picture lies in the photograph."""
    h, w = shape
    edge = np.array([(0, 0), (w, 0), (0, h), (w, h)], np.float32)
    y, x = np.mgrid[0 : h + step : step, 0 : w + step : step]
    at = np.c_[x.ravel(), y.ravel()].astype(np.float32)
    q = RBFInterpolator(np.r_[r, edge], np.r_[p, edge] - np.r_[r, edge], neighbors=40, smoothing=20, kernel="thin_plate_spline")(at) + at
    grid = q.reshape(*y.shape, 2).astype(np.float32)
    m = np.mgrid[0:h, 0:w].astype(np.float32) / step
    return tuple(cv2.remap(grid[..., k], m[1], m[0], cv2.INTER_LINEAR) for k in (0, 1))


def measure(photo: np.ndarray, ours: np.ndarray, p: np.ndarray, r: np.ndarray, mm: float) -> tuple[dict, np.ndarray]:
    """p, r: the finder's points in both pictures, in pixels; mm: how large a pixel is. Returns shares by kind, place and size, and the map."""
    p, r = p[:, :2].astype(np.float32), r[:, :2].astype(np.float32)
    x, y = laid(p, r, ours.shape[:2])
    photo_here = cv2.remap(photo, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    both = cv2.remap(skin(photo, p, mm), x, y, cv2.INTER_NEAREST) * skin(ours, r, mm)
    use = [both * (1 - lashes(logs(im), r, mm)) for im in (photo_here, ours)]
    use = [u.astype(np.float32) for u in use]
    parts = [np.dstack([apart(im), lightness(im)]) for im in (photo_here, ours)]
    seeds = r[list(PLACES.values())]
    yy, xx = np.mgrid[0 : both.shape[0] : 4, 0 : both.shape[1] : 4]
    owner = np.argmin((xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2, -1)
    seen = both[::4, ::4] > 0
    if not seen.any():
        raise ValueError("no skin that both pictures show")

    def even(a, m, wide):
        s = wide / mm
        k = max(1, int(s // 4))  # broad blurs on a smaller picture: the same to a thousandth, and ten times as fast
        if k == 1:
            return cv2.GaussianBlur(a * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
        small = [cv2.resize(b, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) for b in (a * m, m)]
        small = [cv2.resize(cv2.GaussianBlur(b, (0, 0), s / k), a.shape[::-1], interpolation=cv2.INTER_LINEAR) for b in small]
        return small[0] / np.maximum(small[1], 1e-3)

    out, rows = {"marks": marks(photo_here, ours, use, owner, seen, mm)}, []
    for k, kind in enumerate(KINDS):
        found, sheet = {n: [] for n in PLACES}, []
        whole = []
        soft = [[even(a[..., k], m, b / 2) for b in BANDS] for a, m in zip(parts, use)]
        for i, high in enumerate(BANDS[1:]):
            waves = [np.abs(s[i] - s[i + 1]) for s in soft]
            most = 2.5 * float(np.median(waves[0][use[0] > 0]))  # one deep mark is not texture
            hers, mine = (even(np.minimum(c, most), m, max(PLACE, high))[::4, ::4] for c, m in zip(waves, use))
            whole.append(float(np.median(mine[seen] / np.maximum(hers[seen], 1e-5))))
            for j, n in enumerate(PLACES):
                m = seen & (owner == j)
                found[n].append(float(np.median(mine[m]) / max(np.median(hers[m]), 1e-5)) if m.sum() > 30 else None)
            top = 2.2 * float(np.median(hers[seen]))
            sheet.append(np.vstack([np.where(seen[..., None], cv2.applyColorMap(np.clip(t / top * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1], 20) for t in (hers, mine)]))
        out[kind] = {"whole face": whole, **found}
        rows.append(np.hstack(sheet).astype(np.uint8))
    return out, np.vstack(rows)


def marks(photo: np.ndarray, ours: np.ndarray, use: list[np.ndarray], owner: np.ndarray, seen: np.ndarray, mm: float) -> dict:
    """How dark the darkest hundredth of every place is against the skin within 1.6 mm, in logarithms of light: the photograph's and ours."""
    dark = []
    for im, m in zip((photo, ours), use):
        log = logs(im)[..., 1:].mean(-1)  # freckles take blue and green
        near, wide = (cv2.GaussianBlur(log * m, (0, 0), s / mm) / np.maximum(cv2.GaussianBlur(m, (0, 0), s / mm), 1e-3) for s in (0.25, 1.6))
        dark.append(np.where(cv2.erode(m, np.ones((3, 3), np.uint8)) > 0, near - wide, np.nan))
    at = {n: cv2.resize((seen & (owner == j)).astype(np.uint8), ours.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0 for j, n in enumerate(PLACES)}
    deep = lambda d, m: round(max(-float(np.nanpercentile(d[m], 1)), 0.0), 4)
    return {n: [deep(d, m) for d in dark] for n, m in at.items() if min(np.isfinite(d[m]).sum() for d in dark) > 200}


def judged(shares: dict, limits: dict = LIMITS) -> list[str]:
    """What lies outside the limits, in words."""
    times, more = MARKS
    said = [f"marks, {n}: the darkest are {b:.3f} deep, the photograph's {a:.3f}, allowed {max(a / times - more, 0):.3f} to {a * times + more:.3f}" for n, (a, b) in shares.get("marks", {}).items()
            if not n.startswith(HAIRY) and not a / times - more <= b <= a * times + more]  # fmt: skip
    for kind, (whole, place) in limits.items():
        for n, row in shares[kind].items():
            low, high = whole if n == "whole face" else place
            for v, a, b in zip(row[JUDGED], BANDS[JUDGED], BANDS[JUDGED.start + 1 :]):
                if v is not None and not low <= v <= high:
                    said.append(f"{kind}, {n}, {a:g} to {b:g} mm: {v:.0%} of the photograph's, allowed {low:.0%} to {high:.0%}")
    return said


def told(shares: dict) -> str:
    head = f"{'ours of the photograph, %, by size in mm':42s}" + "".join(f"{f'{a:g}-{b:g}':>9s}" for a, b in zip(BANDS, BANDS[1:]))
    line = lambda n, row: f"{n:42s}" + "".join("        -" if v is None else f"{100 * v:9.0f}" for v in row)
    deep = [f"{'darkest marks, hers and ours':42s}", *(f"  {n:40s}{a:9.3f}{b:9.3f}" for n, (a, b) in shares.get("marks", {}).items())]
    return "\n".join([head, *(line(n, row) for n, row in shares["lightness"].items()), *(line(f"{k}, whole face", shares[k]["whole face"]) for k in KINDS[:3]), *deep])


def main() -> int:
    from .finished import scale, shoot
    from .likeness import points
    from .skin import _faces

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="+", help="a finished character, or a photograph and our picture through the same camera")
    a.add_argument("--photo", default="face")
    a.add_argument("--high", type=int, default=2400)
    a.add_argument("--out", type=Path, default=Path("workspace/filmed/even"))
    a.add_argument("--map", type=Path)
    o = a.parse_args()
    if len(o.what) == 1:
        shoot(o.what[0], [o.photo], o.out, high=o.high)
        files = [o.out / f"{o.photo}_{k}.png" for k in ("photo", "ours")]
    else:
        files = [Path(f) for f in o.what[:2]]
    photo, ours = (np.asarray(Image.open(f).convert("RGB")) for f in files)
    finder = _faces()[1]
    p, r = points(photo, finder), points(ours, finder)
    if p is None or r is None:
        print("no face found in " + str(files[0 if p is None else 1]))
        return 1
    shares, sheet = measure(photo, ours, p, r, scale(p))
    place = o.map or (o.out / f"{o.photo}_even.jpg" if len(o.what) == 1 else None)
    if place:
        place.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sheet).save(place, quality=88)
        place.with_suffix(".json").write_text(json.dumps({"bands_mm": BANDS, "shares": shares}, indent=1))
    said = judged(shares)
    print(told(shares), *said, "the skin is as even and as lively as the photograph's" if not said else f"{len(said)} places outside the limits", sep="\n")
    return 1 if said else 0


if __name__ == "__main__":
    sys.exit(main())
