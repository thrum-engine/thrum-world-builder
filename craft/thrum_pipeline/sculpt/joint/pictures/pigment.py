"""The freckles alone, from a second-pass picture that lies exactly over its own soft original.

    pigment <person> <part> <draft name>          saves the chosen draft as <person>/master/second/<part>.png and beside it
        <part>_pigment.png   the marks as a map, 16 bit: 65535 is a density of 1.2 (light lost in log units: 1.0 in red, 1.455 in green, 2.56 in blue)
        <part>_skin.png      where skin was looked at, an eighth of the size
    and notes box, seed and measurements in <person>/master/second/index.json. Nothing is bent: the pass keeps places to about 0.4 mm.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, copy, crops, graft, masks, people, second
from . import queue_ as q


def skin(im: np.ndarray, px: float) -> np.ndarray:
    """0 to 1: bare skin, by colour, away from cloth, hair and background. `px`: pixels to a millimetre of `im`."""
    s = cv2.GaussianBlur(im, (0, 0), max(1, .9 * px))
    hsv = cv2.cvtColor(s, cv2.COLOR_RGB2HSV).astype(int)
    m = ((hsv[..., 0] < 24) | (hsv[..., 0] > 168)) & (hsv[..., 1] > 34) & (hsv[..., 1] < 150) & (hsv[..., 2] > 70)
    k = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(mm * px)) + 1,) * 2)
    m = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k(1.5)), cv2.MORPH_OPEN, k(4))
    return cv2.GaussianBlur(cv2.erode(m, k(1.5)).astype(np.float32), (0, 0), max(.5, .8 * px))


def spots(own: np.ndarray, px: float) -> np.ndarray:
    """A freckle is a spot: long thin things are creases, hairs or the shadow under the lip, and anything over 6 mm is not a freckle either."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats((own > .03).astype(np.uint8))
    drop = np.zeros(n, bool)
    for i in np.flatnonzero(np.maximum(stat[:, 2], stat[:, 3]) > 1.2 * px):
        if i == 0:
            continue
        x, y, a, b = stat[i, :4]
        (_, (u, v), _) = cv2.minAreaRect(np.argwhere(lab[y: y + b, x: x + a] == i)[:, ::-1].astype(np.float32))
        drop[i] = max(u, v) > 6 * px or max(u, v) > 4.5 * max(min(u, v), 1)
    return np.where(drop[lab], 0, own).astype(np.float32)


def on_open_skin(own: np.ndarray, d: np.ndarray, skin: np.ndarray, px: float) -> np.ndarray:
    """A mark lies on open skin. In the corner of an eye, the slit of the lips, the hollow of an ear or a fold the ring around the spot is itself darker, or redder, than the skin further out; there it is shade or lip, not pigment."""
    k = max(1, round(px / 4))
    h, w = own.shape
    s = cv2.resize(d, (w // k, h // k), interpolation=cv2.INTER_AREA)
    on = (cv2.resize(skin, (w // k, h // k), interpolation=cv2.INTER_AREA) > .5).astype(np.float32)
    q_ = px / k
    G = lambda a, r: cv2.GaussianBlur(a, (0, 0), r * q_)
    far = np.dstack([G(s[..., c] * on, 9) for c in range(3)]) / np.maximum(G(on, 9), .05)[..., None]
    n, lab, stat, mid = cv2.connectedComponentsWithStats((own > .03).astype(np.uint8))
    drop = np.zeros(n, bool)
    for i in np.flatnonzero(np.maximum(stat[:, 2], stat[:, 3]) > .3 * px):
        if i == 0:
            continue
        x, y, a, b = stat[i, :4]
        g = round(1.3 * px)
        c = (slice(max(0, y - g), min(h, y + b + g)), slice(max(0, x - g), min(w, x + a + g)))
        me = lab[c] == i
        near = cv2.dilate(me.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.35 * px)) + 1,) * 2)) > 0
        ring = (cv2.dilate(me.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, round(1.1 * px)) + 1,) * 2)) > 0) & ~near
        if ring.sum() < 6:
            continue
        r = np.median(d[c][ring], 0)
        f = far[min(far.shape[0] - 1, int(mid[i][1] / k)), min(far.shape[1] - 1, int(mid[i][0] / k))]
        drop[i] = (r - f).mean() < -.22 or ((r[0] - r[1]) - (f[0] - f[1])) > .22 or (skin[c][ring] > .5).mean() < .6
    return np.where(drop[lab], 0, own).astype(np.float32)


def read(made: np.ndarray, px: float, front: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The marks of a finished picture as density, where its bare skin is, and what one unit takes from red, green and blue."""
    h, w = made.shape[:2]
    s = 4
    small = cv2.resize(made, (w // s, h // s), interpolation=cv2.INTER_AREA)
    on = masks.face(small, 0, keep_marks=False, nose=False) if front else skin(small, px / s)
    d = graft.light(made)
    k, r = 8, 2.4 * px  # everything coarser than 2.4 mm is light and form
    sd = cv2.resize(d, (w // k, h // k), interpolation=cv2.INTER_AREA)
    so = (cv2.resize(on, (w // k, h // k), interpolation=cv2.INTER_AREA) > .5).astype(np.float32)
    G = lambda a: cv2.GaussianBlur(a, (0, 0), r / k)
    low = G(sd * so[..., None]) / np.maximum(G(so)[..., None], .05)
    fine = np.clip(d - cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC), -4, .55)
    m = cv2.resize(on, (w, h), interpolation=cv2.INTER_LINEAR)
    dots = graft.marks(fine, px)
    strong = (dots > .12) & (m > .5)
    way = np.array([float(np.median(-fine[..., i][strong] / dots[strong])) for i in range(3)], np.float32) if strong.sum() > 500 else graft.PIGMENT
    own = spots(dots * m, px)
    return own if front else on_open_skin(own, d, m, px), m, way


def lies(person: str, part: str, j: dict) -> tuple[str, list[float]]:
    """In which picture a part lies, and where: the front face, neck and limbs in the picture they were drawn over, a face from the side in the turnaround's photograph of that view."""
    if part.startswith("face_"):
        from . import sides
        return f"workspace/joint/{people.workspace(person)}/views/{part[5:]}.png", j.get("box") or sides.frame(person, part[5:])
    p = second.guided(person, part)
    return p["file"], p["box"]


def save(person: str, part: str, draft: str) -> dict:
    from .agrees import pair
    j = q.read(q.JOBS, {})[draft]
    made, over, px, _ = pair(person, draft)
    h, w = made.shape[:2]
    own, m, way = read(made, px, part == "face")
    n, _, stat, _ = cv2.connectedComponentsWithStats((own > .05).astype(np.uint8))
    size = np.sqrt(stat[1:, cv2.CC_STAT_AREA] * 4 / np.pi) / px
    size = size[size > .15]
    out = PICTURES / person / "master/second"
    for tail in ("", "_half"):
        copy(PICTURES / j["folder"] / f"{draft}{tail}.png", out / f"{part}{tail}.png")
    cv2.imwrite(str(out / f"{part}_pigment.png"), (own / 1.2 * 65535).clip(0, 65535).astype(np.uint16))
    Image.fromarray((m * 255).clip(0, 255).astype(np.uint8)).resize((w // 8, h // 8)).save(out / f"{part}_skin.png")
    area, (src, b) = float((m > .5).sum()) / px ** 2 / 100, lies(person, part, j)
    e = {"file": f"{person}/master/second/{part}.png", "from": src, "box": [round(float(v), 1) for v in b], "px_per_mm": round(px, 2), "made_as": draft, "seed": j["seed"], "drawn_over": j.get("drawn_over") or j["sources"][0]["file"],
         "map": f"{person}/master/second/{part}_pigment.png",
         "freckles": {"skin_cm2": round(area), "count": len(size), "per_cm2": round(len(size) / max(area, 1), 1), "size_mm_10_50_90": [round(float(np.percentile(size, v)), 2) for v in (10, 50, 90)] if len(size) else None,
                      "cover": round(float((own > .05).sum() / max((m > .5).sum(), 1)), 4), "takes_from_rgb": [round(float(v), 2) for v in way]}}
    if "toned" in j:
        e["toned"] = j["toned"]
    if part == "face":
        S = (1433, round(1433 * h / w))
        a, c = (crops.face(cv2.resize(i, S, interpolation=cv2.INTER_AREA)) for i in (over, made))
        if a is not None and c is not None:
            e["face_points_mm"] = [round(float(np.percentile(np.hypot(*(a - c)[:, :2].T) * w / S[0] / px, v)), 2) for v in (50, 95)]
    f = out / "index.json"
    ix = json.loads(f.read_text()) if f.exists() else {}
    ix["about"] = ("Second pass over the person's own pictures (agrees.py). `box`: left, top, right, bottom in pixels of the picture in `from`; the part covers exactly that. Drawn from nothing with `drawn_over` as guide, nothing bent. "
                   "<part>_pigment.png: its own marks as a 16 bit map (65535 = density 1.2; light lost, in log units, per unit: 1.0 red, 1.455 green, 2.56 blue). <part>_skin.png: where bare skin was looked at.")
    ix.setdefault("parts", {})[part] = e
    f.write_text(json.dumps(ix, indent=1))
    return e


def main() -> None:
    print(json.dumps(save(*sys.argv[1:4])))


if __name__ == "__main__":
    main()
