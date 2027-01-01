"""How somebody's hair waves, read from their pictures: by height, how far a strand swings to both sides of its way, and how long half a wave is. The step `curl` of web/lab/hair/lay.mjs gives it back.

    python -m thrum_pipeline.sculpt.joint.hair_waves <id>        only says what it finds
    python -m thrum_pipeline.sculpt.joint.hair_waves <id> --ours    reads the page as well, picture beside picture: does our hair wave as far, as long and as little in step?

Strokes are followed downward from thousands of places in the pictures from the front and from both sides of it. What is left of a path once its own bend is taken out is its waves, and they are read
crest by crest: how far it is from one to the next, and how far the strand swings between them. The more a swing moves the hair, the more it counts, or trembling lines would pass for short waves.
Our own hair, read with the same ruler, gives back what was put in.

Straight and softly waving hair runs side by side in step; in curly hair every lock turns by itself. That is seen too: in the first all strokes within some millimetres have one direction (order).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from ...contract import ROOT

HEIGHTS = (60, 20, -20, -60, -100, -140)  # mm over the middle of the skull
HIDDEN = 1.9, 1.75, 1.5, 1.15, 1.0, 1.05  # by height: locks that turn each by itself hide one another's waves. So much more than what the ruler reads our own curls had to be given before it read hers
IN_STEP, ALONE = 0.77, 0.60  # order of hair that waves in step, and of curls that turn each by itself
VIEWS = ("hair_front", "hair_front_west", "hair_front_east")
STEP, LONG = 0.6, 320  # mm, and steps of one path


def strokes(rgb: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosine and sine of twice the angle at which strokes stand from the vertical, and how plain they are."""
    g = np.log(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) + 12)
    g = cv2.GaussianBlur(g, (0, 0), 0.25 * px)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    a, b, c = (cv2.GaussianBlur(v, (0, 0), 0.9 * px) for v in (x * x, y * y, x * y))
    all_ = a + b + 1e-9
    return (a - b) / all_, 2 * c / all_, np.hypot(a - b, 2 * c) / all_


def paths(rgb: np.ndarray, hair: np.ndarray, px: float, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The angle of each path at every step and the row of the picture it is in; not a number where it has ended."""
    c2, s2, plain = strokes(rgb, px)
    H, W = hair.shape
    y, x = np.nonzero(hair & (plain > 0.4))
    pick = np.random.default_rng(seed).choice(len(y), min(12000, len(y)), replace=False)
    p = np.stack([x[pick], y[pick]], 1).astype(np.float32)
    angle, row = (np.full((len(p), LONG), np.nan, np.float32) for _ in range(2))
    way, on = np.tile(np.float32([0, 1]), (len(p), 1)), np.ones(len(p), bool)
    for i in range(LONG):
        q = np.clip(p.astype(int), 0, [W - 1, H - 1])
        on &= (p >= 0).all(1) & (p < [W, H]).all(1) & hair[q[:, 1], q[:, 0]]
        t = 0.5 * np.arctan2(s2[q[:, 1], q[:, 0]], c2[q[:, 1], q[:, 0]])
        d = np.stack([-np.sin(t), np.cos(t)], 1)
        d *= np.sign((d * way).sum(1, keepdims=True) + 1e-9)
        d = 0.55 * way + 0.45 * d
        way = np.where(on[:, None], d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9), way)
        angle[on, i], row[on, i] = np.arctan2(way[on, 0], way[on, 1]), p[on, 1]
        p = p + way * STEP * px
    return angle, row


def swings(angle: np.ndarray, row: np.ndarray, px: float, middle: float) -> np.ndarray:
    """Every swing from one crest to the next: height, how many millimetres long, and how many the strand moves to either side."""
    out = []
    for i, n in enumerate(np.isfinite(angle).sum(1)):
        if n < 130:
            continue
        a, t = gaussian_filter1d(angle[i, :n].astype(float), 3.0 / STEP), np.arange(n)
        a -= np.polyval(np.polyfit(t, a, 1 if n < 250 else 2), t)
        if np.abs(a).max() > 2.2:  # one that turns back on itself has changed over to another strand
            continue
        crests, x = np.flatnonzero(np.diff(np.sign(a)) != 0), np.cumsum(np.sin(a)) * STEP
        out += [((middle - row[i, (p + q) // 2]) / px, (q - p) * STEP, abs(x[q] - x[p]) / 2) for p, q in zip(crests[:-1], crests[1:])]
    return np.array(out).reshape(-1, 3)


def read(rgb: np.ndarray, hair: np.ndarray, px: float, middle: float) -> dict[int, tuple[float, float, int]]:
    """For every height that shows enough of it: degrees, half a wave in mm, and from how many swings. `middle` is the row of the picture at the middle of the skull."""
    angle, row = paths(rgb, cv2.erode(hair.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(px))) > 0, px)
    all_, out = swings(angle, row, px, middle), {}
    for h in HEIGHTS:
        g = all_[np.abs(all_[:, 0] - h) < 22]
        if len(g) < 150:
            continue
        g = g[np.argsort(g[:, 1])]
        counts = np.cumsum(g[:, 2])
        half, far = g[np.searchsorted(counts, counts[-1] / 2), 1], np.average(g[:, 2], weights=g[:, 2] + 1e-9)
        out[h] = (float(np.degrees(np.arctan(np.pi * far / half))), float(half), len(g))
    return out


def order(rgb: np.ndarray, hair: np.ndarray, px: float, middle: float) -> float | None:
    """How much all strokes within some five millimetres have one direction, from the ears down: 1 all of them, 0 every way."""
    g = cv2.GaussianBlur(np.log(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) + 6), (0, 0), 0.3 * px)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    inner = cv2.erode(hair.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(2 * px)) > 0
    high = (middle - np.arange(len(rgb)))[:, None] / px
    there = inner & (high < 0) & (high > -135)
    if there.sum() < 800:
        return None
    e = x * x + y * y
    w = np.minimum(1, np.percentile(e[inner], 95) / np.maximum(e, 1e-12)) * inner
    a, b, c = (cv2.GaussianBlur(v * w, (0, 0), 5 * px) for v in (x * x, y * y, x * y))
    return float((np.hypot(a - b, 2 * c) / (a + b + 1e-9))[there].mean())


def measured(lines: Path, middle: np.ndarray) -> tuple[dict[int, tuple[float, float]], float]:
    """Degrees and half a wave by height, and how much the strokes are in order, the mean over the pictures, from the views that hair_lines.py wrote."""
    about, data, rows, orders = json.loads((lines / "lines.json").read_text()), (lines / "lines.bin").read_bytes(), {}, []
    for v in about["views"]:
        if v["name"] not in VIEWS:
            continue
        rgb = np.asarray(Image.open(ROOT / v["file"]).convert("RGB"))
        px, (cx, cy) = v["pixels_a_mm"], v["at_middle"]
        many = np.frombuffer(data, np.int8, 3 * v["wide"] * v["high"], v["at"]).reshape(v["high"], v["wide"], 3)[..., 2]
        x, y = np.meshgrid(np.arange(rgb.shape[1]), np.arange(rgb.shape[0]))
        hair = cv2.remap(many.astype(np.float32), (((x - cx) / px - v["left"]) / v["cell"]).astype(np.float32), ((v["top"] + (y - cy) / px) / v["cell"]).astype(np.float32), cv2.INTER_LINEAR) > 95
        up = 1e3 * (np.asarray(middle) - v["centre"]) @ v["up"]
        for h, got in read(rgb, hair, px, cy - up * px).items():
            rows.setdefault(h, []).append(got)
        orders.append(order(rgb, hair, px, cy - up * px))
    seen = [v for v in orders if v is not None]
    return {h: tuple(np.average([g[:2] for g in r], 0, [g[2] for g in r]).tolist()) for h, r in rows.items()}, float(np.mean(seen)) if seen else IN_STEP


def openness(rgb: np.ndarray, hair: np.ndarray, px: float, middle: float) -> float | None:
    """How much of the ground just outside the outline hair still covers: the mean of rings 3, 6 and 9 mm out, on both sides, from the ears down to the shoulders. Locks that leave the others make it.
    Combed or tied hair has a tenth, loose curls a quarter and more."""
    H, W = hair.shape
    one, mark, stats, _ = cv2.connectedComponentsWithStats((cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 3 * px) > 0.5).astype(np.uint8))
    if one < 2:
        return None
    hull = cv2.GaussianBlur((mark == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.float32), (0, 0), 5 * px) > 0.5
    ground = np.median(rgb[: H // 20, : W // 20].reshape(-1, 3), 0).astype(np.float32)
    thick = np.median(rgb[cv2.erode(hull.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(4 * px)) > 0], 0)
    c = int(np.argmax(ground - thick))  # the colour in which hair and ground differ most
    if ground[c] - thick[c] < 40:
        return None
    cover = np.clip((ground[c] - rgb[..., c]) / (ground[c] - thick[c]), 0, 1)
    out = cv2.distanceTransform((~hull).astype(np.uint8), cv2.DIST_L2, 5) / px
    side = np.zeros((H, W), bool)
    for r in range(max(0, int(middle - 30 * px)), min(H, int(middle + 135 * px))):
        on = np.flatnonzero(hull[r])
        if len(on):
            side[r, : on[0]] = side[r, on[-1] + 1 :] = True
    rings = [cover[side & (np.abs(out - k) < 1.5)] for k in (3, 6, 9)]
    return float(np.mean([v.mean() for v in rings])) if min(len(v) for v in rings) > 200 else None


def coloured(rgb: np.ndarray) -> np.ndarray:
    """Where there is hair in a portrait before a light wall: darker and more colourful than skin, in one piece. The same rule for the photograph and for the page, so that both are read alike."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    skin = np.median(lab[int(0.30 * len(lab)) : int(0.34 * len(lab)), int(0.4 * lab.shape[1]) : int(0.6 * lab.shape[1])].reshape(-1, 3), 0)
    hair = (lab[..., 0] < min(62, skin[0] - 6)) & (np.hypot(lab[..., 1], lab[..., 2]) > 8)
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, label, about, _ = cv2.connectedComponentsWithStats(hair)
    return np.isin(label, [i for i in range(1, n) if about[i, 4] > 0.001 * hair.size])


def beside(character: str, lines: Path, high: int = 1600) -> dict[str, list]:
    """For each portrait with hair what the ruler reads in the picture and on the page: degrees and half a wave by height, and how much they are in step."""
    from .skin_light_page import Page

    book = json.loads((ROOT / "web/public/actors" / character / "targets.json").read_text())
    views = {v["name"]: v for v in json.loads((lines / "lines.json").read_text())["views"]}
    names = {v: next((k for k in book if k == v or k.endswith("_" + v)), None) for v in VIEWS}
    names = {v: k for v, k in names.items() if k and v in views and book[k].get("lamp")}
    page, out = Page(character, None, "targets", high, next(iter(names.values()))), {}
    try:
        for v, k in names.items():
            scale = high / Image.open(ROOT / views[v]["file"]).size[1]
            px, middle = views[v]["pixels_a_mm"] * scale, views[v]["at_middle"][1] * scale
            out[v] = [(read(im, h, px, middle), order(im, h, px, middle)) for im in page.draw(k, book[k]["lamp"], 0.8) for h in (coloured(im),)]
    finally:
        page.close()
    return out


def table(character: str, lines: Path) -> tuple[list[list[float]] | None, dict]:
    """The waves for `curl`, and by step of lay.mjs what else is this person's own. Straight and softly waving hair runs side by side in step; the more somebody's hair curls, the more every lock turns by itself, the thinner the locks
    are and the more they part toward their ends."""
    hair = json.loads((ROOT / "web/public/lab/hair" / character / "hair.json").read_text())
    got, ordered = measured(lines, np.array(hair["scalp"]["middle"]))
    if len(got) < 2:
        return None, {}
    out, own = [], float(np.clip((IN_STEP - ordered) / (IN_STEP - ALONE), 0, 1))
    for h, hidden in zip(HEIGHTS, HIDDEN):
        deg, half = got[h if h in got else min(got, key=lambda k: abs(k - h))]
        out.append([h, round(float(np.clip(deg * (1 + (hidden - 1) * own), 3, 55)), 1), round(float(np.clip(half, 9, 60)), 1)])
    mix = lambda a, b: round(a + (b - a) * own, 3)
    curl = {"own": round(own, 2), "ribbon": 8 if own else 0, "together": mix(24, 3.5), "start": [mix(95, 100), mix(45, 62)], "soon": [mix(6, 5), mix(50, 42)], "much": mix(0.86, 0.35), "wide": mix(16, 11), "open": [mix(1.7, 2.2), mix(110, 120)], "vary": mix(0.5, 0.8),
            "flick": [mix(9, 14), mix(45, 50)], "strand": {"wide": mix(6.5, 6), "much": mix(0.6, 0.65), "from": mix(10, 80), "full": mix(-70, 10)}}
    # What stands off from the rest in tufts is drawn by the page (`tufts` in long.js), so the locks themselves end that much further inside.
    return out, {"curl": curl, "loosen": {"some": round(50 * own) if own > 0.15 else 0, "far": 10, "most": 26}, "match": {"loose": round(9 * own, 1)}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("--ours", action="store_true", help="read our own hair on the page beside the pictures")
    a = p.parse_args()
    folder = ROOT / "web/public/lab/hair" / f"{a.character}-try"
    hair = json.loads((ROOT / "web/public/lab/hair" / a.character / "hair.json").read_text())
    seen, ordered = measured(folder, np.array(hair["scalp"]["middle"]))
    print("read:", {h: [round(v, 1) for v in g] for h, g in seen.items()}, f"order {ordered:.2f}")
    print("for lay.mjs:", *table(a.character, folder))
    if a.ours:
        for name, two in beside(a.character, folder).items():
            for whose, (rows, step_) in zip(("picture", "page"), two):
                print(f"{name:16s} {whose:8s}", {h: [round(g[0]), round(g[1])] for h, g in rows.items()}, f"order {step_:.2f}" if step_ is not None else "")
