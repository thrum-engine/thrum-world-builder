"""The loose single hairs that fly round the outline of a head of hair: what photographs show of them, and as many on the page.

    python -m thrum_pipeline.sculpt.joint.hair_stray ciara-v8              measures them in all the person's pictures (after hair.py; 2 minutes)
    python -m thrum_pipeline.sculpt.joint.hair_stray ciara-v8 --beside     puts right how many there are, beside the portraits (the page must be running, needs a graphics card; 2 minutes)

A head of hair does not end like a cut-out. Its last centimetre is a veil: long thin hairs leave the packed mass by a few millimetres, run along it, cross each other, and the ground
shows through between them. Here each of them is followed in a picture, and counted by how far out it runs.

Everything is told by how dark the ground looks behind a hair, in the picture's own numbers (coded, as one sees them): 0 is bare ground, 1 as dark as this person's thick hair. A hair's
`ink` is that darkness across it, summed up in millimetres. It stays the same however large the picture is, which its width and its contrast do not.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HAIR = 4  # the part finder's number for it; 0 is the ground, anything else the rest of the person
RINGS = (2.0, 5.0, 10.0, 15.0, 25.0)  # mm outside the packed hair
FROM = 0.7  # hair is packed where, over a millimetre, it is this dark
FINE = 0.105  # mm to a point: finer than this no picture is looked at
PLACES = ("crown", "sides", "ends")
FORM = 1  # the same number as in web/lab/hair/stray.js
CURLY = 0.5  # hair that curls more than this has no layer of single hairs; web/lab/hair.js holds the same number


@dataclass
class Veil:
    """One picture made ready: how dark it is, where the packed hair ends, and how far each point lies outside it."""

    mm: float  # to a point
    dark: np.ndarray  # 0 ground, 1 thick hair
    tint: np.ndarray  # darkness of thick hair in red, green and blue
    each: np.ndarray  # darkness in red, green and blue, for each point
    pack: np.ndarray  # bool
    far: np.ndarray  # mm outside the packed hair, 0 in it
    near: np.ndarray  # bool: what lies nearest here is packed hair, not face or clothes
    noise: float  # how strong a line the bare ground makes by itself


def disc(mm: float, r: float) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(round(r / mm))) + 1,) * 2)


def ground(im: np.ndarray, part: np.ndarray, mm: float) -> np.ndarray:
    """What the ground looks like at every point, also behind her: its smooth changes carried on from where it is bare."""
    h, w = part.shape
    bare = cv2.distanceTransform((part == 0).astype(np.uint8), cv2.DIST_L2, 5) * mm > 30
    if bare.mean() < 0.01:
        bare = cv2.distanceTransform((part == 0).astype(np.uint8), cv2.DIST_L2, 5) * mm > 12
    s = max(1, int(round(1.5 / mm)))
    small = lambda a: cv2.resize(a.astype(np.float32), (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)
    m, out = small(bare), []
    mean = im[bare].mean(0) if bare.any() else np.ones(3)
    wide = lambda a: cv2.GaussianBlur(a, (0, 0), 25 / mm / s, borderType=cv2.BORDER_REFLECT)
    for c in range(3):
        out.append((wide(small(im[..., c] * bare)) + 1e-3 * mean[c]) / (wide(m) + 1e-3))
    return cv2.resize(np.dstack(out), (w, h), interpolation=cv2.INTER_LINEAR)


def ready(im: np.ndarray, part: np.ndarray, mm: float) -> Veil:
    """im: bytes, red green blue. part: what every point is (see HAIR), same size. mm: how large a point is."""
    im = im.astype(np.float32) / 255
    each = 1 - im / np.maximum(ground(im, part, mm), 0.02)
    inside = cv2.distanceTransform((part != 0).astype(np.uint8), cv2.DIST_L2, 5) * mm
    thick = (part == HAIR) & (inside > 5) & (inside < 14)
    tint = each[thick].mean(0) if thick.any() else np.ones(3)
    dark = (each @ (tint / (tint @ tint))).astype(np.float32)
    soft = cv2.GaussianBlur(dark, (0, 0), 1.0 / mm)
    rest = (part != 0) & (part != HAIR)
    pack = ((soft > FROM) & (cv2.dilate((part != 0).astype(np.uint8), disc(mm, 2.0)) > 0) | rest).astype(np.uint8)
    # Gaps narrower than three millimetres are part of it, and what is thinner than four is not.
    pack = cv2.morphologyEx(cv2.morphologyEx(pack, cv2.MORPH_CLOSE, disc(mm, 1.5)), cv2.MORPH_OPEN, disc(mm, 2.0)) > 0
    d, label = cv2.distanceTransformWithLabels((~pack).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(label.max()) + 1, bool)
    of[label[pack]] = part[pack] == HAIR
    v = Veil(float(mm), dark, tint, each, pack, (d * mm).astype(np.float32), of[label], 0.0)
    on, strong, _, _ = ridges(dark, size_of(mm))
    bare = cv2.distanceTransform((part == 0).astype(np.uint8), cv2.DIST_L2, 5) * mm > 28
    v.noise = float(np.percentile(strong[bare & on], 99.5)) if (bare & on).sum() > 100 else 0.004
    return v


def size_of(mm: float) -> float:
    """Half the width of what is looked for, in points: a hair in a photograph is .15 to .3 mm wide and at least a point."""
    return max(1.0, 0.15 / mm)


def _bell(order: int, s: float) -> np.ndarray:
    r = int(np.ceil(4 * s))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x * x / 2 / s / s)
    g /= g.sum()
    if order == 1:
        g = x / s / s * g
    if order == 2:
        g = (x * x / s**4 - 1 / s / s) * g
        g -= g.mean()
    return g.astype(np.float32)


def ridges(a: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points on the middle of a line that is higher than both its sides (Steger 1998): where they are, how clear the line is, the way across it, and how far off the
    point's own middle the line runs."""
    get = lambda i, j: cv2.sepFilter2D(a, cv2.CV_32F, _bell(i, s), _bell(j, s))
    gx, gy, xx, xy, yy = get(1, 0), get(0, 1), get(2, 0), get(1, 1), get(0, 2)
    low = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy**2)
    one, two = np.stack([xy, low - xx], -1), np.stack([low - yy, xy], -1)
    n = np.where((np.abs(one).sum(-1) >= np.abs(two).sum(-1))[..., None], one, two)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    off = n * (-(gx * n[..., 0] + gy * n[..., 1]) / np.where(np.abs(low) < 1e-9, -1e-9, low))[..., None]
    return (low < 0) & (np.abs(off) <= 0.6).all(-1), -low * s * s, n, off


@dataclass
class Line:
    xy: np.ndarray  # points along it, in picture points
    clear: np.ndarray  # how clear it is at each

    def long(self, mm: float) -> float:
        return float(np.hypot(*np.diff(self.xy, axis=0).T).sum() * mm)


def follow(on: np.ndarray, clear: np.ndarray, n: np.ndarray, off: np.ndarray, low: float, high: float, gap: int = 5, bend: float = 0.35) -> list[Line]:
    """Lines from single points: from each clear one onward both ways to the next that lies ahead and runs the same way, across gaps of a few points."""
    H, W = on.shape
    ok = on & (clear > low)
    ys, xs = np.nonzero(ok & (clear > high))
    first = np.argsort(-clear[ys, xs], kind="stable")
    used = np.zeros((H, W), np.int32)
    way = np.arctan2(n[..., 0], -n[..., 1])
    x_at, y_at = (np.arange(W, dtype=np.float32)[None] + off[..., 0]), (np.arange(H, dtype=np.float32)[:, None] + off[..., 1])
    lines = []

    def walk(y: int, x: int, a: float, me: int) -> list:
        out = []
        while True:
            best = None
            ca, sa = np.cos(a), np.sin(a)
            for r in range(1, gap + 1):
                cx, cy, m, least = x + r * ca, y + r * sa, 1 if r < 3 else 2, 1e9
                for j in range(int(round(cy)) - m, int(round(cy)) + m + 1):
                    for i in range(int(round(cx)) - m, int(round(cx)) + m + 1):
                        if not (0 <= i < W and 0 <= j < H) or not ok[j, i] or (i == x and j == y):
                            continue
                        dx, dy = x_at[j, i] - x_at[y, x], y_at[j, i] - y_at[y, x]
                        far = (dx * dx + dy * dy) ** 0.5
                        if far < 0.3 or dx * ca + dy * sa < 0.7 * far:
                            continue
                        turn = (way[j, i] - a + np.pi / 2) % np.pi - np.pi / 2
                        if abs(turn) > bend * (1 + 0.25 * r):
                            continue
                        cost = far + 2.5 * abs(turn) + 2 * (1 - (dx * ca + dy * sa) / far)
                        if cost < least:
                            least, best = cost, (j, i, a + turn)
                if best:
                    break
            if not best or used[best[0], best[1]]:
                return out + ([best[:2]] if best else [])
            y, x, a = best
            used[y, x] = me
            out.append((y, x))

    for y, x in zip(ys[first], xs[first]):
        if used[y, x]:
            continue
        me = len(lines) + 1
        used[y, x] = me
        a = float(way[y, x])
        ahead = walk(y, x, a, me)
        p = np.array(walk(y, x, a + np.pi, me)[::-1] + [(y, x)] + ahead)
        lines.append(Line(np.c_[x_at[p[:, 0], p[:, 1]], y_at[p[:, 0], p[:, 1]]], clear[p[:, 0], p[:, 1]]))
    return lines


def joined(lines: list[Line], mm: float, reach: float = 2.5, turn: float = 0.45) -> list[Line]:
    """Pieces of one hair put together again: an end that points at another end not far ahead, which points back."""
    ends = []
    for k, l in enumerate(lines):
        q = l.xy * mm
        for e, (at, back) in enumerate(((q[0], q[min(len(q) - 1, 12)]), (q[-1], q[max(0, len(q) - 13)]))):
            d = at - back
            ends.append((k, e, at, d / max(1e-6, np.linalg.norm(d)), np.linalg.norm(d)))
    if not ends:
        return lines
    from scipy.spatial import cKDTree

    at, d = np.array([e[2] for e in ends]), np.array([e[3] for e in ends])
    some = []
    for i, j in cKDTree(at).query_pairs(reach, output_type="ndarray"):
        if ends[i][0] == ends[j][0] or min(ends[i][4], ends[j][4]) < 0.5:
            continue
        g = at[j] - at[i]
        far = max(1e-6, np.linalg.norm(g))
        a, b, c = np.arccos(np.clip([d[i] @ g / far, -d[j] @ g / far, -d[i] @ d[j]], -1, 1))
        if far < 0.4:
            a = b = c
        if max(a, b, c) < turn:
            some.append((far + 3 * (a + b + c), i, j))
    taken, link = set(), {}
    for _, i, j in sorted(some):
        if i not in taken and j not in taken:
            taken |= {i, j}
            link[i], link[j] = j, i
    out, done = [], set()
    for k in range(len(lines)):
        if k in done:
            continue
        # Back to where the chain begins, then along it.
        e, seen = 2 * k, {k}
        while e in link and link[e] // 2 not in seen:
            e = link[e] ^ 1
            seen.add(e // 2)
        parts, clear, at_ = [], [], e
        while True:
            i = at_ // 2
            done.add(i)
            l = lines[i]
            parts.append(l.xy if at_ % 2 == 0 else l.xy[::-1])
            clear.append(l.clear if at_ % 2 == 0 else l.clear[::-1])
            nxt = link.get(at_ ^ 1)
            if nxt is None or nxt // 2 in done:
                break
            at_ = nxt
        out.append(Line(np.concatenate(parts), np.concatenate(clear)))
    return out


def smooth(xy: np.ndarray, mm: float, step: float = 0.25, soft: float = 0.8) -> np.ndarray:
    """The line at even steps of so many millimetres, without the tremble of single points."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))] * mm
    keep = np.r_[True, np.diff(s) > 1e-6]
    s, xy = s[keep], xy[keep]
    if len(s) < 4 or s[-1] < 3 * step:
        return xy
    t = np.linspace(0, s[-1], max(4, int(round(s[-1] / step)) + 1))
    p = np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])]
    k = soft / step
    n = int(3 * k)
    ends = lambda a: np.r_[2 * a[0] - a[n:0:-1], a, 2 * a[-1] - a[-2 : -n - 2 : -1]] if len(a) > n + 1 else np.pad(a, n, mode="edge")
    w = np.exp(-0.5 * (np.arange(-n, n + 1) / k) ** 2)
    return np.c_[np.convolve(ends(p[:, 0]), w / w.sum(), "valid"), np.convolve(ends(p[:, 1]), w / w.sum(), "valid")]


def read(a: np.ndarray, xy: np.ndarray) -> np.ndarray:
    g = xy.astype(np.float32).reshape(-1, 1, 2)
    return np.concatenate([cv2.remap(a.astype(np.float32), g[i : i + 30000], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(g[i : i + 30000]), -1) for i in range(0, max(1, len(g)), 30000)])


def hairs(v: Veil, least: float = 3.0, out: float = 0.4, most: float = 32.0) -> list[Line]:
    """The single hairs outside the packed hair of a picture, those longer than so many millimetres."""
    on, clear, n, off = ridges(v.dark, size_of(v.mm))
    on &= (v.far > out) & (v.far < most) & v.near
    lines = joined(follow(on, clear, n, off, max(0.004, 1.1 * v.noise), max(0.010, 2.4 * v.noise)), v.mm)
    return [Line(l.xy, l.clear) for l in lines if l.long(v.mm) > least]


def crossed(v: Veil, lines: list[Line], rings_: tuple = RINGS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where hairs cross the lines that run so many millimetres outside the packed hair (number of the line, x, y), and those lines themselves, piece by piece (number, x, y,
    millimetres). And the points that count at all: those nearer to hair than to face or clothes."""
    h, w = v.far.shape
    rim = max(3, int(round(1.0 / v.mm)))
    good = v.near.copy()
    good[:rim] = good[-rim:] = good[:, :rim] = good[:, -rim:] = False
    along, cross = [np.zeros((0, 4))], [np.zeros((0, 3))]
    for i, d in enumerate(rings_):
        c, _ = cv2.findContours((v.far >= d).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for q in c:
            q = q[:, 0]
            if len(q) < 4:
                continue
            p = np.r_[q, q[:1]].astype(np.float64)
            soft = np.c_[np.convolve(np.r_[p[-4:-1, 0], p[:, 0], p[1:4, 0]], np.ones(7) / 7, "valid"), np.convolve(np.r_[p[-4:-1, 1], p[:, 1], p[1:4, 1]], np.ones(7) / 7, "valid")]
            step = np.hypot(*np.diff(soft, axis=0).T) * v.mm
            k = good[q[:, 1], q[:, 0]]
            along.append(np.c_[np.full(k.sum(), i), q[k], step[k]])
    for l in lines:
        p = smooth(l.xy, v.mm)
        f, at = read(v.far, p)[:, 0], np.rint(p).astype(int).clip(0, [w - 1, h - 1])
        k = np.flatnonzero(good[at[:, 1], at[:, 0]])
        for i, d in enumerate(rings_):
            # A hair that runs along the line and trembles about it crosses it once.
            side = np.where(f[k] > d + 0.15, 1, np.where(f[k] < d - 0.15, -1, 0))
            sure = np.flatnonzero(side)
            m = sure[1:][side[sure[1:]] != side[sure[:-1]]]
            cross.append(np.c_[np.full(len(m), i), p[k[m]]])
    return np.concatenate(cross), np.concatenate(along), good


def rings(v: Veil, lines: list[Line], place: np.ndarray, rings_: tuple = RINGS) -> dict:
    """What is counted, for each place: how long the packed outline is, how many hairs cross the line so many millimetres outside it, for each centimetre of that line, and how dark
    the ground looks between two of those lines."""
    cross, along, good = crossed(v, lines, rings_)
    n, m, out = len(rings_), len(PLACES), {}
    at = lambda a: place[tuple(np.rint(a[:, 2:0:-1]).astype(int).clip(0, np.array(place.shape) - 1).T)]
    many, long = np.zeros((n, m)), np.zeros((n, m))
    np.add.at(many, (cross[:, 0].astype(int), at(cross)), 1)
    np.add.at(long, (along[:, 0].astype(int), at(along)), along[:, 3] / 10)
    for p, name in enumerate(PLACES):
        dark = []
        for a, b in zip(rings_, rings_[1:]):
            k = good & (place == p) & (v.far >= a) & (v.far < b)
            dark.append(float(v.dark[k].mean()) if k.sum() * v.mm**2 > 20 else None)
        out[name] = {"outline_cm": round(float(long[0, p]), 1), "cross": [float(c / l) if l > 2 else None for c, l in zip(many[:, p], long[:, p])], "dark": dark,
                     "crossings": many[:, p].tolist(), "line_cm": long[:, p].round(2).tolist()}
    return out


def whole(parts: dict) -> dict:
    """The same for all places together."""
    got = [p for p in parts.values() if sum(p["line_cm"]) > 0]
    line, cross = np.sum([p["line_cm"] for p in got], 0), np.sum([p["crossings"] for p in got], 0)
    return {"outline_cm": round(float(line[0]), 1), "cross": [float(c / m) if m > 2 else None for c, m in zip(cross, line)]}


def ink(v: Veil, lines: list[Line], reach: float = 0.5) -> list[dict]:
    """How much darkness each hair leaves, across it, in millimetres of thick hair; its colour; how it lies to the outline and how it bends. Only where no other hair is near."""
    busy = np.zeros(v.dark.shape, np.uint16)
    for k, l in enumerate(lines):
        cv2.polylines(busy, [np.rint(l.xy).astype(np.int32)], False, k + 1, 1)
    gx, gy = cv2.Sobel(v.far, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(v.far, cv2.CV_32F, 0, 1, ksize=5)
    out, t = [], np.arange(-int(np.ceil(1.6 * reach / v.mm)), int(np.ceil(1.6 * reach / v.mm)) + 1) * v.mm
    middle, side = np.abs(t) <= reach, np.abs(t) > reach
    for k, l in enumerate(lines):
        p = smooth(l.xy, v.mm)
        if len(p) < 8:
            continue
        d = np.gradient(p, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        n = np.c_[-d[:, 1], d[:, 0]]
        q = p[:, None] + n[:, None] * (t / v.mm)[None, :, None]
        ids = busy[tuple(np.rint(q).astype(int).clip(0, [busy.shape[1] - 1, busy.shape[0] - 1]).reshape(-1, 2).T[::-1])].reshape(len(p), -1)
        free = ((ids == 0) | (ids == k + 1)).all(1) & (read(v.far, p)[:, 0] > 1.0)
        far = read(v.far, p)[:, 0]
        turn = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        g = np.c_[read(gx, p), read(gy, p)]
        lean = np.degrees(np.arcsin(np.clip((g * d).sum(1) / np.maximum(np.linalg.norm(g, axis=1), 1e-9), -1, 1)))
        row = {"k": k, "long": float((len(p) - 1) * 0.25), "far": float(far.max()), "bend": float(np.median(np.abs(np.gradient(turn)) / 0.25)), "lean": float(np.median(np.abs(lean))), "at": p[len(p) // 2].tolist(), "free": int(free.sum())}
        if free.sum() >= 6:
            each = np.stack([read(v.each[..., c], q[free].reshape(-1, 2)).reshape(-1, len(t)) for c in range(3)], -1)
            each = each - each[:, side].mean(1, keepdims=True)
            sum_ = np.median(each[:, middle].sum(1) * v.mm, axis=0)
            row |= {"ink": float(sum_ @ v.tint / (v.tint @ v.tint)), "tint": sum_.tolist()}
        out.append(row)
    return out


# ------------------------------------------------------------------ all round the head


@dataclass
class View:
    """One picture of the head, with the camera that took it."""

    name: str
    veil: Veil
    lines: list[Line]
    turn: np.ndarray  # rows: the picture's right, up and towards the viewer, in the head's space
    middle: np.ndarray  # the middle of the skull, in picture points

    def head(self, xy: np.ndarray) -> np.ndarray:
        """Millimetres from the middle of the skull, along the head's own axes, for points as far away as that middle."""
        d = (np.asarray(xy, float).reshape(-1, 2) - self.middle) * self.veil.mm
        return np.c_[d[:, 0], -d[:, 1]] @ self.turn[:2]


def views(character: str) -> list[View]:
    """Every picture there is of this person's head with hair, taken apart. The same pictures, cameras and outlines as `hair.py` uses."""
    from . import hair, hair_round, hair_scalp
    from .hair_head import Head, Portrait

    glb = hair.ROOT / "web/public/actors" / character / "character.glb"
    cache = hair.ROOT / "workspace/studies/hair" / hair.person_of(character)
    d, head = hair.pictures_of(character), Head(glb)
    about = json.loads((hair.OUT / character / "hair.json").read_text())["scalp"]
    find = hair_scalp.find_hair
    seen = {} if d["round_"].get("front") else {"front": find(head, Portrait.of(head, d["portrait"], cache / f"landmarks_{d['portrait'].stem}.npz"))}
    seen |= hair_round.look_round(head, d["round_"], cache, find)
    out = []
    for name, s in seen.items():
        shot, (x0, y0, x1, y1) = s.shot, s.box
        im = np.asarray(Image.open(d["round_"].get(name, d["portrait"])).convert("RGB"))[y0:y1, x0:x1]
        # What is neither ground nor hair is the rest of her, but for the narrow rim along the hair where the veil itself darkens the ground.
        rest = cv2.morphologyEx(s.skin.astype(np.uint8), cv2.MORPH_OPEN, disc(0.5, 5.0)) > 0
        part = np.where(s.hair, HAIR, np.where(rest, 3, 0)).astype(np.uint8)
        part = cv2.resize(part, im.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        middle = np.array(about["middle"], float)[None]
        deep = float(((middle - shot.centre) @ shot.turn[2:].T)[0, 0])  # metres nearer than the point the camera was fitted round
        mm = 1e3 * (1 - shot.q[6] * deep) / np.exp(shot.q[3])
        if mm < FINE:
            wide = int(round(im.shape[1] * mm / FINE))
            f = im.shape[1] / wide
            im, part = (cv2.resize(a, (wide, int(round(a.shape[0] / f))), interpolation=k) for a, k in ((im, cv2.INTER_AREA), (part, cv2.INTER_NEAREST)))
        else:
            f = 1.0
        v = ready(im, part, mm * f)
        out.append(View(name, v, hairs(v), shot.turn, (shot.camera(shot.q, middle, shot.centre)[0] - [x0, y0] + 0.5) / f - 0.5))
    return out


# ------------------------------------------------------------------ from pictures to hairs on a head

CHART = (16, 10)  # places round the head, and from the top to the ends
FINE_RINGS = (1.5, 3.0, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0)
TALL = (2.0, 3.5, 5.5, 8.0, 11.0, 15.0, 20.0, 27.0)  # mm: how far out hairs run, in classes
ROUND_MM = 100.0  # how round a head of hair is, across the line of sight
THROWS = 4  # how many other throws of the dice are tried at the end
LANDS = 0.75  # share of the hairs that come back to the mass; the others end in the air


def chart(p: np.ndarray, lowest: float) -> tuple[np.ndarray, np.ndarray]:
    """Where on the head a point lies, for points in mm from the middle of the skull: how far round (0 in front, a quarter on the person's left) and how far down (0 on top, .5 at
    the height of the middle, 1 at the lowest ends). The same in stray_lay.js."""
    x, y, z = np.asarray(p, float).T
    return np.arctan2(x, z) / (2 * np.pi) % 1, np.where(y > 0, np.arctan2(np.hypot(x, z), y) / np.pi, 0.5 + 0.5 * np.minimum(1, y / min(-1.0, lowest)))


def spread(at: tuple, weight: np.ndarray, soft: tuple = (0.06, 0.06)) -> np.ndarray:
    """Sums over the chart, each point counting for the places near it."""
    turn, down = (np.arange(CHART[0]) + 0.5) / CHART[0], (np.arange(CHART[1]) + 0.5) / CHART[1]
    a = np.abs(at[0][:, None] - turn[None])
    a = np.exp(-0.5 * (np.minimum(a, 1 - a) / soft[0]) ** 2)
    b = np.exp(-0.5 * ((at[1][:, None] - down[None]) / soft[1]) ** 2)
    return np.einsum("n,nt,nd->td", weight, a, b)


def tally(seen: list[View], lowest: float, rings_: tuple = FINE_RINGS) -> tuple[np.ndarray, np.ndarray]:
    """Hairs that cross the lines round the packed hair, and centimetres of those lines, all round the head."""
    many, long = np.zeros((len(rings_), *CHART)), np.zeros((len(rings_), *CHART))
    for v in seen:
        cross, along, _ = crossed(v.veil, v.lines, rings_)
        for i in range(len(rings_)):
            c, a = cross[cross[:, 0] == i], along[along[:, 0] == i]
            many[i] += spread(chart(v.head(c[:, 1:3]), lowest), np.ones(len(c)))
            long[i] += spread(chart(v.head(a[:, 1:3]), lowest), a[:, 3] / 10)
    return many, long


def counted(seen: list[View]) -> dict:
    """How many hairs cross each centimetre of those lines; what no picture shows is filled in from its neighbours."""
    low = sorted(float(np.percentile(v.head(np.argwhere(v.veil.pack & v.veil.near)[::97, ::-1])[:, 1], 1)) for v in seen)
    lowest = float(np.median(low[: max(1, len(low) // 3 + 1)]))
    many, long = tally(seen, lowest)
    band = many.sum(1, keepdims=True) / np.maximum(long.sum(1, keepdims=True), 1e-6)  # all round at that height
    return {"lowest": lowest, "cross": (many + 4 * band) / (long + 4)}


def crossings() -> np.ndarray:
    """How often one hair to the square centimetre crosses a centimetre of each line, for each class of TALL. On a round head a hair that stands H out is seen more than d outside
    the outline as long as it grows within sqrt(2 R (H - d)) of it, to either side. A hair that lands again crosses the line twice."""
    H, d = np.array(TALL)[None], np.array(FINE_RINGS)[:, None]
    return np.where(H > d, 2 * np.sqrt(2 * ROUND_MM * np.maximum(H - d, 0)), 0) / 10 * (1 + LANDS)


def grown(cross: np.ndarray) -> np.ndarray:
    """Hairs to the square centimetre in each class of TALL that are counted so in pictures."""
    from scipy.optimize import nnls

    H, a = np.array(TALL), crossings()
    out = np.zeros((len(H), *cross.shape[1:]))
    calm = 0.15 * np.diff(np.eye(len(H)), 2, axis=0) * H[None, 1:-1].T  # neighbouring classes do not differ wildly
    for t, u in np.ndindex(cross.shape[1:]):
        c = cross[:, t, u]
        w = 1 / np.sqrt(np.maximum(c, 0.05))
        out[:, t, u] = nnls(np.vstack([a * w[:, None], calm]), np.r_[c * w, np.zeros(len(calm))])[0]
    for i in range(3, -1, -1):  # low ones cannot be counted singly, but there are not fewer of them than of those that run further out
        out[i] = np.maximum(out[i], out[i + 1])
    return out


BANDS = (2.0, 5.0, 10.0, 15.0, 40.0)  # hairs that run out this far, mm, look much the same
SHARES = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
SHARP = 0.26  # mm: how wide a single hair looks in a photograph at its full size, its darkness summed across it by the darkest there


def seen_light(dark: np.ndarray) -> np.ndarray:
    """The light that comes from something this much darker than a white wall in the picture, the film curve undone."""
    from .film import scene

    c = np.clip(1 - np.asarray(dark, float), 0.02, 0.98)
    return scene(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def coloured(rows: list[dict]) -> tuple[list[float], list[float]]:
    """How dark the finest hairs are in red, green and blue, and how much more light of each comes from the stronger ones: those are as red as the hair, the finest nearly grey."""
    fine, strong = ([np.array(r["tint"]) / r["ink"] for r in rows if "ink" in r and r["far"] > 5 and r["free"] >= 8 and a < r["ink"] < b] for a, b in ((0.008, 0.025), (0.05, 0.2)))
    if len(fine) < 12:
        return [0.6, 0.65, 0.7], [1.0, 1.0, 1.0]
    fine = np.median(fine, 0)
    return fine.round(3).tolist(), (seen_light(np.median(strong, 0)) / seen_light(fine)).round(3).tolist() if len(strong) > 11 else [1.0, 1.0, 1.0]


def looks(seen: list[View], lowest: float) -> dict:
    """How dark, how long and how coloured single hairs are, by how far they run out and by where on the head."""
    rows = [r | {"thick": v.veil.tint, "on": chart(v.head(r["at"]), lowest)} for v in seen for r in ink(v.veil, v.lines, 0.8) if "ink" in r and r["free"] >= 8]
    out = {"reach": list(BANDS[1:]), "ink": [], "n": []}
    most = 2.5 * float(np.median([r["ink"] for r in rows if r["ink"] > 0.004]))  # darker ones are several hairs that lie together: locks, which hair.py makes
    every, rows = rows, [r for r in rows if 0.004 < r["ink"] < most]
    for a, b in zip(BANDS, BANDS[1:]):
        k = np.array([r["ink"] for r in rows if a <= r["far"] < b])
        out["ink"].append(np.quantile(k, SHARES).round(4).tolist() if len(k) > 9 else out["ink"][-1])
        out["n"].append(len(k))
    at, dark = tuple(np.concatenate([r["on"][i] for r in rows]) for i in (0, 1)), np.log([r["ink"] for r in rows])
    out["dark"] = np.exp(spread(at, dark - dark.mean()) / (spread(at, np.ones(len(rows))) + 5))
    far = [r for r in rows if r["far"] > 5]
    # Hairs seen whole, from where they leave the others to where they come back. The longer one is, the more often others that cross it cut it in two, which draws the middle of
    # these down by about the square of their spread; and nearly a quarter of each lies hidden at its two ends.
    full = [((len(smooth(l.xy, v.veil.mm)) - 1) * 0.25 / off.max()) for v in seen for l in v.lines if (off := read(v.veil.far, l.xy)[:, 0]).max() > 4 and max(off[0], off[-1]) < 2]
    full = np.log(full) if len(full) > 11 else np.log(3.2) + 0.5 * np.array([-1.0, 1.0])
    out["times"], out["apart"] = float(np.exp(np.median(full) + full.std() ** 2) / 0.78), float(full.std())
    out["lean"] = np.quantile([r["lean"] for r in far], (0.25, 0.5, 0.75)).round(0).tolist()
    out["tint"], out["warm"] = coloured(every)
    return out


def across(v: Veil, deep: float = 6.0) -> float:
    """Single light hairs that lie across the run of the hair, inside its outline: centimetres of them to the square centimetre."""
    grey = cv2.GaussianBlur(np.log(np.maximum(1.02 - v.dark, 0.02)), (0, 0), 0.5)
    fine = grey - cv2.GaussianBlur(grey, (0, 0), 1.2 / v.mm)
    inside = cv2.distanceTransform((v.pack & v.near).astype(np.uint8), cv2.DIST_L2, 5) * v.mm > deep
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    J = [cv2.GaussianBlur(a, (0, 0), 3 / v.mm) for a in (gx * gx, gx * gy, gy * gy)]
    run = 0.5 * np.arctan2(2 * J[1], J[0] - J[2]) + np.pi / 2
    on, clear, n, off = ridges(fine.astype(np.float32), size_of(v.mm))
    long = 0.0
    for l in follow(on & inside, clear, n, off, 0.03, 0.08):
        p = smooth(l.xy, v.mm)
        if len(p) < 17:
            continue
        d, at = np.gradient(p, axis=0), np.rint(p).astype(int).clip(0, [grey.shape[1] - 1, grey.shape[0] - 1])
        turn = np.abs((np.arctan2(d[:, 1], d[:, 0]) - run[at[:, 1], at[:, 0]] + np.pi / 2) % np.pi - np.pi / 2)
        long += 0.025 * float((turn > np.radians(25)).sum())
    return long / max(1e-3, inside.sum() * v.mm**2 / 100)


def told_apart(at: np.ndarray, shape: tuple) -> np.ndarray:
    """The three places in a portrait: at = which way is up, and the eyes and the chin, in picture points."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    e, c = ((x - p[0]) * at[0][0] + (y - p[1]) * at[0][1] for p in at[1:])
    return np.where(e > 0, 0, np.where(c > 0, 1, 2)).astype(np.uint8)


def measured(character: str) -> dict:
    """All that the pictures say about this person's loose hairs."""
    from . import hair

    seen, lit = views(character), json.loads((hair.OUT / character / "hair.json").read_text())["scalp"]["colour"]  # on top of the others a hair lies in full light
    c = counted(seen)
    look = looks(seen, c["lowest"])
    return {"character": character, "chart": list(CHART), "reach": list(TALL), "cross": c["cross"].round(3).tolist(), "density": grown(c["cross"]).round(4).tolist(),
            "ink": {"reach": look["reach"], "shares": list(SHARES), "of": look["ink"]}, "times": round(look["times"], 2), "apart": round(look["apart"], 2), "free": round(1 - LANDS, 2),
            "wild": [0.9, 0.6, 0.6], "over": 0.5, "least_mm": 14, "most_mm": 130, "wide_mm": SHARP, "tint": look["tint"], "warm": look["warm"], "colour": [0.125, 0.082, 0.056], "lit": [round(1.4 * x, 4) for x in lit], "dark": look["dark"].round(3).ravel().tolist(), "lowest_mm": round(c["lowest"], 1), "pictures": {"views": [v.name for v in seen], "hairs": [len(v.lines) for v in seen], "lean_deg": look["lean"], "n": look["n"]}}


def on_page(said: dict) -> dict:
    return {k: v for k, v in said.items() if k not in ("cross", "beside")} | {"density": [np.ravel(d).tolist() for d in said["density"]], "version": FORM}


def kept(character: str) -> Path:
    from . import hair

    return hair.ROOT / "workspace/studies/hair" / hair.person_of(character) / "stray.json"


def write(character: str, said: dict) -> Path:
    """All that was measured, for the next time, and what the page reads."""
    from . import hair

    page = hair.OUT / f"{character}-stray" / "stray.json"
    for path, what in ((kept(character), said), (page, on_page(said))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".new").write_text(json.dumps(what))
        os.replace(path.with_suffix(".new"), path)
    return page


# ------------------------------------------------------------------ beside the photographs

PORTRAITS = ("hair_front", "hair_front_west", "hair_front_east")
SHOW = """async n=>{beside.hold(true);await beside.show(n,{light:'Photograph'});const s=beside.stage,c=s.camera,e=s.eyeRest,p=v=>{const q=s.follow('Head',v).project(c);return [(q.x+1)/2,(1-q.y)/2]},m=s.others.hair.long.uniforms.skullMiddle.value.toArray();
  return {eyes:p([e[0],e[1],e[2]]),chin:p([e[0],e[1]-.095,e[2]]),middle:p(m)}}"""
DRAW = """async([said,ink,high])=>{const s=beside.stage.others.hair.stray;if(said){Object.assign(s.said,said);await s.lay()}s.uniforms.strayInk.value=ink;beside.settle(.3);const q=beside.pair(high);s.uniforms.strayInk.value=1;
  return [q.photo.toDataURL('image/png'),q.ours.toDataURL('image/png')]}"""


def strengths(seen: list[View], lowest: float, under: list[View] | None = None) -> tuple[tuple, np.ndarray]:
    """Where on the head single hairs fly, and what each takes from the light of the wall in red, green and blue: darkness times width, mm. under: the same pictures without the
    loose hairs of the page, to leave out what the locks show by themselves."""
    on, much = [], []
    for i, v in enumerate(seen):
        rows = ink(v.veil, v.lines, 0.8)
        only = {r["k"]: r for r in ink(replace(v.veil, each=v.veil.each - under[i].veil.each), v.lines, 0.8)} if under else {}
        for r in rows:
            if "ink" in r and r["free"] >= 8 and r["far"] > 2 and (not under or sum(only[r["k"]].get("tint", [0])) > 0.7 * sum(r["tint"])):
                on.append(np.array(chart(v.head(r["at"]), lowest)).ravel())
                much.append(r["tint"])
    much, on = np.array(much).reshape(-1, 3), np.array(on).reshape(-1, 2)
    s = much.mean(1)
    most = 2.5 * np.median(s[s > 0.003]) if (s > 0.003).any() else 1.0  # darker ones are several that lie together
    k = (s > 0.003) & (s < most)
    return (on[k, 0], on[k, 1]), much[k]


def stronger(hers: tuple, ours: tuple) -> np.ndarray:
    """How many times as strong hers are, at each place of the chart; where few are seen, what holds for all of them."""
    (a, s), (b, t) = hers, ours
    s, t = np.log(s.mean(1)), np.log(t.mean(1))
    n, m = spread(a, np.ones(len(s))), spread(b, np.ones(len(t)))
    least, all_ = np.minimum(n, m), s.mean() - t.mean()
    here = spread(a, s) / np.maximum(n, 1e-6) - spread(b, t) / np.maximum(m, 1e-6)
    return np.exp(all_ + (here - all_) * least / (least + 3))


def fit(character: str, said: dict, rounds: int = 3, high: int = 1200, photos: tuple = PORTRAITS, extra: str = "", folder: Path | None = None, prepare=None, told=print, as_it_is: bool = False) -> dict:
    """The page's own pictures beside hers, counted the same way, until as many hairs fly there as in hers. The page has to be running; hair_even's part finder needs a graphics card.
    as_it_is: only count what the page shows by itself."""
    import base64
    import io

    from playwright.sync_api import sync_playwright

    from . import hair
    from .hair_even import which

    book = json.loads((hair.ROOT / "web/public/actors" / character / "targets.json").read_text())
    photos = tuple(k for n in photos for k in book if k == n or k.endswith("_" + n))  # the one from the front may carry the person's name
    if not photos:
        raise SystemExit(f"{character} has no portrait with hair in targets.json; portrait.py puts it there")
    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
    open_ = lambda url: np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))
    line = lambda a, k=2: " ".join("  -  " if v is None else f"{v:5.{k}f}" for v in a)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling"])
        try:
            page = b.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
            page.on("console", lambda m: told("page:", m.text[:900]) if m.type == "error" and "404" not in m.text else None)
            if prepare:
                prepare(page)
            page.goto(f"http://127.0.0.1:5173/lab/beside.html?c={character}&photo={photos[0]}&light=Photograph&high={high}&keep=1{extra}", wait_until="domcontentloaded")
            page.wait_for_function("document.title.endsWith('beside the photograph')", timeout=300_000)
            at, first = [], []
            for n in photos:
                at.append(page.evaluate(SHOW, n))
                first.append([open_(u) for u in page.evaluate(DRAW, [None, 0, high])])
            parts = which([im for two in first for im in two])
            place = []

            def taken(im: np.ndarray, part: np.ndarray, i: int) -> View:
                c, (h, w) = book[photos[i]]["camera"], im.shape[:2]
                v = ready(im, part, 2e3 * c["metres_away"] * np.tan(np.radians(c["fov_y_deg"] / 2)) / h)
                return View(photos[i], v, hairs(v), np.array([c["right"], c["up"], c["back"]]), np.array(at[i]["middle"]) * [w, h])

            for q, two in zip(at, first):
                h, w = two[0].shape[:2]
                e, c = np.array(q["eyes"]) * [w, h], np.array(q["chin"]) * [w, h]
                place.append(told_apart(((e - c) / np.linalg.norm(e - c), e, c), (h, w)))
            hers, bare = ([taken(two[k], parts[2 * i + k], i) for i, two in enumerate(first)] for k in (0, 1))
            low = said["lowest_mm"]
            per = lambda t: (t[0] + 2 * t[0].sum(1, keepdims=True) / np.maximum(t[1].sum(1, keepdims=True), 1e-6)) / (t[1] + 2)
            (many, long), without = tally(hers, low), per(tally(bare, low))
            mean = lambda a: (a * long).sum((1, 2)) / np.maximum(long.sum((1, 2)), 1e-6)  # over what these pictures show, for each line
            # Where these portraits show nothing, what all the pictures together said, brought to the same measure: in a larger picture more is found.
            round_ = np.array(said["cross"]) * (many.sum((1, 2)) / np.maximum((np.array(said["cross"]) * long).sum((1, 2)), 1e-6))[:, None, None]
            want = np.maximum((many + 2 * round_) / (long + 2) - without, 0)
            # Heights count from where the hair one sees ends. The locks' own surface lies elsewhere by as much as lines of sight along that edge pass outside or inside it.
            lift, on = [], []
            lit = []
            for v, n in zip(bare, photos):
                page.evaluate(SHOW, n)
                lit.append(page.evaluate("()=>beside.stage.others.hair.stray.lit()"))
                _, edge, _ = crossed(v.veil, [], (0.5,))
                edge = edge[:: max(1, len(edge) // 300), 1:3]
                h, w = v.veil.far.shape
                lift.append(np.array(page.evaluate("at=>beside.stage.others.hair.stray.passes(at)", (edge / [w, h]).tolist())) - 0.5)
                on.append(chart(v.head(edge), low))
            lift, on = np.concatenate(lift), tuple(np.concatenate([o[i] for o in on]) for i in (0, 1))
            near = np.abs(lift - np.median(lift)) < 12
            on = tuple(o[near] for o in on)
            table = (spread(on, lift[near]) + 4 * np.median(lift)) / (spread(on, np.ones(near.sum())) + 4)
            # As dark before the wall as in the photographs, in the light that falls on them here.
            said = said if as_it_is else {**said, "lift": table.round(2).ravel().tolist(), "colour": (seen_light(said["tint"]) / np.mean(lit, 0)).round(4).tolist()}
            told("  the hair ends so many mm outside the locks' surface:", line(np.quantile(lift, (0.1, 0.25, 0.5, 0.75, 0.9)), 1), "| by height, top to ends", line(table.mean(0), 1))
            best, strong_ = None, strengths(hers, low)
            finds = np.ones(len(FINE_RINGS))  # how much of what is asked for is found: hairs hide each other
            beside = {}

            lies = [float(np.mean([across(v.veil) for v in s])) for s in (hers, bare)]

            def note(kind: str, seen: list[View]) -> None:
                for i, v in enumerate(seen):
                    r = rings(v.veil, v.lines, place[i])
                    q = [x["ink"] for x in ink(v.veil, v.lines) if x["far"] > 5 and "ink" in x]
                    beside.setdefault(photos[i], {})[kind] = r | {"all": whole(r), "ink": np.quantile(q, (0.25, 0.5, 0.75)).round(3).tolist() if q else None}

            note("hers", hers)
            note("without", bare)
            last = 0 if as_it_is else rounds + THROWS
            for k in range(last + 1):
                if k > rounds:  # nearer than chance allows the numbers cannot come; so other throws of the dice with the best of them
                    said = {**best[1], "seed": 5 + k - rounds}
                elif k:
                    said = {**said, "over": round(float(np.clip(said["over"] * np.clip((max(lies[0] - lies[1], 0) + 0.02) / (max(cover - lies[1], 0) + 0.02), 0.5, 2), 0.1, 1)), 3)}
                    said = {**said, "density": grown(aim / finds[:, None, None]).round(4).tolist()}
                ours, new = [], None if as_it_is else on_page(said)
                for i, n in enumerate(photos):
                    page.evaluate(SHOW, n)
                    im = open_(page.evaluate(DRAW, [new if i == 0 else None, 1, high])[1])
                    ours.append(taken(im, parts[2 * i + 1], i))
                    if folder:
                        folder.mkdir(parents=True, exist_ok=True)
                        for name, a in (("now", im), ("photo", first[i][0]), ("bare", first[i][1])):
                            Image.fromarray(a).save(folder / f"{n}_{name}.png")
                note("ours", ours)
                told(f"round {k}:", page.evaluate("beside.stage.others.hair.stray.count"), "hairs")
                if k in (0, last):
                    for n, r in beside.items():
                        for p_ in (*PLACES, "all"):
                            told(f"  {n:16s} {p_:6s}", " | ".join(f"{w} {line(r[w][p_]['cross'][:4])}" + (f"  dark {line(r[w][p_]['dark'][:3], 3)}" if p_ != "all" else f"  ink {r[w]['ink']}") for w in ("hers", "without", "ours")))
                due = mean(np.einsum("dh,htu->dtu", crossings(), np.array(said["density"])))
                there = per(tally(ours, low)) - without
                got = mean(there)
                if not k:
                    finds = np.clip(np.maximum(got, 0.02) / np.maximum(due, 0.02), 0.2, 1.5)
                    aim = np.einsum("dh,htu->dtu", crossings(), np.array(said["density"])) * finds[:, None, None]  # it goes on from what is there
                    aim = np.clip(aim, 0.1 * want, 4 * want)
                if k < rounds and not as_it_is:  # what still lacks, by line and, with less trust in so few hairs, by place
                    line_ = np.clip((mean(want) + 0.05) / (np.maximum(got, 0) + 0.05), 0.5, 2)[:, None, None]
                    spot = np.clip((want + 0.4) / (np.maximum(there, 0) + 0.4) / line_, 0.4, 2.5) ** (long / (long + 2))
                    push = line_**0.6 * spot**0.6
                    aim = np.clip(aim * np.where(push < 1, push**1.6, push**0.9), 0.1 * want, 4 * want)  # rather too few than too many
                # The best of the rounds stays: each centimetre of each line counts the same, at the crown, the sides and the ends for themselves, and too many weigh twice as much as too few.
                off = [(r["hers"][q]["line_cm"][i], np.log((o + 0.15) / (h + 0.15))) for r in beside.values() for q in PLACES for i in range(4) if (h := r["hers"][q]["cross"][i]) is not None and (o := r["ours"][q]["cross"][i]) is not None]
                miss, plain = (float(np.average([abs(x[1]) * (much if x[1] > 0 else 1) for x in off], weights=[x[0] for x in off])) for much in (2, 1))
                told(f"  off by {100 * (np.exp(plain) - 1):.0f}% in the middle, with too many counted double {100 * (np.exp(miss) - 1):.0f}%")
                mine = strengths(ours, low, bare)
                told("  darkness times width of a hair, 1/1000 mm, red green blue: hers", np.round(1000 * np.median(strong_[1], 0), 1), "ours", np.round(1000 * np.median(mine[1], 0), 1))
                if len(mine[1]) > 20:
                    here = np.minimum(spread(mine[0], np.ones(len(mine[1]))), spread(strong_[0], np.ones(len(strong_[1]))))
                    weak = float(np.average(np.abs(np.log(stronger(strong_, mine))), weights=here))
                    miss += weak
                    told(f"  strength off by {100 * (np.exp(weak) - 1):.0f}% by place")
                if best is None or miss < best[0]:
                    best = miss, {**said, "beside": {n: {w: {"cross": {p_: [None if x is None else round(x, 2) for x in r[w][p_]["cross"]] for p_ in (*PLACES, "all")}, "ink": r[w]["ink"]} for w in r} for n, r in beside.items()}}
                cover = float(np.mean([across(v.veil) for v in ours]))
                told(f"  across the hair, cm to the cm2: hers {lies[0]:.3f} without {lies[1]:.3f} ours {cover:.3f}, at {said['over']}")
                if k < rounds and not as_it_is and len(mine[1]) > 20:  # as strong at each place as hers
                    said = {**said, "dark": np.clip(np.reshape(said["dark"], CHART) * stronger(strong_, mine) ** 0.7, 0.3, 3).round(3).ravel().tolist()}
                told("  found, share of what should be:", line(finds), " wanted", line(mean(want)), " got", line(got))
            faults = page.evaluate("()=>[...(beside.features.said??[])]")
            if faults:
                raise RuntimeError(f"The page says: {faults}")
        finally:
            b.close()
    return best[1]


def off_by(r: dict, which: str = "ours") -> float:
    """How far the counts of one portrait are from hers in the middle, 0.5 for half as many again or as few; at the crown, the sides and the ends for themselves."""
    gone = [abs(np.log((o + 0.15) / (h + 0.15))) for q in PLACES for h, o in zip(r["hers"]["cross"][q][:4], r[which]["cross"][q][:4]) if h is not None and o is not None]
    return float(np.exp(np.mean(gone)) - 1) if gone else 0.0


def judged(beside: dict) -> list[str]:
    """What is wrong with the loose hairs on the page, beside the photographs. Nothing when all is well."""
    out = [f"{n}: {100 * off_by(r):.0f}% off by place, and without them {100 * off_by(r, 'without'):.0f}%" for n, r in beside.items() if off_by(r) > 0.8 * off_by(r, "without")]
    for i, mm in enumerate(RINGS[:3]):
        h, o = (float(np.mean([r[w]["cross"]["all"][i] or 0 for r in beside.values()])) for w in ("hers", "ours"))
        if not 2 / 3 <= (o + 0.05) / (h + 0.05) <= 4 / 3:
            out.append(f"{mm:.0f} mm outside the outline, all portraits together: {o:.2f} hairs to the centimetre, in the photographs {h:.2f}")
    return out


def tufted(character: str) -> bool:
    """Curly hair already has a loose outline, drawn by the page from its own locks. Single hairs over it would be too many, and they are thrown about by every curl of the lock they hang on."""
    from . import hair

    return json.loads((hair.OUT / character / "hair.json").read_text()).get("scalp", {}).get("curls", 0) > CURLY


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("character")
    a.add_argument("--beside", action="store_true", help="only the second step: the page's pictures beside the portraits, until as many hairs fly there as in them")
    a.add_argument("--rounds", type=int, default=6)
    a.add_argument("--check", action="store_true", help="only count what the page shows now, write nothing, and end with 1 when it is too far from the photographs")
    a.add_argument("--extra", default="", help="more of the page's address")
    a.add_argument("--out", type=Path, help="a folder for the pictures")
    o = a.parse_args()
    if tufted(o.character):
        print("This hair curls so much that whole tufts of it stand off (tufts in web/lab/hair/long.js). The page lays no single hairs over that.")
        if not o.check:
            from . import hair

            page = hair.OUT / f"{o.character}-stray" / "stray.json"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(json.dumps({"character": o.character, "tufted": True, "version": FORM}))
        return 0
    if o.check:
        faults = judged(fit(o.character, json.loads(kept(o.character).read_text()), extra=o.extra, folder=o.out, as_it_is=True)["beside"])
        print("\n".join(["Loose hairs:"] + ["  " + f for f in faults]) if faults else "Loose hairs: within the limits.")
        return int(bool(faults))
    if o.beside:
        said = fit(o.character, json.loads(kept(o.character).read_text()), o.rounds, extra=o.extra, folder=o.out)
    else:
        said = measured(o.character)
        print("measured in", ", ".join(f"{n} {k}" for n, k in zip(said["pictures"]["views"], said["pictures"]["hairs"])))
    print("written:", write(o.character, said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
