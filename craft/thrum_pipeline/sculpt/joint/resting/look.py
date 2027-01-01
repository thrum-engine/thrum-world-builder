"""Whether the lines of a face lie on the page where they lie in the portraits, and are as strong. Both are laid flat, seen by the same camera under the same lamps; light and shade are averaged
along each line, which takes freckles and pores out of it, and only what is broader than the pores' relief counts. A part of the face is right when its lines lie within a millimetre and are
80 to 105 % as strong as in the portrait."""

from __future__ import annotations

import cv2
import numpy as np

from ..close.face import BROWS, CUT, LIDS, LIPS, OVAL, away
from .flat import Skin, even
from .lines import along, beside
from .solve import HANDOVER

OFF = 1.0  # mm a line may lie beside its own
STRONG = (0.80, 1.05)
BROAD = 12.0  # mm: what changes more slowly is the sculpt's
ENOUGH = 40.0  # mm2 of skin beside lines that a part needs to be judged
PARTS = ("under the eyes", "lids", "beside the nose", "smile lines", "corners of the mouth", "under the lip", "forehead")
NECK = len(PARTS) + 1
WINGS = ((48, 64, 129), (278, 294, 358))
CORNERS = (61, 291)
BELOW = (146, 91, 181, 84, 17, 314, 405, 321, 375)


def parts(shape: tuple[int, int], q: np.ndarray, mm: float) -> np.ndarray:
    """Which part of the face every pixel of a picture belongs to: 1 for the first of PARTS and so on, NECK for the neck, 0 for the rest. q: the landmarks in it."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32) * mm
    p = q.astype(np.float32) * mm
    to = lambda c: np.hypot(x - c[0], y - c[1])
    up = p[152] - p[10]
    low = (x * up[0] + y * up[1]) / np.linalg.norm(up)  # mm down the face
    at = lambda i: float(p[i] @ up / np.linalg.norm(up))
    out = np.zeros(shape, np.uint8)
    oval = away(shape, q, OVAL, mm, False)
    out[(oval > 0) & (low > at(152) - 2)] = NECK
    out[(oval < 0.1) & (low < min(at(b[2]) for b in BROWS) - 2)] = 7
    for wing, corner in zip(WINGS, CORNERS):
        a = p[list(wing)].mean(0)
        b = p[corner] + 0.35 * (p[corner] - p[list(CORNERS)].mean(0))
        t = np.clip(((x - a[0]) * (b - a)[0] + (y - a[1]) * (b - a)[1]) / max(float((b - a) @ (b - a)), 1e-6), 0, 1)
        out[np.hypot(x - a[0] - t * (b - a)[0], y - a[1] - t * (b - a)[1]) < 14] = 4
    out[(np.min([to(p[i]) for i in BELOW], 0) < 13) & (away(shape, q, LIPS, mm) > 0)] = 6
    for i in CORNERS:
        out[to(p[i]) < 7] = 5
    for wing in WINGS:
        out[np.min([to(p[i]) for i in wing], 0) < 5] = 3
    for lid, brow in zip(LIDS, BROWS):
        middle, d = np.mean([at(i) for i in lid]), away(shape, q, lid, mm)
        out[(d < 15) & (low > middle)] = 1
        out[(d < 13) & (low <= middle) & (low > at(brow[2]))] = 2
    return out


def told(name: str, hers: np.ndarray, ours: np.ndarray, sure: np.ndarray, line: np.ndarray, way: np.ndarray, part: np.ndarray, skin: Skin) -> list[dict]:
    """hers, ours: the logarithm of light, laid flat. A row for every part of the face that has lines in this view."""
    texel = float(np.median(skin.mm[sure > 0.5]))
    by, way = beside(line, way, texel)
    w = np.where((by > 0.3) & (sure > 0.5), sure, 0).astype(np.float32)

    def bare(v: np.ndarray) -> np.ndarray:
        v = v - even(v, sure + 1e-4, CUT * BROAD / texel)
        return along(even(v, sure + 1e-4, CUT * HANDOVER / texel), np.clip(sure, 0, 1), way, texel)

    a, b = bare(hers), bare(ours)
    yy, xx = np.mgrid[0 : w.shape[0], 0 : w.shape[1]].astype(np.float32)
    rows = []
    for k, what in enumerate(PARTS, 1):
        m = w * (part == k)
        if float((m * skin.mm**2).sum()) < ENOUGH:
            continue
        on = m > 0
        ways, found = np.arange(-2, 2.01, 0.25, np.float32), []
        for d in ways:  # to the left of the line, seen along it
            dx, dy = -np.sin(way) * d, np.cos(way) * d
            u = dy / skin.up
            moved = cv2.remap(b, xx + (dx - skin.lean * u) / skin.right, yy - u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            p, q = a[on] - np.average(a[on], weights=m[on]), moved[on] - np.average(moved[on], weights=m[on])
            found.append(float((m[on] * p * q).sum() / np.sqrt((m[on] * p * p).sum() * (m[on] * q * q).sum() + 1e-12)))
        spread = lambda v: float(np.sqrt(np.average((v[on] - np.average(v[on], weights=m[on])) ** 2, weights=m[on])))
        off, strong = float(ways[int(np.argmax(found))]), spread(b) / max(spread(a), 1e-6)
        rows.append({"view": name, "part": what, "beside_mm": off, "alike": round(max(found), 2), "strength": round(strong, 2), "right": abs(off) <= OFF and STRONG[0] <= strong <= STRONG[1]})
    return rows


def table(rows: list[dict]) -> str:
    return "\n".join(f"{r['view']:6} {r['part']:22} {100 * r['strength']:4.0f} % as strong, {r['beside_mm']:+.2f} mm beside, alike {r['alike']:.2f}  {'' if r['right'] else 'OFF'}" for r in rows)
