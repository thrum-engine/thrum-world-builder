"""Find lip boundaries on the GNM rest mesh and in camera pixels."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import filmed

if TYPE_CHECKING:
    from .model import Skin


def lip_loop(skin: Skin) -> tuple[np.ndarray, np.ndarray]:
    """The line where closed lips meet, as two chains of skin points from the right corner to the left one: upper, lower."""
    g = {k: np.asarray(skin.groups[k]) > 0.5 for k in ("skin_exterior", "upper_lip", "lower_lip")}
    q = skin.quads[g["skin_exterior"][skin.quads].all(1)]
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    _, first, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    lip = g["upper_lip"] | g["lower_lip"]
    follow = {int(i): int(j) for i, j in e[first[count == 1]] if lip[i] and lip[j]}
    if not follow:
        raise ValueError("The rest shape has no lip boundary")
    x = skin.v0.numpy()
    right = min(follow, key=lambda i: x[i, 0])
    loop = [right]
    seen = {right}
    while (step := follow.get(loop[-1])) != right:
        if step is None or step in seen:
            raise ValueError("The lip boundary does not close")
        seen.add(step)
        loop.append(step)
    if len(loop) != len(follow):
        raise ValueError("The lip groups have disconnected boundaries")
    left = int(np.argmax(x[loop, 0]))
    a, b = np.array(loop[: left + 1]), np.array([right] + loop[left:][::-1])
    return (a, b) if g["upper_lip"][a].mean() > g["upper_lip"][b].mean() else (b, a)  # by name: closed lips overlap, so height would mislead


def middle(marks: np.ndarray, x: float, wide: float) -> dict:
    """What lies above each other in the middle of the mouth, as heights in the picture: where the lips end, where the upper teeth end, and where the lower ones begin.
    None where there is no such thing."""
    rows = {"top": [], "bottom": [], "upper": [], "lower": [], "upper_high": [], "lower_high": [], "under": []}
    for c in range(round(x - wide), round(x + wide) + 1):
        m = marks[:, c]
        up, low = np.flatnonzero(m == filmed.UPPER_LIP), np.flatnonzero(m == filmed.LOWER_LIP)
        if not len(up) or not len(low):
            continue
        top, bottom = up.max() + 1, low.min()
        rows["top"].append(top), rows["bottom"].append(max(top, bottom))
        t, b = (np.flatnonzero(m[top:bottom] == k) + top for k in (filmed.UPPER_TEETH, filmed.LOWER_TEETH))
        rows["upper_high"].append(len(t)), rows["lower_high"].append(len(b))
        if len(t):
            rows["upper"].append(t.max() + 1), rows["under"].append(bottom - t.max() - 1)
        if len(b):
            rows["lower"].append(b.min())
    n = len(rows["top"])
    return {k: float(np.median(v)) if len(v) > 0.6 * max(n, 1) else None for k, v in rows.items()}


def line_end(img: np.ndarray, corner: np.ndarray, side: int, mm: float) -> tuple[float, float, float] | None:
    """Where the dark line between lips that touch ends beside a corner of the mouth: millimetres further out than `corner`, further down, and how dark the line is.

    The face detector's own corner slips inwards as soon as lips push forward, by one to three millimetres, and both the face's numbers and the outline end there: the mouth came out
    five millimetres too narrow in every "oo". The line is a dark valley in the picture, so it is followed outwards for as long as it is darker than what lies above and below it.
    side: -1 for the corner on the picture's left. mm: pixels to a millimetre."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

    step, inwards, outwards, high, near = 0.1, 5.0, 7.0, 3.0, 1.5
    x0, y0, r = int(corner[0]), int(corner[1]), int((outwards + 4) * mm) + 4
    a, b = max(0, y0 - r), max(0, x0 - r)
    part = np.log((np.clip(img[a : y0 + r, b : x0 + r, :2].astype(float), 0, 255) / 255) ** 2.2 + 0.004).mean(-1)
    u, w = np.arange(-inwards, outwards + 1e-6, step), np.arange(-high - 1.8, high + 1.8 + 1e-6, step)
    look = map_coordinates(gaussian_filter(part, 0.12 * mm), [corner[1] - a + w[:, None] * mm + 0 * u, corner[0] - b + side * u * mm + 0 * w[:, None]], order=1, mode="nearest")
    k, q, even = round(near / step), round(1.8 / step), gaussian_filter1d(look, 0.35 / step, axis=0)
    deep = np.zeros_like(look)
    deep[k:-k] = np.minimum(even[: -2 * k], even[2 * k :]) - look[k:-k]  # darker than the darker of both sides
    deep, w = gaussian_filter1d(deep[q:-q], 0.25 / step, axis=1), w[q:-q]
    cost, turns = -np.clip(deep, -0.2, 1.2), (-2, -1, 0, 1, 2)
    best, back = cost[:, 0] + 0.15 * abs(w), np.zeros(cost.shape, int)
    # The search window is a strip, not a circle. A wrapped predecessor
    # would let the seam jump 6 mm to a shadow at the opposite edge.
    rows = np.arange(len(w))
    previous = rows[None, :] - np.asarray(turns)[:, None]
    valid = (previous >= 0) & (previous < len(w))
    indices = previous.clip(0, len(w) - 1)
    penalty = np.where(valid, 0.05 * np.abs(turns)[:, None], np.inf)
    for j in range(1, cost.shape[1]):
        ways = best[indices] + penalty
        pick = ways.argmin(0)
        back[:, j] = indices[pick, rows]
        best = ways[pick, rows] + cost[:, j]
    way = [int(best.argmin())]
    for j in range(cost.shape[1] - 1, 0, -1):
        way.append(int(back[way[-1], j]))
    way = np.array(way[::-1])
    along = gaussian_filter1d(deep[way, np.arange(len(u))], 0.3 / step)
    top = float(np.percentile(along[(u > -3) & (u < 3)], 85))
    if top < 0.25:
        return None  # no line to be seen
    level = 0.4 * top
    last = j = int(np.argmin(abs(u + 1)))
    while j < len(u) and (j - last) * step <= 2.2:  # pressed lips show hardly any line for a millimetre or two, and then the corner is dark again
        if along[j] >= level and (j - last <= 6 or along[j : j + 6].min() >= level):
            last = j
        j += 1
    return None if u[last] > outwards - 0.8 else (float(u[last]), float(w[way[last]]), top)  # there it runs into some other shade

