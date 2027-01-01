"""The tongue of one character at rest, made to fill this person's arch the way a living one does, and the room it has to move in.

In every picture of an open mouth the tongue is broad and blunt: its tip lies against the lower front teeth and is as wide as they are, it fills the
arch from side to side, is nearly flat across, rounds off only at its borders and has a shallow furrow down the middle. The model's own tongue is
pointed, ends a centimetre short of the teeth and has a valley where its back should be.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, gaussian_filter1d, grey_opening
from scipy.spatial import cKDTree

from .mouth import Arches, surface_normals

SPAN, COUNT = 132.0, 160  # degrees to either side of the front, and steps between
ANGLES = np.linspace(-SPAN, SPAN, COUNT)


def inner_wall(p: np.ndarray, arches: Arches, axis: np.ndarray, edge: list[np.ndarray], near: float, far: float) -> np.ndarray:
    """How far from the axis the inner side of teeth and gums lies at each angle, between two distances in metres from the biting edges, whichever row is closer."""
    q = np.unique(arches.quads[arches.number > 0])
    d = p[q][:, [0, 2]] - axis
    r, a = np.linalg.norm(d, axis=1), np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    i = np.clip(np.rint((a + SPAN) / (2 * SPAN) * (COUNT - 1)).astype(int), 0, COUNT - 1)
    w = np.full(COUNT, np.inf)
    for k, e in enumerate(edge):  # the upper row, then the lower one
        past = (p[q, 1] - np.interp(a, np.linspace(-SPAN, SPAN, len(e)), e[:, 0])) * (1 if k == 0 else -1)
        m = (arches.lower[q] == bool(k)) & (past > near) & (past < far)
        np.minimum.at(w, i[m], r[m])
    ok = np.isfinite(w)
    w = np.interp(np.arange(COUNT), np.flatnonzero(ok), w[ok])
    return gaussian_filter(np.minimum(np.minimum(w, np.roll(w, 1)), np.roll(w, -1)), 1.0, mode="nearest")


def roof(p: np.ndarray, arches: Arches, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Height of the palate over a grid, looking up from the tongue."""
    n = surface_normals(p, arches.quads)
    m = ~arches.lower & (n[:, 1] < -0.15) & (arches.enamel < 0.3)
    gx, gz = np.meshgrid(x, z, indexing="ij")
    y = griddata(p[m][:, [0, 2]], p[m, 1], (gx, gz), method="linear")
    near = griddata(p[m][:, [0, 2]], p[m, 1], (gx, gz), method="nearest")
    return gaussian_filter(np.where(np.isfinite(y), y, near), 0.8, mode="nearest")


def widths(q: np.ndarray, t: np.ndarray, middle: float, at: np.ndarray) -> np.ndarray:
    """Half the width of the tongue's upper five millimetres along its length."""
    w = []
    for a in at:
        s = q[abs(t - a) < 0.03]
        w.append(abs(s[s[:, 1] > s[:, 1].max() - 0.005, 0] - middle).max())
    return gaussian_filter(np.array(w), 1.0, mode="nearest")


def filled(q: np.ndarray, quads: np.ndarray, t: np.ndarray, middle: float, at: np.ndarray, half: np.ndarray) -> np.ndarray:
    """How far each point must rise for every section to be nearly flat and round at its border."""
    x, gx = q[:, 0] - middle, np.linspace(-0.026, 0.026, 53)
    # The top as a height map, from points that face up with nothing above them: the same mesh holds the floor of the mouth.
    tree = cKDTree(q[:, [0, 2]])
    high = np.array([q[i, 1].max() for i in tree.query_ball_point(q[:, [0, 2]], 0.0025)])
    up = (surface_normals(q, quads)[:, 1] > 0.2) & (q[:, 1] > high - 0.004)
    a, b = np.meshgrid(at, gx, indexing="ij")
    top = griddata(np.c_[t[up] * 0.06, x[up]], q[up, 1], (a * 0.06, b), method="linear")
    near = griddata(np.c_[t[up] * 0.06, x[up]], q[up, 1], (a * 0.06, b), method="nearest")
    top = np.where(np.isfinite(top), top, near)
    crest = gaussian_filter(np.array([y[abs(gx) < 0.75 * h].max() for y, h in zip(top, half)]), 0.8, mode="nearest")
    u = np.clip(abs(gx)[None] / half[:, None], 0, 1)
    down = np.interp(at, [0, 0.5, 0.85, 1.0], [0.0080, 0.0070, 0.0050, 0.0026])[:, None] * (1 - np.sqrt(1 - u**3))
    rise = gaussian_filter((crest[:, None] - down - top) * np.interp(at, [0.05, 0.25], [0, 1])[:, None], (1.2, 0.8), mode="nearest")
    from scipy.interpolate import RegularGridInterpolator

    look = lambda grid: RegularGridInterpolator((at, gx), grid, bounds_error=False, fill_value=None)(np.c_[t, np.clip(x, gx[0], gx[-1])])
    return look(rise) * (1 - np.clip((look(top) - q[:, 1]) / 0.009, 0, 1) ** 2)


def lay(p: np.ndarray, quads: np.ndarray, axis: np.ndarray, wall: np.ndarray, palate, edge: float, gap: float = 0.0008) -> np.ndarray:
    """The model's tongue made to fill this character's arch under this palate.

    `wall` is the room at the crowns and that at the gums, `edge` the height of the lower front teeth's biting edge.
    """
    wall = gaussian_filter1d(grey_opening(wall, size=(1, 9), mode="nearest"), 2.2, axis=1, mode="nearest")  # a tongue is too soft to take on the shape of single teeth
    q, middle, at = p.copy(), axis[0], np.linspace(0, 1, 40)
    front, root = axis[1] + np.interp(0.0, ANGLES, wall[0]) - 0.0012, q[:, 2].min()
    t = (q[:, 2] - root) / np.ptp(q[:, 2])
    q[:, 2] = root + t * (front - root)
    crest = np.array([q[abs(t - a) < 0.03, 1].max() for a in at])
    want = np.interp(at, [0, 0.20, 0.45, 0.72, 0.90, 1.0], [crest[0], edge + 0.0050, edge + 0.0080, edge + 0.0050, edge + 0.0004, edge - 0.0022])  # height of the back of the tongue along its length
    q[:, 1] += np.interp(t, at, gaussian_filter(want - crest, 1.0, mode="nearest"))
    # As wide as the arch, with a blunt tip.
    turn = np.radians(ANGLES[(ANGLES >= 0) & (ANGLES < 90)])  # behind the last teeth it grows no wider
    side = np.minimum(np.interp(np.degrees(turn), ANGLES, wall[0]), np.interp(-np.degrees(turn), ANGLES, wall[0]))
    z, x = axis[1] + side * np.cos(turn), side * np.sin(turn)
    ahead = (1 - at) * (front - root)
    space = np.interp(root + at * (front - root), z[::-1], np.maximum.accumulate(x)[::-1]) - gap
    blunt = 0.0155 * np.sqrt(1 - (1 - np.clip(ahead / 0.0085, 0, 1)) ** 2)
    old = widths(q, t, middle, at)
    half = np.maximum(gaussian_filter(old + (np.minimum(space, np.where(ahead < 0.0085, blunt, 1)) - old) * np.interp(at, [0.25, 0.5], [0, 1]), 0.9, mode="nearest"), 0.0035)
    q[:, 0] = middle + (q[:, 0] - middle) * np.interp(t, at, gaussian_filter(np.clip(half / old, 0.7, 2.2), 0.8, mode="nearest"))
    q[:, 1] += filled(q, quads, t, middle, at, half)
    soft = lambda v, top, s: top - s * np.logaddexp(0, (top - v) / s)
    d = q[:, [0, 2]] - axis
    r, a = np.linalg.norm(d, axis=1), np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    low = np.clip((edge - 0.0030 - q[:, 1]) / 0.004, 0, 1)
    most = np.interp(a, ANGLES, wall[0]) * (1 - low) + np.interp(a, ANGLES, wall[1]) * low - gap
    q[:, [0, 2]] = axis + d * np.where(d[:, 1] > -0.02, soft(r, most, 0.0008) / np.maximum(r, 1e-6), 1)[:, None]
    q[:, 1] = soft(q[:, 1], palate(q[:, 0], q[:, 2]) - gap, 0.0008)
    # A tip that is thin, and the furrow along the middle.
    t = np.clip((q[:, 2] - q[:, 2].min()) / np.ptp(q[:, 2]), 0, 1)
    top = np.interp(t, *dorsal(q, middle))
    q[:, 1] = top + (q[:, 1] - top) * np.interp(t, [0, 0.55, 0.85, 1], [1, 1, 0.72, 0.42])
    across = (q[:, 0] - middle) / 0.0023
    q[:, 1] -= 0.0010 * np.exp(-(across**2)) * np.interp(t, [0.10, 0.35, 0.75, 0.93], [0, 1.2, 0.7, 0]) * (q[:, 1] > top - 0.004)
    return q


def dorsal(p: np.ndarray, middle: float, count: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """The line along the top of the tongue from root to tip: height at evenly spaced depths."""
    z = np.linspace(p[:, 2].min(), p[:, 2].max(), count)
    m = abs(p[:, 0] - middle) < 0.006
    y = []
    for k in z:  # the narrowest slice that holds a few points: near the tip the surface falls away steeply
        for wide in (0.0010, 0.0016, 0.0025, 0.0040):
            here = m & (abs(p[:, 2] - k) < wide)
            if here.sum() >= 5:
                break
        near = p[here][np.argsort(-p[here, 1])[:3]]
        y.append(near[:, 1].mean())
    return np.linspace(0, 1, count), gaussian_filter(np.array(y), 0.4, mode="nearest")
