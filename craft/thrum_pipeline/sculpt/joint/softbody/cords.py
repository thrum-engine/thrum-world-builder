"""Tendons that show under the skin: where each one runs on this body, how wide it is, and how much of it the fat above lets through.

They are 5 to 25 mm wide, too fine for the skin points, so the page draws them on the body as it is drawn (web/lab/softbody/cords.js says when each
one is taut). Paths are written once, in limb coordinates, like the muscles in anatomy.py; the neck's runs straight from behind the ear to the notch
between the collar bones, which is measured. G, from anatomy texts and from the photographs in workspace/studies/pictures: neck and wrist are clear in
them, the rest are weaker.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .anatomy import Chart, Layers, normals, ramp, turn
from .subject import SIDES, unit

# Left side: path of (part, along, degrees round), half width in mm at both ends, height in mm when taut under thin fat, the stretch of the path that shows.
CORDS = {
    "Neck": ([("neck", 0.95, 105), ("notch", 0, 0)], (14, 7), 5.4, (0.25, 0.62, 0.72, 1.0)),
    "KneeOuter": ([("thigh", 0.74, 142), ("thigh", 0.97, 128), ("shank", 1.08, 112)], (6, 5), 6.0, (0.0, 0.35, 0.85, 1.0)),
    "KneeInner": ([("thigh", 0.74, 212), ("thigh", 0.97, 230), ("shank", 1.08, 250)], (6, 5), 6.0, (0.0, 0.35, 0.85, 1.0)),
    "Elbow": ([("arm", 0.84, 0), ("arm", 0.98, -3), ("fore", 1.10, -8)], (6, 4.5), 2.2, (0.0, 0.35, 0.75, 1.0)),
    "Wrist": ([("fore", 1.68, 10), ("fore", 1.84, 12), ("fore", 1.98, 14)], (2.6, 2.4), 2.0, (0.0, 0.5, 0.9, 1.0)),
    "Heel": ([("shank", 1.60, 180), ("shank", 1.80, 180), ("shank", 1.97, 180)], (9, 6), 1.8, (0.0, 0.4, 0.85, 1.0)),
    "Ankle": ([("shank", 1.70, 14), ("shank", 1.88, 4), ("shank", 2.0, -8)], (4.5, 4), 2.4, (0.0, 0.4, 0.9, 1.0)),
    # On the back of the hand, from the middle of the wrist to each knuckle: where along the way, and which finger.
    **{k: ([("hand", t, k) for t in (0.12, 0.35, 0.6, 0.82, 0.97)], (2.4, 3.0), h, (0.05, 0.5, 0.72, 0.95)) for k, h in zip(("Index", "Middle", "Ring", "Pinky"), (1.1, 1.4, 1.3, 0.9))},
}
FINGERS = ("Index", "Middle", "Ring", "Pinky")
PAIRS = {"Wrist": 5.0}  # two cords side by side, this many mm to either side of the path
FAR = 8.0  # half widths; the page stores a byte
DAMP = 6.0  # mm of fat that leave a third of a cord to see. G


def place(ch: Chart, x: np.ndarray, part: str, side: str, s: float, a: float) -> np.ndarray:
    """A spot on the skin between the points: the plane through the nearest dozen, read at this place."""
    p, i = ch.limb(part, side), ch.find(part, side, s, a)
    own = p.share > 0.35
    if part in ("torso", "neck"):
        own &= (x[:, 0] > 0) == (side == "Left")
    near = np.flatnonzero(own)
    near = near[np.argsort(((x[near] - x[i]) ** 2).sum(1))[:12]]
    r = float(np.median(p.r[near]))
    A = np.column_stack([np.ones(len(near)), p.s[near] - s, np.radians(turn(p.a[near], a)) * r])
    w = np.exp(-((x[near] - x[i]) ** 2).sum(1) / 0.02**2)[:, None]
    return np.linalg.lstsq(A.T @ (A * w) + 1e-9 * np.eye(3), A.T @ (x[near] * w), rcond=None)[0][0]


def notch(ch: Chart, x: np.ndarray, side: str) -> np.ndarray:
    """The inner end of the collar bone: just under the deepest bend of the body's own outline between throat and breastbone."""
    neck = ch.sub.pivot[ch.top.at["Neck"]]
    m = x[(abs(x[:, 0] - neck[0]) < 0.012) & (x[:, 2] > neck[2]) & (abs(x[:, 1] - neck[1]) < 0.09)]
    y = np.linspace(neck[1] - 0.075, neck[1] + 0.045, 60)
    w = np.exp(-(((m[:, 1] - y[:, None]) / 0.005) ** 2)) + 1e-12
    z = (w * m[:, 2]).sum(1) / w.sum(1)
    low = y[np.argmax(z[0] + (z[-1] - z[0]) * np.linspace(0, 1, 60) - z)] - 0.012
    return np.array([neck[0] + (0.012 if side == "Left" else -0.012), low, np.interp(low, y, z)])


def knuckle(ch: Chart, x: np.ndarray, side: str, finger: str, t: float) -> np.ndarray:
    """On the skin over the line from the wrist to a knuckle, a share `t` of the way."""
    J, back = ch.J, -ch.front[side + "Hand"]
    wrist, end = J[side + "Hand"], J[f"{side}Hand{finger}1"]
    middle = J[side + "HandMiddle1"]
    p = wrist + (end - wrist) * t + (1 - t) ** 2 * 0.35 * ((middle - wrist) @ unit(middle - wrist)) * (unit(middle - wrist) - unit(end - wrist)) * 0.5
    d = x - p
    up = d @ back
    aside = ((d - up[:, None] * back) ** 2).sum(1)
    w = np.exp(-aside / 0.004**2) * (up > 0) * (up < 0.035) * (ch.n @ back > 0.3) + 1e-12
    return (w[:, None] * x).sum(0) / w.sum()


def nearest(lines: dict, name: str) -> tuple[int, np.ndarray]:
    """Where this cord comes closest to another one, and the way there."""
    q, best = lines[name][0], (np.inf, 0, None)
    for k, (o, _) in lines.items():
        if k != name:
            d = np.linalg.norm(q[:, None] - o, axis=2)
            i, m = np.unravel_index(d.argmin(), d.shape)
            best = min(best, (d[i, m], int(i), o[m] - q[i]), key=lambda b: b[0])
    return best[1:]


def cords(ch: Chart, lay: Layers) -> dict:
    """For every body vertex near a tendon: which one, how far off its middle, how tall it stands there in mm, and for a pair how far each of the two is
    off the middle. Distances in half widths."""
    top, x, J = ch.top, ch.sub.x, ch.J
    idx, w = top.hang
    y = (x[idx] * w[..., None]).sum(1)  # the body as it is drawn
    fat = (1000 * lay.fat[idx] * w).sum(1)
    n = unit((ch.n[idx] * w[..., None]).sum(1))
    tree = cKDTree(y)
    off, amp, gap, who, far = np.zeros(len(y)), np.full(len(y), -1.0), np.zeros(len(y)), np.zeros(len(y), int), np.full(len(y), np.inf)  # amp below 0: no cord near
    names, lines, t = [side + k for side in SIDES for k in CORDS], {}, np.linspace(0, 1, 90)
    for side in SIDES:
        for k, (path, *_) in CORDS.items():
            P = np.array([notch(ch, x, side) if part == "notch" else knuckle(ch, x, side, g, s) if part == "hand" else place(ch, x, part, side, s, g) for part, s, g in path])
            if len(P) == 2:  # straight below the skin: lift it to the skin above
                P = P[0] + (P[1] - P[0]) * np.linspace(0, 1, 5)[:, None]
                P[1:-1] = [np.average(y[j], axis=0, weights=np.exp(-((d / 0.006) ** 2)) + 1e-9) for d, j in (tree.query(q, 40) for q in P[1:-1])]
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            line = CubicSpline(at / at[-1], P)
            lines[side + k] = line(t), unit(line(t, 1))
    # The mechanics use cross-section and depth, never the displacement
    # or the height of the highlight. Keep the two separate at source.
    cover = np.zeros(len(y))
    route = np.full(len(y), -1, np.int32)
    for name in names:
        kind, (q, way) = name.removeprefix("Left").removeprefix("Right"), lines[name]
        _, (w0, w1), high, (a, b, c, d) = CORDS[kind]
        wide, apart = (w0 + (w1 - w0) * t) / 1000, PAIRS.get(kind, 0) / 1000
        near = np.unique(np.concatenate(tree.query_ball_point(q, 2 * wide.max() + apart + 0.018)).astype(int))
        j = cKDTree(q).query(y[near])[1]
        # Counted towards the nearest other cord. Where two meet, both then say the same, and nothing false appears between them.
        i, there = nearest(lines, name)
        if kind in FINGERS:  # four side by side: every other one counts the other way
            i, side = 45, name.removesuffix(kind)
            there = (J[side + "HandPinky1"] - J[side + "HandIndex1"]) * (1 if FINGERS.index(kind) % 2 else -1)
        sign = np.sign(np.cross(way[i], n[tree.query(q[i])[1]]) @ there) or 1.0
        u = sign * ((y[near] - q[j]) * unit(np.cross(way[j], n[near]))).sum(1)
        show = ramp(a, b, t[j]) * ramp(d, c, t[j]) if b > a else np.ones(len(j))
        facing = (n[near] * n[tree.query(q)[1][j]]).sum(1)
        # A strip lying under a yielding cover. Distance is measured on
        # this subject. A paired tendon leaves a corridor down the middle.
        lateral = np.abs(u) - apart
        reach = np.linalg.norm(y[near] - q[j], axis=1)
        here = show * np.exp(-0.5 * (lateral / wide[j]) ** 2) * ramp(apart + 3 * wide[j], apart + wide[j], reach)
        here *= ramp(0.1, 0.9, facing)
        pick = here > cover[near]
        cover[near[pick]], route[near[pick]] = here[pick], names.index(name)
        # At full height for one more vertex than there is anything to see, so that what is seen never lies between a vertex that knows of it and one that does not.
        edge = 2 * wide[j] + apart
        v = high * show * ramp(edge + 0.014, edge + 0.007, abs(u)) * np.exp((1 - fat[near]) / DAMP) * (facing > 0.2)
        u = np.clip(u / wide[j], -FAR, FAR)
        # Each vertex goes with the cord nearest to it, so that where two meet both are equally far off.
        d = np.linalg.norm(y[near] - q[j], axis=1) - apart + 0.05 * (facing <= 0.2)
        more = d < far[near]
        i = near[more]
        off[i], amp[i], who[i], gap[i], far[i] = u[more], v[more], names.index(name), (apart / wide[j])[more], d[more]
    # Also the vertices next to those that show something: theirs is 0 high, and still they have to say how far off they are.
    keep, q = np.zeros(len(y), bool), top.fine_quads
    keep[q[(amp > 0.02)[q].any(1)]] = True
    keep &= amp >= 0
    off, amp, gap, who, keep = (v[top.source] for v in (off, amp, gap, who, keep))  # in the order of the file, where seams have two vertices
    seen = np.flatnonzero(keep)
    return dict(vertices=seen, off=off[seen], amp=amp[seen], gap=gap[seen], who=who[seen], names=names, cover=cover, route=route)
