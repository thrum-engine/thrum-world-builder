"""A summer dress in light cotton: a bodice cut close to the figure with princess seams, thin straps, a band at the waist, and a flared skirt.

The bodice is laid out on the body and flattened, like the underwear in under.py: its six pieces meet along the lines that run over the fullest part of the
bust and beside the shoulder blades, which is how a flat cloth is given that shape. It rides on the skin. The skirt is patterns/skirt.json. It hangs from the
seam under the waistband and is simulated.

    python -m thrum_pipeline.sculpt.joint.clothing workspace/joint/ciara2 --tag v8 --publish ciara-v8 --only dress
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from ..basewear import ease, stretch
from . import pattern
from .body import Form, figure, normals, tape_down
from .sport import curve
from .under import BITS, Finer, Patch, Style, Uncut, bodice, built_in, clip, smooth

FABRIC = "lawn"
BAND = 0.024  # metres of waistband, half of it above the waist
HEM = 0.006  # how wide the top edge and the straps are turned over
STRAP = 0.0085  # half the width of a strap
OVERLAP = 0.006  # how far the skirt reaches up under the waistband
PLUMB = 0.35  # how much the skirt's seams keep to a plumb line from the waist: at 0 they run where they halve the hips, at 1 straight down
SPARE = 0.010  # metres the top edge stays above the height where the underwear may end

# The top edge: metres above that height, at each place from the middle outwards, where 1 is the shoulder joint. In front a shallow heart, low at the back.
EDGE = {"front": PchipInterpolator([0, 0.10, 0.25, 0.40, 0.50, 0.62, 0.72, 0.82, 0.92, 1.0, 1.08, 1.5], [0.020, 0.025, 0.041, 0.057, 0.063, 0.062, 0.049, 0.027, 0.006, -0.010, -0.020, -0.020]),
        "back": PchipInterpolator([0, 0.40, 0.60, 0.75, 0.88, 0.97, 1.08, 1.5], [0.016, 0.0165, 0.0165, 0.014, 0.004, -0.009, -0.020, -0.020])}
# The middle of a strap: how far out, and how high, from 0 at that height to 1 at the top of the shoulder.
PATH = {"front": np.array([[0.560, 0.20], [0.560, 0.36], [0.575, 0.60], [0.600, 0.85], [0.610, 1.0], [0.610, 1.4]]),
        "back": np.array([[0.520, -0.05], [0.522, 0.10], [0.540, 0.40], [0.575, 0.75], [0.605, 0.95], [0.610, 1.0], [0.610, 1.4]])}


def bust(form: Form) -> tuple[float, float]:
    """The fullest point of the bust: how far out from the middle, and how high."""
    x = form.x
    k = np.flatnonzero((np.abs(x[:, 0]) > 0.03) & (np.abs(x[:, 0]) < 0.14) & (abs(x[:, 1] - form.m["chest_y"]) < 0.03) & (form.arms < 0.5))
    k = k[np.argsort(-x[k, 2])[:24]]
    return float(np.abs(x[k, 0]).mean()), float(x[k, 1].mean())


def princess(form: Form) -> dict[str, PchipInterpolator]:
    """The seams that shape it, as distances from the middle at every height: in front from under the strap over the fullest point of the bust and in towards
    the waist, at the back from the strap down to the waist."""
    (bx, by), waist, wide, low = bust(form), form.m["waist_y"], form.m["shoulder_x"], bodice(form)
    return {"front": PchipInterpolator([waist - 0.2, waist, by - 0.035, by + 0.005, low + 0.063, low + 0.3], [0.60 * bx, 0.64 * bx, 0.95 * bx, bx, 0.56 * wide, 0.56 * wide]),
            "back": PchipInterpolator([waist - 0.2, waist, waist + 0.09, low + 0.016, low + 0.3], [0.36 * wide, 0.36 * wide, 0.46 * wide, 0.52 * wide, 0.52 * wide])}


def bodice_of(form: Form, cache: Path, underwear: str = "top and briefs") -> tuple[Style, np.ndarray]:
    if underwear != "top and briefs":
        raise Uncut("it is cut for somebody who wears a top as underwear")
    f, wide, low = figure(cache), form.m["shoulder_x"], bodice(form)
    fine = Finer(form, (f["arm"] < 0.9) & (form.x[:, 1] > form.m["waist_y"] - 0.05) & (form.x[:, 1] < form.joint("Neck")[1] + 0.08))
    own, y = np.abs(fine.x[:, 0]), fine.x[:, 1]
    up, arm = y - low, fine.up @ f["arm"] > 0.5
    high = up[~arm & (abs(own - 0.5 * wide) < 0.05 * wide) & (up < form.joint("Neck")[1] - low + 0.1)].max()
    turn = ease(-0.25, 0.25, fine.n[:, 2])
    mix = lambda of: turn * of("front") + (1 - turn) * of("back")

    under = mix(lambda s: (EDGE[s](own / wide) - up) / np.hypot(1, EDGE[s](own / wide, 1) / wide))  # metres below the top edge
    strap = STRAP - mix(lambda s: cKDTree(curve(PATH[s] * [wide, high])).query(np.column_stack([own, up]))[0])
    waist = y - (form.m["waist_y"] - BAND / 2)
    worn = fine.up @ built_in(form)
    under = np.maximum(under, np.minimum(worn + 0.003, SPARE - up))  # the underwear that stays is covered, whatever the lines say
    inside = np.where(arm & (worn < 0), -0.05, np.maximum(np.minimum(under, waist), np.where((up > 0) & (up < 1.2 * high), strap, -0.05)))
    line, bit = princess(form), BITS.index

    def split(kind: str, patch: Patch, front: np.ndarray) -> list[tuple[str, str, Patch]]:
        straps, body = clip(patch, patch.P @ -under, bit("strap"))
        side = lambda p: "l" if (p.P @ fine.x)[:, 0].mean() > 0 else "r"
        out = []
        for face, half in zip(("front", "back"), clip(body, body.P @ front, bit("side"))):
            centre, sides = clip(half, half.P @ (line[face](y) - own), bit("panel"))
            out += [(face, FABRIC, centre), *((f"{face}_{side(p)}", FABRIC, p) for p in sides.parts())]
        return out + [(f"strap_{side(p)}", FABRIC, p) for p in straps.parts()]

    faces = smooth(form, np.ones(len(form.x), bool), normals(f["at"], form.quads), 60)
    faces = faces[:, 2] / np.linalg.norm(faces, axis=1).clip(1e-9)
    n = len(form.x)
    surface = fine.up @ stretch(form.x, form.quads, inside[:n], np.full(n, 0.010))
    return Style("bodice", "Bodice with princess seams", ("top",), FABRIC, {"top": {"under": (BAND, FABRIC)}}, {FABRIC: (1.0, 1.0)}, HEM, lip=FABRIC, split=split,
                 room={FABRIC: 0.0012}, surface=surface, faces=fine.up @ faces, kinks=0, fine=fine, even=6, bares=True, over=True), np.clip(inside, -0.05, 0.05)


def ring(form: Form, y: float, x: np.ndarray, *also: np.ndarray) -> tuple[np.ndarray, ...]:
    """The line on which the trunk is level with `y`, once round from the middle of the front towards the wearer's left, and the values the points have there."""
    T = form.tris[(form.arms < 0.5)[form.tris].all(1)]
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    a, b = x[e[:, 0], 1] - y, x[e[:, 1], 1] - y
    on = (a > 0) != (b > 0)
    e, t = e[on], (a[on] / (a[on] - b[on]))
    mix = lambda v: v[e[:, 0]] * (1 - t if v.ndim == 1 else (1 - t)[:, None]) + v[e[:, 1]] * (t if v.ndim == 1 else t[:, None])
    p = mix(x)
    turn = np.arctan2(p[:, 0], p[:, 2] - (p[:, 2].max() + p[:, 2].min()) / 2) % (2 * np.pi)
    o = np.argsort(turn)
    return turn[o], p[o], *(mix(v)[o] for v in also)


def gores(form: Form, style: Style) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Measures a skirt of six gores that goes on where the bodice ends: what each covers of the waist, of the belly and of the hips, and how far a tape goes down to
    there over the body at each seam. They are added to `form.m`. Returned are the directions of the seams, and for each gore the line its top is sewn to."""
    m, n = form.m, len(form.x)
    top = m["waist_y"] - BAND / 2 + OVERLAP
    turn, path, front, own = ring(form, top, style.surface[:n], style.faces[:n], np.abs(form.x[:, 0]))
    line, axis = princess(form), (path[:, 2].max() + path[:, 2].min()) / 2

    def cross(v: np.ndarray, lo: float, hi: float) -> float:
        """Where `v` goes from below zero to above it between two directions."""
        k = np.flatnonzero((turn > lo) & (turn < hi))
        i = k[np.flatnonzero((v[k][:-1] < 0) != (v[k][1:] < 0))]
        i = i[np.argmin(np.abs(turn[i] - (lo + hi) / 2))]
        return float(turn[i] + (turn[i + 1] - turn[i]) * v[i] / (v[i] - v[i + 1]))

    q = np.pi / 2
    f, b = own - line["front"](top), own - line["back"](top)
    at = np.array([cross(f, 0, q), cross(front, 0.6 * q, 1.4 * q), cross(b, q, 2 * q), cross(b, 2 * q, 3 * q), cross(front, 2.6 * q, 3.4 * q), cross(f, 3 * q, 4 * q)])
    names = ("front_l", "back_l", "back", "back_r", "front_r", "front")  # each lies between its seam and the next

    def arcs(turn: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, Callable]:
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))]
        go = lambda a: np.interp(np.asarray(a) % (2 * np.pi), np.r_[turn, turn[0] + 2 * np.pi], far) + far[-1] * (np.asarray(a) // (2 * np.pi))
        ends = go(np.r_[at, at[0] + 2 * np.pi])
        return np.diff(ends), lambda s: np.column_stack([np.interp(s % far[-1], far, np.r_[p[:, k], p[0, k]]) for k in range(3)])

    both = lambda v: dict(front=v[5], front_l=(v[0] + v[4]) / 2, back_l=(v[1] + v[3]) / 2, back=v[2])
    wide, along = arcs(turn, path)
    for k, v in both(wide).items():
        m[f"{k}_0"] = float(v)
    # How far out the trunk reaches in every direction, at 25 heights. A skirt does not follow it in again: below the belly in front, and below the seat, it falls
    # straight. So in every direction a tape is held at the waist and pulled down past the body, and the outlines are those of the tapes.
    ys, ways = np.linspace(top, m["crotch_y"] + (top - m["crotch_y"]) / 3, 25), np.arange(0, 2 * np.pi, np.pi / 72)
    far = np.array([(form.girth(y)[2] @ np.stack([np.sin(ways), 0 * ways, np.cos(ways)])).max(0) for y in ys])
    far = np.column_stack([tape_down(ys, r) for r in far.T])
    for i in (8, 16, 24):  # written down as _a, _b and _c: a third of the way to the hips each
        slope = (np.roll(far[i], -1) - np.roll(far[i], 1)) / (2 * ways[1])
        p = np.column_stack([far[i] * np.sin(ways) + slope * np.cos(ways), 0 * ways + ys[i], far[i] * np.cos(ways) - slope * np.sin(ways)])  # the outline whose reach that is
        mid = (p[:, 2].max() + p[:, 2].min()) / 2
        t = np.arctan2(p[:, 0], p[:, 2] - mid - PLUMB * (axis - mid)) % (2 * np.pi)
        o = np.argsort(t)
        for k, v in both(arcs(t[o], p[o])[0]).items():
            m[f"{k}_{'abc'[i // 8 - 1]}"] = float(v)
    # And how long the tape is down to there, at every seam and in the middle of every gore.
    dirs = np.r_[at, (at + np.r_[at[1:], at[0] + 2 * np.pi]) / 2] % (2 * np.pi)
    line_ = np.array([np.interp(dirs, np.r_[ways, 2 * np.pi], np.r_[r, r[0]]) for r in far])
    long = np.vstack([0 * dirs, np.cumsum(np.hypot(np.diff(line_, axis=0), np.diff(ys)[:, None]), 0)])
    for i in (8, 16, 24):
        for name, a, b in (("front", 0, 5), ("side", 1, 4), ("back", 2, 3)):
            m[f"down_{name}_{'abc'[i // 8 - 1]}"] = float(long[i, a] + long[i, b]) / 2
    for k, v in both(long[-1, 6:]).items():
        m[f"{k}_mid"] = float(v)
    m["fork_y"], m["knee_y"] = float(ys[-1]), float(form.joint("LeftLeg")[1])
    # What each top is sewn to, from the far end to the near one, as the outlines run.
    begins = np.r_[0, np.cumsum(wide)]
    zero = float(np.interp(at[0], np.r_[turn, turn[0] + 2 * np.pi], np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([path, path[:1]]), axis=0), axis=1))]))
    return at, {k: along(zero + np.linspace(begins[i + 1], begins[i], 65)) for i, k in enumerate(names)}


def skirt(form: Form, style: Style, **design) -> pattern.Cut:
    """The skirt that hangs from a bodice, cut to its wearer."""
    lines = gores(form, style)[1]
    cut = pattern.grade("skirt", form.m, **design)
    cut.lines = lines
    return cut
