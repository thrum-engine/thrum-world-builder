"""A sports set to judge a body by: a close top with a racer back and tights to mid thigh, in light knitted elastane. Shoulder blades, belly, arms and the
lower half of the thighs stay free.

It is worn like the underwear in under.py: laid out on the body, cut smaller than it by as much as its fabric stretches, sewn with flat seams, and from
then on it goes where the skin goes. The underwear that is part of the body ends at `bodice` while the set is worn (stage.shoulders in web/lab/stage.js),
and everything below that is covered.

    python -m thrum_pipeline.sculpt.joint.clothing workspace/joint/ciara2 --tag v8 --publish ciara-v8 --only sport
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from ..basewear import ease, stretch
from .body import Form, figure, normals
from .under import BITS, Patch, Style, bodice, built_in, clip, smooth

STRIPS = {"top": {"under": (0.032, "grip"), "neck": (0.009, "bind"), "arm_l": (0.009, "bind"), "arm_r": (0.009, "bind")},
          "bottom": {"waist": (0.050, "grip"), "leg_l": (0.016, "bind"), "leg_r": (0.016, "bind")}}
STRETCH = {"sleek": (1.12, 1.04), "airy": (1.12, 1.04), "grip": (1.08, 1.0), "bind": (1.10, 1.0)}
ROOM = {"sleek": 0.0004, "airy": 0.0004, "grip": 0.0011, "bind": 0.0009}
LINED = {"top_front": 2, "top_back": 2}  # as such tops are, which has them hold twice as firmly
# A lining that hardly gives, for a top that holds firmly: {"top_front": "net", "top_band_front": "net"}. The back has to stretch, or nobody could get into it. On Ciara it
# takes half of the chest's travel away in a jog instead of a third.
LINING: dict[str, str] = {}
SPARE = 0.012  # metres the armholes and the neck stay above the height where the underwear may end

# Half of the top above that height, drawn as lines: how far out from the middle, against the shoulder joint, at each height, where 1 is the top of the shoulder.
# Armholes: 1 is where the underwear's own armhole is, 0 the narrowest place of the back, or of the strap in front.
SWEEP = {"back": PchipInterpolator([-0.70, -0.14, 0.0, 0.085, 0.155, 0.225, 0.296, 0.38, 0.48, 1.4], [2.0, 1.25, 1.06, 0.95, 0.78, 0.55, 0.32, 0.11, 0.0, 0.0]),
         "front": PchipInterpolator([-0.70, -0.14, 0.0, 0.085, 0.20, 0.32, 0.465, 0.63, 1.4], [2.2, 1.28, 1.08, 0.95, 0.71, 0.43, 0.17, 0.0, 0.0])}
STRAP = {"back": PchipInterpolator([0.0, 0.42, 0.55, 0.67, 0.80, 0.92, 1.0, 1.4], [0.262, 0.262, 0.300, 0.395, 0.515, 0.600, 0.625, 0.630]),
         "front": PchipInterpolator([0.0, 0.63, 0.81, 1.0, 1.4], [0.610, 0.610, 0.612, 0.625, 0.630])}
NECK = {"back": np.array([[0, 0.63], [0.12, 0.66], [0.22, 0.73], [0.31, 0.83], [0.365, 0.93], [0.385, 1.0], [0.39, 1.4]]),
        "front": np.array([[0, 0.24], [0.10, 0.26], [0.19, 0.325], [0.265, 0.445], [0.325, 0.62], [0.365, 0.81], [0.385, 1.0], [0.39, 1.4]])}


def curve(corners: np.ndarray) -> np.ndarray:
    """A smooth line through these places, a point about every half millimetre."""
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
    return PchipInterpolator(run, corners)(np.linspace(0, run[-1], int(run[-1] / 0.0005) + 2))


def tights(f: dict[str, np.ndarray]) -> np.ndarray:
    """For each point of the standard figure, metres inside the waist and the ends of the legs."""
    x, y, z = np.abs(f["at"][:, 0]), f["at"][:, 1], f["at"][:, 2]
    long = np.linalg.norm(f["knee"] - f["hip"])
    down = (np.column_stack([x, y, z]) - f["hip"]) @ (f["knee"] - f["hip"]) / long
    return np.minimum(1.020 - 0.014 * ease(-0.03, 0.05, z) - y, 0.52 * long - down)


def top(form: Form, f: dict[str, np.ndarray]) -> np.ndarray:
    """The same for the top. Up to the underarm the lines are those of the underwear, a little outside them, drawn on the standard figure; above it they are
    drawn on the person."""
    x, y = np.abs(f["at"][:, 0]), f["at"][:, 1]
    hole = ((np.maximum(0.195 - x, 0) / 0.056) ** 2.2 + (np.maximum(1.37 - y, 0) / 0.105) ** 2.2) ** (1 / 2.2)
    low_ = np.minimum(y - 1.134, 0.056 * (np.where(y > 1.37, np.maximum(0.195 - x, 0) / 0.056, hole) - 1))

    own, wide, low = np.abs(form.x[:, 0]), form.m["shoulder_x"], bodice(form)
    up, facing = form.x[:, 1] - low, form.n[:, 2] > 0
    high = up[(f["arm"] < 0.5) & (abs(own - 0.5 * wide) < 0.05 * wide) & (up < form.joint("Neck")[1] - low + 0.1)].max()
    limb = np.where((f["arm"] > 0.5) | (up > 1.2 * high), 1.0, 0.0)
    worn, there = built_in(form), abs(up - SPARE / 2) < SPARE
    lines = {}
    for side, on in (("front", facing), ("back", ~facing)):
        edge = own[on & there & (worn > 0) & (limb < 0.5)].max() + 0.004  # the underwear's armhole at that height
        h = np.arange(-0.70, 1.4, 0.003)
        narrow, share = STRAP[side](h) * wide, SWEEP[side](h)
        arm = np.column_stack([narrow + (edge - narrow) * share, h * high])
        neck = curve(NECK[side] * [wide, high])
        q = np.column_stack([own, up])
        d_arm, i = cKDTree(arm).query(q)
        d_neck, j = cKDTree(neck).query(q)
        inside = own < np.interp(up, arm[:, 1], arm[:, 0])
        below = own > np.interp(up, neck[:, 1], neck[:, 0], left=-1.0)
        lines[side] = np.minimum(np.where(inside, 1, -1) * d_arm, np.where(below, 1, -1) * d_neck)
    turn = ease(-0.25, 0.25, form.n[:, 2])
    above = turn * lines["front"] + (1 - turn) * lines["back"]
    round_ = np.maximum(0.010 - abs(low_ - above), 0)  # where the two meet, the armhole goes round and not through a corner
    out = np.minimum(low_, above) - round_ * round_ / 0.040
    out = np.maximum(out, np.minimum(worn + 0.006, SPARE - up))  # whatever the lines say, the underwear below that height is covered, and stays so when she sits and the skin between folds
    return np.where(limb > 0.5, -0.05, out)


PANEL = 0.36  # how far round the thigh to either side of its outermost line the side panel of the tights reaches; 1 would be a quarter of the way


def split(form: Form, at: np.ndarray, hip: np.ndarray) -> Callable:
    out = np.sign(form.x[:, 0]) * form.n[:, 0]
    outer = PANEL * ease(0.1, 0.6, out) * ease(0.6, 1.0, np.abs(at[:, 0]) / hip[0])  # not between the legs

    def pieces(kind: str, patch: Patch, front: np.ndarray) -> list[tuple[str, str, Patch]] | None:
        if kind != "bottom":
            return None
        fore, rest = clip(patch, patch.P @ (front - outer), BITS.index("panel"))
        aft, rest = clip(rest, rest.P @ (-front - outer), BITS.index("panel"))
        return [("front", "sleek", fore), ("back", "sleek", aft), *(("side_l" if (p.P @ form.x)[:, 0].mean() > 0 else "side_r", "airy", p) for p in rest.parts())]

    return pieces


def untangle(x: np.ndarray, quads: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Redistribute cloth vertices where the stretched surface has folded through itself.

    An offset from the same material can run past a neighbour in a hollow.
    Keep the patch boundary and the shape along its normal, moving interior
    points tangentially towards the mean of their four cloth neighbours.
    """
    t = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    t = t[(inside[t] > 0).all(axis=1)]
    if not len(t):
        return x
    def orientations(at):
        a,b,c = at[t].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        v = np.zeros_like(at)
        for k in t.T:
            np.add.at(v,k,n)
        bad = ((n * v[t].sum(1)).sum(1) <= 0)
        return t[bad].ravel(), v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)

    bad, normal = orientations(x)
    if not len(bad):
        return x
    out = x.copy()
    i,j = np.stack([quads, np.roll(quads, 1, axis=1)]).reshape(2,-1)
    n = len(x)
    degree = np.bincount(i,minlength=n)
    adjust = np.zeros(n,bool)
    adjust[bad]=True
    for _ in range(5):
        adjust[j[adjust[i]]] = True
        adjust &= inside > 0
        use = adjust[i]
        ids = np.where(adjust & (degree > 0))[0]
        for _ in range(12):
            move = np.zeros_like(out)
            np.add.at(move, i[use], out[j[use]])
            delta = move[ids]/degree[ids,None] - out[ids]
            m = normal[ids]
            out[ids] += 0.6 * (delta - (delta*m).sum(1,keepdims=True)*m)
        bad, normal = orientations(out)
        if not len(bad):
            return out
        adjust[bad]=True
    raise ValueError(f"{len(bad)//3} folded triangles in the stretched surface")


def style(form: Form, cache: Path, underwear: str) -> tuple[Style, np.ndarray]:
    """Somebody whose own underwear is trunks gets the tights alone."""
    f = figure(cache)
    parts = ("bottom",) if underwear == "trunks" else ("top", "bottom")
    worn = np.where(f["arm"] > 0.5, -0.05, tights(f))
    if "top" in parts:
        worn = np.maximum(worn, top(form, f))
    worn = np.clip(worn, -0.05, 0.05)
    # The top's seams run down the sides of the standard figure, whose skin turns from front to back without a dent.
    faces = smooth(form, np.ones(len(form.x), bool), normals(f["at"], form.quads), 60)
    faces = np.where(f["at"][:, 1] > 1.08, faces[:, 2] / np.linalg.norm(faces, axis=1).clip(1e-9), np.nan)
    # Cloth spans what lies deep: under the seat, between the legs, below the breasts.
    groin = ease(0.05, 0.0, np.abs(f["at"][:, 1] - 0.84) - 0.06)
    surface = stretch(form.x, form.quads, worn, 0.006 + 0.008 * groin)
    surface = untangle(surface, form.quads, worn)
    return Style("sport", "Racer-back top and tights" if "top" in parts else "Tights", parts, "sleek", STRIPS, STRETCH, 0.0, lip="bind", split=split(form, f["at"], f["hip"]), room=ROOM, surface=surface, faces=faces,
                 kinks=200, even=16, bares="top" in parts, layers=LINED, lining=LINING, alone=True), worn
