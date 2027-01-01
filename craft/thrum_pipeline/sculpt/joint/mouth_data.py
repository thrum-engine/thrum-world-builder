"""Everything a moving mouth needs for one character, written for the page: teeth, jaw, lips, lining and tongue.

    python -m thrum_pipeline.sculpt.joint.mouth_data <name>=<workspace>/<tag>[:<teeth.npz>] ...

Teeth come from pictures (`teeth.py`) when there are any, otherwise the model's average teeth with a bite that closes. Every other
number is measured from the character's own sculpt. Output: web/public/lab/mouth/<name>/mouth.{json,bin}.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter, grey_closing, maximum_filter
from scipy.sparse.linalg import splu

from ...contract import ROOT
from .form import shown
from .actor import rig_for, split_corners
from .detail import Fine
from .expressions import Pack, body_vertices
from .fit import State
from .lip_boundary import lip_loop
from .model import Skin
from .mouth import Arches, Bite, Dental, Jaw, bite_gap, overlap, settle, surface_normals, turned
from .mouth_teeth import Mouthful
from .mouth_tongue import dorsal, inner_wall, lay, roof
from .texture import fine_uv

REST_OPEN = 2.2  # degrees between teeth that touch and a face at rest: about 2 mm at the front teeth
COLUMNS = 33


@dataclass
class Character:
    name: str
    home: Path
    x: np.ndarray  # resting skin
    v: np.ndarray  # the same on the full model, with the average teeth in their usual place, the upper row mended
    held: np.ndarray  # how much the jaw bone holds each skin point

    @classmethod
    def load(cls, skin: Skin, dental: Dental, name: str, home: Path) -> "Character":
        st = State.load(home / "surface.npz")
        full = np.zeros(len(skin.adapter.identity_names))
        full[skin.identity] = st.beta.numpy()
        x = np.load(shown(home))[: len(skin.index)].astype(float)
        v = skin.adapter.evaluate_neutral(full)[0].astype(float)
        g = skin.groups
        lips = ((g["upper_lip"] > 0.5) | (g["lower_lip"] > 0.5)) & ~skin.cavity
        shift = np.median((x - v[skin.index])[lips], axis=0)
        v[skin.index], rest = x, np.setdiff1d(np.arange(len(v)), skin.index)
        v[rest] += shift
        v[dental.index] += dental.mend
        rig, weights = rig_for(skin, st)
        return cls(name, home, x, v, weights[skin.index, list(rig.names).index("Jaw")])


class Reach:
    """How far out from a vertical axis inside the mouth a row of teeth reaches, by angle and height."""

    ANGLES, HEIGHTS, SPAN, STEP = 176, 96, 132.0, 0.0005

    def __init__(self, p: np.ndarray, quads: np.ndarray, axis: np.ndarray, up: bool, crown: np.ndarray) -> None:
        self.axis, self.up = axis, up
        y = p[np.unique(quads[crown])][:, 1]
        self.base = float(y.min() - 0.008 if up else y.max() + 0.008 - self.HEIGHTS * self.STEP)
        a, b, c, d = (p[quads[:, i]] for i in range(4))
        s = np.concatenate([(a * (1 - u) + b * u) * (1 - w) + (d * (1 - u) + c * u) * w for u in (0, 1 / 3, 2 / 3) for w in (0, 1 / 3, 2 / 3)])
        r = np.hypot(s[:, 0] - axis[0], s[:, 2] - axis[1])
        i = np.floor((np.degrees(np.arctan2(s[:, 0] - axis[0], s[:, 2] - axis[1])) + self.SPAN) / (2 * self.SPAN) * self.ANGLES).astype(int)
        j = np.floor((s[:, 1] - self.base) / self.STEP).astype(int)
        ok = (i >= 0) & (i < self.ANGLES) & (j >= 0) & (j < self.HEIGHTS)
        m = np.zeros((self.ANGLES, self.HEIGHTS))
        np.maximum.at(m, (i[ok], j[ok]), r[ok])
        self.raw = m.copy()
        # Lips and cheeks bridge the grooves between teeth, and slide over the biting edge as over a rounded one.
        filled = np.where(m > 0, m, 0.0)
        filled = grey_closing(filled, size=(11, 5), mode="nearest")
        for j in range(1, self.HEIGHTS) if not up else range(self.HEIGHTS - 2, -1, -1):
            k = j - 1 if not up else j + 1
            filled[:, j] = np.maximum(filled[:, j], filled[:, k] - 1.6 * self.STEP)
        for j in range(self.HEIGHTS - 2, -1, -1) if not up else range(1, self.HEIGHTS):  # past the gum: straight on
            k = j + 1 if not up else j - 1
            filled[:, j] = np.where(filled[:, j] < 0.85 * filled[:, k], filled[:, k], filled[:, j])
        smooth = np.maximum(gaussian_filter(filled, (1.6, 1.0), mode="nearest"), 0)
        for _ in range(4):  # smoothing shaves the corners off, canines above all; put back what it took, smoothly
            short = maximum_filter(np.maximum(m - smooth, 0), size=(5, 3), mode="nearest")
            smooth = smooth + gaussian_filter(short, (1.2, 0.8), mode="nearest")
        self.map, self.short = smooth, float((m - smooth).max())

    def __call__(self, p: np.ndarray, raw: bool = False) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        a = np.degrees(np.arctan2(p[:, 0] - self.axis[0], p[:, 2] - self.axis[1]))
        i, j = (a + self.SPAN) / (2 * self.SPAN) * self.ANGLES - 0.5, (p[:, 1] - self.base) / self.STEP - 0.5
        inside = (i > -0.5) & (i < self.ANGLES - 0.5) & (j > -0.5) & (j < self.HEIGHTS - 0.5)
        return np.where(inside, map_coordinates(self.raw if raw else self.map, [i, j], order=1, mode="nearest"), 0.0)

    def room(self, p: np.ndarray) -> np.ndarray:
        """Metres between a point and the row, along the horizontal; negative is inside it."""
        return np.hypot(p[:, 0] - self.axis[0], p[:, 2] - self.axis[1]) - self(p)


class Follow:
    """How much each skin point follows the upper and the lower edge of the lips, and which place along the mouth."""

    def __init__(self, skin: Skin, x: np.ndarray, upper: np.ndarray, lower: np.ndarray, reach: float = 0.024) -> None:
        n = len(x)
        a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
        w = 1.0 / np.maximum(3e-4, np.linalg.norm(x[a] - x[b], axis=1))
        A = sparse.csr_matrix((w, (a, b)), shape=(n, n))
        A = A + A.T
        deg = np.asarray(A.sum(1)).ravel()
        L = (sparse.diags(deg) - A).tocsr()
        # Distance along the skin from the lips' line, so that the upper lip does not count as near the lower.
        from scipy.sparse.csgraph import dijkstra

        cost = sparse.csr_matrix((np.linalg.norm(x[a] - x[b], axis=1), (a, b)), shape=(n, n))
        rim = np.unique(np.r_[upper, lower])
        far = dijkstra(cost, directed=False, indices=rim, limit=reach, min_only=True)
        self.far = dijkstra(cost, directed=False, indices=rim, limit=0.06, min_only=True)  # metres along the skin from the lips' edge
        near = np.isfinite(far)
        near[rim] = False
        free = np.flatnonzero(near)
        M = (L @ sparse.diags(1 / deg) @ L).tocsr()
        solve, held = splu(M[free][:, free].tocsc()), M[free][:, rim]
        arc = lambda c: (lambda s: s / s[-1])(np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[c], axis=0), axis=1))])
        t = np.zeros(n)
        t[upper], t[lower] = arc(upper), arc(lower)
        is_up, is_low = np.zeros(n), np.zeros(n)
        is_up[upper[1:-1]], is_low[lower[1:-1]] = 1, 1
        is_up[[upper[0], upper[-1]]] = is_low[[upper[0], upper[-1]]] = 0.5
        self.up, self.low = np.zeros(n), np.zeros(n)
        for out, known in ((self.up, is_up), (self.low, is_low)):
            out[rim] = known[rim]
            out[free] = np.clip(-solve.solve(held @ known[rim]), 0, 1)
        # Carried outward by plain averaging, which never overshoots. Only points that are reached count: whatever lies beyond would count as
        # place 0, her right corner, and pull her left side over there.
        self.place = t.copy()
        m = np.isfinite(self.far)
        m[rim] = False
        m = np.flatnonzero(m)
        inner, edge = A[m][:, m], A[m][:, rim]
        P = sparse.diags(np.asarray(inner.sum(1)).ravel() + np.asarray(edge.sum(1)).ravel()) - inner + 1e-9 * sparse.eye(len(m))
        self.place[m] = splu(P.tocsc()).solve(edge @ t[rim])
        self.near, self.rim, self.arc = near, rim, arc


def carried(skin: Skin, x: np.ndarray, upper: np.ndarray, lower: np.ndarray, held: np.ndarray, reach: float = 0.010) -> np.ndarray:
    """How much each skin point goes along when the jaw closes, slides or swings by itself.

    `held` is the jaw bone's own weight, which falls from 1 to 0 within a few millimetres beside the chin and shows as a step. Real skin
    stretches over the whole cheek, so the weight is spread along the surface by about `reach`, twice, with the lips' two edges kept apart.
    """
    is_sock = np.asarray(skin.groups["mouth_sock"]) > 0.5
    q = skin.quads[~is_sock[skin.quads].any(1)]
    n = len(x)
    size = np.linalg.norm(np.cross(x[q[:, 2]] - x[q[:, 0]], x[q[:, 3]] - x[q[:, 1]]), axis=1) / 2
    area = np.bincount(q.ravel(), np.repeat(size / 4, 4), n)
    a, b = q.ravel(), np.roll(q, -1, 1).ravel()
    K = sparse.csr_matrix((np.full(len(a), 0.5), (a, b)), shape=(n, n))
    K = K + K.T
    K = sparse.diags(np.asarray(K.sum(1)).ravel()) - K
    out = area > 0
    outer = np.flatnonzero(out)
    A = (sparse.diags(area) + reach**2 * K).tocsr()[outer][:, outer].tocsc()
    solve = splu(A)
    w = held[outer].copy()
    for _ in range(2):
        w = solve.solve(area[outer] * w)
    share = np.zeros(n)
    share[outer] = np.clip(w, 0, 1)
    # The lining hangs between the lips' edges and the bone's own weight further in.
    depth, origin = rings(skin, np.unique(np.r_[upper, lower]))
    m = depth > 0
    t = np.clip(depth[m] / 4, 0, 1)
    share[m] = (1 - t) * share[origin[m]] + t * held[m]
    if x[share > 0.01, 1].min() < x[lower, 1].min() - 0.15:
        raise ValueError("The jaw bone holds skin far below the chin. Has the skeleton changed?")
    return share


def rings(skin: Skin, rim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each point of the lining: how many steps it lies behind the lips' edge, and which edge point it hangs from. -1 elsewhere."""
    n = len(skin.groups["mouth_sock"])
    sock = np.asarray(skin.groups["mouth_sock"]) > 0.5
    a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
    A = sparse.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    depth, origin = np.full(n, -1), np.full(n, -1)
    depth[rim], origin[rim] = 0, rim
    now, k = rim, 0
    while len(now):
        k, fresh = k + 1, []
        for v in now:
            for w in A.indices[A.indptr[v] : A.indptr[v + 1]]:
                if sock[w] and depth[w] < 0:
                    depth[w], origin[w] = k, origin[v]
                    fresh.append(w)
        now = fresh
    return depth, origin


def clearance(depth: np.ndarray) -> np.ndarray:
    """Metres the lining keeps from the teeth, by how far behind the lips it lies. Its mesh is coarse in the cheeks, so flat pieces need more."""
    return np.interp(depth, [0, 1, 2, 3, 4], [0.0009, 0.0009, 0.0013, 0.0026, 0.0036])


# How closely the lining follows the lips' edge it hangs from, by steps behind it. The model's own lining lags, so that a lip pulled down
# leaves its inner side standing in front of the teeth.
HANG = [0.0, 1.0, 0.85, 0.5, 0.2, 0.0]
# Beside the corners it is the inside of the cheek and goes along with them, about as far back as the cheek does outside. Otherwise a smile
# stretches it into a wall in front of the back teeth.
HANG_SIDE = [0.0, 1.0, 1.0, 0.9, 0.65, 0.35, 0.1, 0.0]


def inner_surface(x: np.ndarray, depth: np.ndarray, rows: list[Reach]) -> np.ndarray:
    """Material inside the arch, under the tongue or behind the palate.

    Classify the coarse lining before its lip rings move. A point between
    the cheek and floor must not be sent through the teeth when subdivided.
    """
    r = np.linalg.norm(x[:, [0, 2]] - rows[0].axis, axis=1)
    return (depth > 3) & (r <= 0.6 * np.maximum(rows[0](x), rows[1](x)))


def lining(skin: Skin, x: np.ndarray, rows: list[Reach], upper: np.ndarray, lower: np.ndarray, palate) -> np.ndarray:
    """Shift of the mouth's inner lining. The lips get a rounded inner edge that ends against the teeth, and the rest is taken out of the teeth.

    The model's own lining falls almost straight down behind the edge, which makes a lip look like paper, and runs through the front teeth.
    """
    axis = rows[0].axis
    depth, origin = rings(skin, np.unique(np.r_[upper, lower]))
    move = np.zeros_like(x)
    side, corner = np.zeros(len(x)), np.zeros(len(x))
    for c, s in ((upper, 1.0), (lower, -1.0)):
        t = np.linspace(-1, 1, len(c))
        side[c] = s * np.sqrt(np.clip(1 - t**4, 0, 1))
        near = np.clip((abs(t) - 0.68) / 0.24, 0, 1)
        corner[c] = near * near * (3 - 2 * near)
    room = np.minimum(rows[0].room(x), rows[1].room(x))
    for k, (inward, away) in {1: (0.0027, 0.0006), 2: (0.0052, 0.0042), 3: (None, 0.0115)}.items():
        v = np.flatnonzero(depth == k)
        o = origin[v]
        d = x[o][:, [0, 2]] - axis
        r = np.linalg.norm(d, axis=1)
        y = x[o, 1] + side[o] * away
        q = np.c_[x[o, 0], y, x[o, 2]]
        wall = np.maximum(rows[0](q), rows[1](q)) + clearance(k) + 0.0004  # as far in as the teeth allow at that height
        to = np.maximum(wall, r - (inward if inward else 1.0) * (1 if k > 1 else np.clip(room[o] / 0.006, 0.4, 1)))
        across = axis + d / r[:, None] * to[:, None]
        # From a corner the cheek's inside runs straight back. Drawn in towards the middle, it would stand in an open mouth as a pink strip in front of the dark.
        along = x[o][:, [0, 2]] + np.c_[np.sign(d[:, 0]) * 0.22, np.full(len(o), -0.975)] * (inward or 0.0100)
        place = across + corner[o][:, None] * (along - across)
        out = place - axis
        far = np.linalg.norm(out, axis=1)
        q = np.c_[place[:, 0], y, place[:, 1]]
        place = axis + out * (np.maximum(far, np.maximum(rows[0](q), rows[1](q)) + clearance(k) + 0.0004) / far)[:, None]
        move[v] = np.c_[place[:, 0], y, place[:, 1]] - x[v]
    deep = np.flatnonzero((depth > 3) & ~inner_surface(x, depth, rows))
    for _ in range(3):
        p = x[deep] + move[deep]
        out = p[:, [0, 2]] - axis
        r = np.linalg.norm(out, axis=1)
        need = np.maximum(0, np.maximum(rows[0](p), rows[1](p)) + clearance(4) + 0.0004 - r)
        move[deep[:, None], [0, 2]] += (need / np.maximum(r, 1e-6))[:, None] * out
    roof = np.setdiff1d(np.flatnonzero((depth > 3) & (x[:, 1] > x[upper, 1].mean())), deep)  # behind the palate, not through it
    move[roof, 1] = np.maximum(0, palate(x[roof, 0], x[roof, 2]) + 0.002 - x[roof, 1])
    return move


def lining_colour(skin: Skin, ch: Character, upper: np.ndarray, lower: np.ndarray, wall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Colour of the mouth's lining, square root of linear, and how far inside each point lies, 0 at the lips' edge to 1.

    The body's own picture has plain skin there. Each point takes the lip's colour next to it, a little redder because it is wet, and
    further in the colour of the mouth's walls.
    """
    from PIL import Image

    ad = skin.adapter
    img = np.asarray(Image.open(ch.home / "actor/albedo.png").convert("RGB").resize((1024, 1024), Image.BOX), float) / 255
    img = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    rim = np.unique(np.r_[upper, lower])
    depth, origin = rings(skin, rim)
    back = np.full(ad.num_vertices, -1)
    back[skin.index] = np.arange(len(skin.index))
    q, uv = back[ad.quads], np.asarray(ad.quad_uvs_raw).reshape(-1, 4, 2)
    lip = (q >= 0).all(1) & np.isin(q, rim).any(1) & ~(depth[q] > 0).any(1)  # the first row of lip skin outside the edge
    total, seen = np.zeros((len(ch.x), 3)), np.zeros(len(ch.x))
    c = uv[lip].mean(1)  # a point in the middle of each face, clear of the seam
    see = img[np.clip(((1 - c[:, 1]) * 1024).astype(int), 0, 1023), np.clip((c[:, 0] * 1024).astype(int), 0, 1023)]
    for k in range(4):
        np.add.at(total, q[lip][:, k], see), np.add.at(seen, q[lip][:, k], 1)
    colour = np.zeros_like(total)
    colour[seen > 0] = total[seen > 0] / seen[seen > 0][:, None]
    for chain in (upper, lower):
        c = gaussian_filter(colour[chain], (1.5, 0), mode="nearest")
        t, k = np.linspace(0, 1, len(chain)), np.clip(np.linspace(0, 1, len(chain)), 0.16, 0.84)  # beside the corners there is plain skin, not lip
        colour[chain] = np.stack([np.interp(k, t, c[:, i]) for i in range(3)], 1)
    inside = np.interp(depth, [0, 1, 2, 3], [0, 0.35, 0.8, 1.0])
    m = depth > 0
    near = colour[origin[m]] * [1.0, 0.82, 0.82]
    colour[m] = near + (wall - near) * np.interp(depth[m], [1, 4], [0, 1])[:, None]
    return np.sqrt(colour), inside


def closing(arches: Arches, rest: np.ndarray, jaw: Jaw, forward, side) -> np.ndarray:
    """Degrees the jaw can close from rest before teeth touch (negative), for each forward and sideways shift in metres."""
    crown = arches.number > 0
    q = arches.quads[crown]
    t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    low = arches.lower[t].all(1)
    out = np.zeros((len(forward), len(side)))
    for i, f in enumerate(forward):
        for j, s in enumerate(side):
            lo, hi = -9.0, 12.0
            for _ in range(13):
                mid = (lo + hi) / 2
                R, m = jaw.pose(mid, f, s)
                lo, hi = (lo, mid) if bite_gap(rest, t[~low], rest @ R.T + m, t[low], 0.0005)[0] > 0.00004 else (mid, hi)
            out[i, j] = (lo + hi) / 2
    return out


def build(skin: Skin, dental: Dental, arches: Arches, ch: Character, teeth: np.ndarray | None, name: str, enamel=None, moods=None, lips=None, log=print, crowns: np.ndarray | None = None, *, master=None) -> dict:
    """crowns: the numbers of this person's 28 teeth (`mouth_teeth`). They and a gum round them take the place of the model's own surface, which still says where palate and tongue lie."""
    t0 = time.monotonic()
    ad, x = skin.adapter, ch.x
    fine = arches.smooth(ch.v[dental.index] - dental.mend * (name == "average")) if teeth is None else np.asarray(teeth, float)
    if teeth is None:  # nobody's teeth in particular: the average with a bite that closes
        dt, low, _ = settle(arches, fine)
        q = fine + arches.basis @ dt
        fine = np.where(arches.lower[:, None], turned(q, low, fine[arches.lower].mean(0)), q)
    jaw = Jaw.of(skin, x)
    R, m = jaw.pose(REST_OPEN)
    low1 = np.where(arches.lower[:, None], fine @ R.T + m, fine)[: arches.count][len(dental.upper) :].mean(0)
    if crowns is not None:
        arches = Mouthful.of(crowns, fine, arches.quads, arches.enamel, arches.lower)
        fine = arches.p
    probe = Bite(arches)
    if crowns is not None:
        from .mouth_occlusion import wear
        fine, cut = wear(fine * 1000., probe.t, probe.low)
        fine, cut = fine * .001, cut * .001
    else:
        fine, cut = probe.wear(fine)
    over = overlap(arches, fine)
    rest = np.where(arches.lower[:, None], fine @ R.T + m, fine)
    middle = np.median(rest[np.unique(arches.quads[np.isin(arches.number, (11, 21))])][:, 0])
    for low, ks in ((False, (16, 17, 26, 27)), (True, (46, 47, 36, 37))) if crowns is None else ():  # the model's gums flare out behind the last teeth, through the cheeks
        t = np.unique(arches.quads[np.isin(arches.number, ks)])
        most = np.percentile(abs(rest[t, 0] - middle), 98) + 0.0025
        g = arches.lower == low
        d = rest[g, 0] - middle
        rest[g, 0] = middle + np.sign(d) * (most - 0.001 * np.logaddexp(0, (most - abs(d)) / 0.001))
    axis = np.array([middle, rest[~arches.lower][:, 2].max() - 0.040])
    is_low = arches.lower[arches.quads].all(1)
    rows = [Reach(rest, arches.quads[~is_low], axis, True, arches.number[~is_low] > 0), Reach(rest, arches.quads[is_low], axis, False, arches.number[is_low] > 0)]

    # ---- teeth as the page draws them: one subdivision, lying on the finer surface
    one = Arches(dental, 1) if crowns is None else arches
    count, n = one.P.shape[0] if crowns is None else one.count, surface_normals(rest, arches.quads)
    p1, n1 = rest[:count], n[:count]
    tone = np.zeros((count, 4))
    tone[:, 0] = np.clip((one.enamel - 0.39) / 0.22, 0, 1)  # even on the gum line, where the fit has it
    row_of = {k: np.unique(one.quads[one.number == k]) if crowns is None else np.flatnonzero(one.crown == k) for k in np.unique(one.number[one.number > 0])}
    # Fitted meshes have a distinct set of vertices for each tooth.
    # Retain the FDI key in the fourth byte for measured enamel.
    measured = crowns is not None and "enamel_chart" in (enamel or {})
    tone[:, 3] = 0.0 if measured else 0.5
    for k, i in row_of.items():
        y = p1[i, 1]
        line, edge = np.percentile(y, 96 if k < 30 else 4), y.min() if k < 30 else y.max()
        tone[i, 1] = np.clip((y - line) / (edge - line), 0, 1) if crowns is None else one.past[i]
        tone[i, 3] = k / 255 if measured else 0.5 + (0.22 if k % 10 == 3 else -0.05 if k % 10 < 3 else 0.12)
    for w, r in enumerate(rows):
        m1 = one.lower == bool(w)
        groove = r(p1[m1]) - np.hypot(p1[m1][:, 0] - axis[0], p1[m1][:, 2] - axis[1])
        if crowns is not None:  # a tooth lies in the shade of its neighbours, not in that of the thin rim of gum round its neck
            row = is_low == bool(w)
            hard, bare = one.crown[m1] > 0, Reach(rest, arches.quads[row & (arches.number > 0)], axis, w == 0, arches.number[row & (arches.number > 0)] > 0)
            groove[hard] = np.minimum(groove, bare(p1[m1]) - np.hypot(p1[m1][:, 0] - axis[0], p1[m1][:, 2] - axis[1]))[hard]
        out = (n1[m1][:, [0, 2]] * (p1[m1][:, [0, 2]] - axis)).sum(1) / np.linalg.norm(p1[m1][:, [0, 2]] - axis, axis=1)
        front = np.clip((out - 0.1) / 0.4, 0, 1)  # only faces that look outward have neighbours to be in the shade of
        tone[m1, 2] = 1 - front * (1 - 1 / (1 + (np.maximum(0, groove - 0.0002) / 0.0016) ** 1.3))
    if crowns is not None:
        n1, tone = one.lit(n1, tone, p1, axis)
        tone[one.crown == 0, 1] = np.clip(one.far[one.crown == 0] / 5, 0, 1)  # gum is pale at its edge and redder further up (web/lab/mouth/enamel.js)

    # ---- the biting edges
    span = Reach.SPAN
    angles = np.linspace(-span, span, 64)
    edge = []
    for k, r in enumerate(rows):  # biting edge by angle: height and distance from the axis
        c = np.unique(arches.quads[(arches.number > 0) & (is_low == bool(k))])
        d = rest[c][:, [0, 2]] - axis
        a, rad = np.degrees(np.arctan2(d[:, 0], d[:, 1])), np.linalg.norm(d, axis=1)
        h, w = np.zeros(64), np.zeros(64)
        for i, g in enumerate(angles):
            m2 = abs(a - g) < 3.0
            if m2.sum() < 4:
                h[i], w[i] = (rest[c, 1].min() if k == 0 else rest[c, 1].max()), 0
                continue
            y = rest[c[m2], 1]
            e = y <= np.percentile(y, 6) if k == 0 else y >= np.percentile(y, 94)
            h[i], w[i] = y[e].mean(), rad[m2][e].mean()
        edge.append(np.stack([gaussian_filter(h, 1.0, mode="nearest"), gaussian_filter(w, 1.0, mode="nearest")], 1))

    # ---- tongue
    hard = arches if crowns is None else SimpleNamespace(quads=arches.quads, lower=arches.lower, number=np.where((arches.far[arches.quads] < 3).all(1) & is_low, np.maximum(arches.number, 1), arches.number))  # with the gum behind the lower teeth
    wall = np.stack([inner_wall(rest, arches, axis, edge, 0.0, 0.0045), inner_wall(rest, hard, axis, edge, 0.0055, 0.0095)])  # at the crowns, and at the gums under them
    gx, gz = np.linspace(axis[0] - 0.030, axis[0] + 0.030, 31), np.linspace(axis[1] - 0.030, axis[1] + 0.042, 37)
    dome = roof(rest, arches, gx, gz)
    from scipy.interpolate import RegularGridInterpolator

    up_to = RegularGridInterpolator((gx, gz), dome, bounds_error=False, fill_value=None)
    palate = lambda a, b: up_to(np.stack([np.clip(a, gx[0], gx[-1]), np.clip(b, gz[0], gz[-1])], 1))
    tq = ad.quads[np.isin(ad.quads, dental.tongue).all(1)]
    to = np.full(ad.num_vertices, -1)
    to[dental.tongue] = np.arange(len(dental.tongue))
    from ..sparse_multires import catmull_clark_operator

    low0 = ch.v[dental.lower].mean(0)
    op, tq1 = catmull_clark_operator(len(dental.tongue), to[tq])
    low_edge = float(rest[np.unique(arches.quads[np.isin(arches.number, (31, 41))])][:, 1].max())
    tongue = lay(op @ (ch.v[dental.tongue] + low1 - low0), tq1, axis, wall, palate, low_edge)

    # Where the tongue goes, fixed to the skull: the ridge behind the upper front teeth and the edge of those teeth.
    front = np.unique(arches.quads[np.isin(arches.number, (11, 21))])
    near_gum = front[rest[front, 1] > np.percentile(rest[front, 1], 70)]
    ridge_z = float(np.percentile(rest[near_gum, 2], 3)) - 0.0035
    tips = front[rest[front, 1] < rest[front, 1].min() + 0.0007]
    places = {"ridge": [float(palate(np.r_[middle], np.r_[ridge_z])[0]), ridge_z], "edge": [float(rest[front, 1].min()), float(rest[tips, 2].mean())],
              "low_edge": low_edge, "ends": [float(tongue[:, 2].min()), float(tongue[:, 2].max())]}

    # ---- skin: who follows the lips, how much room lies between skin and teeth, and the lining taken out of the teeth
    upper, lower = lip_loop(skin)
    follow = Follow(skin, x, upper, lower)
    move = lining(skin, x, rows, upper, lower, palate)
    finer = Fine(skin)
    P, quads1, src = body_vertices(skin, finer)
    is_sock = np.asarray(skin.groups["mouth_sock"]) > 0.5
    lined = np.repeat(is_sock[skin.quads].any(1), 4)  # which of the finer faces are lining
    move1 = P @ move
    move1[np.unique(quads1[~lined])] = 0  # the lips' edge itself stays exactly where the sculpt has it
    y1 = P @ x + move1
    depth, origin = rings(skin, np.unique(np.r_[upper, lower]))
    behind = P @ np.maximum(depth, 0).astype(float)
    inside = P @ inner_surface(x, depth, rows).astype(float)
    room = np.minimum(rows[0].room(y1), rows[1].room(y1))
    sock = P @ (skin.groups["mouth_sock"] > 0.5).astype(float)
    # Skin may come this close to the teeth: the lining all the way, the outside of a lip to two fifths of its resting thickness, less further out. At rest nothing moves.
    near = np.linalg.norm(y1 - np.r_[axis[0], y1[upper].mean(0)[1], axis[1] + 0.02], axis=1) < 0.075
    step = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
    along = P @ np.where(np.isfinite(follow.far), follow.far, 0.06)
    keep = 0.12 + 0.28 * step(0.020, 0.008, along)  # lips press flat, chin and cheeks are drawn thin
    least = np.where(sock > 0.5, np.minimum(clearance(behind), np.maximum(room - 0.0003, 0.0002)), np.minimum(keep * np.clip(room, 0, 0.014), room - 0.0003))
    out = y1[:, [0, 2]] - axis
    far = np.linalg.norm(out, axis=1)
    # The outer-tooth distance field only applies to the vestibule.
    # An edge crossing to the tongue side of the arch is interior too.
    least = np.where(inside > 0, -0.05, least)
    # How firmly teeth push: fully on the lining and the lips, fading along the skin, past the gum line, and where skin does not face outward
    # (under the chin, on the neck), so that no edge shows where it ends. The rim of a lip rolls inward and counts all the same.
    neck_line = [np.percentile(rest[np.unique(arches.quads[np.isin(arches.number, k)])][:, 1], c) for k, c in (((11, 21), 96), ((31, 41), 4))]
    facing = ((P @ surface_normals(x, skin.quads))[:, [0, 2]] * out).sum(1) / np.maximum(far, 1e-6)
    firm = step(0.055, 0.030, along) * np.maximum(step(0.10, 0.45, facing), step(0.016, 0.009, along)) * step(neck_line[0] + 0.014, neck_line[0] + 0.004, y1[:, 1]) * step(neck_line[1] - 0.014, neck_line[1] - 0.004, y1[:, 1])
    watch = firm > 1e-3
    firm = np.where(sock > 0.01, 1.0, firm * step(0.024, 0.011, along))  # further out a push shows as a bump, and the skin is too thick to need it
    share = carried(skin, x, upper, lower, ch.held)
    behind = depth
    beside = step(0.5, 0.9, abs(2 * follow.place - 1))
    hang = np.where(behind > 0, (1 - beside) * np.interp(behind, np.arange(len(HANG)), HANG) + beside * np.interp(behind, np.arange(len(HANG_SIDE)), HANG_SIDE), 0)
    carry = np.clip(P @ np.c_[share, hang], 0, 1)
    deep = (behind > 0) & (follow.up + follow.low < 0.01)  # too far back to follow a lip by itself, but it must know from which one it hangs
    of_up, of_low = np.isin(origin, upper), np.isin(origin, lower)
    follow.up[deep], follow.low[deep] = 0.01 * (of_up / np.maximum(1, of_up * 1 + of_low))[deep], 0.01 * (of_low / np.maximum(1, of_up * 1 + of_low))[deep]
    body = near & ((P @ follow.up + P @ follow.low > 1e-3) | watch | (sock > 0.01))
    pick = np.flatnonzero(body[src])
    first = np.full(P.shape[0], -1)
    first[src[::-1]] = np.arange(len(src))[::-1]
    table = np.c_[P @ follow.place * (COLUMNS - 1), P @ follow.up, P @ follow.low, least][src[pick]]
    shift = np.c_[move1, firm][src[pick]]

    # The lips' edge is a seam in the body's texture: its points exist twice, once for the lip and once for the lining.
    colours = {"enamel": [0.62, 0.56, 0.45], "gum": [0.46, 0.165, 0.15], **(enamel or {})}
    tint, inside = lining_colour(skin, ch, upper, lower, np.array(colours["gum"]) * [0.92, 0.80, 0.80])
    if not measured:
        colours.pop("enamel_chart", None)
    _, _, corners = split_corners(quads1, fine_uv(skin, finer, 1))
    lines = np.zeros(len(src), bool)
    lines[np.unique(corners[lined])] = True
    ink = np.c_[P @ tint, P @ inside][src[pick]] * lines[pick, None]
    assert lines[pick].sum() == lines.sum(), "part of the lining is not among the points that follow the mouth"

    # ---- the lips' two edges as columns, each between two body vertices
    ids, share = [], []
    for c in (upper, lower):
        s = follow.arc(c)
        at = np.linspace(0, 1, COLUMNS)
        i = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(c) - 2)
        ids.append(np.stack([first[c[i]], first[c[i + 1]]], 1)), share.append((at - s[i]) / (s[i + 1] - s[i]))
    # Points under the chin, which the jaw carries: they tell where the jaw is from what the face does.
    chin = np.flatnonzero((skin.groups["chin_region"] > 0.5) & ~skin.cavity)
    pointing = surface_normals(x, skin.quads)[chin]
    chin = chin[(pointing[:, 1] < -0.25) & (abs(x[chin, 0] - axis[0]) < 0.018)]
    forward, side = np.array([0.0, 0.002, 0.004]), np.array([-0.004, 0.0, 0.004])
    shut = closing(arches, rest, jaw, forward, side)

    pack = Pack()
    f32 = lambda a: np.asarray(a, np.float32)
    for k, m1 in (("upper", ~one.lower), ("lower", one.lower)):
        j = np.cumsum(m1) - 1
        pack.add(k + "_position", f32(p1[m1])), pack.add(k + "_normal", f32(n1[m1])), pack.add(k + "_tone", np.rint(tone[m1] * 255).astype(np.uint8))
        q = j[one.quads[m1[one.quads].all(1)]]
        triangles = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        pack.add(k + "_index", triangles.astype(np.uint16))
        if crowns is not None:
            from .mouth_scatter import surfaces, neighbours

            labels = np.where(tone[m1, 0] > .5, one.crown[m1], 0)
            adjacent = neighbours(p1[m1], n1[m1], labels, axis)
            outer, inner = surfaces(p1[m1], n1[m1], triangles, labels, axis, adjacent=adjacent)
            pack.add(k + "_outer", outer)
            pack.add(k + "_inner", inner)
            pack.add(k + "_adjacent", adjacent)
    pack.add("tongue_position", f32(tongue)), pack.add("tongue_normal", f32(surface_normals(tongue, tq1)))
    pack.add("tongue_line", f32(dorsal(tongue, middle)[1]))
    pack.add("tongue_index", np.vstack([tq1[:, [0, 1, 2]], tq1[:, [0, 2, 3]]]).astype(np.uint16))
    pack.add("reach_upper", f32(rows[0].map.T)), pack.add("reach_lower", f32(rows[1].map.T)), pack.add("wall", f32(wall)), pack.add("palate", f32(dome.T))
    pack.add("edge_upper", f32(edge[0])), pack.add("edge_lower", f32(edge[1])), pack.add("shut", f32(shut))
    pack.add("vertex", pick.astype(np.uint32)), pack.add("follow", f32(table)), pack.add("shift", f32(shift)), pack.add("carry", np.rint(carry[src] * 255).astype(np.uint8)), pack.add("ink", np.rint(np.clip(ink, 0, 1) * 255).astype(np.uint8))
    pack.add("lip_vertex", np.array(ids).astype(np.uint32)), pack.add("lip_share", f32(share)), pack.add("chin", first[chin].astype(np.uint32))
    about = {
        "character": ch.name, "teeth": name, "source": str(ch.home.relative_to(ROOT)), "vertices": len(src), "columns": COLUMNS, "axis": axis.tolist(), "span": span,
        "reach": {"angles": Reach.ANGLES, "heights": Reach.HEIGHTS, "step": Reach.STEP, "base": [r.base for r in rows]},
        "palate": {"x": [gx[0], gx[-1], len(gx)], "z": [gz[0], gz[-1], len(gz)]}, "tongue": places, "joint": jaw.joint.tolist(), "pivot": jaw.pivot.tolist(), "shut": {"forward": forward.tolist(), "side": side.tolist()},
        **colours, "rest_open": REST_OPEN, "moods": moods or {}, "lips": lips,
        "measured": {"overbite_mm": round(over[0] * 1e3, 2), "overjet_mm": round(over[1] * 1e3, 2), "ground_away_mm": round(cut * 1e3, 2), "closes_deg": round(float(shut[0, 1]), 2), "map_below_teeth_mm": round(max(r.short for r in rows) * 1e3, 2), "lip_over_tooth_mm": round(float(np.median(rows[0].room(x[upper[10:19]]))) * 1e3, 2)},
    } | ({"fine": True} if crowns is not None else {})  # close enough points for a picture of the mouth alone: the page need not lay new ones between them
    folder = ROOT / "web/public/lab/mouth" / ch.name
    if master is not None:
        portrait = master.finish(pack, about)
    elif name == "fitted":
        from .mouth_binding import preserve
        preserve(folder, ch.name, log)
    pack.write(folder / name, about)
    if master is not None:
        from .mouth_binding import write
        write(folder / "portrait.json", portrait)
        log("Neutral master", about["registration"])
    # Build duration belongs in the run log. Identical dental assets must have identical indexes.
    log(ch.name, name, about["measured"], "body vertices", len(pick), round(time.monotonic() - t0, 1), "s")
    return about


def main(argv: list[str]) -> None:
    import argparse
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actors", nargs="+")
    parser.add_argument("--master-library", type=Path, help="Register one fitted mouth to the archived master and films")
    args = parser.parse_args(argv)
    if args.master_library and len(args.actors) != 1:
        parser.error("A master library belongs to one actor")
    torch.set_num_threads(2)
    skin = Skin()
    dental = Dental(skin.adapter)
    arches = Arches(dental)
    for a in args.actors:
        name, home = a.split("=")
        home, _, found = home.partition(":")
        ch = Character.load(skin, dental, name, ROOT / "workspace/joint" / home.removeprefix("workspace/joint/"))
        seen = (ROOT / found).with_name("moods.json") if found else None  # how far the teeth are apart in this person's expressions, and how much shows
        lines = (ROOT / found).with_name("lips.png") if found else None  # the creases of this person's lips, from mouth_lips.py
        lips = {k: v for k, v in json.loads(lines.with_suffix(".json").read_text()).items() if k in ("light", "past", "levels", "contrast", "tall_mm", "red", "soft", "line", "line_ends", "seam", "seam_rgb", "crease_rgb", "portrait")} if lines and lines.exists() else None
        if lips:
            to = ROOT / "web/public/lab/mouth" / name
            to.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lines, to / "lips.png")
            from .mouth import landmarks
            from .mouth_moods import rim_slots

            point = dict(zip(*(a.tolist() for a in landmarks(skin.adapter))))
            lips["corners"] = [round(float(ch.v[point[int(k)], 0]), 6) for k in rim_slots(skin)[0][[0, -1]]]  # where the picture's two corners lie on this body
        moods = None
        from .mouth_fit import FAILED  # that module builds on this one

        if seen and seen.exists():  # with the outline of the open mouth in every picture whose teeth support its camera
            moods = {k: {**{n: v.get(n) for n in ("open", "upper", "lower", "apart")}, "lips": [p["lips"] for p in v["pictures"] if p["support"] < FAILED and p.get("lips")]}
                     for k, v in json.loads(seen.read_text()).items()}  # fmt: skip
            moods = {k: v for k, v in moods.items() if v["open"] is not None or v["lips"]}  # hidden lower teeth leave the jaw unknown, and the outline of the lips still counts
        master = None
        if args.master_library:
            from .mouth_master import Master

            if not lips or not found:
                raise ValueError("A master fit needs a measured lip texture and teeth")
            master = Master.load(ch, ROOT / args.master_library, lines.with_suffix(".json"))
        build(skin, dental, arches, ch, None, "average", moods=moods, lips=lips)  # as Google's model has them, to compare with
        if found:
            z = np.load(ROOT / found)
            teeth = z["teeth"]  # as the large pictures show them. Until 30 December crowns were stretched and squared here after the small talking films, which show neither gum nor gaps
            colours, tone = {k: z[k].tolist() for k in ("enamel", "gum", "enamel_chart") if k in z}, (ROOT / found).with_name("film_tone.json")
            if tone.exists():  # what her talking films say about the colour of the teeth beside the skin (web/lab/mouth/tune.js), which pictures of bared teeth bleach
                told = json.loads(tone.read_text())
                # The films' lamps were found from the skin, and while the skin was too warm they came out bluish. `lamp` is what a white card looks like in them; the teeth's own colour is without it.
                colours["enamel_film"] = [round(a * b, 4) for a, b in zip(told["enamel"], told.get("lamp", (1, 1, 1)))]
                colours |= {k: told[k] for k in ("lips_deepen", "lips_hue") if k in told}  # and about the red of her lips: more of it while she speaks (red.js)
            told = (ROOT / found).with_name("crowns.json")  # `mouth_teeth`: each crown by its own numbers
            cast = json.loads(told.read_text()) if told.is_file() else {}
            if cast.get("calibration") and "cheek" in z:
                from .mouth_calibration import arch_colours
                recorded = arch_colours(cast["calibration"], z["cheek"])
                if recorded:
                    colours.update(recorded)
                    print("Recorded incisor reflectance", recorded)
            crowns = np.array(cast["teeth"], float) if "teeth" in cast else None
            if master is not None:
                if crowns is None:
                    raise ValueError("A master fit needs individually measured crowns")
                teeth, crowns = master.seat(to / "average", teeth, crowns)
            build(skin, dental, arches, ch, teeth, "fitted", colours, moods, lips,
                  crowns=crowns, master=master)
        else:  # no pictures of this person's teeth yet: people's average, with the upper row mended
            build(skin, dental, arches, ch, None, "fitted")


if __name__ == "__main__":
    main(sys.argv[1:])
