"""Fingernails and toenails, which the body model lacks.

    python -m thrum_pipeline.sculpt.joint.nails workspace/joint/ciara2 --tag v8

- Every close-up of a hand or foot is laid on the sculpt as `refine.py` left it, and then each finger end a little more for itself.
- The skin of a finger end is laid flat. On that map all nails look alike, and one is found as the rounded outline that parts two colours.
- One picture errs, and no person's pictures show all twenty. So a hand's nails share one width, one length and one white edge: the middle
  of everything that was found, measured against an ordinary hand's. The same goes for the feet.
- Where a nail sits round its finger is an ordinary hand's, moved by what the pictures say as far as they agree. Pictures of curled fingers
  can be 60 degrees out, and a nail beside the way its finger bends would look broken as soon as the hand moves.
- A nail is a sheet bent round the finger. The skin's points slide until one row of them runs along either side of its outline. Inside, the
  skin lies on the sheet. Beside it, it swells into a fold, and before it, it stays below the white edge.

Nothing is set by hand and no number depends on the person. Writes `nails_rest.npy`, `free_after_nails.npy` and `nails.npz` (see `keep`).
"""

from __future__ import annotations

import argparse
import heapq
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..sparse_multires import catmull_clark_operator
from .ears import Cameras, _np_normals, _raster, _unit, ramp
from .model import Skin
from .texture import to_linear, to_srgb

MM = 1000.0
# An ordinary hand's and foot's nails: half the width and half the whole length, mm; and degrees round the finger from the back of the hand
# (+ toward the thumb), or round the toe from above (+ toward the big toe).
ORDINARY = {
    "thumb": (6.6, 7.3, -85.0), "index": (5.0, 6.1, -20.0), "middle": (5.1, 6.3, -9.0), "ring": (4.7, 5.9, 0.0), "pinky": (3.9, 5.1, 8.0),
    "toe1": (7.6, 6.2, 5.0), "toe2": (4.3, 3.6, 3.0), "toe3": (3.9, 3.3, 0.0), "toe4": (3.5, 3.0, -14.0), "toe5": (2.9, 2.4, -42.0),
}  # fmt: skip
FINGERS, TOES = ("thumb", "index", "middle", "ring", "pinky"), ("toe1", "toe2", "toe3", "toe4", "toe5")
# Against those: width and length. Then mm: the white edge, and how far it ends behind the finger's tip. Then how far root and tip are rounded, in half widths.
KIND = {"hand": dict(wide=0.9, long=0.95, white=1.2, behind=0.5, root=0.75, tip=0.75), "foot": dict(wide=1.0, long=0.95, white=0.7, behind=2.5, root=0.8, tip=0.25)}
TINTS = {"pink": [1.08, 1.25, 1.40], "white": [1.18, 1.60, 1.65]}  # bed and white edge against the skin's colour, linear, where no picture shows any
SEES = {"left_hand": ("back", "back_west", "west"), "right_hand": ("back", "back_east", "east"), "left_foot": ("above", "front", "front_west"), "right_foot": ("above", "front", "front_east")}
MAP, FINE = 30.0, 0.1  # the flat map's width and fineness, mm
RHO = 0.25  # fineness at which finger ends are laid on pictures, mm
SURE = 0.9  # a nail found with less than this is not believed
INSIDE = 0.45  # mm: as far inside a nail's sides, which are pale and lie under the skin's edge, runs the outline that is found (31 nails looked at by eye)


def _step(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


# ---------------------------------------------------------------- finger ends
@dataclass
class Digit:
    """The end of a finger or toe with axes of its own, mm: along its middle line, and round it from the back of the hand or from above."""

    side: str
    name: str
    ids: np.ndarray  # its points on the fine skin
    T: np.ndarray  # its triangles, counted within `ids`
    X: np.ndarray
    along: np.ndarray  # nearly the way it points
    back: np.ndarray  # nearly the way its nail faces
    light: np.ndarray  # the edges of the lighter mesh that is animated, whose points are the first of the fine ones
    few: np.ndarray  # and its triangles, every quad cut both ways
    n: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """Skin round a straight finger faces away from its middle line. So the line is the way the skin faces least, all sides but the under one
        together, leaning on what was given. It runs half way between the sides."""
        X, T, given = self.X, self.T, _unit(self.along)
        self.n = _np_normals(X, T)
        face = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        size = np.linalg.norm(face, axis=1)
        n, m, a, big = face / np.maximum(size, 1e-12)[:, None], X[T].mean(1), given, self.name == "toe1"
        lo, hi = (7, 22) if self.part == "hand" else (6, 34) if big else (4, 16)
        across, level = np.eye(3) - np.outer(given, given), np.outer(self.back, self.back) / (self.back @ self.back)
        lean = 0.3 * across if self.part == "hand" else 0.03 * across + 0.1 * level  # fingers have bones, toes only a rough direction and lie on the ground
        for _ in range(5):
            z, up = (X @ a).max() - m @ a, _unit(self.back - (self.back @ a) * a)
            w = size * ((z > lo) & (z < hi) & (n @ up > -0.3) & (np.abs(n @ a) < 0.75))
            w /= w.sum()
            v = np.linalg.eigh((n * w[:, None]).T @ n + lean)[1][:, 0]
            a = v * np.sign(v @ given)
        self.along, self.up = a, _unit(self.back - (self.back @ a) * a)
        self.across = np.cross(self.up, a) * (1 if (self.side == "left") == (self.part == "hand") else -1)  # toward the thumb or the big toe
        self.tip = (X @ a).max()
        z = self.tip - X @ a
        E = _edges(T)
        near = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (len(X), len(X))).tocsr()
        self.broad = self.n
        for _ in range(int(np.clip((1.5 / np.median(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1))) ** 2, 1, 12))):  # how the skin faces, taken over some 3 mm
            self.broad = _unit(self.broad + near @ self.broad)
        slab = X[(z > lo) & (z < lo + 5) & (self.n @ self.up > -0.3)]
        F = np.stack([self.across, self.up, a])
        q = slab @ F.T
        self.c = (q.max(0) + q.min(0)) / 2 @ F

    @property
    def part(self) -> str:
        return "hand" if self.name in FINGERS else "foot"

    @property
    def start(self) -> int:
        """Where an ordinary nail has its middle."""
        _, half, turn = ORDINARY[self.name]
        return self.spot(turn, 0.95 * half + KIND[self.part]["behind"])

    @property
    def inward(self) -> int:
        """1 where right on the flat map, tip up, is toward the thumb or the big toe, else -1."""
        return 1 if self.side == "left" else -1

    def turn(self, v: np.ndarray) -> float:
        """How far round the finger a direction points, degrees."""
        return float(np.degrees(np.arctan2(v @ self.across, v @ self.up)))

    def line(self, behind: float) -> np.ndarray:
        return self.c + ((self.tip - behind) - self.c @ self.along) * self.along

    def spot(self, turn: float, behind: float, place: float | None = None) -> int:
        """The skin point that faces `turn` degrees round the finger and lies there too, or at `place`, `behind` mm from its tip."""

        def off(v, turn):
            d = np.cos(np.radians(turn)) * self.up + np.sin(np.radians(turn)) * self.across
            return np.degrees(np.arccos(np.clip(_unit(v - (v @ self.along)[:, None] * self.along) @ d, -1, 1)))

        place = turn if place is None else place
        return int(np.argmin((off(self.broad, turn) / 12) ** 2 + (off(self.X - self.c, place) / 20) ** 2 + (self.tip - self.X @ self.along - behind) ** 2))


def _share(skin: Skin, fine, names: list[str]) -> np.ndarray:
    """How much every fine skin point hangs on these bones, 0 to 1."""
    w, ix = skin.lbs_w.numpy(), skin.lbs_idx.numpy()
    return np.asarray(fine.P @ (w * np.isin(ix, [skin.joint[a] for a in names])).sum(1).astype(float))


def digits(skin: Skin, fine, x: np.ndarray, joints: np.ndarray) -> list[Digit]:
    """All twenty finger and toe ends of the resting skin `x` (m)."""
    share = lambda names: _share(skin, fine, names)
    quads = catmull_clark_operator(len(skin.index), skin.quads)[1]
    light, both, out = _edges(quads), np.concatenate([quads[:, k] for k in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])]), []

    def add(side, name, m, along, back):
        local = np.full(len(x), -1)
        local[m] = np.arange(len(m))
        T = local[fine.tris]
        some = lambda t: t[(t >= 0).all(1)]
        out.append(Digit(side, name, m, some(T), x[m] * MM, along, back, some(local[light]), some(local[both])))

    for side, sign in (("left", 1), ("right", -1)):
        j = lambda f, k: joints[skin.joint[f"{side}_hand_{f}_{k}"]]
        back = np.cross(j("index", 1) - j("pinky", 1), j("middle", 3) - j("middle", 1)) * sign
        for f in FINGERS:
            add(side, f, np.flatnonzero(share([f"{side}_hand_{f}_{b}" for b in (2, 3)]) > 0.3), j(f, 4) - j(f, 3), back)
    for side, sign in (("left", 1), ("right", -1)):
        foot = np.flatnonzero(share([f"{side}_foot", f"{side}_toe_base"]) > 0.5)
        local = np.full(len(x), -1)
        local[foot] = np.arange(len(foot))
        T = local[fine.tris]
        way, whose, far = _toes(x[foot] * MM, T[(T >= 0).all(1)], sign)
        for i, name in enumerate(TOES):
            m = foot[(whose == i) & (far < (46 if i == 0 else 24))]
            add(side, name, m, way, np.array([0.0, 1, 0]))
    return out


def _hills(d: np.ndarray, near: list[list[int]]) -> np.ndarray:
    """How far every point stands out: how much lower one must go before its hill meets a higher one. 0 for points that are no peak."""
    top, out = np.full(len(d), -1), np.zeros(len(d))

    def root(i):
        while top[i] != i:
            top[i] = i = top[top[i]]
        return i

    order = np.argsort(-d)
    for i in order:
        hills = {root(j) for j in near[i] if top[j] >= 0}
        top[i] = i
        for h in hills:
            a, b = sorted((root(i), h), key=lambda k: d[k])
            if a != b:
                out[a], top[a] = d[a] - d[i], b
    out[order[0]] = np.inf
    return out


def _toes(x: np.ndarray, T: np.ndarray, sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The way a foot's toes point, roughly; and for every point which toe's tip is nearest along the skin (0 is the big toe), and how near (mm)."""
    E, n = _edges(T), _np_normals(x, T)
    front = np.flatnonzero(x[:, 2] > x[:, 2].max() - 75)
    local = np.full(len(x), -1)
    local[front] = np.arange(len(front))
    near = [[] for _ in front]
    for a, b in local[E][(local[E] >= 0).all(1)]:
        near[a].append(b)
        near[b].append(a)
    best = (-1.0, None, None)
    for turn in np.radians(np.arange(0, 51, 10)):  # feet turn out by different amounts: take the way in which even the least of five toes stands out
        way = np.array([sign * np.sin(turn), 0, np.cos(turn)])
        out = _hills(x[front] @ way, near)
        five = np.argsort(-out)[:5]
        if out[five[4]] > best[0]:
            best = out[five[4]], way, front[five]
    _, way, tips = best
    tips = tips[np.argsort(x[tips] @ np.cross([0, 1.0, 0], way) * sign)]
    d = x[E[:, 1]] - x[E[:, 0]]
    l = np.linalg.norm(d, axis=1)
    hollow = np.maximum(0, -((n[E[:, 1]] - n[E[:, 0]]) * d).sum(1) / l)  # how far the skin turns inward; to cross from toe to toe it turns half round
    W = sparse.coo_matrix((l + 12 * hollow, (E[:, 0], E[:, 1])), (len(x), len(x)))
    far, _, source = dijkstra(W, directed=False, indices=tips, min_only=True, return_predecessors=True)
    whose = np.full(len(x), -1)
    for i, t in enumerate(tips):
        whose[source == t] = i
    return way, whose, far


# ---------------------------------------------------------------- the skin laid flat
def unroll(x: np.ndarray, T: np.ndarray, start: int, toward: np.ndarray, reach: float) -> np.ndarray:
    """A first flat map: mm across and mm toward `toward` of the points within `reach` of `start`, laid down one after the other."""
    n, near = _np_normals(x, T), [[] for _ in range(len(x))]
    for a, b in _edges(T):
        near[a].append(b)
        near[b].append(a)

    def carry(f, a, b):  # the frame of one point, turned as the skin turns on the way to the next
        v = np.cross(a, b)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return f @ (np.eye(3) + K + K @ K / (1 + max(float(a @ b), -0.99))).T

    u, frame = np.full((len(x), 2), np.nan), np.zeros((len(x), 2, 3))
    up = _unit(toward - n[start] @ toward * n[start])
    frame[start], u[start] = (np.cross(up, n[start]), up), 0
    heap, best, done = [(0.0, start)], {start: 0.0}, set()
    while heap:
        far, i = heapq.heappop(heap)
        if i in done:
            continue
        done.add(i)
        if i != start:
            known, w, q = [j for j in near[i] if j in done and j != i], [], []
            for j in known:
                d = x[i] - x[j]
                l = max(1e-9, np.linalg.norm(d))
                g = (frame[j] + carry(frame[j], n[j], n[i])) @ d
                q.append(u[j] + g / max(1e-9, np.linalg.norm(g)) * l)
                w.append(1 / l)
            u[i] = np.average(q, axis=0, weights=w)
            p = min(known, key=lambda j: np.linalg.norm(u[j]))
            frame[i] = carry(frame[p], n[p], n[i])
        if far > reach:
            continue
        for j in near[i]:
            d = far + np.linalg.norm(x[j] - x[i])
            if j not in done and d < best.get(j, np.inf):
                best[j] = d
                heapq.heappush(heap, (d, j))
    return u


def flatten(d: Digit, start: int, reach: float, rounds: int = 40, middle: float = 6.5) -> np.ndarray:
    """The finger end laid flat round a point with as little stretching as can be, least of all near it. nan where the map does not reach."""
    first = unroll(d.X, d.T, start, d.along, reach)
    ok = np.isfinite(first).all(1)
    t = d.T[ok[d.T].all(1)]
    use = np.unique(t)
    local = np.full(len(d.X), -1)
    local[use] = np.arange(len(use))
    t, X, U, s = local[t], d.X[use], first[use].copy(), int(local[start])
    # Each triangle's own shape in the plane, and the map from its corners to how its shape changes.
    e1, e2 = X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]
    l = np.maximum(np.linalg.norm(e1, axis=1), 1e-6)
    a = _unit(e1)
    p = (e2 * a).sum(1)
    h = np.maximum(np.linalg.norm(e2 - p[:, None] * a, axis=1), 1e-6)
    G = np.zeros((len(t), 2, 3))
    G[:, 0, 0], G[:, 0, 1] = -1 / l, 1 / l
    G[:, 1, 0], G[:, 1, 1], G[:, 1, 2] = -1 / h + p / (l * h), -p / (l * h), 1 / h
    far = np.linalg.norm(U[t].mean(1), axis=1)
    w = l * h / 2 * (np.exp(-((far / middle) ** 4)) + 0.03)
    if (_area(U, t) * w).sum() < 0:  # the map looks at the skin from outside, whichever way its triangles run
        G[:, 1] *= -1
    k, m = len(t), len(U)
    D = sparse.coo_matrix((G.ravel(), (np.repeat(np.arange(2 * k), 3), np.tile(t[:, None], (1, 2, 1)).ravel())), (2 * k, m)).tocsr()
    W = sparse.diags(np.repeat(w, 2))
    pin = sparse.coo_matrix(([1e3 * w.max()], ([s], [s])), (m, m))
    solve = splu((D.T @ W @ D + sparse.eye(m) * 1e-9 + pin).tocsc())
    for _ in range(rounds):  # as rigid as possible: turn every triangle to its best, then fit the points to them
        J = (D @ U).reshape(k, 2, 2)
        c, q = J[:, 0, 0] + J[:, 1, 1], J[:, 0, 1] - J[:, 1, 0]
        r = np.maximum(np.hypot(c, q), 1e-12)
        R = np.stack([np.stack([c, q], 1), np.stack([-q, c], 1)], 1) / r[:, None, None]
        U = solve.solve(D.T @ (W @ R.reshape(2 * k, 2)))
    U -= U[s]
    J = (D @ U).reshape(k, 2, 2)
    size = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    # Up on the map is toward the tip.
    near = np.linalg.norm(U, axis=1) < 4
    v = _unit(d.along - (d.along @ d.n[start]) * d.n[start]) @ np.linalg.lstsq(X[near] - X[s], U[near], rcond=None)[0]
    b = np.arctan2(v[0], v[1])
    U = U @ np.array([[np.cos(b), np.sin(b)], [-np.sin(b), np.cos(b)]])
    bad = np.zeros(m, bool)
    bad[t[(size < 0.25) | (size > 4)]] = True
    out = np.full((len(d.X), 2), np.nan)
    out[use[~bad]] = U[~bad]
    return out


def _reader(u: np.ndarray, *what: np.ndarray) -> LinearNDInterpolator:
    """What the skin has at any place of its flat map."""
    ok = np.isfinite(u).all(1)
    return LinearNDInterpolator(u[ok], np.column_stack(what)[ok])


def _edges(T: np.ndarray) -> np.ndarray:
    """Every edge of some triangles or quads once."""
    return np.unique(np.sort(np.stack([T, np.roll(T, -1, 1)], -1).reshape(-1, 2), 1), axis=0)


def _area(u: np.ndarray, T: np.ndarray) -> np.ndarray:
    a, b, c = u[T[:, 0]], u[T[:, 1]], u[T[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])


# ---------------------------------------------------------------- the nail and the skin round it
class Outline:
    """A nail's outline on the flat map: straight sides, each end half an oval. Its own axes run across it and toward the tip."""

    def __init__(self, at, wide: float, half: float, root: float, tip: float, turn: float = 0.0, white: float = 1.0) -> None:
        fit = min(1, 1.9 * half / (root + tip))  # both rounded ends together are never longer than the nail
        self.at, self.wide, self.half, self.root, self.tip, self.white = np.asarray(at, float), wide, half, (root := fit * root), (tip := fit * tip), white
        t = np.radians(turn)
        self.R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        a, p = np.linspace(0, np.pi / 2, 64), 2 / 2.2
        one = np.vstack([np.c_[wide * np.sin(a) ** p, -half + root * (1 - np.cos(a) ** p)], np.c_[np.full(64, wide), np.linspace(-half + root, half - tip, 64)][1:-1], np.c_[wide * np.cos(a) ** p, half - tip * (1 - np.sin(a) ** p)]])
        full = np.vstack([one, one[::-1][1:-1] * [-1, 1]])
        ring = np.vstack([full, full[:1]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
        k = np.arange(400) / 400 * s[-1]
        self.line = np.c_[np.interp(k, s, ring[:, 0]), np.interp(k, s, ring[:, 1])]
        g = np.roll(self.line, -1, 0) - np.roll(self.line, 1, 0)
        self.out, self.tree = _unit(np.c_[g[:, 1], -g[:, 0]]), cKDTree(self.line)

    def own(self, u: np.ndarray) -> np.ndarray:
        return (u - self.at) @ self.R.T

    def covers(self) -> np.ndarray:
        """Which places of a whole flat map lie inside."""
        g = (np.arange(int(MAP / FINE)) + 0.5) * FINE - MAP / 2
        return self.depth(self.own(np.stack(np.meshgrid(g, -g), -1).reshape(-1, 2)))[0].reshape(len(g), len(g)) > 0

    def depth(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far inside the outline (mm, below 0 outside), and the nearest place on it."""
        d, i = self.tree.query(q)
        return np.where(((q - self.line[i]) * self.out[i]).sum(1) < 0, d, -d), i

    def at_tip(self, i: np.ndarray) -> np.ndarray:
        """1 along the white edge, 0 along sides and root."""
        return _step((self.line[i, 1] - (self.half - self.tip)) / (0.8 * self.tip))

    def at_root(self, i: np.ndarray) -> np.ndarray:
        return _step((-self.line[i, 1] - (self.half - self.root)) / (0.8 * self.root))


class Sheet:
    """The nail itself: a sheet bent round the finger and a little along it, laid on the skin it is grown to: up to `grown` of the way from its middle to its tip."""

    def __init__(self, nail: Outline, q: np.ndarray, x: np.ndarray, n: np.ndarray, grown: float = 0.35) -> None:
        d, _ = nail.depth(q)
        k = (d > 0.12 * nail.wide) & (q[:, 1] < grown * nail.half)
        X, Q = x[k], q[k]
        g = np.linalg.lstsq(np.c_[Q, np.ones(len(Q))], X, rcond=None)[0]
        z = _unit(n[k].mean(0))
        y = _unit(g[1] - z * (g[1] @ z))
        F0, usual = np.stack([np.cross(y, z), y, z]), np.array([1 / (1.3 * nail.wide), 1 / 55.0])

        def put(v):
            a = np.linalg.norm(v[:3])
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + K * (np.sin(a) / a if a > 1e-9 else 1) + K @ K * ((1 - np.cos(a)) / a**2 if a > 1e-9 else 0.5)
            self.F, self.o, self.bend = R @ F0, g[2] + v[3:6] @ F0, np.maximum(v[6:8], 1e-4)

        def miss(v):
            put(v)
            r = (self.at(Q) - X) @ F0.T
            return np.r_[(r * [0.5, 0.3, 1]).ravel(), 0.1 * np.sqrt(len(Q)) * (v[6:8] - usual) / [0.25 * usual[0], 0.012]]

        put(least_squares(miss, np.r_[np.zeros(6), usual], x_scale=np.r_[0.1, 0.1, 0.1, 1, 1, 1, 0.05, 0.02], loss="soft_l1", f_scale=0.3).x)
        self.off = float(np.sqrt((((self.at(Q) - X) @ self.F.T)[:, 2] ** 2).mean()))

    def at(self, q: np.ndarray) -> np.ndarray:
        a, b = q[:, 0] * self.bend[0], q[:, 1] * self.bend[1]
        return self.o + np.outer(np.sin(a) / self.bend[0], self.F[0]) + np.outer(np.sin(b) / self.bend[1], self.F[1]) - np.outer((1 - np.cos(a)) / self.bend[0] + (1 - np.cos(b)) / self.bend[1], self.F[2])

    def normal(self, q: np.ndarray) -> np.ndarray:
        a, b = q[:, 0] * self.bend[0], q[:, 1] * self.bend[1]
        return _unit(np.cross(np.outer(np.cos(a), self.F[0]) - np.outer(np.sin(a), self.F[2]), np.outer(np.cos(b), self.F[1]) - np.outer(np.sin(b), self.F[2])))


GROWN = {"hand": 0.35, "foot": 0.8}  # how far toward its tip a nail lies on the skin, in half lengths from its middle: a toenail hardly stands free
GAP = 0.15  # half the way from the row of points inside a nail's outline to the row outside, mm


def line_up(u: np.ndarray, T: np.ndarray, light: np.ndarray, nail: Outline, reach: float = 3.5, rounds: int = 120) -> np.ndarray:
    """Slide the skin's points on the flat map until one row runs just inside the outline and one just outside; what lies near evens out.

    Of every edge the outline cuts one end goes to the inner row and the other to the outer, free to slide along it. That is done to the edges `light` of the mesh that
    is animated, which has only every fourth point. The points between follow: those between two of one row join it, and those between the rows run half way.
    """
    q, E = nail.own(u), _edges(T)
    ok = np.isfinite(q).all(1)
    a, b = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]
    g = ok[a] & ok[b]
    near = sparse.coo_matrix((np.ones(g.sum()), (a[g], b[g])), (len(q), len(q))).tocsr()
    mean = sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
    q = np.where(ok[:, None], q, 0)
    d = np.where(ok, nail.depth(q)[0], -99.0)
    light = light[ok[light].all(1)]
    want = np.full(len(q), np.nan)
    row = np.unique(light[(d[light] > 0).sum(1) == 1])
    row = row[np.abs(d[row]) < reach]  # an edge that spans the cleft between two toes ends far away: that end stays
    want[row] = np.where(d[row] > 0, GAP, -GAP)
    few = np.zeros(len(q), bool)
    few[light] = True
    for _ in range(2):  # first the points half way along the light mesh's edges, then those in the middle of its faces
        for i in np.flatnonzero(ok & ~few & np.isnan(want)):
            j = near.indices[near.indptr[i] : near.indptr[i + 1]]
            known = want[j[few[j]]] if few[j].sum() == 2 else want[j[~few[j]]]
            if len(known) >= 2 and np.isfinite(known).sum() >= max(2, len(known) - 1):
                want[i] = np.nanmean(known)
    on = np.flatnonzero(np.isfinite(want))
    free, move = ok & (np.abs(d) < reach), np.zeros_like(q)
    free[on] = True
    for _ in range(rounds):
        move = np.where(free[:, None], 0.96 * (mean @ move), 0)
        p = q[on] + move[on]
        far, i = nail.depth(p)
        move[on] = p - nail.out[i] * (want[on] - far)[:, None] - q[on]
    flat = T[ok[T].all(1)]
    size = _area(q, flat)
    for share in (1, 0.7, 0.4, 0.2, 0):  # where the mesh is too coarse to follow the outline, skin would fold over itself: then it goes only part of the way
        if (_area(q + share * move, flat) * size < 0).sum() <= 1:
            break
    q = q + share * move
    q[~ok] = np.nan
    return q


def under(sheet: Sheet, nail: Outline, X: np.ndarray, T: np.ndarray, clear: float = 0.10, rounds: int = 40) -> np.ndarray:
    """The skin's points (mm), pushed down wherever one of its triangles would come up through the nail; over its very rim lies the skin's edge."""
    g = np.arange(-max(nail.wide, nail.half), max(nail.wide, nail.half) + 0.1, 0.12)
    q = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    q = q[nail.depth(q)[0] > 0.08]
    P, N = sheet.at(q), sheet.normal(q)
    tree = cKDTree(P)
    B = np.array([(a, b, 5 - a - b) for a in range(6) for b in range(6 - a)]) / 5
    T, X = T[tree.query(X[T].mean(1))[0] < 4], X.copy()
    for _ in range(rounds):
        S = np.einsum("bk,tkj->tbj", B, X[T])
        i = tree.query(S)[1]
        d = S - P[i]
        z = (d * N[i]).sum(-1)
        over = np.where((np.linalg.norm(d - z[..., None] * N[i], axis=-1) < 0.12) & (np.abs(z) < 3), z + clear, 0)
        j, k = over.argmax(1), np.arange(len(T))
        most = over[k, j]
        if most.max() < 0.01:
            break
        w = B[j] * most[:, None] / (B[j] ** 2).sum(1, keepdims=True)
        down = np.zeros(len(X))
        np.maximum.at(down, T, np.where(most[:, None] > 0, w, 0))
        way = np.zeros_like(X)
        np.add.at(way, T, (np.where(most[:, None] > 0, w, 0))[..., None] * N[i[k, j]][:, None])
        X -= _unit(way) * down[:, None]
    return X


def dress(d: Digit, u: np.ndarray, nail: Outline, *, bed: float = 0.25, side: float = 0.30, root: float = 0.36, lip: float = 0.50) -> tuple[np.ndarray, dict]:
    """The finger end with a bed for this nail (mm). Skin lies `bed` below the sheet, swells `side` or `root` high beside it, and stays `lip` below its white edge."""
    ok = np.isfinite(u).all(1)
    q0, q = nail.own(u), line_up(u, d.T, d.light, nail)
    read = LinearNDInterpolator(q0[ok], np.c_[d.X, d.n][ok])
    here = read(q[ok])
    lost = ~np.isfinite(here).all(1)
    here[lost] = np.c_[d.X, d.n][ok][lost]
    X, n, q = here[:, :3], _unit(here[:, 3:]), q[ok]
    sheet = Sheet(nail, q0[ok], d.X[ok], d.n[ok], GROWN[d.part])
    deep, i = nail.depth(q)
    B, tip, base, off = nail.line[i], nail.at_tip(i), nail.at_root(i), np.maximum(-deep, 0)
    # Beside the nail the skin comes along with the sheet's rim, less and less, and swells into a fold whose edge lies over that rim: a nail comes out from under
    # the skin. With a groove between the two it looks stuck on.
    rim = np.nan_to_num(((sheet.at(B) - read(B)[:, :3]) * sheet.normal(B)).sum(1))
    t = off / (0.9 + 0.35 * base)
    fold = (side + (root - side) * base) * (0.8 * t**2 * np.exp(2 * (1 - t)) + 0.5 * np.exp(-((off / 1.1) ** 2))) * (1 - tip)
    # Before the white edge it lies lower than that edge. Where it has to go down far it does so gently, over a longer way.
    sink = np.maximum(0, lip - rim)
    below = sink * tip * (1 - _step(off / (1.5 + 2.2 * sink)))
    outside = X + n * ((1 - tip) * rim * (1 - _step(off / 4.5)) + fold - below)[:, None]
    bedded, N = sheet.at(q) - sheet.normal(q) * bed, sheet.normal(q)
    loose = (tip * _step((nail.white + 0.3 - deep) / 0.6))[:, None]  # under the white edge the skin is not grown to the nail: it stays where it is, only not above the bed
    inside = (1 - loose) * bedded + loose * (X - N * np.maximum(((X - bedded) * N).sum(1), 0)[:, None])
    share = _step((deep / GAP + 1) / 2)[:, None]
    # Laid flat, the next toe may come to lie beside the nail too. It stands high over the sheet and faces elsewhere, and is left alone.
    mine = (1 - ramp(1.1, 1.8, ((X - sheet.at(q)) * N).sum(1))) * ramp(-0.3, 0.1, (n * N).sum(1))
    new = d.X.copy()
    new[ok] += mine[:, None] * (share * inside + (1 - share) * outside - new[ok])
    new = under(sheet, nail, new, d.T)
    new = under(sheet, nail, new, d.few)
    depth = np.full(len(new), -99.0)
    depth[ok] = deep
    return new, dict(sheet=sheet, depth=depth)


# ---------------------------------------------------------------- the nails themselves
THICK, TILE = 0.28, 256  # mm; pixels of one nail's square picture
MOON = {"thumb": 0.42, "index": 0.30, "middle": 0.28, "ring": 0.20}  # how far the half-moon reaches from the root, in half lengths
CLEAR = 3.0  # mm between a toenail and the fold beside its toe, or the rim of the nail and the fold would crumple each other
HANGING = 0.82  # a hand that hangs down is fuller of blood, and on the page its skin darker than its colour at rest says. So are its nails: brought to where they stand beside that skin as in the photographs
MIRROR = 0.03  # what a finger nail mirrors of a white room. The photographs' colours have it in them, and the page adds its own


def plate(nail: Outline, sheet: Sheet, *, around: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One nail as a solid: its points (mm), its triangles, and where each point lies on the nail (mm, own axes). The rim is rounded and goes down into the skin; the
    white edge is `THICK` and hollow underneath."""
    i = (np.arange(around) * len(nail.line) / around).astype(int)
    L, out, tip = nail.line[i], nail.out[i], nail.at_tip(i)
    mid = np.array([0.0, 0.0])
    edge = lambda e: L - out * e
    inner = edge(0.36)
    rings = [mid + (inner - mid) * k for k in (0.3, 0.55, 0.78, 0.92)] + [inner, edge(0.16), edge(0.05), edge(0.0)]
    high = [0.08] * 5 + [0.055, -0.01, -0.09]
    under = L - out * (0.02 + 1.6 * tip)[:, None]
    q = np.vstack([mid[None], *rings, edge(0.0), under])
    z = np.concatenate([[0.08], *(np.full(around, h) for h in high), 0.08 - 0.9 * (1 - tip) - THICK * tip, 0.08 - 1.1 * (1 - tip) - (THICK + 0.12) * tip])
    v = sheet.at(q) + sheet.normal(q) * z[:, None]
    k, nxt = np.arange(around), (np.arange(around) + 1) % around
    f = [np.stack([np.zeros(around, int), 1 + k, 1 + nxt], 1)]
    for r in range(len(rings) + 1):
        a, b = 1 + r * around, 1 + (r + 1) * around
        f += [np.stack([a + k, b + k, b + nxt], 1), np.stack([a + k, b + nxt, a + nxt], 1)]
    f = np.concatenate(f)
    first = np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]]) @ sheet.normal(mid[None])[0]
    return v, f if first > 0 else f[:, ::-1], q


def _wander(rng: np.random.Generator, n: int, long: float, around: bool = False) -> np.ndarray:
    """A line that wanders smoothly between about -1 and 1, over some `long` places at a time."""
    v = gaussian_filter1d(rng.normal(size=n), long, mode="wrap" if around else "nearest")
    return np.clip(v / (2 * v.std()), -1, 1)


def tile(nail: Outline, name: str, tint: dict, skin: np.ndarray, portrait: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A nail's pictures: colour (linear), roughness, slopes, and how many mm they reach to either side. `skin`: the colour the nail goes with; `portrait`: its own
    photograph against that colour, where there is one. Drawn on top are the white edge, thinner at the sides, and the dry skin that ends on the nail."""
    w = max(nail.wide, nail.half) + 0.6
    g = (np.arange(TILE) + 0.5) / TILE * 2 * w - w
    q = np.stack(np.meshgrid(g, -g), -1).reshape(-1, 2)
    deep, near = nail.depth(q)
    rng, side = np.random.default_rng(sum(map(ord, name))), 1 - nail.at_tip(near)
    top = nail.line[nail.line[:, 1] > 0]
    o = np.argsort(top[:, 0])
    ahead = np.interp(q[:, 0], top[o, 0], top[o, 1]) - q[:, 1]  # mm to the white edge's end
    t = q[:, 0] / nail.wide
    ridge = gaussian_filter1d(rng.normal(size=TILE), 0.12 / (2 * w) * TILE)
    ridge = np.tile(ridge / ridge.std(), TILE)  # faint ridges along the nail
    c = np.tile(tint["pink"], (len(q), 1)).astype(float)
    if portrait is not None:
        k = [((v / r + 1) * SIDE / 2 - 0.5).astype(np.float32).reshape(TILE, TILE) for v, r in ((q[:, 0], nail.wide), (-q[:, 1], nail.half))]
        c = cv2.remap(portrait.astype(np.float32), *k, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3).astype(float)
    # The white edge: hardly there at the sides, its border uneven. A photograph has its own, though seldom all of it.
    edge = 0.85 * nail.white * (1 - 0.6 * np.clip(t, -1, 1) ** 2) * (1 + 0.22 * np.tile(_wander(rng, TILE, 0.7 / (2 * w) * TILE), TILE))
    white = 0.7 * _step((edge - ahead) / 0.45 + 0.5)  # and one sees through it a little
    c *= 1 - np.outer(np.exp(-(((ahead - edge - 0.45) / 0.35) ** 2)) * (1 - white), [0.0, 0.05, 0.06])  # a line a little pinker before it
    c += (np.array(tint["white"]) * (1 + 0.05 * np.tile(_wander(rng, TILE, 0.4 / (2 * w) * TILE), TILE))[:, None] - c) * (white * (0.85 if portrait is not None else 1))[:, None]
    if name in MOON:  # the half-moon, only just there
        far = q[:, 1] + nail.half - MOON[name] * nail.half * (1 - 0.7 * t**2)
        c *= 1 + np.outer(0.55 * _step(0.5 - far / 0.9), [0.03, 0.09, 0.10])
    c *= (1 + 0.004 * ridge)[:, None] * skin
    # Where the skin ends on the nail it is thin, dry and a little pale.
    film = 0.17 + 0.09 * _wander(rng, len(nail.line), 9, True)[near] + 0.04 * _wander(rng, len(nail.line), 2, True)[near]
    dry = side * _step((film - deep) / 0.14 + 0.5) * (deep > -0.6)
    c += (skin * [1.25, 1.45, 1.55] - c) * (0.6 * dry)[:, None]
    c *= (1 - 0.14 * side * (0.55 + 0.45 * _wander(rng, len(nail.line), 12, True)[near]) * np.exp(-(((deep - film - 0.12) / 0.14) ** 2)))[:, None]  # and throws a small shadow here and there
    rough = (0.36 if name in FINGERS else 0.46) + 0.05 * white + 0.26 * dry + 0.03 * np.tile(_wander(rng, TILE, 1.5 / (2 * w) * TILE), TILE)
    slope = np.gradient(ridge.reshape(TILE, TILE), axis=1).ravel()
    slope = 0.010 * slope / slope.std() * (1 - dry)
    return c.reshape(TILE, TILE, 3), rough.reshape(TILE, TILE), slope.reshape(TILE, TILE), w


# ---------------------------------------------------------------- what the pictures show
class Sight:
    """One close-up: where the points of a hand or foot lie in it, mm from its middle, and what it shows there."""

    def __init__(self, ws: Path, key: str, entry: dict, bend: list | None, cams: Cameras, W, x: np.ndarray, T: np.ndarray, normals: np.ndarray) -> None:
        self.key, self.view, self.T = key, entry["view"], T
        ppm, (x0, y0, side) = float(cams.of[self.view][3][3]), (float(v) for v in entry["box"])
        self.wide = side / ppm * MM
        self.half = self.wide / 2
        P, p, D, z, R = cams.maps(self.view, W, x)
        self.q = (np.einsum("nij,nj->ni", P, x) + p + 0.5 - [x0, y0]) / ppm * MM - self.half
        self.near, self.n = (np.einsum("ni,ni->n", D, x) + z) * MM, np.einsum("nij,nj->ni", R, _np_normals(x, T))
        k = int(round(np.sqrt(len(bend[0])))) if bend else 2
        coarse = torch.as_tensor(np.asarray(bend, np.float32).reshape(1, 2, k, k)) if bend else torch.zeros(1, 2, 2, 2)
        self.bend = torch.nn.functional.interpolate(coarse, (64, 64), mode="bicubic" if bend else "bilinear", align_corners=True)
        self.px = int(round(self.wide / RHO))
        inside = (np.abs(self.q) < self.half * 1.02).all(1)
        q = self.pixel(self.q)
        away = (lambda a, b, c: (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]) >= 0)(q[T[:, 0]], q[T[:, 1]], q[T[:, 2]])
        self.tid, self.bary, front = _raster(q, self.near, T, (self.px, self.px), inside[T].all(1) & ~away)
        self.front = np.where(np.isfinite(front), front, -1e6).reshape(self.px, self.px)
        g = (np.arange(self.px) + 0.5) * self.wide / self.px - self.half
        at = (self.shown(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)) + self.half) / self.wide * normals.shape[0] - 0.5
        self.soft = soft = cv2.GaussianBlur(normals.astype(np.float32), (0, 0), 0.3 + 0.4 * RHO * normals.shape[0] / self.wide)
        self.want = cv2.remap(soft, *(at.astype(np.float32).reshape(self.px, self.px, 2)[..., k] for k in (0, 1)), cv2.INTER_LINEAR)
        whole = Path(entry["from"].replace("_half.png", ".png"))
        self.file = whole if whole.is_file() else Path(entry["from"])
        self._picture = None

    def pixel(self, q: np.ndarray) -> np.ndarray:
        return (q + self.half) / self.wide * self.px - 0.5

    def shown(self, q: np.ndarray) -> np.ndarray:
        """Where in the photograph lies what the sculpt has at `q`."""
        g = torch.as_tensor((q / self.half).astype(np.float32))[None, None]
        return q + torch.nn.functional.grid_sample(self.bend, g, align_corners=True, padding_mode="border")[0, :, 0].T.numpy()

    @property
    def skin(self) -> np.ndarray:
        """The middle colour (linear) of all skin it shows. Finger ends are redder than the rest."""
        i = np.rint(self.pixel(self.q)).astype(int)
        k = np.flatnonzero(((i >= 0) & (i < self.px)).all(1) & (self.n[:, 2] > 0.3))
        k = k[self.near[k] > self.front[i[k, 1], i[k, 0]] - 1.2]
        at = np.rint((self.shown(self.q[k]) + self.half) / self.wide * len(self.picture) - 0.5).astype(int).clip(0, len(self.picture) - 1)
        c = self.picture[at[:, 1], at[:, 0]].astype(float)
        return np.median(to_linear(c[c.min(1) < 225]), 0)

    @property
    def picture(self) -> np.ndarray:
        if self._picture is None:
            self._picture = np.asarray(Image.open(self.file).convert("RGB"))
        return self._picture

    def lay(self, points: np.ndarray, tip: int, length: float = 24.0, far: float = 7.0, hold: float = 0.002):
        """Lay one finger end on its picture by itself, by its slopes: how it moves, and how far apart the slopes then still are."""
        px, rho = self.px, self.wide / self.px
        mine = np.zeros(len(self.q), bool)
        mine[points] = True
        hit = self.tid >= 0
        I, m = np.zeros((px * px, 3), np.float32), np.zeros(px * px, bool)
        tr = self.T[self.tid[hit]]
        I[hit] = _unit(np.einsum("nk,nkj->nj", self.bary[hit], self.n[tr]))
        m[hit] = mine[tr].all(1) & (np.linalg.norm(self.q[tr].mean(1) - self.q[tip], axis=1) < length)
        m &= I[:, 2] > 0.05
        if m.sum() * rho**2 < 40:
            return None
        I, m, centre = I.reshape(px, px, 3), m.reshape(px, px), self.pixel(self.q[tip])
        pad = int(far / rho)
        S = np.pad(self.want, ((pad, pad), (pad, pad), (0, 0)))
        r, best, conv = torch.arange(2 * pad + 1) - pad, (9.0, 0, 0, 0), torch.nn.functional.conv2d
        for turn in range(-18, 19, 3):
            c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
            A = np.array([[c, -s, centre[0] - c * centre[0] + s * centre[1]], [s, c, centre[1] - s * centre[0] - c * centre[1]]])
            q, k = cv2.warpAffine(I, A, (px, px)), cv2.warpAffine(m.astype(np.float32), A, (px, px))
            q = np.dstack([q[..., 0] * c + q[..., 1] * s, -q[..., 0] * s + q[..., 1] * c, q[..., 2]]).astype(np.float32)  # rows run down, slopes up
            ys, xs = np.nonzero(k > 0.5)
            if len(ys) < 60:
                continue
            box = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            a, b = q[box], torch.as_tensor(k[box].copy())
            N = torch.as_tensor(S[ys.min() : ys.max() + 1 + 2 * pad, xs.min() : xs.max() + 1 + 2 * pad, :3].copy()).permute(2, 0, 1)[None]
            off = (conv((N**2).sum(1, keepdim=True), b[None, None]) - 2 * conv(N, torch.as_tensor((a * k[box][..., None]).copy()).permute(2, 0, 1)[None]))[0, 0] / b.sum() + 1
            off = off + hold * rho**2 * (r.square()[None] + r.square()[:, None]) + hold * (turn / 3) ** 2
            i = np.unravel_index(int(off.argmin()), off.shape)
            if float(off.min()) < best[0]:
                best = float(off.min()), turn, (i[1] - pad) * rho, (i[0] - pad) * rho
        if best[0] > 5:
            return None
        c, s = np.cos(np.radians(best[1])), np.sin(np.radians(best[1]))
        B, about, move = np.array([[c, -s], [s, c]]), self.q[tip].copy(), np.array(best[2:])
        return lambda q: (q - about) @ B.T + about + move, best[0]

    def flat(self, ids: np.ndarray, T: np.ndarray, u: np.ndarray, place) -> tuple[np.ndarray, np.ndarray]:
        """The photograph on the flat map of a finger end, and how squarely it sees each place there (0 where it does not)."""
        n = int(MAP / FINE)
        ok = np.isfinite(u).all(1)
        q = np.where(ok[:, None], np.stack([(u[:, 0] + MAP / 2) / FINE - 0.5, (MAP / 2 - u[:, 1]) / FINE - 0.5], 1), -1e4)
        tid, bary, _ = _raster(q, np.zeros(len(u)), T, (n, n), ok[T].all(1))
        hit = tid >= 0
        tr, b = ids[T[tid[hit]]], bary[hit]
        at, near, slope = (np.einsum("nk,nk...->n...", b, a[tr]) for a in (self.q, self.near, self.n[:, 2]))
        i = np.rint(self.pixel(at)).astype(int)
        within = ((i >= 0) & (i < self.px)).all(1)
        front = np.full(len(i), 1e6)
        front[within] = self.front[i[within, 1], i[within, 0]]
        see = np.zeros(n * n, np.float32)
        see[hit] = np.where((near > front - 1.2) & (np.abs(at) < self.half - 1).all(1), np.maximum(slope, 0), 0)
        spot = np.full((n * n, 2), -9.0, np.float32)
        spot[hit] = (self.shown(place(at)) + self.half) / self.wide * self.picture.shape[0] - 0.5
        spot = spot.reshape(n, n, 2)
        picture = cv2.remap(self.picture, spot[..., 0], spot[..., 1], cv2.INTER_LINEAR)
        picture[~hit.reshape(n, n)] = 0
        return picture, see.reshape(n, n)


    def square(self, u: np.ndarray, q: np.ndarray, slant: np.ndarray, place, p: np.ndarray, name: str) -> dict | None:
        """A nail found on the flat map (`p`) measured in the photograph itself, turned until it is seen squarely. The flat map ends where the sculpt's skin does, and is as
        wrong as the sculpt; how a nail faces is read from the photograph's slopes."""
        o, read = Outline(p[:2], *p[2:6], turn=p[6]), _reader(u, q)
        at = self.shown(place(read(np.vstack([0.6 * o.line, [[0, -0.5 * o.half], [0, 0.5 * o.half]]]) @ o.R + o.at)))
        if not np.isfinite(at).all():
            return None
        middle, toward = at[:-2].mean(0), _unit((at[-1] - at[-2])[None])[0]
        slope = lambda at: cv2.remap(self.soft[..., :3], *(((at + self.half) / self.wide * len(self.soft) - 0.5).astype(np.float32)[..., k] for k in (0, 1)), cv2.INTER_LINEAR)
        face = _unit(slope(at[None])[0].mean(0)[None])[0]
        g = (np.arange(int(MAP / FINE)) + 0.5) * FINE - MAP / 2
        a, b = np.meshgrid(g, -g)
        for last in (False, True):
            if face[2] < 0.3:
                return None
            # The photograph's rows run down, slopes up. Going toward the tip the nail also goes away from the camera.
            up = _unit(np.array([[toward[0], -toward[1], (toward[1] * face[1] - toward[0] * face[0]) / face[2]]]))[0]
            across = np.cross(up, face)
            M = np.array([[across[0], -across[1]], [up[0], -up[1]]])
            spot = middle + a[..., None] * M[0] + b[..., None] * M[1]
            px = ((spot + self.half) / self.wide * len(self.picture) - 0.5).astype(np.float32)
            picture, see = cv2.remap(self.picture, px[..., 0], px[..., 1], cv2.INTER_LINEAR), (np.abs(spot) < self.half - 0.3).all(-1).astype(np.float32)
            w, h = (o.wide, o.half) if not last else p[2:4]
            got = find(picture, see, name, [(0, y, w * k, h * k + abs(y) / 2, 0.8 * w, 0.6 * w, 0) for k in (0.95, 1.15) for y in (0, 1)])
            if got is None:
                return None
            p = got["p"]
            nail = Outline(p[:2], *p[2:6], turn=p[6])
            inside, N = nail.depth(nail.own(np.stack([a, b], -1).reshape(-1, 2)))[0].reshape(a.shape) > 0.3, slope(spot)
            middle, toward, face = middle + p[:2] @ M, _unit((nail.R[1] @ M)[None])[0], _unit(N[inside].mean(0)[None])[0]
        # A nail is bent, so it is wider than it looks.
        lean = lambda way: np.clip(N[inside] @ way / np.maximum(N[inside] @ np.cross(across, up), 0.2), -1.5, 1.5)
        # How far it ends behind the finger's end: going on along its middle until the white ground begins.
        t = np.arange(-1.0, 6.0, 0.05)
        way = ((np.array([[0, p[3]]]) + np.c_[0 * t, t]) @ nail.R + p[:2]) @ np.array([[1, 0], [0, -1]]) / FINE + MAP / FINE / 2 - 0.5
        light = cv2.remap(picture, way[None, :, 0].astype(np.float32), way[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0].min(-1)
        got["behind"] = float(max(t[np.argmax(light > 238)], 0)) if (light > 238).any() and face[2] > 0.75 else None
        got["round"] = [float(np.sqrt(1 + lean(v) ** 2).mean()) for v in (across, up)]
        got["picture"], got["see"] = picture, see
        # Back on the sculpt: what skin lies where the photograph has the nail's middle, root and tip.
        ok = np.isfinite(u).all(1) & (slant > 0.05)
        back = LinearNDInterpolator(self.shown(place(q[ok])), u[ok])
        got["on"] = back(middle + np.array([[0, 0], [0, -0.6 * p[3]], [0, 0.6 * p[3]]]) @ nail.R @ M)
        return got


REACH = np.arange(4.0, -2.55, -0.1)  # how far outside and inside a first outline its true border is looked for, mm


def _strip(F: np.ndarray, see: np.ndarray, o: Outline):
    """A flat map's colours along an outline: a row for every distance of REACH, a column for every place round it."""
    q = o.line[None] + o.out[None] * REACH[:, None, None]
    u = q @ o.R + o.at
    at = ((u[..., 0] + MAP / 2) / FINE - 0.5).astype(np.float32), ((MAP / 2 - u[..., 1]) / FINE - 0.5).astype(np.float32)
    return q, cv2.remap(F, *at, cv2.INTER_LINEAR), cv2.remap(see, *at, cv2.INTER_LINEAR) > 0.12


def _way(cost: np.ndarray, turn=(0.0, 0.03, 0.09)) -> np.ndarray:
    """The cheapest closed way through a strip: one row for every column, at most two rows farther each time."""
    h, n = cost.shape
    C = np.concatenate([cost] * 3, 1)
    best, back = C[:, 0].copy(), np.zeros((h, 3 * n), np.int8)
    for j in range(1, 3 * n):
        m = np.full((5, h), 1e6)
        m[0] = best
        for k in (1, 2):
            m[2 * k - 1, k:], m[2 * k, :-k] = best[:-k] + turn[k], best[k:] + turn[k]
        i = m.argmin(0)
        back[:, j] = np.array([0, -1, 1, -2, 2])[i]
        best = m[i, np.arange(h)] + C[:, j]
    r = np.zeros(3 * n, int)
    r[-1] = best.argmin()
    for j in range(3 * n - 1, 0, -1):
        r[j - 1] = r[j] + back[r[j], j]
    return r[n : 2 * n]


def _follow(F: np.ndarray, see: np.ndarray, p: np.ndarray) -> dict | None:
    """Follow the border between nail and skin round a first outline: where, going outward, the colour changes most from the nail's to the skin's."""
    o = Outline(p[:2], *p[2:6], turn=p[6])
    q, S, seen = _strip(F, see, o)
    skin = seen & (S[..., 0] < 96.5)  # not the picture's white ground
    a, b = skin & (REACH[:, None] < -0.5), skin & (REACH[:, None] > 1.6) & (REACH[:, None] < 3.4)
    if min(a.sum(), b.sum()) < 800:
        return None
    A, B = S[a], S[b]
    step = A.mean(0) - B.mean(0)
    w = np.linalg.solve((np.cov(A.T) + np.cov(B.T)) / 2 + np.eye(3), step)
    like = np.where(skin, np.clip((S - B.mean(0)) @ w / (step @ w), -1, 2), 0)  # 1 on the nail, 0 on skin and ground
    k = 8  # what lies 0.1 to 0.9 mm inside, less what lies as far outside
    total, count = (np.cumsum(np.pad(v.astype(float), ((k + 1, k + 1), (0, 0))), 0) for v in (like, seen))
    r = np.arange(len(REACH)) + k + 1
    outer, inner = ((total[hi] - total[hi - k], count[hi] - count[hi - k]) for hi in (r - 1, np.minimum(r + k, len(total) - 1)))
    ok = (outer[1] > 4) & (inner[1] > 4)
    gain = np.where(ok, inner[0] / np.maximum(inner[1], 1) - outer[0] / np.maximum(outer[1], 1), 0)
    gain = cv2.blur(np.concatenate([gain[:, -8:], gain, gain[:, :8]], 1), (7, 1))[:, 8:-8]
    row, j = _way(0.004 * REACH[:, None] ** 2 - gain), np.arange(gain.shape[1])
    good = ok[row, j]
    if good.mean() < 0.35:
        return None
    apart = float(np.sqrt(step @ w)) * (1 if step[0] - step[1] > 2 else 0.25)  # a nail is paler or less red than the skin round it, never the other way
    return dict(border=q[row, j] @ o.R + o.at, sure=np.clip(gain[row, j], 0, 1) * good, seen=good, out=o.out, score=float(gain[row, j][good].mean()) * np.sqrt(apart) * min(1, good.mean() / 0.6))


def _fit(way: dict, p: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    """The outline that lies nearest the border that was followed, and how far off it lies (mm)."""
    kind = KIND["hand" if name in FINGERS else "foot"]
    W, H, w = *ORDINARY[name][:2], np.sqrt(way["sure"] + 1e-6)
    usual, spread = np.array([W, H, kind["root"] * W, 0.45 * W, 0]), np.array([0.35 * W, 0.35 * H, 0.4 * W, 0.3 * W, 12])
    lo, hi = np.r_[-15, -15, 0.4 * W, 0.4 * H, 0.05 * H, 0.05 * H, -40], np.r_[15, 15, 2 * W, 2 * H, 1.1 * H, 0.7 * H, 40]

    def off(q):
        o = Outline(q[:2], *q[2:6], turn=q[6])
        return o.depth(o.own(way["border"]))[0]

    miss = lambda q: np.r_[off(q) * w, 0.12 * np.sqrt(w @ w) * (q[2:] - usual) / spread]
    q = least_squares(miss, np.clip(p, lo + 1e-3, hi - 1e-3), bounds=(lo, hi), loss="soft_l1", f_scale=0.4, x_scale=[1, 1, 1, 1, 1, 1, 8], diff_step=1e-3, max_nfev=25).x
    return q, float(np.sqrt(np.average(np.minimum(off(q) ** 2, 4), weights=w * w)))


def find(picture: np.ndarray, see: np.ndarray, name: str, first: list | None = None) -> dict | None:
    """The nail on a flat map, or None: its outline (across, up, half width, half length, roundness of root and tip, turn), how sure it is,
    how much of each side was seen, and how long its white edge is. `first`: outlines to begin from, else ordinary ones round the middle."""
    F = cv2.GaussianBlur(cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), 1.0)
    see = cv2.erode(see, np.ones((5, 5)))  # beside places it does not see, the map's colours are mixed with nothing
    ground = cv2.morphologyEx((F[..., 0] > 96.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    see = np.where((cv2.dilate(ground, np.ones((9, 9), np.uint8)) > 0) & (ground == 0), 0, see)  # and beside the white ground with white
    W, H, _ = ORDINARY[name]
    step, best = min(4, 0.67 * H + 0.8), None
    near = [(a, b) for a in (-step, 0, step) for b in (-step, 0, step)]
    far = [(a, b) for a in (-8, -4, 0, 4, 8) for b in (-6, -3, 0, 3, 6)]  # farther out only where nothing is found near by
    for some in [first] if first else [[(a, b, 0.9 * W, 0.9 * H, 0.7 * W, 0.5 * W, 0) for a, b in places] for places in (near, far)]:
        tries = [(way["score"], np.array(p, float), way) for p in some if (way := _follow(F, see, np.array(p, float)))]
        for _, p, way in sorted(tries, key=lambda t: -t[0])[:3]:
            for _ in range(3):
                q, _ = _fit(way, p, name)
                again = _follow(F, see, q)
                if again is None:
                    break
                p, way = q, again
            q, off = _fit(way, p, name)
            if best is None or way["score"] - 0.8 * off > best["score"]:
                best = dict(p=q, score=way["score"] - 0.8 * off, way=way)
        if best and best["score"] >= SURE:
            break
    if best is None:
        return None
    out, seen = best["way"]["out"], best["way"]["seen"]
    best["seen"] = {k: float(seen[m].mean()) for k, m in (("left", out[:, 0] < -0.7), ("right", out[:, 0] > 0.7), ("root", out[:, 1] < -0.7), ("tip", out[:, 1] > 0.7))}
    best["white"] = _white(F, see, best["p"])
    return best


def _white(F: np.ndarray, see: np.ndarray, p: np.ndarray) -> float | None:
    """How much of a nail's length, going to its tip along its middle, is no longer pink. None where the picture does not show it."""
    t = np.arange(-0.3 * p[3], p[3] - 0.2, 0.1)
    own = np.stack(np.meshgrid(np.linspace(-0.5, 0.5, 15) * p[2], t), -1)
    u = own @ Outline(p[:2], *p[2:6], turn=p[6]).R + p[:2]
    at = ((u[..., 0] + MAP / 2) / FINE - 0.5).astype(np.float32), ((MAP / 2 - u[..., 1]) / FINE - 0.5).astype(np.float32)
    if (cv2.remap(see, *at, cv2.INTER_LINEAR) > 0.12)[len(t) // 2 :].mean() < 0.8:
        return None
    light, red = (gaussian_filter1d(np.median(cv2.remap(F, *at, cv2.INTER_LINEAR)[..., k], 1), 1.5) for k in (0, 1))
    drop = red[6:] - red[:-6] - 0.5 * np.maximum(light[6:] - light[:-6], 0)
    i = int(np.argmin(drop))
    white = p[3] - (t[i] + 0.3)
    return float(white) if red[i + 6] - red[i] < -1.5 and 0.2 < white < 0.6 * p[3] else None


def _colours(picture: np.ndarray, see: np.ndarray, o: Outline, white: float | None, skin: np.ndarray) -> tuple[dict, np.ndarray]:
    """How bed and white edge are coloured against the person's skin: linear red, green and blue, 1 where they are the same. And that skin: half way between the finger's
    end, which is redder than the rest, and `skin`, the whole hand's."""
    g = (np.arange(int(MAP / FINE)) + 0.5) * FINE - MAP / 2
    q = o.own(np.stack(np.meshgrid(g, -g), -1).reshape(-1, 2))
    deep, _ = o.depth(q)
    c, white = to_linear(picture.reshape(-1, 3).astype(float)), white or 0.0
    seen = (see.ravel() > 0.3) & (c.min(-1) < 0.85)
    middle = lambda m: np.median(c[m], 0) if m.sum() > 60 else None
    near = middle(seen & (deep < -1.2) & (deep > -7))
    skin = skin if near is None else np.sqrt(near * skin)
    ahead, back = o.half - q[:, 1], q[:, 1] + o.half
    got = dict(pink=middle(seen & (deep > 0.8) & (ahead > white + 1.0) & (back > 0.6 * o.half)), white=None)
    if white > 0.6:  # the lighter half of the zone: before the free edge runs a line that is pinker than the rest
        zone = seen & (deep > 0.15) & (ahead < 0.7 * white) & (np.abs(q[:, 0]) < 0.6 * o.wide)
        got["white"] = middle(zone & (c[:, 1] >= np.median(c[zone, 1]))) if zone.sum() > 120 else None
    return {k: (v / skin).tolist() for k, v in got.items() if v is not None}, skin


MILD = 0.85  # of the difference between nail and skin in the photographs, as a power: never stronger than there
SIDE = 160  # pixels of a nail's portrait
MIDDLE = np.s_[int(0.35 * SIDE) : int(0.75 * SIDE), int(0.25 * SIDE) : int(0.75 * SIDE)]


def _portrait(picture: np.ndarray, see: np.ndarray, o: Outline, white: float | None) -> np.ndarray:
    """The nail alone (linear colours): from side to side and from root to tip, whatever its size; and as a fourth channel how much each place is to be believed. Not the
    white edge, `white` mm long, which is drawn anew, nor the very sides, which turn away from the light."""
    k = (np.arange(SIDE) + 0.5) / SIDE * 2 - 1
    u = np.stack(np.meshgrid(k * o.wide, -k * o.half), -1) @ o.R + o.at
    at = ((u[..., 0] + MAP / 2) / FINE - 0.5).astype(np.float32), ((MAP / 2 - u[..., 1]) / FINE - 0.5).astype(np.float32)
    c = to_linear(cv2.remap(picture, *at, cv2.INTER_LINEAR).astype(float))
    seen = (cv2.remap(see, *at, cv2.INTER_LINEAR) > 0.5) & (c.min(-1) < 0.85)
    if seen[MIDDLE].mean() < 0.4:
        return np.dstack([c, np.zeros((SIDE, SIDE))]).astype(np.float32)
    # The light falls from one side and leaves the other darker: that belongs to the light and not to the nail.
    rows = np.s_[int(0.25 * SIDE) : int(0.8 * SIDE)]
    count = seen[rows].sum(0)
    across = np.array([np.median(c[rows][seen[rows][:, j], j].mean(-1)) if n > 20 else np.nan for j, n in enumerate(count)])
    ok = np.isfinite(across)
    light = np.polyval(np.polyfit(k[ok], across[ok], 4), np.clip(k, k[ok].min(), k[ok].max()))
    c /= np.clip(light / np.median(light), 0.6, 1.5)[None, :, None] ** 0.8
    # Where the outline is a little too large it holds skin, which is redder than the nail, or a fold's shadow, or the white ground.
    usual, even = np.median(c[MIDDLE][seen[MIDDLE]], 0), cv2.GaussianBlur(c, (0, 0), 2.0)
    red, bright = (even[..., 1] / np.maximum(even[..., 0], 1e-6)) / (usual[1] / usual[0]), even.mean(-1) / usual.mean()
    trust = cv2.GaussianBlur(cv2.erode(seen.astype(np.float32), np.ones((9, 9))), (0, 0), 3.0) * seen * _step((red - 0.7) / 0.15) * _step((1.45 - red) / 0.15) * _step((bright - 0.55) / 0.2)
    trust *= _step(((k[:, None] + 1) * o.half - (white or 0) - 0.4) / 1.2) * _step((0.95 - np.abs(k)) / 0.25)[None]
    return np.dstack([c, trust]).astype(np.float32)


def portraits(found: list[dict]) -> dict[str, np.ndarray]:
    """Every nail's own picture against the skin's colour: its photographs, the clearest most. The same nail of the other hand and the other nails of this one help out
    where it was not seen."""
    out = {}
    for part, names in (("hand", FINGERS), ("foot", TOES)):
        here = [(f, np.median(f["tile"][MIDDLE][f["tile"][MIDDLE][..., 3] > 0.5][:, :3], 0)) for f in found if f["part"] == part and "tile" in f and (f["tile"][MIDDLE][..., 3] > 0.5).sum() > 200]
        if not here:
            continue
        pink = np.median([own for _, own in here], 0)
        for side in ("left", "right"):
            for name in names:
                own, others = ([np.full((SIDE, SIDE, 3), 0.05 * pink), np.full((SIDE, SIDE, 1), 0.05)] for _ in range(2))
                sure = np.zeros((SIDE, SIDE, 1))
                for f, middle in here:
                    mine, same = f["side"] == side, f["name"] == name
                    t = f["tile"] if mine else f["tile"][:, ::-1]
                    w = f["weight"] ** 3 * (1 if mine or same else 0.1) * t[..., 3:]
                    to = own if mine and same else others
                    to[0] += t[..., :3] / middle**0.6 * pink**0.6 * w  # pictures differ in their light more than nails in their colour
                    to[1] += w
                    sure = np.maximum(sure, t[..., 3:]) if mine and same else sure
                a, b = own[0] / own[1], others[0] / others[1]
                sure = cv2.GaussianBlur(np.clip(sure, 0, 1), (0, 0), 0.05 * SIDE)[..., None]  # one runs into the other softly, and in the same colour
                if sure[MIDDLE].mean() > 0.3:
                    b = b * (np.median(a[MIDDLE].reshape(-1, 3), 0) / np.median(b[MIDDLE].reshape(-1, 3), 0))
                out[f"{side}_{name}"] = (pink**MILD * (np.maximum(sure * a + (1 - sure) * b, 1e-3) / pink) ** 0.85).astype(np.float32)
    return out


def _middle(pairs: list[tuple[float, float]]) -> float | None:
    """The middle value, each counting by its weight."""
    if not pairs:
        return None
    v, w = np.array(sorted(pairs)).T
    return float(v[np.searchsorted(np.cumsum(w), w.sum() / 2)])


def measure(ws: Path, tag: str, skin: Skin, fine, x: np.ndarray, ends: list[Digit], cams: Cameras, *, watch=None, log=print) -> dict:
    """What this person's pictures say of their nails: for hands and feet one width, length, white edge and place, and where each sits on its finger."""
    from .refine import listing, read_normals

    told = ws / tag / "refined_rest.json"
    bends, listed, found = json.loads(told.read_text()) if told.is_file() else {}, listing(ws), []
    middles: dict = {}  # of toes: the skin point their flat map is laid round
    for part, views in SEES.items():
        keys = [k for k, e in listed.items() if e["part"] == part and e["view"] in views]
        mine = [d for d in ends if d.side == part.split("_")[0] and d.part == part.split("_")[1]]
        if not keys:
            continue
        normals = read_normals(ws, keys, log)
        middle = np.concatenate([d.X for d in mine]).mean(0) / MM
        use = np.flatnonzero(np.linalg.norm(x - middle, axis=1) < 0.14)
        local = np.full(len(x), -1)
        local[use] = np.arange(len(use))
        T = local[fine.tris]
        T = T[(T >= 0).all(1)]
        sights = [Sight(ws, k, listed[k], bends.get(k, {}).get("bend"), cams, fine.P[use], x[use], T, normals[k]) for k in keys]
        for d in mine:
            ids = local[d.ids]
            laid = [(s, *got) for s in sights if (got := s.lay(ids, int(ids[np.argmax(d.X @ d.along)]))) and got[1] < (0.15 if d.part == "hand" else 0.3)]
            start = d.start
            here = _seen(d, laid, ids, start, watch)
            if d.part == "foot" and here:  # toes grow as they like: lay the skin flat once more, round where the nail is
                at = np.array([_middle([(f["p"][k], f["weight"]) for f in here]) for k in (0, 1)])
                u = flatten(d, start, 15.0)
                if np.linalg.norm(at) > 2.5 and np.nanmin(np.linalg.norm(u - at, axis=1)) < 2:
                    start = int(np.nanargmin(np.linalg.norm(u - at, axis=1)))
                    here = _seen(d, laid, ids, start, watch)
                middles[d.side, d.name] = start
            found += here
            for f in here:
                log(f"[nails] {f['key']} {d.name}: " + ", ".join(f"{k} {v:.2f}" for k, v in f.items() if isinstance(v, float)))
    out = {"found": found}
    for part, usual in KIND.items():
        here = [f for f in found if f["part"] == part]
        got = {k: _middle([(f[k], f["weight"]) for f in here if f[k] is not None]) for k in usual}
        out[part] = {k: usual[k] if v is None else v for k, v in got.items()} | {"pictures": sum(f["wide"] is not None for f in here)}
        tints = {k: [f["tints"][k] for f in here if k in f["tints"]] for k in TINTS}
        out[part]["tints"] = {k: ((np.median(v, 0) if len(v) > 1 else np.array(TINTS[k])) ** MILD).tolist() for k, v in tints.items()}
        for name in FINGERS if part == "hand" else TOES:
            mine, usual_turn = [f for f in here if f["name"] == name], ORDINARY[name][2]
            # A finger's own pictures count more and more against what the whole hand says.
            out[name] = {}
            for k in ("wide", "long"):  # nails of one hand are alike
                v = [(f[k], f["weight"]) for f in mine if f[k] is not None]
                out[name][k] = (2 * out[part][k] + sum(a * w for a, w in v)) / (2 + sum(w for _, w in v))
            # How far the flesh reaches beyond the nail: a thumb's farther than a finger's. Fingers share one value, for seen from aside it can come out as anything.
            v = [(f["behind"], f["weight"]) for f in here if f["behind"] is not None and (f["name"] == "thumb") == (name == "thumb")]
            out[name]["behind"] = (0.7 * usual["behind"] + sum(a * w for a, w in v)) / (0.7 + sum(w for _, w in v)) if name == "thumb" else _middle(v) if v else usual["behind"]
            if part == "hand":
                # Curled fingers can be seen turned by 60 degrees against their bones, and a nail beside the way its finger bends would look broken. So the
                # pictures only move an ordinary hand's place, as far as they agree with it.
                t = [f["turn"] for f in mine if f["turn"] is not None and abs(f["turn"] - usual_turn) < 32]
                out[name]["turn"] = (usual_turn / 12**2 + sum(t) / 14**2) / (1 / 12**2 + len(t) / 14**2)
                continue
            for side, other in (("left", "right"), ("right", "left")):  # toes hardly bend, so a nail goes where the pictures of its own foot show it, or as on the other
                d, e = (next(d for d in ends if d.side == s and d.name == name) for s in (side, other))
                start = middles.get((side, name))
                if start is None and (there := middles.get((other, name))) is not None:
                    start = d.spot(e.turn(e.broad[there]), e.tip - e.X[there] @ e.along, e.turn(e.X[there] - e.c))
                out[name][f"{side}_start"] = int(d.ids[d.start if start is None else start])
                for k in ("aside", "middle", "slew"):
                    v = [(f[k], f["weight"]) for f in mine if f["side"] == side and f[k] is not None]
                    if k == "slew":  # seen from far aside a small nail can seem to point anywhere: such views don't count, and the other foot has a small say
                        v = [(a, w) for a, w in v if abs(a) < 45] + [(f[k], 0.3 * f["weight"]) for f in mine if f["side"] == other and f[k] is not None and abs(f[k]) < 45]
                    out[name][f"{side}_{k}"] = sum(a * w for a, w in v) / (0.3 + sum(w for _, w in v))
    return out


def _seen(d: Digit, laid: list, ids: np.ndarray, start: int, watch) -> list[dict]:
    """What each of the pictures a finger end is laid on says of its nail. Where it is, is told on the flat map round `start`; how large it is, by the photograph itself."""
    out, u = [], flatten(d, start, 17.0 if d.part == "hand" else 13.0)
    read, (W, H, _) = _reader(u, d.X, d.broad), ORDINARY[d.name]
    for sight, place, off in laid:
        picture, see = sight.flat(ids, d.T, u, place)
        rough = find(picture, see, d.name)
        got = sight.square(u, sight.q[ids], sight.n[ids, 2], place, rough["p"], d.name) if rough and rough["score"] >= SURE else None
        if watch:
            watch(sight.key, d, picture, see, rough, off, got)
        if got is None or got["score"] < 0.8 * SURE or not np.isfinite(got["on"][0]).all():
            if d.part == "foot" and rough and rough["score"] >= SURE:  # where a toe's nail is, the flat map can tell by itself
                (at_x, at_y), nothing = rough["p"][:2], dict.fromkeys(("turn", "slew", "behind", "wide", "long", "white", "root", "tip"))
                out.append(dict(key=sight.key, part=d.part, side=d.side, name=d.name, weight=float(0.5 * rough["score"] * np.exp(-((off / 0.2) ** 2))), p=[float(at_x), float(at_y)], aside=float(at_x) * d.inward, middle=float(at_y), tints={}, **nothing))
            continue
        p, (at, root, tip), longer = got["p"], got["on"], got["round"][1]
        wide, half = float(p[2] + INSIDE), float(p[3] * longer)  # straight across: how much of it goes round the finger is seen on the finger
        if not (0.45 < wide / W < 1.7 and 0.45 < half / H < 1.6):
            continue
        here, o = read(at[None])[0], Outline(p[:2], *p[2:6], turn=p[6])
        tints, skin = _colours(got["picture"], got["see"], o, got["white"], sight.skin)
        way = tip - root if np.isfinite(np.r_[root, tip]).all() else tip - at if np.isfinite(tip).all() else at - root
        out.append(dict(key=sight.key, part=d.part, side=d.side, name=d.name, weight=float(got["score"] * np.exp(-((off / 0.2) ** 2))), p=[float(at[0]), float(at[1])],
                        turn=d.turn(here[3:]), aside=float(at[0]) * d.inward, middle=float(at[1]), slew=float(np.degrees(np.arctan2(way[0], way[1]))) * d.inward if np.isfinite(way).all() else None,
                        behind=None if got["behind"] is None else max(got["behind"] - (0 if got["white"] else KIND[d.part]["white"]), 0),  # the outline of a nail whose white edge was not seen ends with the pink
                        wide=wide / W, long=half / H, white=got["white"],
                        root=float(p[4] / p[2]) if got["seen"]["root"] > 0.8 else None, tip=float(p[5] / p[2]) if got["seen"]["tip"] > 0.8 else None,
                        tints=tints, tile=_portrait(got["picture"], got["see"], o, got["white"]) / np.r_[skin, 1].astype(np.float32)))  # fmt: skip
    return out


# ---------------------------------------------------------------- the whole step
def nails(ws: Path, tag: str, skin: Skin, fine, x: np.ndarray, *, me: dict | None = None, watch=None, log=print) -> tuple[np.ndarray, dict]:
    """Return the resting points with all twenty nails on, and what `keep` stores. Only finger and toe ends change; `fine.free` is 0 there afterwards."""
    from .clefts import clefts, evened

    ws, t0, before = Path(ws), time.monotonic(), x
    x, folds = clefts(skin, fine, x, log=log)  # first the toes apart, so that their nails find clean skin on either side
    apart = np.flatnonzero(np.linalg.norm(x - before, axis=1) * MM > 0.02)
    fine.free[apart] = 0
    cams = Cameras(ws, tag, skin)
    ends = digits(skin, fine, x, np.asarray(skin.rest(cams.st.beta)[1]))
    limb = cKDTree(x * MM)
    pictures = (me or {}).pop("portraits", {})
    me = me or measure(ws, tag, skin, fine, x, ends, cams, watch=watch, log=log)
    pictures = pictures or portraits(me["found"])
    me["found"] = [{k: v for k, v in f.items() if k != "tile"} for f in me["found"]]
    for part in KIND:
        log(f"[nails] {part}: " + ", ".join(f"{k} {v:.2f}" for k, v in me[part].items() if k != "tints") + " | " + ", ".join(f"{k} {np.round(v, 2)}" for k, v in me[part]["tints"].items()))
    out, kept = x.copy(), []
    for d in ends:
        m, mine = me[d.part], me[d.name]
        across, long = ORDINARY[d.name][0] * mine["wide"], ORDINARY[d.name][1] * mine["long"]
        w = 1.12 * across  # the way round the finger is longer than straight across: this much on most, and measured below
        reach = np.hypot(w, long) + 6.5
        if d.part == "hand":
            u, turn = flatten(d, d.spot(mine["turn"], long + mine["behind"]), reach), 0.0
            # The nail's middle goes as far behind the finger's tip as it should lie.
            up = np.arange(-1.2 * long, 1.2 * long, 0.1)
            behind = d.tip - _reader(u, d.X)(np.c_[0 * up, up]) @ d.along
            at = np.array([0, up[np.nanargmin(np.abs(behind - long - mine["behind"]) + 0.02 * np.abs(up))]])
        else:
            first, at = flatten(d, int(np.flatnonzero(d.ids == mine[f"{d.side}_start"])[0]), 13.0), np.array([mine[f"{d.side}_aside"] * d.inward, mine[f"{d.side}_middle"]])
            i, turn = int(np.nanargmin(np.linalg.norm(first - at, axis=1))), mine[f"{d.side}_slew"] * d.inward
            u, at = flatten(d, i, reach), at - first[i]
        shape = lambda at: Outline(at, w, long, m["root"] * w, max(m["tip"], 0.15) * w, turn, white=m["white"])
        beside = u[np.isin(d.ids, folds) & np.isfinite(u).all(1)]
        for _ in range(3 if len(beside) else 0):  # a nail keeps clear of the fold beside its toe
            deep = shape(at).depth(shape(at).own(beside))[0]
            i = int(np.argmax(deep))
            at = at - _unit((beside[i] - at)[None])[0] * np.clip(deep[i] + CLEAR, 0, 0.7)
        ok = np.isfinite(u).all(1)
        for _ in range(2):
            nail = shape(at)
            bend = max(Sheet(nail, nail.own(u)[ok], d.X[ok], d.n[ok], GROWN[d.part]).bend[0], 1e-3)
            w = float(np.arcsin(min(across * bend, 0.9)) / bend)
        nail = shape(at)
        new, told = dress(d, u, nail)
        # The fold beside a toe stays as it is, and so does skin that bends too much to be laid flat. Toward either the changes fade out.
        stays = np.concatenate([d.X[~np.isfinite(u).all(1)], x[folds] * MM])
        if len(stays):
            new = d.X + (new - d.X) * ramp(0.4, 2.8, cKDTree(stays).query(d.X)[0])[:, None]
        out[d.ids] = new / MM
        far = np.where(np.isfinite(u).all(1), np.linalg.norm(np.nan_to_num(u - nail.at), axis=1), 99)
        fine.free[d.ids] *= np.where(d.X @ d.along > d.tip - 2 * long - 4, 0, ramp(long + 4, long + 8, far))
        under, s = told["depth"] > -1.5, told["sheet"]
        v, f, q = plate(nail, s)
        stiff = _step((told["depth"] + 5) / 4)  # 1 up to a millimetre beside the nail, 0 from five on
        if d.part == "foot":  # and a toe's whole end
            stiff = np.maximum(stiff, _step((20 - (d.tip - new @ d.along)) / 10))
        kept.append(dict(side=d.side, name=d.name, v=v, f=f, q=q, outline=np.array([w, long, nail.root, nail.tip, nail.white]), under=d.ids[under], rest=new[under], round=d.ids[stiff > 0], stiff=stiff[stiff > 0], near=d.ids[(told["depth"] < -1.2) & (told["depth"] > -7)],
                         skin=np.array(limb.query_ball_point(v.mean(0), 90.0))[::8], portrait=pictures.get(f"{d.side}_{d.name}")))  # fmt: skip
        log(f"[nails] {d.side} {d.name}: {2 * w:.1f} x {2 * long:.1f} mm, bent {1 / s.bend[0]:.1f} mm round, {s.off:.2f} mm off the skin it lies on, moved the skin {np.linalg.norm(new - d.X, axis=1).max():.2f} mm at most")
    clean = evened(skin, fine, out, np.unique(np.concatenate([k["round"] for k in kept])), folds, log=log)
    also = np.flatnonzero(np.linalg.norm(clean - out, axis=1) * MM > 0.01)
    fine.free[also] = 0
    log(f"[nails] {time.monotonic() - t0:.0f}s")
    return clean, dict(nails=kept, me=me, ends=np.unique(np.concatenate([apart, also, *(d.ids for d in ends)])), folds=folds)


def keep(path: Path, told: dict) -> None:
    """Every nail in one file, for `parts`. Names begin with the nail's number: `v` its points (mm, on the resting skin), `f` its triangles, `q` where each point lies on it
    (mm across and toward the tip), `outline` (half width, half length, roundness of root and tip, white edge), `under` the fine skin points beneath and beside it, `rest` where those
    lay (mm), `round` the points that have to move as it does and `stiff` how much each of them (0 to 1), `near` the skin round it and `skin` some points all over the hand or foot, whose colours it goes with, and `portrait` its own picture against those. `ends`: all points that may have moved. `folds`: those at the bottom of the folds between the toes."""
    arrays = {f"{i}_{k}": v for i, n in enumerate(told["nails"]) for k, v in n.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, side=[n["side"] for n in told["nails"]], name=[n["name"] for n in told["nails"]], me=json.dumps(told["me"], default=float), ends=told["ends"], folds=told["folds"], **arrays)


def wear(folder: Path) -> None:
    """Put the finger and toe ends of `nails_rest.npy` on the finished skin `detail_rest.npy` without making its details again: they never touch what `free` holds."""
    done, x = np.load(folder / "detail_rest.npy"), np.load(folder / "nails_rest.npy")
    held = next((np.load(folder / f) for f in ("free_after_ears.npy", "free.npy") if (folder / f).is_file()), np.ones(len(x)))
    ids = np.load(folder / "nails.npz")["ends"]
    ids = ids[held[ids] == 0]
    far = np.linalg.norm(done[ids] - x[ids], axis=1) * MM
    done[ids] = x[ids]
    np.save(folder / "detail_rest.npy", done)
    print(f"[nails] {(far > 0.01).sum()} points of finger and toe ends of detail_rest.npy moved, at most {far.max():.2f} mm; nothing else changed")


def parts(path: Path, fine, x: np.ndarray, weights: np.ndarray, uv: np.ndarray, albedo: np.ndarray):
    """The nails as one part of the character, and its surface. x: the finished fine skin (m); weights: of the coarse skin points on the bones; uv: `fine_uv(skin, fine, 2)`;
    albedo: the body's picture, whose colour beside a nail the nail goes with. A nail is stiff, so all its points hang on the bones as the skin under it does on average."""
    from ...export.skinned import Part, Surface

    z = np.load(path)
    me, n = json.loads(str(z["me"])), len(z["name"])
    where = np.zeros((len(x), 2))
    where[fine.quads.ravel()] = uv.reshape(-1, 2)
    order = ("left_hand", "right_hand", "left_foot", "right_foot")
    sheet, orm, slopes = np.zeros((4 * TILE, 5 * TILE, 3)), np.zeros((4 * TILE, 5 * TILE, 3)), np.zeros((4 * TILE, 5 * TILE, 3))
    orm[..., 0], orm[..., 1], slopes[..., 2] = 1, 0.5, 1
    V, F, U, W = [], [], [], []
    size = len(albedo)

    page = _finished(path)

    def colour(ids):
        at = where[ids]
        c = np.median(to_linear(albedo[np.clip(((1 - at[:, 1]) * size).astype(int), 0, size - 1), np.clip((at[:, 0] * size).astype(int), 0, size - 1)].astype(float)), 0)
        if page:  # the page draws skin from melanin and blood and shows it yellower or paler than the body's picture. A nail has blood under it but hardly any melanin, so it follows not all the way
            from .skin import GLOSS, shown

            c = c**0.4 * np.median(shown(page, at) - GLOSS, 0) ** 0.6
        return c

    for i in range(n):
        side, name, k = str(z["side"][i]), str(z["name"][i]), lambda a: z[f"{i}_{a}"]
        part = "hand" if name in FINGERS else "foot"
        row, col = order.index(f"{side}_{part}"), (FINGERS if part == "hand" else TOES).index(name)
        a, b = k("rest"), x[k("under")] * MM  # the skin under it then and now
        P, _, Q = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        R = (P @ np.diag([1, 1, np.sign(np.linalg.det(P @ Q))]) @ Q).T
        wide, half, root, tip, white = k("outline")
        box = np.s_[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE]
        nail = Outline((0, 0), wide, half, root, tip, white=white)
        sheet[box], orm[(*box, 1)], slope, w = tile(nail, name, me[part]["tints"], np.sqrt(colour(k("near")) * colour(k("skin"))), k("portrait") if f"{i}_portrait" in z.files else None)
        if part == "hand":
            sheet[box] = np.maximum(sheet[box] * HANGING - MIRROR, 0.01)
        slopes[box] = _unit(np.dstack([-slope, np.zeros_like(slope), np.ones_like(slope)]))
        q = np.clip(np.stack([k("q")[:, 0] + w, w - k("q")[:, 1]], 1) / (2 * w), 0.002, 0.998)
        F.append(k("f") + sum(map(len, V)))
        V.append(((k("v") - a.mean(0)) @ R.T + b.mean(0)) / MM)
        U.append((q + [col, row]) / [5, 4])
        W.append(np.tile(_bone(fine, k("under"), weights), (len(q), 1)))
    byte = lambda v: (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)
    look = Surface("Nails", byte(to_srgb(np.clip(sheet, 0, 1))), 1.0, byte(slopes * 0.5 + 0.5), byte(orm))
    return Part("Nails", "Nails", np.vstack(V), np.vstack(F).astype(np.int64), np.vstack(U), np.vstack(W)), look


def _finished(path: Path) -> str | None:
    """The name of the newest finished skin that was made from this sculpt, if there is one."""
    from .skin import HOME

    made = f"{path.resolve().parent.parent.name}/{path.resolve().parent.name}"
    done = [f for f in HOME.glob("*/skin.json") if json.loads(f.read_text()).get("source") == made]
    return max(done, key=lambda f: f.stat().st_mtime).parent.name if done else None


def _bone(fine, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """What a nail hangs on: the one bone that holds most of the skin under it. A share of two would squash it when the joint bends."""
    w = np.asarray(fine.P[ids] @ weights).mean(0)
    return (np.arange(len(w)) == w.argmax()).astype(float)


def steady(path: Path, fine, weights: np.ndarray, own: np.ndarray) -> np.ndarray:
    """The skin's weights `own` (of the first points of the fine skin, the mesh that is animated) with the skin under and beside every nail hanging on the nail's bone,
    so that it never leaves the nail however the joints bend."""
    z, out = np.load(path), own.copy()
    for i in range(len(z["name"])):
        k = z[f"{i}_round"] < len(out)
        ids, t = z[f"{i}_round"][k], z[f"{i}_stiff"][k][:, None]
        out[ids] = (1 - t) * out[ids] + t * _bone(fine, z[f"{i}_under"], weights)
    return out


def main() -> None:
    from .detail import Fine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--wear", action="store_true", help="only put the nails that are there already on the finished skin, detail_rest.npy")
    ap.add_argument("--start", help="the fine resting skin to begin from, in the tag's folder (the last of ears_rest, refined_rest and toes_rest there is)")
    a = ap.parse_args()
    out = a.workspace / a.tag
    if a.wear:
        return wear(out)
    skin = Skin()
    fine = Fine(skin)
    for held in ("free_after_ears.npy", "free.npy"):
        if (out / held).is_file():
            fine.free = np.load(out / held).astype(float)
            break
    start = out / a.start if a.start else next(out / f"{n}_rest.npy" for n in ("ears", "refined", "toes") if (out / f"{n}_rest.npy").is_file())
    x, told = nails(a.workspace, a.tag, skin, fine, np.load(start).astype(float))
    np.save(out / "nails_rest.npy", x)
    np.save(out / "free_after_nails.npy", fine.free.astype(np.float32))
    keep(out / "nails.npz", told)


if __name__ == "__main__":
    main()
