"""What is worn like a second skin, sewn from flat pieces: base underwear, which is a soft top and briefs, or trunks. sport.py cuts more in the same way.

It goes wherever the skin goes, so nothing about it has to be simulated. The body already wears underwear as part of its surface (basewear.py), and that
surface spans the hollows the way stretched cloth does. The pieces are marked out on it: hems a few millimetres outside its own, seams where the front
of the body turns into its back, a strip of elastic at waist and ribs. Each piece is laid flat, cut smaller by as much as its fabric stretches, meshed
like any other garment and sewn. On the page every point hangs on some of the skin points around it (web/lab/clothing/under.js), so it goes wherever the
skin goes, only not down into its creases.

    python -m thrum_pipeline.sculpt.joint.clothing workspace/joint/ciara2 --tag v7 --publish ciara-v7 --only under
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, identity, vstack
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import mesh, moves, pack
from .body import Form
from .hold import loose, net, share
from .pattern import Cut, Edge, Panel, fabrics

MARGIN = 0.006  # metres the hems lie outside those of the underwear that is part of the body
BANDS = {"top": 0.024, "bottom": 0.022, "trunks": 0.032}  # how wide the elastic is
STRETCH = {"soft": (1.14, 1.05), "trim": (1.20, 1.0)}  # how much larger it is worn than cut: round the body, and up it
HEMS = {"trunks": 0.020, "else": 0.009}  # how wide the fabric is turned over at an opening
ROOM = {"soft": 0.0, "trim": 0.0007}  # how far its outside stands off the body, whose surface is already the outside of cloth there; at a hem as far as the hem is thick
SPACING = 11.0  # millimetres between the points it is cut with; what is drawn has twice as many each way
SINK, INTO = 0.0035, (0.002, 0.010)  # how far the skin steps back under it, and how far inside the hems it does so
DEEPEST = 0.003  # metres of dent under elastic
ROLL = (0.9, 1.9, 2.8)  # round an open edge, in radians
KINKS = 60  # rounds that take the kinks out of the hems, which otherwise follow the grid of the body's points
ROUNDS = 60  # of evening the skin's direction out, over points some 6 mm apart, before it says where front turns into back
BITS = ("neck", "arm_l", "arm_r", "under", "waist", "leg_l", "leg_r", "band", "side", "band_neck", "band_arm_l", "band_arm_r", "band_leg_l", "band_leg_r", "panel", "strap")
OPENINGS = BITS[:7]


@dataclass
class Style:
    """What makes one such garment different from another. Its strips are elastic that is sewn along an opening."""

    name: str
    title: str
    parts: tuple[str, ...]  # from the top down
    main: str  # the fabric of its pieces
    strips: dict[str, dict[str, tuple[float, str]]]  # for each part, along which opening, how wide in metres and of what
    stretch: dict[str, tuple[float, float]]  # how much larger each fabric is worn than cut: round the body, and up it
    hem: float  # how wide the fabric is turned over at an opening, metres
    margin: float = 0.0  # metres the hems lie outside the lines they are given
    lip: str = ""  # the fabric whose folded edge gives an open edge its thickness; the main one if none is named
    split: Callable | None = None  # (part, patch, how far each point of it faces forward) -> [(name, fabric, patch)], for what is cut from more than a front and a back
    room: dict[str, float] = field(default_factory=dict)  # how far the outside of each fabric stands off the surface it is laid on
    surface: np.ndarray | None = None  # that surface, if it is not the body itself
    faces: np.ndarray | None = None  # for each point how far it faces forward, from -1 to 1; seams run where front turns into back. Where this says nothing, the body does
    kinks: int = KINKS
    fine: Finer | None = None  # what the lines are drawn on, and all the arrays here belong to, if it is not the body as it is
    even: int = 0  # more rounds that take the kinks out of hems and seams, along them
    bares: bool = False  # it lets the underwear that is part of the body end at `bodice` (stage.shoulders in web/lab/stage.js)
    over: bool = False  # what hangs from it is simulated and begins under its lower edge
    layers: dict[str, int] = field(default_factory=dict)  # which pieces are lined, and of how many layers they are then
    lining: dict[str, str] = field(default_factory=dict)  # which have a layer of another fabric sewn in behind them, and of which
    alone: bool = False  # worn without anything that has a file of its own, so this one has to say which vertex of the drawn body lies on which point


def underwear(style: str) -> Style:
    trunks = style == "trunks"
    return Style("under", "Trunks" if trunks else "Soft top and briefs", ("bottom",) if trunks else ("top", "bottom"), "soft",
                 {"top": {"under": (BANDS["top"], "trim")}, "bottom": {"waist": (BANDS["trunks" if trunks else "bottom"], "trim")}}, STRETCH, HEMS.get(style, HEMS["else"]), MARGIN, "soft", room=ROOM)


class Uncut(ValueError):
    """This body gives no cut."""


class Curve(Edge):
    """An edge that runs along given points."""

    def __init__(self, name: str, path: np.ndarray) -> None:
        super().__init__(name, path[0], path[-1])
        self.path = path
        self.run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    def at(self, t: np.ndarray) -> np.ndarray:
        s = np.asarray(t, float) * self.run[-1]
        return np.column_stack([np.interp(s, self.run, self.path[:, k]) for k in (0, 1)])

    def evenly(self, count: int) -> np.ndarray:
        return self.at(np.linspace(0, 1, count + 1))

    @property
    def length(self) -> float:
        return float(self.run[-1])


@dataclass
class Patch:
    """A part of the body's surface. `P`: each point as a mix of the body's own. `on`: the cuts it lies on, a bit for each of BITS."""

    P: csr_matrix
    T: np.ndarray
    on: np.ndarray

    def tidy(self, keep: np.ndarray) -> "Patch":
        T = self.T[keep]
        use, inv = np.unique(T, return_inverse=True)
        return Patch(self.P[use], inv.reshape(-1, 3), self.on[use])

    def parts(self, least: int = 60) -> list["Patch"]:
        """Its separate pieces, largest first. Crumbs are left out."""
        start = self.border()[:, 0]
        if len(np.unique(start)) < len(start):
            return self.unpinched().parts(least)
        n = len(self.on)
        g = coo_matrix((np.ones(2 * len(self.T)), (np.r_[self.T[:, 0], self.T[:, 0]], np.r_[self.T[:, 1], self.T[:, 2]])), (n, n))
        lab = connected_components(g, directed=False)[1][self.T[:, 0]]
        ids, count = np.unique(lab, return_counts=True)
        return [self.tidy(lab == i) for i, c in sorted(zip(ids, count), key=lambda t: -t[1]) if c >= least]

    def unpinched(self) -> "Patch":
        """Where it hangs together by a single point, each side gets a point of its own."""
        m, n = len(self.T), len(self.on)
        corner = np.arange(3 * m).reshape(m, 3)
        a = np.concatenate([self.T[:, [0, 1]], self.T[:, [1, 2]], self.T[:, [2, 0]]])
        c = np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]])
        turn = a[:, 0] > a[:, 1]
        a[turn], c[turn] = a[turn][:, ::-1], c[turn][:, ::-1]
        o = np.argsort(a[:, 0] * n + a[:, 1], kind="stable")
        two = np.flatnonzero((a[o[1:]] == a[o[:-1]]).all(1))
        i, j = c[o[two]].ravel(), c[o[two + 1]].ravel()
        count, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (3 * m, 3 * m)), directed=False)
        was = np.empty(count, np.int64)
        was[lab] = self.T.ravel()
        return Patch(self.P[was], lab.reshape(m, 3).astype(np.int64), self.on[was])

    def border(self) -> np.ndarray:
        """Its outer sides, two by two, with the surface on their left."""
        e = np.concatenate([self.T[:, [0, 1]], self.T[:, [1, 2]], self.T[:, [2, 0]]])
        n = len(self.on)
        return e[~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0])]

    def loops(self) -> list[np.ndarray]:
        e = self.border()
        after = dict(zip(e[:, 0].tolist(), e[:, 1].tolist()))
        if len(after) != len(e):
            raise ValueError("an outline touches itself")
        out = []
        while after:
            first, at = next(iter(after.items()))
            loop = [first]
            del after[first]
            while at != first:
                loop.append(at)
                at = after.pop(at)
            out.append(np.array(loop))
        return sorted(out, key=lambda q: -len(q))


def clip(p: Patch, f: np.ndarray, bit: int) -> tuple[Patch, Patch]:
    """Cuts along the line where `f` is zero: the part above it and the part below. The new points get the bit."""
    f = f.copy()
    e = np.unique(np.sort(np.concatenate([p.T[:, [0, 1]], p.T[:, [1, 2]], p.T[:, [2, 0]]]), 1), axis=0)
    cross = f[e[:, 0]] * f[e[:, 1]] < 0
    share = np.zeros(len(e))
    share[cross] = f[e[cross, 0]] / (f[e[cross, 0]] - f[e[cross, 1]])
    f[e[cross & (share < 0.04), 0]] = 0  # no slivers: a line that passes close by a point goes through it
    f[e[cross & (share > 0.96), 1]] = 0
    e = e[f[e[:, 0]] * f[e[:, 1]] < 0]
    t = f[e[:, 0]] / (f[e[:, 0]] - f[e[:, 1]])
    n = len(f)
    b = p.border()
    rim = np.isin(e[:, 0] * n + e[:, 1], np.concatenate([b[:, 0] * n + b[:, 1], b[:, 1] * n + b[:, 0]]))
    on = np.concatenate([np.where(f == 0, p.on | 1 << bit, p.on), np.where(rim, p.on[e[:, 0]] & p.on[e[:, 1]], 0) | 1 << bit])
    P = vstack([p.P, diags(1 - t) @ p.P[e[:, 0]] + diags(t) @ p.P[e[:, 1]]]).tocsr()
    key = e[:, 0] * n + e[:, 1]
    new = lambda a, b: n + np.searchsorted(key, np.minimum(a, b) * n + np.maximum(a, b))
    s = np.sign(f)
    up, down = [p.T[(s[p.T] >= 0).all(1)]], [p.T[(s[p.T] <= 0).all(1) & (s[p.T] < 0).any(1)]]
    put = lambda side, *tri: [(up if k > 0 else down).append(np.column_stack(tri)[side == k]) for k in (1, -1)]
    for r in range(3):
        a, b_, c = (p.T[:, (r + k) % 3] for k in range(3))
        lone = (s[a] * s[b_] < 0) & (s[a] * s[c] < 0)
        q, u, v = a[lone], b_[lone], c[lone]
        g, h = new(q, u), new(q, v)
        put(s[q], q, g, h)
        put(-s[q], g, u, v)
        put(-s[q], g, v, h)
        half = (s[a] == 0) & (s[b_] * s[c] < 0)
        q, u, v = a[half], b_[half], c[half]
        g = new(u, v)
        put(s[u], q, u, g)
        put(s[v], q, g, v)
    return tuple(Patch(P, np.concatenate(t).astype(np.int64), on).tidy(slice(None)) for t in (up, down))


def smooth(form: Form, near: np.ndarray, v: np.ndarray, rounds: int, back: float = 0.0) -> np.ndarray:
    """Evened out over the surface. With `back` every other round pushes the other way, which takes out kinks and leaves broad curves where they are (Taubin 1995)."""
    q = form.quads[near[form.quads].all(1)]
    e = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1), axis=0)
    n = len(near)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    has = np.asarray(A.sum(1)).ravel()
    L = (diags(1 / np.maximum(1, has)) @ A - diags((has > 0).astype(float))).tocsr()
    for r in range(rounds):
        v = v + (-back if back and r % 2 else 0.5) * (L @ v)
    return v


def along(points: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """How far each point is from a closed line, how far along it the nearest place is, and how long the line is."""
    turn = np.vstack([path, path[:1]])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(turn, axis=0), axis=1))]
    s = np.arange(0, run[-1], 0.0005)
    dense = np.column_stack([np.interp(s, run, turn[:, k]) for k in range(3)])
    d, j = cKDTree(dense).query(points)
    return d, s[j], float(run[-1])


def folds(uv: np.ndarray, T: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """Vertices of turned triangles or intersecting non-adjacent boundary edges."""
    def side(a, b, c):
        u, v = b - a, c - a
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    turned = T[side(*uv[T].transpose(1, 0, 2)) <= 0]
    a, b = uv[rim], uv[np.roll(rim, -1)]
    # Only segments with overlapping bounding boxes can cross. A tight
    # slit can fold back on itself even with positive triangle areas.
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    radius = np.max(hi - lo)
    i, j = cKDTree((lo + hi) / 2).query_pairs(radius, p=np.inf, output_type="ndarray").T
    test = ((j - i > 1) & (j - i < len(rim) - 1) &
            (lo[i] <= hi[j]).all(1) & (lo[j] <= hi[i]).all(1))
    i, j = i[test], j[test]
    through = ((side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) <= 0) &
               (side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) <= 0))
    k = np.r_[i[through], j[through]]
    return np.unique(np.r_[turned.ravel(), rim[k], rim[(k + 1) % len(rim)]])


def flat(x: np.ndarray, T: np.ndarray, rim: np.ndarray, rounds: int = 40) -> np.ndarray:
    """A curved piece laid on the table with every triangle as near to its own shape as the others allow (Liu and others 2008)."""
    n = len(x)
    a, b, c = (x[T[:, k]] for k in range(3))
    lb, lc = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1)
    cos = ((b - a) * (c - a)).sum(1) / (lb * lc)
    own = np.stack([np.zeros((len(T), 2)), np.column_stack([lb, np.zeros(len(T))]), np.column_stack([lc * cos, lc * np.sqrt(np.maximum(0, 1 - cos * cos))])], 1)
    cot = []
    for k in range(3):
        u, v = own[:, (k + 1) % 3] - own[:, k], own[:, (k + 2) % 3] - own[:, k]
        cot.append(np.clip((u * v).sum(1) / np.maximum(1e-12, abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])), 0.02, 50))
    sides = [(1, 2, cot[0]), (2, 0, cot[1]), (0, 1, cot[2])]
    i, j, w = (np.concatenate(k) for k in zip(*[(T[:, p], T[:, q], v) for p, q, v in sides]))
    W = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr()
    L = diags(np.asarray(W.sum(1)).ravel()) - W
    # To begin with, its outline on a circle and everything else between.
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([x[rim], x[rim[:1]]]), axis=0), axis=1))]
    turn = 2 * np.pi * run[:-1] / run[-1]
    uv = np.zeros((n, 2))
    uv[rim] = np.column_stack([np.cos(turn), np.sin(turn)]) * run[-1] / (2 * np.pi)
    free = np.setdiff1d(np.arange(n), rim)
    uv[free] = splu(L[free][:, free].tocsc()).solve(-(L[free][:, rim] @ uv[rim]))
    initial = uv

    def lay(solve):
        uv = initial
        for _ in range(rounds):
            S = np.zeros((len(T), 2, 2))
            for p, q, v in sides:
                S += v[:, None, None] * np.einsum("ni,nj->nij", uv[T[:, p]] - uv[T[:, q]], own[:, p] - own[:, q])
            angle = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1])
            R = np.stack([np.stack([np.cos(angle), -np.sin(angle)], 1), np.stack([np.sin(angle), np.cos(angle)], 1)], 1)
            rhs = np.zeros((n, 2))
            for p, q, v in sides:
                k = v[:, None] * np.einsum("nij,nj->ni", R, own[:, p] - own[:, q])
                np.add.at(rhs, T[:, p], k)
                np.add.at(rhs, T[:, q], -k)
            uv = solve(rhs)
        return uv

    system = L + 1e-9 * identity(n)
    uv = lay(splu(system.tocsc()).solve)
    bad = folds(uv, T, rim)
    if len(bad):
        # The two sides of a deep slit may flatten onto each other.
        # The initial disk has a simple rim laid out by arc length.
        # Recover just enough of its edge directions to open the cut.
        # Only the rim is guided. Interior points still follow the
        # cloth metric. Taper over three typical material edges.
        a, b = rim, np.roll(rim, -1)
        size = np.median(np.linalg.norm(x[T[:, [1, 2, 0]]] - x[T], axis=2))
        d = cKDTree(x[bad]).query((x[a] + x[b]) / 2)[0]
        w = (size / np.diff(run)) / (1 + (d / (3 * size))**2)**2
        A = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
        B = diags(np.asarray(A.sum(1)).ravel()) - A
        guide = B @ initial
        for strength in (1/64, 1/16, 1/4, 1, 4, 16, 64):
            direct = splu((system + strength * B).tocsc()).solve
            uv = lay(lambda rhs: direct(rhs + strength * guide))
            if not len(folds(uv, T, rim)):
                break
        else:
            raise ValueError("The cloth still folds over itself on the cutting table")
    # Up on the table is up on the body.
    g = np.linalg.lstsq(np.column_stack([uv, np.ones(n)]), x[:, 1], rcond=None)[0][:2]
    g /= np.linalg.norm(g)
    return uv @ np.array([[g[1], g[0]], [-g[0], g[1]]])


@dataclass
class Piece:
    name: str
    fabric: str
    patch: Patch
    uv: np.ndarray  # on the table, millimetres, before it is cut smaller
    edges: list[tuple[str, np.ndarray]]  # each edge's name and points, all the way round
    girth: float = 0.0  # of the opening a strip runs along; 1e-3 if it goes round the trunk, and its own width says it better


def outline(p: Patch, x: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The one line round a piece, taken apart where it goes from one cut to the next."""
    loops = p.loops()
    if len(loops) != 1:
        raise ValueError(f"a piece with {len(loops)} outlines cannot be laid flat")
    q = loops[0]
    n = len(q)
    both = p.on[q] & p.on[np.roll(q, -1)]
    kind = np.array([next((k for k in range(len(BITS)) if b >> k & 1), -1) for b in both])
    for k in np.flatnonzero(kind < 0):  # a side whose ends lie on different cuts belongs to the one before
        kind[k] = kind[k - 1]
    start = next(i for i in range(n) if kind[i] != kind[i - 1])
    q, kind = np.roll(q, -start), np.roll(kind, -start)
    cut = np.flatnonzero(np.r_[True, kind[1:] != kind[:-1]])
    runs = [[int(kind[a]), q[np.arange(a, b + 1) % n]] for a, b in zip(cut, np.r_[cut[1:], n])]
    while len(runs) > 3:  # a crumb between two edges is not an edge
        long = [np.linalg.norm(np.diff(x[r[1]], axis=0), axis=1).sum() for r in runs]
        k = int(np.argmin(long))
        if long[k] > 0.004:
            break
        r = runs.pop(k)
        runs[k - 1][1] = np.r_[runs[k - 1][1], r[1][1:]]
    names = [BITS[b] for b, _ in runs]
    # Where front meets back it is a side seam, a shoulder or a crotch, as what lies on either side of it says.
    for k, (b, _) in enumerate(runs):
        if BITS[b] == "side":
            names[k] = between(*(BITS[runs[j % len(runs)][0]] for j in (k - 1, k + 1)))
    full = [n + ("_l" if x[r, 0].mean() > 0 else "_r") if names.count(n) > 1 or n in ("side", "shoulder", "end") else n for n, (_, r) in zip(names, runs)]
    full = [n if full.count(n) == 1 else f"{n}_{1 + full[:k].count(n)}" for k, n in enumerate(full)]
    return [(n, r) for n, (_, r) in zip(full, runs)]


def between(a: str, b: str) -> str:
    """What an edge on the way from front to back is called, from the two edges beside it."""
    if a == f"band_{b}" or b == f"band_{a}" or {a, b} in ({"band", "under"}, {"band", "waist"}):
        return "end"  # of a strip
    short = frozenset(re.sub("^band_|_[lr]$", "", n) for n in (a, b))
    return {frozenset(k): v for k, v in SIDES.items()}.get(short, "end")


SIDES = {("band", "arm"): "side", ("neck", "arm"): "shoulder", ("band", "leg"): "side", ("leg",): "crotch", ("neck", "panel"): "shoulder", ("panel", "arm"): "strap"}


class Finer:
    """The body with more points where something narrow is cut from it, such as a strap: every triangle there in four. Its own points come first."""

    def __init__(self, form: Form, near: np.ndarray) -> None:
        n = len(form.x)
        T = form.tris[near[form.tris].any(1)]
        e, back = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_inverse=True)
        a, b, c = n + back.reshape(3, -1)
        self.tris = np.concatenate([np.column_stack(t) for t in ((T[:, 0], a, c), (T[:, 1], b, a), (T[:, 2], c, b), (a, b, c))])
        self.up = vstack([identity(n), csr_matrix((np.full(2 * len(e), 0.5), (np.repeat(np.arange(len(e)), 2), e.ravel())), (len(e), n))]).tocsr()
        self.x, self.n = self.up @ form.x, self.up @ form.n


def built_in(form: Form) -> np.ndarray:
    """For every point of the body, how far inside the hems of its own underwear it is, in metres."""
    a = form.file.mesh("Body")["primitives"][0]["attributes"]
    if "_BASEWEAR" not in a:
        raise Uncut("this body has none of its own to take the cut from")
    return form.file.read(a["_BASEWEAR"])[form.top["first"]].astype(float).ravel()


def leg_openings(points: np.ndarray, worn: np.ndarray, arms: np.ndarray, hips: np.ndarray,
                 crotch: float, waist: float) -> np.ndarray:
    """Grade the leg opening between the gusset and each hip on this body.

    At both ends the hem is horizontal. The incline follows the leg between
    them. The original signed distance is a lower bound everywhere, including
    the back of the garment, so the sewn layer always covers the built-in one.
    """
    x, y = points[:, :2].T
    middle = hips[:, 0].mean()
    left, right = hips[np.argsort(hips[:, 0])]
    reach = .5 * (right[0] - left[0])
    if reach <= 0 or min(hips[:, 1]) <= crotch or waist <= max(hips[:, 1]):
        raise Uncut("The leg opening needs two hips above the crotch and below the waist")
    # Blend levels through the gusset for an asymmetric pelvis. Picking a
    # side at the centre line would introduce a step at the top of the cut.
    level = left[1] + (right[1] - left[1]) * ease(-1/3, 1/3, (x - middle) / reach)
    inside = np.abs(x - middle)
    # One third of the hip span for the gusset, blending to the outside of
    # the hip an equal distance beyond the joint. Turn under a hem at the bottom.
    u = ease(1/3, 2, inside / reach)
    low = crotch - HEMS["else"]
    rim = low + (level - low) * u
    cap = .5 * (level + waist)
    added = np.minimum(y - rim, cap - y)
    return np.where(arms < .5, np.maximum(worn, np.clip(added, -.05, .05)), worn)


def base(form: Form, style: str) -> tuple[Style, np.ndarray]:
    """A complete sewn base layer. The liner under a loose outfit is unchanged."""
    worn = built_in(form)
    if style != "trunks":
        hips = np.array([form.joint(s + "UpLeg") for s in ("Left", "Right")])
        worn = leg_openings(form.x, worn, form.arms, hips, form.m["crotch_y"], form.m["waist_y"])
    return replace(underwear(style), name="base", title="Base layer", alone=True), worn


def bodice(form: Form) -> float:
    """The height, in the resting body, above which a dress or a top may leave the shoulders bare. As stage.bodice in web/lab/stage.js."""
    return float(form.joint("Neck")[1]) - 0.127


def mark(form: Form, style: Style, worn: np.ndarray) -> tuple[list[Piece], np.ndarray]:
    """The pieces as they lie on the body, and for every point of it how far inside their hems it is. `worn` says roughly the same and draws the hems:
    they run where it is zero."""
    near = worn > -0.045
    n1 = len(form.x)
    x = form.x if style.surface is None else style.surface
    line = (smooth(form, near, worn, style.kinks, back=0.53) if style.kinks else worn) + style.margin  # above zero inside the new hems
    front = style.faces
    if front is None or np.isnan(front).any():
        own = smooth(form, near, form.n, ROUNDS)
        own = own[:, 2] / np.linalg.norm(own, axis=1).clip(1e-9)
        front = own if front is None else np.where(np.isnan(front), own, front)
    use = np.flatnonzero(near)
    row = np.full(n1, -1)
    row[use] = np.arange(len(use))
    T = form.tris[near[form.tris].all(1)]
    whole = Patch(csr_matrix((np.ones(len(use)), (np.arange(len(use)), use)), (len(use), n1)), row[T], np.zeros(len(use), np.int64))
    parts = clip(whole, line[use], 0)[0].parts()
    parts = sorted(parts, key=lambda p: -float((p.P @ x)[:, 1].mean()))
    if len(parts) != len(style.parts):
        raise ValueError(f"expected {len(style.parts)} garments, found {len(parts)}")
    pieces, inside = [], np.full(n1, -1.0)
    for kind, p in zip(style.parts, parts):
        at = p.P @ x
        loops = p.loops()
        mid = np.array([at[q].mean(0) for q in loops])
        name = {}
        if len(loops) != (4 if kind == "top" else 3):
            raise ValueError(f"the {kind} has {len(loops)} openings")
        first = int(mid[:, 1].argmin() if kind == "top" else mid[:, 1].argmax())
        name[first] = "under" if kind == "top" else "waist"
        rest = [i for i in range(len(loops)) if i != first]
        if kind == "top":
            neck = min(rest, key=lambda i: abs(mid[i, 0]))
            name[neck] = "neck"
            rest.remove(neck)
        for i in rest:
            name[i] = ("arm" if kind == "top" else "leg") + ("_l" if mid[i, 0] > 0 else "_r")
        on = np.zeros(len(at), np.int64)
        for i, q in enumerate(loops):
            on[q] |= 1 << BITS.index(name[i])
        # First the strips along its openings, then what is left, each in a front and a back.
        left, halves = Patch(p.P, p.T, on), []
        for i in [first, *rest, *([neck] if kind == "top" else [])]:
            if name[i] in style.strips[kind]:
                wide, fabric = style.strips[kind][name[i]]
                bit = "band" if i == first else f"band_{name[i]}"
                far = along(left.P @ x, at[loops[i]])[0]
                for j in rest:  # thighs may touch, but a strip belongs to the opening it is nearer to
                    if j != i and i in rest:
                        far = np.maximum(far, wide + far - along(left.P @ x, at[loops[j]])[0])
                left, strip = clip(left, far - wide, BITS.index(bit))
                halves.append((bit, fabric, strip, at[loops[i]]))
        for bit, fabric, half, rim in [("", style.main, left, None), *halves]:
            cut = None if bit or style.split is None else style.split(kind, half, front)
            for face, stuff, q in cut or [(face, fabric, q) for face, q in zip(("front", "back"), clip(half, half.P @ front, BITS.index("side")))]:
                own = q.parts()
                if len(own) != 1:
                    raise ValueError(f"the {face} of the {kind} {bit} is in {len(own)} parts")
                q = own[0]
                here = q.P @ x
                if bit:  # a strip cut straight; it follows the body because it stretches
                    d, s, long = along(here, rim)
                    o = np.sort(s)
                    s = (s - o[(np.diff(np.r_[o, o[0] + long]).argmax() + 1) % len(o)] + 1e-9) % long  # counted from its own end, wherever on the opening that is
                    s -= s[np.argsort(s)[[0, -1]]].mean()
                    uv = np.column_stack([s, d]) * 1000 * (-1 if bit in ("band", "band_neck") and kind == "bottom" or bit == "band_neck" else 1)
                else:
                    uv = 1000 * flat(here, q.T, q.loops()[0])
                pieces.append(Piece("_".join(v for v in (kind, bit, face) if v), stuff, q, uv, outline(q, here), 0.0 if not bit else 1e-3 if bit == "band" else float(np.linalg.norm(rim - np.roll(rim, 1, 0), axis=1).sum())))
        # How far inside the hems every point of the body lies, measured along straight lines to the nearest of them.
        ids = np.flatnonzero(worn > -0.04)
        ids = ids[cKDTree(at).query(x[ids])[0] < 0.045]
        d = np.min([along(x[ids], at[q])[0] for q in loops], axis=0)
        inside[ids] = np.maximum(inside[ids], np.where(line[ids] > 0, d, -d))
    return pieces, inside


def meet(pieces: list[Piece], x: np.ndarray, near: float = 0.004, short: float = 0.006) -> None:
    """Where the seam between two pieces runs into the edge of a third, that edge is taken apart, so that each length of it has one other to be sewn to."""
    ends = [(k, p.patch.P[r[[0, -1]]] @ x) for k, p in enumerate(pieces) for name, r in p.edges if name not in OPENINGS]
    for k, p in enumerate(pieces):
        out = []
        for name, r in p.edges:
            line = p.patch.P[r] @ x
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            d, j = cKDTree(line).query(np.vstack([e for i, e in ends if i != k]))
            at = sorted(set(j[(d < near) & (run[j] > short) & (run[-1] - run[j] > short)])) if name not in OPENINGS else []
            at = [0, *(i for n, i in enumerate(at) if n == 0 or run[i] - run[at[n - 1]] > short), len(r) - 1]
            out += [(name if len(at) == 2 else f"{name}_{n + 1}", r[a : b + 1]) for n, (a, b) in enumerate(zip(at, at[1:]))]
        p.edges = out


def cut_out(pieces: list[Piece], style: Style, x: np.ndarray) -> Cut:
    """The pieces with their edges and seams. Two edges that run along the same line on the body are sewn to each other."""
    meet(pieces, x)
    panels, seams, hems, top, open_ = {}, [], {}, [], []
    for p in pieces:
        k = 1 / np.array(style.stretch[p.fabric])
        panels[p.name] = Panel(p.name, p.fabric, [Curve(name, p.uv[r] * k) for name, r in p.edges], {}, "skin")
        for name, r in p.edges:
            if name in OPENINGS:
                hems[f"{p.name}.{name}"] = 1000 * style.hem
            else:
                line = p.patch.P[r] @ x
                open_.append((p.name, name, line.mean(0), np.linalg.norm(np.diff(line, axis=0), axis=1).sum()))
    while open_:
        one = open_.pop(0)
        gap = [np.linalg.norm(o[2] - one[2]) + 0.3 * abs(o[3] - one[3]) + (o[0] == one[0]) for o in open_]
        if not gap or min(gap) > 0.012:
            raise ValueError(f"nothing to sew {one[0]}.{one[1]} to")
        two = open_.pop(int(np.argmin(gap)))
        seams.append((f"{one[0]}.{one[1]}", f"{two[0]}.{two[1]}"))
        if two[1].startswith("band"):
            top.append(seams[-1][0])
    return Cut(style.name, style.title, 0, panels, seams, hems, topstitched=top)


def place(pieces: list[Piece], style: Style, uv: np.ndarray, panel: np.ndarray) -> csr_matrix:
    """Where points of the cut pieces lie on the body, as mixes of its points."""
    rows = []
    for i, piece in enumerate(pieces):
        here = np.flatnonzero(panel == i)
        flat_, T = piece.uv / np.array(style.stretch[piece.fabric]) / 1000, piece.patch.T
        a, b, c = (flat_[T[:, k]] for k in range(3))
        e, f = b - a, c - a
        det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        ok = abs(det) > 1e-10  # on a straight strip a crumb of the surface whose corners all lie on the hem has no width
        T, a, e, f, det = T[ok], a[ok], e[ok], f[ok], det[ok]
        tree = cKDTree(a + (e + f) / 3)
        q = uv[here]
        _, near = tree.query(q, k=24)
        g = q[:, None] - a[near]
        s = (g[..., 0] * f[near, 1] - g[..., 1] * f[near, 0]) / det[near]
        t = (e[near, 0] * g[..., 1] - e[near, 1] * g[..., 0]) / det[near]
        out = np.maximum.reduce([-s, -t, s + t - 1])
        best = out.argmin(1)
        at = np.arange(len(q))
        s, t, tri = s[at, best], t[at, best], T[near[at, best]]
        w = np.clip(np.column_stack([1 - s - t, s, t]), 0, None)  # a side of the outline is a chord, so a point on it may lie a hair outside
        w /= w.sum(1, keepdims=True)
        rows.append((here, coo_matrix((w.ravel(), (np.repeat(at, 3), tri.ravel())), (len(q), len(flat_))).tocsr() @ piece.patch.P))
    order = np.argsort(np.concatenate([h for h, _ in rows]))
    return vstack([m for _, m in rows]).tocsr()[order]


def ease(a: float, b: float, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)


def most(m: csr_matrix, count: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The largest entries of every row and their shares."""
    ids, share = np.zeros((m.shape[0], count), np.int64), np.zeros((m.shape[0], count))
    for i in range(m.shape[0]):
        k, w = m.indices[m.indptr[i] : m.indptr[i + 1]], m.data[m.indptr[i] : m.indptr[i + 1]]
        best = np.argsort(-w)[:count]
        ids[i], share[i, : len(best)] = k[best[0]], w[best] / w[best].sum()
        ids[i, : len(best)] = k[best]
    return ids, share


def straighten(own: np.ndarray, T: np.ndarray, n: int, even: int = 0, rounds: int = 4) -> csr_matrix:
    """Runs hems and seams smooth along their length. `own`: the triangles with each piece's points apart; `T`: with the pieces sewn."""
    sides = lambda t: np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    a, b = np.sort(sides(own), 1), np.sort(sides(T), 1)
    count = lambda e: np.unique(e, axis=0, return_inverse=True, return_counts=True)
    _, i, c = count(a)
    line = c[i.ravel()] == 1  # an outer side of its piece
    _, i, c = count(b)
    out = identity(n).tocsr()
    for hem in (True, False):
        e = np.unique(b[line & ((c[i.ravel()] == 1) == hem)], axis=0)
        A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
        two = diags((np.asarray(A.sum(1)).ravel() == 2).astype(float))  # where lines meet or end they stay
        L = 0.5 * two @ A - two
        for _ in range(rounds):
            out = (identity(n) + 0.5 * L) @ out
        for _ in range(even):  # there and back, which leaves curves where they are
            out = (identity(n) - 0.53 * L) @ ((identity(n) + 0.5 * L) @ out)
    return out.tocsr()


KNOTS, REACH = 0.016, 0.025  # metres between the points of skin that carry the cloth, and how far each is felt


def carried(form: Form, model: csr_matrix) -> csr_matrix:
    """What the cloth hangs on while she moves. `model`: where its points lie, as mixes of the model's points. Cloth under tension goes straight over a crease of the skin
    instead of down into it, so each point follows a wider piece of skin: a few points of it that lie well apart. How far one is from another is measured along the skin, or the
    legs of tights would hold each other. At rest that changes nothing, for every one of them carries the whole garment along as a stiff body would."""
    quads, n = form.top["base_quads"], model.shape[1]
    x, out = form.x[:n], form.n[:n]
    e = np.unique(np.sort(np.concatenate([quads[:, [i, j]] for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3))]), 1), axis=0)
    way = coo_matrix((np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    used = np.unique(model.indices)
    felt, knots, bare = csr_matrix((n, 0)), [], used
    while len(bare):  # once, and again for some deep in a crease, to whom the way along the skin is longer than straight across
        near, free, more = cKDTree(x[bare]).query_ball_point(x[bare], KNOTS), np.ones(len(bare), bool), []
        for i in range(len(bare)):
            if free[i]:
                more.append(bare[i])
                j = np.array(near[i])
                free[j[out[bare[j]] @ out[bare[i]] > 0]] = False
        rows = []
        for some in np.array_split(np.array(more), max(1, len(more) // 200)):
            far = dijkstra(way, directed=False, indices=some, limit=REACH)
            rows.append(csr_matrix(np.where(np.isfinite(far), (1 - (np.minimum(far, REACH) / REACH) ** 2) ** 2, 0)))
        felt, knots = hstack([felt, vstack(rows).T]).tocsr(), knots + more
        bare = used[np.asarray(felt.sum(1)).ravel()[used] < 0.02]
    mix = (model @ diags(1 / np.asarray(felt.sum(1)).ravel().clip(1e-9)) @ felt).tocsr()
    return (mix @ coo_matrix((np.ones(len(knots)), (np.arange(len(knots)), knots)), (len(knots), n))).tocsr()


MOST = {"still": 0.10, "taut": 0.60}  # what 127 stands for in `slack`: the share of its length cloth has too much, or of its area it is stretched by


def slack(form: Form, on: csr_matrix, x: np.ndarray, faces: np.ndarray, own: np.ndarray, uv: np.ndarray, woven: np.ndarray) -> np.ndarray:
    """How the cloth is pushed together at each drawn point, for its fine wrinkles, as four numbers from -127 to 127, and 127 more: the way on its piece, as twice the angle;
    by how much the piece has too much there as it was flattened, or below zero how far it is stretched; and how much of the area the skin under it loses when
    she moves goes into wrinkles. Threads keep their length and hardly mind being pulled askew, so of that only 0.4 counts. `on` places the points of the seamless
    body, `x` is the garment as it lies, and `own` says which point of it each drawn point is."""
    e = np.stack([uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]], 2)
    T, area = own[faces], 0.5 * abs(np.linalg.det(e))
    line = area < 1e-10  # three points on one line, as cutting leaves now and then, say nothing about the cloth
    e, area = np.linalg.inv(np.where(line[:, None, None], np.eye(2), e)), np.where(line, 1e-14, area)
    even = csr_matrix((np.tile(area, 3), (faces.T.ravel(), np.tile(np.arange(len(T)), 3))), (len(uv), len(T)))
    even = diags(1 / np.asarray(even.sum(1)).ravel()) @ even
    back = csr_matrix((np.full(3 * len(T), 1 / 3), (np.tile(np.arange(len(T)), 3), faces.T.ravel())), (len(T), len(uv)))

    def strain(p: np.ndarray, askew: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
        F = np.stack([p[T[:, 1]] - p[T[:, 0]], p[T[:, 2]] - p[T[:, 0]]], 2) @ e
        a, b, c = (F[:, :, 0] ** 2).sum(1), (F[:, :, 1] ** 2).sum(1), askew * (F[:, :, 0] * F[:, :, 1]).sum(1)
        far = np.hypot((a - b) / 2, c)
        short = 1 - np.sqrt(np.maximum((a + b) / 2 - far, 0.05))
        q = np.column_stack([(b - a) / 2, -c]) * (np.clip(short, 0, 0.3) / np.maximum(far, 1e-9))[:, None]
        for _ in range(3):
            q = back @ (even @ q)
        return even @ q, even @ np.sqrt(np.maximum((a * b - (c / askew) ** 2), 0.05))

    still, size = strain(x)
    turns = np.concatenate([v[:: max(1, len(v) // 10)] for v in moves.all_moves(form, "").values()]).reshape(-1, len(form.rig.names), 4, 4)
    bone, weight = form.bone.astype(int), form.weight / form.weight.sum(1, keepdims=True)
    at, lift = np.column_stack([form.x, np.ones(len(form.x))]), x - on @ form.x
    way = 2 * still
    for J in turns:
        way += strain(on @ np.einsum("nk,nkji,nj->ni", weight, J[bone], at)[:, :3] + lift)[0] / len(turns)
    way /= np.linalg.norm(way, axis=1, keepdims=True).clip(1e-6)
    much = np.where(woven, (still * way).sum(1).clip(0, MOST["still"]) / MOST["still"], -np.clip(size - 1, 0, MOST["taut"]) / MOST["taut"])
    return np.rint(127 + 127 * np.column_stack([way, much, np.where(woven, 1.0, 0.3)])).astype("<u1")


def sew(form: Form, style: Style, worn: np.ndarray, spacing: float = SPACING, flesh: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], Cut, dict]:
    """`flesh`: what hold.flesh says of this body. With it the file also says how much of the flesh's swing the garment takes away."""
    ground = form.x if style.surface is None else style.surface
    pieces, inside = mark(style.fine or form, style, worn)
    if style.fine:
        inside, ground = inside[: len(form.x)], ground[: len(form.x)]
        for p in pieces:
            p.patch.P = (p.patch.P @ style.fine.up).tocsr()
    cut = cut_out(pieces, style, ground)
    d = mesh.picture(mesh.lay_out(cut, spacing))
    uv, panel, stuff = d["uv"].astype(float), d["part"].astype(int), fabrics()
    thick = np.array([style.layers.get(p.name, 1) for p in pieces], float)
    # The two sides of a seam are one place: halfway between where each of its pieces has it.
    one = np.unique(np.column_stack([d["mix"], d["share"]]), axis=0, return_inverse=True)[1].ravel()
    n = int(one.max()) + 1
    mean = csr_matrix((1 / np.bincount(one)[one], (one, np.arange(len(one)))), (n, len(one)))
    T = one[d["index"].astype(np.int64)]
    on = straighten(d["index"].astype(np.int64), T, n, style.even) @ (mean @ place(pieces, style, uv, panel))
    skin, out = on @ ground, unit(on @ form.n)

    # Elastic presses the skin under it by its pull over the body's roundness there, and a hem of the fabric, which has a thin one sewn in, by a third of that.
    pulls = np.array([stuff[p.fabric]["across"] * (style.stretch[p.fabric][0] - 1) if p.girth else 0.0 for p in pieces])
    single, pulls = pulls.max(), pulls * thick
    pull = max(1e-9, pulls.max())
    trim = mean @ (pulls / pull)[panel]
    hem = np.full(n, 1.0)
    np.minimum.at(hem, one, np.where(d["lines"][:, 2] > 1.5, 1.0, d["lines"][:, 2]))
    girth = np.array([p.girth if p.girth > 1e-3 else np.pi * np.ptp((p.patch.P @ form.x)[:, 0]) for p in pieces])  # front and back piece each go half way round
    press = pull * 2 * np.pi / (mean @ girth[panel]) * np.maximum(trim, 0.33 * single / pull * np.exp(-((hem / 0.006) ** 2)))
    dent = np.minimum(DEEPEST, press * (on @ form.softness(0.03)))

    lip = stuff[style.lip or style.main]["lip"]
    room = mean @ np.array([style.room.get(p.fabric, 0.0) for p in pieces])[panel]
    edge = np.exp(-((hem / 0.007) ** 2))
    x = skin + out * (room * (1 - edge) + lip * edge - dent)[:, None]
    m = np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    N = np.zeros_like(x)
    for k in range(3):
        np.add.at(N, T[:, k], m)
    N = unit(N)

    # An open edge is rolled over on to the skin.
    rim, ends = d["lip"].astype(np.int64), d["lipEnds"].astype(np.int64).reshape(-1, 2)
    way = np.zeros_like(x)
    step = x[one[rim[ends[:, 1]]]] - x[one[rim[ends[:, 0]]]]
    for k in (0, 1):
        np.add.at(way, one[rim[ends[:, k]]], step)
    off = unit(np.cross(way, N))[one[rim]]
    up, base = N[one[rim]], x[one[rim]]
    at, face, from_, index = [x[one]], [N[one]], [np.arange(len(one))], [d["index"].astype(np.int64)]
    before = rim
    for turn in ROLL:
        round_ = up * np.cos(turn) + off * np.sin(turn)
        now = sum(len(a) for a in at) + np.arange(len(rim))
        at.append(base + 0.5 * lip * (round_ - up))
        face.append(round_)
        from_.append(rim)
        a, b, c, e = before[ends[:, 0]], before[ends[:, 1]], now[ends[:, 0]], now[ends[:, 1]]
        index += [np.column_stack([c, e, b]), np.column_stack([c, b, a])]
        before = now
    at, face, from_, index = np.concatenate(at), np.concatenate(face), np.concatenate(from_), np.concatenate(index)

    # The soft body moves the model's own points, and every other point of the drawn body lies amid up to four of them. Without it the bones do.
    amid = form.top["amid"]
    r, c = np.nonzero(amid >= 0)
    model = (on @ csr_matrix((1 / (amid >= 0).sum(1)[r], (r, amid[r, c])), (len(amid), int(form.top["base_quads"].max()) + 1))).tocsr()
    hang, hold = most(model)
    over, felt = most(carried(form, model), 8)
    k = np.repeat(np.arange(len(form.x)), form.bone.shape[1])
    bone, weight = most((on @ csr_matrix(((form.weight / form.weight.sum(1, keepdims=True)).ravel(), (k, form.bone.ravel())), (len(form.x), len(form.rig.names)))).tocsr())

    # Under it the skin steps back, and where elastic presses it has the same dent as the cloth, which runs out over a centimetre beside the hem. What is pushed in comes out a little further on.
    near, j = cKDTree(skin).query(form.x, distance_upper_bound=0.045)
    ok = np.isfinite(near)
    push = np.zeros(len(form.x))
    beyond = np.maximum(0, -inside[ok])
    push[ok] = dent[j[ok]] * (np.exp(-((beyond / 0.009) ** 2)) - 0.22 * np.exp(-(((beyond - 0.022) / 0.009) ** 2)) * (beyond > 0))
    sink = ease(*INTO, inside) * SINK + push

    lo, hi = at.min(0), at.max(0)
    whole = lambda v, a, b: np.rint((v - a) / (b - a) * 65535).clip(0, 65535).astype("<u2")
    lines, own = d["lines"][from_].astype(float), one[from_]
    for k in range(len(pieces)):  # a strap is a turned tube, two layers thick right across, with no raw edge inside to show
        q = (d["part"][from_] == k) & (lines[:, 2] < 1.5)
        if q.any() and lines[q, 2].max() < 1.6 * style.hem:
            lines[q, 2] = np.minimum(lines[q, 2], style.hem - 0.0008)
    arrays = {
        "place": whole(at, lo, hi), "way": whole(face, -1, 1), "up": whole(N[own], -1, 1), "hang": hang[own].astype("<u2"), "hold": whole(hold[own], 0, 1), "hang2": over[own, :4].astype("<u2"), "hold2": whole(felt[own, :4], 0, 1), "hang3": over[own, 4:].astype("<u2"), "hold3": whole(felt[own, 4:], 0, 1), "bone": bone[own].astype("<u1"), "weight": whole(weight[own], 0, 1),
        "piece": whole(uv[from_], -1, 1), "part": d["part"][from_], "seams": whole(lines, 0, 2.1), "faces": index.astype("<u2"), "sink": np.rint((sink[form.top["src"]] + 0.001) * 5e4).clip(0, 255).astype("<u1"),
        # How near each vertex of the body is to a hem, for its shade: 255 is 30 mm under the cloth, 0 is 50 mm outside it or more. HEM in play.js
        "beside": np.rint((0.05 + inside[form.top["src"]]) / 0.08 * 255).clip(0, 255).astype("<u1"),
    }
    threads = np.array([not stuff[p.fabric]["tight"] for p in pieces])
    arrays["slack"] = slack(form, on, x, d["index"].astype(np.int64), one, uv, threads[panel])[from_]
    if flesh is not None:
        F, face = d["index"].astype(np.int64), panel[d["index"].astype(np.int64)[:, 0]]
        wide = np.array([style.stretch[p.fabric] for p in pieces]) - 1  # round the body, and up it
        firm = np.array([[stuff[p.fabric][k] for k in ("along", "across", "bias")] for p in pieces], float) * thick[:, None]
        taut = (firm[:, :2] * wide[:, ::-1]).clip(0)  # a lining is cut to the body's own size and pulls only when something moves
        firm += [[stuff[style.lining[p.name]][k] if p.name in style.lining else 0.0 for k in ("along", "across", "bias")] for p in pieces]
        firm *= np.where(wide.max(1) > 0.02, 1.0, 0.5)[:, None]  # cloth that is not stretched pulls only on the side a point moves away from
        cloth = net(x, F, uv, one, firm[face], taut[face])
        only = loose(T, N, x) if wide.max() <= 0.02 else None  # nothing in it is worn stretched
        arrays["support"] = np.rint(255 * share(flesh, form.top["base_quads"], model, cloth, only)).astype("<u1")
    if style.alone:
        arrays["first"] = form.top["first"].astype("<u4")
    if len(at) > 65535:
        raise ValueError("too many points for this file")
    f1, f2 = x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]
    flat_ = uv[d["index"].astype(np.int64)]
    e1, e2 = flat_[:, 1] - flat_[:, 0], flat_[:, 2] - flat_[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    some = np.where(det > 1e-10, det, np.nan)
    round_, high = np.linalg.norm(f1 * e2[:, 1:] - f2 * e1[:, 1:], axis=1) / some, np.linalg.norm(f2 * e1[:, :1] - f1 * e2[:, :1], axis=1) / some
    area = 0.5 * det
    weigh = (thick * [stuff[p.fabric]["weight"] for p in pieces] + [stuff[style.lining[p.name]]["weight"] if p.name in style.lining else 0.0 for p in pieces])[panel[d["index"][:, 0]]]
    spread = lambda v: np.nanpercentile(v, [2, 50, 98]).round(2).tolist()
    level, middle = form.x[:, 1], form.m["waist_y"]  # the underwear this has to cover
    owed = (built_in(form) > 0) & (level < (bodice(form) if style.bares else np.inf)) & ((level > middle) & ("top" in style.parts) | (level < middle) & ("bottom" in style.parts))
    return arrays, cut, {
        "style": style.title, "points": len(at), "triangles": len(index), "grams": round(1000 * float((area * weigh).sum())), "lo": lo.round(6).tolist(), "hi": hi.round(6).tolist(),
        "hems_outside_built_in_mm": round(1000 * float(inside[owed].min()), 1), "bares": style.bares, "over": style.over, "stretch_round": spread(round_), "stretch_up": spread(high),
        "elastic_kpa": round(float(press.max() / 1000), 2), "dent_mm": round(1000 * float(np.median(dent[trim > 0.5])), 1) if pull > 1e-6 else 0, "hem_mm": [1000 * style.hem],
        "pieces": {k: {e.name: round(e.length) for e in q.edges} for k, q in cut.panels.items()},
    }


def write(form: Form, style: Style, made: tuple, out: Path, name: str, sculpt: str | None) -> dict:
    arrays, cut, report = made
    kinds = fabrics()
    info, file = pack.squeeze(arrays, {"character": name, "sha256": sculpt, "vertices": len(form.top["src"]), "joints": len(form.rig.names), "title": cut.title,
                                       "parts": [{"name": k, "fabric": p.fabric} for k, p in cut.panels.items()], "fabrics": {k: kinds[k] for k in style.stretch}, **report})
    out.mkdir(parents=True, exist_ok=True)
    pack.written(out / f"{style.name}.bin", file)
    pack.written(out / f"{style.name}.json", json.dumps(info, allow_nan=False).encode())
    pack.written(out / f"{style.name}.svg", cut.drawing().encode())
    return info
