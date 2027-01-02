"""Combing: which way hair goes from every root to the line of the cut.

Where each strand of a drawn picture runs makes no sense when one looks closely, so that is not followed. Her hair is combed as one does it in the morning, in a few broad strokes: apart a little beside
the middle, off the face, down over both sides, and behind the crown straight down. Then it is laid out as a flow that is neither made nor lost on its way: as much hair passes a place as grows above it, it
runs most easily the way of the comb, mostly in a layer under the outside that the pictures show, and it leaves at the line of the cut. So it goes round a shoulder by itself and fills the shape.

Used by hair_groom.py. Lengths in mm from the middle of her head (hair_outline.py).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .hair_outline import HI, LO, V, cells, ease, unit

CELL = 4.0  # mm: of the flow
THICK = 30.0  # mm: as deep as hair that hangs clear of the head is at most
FOLLOW = 0.85, 0.985  # how much easier it runs along than across the way of the comb: where it hangs, and over the scalp
LAYER = (-60, 40), (18.0, 8.0)  # mm: the layer most of it runs in, from the level of the jaw up to the crown
BENEATH = 0.06  # how easily it runs under that layer
EAR = 7.5  # mm: half as wide as a gap at the head that hair does not run through
FADES = 60.0  # mm
LOW = 4.5, 0.27  # mm hair stands off the scalp where it goes apart, and how much higher with every mm it has come over the scalp
ENDS = 45.0, 110.0  # mm: hair ends where it hangs no higher than that above the lowest within that distance; what rests on a shoulder goes on round it


def taken(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """A field of the cells read at these points."""
    q = ((x - LO) / V - 0.5).reshape(-1, 3).T
    read = lambda b: ndimage.map_coordinates(b, q, order=1, mode="nearest").reshape(x.shape[:-1])
    return read(a) if a.ndim == 3 else np.stack([read(a[..., k]) for k in range(a.shape[-1])], -1)


def skin_of(x: np.ndarray, quads: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points all over her skin near her hair, and which way is out."""
    c = x[quads]
    c = (c[(np.abs(c.mean(1) - middle) < [0.30, 0.42, 0.30]).all(1)] - middle) * 1000
    n = unit(np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]))
    u, w = (a.ravel()[None, :, None] for a in np.meshgrid((np.arange(3) + 0.5) / 3, (np.arange(3) + 0.5) / 3))
    p = ((1 - u) * (1 - w) * c[:, None, 0] + u * (1 - w) * c[:, None, 1] + u * w * c[:, None, 2] + (1 - u) * w * c[:, None, 3]).reshape(-1, 3)
    n = np.repeat(n, 9, 0)
    head = p[:, 1] > 0
    return p, n * np.sign(np.median((n * unit(p - [0, 0, -10]))[head].sum(1)))


def from_skin(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """How far each cell is from it, negative inside."""
    X = cells()
    far, j = cKDTree(p).query(X.reshape(-1, 3), workers=6, distance_upper_bound=90)
    ok = np.isfinite(far)
    j = np.where(ok, j, 0)
    within = ((X.reshape(-1, 3) - p[j]) * n[j]).sum(1) < 0
    B = np.where(ok, far * np.where(within, -1, 1), 90).reshape(X.shape[:3])
    # An ear is a thin leaf. Hair goes over it or hangs behind it, and not through: the gap between it and the head counts as head.
    r = int(EAR / V)
    ball = (np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3)) ** 2).sum(0) <= r * r + 1
    solid = ndimage.binary_closing(np.pad(B < V / 2, r), ball)[r:-r, r:-r, r:-r] & (X[..., 1] > -75) | (B < V / 2)  # as thick as it has to be to be found in cells
    closed = (ndimage.distance_transform_edt(~solid) - ndimage.distance_transform_edt(solid)) * V
    return np.minimum(B, closed + V).astype(np.float32)


def combed(X: np.ndarray, n: np.ndarray, comb: dict) -> np.ndarray:
    """The strokes of the comb at these points, along the outside of the hair (`n` is the way out of it).

    parting   how far the line it is combed apart at lies to her left of the middle at her forehead, mm; `waver` how unevenly the comb was led
    leans     how much further to her left that line is where it ends
    crown     where nothing is left of it, mm before the middle of the head. From FADES mm before that on, hair is combed less and less apart and more and more back, so it lies over the top of her head as high as beside it
    away      how firmly it is combed off the face; below 0 it falls over her temples instead"""
    x, y, z = (X[..., k] for k in range(3))
    line = comb["parting"] + comb["leans"] * np.clip((70 - z) / (70 - comb["crown"]), 0, 1) + comb["waver"] * (np.sin(z / 7.3 + 1.0) + 0.5 * np.sin(z / 3.1))
    top, front = ease(25, 65, y), ease(15, 55, z)
    side = np.sign(x - line) * (1 - ease(comb["crown"] + FADES, comb["crown"], z))
    behind = top * ease(comb["crown"] + FADES, comb["crown"], z) + (1 - top) * ease(0, -40, z)
    # Up on her head no hair slides down towards her forehead, and where the head faces forwards, back means up and over. Beside her neck it hangs, and no comb takes it behind her shoulders.
    down = (1 - 0.92 * front * ease(-10, 30, y))[..., None] * (n * n[..., 1:2] - np.array([0.0, 1, 0]))  # down the forehead would be into the face
    down *= (1 - top * np.clip(2.5 * n[..., 2], 0, 1))[..., None]
    back = ((0.2 + comb["away"] * front) * ease(-70, 0, y) + behind) * (1 + top * (1 / np.sqrt(np.maximum(1 - np.maximum(n[..., 2], 0) ** 2, 0.06)) - 1))
    t = np.stack([side, np.zeros_like(back), -back], -1)
    return unit(t - n * (t * n).sum(-1, keepdims=True) + down).astype(np.float32)


def fields(made: dict, B: np.ndarray, scalp: np.ndarray, comb: dict) -> dict:
    """S how deep under the outside, B how far from skin, C from the scalp, n the way out, T the way of the comb."""
    S, X = made["S"], cells()
    C = np.minimum(cKDTree(scalp).query(X.reshape(-1, 3), workers=6, distance_upper_bound=200)[0], 200).reshape(S.shape).astype(np.float32)
    n = -unit(np.stack([ndimage.gaussian_filter(g, 1.5) for g in np.gradient(S)], -1))
    # Close to her scalp it is out of the scalp: the outside of her hair ends at the hairline, faces down there, and would lead hair onto her forehead.
    near = ease(45, 15, C)[..., None]
    n = unit((1 - near) * n + near * unit(np.stack([ndimage.gaussian_filter(g, 1.5) for g in np.gradient(np.clip(B, -30, 60))], -1)))
    return {"S": S, "B": B, "C": C, "T": combed(X, n, comb), "n": n.astype(np.float32)}


def come(f: dict, p: np.ndarray, n: np.ndarray, most: float = 260.0, step: float = 3.0) -> np.ndarray:
    """How far up from each place of the scalp the hair comes from that is brushed over it, in mm. At the hairline, and where hair goes apart, none does, and only what grows there hides the scalp."""
    tree, x, m = cKDTree(p), p.copy(), n.copy()
    far, go, before = np.zeros(len(p)), np.ones(len(p), bool), None
    for _ in range(int(most / step)):
        v = -taken(f["T"], x + m * 3)
        v = unit(v - m * (v * m).sum(1, keepdims=True))
        y = x + step * v
        d, j = tree.query(y)
        go &= (d < 6) & (True if before is None else (v * before).sum(1) > -0.1)
        far[go] += step
        x = np.where(go[:, None], y - n[j] * ((y - p[j]) * n[j]).sum(1, keepdims=True), x)
        m, before = np.where(go[:, None], n[j], m), v
        if not go.any():
            break
    return np.median(far[tree.query(p, min(40, len(p)))[1]], 1)


def cube() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Its corners, what each pair of them and of directions gives for the flow through it, and the slope in its middle."""
    c = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)

    def slope(p) -> np.ndarray:
        w, s = np.where(c > 0, p, 1 - np.asarray(p)), np.where(c > 0, 1.0, -1.0)
        return np.stack([s[:, 0] * w[:, 1] * w[:, 2], w[:, 0] * s[:, 1] * w[:, 2], w[:, 0] * w[:, 1] * s[:, 2]], 1)

    at = 0.5 - 0.5 / 3**0.5, 0.5 + 0.5 / 3**0.5
    both = sum(np.einsum("ai,bj->abij", slope(q), slope(q)) / 8 for q in [(x, y, z) for x in at for y in at for z in at])
    return c.astype(int), both, slope((0.5, 0.5, 0.5))


def brushed(f: dict, roots: np.ndarray, came: np.ndarray, say=print) -> dict:
    """The fields with the `way` hair goes at each cell, from the roots on, how far each is from the `end`, and the outside lower where hair goes apart. `came` is how far up from each root other hair comes over it."""
    n = np.ceil((HI - LO) / CELL).astype(int)
    X = LO + CELL * (np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1) + 0.5)
    S, B, C = (taken(f[k], X) for k in "SBC")
    # Hair piles up with what comes from further up: where it goes apart it lies low.
    tree = cKDTree(roots)
    far, j = tree.query(X.reshape(-1, 3), 8, distance_upper_bound=60, workers=6)
    ok = np.isfinite(far)
    w = np.where(ok, 1 / (far + 2.0), 0)
    have = (w * came[np.where(ok, j, 0)]).sum(1) / np.maximum(w.sum(1), 1e-9)
    high = np.where(ok.any(1), LOW[0] + LOW[1] * have, 99.0).reshape(S.shape)
    lower = ndimage.gaussian_filter(np.maximum(0, S + B - high) * ease(70, 35, C), 2.0)
    S = S - lower
    # Where it may be: under the outside, off the skin, and no thicker than hair hangs.
    room, rooted = (S > -1.5) & (B > -1.0) & ((S < THICK) | (C < 32)), np.zeros(S.shape, bool)
    at = ((roots - LO) / CELL).astype(int)
    rooted[tuple(at.T)] = True
    room |= ndimage.binary_dilation(rooted) & (B > -4.0)
    low = np.where(room.any(1), np.argmax(room, 1) * CELL + LO[1], 999.0)
    near = ndimage.minimum_filter(low, 2 * int(ENDS[1] / CELL) + 1)
    first, (i, k) = np.zeros(room.shape, bool), np.nonzero(low < 999)
    first[i, np.argmax(room, 1)[i, k], k] = True
    ends = ndimage.binary_dilation(first & (low - near < ENDS[0])[:, None, :], iterations=2) & room
    part, _ = ndimage.label(room)
    room = np.isin(part, np.intersect1d(part[ends & (part > 0)], part[rooted & (part > 0)]))
    ends &= room
    # The flow: one drop from every root, all of them out at the ends.
    T = taken(f["T"], X)
    t = unit(T)[room]
    e = (FOLLOW[0] + (FOLLOW[1] - FOLLOW[0]) * ease(60, 25, C[room]))[:, None, None]
    layer = np.interp(X[room][:, 1], *LAYER)
    easy = (BENEATH + (1 - BENEATH) * ease(1, 0, (S[room] - layer) / (0.9 * layer)))[:, None, None]
    K = ((1 - e) * np.eye(3)[None] + e * t[:, :, None] * t[:, None, :]) * easy
    corner, both, mid = cube()
    idx = np.argwhere(room)
    node = (idx[:, None] + corner[None]) @ np.array([(n[1] + 1) * (n[2] + 1), n[2] + 1, 1])
    used, E = np.unique(node, return_inverse=True)
    E, N = E.reshape(node.shape), len(used)
    A = coo_matrix((np.einsum("eij,abij->eab", K, both).ravel(), (np.repeat(E[:, :, None], 8, 2).ravel(), np.repeat(E[:, None, :], 8, 1).ravel())), shape=(N, N)).tocsr()
    home = np.full(room.shape, -1)
    home[room] = np.arange(len(idx))
    _, inside = ndimage.distance_transform_edt(~room, return_indices=True)
    b, free, x = np.zeros(N), np.ones(N, bool), np.zeros(N)
    np.add.at(b, E[home[tuple(inside[:, at[:, 0], at[:, 1], at[:, 2]])]].ravel(), 1 / 8 / len(roots))
    free[E[home[ends]].ravel()] = False
    A = A[free][:, free]
    x[free], left = cg(A, b[free], rtol=1e-6, maxiter=4000, M=diags(1 / A.diagonal()))
    v = -np.einsum("eij,ej->ei", K, np.einsum("ea,ai->ei", x[E], mid))
    say(f"[brush] room for hair {room.sum() * CELL**3 / 1e6:.1f} l" + (f"; not solved, {left} steps" if left else ""), flush=True)
    F = np.zeros((*room.shape, 3), np.float32)
    F[room] = unit(v)
    soft, much = lambda a: ndimage.gaussian_filter(a, 0.7), ndimage.gaussian_filter(room.astype(np.float32), 0.7)
    F = np.stack([soft(F[..., k]) for k in range(3)], -1) / np.maximum(much, 0.02)[..., None]
    F = np.where(room[..., None], F, F[tuple(inside)])
    q = ((cells() - LO) / CELL - 0.5).reshape(-1, 3).T
    fine = lambda a: ndimage.map_coordinates(a, q, order=1, mode="nearest").reshape(f["S"].shape)
    out, end = unit(np.stack([fine(F[..., k]) for k in range(3)], -1)), fine(ndimage.distance_transform_edt(~ends) * CELL)
    # Over the scalp it goes as it was combed; only how hair rises from its root into the layer it lies in comes from the flow.
    m, T = f["n"], f["T"]
    w = ease(62, 28, f["C"])[..., None]
    way = unit(out * (1 - w) + w * (T + m * np.clip((out * m).sum(-1, keepdims=True), -0.6, 0.9)))
    return {**f, "S": (f["S"] - fine(lower)).astype(np.float32), "way": way.astype(np.float32), "end": end.astype(np.float32)}


class Brushed:
    """All of it at once at any point: S B C, the way 3:6, out of the hair 6:9, out of the skin 9:12, how far from the ends 12."""

    def __init__(self, f: dict) -> None:
        skin = np.clip(f["B"], -30, 60)
        out = unit(np.stack([ndimage.gaussian_filter(skin, 1.0, order=[int(k == a) for a in range(3)]) for k in range(3)], -1))
        self.shape = np.array(f["S"].shape)
        self.a = np.concatenate([f["S"][..., None], f["B"][..., None], np.minimum(f["C"], 120)[..., None], f["way"], f["n"], out, f["end"][..., None]], -1).astype(np.float32).reshape(-1, 13)

    def at(self, x: np.ndarray) -> np.ndarray:
        q = np.clip((x - LO) / V - 0.5, 0, self.shape - 1.001)
        i = q.astype(np.int64)
        f = (q - i).astype(np.float32)
        base, out = (i[:, 0] * self.shape[1] + i[:, 1]) * self.shape[2] + i[:, 2], 0
        for c in np.ndindex(2, 2, 2):
            w = np.prod([f[:, k] if c[k] else 1 - f[:, k] for k in range(3)], axis=0)
            out = out + w[:, None] * self.a[base + (c[0] * self.shape[1] + c[1]) * self.shape[2] + c[2]]
        return out
