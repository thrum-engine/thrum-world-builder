"""Seat the eyeballs against the lids, make blinks close, and add the wet parts of the eye.

Everything is found from the lid edges of the shared body model, so nothing here is tuned to one face.
Coordinates are the resting body's: Y up, Z forward, metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..eye_locks import extract_ordered_eyelid_rim
from .model import Skin

GAP = 0.00015  # skin to eyeball where a lid rests on it
SHUT = 0.0004  # the same while a lid is moving, enough that the flat triangles between points clear the cornea too


@dataclass
class Eye:
    side: str
    upper: np.ndarray  # lid edge vertices of the resting model, inner corner to outer corner
    lower: np.ndarray
    centre: np.ndarray
    radius: float
    old: np.ndarray  # the model's own eyeball, before seating
    old_radius: float
    dome: np.ndarray | None = None  # seated cornea points; lids must clear these too

    def height(self, p: np.ndarray) -> np.ndarray:
        """Distance from the centre to the eye's own surface in the direction of each point."""
        if self.dome is None:
            return np.full(p.shape[:-1] + (1,), self.radius)
        d = (p - self.centre).reshape(-1, 3)
        u = d / np.maximum(1e-9, np.linalg.norm(d, axis=1, keepdims=True))
        q = self.dome - self.centre
        r = np.linalg.norm(q, axis=1)
        _, k = cKDTree(q / r[:, None]).query(u, k=4)
        far = np.linalg.norm(u[:, None] - (q / r[:, None])[k], axis=2)
        w = 1.0 / np.maximum(1e-6, far)
        h = np.where(far.min(1) < 0.06, (w * r[k]).sum(1) / w.sum(1), self.radius)
        return np.maximum(self.radius, h).reshape(p.shape[:-1] + (1,))

    def place(self, p: np.ndarray) -> np.ndarray:
        """Move eyeball or cornea points from where the model has them to where they are seated."""
        return self.centre + (p - self.old) * (self.radius / self.old_radius)

    def lift(self, p: np.ndarray, gap: float) -> np.ndarray:
        """The same points, pushed straight out wherever they are nearer the eyeball than `gap`."""
        d = p - self.centre
        r = np.linalg.norm(d, axis=-1, keepdims=True)
        return self.centre + d * np.maximum(1.0, (self.height(p) + gap) / np.maximum(r, 1e-9))


def sphere(p: np.ndarray) -> tuple[np.ndarray, float]:
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p**2).sum(1), rcond=None)[0]
    return s[:3], float(np.sqrt(s[3] + s[:3] @ s[:3]))


def lid_edges(skin: Skin, x: np.ndarray, centre: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    z_up = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1)
    loop = extract_ordered_eyelid_rim(z_up(x), skin.quads, skin.groups, z_up(centre), side=side)
    across = abs(x[loop, 0])
    a, b = sorted((int(across.argmin()), int(across.argmax())))
    one, two = loop[a : b + 1], np.r_[loop[b:], loop[: a + 1]]
    arcs = [k if abs(x[k[0], 0]) < abs(x[k[-1], 0]) else k[::-1] for k in (one, two)]
    arcs.sort(key=lambda k: -x[k, 1].mean())
    return arcs[0], arcs[1]


def seat_pair(skin: Skin, x: np.ndarray, pieces: dict) -> list[Eye]:
    """Both eyes, one size."""
    part = lambda kind, s: pieces[kind + s.title()].vertices
    fit = lambda s, size=None: seat(skin, x, part("Eye", s), s, size, part("Cornea", s))
    size = float(np.mean([e.radius / e.old_radius for e in map(fit, ("left", "right"))]))
    return [fit(s, size) for s in ("left", "right")]


def seat(skin: Skin, x: np.ndarray, eyeball: np.ndarray, side: str, size: float | None = None, cornea: np.ndarray | None = None) -> Eye:
    """Slide and slightly resize the eyeball until the lid edges rest on it. The corners are left out: they stand clear in life."""
    old, r0 = sphere(eyeball)
    up, low = lid_edges(skin, x, old, side)
    mid = lambda k: k[max(1, len(k) // 5) : -max(1, len(k) // 6)]
    p = x[np.r_[mid(up), mid(low)]]

    def trial(q):
        e = Eye(side, up, low, old + q[:3] * 1e-3, r0 * q[3], old, r0)
        if cornea is not None:
            c = e.place(cornea)
            c = c[np.linalg.norm(c - e.centre, axis=1) > e.radius * 1.001]
            e.dome = c if len(c) > 8 else None
        return e

    def miss(q):
        q = q if size is None else np.r_[q[:3], size]
        e = trial(q)
        d = (np.linalg.norm(p - e.centre, axis=1) - e.height(p)[:, 0] - GAP) * 1e3
        return np.r_[d, 0.08 * q[:3], 6.0 * (q[3] - 1.0)]

    q = least_squares(miss, [0, 0, 0, 1.0], loss="soft_l1", f_scale=0.5, bounds=([-6, -6, -6, 0.82], [6, 6, 6, 1.05])).x
    if size is not None:
        q[3] = size
    return trial(q)


class Spread:
    """Carry a movement of the lid edges smoothly into the skin around them, dying out at the rim of the eye region."""

    def __init__(self, skin: Skin, x: np.ndarray, held: np.ndarray, reach: float = 0.017) -> None:
        a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
        n = len(x)
        w = 1.0 / np.maximum(2e-4, np.linalg.norm(x[a] - x[b], axis=1))
        A = sparse.csr_matrix((w, (a, b)), shape=(n, n))
        A = A + A.T
        self.held = np.unique(held)
        d = np.linalg.norm(x[:, None] - x[self.held][None, ::4], axis=2).min(1)
        near = np.zeros(n, bool)
        near[(d < reach)] = True
        near[self.held] = False
        self.free, self.n = np.flatnonzero(near), n
        self.shown = self.free[~skin.cavity[self.free]]  # leaves out the hidden inner wall of the lid
        L = (sparse.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        M = (L @ sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ L).tocsr()  # bends smoothly, unlike plain diffusion
        self.solve, self.to_held = splu(M[self.free][:, self.free].tocsc()), M[self.free][:, self.held]

    def __call__(self, move: np.ndarray) -> np.ndarray:
        """`move` holds the wanted shift at every held vertex, in a full-size array."""
        out = np.zeros((self.n, 3))
        out[self.held] = move[self.held]
        rhs = -(self.to_held @ move[self.held])
        out[self.free] = np.stack([self.solve.solve(rhs[:, k]) for k in range(3)], 1)
        return out


def along(p: np.ndarray) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return s / s[-1]


def at(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    s = along(p)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def rest_on(eye: Eye, x: np.ndarray, spread: Spread) -> np.ndarray:
    """Shift of the skin that brings the lid edges onto the seated eyeball, easing off towards the two corners."""
    move = np.zeros_like(x)
    for k in (eye.upper, eye.lower):
        t = along(x[k])
        ease = np.clip(np.minimum(t / 0.22, (1 - t) / 0.12), 0, 1)
        d = x[k] - eye.centre
        r = np.linalg.norm(d, axis=1)
        gap = r - eye.height(x[k])[:, 0] - GAP
        move[k] = -d / r[:, None] * (np.where(gap > 0, gap * ease, gap))[:, None]
    move = spread(move)
    f = spread.shown
    y = x[f] + move[f]
    front = f[(y[:, 2] > eye.centre[2] + 0.2 * eye.radius) & (np.linalg.norm(y - eye.centre, axis=1) > eye.radius)]
    move[front] = eye.lift(x[front] + move[front], GAP) - x[front]
    return move


def blink(eye: Eye, x: np.ndarray, delta: np.ndarray, spread: Spread) -> tuple[np.ndarray, np.ndarray]:
    """A blink that closes. Returns the shut offset and a second offset that lifts the lid over the eyeball half way."""
    shut = x + delta
    up, low = shut[eye.upper], shut[eye.lower]
    t = along(x[eye.upper])
    # The lids meet a quarter of the way up from the lower one, on the eyeball.
    line = lambda s: 0.25 * at(up, s) + 0.75 * at(low, s)
    move = np.zeros_like(x)
    seam = eye.lift(line(t), SHUT)
    down = eye.lift(line(along(x[eye.lower])), SHUT)
    move[eye.lower] = down - low
    move[eye.upper] = seam - up
    corner = [eye.upper[0], eye.upper[-1]]
    move[corner] = 0
    out = delta + spread(move)
    skin_side = np.r_[spread.held, spread.free]
    clear = lambda y: eye.lift(y, SHUT)
    front = skin_side[(x[skin_side, 2] > eye.centre[2] + 0.2 * eye.radius) & (np.linalg.norm(x[skin_side] - eye.centre, axis=1) > eye.radius)]
    out[front] = clear(x[front] + out[front]) - x[front]
    half = np.zeros_like(x)
    for _ in range(3):
        for w in np.linspace(0.15, 0.85, 8):
            k = 4 * w * (1 - w)
            m = x[front] + w * out[front] + k * half[front]
            half[front] += (clear(m) - m) / k
    return out, half


def finer(edge: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """The same lid edge on the once-refined mesh, where every old edge has gained a middle vertex."""
    a, b = quads.ravel(), np.roll(quads, -1, 1).ravel()
    out = [edge[0]]
    for p, q in zip(edge[:-1], edge[1:]):
        near = lambda v: np.r_[b[a == v], a[b == v]]
        out += [int(np.intersect1d(near(p), near(q))[0]), q]
    return np.array(out)


def ribbon(eye: Eye, x: np.ndarray, *, count: int = 72, rows: int = 5, height: float = 0.00032) -> np.ndarray:
    """The tear line: a hollow curve of water between each lid edge and the eyeball."""
    t = np.linspace(0.04, 0.985, count)
    rows_ = np.linspace(0, 1, rows)
    out = []
    edges = [at(x[k], t) for k in (eye.lower, eye.upper)]
    for own, other, tall in ((edges[0], edges[1], 1.0), (edges[1], edges[0], 0.6)):
        h = tall * height * (0.45 + 0.55 * np.sin(np.pi * t))
        way = other - own
        room = np.linalg.norm(way, axis=1)
        way = way / np.maximum(1e-9, room)[:, None]
        h = np.minimum(h, 0.45 * room)
        out_ = own - eye.centre
        out_ /= np.linalg.norm(out_, axis=1, keepdims=True)
        on = lambda p, gap: eye.centre + (p - eye.centre) / np.linalg.norm(p - eye.centre, axis=1, keepdims=True) * (eye.height(p) + gap)
        foot, bend, top = on(own + way * h[:, None] * 1.2, 1.2e-5), on(own + way * h[:, None] * 0.12, 4e-5), own + out_ * h[:, None] * 0.35
        out += [np.stack([(1 - v) ** 2 * foot + 2 * v * (1 - v) * bend + v * v * top for v in rows_], 1)]
    return np.concatenate(out).reshape(-1, 3)


def ribbon_quads(count: int = 72, rows: int = 5) -> np.ndarray:
    q = np.array([[i * rows + j, (i + 1) * rows + j, (i + 1) * rows + j + 1, i * rows + j + 1] for i in range(count - 1) for j in range(rows - 1)])
    return np.vstack([q, q[:, ::-1] + count * rows])


def corner(eye: Eye, x: np.ndarray, *, nu: int = 20, nv: int = 16) -> np.ndarray:
    """The pink mound and its thin fold in the inner corner of the eye."""
    a, b = at(x[eye.upper], np.array([0.0, 0.13, 0.26])), at(x[eye.lower], np.array([0.0, 0.13, 0.26]))
    tip, deep = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
    U = deep - tip
    long = np.linalg.norm(U)
    U = U / long
    F = tip - eye.centre
    F = F - U * (F @ U)
    F /= np.linalg.norm(F)
    V = np.cross(F, U)
    wide = np.linalg.norm(a[1] - b[1])
    u, v = np.meshgrid(np.linspace(-0.15, 1.15, nu), np.linspace(-0.85, 0.85, nv), indexing="ij")
    p = tip + (u[..., None] * long) * U + (v[..., None] * wide * (0.45 + 0.75 * np.clip(u, 0, 1))[..., None]) * V
    lump = np.exp(-(((u - 0.36) / 0.24) ** 2 + (v / 0.5) ** 2) ** 1.3)
    fold = np.exp(-(((u - 0.80 - 0.10 * v**2) / 0.09) ** 2)) * np.clip(1.2 - abs(v), 0, 1)
    d = p - eye.centre
    r = np.linalg.norm(d, axis=-1)
    floor = eye.radius + 0.00002
    # A bed that joins the lid edges at the tip to the eyeball further in, sinking under the eyeball where it ends.
    bed = floor + np.clip(r - floor - 0.0010, -0.0002, None) * np.clip(1 - u, 0, 1) - 0.0009 * np.clip((u - 0.93) / 0.2, 0, 1)
    top = bed + 0.00065 * lump + 0.00018 * fold
    return (eye.centre + d / r[..., None] * top[..., None]).reshape(-1, 3)


def corner_quads(nu: int = 20, nv: int = 16) -> np.ndarray:
    return np.array([[i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1] for i in range(nu - 1) for j in range(nv - 1)])


def meet_lids(skin: Skin, st, x: np.ndarray, marks, view, k: int = 0, *, most: float = 0.0015) -> np.ndarray:
    """Shift that lays the lid edges on the lines one photograph shows, by the face points that lie along them.

    A lid's edge is thinner than the normal maps can show, so the fit alone leaves an open eye a little too closed.
    """
    from .fit import _freeze, camera, through_lens
    from .surface import frames

    full = np.zeros(len(skin.adapter.identity_names))
    full[skin.identity] = st.beta.numpy()
    pieces = skin.adapter.split_parts(full)
    M, t = frames(skin, st, k)
    cam = r, u, _, ppm, cx, cy = _freeze(camera(st, view, k))
    y = through_lens(np.einsum("nij,nj->ni", M, x) + t, cam, view, float(st.lens))
    ids, v0 = np.asarray(marks[0]), skin.v0.numpy()
    off = (np.asarray(marks[1]) * [view.width, view.height] - np.stack([cx + ppm * (y[ids] @ r), cy - ppm * (y[ids] @ u)], 1)) / ppm
    off = np.einsum("nij,nj->ni", np.linalg.inv(M[ids]), off[:, :1] * r - off[:, 1:] * u)
    move, held = np.zeros_like(x), []
    for side in ("left", "right"):
        for edge in lid_edges(skin, x, sphere(pieces["Eye" + side.title()].vertices)[0], side):
            far, spot = cKDTree(v0[edge]).query(v0[ids])
            on = far < 0.0025
            if on.sum() < 4:
                continue
            s = along(x[edge])
            fit = np.polynomial.polynomial.polyfit(s[spot[on]], off[on], 2)
            want = np.polynomial.polynomial.polyval(s, fit).T * np.clip(np.minimum(s, 1 - s) / 0.15, 0, 1)[:, None]
            move[edge] = want * np.minimum(1.0, most / np.maximum(1e-9, np.linalg.norm(want, axis=1)))[:, None]
            held.append(edge)
    return Spread(skin, x, np.concatenate(held), reach=0.009)(move) if held else move


def close_lips(skin: Skin, x: np.ndarray, *, overlap: float = 0.0004, most: float = 0.004) -> np.ndarray:
    """Shift that brings slightly parted lips together. Lips further apart than `most` are taken as an open mouth and left alone.

    The photographs show a dark line where closed lips meet, which gives the fit nothing to hold the two edges with.
    """
    g = {k: np.asarray(v) > 0.5 for k, v in skin.groups.items() if k in ("skin_exterior", "upper_lip", "lower_lip")}
    q = skin.quads[g["skin_exterior"][skin.quads].all(1)]
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    _, first, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    edge = np.unique(e[first[count == 1]])
    up, low = (edge[g[k][edge]] for k in ("upper_lip", "lower_lip"))
    up, low = up[np.argsort(x[up, 0])], low[np.argsort(x[low, 0])]
    move = np.zeros_like(x)
    across = lambda a, b: np.stack([np.interp(x[a, 0], x[b, 0], x[b, k]) for k in (1, 2)], 1)
    for own, other, sign in ((up, low, -1.0), (low, up, 1.0)):
        far = across(own, other)
        apart = -sign * (x[own, 1] - far[:, 0])
        if np.median(apart) > most:
            return move
        near = np.where(apart > -overlap, 1.0, 0.0)
        move[own, 1] = near * ((far[:, 0] - x[own, 1]) / 2 + sign * overlap / 2)
        move[own, 2] = near * (far[:, 1] - x[own, 2]) / 2
    return Spread(skin, x, np.r_[up, low], reach=0.009)(move)


def report(eye: Eye, x: np.ndarray, delta: np.ndarray, half: np.ndarray, spread: Spread) -> dict:
    """What a viewer would notice: gaps between lid and eyeball, an eye that does not shut, a lid that cuts into the eyeball."""
    gap = lambda y, k: (np.linalg.norm(y[k] - eye.centre, axis=1) - eye.height(y[k])[:, 0]) * 1e3
    inner = lambda k: k[len(k) // 5 : -max(1, len(k) // 8)]
    lids = np.r_[inner(eye.upper), inner(eye.lower)]
    s = np.linspace(0.1, 0.9, 30)
    shut = x + delta
    f = spread.shown
    front = f[(x[f, 2] > eye.centre[2] + 0.3 * eye.radius) & (np.linalg.norm(x[f] - eye.centre, axis=1) > eye.radius)]
    dip = min(float(gap(x + w * delta + 4 * w * (1 - w) * half, np.r_[front, lids]).min()) for w in np.linspace(0, 1, 9))
    return {"radius_mm": round(eye.radius * 1e3, 2), "moved_mm": round(float(np.linalg.norm(eye.centre - eye.old)) * 1e3, 2), "lid_gap_mm": [round(float(v), 2) for v in np.percentile(gap(x, lids), [50, 100])],
            "shut_opening_mm": round(float(np.linalg.norm(at(shut[eye.upper], s) - at(shut[eye.lower], s), axis=1).max()) * 1e3, 2), "deepest_lid_in_eye_mm": round(-min(0.0, dip), 2), "arc_mm": round(float(np.linalg.norm(half, axis=1).max()) * 1e3, 2)}
