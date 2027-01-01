"""Fit teeth, jaw, lips and tongue to one character.

Everything rests on the shared body model: its teeth come with 80 learned shape directions, its landmark detector names
individual teeth in a picture, and its topology is the same for every character. Coordinates are the resting body's:
Y up, Z forward, metres. Teeth are numbered the dentist's way (11 is the upper right central incisor).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial.transform import Rotation

from ...contract import ROOT
from ..sparse_multires import catmull_clark_operator
from .model import Skin

UPPER = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
LOWER = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)


class Dental:
    """Which points of the shared model belong to which tooth, and how the model lets teeth vary."""

    def __init__(self, adapter) -> None:
        g = {k: np.asarray(v) > 0.5 for k, v in adapter.vertex_groups.items() if k in ("upper_teeth_and_gums", "lower_teeth_and_gums", "teeth", "gums", "tongue", "mouth_sock")}
        self.adapter, V, Q = adapter, adapter.template_vertices, adapter.quads
        self.upper, self.lower, self.tongue = (np.flatnonzero(g[k]) for k in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue"))
        self.is_tooth, self.is_gum = g["teeth"], g["gums"]
        self.crown: dict[int, np.ndarray] = {}
        for part, names in (("upper_teeth_and_gums", UPPER), ("lower_teeth_and_gums", LOWER)):
            m = g[part] & g["teeth"]
            q = Q[m[Q].all(1)]
            core = m & ~g["gums"]  # the gum line is shared by neighbours, so teeth are told apart without it
            e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
            e = e[core[e].all(1)]
            n, lab = connected_components(sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), directed=False)
            sets = [np.flatnonzero(core & (lab == k)) for k in np.unique(lab[core])]
            sets = [np.unique(q[np.isin(q, s).any(1)]) for s in sets]
            back = V[np.flatnonzero(m), 2].min()
            sets.sort(key=lambda s: np.arctan2(V[s, 0].mean() - V[m, 0].mean(), V[s, 2].mean() - back + 0.01))
            assert len(sets) == 16
            self.crown |= dict(zip(names, sets))
        names = adapter.identity_names
        self.dims = np.array([i for i, n in enumerate(names) if n.startswith("teeth")])
        self.index = np.r_[self.upper, self.lower]
        self.basis = adapter.identity_basis[self.dims][:, self.index]  # (80, points, 3), each direction one standard deviation
        self.rest = V[self.index].copy()  # the model's average teeth, with the upper row mended
        self.mend = self._second_premolar()

    def _place(self, k: int) -> np.ndarray:
        """Where the points of crown `k` stand in `index`."""
        return np.searchsorted(self.upper, self.crown[k]) if k < 30 else len(self.upper) + np.searchsorted(self.lower, self.crown[k])

    def _same_order(self, a: int, b: int) -> np.ndarray:
        """For each point of crown `a` the matching point of crown `b`. Both are the same net of 50 faces, only numbered differently."""
        Q = self.adapter.quads

        def net(k):
            m = np.zeros(self.adapter.num_vertices, bool)
            m[self.crown[k]] = True
            q = np.searchsorted(self.crown[k], Q[m[Q].all(1)])
            side = {(int(f[i]), int(f[(i + 1) % 4])): (n, i) for n, f in enumerate(q) for i in range(4)}
            nxt = {e[0]: e[1] for e in side if (e[1], e[0]) not in side}
            loop = [min(nxt)]
            while nxt[loop[-1]] != loop[0]:
                loop.append(nxt[loop[-1]])
            return q, side, loop

        (qa, sa, la), (qb, sb, lb) = net(a), net(b)
        assert len(la) == len(lb) and len(qa) == len(qb)
        up = lambda k: (lambda i, o, F: (self.rest[i] - o) @ F.T)(*self._frame(k))
        ya, yb = up(a), up(b)
        ya, yb = ya / np.ptp(ya, 0), yb / np.ptp(yb, 0)
        best = None
        for r in range(len(la)):
            to = np.full(len(self.crown[a]), -1)
            to[la] = np.roll(lb, -r)
            todo, seen, ok = [(la[i], la[(i + 1) % len(la)]) for i in range(len(la))], set(), True
            while todo and ok:
                e = todo.pop()
                if e not in sa or sa[e][0] in seen:
                    continue
                f = (int(to[e[0]]), int(to[e[1]]))
                if f not in sb:
                    ok = False
                    break
                (n, i), (m, j) = sa[e], sb[f]
                seen.add(n)
                for s in range(4):
                    u, w = qa[n][(i + s) % 4], qb[m][(j + s) % 4]
                    ok &= to[u] in (-1, w)
                    to[u] = w
                todo += [(int(qa[n][(i + s + 1) % 4]), int(qa[n][(i + s) % 4])) for s in range(4)]
            if ok and (to >= 0).all():
                d = float(np.linalg.norm(ya - yb[to], axis=1).mean())
                if best is None or d < best[0]:
                    best = d, to
        assert best is not None, f"crowns {a} and {b} are not the same net"
        return best[1]

    def _frame(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points of crown `k`, the middle of its box, and its axes: along the row (away from the midline), up, outward."""
        mid = lambda j: self.rest[self._place(j)].mean(0)
        i = self._place(k)
        t = mid(k + 1) - mid(k - 1) if k % 10 < 8 else mid(k) - mid(k - 1)
        t = np.array([t[0], 0, t[2]]) / np.hypot(t[0], t[2])
        out = np.array([-t[2], 0, t[0]])
        c = self.rest[: len(self.upper)] if k < 30 else self.rest[len(self.upper) :]
        out = out * np.sign(out @ (mid(k) - [np.median(c[:, 0]), mid(k)[1], c[:, 2].min()]))
        F = np.array([t, [0, 1, 0], out])
        y = self.rest[i] @ F.T
        return i, (y.min(0) + y.max(0)) / 2 @ F, F

    # The second upper premolar is a little smaller than the first.
    SECOND = np.array([0.96, 0.95, 0.96])

    def _second_premolar(self) -> np.ndarray:
        """Puts a premolar where Google's model has a molar.

        Its upper row runs incisors, canine, premolar, molar, molar and two plain ovals: the second premolar is missing and a crown of
        11.3 by 11.6 mm stands there, so the first molar lies 4.5 mm too far back on everybody. Its lower row is right. The first
        premolar's shape takes that place, and what stands behind it moves up along the arch. Returns how far each point moves; `rest` and
        `basis` are put right as well.
        """
        old = self.rest.copy()
        move, held = np.zeros_like(old), np.zeros(len(old), bool)
        for side in (10, 20):
            first, second = side + 4, side + 5
            frames = {k: self._frame(side + k) for k in range(3, 9)}
            middle = np.array([frames[k][1] for k in range(3, 9)])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle[:, [0, 2]], axis=0), axis=1))]
            curve = CubicSpline(s, middle, axis=0)
            along = lambda k: np.ptp(old[frames[k][0]] @ frames[k][2][0])

            def turn(F, at):  # the same axes, turned with the arch
                t = curve(at, 1) * [1, 0, 1]
                t /= np.linalg.norm(t)
                return np.array([t, [0, 1, 0], np.cross(t, [0, 1, 0]) * np.sign(np.cross(t, [0, 1, 0]) @ F[2])])

            small = along(4) * self.SECOND[0]
            free = along(5) - small  # length won
            i4, c4, F4 = frames[4]
            i5, _, F5 = frames[5]
            y = ((old[i4] - c4) @ F4.T)[self._same_order(second, first)] * self.SECOND
            at = s[2] - free / 2
            F, c = turn(F5, at), curve(at)
            tip4, tip6 = old[i4, 1].min(), old[frames[6][0], 1].min()
            c[1] = tip4 + (tip6 - tip4) * 0.5 - y[:, 1].min()  # its cusps reach the line between its neighbours'
            new = c + y @ F
            # How the model lets this crown vary, carried over as the plain stretch and turn nearest to it.
            X = np.c_[np.ones(len(i5)), old[i5] - old[i5].mean(0)]
            fitted = np.linalg.lstsq(X, self.basis[:, i5].transpose(1, 0, 2).reshape(len(i5), -1), rcond=None)[0]
            self.basis = self.basis.copy()
            self.basis[:, i5] = (np.c_[np.ones(len(i5)), new - new.mean(0)] @ fitted).reshape(len(i5), -1, 3).transpose(1, 0, 2)
            move[i5] = new - old[i5]
            for k in (6, 7, 8):
                i, c0, F0 = frames[k]
                at = s[k - 3] - free
                c = curve(at)
                c[1] = c0[1]
                G = turn(F0, at) if k < 8 else F0
                move[i] = c + (old[i] - c0) @ turn(F0, s[k - 3]).T @ G - old[i] if k < 8 else c - c0
            for k in range(1, 9):
                held[self._place(side + k)] = True
        # Gums and palate follow what stands on them and come to rest within about a centimetre.
        n = len(self.upper)
        m = np.full(self.adapter.num_vertices, -1)
        m[self.upper] = np.arange(n)
        q = m[self.adapter.quads]
        q = q[(q >= 0).all(1)]
        e = np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)])
        A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(float)
        L = sparse.diags(np.asarray(A.sum(1)).ravel() + 0.02) - A
        f = ~held[:n]
        move[:n][f] = np.stack([spsolve(L[f][:, f].tocsc(), A[f][:, ~f] @ move[:n][~f][:, a]) for a in range(3)], 1)
        self.rest = old + move
        return move

    def shape(self, tau: np.ndarray) -> np.ndarray:
        """Shift of every upper and lower tooth and gum point, in the order of `index`."""
        return np.tensordot(tau, self.basis[: len(tau)], axes=(0, 0))


def landmarks(adapter) -> tuple[np.ndarray, np.ndarray]:
    """The detector's 729 points as (slot in its output, vertex of the full body model), teeth and tongue included."""
    import json

    from ...verify.likeness.metrics import _find_glr_dir

    meta = json.loads((_find_glr_dir("vit_large") / "metadata.json").read_text())
    idx = np.asarray(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], int)
    h = np.load(ROOT / ".cache/gnm/models/gnm_head_v4.npz", allow_pickle=True)
    to = np.full(len(h["template_vertex_positions"]), -1)
    a, b = adapter.compute_head_correspondence()
    to[a] = b
    names = [str(n) for n in h["vertex_group_names"]]
    for part in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue", "left_eye", "right_eye"):  # same order in both models
        to[np.flatnonzero(h["vertex_groups"][names.index(part)] > 0.5)] = np.flatnonzero(adapter.vertex_groups[part] > 0.5)
    slots = np.flatnonzero(to[idx] >= 0)
    return slots, to[idx][slots]


class Arches:
    """Smooth tooth and gum surfaces that pass exactly through the model's own points.

    Plain subdivision shrinks a crown by about half a millimetre at its biting edge, so the cage is solved for first.
    """

    def __init__(self, dental: Dental, levels: int = 2) -> None:
        ad, self.dental = dental.adapter, dental
        n = len(dental.index)
        to = np.full(ad.num_vertices, -1)
        to[dental.index] = np.arange(n)
        inside = to[ad.quads] >= 0
        self.coarse = q = to[ad.quads[inside.all(1)]]
        uv = np.asarray(ad.quad_uvs_raw)[inside.all(1)].astype(float)
        P = sparse.eye(n, format="csr")
        for _ in range(levels):
            op, q = catmull_clark_operator(P.shape[0], q)
            P = op @ P
            nxt, prv, mid = np.roll(uv, -1, 1), np.roll(uv, 1, 1), np.repeat(uv.mean(1, keepdims=True), 4, 1)
            uv = np.stack([uv, (uv + nxt) / 2, mid, (uv + prv) / 2], 2).reshape(-1, 4, 2)
        self.P, self.quads, self.uv, self.count = P.tocsr(), q, uv, n
        self.solve = splu(P[:n].tocsc())
        self.tris = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        # Which tooth each face belongs to; 0 is gum. Children keep their parent's order.
        number = np.zeros(len(self.coarse), int)
        for k, c in dental.crown.items():
            m = np.zeros(ad.num_vertices, bool)
            m[c] = True
            number[m[dental.index][self.coarse].all(1)] = k
        self.number = np.repeat(number, 4**levels)
        self.lower = np.asarray(P @ (np.arange(n) >= len(dental.upper)).astype(float)) > 0.5
        # 1 inside a crown, one half on the gum line, 0 on the gum.
        g = 0.5 * dental.is_tooth[dental.index] + 0.5 * (dental.is_tooth & ~dental.is_gum)[dental.index]
        self.enamel = np.asarray(P @ g)
        self.shapes = dental.basis  # (directions, the model's points, 3)
        self.basis = np.stack([self.smooth(b) for b in self.shapes], 2).astype(np.float32)  # (points, 3, directions)

    def smooth(self, v: np.ndarray) -> np.ndarray:
        """Points of the fine surface from the model's points, given in the order of `Dental.index`."""
        return self.P @ self.solve.solve(np.asarray(v, float))


    def carry(self, move: np.ndarray, count: np.ndarray, rounds: int = 12) -> np.ndarray:
        """Movements given at the crowns (summed over `count` teeth), with the gums following. On the model's points."""
        fixed = count > 0
        move = move / np.maximum(count, 1)[:, None]
        e = np.vstack([self.coarse[:, [i, (i + 1) % 4]] for i in range(4)])
        A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(self.count,) * 2).tocsr()
        A = ((A + A.T) > 0).astype(float)
        A = sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
        for _ in range(rounds):
            move = np.where(fixed[:, None], move, 0.94 * (A @ move))
        return move

    def frame(self, k: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points of crown `k`, its middle, and its axes: along the row, up, outward."""
        d = self.dental
        i = np.searchsorted(d.upper, d.crown[k]) if k < 30 else len(d.upper) + np.searchsorted(d.lower, d.crown[k])
        row = slice(0, len(d.upper)) if k < 30 else slice(len(d.upper), None)
        o = p[i].mean(0)
        out = o - p[row].mean(0) + [0, 0, 0.012]
        a = np.arctan2(out[0], out[2])
        return i, o, np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])

    def allow_single(self, teeth, shift: float = 0.0002, turn: float = 3.0, size: float = 0.02) -> "Arches":
        """Adds directions in which one tooth at a time shifts, turns or changes size. Real teeth do; the model's own directions hardly."""
        p = self.dental.rest
        more = []
        for k in teeth:
            i, o, F = self.frame(k, p)
            y = (p[i] - o) @ F.T
            for axis in range(3):
                fields = [np.tile(np.eye(3)[axis] * shift, (len(i), 1)), np.cross(np.eye(3)[axis] * np.deg2rad(turn), y)] + ([y * np.eye(3)[axis] * size] if axis < 2 else [])
                for f in fields:
                    move, count = np.zeros_like(p), np.zeros(len(p))
                    move[i], count[i] = f @ F, 1
                    more.append(self.carry(move, count, 8))
        self.shapes = np.concatenate([self.shapes, np.array(more)])
        self.basis = np.concatenate([self.basis, np.stack([self.smooth(b) for b in more], 2).astype(np.float32)], 2)
        return self


    # How much the width of the arch differs between people at the first premolar, second premolar and first molar, one standard deviation in
    # millimetres: 40 adults, Dager, McNamara, Baccetti and Franchi, Angle Orthodontist 78 (2008), table 2, first column.
    PEOPLE = {10: (1.8, 2.1, 2.5), 40: (1.4, 1.9, 1.9)}

    def allow_arch(self) -> "Arches":
        """Adds what the model's own directions lack of that: arches that close in or widen behind the canines, on both sides or one."""
        p, more = self.dental.rest, []
        for right, left in ((10, 20), (40, 30)):
            at = {k: self.dental._place(k) for side in (right, left) for k in range(side + 1, side + 9)}
            own = [np.linalg.norm(np.array([b[at[left + k], 0].mean() - b[at[right + k], 0].mean() for b in self.dental.basis])) * 1e3 for k in (4, 5, 6)]
            lack = [np.sqrt(max(0.0, a * a - b * b)) for a, b in zip(self.PEOPLE[right], own)]
            lack = [0.0, 0.0, 0.0, *lack, lack[2], lack[2]]  # what stands behind the first molar goes with it
            for sides, share in (((1, -1), 0.5), ((1, 1), 0.25)):
                move, count = np.zeros_like(p), np.zeros(len(p))
                for side, sign in zip((left, right), sides):
                    for k in range(1, 9):
                        move[at[side + k], 0], count[at[side + k]] = sign * share * lack[k - 1] * 1e-3, 1
                more.append(self.carry(move, count, 8))
        self.shapes = np.concatenate([self.shapes, np.array(more)])
        self.basis = np.concatenate([self.basis, np.stack([self.smooth(b) for b in more], 2).astype(np.float32)], 2)
        return self


def surface_normals(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    f = np.cross(p[q[:, 2]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 1]])
    n = np.zeros_like(p)
    for k in range(4):
        np.add.at(n, q[:, k], f)
    return n / np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))


def spin(rotvec) -> np.ndarray:
    return Rotation.from_rotvec(rotvec).as_matrix()


@dataclass
class Jaw:
    """The lower jaw as one hinge.

    Opening turns the jaw and slides the joint forward by about 0.55 mm a degree, from the first degree (8 adults, 16 joints,
    Clinical Oral Investigations 2025, PMC12553608). That is the same as turning about a point 32 mm below the joint, so the
    jaw bone sits there and needs no slide of its own.
    """

    joint: np.ndarray  # middle of the line between the two jaw joints
    pivot: np.ndarray  # what opening turns about

    BELOW = 0.0324

    @classmethod
    def of(cls, skin: Skin, x: np.ndarray) -> "Jaw":
        """Found on this character's own ears and outer eye corners: 13 mm from the ear canal's front edge towards the eye."""
        ear, eye = marks(skin)
        a, b = x[ear], x[eye]
        way = b - a
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        joint = (a + 0.013 * way).mean(0)
        return cls(joint, joint - [0, cls.BELOW, 0])

    def pose(self, open_deg: float = 0.0, forward: float = 0.0, side: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Rotation and translation of the lower teeth. Forward and side are metres at the teeth; side also swings the chin round."""
        R = spin([np.deg2rad(open_deg), side / 0.09, 0.0]) if side else spin([np.deg2rad(open_deg), 0, 0])
        return R, self.pivot - R @ self.pivot + [0, 0, forward]


def marks(skin: Skin) -> tuple[np.ndarray, np.ndarray]:
    """Skin points at the front edge of each ear canal and at each outer eye corner, right side first. The same points on every character."""
    v = skin.v0.numpy().astype(float)
    ear, eye = [], []
    for s in (-1, 1):
        near = np.flatnonzero(skin.groups["ears"] > 0.5)
        near = near[s * v[near, 0] > 0]
        ear.append(near[np.linalg.norm(v[near] - [s * 0.0705, 1.5715, 0.0435], axis=1).argmin()])
        side = "left" if s > 0 else "right"
        lid = np.flatnonzero((skin.groups[f"{side}_orbital_region"] > 0.5) & ~skin.cavity)
        eye.append(lid[(s * v[lid, 0] - 2 * abs(v[lid, 1] - np.median(v[lid, 1]))).argmax()])
    return np.array(ear), np.array(eye)


def _dense(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return np.concatenate([a, b, c, (a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3])


def bite_gap(up: np.ndarray, up_tris: np.ndarray, low: np.ndarray, low_tris: np.ndarray, step: float = 0.00035) -> tuple[float, np.ndarray]:
    """Smallest height between the two rows, looking along the vertical. Negative means teeth inside teeth. Also returns where."""
    a, b = _dense(up, up_tris), _dense(low, low_tris)
    o = np.minimum(a.min(0), b.min(0))[[0, 2]]
    cell = lambda p: ((p[:, [0, 2]] - o) / step).astype(int)
    ca, cb = cell(a), cell(b)
    n = np.maximum(ca.max(0), cb.max(0)) + 1
    top, bottom = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(top, (ca[:, 0], ca[:, 1]), a[:, 1])
    np.maximum.at(bottom, (cb[:, 0], cb[:, 1]), b[:, 1])
    gap = top - bottom
    k = np.unravel_index(np.argmin(gap), gap.shape)
    return float(gap[k]), np.r_[o[0] + (k[0] + 0.5) * step, bottom[k], o[1] + (k[1] + 0.5) * step]


def close_teeth(arches: Arches, p: np.ndarray, jaw: Jaw, forward: float = 0.0, side: float = 0.0, touch: float = 0.00005) -> float:
    """Jaw angle in degrees (negative is closed further than rest) at which the first teeth touch."""
    crown = arches.number > 0
    q = arches.quads[crown]
    t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    low = arches.lower[t].all(1)
    lo, hi = -12.0, 12.0
    for _ in range(16):
        mid = (lo + hi) / 2
        R, s = jaw.pose(mid, forward, side)
        lo, hi = (lo, mid) if bite_gap(p, t[~low], p @ R.T + s, t[low])[0] > touch else (mid, hi)
    return (lo + hi) / 2


def overlap(arches: Arches, p: np.ndarray) -> tuple[float, float]:
    """Overbite and overjet in metres, averaged over the two pairs of middle front teeth."""
    out = []
    for u, l in ((11, 41), (21, 31)):
        a, b = p[np.unique(arches.quads[arches.number == u])], p[np.unique(arches.quads[arches.number == l])]
        mid = np.median(a[:, 0]), np.median(b[:, 0])
        a, b = a[abs(a[:, 0] - mid[0]) < 0.002], b[abs(b[:, 0] - mid[1]) < 0.0015]
        ue, le = a[a[:, 1] < a[:, 1].min() + 0.0004].mean(0), b[b[:, 1] > b[:, 1].max() - 0.0004].mean(0)
        out.append((le[1] - ue[1], ue[2] - le[2]))
    return tuple(np.mean(out, 0))


def turned(p: np.ndarray, z: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Points moved by a small rigid step: three shifts in millimetres, three turns in degrees about `c`."""
    return (p - c) @ spin(np.deg2rad(z[3:])).T + c + z[:3] * 1e-3


def turned_basis(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Movement of each point per unit of the six numbers in `turned`, shape (points, 3, 6)."""
    d = np.deg2rad(p - c)
    o = np.zeros(len(p))
    J = np.zeros((len(p), 3, 6))
    J[:, [0, 1, 2], [0, 1, 2]] = 1e-3
    J[:, :, 3], J[:, :, 4], J[:, :, 5] = np.stack([o, -d[:, 2], d[:, 1]], 1), np.stack([d[:, 2], o, -d[:, 0]], 1), np.stack([-d[:, 1], d[:, 0], o], 1)
    return J


class Bite:
    """Heights between the two rows, tooth by tooth."""

    def __init__(self, arches: Arches, step: float = 0.0004) -> None:
        self.a, self.step = arches, step
        crown = np.flatnonzero(arches.number > 0)
        q = arches.quads[crown]
        self.t, self.k = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.tile(arches.number[crown], 2)
        self.low = arches.lower[self.t].all(1)
        # Sample points on every triangle, as weights on its corners.
        self.w = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [1 / 3, 1 / 3, 1 / 3]])

    def _top(self, p: np.ndarray, rows: np.ndarray, o: np.ndarray, n: np.ndarray, sign: float):
        y = np.einsum("sk,tkc->tsc", self.w, p[self.t[rows]]).reshape(-1, 3)
        c = ((y[:, [0, 2]] - o) / self.step).astype(int)
        ok = ((c >= 0) & (c < n)).all(1)
        flat = c[ok, 0] * n[1] + c[ok, 1]
        order = np.lexsort((sign * y[ok, 1], flat))
        first = np.r_[True, np.diff(flat[order]) > 0]
        who = np.full(n.prod(), -1)
        who[flat[order][first]] = np.flatnonzero(ok)[order][first]
        return who, y

    def field(self, p: np.ndarray):
        """Every place where a lower tooth lies under an upper one: height between them, the lower tooth, both sample numbers, position."""
        up, low = np.flatnonzero(~self.low), np.flatnonzero(self.low)
        v = p[np.unique(self.t[low])]
        o = v.min(0)[[0, 2]] - 0.002
        n = ((v.max(0)[[0, 2]] - o + 0.002) / self.step).astype(int) + 1
        a, ya = self._top(p, up, o, n, 1.0)
        b, yb = self._top(p, low, o, n, -1.0)
        both = np.flatnonzero((a >= 0) & (b >= 0))
        a, b = a[both], b[both]
        return ya[a, 1] - yb[b, 1], self.k[low[b // 7]], (up[a // 7], a % 7), (low[b // 7], b % 7), yb[b]

    def __call__(self, p: np.ndarray, most: int = 5, apart: float = 0.0016, near: float = 0.0002) -> list[tuple]:
        """The closest places of each lower tooth, nearest first: (tooth, rank, height, upper vertices, weights, lower vertices, weights)."""
        gap, tooth, (ta, wa), (tb, wb), at = self.field(p)
        out = []
        for k in np.unique(tooth):
            i = np.flatnonzero(tooth == k)
            i = i[np.argsort(gap[i])]
            taken = []
            for m in i[(gap[i] < near) | (np.arange(len(i)) == 0)]:
                if all(np.linalg.norm(at[m] - at[j]) > apart for j in taken):
                    out.append((int(k), len(taken), float(gap[m]), self.t[ta[m]], self.w[wa[m]], self.t[tb[m]], self.w[wb[m]]))
                    taken.append(m)
                    if len(taken) == most:
                        break
        return out

    def wear(self, p: np.ndarray, rounds: int = 12, spare: float = 0.00002) -> tuple[np.ndarray, float]:
        """Grinds away what is left of one tooth inside another, half from each, as chewing does. Returns the points and the deepest cut."""
        p, p0 = p.copy(), p
        for _ in range(rounds):
            gap, _, (ta, _), (tb, _), _ = self.field(p)
            bad = gap < spare
            if not bad.any():
                break
            for tri, sign in ((ta, 1.0), (tb, -1.0)):
                d = np.zeros(len(p))
                np.maximum.at(d, self.t[tri[bad]].ravel(), np.repeat((spare - gap[bad]) / 2, 3))
                p[:, 1] += sign * d
        return p, float(abs(p - p0).max())


def settle(arches: Arches, p0: np.ndarray, *, bite: float = 0.0028, jet: float = 0.0028, H: np.ndarray | None = None, rounds: int = 25, firm: float = 0.00012, loose: float = 0.0005) -> tuple[np.ndarray, np.ndarray, dict]:
    """The least unlikely change of tooth shape and lower-row placement that lets the two rows meet as they do in life.

    The model's own rows meet edge to edge and never touch at the back. Asked for here: every pair behind the canines touches,
    the front teeth overlap by `bite` with `jet` between them, and no tooth is inside another. `H` weighs change of the 80 shape
    numbers and the six placement numbers; without it, shape costs its odds and placement 1.5 mm or 1.5 degrees each.
    `loose` is how far, in metres, the overlap of the front teeth may lie from what is asked: people differ by about 1.5 mm.
    Returns the shape change, the placement and what was reached.
    """
    n = arches.basis.shape[2]
    H = np.diag(np.r_[np.ones(n), np.full(6, 1 / 1.5**2)]) if H is None else H
    probe, z = Bite(arches), np.zeros(n + 6)
    front = [np.unique(arches.quads[arches.number == k]) for k in (11, 21, 41, 31)]

    def surface(z):
        p = p0 + arches.basis @ z[:n]
        c = p0[arches.lower].mean(0)
        return np.where(arches.lower[:, None], turned(p, z[n:], c), p), c

    edge = lambda p, i, sign: i[np.lexsort((sign * p[i, 1],))[:12]]
    for r in range(rounds):
        p, c = surface(z)
        rows, vals = [], []

        def add(idx, w, axis, weight, target_minus_now, sign=1.0):
            g = np.zeros(n + 6)
            for i, wi in zip(idx, w):
                g[:n] += sign * wi * arches.basis[i, axis]
                if arches.lower[i]:
                    g[n:] += sign * wi * turned_basis(p[i][None], c)[0, axis]
            return g

        for k, rank, gap, ua, wa, lb, wb in probe(p):
            if gap > 0 and (rank or not 4 <= k % 10 <= 7):
                continue
            s = (0.6 if gap > 0 else 1.0) / firm  # touching is wanted behind the canines, passing through is forbidden everywhere
            g = add(ua, wa, 1, s, 0) - add(lb, wb, 1, s, 0)
            rows.append(s * g), vals.append(s * (0.00003 - gap))
        for u, l in ((0, 2), (1, 3)):
            ue, le = edge(p, front[u], 1), edge(p, front[l], -1)
            w = np.full(12, 1 / 12)
            now = p[le, 1].mean() - p[ue, 1].mean(), p[ue, 2].mean() - p[le, 2].mean()
            for axis, want, have, sign in ((1, bite, now[0], -1.0), (2, jet, now[1], 1.0)):
                g = sign * (add(ue, w, axis, 1, 0) - add(le, w, axis, 1, 0))
                rows.append(g / loose), vals.append((want - have) / loose)
        A, b = np.array(rows), np.array(vals)
        dz = np.linalg.solve(A.T @ A + H + 1e-9 * np.eye(n + 6), A.T @ b - H @ z)
        z = z + dz * min(1.0, 1.5 / max(1e-9, abs(dz[n:]).max())) * (0.7 if r < rounds - 5 else 0.5)
    p, c = surface(z)
    gaps = {g[0]: g[2] for g in reversed(probe(p))}
    b, j = overlap(arches, p)
    return z[:n], z[n:], {"overbite_mm": round(float(b) * 1e3, 2), "overjet_mm": round(float(j) * 1e3, 2), "deepest_mm": round(min(0.0, min(gaps.values())) * 1e3, 2),
                          "back_gaps_mm": [round(float(gaps.get(k, np.nan)) * 1e3, 2) for k in (47, 46, 45, 44, 34, 35, 36, 37)], "shape_change_sd": round(float(np.sqrt((z[:n] ** 2).mean())), 2), "placement": np.round(z[n:], 2).tolist()}
