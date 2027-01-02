"""A person's 28 crowns, each with the anatomy of a tooth (`mouth_anatomy`), laid on that person's own pictures.

`mouth_fit` finds the cameras, the jaw and roughly where each tooth stands; its crowns are the model's, which has no corners, no contact points and no line of gum of its own.
Here every crown gets the numbers a dentist would give it: width, height, taper, corners, contact points, the line of its gum, its lean and turn. They are found by laying the
outlines of all crowns on the edges of enamel in all pictures at once, and each may stray from the average adult only as adults do.

    python -m thrum_pipeline.sculpt.joint.mouth_teeth <name> [--read DIR] [--out FILE] [--without a,b]

Reads DIR/base_mesh.npz (the crowns as `mouth_fit` found them) and every DIR/*.json that has a *_open.npz beside it (cameras, jaws and open lips of the pictures); how they are
made stands in workspace/studies/lead/person/crowns.txt. Writes FILE (the numbers of all crowns and the cameras; `mouth_data` builds the page's teeth from it) and, in a folder of
the same name, the outlines laid on each picture. DIR is workspace/studies/mouth/real/<name>/seen and FILE crowns.json beside it, if left out.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .mouth_anatomy import ALL, AXES, NAMES, ROWS, SPREAD, Crown, kind, side, triangles

from .mouth_contact import clearance

N = len(NAMES)
SHAPE = slice(AXES["wide"], None)  # the numbers that say what a tooth is like, not where it stands


class Teeth:
    """28 crowns as one surface, in millimetres in the mouth's axes."""

    def __init__(self, front: int = 17, back: int = 13) -> None:
        self.crowns = {k: Crown(k, front, back) for k in ALL}
        self.first, quads, number, gum, n = {}, [], [], [], 0
        for k, c in self.crowns.items():
            self.first[k] = n
            count = int(c.ring_of.size)
            quads.append(c.faces + n), number.append(np.full(len(c.faces), k))
            gum.append((c.ring_of[c.faces].min(1) < len(c.UNDER)))
            n += count
        self.quads, self.number, self.under, self.count = np.vstack(quads), np.concatenate(number), np.concatenate(gum), n
        self.lower = np.repeat([k > 30 for k in ALL], [c.ring_of.size for c in self.crowns.values()])
        self.column = {k: (0, c.front - 1) if side(k) < 0 else (c.front - 1, 0) for k, c in self.crowns.items()}  # which column faces the person's left, which the right

    def webs(self, V: np.ndarray) -> np.ndarray:
        """Where two teeth lie against each other they do so over an area, from the contact point down to the gum: quads that close the slit there, looking to the lip."""
        out = []
        for ks in ROWS.values():
            for a, b in zip(ks, ks[1:]):
                A, B = self.crowns[a], self.crowns[b]
                ja, jb = self.column[a][0], self.column[b][1]
                deep = []
                for k, c, j in ((a, A, ja), (b, B, jb)):
                    o = c._own(V[ALL.index(k)])
                    t = c.points(V[ALL.index(k)], own=True)[:, 2].reshape(-1)[j :: c.round_][: len(c.UNDER) + len(c.wall)]
                    deep.append(t > o["contact"][0 if c.c[j] < 0 else 1] - 0.15)
                r = np.flatnonzero(deep[0] & deep[1])
                r = r[r >= len(A.UNDER) - 1]
                ia, ib = self.first[a] + r * A.round_ + ja, self.first[b] + r * B.round_ + jb
                q = np.stack([ia[:-1], ib[:-1], ib[1:], ia[1:]], 1)
                out.append(q if a > 30 else q[:, ::-1])
        return np.vstack(out)

    def slice(self, k: int) -> slice:
        return slice(self.first[k], self.first[k] + self.crowns[k].ring_of.size)

    def points(self, V: np.ndarray) -> np.ndarray:
        return np.vstack([self.crowns[k].points(v) for k, v in zip(ALL, V)])

    def change(self, V: np.ndarray, p: np.ndarray | None = None) -> np.ndarray:
        """How every point moves with each number of its own crown: (points, 3, numbers)."""
        out = np.zeros((self.count, 3, N), np.float32)
        for k, v in zip(ALL, V):
            c, s = self.crowns[k], self.slice(k)
            own = c.points(v, own=True)
            now = c.place(v, own)
            out[s, 0, 0] = out[s, 1, 1] = out[s, 2, 2] = 1
            for j in range(3, N):
                a, d = v.copy(), 0.02 * SPREAD[j]
                a[j] += d
                out[s, :, j] = ((c.place(a, own) if j < 6 else c.points(a)) - now) / d
        return out


@dataclass
class Picture:
    """One picture of the mouth, cut out, with the camera that `mouth_fit` found for it. Points are millimetres."""

    name: str
    img: np.ndarray
    R: np.ndarray
    t: np.ndarray
    f: float  # pixels of the cut-out
    centre: np.ndarray  # where the lens points, in pixels of the cut-out
    low: tuple[np.ndarray, np.ndarray]  # where the lower row stands, from teeth together
    clear: np.ndarray  # pixels to the lips; 0 outside the opening
    together: bool
    weight: float = 1.0
    lens: float = 6.0  # per cent that the lens may differ from what `mouth_fit` found
    move: np.ndarray = field(default_factory=lambda: np.zeros(7))
    jaw: np.ndarray = field(default_factory=lambda: np.zeros(6))
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3))  # what `jaw` turns the lower row about: the middle of its crowns, teeth together

    @classmethod
    def load(cls, r: dict, clear: np.ndarray, root: Path, whole: bool = True, scale: float | None = None) -> "Picture":
        path = root / r["picture"]
        full = path.with_name(path.name.replace("_half", ""))
        im = Image.open(full if whole and full.is_file() else path).convert("RGB")
        s = im.size[0] / r["size"][0] if scale is None else scale
        x, y = r["corner"]
        h, w = clear.shape
        img = np.asarray(im.resize((round(w * s), round(h * s)), Image.LANCZOS, box=[v * im.size[0] / r["size"][0] for v in (x, y, x + w, y + h)]))
        big = cv2.resize(clear.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR) * s * (0.25 if r.get("film") else 1)
        centre = (np.array(r.get("centre", np.array(r["size"]) / 2)) - [x, y]) * s - 0.5
        ys, xs = np.nonzero(big > 0)  # only the open mouth and a border of three millimetres is looked at
        m = int(3 * r["f"] * s / (np.array(r["t"])[2] * 1e3))
        a, b, c, d = max(0, xs.min() - m), max(0, ys.min() - m), min(big.shape[1], xs.max() + m), min(big.shape[0], ys.max() + m)
        return cls(r["name"], img[b:d, a:c].copy(), np.array(r["R"]), np.array(r["t"]) * 1e3, r["f"] * s, centre - [a, b], (np.array(r["low_R"]), np.array(r["low_t"]) * 1e3), big[b:d, a:c].copy(), r["together"])

    def camera(self) -> tuple[np.ndarray, np.ndarray, float]:
        return Rotation.from_rotvec(np.radians(self.move[:3])).as_matrix() @ self.R, self.t + self.move[3:6], self.f * np.exp(0.01 * self.move[6])

    def placed(self, p: np.ndarray, lower: np.ndarray) -> np.ndarray:
        """The lower row where it stands in this picture."""
        R, t = self.low
        q = p @ R.T + t
        if self.jaw.any():
            c = R @ self.pivot + t
            q = (q - c) @ Rotation.from_rotvec(np.radians(self.jaw[:3])).as_matrix().T + c + self.jaw[3:]
        return np.where(lower[:, None], q, p)

    def see(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R, t, f = self.camera()
        q = p @ R.T + t
        return f * q[:, :2] / q[:, 2:] + self.centre, q[:, 2]


def paint(uv: np.ndarray, z: np.ndarray, quads: np.ndarray, H: int, W: int) -> np.ndarray:
    """Which face shows at each pixel; -1 for none."""
    P = uv[quads]
    a, b = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    ok = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0) & (P[..., 0].max(1) > 0) & (P[..., 0].min(1) < W) & (P[..., 1].max(1) > 0) & (P[..., 1].min(1) < H)
    i = np.flatnonzero(ok)
    i = i[np.argsort(-z[quads[i]].mean(1))]
    img = np.full((H, W), -1, np.int32)
    for k, poly in zip(i.tolist(), np.rint(P[i] * 8).astype(np.int32)):
        cv2.fillConvexPoly(img, poly, k, lineType=8, shift=3)
    return img


def enamel(img: np.ndarray, tooth: np.ndarray, other: np.ndarray, r: int) -> np.ndarray | None:
    """Chance of enamel at each pixel, learnt from this very picture, so that no tooth colour is assumed."""
    c = np.log(cv2.GaussianBlur(img, (0, 0), 0.9).astype(np.float32) / 255 + 0.04)
    rg, gb = c[..., 0] - c[..., 1], c[..., 1] - c[..., 2]
    F = np.stack([np.ones(c.shape[:2], np.float32), *c.transpose(2, 0, 1), rg, gb, c[..., 1] ** 2, rg**2, gb**2], -1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    a, b = (np.flatnonzero(cv2.erode(m.astype(np.uint8), k)) for m in (tooth, other))
    if len(a) < 60 or len(b) < 60:
        return None
    rng = np.random.default_rng(0)
    a, b = (rng.choice(v, min(len(v), 12000), replace=False) for v in (a, b))
    G = F.reshape(-1, F.shape[-1])
    X, y = np.vstack([G[a], G[b]]).astype(float), np.r_[np.ones(len(a)), np.zeros(len(b))]
    w0 = np.r_[np.full(len(a), 0.5 / len(a)), np.full(len(b), 0.5 / len(b))] * 4000
    mu, sd = X.mean(0), X.std(0) + 1e-6
    mu[0], sd[0] = 0, 1
    X = (X - mu) / sd
    beta = np.zeros(X.shape[1])
    for i in range(12):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = w0 * np.where((abs(p - y) > 0.9) & (i > 5), 0.1, 1.0)
        beta += np.linalg.solve((X * (w * p * (1 - p) + 1e-6)[:, None]).T @ X + 0.5 * np.eye(len(beta)), X.T @ (w * (y - p)) - 0.5 * beta)
    return 1 / (1 + np.exp(-np.clip(((G - mu) / sd) @ beta, -30, 30))).reshape(c.shape[:2])


def edges(teeth: Teeth, s: Picture, p: np.ndarray, reach: float, step: int = 5, within: int = 7, keep_all: bool = False, *, margin=None) -> dict | None:
    """Where the picture has the outlines of the crowns, against where the present ones put them: for places along each outline the face there, the
    direction outward and the way to the edge, in pixels. A step from enamel to gum or to the dark, or the dark line between two teeth."""
    q = s.placed(p, teeth.lower)
    uv, z = s.see(q)
    H, W = s.img.shape[:2]
    ids = paint(uv, z, teeth.quads, H, W)
    lab = np.r_[np.where(teeth.under, 0, teeth.number), [-1]][ids]
    front = z[teeth.slice(11)].mean()
    mm = s.camera()[2] / front
    r = max(1, int(round(0.7 * mm)))
    box = cv2.dilate((lab > 0).astype(np.uint8), np.ones((int(7 * mm),) * 2, np.uint8)) > 0
    inside = s.clear > 0.25 * mm
    e = enamel(s.img, (lab > 0) & inside, (lab <= 0) & box, r)
    if e is None:
        return None
    grey = cv2.GaussianBlur(s.img, (0, 0), 1.0).astype(np.float32)[..., 1] / 255
    deep = np.r_[z[teeth.quads].mean(1), 0]
    out = {k: [] for k in ("face", "n", "off", "w", "between", "px", "number", "asked", "gum")}
    unit = mm / 12.0  # the steps below are given for twelve pixels a millimetre
    T = np.arange(-reach * mm - 6 * unit, reach * mm + 6.01 * unit, 0.5 * max(unit, 0.6))
    dt = T[1] - T[0]
    win, d = max(2, int(round(0.28 * mm / dt))), max(2, int(round(0.42 * mm / dt)))
    for k in ALL:
        if k % 10 > within:
            continue
        u0 = np.clip(np.floor(uv[teeth.slice(k)].min(0)).astype(int) - 14, 0, [W, H])
        u1 = np.clip(np.ceil(uv[teeth.slice(k)].max(0)).astype(int) + 14, 0, [W, H])
        m = (lab[u0[1] : u1[1], u0[0] : u1[0]] == k).astype(np.uint8)
        if m.sum() < 3 * mm * mm:
            continue
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.2 * max(unit, 0.5))
        gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
        rim = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
        yy, xx = np.nonzero(rim)
        ys, xs = yy + u0[1], xx + u0[0]
        ok = ((xs + 2 * ys) % step == 0) & (xs > 6) & (ys > 6) & (xs < W - 7) & (ys < H - 7)
        yy, xx, ys, xs = yy[ok], xx[ok], ys[ok], xs[ok]
        n = -np.stack([gx[yy, xx], gy[yy, xx]], 1)
        L = np.linalg.norm(n, axis=1)
        ys, xs, n = ys[L > 1e-4], xs[L > 1e-4], (n / np.maximum(L, 1e-9)[:, None])[L > 1e-4]
        if not len(xs):
            continue
        at = np.stack([xs, ys], 1) + 0.5 * n
        o = np.rint(at + max(2.5, 3.0 * unit) * n).astype(int)
        other = ids[np.clip(o[:, 1], 0, H - 1), np.clip(o[:, 0], 0, W - 1)]
        beyond = np.r_[np.where(teeth.under, 0, teeth.number), [-1]][other]
        hidden = (beyond > 0) & (deep[ids[ys, xs]] - deep[np.where(beyond > 0, other, -1)] > 0.5)  # the line is the neighbour's edge, who stands in front
        S = at[:, None] + T[None, :, None] * n[:, None]
        pe, pg = (map_coordinates(a, [S[..., 1], S[..., 0]], order=1, mode="nearest") for a in (e, grey))
        if margin is not None:
            # At the neck, both sides of the comparison are inside the
            # mouth. A classifier trained on the outer lips mistakes the
            # shadow at a tooth contact for the end of the crown.
            gum = beyond == 0
            pe[gum] = map_coordinates(margin[0], [S[gum, :, 1], S[gum, :, 0]], order=1, mode="nearest")
        c = np.cumsum(np.pad(pe, ((0, 0), (1, 0))), 1)
        j = np.arange(win, len(T) - win)
        a_in, a_out = (c[:, j + 1] - c[:, j + 1 - win]) / win, (c[:, j + 1 + win] - c[:, j + 1]) / win
        stepv = a_in - a_out
        jj = np.arange(d + 1, len(T) - d - 1)
        dark = (pg[:, jj - 1] + pg[:, jj] + pg[:, jj + 1]) / 3
        valley = np.minimum(pg[:, jj - d], pg[:, jj + d]) - dark
        valley = np.where(np.minimum(pe[:, jj - d], pe[:, jj + d]) > 0.45, valley, 0)
        tooth = beyond > 0
        pull = 0.10 / (reach * mm)
        a = (stepv - pull * abs(T[j] + 0.5 * dt)[None]).argmax(1)
        b = (valley / (dark + 0.1) - 0.5 * pull * abs(T[jj])[None]).argmax(1)
        i = np.arange(len(xs))
        off = np.where(tooth, T[jj][b], T[j][a] + 0.5 * dt)
        power = np.where(tooth, np.clip(valley[i, b] / (dark[i, b] + 0.1) / 0.16, 0, 1), np.clip((stepv[i, a] - 0.25) / 0.35, 0, 1))
        sure = np.where(tooth, True, (a_in[i, a] > 0.55) & (a_out[i, a] < 0.45))
        clear = lambda q: s.clear[np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1), np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1)] > 0.55 * mm
        seen = clear(at) & ~hidden
        ok = (power > 0.12) & (abs(off) <= reach * mm) & seen & sure & clear(at + off[:, None] * n)
        ok &= tooth | (beyond < 0) | clear(at + (off + 0.6 * mm)[:, None] * n)  # where gum should follow it must be seen: else it is the lip that hides the rest of the tooth
        out["asked"].append(seen)
        if keep_all:
            ok = np.ones(len(xs), bool)
        for key, val in (("face", ids[ys, xs]), ("n", n), ("off", off), ("w", power), ("between", tooth), ("px", at), ("number", np.full(len(xs), k)), ("gum", beyond == 0)):
            out[key].append(val[ok])
    if not out["face"]:
        return None
    out = {k: np.concatenate(v) for k, v in out.items()}
    if margin is not None:
        from .mouth_margin import anchors
        out["anchors"] = anchors(teeth, uv, lab, s.clear, mm, *margin)
    return out | {"mm": mm, "labels": lab, "enamel": e, "points": q}


def start(teeth: Teeth, old: np.ndarray, quads: np.ndarray, number: np.ndarray, log=None) -> np.ndarray:
    """The numbers with which each new crown lies nearest to the crown that `mouth_fit` found. `old` in millimetres, teeth together."""
    V = np.zeros((len(ALL), N))
    f = np.cross(old[quads[:, 2]] - old[quads[:, 0]], old[quads[:, 3]] - old[quads[:, 1]])
    normal = np.zeros_like(old)
    for j in range(4):
        np.add.at(normal, quads[:, j], f)
    normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    for row, ks in ROWS.items():
        mid = {k: old[np.unique(quads[number == k])].mean(0) for k in ks}
        path = np.array([mid[k] for k in ks])
        way = np.gradient(path, axis=0)
        for i, k in enumerate(ks):
            v, c = V[ALL.index(k)], teeth.crowns[k]
            q = np.unique(quads[number == k])
            p, n = old[q], normal[q]
            up = 1 if row == "upper" else -1
            edge = p[(up * p[:, 1]) < (up * p[:, 1]).min() + 0.6].mean(0)
            v[AXES["turn"]] = np.degrees(np.arctan2(-way[i][2], way[i][0]))
            v[AXES["x"]], v[AXES["y"]], v[AXES["z"]] = edge
            if c.chews:  # the cusps lie to both sides of the middle
                v[[AXES["x"], AXES["z"]]] = mid[k][[0, 2]]
            v[AXES["lean"]] = -12.0 if k % 10 < 3 else -6.0 if k % 10 == 3 else 0.0
            v[AXES["y"]] = (up * p[:, 1]).min() * up
            home, loose = v.copy(), np.r_[[3, 3, 3, 12, 6, 6], SPREAD[6:9], np.full(N - 9, 1e-3)]  # where it stands and how large it is; the rest is for the pictures to say
            axis = np.array([np.sin(np.radians(v[AXES["turn"]])), 0, np.cos(np.radians(v[AXES["turn"]]))])
            tree, inner = cKDTree(p), (c.ring_of >= len(c.UNDER)) & (c.ring_of < len(c.UNDER) + len(c.wall))
            for _ in range(14):
                x = c.points(v)
                J = np.stack([(c.points(v + 0.1 * SPREAD * (np.arange(N) == j)) - x) / (0.1 * SPREAD[j]) for j in range(N)], 2)
                m = np.flatnonzero(inner)
                d, near = tree.query(x[m])
                nn = n[near]
                w = np.clip(0.35 + nn @ axis, 0.05, 1) / (1 + (d / 1.0) ** 2) / 0.25
                res = ((p[near] - x[m]) * nn).sum(1)
                A = np.einsum("ni,nij->nj", nn, J[m]) * w[:, None]
                # and the other way round, so that the corners and the gum line reach as far
                g = np.unique(c.gum_ring)
                H = A.T @ A + np.diag(1 / loose**2)
                b = A.T @ (res * w) + (home - v) / loose**2 * (np.arange(N) >= 6) + (home - v) / loose**2 * (np.arange(N) < 6)
                v += np.clip(np.linalg.solve(H, b), -3 * loose, 3 * loose) * 0.8
            if log:
                log(k, {n: round(float(v[AXES[n]]), 2) for n in ("lean", "turn", "tilt", "wide", "tall", "deep")}, "off", round(float(np.sqrt((res**2).mean())), 2))
    return V


def rotation_jacobian(degrees):
    """Map increments of a rotation vector to infinitesimal rotations of the placed points."""
    x, y, z = np.radians(degrees)
    a = np.linalg.norm([x, y, z])
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    if a < 1.e-4:
        return np.eye(3) + .5*k + k@k/6.
    return np.eye(3) + ((1.-np.cos(a))/a**2)*k + ((a-np.sin(a))/a**3)*(k@k)


class Fit:
    """All crowns, all cameras and all open jaws at once."""

    def __init__(self, teeth: Teeth, pictures: list[Picture], V: np.ndarray, log=print) -> None:
        self.teeth, self.pictures, self.V, self.home, self.log = teeth, pictures, V.copy(), V.copy(), log
        self.home[:, SHAPE] = 0
        self.incidence = None
        # The old smooth crown has no incisal plane on which to estimate
        # tilt and lean. Keep the same orientation prior as the first pass.
        for k in ALL:
            v = self.home[ALL.index(k)]
            v[AXES["lean"]] = -12. if k%10<3 else -6. if k%10==3 else 0.
            v[AXES["tilt"]] = 0.
        self.filmed_edges = None
        for s in pictures:
            if not s.pivot.any():
                s.pivot = teeth.points(V)[teeth.lower].mean(0)

    LOOSE = np.r_[[1.2, 1.2, 1.2, 5.0, 5.0, 3.5], SPREAD[6:]]  # how far a crown may stray from where `mouth_fit` has it

    def _look(self, p: np.ndarray, reach: float, within: int, refine=None) -> list:
        # Camera workers read a single immutable fit. Forking after OpenCV
        # and the face tracker have started native threads can strand a job
        # in Pool.map on macOS. Keep each fit local and preserve camera order.
        def observe(picture):
            extra = {} if refine is None else {"margin": refine.margins.get(picture.name)}
            f = edges(self.teeth, picture, p, reach, within=within, **extra)
            return f and {k: v for k, v in f.items() if k not in ("labels", "enamel")}

        n = min(int(os.environ.get("THRUM_CORES", "2")), len(self.pictures))
        if n < 2:
            return [observe(s) for s in self.pictures]
        with ThreadPoolExecutor(n) as pool:
            return list(pool.map(observe, self.pictures))

    def round_(self, reach: float, sd: float = 0.12, within: int = 7, cameras: bool = True, alike: float = 1.0, damp: float = 1.0, hold: bool = False, bite: bool = False, stability: float = 0., refine=None) -> float:
        """One step. reach: how far from the present outline to look, in millimetres. within: up to which tooth, counted from the middle. hold: only cameras and jaws move. bite: teeth together must not pass through each other."""
        T, V = self.teeth, self.V
        p = T.points(V)
        J = np.zeros((*p.shape, N), dtype=np.float32) if hold else T.change(V)
        nV = V.size
        total = nV + 13 * len(self.pictures)
        H, g = np.zeros((total, total)), np.zeros(total)
        # people's spread, and both sides of a mouth much alike
        d = 1 / np.tile(self.LOOSE, len(ALL)) ** 2
        H[np.arange(nV), np.arange(nV)] += d
        g[:nV] -= d * (V - self.home).ravel()
        for k in ALL:
            if side(k) < 0:
                a, b = ALL.index(k) * N, ALL.index(k + (10 if k < 30 else -10)) * N
                for j in range(6, N):
                    w = (alike / (0.8 * SPREAD[j])) ** 2
                    r = V.ravel()[a + j] - V.ravel()[b + j]
                    H[a + j, a + j] += w
                    H[b + j, b + j] += w
                    H[a + j, b + j] -= w
                    H[b + j, a + j] -= w
                    g[a + j] -= w * r
                    g[b + j] += w * r
        if not hold:
            self._touch(p, J, H, g)
        if refine is not None:
            refine.contours.add(p, J, self.filmed_edges, H, g)
        elif self.filmed_edges is not None and not hold:
            self.filmed_edges.add(T, p, J, H, g)
        deep = self._bite(p, J, H, g) if bite else 0.0
        miss, told = [], []
        for i, (s, f) in enumerate(zip(self.pictures, self._look(p, reach, within, refine))):
            if f is None:
                continue
            q, Q = f["points"], T.quads[f["face"]]
            regular = len(Q)
            if f.get("anchors"):
                numbers, points, directions, offsets, power = map(np.stack, zip(*f["anchors"]))
                # A margin sample is a vertex, rather than a face average.
                # Apply the same lens, jaw and crown derivatives to both.
                Q = np.vstack([Q, np.repeat(points[:, None], 4, axis=1)])
                f["n"] = np.vstack([f["n"], directions])
                for name, more in (("off", offsets), ("number", numbers), ("w", power)):
                    f[name] = np.r_[f[name], more]
            X = q[Q].mean(1)
            R, t, fl = s.camera()
            low = T.lower[Q[:, 0]]
            Y = X @ R.T + t
            D = np.zeros((len(X), 2, 3))
            D[:, 0, 0] = D[:, 1, 1] = fl / Y[:, 2]
            D[:, 0, 2], D[:, 1, 2] = -fl * Y[:, 0] / Y[:, 2] ** 2, -fl * Y[:, 1] / Y[:, 2] ** 2
            nD = np.einsum("ni,nij->nj", f["n"], D)  # pixels along the normal per millimetre before the lens
            nR = nD @ R
            RL = Rotation.from_rotvec(np.radians(s.jaw[:3])).as_matrix() @ s.low[0]
            nM = np.where(low[:, None], nR @ RL, nR)
            JV = np.einsum("nj,njk->nk", nM, J[Q].mean(1))
            sdp = sd * f["mm"]
            w = np.sqrt(f["w"] * s.weight) / sdp / (1 + (f["off"] / (2.5 * sdp)) ** 2)
            # points of one outline are not independent witnesses
            w = w * np.sqrt(np.minimum(1, 28.0 / np.bincount(f["number"], minlength=50)[f["number"]]))
            if f.get("anchors"):
                # The combined transition has independent support on
                # several columns and a larger capture range than a rim.
                w[regular:] = np.sqrt(f["w"][regular:]*s.weight) / (
                    f["mm"]*.165 * np.hypot(1., f["off"][regular:]/(f["mm"]*1.1))
                )
            rad = np.radians(1.0)
            rel = Y - t
            C = np.zeros((len(X), 7))
            C[:, :3] = rad * np.cross(rel, nD) @ rotation_jacobian(s.move[:3])
            C[:, 3:6] = nD
            C[:, 6] = 0.01 * (nD[:, :2] * Y[:, :2]).sum(1)
            K = np.zeros((len(X), 6))
            c0 = s.low[0] @ s.pivot + s.low[1]
            K[:, :3] = rad * np.cross(X - c0 - s.jaw[3:], nR) @ rotation_jacobian(s.jaw[:3])
            K[:, 3:] = nR
            K[~low] = 0
            cols = np.array([ALL.index(k) for k in f["number"]])
            at = cols[:, None] * N + np.arange(N)
            o = nV + 13 * i
            for k in np.unique(cols):
                m = cols == k
                A, B, r, ix = JV[m] * w[m][:, None], np.c_[C, K][m] * w[m][:, None], f["off"][m] * w[m], at[m][0]
                H[np.ix_(ix, ix)] += A.T @ A
                AB = A.T @ B
                H[np.ix_(ix, np.arange(o, o + 13))] += AB
                H[np.ix_(np.arange(o, o + 13), ix)] += AB.T
                H[o : o + 13, o : o + 13] += B.T @ B
                g[ix] += A.T @ r
                g[o : o + 13] += B.T @ r
            miss.append(float(np.average(abs(f["off"]) / f["mm"], weights=f["w"]))), told.append(f"{s.name.split('_', 1)[1][:16]} {miss[-1]:.3f} ({len(f['off'])}/{int(f['asked'].sum())})")
        for i, s in enumerate(self.pictures):
            o = nV + 13 * i
            loose = np.r_[np.full(3, 1.5), 2.0, 2.0, 30.0, s.lens, np.full(3, 1.5), np.full(3, 1.0)] if cameras else np.full(13, 1e-4)
            if s.together:
                loose[7:] = 1e-4
            H[range(o, o + 13), range(o, o + 13)] += 1 / loose**2
            g[o : o + 13] -= np.r_[s.move, s.jaw] / loose**2
        if stability:
            # The active edge and the contacting facet may change on the
            # next projection. Dampen in local curvature units: translations,
            # angles and tooth shape parameters use very different scales.
            H[np.diag_indices_from(H)] *= 1. + stability
        if refine is not None:
            dz = refine.step(H, g, p, J) * damp
        elif hold:
            # Even with a zero projection derivative the shape and symmetry
            # priors pull the cast towards its default. Fit only the camera
            # and jaw columns when registering an independent picture.
            dz = np.zeros_like(g)
            dz[nV:] = np.linalg.solve(H[nV:, nV:], g[nV:]) * damp
        else:
            dz = np.linalg.solve(H, g) * damp
        step = dz[:nV].reshape(V.shape)
        self.V = V + np.clip(step, -2 * self.LOOSE, 2 * self.LOOSE)
        for i, s in enumerate(self.pictures):
            y = dz[nV + 13 * i : nV + 13 * (i + 1)]
            s.move, s.jaw = s.move + y[:7], s.jaw + y[7:]
        self.H = H
        if self.log:
            self.log(f"reach {reach}: " + ", ".join(told) + f"; largest step {abs(step / self.LOOSE).max():.2f} sd, teeth in teeth {-deep:.2f} mm")
        return float(np.mean(miss))

    GAP = 0.0  # millimetres between two neighbours
    IN_LINE = (0.35, 0.60)  # how far neighbours' contact points stray from each other, towards the lip and up: well aligned teeth, crowding shows in the pictures

    def _active(self, k: int) -> np.ndarray:
        c = self.teeth.crowns[k]
        return self.teeth.first[k] + np.flatnonzero(c.ring_of >= len(c.UNDER))

    @staticmethod
    def _plane(p, J, H, g, i, j, a, b, way, sd, want):
        plane = clearance(p[i], p[j], way)
        gap = plane.distance
        lhs = np.einsum("i,ijk->jk", plane.first, J[i])
        rhs = np.einsum("i,ijk->jk", plane.second, J[j])
        A = np.r_[-plane.normal @ lhs, plane.normal @ rhs] / sd
        ix = np.r_[ALL.index(a) * N + np.arange(N), ALL.index(b) * N + np.arange(N)]
        H[np.ix_(ix, ix)] += np.outer(A, A)
        g[ix] += A * (want - gap) / sd
        return gap

    def _touch(self, p: np.ndarray, J: np.ndarray, H: np.ndarray, g: np.ndarray, sd: float = 0.05) -> None:
        """Fit adjacent crowns against one another along the row in 3D."""
        for ks in ROWS.values():
            for a, b in zip(ks, ks[1:]):
                i, j = self._active(a), self._active(b)
                way = p[j].mean(0) - p[i].mean(0)
                way[1] = 0.
                way /= np.linalg.norm(way)
                self._plane(p, J, H, g, i, j, a, b, way, sd, self.GAP)
                # Independent priors on the relative depth and level of anatomical contact points.
                i, j = self._contact(a, 0), self._contact(b, 1)
                for axis, loose in ((np.array([-way[2], 0, way[0]]), self.IN_LINE[0]),
                                    (np.array([0, 1.0, 0]), self.IN_LINE[1])):
                    r = -((p[j].mean(0) - p[i].mean(0)) @ axis) / loose
                    A = np.r_[-(axis @ J[i].mean(0)), axis @ J[j].mean(0)] / loose
                    ix = np.r_[ALL.index(a) * N + np.arange(N), ALL.index(b) * N + np.arange(N)]
                    H[np.ix_(ix, ix)] += np.outer(A, A)
                    g[ix] += A * r

    def _contact(self, k: int, towards: int) -> np.ndarray:
        """The two points of a crown where its neighbour touches it: on the side's middle line, a third of the way down. towards: 0 the person's left, 1 the right."""
        c = self.teeth.crowns[k]
        ring = len(c.UNDER) + len(c.wall) - 1 - int(np.abs(c.wall - 0.33).argmin())
        return self.teeth.first[k] + np.array([ring, ring + 1]) * c.round_ + self.teeth.column[k][towards]

    def _overlap(self, p, J, H, g, sd=.30):
        """Keep the separation of incisors measured on this actor's closed bite.

        A zero collision penalty is also attainable with the two sets of
        cutting edges directly on top of one another. Keep both components
        of the relative displacement while fitting the individual teeth.
        """
        from .mouth_edges import vertices
        if self.incidence is None:
            return
        for a, b in ((11, 41), (21, 31)):
            u, v = vertices(self.teeth, p, a), vertices(self.teeth, p, b)
            idx = np.r_[ALL.index(a)*N+np.arange(N), ALL.index(b)*N+np.arange(N)]
            A = np.c_[J[u].mean(0), -J[v].mean(0)][1:] / sd
            r = (self.incidence - (p[u].mean(0)-p[v].mean(0))[1:]) / sd
            H[np.ix_(idx, idx)] += A.T @ A
            g[idx] += A.T @ r

    def _bite(self, p, J, H, g, sd=.07) -> float:
        """Continuous collision constraints. Only chewing teeth also seek contact."""
        from .mouth_occlusion import contacts
        T = self.teeth
        self._overlap(p, J, H, g)
        if not hasattr(self, "_tri"):
            q = T.quads[~T.under]
            tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            low = T.lower[tri[:, 0]]
            self._tri = tri[~low], tri[low]
            self._which = np.repeat(ALL, [c.ring_of.size for c in T.crowns.values()])
        found = contacts(p, *self._tri, near=1.5)
        if found is None:
            return 0.
        u, l, wa, wb = found.upper, found.lower, found.a, found.b
        gap = found.gap
        pt = np.einsum("ni,nij->nj", wa, p[u])
        bottom = self._which[l[:, 0]]
        for k in np.unique(bottom):
            # One independent patch in each part of the crown. Sample the
            # active half-space, not the number of triangles tessellating it.
            held = []
            at = np.flatnonzero(bottom == k)
            order = at[np.argsort(gap[at], kind="stable")]
            nearest = found.height[at].min()
            if gap[order[0]] >= .02:
                order = at[np.argsort(found.height[at], kind="stable")]
            for m in order:
                if gap[m] >= .02 and (held or k % 10 < 4):
                    break
                if gap[m] >= .02 and found.height[m] > nearest+.15:
                    break
                if gap[m] >= .02 and found.normal[m, 1] < .6:
                    continue
                if any(np.linalg.norm(pt[m] - o) < 1.4 for o in held):
                    continue
                held.append(pt[m])
                first = self._which[u[m, 0]]
                idx = np.r_[ALL.index(first)*N+np.arange(N), ALL.index(k)*N+np.arange(N)]
                sigma = sd if gap[m] <= .02 else .35
                upper = np.einsum("i,ijk->jk", wa[m], J[u[m]])
                lower = np.einsum("i,ijk->jk", wb[m], J[l[m]])
                row = found.normal[m] @ np.c_[upper, -lower] / sigma
                H[np.ix_(idx, idx)] += np.outer(row, row)
                g[idx] += row * (.02-gap[m]) / sigma
                if len(held) == 6:
                    break
        return float(min(0., gap.min()))


def overlay(teeth: Teeth, s: Picture, p: np.ndarray, numbers: bool = True) -> np.ndarray:
    uv, z = s.see(s.placed(p, teeth.lower))
    H, W = s.img.shape[:2]
    big = cv2.resize(s.img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) if W < 1000 else s.img.copy()
    k = big.shape[1] / W
    ids = paint((uv + 0.5) * k - 0.5, z, teeth.quads, *big.shape[:2])
    lab = np.r_[np.where(teeth.under, 0, teeth.number), [-1]][ids]
    lab = np.where(lab < 0, 0, lab)
    e = np.pad(lab[1:] != lab[:-1], ((0, 1), (0, 0))) | np.pad(lab[:, 1:] != lab[:, :-1], ((0, 0), (0, 1)))
    big[e] = (20, 80, 255)
    if numbers:
        for t in np.unique(lab[lab > 0]):
            y, x = np.nonzero(lab == t)
            if len(y) > 600:
                cv2.putText(big, str(t), (int(x.mean()) - 11, int(y.mean()) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 30, 30), 2, cv2.LINE_AA)
    return big


@dataclass
class Mouthful:
    """Crowns and gum of both rows as the page and the checks take them, in metres with teeth together. Speaks like `mouth.Arches`, without its shape space."""

    p: np.ndarray
    quads: np.ndarray
    number: np.ndarray  # of the tooth, for every quad; 0 for gum and for what lies under it
    lower: np.ndarray
    enamel: np.ndarray  # 1 on a crown, 0 on gum
    crown: np.ndarray  # whose crown a point belongs to; 0 for gum
    past: np.ndarray  # share of the way from the gum line (0) to the edge or the cusps (1); 0 on gum
    far: np.ndarray  # millimetres from the gum's edge; 0 on a crown
    on: np.ndarray  # for the first lines of the gum's edge the crown's point that they lie on; -1 elsewhere
    line: np.ndarray  # which of those lines, from 0; 9 elsewhere
    under: np.ndarray  # points of a crown that lie under the gum

    @property
    def count(self) -> int:
        return len(self.p)

    @classmethod
    def of(cls, V: np.ndarray, scaffold: np.ndarray, quads: np.ndarray, enamel: np.ndarray, lower: np.ndarray, front: int = 21, back: int = 13) -> "Mouthful":
        """V: the numbers of all crowns. The rest: the model's own mesh as `mouth_fit` laid it, in metres, for the palate between and behind the teeth."""
        from .mouth_gum import build, palate

        T = Teeth(front, back)
        p = T.points(V)
        by = {k: p[T.slice(k)] for k in ALL}
        over = palate(scaffold * 1e3, quads, enamel, lower)
        who = [np.concatenate([np.full(len(by[k]), k) for k in ALL])]
        web = T.webs(V)
        P, Q, num, low, hard, past, far, n = [p], [T.quads, web], [np.where(T.under, 0, T.number), who[0][web[:, 0]]], [T.lower], [np.ones(len(p))], [], [np.zeros(len(p))], len(p)
        on, line = [np.full(len(p), -1)], [np.full(len(p), 9)]
        for k in ALL:
            c = T.crowns[k]
            n_, u, w = c.round_, len(c.UNDER), len(c.wall)
            t = c.points(V[ALL.index(k)], own=True)[:, 2]
            walls, rest_ = t[: (u + w) * n_].reshape(-1, n_), t[(u + w) * n_ :]
            if c.chews:  # no clear edge: a cusp is full of dentine
                share, last = 0.86 * np.clip((walls[u] - walls) / (walls[u] - walls[-1]), 0, 1), np.full(len(rest_), 0.86)
            else:
                share, last = np.clip((walls[u] - walls) / (walls[u] - walls[-1] + c.ROUND), 0, 1), np.ones(len(rest_))
            past.append(np.r_[share.ravel(), last])
        for row in ("upper", "lower"):
            g = build(T.crowns, V, by, row, over, scaffold=(scaffold * 1e3, quads, enamel, lower))
            m = len(g["points"])
            P.append(g["points"]), Q.append(g["quads"] + n), num.append(np.zeros(len(g["quads"]), int)), low.append(np.full(m, row == "lower"))
            hard.append(np.zeros(m)), who.append(np.zeros(m, int)), past.append(np.zeros(m)), far.append(g["far"])
            at = np.full(m, -1)
            i = np.flatnonzero(g["on"][:, 0] > 0)
            at[i] = [T.first[k] + T.crowns[k].gum_ring[j] for k, j in g["on"][i]]
            on.append(at), line.append(g["line"])
            n += m
        return cls(np.vstack(P) / 1e3, np.vstack(Q), np.concatenate(num), np.concatenate(low), np.concatenate(hard), np.concatenate(who), np.concatenate(past), np.concatenate(far), np.concatenate(on), np.concatenate(line), np.concatenate([*[T.crowns[k].ring_of < len(T.crowns[k].UNDER) for k in ALL], np.zeros(n - len(p), bool)]))

    EDGE = ((0.0, 0.48), (0.15, 0.36), (0.45, 0.17), (0.80, 0.03))  # for the lines of the gum's edge: how much of its own direction it keeps, and how far the tooth shows through

    SOFT = 0.62  # how much of a tooth's light is the row's rather than its own form's (web/lab/mouth/enamel.js, form)

    def lit(self, normal: np.ndarray, tone: np.ndarray, p: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The free edge of the gum is a fifth of a millimetre thin and lets light through: it takes the light and some of the colour of the enamel under it."""
        normal, tone = normal.copy(), tone.copy()
        out = (p - [axis[0], 0, axis[1]]) * [1, 0, 1]
        out /= np.maximum(1e-9, np.linalg.norm(out, axis=1, keepdims=True))
        for r, (own, through) in enumerate(self.EDGE):
            i = np.flatnonzero((self.line == r) & (self.on >= 0))
            tooth = normal[self.on[i]]
            faces = (tooth * out[i]).sum(1, keepdims=True)
            k = self.SOFT * np.clip(abs(faces) / 0.35, 0, 1)
            tooth = tooth * (1 - k) + out[i] * np.sign(faces) * k
            normal[i] = normal[i] * own + tooth / np.linalg.norm(tooth, axis=1, keepdims=True) * (1 - own)
            tone[i, 0] = through
        tone[self.under, 0] = 0  # nobody sees it, and to those who measure it is no tooth
        return normal / np.maximum(1e-9, np.linalg.norm(normal, axis=1, keepdims=True)), tone


def pictures(read: Path, root: Path, only=None) -> list[Picture]:
    """All pictures that `mouth_fit` left behind, those that show the bared teeth first. Films are small: they count a third, and are looked at twice as large."""
    rows, clear = [], {}
    for f in sorted(read.glob("*.json")):
        if f.with_name(f.stem + "_open.npz").is_file():
            rows += json.loads(f.read_text())
            z = np.load(f.with_name(f.stem + "_open.npz"))
            clear |= {k: z[k] for k in z.files}
    out = []
    for r in rows:
        if r["support"] > 1.3 or (only and r["name"] not in only):
            continue
        s = Picture.load(r, clear[r["name"]], root, scale=r.get("scale", 2.0) if r.get("film") else None)
        if r.get("film"):  # one film, one lens
            of = lambda q: q.get("of", q["name"]).rsplit("_", 1)[0]
            f = np.median([q["f"] for q in rows if q.get("film") and of(q) == of(r)])
            s.t, s.f, s.lens = s.t + [0, 0, s.t[2] * (f / r["f"] - 1)], s.f * f / r["f"], 0.5
        s.weight, s.first = r.get("weight", 0.35 if r.get("film") else 1.0 if r["used"] else 0.6), bool(r["used"])
        out.append(s)
    return sorted(out, key=lambda s: -s.first)


def solve(teeth: Teeth, seen: list[Picture], V: np.ndarray, log=print, *, filmed_edges=None, incidence=None) -> Fit:
    """The bared teeth first, then the cameras of all other pictures for that shape, then everything together."""
    first = Fit(teeth, [s for s in seen if s.first], V, log)
    first.filmed_edges = filmed_edges
    first.incidence = incidence
    for reach, within, n in ((1.4, 3, 3), (1.2, 5, 3), (1.0, 6, 3), (0.7, 7, 3)):
        for _ in range(n):
            first.round_(reach, within=within, bite=True, stability=.002)
    rest = [s for s in seen if not s.first]
    if rest:
        later = Fit(teeth, rest, first.V, log)
        for reach in (1.8, 1.6, 1.4, 1.1, 0.9):
            later.round_(reach, within=6, hold=True)
    all_ = Fit(teeth, seen, first.V, log)
    # The second pass adds pictures. Its prior is the same cast, not the
    # already adjusted first fit treated as an independent observation.
    all_.home = first.home.copy()
    all_.filmed_edges = filmed_edges
    all_.incidence = incidence
    for reach, n in ((0.9, 2), (0.7, 3), (0.5, 12)):
        for iteration in range(n):
            # Approach the pixel scale before reducing the trust region.
            stability = .002 if reach > .5 else .003 * 2**max(0, iteration-3)
            all_.round_(reach, bite=True, stability=stability)
    if filmed_edges is not None:
        from .mouth_incisal import refinement
        refine = refinement(teeth, teeth.points(all_.V), seen, filmed_edges)
        if refine is not None:
            for iteration in range(10):
                all_.round_(.50, bite=True, stability=.004*2**max(0, iteration-3), refine=refine)
    return all_


def main(args=None) -> int:
    from ...contract import ROOT

    cv2.setNumThreads(1)  # Parallelise over pictures, not over each scan line.

    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("name")
    a.add_argument("--read", type=Path, help="folder with the cameras and the model's fitted crowns")
    a.add_argument("--out", type=Path)
    a.add_argument("--edge-library", help="Validated speech page from the same performer")
    a.add_argument("--edge-track", type=Path, action="append", default=[],
                   help="Fitted multiview performance for exposed upper and lower incisor edges. Repeat for more takes.")
    a.add_argument("--without", default="", help="pictures to leave out, by the beginning of their names")
    o = a.parse_args(args)
    t0 = time.monotonic()
    home = ROOT / "workspace/studies/mouth/real" / o.name
    read, out = o.read or home / "seen", o.out or home / "crowns.json"
    z = np.load(read / "base_mesh.npz")
    teeth = Teeth()
    seen = [s for s in pictures(read, ROOT) if not any(s.name.startswith(k) for k in o.without.split(",") if k)]
    print(len(seen), "pictures", round(time.monotonic() - t0), "s", flush=True)
    evidence, projections = None, {}
    if o.edge_library:
        from .speech.replay import tracks
        import re
        owner = re.sub(r"-v\d+$", "", o.name)
        if o.edge_library not in (owner, o.name):
            raise ValueError("The incisor shots must be of the owner of the dental cast")
        fitted = o.name if o.edge_library != owner else None
        projections = tracks(owner, with_projection=True, actor=fitted)
        o.edge_track.extend(projections)
    calibration = []
    if o.edge_track:
        from .mouth_calibration import read as colours
        from .mouth_edges import Evidence
        edges = []
        for path in dict.fromkeys(o.edge_track):
            take = []
            seen_colour = colours(path, basis=projections.get(path), edges=take)
            if seen_colour is not None:
                calibration.append(seen_colour)
            edges.append(take)
        evidence = Evidence(z["jaw_pivot"] * 1000, edges)
    base = start(teeth, z["teeth"] * 1e3, z["quads"], z["number"])
    if evidence is not None:
        list(evidence.terms(teeth, teeth.points(base)))
        print("Cast compared with exposed edges", evidence.summary, flush=True)
    from .mouth import overlap
    ob, oj = overlap(SimpleNamespace(number=z["number"], quads=z["quads"]), z["teeth"])
    incidence = np.r_[-ob, oj] * 1.e3
    print("Bite on the dental scaffold", incidence, flush=True)
    fit = solve(teeth, seen, base, lambda *q: print(round(time.monotonic() - t0), "s", *q, flush=True), filmed_edges=evidence, incidence=incidence)
    if evidence is not None:
        list(evidence.terms(teeth, teeth.points(fit.V)))
        print("Fitted crowns compared with exposed edges", evidence.summary, flush=True)
    cams = {}
    for s in seen:
        R, t, f = s.camera()
        cams[s.name] = {"R": R.tolist(), "t": t.tolist(), "f": f, "centre": s.centre.tolist(), "size": list(s.img.shape[1::-1]), "low": [q.tolist() for q in s.placed(np.vstack([np.zeros(3), np.eye(3)]), np.ones(4, bool))], "jaw": s.jaw.tolist(), "pivot": s.pivot.tolist(), "move": s.move.tolist()}
    out.write_text(json.dumps({"names": NAMES, "numbers": ALL, "teeth": np.round(fit.V, 4).tolist(), "cameras": cams, "calibration": calibration, "filmed_edges": evidence.summary if evidence is not None else []}))
    p = teeth.points(fit.V)
    looks = out.with_suffix("")
    looks.mkdir(exist_ok=True)
    for s in seen:
        cv2.imwrite(str(looks / f"{s.name}.jpg"), overlay(teeth, s, p, False)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("written", out, round(time.monotonic() - t0), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
