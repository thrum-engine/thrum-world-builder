"""Teeth from pictures: the one set of teeth that explains every picture of a person.

Each picture gives named points from the landmark detector (skin, lips, and 22 points on the biting edges) and, at full
detail, the outlines of the enamel. Unknown are the person's 80 tooth-shape numbers and the place of the upper row in the
skull, shared by all pictures, and for each picture the camera, the expression and where the lower row is. The upper row
never moves in the skull, and both rows keep their shape: whatever a picture says against that is reported, not fitted.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from ...contract import ROOT
from ..sparse_multires import catmull_clark_operator
from .mouth import Arches, Dental, landmarks, spin, turned, turned_basis

FRONT = (15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35)  # teeth a smile can show
SEEN = FRONT + (16, 26, 46, 36)  # teeth a wide smile or an open mouth can show


KEPT = ROOT / "workspace/studies/mouth/read"  # what other models said about a picture or a face, so that they are asked once and never again


def kept(name: str, make) -> dict:
    """What `make` says, a dictionary of arrays, worked out once and then read from its file. A new body of a known person needs no detector then, and no machine that has one."""
    f = KEPT / f"{name}.npz"
    if not f.is_file():
        KEPT.mkdir(parents=True, exist_ok=True)
        half = f.with_name(f".{name}_{os.getpid()}.npz")
        np.savez_compressed(half, **make())
        half.replace(f)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def named(*a: np.ndarray) -> str:
    h = hashlib.sha1()
    for x in a:
        h.update(str(x.shape).encode()), h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()[:20]


class Moves:
    """Expressions as a few uncorrelated directions of unit size, learnt from the model's own expression sampler."""

    def __init__(self, adapter, at: np.ndarray, count: int = 40, draws: int = 40) -> None:
        def drawn() -> dict:
            sys.path.insert(0, str(ROOT / ".cache/gnm"))
            from gnm.shape.semantic_sampler import _EXPRESSION_DECODER_PATHS, Expression, ExpressionSampler

            net, rng = ExpressionSampler(next(iter(_EXPRESSION_DECODER_PATHS.values()))), np.random.default_rng(0)
            return {"psi": np.concatenate([np.asarray(net.sample_expression(e, draws, rng), float) for e in Expression])}

        psi = kept(f"faces_{draws}", drawn)["psi"]
        E = np.asarray(adapter.expression_basis)
        U, _, _ = np.linalg.svd(psi @ E[:, at].reshape(len(E), -1), full_matrices=False)
        self.psi = U[:, :count].T @ psi / np.sqrt(len(psi))
        self.basis = np.tensordot(self.psi, E, axes=(1, 0))  # (count, vertices, 3)


@dataclass
class Shot:
    """One picture. `crop` shows the mouth at full detail: its pixel is `scale * (pixel of the whole picture - corner)`."""

    name: str
    whole: np.ndarray
    crop: np.ndarray
    scale: float
    corner: tuple[float, float]
    f: float  # first guess of the focal length, in pixels of the whole picture
    together: bool = False  # teeth closed: all such pictures share one place of the lower row
    uv: np.ndarray = None
    sigma: np.ndarray = None
    occluded: np.ndarray | None = None

    def read(self) -> "Shot":
        def seen() -> dict:
            from ...verify.likeness.metrics import detect_glr_landmarks

            uv, sigma, _ = detect_glr_landmarks(self.whole)
            return {"uv": uv, "sigma": sigma}

        self.uv, self.sigma = (v for v in kept(f"face_{named(self.whole)}", seen).values())
        return self


@dataclass
class View:
    """What is solved for in one picture."""

    R: np.ndarray
    t: np.ndarray
    f: float
    z: np.ndarray
    low: np.ndarray
    fits: dict = field(default_factory=dict)


def _camera_rows(view: View, X: np.ndarray, cx: float, cy: float):
    """Pixels, and their change per metre in the head's axes and per step of the seven camera numbers (degrees, millimetres, 1% of f)."""
    q = X @ view.R.T + view.t
    x, y, z = q.T
    uv = np.stack([view.f * x / z + cx, view.f * y / z + cy], 1)
    D = np.zeros((len(X), 2, 3))
    D[:, 0, 0] = D[:, 1, 1] = view.f / z
    D[:, 0, 2], D[:, 1, 2] = -view.f * x / z**2, -view.f * y / z**2
    r = q - view.t
    o = np.zeros(len(X))
    turn = np.deg2rad(1) * np.stack([np.stack([o, -r[:, 2], r[:, 1]], 1), np.stack([r[:, 2], o, -r[:, 0]], 1), np.stack([-r[:, 1], r[:, 0], o], 1)], 2)
    C = np.concatenate([np.einsum("nij,njk->nik", D, turn), D * 1e-3, (uv - [cx, cy])[:, :, None] * 0.01], 2)
    return uv, D @ view.R, C


class Fit:
    def __init__(self, skin, dental: Dental, arches: Arches, x: np.ndarray, moves: Moves) -> None:
        """`x` is the resting character on the full model, with the model's mean teeth where they would be without pictures."""
        ad = skin.adapter
        self.dental, self.arches, self.x, self.moves = dental, arches, x, moves
        self.slot, self.at = landmarks(ad)
        to = np.full(len(x), -1)
        to[dental.index] = np.arange(len(dental.index))
        self.tooth = to[self.at]  # position in dental.index, or -1
        tongue = np.zeros(len(x), bool)
        tongue[dental.tongue] = True
        self.use = ~tongue[self.at]
        self.is_low = self.tooth >= len(dental.upper)
        self.S = S = len(arches.shapes)
        self.tau, self.up, self.bite = np.zeros(S), np.zeros(6), np.zeros(6)
        self.is_lip = (np.asarray(ad.vertex_groups["upper_lip"]) > 0.5)[self.at] | (np.asarray(ad.vertex_groups["lower_lip"]) > 0.5)[self.at]
        self.p0, self.fine0 = x[dental.index], arches.smooth(x[dental.index])
        n = len(dental.upper)
        self.cu, self.cl = self.p0[:n].mean(0), self.p0[n:].mean(0)
        from .mouth import Jaw

        self.jaw = Jaw.of(skin, x[skin.index])
        # Skin near the mouth, once subdivided, only to know what it hides.
        full = np.zeros(len(x), bool)
        full[skin.index] = True
        full &= np.linalg.norm(x - x[dental.index].mean(0) - [0, 0, 0.02], axis=1) < 0.065
        sock = np.asarray(ad.vertex_groups["mouth_sock"]) > 0.5
        q = ad.quads[(full & ~sock)[ad.quads].all(1)]
        self.lip_index = np.unique(q)
        k = np.full(len(x), -1)
        k[self.lip_index] = np.arange(len(self.lip_index))
        self.lip_P, self.lip_q = catmull_clark_operator(len(self.lip_index), k[q])

    # -- geometry ------------------------------------------------------------------------------------------------------
    def rows(self, view: View, fine: bool = True) -> np.ndarray:
        """Teeth of one picture, in the head's axes."""
        if fine:
            p, low = self.fine0 + self.arches.basis @ self.tau, self.arches.lower
        else:
            p, low = self.p0 + np.tensordot(self.tau, self.arches.shapes, axes=(0, 0)), np.arange(len(self.p0)) >= len(self.dental.upper)
        return np.where(low[:, None], turned(p, view.low, self.cl), turned(p, self.up, self.cu))

    # How far a lower row may lie from the jaw's own arc: across, up and forward in millimetres, then turns in degrees. People's centres of
    # turning differ by 7 mm in height, which at a wide opening is 2.5 mm forward or back.
    OFF_ARC = np.r_[1.2, 1.0, 2.5, 2.0, 2.0, 2.0]

    def arc(self, angles=np.arange(0.0, 40.0, 0.5)) -> np.ndarray:
        """Where the lower row lies as the jaw opens from the present bite, as the six numbers of `turned`."""
        R0, c = spin(np.deg2rad(self.bite[3:])), self.cl + self.bite[:3] * 1e-3
        out = []
        for a in angles:
            R, m = self.jaw.pose(a)
            out.append(np.r_[(R @ c + m - self.cl) * 1e3, np.rad2deg(Rotation.from_matrix(R @ R0).as_rotvec())])
        return np.array(out)

    def _off_arc(self, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Weights and distance that pull a lower row onto the arc and leave it free along it."""
        W = 1 / self.OFF_ARC
        A = self.arc() * W
        d = low * W - A
        k = int(np.clip((d**2).sum(1).argmin(), 1, len(A) - 2))
        u = A[k + 1] - A[k - 1]
        u /= np.linalg.norm(u)
        hold = np.eye(6) - np.outer(u, u)
        return W[:, None] * hold * W, (d[k] - (d[k] @ u) * u) / W

    def points(self, view: View) -> np.ndarray:
        X = self.x[self.at] + np.tensordot(view.z, self.moves.basis[:, self.at], axes=(0, 0))
        m = self.tooth >= 0
        X[m] = self.rows(view, False)[self.tooth[m]]
        return X

    # -- evidence ------------------------------------------------------------------------------------------------------
    def _named(self, view: View, shot: Shot, teeth: float, skin_mm: float):
        """Rows for the detector's points: (tau, up, camera, expression, low), residuals."""
        X = self.points(view)
        h, w = shot.whole.shape[:2]
        uv, D, C = _camera_rows(view, X, w / 2, h / 2)
        n, K, S = len(X), len(view.z), self.S
        J = np.zeros((n, 2, S + 6 + 7 + K + 6))
        m = self.tooth >= 0
        J[~m, :, S + 13 : S + 13 + K] = np.einsum("nij,knj->nik", D[~m], self.moves.basis[:, self.at[~m]])
        J[m, :, :S] = np.einsum("nij,knj->nik", D[m], self.arches.shapes[:, self.tooth[m]])
        u, l = m & ~self.is_low, m & self.is_low
        J[u, :, S : S + 6] = np.einsum("nij,njk->nik", D[u], turned_basis(X[u], self.cu))
        J[l, :, S + 13 + K :] = np.einsum("nij,njk->nik", D[l], turned_basis(X[l], self.cl))
        J[:, :, S + 6 : S + 13] = C
        r = shot.uv[self.slot] - uv
        mm = view.f / (X @ view.R.T + view.t)[:, 2] / 1000
        s = np.hypot(shot.sigma[self.slot], np.where(m, teeth, skin_mm) * mm)
        e = np.linalg.norm(r, axis=1) / s
        k = self.use / s / np.sqrt(1 + (e / 2.0) ** 2)  # far-off points lose their say
        return (J * k[:, None, None]).reshape(2 * n, -1), (r * k[:, None]).ravel()

    def paint(self, view: View, shot: Shot, fine: np.ndarray):
        """Which face shows at each crop pixel: teeth and gums by number, skin as -2, nothing as -1."""
        h, w = shot.whole.shape[:2]
        lip = self.lip_P @ (self.x[self.lip_index] + np.tensordot(view.z, self.moves.basis[:, self.lip_index], axes=(0, 0)))
        X, Q = np.vstack([fine, lip]), np.vstack([self.arches.quads, self.lip_q + len(fine)])
        q = X @ view.R.T + view.t
        uv = (np.stack([view.f * q[:, 0] / q[:, 2] + w / 2, view.f * q[:, 1] / q[:, 2] + h / 2], 1) - shot.corner) * shot.scale - 0.5
        P = uv[Q]
        a, b = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
        H, W = shot.crop.shape[:2]
        seen = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0) & (P[:, :, 0].max(1) > 0) & (P[:, :, 0].min(1) < W) & (P[:, :, 1].max(1) > 0) & (P[:, :, 1].min(1) < H)
        i = np.flatnonzero(seen)
        i = i[np.argsort(-q[Q[i], 2].mean(1))]
        img = np.full((H, W), -1, np.int32)
        for k, poly in zip(i.tolist(), np.rint(P[i]).astype(np.int32)):
            cv2.fillConvexPoly(img, poly, k)
        return img, uv

    def opening(self, shot: Shot, *, teeth: bool = False) -> np.ndarray:
        """Distance to the inner lip in pixels, zero outside the opening.

        When searching for enamel, treat intervening tissue as another
        boundary. Lip and expression measurements need the whole opening.
        """
        p = (shot.uv[self.slot][self.is_lip] - shot.corner) * shot.scale - 0.5
        up = (np.asarray(self.dental.adapter.vertex_groups["upper_lip"]) > 0.5)[self.at[self.is_lip]]
        c = (np.median(p[up], 0) + np.median(p[~up], 0)) / 2
        a, b = p[:, 0].min(), p[:, 0].max()
        xs = np.linspace(a, b, 25)
        half = (b - a) / 14
        top, bottom = [], []
        for x in xs:
            u, l = p[up & (abs(p[:, 0] - x) < half), 1], p[~up & (abs(p[:, 0] - x) < half), 1]
            top.append(u.max() if len(u) else np.nan), bottom.append(l.min() if len(l) else np.nan)
        top, bottom = np.array(top), np.array(bottom)
        ok = np.isfinite(top) & np.isfinite(bottom)
        m = np.zeros(shot.crop.shape[:2], np.uint8)
        poly = np.vstack([np.stack([xs[ok], top[ok]], 1), np.stack([xs[ok], bottom[ok]], 1)[::-1]])
        cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 1)
        if teeth and shot.occluded is not None:
            m[shot.occluded] = 0
        return cv2.distanceTransform(m, cv2.DIST_L2, 5)

    def enamel(self, shot: Shot, tooth: np.ndarray, other: np.ndarray, view: View, mm: float) -> np.ndarray:
        """Chance of enamel at each crop pixel, learnt from this very picture, so that no tooth colour is assumed."""
        img = cv2.GaussianBlur(shot.crop, (0, 0), 0.6).astype(float) / 255
        c = np.log(img + 0.04)
        F = np.stack([np.ones(c.shape[:2]), *c.transpose(2, 0, 1), c[..., 0] - c[..., 1], c[..., 1] - c[..., 2], c[..., 1] ** 2, (c[..., 0] - c[..., 1]) ** 2, (c[..., 1] - c[..., 2]) ** 2], -1)
        r = max(1, int(round(0.9 * mm)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        a, b = cv2.erode(tooth.astype(np.uint8), k) > 0, cv2.erode(other.astype(np.uint8), k) > 0
        if a.sum() < 50 or b.sum() < 50:
            return None
        X, y = np.vstack([F[a], F[b]]), np.r_[np.ones(a.sum()), np.zeros(b.sum())]
        w0 = np.r_[np.full(a.sum(), 0.5 / a.sum()), np.full(b.sum(), 0.5 / b.sum())] * 4000
        mu, sd = X.mean(0), X.std(0) + 1e-6
        mu[0], sd[0] = 0, 1
        X = (X - mu) / sd
        beta = np.zeros(X.shape[1])
        for _ in range(12):
            p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
            trust = np.where(abs(p - y) > 0.9, 0.1, 1.0) if _ > 5 else 1.0  # wrongly labelled pixels
            g = X.T @ (w0 * trust * (y - p)) - 0.5 * beta
            H = (X * (w0 * trust * p * (1 - p) + 1e-6)[:, None]).T @ X + 0.5 * np.eye(len(beta))
            beta += np.linalg.solve(H, g)
        return 1 / (1 + np.exp(-np.clip(((F - mu) / sd) @ beta, -30, 30)))

    def outlines(self, view: View, shot: Shot, reach_mm: float, within: int = 6, step: int = 3) -> dict | None:
        """Where the picture has the edges of the teeth, against where the present teeth put them. `within` counts teeth from the midline."""
        fine = self.rows(view)
        ids, uv = self.paint(view, shot, fine)
        nq = len(self.arches.quads)
        number = np.r_[self.arches.number, np.full(len(self.lip_q), -2), [-1]]
        lab = number[ids]
        deep = np.r_[(fine[self.arches.quads] @ view.R[2]).mean(1), np.zeros(len(self.lip_q) + 1)]  # how far from the camera each face lies
        z = (fine[self.arches.number.size and np.unique(self.arches.quads[self.arches.number == 11])] @ view.R.T + view.t)[:, 2].mean()
        mm = view.f / z / 1000 * shot.scale  # crop pixels per millimetre
        if not (z > 0.05 and mm > 1):  # from a bad start the camera can run away
            return None
        tooth, H, W = lab > 0, *lab.shape
        box = cv2.dilate(tooth.astype(np.uint8), np.ones((int(8 * mm),) * 2, np.uint8)) > 0
        clear_tooth = tooth if shot.occluded is None else tooth & ~shot.occluded
        e = self.enamel(shot, clear_tooth, ~tooth & box, view, mm)
        if e is None:
            return None
        grey = cv2.GaussianBlur(shot.crop, (0, 0), 0.7).astype(float)[..., 1] / 255
        skin = cv2.dilate((lab == -2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        far = np.minimum(cv2.distanceTransform((~skin).astype(np.uint8), cv2.DIST_L2, 3), self.opening(shot, teeth=True))
        clear = lambda q: far[np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1), np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1)] > 0.7 * mm
        out = {k: [] for k in ("quad", "n", "off", "w", "kind", "px", "number", "asked", "rim", "rim_number")}
        T = np.arange(-reach_mm * mm - 4, reach_mm * mm + 4.01, 0.5)
        for k in SEEN:
            m = (lab == k).astype(np.uint8)
            if m.sum() < 30 or k % 10 > within:
                continue
            soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.6)
            gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
            rim = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
            ys, xs = np.nonzero(rim)
            keep = ((xs + 2 * ys) % step == 0) & (xs > 6) & (ys > 6) & (xs < W - 7) & (ys < H - 7)
            ys, xs = ys[keep], xs[keep]
            n = -np.stack([gx[ys, xs], gy[ys, xs]], 1)
            L = np.linalg.norm(n, axis=1)
            ys, xs, n = ys[L > 1e-3], xs[L > 1e-3], (n / np.maximum(L, 1e-6)[:, None])[L > 1e-3]
            if not len(xs):
                continue
            rim_at = np.stack([xs, ys], 1) + 0.5 * n  # the edge lies half a pixel outside the last tooth pixel
            o = np.rint(np.stack([xs, ys], 1) + 2.6 * n).astype(int)
            other = ids[np.clip(o[:, 1], 0, H - 1), np.clip(o[:, 0], 0, W - 1)]
            beyond = number[other]
            # Where the neighbour stands in front, the line between them is its edge and says nothing about where this tooth ends.
            hidden = (beyond > 0) & (deep[ids[ys, xs]] - deep[np.where(beyond > 0, other, 0)] > 0.0006)
            S = rim_at[:, None] + T[None, :, None] * n[:, None]
            pe, pg = (map_coordinates(a, [S[..., 1], S[..., 0]], order=1, mode="nearest") for a in (e, grey))
            # Step from enamel to something else, or a dark line between two teeth.
            c = np.cumsum(np.pad(pe, ((0, 0), (1, 0))), 1)
            j = np.arange(6, len(T) - 6)
            stepv = (c[:, j + 1] - c[:, j - 5]) / 6 - (c[:, j + 7] - c[:, j + 1]) / 6
            d = max(3, int(round(0.5 * mm * 2)))
            jj = np.arange(d + 1, len(T) - d - 1)
            low = (pg[:, jj - 1] + pg[:, jj] + pg[:, jj + 1]) / 3
            valley = np.minimum(pg[:, jj - d], pg[:, jj + d]) - low
            valley = np.where(np.minimum(pe[:, jj - d], pe[:, jj + d]) > 0.5, valley, 0)  # enamel on both sides, or it is a lip
            is_tooth = beyond > 0
            pull = 0.12 / (reach_mm * mm)  # of two equal edges, the nearer one
            a = (stepv - pull * abs(T[j])[None]).argmax(1)
            b = (valley / (low + 0.1) - 0.5 * pull * abs(T[jj])[None]).argmax(1)
            i = np.arange(len(xs))
            off = np.where(is_tooth, T[jj][b], T[j][a])
            power = np.where(is_tooth, np.clip(valley[i, b] / (low[i, b] + 0.1) / 0.25, 0, 1), np.clip((stepv[i, a] - 0.3) / 0.4, 0, 1))
            sure = np.where(is_tooth, True, ((c[i, j[a] + 1] - c[i, j[a] - 5]) / 6 > 0.6) & ((c[i, j[a] + 7] - c[i, j[a] + 1]) / 6 < 0.4))
            seen = (beyond != -2) & clear(rim_at) & ~hidden
            own = (beyond != -2) & ~hidden
            out["asked"].append(seen), out["rim"].append(rim_at[own]), out["rim_number"].append(np.full(own.sum(), k))
            ok = (power > 0.12) & (abs(off) <= reach_mm * mm) & seen & sure & clear(rim_at + off[:, None] * n)
            q = ids[ys, xs]
            ok &= q < nq
            for key, val in (("quad", q), ("n", n), ("off", off), ("w", power), ("kind", np.where(is_tooth, 1, 0)), ("px", rim_at), ("number", np.full(len(xs), k))):
                out[key].append(val[ok])
        if not out["quad"]:
            return None
        out = {k: np.concatenate(v) for k, v in out.items()}
        inside = far > 0.7 * mm
        wrong = np.abs(e - tooth)[inside].mean() if inside.any() else 1.0  # share of the opening where enamel and prediction disagree
        return out | {"mm": mm, "fine": fine, "enamel": e, "labels": lab, "wrong": float(wrong), "far": far, "grey": grey}

    def _edges(self, view: View, shot: Shot, reach_mm: float, sd_mm: float, within: int = 6):
        found = self.outlines(view, shot, reach_mm, within)
        K, S = len(view.z), self.S
        if found is None:
            return np.zeros((0, S + 6 + 7 + K + 6)), np.zeros(0), None
        Q = self.arches.quads[found["quad"]]
        X = found["fine"][Q].mean(1)
        h, w = shot.whole.shape[:2]
        _, D, C = _camera_rows(view, X, w / 2, h / 2)
        n = found["n"] * shot.scale
        nD = np.einsum("ni,nij->nj", n, D)
        J = np.zeros((len(X), S + 6 + 7 + K + 6))
        low = self.arches.lower[Q[:, 0]]
        B = self.arches.basis[Q].mean(1)
        for m, z in ((~low, self.up), (low, view.low)):
            J[m, :S] = np.einsum("nj,njk->nk", nD[m] @ spin(np.deg2rad(z[3:])), B[m])
        J[~low, S : S + 6] = np.einsum("nj,njk->nk", nD[~low], turned_basis(X[~low], self.cu))
        J[low, S + 13 + K :] = np.einsum("nj,njk->nk", nD[low], turned_basis(X[low], self.cl))
        J[:, S + 6 : S + 13] = np.einsum("ni,nik->nk", n, C)
        r = found["off"]
        s = sd_mm * found["mm"]
        k = np.sqrt(found["w"]) / s / (1 + (r / (2.0 * s)) ** 2)
        return J * k[:, None], r * k, found

    # -- solving -------------------------------------------------------------------------------------------------------
    def start(self, shot: Shot) -> View:
        """Camera from the skull's points alone."""
        h, w = shot.whole.shape[:2]
        rig = np.isin(self.at, np.flatnonzero(np.linalg.norm(self.moves.basis, axis=2).max(0) < 0.004)) & (self.tooth < 0) & self.use
        X, u = self.x[self.at[rig]], shot.uv[self.slot][rig]
        K = np.array([[shot.f, 0, w / 2], [0, shot.f, h / 2], [0, 0, 1]], float)
        ok, r, t, _ = cv2.solvePnPRansac(X, u.astype(float), K, None, reprojectionError=0.012 * w, iterationsCount=200, flags=cv2.SOLVEPNP_SQPNP)
        r, t = cv2.solvePnPRefineLM(X, u.astype(float), K, None, r, t)
        return View(cv2.Rodrigues(r)[0], t.ravel(), shot.f, np.zeros(len(self.moves.basis)), np.zeros(6))

    # Longest lens, in picture widths: a head that fills the picture is then four metres away. Further off perspective no longer shows, distance
    # and lens cannot be told apart, and the camera would run away.
    LONGEST = 12.0

    def run(self, shots: list[Shot], *, plan=((None, 6), (1.6, 3), (1.0, 3), (0.6, 4)), edge_sd: float = 0.30, teeth_sd=(1.5, 5.0), skin_sd: float = 1.2, lens_sd: float = 10.0, up_sd=(1.2, 1.5), views: list[View] | None = None, log=None, frozen: bool = False, settled: bool = False, still: bool = False) -> list[View]:
        """Gauss-Newton over everything at once. `plan` lists (how far to look for an edge in mm, rounds, teeth from the midline).

         Order of unknowns: shape, upper row 6, shared bite 6, then per picture camera 7, expression, lower row 6."""
        views = views or [self.start(s) for s in shots]
        f0 = [s.f for s in shots]
        K = len(self.moves.basis)
        S = self.S
        n, per = S + 12, 7 + K + 6
        prior_up = 1 / np.r_[np.full(3, up_sd[0]), np.full(3, up_sd[1])] ** 2
        prior_low = 1 / np.r_[np.full(3, 8.0), np.full(3, 8.0)] ** 2
        prior_bite = 1 / np.r_[1.0, 2.5, 2.5, 3.0, 2.0, 2.0] ** 2
        for reach, rounds, *more in plan:
            for _ in range(rounds):
                N = n + per * len(shots)
                H, g = np.zeros((N, N)), np.zeros(N)
                d = np.r_[np.ones(S), prior_up, prior_bite]
                H[range(n), range(n)] = d
                g[:n] = -d * np.r_[self.tau, self.up, self.bite - self.up]  # the lower row is expected where the upper one is
                H[range(S, S + 6), range(S, S + 6)] += prior_bite
                H[range(S, S + 6), range(S + 6, S + 12)] = H[range(S + 6, S + 12), range(S, S + 6)] = -prior_bite
                g[S : S + 6] += prior_bite * (self.bite - self.up)
                for i, (v, s) in enumerate(zip(views, shots)):
                    if s.together:
                        v.low = self.bite.copy()
                    J, r = self._named(v, s, teeth_sd[reach is not None and s.together], skin_sd)  # they say which tooth is which; the outlines say where
                    if reach is not None:  # rows that already match in pictures with the teeth together stay where they are
                        Je, re, v.fits = self._edges(v, s, min(reach, 0.8) if settled and s.together else reach, edge_sd, *more)
                        J, r = np.vstack([J, Je]), np.r_[r, re]
                    J = np.hstack([J[:, : S + 6], J[:, -6:] * s.together, J[:, S + 6 : -6], J[:, -6:] * (not s.together)])
                    a = n + per * i
                    A, b = J.T @ J, J.T @ r
                    H[:n, :n] += A[:n, :n]
                    H[:n, a : a + per] += A[:n, n:]
                    H[a : a + per, :n] += A[n:, :n]
                    H[a : a + per, a : a + per] += A[n:, n:]
                    g[:n] += b[:n]
                    g[a : a + per] += b[n:]
                    end = v.f > 0.999 * self.LONGEST * s.whole.shape[1]  # there the lens stays, and the rest settles around it
                    d = np.r_[np.full(6, 1e-6), 1e6 if end else 1 / lens_sd**2, np.ones(K), prior_low if s.together else np.zeros(6)]
                    H[range(a, a + per), range(a, a + per)] += d
                    g[a : a + per] -= d * np.r_[np.zeros(6), 0.0 if end else 100 * np.log(v.f / f0[i]), v.z, np.zeros(6)]
                    if not s.together:  # an open jaw hangs on its joint
                        W, off = self._off_arc(v.low)
                        H[a + per - 6 : a + per, a + per - 6 : a + per] += W + 1e-4 * np.eye(6)
                        g[a + per - 6 : a + per] -= W @ off
                if frozen:  # known teeth: only camera, expression and jaw of these pictures
                    kept = S + 6 if any(s.together for s in shots) else n  # no open mouth says anything about the bite, and left free it would drift
                    g[:kept], H[:kept], H[:, :kept] = 0, 0, 0
                    H[range(kept), range(kept)] = 1
                if still:  # the camera and the expression stay as well: only the lower rows are looked for
                    for a in range(n, N, per):
                        q = slice(a, a + per - 6)
                        g[q], H[q], H[:, q] = 0, 0, 0
                        H[range(a, a + per - 6), range(a, a + per - 6)] = 1
                dz = np.linalg.solve(H, g)
                self.tau += dz[:S]
                self.up += dz[S : S + 6]
                self.bite += dz[S + 6 : S + 12]
                for i, (v, s) in enumerate(zip(views, shots)):
                    y = dz[n + per * i : n + per * (i + 1)]
                    dR = spin(np.deg2rad(y[:3]))
                    v.R, v.t = dR @ v.R, v.t + y[3:6] * 1e-3
                    v.f *= np.exp(0.01 * y[6])
                    far = v.f / (self.LONGEST * s.whole.shape[1])
                    if far > 1:
                        deep = v.R[2] @ self.cu
                        v.f, v.t[2] = v.f / far, (deep + v.t[2]) / far - deep
                    v.z = v.z + y[7 : 7 + K]
                    v.low = self.bite.copy() if s.together else v.low + y[7 + K :]
                if log:
                    log(reach, float(np.abs(dz[:S]).max()), views)
        # What stays free in shape and place once every picture's own unknowns are given up.
        keep, rest = np.arange(n), np.arange(n, N)
        self.H = H[np.ix_(keep, keep)] - H[np.ix_(keep, rest)] @ np.linalg.solve(H[np.ix_(rest, rest)], H[np.ix_(rest, keep)])
        return views

    def support(self, shots: list[Shot], views: list[View]) -> tuple[float, dict]:
        """How badly the pictures disagree with the present teeth: outlines missed plus enamel out of place, 0 to about 2. Lower is better."""
        out = {}
        for v, s in zip(views, shots):
            o = self.outlines(v, s, 0.5)
            if o is not None and o["asked"].sum() > 20:
                hit = (o["w"] * np.exp(-0.5 * (o["off"] / o["mm"] / 0.25) ** 2)).sum() / o["asked"].sum()
                out[s.name] = float((1 - hit) + 2 * o["wrong"]), int(o["asked"].sum())
        if not out:
            return float("inf"), {}
        w = np.array([b for _, b in out.values()], float)
        return float((np.array([a for a, _ in out.values()]) * w).sum() / w.sum()), {k: round(a, 2) for k, (a, _) in out.items()}

    def slide(self, shots: list[Shot], views: list[View], top: int = 3, span=(3.6, 3.0)) -> list[np.ndarray]:
        """Shifts of the lower row (across, up, in millimetres) that lay its outlines on dark lines and enamel edges, best first."""
        gx, gy = np.meshgrid(np.arange(-span[0], span[0] + 0.01, 0.3), np.arange(-span[1], span[1] + 0.01, 0.3))
        total, weight = np.zeros(gx.shape), np.zeros(gx.shape)
        for v, s in zip(views, shots):
            o = self.outlines(v, s, 0.5)
            if o is None:
                continue
            mm, g = o["mm"], (np.clip(o["grey"], 0, 1) * 255).astype(np.uint8)
            r = int(round(0.7 * mm)) * 2 + 1
            line = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) / (g + 25.0) / 0.25
            e = cv2.GaussianBlur(o["enamel"].astype(np.float32), (0, 0), 1.5)
            step = np.hypot(cv2.Sobel(e, cv2.CV_32F, 1, 0), cv2.Sobel(e, cv2.CV_32F, 0, 1)) / 1.2
            m = cv2.GaussianBlur(np.clip(np.maximum(line, step), 0, 1), (0, 0), 0.2 * mm) * (o["far"] > 0.5 * mm)
            p = o["rim"][o["rim_number"] > 30]
            if len(p) < 20:
                continue
            across = (v.R @ [1, 0, 0])[:2] * mm
            q = p[None, None] + gx[..., None, None] * across + gy[..., None, None] * (v.R @ [0, 1, 0])[:2] * mm
            at = [q[..., 1], q[..., 0]]
            total += map_coordinates(m, at, order=1, cval=0).sum(-1)
            weight += (map_coordinates((o["far"] > 0.5 * mm).astype(np.float32), at, order=1, cval=0) > 0.5).sum(-1) + 0.15 * len(p)
        score = total / np.maximum(weight, 1) - 0.004 * (gx + views[0].low[0] - self.up[0]) ** 2
        out = []
        for i in np.argsort(-score.ravel()):
            z = np.array([gx.flat[i], gy.flat[i]])
            if all(np.linalg.norm(z - y) > 1.2 for y in out):
                out.append(z)
            if len(out) == top:
                break
        return out

    def place_jaw(self, shot: Shot, view: View, log=None) -> View:
        """Finds the lower row in one picture with the teeth as they are, from several places."""
        copy = lambda v: View(v.R.copy(), v.t.copy(), v.f, v.z.copy(), v.low.copy())
        best, arc = None, self.arc()
        k = int((((arc - view.low) / self.OFF_ARC) ** 2).sum(1).argmin())
        starts = [view.low] + [arc[int(np.clip(k + 2 * z, 0, len(arc) - 1))] for z in (-6, -3, 0, 3, 6)]  # degrees more or less open
        for z in starts:
            v = copy(view)
            v.low = z.copy()
            v = self.run([shot], plan=((1.6, 3, 2), (1.2, 3, 4), (0.8, 2)), views=[v], frozen=True)[0]
            score, _ = self.support([shot], [v])
            if best is None or score < best[0]:
                best = score, v
        if log:
            log(f"jaw in {shot.name}", best[0], {})
        return best[1]

    # Two ways to match: outward from the midline, which holds when a row is wider or narrower than expected, or all teeth
    # at once, which holds when the front teeth of a row are hidden. Neither wins every time, so the pictures decide.
    PLANS = {"midline first": ((1.6, 3, 1), (1.6, 3, 2), (1.6, 3, 3), (1.4, 3, 4), (1.4, 3, 5), (1.4, 3, 6)), "all at once": ((1.6, 5), (1.0, 4))}

    def search(self, shots: list[Shot], log=None, **k) -> list[View]:
        """Use visible rows to solve the bite before posing obstructed views.

        The landmark detector reports positions for hidden lower teeth
        too. That prior can help place a free jaw. It must not move any
        crown in the shared cast. The later contour fit still has the
        unobstructed pixels in these photographs.
        """
        visible = [s for s in shots if s.occluded is None]
        if len(visible) == len(shots) or not any(s.together for s in visible):
            return self._search(shots, log, **k)
        clear = iter(self._search(visible, log, **k))
        information = self.H
        result = []
        lens = {"lens_sd": k["lens_sd"]} if "lens_sd" in k else {}
        for s in shots:
            if s.occluded is None:
                result.append(next(clear))
                continue
            v = self.run([s], plan=((None, 6),), teeth_sd=(1.5, 1.5), frozen=True, **lens)[0]
            v = self.place_jaw(s, v, log)
            result.extend(self.run([s], plan=((0.8, 3), (0.6, 2)), views=[v], frozen=True, **k))
        self.H = information
        return result

    def _search(self, shots: list[Shot], log=None, **k) -> list[View]:
        """Runs from two placements and with two ways of matching, and keeps what the pictures support best."""
        closed = [i for i, s in enumerate(shots) if s.together] or list(range(len(shots)))
        A = [shots[i] for i in closed]
        lens = {"lens_sd": k["lens_sd"]} if "lens_sd" in k else {}
        first = self.run(A, plan=((None, 5),), teeth_sd=(1e3, 1e3), **lens)
        base = self.tau.copy(), self.up.copy(), self.bite.copy()
        copy = lambda vs: [View(v.R.copy(), v.t.copy(), v.f, v.z.copy(), v.low.copy()) for v in vs]
        best = None

        def consider(name, views):
            nonlocal best
            score, each = self.support(A, views)
            if log:
                log(name, score, each)
            if best is None or score < best[0]:
                best = score, copy(views), self.tau.copy(), self.up.copy(), self.bite.copy(), name

        for start in ("model's place", "detector's place"):
            self.tau, self.up, self.bite = (b.copy() for b in base)
            placed = copy(first) if start == "model's place" else self.run(A, plan=((None, 5),), views=copy(first), **lens)
            state = self.tau.copy(), self.up.copy(), self.bite.copy()
            for name, plan in self.PLANS.items():
                self.tau, self.up, self.bite = (b.copy() for b in state)
                consider(f"{start}, {name}", self.run(A, plan=plan, views=copy(placed), **k))
        if A[0].together:
            kept = best
            for z in self.slide(A, kept[1]):
                if np.linalg.norm(z) > 0.7:
                    self.tau, self.up, self.bite = (b.copy() for b in kept[2:5])
                    self.bite[:2] += z
                    consider(f"lower row moved {np.round(z, 1)}", self.run(A, plan=((1.6, 3, 2), (1.4, 3, 4), (1.2, 2, 5), (1.2, 2, 6)), views=copy(kept[1]), **k))
        self.tau, self.up, self.bite = best[2:5]
        self.reached, self.start_used = best[0], best[5]
        views = self.run(A, plan=((0.8, 3), (0.6, 3)), views=best[1], **k)
        if A[0].together:  # what pictures leave open, a bite that closes decides
            views = self.close(A, views)
        done = dict(zip(closed, views))
        for i, s in enumerate(shots):
            if i not in done:
                v = self.run([s], plan=((None, 6),), teeth_sd=(1.5, 1.5), frozen=True, **lens)[0]
                done[i] = self.place_jaw(s, v, log)
        views = [done[i] for i in range(len(shots))]
        # Visible contours in open views can now correct the two rows.
        plan = ((2.4, 2), (1.6, 2), (0.8, 2), (0.5, 3)) if len(A) < len(shots) else ((0.8, 2), (0.5, 3))
        views = self.run(shots, plan=plan, views=views, settled=True, **k)
        if not A[0].together:
            return views
        views = self.close(shots, views)
        before, state = self.support(shots, views)[0], (self.tau.copy(), self.up.copy(), self.bite.copy(), self.H.copy(), self.met, copy(views))
        views = self.run(shots, plan=((0.8, 2), (0.5, 2)), views=self.behind(shots, views, log, **k), settled=True, **k)
        views = self.close(shots, views)
        after = self.support(shots, views)[0]
        if log:
            log("behind the canines", after, {"before": round(before, 3)})
        if after > before:
            self.tau, self.up, self.bite, self.H, self.met, views = state
        return self.mirrored(shots, views, log, **k)

    # Places tried for a tooth, in millimetres: towards the middle, up, forward.
    TRIED = np.stack(np.meshgrid(np.arange(-2, 7.01, 0.5), np.arange(-1.5, 1.51, 0.5), np.arange(-3, 6.01, 0.5), indexing="ij"), -1).reshape(-1, 3)

    def silhouette(self, view: View, shot: Shot, tooth: int, fine: np.ndarray, step: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Outline of one tooth as if nothing stood in front of it: crop pixels and outward normals."""
        h, w = shot.whole.shape[:2]
        c = fine[self.arches.quads[self.arches.number == tooth]] @ view.R.T + view.t
        P = (np.stack([view.f * c[..., 0] / c[..., 2] + w / 2, view.f * c[..., 1] / c[..., 2] + h / 2], -1) - shot.corner) * shot.scale - 0.5
        o = np.floor(P.min((0, 1))).astype(int) - 8
        W, H = np.ceil(P.max((0, 1))).astype(int) + 9 - o
        m = np.zeros((H, W), np.uint8)
        for poly in np.rint(P - o).astype(np.int32):
            cv2.fillConvexPoly(m, poly, 1)
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.6)
        gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
        ys, xs = np.nonzero((m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0) & (np.hypot(gx, gy) > 1e-3))
        keep = (xs + 2 * ys) % step == 0
        ys, xs = ys[keep], xs[keep]
        n = -np.stack([gx[ys, xs], gy[ys, xs]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return np.stack([xs, ys], 1) + o + 0.5 * n, n

    def behind(self, shots: list[Shot], views: list[View], log=None, say: float = 0.35, least: float = 0.35, **k) -> list[View]:
        """Lays the teeth behind the canines, outward one after the other.

        Pictures show them small, oblique and half hidden, so the nearest edge is often another tooth's and the fit slips by one. Seen from
        nearly two metres a tooth that moves only slides across the picture, so its outline can be tried in thousands of places. `say` is
        what half a millimetre of matched outline is worth against the shapes teeth usually have, `least` what a match by chance gives.
        """
        S, a = self.S, self.arches
        far, high = np.arange(-8, 8.01, 0.25), np.arange(-3, 3.01, 0.25)
        grid = np.stack(np.meshgrid(far, high), -1)
        inward = lambda t: np.array([-1 if t // 10 in (2, 3) else 1, 1, 1])
        for d in (4, 5, 6):
            self.run(shots, plan=((0.8, 1, d - 1),), views=views, settled=True, **k)
            loose = np.linalg.inv(self.H[:S, :S])
            teeth = [10 * q + d for q in (1, 2, 3, 4)]
            gain = {t: np.zeros(len(self.TRIED)) for t in teeth}
            for v, s in zip(views, shots):
                o = self.outlines(v, s, 0.5, d - 1)
                if o is None:
                    continue
                mm, g = o["mm"], (np.clip(o["grey"], 0, 1) * 255).astype(np.uint8)
                r = int(round(0.7 * mm)) * 2 + 1
                line = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) / (g + 25.0) / 0.25
                line = cv2.GaussianBlur(np.clip(line, 0, 1).astype(np.float32), (0, 0), 0.1 * mm)
                e = cv2.GaussianBlur(o["enamel"].astype(np.float32), (0, 0), 1.0)
                done = np.isin(o["labels"], [10 * q + i for q in (1, 2, 3, 4) for i in range(1, d)])  # nearer teeth hide this one
                free = ((o["far"] > 0.5 * mm) & (cv2.dilate(done.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)).astype(np.float32)
                for t in teeth:
                    p, n = self.silhouette(v, s, t, o["fine"])
                    q = p + grid[:, :, None] * mm
                    look = lambda im, q: cv2.remap(im, *(q[..., i].reshape(-1, q.shape[2]).astype(np.float32) for i in (0, 1)), cv2.INTER_LINEAR, borderValue=0).reshape(q.shape[:3])
                    best = np.zeros(q.shape[:3], np.float32)
                    for off in (-0.25, 0.0, 0.25):
                        c = q + off * mm * n
                        edge = np.clip((look(e, c - 0.35 * mm * n) - look(e, c + 0.35 * mm * n) - 0.2) / 0.6, 0, 1)
                        best = np.maximum(best, np.maximum(edge, look(line, c)))
                    score = ((look(free, q) > 0.5) * (best - least)).sum(2).astype(np.float32) * 4 * say / mm
                    R = v.R @ spin(np.deg2rad(self.up[3:] if t < 30 else v.low[3:]))
                    at = (self.TRIED * inward(t)) @ R.T[:, :2]
                    gain[t] += cv2.remap(score, *((at[:, i] - b[0]).astype(np.float32)[None] / 0.25 for i, b in enumerate((far, high))), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            rows, want, zero = [], [], int((self.TRIED**2).sum(1).argmin())
            for t in teeth:
                C = a.basis[np.unique(a.quads[a.number == t])].mean(0) * 1e3  # millimetres this crown moves with each unknown
                step = self.TRIED * inward(t)
                worth = gain[t] - 0.5 * np.einsum("ni,ij,nj->n", step, np.linalg.inv(C @ loose @ C.T + 0.05**2 * np.eye(3)), step)
                i = int(worth.argmax())
                if worth[i] > worth[zero] + 1.0:
                    rows.append(C), want.append(step[i])
                    if log:
                        log(f"tooth {t} moved {self.TRIED[i]} in, up, forward", worth[i] - worth[zero], {})
            if rows:
                C, y = np.vstack(rows), np.concatenate(want)
                self.tau = self.tau + loose @ C.T @ np.linalg.solve(C @ loose @ C.T + 0.15**2 * np.eye(len(C)), y)
            self.run(shots, plan=((1.0, 2, d), (0.8, 1, d)), views=views, **k)
        return views

    def crown(self, tooth: int) -> np.ndarray:
        """Middle of a crown in its own row's axes, metres."""
        i = np.unique(self.arches.quads[self.arches.number == tooth])
        return (self.fine0[i] + self.arches.basis[i] @ self.tau).mean(0)

    def uneven(self) -> dict:
        """How far each back tooth lies from the mirror image of its partner on the other side, in millimetres. People's arches are close to
        symmetrical, so several millimetres here say that one side was matched to the wrong teeth."""
        out = {}
        for right, left in ((10, 20), (40, 30)):
            flip = self._mirror(right, left)
            out |= {right + d: round(float(np.linalg.norm(flip(self.crown(left + d)) - self.crown(right + d)) * 1e3), 2) for d in (4, 5, 6)}
        return out

    def _mirror(self, right: int, left: int):
        """Mirror plane of a row, from its front six."""
        a, b = (np.array([self.crown(q + d) for d in (1, 2, 3)]) for q in (right, left))
        n = (b - a).sum(0) / np.linalg.norm((b - a).sum(0))
        m = (a + b).mean(0) / 2
        return lambda x: x - 2 * ((x - m) @ n) * n

    def mirrored(self, shots: list[Shot], views: list[View], log=None, **k) -> list[View]:
        """Tries the back teeth of each side as the mirror image of the other side's, and keeps what the pictures support best.

        Where a cheek hides them, back teeth are easily matched to the neighbour behind or in front, and then every one after it as well. That
        seldom happens on both sides at once."""
        S, a = self.S, self.arches
        copy = lambda vs: [View(v.R.copy(), v.t.copy(), v.f, v.z.copy(), v.low.copy()) for v in vs]
        keep = lambda vs: (self.tau.copy(), self.up.copy(), self.bite.copy(), self.H.copy(), self.met, copy(vs))
        back = [q + d for q in (10, 20, 30, 40) for d in (4, 5, 6)]
        best, state = self.support(shots, views)[0], keep(views)
        for good, bad in ((20, 10), (10, 20), (30, 40), (40, 30)):
            if max(v for t, v in self.uneven().items() if t // 10 in (good // 10, bad // 10)) < 1.0:
                continue
            flip, want = self._mirror(min(good, bad) if good < 30 else 40, max(good, bad) if good < 30 else 30), {t: self.crown(t) for t in back}
            want |= {bad + d: flip(want[good + d]) for d in (4, 5, 6)}
            now = self.run(shots, plan=((0.8, 1, 3),), views=copy(views), settled=True, **k)  # what the front teeth alone say
            loose = np.linalg.inv(self.H[:S, :S])
            C = np.vstack([a.basis[np.unique(a.quads[a.number == t])].mean(0) * 1e3 for t in back])
            y = np.concatenate([(want[t] - self.crown(t)) * 1e3 for t in back])
            self.tau = self.tau + loose @ C.T @ np.linalg.solve(C @ loose @ C.T + 0.15**2 * np.eye(len(C)), y)
            now = self.close(shots, self.run(shots, plan=((1.0, 2, 4), (0.8, 2, 5), (0.8, 2, 6), (0.5, 2)), views=now, settled=True, **k))
            score = self.support(shots, now)[0]
            if log:
                log(f"back teeth {bad} as {good} mirrored", score, {"best so far": round(best, 3)})
            if score < best - 0.002:
                best, state = score, keep(now)
            self.tau, self.up, self.bite, self.H, self.met, views = state[0].copy(), state[1].copy(), state[2].copy(), state[3].copy(), state[4], copy(state[5])
        return views

    def close(self, shots: list[Shot], views: list[View]) -> list[View]:
        """Moves shape and bite as little as the pictures' own certainty allows until the two rows meet."""
        from .mouth import settle

        S = self.S
        p = self.fine0 + self.arches.basis @ self.tau
        p = np.where(self.arches.lower[:, None], turned(p, self.bite, self.cl), turned(p, self.up, self.cu))
        keep = np.r_[np.arange(S), np.arange(S + 6, S + 12)]
        up = np.arange(S, S + 6)
        H = self.H[np.ix_(keep, keep)] - self.H[np.ix_(keep, up)] @ np.linalg.solve(self.H[np.ix_(up, up)], self.H[np.ix_(up, keep)])
        dt, dl, self.met = settle(self.arches, p, H=H + 1e-6 * np.eye(len(H)), loose=0.0015)
        self.tau, self.bite = self.tau + dt, self.bite + dl
        for v, s in zip(views, shots):
            if s.together:
                v.low = self.bite.copy()
        return views


def outline(fit: Fit, view: View, shot: Shot, fine: np.ndarray) -> np.ndarray:
    """Edges of every tooth and between teeth in one picture, lips ignored."""
    keep, fit.lip_q = fit.lip_q, np.zeros((0, 4), int)
    ids, _ = fit.paint(view, shot, fine)
    fit.lip_q = keep
    lab = np.r_[fit.arches.number, [-1]][ids]
    lab[lab < 0] = 0
    return np.pad(lab[1:] != lab[:-1], ((0, 1), (0, 0))) | np.pad(lab[:, 1:] != lab[:, :-1], ((0, 0), (0, 1)))


def seen_error(fit: Fit, shot: Shot, view: View, true_view: View, true_fine: np.ndarray, fine: np.ndarray | None = None) -> np.ndarray:
    """Millimetres from each true tooth outline visible between the lips to the nearest fitted one."""
    fine = fit.rows(view) if fine is None else fine
    a, b = outline(fit, true_view, shot, true_fine), outline(fit, view, shot, fine)
    z = (fine[: len(fine) // 2] @ view.R.T + view.t)[:, 2].mean()
    mm = view.f / z / 1000 * shot.scale
    inside = fit.opening(shot) > 0.3 * mm
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)[a & inside] / mm


def error(arches: Arches, p: np.ndarray, truth: np.ndarray, teeth=FRONT) -> dict:
    """How far teeth `p` are from the true ones, in millimetres, on the front faces of the teeth a smile can show.

    `centre` is how far each tooth is from its true place across the face and `depth` towards the camera, both with the row
    laid as well as possible on the true row; `row` is how far the row as a whole is from its true place in the skull.
    `skin_deep` is the distance between the two surfaces, `width` and `height` are single teeth.
    """
    from scipy.spatial import cKDTree

    out = {}
    q = arches.quads
    normal = np.cross(truth[q[:, 2]] - truth[q[:, 0]], truth[q[:, 3]] - truth[q[:, 1]])
    for row in (1, 2):
        ks = [k for k in teeth if (k < 30) == (row == 1)]
        mid = truth[np.unique(q[np.isin(arches.number, ks)])].mean(0) - [0, 0, 0.02]
        fq = np.isin(arches.number, ks) & (np.einsum("ij,ij->i", normal * [1, 0, 1], truth[q].mean(1) - mid) > 0.3 * np.linalg.norm(normal, axis=1) * np.linalg.norm(truth[q].mean(1) - mid, axis=1))
        i = np.unique(q[fq])
        a, b = p[i], truth[i]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        laid = (p - ca) @ R.T + cb
        near = cKDTree(laid[np.unique(q[np.isin(arches.number, ks)])]).query(b)[0]
        across, depth, width, high, edge = [], [], [], [], []
        for k in ks:
            j, f = np.unique(q[arches.number == k]), np.unique(q[fq & (arches.number == k)])
            o = truth[f].mean(0) - mid
            t = np.array([o[2], 0, -o[0]]) / np.hypot(o[0], o[2])
            e = laid[f].mean(0) - truth[f].mean(0)
            across.append(np.hypot(e @ t, e[1])), depth.append(abs(np.cross(t, [0, 1, 0]) @ e))
            width.append(abs(np.ptp(p[j] @ t) - np.ptp(truth[j] @ t))), high.append(abs(np.ptp(p[j, 1]) - np.ptp(truth[j, 1])))
            edge.append(abs((laid[j, 1].min() - truth[j, 1].min()) if row == 1 else (laid[j, 1].max() - truth[j, 1].max())))
        m = lambda x: float(np.mean(x) * 1e3)
        out["upper" if row == 1 else "lower"] = {"width": m(width), "height": m(high), "edge": m(edge), "centre": m(across), "depth": m(depth), "skin_deep": m(near), "row": float(np.linalg.norm(ca - cb) * 1e3), "row_turn": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))}
    return out
