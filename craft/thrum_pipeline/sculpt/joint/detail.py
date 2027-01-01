"""Surface detail on the subdivided skin, solved once from every view that can see each point."""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, splu

from ..sparse_multires import catmull_clark_operator, compute_vertex_normals, quads_to_triangles_adaptive
from .fit import State, _freeze, camera, through_lens, view_rotvec
from .model import Skin, View, raster
from .surface import graph_laplacian


class Fine:
    """Two Catmull-Clark levels over the skin (about 508,000 vertices)."""

    def __init__(self, skin: Skin, levels: int = 2) -> None:
        q, P = skin.quads, None
        for _ in range(levels):
            op, q = catmull_clark_operator(len(skin.index) if P is None else P.shape[0], q)
            P = op if P is None else op @ P
        self.P, self.quads = P.tocsr(), q
        self.tris = quads_to_triangles_adaptive(self.P @ skin.v0.numpy(), q).astype(np.int32)
        a, b = q.ravel(), np.roll(q, -1, 1).ravel()
        e = np.unique(np.sort(np.stack([a, b], 1), 1), axis=0)
        self.i, self.j = e[:, 0], e[:, 1]
        m = len(e)
        self.G = sparse.csr_matrix((np.concatenate([-np.ones(m), np.ones(m)]), (np.tile(np.arange(m), 2), np.concatenate([self.i, self.j]))), (m, self.P.shape[0]))
        hold = (skin.cavity | (skin.groups["eyes"] > 0.5)).astype(np.float64)
        self.free = np.clip(1.0 - self.P @ hold, 0, 1) ** 2
        self.free *= 1.0 - 0.75 * np.clip(self.P @ skin.hands.astype(np.float64), 0, 1)


def _sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    m = uv.astype(np.float32)
    n = 32000  # cv2.remap limits each side
    pad = -len(m) % n
    g = np.vstack([m, np.zeros((pad, 2), np.float32)]).reshape(-1, n, 2)
    out = cv2.remap(img, g, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(len(m) + pad, -1)[: len(m)]


def _sharp(fine: Fine, x: np.ndarray) -> np.ndarray:
    """Cosine of the angle between the two triangles meeting at each inner edge."""
    if not hasattr(fine, "hinge"):
        T = fine.tris
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
        o = np.lexsort((e[:, 1], e[:, 0]))
        same = np.flatnonzero((e[o][1:] == e[o][:-1]).all(1))
        face = np.tile(np.arange(len(T)), 3)[o]
        fine.hinge = face[same], face[same + 1], e[o][same]
    p = x[fine.tris]
    f = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    f /= np.maximum(1e-18, np.linalg.norm(f, axis=1, keepdims=True))
    a, b, _ = fine.hinge
    return (f[a] * f[b]).sum(1)


def _without_folds(fine: Fine, x: np.ndarray, n: np.ndarray, h: np.ndarray, limit: float = 50.0) -> tuple[np.ndarray, int]:
    """Ease relief back wherever it would crease the surface harder than `limit` degrees and the surface was not creased already."""
    before = _sharp(fine, x)
    keep, hit = np.ones(len(x)), np.zeros(len(x), bool)
    for _ in range(8):
        now = _sharp(fine, x + n * (h * keep)[:, None])
        bad = (now < np.cos(np.deg2rad(limit))) & (now < before - 0.02)
        if not bad.any():
            break
        spot = np.zeros(len(x))
        spot[fine.hinge[2][bad].ravel()] = 1.0
        hit |= spot > 0
        for _ in range(3):  # spread to neighbours, so the easing has no edge of its own
            near = np.zeros(len(x))
            np.maximum.at(near, fine.i, spot[fine.j])
            np.maximum.at(near, fine.j, spot[fine.i])
            spot = np.maximum(spot, 0.7 * near)
        keep *= 1.0 - 0.6 * spot
    return h * keep, int(hit.sum())


def _slow_turn(fine: Fine, L, area: np.ndarray, turn: np.ndarray, weight: np.ndarray, reach: float) -> np.ndarray:
    """A turn known at some fine points, spread smoothly over the skin and fading `reach` metres beyond them."""
    data = np.asarray(fine.P.T @ weight).ravel()
    H = (sparse.diags(10 * data + area) + reach**2 * L).tocsc()
    return fine.P @ splu(H).solve(10 * (fine.P.T @ (weight[:, None] * turn)))


def _between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation vectors that take unit vectors `a` to `b`."""
    c = np.cross(a, b)
    s = np.linalg.norm(c, axis=1)
    return c * (np.arctan2(s, (a * b).sum(1)) / np.maximum(1e-9, s))[:, None]


def _turned(n: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = n + np.cross(w, n)
    return out / np.maximum(1e-9, np.linalg.norm(out, axis=1, keepdims=True))


def solve_detail(skin: Skin, fine: Fine, views: list[View], st: State, *, base: np.ndarray | None = None, passes=((22.0, 1.6), (12.0, 1.2), (7.0, 0.8)), finest: float = 0.8, meet: float = 0.05, broad: float = 0.12, fine_reach: float = 0.025, order=None, log=print) -> np.ndarray:
    """Return the fine rest-space surface. Each pass is (screening length mm, displacement bound mm).

    Every point takes its normal from the first photograph in `order` that sees it well, and the next ones are turned
    smoothly to agree before they fill in beside it. Averaging them instead leaves a wobble wherever two disagree.
    """
    from .closeup import bones
    from .lock import ORDER, ramp

    rest0, joints = skin.rest(st.beta)
    x = fine.P @ (rest0 + st.offset).numpy().astype(np.float64) if base is None else base.copy()
    shape = x.copy()
    L = graph_laplacian(skin.quads, len(skin.index)).tocsr()
    centre = np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], dtype=np.float64)
    ax = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # Y-up to Z-up
    mats = {}
    for k, vw in enumerate(views):
        M, t = skin.blend(joints, view_rotvec(skin, st, k))
        A = (fine.P @ M.numpy().reshape(len(M), 9).astype(np.float64)).reshape(-1, 3, 3)
        U, _, Vt = np.linalg.svd(A)
        mats[vw.name] = (vw, A, fine.P @ (t.numpy().astype(np.float64) - centre), U @ Vt, _freeze(camera(st, vw, k)))
    # A close-up speaks only for the part it was made of: a head's may wear a collar, a hand's may pass in front of a hip.
    parts = {q: ramp(0.3, 0.7, fine.P @ bones(skin, q)) for q in {z.part for vw in views for z in vw.zooms}}
    head = ramp(0.3, 0.7, fine.P @ bones(skin, "head"))  # its landmarks place it to within a millimetre, so there the photographs are taken at their word
    for p, (reach, bound) in enumerate(passes):
        t0 = time.monotonic()
        n = compute_vertex_normals(x, fine.tris)
        e = x[fine.j] - x[fine.i]
        length = np.linalg.norm(e, axis=1)
        we = 1.0 / np.maximum(length, 2e-4)
        size = np.asarray(abs(fine.G).T @ (we * length**2)).ravel() / 2
        area = np.asarray(fine.P.T @ size).ravel() + 1e-12
        field, cover, front = np.zeros_like(x), np.zeros(len(x)), None
        for name in (n for n in order or ORDER if n in mats):
            vw, A, t, R, (r, u, tw, ppm, cx, cy) = mats[name]
            y = (np.einsum("nij,nj->ni", A, x) + t) @ ax.T
            ny = np.einsum("nij,nj->ni", R, n) @ ax.T
            y = through_lens(y, (r, u, tw, ppm, cx, cy), vw, float(st.lens))
            cam, (_, z) = raster(y, fine.tris, r, u, tw, ppm, cx, cy, vw.width, vw.height)
            uv, zc = cam.project(y)
            near = cv2.erode(z, np.ones((3, 3), np.uint8))
            inside = (uv[:, 0] > 1) & (uv[:, 0] < vw.width - 2) & (uv[:, 1] > 1) & (uv[:, 1] < vw.height - 2)
            face = ny @ tw
            zb = np.where(inside, _sample(near, uv)[:, 0], -1e3)
            seen = inside & (zc < zb + 0.004 + 0.004 * np.sqrt(1 - np.clip(face, 0, 1) ** 2)) & (face > 0.2)
            # Along an edge, sculpt and photograph can be a pixel or two apart, and there it shows the skin on the other side.
            step = cv2.dilate(z, np.ones((3, 3), np.uint8)) - near > 0.005
            apart = cv2.distanceTransform(1 - step.astype(np.uint8), cv2.DIST_L2, 3)
            clear = lambda d: np.clip((_sample(d.astype(np.float32), uv)[:, 0] - 2.0) / 6.0, 0, 1)
            claim = np.where(seen, ramp(0.25, 0.85, face) * clear(vw.inside) * np.maximum(clear(apart), head), 0.0)
            nt = _sample(vw.normal, uv).astype(np.float64)
            for z in vw.zooms:
                at = z.spots(uv, vw.height)
                ok = np.flatnonzero(((at > 1) & (at < z.normal.shape[0] - 2)).all(1) & (parts[z.part] > 0))
                g = _sample(z.weight, at[ok])[:, :1] * parts[z.part][ok, None]
                nt[ok] = nt[ok] * (1 - g) + _sample(z.normal, at[ok]) * g
            nt /= np.maximum(1e-9, np.linalg.norm(nt, axis=1, keepdims=True))
            photo = np.einsum("nji,nj->ni", R, (nt[:, :1] * r + nt[:, 1:2] * u + nt[:, 2:3] * tw) @ ax)
            photo /= np.maximum(1e-9, np.linalg.norm(photo, axis=1, keepdims=True))
            # Past about 45 degrees the photograph is showing something else at this pixel, not detail.
            claim *= ramp(0.6, 0.85, (photo * n).sum(1))
            claim = np.minimum(claim, fine.P @ (np.asarray(fine.P.T @ (claim * size)).ravel() / area) * 1.5)
            if cover.any():
                have = field / np.maximum(1e-9, np.linalg.norm(field, axis=1, keepdims=True))
                turn = _between(photo, have)
                trust = np.minimum(cover, claim) * size / (1 + ((turn**2).sum(1) / 0.45**2)) ** 2
                photo = _turned(photo, _slow_turn(fine, L, area, turn, trust, meet))
            share = (1 - cover) * claim
            field += share[:, None] * photo
            cover += share
        # The photographs agree with each other now. Their broad lean gives way to the sculpt, whose shape the edges fixed.
        field /= np.maximum(1e-9, np.linalg.norm(field, axis=1, keepdims=True))
        smooth = compute_vertex_normals(shape, fine.tris)
        turn = _between(field, smooth)
        field = _turned(field, _slow_turn(fine, L, area, turn, cover * size / (1 + ((turn**2).sum(1) / 0.45**2)) ** 2, broad))
        # Relief is only what the coarse skin is too coarse for. Anything wider was settled already, or could not be.
        field = _turned(field, _slow_turn(fine, L, area, _between(field, smooth), cover * size, fine_reach) * (1 - head[:, None]))
        conf = (head * np.clip(cover * 1.5, 0, 1) + (1 - head) * ramp(0.25, 0.85, cover)) * fine.free
        tgt = field * conf[:, None] + n * (1 - conf[:, None])
        tgt /= np.maximum(1e-9, np.linalg.norm(tgt, axis=1, keepdims=True))
        nt = tgt[fine.i] + tgt[fine.j]
        nb = n[fine.i] + n[fine.j]
        nt /= np.linalg.norm(nt, axis=1, keepdims=True)
        nb /= np.maximum(1e-9, np.linalg.norm(nb, axis=1, keepdims=True))
        slope = -np.einsum("ij,ij->i", e, nt) / np.maximum(0.35, np.einsum("ij,ij->i", nb, nt))
        slope += np.einsum("ij,ij->i", e, nb)  # keep the curvature the surface already has
        lam = size / (reach * 1e-3) ** 2
        lam *= 1.0 + 60.0 * (1.0 - conf)
        H = (fine.G.T @ sparse.diags(we) @ fine.G + sparse.diags(lam)).tocsr()
        h, info = cg(H, fine.G.T @ (we * slope), rtol=2e-4, maxiter=600, M=sparse.diags(1 / H.diagonal()))
        # Nothing narrower than the photographs can resolve: blur the relief over that many millimetres of skin.
        h, _ = cg((sparse.diags(size) + (finest * 1e-3) ** 2 * (fine.G.T @ sparse.diags(we) @ fine.G)).tocsr(), size * h, x0=h, rtol=1e-4, maxiter=300, M=sparse.diags(1 / size))
        b = bound * 1e-3
        h = b * np.tanh(h / b) * np.minimum(1.0, fine.free * 1.0)
        h, eased = _without_folds(fine, x, n, h)
        x = x + n * h[:, None]
        left = np.degrees(np.arccos(np.clip((compute_vertex_normals(x, fine.tris) * field).sum(1), -1, 1)))
        order_ = np.argsort(left)
        w = np.cumsum((size * (conf > 0.5))[order_])
        log(f"[detail {p}] {time.monotonic() - t0:.0f}s cg={info} h p50={np.median(abs(h)) * 1e3:.2f} p99={np.percentile(abs(h), 99) * 1e3:.2f}mm covered={float((conf > 0.5).mean()):.2f} eased={eased} off the shared normals by {left[order_][np.searchsorted(w, w[-1] / 2)]:.1f} deg")
    return x


def pose_fine(skin: Skin, fine: Fine, st: State, x_rest: np.ndarray, view: int | None = None) -> np.ndarray:
    _, joints = skin.rest(st.beta)
    M, t = skin.blend(joints, st.pose if view is None else view_rotvec(skin, st, view))
    centre = np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], dtype=np.float64)
    A = (fine.P @ M.numpy().reshape(len(M), 9).astype(np.float64)).reshape(-1, 3, 3)
    v = np.einsum("nij,nj->ni", A, x_rest) + fine.P @ (t.numpy().astype(np.float64) - centre)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
