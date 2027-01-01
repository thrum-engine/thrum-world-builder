"""Sculpt one photograph at a time, front first, and lock each before the next is added.

The front view is matched as closely as the mesh allows. From then on every point it can see may only slide along
that camera's own ray, and may not change the normals the camera sees. A later view therefore either moves a locked
point in depth, where the earlier photograph cannot tell, or shapes skin no earlier view saw well. It is then locked
in turn, and the next one is added, working round to the back.

The unknowns are the body's points in the front photograph's own pose. Bent joints crease a skinned body, so the start
is the resting body re-laid over the bent skeleton with its own curvature, not the skinned surface itself.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import cg, splu

from .fit import State, _freeze, camera, correspond
from .model import VIEW_ORDER, Skin, View, load_depth, raster, vertex_normals
from .newton import place
from .surface import _rows, frames, graph_laplacian
from .toes import region

ORDER = ("front", "front_west", "front_east", "above", "below", "west", "east", "back_west", "back_east", "back")


def ramp(lo: float, hi: float, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def facing(skin: Skin, x: np.ndarray) -> np.ndarray:
    """The way each triangle faces."""
    p = x[skin.tris]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return c / np.maximum(1e-14, np.linalg.norm(c, axis=1, keepdims=True))


def spacing(quads: np.ndarray, v: np.ndarray) -> np.ndarray:
    a, b = quads.ravel(), np.roll(quads, -1, 1).ravel()
    return np.bincount(a, np.linalg.norm(v[a] - v[b], axis=1), len(v)) / np.maximum(1, np.bincount(a, minlength=len(v)))


def lay_over(skin: Skin, st: State, k: int = 0, log=print) -> np.ndarray:
    """The resting body bent into view `k` without skinning creases, in world space."""
    rest = (skin.rest(st.beta)[0]).numpy().astype(np.float64)
    M, t = frames(skin, st, k)
    y = np.einsum("nij,nj->ni", M, rest) + t
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1.0, 1.0, 1.0]) @ Vt
    n = len(rest)
    L = graph_laplacian(skin.quads, n)
    deg = L.diagonal()
    A = sparse.diags(deg) - L
    for _ in range(12):  # share each bend out over the skin around it
        R = (A @ R.reshape(n, 9)).reshape(n, 3, 3) / deg[:, None, None]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    # Each edge keeps its resting direction and length, turned by the mean rotation of its two ends.
    a = skin.quads.ravel()
    b = np.roll(skin.quads, -1, 1).ravel()
    e = np.unique(np.sort(np.stack([a, b], 1), 1), axis=0)
    a, b = e.T
    edge = np.einsum("mij,mj->mi", (R[a] + R[b]) / 2, rest[b] - rest[a])
    G = sparse.csr_matrix((np.concatenate([-np.ones(len(a)), np.ones(len(a))]), (np.tile(np.arange(len(a)), 2), np.concatenate([a, b]))), (len(a), n))
    top = skin.lbs_w.numpy().max(1)
    hold = np.where(skin.hands, 0.02, 0.0002) + 0.5 * ramp(0.93, 0.999, top)
    we = sparse.diags(1.0 / np.maximum(1e-4, np.linalg.norm(rest[b] - rest[a], axis=1)) * 1e-3)
    H = (G.T @ we @ G + sparse.diags(hold)).tocsc()
    x = splu(H).solve(G.T @ (we @ edge) + hold[:, None] * y)
    moved = np.linalg.norm(x - y, axis=1) * 1e3
    log(f"[bend] skinning creases removed: moved p95 {np.percentile(moved, 95):.1f} mm, most {moved.max():.1f} mm")
    return x


def to_offset(skin: Skin, st: State, x: np.ndarray, k: int = 0) -> torch.Tensor:
    M, t = frames(skin, st, k)
    r = np.linalg.solve(M, (x - t)[:, :, None])[:, :, 0]
    return torch.as_tensor(r - skin.rest(st.beta)[0].numpy().astype(np.float64)).float()


class Sight:
    """One view of the current surface: the affine map to its pose, and which triangles it sees."""

    def __init__(self, skin: Skin, st: State, vw: View, k: int, x: np.ndarray, base: tuple[np.ndarray, np.ndarray]) -> None:
        M0, t0 = base
        Mk, tk = frames(skin, st, k)
        self.M = np.einsum("nij,njk->nik", Mk, np.linalg.inv(M0))
        self.t = tk - np.einsum("nij,nj->ni", self.M, t0)
        self.cam = r, u, tw, ppm, cx, cy = _freeze(camera(st, vw, k))
        y = self.y = np.einsum("nij,nj->ni", self.M, x) + self.t
        a0, b0 = (vw.middle[0] - cx) / ppm, -(vw.middle[1] - cy) / ppm
        m = 1 / (1 - float(st.lens) * (y @ tw)) - 1
        side = np.outer(r, r) + np.outer(u, u)
        self.Ms, self.ts = self.M + m[:, None, None] * (side @ self.M), self.t + m[:, None] * (self.t @ side - a0 * r - b0 * u)
        self.ys = np.einsum("nij,nj->ni", self.Ms, x) + self.ts
        self.vn = vertex_normals(torch.as_tensor(y), skin.tris_t).numpy()
        _, (tid, self.z) = raster(self.ys, skin.tris, r, u, tw, ppm, cx, cy, vw.width, vw.height)
        self.tid = tid
        hit = tid >= 0
        self.pixels = np.bincount(tid[hit], minlength=len(skin.tris)).astype(np.float64)
        p = y[skin.tris]
        f = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        self.face = f / np.maximum(1e-14, np.linalg.norm(f, axis=1, keepdims=True))
        self.facing = np.clip(self.face @ tw, 0, 1)
        # Seen whole, so a sliver peeping round an edge does not count. Shared with neighbours: small triangles cover few pixels.
        a, b = ((p[:, k] - p[:, 0]) @ np.stack([r, u], 1) for k in (1, 2))
        full = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * ppm**2
        T, n = skin.tris, len(y)
        have, could = (np.bincount(T.ravel(), np.repeat(a, 3), n) for a in (np.minimum(self.pixels, full + 1), np.where(self.face @ tw > 0, full, 0.0)))
        self.whole = np.clip(have / np.maximum(1.0, could), 0, 1)[T].mean(1)
        # Along an inner edge, sculpt and photograph can be a pixel or two apart, and there it shows the skin on the other side.
        box = np.ones((3, 3), np.uint8)
        apart = cv2.distanceTransform(1 - (cv2.dilate(self.z, box) - cv2.erode(self.z, box) > 0.009).astype(np.uint8), cv2.DIST_L2, 3)
        near = np.bincount(tid[hit], np.clip((apart[hit] * 1664 / vw.tall - 1.0) / 4.0, 0, 1), len(T)) / np.maximum(1, self.pixels)
        self.clear = np.where(skin.hands[T].any(1), 1.0, near)

    def claim(self, skin: Skin, spread: sparse.csr_matrix) -> np.ndarray:
        """How well this view knows each triangle, 0 to 1. It fades over a wide band, because a photograph knows least where skin turns away."""
        n = len(self.y)
        area = np.bincount(skin.tris.ravel(), np.repeat(self.facing * 0 + 1.0, 3), n)
        v = np.bincount(skin.tris.ravel(), np.repeat(ramp(0.25, 0.85, self.facing) * ramp(0.5, 0.9, self.whole) * self.clear, 3), n) / np.maximum(1, area)
        for _ in range(2):
            v = np.minimum(v, spread @ v) * 0.5 + 0.5 * (spread @ v)
        return v[skin.tris].mean(1)


def agree(skin: Skin, L: sparse.csr_matrix, x: np.ndarray, tri: np.ndarray, target: np.ndarray, face: np.ndarray, trust: np.ndarray, reach: float = 0.05) -> np.ndarray:
    """Turn a photograph's normals until they match what is locked where both see the skin, fading out `reach` metres beyond it.

    Two photographs of the same skin differ by a few degrees, slowly varying. Left alone that shows as a crease along
    the edge of the lock. The turn is smooth, so the new photograph keeps all of its own detail.
    """
    if trust.max(initial=0) < 0.05:
        return target
    c = np.cross(target, face)
    sine = np.linalg.norm(c, axis=1)
    angle = np.arctan2(sine, (target * face).sum(1))
    turn = c * (angle / np.maximum(1e-9, sine))[:, None]
    p = x[skin.tris]
    size = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    n = len(x)
    T = skin.tris[tri]
    w = np.repeat(trust * size[tri] / (1 + (angle / 0.45) ** 2) ** 2, 3) / 3
    data = np.bincount(T.ravel(), w, n)
    area = np.bincount(skin.tris.ravel(), np.repeat(size, 3), n) / 3 + 1e-12
    H = (sparse.diags(10 * data + area) + reach**2 * L).tocsc()
    rhs = np.stack([np.bincount(T.ravel(), w * np.repeat(turn[:, i], 3), n) for i in range(3)], 1) * 10
    field = splu(H).solve(rhs)[T].mean(1)
    out = target + np.cross(field, target)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def normal_rows(s: Sight, skin: Skin, tri: np.ndarray, target: np.ndarray, w: np.ndarray, start: int):
    """Both edges of each triangle lie in the plane its target normal gives."""
    T = skin.tris[tri]
    p = s.y[T]
    out = []
    for e in (1, 2):
        g = target / np.maximum(1e-4, np.linalg.norm(p[:, e] - p[:, 0], axis=1))[:, None]
        coef = np.zeros((len(T), 3, 3))
        coef[:, e] = np.einsum("mi,mij->mj", g, s.M[T[:, e]])
        coef[:, 0] = -np.einsum("mi,mij->mj", g, s.M[T[:, 0]])
        out.append((*_rows(T, coef, start), -((s.t[T[:, e]] - s.t[T[:, 0]]) * g).sum(1), w))
        start += len(T)
    return out, start


def outline_rows(s: Sight, skin: Skin, vw: View, x: np.ndarray, start: int, *, weight: float, reach: float, soft: float, rng, guard: float = 0.0):
    """The sculpt's edges in one view lie on the photograph's edges. `soft` is the miss in mm past which a pair counts for less."""
    c = correspond(skin, s.ys, s.vn, s.cam, vw, reach * vw.tall / 624, 200, rng)
    tri, bc, q, qn = (c[a].numpy().astype(np.int64 if a == "tri" else np.float64) for a in ("tri", "bc", "q", "n"))
    r, u, _, ppm, cx, cy = s.cam
    ax = (qn[:, :1] * r - qn[:, 1:] * u) * 1000.0
    coef = np.einsum("mk,mi,mkij->mkj", bc, ax, s.Ms[tri])
    goal = ((q[:, 0] - cx) * qn[:, 0] + (q[:, 1] - cy) * qn[:, 1]) * 1000.0 / ppm - np.einsum("mk,mi,mki->m", bc, ax, s.ts[tri])
    e = np.einsum("mkj,mkj->m", coef, x[tri]) - goal
    w = weight * c["w"].numpy() / len(e) / (1 + (e / soft) ** 2)
    if guard:  # skin may never stand out past an edge that is already locked
        w = np.where(e > 0, guard * weight / len(e), w)
    return (*_rows(tri, coef, start), goal, w), start + len(e), c["iou"], e


def landmark_rows(s: Sight, vw: View, x: np.ndarray, idx: np.ndarray, uv: np.ndarray, w: np.ndarray, start: int):
    """Named points of the face sit on the pixels where the photograph shows them."""
    r, u, _, ppm, cx, cy = s.cam
    one = np.zeros((len(idx), 3), np.int64) + idx[:, None]
    out = []
    for ax, centre, col, size in ((r * 1000.0, cx, 0, vw.width), (-u * 1000.0, cy, 1, vw.height)):
        coef = np.zeros((len(idx), 3, 3))
        coef[:, 0] = np.einsum("i,mij->mj", ax, s.Ms[idx])
        goal = (uv[:, col].astype(np.float64) * size - centre) * 1000.0 / ppm - s.ts[idx] @ ax
        e = (coef[:, 0] * x[idx]).sum(1) - goal
        out.append((*_rows(one, coef, start), goal, w / (1 + (e / 3.0) ** 2)))
        start += len(idx)
    return out, start


def load_depths(ws, views: list[View]) -> dict[str, np.ndarray]:
    return {vw.name: load_depth(ws, vw.name, vw.width, vw.height) for vw in views}


def scale_depth(raw: np.ndarray, have: np.ndarray, w: np.ndarray) -> np.ndarray:
    """A photograph's depth in the sculpt's own metres. Its scale and distance are unknown, its shape is the evidence."""
    a, b = 1.0, 0.0
    r = np.ones(len(raw))
    for _ in range(12):
        ww = w * r
        mx, my = (ww @ raw) / ww.sum(), (ww @ have) / ww.sum()
        a = float(np.clip((ww @ ((raw - mx) * (have - my))) / max(1e-12, ww @ (raw - mx) ** 2), 0.6, 1.6))
        b = my - a * mx
        r = 1 / (1 + ((a * raw + b - have) / 0.015) ** 2) ** 2
    return a * raw + b


def heal(skin: Skin, L: sparse.csr_matrix, x: np.ndarray, wrong: np.ndarray, frozen: np.ndarray, rings: int = 6) -> tuple[np.ndarray, int]:
    """Refill skin that bunched into a fold the photograph does not show, as a smooth patch between its healthy surroundings."""
    n = len(x)
    bad = np.zeros(n)
    bad[skin.tris[wrong].ravel()] = 1.0
    A = -L.copy()
    A.setdiag(0)
    near = bad
    for _ in range(rings):
        near = np.maximum(near, ((A @ near) > 0).astype(float))
    near[frozen | skin.cavity | skin.hands] = 0
    if not near.any():
        return x, 0
    D = sparse.diags(1.0 / L.diagonal()) @ L
    pin = np.where(near > 0, 1e-4, 1e6)
    H = (D.T @ D + sparse.diags(pin)).tocsc()
    return splu(H).solve(pin[:, None] * x), int(near.sum())


def steps_in(z: np.ndarray, near: int, jump: float) -> np.ndarray:
    """Pixels within `near` of a place where depth jumps by more than `jump` metres: one part of the body passing in front of another."""
    ok = np.isfinite(z)
    lo, hi = np.where(ok, z, 1e3).astype(np.float32), np.where(ok, z, -1e3).astype(np.float32)
    box = np.ones((3, 3), np.uint8)
    lo, hi = cv2.erode(lo, box), cv2.dilate(hi, box)
    edge = ok & (hi - lo > jump)
    return cv2.dilate(edge.astype(np.uint8), np.ones((2 * near + 1,) * 2, np.uint8)) > 0


def prepare(skin: Skin, start: np.ndarray, w_size: float, hands: float, memory: float) -> dict:
    """What holds the skin together where no photograph speaks: resistance to bending, to stretching and to sliding along itself."""
    n = len(start)
    L = graph_laplacian(skin.quads, n)
    spread = sparse.diags(1.0 / L.diagonal()) @ (sparse.diags(L.diagonal()) - L)
    B = sparse.kron((L.T @ L) * (1e6 / n), sparse.eye(3), format="csr")
    span = spacing(skin.quads, start)
    dense = np.clip(np.median(span[~skin.cavity]) / np.maximum(1e-4, span), 1.0, 8.0)
    stiff = sparse.diags(np.repeat(np.sqrt(np.where(skin.cavity, 40.0, dense * np.where(skin.hands, hands, 1.0))), 3))
    B = stiff @ B @ stiff
    S = sparse.eye(3 * n, format="csr") * (1e6 / n) * w_size
    # Neighbours resist moving apart, so depth no photograph fixes spreads out instead of tearing into a step.
    a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
    e = np.unique(np.sort(np.stack([a, b], 1), 1), axis=0)
    ln = np.maximum(3e-4, np.linalg.norm(start[e[:, 0]] - start[e[:, 1]], axis=1))
    we = np.where(skin.hands[e].all(1), 10.0, 1.0) * ln / ln.sum() / ln**2
    G = sparse.csr_matrix((np.concatenate([-np.ones(len(e)), np.ones(len(e))]), (np.tile(np.arange(len(e)), 2), np.concatenate([e[:, 0], e[:, 1]]))), (len(e), n))
    K = sparse.kron(G.T @ sparse.diags(we) @ G, sparse.eye(3), format="csr")
    g = skin.groups
    face_parts = np.asarray((g["eyes"] > 0.5) | (g["eye_sockets"] > 0.5))
    core = np.flatnonzero(skin.cavity) if skin.cavity.any() else np.arange(0)
    from scipy.spatial import cKDTree

    toes = region(skin)
    if len(core):
        face_parts |= cKDTree(start[core]).query(start)[0] < 0.012  # lids, lips and nostril rims are real creases
    # Faces have landmarks to slide to and hands were posed finger by finger, so both keep more freedom.
    head = np.asarray(skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint["head"]])).sum(1)
    along = np.where(skin.hands, 0.1, 1.0 - 0.97 * ramp(0.3, 0.9, head))
    keep = np.repeat(np.sqrt(np.maximum(memory, np.maximum(0.15 * ramp(0.3, 0.9, head), skin.hands))), 3)  # how far each part remembers its starting curvature
    return {"L": L, "spread": spread, "B": B, "S": S, "K": K, "along": along, "keep": keep, "face_parts": face_parts, "toes": toes[skin.tris].mean(1)}


def polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    U[..., -1] *= np.sign(np.linalg.det(U @ Vt))[..., None]
    return U @ Vt


def shape_term(skin: Skin, P: dict, start: np.ndarray, x: np.ndarray, field: np.ndarray | None, cover: np.ndarray | None, across: float, bare: float) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Each patch keeps the shape it has on the unfolded body, turned to where it now faces.

    Normals alone cannot tell a flat patch from one folded over on itself. `across` holds a patch's shape within its
    own plane, and `bare` holds its tilt as well where no photograph has a say.
    """
    T, n, spread = skin.tris, len(x), P["spread"]
    a, b = T[:, [0, 1, 2]].ravel(), T[:, [1, 2, 0]].ravel()
    e0, e = start[b] - start[a], x[b] - x[a]
    C = np.zeros((n, 9))
    outer = np.einsum("mi,mj->mij", e, e0).reshape(-1, 9)
    size0 = (e0**2).sum(1)
    for c in range(9):
        C[:, c] = np.bincount(a, outer[:, c], n) + np.bincount(b, outer[:, c], n)
    m0 = np.bincount(a, size0, n) + np.bincount(b, size0, n)
    for _ in range(4):  # a wider look, so one fold does not decide its own rotation
        C, m0 = C + spread @ C, m0 + spread @ m0
    C = C.reshape(n, 3, 3)
    R = polar(C)
    scale = np.clip(np.einsum("nij,nij->n", R, C) / np.maximum(1e-12, m0), 0.7, 1.4)
    Rt = polar(R[T].mean(1))
    st = scale[T].mean(1)
    p = start[T]
    f0 = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(f0, axis=1)
    nt = np.einsum("mij,mj->mi", Rt, f0 / np.maximum(1e-14, size[:, None]))
    share = size / size.sum() * np.where(skin.hands[T].all(1), 8.0, 1.0 + 15.0 * P["toes"])
    if field is None:
        N, own = nt, np.zeros(len(T))
    else:  # turn the patch the short way until it faces as the photographs say
        own = cover * (field * nt).sum(1).clip(0, 1)
        N = nt + own[:, None] * (field - nt)
        N /= np.maximum(1e-9, np.linalg.norm(N, axis=1, keepdims=True))
        c, d = np.cross(nt, N), (nt * N).sum(1)
        K = np.zeros((len(T), 3, 3))
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -c[:, 2], c[:, 1], -c[:, 0]
        K -= K.transpose(0, 2, 1)
        Rt = (np.eye(3) + K + (K @ K) / np.maximum(0.05, 1 + d)[:, None, None]) @ Rt
    NN = N[:, :, None] * N[:, None, :]
    W = (across * (np.eye(3) - NN) + (bare * (1 - own))[:, None, None] * NN) * share[:, None, None]
    W = np.repeat(W, 3, 0) / np.maximum(1e-7, size0)[:, None, None]
    goal = np.einsum("mij,mj->mi", np.repeat(Rt * st[:, None, None], 3, 0), e0)
    pull = np.einsum("mij,mj->mi", W, goal)
    rhs = np.stack([np.bincount(b, pull[:, c], n) - np.bincount(a, pull[:, c], n) for c in range(3)], 1).ravel()
    rows, cols, vals = [], [], []
    ij = np.arange(3)
    for u, v, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
        rows.append(np.broadcast_to(3 * u[:, None, None] + ij[None, :, None], W.shape).ravel())
        cols.append(np.broadcast_to(3 * v[:, None, None] + ij[None, None, :], W.shape).ravel())
        vals.append((sign * W).ravel())
    H = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (3 * n, 3 * n)).tocsr()
    return H, rhs


def solve_locked(skin: Skin, views: list[View], st: State, *, depths=None, w_depth: float = 0.05, stretch=(300.0, 100.0), trust=(4.0, 0.6), landmarks=None, marks=None, rounds: int = 7, front_rounds: int = 15, bend=(4.0, 0.4), later_bend=(1.0, 0.4),
                 w_normal: float = 2500.0, w_outline: float = 1.0, w_slide: float = 60.0, w_keep: float = 6000.0, w_landmark: float = 0.4, w_size: float = 0.0005,
                 hands: float = 30.0, order=ORDER, healing=(), w_along: float = 10.0, memory: float = 0.02, across: float = 60.0, bare: float = 60.0, guard: float = 12.0, meet: float = 0.05, each=None, debug=False, log=print) -> tuple[State, list[dict]]:
    n = len(skin.index)
    order = tuple(o for o in order if o in {vw.name for vw in views})
    # The front photograph sets the sculpting pose, so its limbs go exactly where it shows them.
    st = place(skin, st, views, 0, landmarks=landmarks, marks=marks, rounds=8, free=30.0)
    x = lay_over(skin, st, 0, log)
    start = x.copy()
    P = prepare(skin, start, w_size, hands, memory)
    L, spread, B, S, K, along, keep, face_parts = (P[a] for a in ("L", "spread", "B", "S", "K", "along", "keep", "face_parts"))
    locks: list[dict] = []
    record = []
    t0 = time.monotonic()
    rng = np.random.default_rng(1)
    st = State(st.beta, st.pose, st.view_pose.clone(), st.cam.clone(), to_offset(skin, st, x), st.lens)
    for stage, name in enumerate(order):
        k = VIEW_ORDER.index(name)
        vw = views[k]
        if stage:
            sure = np.zeros(n)
            for lk in locks:
                sure = np.maximum(sure, lk["vertex"])
            st = place(skin, st, views, k, landmarks=landmarks, marks=marks, sure=sure)
        base = frames(skin, st, 0)
        total = front_rounds if stage == 0 else rounds
        iou = deg = float("nan")
        origin = x.copy()  # later views bend the sculpt so far, not the body it began from
        for it in range(total):
            f = it / max(1, total - 1)
            lo, hi = bend if stage == 0 else later_bend
            wb = lo * (hi / lo) ** f
            blocks, m0 = [], 0
            s = Sight(skin, st, vw, k, x, base)
            if stage == 0 and it % 3 == 0:  # an estimator's slight overall lean would add up to centimetres from head to foot
                correspond(skin, s.ys, s.vn, s.cam, vw, 20.0, 40000, rng, True)
            r, u, tw, ppm, cx, cy = s.cam
            # What earlier views already know, triangle by triangle.
            known = np.zeros(len(skin.tris))
            for lk in locks:
                known = np.maximum(known, lk["claim"])
            # Outlines: the new photograph's, and every locked one's so nothing new pokes out behind it.
            row, m0, iou, _ = outline_rows(s, skin, vw, x, m0, weight=w_outline, reach=16.0 - 9.0 * f, soft=14.0 - 8.0 * f, rng=rng)
            blocks.append(row)
            for lk in locks:
                lk["sight"] = Sight(skin, st, views[lk["k"]], lk["k"], x, base)
                row, m0, _, _ = outline_rows(lk["sight"], skin, views[lk["k"]], x, m0, weight=2.0 * w_outline, reach=6.0, soft=8.0, rng=rng, guard=guard)
                blocks.append(row)
            # The new photograph's normals, wherever no locked view already sees the skin well.
            hit = (s.tid >= 0) & vw.mask & (vw.inside > 2.5)
            grain = vw.tall / 2496
            over = steps_in(np.where(s.tid >= 0, s.z, np.nan), max(1, round(2 * grain)), 0.006 / grain)
            true_over = steps_in(depths[name], round(12 * grain), 0.004 / grain) if depths is not None else np.zeros_like(over)
            false_over = over & hit & ~true_over
            hit &= ~over  # an outline inside the body is one pixel of truth between two surfaces, and normals there belong to neither
            ids = s.tid[hit]
            cnt = np.bincount(ids, minlength=len(skin.tris)).astype(np.float64)
            want = np.stack([np.bincount(ids, vw.normal[..., c][hit], len(skin.tris)) for c in range(3)], 1)
            tri = np.flatnonzero((cnt > 0) & ~skin.cavity[skin.tris].any(1))
            nw = want[tri] @ np.stack([r, u, tw])
            nw /= np.maximum(1e-9, np.linalg.norm(nw, axis=1, keepdims=True))
            if locks and meet:
                nw = agree(skin, L, x, tri, nw, s.face[tri], known[tri] * s.claim(skin, spread)[tri], meet)
            a2 = ((s.face[tri] - nw) ** 2).sum(1)
            # Weighed by skin area, not by pixels: otherwise a triangle escapes its evidence by turning edge-on.
            if stage == 0 and it in healing:
                far = np.zeros(len(skin.tris), bool)
                far[np.unique(s.tid[false_over])] = True
                x, count = heal(skin, L, x, np.flatnonzero(far), face_parts)
                origin = x.copy()
                st.offset = to_offset(skin, st, x)
                log(f"   refilled {count} points of folded skin ({int(false_over.sum())} px, {int(true_over.sum())} px of true overlap)")
                continue
            soft = trust[0] * (trust[1] / trust[0]) ** f if stage == 0 else 0.25
            size = cnt[tri] * np.clip(nw @ tw, 0.1, 1) / np.clip(s.facing[tri], 0.1, 1)
            w = size * (soft / (soft + a2)) ** 2 * (1 - known[tri]) * (1 - P["toes"][tri])
            deg = float(np.degrees(np.median(np.repeat(2 * np.arcsin(np.sqrt(a2) / 2), np.minimum(cnt[tri], 50).astype(int)))))
            got, m0 = normal_rows(s, skin, tri, nw, w * w_normal / cnt[tri].sum(), m0)
            blocks += got
            if depths is not None:
                z = np.where(hit, depths[name], np.nan)
                good = np.isfinite(z)
                num = np.bincount(s.tid[good], minlength=len(skin.tris)).astype(np.float64)
                td = np.flatnonzero((num > 0) & (s.whole > 0.6) & ~skin.cavity[skin.tris].any(1))
                raw = np.bincount(s.tid[good], z[good], len(skin.tris))[td] / num[td]
                mid = s.y[skin.tris[td]].mean(1) @ tw
                goal = scale_depth(raw, mid, num[td])
                err = (goal - mid) * 1000.0
                coef = np.einsum("i,mkij->mkj", tw * 1000.0 / 3, s.M[skin.tris[td]])
                blocks.append((*_rows(skin.tris[td], coef, m0), goal * 1000.0 - (s.t[skin.tris[td]] @ tw).mean(1) * 1000.0, w_depth * num[td] / num[td].sum() * (1 - 0.7 * known[td]) / (1 + (err / 10.0) ** 2)))
                m0 += len(td)
            if landmarks and name in landmarks:
                idx, uv, lw = (z.numpy() for z in landmarks[name])
                share = np.ones(len(idx))
                if locks:
                    seen_v = np.zeros(n)
                    np.maximum.at(seen_v, skin.tris.ravel(), np.repeat(known, 3))
                    share = 1 - seen_v[idx]
                rows, m0 = landmark_rows(s, vw, x, idx, uv, w_landmark * share * lw / lw.sum(), m0)
                blocks += rows
            # Locks: a point an earlier view sees slides along that view's ray, and its triangles keep the normal seen there.
            for lk in locks:
                sl = lk["sight"]
                rr, uu = sl.cam[0], sl.cam[1]
                idx = np.flatnonzero(lk["vertex"] > 0.02)
                one = np.zeros((len(idx), 3), np.int64) + idx[:, None]
                for ax in (rr * 1000.0, uu * 1000.0):
                    coef = np.zeros((len(idx), 3, 3))
                    coef[:, 0] = np.einsum("i,mij->mj", ax, sl.Ms[idx])
                    blocks.append((*_rows(one, coef, m0), lk["at"][idx] @ ax - sl.ts[idx] @ ax, w_slide * lk["vertex"][idx] / n))
                    m0 += len(idx)
                tl = np.flatnonzero(lk["claim"] * (1 - P["toes"]) > 0.02)
                got, m0 = normal_rows(sl, skin, tl, lk["face"][tl], w_keep * lk["claim"][tl] * lk["pixels"][tl] / lk["pixels"].sum(), m0)
                blocks += got
            rows, cols, vals, rhs, wts = (np.concatenate(z) for z in zip(*blocks))
            A = sparse.csr_matrix((vals, (rows, cols)), (m0, 3 * n))
            reg = wb * B + S + stretch[0] * (stretch[1] / stretch[0]) ** f * K
            # Move skin in or out, not along itself: sliding is what bunches it into folds.
            vn = vertex_normals(torch.as_tensor(x), skin.tris_t).numpy()
            free_v = np.ones(n)
            for lk in locks:
                free_v = np.minimum(free_v, 1 - lk["vertex"])
            block = (np.eye(3) - vn[:, :, None] * vn[:, None, :]) * (w_along * along * free_v * 1e6 / n)[:, None, None]
            F = sparse.bsr_matrix((block, np.arange(n), np.arange(n + 1)), (3 * n, 3 * n)).tocsr()
            Q, pull = shape_term(skin, P, start, x, None, None, across, bare)
            H = (A.T @ sparse.diags(wts) @ A + reg + F + Q).tocsr()
            if debug:
                log(f"   {it} deg {deg:.2f}")
            d, info = cg(H, A.T @ (wts * (rhs - A @ x.ravel())) - keep * (reg @ (keep * (x - origin).ravel())) + pull - Q @ x.ravel(), rtol=1e-3, maxiter=600, M=sparse.diags(1 / H.diagonal()))
            d = d.reshape(-1, 3)
            size = np.linalg.norm(d, axis=1)
            x = x + d * min(1.0, 0.04 / max(1e-9, float(size.max())))  # one factor for all: a limit per point leaves a crease where it starts
            if debug:
                log(f"      moved p50 {np.median(size) * 1e3:.1f} max {size.max() * 1e3:.1f}")
            st.offset = to_offset(skin, st, x)
            if stage == 0 and it in (3, 7):
                st0 = place(skin, st, views, k, landmarks=landmarks, rounds=2, free=1e-3)  # camera only: the front pose is the sculpting pose
                st.cam = st0.cam
        s = Sight(skin, st, vw, k, x, base)
        claim = s.claim(skin, spread)
        vertex = np.zeros(n)
        np.maximum.at(vertex, skin.tris.ravel(), np.repeat(claim, 3))
        drift = []
        for lk in locks:
            sl = Sight(skin, st, views[lk["k"]], lk["k"], x, base)
            on = lk["claim"] > 0.5
            turn = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(sl.face[on] - lk["face"][on], axis=1) / 2, 0, 1)))
            slid = np.linalg.norm((sl.ys - lk["at"])[lk["vertex"] > 0.5] @ np.stack([sl.cam[0], sl.cam[1]], 1), axis=1) * 1e3
            drift.append((ORDER[len(drift)], round(float(np.percentile(turn, 90)), 2), round(float(np.percentile(slid, 90)), 2)))
        locks.append({"k": k, "claim": claim, "vertex": vertex, "at": s.ys.copy(), "face": s.face.copy(), "pixels": s.pixels.copy()})
        record.append({"view": name, "iou": iou, "normal_deg": deg, "locked_views": [{"view": a, "turned_deg_p90": b, "slid_mm_p90": c} for a, b, c in drift]})
        log(f"[lock {stage + 1:2d}] {name:10s} iou {iou:.3f} normals {deg:.1f} deg | cg {info} | earlier views turned {max([a[1] for a in drift], default=0):.1f} deg, slid {max([a[2] for a in drift], default=0):.2f} mm (p90) | {time.monotonic() - t0:.0f}s")
        if each:
            each(name, st)
    return st, record


def photo_normals(s: Sight, skin: Skin, vw: View, clear: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle's mean normal in the photograph, in the sculpting pose, and how many pixels it rests on."""
    r, u, tw = s.cam[:3]
    hit = (s.tid >= 0) & vw.mask & (vw.inside > 2.5)
    grain = vw.tall / 2496
    hit &= ~steps_in(np.where(s.tid >= 0, s.z, np.nan), max(1, round(2 * grain)), 0.006 / grain)
    if clear is not None:
        hit &= ~clear
    ids = s.tid[hit]
    count = np.bincount(ids, minlength=len(skin.tris)).astype(np.float64)
    n = np.stack([np.bincount(ids, vw.normal[..., c][hit], len(skin.tris)) for c in range(3)], 1) @ np.stack([r, u, tw])
    U, _, Vt = np.linalg.svd(s.M[skin.tris].mean(1))
    n = np.einsum("mji,mj->mi", U @ Vt, n)
    return n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True)), count


def fuse(skin: Skin, views: list[View], sights: dict, x: np.ndarray, L: sparse.csr_matrix, spread: sparse.csr_matrix, *, depths=None, order=ORDER, meet: float = 0.05):
    """One normal for each triangle from all the photographs, the earliest view that sees it well on top.

    Each photograph is turned smoothly to agree with those above it before it is laid underneath, so no edge shows.
    """
    m = len(skin.tris)
    field, cover = np.zeros((m, 3)), np.zeros(m)
    for name in order:
        k = VIEW_ORDER.index(name)
        s, vw = sights[k], views[k]
        n, count = photo_normals(s, skin, vw)
        claim = s.claim(skin, spread) * (count > 0)
        tri = np.flatnonzero(claim > 0.005)
        t = n[tri]
        if cover.any():
            have = field[tri] / np.maximum(1e-9, np.linalg.norm(field[tri], axis=1, keepdims=True))
            t = agree(skin, L, x, tri, t, have, np.where(cover[tri] > 0.05, cover[tri] * claim[tri], 0.0), meet)
        share = (1 - cover[tri]) * claim[tri]
        field[tri] += share[:, None] * t
        cover[tri] += share
    return field / np.maximum(1e-9, np.linalg.norm(field, axis=1, keepdims=True)), cover


def bridge(skin: Skin, L: sparse.csr_matrix, start: np.ndarray, field: np.ndarray, cover: np.ndarray, reach: float = 0.012) -> np.ndarray:
    """Carry the photographs' normals across skin they hardly see.

    Every photograph is at its worst where skin turns away from it, and two of them can meet there with a jump, over the
    crown for instance. So what they add to the body's own normals is kept where they see well and runs smoothly between.
    """
    T, n = skin.tris, len(start)
    p = start[T]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = 0.5 * np.linalg.norm(c, axis=1)
    own = 0.5 * c / np.maximum(1e-14, size[:, None])
    sure = (cover / (1.02 - cover)) ** 2 * size
    add = np.where(cover[:, None] > 0.005, field - own, 0.0)
    share = lambda a: np.bincount(T.ravel(), np.repeat(a, 3), n) / 3
    H = sparse.diags(share(sure) + 0.01 * share(size)) + reach**2 * L
    fill = splu(H.tocsc()).solve(np.stack([share(sure * add[:, a]) for a in range(3)], 1))
    keep = ramp(0.6, 0.95, cover)[:, None]
    out = own + keep * add + (1 - keep) * fill[T].mean(1)
    return out / np.maximum(1e-9, np.linalg.norm(out, axis=1, keepdims=True))


def ease(skin: Skin, L: sparse.csr_matrix, start: np.ndarray, x: np.ndarray, sure: np.ndarray, reach: float = 0.012) -> np.ndarray:
    """Let skin the photographs could not settle follow what surrounds it. `sure` says, per triangle, how far they did."""
    T, n = skin.tris, len(x)
    p = start[T]
    size = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    mass = np.bincount(T.ravel(), np.repeat(size, 3), n) / 3 + 1e-10
    s = np.bincount(T.ravel(), np.repeat(size * sure, 3), n) / 3 / mass
    hold = mass * np.where(skin.cavity | skin.hands, 1e6, (s / (1.003 - s)) ** 2 + 1e-4)
    H = sparse.diags(hold) + reach**4 * (L.T @ sparse.diags(1 / mass) @ L)
    return start + splu(H.tocsc()).solve(hold[:, None] * (x - start))


def settle(skin: Skin, views: list[View], st: State, start: np.ndarray, *, across: float = 60.0, bare: float = 60.0, landmarks=None, rounds: int = 9, w_normal: float = 2500.0, w_outline=(6.0, 0.5), broad: float = 0.15, w_landmark: float = 1.0,
           w_size: float = 0.0005, bend: float = 0.25, stretch: float = 60.0, hands: float = 30.0, w_along: float = 3.0, memory: float = 0.0, meet: float = 0.05, order=ORDER, log=print) -> State:
    """Every photograph's evidence at once: one shared normal field, every edge, one solve.

    The edges say where the body is, the normals how its surface runs. So the edges set the broad shape first. The shared
    normals are then turned, slowly over the skin, to agree with that shape, and finish the surface with the edges all but
    let go. Held to the end, a side view's edge drags one thin strip of skin, down the nose for instance, into a ridge.
    """
    t0 = time.monotonic()
    order = tuple(o for o in order if o in {vw.name for vw in views})
    n = len(skin.index)
    M, t = base = frames(skin, st, 0)
    x = np.einsum("nij,nj->ni", M, skin.rest(st.beta)[0].numpy().astype(np.float64) + st.offset.numpy()) + t
    origin = x.copy()
    P = prepare(skin, start, w_size, hands, memory)
    rng = np.random.default_rng(3)
    for it in range(rounds):
        f = it / max(1, rounds - 1)
        sights = {k: Sight(skin, st, vw, k, x, base) for k, vw in enumerate(views)}
        last = it >= rounds - 4
        if (it < rounds - 4 and it % 3 == 0) or it == rounds - 4:
            field, cover = fuse(skin, views, sights, x, P["L"], P["spread"], order=order, meet=meet)
            field = bridge(skin, P["L"], start, field, cover)
        if it == rounds - 4:
            shape = facing(skin, x)
            on = np.flatnonzero(cover > 0.02)
            field[on] = agree(skin, P["L"], x, on, field[on], shape[on], cover[on], broad)
        blocks, m0, off, ious = [], 0, [], []
        for k, vw in enumerate(views):
            if not (sights[k].tid >= 0).any() or not vw.edges:
                continue
            row, m0, iou, e = outline_rows(sights[k], skin, vw, x, m0, weight=w_outline[last] / len(views), reach=12.0 - 5.0 * f, soft=12.0 - 7.0 * f, rng=rng)
            blocks.append(row)
            off.append(np.median(np.abs(e)) if len(e) else 0.0)
            ious.append(iou)
        for k, vw in enumerate(views):
            if landmarks and vw.name in landmarks:
                idx, uv, lw = (z.numpy() for z in landmarks[vw.name])
                got, m0 = landmark_rows(sights[k], vw, x, idx, uv, (w_landmark if k == 0 else 0.2 * w_landmark) * lw / lw.sum(), m0)
                blocks += got
        reg = bend * 0.1**f * P["B"] + P["S"] + stretch * P["K"]  # with no memory of its own this only steadies each step
        T = skin.tris
        tri = np.flatnonzero((cover > 0.01) & ~skin.cavity[T].any(1))
        p = x[T]
        c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        size = np.linalg.norm(c, axis=1)
        face = c / np.maximum(1e-14, size[:, None])
        a2 = ((face[tri] - field[tri]) ** 2).sum(1)
        w = w_normal * size[tri] / size[tri].sum() * cover[tri] * (1 - P["toes"][tri]) / (1 + a2 / 0.5) ** 2
        for e in (1, 2):
            g = field[tri] / np.maximum(1e-4, np.linalg.norm(p[tri, e] - p[tri, 0], axis=1))[:, None]
            coef = np.zeros((len(tri), 3, 3))
            coef[:, e], coef[:, 0] = g, -g
            blocks.append((*_rows(T[tri], coef, m0), np.zeros(len(tri)), w))
            m0 += len(tri)
        rows, cols, vals, rhs, wts = (np.concatenate(z) for z in zip(*blocks))
        A = sparse.csr_matrix((vals, (rows, cols)), (m0, 3 * n))
        vn = vertex_normals(torch.as_tensor(x), skin.tris_t).numpy()
        block = (np.eye(3) - vn[:, :, None] * vn[:, None, :]) * (w_along * P["along"] * 1e6 / n)[:, None, None]
        F = sparse.bsr_matrix((block, np.arange(n), np.arange(n + 1)), (3 * n, 3 * n)).tocsr()
        Q, pull = shape_term(skin, P, start, x, field, cover, across, bare)
        H = (A.T @ sparse.diags(wts) @ A + reg + F + Q).tocsr()
        keep = np.repeat(np.where(skin.hands, 1.0, np.sqrt(memory)), 3)
        d, info = cg(H, A.T @ (wts * (rhs - A @ x.ravel())) - keep * (reg @ (keep * (x - origin).ravel())) + pull - Q @ x.ravel(), rtol=1e-3, maxiter=800, M=sparse.diags(1 / H.diagonal()))
        d = d.reshape(-1, 3)
        x = x + d * min(1.0, 0.03 / max(1e-9, float(np.linalg.norm(d, axis=1).max())))
        deg = np.degrees(2 * np.arcsin(np.clip(np.sqrt(a2) / 2, 0, 1)))
        log(f"[settle {it}] edges off by {np.mean(off):.2f} mm (worst view {np.max(off):.2f}) | iou {np.mean(ious):.3f} | shared normals {np.average(deg, weights=size[tri] * cover[tri]):.1f} deg | {time.monotonic() - t0:.0f}s")
    now = facing(skin, x)
    left = np.degrees(np.arccos(np.clip((now * field).sum(1), -1, 1)))
    eased = ease(skin, P["L"], start, x, np.maximum(P["toes"], cover * (1 - ramp(12.0, 30.0, left))))
    log(f"[settle] skin the photographs could not settle follows its surroundings: moved p99 {np.percentile(np.linalg.norm(eased - x, axis=1), 99) * 1e3:.1f} mm")
    return State(st.beta, st.pose, st.view_pose.clone(), st.cam.clone(), to_offset(skin, st, eased), st.lens)
