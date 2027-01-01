"""Free the rest-pose surface: one sparse least-squares problem holding every view's evidence at once.

Outline points pull along their outline normal, landmarks pull to their pixel, and a predicted normal asks
the edges of the triangle under it to lie in its plane. All three are linear in the vertices, so each round
is a direct solve rather than a descent.

The photographs never agree perfectly. Outlines place the surface in the early rounds and then give way to the normals:
held to the end, a side view's outline drags a thin strip of skin along the midline and leaves a crease there.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .fit import State, _freeze, camera, correspond, evidence_loss, landmark_loss, seen, view_rotvec
from .model import Skin, View, vertex_normals

UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # GNM Y-up to world Z-up


def graph_laplacian(quads: np.ndarray, n: int) -> sparse.csr_matrix:
    a = quads.ravel()
    b = np.roll(quads, -1, 1).ravel()
    A = sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    return sparse.diags(np.asarray(A.sum(1)).ravel()) - A


def mirror_of(skin: Skin) -> np.ndarray:
    """For each vertex, the one on the other side of the resting template."""
    v = skin.v0.numpy().astype(np.float64)
    return cKDTree(v).query(v * [-1.0, 1.0, 1.0])[1]


def frames(skin: Skin, st: State, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex map from rest space to world space for one view."""
    _, joints = skin.rest(st.beta)
    M, t = skin.blend(joints, view_rotvec(skin, st, k))
    centre = np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], dtype=np.float64)
    return np.einsum("ij,njk->nik", UP, M.numpy().astype(np.float64)), (t.numpy().astype(np.float64) - centre) @ UP.T


def _rows(tri: np.ndarray, coef: np.ndarray, start: int):
    """Entries for rows that each touch three vertices with a 3-vector coefficient."""
    m = len(tri)
    r = np.repeat(np.arange(start, start + m), 9)
    c = (tri[:, :, None] * 3 + np.arange(3)).reshape(-1)
    return r, c, coef.reshape(-1)


def solve_surface(skin: Skin, views: list[View], st: State, *, rounds: int, bend=(1.0, 0.5), w_normal: float = 2500.0, w_size: float = 0.002,
                  reach=(14.0, 7.0), samples: int = 40000, landmarks=None, w_landmark: float = 0.4, even: float = 1.0, hands: float = 4.0, outline=(1.0, 0.15), doubt=(0.08, 0.4), w_even: float = 0.1, settle: int = 6, log=print) -> State:
    rng = np.random.default_rng(1)
    n = len(skin.index)
    L = graph_laplacian(skin.quads, n)
    B = sparse.kron((L.T @ L) * (1e6 / n), sparse.eye(3), format="csr")
    S = sparse.eye(3 * n, format="csr") * (1e6 / n) * w_size
    rest0 = skin.rest(st.beta)[0].numpy().astype(np.float64)
    # The Laplacian counts edges, not millimetres, so without this the closely meshed hands and face bend far more easily.
    a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
    span = np.bincount(a, np.linalg.norm(rest0[a] - rest0[b], axis=1), n) / np.maximum(1, np.bincount(a, minlength=n))
    dense = np.clip(np.median(span[~skin.cavity]) / np.maximum(1e-4, span), 1.0, 8.0) ** even
    hold = np.repeat(np.where(skin.cavity, 40.0, dense * np.where(skin.hands, hands, 1.0)), 3)
    pair = mirror_of(skin)
    flip = sparse.csr_matrix((np.tile([-1.0, 1.0, 1.0], n), (np.arange(3 * n), (3 * pair[:, None] + np.arange(3)).ravel())), (3 * n, 3 * n))
    D = sparse.eye(3 * n, format="csr") - flip
    Y = (D.T @ D) * (1e6 / n) * w_even
    st = State(st.beta, st.pose, st.view_pose.clone(), st.cam.clone(), st.offset.clone(), st.lens)
    t0 = time.monotonic()
    for it in range(rounds):
        f = it / max(1, rounds - 1)
        wo, db = (p[0] * (p[1] / p[0]) ** f for p in (outline, doubt))
        off = st.offset.numpy().astype(np.float64)
        x = rest0 + off
        AtA, Atb = sparse.csr_matrix((3 * n, 3 * n)), np.zeros(3 * n)
        corr, rep = [], []
        for k, vw in enumerate(views):
            M, t = frames(skin, st, k)
            y = np.einsum("nij,nj->ni", M, x) + t
            yn = vertex_normals(torch.as_tensor(y), skin.tris_t).numpy()
            cam = _freeze(camera(st, vw, k))
            r, u, tw, ppm, cx, cy = cam
            # What the photograph sees, as another affine map of the rest position with the lens factor held for this round.
            a0, b0 = (vw.width / 2 - cx) / ppm, -(vw.height / 2 - cy) / ppm
            m = 1 / (1 - float(st.lens) * (y @ tw)) - 1
            side = np.outer(r, r) + np.outer(u, u)
            Ms, ts = M + m[:, None, None] * (side @ M), t + m[:, None] * (t @ side - a0 * r - b0 * u)
            c = correspond(skin, np.einsum("nij,nj->ni", Ms, x) + ts, yn, cam, vw, (reach[0] + (reach[1] - reach[0]) * f) * vw.height / 624, samples, rng, it % 3 == 0)
            corr.append(c)
            rows, cols, vals, rhs, wts = [], [], [], [], []
            m0 = 0
            # Outline, in millimetres.
            tri, bc, q, qn = (c[a].numpy().astype(np.int64 if a == "tri" else np.float64) for a in ("tri", "bc", "q", "n"))
            axis = (qn[:, :1] * r - qn[:, 1:] * u) * 1000.0  # millimetres per metre along the outline normal
            coef = np.einsum("mk,mi,mkij->mkj", bc, axis, Ms[tri])
            target = ((q[:, 0] - cx) * qn[:, 0] + (q[:, 1] - cy) * qn[:, 1]) * 1000.0 / ppm - np.einsum("mk,mi,mki->m", bc, axis, ts[tri])
            e = np.einsum("mkj,mkj->m", coef, x[tri]) - target
            a, b_, v_ = _rows(tri, coef, m0)
            rows.append(a), cols.append(b_), vals.append(v_), rhs.append(target), wts.append(np.full(len(e), wo / len(e)) / np.sqrt(1 + (e / 4.0) ** 2))
            m0 += len(e)
            # Normals: both edges of the sampled triangle lie in the predicted tangent plane.
            tri = c["itri"].numpy()
            nw = c["in"].numpy().astype(np.float64) @ np.stack([r, u, tw])
            p = y[tri]
            face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            face /= np.maximum(1e-12, np.linalg.norm(face, axis=1, keepdims=True))
            a2 = ((face - nw) ** 2).sum(1)
            w = (db / (db + a2)) ** 2 * np.clip(c["in"].numpy()[:, 2], 0.05, 1) * w_normal / len(tri)
            for s in (1, 2):
                ln = np.maximum(1e-4, np.linalg.norm(p[:, s] - p[:, 0], axis=1))
                g = nw / ln[:, None]
                coef = np.zeros((len(tri), 3, 3))
                coef[:, s] = np.einsum("mi,mij->mj", g, M[tri[:, s]])
                coef[:, 0] = -np.einsum("mi,mij->mj", g, M[tri[:, 0]])
                a, b_, v_ = _rows(tri, coef, m0)
                rows.append(a), cols.append(b_), vals.append(v_), rhs.append(-((t[tri[:, s]] - t[tri[:, 0]]) * g).sum(1)), wts.append(w)
                m0 += len(tri)
            if landmarks and vw.name in landmarks:
                idx, uv, lw = (z.numpy() for z in landmarks[vw.name])
                one = np.zeros((len(idx), 3), np.int64) + idx[:, None]
                for ax, centre, col, size in ((r * 1000.0, cx, 0, vw.width), (-u * 1000.0, cy, 1, vw.height)):
                    coef = np.zeros((len(idx), 3, 3))
                    coef[:, 0] = np.einsum("i,mij->mj", ax, Ms[idx])
                    target = (uv[:, col].astype(np.float64) * size - centre) * 1000.0 / ppm - ts[idx] @ ax
                    e = (coef[:, 0] * x[idx]).sum(1) - target
                    a, b_, v_ = _rows(one, coef, m0)
                    rows.append(a), cols.append(b_), vals.append(v_), rhs.append(target), wts.append(w_landmark * lw / lw.sum() / np.sqrt(1 + (e / 3.0) ** 2))
                    m0 += len(idx)
            A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (m0, 3 * n))
            W = np.concatenate(wts) / len(views)
            AtA = AtA + A.T @ sparse.diags(W) @ A
            Atb += A.T @ (W * (np.concatenate(rhs) - A @ x.ravel()))
        wb = bend[0] * (bend[1] / bend[0]) ** f
        reg = sparse.diags(np.sqrt(hold)) @ (wb * B) @ sparse.diags(np.sqrt(hold)) + S
        H = (AtA + reg + Y).tocsr()
        d, info = cg(H, Atb - (reg + Y) @ off.ravel(), rtol=1e-3, maxiter=500, M=sparse.diags(1 / H.diagonal()))
        d = d.reshape(-1, 3)
        step = np.linalg.norm(d, axis=1)
        d *= np.minimum(1.0, 0.012 / np.maximum(1e-9, step))[:, None]
        st.offset = torch.as_tensor(off + d).float()
        if settle and it < rounds - 1:
            st = _settle(skin, views, st, corr, landmarks, settle)
        log(f"[surface {it:2d}] bend={wb:.2f} iou=" + " ".join(f"{c['iou']:.3f}" for c in corr) + " | deg=" + " ".join(f"{c['deg']:.1f}" for c in corr)
            + f" | step p95={np.percentile(step, 95) * 1e3:.1f} off p95={float(st.offset.norm(dim=1).quantile(0.95)) * 1e3:.1f}mm cg={info} | {time.monotonic() - t0:.0f}s")
    return st


def _settle(skin: Skin, views, st: State, corr, landmarks, steps: int) -> State:
    """Let each view's pose and camera absorb what is not shape."""
    vp, cm = st.view_pose.clone().requires_grad_(True), st.cam.clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [vp], "lr": 0.0015}, {"params": [cm], "lr": 0.0012}])
    rest, joints = skin.rest(st.beta)
    rest = rest + st.offset
    lvl = torch.as_tensor([abs(v.el0) < 1 for v in views]).float()
    for _ in range(steps):
        cur = State(st.beta, st.pose, vp, cm, st.offset, st.lens)
        posed, true, cams = zip(*(seen(skin, cur, vw, k, rest, joints) for k, vw in enumerate(views)))
        loss = sum(evidence_loss(v, vertex_normals(w, skin.tris_t), c, q, vw, 20.0) for v, w, c, q, vw in zip(posed, true, cams, corr, views)) / len(views)
        if landmarks:
            loss = loss + landmark_loss(posed, cams, views, landmarks)
        loss = loss + 260.0 * (vp**2).sum() / len(views) + (30.0 * cm[:, 0] ** 2 + (400.0 * lvl + 8.0 * (1 - lvl)) * cm[:, 1] ** 2 + 120.0 * cm[:, 3] ** 2).sum() / len(views)
        loss = loss + 4000.0 * cm[0, 0] ** 2 + 2000.0 * cm[0, 3] ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return State(st.beta, st.pose, vp.detach(), cm.detach(), st.offset, st.lens)
