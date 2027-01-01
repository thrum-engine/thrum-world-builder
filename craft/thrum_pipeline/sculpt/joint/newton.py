"""Take the body, its pose and the cameras to their best fit together, by Gauss-Newton.

Stepping downhill along the gradient leaves the weakly held numbers behind: body shape was still improving when the
steps ran out, with the upper arms 15 to 20 degrees off and the chest 5 cm low. Here every number is solved for at once,
so a dozen rounds reach the place where nothing improves.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from .fit import State, _freeze, camera, correspond, seen, view_rotvec
from .model import VIEW_JOINTS, Skin, View, vertex_normals
from .surface import UP

CAM = 5  # azimuth, elevation, log scale, sideways, upward


def _cross(d: np.ndarray) -> np.ndarray:
    """The matrix that turns a small rotation into the motion of a point at `d` from its centre."""
    x, y, z = np.moveaxis(d, -1, 0)
    o = np.zeros_like(x)
    return np.stack([np.stack([o, z, -y], -1), np.stack([-z, o, x], -1), np.stack([y, -x, o], -1)], -2)


def _turning(r: np.ndarray) -> np.ndarray:
    """How a change of each rotation vector turns its joint, in the parent's frame."""
    a = np.linalg.norm(r, axis=1)[:, None, None]
    K = -_cross(r)
    small = a < 1e-4
    s = np.where(small, 1.0, a)
    return np.eye(3) + np.where(small, 0.5, (1 - np.cos(s)) / s**2) * K + np.where(small, 1 / 6, (s - np.sin(s)) / s**3) * (K @ K)


class Moves:
    """Where points go in one view, and how they move with every shape value and joint angle."""

    def __init__(self, skin: Skin, st: State, k: int, below: np.ndarray, vb: np.ndarray, jb: np.ndarray) -> None:
        rv = view_rotvec(skin, st, k)
        rest, joints = skin.rest(st.beta)
        self.skin, self.below, self.vb = skin, below, vb
        self.rest = (rest + st.offset).numpy().astype(np.float64)
        R, t = (a.numpy().astype(np.float64) for a in skin.transforms(joints, rv))
        M, T = skin.blend(joints, rv)
        self.M, self.T = M.numpy().astype(np.float64), T.numpy().astype(np.float64)
        J = joints.numpy().astype(np.float64)
        self.R, self.t, self.J = R, t, J
        self.p = np.einsum("jkl,jl->jk", R, J) + t
        up = np.array([max(q, 0) for q in skin.parents])
        Rp = np.where((np.asarray(skin.parents) >= 0)[:, None, None], R[up], np.eye(3))
        self.turn = Rp @ _turning(rv.numpy().astype(np.float64))
        dp = np.zeros_like(jb)
        for j in skin.order:
            q = skin.parents[j]
            dp[:, j] = jb[:, j] if q < 0 else dp[:, q] + (jb[:, j] - jb[:, q]) @ R[q].T
        self.dp = dp
        self.dt = dp - np.einsum("jkl,bjl->bjk", R, jb)
        self.dc = jb[:, 0]
        self.jb = jb
        self.back = [a.numpy().astype(np.float64) for a in skin.untwisted(torch.as_tensor(R).float(), joints, rv)]

    def points(self, idx: np.ndarray) -> np.ndarray:
        """Millimetre-free derivative (3 * points, shape values + 3 * joints) in world axes."""
        s = self.skin
        w, b = s.lbs_w[idx].numpy().astype(np.float64), s.lbs_idx[idx].numpy()
        x = self.rest[idx]
        shape = np.einsum("mij,bmj->mib", self.M[idx], self.vb[:, idx]) + np.einsum("mk,bmki->mib", w, self.dt[:, b]) - self.dc.T[None]
        pos = np.einsum("mkij,mj->mki", self.R[b], x) + self.t[b]
        place = np.full(len(self.rest), -1)
        place[idx] = np.arange(len(idx))
        for (bone, _, at, wb, _), back in zip(s.limbs, self.back):
            here = place[at.numpy()]
            ok = here >= 0
            h, turned = here[ok], back[ok]
            shape[h] += wb.numpy()[ok, None, None] * np.einsum("mij,bj->mib", self.R[bone] - turned, self.jb[:, bone])
            row, slot = np.nonzero(b[h] == bone)
            pos[h[row], slot] = (np.einsum("mij,mj->mi", turned, x[h] - self.J[bone]) + self.p[bone])[row]
        own = self.below[b]  # (m, influences, joints)
        a = np.einsum("mk,mkj->mj", w, own)
        c = np.einsum("mk,mkj,mki->mji", w, own, pos)
        turn = _cross(c - a[:, :, None] * self.p[None])  # (m, joints, 3, 3)
        for (bone, end, at, wb, along), back in zip(s.limbs, self.back):  # a limb's own twist grows along it
            here = place[at.numpy()]
            ok = here >= 0
            if not ok.any():
                continue
            axis = self.p[end] - self.p[bone]
            axis /= np.linalg.norm(axis)
            d = np.einsum("mij,mj->mi", back[ok], x[here[ok]] - self.J[bone])
            less = (wb.numpy() * (1 - along.numpy()))[ok]
            np.add.at(turn, (here[ok], bone), -less[:, None, None] * np.cross(axis, d)[:, :, None] * axis)
        turn = np.einsum("mjik,jkl->mijl", turn, self.turn).reshape(len(idx), 3, -1)
        return np.einsum("ij,mjp->mip", UP, np.concatenate([shape, turn], 2)).reshape(3 * len(idx), -1)

    def joints(self, which: list[int]) -> np.ndarray:
        which = np.asarray(which)
        shape = np.moveaxis(self.dp[:, which], 0, -1) - self.dc.T[None]
        above = self.below[which].copy()  # joints each one hangs from
        above[np.arange(len(which)), which] = 0
        turn = _cross((self.p[which][:, None] - self.p[None]) * above[:, :, None])
        turn = np.einsum("mjik,jkl->mijl", turn, self.turn).reshape(len(which), 3, -1)
        return np.einsum("ij,mjp->mip", UP, np.concatenate([shape, turn], 2)).reshape(3 * len(which), -1)


def fit_newton(skin: Skin, views: list[View], st: State, *, landmarks: dict | None = None, marks: dict | None = None, rounds: int = 12, reach=(30.0, 8.0), samples: int = 6000,
               w_outline: float = 0.5, w_normal: float = 200.0, w_shape: float = 1e-3, w_pose: float = 1.5, w_view: float = 260.0, only: int | None = None, sure: np.ndarray | None = None, w_stay: float = 0.0, log=print) -> State:
    """Fit body, pose and cameras to all the photographs. With `only`, place that one photograph and leave the body as it is.

    `sure` says, per skin point, how far the present surface can be trusted (0 to 1).
    """
    from .hand_marks import chain, posed_joints

    rng = np.random.default_rng(0)
    which = list(range(len(views))) if only is None else [only]
    nb, nj, nv = len(skin.identity), len(skin.names), len(VIEW_JOINTS)
    vb = skin.vb.numpy().reshape(nb, -1, 3).astype(np.float32)
    jb = skin.jb.numpy().reshape(nb, -1, 3).astype(np.float64)
    if only is not None:
        nb, vb, jb = 0, vb[:0], jb[:0]
    below = np.zeros((nj, nj))
    for j in range(nj):
        q = j
        while q >= 0:
            below[j, q] = 1
            q = skin.parents[q]
    shared = nb + 3 * nj + 1
    own = 3 * nv + CAM
    N = shared + own * len(which)
    vj = np.array([skin.joint[n] for n in VIEW_JOINTS])
    vcols = (nb + 3 * vj[:, None] + np.arange(3)).ravel()
    still = np.array([("eye" in n) or n.endswith("_4") or n == "hips" for n in skin.names])
    finger = np.array([("hand_" in n) for n in skin.names])
    pose0 = st.pose.numpy().astype(np.float64).copy()
    st = State(*(getattr(st, f).clone() for f in ("beta", "pose", "view_pose", "cam", "offset", "lens")))
    V, t0 = len(which), time.monotonic()
    began = st.view_pose.numpy().astype(np.float64).copy()
    for it in range(rounds):
        f = it / max(1, rounds - 1)
        rest, joints = skin.rest(st.beta)
        rest = rest + st.offset
        H, g, tell = np.zeros((N, N)), np.zeros(N), []
        cost = 0.0
        for slot, k in enumerate(which):
            vw = views[k]
            v, true, cam_t = seen(skin, st, vw, k, rest, joints)
            cam = _freeze(cam_t)
            r, u, tw, ppm, cx, cy = cam
            v, y = v.numpy().astype(np.float64), true.numpy().astype(np.float64)
            c = correspond(skin, v, vertex_normals(true, skin.tris_t).numpy(), cam, vw, (reach[0] + (reach[1] - reach[0]) * f) * vw.height / 624, samples, rng, it >= 2 and it % 2 == 0)
            s = float(torch.exp(st.cam[k, 3]))
            tx, ty = float(st.cam[k, 4]), float(st.cam[k, 5])
            ppm0 = ppm / s
            near = 1 / (1 - float(st.lens) * (y @ tw))
            z = np.array([0.0, 0.0, 1.0])
            tri, it3 = c["tri"].numpy(), c["itri"].numpy()
            if sure is not None:
                for key, corner in (("w", tri), ("iw", it3)):
                    trusted = c[key].numpy() * (0.15 + 0.85 * sure[corner].min(1))
                    c[key] = torch.as_tensor(trusted / max(1e-9, trusted.mean()))
            lm = landmarks.get(vw.name) if landmarks else None
            idx = np.unique(np.concatenate([tri.ravel(), it3.ravel(), lm[0].numpy() if lm else np.zeros(0, np.int64)]))
            at = np.full(len(y), -1)
            at[idx] = np.arange(len(idx))
            mv = Moves(skin, st, k, below, vb, jb)
            D = mv.points(idx)

            def add(rows, cols, vals, m, cam_part, lens_part, res, w, dense=None):
                nonlocal cost
                J = sparse.csr_matrix((vals, (rows, cols)), (m, D.shape[0])) @ D if dense is None else dense
                full = np.concatenate([J, lens_part[:, None], J[:, vcols], cam_part], 1)
                where = np.r_[np.arange(shared), shared + own * slot + np.arange(own)]
                Jw = full * w[:, None]
                H[np.ix_(where, where)] += Jw.T @ full
                g[where] += Jw.T @ res
                cost += float(w @ res**2)

            def project_rows(P, near_p, nx, ny, q, w, corners=None, dense_of=None):
                """Rows for picture positions, in millimetres along (nx, ny)."""
                a, b = P @ r + tx, P @ u + ty
                lead = 1000.0 * s
                axis = lead * near_p[:, None] * (nx[:, None] * r - ny[:, None] * u)
                val = lead * near_p * (nx * a - ny * b) - ((q[:, 0] - vw.width / 2) * nx + (q[:, 1] - vw.height / 2) * ny) * 1000.0 / ppm0
                zr, zu = np.cross(z, r), np.cross(z, u)
                cp = np.stack([lead * near_p * (nx * (P @ zr) - ny * (P @ zu)), lead * near_p * ny * (P @ tw), lead * near_p * (nx * a - ny * b), lead * near_p * nx, -lead * near_p * ny], 1)
                lp = lead * near_p**2 * (P @ tw) * (nx * a - ny * b)
                return axis, cp, lp, val

            # Outlines.
            bc, q, qn = (c[a].numpy().astype(np.float64) for a in ("bc", "q", "n"))
            P = np.einsum("mk,mki->mi", bc, y[tri])
            axis, cp, lp, res = project_rows(P, np.einsum("mk,mk->m", bc, near[tri]), qn[:, 0], qn[:, 1], q, None)
            m = len(tri)
            w = w_outline / V * c["w"].numpy() / m / (1 + (res / 12.0) ** 2)
            add(np.repeat(np.arange(m), 9), (3 * at[tri][:, :, None] + np.arange(3)).ravel(), (bc[:, :, None] * axis[:, None]).ravel(), m, cp, lp, res, w)
            # Normals: both edges of a triangle lie in the plane the photograph gives it.
            nc = c["in"].numpy().astype(np.float64)
            Nw = nc @ np.stack([r, u, tw])
            p3 = y[it3]
            face = np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0])
            face /= np.maximum(1e-12, np.linalg.norm(face, axis=1, keepdims=True))
            a2 = ((face - Nw) ** 2).sum(1)
            m = len(it3)
            w = w_normal / V * c["iw"].numpy() / m * (0.25 / (0.25 + a2)) ** 2
            dNaz, dNel = np.cross(z, Nw), -nc[:, 1:2] * tw + nc[:, 2:3] * u
            for e in (1, 2):
                d = p3[:, e] - p3[:, 0]
                ln = np.maximum(1e-4, np.linalg.norm(d, axis=1))
                G = Nw / ln[:, None]
                rows = np.tile(np.repeat(np.arange(m), 3), 2)
                cols = np.concatenate([(3 * at[it3[:, e]][:, None] + np.arange(3)).ravel(), (3 * at[it3[:, 0]][:, None] + np.arange(3)).ravel()])
                cp = np.zeros((m, CAM))
                cp[:, 0], cp[:, 1] = (dNaz * d).sum(1) / ln, (dNel * d).sum(1) / ln
                add(rows, cols, np.concatenate([G.ravel(), -G.ravel()]), m, cp, np.zeros(m), (G * d).sum(1), w)
            for points, uv, lw, dense, soft, gain in (
                [(y[lm[0].numpy()], lm[1].numpy(), lm[2].numpy(), None, 4.0, 0.5)] if lm else []) + [
                (None, *marks[vw.name, side], side, 5.0, 0.3 * V / max(1, sum(m[0] in {views[q].name for q in which} for m in marks))) for side in ("left", "right") if marks and (vw.name, side) in marks]:
                if points is None:
                    ids = chain(skin, dense)
                    points = posed_joints(skin, st, k)[ids].numpy().astype(np.float64)
                    Dj = mv.joints(ids)
                np_ = 1 / (1 - float(st.lens) * (points @ tw))
                q = np.asarray(uv, np.float64) * [vw.width, vw.height]
                one, zero = np.ones(len(points)), np.zeros(len(points))
                parts = [project_rows(points, np_, one, zero, q, None), project_rows(points, np_, zero, one, q, None)]
                e2 = parts[0][3] ** 2 + parts[1][3] ** 2
                w = gain / V * np.asarray(lw, np.float64) / np.sum(lw) / np.sqrt(1 + e2 / soft**2)
                for axis, cp, lp, res in parts:
                    m = len(points)
                    if dense is None:
                        add(np.repeat(np.arange(m), 3), (3 * at[lm[0].numpy()][:, None] + np.arange(3)).ravel(), axis.ravel(), m, cp, lp, res, w)
                    else:
                        add(None, None, None, m, cp, lp, res, w, np.einsum("mi,mip->mp", axis, Dj.reshape(m, 3, -1)))
            tell.append((c["iou"], c["deg"]))
        # What we believe before looking: ordinary shape, the guide's pose, and photographs that nearly agree.
        beta, pose, vp, cm = (a.numpy().astype(np.float64) for a in (st.beta, st.pose, st.view_pose, st.cam))
        prior, now = np.zeros(N), np.zeros(N)
        if only is None:
            prior[:nb], now[:nb] = w_shape, beta
        prior[nb : nb + 3 * nj] = np.repeat(np.where(still, 1e6, np.where(finger, 1.0, w_pose)), 3)
        now[nb : nb + 3 * nj] = (pose - pose0).ravel()
        prior[shared - 1] = 1e-6
        for slot, k in enumerate(which):
            o = shared + own * slot
            w = w_view / V
            prior[o : o + 3 * nv], now[o : o + 3 * nv] = w + w_stay, ((w * vp[k] + w_stay * (vp[k] - began[k])) / (w + w_stay)).ravel()
            level = 400.0 if abs(views[k].el0) < 1 else 8.0
            prior[o + 3 * nv : o + own] = np.array([30.0, level, 120.0, 1e-3, 1e-3]) / V + (np.array([4000.0, 0, 2000.0, 0, 0]) if k == 0 else 0)
            now[o + 3 * nv : o + own] = cm[k][[0, 1, 3, 4, 5]] * [1, 1, 1, 0, 0]
        cost += float(prior @ now**2)
        A = H + np.diag(prior + 1e-9)
        # The photographs' own small poses must average to none, or they would hide the shared one.
        for a in range(3 * nv if only is None else 0):
            ids = shared + own * np.arange(V) + a
            A[np.ix_(ids, ids)] += w_view / V**2
            g[ids] += w_view / V**2 * now[ids].sum()
        g += prior * now
        damp = 0.02 * (1 - f)
        A[np.diag_indices(N)] *= 1 + damp
        if only is None:
            d = -cho_solve(cho_factor(A), g)
            big = max(np.abs(d[:nb]).max() / 1.5, np.abs(d[nb : nb + 3 * nj]).max() / 0.35, 1.0)
        else:
            d = np.zeros(N)
            d[shared:] = -cho_solve(cho_factor(A[shared:, shared:]), g[shared:])
            big = max(np.abs(d[shared:-CAM]).max() / 0.2, 1.0)
        d /= big
        if only is None:
            st.beta = st.beta + torch.as_tensor(d[:nb]).float()
            st.pose = st.pose + torch.as_tensor(d[nb : nb + 3 * nj].reshape(-1, 3)).float()
            st.lens = (st.lens + float(d[shared - 1])).clamp(0.0, 0.5)
        for slot, k in enumerate(which):
            o = shared + own * slot
            st.view_pose[k] += torch.as_tensor(d[o : o + 3 * nv].reshape(-1, 3)).float()
            st.cam[k, [0, 1, 3, 4, 5]] += torch.as_tensor(d[o + 3 * nv : o + own]).float()
        log(f"[newton {it:2d}] cost {cost:7.3f} step 1/{big:.1f} lens {float(st.lens):.2f} | iou " + " ".join(f"{a:.3f}" for a, _ in tell) + " | deg " + " ".join(f"{b:.1f}" for _, b in tell)
            + f" | shape values up to {float(st.beta.abs().max()):.1f} | {time.monotonic() - t0:.0f}s")
    return st


def place(skin: Skin, st: State, views: list[View], k: int, *, landmarks=None, marks=None, sure=None, rounds: int = 5, free: float = 1.0, samples: int = 9000, log=lambda *_: None) -> State:
    """Set one photograph's camera and small change of pose against the sculpt as it stands, never the shape."""
    return fit_newton(skin, views, st, only=k, landmarks=landmarks, marks=marks, sure=sure, rounds=rounds, samples=samples, reach=(14.0, 8.0), w_view=25.0 / free, w_stay=25.0 / free, log=log)
