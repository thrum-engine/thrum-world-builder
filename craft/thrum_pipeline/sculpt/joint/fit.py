"""Fit one rest-pose body to all views together.

`fit_body` solves identity, one shared pose, and per-view pose and camera. `surface.py` then frees the
rest-pose vertices under a smooth parameterisation. No view is processed first and none is locked.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from scripts.build_turnaround_mannequin import build_open_forward_mannequin_rotvecs

from .model import VIEW_JOINTS, Skin, View, barycentric, camera_basis, contour_points, overlap_edges, fit_tilt, raster, to_world, vertex_normals


FIELDS = ("beta", "pose", "view_pose", "cam", "offset", "lens")


@dataclass
class State:
    beta: torch.Tensor
    pose: torch.Tensor  # (64, 3) shared rotation vectors
    view_pose: torch.Tensor  # (V, len(VIEW_JOINTS), 3) added to the shared pose
    cam: torch.Tensor  # (V, 6): d_az, d_el, roll (rad), log scale, tx, ty (m)
    offset: torch.Tensor  # (N, 3) rest-space free-form displacement
    lens: torch.Tensor = field(default_factory=lambda: torch.zeros(()))  # one over the camera distance in metres; 0 is orthographic
    history: list = field(default_factory=list)

    @classmethod
    def initial(cls, skin: Skin, n_views: int) -> "State":
        return cls(
            torch.zeros(len(skin.identity)), build_open_forward_mannequin_rotvecs(skin.names).clone().float(),
            torch.zeros(n_views, len(VIEW_JOINTS), 3), torch.zeros(n_views, 6), torch.zeros(len(skin.index), 3),
        )

    def save(self, path) -> None:
        np.savez(path, **{k: getattr(self, k).detach().numpy() for k in FIELDS})

    @classmethod
    def load(cls, path) -> "State":
        d = np.load(path)
        st = cls(*(torch.as_tensor(d[k]) for k in FIELDS if k in d))
        short = len(VIEW_JOINTS) - st.view_pose.shape[1]
        if short > 0:  # saved before fingers could move between photographs
            st.view_pose = torch.cat([st.view_pose, torch.zeros(len(st.view_pose), short, 3)], 1)
        return st


def view_rotvec(skin: Skin, st: State, k: int) -> torch.Tensor:
    idx = torch.as_tensor([skin.joint[n] for n in VIEW_JOINTS])
    return st.pose.index_add(0, idx, st.view_pose[k])


def pose_body(skin: Skin, st: State, rest: torch.Tensor, joints: torch.Tensor, rotvec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-space vertices, centred on the hips so the cameras stay near the origin."""
    M, t = skin.blend(joints, rotvec)
    v = torch.einsum("nij,nj->ni", M, rest) + t
    centre = torch.stack([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]])
    return to_world(v - centre), M


def camera(st: State, view: View, k: int):
    c = st.cam[k]
    r, u, t = camera_basis(np.deg2rad(view.az0) + c[0], np.deg2rad(view.el0) + c[1], torch.zeros(()))
    ppm = (view.full or (view.width,))[0] / view.scale0 * torch.exp(c[3])
    mx, my = view.middle
    # Roll is held at zero: the shared camera format cannot carry it.
    return r, u, t, ppm, mx + ppm * c[4], my - ppm * c[5]


def correspond(skin: Skin, v: np.ndarray, vn: np.ndarray, cam_np, view: View, reach: float, n_inner: int, rng, calibrate: bool = False) -> dict:
    """Pair outline points both ways, and pick visible interior points for the normal term."""
    r, u, t, ppm, cx, cy = cam_np
    cam, (tid, z) = raster(v, skin.tris, r, u, t, ppm, cx, cy, view.width, view.height)
    hit = tid >= 0
    pts, nrm = contour_points(hit)
    contour, contour_normal, contour_tree = view.edges or (view.contour, view.contour_normal, view.tree)
    if view.edges:
        p2, n2 = overlap_edges(np.where(hit, -z, np.nan), view.tall / 1664)  # `raster` gives distance, and nearer must be larger
        pts, nrm = np.vstack([pts, p2]), np.vstack([nrm, n2])
    px = np.clip(np.rint(pts - 0.5 * nrm).astype(int), 0, [view.width - 1, view.height - 1])
    tri = tid[px[:, 1], px[:, 0]]
    ok = tri >= 0
    pts, nrm, tri = pts[ok], nrm[ok], tri[ok]
    bc = barycentric(cam, v, skin.tris, tri, pts)
    d, j = contour_tree.query(pts, k=12, distance_upper_bound=reach)
    pad = np.vstack([contour_normal, [0, 0]])
    agree = np.einsum("ijk,ik->ij", pad[np.minimum(j, len(pad) - 1)], nrm)
    cost = np.where(np.isfinite(d) & (agree > 0.6), d, np.inf)
    b = cost.argmin(1)
    good = np.isfinite(cost[np.arange(len(b)), b])
    fwd = (tri[good], bc[good], contour[j[np.arange(len(b)), b][good]], contour_normal[j[np.arange(len(b)), b][good]])
    tree = cKDTree(pts)
    sub = np.arange(0, len(contour), 2)
    d2, j2 = tree.query(contour[sub], k=12, distance_upper_bound=reach)
    padn = np.vstack([nrm, [0, 0]])
    agree = np.einsum("ijk,ik->ij", padn[np.minimum(j2, len(padn) - 1)], contour_normal[sub])
    cost = np.where(np.isfinite(d2) & (agree > 0.6), d2, np.inf)
    b2 = cost.argmin(1)
    g2 = np.isfinite(cost[np.arange(len(b2)), b2])
    m = j2[np.arange(len(b2)), b2][g2]
    rev = (tri[m], bc[m], contour[sub][g2], contour_normal[sub][g2])
    tri_o = np.concatenate([fwd[0], rev[0]])
    out = {
        "tri": torch.as_tensor(skin.tris[tri_o].astype(np.int64)), "bc": torch.as_tensor(np.concatenate([fwd[1], rev[1]])).float(),
        "q": torch.as_tensor(np.concatenate([fwd[2], rev[2]])).float(), "n": torch.as_tensor(np.concatenate([fwd[3], rev[3]])).float(),
        "iou": float((hit & view.mask).sum() / (hit | view.mask).sum()),
    }
    ys, xs = np.nonzero((tid >= 0) & view.mask & (view.inside > 2.5))
    pick = rng.choice(len(ys), min(n_inner, len(ys)), replace=False)
    ys, xs = ys[pick], xs[pick]
    ti = tid[ys, xs]
    out["itri"] = torch.as_tensor(skin.tris[ti].astype(np.int64))
    out["ibc"] = torch.as_tensor(barycentric(cam, v, skin.tris, ti, np.stack([xs, ys], 1).astype(float))).float()
    out["in"] = torch.as_tensor(view.normal[ys, xs]).float()
    nc = np.einsum("ik,ikj->ij", out["ibc"].numpy(), vn[skin.tris[ti]])
    nc /= np.maximum(1e-9, np.linalg.norm(nc, axis=1, keepdims=True))
    nc = nc @ np.stack([r, u, t], 1)
    if calibrate:
        view.calibrate(fit_tilt((view.normal if view.raw is None else view.raw)[ys, xs].astype(np.float64), nc))
        out["in"] = torch.as_tensor(view.normal[ys, xs]).float()
    # Each part of the body carries equal weight, however few pixels it covers. Otherwise an arm can sit wrong unnoticed.
    for key, t0 in (("w", out["tri"]), ("iw", out["itri"])):
        part = skin.part[t0[:, 0].numpy()]
        count = np.bincount(part, minlength=len(skin.parts)).astype(np.float64)
        w = np.clip(count[count > 0].mean() / np.maximum(1, count), 0.2, 6.0)[part]
        out[key] = torch.as_tensor(w / max(1e-9, w.mean())).float()
    cosang = np.clip(np.einsum("ij,ij->i", nc, out["in"].numpy()), -1, 1)
    out["deg"] = float(np.degrees(np.median(np.arccos(cosang))))
    return out


def evidence_loss(v, vn, cam_t, c, view: View, w_normal: float):
    r, u, t, ppm, cx, cy = cam_t
    p = (v[c["tri"]] * c["bc"][..., None]).sum(1)
    uv = torch.stack([ppm * (p @ r) + cx, -ppm * (p @ u) + cy], 1)
    e = ((uv - c["q"]) * c["n"]).sum(1) * (1000.0 * view.scale0 / view.width)  # millimetres
    outline = ((torch.sqrt(1 + (e / 6.0) ** 2) - 1) * c["w"]).mean() * 36.0
    n = (vn[c["itri"]] * c["ibc"][..., None]).sum(1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)
    nc = torch.stack([n @ r, n @ u, n @ t], 1)
    a2 = ((nc - c["in"]) ** 2).sum(1)
    normal = (a2 / (a2 + 0.12) * c["iw"]).mean()
    return outline + w_normal * normal


def through_lens(v, cam, view: View, lens):
    """Shift each point sideways to where a camera `1 / lens` metres away sees it, so everything after stays orthographic.

    Normals must be taken before this: the predicted maps describe the surface itself, not its projection.
    """
    r, u, t, ppm, cx, cy = cam
    a, b = v @ r - (view.middle[0] - cx) / ppm, v @ u + (view.middle[1] - cy) / ppm
    m = 1 / (1 - lens * (v @ t)) - 1
    return v + (m * a)[:, None] * r + (m * b)[:, None] * u


def seen(skin: Skin, st: State, view: View, k: int, rest: torch.Tensor, joints: torch.Tensor):
    """The body in one photograph: vertices as projected, vertices as they are, and the camera."""
    v, _ = pose_body(skin, st, rest, joints, view_rotvec(skin, st, k))
    cam = camera(st, view, k)
    return through_lens(v, cam, view, st.lens), v, cam


def _freeze(cam_t):
    return tuple(x.detach().numpy().astype(np.float64) if x.ndim else float(x.detach()) for x in cam_t)


def search_arms(skin: Skin, st: State, view: View, log=print) -> State:
    """Start from whichever share of the guide's arm pose best fills the front outline, so a different stance still converges."""
    arms = [skin.joint[f"{s}_{j}"] for s in ("left", "right") for j in ("shoulder", "arm", "elbow", "hand")]
    best = (-1.0, 1.0, st)
    rest, joints = skin.rest(st.beta)
    my, mx = (np.nonzero(view.mask)[i] for i in (0, 1))
    for share in (1.0, 0.75, 0.5, 0.25, 0.0):
        s = State(st.beta, st.pose.clone(), st.view_pose, st.cam, st.offset, st.lens)
        s.pose[arms] *= share
        v = pose_body(skin, s, rest + s.offset, joints, view_rotvec(skin, s, 0))[0].numpy().astype(np.float64)
        r, u, t, ppm, cx, cy = _freeze(camera(s, view, 0))
        _, (tid, _) = raster(v, skin.tris, r, u, t, ppm, cx, cy, view.width, view.height)
        hy, hx = np.nonzero(tid >= 0)
        # Compare shapes at the same height and place, since size is not fitted yet.
        k = np.ptp(my) / np.ptp(hy)
        M = np.array([[k, 0, (mx.min() + mx.max()) / 2 - k * (hx.min() + hx.max()) / 2], [0, k, my.min() - k * hy.min()]], np.float32)
        hit = cv2.warpAffine((tid >= 0).astype(np.uint8), M, (view.width, view.height)) > 0
        iou = float((hit & view.mask).sum() / (hit | view.mask).sum())
        if iou > best[0] + 0.01:
            best = (iou, share, s)
    log(f"[start] {best[1]:.0%} of the guide's arm pose, front overlap {best[0]:.3f}")
    return best[2]


def search_turn(skin: Skin, st: State, views: list[View], posed: list[np.ndarray], nrm: list[np.ndarray]) -> list[float]:
    """Try turning each camera, scored on normals inside the outline. Gradients alone can stall several degrees off."""
    moved = []
    for k, vw in enumerate(views):
        if k == 0:
            moved.append(0.0)
            continue
        best = (np.inf, 0.0, 0.0, 0.0)
        m = vw.mask[::2, ::2]
        nt = vw.normal[::2, ::2]
        mx = np.nonzero(m)[1].mean()
        for deg in (-9, -6, -4, -2, 0, 2, 4, 6, 9):
            trial = State(st.beta, st.pose, st.view_pose, st.cam.detach().clone(), st.offset, st.lens)
            trial.cam[k, 0] += np.deg2rad(deg)
            r, u, t, ppm, cx, cy = _freeze(camera(trial, vw, k))
            h, w = m.shape
            _, (tid, _) = raster(posed[k], skin.tris, r, u, t, ppm / 2, cx / 2, cy / 2, w, h)
            hit = tid >= 0
            dx = int(round(mx - np.nonzero(hit)[1].mean()))
            tid = np.roll(tid, dx, 1)
            both = (tid >= 0) & m
            n = nrm[k][skin.tris[tid[both]]].mean(1) @ np.stack([r, u, t], 1)
            n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
            a2 = ((n - nt[both]) ** 2).sum(1)
            miss = 1 - both.sum() / ((tid >= 0) | m).sum()
            cost = (a2 / (a2 + 0.08)).mean() + 1.5 * miss + 0.0002 * deg * deg
            if cost < best[0]:
                best = (cost, deg, dx * 2 / ppm)
        st.cam.data[k, 0] += np.deg2rad(best[1])
        st.cam.data[k, 4] += best[2]
        moved.append(best[1])
    return moved


def fit_body(skin: Skin, views: list[View], st: State, *, steps: int, landmarks: dict | None = None, marks: dict | None = None, reach=(60.0, 12.0), refresh: int = 6,
             w_normal: float = 14.0, w_beta: float = 0.02, w_view_pose: float = 260.0, lr: float = 1.0, log=print) -> State:
    rng = np.random.default_rng(0)
    ps = {k: getattr(st, k).clone().requires_grad_(True) for k in ("beta", "pose", "view_pose", "cam", "lens")}
    pose0 = st.pose.clone()
    opt = torch.optim.Adam([
        {"params": [ps["beta"]], "lr": 0.05 * lr}, {"params": [ps["pose"]], "lr": 0.008 * lr},
        {"params": [ps["view_pose"]], "lr": 0.003 * lr}, {"params": [ps["cam"]], "lr": 0.004 * lr},
        {"params": [ps["lens"]], "lr": 0.02 * lr},
    ])
    fingers = torch.as_tensor([("hand_" in n) or ("eye" in n) for n in skin.names])
    t0, corr = time.monotonic(), None
    for it in range(steps):
        f = it / max(1, steps - 1)
        for g, base in zip(opt.param_groups, (0.05, 0.008, 0.003, 0.004, 0.02)):
            g["lr"] = base * lr * (1.0 - 0.85 * f)
        cur = State(ps["beta"], ps["pose"], ps["view_pose"], ps["cam"], st.offset, ps["lens"])
        rest, joints = skin.rest(cur.beta)
        rest = rest + st.offset
        opt.zero_grad()
        posed, true, cams = zip(*(seen(skin, cur, vw, k, rest, joints) for k, vw in enumerate(views)))
        nrm = [vertex_normals(v, skin.tris_t) for v in true]
        if it in (36, 96) and not marks:  # marks come from a second pass, whose cameras are already placed
            moved = search_turn(skin, cur, views, [v.detach().numpy().astype(np.float64) for v in posed], [n.detach().numpy() for n in nrm])
            log(f"[body {it:4d}] camera search moved (deg): {moved}")
            cams = [camera(cur, vw, k) for k, vw in enumerate(views)]
        if it % refresh == 0:
            rp = reach[0] + (reach[1] - reach[0]) * min(1.0, f / 0.6)
            corr = [correspond(skin, v.detach().numpy().astype(np.float64), n.detach().numpy(), _freeze(c), vw, rp * vw.height / 624, 5000, rng, it >= 60 and it % (refresh * 4) == 0)
                    for v, n, c, vw in zip(posed, nrm, cams, views)]
        loss = sum(evidence_loss(v, n, c, k, vw, w_normal * min(1.0, 0.25 + 1.5 * f)) for v, n, c, k, vw in zip(posed, nrm, cams, corr, views)) / len(views)
        if landmarks:
            loss = loss + landmark_loss(posed, cams, views, landmarks)
        if marks:
            loss = loss + hand_loss(skin, cur, cams, views, marks)
        dp = ps["pose"] - pose0
        loss = loss + w_beta * (ps["beta"] ** 2).mean() * 10 + 1.5 * (dp[~fingers] ** 2).sum() + (1.0 if marks else 12.0) * (dp[fingers] ** 2).sum()
        vp, cm = ps["view_pose"], ps["cam"]
        loss = loss + w_view_pose * (vp ** 2).sum() / len(views) + w_view_pose * (vp.mean(0) ** 2).sum()
        lvl = torch.as_tensor([abs(vw.el0) < 1 for vw in views]).float()
        loss = loss + (30.0 * cm[:, 0] ** 2 + (400.0 * lvl + 8.0 * (1 - lvl)) * cm[:, 1] ** 2 + 400.0 * cm[:, 2] ** 2 + 120.0 * cm[:, 3] ** 2).sum() / len(views)
        loss = loss + 4000.0 * cm[0, 0] ** 2 + 2000.0 * cm[0, 3] ** 2
        loss.backward()
        opt.step()
        ps["lens"].data.clamp_(0.0, 0.5)
        if it % (refresh * 5) == 0 or it == steps - 1:
            log(f"[body {it:4d}] loss={float(loss):7.3f} lens={float(ps['lens']):.2f} iou=" + " ".join(f"{c['iou']:.3f}" for c in corr) + " | deg=" + " ".join(f"{c['deg']:.0f}" for c in corr) + f" | {time.monotonic() - t0:.0f}s")
    return State(*(ps[k].detach() for k in ("beta", "pose", "view_pose", "cam")), st.offset, ps["lens"].detach())


def hand_loss(skin: Skin, st: State, cams, views, marks) -> torch.Tensor:
    """Squared-ish millimetres between the body's finger joints and the ones found in the photographs."""
    from .hand_marks import chain, posed_joints, project

    total = 0.0
    for k, vw in enumerate(views):
        for side in ("left", "right"):
            if (vw.name, side) not in marks:
                continue
            q, w = marks[vw.name, side]
            p = project(posed_joints(skin, st, k)[chain(skin, side)], cams[k], vw, st.lens)
            e2 = ((p - torch.as_tensor(q * [vw.width, vw.height]).float()) ** 2).sum(1) * (1000.0 * vw.scale0 / vw.width) ** 2
            w = torch.as_tensor(w).float()
            total = total + (w * (torch.sqrt(1 + e2 / 25.0) - 1) * 25.0).sum() / w.sum()
    return total / len(marks)


def fit_hands(skin: Skin, views: list[View], st: State, *, marks: dict | None = None, steps: int = 90, reach=(14.0, 5.0), refresh: int = 6, w_normal: float = 60.0, log=print) -> State:
    """Pose the fingers on hand evidence alone. In the whole-body score they are too small a share to move."""
    rng = np.random.default_rng(0)
    free = torch.as_tensor([("_hand" in n) for n in skin.names])
    joint, wrist = st.pose.clone().requires_grad_(True), st.view_pose.clone().requires_grad_(True)
    hand_of_view = torch.as_tensor(["_hand" in n for n in VIEW_JOINTS])
    opt = torch.optim.Adam([{"params": [joint], "lr": 0.012}, {"params": [wrist], "lr": 0.004}])
    rest, joints = skin.rest(st.beta)
    rest = rest + st.offset
    hands = torch.as_tensor(skin.hands)
    corr, t0, first = None, time.monotonic(), None
    for it in range(steps):
        f = it / max(1, steps - 1)
        cur = State(st.beta, joint, wrist, st.cam, st.offset, st.lens)
        posed, true, cams = zip(*(seen(skin, cur, vw, k, rest, joints) for k, vw in enumerate(views)))
        nrm = [vertex_normals(v, skin.tris_t) for v in true]
        if it % refresh == 0:
            corr = []
            for v, n, c, vw in zip(posed, nrm, cams, views):
                q = correspond(skin, v.detach().numpy().astype(np.float64), n.detach().numpy(), _freeze(c), vw, (reach[0] + (reach[1] - reach[0]) * f) * vw.height / 1248, 60000, rng)
                o, i = hands[q["tri"]].all(1), hands[q["itri"]].all(1)
                corr.append({**{k: q[k][o] for k in ("tri", "bc", "q", "n", "w")}, **{k: q[k][i] for k in ("itri", "ibc", "in", "iw")}})
                for key in ("w", "iw"):  # hands only here, so they share the weight among themselves
                    corr[-1][key] = corr[-1][key] / corr[-1][key].mean().clamp_min(1e-9)
        loss = sum(evidence_loss(v, n, c, q, vw, w_normal) for v, n, c, q, vw in zip(posed, nrm, cams, corr, views) if len(q["tri"]) > 50 and len(q["itri"]) > 50) / len(views)
        first = float(loss) if first is None else first
        if marks:
            loss = loss + 2.0 * hand_loss(skin, cur, cams, views, marks)
        total = loss + 1.0 * ((joint - st.pose)[free] ** 2).sum() + 40.0 * (wrist[:, hand_of_view] ** 2).sum() / len(views)
        opt.zero_grad()
        total.backward()
        joint.grad[~free] = 0
        wrist.grad[:, ~hand_of_view] = 0
        opt.step()
    turn = torch.rad2deg((joint - st.pose)[free].norm(dim=1)).detach()
    log(f"[hands] loss {first:.1f} to {float(loss):.1f}, joints turned {float(turn.median()):.0f} deg typically, {float(turn.max()):.0f} at most, {time.monotonic() - t0:.0f}s")
    return State(st.beta, joint.detach(), wrist.detach(), st.cam, st.offset, st.lens)


def landmark_loss(posed, cams, views, landmarks) -> torch.Tensor:
    total = 0.0
    for k, vw in enumerate(views):
        if vw.name not in landmarks:
            continue
        idx, uv, w = landmarks[vw.name]
        r, u, _, ppm, cx, cy = cams[k]
        p = posed[k][idx]
        q = torch.stack([ppm * (p @ r) + cx, -ppm * (p @ u) + cy], 1)
        e2 = ((q - uv * torch.tensor([vw.width, vw.height])) ** 2).sum(1) * (1000.0 * vw.scale0 / vw.width) ** 2
        total = total + 0.5 * (w * (torch.sqrt(1 + e2 / 16.0) - 1) * 16.0).sum() / w.sum()
    return total
