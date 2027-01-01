"""Known bodies rendered as if they were photographs, so a fit can be scored against the truth in millimetres."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.sparse.linalg import splu
from scipy import sparse

from ..normal_depth import encode_normal_map
from .fit import State, camera, pose_body, view_rotvec
from .surface import graph_laplacian
from .model import VIEW_JOINTS, VIEW_ORDER, Skin, View, raster, vertex_normals

AZ_EL = {"front": (0, 0), "front_west": (45, 0), "front_east": (-45, 0), "west": (90, 0), "east": (-90, 0), "back_west": (135, 0),
         "back_east": (-135, 0), "back": (180, 0), "above": (0, 28), "below": (0, -22)}


def make(ws: Path, skin: Skin, *, heavy: float, seed: int, pose_jitter_deg: float, width: int = 1664) -> State:
    """Write masks, normals and nominal cameras for one body; the true state is saved beside them."""
    rng = np.random.default_rng(seed)
    height = width * 3 // 2
    st = State.initial(skin, len(VIEW_ORDER))
    names = [skin.adapter.identity_names[i] for i in skin.identity]
    for i, n in enumerate(names):
        if n.startswith("body_"):
            st.beta[i] = float(rng.normal() * (0.9 if int(n.split("_")[1]) < 12 else 0.4))
        elif n.startswith("face_"):
            st.beta[i] = float(rng.normal() * 0.6)
    # A belly, seat and chest the identity model cannot express, so the free-form stage is tested as well.
    rest, _ = skin.rest(st.beta)
    n = vertex_normals(rest, skin.tris_t)
    r = rest.numpy()
    bump = np.zeros(len(r))
    for c, s, a in (((0, 1.02, 0.12), 0.12, 0.060), ((0.09, 0.90, -0.11), 0.08, 0.030), ((-0.09, 0.90, -0.11), 0.08, 0.030), ((0, 1.28, 0.12), 0.09, 0.022)):
        bump += a * heavy * np.exp(-((r - np.array(c)) ** 2).sum(1) / (2 * s * s))
    bump[skin.cavity | skin.hands] = 0
    lu = splu((sparse.eye(len(r)) + 4 * graph_laplacian(skin.quads, len(r))).tocsc())
    st.offset = torch.as_tensor(lu.solve(n.numpy() * bump[:, None])).float()
    jit = np.deg2rad(pose_jitter_deg)
    st.view_pose = torch.as_tensor(rng.normal(0, jit, (len(VIEW_ORDER), len(VIEW_JOINTS), 3))).float()
    st.cam[:, 0] = torch.as_tensor(rng.normal(0, np.deg2rad(2.0), len(VIEW_ORDER)))
    st.cam[0, 0] = 0
    st.cam[-2:, 1] = torch.as_tensor(np.deg2rad([-9.0, 7.0]))
    st.cam[:, 3] = torch.as_tensor(rng.normal(0, 0.01, len(VIEW_ORDER)))
    st.cam[0, 3] = 0
    rest, joints = skin.rest(st.beta)
    (ws / "maps").mkdir(parents=True, exist_ok=True)
    cams = {}
    for k, name in enumerate(VIEW_ORDER):
        az, el = AZ_EL[name]
        cams[name] = {"camera": {"azimuth_deg": az, "elevation_deg": el, "ortho_scale_m": 1.38889, "camera_mode": "ortho", "width": width, "height": height}}
        stub = View(name, width, height, None, None, None, None, None, None, az, el, 1.38889)
        v, _ = pose_body(skin, st, rest + st.offset, joints, view_rotvec(skin, st, k))
        vn = vertex_normals(v, skin.tris_t).numpy()
        r_, u_, t_, ppm, cx, cy = (x.numpy().astype(np.float64) if x.ndim else float(x) for x in camera(st, stub, k))
        cam, (tid, _) = raster(v.numpy().astype(np.float64), skin.tris, r_, u_, t_, ppm, cx, cy, width, height)
        hit = tid >= 0
        ys, xs = np.nonzero(hit)
        from .model import barycentric
        b = barycentric(cam, v.numpy().astype(np.float64), skin.tris, tid[ys, xs], np.stack([xs, ys], 1).astype(float))
        nw = np.einsum("ik,ikj->ij", b, vn[skin.tris[tid[ys, xs]]])
        img = np.zeros((height, width, 3))
        img[..., 2] = 1
        img[ys, xs] = nw @ np.stack([r_, u_, t_], 1)
        Image.fromarray(encode_normal_map(img, mask=hit)).save(ws / "maps" / f"{name}_normal.png")
        Image.fromarray(hit.astype(np.uint8) * 255).save(ws / "maps" / f"{name}_mask.png")
    (ws / "cameras.json").write_text(json.dumps(cams, indent=1))
    st.save(ws / "truth.npz")
    return st


def surface_error(skin: Skin, st: State, truth: State) -> dict[str, float]:
    """Point-to-surface distance between rest shapes after rigid alignment and scale, so pose is not counted."""
    from scipy.spatial import cKDTree

    def world(s: State) -> tuple[np.ndarray, np.ndarray]:
        rest, j = skin.rest(s.beta)
        v = rest + s.offset
        return v.numpy().astype(np.float64), vertex_normals(v, skin.tris_t).numpy().astype(np.float64)

    a, _ = world(st)
    b, bn = world(truth)
    keep = ~skin.cavity
    tree = cKDTree(b[keep])
    x = a[keep].copy()
    for _ in range(20):
        _, j = tree.query(x)
        q = b[keep][j]
        mx, mq = x.mean(0), q.mean(0)
        U, S, Vt = np.linalg.svd((x - mx).T @ (q - mq))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = (U @ D @ Vt).T
        s = (S * np.diag(D)).sum() / ((x - mx) ** 2).sum()
        x = s * (x - mx) @ R.T + mq
    _, j = tree.query(x)
    e = np.abs(((x - b[keep][j]) * bn[keep][j]).sum(1)) * 1000
    hands = skin.hands[keep]
    y = skin.v0.numpy()[keep, 1]
    parts = {"all": np.ones_like(hands), "hands": hands, "head": y > 1.49, "torso": (y > 0.8) & (y < 1.45) & (np.abs(skin.v0.numpy()[keep, 0]) < 0.17), "feet": y < 0.09}
    return {f"{k}_{lab}": round(float(np.percentile(e[m], p)), 2) for k, m in parts.items() for lab, p in (("p50", 50), ("p95", 95))}
