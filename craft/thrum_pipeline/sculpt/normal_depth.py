"""Camera-space Normal Map, Relative Depth Map, and Exact Z-Buffer Visibility for Clay Sculpting.

Supports BOTH:
- Nano Banana camera-space normal maps (`RGB = 127.5*(1-nx, 1+ny, 1+nz)`) and 15-stop rainbow depth maps
- Standard OpenGL/Blender camera-space normal maps (`RGB = 127.5*(1+nx, 1+ny, 1+nz)`) and grayscale depth maps

Includes automatic normal-axis sign verification against the Stage A parametric mesh and robust
IRLS affine calibration for relative depth maps so flat or flipped maps safely get zero weight.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


_RAINBOW_STOPS_RGB = np.array(
    [
        [0, 0, 0],
        [128, 0, 0],
        [255, 0, 0],
        [255, 128, 0],
        [255, 255, 0],
        [128, 255, 0],
        [0, 255, 0],
        [0, 255, 128],
        [0, 255, 255],
        [0, 128, 255],
        [0, 0, 255],
        [128, 0, 255],
        [255, 0, 255],
        [255, 128, 204],
        [255, 192, 218],
    ],
    dtype=np.float32,
)
_RAINBOW_DIST_M = np.array(
    [0.0, 0.38, 0.8, 1.28, 1.83, 2.47, 3.23, 4.14, 5.28, 6.73, 8.71, 11.6, 16.5, 27.4, 50.0],
    dtype=np.float32,
)
_RAINBOW_TREE: tuple[cKDTree, np.ndarray] | None = None


def _get_rainbow_lut() -> tuple[cKDTree, np.ndarray]:
    global _RAINBOW_TREE
    if _RAINBOW_TREE is None:
        t = np.arange(0.0, 14.001, 0.01, dtype=np.float32)
        idx = np.arange(len(_RAINBOW_DIST_M), dtype=np.float32)
        cols = np.stack([np.interp(t, idx, _RAINBOW_STOPS_RGB[:, c]) for c in range(3)], axis=-1)
        dists = np.interp(t, idx, _RAINBOW_DIST_M).astype(np.float32)
        _RAINBOW_TREE = (cKDTree(cols), dists)
    return _RAINBOW_TREE


def decode_normal_map(rgb: np.ndarray, *, blur_sigma: float = 0.85) -> np.ndarray:
    """Decode `(H, W, 3)` uint8 normal map into unit `(H, W, 3)` float32 vectors in camera space.

    Uses Nano Banana's `127.5 * (1 - nx, 1 + ny, 1 + nz)` default convention; call
    `verify_normal_map_sign` against the initial Stage A mesh to automatically handle
    standard `(+nx, +ny, +nz)` Blender/OpenGL normal maps too.
    """
    arr = rgb.astype(np.float32) / 127.5 - 1.0
    if blur_sigma > 0.0:
        arr = cv2.GaussianBlur(arr, (0, 0), float(blur_sigma))
    arr[..., 0] = -arr[..., 0]
    # Enforce physical camera-facing hemisphere (matching web/sculpt.js max(0.02, ...)):
    # diffusion normal estimators can occasionally emit negative B (< 128) on foreshortened
    # limbs/feet, which no visible front-facing triangle can physically match.
    arr[..., 2] = np.maximum(0.02, arr[..., 2])
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(1e-6, norm)).astype(np.float32)


def encode_normal_map(
    n_cam: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    sign_x: float = -1.0,
    sign_y: float = 1.0,
) -> np.ndarray:
    """Encode unit `(H, W, 3)` camera-space normals back into uint8 RGB PNG pixels.

    Defaults (`sign_x=-1.0, sign_y=1.0`) match `decode_normal_map` and `/sculpt.html`'s
    `uNormalSign = (-1, 1)` convention (`RGB = 127.5 * (1 - nx, 1 + ny, 1 + nz)`).
    """
    n = np.asarray(n_cam, dtype=np.float64)
    n = n / np.maximum(1e-8, np.linalg.norm(n, axis=-1, keepdims=True))
    r = np.clip((n[..., 0] * float(sign_x) * 0.5 + 0.5) * 255.0, 0.0, 255.0)
    g = np.clip((n[..., 1] * float(sign_y) * 0.5 + 0.5) * 255.0, 0.0, 255.0)
    b = np.clip((n[..., 2] * 0.5 + 0.5) * 255.0, 0.0, 255.0)
    rgb = np.rint(np.stack([r, g, b], axis=-1)).astype(np.uint8)
    if mask is not None:
        rgb[~(np.asarray(mask) > 0)] = 0
    return rgb


def calibrate_normal_map_to_ortho(
    n_cam: np.ndarray,
    verts_bl: np.ndarray,
    faces: np.ndarray,
    cam: Any,
    mask: np.ndarray,
    *,
    use_yaw: bool = True,
    max_pitch_slope_deg_m: float = 16.0,
    max_pitch0_deg: float = 12.0,
    max_yaw0_deg: float = 8.0,
    min_gain_deg: float = 0.25,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Asset-agnostic SO(3) camera-ray perspective-pitch & yaw-bias calibration for normal maps.

    Single-view normal predictors trained on perspective photos (such as Lotus-Normal) systematically
    predict camera-ray-relative normals whose vertical pitch tilts linearly from top to bottom of the
    frame (`dpitch(y_m) = slope * y_m + pitch0`, equivalent to a pinhole camera at `D = 1 / tan(-slope)`)
    even on orthographic turnaround renders. Left uncalibrated, that vertical tilt forces orthographic
    surface integration to lean tall assets forward (~10 deg) and contradicts adjacent turnaround views.

    Fits a robust Huber-IRLS 2-parameter vertical pitch model (`slope_deg_m`, `pitch0_deg`) plus an
    optional 1-parameter global yaw bias (`yaw0_deg`, inspired by Dec 18 `field_basis.py`) strictly
    against the upright reference geometry, verifies it improves median angular agreement by at least
    `min_gain_deg`, and applies the exact inverse per-row SO(3) rotation without blurring micro-detail.
    """
    from .sparse_multires import (
        compute_vertex_normals,
        quads_to_triangles,
        rasterize_triangle_id_and_depth,
        unit_vectors,
    )

    h, w = mask.shape
    v_ref = np.asarray(verts_bl, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    t_ref = quads_to_triangles(f_arr).astype(np.int32) if f_arr.shape[1] == 4 else f_arr
    vn_ref = compute_vertex_normals(v_ref, f_arr)
    uv, zc = cam.project(v_ref)
    _, zb = rasterize_triangle_id_and_depth(v_ref, t_ref, cam)
    z_er = cv2.erode(zb, np.ones((3, 3), np.uint8), iterations=1)

    def _bilerp(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        ih, iw = img.shape[:2]
        u = np.clip(pts[:, 0], 0.0, max(0.0, iw - 1.001))
        v = np.clip(pts[:, 1], 0.0, max(0.0, ih - 1.001))
        u0 = np.floor(u).astype(np.int32)
        v0 = np.floor(v).astype(np.int32)
        u1 = np.minimum(u0 + 1, iw - 1)
        v1 = np.minimum(v0 + 1, ih - 1)
        fu = (u - u0).astype(np.float64)
        fv = (v - v0).astype(np.float64)
        if img.ndim == 3:
            fu = fu[:, None]
            fv = fv[:, None]
        return (
            (1.0 - fu) * (1.0 - fv) * img[v0, u0]
            + fu * (1.0 - fv) * img[v0, u1]
            + (1.0 - fu) * fv * img[v1, u0]
            + fu * fv * img[v1, u1]
        )

    z_samp = _bilerp(np.nan_to_num(z_er, nan=1e6, posinf=1e6).astype(np.float64), uv)
    dz = np.abs(z_samp - zc)
    in_m = _bilerp(mask.astype(np.float64), uv) > 0.85
    vis = in_m & (dz < 0.015) & ((vn_ref @ cam.cam_toward) > 0.40)
    n_vis = int(vis.sum())
    if n_vis < 80:
        return np.asarray(n_cam, dtype=np.float32).copy(), {
            "applied": False,
            "samples": n_vis,
            "slope_deg_m": 0.0,
            "pitch0_deg": 0.0,
            "yaw0_deg": 0.0,
        }

    nm_c = unit_vectors(cam.world_normals_to_cam(vn_ref[vis]))
    nr_c = unit_vectors(_bilerp(np.asarray(n_cam, dtype=np.float64), uv[vis]))
    med_before = float(np.median(np.degrees(np.arccos(np.clip(np.sum(nm_c * nr_c, axis=1), -1.0, 1.0)))))

    dpitch = np.degrees(
        np.arctan2(nr_c[:, 1], np.maximum(0.10, nr_c[:, 2]))
        - np.arctan2(nm_c[:, 1], np.maximum(0.10, nm_c[:, 2]))
    )
    ppm = float(cam.px_per_m_ortho) if getattr(cam, "camera_mode", "ortho") == "ortho" else float(max(h, w)) / 1.5
    v_up_m = (h * 0.5 - uv[vis, 1]) / max(1.0, ppm)

    # Robust Huber-IRLS linear fit: dpitch(v_up_m) = slope * v_up_m + pitch0
    A = np.column_stack([v_up_m, np.ones_like(v_up_m)])
    w_irls = np.ones_like(v_up_m)
    coef = np.zeros(2, dtype=np.float64)
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(A * w_irls[:, None], dpitch * w_irls, rcond=None)
        w_irls = 1.0 / np.sqrt(1.0 + ((dpitch - A @ coef) / 6.0) ** 2)

    slope = float(np.clip(coef[0], -float(max_pitch_slope_deg_m), float(max_pitch_slope_deg_m)))
    pitch0 = float(np.clip(coef[1], -float(max_pitch0_deg), float(max_pitch0_deg)))

    # Apply exact per-row SO(3) un-pitch Rx(-(slope*y_m + pitch0)) first, then fit exact un-yaw Ry(-yaw0)
    ys_m = (h * 0.5 - np.arange(h, dtype=np.float64)) / max(1.0, ppm)
    th_p = np.radians(-(slope * ys_m + pitch0))[:, None]
    cp, sp = np.cos(th_p), np.sin(th_p)
    nc = np.asarray(n_cam, dtype=np.float64)
    nx0, ny0, nz0 = nc[:, :, 0], nc[:, :, 1], nc[:, :, 2]
    ny1 = ny0 * cp + nz0 * sp
    nz1 = -ny0 * sp + nz0 * cp
    n_unp = np.stack([nx0, ny1, np.maximum(0.02, nz1)], axis=-1)
    n_unp = n_unp / np.maximum(1e-8, np.linalg.norm(n_unp, axis=-1, keepdims=True))

    if use_yaw:
        nr_p = unit_vectors(_bilerp(n_unp, uv[vis]))
        dyaw = np.degrees(
            np.arctan2(nr_p[:, 0], np.maximum(0.10, nr_p[:, 2]))
            - np.arctan2(nm_c[:, 0], np.maximum(0.10, nm_c[:, 2]))
        )
        yaw0 = float(np.clip(np.median(dyaw), -float(max_yaw0_deg), float(max_yaw0_deg)))
    else:
        yaw0 = 0.0

    th_y = np.radians(-yaw0)
    cy, sy = np.cos(th_y), np.sin(th_y)
    nx2 = n_unp[:, :, 0] * cy + n_unp[:, :, 2] * sy
    nz2 = -n_unp[:, :, 0] * sy + n_unp[:, :, 2] * cy
    out = np.stack([nx2, n_unp[:, :, 1], np.maximum(0.02, nz2)], axis=-1)
    out = out / np.maximum(1e-8, np.linalg.norm(out, axis=-1, keepdims=True))

    nr_after = unit_vectors(_bilerp(out, uv[vis]))
    med_after = float(np.median(np.degrees(np.arccos(np.clip(np.sum(nm_c * nr_after, axis=1), -1.0, 1.0)))))
    applied = (med_before - med_after) >= float(min_gain_deg)
    implied_d = round(float(1.0 / np.tan(np.radians(-slope))), 2) if slope < -0.5 else None
    implied_zc = round(float(pitch0 / (-slope)), 2) if slope < -0.5 else None
    info = {
        "applied": bool(applied),
        "samples": n_vis,
        "slope_deg_m": round(slope if applied else 0.0, 2),
        "pitch0_deg": round(pitch0 if applied else 0.0, 2),
        "yaw0_deg": round(yaw0 if applied else 0.0, 2),
        "implied_distance_m": implied_d if applied else None,
        "implied_z_cam_m": implied_zc if applied else None,
        "med_before_deg": round(med_before, 2),
        "med_after_deg": round(med_after if applied else med_before, 2),
    }
    return (out.astype(np.float32) if applied else np.asarray(n_cam, dtype=np.float32).copy()), info


def decode_depth_map(rgb: np.ndarray, *, blur_sigma: float = 0.7) -> tuple[np.ndarray, bool]:
    """Decode `(H, W, 3)` uint8 depth map into `(depth_map, is_grayscale)`.

    Returns values where LARGER = CLOSER to camera (`-distance_m` for rainbow maps).
    """
    if rgb.ndim == 2 or float(np.mean(np.ptp(rgb[..., :3], axis=2))) < 4.0:
        gray = rgb if rgb.ndim == 2 else rgb[..., 0]
        d = gray.astype(np.float32) / 255.0
        if blur_sigma > 0.0:
            d = cv2.GaussianBlur(d, (0, 0), float(blur_sigma))
        return d, True

    tree, dists = _get_rainbow_lut()
    h, w = rgb.shape[:2]
    packed = (
        (rgb[..., 0].astype(np.uint32) << 16)
        | (rgb[..., 1].astype(np.uint32) << 8)
        | rgb[..., 2].astype(np.uint32)
    ).ravel()
    uniq, inv = np.unique(packed, return_inverse=True)
    cols_in = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=-1).astype(np.float32)
    _, nn = tree.query(cols_in)
    # Negate distance so closer to camera = larger positive value (matching -zc)
    d = (-dists[nn])[inv].reshape(h, w).astype(np.float32)
    if blur_sigma > 0.0:
        d = cv2.GaussianBlur(d, (0, 0), float(blur_sigma))
    return d, False


def compute_skin_vertex_normals_torch(verts_bl: torch.Tensor, tris_t: torch.Tensor) -> torch.Tensor:
    """Exact differentiable area-weighted unit vertex normals in Blender Z-up space."""
    v0 = verts_bl[tris_t[:, 0]]
    v1 = verts_bl[tris_t[:, 1]]
    v2 = verts_bl[tris_t[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(verts_bl)
    vn.index_add_(0, tris_t[:, 0], fn)
    vn.index_add_(0, tris_t[:, 1], fn)
    vn.index_add_(0, tris_t[:, 2], fn)
    return vn / torch.clamp(torch.linalg.norm(vn, dim=-1, keepdim=True), min=1e-8)


def compute_visible_skin_vertices(
    verts_bl_np: np.ndarray,
    skin_tris_np: np.ndarray,
    skin_mask_np: np.ndarray,
    *,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    fx: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    interior_mask_np: np.ndarray,
    z_tol_m: float = 0.0055,
    min_nz: float = 0.22,
    bottom_cut_z: float | None = None,
) -> np.ndarray:
    """Return strictly front-visible exterior skin vertex indices via exact triangle z-buffer."""
    rel = verts_bl_np - cam_pos[None, :]
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd
    inv_z = 1.0 / np.maximum(zc, 1e-4)
    u = fx * (xc * inv_z) + cx
    v = -fx * (yc * inv_z) + cy

    # Back-face cull & compute area-weighted vertex normals
    v0 = verts_bl_np[skin_tris_np[:, 0]]
    v1 = verts_bl_np[skin_tris_np[:, 1]]
    v2 = verts_bl_np[skin_tris_np[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fc = (v0 + v1 + v2) / 3.0
    front_tri = np.einsum("ij,ij->i", fn, cam_pos[None, :] - fc) > 0.0
    if bottom_cut_z is not None:
        front_tri &= fc[:, 2] >= (bottom_cut_z - 0.04)
    ft_idx = np.flatnonzero(front_tri)
    if len(ft_idx) == 0:
        return np.zeros((0,), dtype=np.int64)

    # Painter's algorithm z-buffer (back-to-front) using OpenCV fillConvexPoly on front-facing triangles
    tri_z = zc[skin_tris_np[ft_idx]].mean(axis=1)
    order = np.argsort(-tri_z)  # farthest first -> nearest overwrites!
    z_buf = np.full((height, width), np.inf, dtype=np.float32)
    uv_int = np.rint(np.stack([u, v], axis=-1)).astype(np.int32)
    tri_pts = uv_int[skin_tris_np[ft_idx[order]]]
    tri_z_ord = tri_z[order].astype(np.float32)

    # Filter out-of-frame triangles once before looping
    in_x = (tri_pts[:, :, 0].max(axis=1) >= 0) & (tri_pts[:, :, 0].min(axis=1) < width)
    in_y = (tri_pts[:, :, 1].max(axis=1) >= 0) & (tri_pts[:, :, 1].min(axis=1) < height)
    keep = np.flatnonzero(in_x & in_y)
    for k in keep:
        cv2.fillConvexPoly(z_buf, tri_pts[k], float(tri_z_ord[k]))

    # Compute vertex normals in camera space (+Z toward camera = -fwd)
    vn = np.zeros_like(verts_bl_np)
    np.add.at(vn, skin_tris_np[:, 0], fn)
    np.add.at(vn, skin_tris_np[:, 1], fn)
    np.add.at(vn, skin_tris_np[:, 2], fn)
    vn /= np.maximum(1e-8, np.linalg.norm(vn, axis=1, keepdims=True))
    nz_cam = -(vn @ fwd)

    # Candidate skin vertices inside interior mask and front-facing
    skin_ids = np.flatnonzero(skin_mask_np)
    if bottom_cut_z is not None:
        skin_ids = skin_ids[verts_bl_np[skin_ids, 2] >= bottom_cut_z]
    ui = np.rint(u[skin_ids]).astype(np.int32)
    vi = np.rint(v[skin_ids]).astype(np.int32)
    inb = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    skin_ids = skin_ids[inb]
    ui = ui[inb]
    vi = vi[inb]

    in_mask = interior_mask_np[vi, ui]
    # Check 3x3 min depth neighborhood around (ui, vi) to tolerate 1-px raster discretization at ridges
    z_min_pad = cv2.erode(z_buf, np.ones((3, 3), np.uint8), iterations=1)
    vis = in_mask & (nz_cam[skin_ids] >= min_nz) & (zc[skin_ids] <= z_min_pad[vi, ui] + z_tol_m)
    return skin_ids[vis].astype(np.int64)


def verify_normal_map_sign(
    n_map: np.ndarray,
    verts_bl_np: np.ndarray,
    skin_tris_np: np.ndarray,
    vis_vidx: np.ndarray,
    *,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    fx: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, tuple[float, float], float]:
    """Auto-detect `(sign_x, sign_y)` of `n_map` against the parametric mesh so axes never flip."""
    if len(vis_vidx) < 40:
        return n_map, (1.0, 1.0), 0.0
    v0 = verts_bl_np[skin_tris_np[:, 0]]
    v1 = verts_bl_np[skin_tris_np[:, 1]]
    v2 = verts_bl_np[skin_tris_np[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts_bl_np)
    np.add.at(vn, skin_tris_np[:, 0], fn)
    np.add.at(vn, skin_tris_np[:, 1], fn)
    np.add.at(vn, skin_tris_np[:, 2], fn)
    vn /= np.maximum(1e-8, np.linalg.norm(vn, axis=1, keepdims=True))

    v_sub = verts_bl_np[vis_vidx]
    rel = v_sub - cam_pos[None, :]
    zc = np.maximum(rel @ fwd, 1e-4)
    u = np.clip(np.rint(fx * ((rel @ right) / zc) + cx).astype(np.int32), 0, n_map.shape[1] - 1)
    v = np.clip(np.rint(-fx * ((rel @ up) / zc) + cy).astype(np.int32), 0, n_map.shape[0] - 1)

    n_mesh = np.stack([vn[vis_vidx] @ right, vn[vis_vidx] @ up, -(vn[vis_vidx] @ fwd)], axis=-1)
    n_obs = n_map[v, u]
    # Focus on sloped regions where |nx| or |ny| > 0.25 so X/Y sign is unmistakable
    sloped = (np.abs(n_mesh[:, 0]) > 0.22) | (np.abs(n_mesh[:, 1]) > 0.22)
    if int(sloped.sum()) < 20:
        sloped = np.ones(len(vis_vidx), dtype=bool)

    best_score = -1e9
    best_sign = (1.0, 1.0)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            cand = n_obs[sloped] * np.array([sx, sy, 1.0], dtype=np.float32)
            score = float(np.mean(np.sum(n_mesh[sloped] * cand, axis=1)))
            if score > best_score:
                best_score = score
                best_sign = (sx, sy)
    out = n_map.copy()
    out[..., 0] *= best_sign[0]
    out[..., 1] *= best_sign[1]
    return out, best_sign, best_score


def calibrate_depth_irls(
    d_obs_np: np.ndarray,
    z_near_np: np.ndarray,
    *,
    allow_negative_slope: bool = False,
) -> tuple[float, float, float]:
    """Robust IRLS affine fit `z_near ~= a * d_obs + b` where `z_near = -zc` (larger = closer).

    Returns `(a, b, quality)` in `[0, 1]`. Flat or inverted depth maps receive `quality = 0`.
    """
    if len(d_obs_np) < 80 or float(np.std(d_obs_np)) < 1e-4 or float(np.std(z_near_np)) < 1e-4:
        return 0.0, 0.0, 0.0
    mid = float(np.median(d_obs_np))
    x = (d_obs_np - mid).astype(np.float64)
    y = z_near_np.astype(np.float64)
    A = np.column_stack([x, np.ones_like(x)])
    w = np.ones_like(x)
    a, b = 0.0, 0.0
    for _ in range(5):
        Aw = A * w[:, None]
        yw = y * w
        sol, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        a, b = float(sol[0]), float(sol[1])
        resid = y - (a * x + b)
        w = 1.0 / np.sqrt(1.0 + (resid / 0.008) ** 2)

    if not allow_negative_slope and a <= 0.0:
        return 0.0, 0.0, 0.0
    # IRLS-weighted correlation so a few gross background/silhouette outliers don't kill a clean fit
    w_norm = w / np.maximum(1e-12, np.sum(w))
    mx = float(np.sum(w_norm * x))
    my = float(np.sum(w_norm * y))
    dx = x - mx
    dy = y - my
    denom = float(np.sqrt(np.sum(w_norm * dx * dx) * np.sum(w_norm * dy * dy)))
    corr = float(np.sum(w_norm * dx * dy) / denom) if denom > 1e-12 else 0.0
    if not np.isfinite(corr):
        return 0.0, 0.0, 0.0
    eff_corr = abs(corr) if allow_negative_slope else corr
    med_err = float(np.median(np.abs(y - (a * x + b))))
    q_err = float(np.clip((0.018 - med_err) / 0.014, 0.0, 1.0))
    q_corr = float(np.clip((eff_corr - 0.30) / 0.50, 0.0, 1.0))
    quality = q_err * q_corr
    return float(a), float(b - mid * a), float(quality)


def sample_map_bilinear(field_t: torch.Tensor, uv: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Differentiably sample `(C, H, W)` tensor at pixel coordinates `uv (K, 2)` -> `(K, C)`."""
    gx = (uv[:, 0] / max(1.0, float(width - 1))) * 2.0 - 1.0
    gy = (uv[:, 1] / max(1.0, float(height - 1))) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    out = F.grid_sample(
        field_t.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return out.squeeze(0).squeeze(-1).transpose(0, 1)


def view_normal_and_depth_loss(
    verts_bl: torch.Tensor,
    vn_bl: torch.Tensor,
    obs: dict[str, Any],
    vis_vidx: np.ndarray,
    *,
    depth_affine: tuple[float, float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Differentiable dense camera-space normal loss + calibrated relative depth loss on visible vertices."""
    dev = verts_bl.device
    zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
    if len(vis_vidx) < 40 or (obs.get("normal_t") is None and obs.get("depth_t") is None):
        return zero, zero, 0.0, 0.0

    idx_t = torch.tensor(vis_vidx, dtype=torch.long, device=dev)
    v_sub = verts_bl[idx_t]
    vn_sub = vn_bl[idx_t]

    rel = v_sub - obs["cam_pos_t"].unsqueeze(0)
    xc = rel @ obs["right_t"]
    yc = rel @ obs["up_t"]
    zc = rel @ obs["fwd_t"]
    inv_z = 1.0 / torch.clamp(zc, min=1e-4)
    u = obs["fx"] * (xc * inv_z) + obs["cx"]
    v = -obs["fx"] * (yc * inv_z) + obs["cy"]
    uv = torch.stack([u, v], dim=-1)

    # Mesh vertex normals in camera space (+X right, +Y up, +Z toward camera = -fwd)
    n_cam = torch.stack(
        [vn_sub @ obs["right_t"], vn_sub @ obs["up_t"], -(vn_sub @ obs["fwd_t"])],
        dim=-1,
    )
    n_cam = n_cam / torch.clamp(torch.linalg.norm(n_cam, dim=-1, keepdim=True), min=1e-8)
    vis_w = torch.clamp(n_cam[:, 2], 0.0, 1.0)

    loss_n = zero
    med_deg = 0.0
    if obs.get("normal_t") is not None:
        n_obs = sample_map_bilinear(obs["normal_t"], uv, obs["width"], obs["height"])
        n_obs = n_obs / torch.clamp(torch.linalg.norm(n_obs, dim=-1, keepdim=True), min=1e-8)
        cos_sim = torch.clamp((n_cam * n_obs).sum(dim=-1), -1.0, 1.0)
        # Cosine + L2 loss weighted by camera incidence cos(theta)
        per_v = (1.0 - cos_sim) + 0.35 * ((n_cam - n_obs) ** 2).sum(dim=-1)
        loss_n = (per_v * vis_w).sum() / torch.clamp(vis_w.sum(), min=1.0)
        with torch.no_grad():
            med_deg = float(torch.median(torch.acos(torch.clamp(cos_sim, -0.9999, 0.9999))).item() * 180.0 / np.pi)

    loss_d = zero
    med_d_mm = 0.0
    if obs.get("depth_t") is not None and depth_affine is not None:
        a, b, q = depth_affine
        if q > 0.05:
            d_obs = sample_map_bilinear(obs["depth_t"], uv, obs["width"], obs["height"]).squeeze(-1)
            z_target = a * d_obs + b
            z_near = -zc  # larger = closer to camera
            err = z_near - z_target
            # Smooth L1 (Huber, beta=4 mm) in centimetres so scale matches normal/silhouette losses
            per_d = F.smooth_l1_loss(err * 100.0, torch.zeros_like(err), beta=0.40, reduction="none")
            w_d = vis_w * vis_w  # emphasize well-facing interior surfaces
            loss_d = q * (per_d * w_d).sum() / torch.clamp(w_d.sum(), min=1.0)
            with torch.no_grad():
                med_d_mm = float(torch.median(torch.abs(err)).item() * 1000.0)

    return loss_n, loss_d, med_deg, med_d_mm


def integrate_normal_guided_depth(
    n_cam: np.ndarray,
    mask: np.ndarray,
    *,
    macro_depth: np.ndarray | None = None,
    solve_max_side: int = 1536,
    macro_weight: float = 1.8e-4,
    min_nz: float = 0.16,
    max_slope: float = 6.0,
    occlusion_aware: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a camera-space unit normal map into a razor-sharp relative depth map inside `mask`.

    Solves the occlusion-aware screened masked Poisson equation
    `min_Z sum_e w_e (Z_v - Z_u - g_e)^2 + w ||Z - Z_macro||^2`
    where `(p, q) = (-nx / nz, +ny / nz)` in image coordinates `(x right, y down, z toward camera)`.
    Returns `(depth_float_norm [0, 1], depth_u8 [24..248 inside mask, 0 outside])` at the input resolution.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    h0, w0 = mask.shape[:2]
    scale = min(1.0, float(solve_max_side) / float(max(h0, w0)))
    h = max(32, int(round(h0 * scale)))
    w = max(32, int(round(w0 * scale)))

    m_s = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    n_s = cv2.resize(n_cam.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
    n_s /= np.maximum(1e-6, np.linalg.norm(n_s, axis=-1, keepdims=True))

    nz = np.maximum(float(min_nz), n_s[..., 2])
    # Exact camera-space surface height slopes (z increases toward camera, x right, y down):
    # dz/dx = -nx / nz,  dz/dy = +ny / nz
    p = np.clip(-n_s[..., 0] / nz, -float(max_slope), float(max_slope))
    q = np.clip(n_s[..., 1] / nz, -float(max_slope), float(max_slope))

    idx_map = np.full((h, w), -1, dtype=np.int32)
    ys, xs = np.nonzero(m_s)
    n_pix = len(xs)
    if n_pix < 16:
        zeros_f = np.zeros((h0, w0), dtype=np.float32)
        return zeros_f, np.zeros((h0, w0), dtype=np.uint8)
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    # Vectorized interior horizontal and vertical pixel pairs inside mask
    hx = m_s[:, :-1] & m_s[:, 1:]
    hy_i, hx_j = np.nonzero(hx)
    u_h = idx_map[hy_i, hx_j]
    v_h = idx_map[hy_i, hx_j + 1]
    rhs_h = 0.5 * (p[hy_i, hx_j] + p[hy_i, hx_j + 1])

    vy = m_s[:-1, :] & m_s[1:, :]
    vy_i, vx_j = np.nonzero(vy)
    u_v = idx_map[vy_i, vx_j]
    v_v = idx_map[vy_i + 1, vx_j]
    rhs_v = 0.5 * (q[vy_i, vx_j] + q[vy_i + 1, vx_j])

    n_e = len(u_h) + len(u_v)
    u_all = np.concatenate([u_h, u_v])
    v_all = np.concatenate([v_h, v_v])
    g_all = np.concatenate([rhs_h, rhs_v])

    if occlusion_aware:
        gx_n = cv2.Sobel(n_s.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy_n = cv2.Sobel(n_s.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) * 0.25
        grad_n = cv2.GaussianBlur(np.sqrt(np.sum(gx_n * gx_n + gy_n * gy_n, axis=-1)), (5, 5), 1.0)
        gn_h = 0.5 * (grad_n[hy_i, hx_j] + grad_n[hy_i, hx_j + 1])
        gn_v = 0.5 * (grad_n[vy_i, vx_j] + grad_n[vy_i + 1, vx_j])
        gn_all = np.concatenate([gn_h, gn_v]).astype(np.float64)

        nz_h = np.minimum(n_s[hy_i, hx_j, 2], n_s[hy_i, hx_j + 1, 2])
        nz_v = np.minimum(n_s[vy_i, vx_j, 2], n_s[vy_i + 1, vx_j, 2])
        nz_all = np.concatenate([nz_h, nz_v])

        w_data = np.maximum(
            0.18,
            (1.0 / (1.0 + (gn_all / 0.22) ** 2)) * np.clip((nz_all - 0.06) / 0.28, 0.30, 1.0),
        )
        w_smooth = 0.14 * (np.clip((gn_all - 0.14) / 0.30, 0.0, 1.0) ** 2)
    else:
        w_data = np.ones(n_e, dtype=np.float64)
        w_smooth = np.zeros(n_e, dtype=np.float64)

    rows = np.concatenate([np.arange(n_e, dtype=np.int32), np.arange(n_e, dtype=np.int32)])
    cols = np.concatenate([u_all, v_all])
    vals = np.concatenate([np.full(n_e, -1.0), np.full(n_e, 1.0)])
    G = sparse.csr_matrix((vals, (rows, cols)), shape=(n_e, n_pix))
    W_tot = sparse.diags(w_data + w_smooth, format="csr")

    # Smooth boundary distance prior (gentle roll-off at silhouette rim) + optional low-freq macro depth
    dist_rim = cv2.distanceTransform(m_s.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    z_prior = np.zeros(n_pix, dtype=np.float64)
    if macro_depth is not None:
        md = cv2.resize(macro_depth.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
        md_fg = md[m_s]
        # Scale macro prior into pixel-height units (~15% of body width) and smooth heavily
        md_norm = (md - float(np.median(md_fg))) / max(1e-6, float(np.percentile(md_fg, 98) - np.percentile(md_fg, 2)))
        md_smooth = cv2.GaussianBlur(md_norm, (0, 0), sigmaX=max(8.0, w * 0.04))
        span_px = max(12.0, float(np.sqrt(n_pix)) * 0.14)
        z_prior = md_smooth[ys, xs] * span_px
    else:
        # Very mild silhouette-distance envelope when no macro depth is supplied
        z_prior = np.minimum(dist_rim[ys, xs], max(8.0, w * 0.04)) * 0.15

    w_screen = float(macro_weight)
    A = (G.T @ (W_tot @ G)) + sparse.diags(np.full(n_pix, w_screen, dtype=np.float64), format="csr")
    b = (G.T @ (w_data * g_all)) + w_screen * z_prior
    z_sol = spsolve(A.tocsc(), b)

    z_img = np.zeros((h, w), dtype=np.float32)
    z_img[ys, xs] = z_sol.astype(np.float32)

    # Upsample cleanly back to native resolution (inpaint 2px outside mask first to prevent dark border bleed)
    z_pad = z_img.copy()
    fg_med = float(np.median(z_sol))
    z_pad[~m_s] = fg_med
    # Dilate boundary values smoothly into background before bicubic resize
    dil = cv2.dilate(z_img, np.ones((5, 5), np.uint8), iterations=2)
    border = (~m_s) & (cv2.dilate(m_s.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=2) > 0)
    z_pad[border] = dil[border]
    z_hi = cv2.resize(z_pad, (w0, h0), interpolation=cv2.INTER_CUBIC)

    fg_hi = z_hi[mask]
    lo = float(np.percentile(fg_hi, 0.8))
    hi = float(np.percentile(fg_hi, 98.6))
    z_norm = np.where(mask, np.clip((z_hi - lo) / max(1e-6, hi - lo), 0.0, 1.0), 0.0).astype(np.float32)
    z_u8 = np.where(mask, np.rint(24.0 + 224.0 * z_norm), 0).astype(np.uint8)
    return z_norm, z_u8

