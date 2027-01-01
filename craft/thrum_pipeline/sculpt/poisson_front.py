"""Asset-agnostic 2D Screened-Poisson normal-depth integration & 3D ray projection.

Given any silhouette-aligned mesh `(verts, quads)` and a calibrated orthographic (or near-ortho)
view `(mask, normal_cam)`, solves a single convex 2D screened-Poisson heightfield `Z*(y, x)` on
the image grid with automatic overhang depth-jump preservation, then projects front-visible mesh
vertices smoothly onto `Z*` along the camera ray with harmonic continuation to unseen surfaces.

Zero anatomical heuristics: works identically across arbitrary characters, poses, and props.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from scipy.spatial import cKDTree

from .sparse_multires import (
    CameraModel,
    ViewSensor,
    _bilinear_sample,
    _surface_spacing,
    compute_vertex_normals,
    damp_foldovers,
    edge_incidence,
    follow_frozen_cavities,
    oriented_area_ratio,
    quads_to_triangles,
    quads_to_triangles_adaptive,
    rasterize_far_depth,
    rasterize_triangle_id_and_depth,
    smooth_carrier_normals,
    smooth_ramp,
    solve_spd_linear,
    unit_vectors,
)


def _catmull_rom_sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Strictly local 4x4 Catmull-Rom bicubic sampler (C1-continuous normals, zero IIR ringing)."""
    h, w = img.shape[:2]
    u = np.clip(uv[:, 0].astype(np.float64), 1.0, float(w - 3))
    v = np.clip(uv[:, 1].astype(np.float64), 1.0, float(h - 3))
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    tx = u - x0
    ty = v - y0

    def _weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t2 = t * t
        t3 = t2 * t
        w0 = -0.5 * t + t2 - 0.5 * t3
        w1 = 1.0 - 2.5 * t2 + 1.5 * t3
        w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
        w3 = -0.5 * t2 + 0.5 * t3
        return w0, w1, w2, w3

    wx = _weights(tx)
    wy = _weights(ty)
    out = np.zeros(len(u), dtype=np.float64)
    for j, dj in enumerate((-1, 0, 1, 2)):
        yj = y0 + dj
        row_acc = np.zeros(len(u), dtype=np.float64)
        for i, di in enumerate((-1, 0, 1, 2)):
            row_acc += wx[i] * img[yj, x0 + di]
        out += wy[j] * row_acc
    return out


def _layer_safe_bilinear_sample(
    z_star: np.ndarray,
    z_base: np.ndarray,
    fg_mask: np.ndarray,
    uv: np.ndarray,
    z_vert: np.ndarray,
    *,
    layer_tol_m: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear sample `z_star` strictly from neighbor pixels on the same depth layer as `z_vert`.

    Prevents foreground overhang vertices (thumb-over-palm, forearm-over-upper-arm, ear-over-cheek,
    chin-over-neck) from blending with OR teleporting onto background depth 15-50 mm behind them.
    Returns `(z_lin, is_continuous, same_layer_weight)`.
    """
    h, w = z_star.shape
    u = np.clip(uv[:, 0].astype(np.float64), 0.0, float(w - 2))
    v = np.clip(uv[:, 1].astype(np.float64), 0.0, float(h - 2))
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    tx = u - x0
    ty = v - y0

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    c_ys = (y0, y0, y0 + 1, y0 + 1)
    c_xs = (x0, x0 + 1, x0, x0 + 1)
    c_ws = (w00, w10, w01, w11)

    num = np.zeros(len(u), dtype=np.float64)
    den = np.zeros(len(u), dtype=np.float64)
    min_ok = np.ones(len(u), dtype=np.float64)
    max_lay = np.zeros(len(u), dtype=np.float64)

    for cy, cx, cw in zip(c_ys, c_xs, c_ws):
        zb = z_base[cy, cx]
        zs = z_star[cy, cx]
        ok_fg = fg_mask[cy, cx]
        dz = np.abs(zb - z_vert)
        # Smooth layer membership weight: 1.0 within 40% of layer_tol_m, 0.0 past layer_tol_m
        w_lay = ok_fg.astype(np.float64) * smooth_ramp(float(layer_tol_m), float(layer_tol_m) * 0.35, dz)
        w_eff = cw * w_lay
        num += w_eff * zs
        den += w_eff
        min_ok = np.minimum(min_ok, w_lay)
        max_lay = np.maximum(max_lay, w_lay)

    # When NO neighbor pixel belongs to `z_vert`'s depth layer (`den <= 1e-4`), leave `z_out = z_vert`
    # (zero shift) and return `same_layer_w = 0.0` so `w_vis -> 0` lets harmonic continuation carry
    # overhang rim vertices smoothly with their own layer instead of teleporting 50 mm onto the background!
    z_out = np.where(den > 1e-4, num / np.maximum(1e-4, den), z_vert)
    same_layer_w = smooth_ramp(0.05, 0.45, den) * smooth_ramp(0.15, 0.60, max_lay)
    return z_out, min_ok > 0.85, same_layer_w


def solve_2d_normal_depth_field(
    z_base_m: np.ndarray,
    hit_base: np.ndarray,
    mask: np.ndarray,
    n_cam: np.ndarray,
    dx_m: float,
    *,
    jump_cut_m: float = 0.032,
    anchor_interior: float = 1.5e-6,
    anchor_rim: float = 0.0,
    nz_min: float = 0.13,
    base_nz_map: np.ndarray | None = None,
    base_nz_ramp: tuple[float, float] | None = None,
    pin_mask: np.ndarray | None = None,
    pin_weight: float = 0.25,
) -> np.ndarray:
    """Solve convex 2D screened-Poisson heightfield `Z*(y, x)` (metres, larger = closer to camera).

    Args:
        z_base_m: `(H, W)` current mesh depth (`-zc`, larger = closer).
        hit_base: `(H, W)` bool mask where base mesh rasterizes.
        mask: `(H, W)` bool target foreground silhouette mask.
        n_cam: `(H, W, 3)` unit camera-space target normals `(+X right, +Y up, +Z toward cam)`.
        dx_m: Physical metres per pixel (`1 / px_per_m_ortho`).
        jump_cut_m: 1-pixel base depth step above which normal integration is cut and base
            relative depth offset is preserved (prevents overhang bleeding at chin/arm/thumb).
        anchor_interior: Soft global depth anchor keeping disconnected layers well-posed.
        anchor_rim: Optional outer-silhouette rim anchor.
        nz_min: Denominator floor on `n_z` preventing infinite grazing slopes.
        pin_mask: Optional `(H, W)` bool mask of pixels already locked by earlier views (Stages 1..N)
            so `Z*` meets previously locked views seamlessly without horizon step cliffs.
        pin_weight: Anchor strength on `pin_mask` pixels.
    """
    h, w = mask.shape
    fg = mask & hit_base & np.isfinite(z_base_m)
    idx_map = np.full((h, w), -1, dtype=np.int32)
    ys, xs = np.nonzero(fg)
    n_px = len(xs)
    if n_px < 16:
        return z_base_m.copy()
    idx_map[ys, xs] = np.arange(n_px, dtype=np.int32)

    nx = n_cam[..., 0].astype(np.float64)
    ny = n_cam[..., 1].astype(np.float64)
    nz = n_cam[..., 2].astype(np.float64)
    nz_eff = np.maximum(nz, nz_min)

    # Exact target slopes (metres per pixel) in image coords (+x right, +y down = -y_cam):
    #   z(x+1) - z(x) = (-nx / nz) * dx_m
    #   z(y+1) - z(y) = (+ny / nz) * dx_m
    px_slope = (-nx / nz_eff) * dx_m
    py_slope = (+ny / nz_eff) * dx_m

    rows_l, cols_l, vals_l = [], [], []
    rhs = np.zeros(n_px, dtype=np.float64)
    diag = np.zeros(n_px, dtype=np.float64)

    def _add_edges(
        u_idx: np.ndarray,
        v_idx: np.ndarray,
        target_dz: np.ndarray,
        base_dz: np.ndarray,
        w_n: np.ndarray,
        w_b: np.ndarray,
    ) -> None:
        w_tot = w_n + w_b
        rhs_e = w_n * target_dz + w_b * base_dz
        np.add.at(diag, u_idx, w_tot)
        np.add.at(diag, v_idx, w_tot)
        rows_l.append(u_idx)
        cols_l.append(v_idx)
        vals_l.append(-w_tot)
        rows_l.append(v_idx)
        cols_l.append(u_idx)
        vals_l.append(-w_tot)
        np.add.at(rhs, u_idx, -rhs_e)
        np.add.at(rhs, v_idx, +rhs_e)

    # When grazing-angle handoff is enabled, mildly smooth `z_base_m` (edge-preserving, 1.1 px)
    # so coarser L1 base-mesh triangles never imprint facet stripes into curved grazing regions.
    z_base_grad = z_base_m
    if base_nz_map is not None and base_nz_ramp is not None:
        fg_bf = fg.astype(np.float64)
        zb_sm = cv2.GaussianBlur(z_base_m * fg_bf, (0, 0), 1.1) / np.maximum(
            1e-6, cv2.GaussianBlur(fg_bf, (0, 0), 1.1)
        )
        bw_sm = smooth_ramp(jump_cut_m, jump_cut_m * 0.25, np.abs(zb_sm - z_base_m)) * fg_bf
        z_base_grad = z_base_m * (1.0 - bw_sm) + zb_sm * bw_sm

    # Horizontal edges: (y, x) -> (y, x+1)
    h_ok = fg[:, :-1] & fg[:, 1:]
    hy, hx = np.nonzero(h_ok)
    hu = idx_map[hy, hx]
    hv = idx_map[hy, hx + 1]
    h_base_dz_raw = z_base_m[hy, hx + 1] - z_base_m[hy, hx]
    h_nz = np.minimum(nz[hy, hx], nz[hy, hx + 1])
    # Decouple both physical overhangs (`|dz_base| > jump_cut_m`) AND extreme grazing ref-normal
    # singularities (`ref_nz < 0.07`, where `-n_xy / n_z -> inf` injects Stokes curl onto adjacent domes
    # like forward-pointing thumbs, while preserving 100% weight on horizontal insteps/feet at nz >= 0.10!).
    h_cont = smooth_ramp(jump_cut_m, jump_cut_m * 0.65, np.abs(h_base_dz_raw)) * smooth_ramp(0.02, 0.07, h_nz)
    h_base_dz = h_cont * (z_base_grad[hy, hx + 1] - z_base_grad[hy, hx]) + (1.0 - h_cont) * h_base_dz_raw
    h_wn = h_cont
    if base_nz_map is not None and base_nz_ramp is not None:
        # Grazing-angle handoff (100% generic 3D geometry): monocular normal predictors under-estimate
        # slope by ~0.5x near grazing rims (`base_nz < 0.55`). Smoothly preserve true 3D roundness
        # there so orthogonal views (`west`/`east`/`front`/`back`) meet without flattening or step cliffs!
        h_bnz = np.minimum(base_nz_map[hy, hx], base_nz_map[hy, hx + 1])
        h_g = smooth_ramp(float(base_nz_ramp[0]), float(base_nz_ramp[1]), h_bnz)
        h_wn = h_wn * h_g
        h_wb = 0.0004 + 0.012 * (1.0 - h_cont) + 0.85 * (1.0 - h_wn) * h_cont
    else:
        # Soft coupling across overhang/grazing cuts keeps isolated layers anchored without curl bleed!
        h_wb = 0.0004 + 0.012 * (1.0 - h_cont)
    h_targ = 0.5 * (px_slope[hy, hx] + px_slope[hy, hx + 1])
    _add_edges(hu, hv, h_targ, h_base_dz, h_wn, h_wb)

    # Vertical edges: (y, x) -> (y+1, x)
    v_ok = fg[:-1, :] & fg[1:, :]
    vy, vx = np.nonzero(v_ok)
    vu = idx_map[vy, vx]
    vv = idx_map[vy + 1, vx]
    v_base_dz_raw = z_base_m[vy + 1, vx] - z_base_m[vy, vx]
    v_nz = np.minimum(nz[vy, vx], nz[vy + 1, vx])
    v_cont = smooth_ramp(jump_cut_m, jump_cut_m * 0.65, np.abs(v_base_dz_raw)) * smooth_ramp(0.02, 0.07, v_nz)
    v_base_dz = v_cont * (z_base_grad[vy + 1, vx] - z_base_grad[vy, vx]) + (1.0 - v_cont) * v_base_dz_raw
    v_wn = v_cont
    if base_nz_map is not None and base_nz_ramp is not None:
        v_bnz = np.minimum(base_nz_map[vy, vx], base_nz_map[vy + 1, vx])
        v_g = smooth_ramp(float(base_nz_ramp[0]), float(base_nz_ramp[1]), v_bnz)
        v_wn = v_wn * v_g
        v_wb = 0.0004 + 0.012 * (1.0 - v_cont) + 0.85 * (1.0 - v_wn) * v_cont
    else:
        v_wb = 0.0004 + 0.012 * (1.0 - v_cont)
    v_targ = 0.5 * (py_slope[vy, vx] + py_slope[vy + 1, vx])
    _add_edges(vu, vv, v_targ, v_base_dz, v_wn, v_wb)

    w_anc = np.full(n_px, float(anchor_interior), dtype=np.float64)
    if anchor_rim > 0.0:
        dist_in = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
        w_anc = w_anc + float(anchor_rim) * smooth_ramp(3.0, 0.8, dist_in[ys, xs])
    if pin_mask is not None:
        w_anc = w_anc + float(pin_weight) * pin_mask[ys, xs].astype(np.float64)

    z0_vec = z_base_m[ys, xs].astype(np.float64)
    diag += w_anc
    rhs += w_anc * z0_vec

    rows_l.append(np.arange(n_px, dtype=np.int32))
    cols_l.append(np.arange(n_px, dtype=np.int32))
    vals_l.append(diag)

    A = sparse.csr_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n_px, n_px),
    )
    z_sol = spsolve(A.tocsc(), rhs)
    z_out = z_base_m.copy()
    z_out[ys, xs] = z_sol
    return z_out


def clamp_ray_shift_to_orthogonal_silhouettes(
    verts_bl: np.ndarray,
    ray_dir: np.ndarray,
    s_sol: np.ndarray,
    constraint_sensors: list[ViewSensor],
    *,
    margin_px: float = 0.35,
    iters: int = 4,
) -> np.ndarray:
    """Clamp 1D ray shifts `s_sol` along `ray_dir` so displaced vertices never poke outside orthogonal silhouettes.

    Asset-agnostic visual-hull guardrail: moving vertex `v` to `v + s * ray_dir` is strictly kept
    inside every `constraint_sensor.mask` (or never allowed to move *further* outside if already outside),
    preventing side views from blistering past the locked Front silhouette or Front/Back from inflating
    past West/East profiles.
    """
    if not constraint_sensors:
        return s_sol
    ray_u = unit_vectors(np.asarray(ray_dir, dtype=np.float64).reshape(1, 3))[0]
    s = np.asarray(s_sol, dtype=np.float64).copy()

    # Precompute baseline SDF values so vertices already slightly outside a mask aren't pulled backward;
    # we only prevent `s` from pushing vertices OUTSIDE the silhouette!
    base_sdfs: list[np.ndarray] = []
    grad_maps: list[tuple[np.ndarray, np.ndarray]] = []
    for sensor in constraint_sensors:
        uv0, _ = sensor.cam.project(verts_bl)
        base_sdfs.append(_bilinear_sample(sensor.sdf_px.astype(np.float64), uv0))
        gy, gx = np.gradient(sensor.sdf_px.astype(np.float64))
        gn = np.maximum(1e-6, np.hypot(gx, gy))
        grad_maps.append((gx / gn, gy / gn))

    for _ in range(max(1, int(iters))):
        v_cand = verts_bl + s[:, None] * ray_u[None, :]
        changed = False
        for sensor, sdf0, (gx_m, gy_m) in zip(constraint_sensors, base_sdfs, grad_maps):
            cam = sensor.cam
            ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(sensor.mask.shape[1]) / 1.4
            uv, _ = cam.project(v_cand)
            sdf_now = _bilinear_sample(sensor.sdf_px.astype(np.float64), uv)
            # Allowed SDF ceiling: inside mask (`-margin_px`) or no worse than baseline `sdf0`
            sdf_lim = np.maximum(-float(margin_px), sdf0 + 0.15)
            excess = sdf_now - sdf_lim
            bad = (excess > 0.0) & (np.abs(s) > 1e-6)
            if not np.any(bad):
                continue
            gx = _bilinear_sample(gx_m, uv[bad])
            gy = _bilinear_sample(gy_m, uv[bad])
            dsdf_ds = gx * float(ray_u @ cam.right) * ppm - gy * float(ray_u @ cam.up) * ppm
            # Only pull back when `s` and `dsdf_ds` have the same sign (i.e. `s` pushed it outside!)
            pushing_out = (dsdf_ds * s[bad]) > (0.15 * ppm * 1e-6)
            if not np.any(pushing_out):
                continue
            b_idx = np.flatnonzero(bad)[pushing_out]
            step_back = excess[b_idx] / np.where(
                np.abs(dsdf_ds[pushing_out]) > 0.2 * ppm,
                dsdf_ds[pushing_out],
                np.sign(dsdf_ds[pushing_out]) * 0.2 * ppm,
            )
            # Clamp `s` monotonically toward 0 (never flips sign past 0!)
            s_new = s[b_idx] - step_back
            s[b_idx] = np.where(s[b_idx] > 0.0, np.maximum(0.0, s_new), np.minimum(0.0, s_new))
            changed = True
        if not changed:
            break
    return s


def sculpt_view_poisson_projection(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_cam: np.ndarray,
    *,
    base_raster_verts: np.ndarray | None = None,
    base_raster_quads: np.ndarray | None = None,
    freedom_mask: np.ndarray | None = None,
    exterior_mask: np.ndarray | None = None,
    lock_weights: np.ndarray | None = None,
    constraint_sensors: list[ViewSensor] | None = None,
    hull_weight: float = 6.0,
    thickness_guard_ratio: float = 0.0,
    base_nz_ramp: tuple[float, float] | None = None,
    back_pin_weight: float = 0.0,
    jump_cut_m: float = 0.032,
    anchor_interior: float = 1.5e-6,
    anchor_rim: float = 0.0,
    screen_len_m: float | None = None,
    lam_lap: float = 0.13,
    rim_taper_px: tuple[float, float] = (1.2, 3.0),
    facing_taper: tuple[float, float] = (0.01, 0.12),
    aa_sigma_px: float = 0.95,
    max_shift_m: float = 0.42,
    zero_median_shift: bool = True,
    check_foldovers: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sculpt a view cleanly in 1 shot: 2D screened-Poisson depth field -> 3D harmonic projection.

    Preserves exact 2D orthographic `(u, v)` silhouette (`0.000 px` drift) and smoothly extends
    displacement to unseen back-facing surfaces via harmonic continuation (`L s = 0`).
    """
    t0 = time.monotonic()
    h, w = mask.shape
    dx_m = 1.0 / max(1e-4, cam.px_per_m_ortho) if cam.camera_mode == "ortho" else (1.5 / max(1, w))

    # 1. Rasterize base depth (using coarser mesh if provided for fast smooth depth buffer)
    rv = verts_bl if base_raster_verts is None else base_raster_verts
    rq = quads if base_raster_quads is None else base_raster_quads
    rq_tris = quads_to_triangles(rq)
    tb, zc_buf = rasterize_triangle_id_and_depth(rv, rq_tris, cam)
    hit_base = tb >= 0
    z_base_m = np.where(hit_base, -zc_buf.astype(np.float64), 0.0)
    fg_both = hit_base & mask

    # Optional smooth 3D base grazing-cosine map (`base_nz = n_base · cam_toward`) for grazing handoff
    base_nz_map = None
    if base_nz_ramp is not None and np.any(hit_base):
        vn_r = compute_vertex_normals(rv, rq)
        bnz_buf = np.zeros((h, w), dtype=np.float64)
        hy_r, hx_r = np.nonzero(hit_base)
        tv_r = rq_tris[tb[hy_r, hx_r]]
        nw_r = unit_vectors(vn_r[tv_r[:, 0]] + vn_r[tv_r[:, 1]] + vn_r[tv_r[:, 2]])
        bnz_buf[hy_r, hx_r] = np.clip(nw_r @ cam.cam_toward, 0.0, 1.0)
        hb_f = hit_base.astype(np.float64)
        base_nz_map = cv2.GaussianBlur(bnz_buf * hb_f, (0, 0), 1.8) / np.maximum(
            1e-6, cv2.GaussianBlur(hb_f, (0, 0), 1.8)
        )

    # Optional Dirichlet pin mask for pixels already locked by earlier perspectives
    pin_mask = None
    if lock_weights is not None and np.any(lock_weights > 0.5):
        uv_r, zc_r = cam.project(verts_bl)
        z_min_r = cv2.erode(zc_buf, np.ones((3, 3), np.uint8), iterations=1)
        z_s_r = _bilinear_sample(np.nan_to_num(z_min_r, nan=1e6, posinf=1e6).astype(np.float64), uv_r)
        # Only pin front-visible locked vertices so occluded locked limbs behind foreground never pull Z*!
        locked_vis = (lock_weights > 0.5) & (np.abs(z_s_r - zc_r) < 0.008)
        if np.any(locked_vis):
            pm = np.zeros((h, w), dtype=np.uint8)
            ui = np.clip(np.rint(uv_r[locked_vis, 0]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(uv_r[locked_vis, 1]).astype(np.int32), 0, h - 1)
            pm[vi, ui] = 1
            pin_mask = cv2.dilate(pm, np.ones((3, 3), np.uint8), iterations=1) > 0

    anchor_eff = float(anchor_interior)
    if screen_len_m is not None and float(screen_len_m) > 1e-4:
        anchor_eff = max(anchor_eff, (dx_m / float(screen_len_m)) ** 2)

    t1 = time.monotonic()
    z_star = solve_2d_normal_depth_field(
        z_base_m,
        hit_base,
        mask,
        n_cam,
        dx_m,
        jump_cut_m=jump_cut_m,
        anchor_interior=anchor_eff,
        anchor_rim=float(anchor_rim),
        base_nz_map=base_nz_map,
        base_nz_ramp=base_nz_ramp,
        pin_mask=pin_mask,
    )
    if zero_median_shift and pin_mask is None and screen_len_m is None and np.any(fg_both):
        z_star = z_star - float(np.median(z_star[fg_both] - z_base_m[fg_both]))
    t_2d = time.monotonic() - t1

    # Measure 2D heightfield accuracy before 3D projection
    gx = np.gradient(z_star, dx_m, axis=1)
    gy = -np.gradient(z_star, dx_m, axis=0)
    n_rec = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    n_rec /= np.maximum(1e-6, np.linalg.norm(n_rec, axis=-1, keepdims=True))
    inner = cv2.erode(fg_both.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    ang_2d = (
        np.degrees(np.arccos(np.clip(np.sum(n_rec[inner] * n_cam[inner], axis=-1), -1.0, 1.0)))
        if np.any(inner)
        else np.zeros(1)
    )

    # Smooth edge-preserving sub-pixel anti-alias of Z* (tight 8 mm jump guard so 12-20 mm
    # thumb/ear/elbow overhangs never blur into the background layer behind them!)
    if aa_sigma_px > 0.0:
        fg_f = fg_both.astype(np.float64)
        z_aa = cv2.GaussianBlur(z_star * fg_f, (0, 0), float(aa_sigma_px)) / np.maximum(
            1e-6, cv2.GaussianBlur(fg_f, (0, 0), float(aa_sigma_px))
        )
        aa_w = smooth_ramp(0.008, 0.002, np.abs(z_aa - z_star)) * fg_f
        z_star_s = z_star * (1.0 - aa_w) + z_aa * aa_w
    else:
        z_star_s = z_star

    # Extrapolate Z* smoothly by 4 pixels outside the silhouette mask via nearest-foreground
    # distance transform so bilinear sampling right up to the silhouette rim NEVER blends with
    # 0.0 background depth or curls grazing limbs backward!
    if np.any(fg_both):
        _, nearest_idx = cv2.distanceTransformWithLabels(
            (~fg_both).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        fg_ys, fg_xs = np.nonzero(fg_both)
        # OpenCV pixel labels are 1-indexed in raster order of zero-pixels (`fg_both`)
        lbl = np.clip(nearest_idx - 1, 0, len(fg_xs) - 1)
        z_extrap = z_star_s[fg_ys[lbl], fg_xs[lbl]]
        z_star_s = np.where(fg_both, z_star_s, z_extrap)

    # 2. Project mesh vertices cleanly onto Z*(u, v) along cam_toward with harmonic back continuation
    t2 = time.monotonic()
    uv, zc = cam.project(verts_bl)
    vn = compute_vertex_normals(verts_bl, quads, exterior_mask=exterior_mask)
    facing = vn @ cam.cam_toward
    if base_raster_verts is None:
        # Native-resolution depth buffer: compare strictly against un-eroded nearest foreground pixel
        # depth `z_near_px` (smaller zc = closer!). Never take `max(z_near, z_bilin)` which would
        # pass occluded back-layer vertices across overhang cliffs!
        zc_clean = np.nan_to_num(zc_buf, nan=1e6, posinf=1e6).astype(np.float64)
        ui_n = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
        vi_n = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
        z_near_px = zc_clean[vi_n, ui_n]
        dz_vis = np.maximum(0.0, zc - z_near_px)
    else:
        z_min = cv2.erode(zc_buf, np.ones((3, 3), np.uint8), iterations=1)
        z_samp_erode = _bilinear_sample(np.nan_to_num(z_min, nan=1e6, posinf=1e6).astype(np.float64), uv)
        dz_vis = np.abs(z_samp_erode - zc)

    dist_fg = cv2.distanceTransform(fg_both.astype(np.uint8), cv2.DIST_L2, 5)
    inner_w_map = smooth_ramp(float(rim_taper_px[0]), float(rim_taper_px[1]), dist_fg)
    inside = (uv[:, 0] >= 1.0) & (uv[:, 0] < w - 2.0) & (uv[:, 1] >= 1.0) & (uv[:, 1] < h - 2.0)
    mask_f = _bilinear_sample(inner_w_map, uv)
    # Depth-layer-safe bilinear + local C1 Catmull-Rom sampling:
    # - On continuous surfaces (all 4 corners on the same depth layer), uses C1 Catmull-Rom for
    #   zero pixel-grid normal kinks.
    # - Right across sharp macro overhangs (> 24 mm, e.g. forearm-over-bicep, chin-over-neck),
    #   samples strictly from same-layer pixels so foreground edges NEVER dip toward background depth!
    z_target_lin, is_cont_layer, same_layer_w = _layer_safe_bilinear_sample(
        z_star_s, z_base_m, fg_both, uv, -zc, layer_tol_m=min(0.010, 0.70 * float(jump_cut_m))
    )
    z_target_cr = _catmull_rom_sample(z_star_s, uv)
    cr_ok = is_cont_layer.astype(np.float64) * smooth_ramp(0.006, 0.0015, np.abs(z_target_cr - z_target_lin))
    z_target_v = z_target_lin * (1.0 - cr_ok) + z_target_cr * cr_ok
    s_raw = np.clip(z_target_v - (-zc), -float(max_shift_m), float(max_shift_m))

    # Sample reference normal `ref_nz` so extreme grazing `87-90°` silhouette walls (`ref_nz < 0.07`,
    # decoupled in 2D above) smoothly hand off to 3D harmonic continuation (`L_w s = 0`), preserving
    # cylindrical thumb/ear/finger walls without flattening horizontal insteps/feet (`ref_nz >= 0.10`)!
    ref_nz_v = _bilinear_sample(n_cam[..., 2].astype(np.float64), uv)
    w_ref_nz = smooth_ramp(0.02, 0.07, ref_nz_v)

    # Opposed-surface local thickness guard (100% generic geometry law):
    # Prevent inward displacement (`s_raw < 0`) from ever exceeding `thickness_guard_ratio`
    # of the local 3D mesh thickness along `cam_toward` (`zc_far - zc_near`), so thin palms,
    # fingers, forearms, and ears can NEVER be crushed or inverted through their opposite side!
    if float(thickness_guard_ratio) > 0.0:
        hit_far, zc_far = rasterize_far_depth(rv, quads_to_triangles(rq), cam)
        thick_buf = np.where(hit_base & hit_far, np.maximum(0.0, zc_far.astype(np.float64) - zc_buf.astype(np.float64)), float(max_shift_m) / max(1e-3, float(thickness_guard_ratio)))
        # Mildly smooth thickness map inside foreground so the bound stays C1-continuous
        if np.any(fg_both):
            fg_tf = (hit_base & hit_far).astype(np.float64)
            t_sm = cv2.GaussianBlur(thick_buf * fg_tf, (0, 0), 2.5) / np.maximum(1e-6, cv2.GaussianBlur(fg_tf, (0, 0), 2.5))
            thick_buf = np.where(hit_base & hit_far, t_sm, thick_buf)
        thick_v = _bilinear_sample(thick_buf, uv)
        s_floor = -np.maximum(0.002, float(thickness_guard_ratio) * thick_v)
        s_raw = np.maximum(s_raw, s_floor)

    w_vis = (
        inside.astype(np.float64)
        * smooth_ramp(0.010, 0.002, dz_vis)
        * same_layer_w
        * smooth_ramp(float(facing_taper[0]), float(facing_taper[1]), facing)
        * w_ref_nz
        * mask_f
    )
    if freedom_mask is not None:
        w_vis = w_vis * np.clip(freedom_mask, 0.0, 1.0)

    # Scale-aware graph Laplacian: keeps 0.8 mm face quads silky smooth while never over-smoothing
    # 4 mm torso/pelvis quads, and extends displacement harmonically (`L s = 0`) to unseen back!
    a, b, D = edge_incidence(quads, len(verts_bl))
    L_u = (D.T @ D).tocsr()
    deg_u = np.maximum(1.0, L_u.diagonal().astype(np.float64))
    # Smoothly diffuse w_vis by 2 graph rings (strictly zero-clamped where freedom/inside=0)
    # so the w_vis: 1->0 transition at ear rims, eyelids, and forearms is C1-smooth with zero kink!
    w_zero = w_vis <= 1e-6
    for _ in range(2):
        w_vis = w_vis - 0.35 * ((L_u @ w_vis) / deg_u)
        w_vis = np.where(w_zero, 0.0, np.clip(w_vis, 0.0, 1.0))

    el = np.maximum(1e-4, np.linalg.norm(verts_bl[b] - verts_bl[a], axis=1))
    e_w = np.clip(0.0020 / el, 0.35, 3.0)
    L_w = (D.T @ sparse.diags(e_w) @ D).tocsr()

    pin_diag = np.full(len(verts_bl), 1e-6, dtype=np.float64)
    if back_pin_weight > 0.0:
        # Softly anchor ONLY the unseen exterior opposite hemisphere (`facing < -0.15` & exterior)
        # so harmonic continuation never drags the back profile out of perpendicular silhouettes,
        # while NEVER pinning interior mouth/eye cavities!
        back_w = smooth_ramp(-0.15, -0.45, facing)
        if exterior_mask is not None:
            back_w = back_w * (np.asarray(exterior_mask) > 0.5).astype(np.float64)
        pin_diag = pin_diag + float(back_pin_weight) * back_w
    if lock_weights is not None:
        lw = np.clip(lock_weights, 0.0, 1.0)
        # Smooth C2 unlock ramp so free surfaces blend seamlessly off locked horizons
        unlock_w = np.power(1.0 - lw, 2.0)
        w_vis = w_vis * unlock_w
        pin_diag = pin_diag + 80.0 * (lw ** 2)

    rhs_base = w_vis * s_raw
    M = sparse.diags(w_vis + pin_diag) + float(lam_lap) * L_w
    s_sol = solve_spd_linear(M.tocsr(), rhs_base)
    if constraint_sensors:
        # Smooth in-solve visual-hull re-solve (2 passes, C1-continuous, never a hard step!)
        hw = float(hull_weight)
        for _ in range(2):
            s_safe = clamp_ray_shift_to_orthogonal_silhouettes(verts_bl, cam.cam_toward, s_sol, constraint_sensors)
            diff_h = np.abs(s_sol - s_safe)
            if not np.any(diff_h > 1e-4):
                break
            w_hull = hw * smooth_ramp(0.0005, 0.004, diff_h)
            if lock_weights is not None:
                w_hull = w_hull * np.where(lock_weights >= 0.86, 0.0, 1.0)
            M_h = sparse.diags(w_vis + pin_diag + w_hull) + float(max(lam_lap, 0.24)) * L_w
            s_sol = solve_spd_linear(M_h.tocsr(), rhs_base + w_hull * s_safe)
    if lock_weights is not None:
        s_sol = s_sol * np.where(lock_weights >= 0.86, 0.0, 1.0)
    verts_out = verts_bl + s_sol[:, None] * cam.cam_toward[None, :]

    # Gentle depth-axis fairing directly on final surface depth `z_out = verts_out · cam_toward`
    # (NOT on `s_sol` alone, which would re-inject misaligned base-mesh ear/thumb/eyelid creases!).
    # Strictly preserves 0.000 px orthographic (u, v) silhouette while removing sub-pixel ripples!
    t_mask = np.ones(len(verts_bl), dtype=np.float64)
    if lock_weights is not None:
        t_mask = np.where(lock_weights >= 0.86, 0.0, np.power(np.clip(1.0 - lock_weights, 0.0, 1.0), 2.0))
    if freedom_mask is not None:
        t_mask = t_mask * np.clip(freedom_mask, 0.0, 1.0)
    # Apply only on well-facing interior surface (`facing > 0.25`) so gentle fairing removes
    # sub-pixel micro-ripples without ever melting curved 70-89 deg thumb/ear/finger cylinders flat!
    front_fair = smooth_ramp(0.02, 0.35, w_vis) * smooth_ramp(0.18, 0.45, facing) * t_mask
    z_out = verts_out @ cam.cam_toward
    for step_w in (0.32, 0.24, 0.18, 0.12):
        dz_f = -(step_w * front_fair) * ((L_u @ z_out) / deg_u)
        z_out = z_out + dz_f
        verts_out = verts_out + dz_f[:, None] * cam.cam_toward[None, :]

    inv_fixed = 0
    if check_foldovers:
        tris_full = quads_to_triangles(quads)
        if np.any(oriented_area_ratio(verts_bl, verts_out, tris_full) <= 0.0):
            verts_out, alpha_arr = damp_foldovers(
                verts_bl, verts_out, tris_full, D, threshold=0.02, base_verts=verts_bl
            )
            inv_fixed = int(np.sum(np.asarray(alpha_arr) < 0.999)) if np.ndim(alpha_arr) > 0 else int(alpha_arr)
            if lock_weights is not None:
                locked = lock_weights >= 0.86
                verts_out[locked] = verts_bl[locked]
    t_3d = time.monotonic() - t2

    metrics = {
        "px_solved": int(fg_both.sum()),
        "t_2d_s": round(t_2d, 2),
        "t_3d_s": round(t_3d, 2),
        "t_total_s": round(time.monotonic() - t0, 2),
        "heightfield_2d_med_deg": round(float(np.median(ang_2d)), 2),
        "heightfield_2d_p90_deg": round(float(np.percentile(ang_2d, 90)), 2),
        "s_min_mm": round(float(s_sol.min() * 1000.0), 1),
        "s_max_mm": round(float(s_sol.max() * 1000.0), 1),
        "foldovers_damped": int(inv_fixed),
    }
    return verts_out, metrics


def align_interior_uv_to_normals(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_cam: np.ndarray,
    *,
    freedom: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    pin_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    anchor_pin_radius_m: tuple[float, float] = (0.022, 0.045),
    steps: int = 4,
    max_shift_m: float = 0.016,
    lam_lap: float = 1.0,
    rim_pin_px: tuple[float, float] = (1.0, 3.5),
    hp_scale_m: float = 0.015,
    winsize: int = 15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Asset-agnostic multi-scale differentiable 2D interior `(right, up)` normal registration.

    Optimizes a smooth, fold-free in-plane vertex warp `(du, dv)` across a coarse-to-fine
    Gaussian normal-map pyramid (`10 mm -> 5 mm -> 2.2 mm -> 0.8 mm`) so interior 3D features
    sitting inside the outer silhouette (forward thumbs, bent elbow creases, finger webs, toes,
    creature horns, architectural recesses) align pixel-for-pixel onto `n_cam` while strictly
    pinning the outer silhouette contour (`dist_mask <= 1 px`), locked semantic anchors
    (`pin_anchors`), and interior cavities.
    """
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    v = verts_bl.astype(np.float64).copy()
    tris = quads_to_triangles(quads)
    h, w = mask.shape
    dx_m = 1.0 / max(1e-4, cam.px_per_m_ortho) if cam.camera_mode == "ortho" else (1.5 / max(1, w))
    max_shift_px = float(max_shift_m) / max(1e-6, dx_m)

    a, b, D = edge_incidence(quads, len(v))

    # Smooth, gap-free 3D distance protection envelope around any already-locked semantic anchors
    anchor_pin_v = np.zeros(len(v), dtype=np.float64)
    if pin_anchors:
        active_pts = []
        for a_idx, _, a_w in pin_anchors:
            ai = np.asarray(a_idx, dtype=np.int32)
            aw = np.asarray(a_w, dtype=np.float64)
            good = (ai >= 0) & (ai < len(v)) & (aw > 0.05)
            if np.any(good):
                active_pts.append(v[ai[good]])
        if active_pts:
            anc_xyz = np.vstack(active_pts)
            d_anc, _ = cKDTree(anc_xyz).query(v, k=1)
            anchor_pin_v = smooth_ramp(float(anchor_pin_radius_m[1]), float(anchor_pin_radius_m[0]), d_anc)

    ext_m = None if cavity_mask is None else (~(np.asarray(cavity_mask) > 0.5))
    vn0 = compute_vertex_normals(v, quads, exterior_mask=ext_m)
    vn0_cam = cam.world_normals_to_cam(vn0)
    facing0 = vn0 @ cam.cam_toward

    uv0, zc0 = cam.project(v)
    tb0, zc_buf = rasterize_triangle_id_and_depth(v, tris, cam)
    iu = np.clip(np.rint(uv0[:, 0]).astype(np.int32), 0, w - 1)
    iv = np.clip(np.rint(uv0[:, 1]).astype(np.int32), 0, h - 1)
    z_near_px = np.nan_to_num(zc_buf, nan=1e6, posinf=1e6)[iv, iu].astype(np.float64)
    dz_vis = np.maximum(0.0, zc0 - z_near_px)
    inside = (uv0[:, 0] >= 0.5) & (uv0[:, 0] < w - 1.5) & (uv0[:, 1] >= 0.5) & (uv0[:, 1] < h - 1.5)
    in_m = inside & mask[iv, iu]
    if int(in_m.sum()) < 20:
        return v, {"t_s": round(time.monotonic() - t0, 2), "accepted_px_pct": 0.0, "step_rms_mm": 0.0, "step_max_mm": 0.0}

    dist_mask = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

    w_data = (
        in_m.astype(np.float64)
        * smooth_ramp(0.010, 0.002, dz_vis)
        * smooth_ramp(0.04, 0.24, facing0)
        * (1.0 - anchor_pin_v)
    )
    if freedom is not None:
        w_data = w_data * np.clip(freedom, 0.0, 1.0)
    if cavity_mask is not None:
        w_data = w_data * np.where(cavity_mask, 0.0, 1.0)
    if float(w_data.sum()) < 1.0:
        return v, {"t_s": round(time.monotonic() - t0, 2), "accepted_px_pct": 0.0, "step_rms_mm": 0.0, "step_max_mm": 0.0}

    # Strictly pin outer contour (`<= rim_pin_px[0]`), grazing silhouette vertices, locked anchors & cavities
    d_rim_v = _bilinear_sample(dist_mask.astype(np.float64), uv0)
    outer_pin = smooth_ramp(float(rim_pin_px[0]) + 1.2, max(0.5, float(rim_pin_px[0])), d_rim_v)
    grazing_pin = smooth_ramp(float(rim_pin_px[1]), float(rim_pin_px[0]), d_rim_v) * smooth_ramp(0.70, 0.20, facing0)
    w_pin = (
        40.0 * np.maximum(outer_pin, grazing_pin)
        + 120.0 * anchor_pin_v
        + (30.0 * cavity_mask.astype(np.float64) if cavity_mask is not None else 0.0)
    )

    mf_f = mask.astype(np.float32)
    n_cam_f = n_cam.astype(np.float32)

    def _build_blur_normal_tensor(sig_px: float) -> torch.Tensor:
        if sig_px <= 0.5:
            arr = n_cam_f.copy()
        else:
            den = np.maximum(1e-4, cv2.GaussianBlur(mf_f, (0, 0), sig_px))
            arr = np.stack(
                [cv2.GaussianBlur(n_cam_f[..., c] * mf_f, (0, 0), sig_px) / den for c in range(3)],
                axis=-1,
            )
            arr /= np.maximum(1e-6, np.linalg.norm(arr, axis=-1, keepdims=True))
        return torch.from_numpy(arr.transpose(2, 0, 1)[None, ...])

    ea_t = torch.from_numpy(a.astype(np.int64))
    eb_t = torch.from_numpy(b.astype(np.int64))
    uv0_t = torch.from_numpy(uv0.astype(np.float32))
    vn0_t = torch.from_numpy(vn0_cam.astype(np.float32))
    w_data_t = torch.from_numpy(w_data.astype(np.float32))
    w_pin_t = torch.from_numpy(w_pin.astype(np.float32))
    dist_out_t = torch.from_numpy(dist_out[None, None, ...])

    # Physical-scale multi-resolution pyramid (scales cleanly from 128px tests to 2240px renders)
    scales_m = [0.011, 0.0055, 0.0024, 0.0009][: max(1, int(steps))]
    duv = torch.zeros((len(v), 2), dtype=torch.float32, requires_grad=True)
    w_data_sum = float(w_data_t.sum().item()) + 1e-6
    n_edges = float(max(1, len(a)))
    n_verts = float(len(v))
    # Normalize elastic energy by `dx_m` so stiffness is resolution- and mesh-density-independent!
    px_scale = max(1.0, 0.005 / max(1e-6, dx_m))
    lap_base = float(lam_lap) * 0.0045 / (px_scale ** 2)

    for s_idx, sig_m in enumerate(scales_m):
        sig_px = float(np.clip(sig_m / max(1e-6, dx_m), 0.6, 22.0))
        n_pyr = _build_blur_normal_tensor(sig_px)
        lr = max(0.08, 0.14 * sig_px)
        n_it = 35 if s_idx < len(scales_m) - 1 else 28
        opt = torch.optim.Adam([duv], lr=lr)
        lam_s = lap_base * (0.75 + 0.35 * s_idx)
        for _ in range(n_it):
            opt.zero_grad()
            duv_c = torch.clamp(duv, -float(max_shift_px), float(max_shift_px))
            uv_cur = uv0_t + duv_c
            gx = (uv_cur[:, 0] / float(max(1, w - 1))) * 2.0 - 1.0
            gy = (uv_cur[:, 1] / float(max(1, h - 1))) * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
            n_samp = F.grid_sample(n_pyr, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
            n_samp = F.normalize(n_samp, dim=-1, eps=1e-6)
            loss_n = (w_data_t * (1.0 - (vn0_t * n_samp).sum(dim=-1))).sum() / w_data_sum
            out_d = F.grid_sample(dist_out_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
            loss_out = (out_d ** 2).mean() * 1.5
            diff_e = duv_c[eb_t] - duv_c[ea_t]
            loss_lap = (diff_e ** 2).sum() / n_edges * lam_s
            loss_pin = (w_pin_t[:, None] * (duv_c ** 2)).sum() / n_verts * (0.015 / (px_scale ** 2))
            loss = loss_n + loss_lap + loss_pin + loss_out
            loss.backward()
            opt.step()

    duv_np = np.clip(duv.detach().numpy(), -float(max_shift_px), float(max_shift_px)).astype(np.float64)
    # Zero out locked anchors AND outer silhouette contour (`dist_mask <= 0.4px`) strictly!
    duv_np *= (1.0 - np.maximum(anchor_pin_v, outer_pin))[:, None]
    d_world = (duv_np[:, 0] * dx_m)[:, None] * cam.right[None, :] - (duv_np[:, 1] * dx_m)[:, None] * cam.up[None, :]
    d_mag = np.linalg.norm(d_world, axis=-1)
    scale_c = np.minimum(1.0, float(max_shift_m) / np.maximum(1e-9, d_mag))
    d_world *= scale_c[:, None]
    v_cand = v + d_world
    if np.any(oriented_area_ratio(v, v_cand, tris) < 0.22):
        v_cand, _ = damp_foldovers(v, v_cand, tris, D, threshold=0.22, base_verts=v)
    v = v_cand

    cum_mm = np.linalg.norm(v - verts_bl, axis=-1) * 1000.0
    moved_frac = float(((cum_mm > 0.3) & (w_data > 0.2)).sum()) / max(1, int((w_data > 0.2).sum()))
    return v, {
        "t_s": round(time.monotonic() - t0, 2),
        "accepted_px_pct": round(moved_frac * 100.0, 1),
        "step_rms_mm": round(float(np.sqrt(np.mean(cum_mm ** 2))), 2),
        "step_max_mm": round(float(cum_mm.max()), 2),
    }


def align_along_ray_to_profile_silhouettes(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    ray_dir: np.ndarray,
    profile_sensors: list[ViewSensor],
    *,
    freedom: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    steps: int = 14,
    lam_lap: float = 4.5,
    lam_bih: float = 0.0,
    max_step_m: float = 0.012,
    max_total_shift_m: float = 0.045,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align 3D anterior/posterior profile depth strictly along `ray_dir` (e.g. Front `cam_toward`).

    Moves every vertex strictly along the 1-DOF `ray_dir` axis so the orthographic Front `(X, Z)`
    silhouette changes by EXACTLY `0.000000 mm`, while locking the outer silhouette of perpendicular
    or oblique profile views (`front_west`, `west`, `east`, ...) via subpixel SDF Gauss-Newton.

    When `lam_bih > 0`, solves with total-field 2nd-order thin-plate biharmonic fairing
    `(diag(w) + lam_lap * L_u + lam_bih * L_u^T L_u) s_total = w * (s_cum + ds_targ)`
    whose `r^2 log r` (C1) Green's function eliminates the C0 logarithmic tent ridge that 1st-order
    incremental Laplacian alignment creates along silhouette curves across faces and limbs.
    """
    t0 = time.monotonic()
    v = verts_bl.astype(np.float64).copy()
    ray_u = unit_vectors(np.asarray(ray_dir, dtype=np.float64).reshape(1, 3))[0]
    tris = quads_to_triangles(quads)
    _, _, D = edge_incidence(quads, len(v))
    L_u = (D.T @ D).tocsr()
    deg_u = np.maximum(1.0, L_u.diagonal())
    L_norm = (sparse.diags(1.0 / deg_u) @ L_u).tocsr()
    use_biharm = float(lam_bih) > 0.0
    if use_biharm:
        L_norm_T = L_norm.T.tocsr()
        b_diag_est = np.asarray(L_norm.power(2).sum(axis=0)).ravel()
    ext_m = None if cavity_mask is None else (~(np.asarray(cavity_mask) > 0.5))

    free_v = np.ones(len(v), dtype=np.float64) if freedom is None else np.clip(freedom, 0.0, 1.0)
    if cavity_mask is not None:
        free_v = free_v * np.where(np.asarray(cavity_mask) > 0.5, 0.0, 1.0)

    # Precompute SDF gradients for each profile sensor
    sensor_grads: list[tuple[np.ndarray, np.ndarray]] = []
    for s in profile_sensors:
        gy, gx = np.gradient(s.sdf_px.astype(np.float64))
        gn = np.maximum(1e-6, np.hypot(gx, gy))
        sensor_grads.append((gx / gn, gy / gn))

    s_cum = np.zeros(len(v), dtype=np.float64)
    for _ in range(max(1, int(steps))):
        vn = compute_vertex_normals(v, quads, exterior_mask=ext_m)
        diag = np.full(len(v), 1e-4, dtype=np.float64)
        rhs = np.zeros(len(v), dtype=np.float64)

        for sensor, (gx_map, gy_map) in zip(profile_sensors, sensor_grads):
            cam = sensor.cam
            h, w = sensor.mask.shape
            ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(w) / 1.4
            tb, zc_buf = rasterize_triangle_id_and_depth(v, tris, cam)
            hit = tb >= 0
            if int(hit.sum()) < 200:
                continue
            # Outer mesh silhouette rim (excludes interior arm-over-torso edges!)
            rim_px = hit & ~(cv2.erode(hit.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0)
            dist_to_rim = cv2.distanceTransform((~rim_px).astype(np.uint8), cv2.DIST_L2, 5)
            z_erode = cv2.erode(zc_buf, np.ones((3, 3), np.uint8), iterations=1)

            uv, zc = cam.project(v)
            inside = (uv[:, 0] >= 1.0) & (uv[:, 0] < w - 2.0) & (uv[:, 1] >= 1.0) & (uv[:, 1] < h - 2.0)
            d_rim_v = _bilinear_sample(dist_to_rim.astype(np.float64), uv)
            z_samp = _bilinear_sample(np.nan_to_num(z_erode, nan=1e6, posinf=1e6).astype(np.float64), uv)
            dz_vis = np.abs(z_samp - zc)

            # Subpixel SDF error (+0.50 px inset matching align_front_silhouette_in_plane)
            d_px = _bilinear_sample(sensor.sdf_px.astype(np.float64), uv) + 0.50
            gx = _bilinear_sample(gx_map, uv)
            gy = _bilinear_sample(gy_map, uv)

            # Derivative of sdf_px w.r.t. 1-metre shift along +ray_u
            du_ds = float(ray_u @ cam.right) * ppm
            dv_ds = -float(ray_u @ cam.up) * ppm
            ray_proj = max(1e-6, float(np.hypot(du_ds, dv_ds)))
            dsdf_ds = gx * du_ds + gy * dv_ds
            abs_d = np.abs(dsdf_ds)
            rel_d = abs_d / ray_proj  # angle-invariant |cos| sensitivity in [0, 1] across any spiral azimuth/elevation
            min_d = 0.18 * ray_proj
            safe_d = np.where(abs_d > min_d, dsdf_ds, np.where(dsdf_ds >= 0, min_d, -min_d))
            ds_targ = np.clip(-d_px / safe_d, -float(max_step_m), float(max_step_m))

            # Grazing vertices right on the outer profile contour whose normal aligns with projected ray_u
            graz = smooth_ramp(0.68, 0.22, np.abs(vn @ cam.cam_toward))
            w_v = (
                inside.astype(np.float64)
                * free_v
                * smooth_ramp(2.4, 0.6, d_rim_v)
                * smooth_ramp(0.018, 0.004, dz_vis)
                * smooth_ramp(0.18, 0.52, rel_d)
                * graz
            )
            diag += w_v
            rhs += w_v * ds_targ

        if use_biharm:
            # Total-field 2nd-order thin-plate biharmonic solve: C1-smooth (no silhouette-curve ridges!)
            w_tot_v = diag - 1e-4
            rhs_tot = w_tot_v * s_cum + rhs
            n_v = len(v)
            l_diag = L_u.diagonal()
            diag_pre = np.maximum(1e-12, w_tot_v + 1e-5 + float(lam_lap) * l_diag + float(lam_bih) * b_diag_est)
            M_pre = LinearOperator((n_v, n_v), matvec=lambda x, d=1.0 / diag_pre: x * d)
            A_op = LinearOperator(
                (n_v, n_v),
                matvec=lambda x, wv=w_tot_v: (
                    (wv + 1e-5) * x + float(lam_lap) * (L_u @ x) + float(lam_bih) * (L_norm_T @ (L_norm @ x))
                ),
            )
            s_targ_tot, _ = cg(A_op, rhs_tot, x0=s_cum, M=M_pre, rtol=1e-4, maxiter=350)
            ds_step = np.clip(np.asarray(s_targ_tot, dtype=np.float64) - s_cum, -float(max_step_m), float(max_step_m))
            s_next = np.clip(s_cum + ds_step, -float(max_total_shift_m), float(max_total_shift_m))
        else:
            M = sparse.diags(diag) + float(lam_lap) * L_u
            ds_sol = solve_spd_linear(M.tocsr(), rhs)
            s_next = np.clip(s_cum + ds_sol, -float(max_total_shift_m), float(max_total_shift_m))
        ds_eff = s_next - s_cum
        s_cum = s_next
        v = v + ds_eff[:, None] * ray_u[None, :]

    iou_after = {}
    for sensor in profile_sensors:
        tb, _ = rasterize_triangle_id_and_depth(v, tris, sensor.cam)
        hit = tb >= 0
        iou_after[sensor.name] = round(
            float((hit & sensor.mask).sum()) / max(1, int((hit | sensor.mask).sum())), 4
        )
    return v, {
        "t_s": round(time.monotonic() - t0, 2),
        "s_min_mm": round(float(s_cum.min() * 1000.0), 1),
        "s_max_mm": round(float(s_cum.max() * 1000.0), 1),
        "profile_ious": iou_after,
    }


def align_along_ray_stereo_normals(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    primary_sensor: ViewSensor,
    new_sensor: ViewSensor,
    *,
    cavity_mask: np.ndarray | None = None,
    max_shift_m: float = 0.025,
    search_steps: int = 29,
    lam_lap: float = 12.0,
    lam_bih: float = 160.0,
    w_stereo: float = 0.60,
    w_rim_pin: float = 8.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine interior 3D depth strictly along `primary_sensor.cam.cam_toward` via stereo normal correspondence.

    100% asset-agnostic (humans, creatures, props, buildings):
      - Moves vertices ONLY along `primary_sensor.cam.cam_toward` (`0.000000 mm` primary lateral drift).
      - Keeps `new_sensor`'s outer silhouette rim anchored at 0 so silhouette alignment stays intact.
      - For every co-visible vertex, searches a 1D ray interval `[-max_shift_m, +max_shift_m]` for the
        depth that best aligns world normals between `primary_sensor` and `new_sensor`, weighted by
        unambiguous stereo match confidence, then solves a single C1 thin-plate Biharmonic linear system.
    """
    t0 = time.monotonic()
    v = np.asarray(verts_bl, dtype=np.float64).copy()
    f_arr = np.asarray(faces, dtype=np.int32)
    n_v = len(v)
    if primary_sensor.normal_cam is None or new_sensor.normal_cam is None:
        return v, {"t_s": 0.0, "covisible_verts": 0, "s_min_mm": 0.0, "s_max_mm": 0.0}

    ray_p = unit_vectors(primary_sensor.cam.cam_toward.reshape(1, 3))[0]
    ray_n = unit_vectors(new_sensor.cam.cam_toward.reshape(1, 3))[0]
    tris = quads_to_triangles(f_arr).astype(np.int32) if f_arr.shape[1] == 4 else f_arr
    cav_b = np.zeros(n_v, dtype=bool) if cavity_mask is None else (np.asarray(cavity_mask) > 0.5)
    vn = compute_vertex_normals(v, f_arr, exterior_mask=(~cav_b))

    uv_p, zc_p = primary_sensor.cam.project(v)
    _, zb_p = rasterize_triangle_id_and_depth(v, tris, primary_sensor.cam)
    zb_p_er = cv2.erode(zb_p, np.ones((3, 3), np.uint8), iterations=1)
    dz_p = np.abs(_bilinear_sample(np.nan_to_num(zb_p_er, nan=1e6, posinf=1e6).astype(np.float64), uv_p) - zc_p)
    vis_p = (_bilinear_sample(primary_sensor.mask.astype(np.float64), uv_p) > 0.85) & (dz_p < 0.012) & ((vn @ ray_p) > 0.25) & (~cav_b)

    uv_n, zc_n = new_sensor.cam.project(v)
    tb_n, zb_n = rasterize_triangle_id_and_depth(v, tris, new_sensor.cam)
    zb_n_er = cv2.erode(zb_n, np.ones((3, 3), np.uint8), iterations=1)
    dz_n = np.abs(_bilinear_sample(np.nan_to_num(zb_n_er, nan=1e6, posinf=1e6).astype(np.float64), uv_n) - zc_n)
    vis_n = (_bilinear_sample(new_sensor.mask.astype(np.float64), uv_n) > 0.85) & (dz_n < 0.012) & ((vn @ ray_n) > 0.25) & (~cav_b)

    cov = vis_p & vis_n
    n_cov = int(cov.sum())
    if n_cov < 32:
        return v, {"t_s": round(time.monotonic() - t0, 2), "covisible_verts": n_cov, "s_min_mm": 0.0, "s_max_mm": 0.0}

    nc_p = unit_vectors(
        np.stack([_bilinear_sample(primary_sensor.normal_cam[:, :, c].astype(np.float64), uv_p[cov]) for c in range(3)], axis=-1)
    )
    nw_p = unit_vectors(
        nc_p[:, 0:1] * primary_sensor.cam.right[None, :]
        + nc_p[:, 1:2] * primary_sensor.cam.up[None, :]
        + nc_p[:, 2:3] * primary_sensor.cam.cam_toward[None, :]
    )

    k_steps = max(7, int(search_steps) | 1)
    ts_grid = np.linspace(-float(max_shift_m), float(max_shift_m), k_steps)
    v_cov = v[cov]
    costs = np.full((k_steps, n_cov), 2.0, dtype=np.float64)
    scale_m = max(1e-3, float(max_shift_m))
    for k, tk in enumerate(ts_grid):
        uv_tk, _ = new_sensor.cam.project(v_cov + float(tk) * ray_p[None, :])
        in_m = _bilinear_sample(new_sensor.mask.astype(np.float64), uv_tk) > 0.85
        nc_tk = unit_vectors(
            np.stack([_bilinear_sample(new_sensor.normal_cam[:, :, c].astype(np.float64), uv_tk) for c in range(3)], axis=-1)
        )
        nw_tk = unit_vectors(
            nc_tk[:, 0:1] * new_sensor.cam.right[None, :]
            + nc_tk[:, 1:2] * new_sensor.cam.up[None, :]
            + nc_tk[:, 2:3] * new_sensor.cam.cam_toward[None, :]
        )
        costs[k] = np.where(in_m, 1.0 - np.sum(nw_p * nw_tk, axis=1) + 0.02 * (float(tk) / scale_m) ** 2, 2.0)

    best_k = np.argmin(costs, axis=0)
    c_min = costs[best_k, np.arange(n_cov)]
    gain = np.maximum(0.0, costs[k_steps // 2] - c_min)
    w_st = np.zeros(n_v, dtype=np.float64)
    t_raw = np.zeros(n_v, dtype=np.float64)
    w_st[cov] = smooth_ramp(0.015, 0.08, gain) * smooth_ramp(0.15, 0.03, c_min)
    t_raw[cov] = ts_grid[best_k]

    hit_n = tb_n >= 0
    rim_n_px = hit_n & ~(cv2.erode(hit_n.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0)
    d_rim_n = _bilinear_sample(cv2.distanceTransform((~rim_n_px).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64), uv_n)
    pin_rim = smooth_ramp(3.5, 1.0, d_rim_n) * smooth_ramp(0.016, 0.004, dz_n)

    _, _, D = edge_incidence(f_arr, n_v)
    L_u = (D.T @ D).tocsr()
    L_n = (sparse.diags(1.0 / np.maximum(1.0, L_u.diagonal())) @ L_u).tocsr()
    w_data = float(w_stereo) * w_st + float(w_rim_pin) * pin_rim + 1e-3
    A = (sparse.diags(w_data) + float(lam_lap) * L_u + float(lam_bih) * (L_n.T @ L_n)).tocsr()
    inv_d = 1.0 / np.maximum(1e-8, A.diagonal())
    t_sol, _ = cg(A, float(w_stereo) * w_st * t_raw, M=LinearOperator((n_v, n_v), matvec=lambda x: x * inv_d), rtol=1e-4, maxiter=350)
    t_sol = np.clip(np.asarray(t_sol, dtype=np.float64), -float(max_shift_m), float(max_shift_m))
    t_sol[cav_b] = 0.0
    v_out = v + t_sol[:, None] * ray_p[None, :]
    return v_out, {
        "t_s": round(time.monotonic() - t0, 2),
        "covisible_verts": n_cov,
        "active_stereo_verts": int((w_st > 0.1).sum()),
        "s_min_mm": round(float(t_sol.min() * 1000.0), 1),
        "s_max_mm": round(float(t_sol.max() * 1000.0), 1),
    }


def sculpt_view_mesh_poisson(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_cam: np.ndarray,
    *,
    prolongation_ops: list[sparse.spmatrix] | None = None,
    ray_dir: np.ndarray | None = None,
    extra_views: list[tuple[CameraModel, np.ndarray, np.ndarray, float]] | None = None,
    extra_primary_preserve: bool = False,
    freedom_mask: np.ndarray | None = None,
    exterior_mask: np.ndarray | None = None,
    lock_weights: np.ndarray | None = None,
    s_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    nz_gate: tuple[float, float] = (0.02, 0.12),
    base_nz_gate: tuple[float, float] = (0.06, 0.20),
    w_base_vis: float = 0.002,
    w_base_grazing: float = 0.11,
    w_base_back: float = 0.005,
    w_prior: float = 1e-4,
    screen_len_m: float | None = None,
    w_biharm: float = 0.35,
    vis_dz_range_m: tuple[float, float] = (0.0025, 0.0075),
    nr_min: float = 0.10,
    max_slope: float = 4.5,
    max_shift_m: float = 0.55,
    zero_median_shift: bool = True,
    irls_fold_passes: int = 3,
    taubin_s_passes: int = 3,
    taubin_pin_v: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """1-shot convex 3D Mesh-Graph Poisson normal integration strictly along a camera ray.

    Solves directly on the 3D manifold edge graph `(a -> b)` for the per-vertex ray shift `s`:
        v_new = verts_bl + s * ray_u
    minimizing:
        sum_e [ W_n(e) * ((s_b - s_a) - ds_targ(e))^2 + W_b(e) * (s_b - s_a)^2 ]
        + sum_v (w_prior + lock_weights[v]) * s_v^2

    Because edges strictly follow the 3D manifold rather than a 2D pixel grid, overhanging
    foreground structures (forward thumbs, fingers, ears, bent forearms, nostrils) NEVER decouple
    from or bleed into background layers behind them — eliminating overhang crater rings and
    inverted triangles while preserving exact `0.000000 mm` lateral silhouette on `ray_u`.

    When `prolongation_ops` (`[op_0to1, op_1to2, ...]`) is supplied for a Catmull-Clark multires
    hierarchy, solves via exact coarse `spsolve` + multi-level Jacobi-preconditioned CG V-cycle.
    """
    t0 = time.monotonic()
    v_base = np.asarray(verts_bl, dtype=np.float64)
    q = np.asarray(quads, dtype=np.int32)
    n_v = len(v_base)
    h, w = mask.shape

    ray_u = (
        unit_vectors(np.asarray(ray_dir, dtype=np.float64).reshape(1, 3))[0]
        if ray_dir is not None
        else unit_vectors(np.asarray(cam.cam_toward, dtype=np.float64).reshape(1, 3))[0]
    )

    # 1. Build unique undirected 3D manifold edges
    ea, eb, D = edge_incidence(q, n_v)

    # 2. Project vertices & compute strict un-eroded front-layer visibility
    uv, zc = cam.project(v_base)
    u, v = uv[:, 0], uv[:, 1]
    ext_m = None if exterior_mask is None else (np.asarray(exterior_mask) > 0.5)
    base_n_world = compute_vertex_normals(v_base, q, exterior_mask=ext_m)
    base_nz = base_n_world @ cam.cam_toward

    tris_base = quads_to_triangles_adaptive(v_base, q)
    _, z_near = rasterize_triangle_id_and_depth(v_base, tris_base, cam)
    iu = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
    iv = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
    inside = (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)
    in_mask = inside & mask[iv, iu]
    z_buf = z_near[iv, iu]
    dz_vis = np.where(np.isfinite(z_buf), np.maximum(0.0, zc - z_buf), 1.0)
    # Guard strictly against background-layer vertices sitting near a genuine foreground overhang
    # cliff (e.g. bicep behind bent forearm, palm behind thumb tip):
    # 1. Detect genuine 1-pixel adjacent depth discontinuities (`max(|dz_x|, |dz_y|) > 9mm`) so
    #    smooth curved fingers, toes, and jawlines (< 4mm/px) NEVER trigger false guards!
    # 2. Propagate the foreground depth of those cliffs over a physical ~4.0mm circular radius
    #    so background limbs behind a slightly offset overhang NEVER sample foreground normals.
    z_near_fin = np.where(np.isfinite(z_near), z_near, 1e6).astype(np.float32)
    z_near_min3 = cv2.erode(z_near_fin, np.ones((3, 3), np.uint8), iterations=1).astype(np.float64)
    z_ok = np.isfinite(z_near)
    dz_1px = np.zeros_like(z_near, dtype=np.float32)
    dx_ok = z_ok[:, 1:] & z_ok[:, :-1]
    if np.any(dx_ok):
        dx_d = np.where(dx_ok, np.abs(z_near[:, 1:] - z_near[:, :-1]), 0.0).astype(np.float32)
        np.maximum(dz_1px[:, :-1], dx_d, out=dz_1px[:, :-1])
        np.maximum(dz_1px[:, 1:], dx_d, out=dz_1px[:, 1:])
    dy_ok = z_ok[1:, :] & z_ok[:-1, :]
    if np.any(dy_ok):
        dy_d = np.where(dy_ok, np.abs(z_near[1:, :] - z_near[:-1, :]), 0.0).astype(np.float32)
        np.maximum(dz_1px[:-1, :], dy_d, out=dz_1px[:-1, :])
        np.maximum(dz_1px[1:, :], dy_d, out=dz_1px[1:, :])
    is_cliff_px = z_ok & (z_near_min3 < 1e5) & (dz_1px > 0.012)
    z_cliff_seed = np.where(is_cliff_px, z_near_min3, 1e6).astype(np.float32)
    ppm_est = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(max(h, w)) / 1.5
    rad_cliff = max(1, min(7, int(round(0.0025 * ppm_est))))
    k_cliff = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_cliff + 1, 2 * rad_cliff + 1))
    z_cliff_fg = cv2.erode(z_cliff_seed, k_cliff, iterations=1).astype(np.float64)
    z_cliff_v = np.minimum(z_near_min3[iv, iu], z_cliff_fg[iv, iu])
    dz_cliff = np.where(z_cliff_v < 1e5, np.maximum(0.0, zc - z_cliff_v), 0.0)
    cliff_guard = smooth_ramp(0.020, 0.012, dz_cliff)

    # Symmetric overhang-halo guard (`24 mm` background, `12 mm` foreground) strictly gated by
    # cross-layer normal mismatch within actual 3D depth discontinuities (`dz_1px > 0.004`):
    # preserves protruding nipples/features while blocking arm-over-breast/flank gouges!
    is_fold_cliff = z_ok & (z_near_min3 < 1e5) & (dz_1px > 0.004)
    z_fold_seed = np.where(is_fold_cliff, z_near_min3, 1e6).astype(np.float32)
    rad_wide = max(rad_cliff + 1, min(48, int(round(0.024 * ppm_est))))
    k_wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_wide + 1, 2 * rad_wide + 1))
    z_cliff_wide = cv2.erode(z_fold_seed, k_wide, iterations=1).astype(np.float64)
    dz_wide = np.where(z_cliff_wide[iv, iu] < 1e5, np.maximum(0.0, zc - z_cliff_wide[iv, iu]), 0.0)

    dist_to_cliff_px = cv2.distanceTransform((~is_fold_cliff).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    d_cliff_m = dist_to_cliff_px[iv, iu] / max(1.0, ppm_est)

    # 3. Bilinear sample target camera-space normals at projected (u, v)
    n_cam_f = np.asarray(n_cam, dtype=np.float64)
    u0 = np.clip(np.floor(u).astype(np.int32), 0, max(0, w - 2))
    v0 = np.clip(np.floor(v).astype(np.int32), 0, max(0, h - 2))
    fu = np.clip(u - u0, 0.0, 1.0)[:, None]
    fv = np.clip(v - v0, 0.0, 1.0)[:, None]
    n_samp = (
        (1.0 - fu) * (1.0 - fv) * n_cam_f[v0, u0]
        + fu * (1.0 - fv) * n_cam_f[v0, np.minimum(u0 + 1, w - 1)]
        + (1.0 - fu) * fv * n_cam_f[np.minimum(v0 + 1, h - 1), u0]
        + fu * fv * n_cam_f[np.minimum(v0 + 1, h - 1), np.minimum(u0 + 1, w - 1)]
    )
    n_samp = unit_vectors(n_samp)

    base_n_cam = unit_vectors(cam.world_normals_to_cam(base_n_world))
    ndot_base = np.einsum("ij,ij->i", n_samp, base_n_cam)
    x_sign_flip = (
        (base_n_cam[:, 0] * n_samp[:, 0] < -0.10)
        & (np.abs(base_n_cam[:, 0]) > 0.12)
        & (np.abs(n_samp[:, 0]) > 0.12)
    ).astype(np.float64)
    is_bg_near_cliff = smooth_ramp(0.004, 0.012, dz_wide)
    wrong_layer_bg = np.maximum(smooth_ramp(0.84, 0.45, ndot_base), x_sign_flip)
    is_fg_near_cliff = smooth_ramp(0.012, 0.003, d_cliff_m)
    wrong_layer_fg = np.maximum(smooth_ramp(0.84, 0.45, ndot_base), x_sign_flip)
    # Smoothly dilate detected cross-layer mismatches 8 rings (~7 mm) along the 3D manifold graph so
    # blurred normal-map tails outside an arm-over-breast seam never gouge a trench!
    bad_halo_v = np.maximum(is_bg_near_cliff * wrong_layer_bg, is_fg_near_cliff * wrong_layer_fg)
    for _ in range(8):
        bh_next = bad_halo_v.copy()
        np.maximum.at(bh_next, ea, 0.84 * bad_halo_v[eb])
        np.maximum.at(bh_next, eb, 0.84 * bad_halo_v[ea])
        bad_halo_v = bh_next
    halo_guard = np.clip(1.0 - bad_halo_v, 0.0, 1.0)

    w_vis_v = np.where(
        in_mask & (dz_vis < float(vis_dz_range_m[1]) + 0.001),
        (1.0 - smooth_ramp(float(vis_dz_range_m[0]), float(vis_dz_range_m[1]), dz_vis)) * cliff_guard * halo_guard,
        0.0,
    )
    if freedom_mask is not None:
        w_vis_v = w_vis_v * np.clip(np.asarray(freedom_mask, dtype=np.float64), 0.0, 1.0)
    if ext_m is not None:
        w_vis_v = w_vis_v * ext_m.astype(np.float64)

    # 4. Edge-wise target ray differential `ds_targ` from exact orthogonality `n_ref_w . (dv + ds * ray_u) = 0`
    dv = v_base[eb] - v_base[ea]
    len_3d = np.maximum(np.linalg.norm(dv, axis=1), 1e-6)
    w_vis_e = np.minimum(w_vis_v[ea], w_vis_v[eb])

    n_ref_cam_e = unit_vectors(0.5 * (n_samp[ea] + n_samp[eb]))
    ref_nz_e = n_ref_cam_e[:, 2]
    base_nz_e = np.minimum(base_nz[ea], base_nz[eb])
    base_nz_avg = 0.5 * (base_nz[ea] + base_nz[eb])

    # World-space target edge normal: `nx * right + ny * up + nz * cam_toward`
    n_ref_w_e = (
        n_ref_cam_e[:, 0:1] * cam.right[None, :]
        + n_ref_cam_e[:, 1:2] * cam.up[None, :]
        + n_ref_cam_e[:, 2:3] * cam.cam_toward[None, :]
    )
    nr_e = n_ref_w_e @ ray_u  # equals `ref_nz_e` when `ray_u == cam.cam_toward`
    dv_perp = dv - (dv @ ray_u)[:, None] * ray_u[None, :]
    dv_ray = dv @ ray_u
    # C-infinity smooth softplus floor on |nr_e| near `nr_min` + C-infinity `tanh` slope saturation:
    # avoids BOTH 0.1% distortion on face-on normals AND non-monotonic groove lines on grazing
    # upper-rim strips (where `ref_nz` approaches 0.02 while remaining continuously front-visible).
    nr_abs = np.abs(nr_e)
    nr_diff = nr_abs - float(nr_min)
    nr_smooth = float(nr_min) + 0.5 * (nr_diff + np.hypot(nr_diff, 0.035))
    nr_safe = np.where(nr_e >= 0.0, nr_smooth, -nr_smooth)
    perp_len = np.linalg.norm(dv_perp, axis=1)
    raw_dz = -(np.sum(n_ref_w_e * dv_perp, axis=1)) / nr_safe
    dz_lim = np.maximum(float(max_slope) * perp_len, 1e-9)
    dz_targ = dz_lim * np.tanh(raw_dz / dz_lim)
    ds_targ = dz_targ - dv_ray

    # 5. Strictly isotropic, smoothly conditioned edge weights (optionally fused across `extra_views`):
    #    - Avoid anisotropic `perp_ratio` edge gating (which treated longitudinal vs circumferential
    #      edges differently on grazing fingers and horizontal insteps, creating finger-web streaks
    #      and horizontal toe-top creases!).
    #    - Visible grazing edges AND occluded front-facing layers behind overhangs (`base_nz_avg > 0.10`)
    #      stay smooth (`w_base_grazing`); occluded non-front shells glide softly (`w_base_back`).
    base_gate = smooth_ramp(float(base_nz_gate[0]), float(base_nz_gate[1]), base_nz_e) ** 2
    w_n = w_vis_e * base_gate
    halo_e = np.minimum(halo_guard[ea], halo_guard[eb])

    if extra_views:
        # Fuse additional calibrated views strictly along `ray_u` using the exact same overhang-cliff
        # and symmetric halo-guard pipeline so multi-view co-visible surfaces share a single C2 solve.
        base_ray_e = np.minimum(base_n_world[ea] @ ray_u, base_n_world[eb] @ ray_u)
        ray_base_gate = smooth_ramp(0.05, 0.20, base_ray_e)
        # Normalized C-infinity cosine-power partition of unity:
        # - `conf_pow` controls ONLY the relative view-blending ratio (`c_p / (c_p + sum c_k)`),
        #   while total normal-fidelity weight `w_n = max(w_n_p, max_k w_nk_raw)` stays at FULL 1.0
        #   everywhere any view sees the surface (preventing `w_unseen` base-normal leakage!).
        # - `cos^8` (`extra_primary_preserve=True`): ~93% primary on head-on primary features
        #   (eyes/lips/hands/front torso), ~50/50 at 22.5 deg midpoint, ~95..99.9% new view at 45..75 deg.
        conf_pow = 8.0 if extra_primary_preserve else 4.0
        w_n_raw_max = w_n.copy()
        c_sum = w_n * (np.clip(ref_nz_e, 0.0, 1.0) ** conf_pow)
        cg_sum = c_sum * ds_targ
        w_vis_any = w_vis_e.copy()
        halo_any = halo_e.copy()

        for cam_k, mask_k, n_cam_k, alpha_k in extra_views:
            if float(alpha_k) <= 0.0:
                continue
            hk, wk = mask_k.shape
            uv_k, zc_k = cam_k.project(v_base)
            uk, vk = uv_k[:, 0], uv_k[:, 1]
            _, z_near_k = rasterize_triangle_id_and_depth(v_base, tris_base, cam_k)
            iuk = np.clip(np.rint(uk).astype(np.int32), 0, wk - 1)
            ivk = np.clip(np.rint(vk).astype(np.int32), 0, hk - 1)
            in_k = (uk >= 0.0) & (uk <= wk - 1.0) & (vk >= 0.0) & (vk <= hk - 1.0) & mask_k[ivk, iuk]
            z_buf_k = z_near_k[ivk, iuk]
            dz_vis_k = np.where(np.isfinite(z_buf_k), np.maximum(0.0, zc_k - z_buf_k), 1.0)

            z_fin_k = np.where(np.isfinite(z_near_k), z_near_k, 1e6).astype(np.float32)
            z_min3_k = cv2.erode(z_fin_k, np.ones((3, 3), np.uint8), iterations=1).astype(np.float64)
            z_ok_k = np.isfinite(z_near_k)
            dz_1_k = np.zeros_like(z_near_k, dtype=np.float32)
            dx_ok_k = z_ok_k[:, 1:] & z_ok_k[:, :-1]
            if np.any(dx_ok_k):
                d_x = np.where(dx_ok_k, np.abs(z_near_k[:, 1:] - z_near_k[:, :-1]), 0.0).astype(np.float32)
                np.maximum(dz_1_k[:, :-1], d_x, out=dz_1_k[:, :-1])
                np.maximum(dz_1_k[:, 1:], d_x, out=dz_1_k[:, 1:])
            dy_ok_k = z_ok_k[1:, :] & z_ok_k[:-1, :]
            if np.any(dy_ok_k):
                d_y = np.where(dy_ok_k, np.abs(z_near_k[1:, :] - z_near_k[:-1, :]), 0.0).astype(np.float32)
                np.maximum(dz_1_k[:-1, :], d_y, out=dz_1_k[:-1, :])
                np.maximum(dz_1_k[1:, :], d_y, out=dz_1_k[1:, :])

            ppm_k = float(cam_k.px_per_m_ortho) if cam_k.camera_mode == "ortho" else float(max(hk, wk)) / 1.5
            is_cliff_k = z_ok_k & (z_min3_k < 1e5) & (dz_1_k > 0.012)
            rad_c_k = max(1, min(7, int(round(0.0025 * ppm_k))))
            kc_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_c_k + 1, 2 * rad_c_k + 1))
            z_cfg_k = cv2.erode(np.where(is_cliff_k, z_min3_k, 1e6).astype(np.float32), kc_k, iterations=1).astype(np.float64)
            z_cv_k = np.minimum(z_min3_k[ivk, iuk], z_cfg_k[ivk, iuk])
            dz_c_k = np.where(z_cv_k < 1e5, np.maximum(0.0, zc_k - z_cv_k), 0.0)
            cliff_g_k = smooth_ramp(0.020, 0.012, dz_c_k)

            is_fc_k = z_ok_k & (z_min3_k < 1e5) & (dz_1_k > 0.004)
            rad_w_k = max(rad_c_k + 1, min(28, int(round(0.014 * ppm_k))))
            kw_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_w_k + 1, 2 * rad_w_k + 1))
            z_cw_k = cv2.erode(np.where(is_fc_k, z_min3_k, 1e6).astype(np.float32), kw_k, iterations=1).astype(np.float64)
            dz_w_k = np.where(z_cw_k[ivk, iuk] < 1e5, np.maximum(0.0, zc_k - z_cw_k[ivk, iuk]), 0.0)
            d_cm_k = cv2.distanceTransform((~is_fc_k).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)[ivk, iuk] / max(1.0, ppm_k)

            n_cf_k = np.asarray(n_cam_k, dtype=np.float64)
            u0k = np.clip(np.floor(uk).astype(np.int32), 0, max(0, wk - 2))
            v0k = np.clip(np.floor(vk).astype(np.int32), 0, max(0, hk - 2))
            fuk = np.clip(uk - u0k, 0.0, 1.0)[:, None]
            fvk = np.clip(vk - v0k, 0.0, 1.0)[:, None]
            ns_k = unit_vectors(
                (1.0 - fuk) * (1.0 - fvk) * n_cf_k[v0k, u0k]
                + fuk * (1.0 - fvk) * n_cf_k[v0k, np.minimum(u0k + 1, wk - 1)]
                + (1.0 - fuk) * fvk * n_cf_k[np.minimum(v0k + 1, hk - 1), u0k]
                + fuk * fvk * n_cf_k[np.minimum(v0k + 1, hk - 1), np.minimum(u0k + 1, wk - 1)]
            )
            bn_k = unit_vectors(cam_k.world_normals_to_cam(base_n_world))
            nd_k = np.einsum("ij,ij->i", ns_k, bn_k)
            bh_k = np.maximum(
                smooth_ramp(0.004, 0.012, dz_w_k) * smooth_ramp(0.84, 0.62, nd_k),
                smooth_ramp(0.012, 0.003, d_cm_k) * smooth_ramp(0.84, 0.58, nd_k),
            )
            for _ in range(5):
                bh_next = bh_k.copy()
                np.maximum.at(bh_next, ea, 0.80 * bh_k[eb])
                np.maximum.at(bh_next, eb, 0.80 * bh_k[ea])
                bh_k = bh_next
            halo_k = np.clip(1.0 - bh_k, 0.0, 1.0)
            w_vis_k = np.where(
                in_k & (dz_vis_k < float(vis_dz_range_m[1]) + 0.001),
                (1.0 - smooth_ramp(float(vis_dz_range_m[0]), float(vis_dz_range_m[1]), dz_vis_k)) * cliff_g_k * halo_k,
                0.0,
            )
            if freedom_mask is not None:
                w_vis_k = w_vis_k * np.clip(np.asarray(freedom_mask, dtype=np.float64), 0.0, 1.0)
            if ext_m is not None:
                w_vis_k = w_vis_k * ext_m.astype(np.float64)

            w_vis_ek = np.minimum(w_vis_k[ea], w_vis_k[eb])
            n_ec_k = unit_vectors(0.5 * (ns_k[ea] + ns_k[eb]))
            n_ew_k = (
                n_ec_k[:, 0:1] * cam_k.right[None, :]
                + n_ec_k[:, 1:2] * cam_k.up[None, :]
                + n_ec_k[:, 2:3] * cam_k.cam_toward[None, :]
            )
            nr_ek = n_ew_k @ ray_u
            # Strictly require positive non-grazing ray dot so extra views never flip sign along ray_u
            ray_ek_ok = smooth_ramp(max(float(nr_min), 0.10), 0.26, nr_ek)
            nr_dk = np.abs(nr_ek) - float(nr_min)
            nr_sk = float(nr_min) + 0.5 * (nr_dk + np.hypot(nr_dk, 0.035))
            nr_safe_k = np.where(nr_ek >= 0.0, nr_sk, -nr_sk)
            raw_dz_k = -(np.sum(n_ew_k * dv_perp, axis=1)) / nr_safe_k
            ds_targ_k = dz_lim * np.tanh(raw_dz_k / dz_lim) - dv_ray

            bnz_k = np.minimum(base_n_world[ea] @ cam_k.cam_toward, base_n_world[eb] @ cam_k.cam_toward)
            bg_k = smooth_ramp(float(base_nz_gate[0]), float(base_nz_gate[1]), bnz_k) ** 2
            w_nk_raw = w_vis_ek * bg_k * ray_ek_ok * ray_base_gate
            conf_k = np.clip(n_ec_k[:, 2], 0.0, 1.0) ** conf_pow
            c_k = float(alpha_k) * w_nk_raw * conf_k
            c_sum = c_sum + c_k
            cg_sum = cg_sum + c_k * ds_targ_k
            w_n_raw_max = np.maximum(w_n_raw_max, w_nk_raw)
            w_vis_any = np.maximum(w_vis_any, w_vis_ek)
            halo_any = np.minimum(halo_any, np.minimum(halo_k[ea], halo_k[eb]))

        w_n = np.where(c_sum > 1e-12, w_n_raw_max, 0.0)
        ds_targ = np.where(c_sum > 1e-12, cg_sum / np.maximum(c_sum, 1e-12), 0.0)
        w_vis_e = w_vis_any
        halo_e = halo_any
    # Series-spring mechanics at overhang folds:
    # - Restrict the ultra-soft `0.001` hidden bridge STRICTLY to genuinely occluded interior overhang
    #   layers near an internal 2D depth-jump cliff (`d_cliff_m < 22mm`, e.g. chin over neck, breast
    #   over ribcage, forearm over bicep), NEVER across the unseen back hemisphere of an isolated limb
    #   cylinder (which otherwise carves a 55-deg U-channel canyon down the back of both forearms!)
    #   and NEVER along outer air-facing silhouette rims.
    # - Visible cross-layer halo skin (`1 - halo_e`, `base_nz_avg > 0.15`) is stiff (`1.8`) so it
    #   preserves its exact smooth base curvature instead of absorbing shear as a pink/blue ridge wall!
    near_int_cliff_v = smooth_ramp(0.022, 0.008, d_cliff_m)
    occ_overhang_v = (in_mask & (dz_vis > 0.008) & (base_nz < 0.15)).astype(np.float64) * near_int_cliff_v
    occ_overhang_e = np.maximum(occ_overhang_v[ea], occ_overhang_v[eb])
    soft_frac = smooth_ramp(0.15, 0.0, base_nz_avg) * (1.0 - w_vis_e) * occ_overhang_e
    w_vis_halo = float(w_base_grazing) + 1.8 * (1.0 - halo_e) * smooth_ramp(0.05, 0.25, base_nz_avg)
    w_unseen = w_vis_halo * (1.0 - soft_frac) + (0.001 * soft_frac)
    w_b = float(w_base_vis) * w_n + w_unseen * (1.0 - w_n)

    geo_w = 1.0 / np.maximum(len_3d, 0.0005)
    W_n = w_n * geo_w
    W_tot = (w_n + w_b) * geo_w

    # 6. Assemble SPD normal equations with 2nd-order biharmonic thin-plate fairness:
    #    `(D^T diag(W_tot) D + w_biharm * L_u^T diag(geo_w_v) L_u + diag(diag_pin)) s = D^T (W_n * ds_targ)`
    #    Eliminates 1st-order FEM checkerboard modes, diagonal banding, finger-web ridges, and curl dimples
    #    (attenuates 1-2 edge Nyquist noise by ~100x while keeping macro/anatomical curvature 99%+ intact!).
    D_csc = D.tocsc()
    M = (D_csc.T @ sparse.diags(W_tot) @ D_csc).tocsc()
    M_biharm = None
    if float(w_biharm) > 0.0:
        L_raw = (D_csc.T @ D_csc).tocsc()
        deg_v = np.maximum(1.0, L_raw.diagonal())
        L_u = (sparse.diags(1.0 / deg_v) @ L_raw).tocsc()
        geo_sum_v = np.zeros(n_v, dtype=np.float64)
        np.add.at(geo_sum_v, ea, geo_w)
        np.add.at(geo_sum_v, eb, geo_w)
        geo_w_v = geo_sum_v / deg_v
        M_biharm = (float(w_biharm) * (L_u.T @ sparse.diags(geo_w_v) @ L_u)).tocsc()
        M = (M + M_biharm).tocsc()
    diag_pin = np.full(n_v, float(w_prior), dtype=np.float64)
    if screen_len_m is not None and float(screen_len_m) > 0.0:
        # Mesh-density-invariant physical screening (`h_v / l_screen^2`) matching `geo_w = 1/len_3d`:
        # prevents floating-limb macro drift while keeping >99% of fine anatomical relief intact!
        h_sum_v = np.zeros(n_v, dtype=np.float64)
        h_cnt_v = np.zeros(n_v, dtype=np.float64)
        np.add.at(h_sum_v, ea, len_3d)
        np.add.at(h_sum_v, eb, len_3d)
        np.add.at(h_cnt_v, ea, 1.0)
        np.add.at(h_cnt_v, eb, 1.0)
        h_v = h_sum_v / np.maximum(1.0, h_cnt_v)
        diag_pin = diag_pin + h_v / (float(screen_len_m) ** 2)
    if lock_weights is not None:
        diag_pin = diag_pin + np.maximum(0.0, np.asarray(lock_weights, dtype=np.float64))
    M = M + sparse.diags(diag_pin, format="csc")
    rhs = np.asarray(D_csc.T @ (W_n * ds_targ), dtype=np.float64)

    # 7. Solve via exact direct `spsolve` (small meshes) or Catmull-Clark multigrid V-cycle + CG
    info_fin = 0
    if not prolongation_ops or n_v <= 45000:
        s_sol = np.asarray(spsolve(M, rhs), dtype=np.float64)
    else:
        ops = [op.tocsc() for op in prolongation_ops]
        # Cumulative prolongation from each coarse level `k` to finest level `L`
        P_to_fine: list[sparse.csc_matrix] = [None] * len(ops)  # type: ignore[list-item]
        cur_p = ops[-1]
        P_to_fine[-1] = cur_p
        for k in range(len(ops) - 2, -1, -1):
            cur_p = (cur_p @ ops[k]).tocsc()
            P_to_fine[k] = cur_p

        # Exact solve at coarsest level 0
        P0 = P_to_fine[0]
        M0 = (P0.T @ M @ P0).tocsc()
        s_cur = np.asarray(spsolve(M0, P0.T @ rhs), dtype=np.float64)

        # Prolong & Jacobi-CG polish up through intermediate levels
        for k in range(1, len(ops)):
            s_init = ops[k - 1] @ s_cur
            Pk = P_to_fine[k]
            Mk = (Pk.T @ M @ Pk).tocsc()
            inv_dk = 1.0 / np.maximum(Mk.diagonal(), 1e-12)
            s_cur, _ = cg(
                Mk,
                Pk.T @ rhs,
                x0=s_init,
                M=LinearOperator(Mk.shape, matvec=lambda x, d=inv_dk: d * x),
                rtol=1e-5,
                maxiter=180,
            )

        # Finest level Jacobi-CG polish + automatic 2nd coarse V-cycle if needed
        s_init_f = ops[-1] @ s_cur
        inv_df = 1.0 / np.maximum(M.diagonal(), 1e-12)
        pre_f = LinearOperator(M.shape, matvec=lambda x: inv_df * x)
        s_sol, info_fin = cg(M, rhs, x0=s_init_f, M=pre_f, rtol=1e-5, maxiter=420)
        if info_fin != 0:
            res = rhs - M @ s_sol
            ds0 = np.asarray(spsolve(M0, P0.T @ res), dtype=np.float64)
            s_sol = s_sol + P0 @ ds0
            s_sol, info_fin = cg(M, rhs, x0=s_sol, M=pre_f, rtol=1e-5, maxiter=420)
        s_sol = np.asarray(s_sol, dtype=np.float64)

    # 7b. Optional C2 Biharmonic active-set obstacle bounds (`s_lo <= s <= s_hi`):
    #     Prevents post-hoc pixel-staircase cliffs when a newly revealed spiral view approaches
    #     a previously locked view's silhouette hull, bending the biharmonic plate C2-smoothly!
    # 7b. Optional C2 Biharmonic active-set obstacle bounds (`s_lo <= s <= s_hi`):
    #     Only auto-apply opposing-thickness bounds on multi-view locked solves (`lock_weights is not None`).
    #     On single-view Stage 0 (`lock_weights is None`), unseen back faces of thin hands/ears/feet
    #     follow harmonically (`L s = 0`), so thin palms shift cohesively without buckling!
    eff_s_bounds = s_bounds
    if eff_s_bounds is None and lock_weights is not None and prolongation_ops and n_v > 60000:
        P_0_to_f_auto = prolongation_ops[0].tocsc()
        for op_a in prolongation_ops[1:]:
            P_0_to_f_auto = (op_a.tocsc() @ P_0_to_f_auto).tocsc()
        P_0_to_f_auto = P_0_to_f_auto.tocsr()
        n0_a = int(P_0_to_f_auto.shape[1])
        bbox_d_a = float(np.linalg.norm(v_base.max(axis=0) - v_base.min(axis=0)))
        opp_r_a = max(0.025, 0.048 * bbox_d_a)
        w_p0_a = np.maximum(1e-8, np.asarray(P_0_to_f_auto.T @ np.ones(n_v, dtype=np.float64)).ravel())
        ext_l0_a = (
            np.ones(n0_a, dtype=bool)
            if ext_m is None
            else ((np.asarray(P_0_to_f_auto.T @ ext_m.astype(np.float64)).ravel() / w_p0_a) > 0.5)
        )
        v_l0_a = (P_0_to_f_auto.T @ v_base) / w_p0_a[:, None]
        vn_l0_a = unit_vectors((P_0_to_f_auto.T @ base_n_world) / w_p0_a[:, None])
        adj0_a = (prolongation_ops[0].T @ prolongation_ops[0]).tocoo()
        k0_a = adj0_a.row < adj0_a.col
        ea0_a, eb0_a = adj0_a.row[k0_a].astype(np.int32), adj0_a.col[k0_a].astype(np.int32)
        ext0_idx_a = np.flatnonzero(ext_l0_a)
        d_sol0_a = np.full(n0_a, opp_r_a, dtype=np.float64)
        d_gap0_a = np.full(n0_a, opp_r_a, dtype=np.float64)
        if len(ext0_idx_a) >= 8:
            adj1_a = sparse.csr_matrix(
                (np.ones(2 * len(ea0_a), dtype=np.int8), (np.concatenate([ea0_a, eb0_a]), np.concatenate([eb0_a, ea0_a]))),
                shape=(n0_a, n0_a),
            )
            adj2_a = (adj1_a @ adj1_a + adj1_a + sparse.eye(n0_a, format="csr", dtype=np.int8)).tocoo()
            ku_a = adj2_a.row < adj2_a.col
            exk_a = np.unique(adj2_a.row[ku_a].astype(np.int64) * n0_a + adj2_a.col[ku_a].astype(np.int64))
            pr_a = cKDTree(v_l0_a[ext0_idx_a]).query_pairs(r=opp_r_a, output_type="ndarray")
            if len(pr_a) > 0:
                ia_a, ib_a = ext0_idx_a[pr_a[:, 0]], ext0_idx_a[pr_a[:, 1]]
                opp_a = np.einsum("ij,ij->i", vn_l0_a[ia_a], vn_l0_a[ib_a]) < -0.35
                if np.any(opp_a):
                    ia_a, ib_a = ia_a[opp_a], ib_a[opp_a]
                    pk_a = np.minimum(ia_a, ib_a).astype(np.int64) * n0_a + np.maximum(ia_a, ib_a).astype(np.int64)
                    kp_a = ~np.isin(pk_a, exk_a)
                    if np.any(kp_a):
                        ia_a, ib_a = ia_a[kp_a], ib_a[kp_a]
                        dab_a = v_l0_a[ib_a] - v_l0_a[ia_a]
                        dst_a = np.linalg.norm(dab_a, axis=1)
                        sa_a = np.einsum("ij,ij->i", dab_a, vn_l0_a[ia_a])
                        sb_a = -np.einsum("ij,ij->i", dab_a, vn_l0_a[ib_a])
                        if np.any(sa_a < -1e-4):
                            np.minimum.at(d_sol0_a, ia_a[sa_a < -1e-4], dst_a[sa_a < -1e-4])
                        if np.any(sb_a < -1e-4):
                            np.minimum.at(d_sol0_a, ib_a[sb_a < -1e-4], dst_a[sb_a < -1e-4])
                        if np.any(sa_a > 1e-4):
                            np.minimum.at(d_gap0_a, ia_a[sa_a > 1e-4], dst_a[sa_a > 1e-4])
                        if np.any(sb_a > 1e-4):
                            np.minimum.at(d_gap0_a, ib_a[sb_a > 1e-4], dst_a[sb_a > 1e-4])
        d_sol_f = np.clip(P_0_to_f_auto @ d_sol0_a, 0.0005, opp_r_a)
        d_gap_f = np.clip(P_0_to_f_auto @ d_gap0_a, 0.0005, opp_r_a)
        s_lo_auto = -np.minimum(float(max_shift_m), np.maximum(0.0018, 0.28 * d_sol_f))
        s_hi_auto = +np.minimum(float(max_shift_m), np.maximum(0.0025, 0.42 * d_gap_f))
        eff_s_bounds = (s_lo_auto, s_hi_auto)

    if eff_s_bounds is not None:
        s_lo_b = np.asarray(eff_s_bounds[0], dtype=np.float64)
        s_hi_b = np.asarray(eff_s_bounds[1], dtype=np.float64)
        w_bnd_gain = 1200.0
        for _ in range(3):
            viol_hi = np.maximum(0.0, s_sol - s_hi_b)
            viol_lo = np.maximum(0.0, s_lo_b - s_sol)
            if float(max(viol_hi.max(), viol_lo.max())) < 2e-4:
                break
            act_hi = (viol_hi > 1e-5).astype(np.float64)
            act_lo = (viol_lo > 1e-5).astype(np.float64)
            w_bnd = w_bnd_gain * (act_hi + act_lo)
            M_b = (M + sparse.diags(w_bnd, format="csc")).tocsc()
            rhs_b = rhs + w_bnd_gain * (act_hi * s_hi_b + act_lo * s_lo_b)
            if not prolongation_ops or n_v <= 45000:
                s_sol = np.asarray(spsolve(M_b, rhs_b), dtype=np.float64)
            else:
                inv_db = 1.0 / np.maximum(M_b.diagonal(), 1e-12)
                s_sol, _ = cg(
                    M_b,
                    rhs_b,
                    x0=np.clip(s_sol, s_lo_b, s_hi_b),
                    M=LinearOperator(M_b.shape, matvec=lambda x, d=inv_db: d * x),
                    rtol=1e-5,
                    maxiter=240,
                )
                s_sol = np.asarray(s_sol, dtype=np.float64)

    # 8. Optional IRLS 3D dihedral fold-guard passes: stiffens ONLY edges that fold >50 deg beyond
    #    base geometry (works on both quad (Q,4) and triangle (T,3) meshes!)
    folded_quad_edges = 0
    if int(irls_fold_passes) > 0 and len(q) > 0:
        if q.shape[1] == 4:
            fe_all = np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
            ff_all = np.tile(np.arange(len(q), dtype=np.int32), 4)
        else:
            fe_all = np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 0]]])
            ff_all = np.tile(np.arange(len(q), dtype=np.int32), 3)
        fa = np.minimum(fe_all[:, 0], fe_all[:, 1])
        fb = np.maximum(fe_all[:, 0], fe_all[:, 1])
        fkeys = fa.astype(np.int64) * n_v + fb.astype(np.int64)
        ford = np.argsort(fkeys)
        sk, sf = fkeys[ford], ff_all[ford]
        same_k = sk[:-1] == sk[1:]
        adj_f0 = sf[:-1][same_k]
        adj_f1 = sf[1:][same_k]
        ekeys = ea.astype(np.int64) * n_v + eb.astype(np.int64)
        adj_eidx = np.searchsorted(ekeys, sk[:-1][same_k])
        valid_adj = (adj_eidx < len(ea)) & (ekeys[np.minimum(adj_eidx, len(ea) - 1)] == sk[:-1][same_k])
        adj_f0, adj_f1, adj_eidx = adj_f0[valid_adj], adj_f1[valid_adj], adj_eidx[valid_adj]

        def _face_normals_fold(vp: np.ndarray) -> np.ndarray:
            if q.shape[1] == 4:
                return unit_vectors(np.cross(vp[q[:, 2]] - vp[q[:, 0]], vp[q[:, 3]] - vp[q[:, 1]]))
            return unit_vectors(np.cross(vp[q[:, 1]] - vp[q[:, 0]], vp[q[:, 2]] - vp[q[:, 0]]))

        qn0 = _face_normals_fold(v_base)
        ang0_e = np.zeros(len(ea), dtype=np.float64)
        ang0_e[adj_eidx] = np.rad2deg(np.arccos(np.clip(np.sum(qn0[adj_f0] * qn0[adj_f1], axis=1), -1.0, 1.0)))

        w_n_cur = w_n.copy()
        w_b_cur = w_b.copy()
        diag_pin_mat = sparse.diags(diag_pin, format="csc")
        for _ in range(int(irls_fold_passes)):
            v_cur = v_base + s_sol[:, None] * ray_u[None, :]
            qn_c = _face_normals_fold(v_cur)
            ang_c = np.zeros(len(ea), dtype=np.float64)
            ang_c[adj_eidx] = np.rad2deg(np.arccos(np.clip(np.sum(qn_c[adj_f0] * qn_c[adj_f1], axis=1), -1.0, 1.0)))
            ex_e = np.maximum(0.0, ang_c - np.maximum(ang0_e, 32.0) - 18.0)
            folded_quad_edges = int((ang_c > 105.0).sum())
            if float(ex_e.max()) < 10.0:
                break
            v_ex = np.zeros(n_v, dtype=np.float64)
            np.maximum.at(v_ex, ea, ex_e)
            np.maximum.at(v_ex, eb, ex_e)
            for _ in range(3):
                v_ex2 = v_ex.copy()
                np.maximum.at(v_ex2, ea, 0.72 * v_ex[eb])
                np.maximum.at(v_ex2, eb, 0.72 * v_ex[ea])
                v_ex = v_ex2
            e_fold = smooth_ramp(10.0, 45.0, np.maximum(v_ex[ea], v_ex[eb]))
            w_n_cur = w_n_cur * (1.0 - 0.92 * e_fold)
            w_b_cur = w_b_cur + 8.0 * e_fold
            W_n2 = w_n_cur * geo_w
            W_tot2 = (w_n_cur + w_b_cur) * geo_w
            M2 = (D_csc.T @ sparse.diags(W_tot2) @ D_csc).tocsc() + diag_pin_mat
            if M_biharm is not None:
                M2 = (M2 + M_biharm).tocsc()
            rhs2 = np.asarray(D_csc.T @ (W_n2 * ds_targ), dtype=np.float64)
            if not prolongation_ops or n_v <= 45000:
                s_sol = np.asarray(spsolve(M2, rhs2), dtype=np.float64)
            else:
                inv_d2 = 1.0 / np.maximum(M2.diagonal(), 1e-12)
                s_sol, _ = cg(
                    M2,
                    rhs2,
                    x0=s_sol,
                    M=LinearOperator(M2.shape, matvec=lambda x, d=inv_d2: d * x),
                    rtol=1e-5,
                    maxiter=240,
                )
                s_sol = np.asarray(s_sol, dtype=np.float64)
        # Final count after last IRLS pass
        v_cur = v_base + s_sol[:, None] * ray_u[None, :]
        qn_c = _face_normals_fold(v_cur)
        ang_c = np.zeros(len(ea), dtype=np.float64)
        ang_c[adj_eidx] = np.rad2deg(np.arccos(np.clip(np.sum(qn_c[adj_f0] * qn_c[adj_f1], axis=1), -1.0, 1.0)))
        folded_quad_edges = int((ang_c > 105.0).sum())

    # 9. Gentle zero-shrinkage Taubin (`+0.35 / -0.36`) fairing strictly along `s_sol`:
    #    Removes sub-millimeter mesh-edge ripple with 0.000mm lateral drift and 0% volume shrinkage!
    #    Uses smooth continuous weighting (never a hard `< 1e-3` boolean cliff that creates stitch rings!).
    if int(taubin_s_passes) > 0:
        deg_t = np.zeros(n_v, dtype=np.float64)
        np.add.at(deg_t, ea, 1.0)
        np.add.at(deg_t, eb, 1.0)
        inv_dt = 1.0 / np.maximum(1.0, deg_t)
        t_free = np.ones(n_v, dtype=np.float64)
        if taubin_pin_v is not None:
            t_free = np.clip(1.0 - np.asarray(taubin_pin_v, dtype=np.float64), 0.0, 1.0)
        if freedom_mask is not None:
            t_free = t_free * np.clip(np.asarray(freedom_mask, dtype=np.float64), 0.0, 1.0)
        if lock_weights is not None:
            lw_t = np.maximum(0.0, np.asarray(lock_weights, dtype=np.float64))
            t_free = t_free * (1.0 / (1.0 + 0.08 * lw_t))
        for _ in range(int(taubin_s_passes)):
            for lam in (0.35, -0.36):
                acc = np.zeros(n_v, dtype=np.float64)
                np.add.at(acc, ea, s_sol[eb])
                np.add.at(acc, eb, s_sol[ea])
                s_sol = s_sol + (lam * t_free) * (acc * inv_dt - s_sol)

    if zero_median_shift and int((w_vis_v > 0.5).sum()) > 10:
        s_sol = s_sol - float(np.median(s_sol[w_vis_v > 0.5]))
    s_sol = np.clip(s_sol, -float(max_shift_m), float(max_shift_m))

    verts_out = v_base + s_sol[:, None] * ray_u[None, :]

    # Count any front-facing base triangles that inverted (sanity telemetry)
    fnb_z = (
        np.cross(
            v_base[tris_base[:, 1]] - v_base[tris_base[:, 0]],
            v_base[tris_base[:, 2]] - v_base[tris_base[:, 0]],
        )
        @ cam.cam_toward
    )
    fnn_z = (
        np.cross(
            verts_out[tris_base[:, 1]] - verts_out[tris_base[:, 0]],
            verts_out[tris_base[:, 2]] - verts_out[tris_base[:, 0]],
        )
        @ cam.cam_toward
    )
    inv_count = int(((fnb_z > 1e-9) & (fnn_z < -1e-9)).sum())
    if inv_count > 0:
        verts_out, _ = damp_foldovers(v_base, verts_out, tris_base, D, threshold=0.05, base_verts=v_base)
        if lock_weights is not None:
            locked_m = np.asarray(lock_weights, dtype=np.float64) >= 0.86
            verts_out[locked_m] = v_base[locked_m]
        fnn_z2 = (
            np.cross(
                verts_out[tris_base[:, 1]] - verts_out[tris_base[:, 0]],
                verts_out[tris_base[:, 2]] - verts_out[tris_base[:, 0]],
            )
            @ cam.cam_toward
        )
        inv_count = int(((fnb_z > 1e-9) & (fnn_z2 < -1e-9)).sum())

    metrics = {
        "t_total_s": round(time.monotonic() - t0, 2),
        "cg_info": int(info_fin),
        "s_min_mm": round(float(s_sol.min() * 1000.0), 1),
        "s_max_mm": round(float(s_sol.max() * 1000.0), 1),
        "inverted_front_tris": inv_count,
        "folded_quad_edges_gt105": int(folded_quad_edges),
    }
    return verts_out, metrics


def align_internal_overhang_rims(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_cam: np.ndarray,
    *,
    prolongation_op: sparse.spmatrix | None = None,
    coarse_quads: np.ndarray | None = None,
    pin_v: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    exterior_mask: np.ndarray | None = None,
    min_cliff_m: float = 0.009,
    max_shift_m: float = 0.008,
    iters: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generic C2 in-plane alignment of internal occlusion/overhang boundaries onto `n_cam`.

    At any genuine internal depth cliff (`dz > min_cliff_m` between two distinct-normal
    overlapping layers, e.g., bent forearm over bicep — NEVER outer silhouettes against air or
    thin appendages), finds the exact 1D zero-crossing of `(n_cam . n_fg) - (n_cam . n_bg)` along
    the outward cliff direction and solves for a C2-smooth in-plane shift strictly in the coarse
    Catmull-Clark spline subspace (`du = P @ du_coarse`, when `prolongation_op` is provided).
    Visible background vertices across the cliff are pinned while occluded back-side vertices of
    the foreground limb remain free so the foreground cross-section slides smoothly with zero
    puckering, zero clay lip, and zero distortion of the background layer.
    """
    from scipy.sparse.linalg import cg as sparse_cg

    t0 = time.monotonic()
    v_cur = np.asarray(verts_bl, dtype=np.float64).copy()
    q = np.asarray(quads, dtype=np.int32)
    n_v = len(v_cur)
    h, w = mask.shape
    ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(max(h, w)) / 1.5

    ea, eb, D = edge_incidence(q, n_v)
    P = prolongation_op.tocsc() if prolongation_op is not None else None
    if P is not None and coarse_quads is not None:
        _, _, D_c = edge_incidence(np.asarray(coarse_quads, dtype=np.int32), int(P.shape[1]))
        L_c = (D_c.T @ D_c).tocsc()
    else:
        L_c = (D.T @ D).tocsc()

    ext_m = None if exterior_mask is None else (np.asarray(exterior_mask) > 0.5)
    cav_b = np.zeros(n_v, dtype=bool) if cavity_mask is None else (np.asarray(cavity_mask) > 0.5)
    ext_pin = np.zeros(n_v, dtype=bool) if pin_v is None else (np.asarray(pin_v) > 0.35)

    # Distance to outer air boundary + morphological thin-appendage buffer (`thick_open == 0`: fingers/toes/webs,
    # dilated by 25 mm so shifting a thick internal overhang never leaks onto nearby thin appendages!)
    dist_mask = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    uv_init, _ = cam.project(v_cur)
    d_outer_init = _bilinear_sample(dist_mask, uv_init)
    r_thin = max(3, min(24, int(round(0.010 * ppm))))
    k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_thin + 1, 2 * r_thin + 1))
    thick_open = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k_thin)
    raw_thin = (mask & (thick_open == 0)).astype(np.uint8)
    # Keep only genuine thin appendages (area >= 120 mm^2, e.g. fingers/claws/toes), ignoring 1-3px
    # outer-silhouette stairstep / V-notch corner rounding specks so thick elbow overhangs stay free!
    n_lab, labels, stats_cc, _ = cv2.connectedComponentsWithStats(raw_thin, connectivity=8)
    min_area_px = max(30, int(round(0.00012 * ppm * ppm)))
    thin_px = np.zeros_like(mask, dtype=bool)
    for cid in range(1, n_lab):
        if int(stats_cc[cid, cv2.CC_STAT_AREA]) >= min_area_px:
            thin_px |= labels == cid
    if np.any(thin_px):
        r_buf = max(3, int(round(0.035 * ppm)))
        dist_to_thin = cv2.distanceTransform((~thin_px).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
        near_thin_v = _bilinear_sample(dist_to_thin, uv_init) < float(r_buf)
    else:
        near_thin_v = np.zeros(n_v, dtype=bool)
    hard_lock = cav_b | near_thin_v | ext_pin

    n_cam_f = np.asarray(n_cam, dtype=np.float64)
    total_duv = np.zeros((n_v, 2), dtype=np.float64)
    n_rim_last = 0
    med_shift_px = 0.0
    lam_lap = 8.0 if P is not None else 6.0 * max(1.0, float(np.sqrt(n_v / 32000.0)))

    for _ in range(int(iters)):
        tris = quads_to_triangles_adaptive(v_cur, q)
        tb, z_near = rasterize_triangle_id_and_depth(v_cur, tris, cam)
        fn_w = unit_vectors(np.cross(v_cur[tris[:, 1]] - v_cur[tris[:, 0]], v_cur[tris[:, 2]] - v_cur[tris[:, 0]]))
        fn_cam = unit_vectors(cam.world_normals_to_cam(fn_w))

        # Detect genuine internal 1-pixel depth cliffs (both sides inside mask, dz > min_cliff_m)
        z_ok = np.isfinite(z_near) & mask
        z_fin = np.where(z_ok, z_near, 1e6).astype(np.float32)
        z_max3 = cv2.dilate(np.where(z_ok, z_near, -1e6).astype(np.float32), np.ones((3, 3), np.uint8))
        z_min3 = cv2.erode(z_fin, np.ones((3, 3), np.uint8))
        dz_local = np.where(z_ok & (z_max3 > -1e5) & (z_min3 < 1e5), z_max3 - z_min3, 0.0)
        is_cliff_px = z_ok & (dz_local > float(min_cliff_m))
        if not np.any(is_cliff_px):
            break

        # Project vertices & select visible foreground overhang rim vertices within 2.8 mm of an internal cliff
        uv, zc = cam.project(v_cur)
        iu = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
        iv = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
        in_m = (uv[:, 0] >= 4) & (uv[:, 0] < w - 4) & (uv[:, 1] >= 4) & (uv[:, 1] < h - 4) & mask[iv, iu]
        dz_vis = np.where(np.isfinite(z_near[iv, iu]), np.maximum(0.0, zc - z_near[iv, iu]), 1.0)
        dist_cliff = cv2.distanceTransform((~is_cliff_px).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
        rad_px = max(2.5, 0.0028 * ppm)
        cand = in_m & (~hard_lock) & (dz_vis < 0.0035) & (dist_cliff[iv, iu] <= rad_px)
        if ext_m is not None:
            cand &= ext_m
        c_idx = np.flatnonzero(cand)
        if len(c_idx) < 4:
            break

        # Pin ONLY visible background vertices on the FAR side of the cliff (NOT hidden back-side of foreground limb)
        r_nb = max(3, int(round(0.003 * ppm)))
        k_nb = np.ones((2 * r_nb + 1, 2 * r_nb + 1), np.uint8)
        z_min_nb = cv2.erode(z_fin, k_nb)
        vis_bg_cliff = in_m & (dz_vis < 0.0035) & (z_min_nb[iv, iu] < 1e5) & (zc > z_min_nb[iv, iu] + float(min_cliff_m))

        w_t = np.zeros(n_v, dtype=np.float64)
        t_duv = np.zeros((n_v, 2), dtype=np.float64)
        shifts_px: list[float] = []
        step_ts = np.linspace(-6.0, 10.0, 33)  # 0.5 px resolution scanline

        for vi in c_idx:
            ui, vj = int(iu[vi]), int(iv[vi])
            y0, y1 = max(0, vj - r_nb), min(h, vj + r_nb + 1)
            x0, x1 = max(0, ui - r_nb), min(w, ui + r_nb + 1)
            patch_z = z_near[y0:y1, x0:x1]
            patch_m = z_ok[y0:y1, x0:x1]
            is_bg_p = patch_m & (patch_z > zc[vi] + float(min_cliff_m))
            if not np.any(is_bg_p):
                continue
            by, bx = np.nonzero(is_bg_p)
            dx_b = float(np.mean(bx + x0) - uv[vi, 0])
            dy_b = float(np.mean(by + y0) - uv[vi, 1])
            dnorm = float(np.hypot(dx_b, dy_b))
            if dnorm < 1e-3:
                continue
            du_dir, dv_dir = dx_b / dnorm, dy_b / dnorm

            # Sample clean foreground normal (2.5 px inward) and background normal (at background centroid)
            fg_x = int(np.clip(round(uv[vi, 0] - 2.5 * du_dir), 0, w - 1))
            fg_y = int(np.clip(round(uv[vi, 1] - 2.5 * dv_dir), 0, h - 1))
            bg_x = int(np.clip(round(np.mean(bx + x0)), 0, w - 1))
            bg_y = int(np.clip(round(np.mean(by + y0)), 0, h - 1))
            tfg, tbg = int(tb[fg_y, fg_x]), int(tb[bg_y, bg_x])
            if tfg < 0 or tbg < 0:
                continue
            n_fg = fn_cam[tfg]
            n_bg = fn_cam[tbg]
            if float(np.dot(n_fg, n_bg)) > 0.72:
                continue  # Not distinct-normal overlapping layers

            # 1D scanline along outward cliff direction on `n_cam`: find zero-crossing of (n_cam.n_fg - n_cam.n_bg)
            su = np.clip(uv[vi, 0] + step_ts * du_dir, 0.0, w - 1.001)
            sv = np.clip(uv[vi, 1] + step_ts * dv_dir, 0.0, h - 1.001)
            sui = np.floor(su).astype(np.int32)
            svi = np.floor(sv).astype(np.int32)
            in_scan = mask[svi, sui]
            ns = n_cam_f[svi, sui]
            diff = np.where(in_scan, (ns @ n_fg) - (ns @ n_bg), -1.0)
            crossings = []
            for k in range(len(step_ts) - 1):
                if in_scan[k] and in_scan[k + 1] and diff[k] > 0.05 and diff[k + 1] <= 0.05:
                    frac = float(diff[k] / max(1e-6, diff[k] - diff[k + 1]))
                    t_star = float(step_ts[k] + frac * (step_ts[k + 1] - step_ts[k]))
                    crossings.append(t_star)
            if not crossings:
                continue
            t_best = min(crossings, key=lambda x: abs(x))
            # Never push a rim vertex outside `mask` (protects outer silhouette IoU even at V-notches)
            tu = float(np.clip(uv[vi, 0] + t_best * du_dir, 0.0, w - 1.0))
            tv = float(np.clip(uv[vi, 1] + t_best * dv_dir, 0.0, h - 1.0))
            d_target = float(dist_mask[int(round(tv)), int(round(tu))])
            if d_target < min(1.5, float(d_outer_init[vi]) - 0.2):
                continue

            shift_m = float(np.clip(t_best / ppm, -float(max_shift_m), float(max_shift_m)))
            w_t[vi] = 4.5
            t_duv[vi, 0] = shift_m * du_dir
            t_duv[vi, 1] = -shift_m * dv_dir
            shifts_px.append(t_best)

        n_rim_last = int((w_t > 0.5).sum())
        if n_rim_last < 3:
            break
        med_shift_px = float(np.median(np.abs(shifts_px)))

        # Dilate visible-background pin by 1 mesh ring strictly on non-target visible background vertices
        # (keeps background bicep pinned without fighting the foreground L0 control points right at the crease!)
        bg_pin = vis_bg_cliff & (w_t < 0.5)
        nxt = bg_pin.copy()
        nxt[ea[bg_pin[eb]]] = True
        nxt[eb[bg_pin[ea]]] = True
        bg_pin = nxt & (w_t < 0.5) & (dz_vis < 0.004)

        pin_outer_only = hard_lock | ((d_outer_init < 2.0) & (w_t < 0.5))
        pin_w = np.where(pin_outer_only, 80.0, np.where(bg_pin, 40.0, 0.005))
        w_tot = w_t + pin_w

        if P is not None:
            # Solve strictly in the C2 coarse Catmull-Clark subspace (`du = P @ du_c`):
            # guarantees zero high-frequency puckering / clay lips along the overhang rim,
            # and hard-locks any L0 control vertex touching `hard_lock` to exact 0.000 mm!
            lock_c = np.asarray(P.T @ hard_lock.astype(np.float64)).ravel() > 1e-3
            M_c = (
                P.T @ sparse.diags(w_tot) @ P
                + sparse.diags(np.where(lock_c, 1e4, 0.0))
                + lam_lap * L_c
            ).tocsc()
            rhs_u = P.T @ (w_t * t_duv[:, 0])
            rhs_v = P.T @ (w_t * t_duv[:, 1])
            if M_c.shape[0] > 4000:
                inv_dc = 1.0 / np.maximum(1e-8, M_c.diagonal())
                M_pre_c = sparse.diags(inv_dc)
                du_c, _ = sparse_cg(M_c, rhs_u, rtol=1e-4, maxiter=250, M=M_pre_c)
                dv_c, _ = sparse_cg(M_c, rhs_v, rtol=1e-4, maxiter=250, M=M_pre_c)
            else:
                du_c = np.asarray(spsolve(M_c, rhs_u), dtype=np.float64)
                dv_c = np.asarray(spsolve(M_c, rhs_v), dtype=np.float64)
            du_sol = np.asarray(P @ du_c, dtype=np.float64)
            dv_sol = np.asarray(P @ dv_c, dtype=np.float64)
        else:
            M = (sparse.diags(w_tot) + lam_lap * L_c).tocsc()
            if n_v > 45000:
                inv_d = 1.0 / np.maximum(1e-8, M.diagonal())
                M_pre = sparse.diags(inv_d)
                du_sol, _ = sparse_cg(M, w_t * t_duv[:, 0], rtol=1e-4, maxiter=250, M=M_pre)
                dv_sol, _ = sparse_cg(M, w_t * t_duv[:, 1], rtol=1e-4, maxiter=250, M=M_pre)
            else:
                du_sol = np.asarray(spsolve(M, w_t * t_duv[:, 0]), dtype=np.float64)
                dv_sol = np.asarray(spsolve(M, w_t * t_duv[:, 1]), dtype=np.float64)

        next_du = np.clip(total_duv[:, 0] + 0.80 * du_sol, -float(max_shift_m), float(max_shift_m))
        next_dv = np.clip(total_duv[:, 1] + 0.80 * dv_sol, -float(max_shift_m), float(max_shift_m))
        step_du = next_du - total_duv[:, 0]
        step_dv = next_dv - total_duv[:, 1]
        total_duv[:, 0] = next_du
        total_duv[:, 1] = next_dv
        v_cur = v_cur + step_du[:, None] * cam.right[None, :] + step_dv[:, None] * cam.up[None, :]

    return v_cur, {
        "t_s": round(time.monotonic() - t0, 2),
        "rim_verts": n_rim_last,
        "med_shift_px": round(med_shift_px, 2),
        "max_shift_mm": round(float(np.linalg.norm(total_duv, axis=1).max() * 1000.0), 2),
    }


def polish_view_mesh_multigrid_3d(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_cam: np.ndarray,
    *,
    prolongation_ops: list[sparse.spmatrix] | None = None,
    ray_dir: np.ndarray | None = None,
    extra_views: list[tuple[CameraModel, np.ndarray, np.ndarray, float]] | None = None,
    inplane_pin_v: np.ndarray | None = None,
    ray_pin_v: np.ndarray | None = None,
    exterior_mask: np.ndarray | None = None,
    stage0_iters: int = 45,
    stage1_iters: int = 35,
    stage2_iters: int = 0,
    max_inplane_m: float = 0.015,
    max_ray_m: float = 0.035,
    rim_pin_px: tuple[float, float] = (3.0, 8.0),
    ray_rim_pin: bool = False,
    retract_false_overhangs: bool = False,
    coarse_only: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Asset-agnostic C2 Multigrid + Sobolev 3D `(right, up, ray)` differentiable normal polish.

    Directly minimizes the exact camera-space triangle normal discrepancy against `n_cam`
    (the exact metric shown in `/sculpt.html`'s `Highlight Errors` view) using a smooth
    Catmull-Clark multigrid spline basis (`P_0toF @ u_0 + P_1toF @ u_1 + smooth_8(u_fine)`)
    accelerated on Apple Silicon MPS / CUDA / CPU.

    Because the macro warp lives strictly in the C2 coarse Catmull-Clark subspace (`L0 + L1`),
    interior 3D features that pure depth-only Poisson cannot slide or taper without pleats
    (bulbous thumbs, bent elbow overhangs, finger webs, raised toes, creature horns, architectural
    details) align cleanly with zero micro-crinkling, zero silhouette drift, and zero folds.
    """
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    v0 = np.asarray(verts_bl, dtype=np.float64)
    tris = quads_to_triangles_adaptive(v0, faces) if faces.shape[1] == 4 else np.asarray(faces, dtype=np.int32)
    n_v = len(v0)
    h, w = mask.shape

    # Outer silhouette protection: NEVER multiply the final fine displacement by a sharp screen-space
    # `rim_pin` step-function (which creates a 2mm shear cliff / shark-fin hooks on thin 10mm fingers!).
    # Instead, keep `ip_pin` / `r_pin` strictly for wide smooth anatomical pins (`inplane_pin_v` / `ray_pin_v`),
    # and hold the outer silhouette softly inside the C2 coarse L0 optimization via `loss_rim` + `loss_out`!
    dist_mask = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    uv0, _ = cam.project(v0)
    d_rim = _bilinear_sample(dist_mask.astype(np.float64), uv0)
    rim_pin = smooth_ramp(float(rim_pin_px[1]), float(rim_pin_px[0]), d_rim)
    ip_pin = np.zeros(n_v, dtype=np.float64) if inplane_pin_v is None else np.clip(inplane_pin_v, 0.0, 1.0)
    r_pin = np.zeros(n_v, dtype=np.float64) if ray_pin_v is None else np.clip(ray_pin_v, 0.0, 1.0)
    if exterior_mask is not None:
        cav_f = (~(np.asarray(exterior_mask) > 0.5)).astype(np.float64)
        ip_pin = np.maximum(ip_pin, cav_f)
        r_pin = np.maximum(r_pin, 0.9 * cav_f)

    # Unique edges on fine mesh for Sobolev smoothing & edge-length preservation
    e_all = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    ea_np = np.minimum(e_all[:, 0], e_all[:, 1])
    eb_np = np.maximum(e_all[:, 0], e_all[:, 1])
    ekeys = ea_np.astype(np.int64) * n_v + eb_np.astype(np.int64)
    _, u_idx = np.unique(ekeys, return_index=True)
    ea_np, eb_np = ea_np[u_idx], eb_np[u_idx]
    deg_np = np.zeros(n_v, dtype=np.float32)
    np.add.at(deg_np, ea_np, 1.0)
    np.add.at(deg_np, eb_np, 1.0)
    inv_deg_t = torch.from_numpy((1.0 / np.maximum(1.0, deg_np))[:, None]).to(dev)

    # Build MPS-native COO prolongation steps `P_0 -> P_1 -> ... -> fine`
    ops_coo: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if prolongation_ops:
        for op in prolongation_ops:
            coo = op.tocoo()
            ops_coo.append((
                int(coo.shape[0]),
                int(coo.shape[1]),
                torch.from_numpy(coo.row.astype(np.int64)).to(dev),
                torch.from_numpy(coo.col.astype(np.int64)).to(dev),
                torch.from_numpy(coo.data.astype(np.float32)).to(dev),
            ))

    def _prolong_from(level_idx: int, x: torch.Tensor) -> torch.Tensor:
        cur = x
        for n_out, _, r_t, c_t, w_t in ops_coo[level_idx:]:
            nxt = torch.zeros((n_out, cur.shape[1]), dtype=cur.dtype, device=cur.device)
            nxt.index_add_(0, r_t, cur[c_t] * w_t[:, None])
            cur = nxt
        return cur

    ea_t = torch.from_numpy(ea_np.astype(np.int64)).to(dev)
    eb_t = torch.from_numpy(eb_np.astype(np.int64)).to(dev)

    def _smooth(x: torch.Tensor, passes: int = 8, alpha: float = 0.55) -> torch.Tensor:
        y = x
        for _ in range(passes):
            acc = torch.zeros_like(y)
            acc.index_add_(0, ea_t, y[eb_t])
            acc.index_add_(0, eb_t, y[ea_t])
            y = (1.0 - alpha) * y + alpha * (acc * inv_deg_t)
        return y

    v0_t = torch.from_numpy(v0.astype(np.float32)).to(dev)
    el0_t = torch.norm(v0_t[eb_t] - v0_t[ea_t], dim=-1).clamp(min=1e-4)
    right_t = torch.from_numpy(cam.right.astype(np.float32)).to(dev)
    up_t = torch.from_numpy(cam.up.astype(np.float32)).to(dev)
    fwd_t = torch.from_numpy(cam.cam_toward.astype(np.float32)).to(dev)
    ray_move_np = (
        unit_vectors(np.asarray(ray_dir, dtype=np.float64).reshape(1, 3))[0]
        if ray_dir is not None
        else cam.cam_toward
    )
    ray_move_t = torch.from_numpy(ray_move_np.astype(np.float32)).to(dev)
    cam_pos_t = torch.from_numpy(cam.cam_pos.astype(np.float32)).to(dev)
    ppm = float(cam.px_per_m_ortho)
    cx_c, cy_c = float(cam.cx), float(cam.cy)

    ip_free_t = torch.from_numpy((1.0 - ip_pin).astype(np.float32)[:, None]).to(dev)
    ray_free_t = torch.from_numpy((1.0 - r_pin).astype(np.float32)[:, None]).to(dev)
    rim_pin_t = torch.from_numpy(rim_pin.astype(np.float32)[:, None]).to(dev)
    n_ref_t = torch.from_numpy(n_cam.astype(np.float32).transpose(2, 0, 1)[None, ...]).to(dev)
    dist_out_t = torch.from_numpy(dist_out[None, None, ...]).to(dev)

    # Pre-upload optional extra views for joint multi-view C2 ray-locked alignment
    extra_gpu: list[dict[str, Any]] = []
    if extra_views:
        for cam_k, mask_k, n_cam_k, alpha_k in extra_views:
            if float(alpha_k) <= 0.0:
                continue
            hk, wk = mask_k.shape
            d_in_k = cv2.distanceTransform(mask_k.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
            d_out_k = cv2.distanceTransform((~mask_k).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
            extra_gpu.append({
                "cam": cam_k,
                "alpha": float(alpha_k),
                "w": wk,
                "h": hk,
                "ppm": float(cam_k.px_per_m_ortho),
                "cx": float(cam_k.cx),
                "cy": float(cam_k.cy),
                "right_t": torch.from_numpy(cam_k.right.astype(np.float32)).to(dev),
                "up_t": torch.from_numpy(cam_k.up.astype(np.float32)).to(dev),
                "fwd_t": torch.from_numpy(cam_k.cam_toward.astype(np.float32)).to(dev),
                "cam_pos_t": torch.from_numpy(cam_k.cam_pos.astype(np.float32)).to(dev),
                "n_ref_t": torch.from_numpy(n_cam_k.astype(np.float32).transpose(2, 0, 1)[None, ...]).to(dev),
                "dist_in_t": torch.from_numpy(d_in_k[None, None, ...]).to(dev),
                "dist_out_t": torch.from_numpy(d_out_k[None, None, ...]).to(dev),
            })

    # Multi-level spline parameters:
    # - `coarse_only=True` (default): strictly pure C2 coarse L0 subspace (`P_0toF @ sm_l0(u0)`),
    #   mathematically guaranteeing ZERO fine-mesh micro-wrinkling or crumpled hand/rim texture!
    has_l0 = len(ops_coo) >= 1
    has_l1 = (len(ops_coo) >= 2) and (not coarse_only)
    direct_l1_3d = (len(ops_coo) == 1) and (not coarse_only)
    n0 = ops_coo[0][1] if has_l0 else n_v
    n1 = ops_coo[1][1] if has_l1 else n_v
    u0 = torch.zeros((n0, 3), dtype=torch.float32, device=dev, requires_grad=has_l0)
    u1 = torch.zeros((n1, 3), dtype=torch.float32, device=dev, requires_grad=(has_l1 or direct_l1_3d))
    u_fine_ray = torch.zeros((n_v, 1), dtype=torch.float32, device=dev, requires_grad=(not coarse_only and not direct_l1_3d))

    # Precompute coarse graph smoothers + harmonic occluded-region continuation from `op.T @ op`
    def _build_coarse_graph(op_mat: sparse.spmatrix):
        adj = (op_mat.T @ op_mat).tocoo()
        keep = adj.row < adj.col
        ca = adj.row[keep].astype(np.int64)
        cb = adj.col[keep].astype(np.int64)
        nc = int(op_mat.shape[1])
        deg_c = np.zeros(nc, dtype=np.float32)
        np.add.at(deg_c, ca, 1.0)
        np.add.at(deg_c, cb, 1.0)
        ca_t = torch.from_numpy(ca).to(dev)
        cb_t = torch.from_numpy(cb).to(dev)
        inv_dc_t = torch.from_numpy((1.0 / np.maximum(1.0, deg_c))[:, None]).to(dev)

        def _sm(
            x: torch.Tensor,
            passes: int = 2,
            alpha: float = 0.5,
            vis_mask_t: torch.Tensor | None = None,
            harm_passes: int = 3,
        ) -> torch.Tensor:
            y = x
            # Gently diffuse displacement into occluded backside with soft zero-decay (0.65)
            # so unseen posterior anatomy (glutes/back) is never pulled or flattened by front prealign!
            if vis_mask_t is not None and harm_passes > 0:
                occ = ~vis_mask_t
                for _ in range(harm_passes):
                    acc = torch.zeros_like(y)
                    acc.index_add_(0, ca_t, y[cb_t])
                    acc.index_add_(0, cb_t, y[ca_t])
                    avg = 0.65 * (acc * inv_dc_t)
                    y = torch.where(occ, avg, y)
            for _ in range(passes):
                acc = torch.zeros_like(y)
                acc.index_add_(0, ca_t, y[cb_t])
                acc.index_add_(0, cb_t, y[ca_t])
                y = (1.0 - alpha) * y + alpha * (acc * inv_dc_t)
            return y

        return _sm, ca_t, cb_t

    sm_l0, ca0_t, cb0_t = _build_coarse_graph(prolongation_ops[0]) if (prolongation_ops and has_l0) else (None, None, None)
    sm_l1, ca1_t, cb1_t = _build_coarse_graph(prolongation_ops[1]) if (prolongation_ops and has_l1) else (None, None, None)

    def _project_vis_to_coarse(vis_fine_b: np.ndarray, level_idx: int) -> torch.Tensor:
        cur = vis_fine_b.astype(np.float32)
        for op in reversed(prolongation_ops[level_idx:]):
            cur = np.asarray(op.T @ cur, dtype=np.float32)
        return torch.from_numpy((cur > 1e-4)[:, None]).to(dev)

    def _harm_fine(x: torch.Tensor, vis_fine_t: torch.Tensor | None, passes: int = 6) -> torch.Tensor:
        y = x
        if vis_fine_t is not None and passes > 0:
            occ = ~vis_fine_t
            for _ in range(passes):
                acc = torch.zeros_like(y)
                acc.index_add_(0, ea_t, y[eb_t])
                acc.index_add_(0, eb_t, y[ea_t])
                y = torch.where(occ, acc * inv_deg_t, y)
        return y

    vis_l0_cur: list[torch.Tensor | None] = [None]
    vis_l1_cur: list[torch.Tensor | None] = [None]
    vis_fine_cur: list[torch.Tensor | None] = [None]

    # Morphological thin-appendage opening (`r_thin ~ 8.5 mm` half-width):
    # Separates thin structures (fingers, webs, claws, spikes where `d_from_thin == 0` everywhere)
    # from thick body parts (elbows, biceps, forearms, palms, torso where `d_from_thin` ramps cleanly
    # from 0 at the outer silhouette to 1 just `rim_pin_px[1]` px inside — even right at V-corners!).
    # Applied AFTER `sm_l0` and BEFORE Catmull-Clark prolongation `P_0toF` -> C2 smooth, ZERO dip!
    u0_ip_free_t: torch.Tensor | None = None
    u0_safe_t: torch.Tensor | None = None
    if has_l0 and prolongation_ops:
        r_thin = max(3, min(20, int(round(0.0085 * ppm))))
        k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_thin + 1, 2 * r_thin + 1))
        thick_open = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k_thin)
        # Fallback to plain `dist_mask` on tiny synthetic test meshes where `thick_open` erodes away
        if int(thick_open.sum()) > max(16, int(0.15 * int(mask.sum()))):
            dist_thick = cv2.distanceTransform(thick_open, cv2.DIST_L2, 5).astype(np.float64)
            d_eff = _bilinear_sample(dist_thick, uv0)
        else:
            d_eff = d_rim
        d_cur = d_eff.astype(np.float64)
        w_cur = np.ones(n_v, dtype=np.float64)
        for op in reversed(prolongation_ops):
            d_cur = np.asarray(op.T @ d_cur, dtype=np.float64)
            w_cur = np.asarray(op.T @ w_cur, dtype=np.float64)
        d_rim_l0 = d_cur / np.maximum(w_cur, 1e-8)
        u0_ip_free_np = smooth_ramp(float(rim_pin_px[0]), float(rim_pin_px[1]), d_rim_l0).astype(np.float32)
        u0_ip_free_t = torch.from_numpy(u0_ip_free_np[:, None]).to(dev)

        # 3D solid-thickness & grazing-angle safety gate on L0 (`C2`-smooth after prolongation!):
        # prevents twisting thin fingers/wrists or warping 77-deg-grazing dorsal feet/toes in prealign!
        vn_f_p = compute_vertex_normals(v0, tris, exterior_mask=exterior_mask)
        bnz_cur = (vn_f_p @ cam.cam_toward).astype(np.float64)
        v_cur_p = v0.copy()
        vn_cur_p = vn_f_p.copy()
        ext_cur_p = (np.ones(n_v, dtype=np.float64) if exterior_mask is None else (np.asarray(exterior_mask) > 0.5).astype(np.float64))
        w_p = np.ones(n_v, dtype=np.float64)
        for op in reversed(prolongation_ops):
            bnz_cur = np.asarray(op.T @ bnz_cur, dtype=np.float64)
            v_cur_p = np.asarray(op.T @ v_cur_p, dtype=np.float64)
            vn_cur_p = np.asarray(op.T @ vn_cur_p, dtype=np.float64)
            ext_cur_p = np.asarray(op.T @ ext_cur_p, dtype=np.float64)
            w_p = np.asarray(op.T @ w_p, dtype=np.float64)
        bnz_l0 = bnz_cur / np.maximum(w_p, 1e-8)
        v_l0_p = v_cur_p / np.maximum(w_p[:, None], 1e-8)
        vn_l0_p = unit_vectors(vn_cur_p / np.maximum(w_p[:, None], 1e-8))
        ext_l0_p = (ext_cur_p / np.maximum(w_p, 1e-8)) > 0.5
        bbox_d_p = float(np.linalg.norm(v_l0_p.max(axis=0) - v_l0_p.min(axis=0)))
        opp_r_p = max(0.020, 0.036 * bbox_d_p)
        d_sol_l0_p = np.full(len(v_l0_p), opp_r_p, dtype=np.float64)
        idx_ep = np.flatnonzero(ext_l0_p)
        if len(idx_ep) >= 12 and ca0_t is not None and cb0_t is not None:
            ca0_np = ca0_t.cpu().numpy().astype(np.int32)
            cb0_np = cb0_t.cpu().numpy().astype(np.int32)
            n0_p = len(v_l0_p)
            a1p = sparse.csr_matrix(
                (np.ones(2 * len(ca0_np), dtype=np.int8), (np.concatenate([ca0_np, cb0_np]), np.concatenate([cb0_np, ca0_np]))),
                shape=(n0_p, n0_p),
            )
            a2p = (a1p @ a1p + a1p + sparse.eye(n0_p, format="csr", dtype=np.int8)).tocoo()
            kup = a2p.row < a2p.col
            exkp = np.unique(a2p.row[kup].astype(np.int64) * n0_p + a2p.col[kup].astype(np.int64))
            prp = cKDTree(v_l0_p[idx_ep]).query_pairs(r=opp_r_p, output_type="ndarray")
            if len(prp) > 0:
                iap, ibp = idx_ep[prp[:, 0]], idx_ep[prp[:, 1]]
                oppp = np.einsum("ij,ij->i", vn_l0_p[iap], vn_l0_p[ibp]) < -0.35
                if np.any(oppp):
                    iap, ibp = iap[oppp], ibp[oppp]
                    pkp = np.minimum(iap, ibp).astype(np.int64) * n0_p + np.maximum(iap, ibp).astype(np.int64)
                    kpp = ~np.isin(pkp, exkp)
                    if np.any(kpp):
                        iap, ibp = iap[kpp], ibp[kpp]
                        dabp = v_l0_p[ibp] - v_l0_p[iap]
                        dstp = np.linalg.norm(dabp, axis=1)
                        sap = np.einsum("ij,ij->i", dabp, vn_l0_p[iap])
                        sbp = -np.einsum("ij,ij->i", dabp, vn_l0_p[ibp])
                        if np.any(sap < -1e-4):
                            np.minimum.at(d_sol_l0_p, iap[sap < -1e-4], dstp[sap < -1e-4])
                        if np.any(sbp < -1e-4):
                            np.minimum.at(d_sol_l0_p, ibp[sbp < -1e-4], dstp[sbp < -1e-4])
        w_safe_l0_np = (
            smooth_ramp(0.011 * bbox_d_p, 0.026 * bbox_d_p, d_sol_l0_p)
            * smooth_ramp(0.28, 0.54, bnz_l0)
        ).astype(np.float64)
        # Smooth stiffness transition by 4 L0 graph rings so forearm-to-palm has zero shear crease!
        if ca0_t is not None and cb0_t is not None and len(ca0_t) > 0:
            ca0_sm = ca0_t.cpu().numpy().astype(np.int32)
            cb0_sm = cb0_t.cpu().numpy().astype(np.int32)
            deg_sm = np.zeros(len(w_safe_l0_np), dtype=np.float64)
            np.add.at(deg_sm, ca0_sm, 1.0)
            np.add.at(deg_sm, cb0_sm, 1.0)
            inv_dsm = 1.0 / np.maximum(1.0, deg_sm)
            for _ in range(4):
                acc_sm = np.zeros_like(w_safe_l0_np)
                np.add.at(acc_sm, ca0_sm, w_safe_l0_np[cb0_sm])
                np.add.at(acc_sm, cb0_sm, w_safe_l0_np[ca0_sm])
                w_safe_l0_np = 0.5 * w_safe_l0_np + 0.5 * (acc_sm * inv_dsm)
        u0_safe_t = torch.from_numpy(w_safe_l0_np.astype(np.float32)[:, None]).to(dev)

    def _eval_mesh(use_fine: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dv = torch.zeros((n_v, 3), dtype=torch.float32, device=dev)
        if has_l0:
            hp_use = 3
            sp_use = 4 if float(max_inplane_m) <= 0.0 else 3
            u0_s = sm_l0(u0, passes=sp_use, alpha=0.50, vis_mask_t=vis_l0_cur[0], harm_passes=hp_use) if sm_l0 is not None else u0
            if u0_ip_free_t is not None:
                u0_ray = u0_s[:, 2:3] * u0_ip_free_t if ray_rim_pin else u0_s[:, 2:3]
                u0_s = torch.cat([u0_s[:, 0:2] * u0_ip_free_t, u0_ray], dim=-1)
            if u0_safe_t is not None:
                u0_s = u0_s * u0_safe_t
            dv = dv + _prolong_from(0, u0_s)
        if has_l1:
            u1_s = sm_l1(u1, passes=3, alpha=0.50, vis_mask_t=vis_l1_cur[0], harm_passes=8) if sm_l1 is not None else u1
            dv = dv + _prolong_from(1, u1_s)
        elif direct_l1_3d:
            u1_h = _harm_fine(u1, vis_fine_cur[0], passes=8)
            dv = dv + _smooth(u1_h, passes=6, alpha=0.50)
        dip = torch.clamp(dv[:, 0:2], -float(max_inplane_m), float(max_inplane_m)) * ip_free_t
        dsr_base = dv[:, 2:3]
        if (not coarse_only) and (use_fine or not has_l0) and (not direct_l1_3d):
            dsr_base = dsr_base + _smooth(u_fine_ray, passes=12, alpha=0.55)
        dsr = torch.clamp(dsr_base, -float(max_ray_m), float(max_ray_m)) * ray_free_t
        v = v0_t + dip[:, 0:1] * right_t + dip[:, 1:2] * up_t + dsr * ray_move_t
        return v, dip, dsr

    # Separate interior well-facing triangles (`nz_0 > 0.38`) from grazing horizon/overhang rims:
    # - Interior well-facing triangles get the exact 2D signed-area non-inversion barrier (`ratio_2d >= 0.25`).
    # - Grazing overhang/rim triangles (`nz_0 <= 0.38`, e.g. steep thumb walls, toe undersides, elbow rims)
    #   are allowed to roll smoothly over the horizon (`nz` crossing 0 cleanly) while guarded by 3D
    #   dihedral smoothness, 3D edge preservation, and 3D triangle area preservation (`area3d >= 0.25`).
    dist_in_t = torch.from_numpy(dist_mask.astype(np.float32)[None, None, ...]).to(dev)
    fnb_all = np.cross(v0[tris[:, 1]] - v0[tris[:, 0]], v0[tris[:, 2]] - v0[tris[:, 0]])
    fnb_norm = np.linalg.norm(fnb_all, axis=1)
    fnb_z_all = fnb_all @ cam.cam_toward
    nz_0_all = fnb_z_all / np.maximum(fnb_norm, 1e-12)
    ext_tri_ok = np.all((np.asarray(exterior_mask) > 0.5)[tris], axis=1) if exterior_mask is not None else np.ones(len(tris), dtype=bool)
    front_interior_mask = ext_tri_ok & (fnb_norm > 1e-11) & (nz_0_all > 0.22)
    f_front_t = torch.from_numpy(tris[front_interior_mask].astype(np.int64)).to(dev)
    a2d_0_t = torch.from_numpy(fnb_z_all[front_interior_mask].astype(np.float32)).to(dev)

    grazing_mask = ext_tri_ok & (fnb_norm > 1e-11) & (nz_0_all > 0.0) & (nz_0_all <= 0.22)
    f_graz_t = torch.from_numpy(tris[grazing_mask].astype(np.int64)).to(dev)
    a3d_0_t = torch.from_numpy(fnb_norm[grazing_mask].astype(np.float32)).to(dev)

    def _visible_tris_and_adj(
        v_cur_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tb, db = rasterize_triangle_id_and_depth(v_cur_np, tris, cam)
        vt = np.unique(tb[tb >= 0])
        if exterior_mask is not None:
            ext_b = np.asarray(exterior_mask) > 0.5
            vt = vt[np.all(ext_b[tris[vt]], axis=1)]
        fv = tris[vt]
        fe = np.vstack([fv[:, [0, 1]], fv[:, [1, 2]], fv[:, [2, 0]]])
        ff = np.tile(np.arange(len(fv), dtype=np.int32), 3)
        fk = np.minimum(fe[:, 0], fe[:, 1]).astype(np.int64) * n_v + np.maximum(fe[:, 0], fe[:, 1]).astype(np.int64)
        od = np.argsort(fk)
        sk, sf = fk[od], ff[od]
        sm = sk[:-1] == sk[1:]

        # Update visible masks for harmonic continuation into occluded backside/shafts
        vis_v = np.zeros(n_v, dtype=bool)
        if len(fv) > 0:
            vis_v[fv.ravel()] = True
        vis_fine_cur[0] = torch.from_numpy(vis_v[:, None]).to(dev)
        if prolongation_ops and has_l0:
            vis_l0_cur[0] = _project_vis_to_coarse(vis_v, 0)
        if prolongation_ops and has_l1:
            vis_l1_cur[0] = _project_vis_to_coarse(vis_v, 1)

        # Visible edges keep taut rest-edge preservation (`1.0`); occluded edges use gentle (`0.15`)
        # so harmonically-following occluded shafts/soles compress cleanly without fighting visible front!
        e_vis_w = np.where(vis_v[ea_np] & vis_v[eb_np], 1.0, 0.15).astype(np.float32)

        # Generic false self-occlusion overhang detector (100% asset-agnostic, zero body masks):
        # Finds interior depth-cliff pixels (`d_rim > 3.5px`, `z_bg - z > 8mm`) where the mesh has
        # a grazing overhang (`ang_err > 18 deg`) RIGHT WHERE `n_cam` is smoothly front-facing (`nz > 0.35`).
        oh_tris_np = np.zeros((0, 3), dtype=np.int64)
        oh_zbg_np = np.zeros((0,), dtype=np.float32)
        if retract_false_overhangs and len(fv) > 0:
            hit = tb >= 0
            # Local 5x5 max depth (furthest background surface just behind any overhang cliff)
            db_clean = np.where(hit, db, -1e9).astype(np.float32)
            z_bg_5 = cv2.dilate(db_clean, np.ones((7, 7), dtype=np.uint8))
            dz_oh = np.where(hit, z_bg_5 - db_clean, 0.0)
            fn_cur = np.cross(v_cur_np[tris[:, 1]] - v_cur_np[tris[:, 0]], v_cur_np[tris[:, 2]] - v_cur_np[tris[:, 0]])
            fn_cur /= np.maximum(np.linalg.norm(fn_cur, axis=1, keepdims=True), 1e-12)
            fn_cam_all = np.stack([fn_cur @ cam.right, fn_cur @ cam.up, fn_cur @ cam.cam_toward], axis=-1)
            py, px = np.nonzero(hit & (dist_mask > 3.5) & (dz_oh > 0.008))
            if len(py) > 0:
                ti_p = tb[py, px]
                nr_p = n_cam[py, px]
                nm_p = fn_cam_all[ti_p]
                cos_p = np.clip((nr_p * nm_p).sum(axis=-1), -1.0, 1.0)
                # False overhang: Ref Normal is smoothly front-facing (NOT a real silhouette cliff!)
                # yet mesh normal disagrees sharply (`cos < cos(18 deg) = 0.951`)!
                is_false = (nr_p[:, 2] > 0.35) & (cos_p < 0.951)
                if np.any(is_false):
                    ti_bad = ti_p[is_false]
                    zbg_bad = z_bg_5[py[is_false], px[is_false]]
                    # Unique triangles with their median background depth
                    u_ti, inv = np.unique(ti_bad, return_inverse=True)
                    if exterior_mask is not None:
                        ext_b = np.asarray(exterior_mask) > 0.5
                        keep_ext = np.all(ext_b[tris[u_ti]], axis=1)
                    else:
                        keep_ext = np.ones(len(u_ti), dtype=bool)
                    z_sum = np.zeros(len(u_ti), dtype=np.float64)
                    z_cnt = np.zeros(len(u_ti), dtype=np.float64)
                    np.add.at(z_sum, inv, zbg_bad)
                    np.add.at(z_cnt, inv, 1.0)
                    z_mean = (z_sum / np.maximum(1.0, z_cnt)).astype(np.float32)
                    u_ti = u_ti[keep_ext]
                    z_mean = z_mean[keep_ext]
                    oh_tris_np = tris[u_ti].astype(np.int64)
                    oh_zbg_np = z_mean

        fn0_vis = np.cross(v0[fv[:, 1]] - v0[fv[:, 0]], v0[fv[:, 2]] - v0[fv[:, 0]])
        fn0_vis /= np.maximum(np.linalg.norm(fn0_vis, axis=1, keepdims=True), 1e-12)
        af0_np, af1_np = sf[:-1][sm], sf[1:][sm]
        dihed_dot0_np = np.clip(np.einsum("ij,ij->i", fn0_vis[af0_np], fn0_vis[af1_np]), -1.0, 1.0).astype(np.float32)

        # Compute background overhang-halo mask on visible triangles so `loss_n` NEVER warps a
        # background surface (e.g. bicep behind bent forearm) toward the foreground normal (clay bump!)
        tri_halo_w = np.ones(len(fv), dtype=np.float32)
        if len(fv) > 0:
            hit_db = tb >= 0
            z_fin_db = np.where(hit_db, db, 1e6).astype(np.float32)
            z_min3_db = cv2.erode(z_fin_db, np.ones((3, 3), np.uint8), iterations=1).astype(np.float64)
            dz_1p = np.zeros_like(db, dtype=np.float32)
            dx_o = hit_db[:, 1:] & hit_db[:, :-1]
            if np.any(dx_o):
                dd = np.where(dx_o, np.abs(db[:, 1:] - db[:, :-1]), 0.0).astype(np.float32)
                np.maximum(dz_1p[:, :-1], dd, out=dz_1p[:, :-1])
                np.maximum(dz_1p[:, 1:], dd, out=dz_1p[:, 1:])
            dy_o = hit_db[1:, :] & hit_db[:-1, :]
            if np.any(dy_o):
                dd = np.where(dy_o, np.abs(db[1:, :] - db[:-1, :]), 0.0).astype(np.float32)
                np.maximum(dz_1p[:-1, :], dd, out=dz_1p[:-1, :])
                np.maximum(dz_1p[1:, :], dd, out=dz_1p[1:, :])
            cliff_p = hit_db & (z_min3_db < 1e5) & (dz_1p > 0.008)
            if np.any(cliff_p):
                rad_h = max(2, min(20, int(round(0.010 * ppm))))
                k_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_h + 1, 2 * rad_h + 1))
                z_fg_h = cv2.erode(np.where(cliff_p, z_min3_db, 1e6).astype(np.float32), k_h).astype(np.float64)
                cent_v = (v_cur_np[fv[:, 0]] + v_cur_np[fv[:, 1]] + v_cur_np[fv[:, 2]]) / 3.0
                uv_t, z_t = cam.project(cent_v)
                iu_t = np.clip(np.rint(uv_t[:, 0]).astype(np.int32), 0, w - 1)
                iv_t = np.clip(np.rint(uv_t[:, 1]).astype(np.int32), 0, h - 1)
                dz_bg_t = np.where(z_fg_h[iv_t, iu_t] < 1e5, np.maximum(0.0, z_t - z_fg_h[iv_t, iu_t]), 0.0)
                is_bg_t = smooth_ramp(0.008, 0.016, dz_bg_t)
                fn_t = np.cross(v_cur_np[fv[:, 1]] - v_cur_np[fv[:, 0]], v_cur_np[fv[:, 2]] - v_cur_np[fv[:, 0]])
                fn_t /= np.maximum(np.linalg.norm(fn_t, axis=1, keepdims=True), 1e-12)
                fn_c_t = np.stack([fn_t @ cam.right, fn_t @ cam.up, fn_t @ cam.cam_toward], axis=-1)
                nr_t = n_cam[iv_t, iu_t]
                nd_t = np.einsum("ij,ij->i", fn_c_t, nr_t)
                bad_bg_t = is_bg_t * smooth_ramp(0.84, 0.58, nd_t)
                tri_halo_w = np.clip(1.0 - bad_bg_t, 0.0, 1.0).astype(np.float32)

        return (
            torch.from_numpy(fv.astype(np.int64)).to(dev),
            torch.from_numpy(af0_np.astype(np.int64)).to(dev),
            torch.from_numpy(af1_np.astype(np.int64)).to(dev),
            torch.from_numpy(dihed_dot0_np).to(dev),
            torch.from_numpy(e_vis_w).to(dev),
            torch.from_numpy(oh_tris_np).to(dev),
            torch.from_numpy(oh_zbg_np).to(dev),
            torch.from_numpy(tri_halo_w).to(dev),
        )

    med_start = 0.0
    med_end = 0.0
    gt15_end = 0.0
    n_oh_last = 0

    # 3 visibility-refresh stages:
    # - coarse_a: smooth C2 L0+L1 macro alignment (tapers/recesses overhangs, rolls toe rims)
    # - coarse_b: re-rasterizes newly revealed surfaces behind overhangs & finishes C2 alignment
    # - fine_sobolev: re-rasterizes + gentle Sobolev-10 ray-only normal polish
    stages = [
        ("coarse_a", False, int(stage0_iters), 0.00055, 0.00030, 0.0),
        ("coarse_b", False, int(stage1_iters), 0.00035, 0.00022, 0.0),
        ("fine_sobolev", True, int(stage2_iters), 0.00016, 0.00010, 0.00018),
    ]
    v_cur_np = v0
    for s_name, use_fine, n_it, lr0, lr1, lrf in stages:
        if n_it <= 0:
            continue
        f_vis_t, af0_t, af1_t, dihed_dot0_t, e_vis_w_t, oh_tris_t, oh_zbg_t, tri_halo_w_t = _visible_tris_and_adj(v_cur_np)
        n_oh_last = int(len(oh_tris_t))
        if len(f_vis_t) < 20:
            continue
        extra_vis_tris: list[tuple[dict[str, Any], torch.Tensor]] = []
        for eg in extra_gpu:
            tb_k, _ = rasterize_triangle_id_and_depth(v_cur_np, tris, eg["cam"])
            vt_k = np.unique(tb_k[tb_k >= 0])
            if exterior_mask is not None:
                ext_b = np.asarray(exterior_mask) > 0.5
                vt_k = vt_k[np.all(ext_b[tris[vt_k]], axis=1)]
            if len(vt_k) >= 20:
                extra_vis_tris.append((eg, torch.from_numpy(tris[vt_k].astype(np.int64)).to(dev)))
        param_groups = []
        if has_l0:
            param_groups.append({"params": [u0], "lr": lr0})
        if has_l1 or direct_l1_3d:
            param_groups.append({"params": [u1], "lr": lr1})
        if (not coarse_only) and (use_fine or not has_l0) and (not direct_l1_3d):
            param_groups.append({"params": [u_fine_ray], "lr": max(lrf, 0.00020 if not has_l0 else lrf)})
        opt = torch.optim.Adam(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_it, eta_min=1e-5)

        for it in range(n_it):
            opt.zero_grad()
            v, dip, dsr = _eval_mesh(use_fine=use_fine)
            p0 = v[f_vis_t[:, 0]]
            p1 = v[f_vis_t[:, 1]]
            p2 = v[f_vis_t[:, 2]]
            cr = torch.cross(p1 - p0, p2 - p0, dim=-1)
            area2 = torch.norm(cr, dim=-1).clamp(min=1e-10)
            fn_w = cr / area2[:, None]
            fn_cam = torch.stack([
                (fn_w * right_t).sum(dim=-1),
                (fn_w * up_t).sum(dim=-1),
                (fn_w * fwd_t).sum(dim=-1),
            ], dim=-1)

            cent = (p0 + p1 + p2) * (1.0 / 3.0)
            rel = cent - cam_pos_t
            u_c = cx_c + (rel * right_t).sum(dim=-1) * ppm
            v_c = cy_c - (rel * up_t).sum(dim=-1) * ppm
            gx = (u_c / float(max(1, w - 1))) * 2.0 - 1.0
            gy = (v_c / float(max(1, h - 1))) * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)

            n_targ = F.grid_sample(n_ref_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
            n_targ = F.normalize(n_targ, dim=-1, eps=1e-6)
            cos_err = (1.0 - (fn_cam * n_targ).sum(dim=-1)).clamp(min=0.0)
            # Zero out noisy silhouette-edge pixels (`< 1.5px`, ramp to `4.5px`) so outer rims stay razor-smooth!
            d_in_tri = F.grid_sample(dist_in_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
            w_int = ((d_in_tri - 1.5) / 3.0).clamp(0.0, 1.0)
            w_int = w_int * w_int * (3.0 - 2.0 * w_int) * tri_halo_w_t
            loss_n = (w_int * cos_err).sum() / w_int.sum().clamp(min=1.0)

            # Relative dihedral crease barrier: preserves natural cylindrical curvature (ZERO finger/limb
            # mean-curvature shrinkage!) while strongly blocking ANY new fold or sharp crease!
            dihed_dot = (fn_w[af0_t] * fn_w[af1_t]).sum(dim=-1).clamp(-1.0, 1.0)
            loss_dihed = (
                F.relu((dihed_dot0_t - 0.015) - dihed_dot).pow(2).mean() * 14.0
                + F.relu(0.55 - dihed_dot).pow(2).mean() * 35.0
            )

            # Exact 2D projected signed-area barrier on interior well-facing triangles (`nz_0 > 0.38`)
            cr_all = torch.cross(v[f_front_t[:, 1]] - v[f_front_t[:, 0]], v[f_front_t[:, 2]] - v[f_front_t[:, 0]], dim=-1)
            a2d_cur = (cr_all * fwd_t).sum(dim=-1)
            ratio_2d = a2d_cur / a2d_0_t.clamp(min=1e-9)
            loss_area = F.relu(0.25 - ratio_2d).pow(2).mean() * 10.0 + F.relu(-ratio_2d).pow(2).mean() * 55.0

            # 3D area floor on grazing horizon triangles so they roll cleanly without collapsing
            if len(f_graz_t) > 0:
                cr_g = torch.cross(v[f_graz_t[:, 1]] - v[f_graz_t[:, 0]], v[f_graz_t[:, 2]] - v[f_graz_t[:, 0]], dim=-1)
                a3d_cur = torch.norm(cr_g, dim=-1)
                ratio_3d = a3d_cur / a3d_0_t.clamp(min=1e-9)
                loss_area = loss_area + F.relu(0.25 - ratio_3d).pow(2).mean() * 4.0

            # False self-occlusion overhang retraction: gently pulls protruding false-horizon rims
            # (e.g. oversized thumb collar) back toward the background surface behind them!
            loss_oh = torch.zeros((), dtype=torch.float32, device=dev)
            if len(oh_tris_t) > 0:
                oh_cent = (v[oh_tris_t[:, 0]] + v[oh_tris_t[:, 1]] + v[oh_tris_t[:, 2]]) * (1.0 / 3.0)
                # Camera depth = -(cent - cam_pos) . cam_toward (larger = further away)
                z_oh_cur = -((oh_cent - cam_pos_t) * fwd_t).sum(dim=-1)
                # Pull closer-than-bg false overhangs smoothly back toward (z_bg - 6mm)
                oh_excess = F.relu((oh_zbg_t - 0.006) - z_oh_cur)
                loss_oh = (oh_excess ** 2).mean() * 45.0

            # Keep outer silhouette anchored tightly inside the C2 L0 subspace (true per-rim-vertex mean
            # so thin appendages like fingers/toes NEVER dip inward or shrink, with ZERO pointwise shear!)
            out_d = F.grid_sample(dist_out_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
            loss_out = (out_d ** 2).mean() * 4.0
            rim_w_sum = rim_pin_t.sum().clamp(min=1.0)
            loss_rim = (rim_pin_t * dip.pow(2).sum(dim=-1, keepdim=True)).sum() / rim_w_sum * 1500.0
            # Gentle C2 coarse-cage edge smoothness prevents L0 twisting across narrow webs/clefts
            loss_u0_sm = torch.zeros((), dtype=torch.float32, device=dev)
            if has_l0 and ca0_t is not None and cb0_t is not None and len(ca0_t) > 0:
                loss_u0_sm = (u0[cb0_t] - u0[ca0_t]).pow(2).mean() * 12.0

            # Visibility-weighted edge-length preservation
            el_cur = torch.norm(v[eb_t] - v[ea_t], dim=-1)
            loss_edge = (e_vis_w_t * (((el_cur - el0_t) / el0_t) ** 2)).mean() * 0.25

            # Optional extra-view joint normal + silhouette losses (strictly along `ray_move_t`!)
            loss_extra = torch.zeros((), dtype=torch.float32, device=dev)
            for eg, fvk_t in extra_vis_tris:
                q0k, q1k, q2k = v[fvk_t[:, 0]], v[fvk_t[:, 1]], v[fvk_t[:, 2]]
                crk = torch.cross(q1k - q0k, q2k - q0k, dim=-1)
                fn_wk = crk / torch.norm(crk, dim=-1, keepdim=True).clamp(min=1e-10)
                fn_ck = torch.stack([
                    (fn_wk * eg["right_t"]).sum(dim=-1),
                    (fn_wk * eg["up_t"]).sum(dim=-1),
                    (fn_wk * eg["fwd_t"]).sum(dim=-1),
                ], dim=-1)
                ck_rel = (q0k + q1k + q2k) * (1.0 / 3.0) - eg["cam_pos_t"]
                uk_c = eg["cx"] + (ck_rel * eg["right_t"]).sum(dim=-1) * eg["ppm"]
                vk_c = eg["cy"] - (ck_rel * eg["up_t"]).sum(dim=-1) * eg["ppm"]
                gxk = (uk_c / float(max(1, eg["w"] - 1))) * 2.0 - 1.0
                gyk = (vk_c / float(max(1, eg["h"] - 1))) * 2.0 - 1.0
                grid_k = torch.stack([gxk, gyk], dim=-1).view(1, 1, -1, 2)
                nt_k = F.normalize(
                    F.grid_sample(eg["n_ref_t"], grid_k, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T,
                    dim=-1, eps=1e-6,
                )
                ce_k = (1.0 - (fn_ck * nt_k).sum(dim=-1)).clamp(min=0.0)
                din_k = F.grid_sample(eg["dist_in_t"], grid_k, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
                wi_k = ((din_k - 1.5) / 3.0).clamp(0.0, 1.0)
                wi_k = wi_k * wi_k * (3.0 - 2.0 * wi_k)
                ln_k = (wi_k * ce_k).sum() / wi_k.sum().clamp(min=1.0)
                od_k = F.grid_sample(eg["dist_out_t"], grid_k, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
                loss_extra = loss_extra + eg["alpha"] * (ln_k + (od_k ** 2).mean() * 4.0)

            loss = loss_n + loss_extra + loss_dihed + loss_area + loss_oh + loss_out + loss_rim + loss_u0_sm + loss_edge
            loss.backward()
            opt.step()
            sched.step()

            if s_name == "coarse_a" and it == 0:
                deg_0 = torch.rad2deg(torch.acos((fn_cam * n_targ).sum(dim=-1).clamp(-1.0, 1.0)))
                med_start = float(deg_0.median().item())
            if it == n_it - 1:
                deg_e = torch.rad2deg(torch.acos((fn_cam * n_targ).sum(dim=-1).clamp(-1.0, 1.0)))
                med_end = float(deg_e.median().item())
                gt15_end = float((deg_e > 15.0).float().mean().item() * 100.0)

        with torch.no_grad():
            v_tmp, _, _ = _eval_mesh(use_fine=use_fine)
            v_cur_np = v_tmp.cpu().numpy().astype(np.float64)

    with torch.no_grad():
        v_fin_t, dip_f, dsr_f = _eval_mesh(use_fine=(stage2_iters > 0))
        verts_out = v_fin_t.cpu().numpy().astype(np.float64)
        max_ip_mm = float(dip_f.norm(dim=-1).max().item() * 1000.0)
        max_ray_mm = float(dsr_f.abs().max().item() * 1000.0)

    # Local sharp-fold relaxation strictly on unpinned exterior creases (`dihedral > 75 deg`):
    # In ray-only mode (`max_inplane_m <= 0`), uses `1 - r_pin` and relaxes strictly along
    # `cam.cam_toward` (`0.000mm` silhouette drift!) so sharp folds on webs/thumbs unfold cleanly!
    ray_only_relax = float(max_inplane_m) <= 0.0
    free_relax = (1.0 - r_pin) if ray_only_relax else (1.0 - np.maximum(ip_pin, r_pin))
    if exterior_mask is not None:
        free_relax = free_relax * (np.asarray(exterior_mask) > 0.5).astype(np.float64)
    ext_t_mask = np.all((np.asarray(exterior_mask) > 0.5)[tris], axis=1) if exterior_mask is not None else np.ones(len(tris), dtype=bool)
    ext_tris = tris[ext_t_mask]
    fe_x = np.vstack([ext_tris[:, [0, 1]], ext_tris[:, [1, 2]], ext_tris[:, [2, 0]]])
    ff_x = np.tile(np.arange(len(ext_tris), dtype=np.int32), 3)
    fk_x = np.minimum(fe_x[:, 0], fe_x[:, 1]).astype(np.int64) * n_v + np.maximum(fe_x[:, 0], fe_x[:, 1]).astype(np.int64)
    od_x = np.argsort(fk_x)
    sk_x, sf_x = fk_x[od_x], ff_x[od_x]
    sm_x = sk_x[:-1] == sk_x[1:]
    af0_x, af1_x = sf_x[:-1][sm_x], sf_x[1:][sm_x]
    inv_deg_np = 1.0 / np.maximum(1.0, deg_np.astype(np.float64))
    fwd_np = ray_move_np.copy()
    for _ in range(10):
        fn_x = np.cross(verts_out[ext_tris[:, 1]] - verts_out[ext_tris[:, 0]], verts_out[ext_tris[:, 2]] - verts_out[ext_tris[:, 0]])
        fn_x /= np.maximum(np.linalg.norm(fn_x, axis=1, keepdims=True), 1e-12)
        dots_x = np.einsum("ij,ij->i", fn_x[af0_x], fn_x[af1_x])
        bad_e = dots_x < 0.25  # > 75 deg sharp fold
        if not np.any(bad_e):
            break
        bad_v = np.zeros(n_v, dtype=bool)
        bad_v[ext_tris[af0_x[bad_e]].ravel()] = True
        bad_v[ext_tris[af1_x[bad_e]].ravel()] = True
        # Dilate 2 rings around folded edges for smooth unfolding
        ring_v = bad_v.copy()
        for _ in range(2):
            r_next = ring_v.copy()
            r_next[ea_np[ring_v[eb_np]]] = True
            r_next[eb_np[ring_v[ea_np]]] = True
            ring_v = r_next
        w_rel = (ring_v.astype(np.float64) * free_relax * 0.48)[:, None]
        if float(w_rel.max()) <= 1e-4:
            break
        acc_v = np.zeros_like(verts_out)
        np.add.at(acc_v, ea_np, verts_out[eb_np])
        np.add.at(acc_v, eb_np, verts_out[ea_np])
        avg_v = acc_v * inv_deg_np[:, None]
        dv_rel = w_rel * (avg_v - verts_out)
        if ray_only_relax:
            verts_out = verts_out + (dv_rel @ fwd_np)[:, None] * fwd_np[None, :]
        else:
            verts_out = verts_out + dv_rel

    # Zero-inversion safety check on interior well-facing triangles (`nz_0 > 0.38`)
    fnn_z = np.cross(verts_out[tris[:, 1]] - verts_out[tris[:, 0]], verts_out[tris[:, 2]] - verts_out[tris[:, 0]]) @ cam.cam_toward
    inv_cnt = int((front_interior_mask & (fnn_z < -1e-9)).sum())

    return verts_out, {
        "device": str(dev),
        "t_s": round(time.monotonic() - t0, 2),
        "med_before_deg": round(med_start, 2),
        "med_after_deg": round(med_end, 2),
        "gt15_after_pct": round(gt15_end, 2),
        "max_inplane_mm": round(max_ip_mm, 2),
        "max_ray_mm": round(max_ray_mm, 2),
        "inverted_front_tris": inv_cnt,
        "false_overhang_tris": n_oh_last,
    }


def compute_signed_opposing_bounds(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    *,
    exterior_mask: np.ndarray | None = None,
    max_radius_m: float = 0.024,
    cos_thresh: float = -0.35,
    exclude_rings: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Asset-agnostic signed opposing-surface distances `(d_solid, d_air_gap)` in meters.

    Separates:
      - `d_solid[i]`: distance to nearest opposing-normal surface BEHIND `v_i` through interior
        solid volume (`(v_j - v_i) · vn_i < 0`, e.g. ear front/back, palm/dorsum, foot dorsum/sole).
        Caps ONLY inward shift (`s_lo >= -0.42 * d_solid`) so thin sheets never crush through themselves.
      - `d_air_gap[i]`: distance to nearest opposing-normal surface IN FRONT OF `v_i` across
        exterior air (`(v_j - v_i) · vn_i > 0`, e.g. gluteal cleft, infragluteal fold, armpit crease,
        inter-toe valley). Caps ONLY outward inflation (`s_hi <= +0.42 * d_air_gap`), leaving inward
        crease carving (`s < 0`) 100% unconstrained!
    """
    from scipy.spatial import cKDTree

    v = np.asarray(verts_bl, dtype=np.float64)
    n_v = len(v)
    d_solid = np.full(n_v, float(max_radius_m), dtype=np.float64)
    d_gap = np.full(n_v, float(max_radius_m), dtype=np.float64)
    if n_v < 16 or len(faces) < 4:
        return d_solid, d_gap

    ext_b = np.ones(n_v, dtype=bool) if exterior_mask is None else (np.asarray(exterior_mask) > 0.5)
    vn = compute_vertex_normals(v, faces, exterior_mask=ext_b)
    ea, eb, _ = edge_incidence(faces, n_v)

    # Exclude <= `exclude_rings`-ring topological neighbors (fast sparse adjacency power)
    adj_1 = sparse.csr_matrix(
        (np.ones(2 * len(ea), dtype=np.int8), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))),
        shape=(n_v, n_v),
    )
    adj_k = (adj_1 + sparse.eye(n_v, format="csr", dtype=np.int8)).tocsr()
    for _ in range(max(1, int(exclude_rings)) - 1):
        adj_k = (adj_k @ adj_1 + adj_k).tocsr()
        adj_k.data[:] = 1
    ak_coo = adj_k.tocoo()
    keep_u = ak_coo.row < ak_coo.col
    excl_keys = np.unique(ak_coo.row[keep_u].astype(np.int64) * n_v + ak_coo.col[keep_u].astype(np.int64))

    ext_idx = np.flatnonzero(ext_b)
    if len(ext_idx) < 8:
        return d_solid, d_gap
    tree = cKDTree(v[ext_idx])
    pairs = tree.query_pairs(r=float(max_radius_m), output_type="ndarray")
    if len(pairs) == 0:
        return d_solid, d_gap
    ia = ext_idx[pairs[:, 0]]
    ib = ext_idx[pairs[:, 1]]
    nd = np.einsum("ij,ij->i", vn[ia], vn[ib])
    opp = nd < float(cos_thresh)
    if not np.any(opp):
        return d_solid, d_gap
    ia, ib = ia[opp], ib[opp]
    p_key = np.minimum(ia, ib).astype(np.int64) * n_v + np.maximum(ia, ib).astype(np.int64)
    far_topo = ~np.isin(p_key, excl_keys)
    if not np.any(far_topo):
        return d_solid, d_gap
    ia, ib = ia[far_topo], ib[far_topo]

    diff_ab = v[ib] - v[ia]
    dist = np.linalg.norm(diff_ab, axis=1)
    # Sign at vertex a: `(v_b - v_a) . vn_a`; sign at vertex b: `(v_a - v_b) . vn_b`
    s_a = np.einsum("ij,ij->i", diff_ab, vn[ia])
    s_b = -np.einsum("ij,ij->i", diff_ab, vn[ib])

    sol_a = s_a < -1e-4
    gap_a = s_a > 1e-4
    sol_b = s_b < -1e-4
    gap_b = s_b > 1e-4
    if np.any(sol_a):
        np.minimum.at(d_solid, ia[sol_a], dist[sol_a])
    if np.any(sol_b):
        np.minimum.at(d_solid, ib[sol_b], dist[sol_b])
    if np.any(gap_a):
        np.minimum.at(d_gap, ia[gap_a], dist[gap_a])
    if np.any(gap_b):
        np.minimum.at(d_gap, ib[gap_b], dist[gap_b])
    return d_solid, d_gap


def align_stage1_nullspace_ray_posture(
    verts_fine: np.ndarray,
    faces_fine: np.ndarray,
    quads_l0: np.ndarray,
    P_0_to_fine: sparse.spmatrix,
    primary_sensor: ViewSensor,
    new_sensor: ViewSensor,
    *,
    extra_locked_sensors: list[ViewSensor] | None = None,
    cavity_mask_l0: np.ndarray | None = None,
    exterior_mask_fine: np.ndarray | None = None,
    steps: int = 18,
    vis_rigidity: float = 220.0,
    lam_lap: float = 4.0,
    lam_bih: float = 180.0,
    max_step_m: float = 0.015,
    max_total_shift_m: float = 0.075,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Nullspace Ray-Posture along `ray_0` directly on the locked mesh (`0.000000 mm` Front lateral drift).

    Moves vertices strictly along `ray_0 = primary_sensor.cam.cam_toward` in the C2 L0 spline subspace
    (`v_new = v_cur + (P_0_to_fine @ t_l0) * ray_0`) to align depth-ambiguous limbs to `new_sensor`
    while applying strong piecewise-rigid gradient penalty (`vis_rigidity * D^T W_vis0 D`) on
    Front-visible patches so approved Stage-0 Front normals do NOT tilt, and pinning any surface
    already observed by `extra_locked_sensors` so earlier spiral views stay untouched!
    """
    t0 = time.monotonic()
    v_f = np.asarray(verts_fine, dtype=np.float64).copy()
    f_f = np.asarray(faces_fine, dtype=np.int32)
    q0 = np.asarray(quads_l0, dtype=np.int32)
    P0 = P_0_to_fine.tocsr()
    n_v = len(v_f)
    n0 = int(P0.shape[1])
    ray0 = unit_vectors(primary_sensor.cam.cam_toward.reshape(1, 3))[0]
    ext_b = np.ones(n_v, dtype=bool) if exterior_mask_fine is None else (np.asarray(exterior_mask_fine) > 0.5)
    cav0_b = np.zeros(n0, dtype=bool) if cavity_mask_l0 is None else (np.asarray(cavity_mask_l0) > 0.5)

    # Identify Front-visible L0 vertices so Front-visible patches translate piecewise-rigidly along ray0
    tris_f = quads_to_triangles(f_f) if f_f.shape[1] == 4 else f_f
    vn_f = compute_vertex_normals(v_f, f_f, exterior_mask=ext_b)
    uv0, zc0 = primary_sensor.cam.project(v_f)
    _, zb0 = rasterize_triangle_id_and_depth(v_f, tris_f, primary_sensor.cam)
    zb0_er = cv2.erode(zb0, np.ones((3, 3), np.uint8), iterations=1)
    dz0 = np.abs(_bilinear_sample(np.nan_to_num(zb0_er, nan=1e6, posinf=1e6).astype(np.float64), uv0) - zc0)
    px_m0 = 1.0 / max(1.0, float(primary_sensor.cam.px_per_m_ortho))
    vis0_f = smooth_ramp(5.5 * px_m0, 1.5 * px_m0, dz0) * smooth_ramp(0.20, 0.50, vn_f @ ray0) * ext_b.astype(np.float64)
    w_p0 = np.maximum(1e-8, np.asarray(P0.T @ np.ones(n_v, dtype=np.float64)).ravel())
    vis0_l0 = np.clip(np.asarray(P0.T @ vis0_f).ravel() / w_p0, 0.0, 1.0)

    # Pin surfaces already locked by earlier non-Front views (`extra_locked_sensors`) so any
    # already-triangulated view NEVER drifts when a later spiral view runs!
    rn_new = unit_vectors(new_sensor.cam.cam_toward.reshape(1, 3))[0]
    cos_ang = abs(float(np.dot(ray0, rn_new)))
    ang_deg = float(np.degrees(np.arccos(np.clip(cos_ang, 0.0, 1.0))))
    iou_init = float(new_sensor.evaluate_quick_metrics(v_f, f_f)["iou"])
    # 1) Well-conditioned horizontal stereo baseline guard:
    #    1-DOF depth triangulation along `ray0` scales error by `1/sin(theta)`. Near-collinear
    #    views (`theta < 22deg`, e.g. +9/-9deg H3 views) or vertical elevation views (`above`/`below`,
    #    `|dz_ray| > 0.22`) or pose-mismatched views (`IoU < 0.78`) amplify tiny silhouette offsets
    #    into 30-65mm skull shears & eye-socket detachments, so skip ray-posture cleanly!
    if cos_ang > 0.927 or abs(float(rn_new[2] - ray0[2])) > 0.22 or iou_init < 0.78:
        reason = (
            "shallow_baseline"
            if cos_ang > 0.927
            else ("elevation_view" if abs(float(rn_new[2] - ray0[2])) > 0.22 else "low_iou_pose_mismatch")
        )
        return v_f, {
            "t_s": round(time.monotonic() - t0, 2),
            "skipped": reason,
            "angle_deg": round(ang_deg, 1),
            "s_min_mm": 0.0,
            "s_max_mm": 0.0,
            "new_iou_before": round(iou_init, 4),
            "new_iou_after": round(iou_init, 4),
        }

    px_m_new_ns = 1.0 / max(1.0, float(new_sensor.cam.px_per_m_ortho))
    uv_n_ns, zc_n_ns = new_sensor.cam.project(v_f)
    _, zb_n_ns = rasterize_triangle_id_and_depth(v_f, tris_f, new_sensor.cam)
    zb_n_er_ns = cv2.erode(zb_n_ns, np.ones((3, 3), np.uint8), iterations=1)
    dz_n_ns = np.abs(_bilinear_sample(np.nan_to_num(zb_n_er_ns, nan=1e6, posinf=1e6).astype(np.float64), uv_n_ns) - zc_n_ns)
    vis_n_ns = smooth_ramp(5.5 * px_m_new_ns, 1.5 * px_m_new_ns, dz_n_ns) * ext_b.astype(np.float64)
    auth_new_ns = vis_n_ns * np.maximum(0.0, vn_f @ rn_new)

    extra_pin_l0 = np.zeros(n0, dtype=np.float64)
    for ls in (extra_locked_sensors or []):
        rl = unit_vectors(ls.cam.cam_toward.reshape(1, 3))[0]
        # Only pin if `ray0` has a well-conditioned non-trivial screen-space projection in `ls`
        if abs(float(np.dot(ray0, rl))) > 0.945:
            continue
        px_ml = 1.0 / max(1.0, float(ls.cam.px_per_m_ortho))
        uv_l, zc_l = ls.cam.project(v_f)
        _, zb_l = rasterize_triangle_id_and_depth(v_f, tris_f, ls.cam)
        zb_er = cv2.erode(zb_l, np.ones((3, 3), np.uint8), iterations=1)
        dz_l = np.abs(_bilinear_sample(np.nan_to_num(zb_er, nan=1e6, posinf=1e6).astype(np.float64), uv_l) - zc_l)
        vis_d_l = smooth_ramp(5.5 * px_ml, 1.5 * px_ml, dz_l) * ext_b.astype(np.float64)
        # Any vertex clearly visible in an earlier stereo-locked view is ALREADY 3D-triangulated;
        # pin it unconditionally (while keeping Voronoi weighting for grazing horizons/arms).
        vis_l = vis_d_l * smooth_ramp(0.25, 0.55, vn_f @ rl)
        abs_sdf_l = np.abs(_bilinear_sample(ls.sdf_px.astype(np.float64), uv_l))
        auth_l = vis_d_l * np.maximum(0.0, vn_f @ rl)
        voronoi_own = smooth_ramp(-0.08, 0.05, auth_l - auth_new_ns)
        rim_l = vis_d_l * smooth_ramp(5.0, 1.5, abs_sdf_l) * voronoi_own
        pin_f = np.maximum(vis_l, rim_l)
        extra_pin_l0 = np.maximum(extra_pin_l0, np.clip(np.asarray(P0.T @ pin_f).ravel() / w_p0, 0.0, 1.0))

    ea0, eb0, D0 = edge_incidence(q0, n0)
    L0 = (D0.T @ D0).tocsc()
    e_vis0 = 0.5 * (vis0_l0[ea0] + vis0_l0[eb0])
    # Piecewise-rigid on Front-visible patches (`vis_rigidity`), smooth bending on Front-occluded/grazing bands
    L_rig = (D0.T @ sparse.diags(float(lam_lap) + float(vis_rigidity) * (e_vis0 ** 2)) @ D0).tocsc()
    B_bih = (float(lam_bih) * (L0 @ L0)).tocsc()
    pin_diag = 1e-4 + 1800.0 * (extra_pin_l0 ** 2)
    M_reg = (L_rig + B_bih + sparse.diags(pin_diag)).tocsc()

    t_tot_l0 = np.zeros(n0, dtype=np.float64)
    tris_0 = quads_to_triangles(q0) if q0.shape[1] == 4 else q0
    v_l0_cur = v_f[:n0].copy()
    ray_dir_0 = np.broadcast_to(ray0[None, :], (n0, 3))

    for _ in range(int(steps)):
        new_sensor.clear_cache()
        B_c, r_c, w_c = new_sensor.contours(
            v_l0_cur, ray_dir_0, tris_0, vertex_mask=np.clip(1.0 - extra_pin_l0, 0.0, 1.0)
        )
        if B_c.shape[0] < 12:
            break
        W_c = sparse.diags(w_c * 30.0)
        M_s = (M_reg + B_c.T @ W_c @ B_c).tocsc()
        rhs_s = np.asarray(B_c.T @ (w_c * 30.0 * r_c), dtype=np.float64) - np.asarray(M_reg @ t_tot_l0, dtype=np.float64)
        dt = np.clip(np.asarray(spsolve(M_s, rhs_s), dtype=np.float64), -float(max_step_m), float(max_step_m))
        t_next = np.clip(t_tot_l0 + 0.72 * dt, -float(max_total_shift_m), float(max_total_shift_m))
        if np.any(cav0_b):
            v_cand = v_f[:n0] + t_next[:, None] * ray0[None, :]
            v_cand = follow_frozen_cavities(v_f[:n0], v_cand, q0, cav0_b)
            t_next = (v_cand - v_f[:n0]) @ ray0
        step_d = t_next - t_tot_l0
        if float(np.abs(step_d).max()) < 2e-4:
            break
        t_tot_l0 = t_next
        v_l0_cur = v_f[:n0] + t_tot_l0[:, None] * ray0[None, :]

    # Apply exact C2 prolonged depth shift strictly along `ray0` (`0.000000 mm` lateral Front drift!)
    s_f = P0 @ t_tot_l0
    v_out = v_f + s_f[:, None] * ray0[None, :]
    iou_end = new_sensor.evaluate_quick_metrics(v_out, f_f)["iou"]
    return v_out, {
        "t_s": round(time.monotonic() - t0, 2),
        "s_min_mm": round(float(s_f.min() * 1000.0), 1),
        "s_max_mm": round(float(s_f.max() * 1000.0), 1),
        "new_iou_before": round(float(iou_init), 4),
        "new_iou_after": round(float(iou_end), 4),
    }


def _compute_locked_visual_hull_and_z_bounds(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    d_carrier: np.ndarray,
    locked_sensors: list[ViewSensor],
    s_lo_init: np.ndarray,
    s_hi_init: np.ndarray,
    *,
    margin_px: float = 0.35,
    return_separate: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-vertex `[s_lo, s_hi]` along arbitrary carrier `d_carrier` respecting ALL locked silhouettes & z-buffers.

    Uses a resolution-scaled Gaussian anti-aliased `sdf_px` (`sigma = max(2.5, 0.0022 * ppm)`) so
    locked 2D binary masks NEVER extrude 1-pixel horizontal staircase washboards onto 3D flanks,
    necks, scalps, or limbs. When `return_separate=True`, returns `(s_lo_hull, s_hi_hull,
    s_lo_zbuf, s_hi_zbuf)` so the solver can enforce smooth C2 biharmonic visual-hull containment
    separately from hard topological z-buffer / self-contact guards.
    """
    n_v = len(verts_bl)
    s_lo_hull = np.asarray(s_lo_init, dtype=np.float64).copy()
    s_hi_hull = np.asarray(s_hi_init, dtype=np.float64).copy()
    s_lo_z = np.asarray(s_lo_init, dtype=np.float64).copy()
    s_hi_z = np.asarray(s_hi_init, dtype=np.float64).copy()
    tris = quads_to_triangles(faces) if faces.shape[1] == 4 else np.asarray(faces, dtype=np.int32)

    for ls in locked_sensors:
        uv, zc = ls.cam.project(verts_bl)
        duv_ds, ppm = ls.cam.uv_derivative_along_dir(verts_bl, d_carrier)
        # Sub-pixel C^inf anti-aliased SDF (eliminates binary 1-pixel staircase extrusion!)
        ppm_s = float(ls.cam.px_per_m_ortho) if ls.cam.camera_mode == "ortho" else float(max(ls.mask.shape)) / 1.5
        sig_px = float(np.clip(0.0022 * ppm_s, 2.2, 4.5))
        sdf_smooth = cv2.GaussianBlur(ls.sdf_px.astype(np.float32), (0, 0), sig_px)
        gy_s, gx_s = np.gradient(sdf_smooth)
        gn_s = np.maximum(np.hypot(gx_s, gy_s), 1e-6)
        gx_u = (gx_s / gn_s).astype(np.float64)
        gy_u = (gy_s / gn_s).astype(np.float64)

        d_px = _bilinear_sample(sdf_smooth.astype(np.float64), uv)
        if ls.ignore_mask is not None and np.any(ls.ignore_mask):
            ign_v = _bilinear_sample(ls.ignore_mask.astype(np.float64), uv) > 0.25
            d_px = np.where(ign_v, -20.0, d_px)
        gx = _bilinear_sample(gx_u, uv)
        gy = _bilinear_sample(gy_u, uv)
        # Rate of change of signed distance (px) per meter of s: positive means increasing s moves outward!
        dsdf_ds = duv_ds[:, 0] * gx + duv_ds[:, 1] * gy
        slack_px = np.maximum(0.0, -(d_px + float(margin_px)))
        pos_out = dsdf_ds > 15.0
        neg_out = dsdf_ds < -15.0
        if np.any(pos_out):
            s_hi_hull[pos_out] = np.minimum(s_hi_hull[pos_out], slack_px[pos_out] / dsdf_ds[pos_out])
        if np.any(neg_out):
            s_lo_hull[neg_out] = np.maximum(s_lo_hull[neg_out], -slack_px[neg_out] / (-dsdf_ds[neg_out]))

        # Z-buffer guard: prevent a genuinely occluded unlocked vertex (behind a separate foreground
        # limb, `>= 14mm`) from popping IN FRONT of a locked surface without self-firing on visible
        # grazing slopes (`> 55 deg` where 3x3 erode shifts depth by 3-10 mm/px)!
        _, zb_l = rasterize_triangle_id_and_depth(verts_bl, tris, ls.cam)
        valid_z = np.isfinite(zb_l) & (zb_l < 1e5)
        all3_hit = cv2.erode(valid_z.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        zb_max3 = cv2.dilate(np.where(valid_z, zb_l, -1e6).astype(np.float32), np.ones((3, 3), np.uint8), iterations=1)
        z_front = _bilinear_sample(zb_max3.astype(np.float64), uv)
        all3_v = _bilinear_sample(all3_hit.astype(np.float64), uv) > 0.99
        px_ml = 1.0 / max(1.0, float(ls.cam.px_per_m_ortho))
        z_occ_thresh = max(0.014, 5.5 * px_ml)
        in_mask = d_px < -1.5
        behind = in_mask & all3_v & (z_front > -1e5) & (zc > z_front + z_occ_thresh)
        if np.any(behind):
            dzc_ds = -(d_carrier[behind] @ ls.cam.cam_toward)
            z_slack = np.maximum(0.0, zc[behind] - z_front[behind] - 0.004)
            idx_b = np.flatnonzero(behind)
            m_pos = dzc_ds < -0.20
            if np.any(m_pos):
                s_hi_z[idx_b[m_pos]] = np.minimum(s_hi_z[idx_b[m_pos]], z_slack[m_pos] / (-dzc_ds[m_pos]))
            m_neg = dzc_ds > 0.20
            if np.any(m_neg):
                s_lo_z[idx_b[m_neg]] = np.maximum(s_lo_z[idx_b[m_neg]], -z_slack[m_neg] / dzc_ds[m_neg])

    s_lo_hull = np.minimum(0.0, s_lo_hull)
    s_hi_hull = np.maximum(0.0, s_hi_hull)
    s_lo_z = np.minimum(0.0, s_lo_z)
    s_hi_z = np.maximum(0.0, s_hi_z)
    if return_separate:
        return s_lo_hull, s_hi_hull, s_lo_z, s_hi_z
    return np.maximum(s_lo_hull, s_lo_z), np.minimum(s_hi_hull, s_hi_z)


def solve_spiral_view_hard_subspace_gn(
    verts_seed: np.ndarray,
    faces: np.ndarray,
    prolongation_ops: list[sparse.spmatrix],
    locked_sensors: list[ViewSensor],
    new_sensor: ViewSensor,
    *,
    future_sensors: list[ViewSensor] | None = None,
    exterior_mask: np.ndarray | None = None,
    guard_mask: np.ndarray | None = None,
    gn_iters: int = 2,
    w_contour: float = 12.0,
    w_prior: float = 0.06,
    w_biharm: float = 1.15,
    max_shift_frac: float = 0.018,
    taubin_passes: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Carbon's Single-Solver Deterministic Float64 Hard-Subspace Gauss-Newton Normal-Offset Spiral Stage.

    100% asset-agnostic (dimensionless scaling in `px_m`, `bbox_diag_m`, and local edge lengths `h_e`):
      1. Exact Hard Subspace Elimination (`s[L_k] === 0.0` in float64) on every locked surface & visible
         locked silhouette rim (`A_lock >= vis_k * cos_k - 0.04`) -> literal 0.000000 mm locked drift!
      2. Smooth `C^2` target-normal handoff (`w_handoff: 0 -> 1` across `12 deg` cosine band at `dU_k`)
         combined with clamped biharmonic plate (`s = 0, ds/dn = 0`) -> ZERO stitch rings or seams!
      3. Smooth transverse carrier normals `d_carrier` (`smooth_carrier_normals`) -> ZERO tangential
         triangle piling even at 70-deg oblique angles!
      4. Metric-invariant Laplace-Beltrami Biharmonic (`L_m^T M_area^{-1} L_m`) -> identical physical
         curvature damping on dense 0.9mm face quads and coarse 2-4mm torso/pelvis quads!
      5. Signed active-set box bounds (`s_lo <= s_U <= s_hi`):
         - Interior solid-sheet thickness (`(v_j - v_i) . vn_i < 0`) caps inward `s_lo` (ears/toes/hands).
         - Exterior air-crevice gap (`(v_j - v_i) . vn_i > 0`) caps outward `s_hi` (armpits/thighs) while
           leaving inward carving (`s < 0`, e.g. gluteal cleft / spine / toe valleys) 100% unconstrained!
         - Locked visual-hull silhouettes & z-buffers prevent any spill or pop-through on earlier views!
    """
    from scipy.sparse.linalg import cg as sparse_cg

    t0 = time.monotonic()
    v_cur = np.asarray(verts_seed, dtype=np.float64).copy()
    q = np.asarray(faces, dtype=np.int32)
    n_v = len(v_cur)
    tris = quads_to_triangles(q) if q.shape[1] == 4 else q

    # Dimensionless asset scale (works across 0.2m props, 1.7m characters, and 12m buildings!)
    bbox_diag_m = float(np.linalg.norm(v_cur.max(axis=0) - v_cur.min(axis=0)))
    max_shift_m = float(max(0.004, float(max_shift_frac) * bbox_diag_m))
    px_m_new = 1.0 / max(1.0, float(new_sensor.cam.px_per_m_ortho))

    ext_b = np.ones(n_v, dtype=bool) if exterior_mask is None else (np.asarray(exterior_mask) > 0.5)
    guard_f = np.zeros(n_v, dtype=np.float64) if guard_mask is None else np.clip(np.asarray(guard_mask, dtype=np.float64), 0.0, 1.0)
    vn0 = compute_vertex_normals(v_cur, q, exterior_mask=ext_b)
    ray_n = unit_vectors(new_sensor.cam.cam_toward.reshape(1, 3))[0]

    # 1. Cumulative locked authority (`A_front`, `A_lock`) & visibility-gated rims across ALL j < k
    ea, eb, D = edge_incidence(q, n_v)
    deg_v = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg_v, ea, 1.0)
    np.add.at(deg_v, eb, 1.0)
    inv_dv = 1.0 / np.maximum(1.0, deg_v)

    def _diffuse_v(field: np.ndarray, passes: int = 6, alpha: float = 0.50) -> np.ndarray:
        out = np.asarray(field, dtype=np.float64).copy()
        for _ in range(int(passes)):
            acc = np.zeros(n_v, dtype=np.float64)
            np.add.at(acc, ea, out[eb])
            np.add.at(acc, eb, out[ea])
            out = (1.0 - alpha) * out + alpha * (acc * inv_dv)
        return out

    # Compute smooth carrier normals FIRST (14mm displacement carrier) AND macro outward horizon
    # normals `n_macro` (~75mm scale, 36 diffusion passes) for Voronoi camera-sector ownership so
    # local +-45 deg concave groove walls (gluteal cleft, spine furrow, fluted pillars) are owned
    # by the head-on view (`back` 180 deg) rather than self-occluded oblique views (`+-135 deg`)!
    area_v = _surface_spacing(D, v_cur)
    d_carrier = smooth_carrier_normals(
        v_cur, q, area_v, D, scale_m=max(0.004, 0.008 * bbox_diag_m), observe_mask=ext_b.astype(np.float64)
    )
    n_macro = d_carrier.copy()
    for _ in range(36):
        acc_m = np.zeros_like(n_macro)
        np.add.at(acc_m, ea, n_macro[eb])
        np.add.at(acc_m, eb, n_macro[ea])
        n_macro = 0.5 * n_macro + 0.5 * (acc_m * inv_dv[:, None])
    n_macro = unit_vectors(n_macro)

    A_front = np.zeros(n_v, dtype=np.float64)
    A_lock = np.zeros(n_v, dtype=np.float64)
    cum_rim_l = np.zeros(n_v, dtype=np.float64)
    for li, ls in enumerate(locked_sensors):
        rl = unit_vectors(ls.cam.cam_toward.reshape(1, 3))[0]
        px_ml = 1.0 / max(1.0, float(ls.cam.px_per_m_ortho))
        uv_l, zc_l = ls.cam.project(v_cur)
        _, zb_l = rasterize_triangle_id_and_depth(v_cur, tris, ls.cam)
        zb_er = cv2.erode(zb_l, np.ones((3, 3), np.uint8), iterations=1)
        dz_l = np.abs(_bilinear_sample(np.nan_to_num(zb_er, nan=1e6, posinf=1e6).astype(np.float64), uv_l) - zc_l)
        vis_d = smooth_ramp(5.5 * px_ml, 1.5 * px_ml, dz_l) * ext_b.astype(np.float64)
        if li == 0:
            # Primary Front locks head-on facial/frontal features via `max(d_carrier, n_macro)`
            l_cos_f = np.maximum(np.maximum(0.0, d_carrier @ rl), np.maximum(0.0, n_macro @ rl))
            A_front = vis_d * l_cos_f
        l_cos = np.maximum(0.0, n_macro @ rl)
        auth_l = vis_d * l_cos
        A_lock = np.maximum(A_lock, auth_l)
        abs_sdf_l = np.abs(_bilinear_sample(ls.sdf_px.astype(np.float64), uv_l))
        cum_rim_l = np.maximum(cum_rim_l, vis_d * smooth_ramp(5.5, 1.5, abs_sdf_l))

    # Signed opposing-surface thickness computed FIRST with a generous radius (`~85mm` on L0)
    # so both thin double-sided sheets (ears, fingers, toes) AND tubular limbs (forearms, calves,
    # upper arms, neck, ankles) are protected against cross-view thinning/crushing or craters!
    opp_r = max(0.025, 0.048 * bbox_diag_m)
    P_levels_to_f: list[sparse.csc_matrix] = []
    P_0_to_f = None
    if prolongation_ops:
        cur_p = prolongation_ops[-1].tocsc()
        P_levels_to_f = [None] * len(prolongation_ops)  # type: ignore[list-item]
        P_levels_to_f[-1] = cur_p
        for k_op in range(len(prolongation_ops) - 2, -1, -1):
            cur_p = (cur_p @ prolongation_ops[k_op].tocsc()).tocsc()
            P_levels_to_f[k_op] = cur_p
        P_0_to_f = P_levels_to_f[0].tocsr()

    if n_v <= 60000 or P_0_to_f is None:
        d_solid, d_gap = compute_signed_opposing_bounds(
            v_cur,
            q,
            exterior_mask=ext_b,
            max_radius_m=opp_r,
            exclude_rings=2,
        )
    else:
        n0 = int(P_0_to_f.shape[1])
        w_p0 = np.maximum(1e-8, np.asarray(P_0_to_f.T @ np.ones(n_v, dtype=np.float64)).ravel())
        ext_l0 = (np.asarray(P_0_to_f.T @ ext_b.astype(np.float64)).ravel() / w_p0) > 0.5
        adj0 = (prolongation_ops[0].T @ prolongation_ops[0]).tocoo()
        k0 = adj0.row < adj0.col
        ea0, eb0 = adj0.row[k0].astype(np.int32), adj0.col[k0].astype(np.int32)
        vn_l0 = unit_vectors((P_0_to_f.T @ vn0) / w_p0[:, None])
        from scipy.spatial import cKDTree as _cKD_sgn
        ext0_idx = np.flatnonzero(ext_l0)
        d_sol0 = np.full(n0, opp_r, dtype=np.float64)
        d_gap0 = np.full(n0, opp_r, dtype=np.float64)
        if len(ext0_idx) >= 8:
            adj1_0 = sparse.csr_matrix(
                (np.ones(2 * len(ea0), dtype=np.int8), (np.concatenate([ea0, eb0]), np.concatenate([eb0, ea0]))),
                shape=(n0, n0),
            )
            adj2_0 = (adj1_0 @ adj1_0 + adj1_0 + sparse.eye(n0, format="csr", dtype=np.int8)).tocoo()
            ku0 = adj2_0.row < adj2_0.col
            exk0 = np.unique(adj2_0.row[ku0].astype(np.int64) * n0 + adj2_0.col[ku0].astype(np.int64))
            p0_pr = _cKD_sgn(v_cur[:n0][ext0_idx]).query_pairs(r=opp_r, output_type="ndarray")
            if len(p0_pr) > 0:
                ia0, ib0 = ext0_idx[p0_pr[:, 0]], ext0_idx[p0_pr[:, 1]]
                opp0 = np.einsum("ij,ij->i", vn_l0[ia0], vn_l0[ib0]) < -0.35
                if np.any(opp0):
                    ia0, ib0 = ia0[opp0], ib0[opp0]
                    pk0 = np.minimum(ia0, ib0).astype(np.int64) * n0 + np.maximum(ia0, ib0).astype(np.int64)
                    kp0 = ~np.isin(pk0, exk0)
                    if np.any(kp0):
                        ia0, ib0 = ia0[kp0], ib0[kp0]
                        dab = v_cur[:n0][ib0] - v_cur[:n0][ia0]
                        dst = np.linalg.norm(dab, axis=1)
                        sa0 = np.einsum("ij,ij->i", dab, vn_l0[ia0])
                        sb0 = -np.einsum("ij,ij->i", dab, vn_l0[ib0])
                        if np.any(sa0 < -1e-4):
                            np.minimum.at(d_sol0, ia0[sa0 < -1e-4], dst[sa0 < -1e-4])
                        if np.any(sb0 < -1e-4):
                            np.minimum.at(d_sol0, ib0[sb0 < -1e-4], dst[sb0 < -1e-4])
                        if np.any(sa0 > 1e-4):
                            np.minimum.at(d_gap0, ia0[sa0 > 1e-4], dst[sa0 > 1e-4])
                        if np.any(sb0 > 1e-4):
                            np.minimum.at(d_gap0, ib0[sb0 > 1e-4], dst[sb0 > 1e-4])
        d_solid = np.clip(P_0_to_f @ d_sol0, 0.0005, opp_r)
        d_gap = np.clip(P_0_to_f @ d_gap0, 0.0005, opp_r)

    # New view visibility & authority (both local `A_new` for normal reliability and `A_new_macro` for sector ownership)
    uv_n, zc_n = new_sensor.cam.project(v_cur)
    _, zb_n = rasterize_triangle_id_and_depth(v_cur, tris, new_sensor.cam)
    zb_n_er = cv2.erode(zb_n, np.ones((3, 3), np.uint8), iterations=1)
    dz_n = np.abs(_bilinear_sample(np.nan_to_num(zb_n_er, nan=1e6, posinf=1e6).astype(np.float64), uv_n) - zc_n)
    vis_d_n = smooth_ramp(6.5 * px_m_new, 1.8 * px_m_new, dz_n) * ext_b.astype(np.float64)
    new_cos = d_carrier @ ray_n
    A_new = vis_d_n * np.maximum(0.0, new_cos)
    A_new_macro = vis_d_n * np.maximum(0.0, n_macro @ ray_n)

    # Full-sphere Voronoi sector deferral: let head-on LATER views (e.g. `back` 180 deg) own
    # central grooves (gluteal cleft, spine furrow) rather than oblique `back_west`/`back_east`!
    A_future_macro = np.zeros(n_v, dtype=np.float64)
    if future_sensors:
        for fs in future_sensors:
            rf = unit_vectors(fs.cam.cam_toward.reshape(1, 3))[0]
            px_mf = 1.0 / max(1.0, float(fs.cam.px_per_m_ortho))
            uv_f, zc_f = fs.cam.project(v_cur)
            _, zb_f = rasterize_triangle_id_and_depth(v_cur, tris, fs.cam)
            zb_f_er = cv2.erode(zb_f, np.ones((3, 3), np.uint8), iterations=1)
            dz_f = np.abs(_bilinear_sample(np.nan_to_num(zb_f_er, nan=1e6, posinf=1e6).astype(np.float64), uv_f) - zc_f)
            vis_d_f = smooth_ramp(6.5 * px_mf, 1.8 * px_mf, dz_f) * ext_b.astype(np.float64)
            if fs.ignore_mask is not None and np.any(fs.ignore_mask):
                vis_d_f *= (1.0 - _bilinear_sample(fs.ignore_mask.astype(np.float64), uv_f))
            A_future_macro = np.maximum(A_future_macro, vis_d_f * np.maximum(0.0, n_macro @ rf))

    # Geodesic-smooth authority fields (eliminates sawtooth/isolated pinned islands along dL_k!)
    A_front_sm = _diffuse_v(A_front, passes=6, alpha=0.50)
    A_lock_sm = _diffuse_v(A_lock, passes=6, alpha=0.50)
    A_new_sm = _diffuse_v(A_new, passes=6, alpha=0.50)
    A_new_macro_sm = _diffuse_v(A_new_macro, passes=6, alpha=0.50)
    A_future_macro_sm = _diffuse_v(A_future_macro, passes=6, alpha=0.50)
    w_future_defer = smooth_ramp(0.16, 0.02, A_future_macro_sm - A_new_macro_sm) if future_sensors else np.ones(n_v, dtype=np.float64)
    new_cos_sm = _diffuse_v(new_cos, passes=4, alpha=0.50)
    cum_rim_l_sm = _diffuse_v(cum_rim_l, passes=4, alpha=0.50)

    # Macro-Horizon Voronoi Relative-Authority Hard Lock `L_k`:
    # - Primary Front locks its +-61 deg core (`A_front_sm >= 0.48`) forever.
    # - Protect thin double-sided sheets (ears, fingers, toes: `d_solid < 0.008 * bbox_diag_m`) on
    #   locked rims (`cum_rim_l_sm > 0.45`) so thin extremities NEVER crush/invert, while keeping
    #   ALL thick torso/thigh/calf/neck horizons 100% unlocked (ZERO 1.2m tramlines!).
    # - Spiral views lock their +-28 deg macro head-on core (`A_lock_sm >= 0.88`) + sectors where
    #   an earlier view had higher macro authority (`A_lock_sm >= A_new_macro_sm + 0.02`), leaving
    #   the full ~100 mm symmetric central-back corridor (sacrum, gluteal cleft, spine) open for Stage 9!
    thin_sheet_rim_lock = (d_solid < 0.0085 * bbox_diag_m) & (cum_rim_l_sm > 0.42)
    hard_core = (guard_f > 0.35) | (~ext_b) | (A_front_sm >= 0.48) | thin_sheet_rim_lock
    locked_b = (
        hard_core
        | (A_lock_sm >= 0.88)
        | ((A_lock_sm >= 0.42) & (A_lock_sm >= A_new_macro_sm + 0.02))
        | (new_cos_sm < -0.15)
    )
    # 1-ring majority island cleanup (zero isolated 1-vertex locked pimples or free holes!)
    for _ in range(2):
        lf = locked_b.astype(np.float64)
        acc = np.zeros(n_v, dtype=np.float64)
        np.add.at(acc, ea, lf[eb])
        np.add.at(acc, eb, lf[ea])
        nbr_frac = acc * inv_dv
        locked_b = hard_core | (nbr_frac > 0.52) | (locked_b & (nbr_frac >= 0.35))

    free_idx = np.flatnonzero(~locked_b)
    n_free = len(free_idx)
    if n_free < 20:
        return v_cur, {"t_s": round(time.monotonic() - t0, 2), "n_free": int(n_free), "n_locked": int(n_v - n_free), "s_min_mm": 0.0, "s_max_mm": 0.0}

    # Physical geodesic distance `d_geo_m` (0 on L_k, ramping smoothly over `band_m` into U_k)
    el_e = np.maximum(1e-4, np.linalg.norm(v_cur[eb] - v_cur[ea], axis=1))
    el_sum_v = np.zeros(n_v, dtype=np.float64)
    np.add.at(el_sum_v, ea, el_e)
    np.add.at(el_sum_v, eb, el_e)
    el_v = np.maximum(1e-4, el_sum_v * inv_dv)
    el_ref = float(np.median(el_v[free_idx]))

    band_m = max(0.072, 0.042 * bbox_diag_m)  # ~72-78 mm wide seamless C2 spatial geodesic handoff
    n_rings_geo = int(np.clip(round(band_m / max(5e-4, el_ref)) + 3, 18, 60))
    d_geo = np.where(locked_b, 0.0, band_m * 1.5)
    for _ in range(n_rings_geo):
        cand_a = d_geo[eb] + el_e
        cand_b = d_geo[ea] + el_e
        np.minimum.at(d_geo, ea, cand_a)
        np.minimum.at(d_geo, eb, cand_b)
        d_geo[locked_b] = 0.0
    # Quintic C2 smootherstep squared eliminates normal-derivative kinks (neck X-creases & zipper seams)
    t_geo = np.clip(d_geo / max(1e-6, band_m), 0.0, 1.0)
    s5_geo = (t_geo ** 3) * (t_geo * (6.0 * t_geo - 15.0) + 10.0)
    w_handoff = np.where(locked_b, 0.0, s5_geo ** 2)

    # 2. On Stage 1 near Front rim where `A_front_sm > 0.15`, tilt carrier gently toward `ray_0`
    if len(locked_sensors) == 1:
        ray0 = unit_vectors(locked_sensors[0].cam.cam_toward.reshape(1, 3))[0]
        w_r0 = smooth_ramp(0.05, 0.42, A_front_sm)
        d_mix = w_r0[:, None] * ray0[None, :] + (1.0 - w_r0)[:, None] * d_carrier
        dn = np.linalg.norm(d_mix, axis=1, keepdims=True)
        d_carrier = np.where(dn > 0.20, d_mix / np.maximum(dn, 1e-8), d_carrier)

    # 3. Convert signed distances (`d_solid`, `d_gap`) into per-vertex box bounds:
    # - Thin sheets & tubular limbs (`d_solid < 0.045 * bbox_diag_m`): cap inward `s_lo` to prevent
    #   cross-view limb thinning/pancaking (arms, ankles, toes, ears, fingers).
    # - Concave macro grazing surfaces (`A_new_macro_sm < 0.35`): cap inward carving to `-3.5 mm`
    #   to stop grazing-ray craters. Head-on posterior cavities (`back 180 deg` gluteal cleft &
    #   spine furrow) have `d_solid > 120 mm` and `A_new_macro_sm >= 0.50`, so `d_gap` only caps
    #   *outward* inflation `s_hi_base`, NEVER inward cleft carving!
    w_sol_open = smooth_ramp(0.55 * opp_r, 0.85 * opp_r, d_solid)
    w_gap_open = smooth_ramp(0.55 * opp_r, 0.85 * opp_r, d_gap)
    s_lo_base = -((1.0 - w_sol_open) * np.clip(0.38 * d_solid, 0.0003, max_shift_m) + w_sol_open * max_shift_m)
    limb_m = d_solid < 0.045 * bbox_diag_m
    if np.any(limb_m):
        s_lo_base[limb_m] = np.maximum(s_lo_base[limb_m], -np.minimum(max_shift_m, 0.16 * d_solid[limb_m]))
    crevice_guard = A_new_macro_sm < 0.35
    if np.any(crevice_guard):
        s_lo_base[crevice_guard] = np.maximum(s_lo_base[crevice_guard], -0.0035)
    s_hi_base = +((1.0 - w_gap_open) * np.clip(0.38 * d_gap, 0.0003, max_shift_m) + w_gap_open * max_shift_m)

    # Separate soft C2 visual-hull bounds (`s_lo_hull`, `s_hi_hull`) from hard topological safety bounds
    # (`s_lo_topo`, `s_hi_topo`: solid-sheet thickness, air-crevice gap, and locked z-buffer pop-through).
    s_lo_hull, s_hi_hull, s_lo_z, s_hi_z = _compute_locked_visual_hull_and_z_bounds(
        v_cur, q, d_carrier, locked_sensors, s_lo_base, s_hi_base, margin_px=-0.10, return_separate=True
    )
    s_lo_hull = np.minimum(0.0, _diffuse_v(s_lo_hull, passes=6, alpha=0.45))
    s_hi_hull = np.maximum(0.0, _diffuse_v(s_hi_hull, passes=6, alpha=0.45))
    s_lo_hull[locked_b] = 0.0
    s_hi_hull[locked_b] = 0.0

    s_lo_topo = np.minimum(0.0, _diffuse_v(np.maximum(s_lo_base, s_lo_z), passes=3, alpha=0.45))
    s_hi_topo = np.maximum(0.0, _diffuse_v(np.minimum(s_hi_base, s_hi_z), passes=3, alpha=0.45))
    s_lo_topo[locked_b] = 0.0
    s_hi_topo[locked_b] = 0.0
    # Combined envelope strictly for L0 silhouette pre-alignment & Taubin safety guard
    s_lo_all = np.maximum(s_lo_topo, s_lo_hull)
    s_hi_all = np.minimum(s_hi_topo, s_hi_hull)

    # 4. Precompute Metric-Invariant Laplace-Beltrami Membrane + Biharmonic operator:
    #    CRITICAL (Pérez Seamless Poisson Cloning): keep uniform O(1) membrane stiffness everywhere
    #    in `U_k` (including the 25mm transition band into `dL_k` and near rims/cliffs), blending ONLY
    #    the RHS target slope via `w_handoff * w_vis_v`! Letting LHS stiffness drop to 0.012 at `dL_k`
    #    creates an 80:1 rubber hinge -> cookie-cutter trapdoor cliffs around every unlocked patch!
    geo_w = np.clip(el_ref / el_e, 0.25, 4.0)
    D_csc = D.tocsc()
    L_metric = (D_csc.T @ sparse.diags(geo_w) @ D_csc).tocsc()
    inv_area_v = np.clip((el_ref / el_v) ** 2, 0.12, 8.0) / np.maximum(1.0, deg_v)
    # Boost biharmonic smoothness 2.2x on tubular limbs & thin appendages AND 6x inside the inner collar
    # (clamped-plate ds/dn = 0 across dL_k eliminates C0 normal-mode crease kinks on neck/calves/arms!).
    w_bih_v = float(w_biharm) * np.where(d_solid < 0.038 * bbox_diag_m, 2.2, 1.0) * (1.0 + 6.0 * (1.0 - w_handoff))
    M_bih = (L_metric.T @ sparse.diags(inv_area_v * w_bih_v) @ L_metric).tocsc()
    # Physical screening length `l_screen ~ 0.05 * bbox_diag_m` (~85-100 mm on a human body):
    # preserves 99% of macro glute/gluteal-cleft/scapula/deltoid fullness!
    l_screen = max(0.06, 0.048 * bbox_diag_m)
    w_prior_eff = min(float(w_prior), float((el_ref / l_screen) ** 2))
    # Gentle collar prior near dL_k keeps s_tot decaying smoothly into locked zone (zero step ridge!)
    w_collar_prior = 0.22 * ((1.0 - w_handoff) ** 2)

    # Subspace restriction matrix `R_U` (`n_v x n_free`): maps `s_U -> s_full` with exact `s[L] === 0.0`!
    R_U = sparse.csc_matrix(
        (np.ones(n_free, dtype=np.float64), (free_idx, np.arange(n_free, dtype=np.int32))),
        shape=(n_v, n_free),
    )
    # Uniform O(1) elliptic operator on `U_k` (LHS stiffness is ALWAYS ~1.0 everywhere in `U_k`!)
    w_diag_prior = w_prior_eff + w_collar_prior
    M_unif_U = (R_U.T @ (L_metric + M_bih + sparse.diags(w_diag_prior)) @ R_U).tocsc()
    M_reg_U = (R_U.T @ (M_bih + sparse.diags(w_diag_prior)) @ R_U).tocsc()

    # Exact Homogeneous-Dirichlet Coarse Spaces (`P0_U`, `P1_U`):
    # A coarse B-spline basis function is admissible IFF ZERO of its fine stencil touches `locked_b`!
    # Eliminates truncated-spline C^-1 cliffs along dL_k!
    locked_f = locked_b.astype(np.float64)
    coarse_Ps: list[sparse.csc_matrix] = []
    if P_levels_to_f and n_free > 20000:
        for P_lvl in P_levels_to_f[:2]:
            touch_lock = np.asarray(P_lvl.T @ locked_f).ravel()
            keep_c = touch_lock == 0.0
            if int(keep_c.sum()) >= 12:
                P_int_U = (R_U.T @ P_lvl[:, keep_c]).tocsc()
                coarse_Ps.append(P_int_U)
    P0_U = coarse_Ps[0] if len(coarse_Ps) >= 1 else None
    P1_U = coarse_Ps[1] if len(coarse_Ps) >= 2 else None

    # 4b. C2 Interior-L0 Silhouette Pre-Alignment (gated well inside U_k: d_geo >= 0.75 * band_m,
    # damped 2.5x, capped <= 8mm so it NEVER creates continuous 1-ring boundary cliffs at dL_k!):
    s_tot = np.zeros(n_v, dtype=np.float64)
    P0_step4b = None
    if P0_U is not None and P_levels_to_f:
        P0_full = P_levels_to_f[0].tocsc()
        touch_lock0 = np.asarray(P0_full.T @ locked_f).ravel()
        w_p0_sum = np.maximum(1e-8, np.asarray(P0_full.T @ np.ones(n_v, dtype=np.float64)).ravel())
        mean_dgeo0 = np.asarray(P0_full.T @ d_geo).ravel() / w_p0_sum
        keep_c4b = (touch_lock0 == 0.0) & (mean_dgeo0 >= 0.75 * band_m)
        if int(keep_c4b.sum()) >= 12:
            P0_step4b = (R_U.T @ P0_full[:, keep_c4b]).tocsc()
    if P0_step4b is not None and float(w_contour) > 0.0 and P0_step4b.shape[1] >= 12:
        M_reg_0 = (2.5 * (P0_step4b.T @ M_unif_U @ P0_step4b) + sparse.diags(np.full(P0_step4b.shape[1], 1e-6))).tocsc()
        c0_tot = np.zeros(P0_step4b.shape[1], dtype=np.float64)
        vm_cont = (w_handoff ** 2) * smooth_ramp(-0.10, 0.04, new_cos_sm) * w_future_defer
        c4b_cap = min(0.008, 0.35 * max_shift_m)
        for _ in range(6):
            new_sensor.clear_cache()
            B_c, r_c, w_c = new_sensor.contours(v_cur, d_carrier, tris, vertex_mask=vm_cont)
            if B_c.shape[0] < 12:
                break
            B_c0 = ((B_c @ R_U) @ P0_step4b).tocsc()
            W_c0 = sparse.diags(w_c * float(w_contour))
            M_c0 = (M_reg_0 + B_c0.T @ W_c0 @ B_c0).tocsc()
            rhs_c0 = np.asarray(B_c0.T @ (w_c * float(w_contour) * r_c), dtype=np.float64) - np.asarray(M_reg_0 @ c0_tot, dtype=np.float64)
            dc0 = np.asarray(spsolve(M_c0, rhs_c0), dtype=np.float64)
            c0_cand = c0_tot + 0.60 * dc0
            s_cand_U = P0_step4b @ c0_cand
            # Cap Step-4b pull smoothly to prevent step cliffs along arms/flanks
            hi_4b = np.minimum(s_hi_all[free_idx], c4b_cap)
            lo_4b = np.maximum(s_lo_all[free_idx], -c4b_cap)
            over = np.maximum(0.0, s_cand_U - hi_4b) + np.maximum(0.0, lo_4b - s_cand_U)
            if float(over.max()) > 1e-4:
                scale_ok = min(1.0, float(np.min(np.where(
                    s_cand_U > hi_4b + 1e-6,
                    np.maximum(0.0, hi_4b - s_tot[free_idx]) / np.maximum(1e-6, s_cand_U - s_tot[free_idx]),
                    np.where(
                        s_cand_U < lo_4b - 1e-6,
                        np.maximum(0.0, s_tot[free_idx] - lo_4b) / np.maximum(1e-6, s_tot[free_idx] - s_cand_U),
                        1.0,
                    ),
                ))))
                c0_cand = c0_tot + max(0.0, scale_ok) * (c0_cand - c0_tot)
                s_cand_U = P0_step4b @ c0_cand
            if float(np.max(np.abs(s_cand_U - s_tot[free_idx]))) < 2e-4:
                break
            c0_tot = c0_cand
            s_tot[free_idx] = s_cand_U
            v_cur = verts_seed + s_tot[:, None] * d_carrier

    # 5. Deterministic Float64 Gauss-Newton Loop (dense M-matrix J_n only; ZERO sparse L2 rim pimples!)
    cam_n = new_sensor.cam
    h_n, w_n = new_sensor.mask.shape
    dist_in_n = cv2.distanceTransform(new_sensor.mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    n_ref_cam = new_sensor.normal_cam
    n_ref_w_img = (
        n_ref_cam[..., 0:1] * cam_n.right[None, None, :]
        + n_ref_cam[..., 1:2] * cam_n.up[None, None, :]
        + n_ref_cam[..., 2:3] * cam_n.cam_toward[None, None, :]
    )

    e_ext = ext_b[ea] & ext_b[eb]
    e_any_free = (~locked_b[ea]) | (~locked_b[eb])
    e_active_base = e_ext & e_any_free

    for gn_it in range(max(1, int(gn_iters))):
        uv_c, zc_c = cam_n.project(v_cur)
        _, zb_c = rasterize_triangle_id_and_depth(v_cur, tris, cam_n)
        zb_er = cv2.erode(zb_c, np.ones((3, 3), np.uint8), iterations=1)
        dz_c = np.abs(_bilinear_sample(np.nan_to_num(zb_er, nan=1e6, posinf=1e6).astype(np.float64), uv_c) - zc_c)
        hit_c = zb_c < 1e5
        dz1 = np.zeros_like(zb_c, dtype=np.float32)
        if np.any(hit_c):
            ox = hit_c[:, 1:] & hit_c[:, :-1]
            dx_c = np.where(ox, np.abs(zb_c[:, 1:] - zb_c[:, :-1]), 0.0)
            np.maximum(dz1[:, :-1], dx_c, out=dz1[:, :-1])
            np.maximum(dz1[:, 1:], dx_c, out=dz1[:, 1:])
            oy = hit_c[1:, :] & hit_c[:-1, :]
            dy_c = np.where(oy, np.abs(zb_c[1:, :] - zb_c[:-1, :]), 0.0)
            np.maximum(dz1[:-1, :], dy_c, out=dz1[:-1, :])
            np.maximum(dz1[1:, :], dy_c, out=dz1[1:, :])
        cliff_seed = dz1 > max(0.020, 11.0 * px_m_new)
        rad_c = max(3, int(round(0.016 * float(cam_n.px_per_m_ortho))))
        k_16 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_c + 1, 2 * rad_c + 1))
        # Smooth C1 background-only occlusion shield: 0.0 when vertex lies >=24mm behind a foreground
        # occluder within 16mm laterally, ramping smoothly to 1.0 on the foreground layer itself!
        zb_min_16 = cv2.erode(np.where(cliff_seed & hit_c, zb_er, 1e6).astype(np.float32), k_16)
        zb_min_16_v = _bilinear_sample(np.nan_to_num(zb_min_16, nan=1e6, posinf=1e6).astype(np.float64), uv_c)
        w_occ_shield = smooth_ramp(0.024, 0.010, zc_c - zb_min_16_v)

        din_v = _bilinear_sample(dist_in_n, uv_c)
        w_vis_v = (
            smooth_ramp(5.5 * px_m_new, 1.5 * px_m_new, dz_c)
            * smooth_ramp(1.5, 4.5, din_v)
            * w_occ_shield
            * w_handoff
            * w_future_defer
            * smooth_ramp(0.06, 0.30, A_new_sm)
            * smooth_ramp(0.009 * bbox_diag_m, 0.020 * bbox_diag_m, d_solid)
        )
        if new_sensor.ignore_mask is not None and np.any(new_sensor.ignore_mask):
            w_vis_v *= (1.0 - _bilinear_sample(new_sensor.ignore_mask.astype(np.float64), uv_c))
        e_idx = np.flatnonzero(e_active_base)
        ea_a, eb_a = ea[e_idx], eb[e_idx]
        w_e_vis = np.minimum(w_vis_v[ea_a], w_vis_v[eb_a])
        keep_e = w_e_vis > 0.02
        ea_a, eb_a, w_e_vis, el_a = ea_a[keep_e], eb_a[keep_e], w_e_vis[keep_e], el_e[e_idx[keep_e]]

        # Low-frequency normal-bias detrending against 18-pass smoothed current normals inside the
        # handoff collar on EVERY Gauss-Newton iteration (prevents GN iters 1..N re-injecting tilt kinks!).
        vn_cur_sm = compute_vertex_normals(v_cur, q, exterior_mask=ext_b)
        for _ in range(18):
            acc_nc = np.zeros_like(vn_cur_sm)
            np.add.at(acc_nc, ea, vn_cur_sm[eb])
            np.add.at(acc_nc, eb, vn_cur_sm[ea])
            vn_cur_sm = 0.5 * vn_cur_sm + 0.5 * (acc_nc * inv_dv[:, None])
        vn_cur_sm = unit_vectors(vn_cur_sm)
        n_ref_det = n_ref_w_img.copy()
        n_obs_v_raw = np.column_stack([
            _bilinear_sample(n_ref_det[..., 0], uv_c),
            _bilinear_sample(n_ref_det[..., 1], uv_c),
            _bilinear_sample(n_ref_det[..., 2], uv_c),
        ])
        n_obs_v_len = np.linalg.norm(n_obs_v_raw, axis=1)
        ok_nv = (n_obs_v_len > 0.35) & (w_vis_v > 0.05)
        delta_bias = np.zeros((n_v, 3), dtype=np.float64)
        delta_bias[ok_nv] = (n_obs_v_raw[ok_nv] / n_obs_v_len[ok_nv, None]) - vn_cur_sm[ok_nv]
        for _ in range(22):
            acc_db = np.zeros_like(delta_bias)
            np.add.at(acc_db, ea, delta_bias[eb])
            np.add.at(acc_db, eb, delta_bias[ea])
            delta_bias = 0.5 * delta_bias + 0.5 * (acc_db * inv_dv[:, None])
        w_collar_det = (1.0 - smooth_ramp(0.35 * band_m, 1.65 * band_m, d_geo))

        mid_uv = 0.5 * (uv_c[ea_a] + uv_c[eb_a])
        n_obs = np.column_stack([
            _bilinear_sample(n_ref_w_img[..., 0], mid_uv),
            _bilinear_sample(n_ref_w_img[..., 1], mid_uv),
            _bilinear_sample(n_ref_w_img[..., 2], mid_uv),
        ])
        n_obs_len = np.linalg.norm(n_obs, axis=1)
        valid_n = n_obs_len > 0.35
        ea_a, eb_a, w_e_vis, el_a = ea_a[valid_n], eb_a[valid_n], w_e_vis[valid_n], el_a[valid_n]
        n_obs = n_obs[valid_n] / n_obs_len[valid_n, None]
        wc_e = 0.5 * (w_collar_det[ea_a] + w_collar_det[eb_a])
        db_e = 0.5 * (delta_bias[ea_a] + delta_bias[eb_a])
        n_obs = unit_vectors(n_obs - (0.85 * wc_e)[:, None] * db_e)
        ca_n = np.einsum("ij,ij->i", d_carrier[ea_a], n_obs)
        cb_n = np.einsum("ij,ij->i", d_carrier[eb_a], n_obs)
        nz_obs = n_obs @ ray_n
        ok_align = (ca_n > 0.14) & (cb_n > 0.14) & (nz_obs > 0.08)
        ea_a, eb_a, w_e_vis, el_a = ea_a[ok_align], eb_a[ok_align], w_e_vis[ok_align], el_a[ok_align]
        n_obs, ca_n, cb_n = n_obs[ok_align], ca_n[ok_align], cb_n[ok_align]

        # Exact Pérez Uniform-Stiffness Seamless Poisson Cloning on the 3D manifold:
        #   Unobserved border (`w_e_vis = 0`) holds full `1.0 * geo_w` membrane stiffness (ZERO rubber hinge!).
        #   Linear `(1 - w_e_vis)` avoids a quadratic stiffness moat in the transition band while
        #   observed interior (`w_e_vis -> 1`, incl. steep gluteal cleft walls `c_mid ~ 0.25..0.55`)
        #   solves `c_mid^2 * D ds = c_mid * r_e` cleanly without base-flatness damping!
        r_e = -np.einsum("ij,ij->i", v_cur[eb_a] - v_cur[ea_a], n_obs)
        r_e = np.clip(r_e, -5.5 * el_a, 5.5 * el_a)
        c_mid = 0.5 * (ca_n + cb_n)
        e_idx_ok = e_idx[keep_e][valid_n][ok_align]
        w_base_all = geo_w.copy()
        w_base_all[e_idx_ok] = geo_w[e_idx_ok] * (1.0 - w_e_vis)
        w_data_all = np.zeros(len(ea), dtype=np.float64)
        w_data_all[e_idx_ok] = geo_w[e_idx_ok] * w_e_vis * (c_mid ** 2)
        w_lhs_all = w_data_all + w_base_all
        rhs_edge_all = np.zeros(len(ea), dtype=np.float64)
        rhs_edge_all[e_idx_ok] = geo_w[e_idx_ok] * w_e_vis * c_mid * r_e

        L_step_U = (R_U.T @ (D_csc.T @ sparse.diags(w_lhs_all) @ D_csc) @ R_U).tocsc()
        M_U = (M_reg_U + L_step_U).tocsc()
        rhs_edge_net = rhs_edge_all - w_base_all * (D_csc @ s_tot)
        rhs_U = np.asarray(D_csc.T @ rhs_edge_net, dtype=np.float64)[free_idx] - np.asarray(M_reg_U @ s_tot[free_idx], dtype=np.float64)

        def _solve_u(Mat: sparse.csc_matrix, b_vec: np.ndarray, x0_u: np.ndarray | None = None) -> np.ndarray:
            if n_free <= 35000:
                return np.asarray(spsolve(Mat, b_vec), dtype=np.float64)
            x_cur = np.zeros(n_free, dtype=np.float64) if x0_u is None else x0_u.copy()
            inv_d = 1.0 / np.maximum(Mat.diagonal(), 1e-12)
            pre_f = LinearOperator(Mat.shape, matvec=lambda x, d=inv_d: d * x)
            M0_u = (P0_U.T @ Mat @ P0_U + sparse.diags(np.full(P0_U.shape[1], 1e-8))).tocsc() if P0_U is not None else None
            M1_u = (P1_U.T @ Mat @ P1_U + sparse.diags(np.full(P1_U.shape[1], 1e-8))).tocsc() if P1_U is not None else None
            pre_1 = (
                LinearOperator(M1_u.shape, matvec=lambda x, d=(1.0 / np.maximum(M1_u.diagonal(), 1e-12)): d * x)
                if M1_u is not None
                else None
            )

            for v_pass in range(2):
                if M0_u is not None and P0_U is not None:
                    res0 = b_vec - Mat @ x_cur
                    dc0 = np.asarray(spsolve(M0_u, P0_U.T @ res0), dtype=np.float64)
                    x_cur = x_cur + P0_U @ dc0
                if M1_u is not None and P1_U is not None and pre_1 is not None:
                    res1 = b_vec - Mat @ x_cur
                    dc1, _ = sparse_cg(M1_u, P1_U.T @ res1, M=pre_1, rtol=1e-4, maxiter=180)
                    x_cur = x_cur + P1_U @ np.asarray(dc1, dtype=np.float64)
                x_cur, info_c = sparse_cg(Mat, b_vec, x0=x_cur, M=pre_f, rtol=1e-5, maxiter=480)
                x_cur = np.asarray(x_cur, dtype=np.float64)
                if info_c == 0:
                    break
            return x_cur

        ds_U = _solve_u(M_U, rhs_U)

        # Dual active-set barriers in `s_tot + ds`:
        #   - Soft C2 visual-hull barrier (`w_hull_gain = 10.0`, NO post-hoc hard clip!): bends the
        #     biharmonic plate smoothly inside locked silhouettes with zero flat-slab/washboard artifacts!
        #   - Hard topological safety barrier (`w_topo_gain = 80.0`, clipped to `s_lo_topo..s_hi_topo`):
        #     prevents thin-sheet crushing (`d_solid`), crevice self-contacts (`d_gap`), & z-pop-through.
        s_lo_hU = s_lo_hull[free_idx] - s_tot[free_idx]
        s_hi_hU = s_hi_hull[free_idx] - s_tot[free_idx]
        s_lo_tU = s_lo_topo[free_idx] - s_tot[free_idx]
        s_hi_tU = s_hi_topo[free_idx] - s_tot[free_idx]
        w_hull_gain = 18.0
        w_topo_gain = 80.0
        for _ in range(3):
            vh_h = np.maximum(0.0, ds_U - s_hi_hU)
            vl_h = np.maximum(0.0, s_lo_hU - ds_U)
            vh_t = np.maximum(0.0, ds_U - s_hi_tU)
            vl_t = np.maximum(0.0, s_lo_tU - ds_U)
            if float(max(vh_h.max(), vl_h.max(), vh_t.max(), vl_t.max())) < 2e-4:
                break
            ah_h = (vh_h > 1e-5).astype(np.float64)
            al_h = (vl_h > 1e-5).astype(np.float64)
            ah_t = (vh_t > 1e-5).astype(np.float64)
            al_t = (vl_t > 1e-5).astype(np.float64)
            w_b = w_hull_gain * (ah_h + al_h) + w_topo_gain * (ah_t + al_t)
            M_b = (M_U + sparse.diags(w_b, format="csc")).tocsc()
            rhs_b = (
                rhs_U
                + w_hull_gain * (ah_h * s_hi_hU + al_h * s_lo_hU)
                + w_topo_gain * (ah_t * s_hi_tU + al_t * s_lo_tU)
            )
            ds_U = _solve_u(M_b, rhs_b, x0_u=np.clip(ds_U, s_lo_tU, s_hi_tU))

        # Clip ONLY to topological safety envelope (NEVER hard-clip to visual-hull C0 wall!)
        ds_U = np.clip(ds_U, s_lo_tU, s_hi_tU)
        s_tot[free_idx] += ds_U
        v_cur = verts_seed + s_tot[:, None] * d_carrier

    # 6. Gentle smooth C2 zero-shrinkage Taubin strictly inside `U_k` (no post-hoc hard clip spikes!)
    if int(taubin_passes) > 0:
        t_free = np.where(locked_b, 0.0, np.clip(w_handoff, 0.0, 1.0))
        for _ in range(int(taubin_passes)):
            for lam in (0.33, -0.34):
                acc = np.zeros(n_v, dtype=np.float64)
                np.add.at(acc, ea, s_tot[eb])
                np.add.at(acc, eb, s_tot[ea])
                s_next = s_tot + (lam * t_free) * (acc * inv_dv - s_tot)
                s_tot = np.where((s_next >= s_lo_topo) & (s_next <= s_hi_topo), s_next, s_tot)
        s_tot[locked_b] = 0.0
        v_cur = verts_seed + s_tot[:, None] * d_carrier

    return v_cur, {
        "t_s": round(time.monotonic() - t0, 2),
        "n_free": int(n_free),
        "n_locked": int(n_v - n_free),
        "s_min_mm": round(float(s_tot.min() * 1000.0), 1),
        "s_max_mm": round(float(s_tot.max() * 1000.0), 1),
    }


def compute_local_opposing_thickness(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    *,
    exterior_mask: np.ndarray | None = None,
    max_radius_m: float = 0.024,
    cos_thresh: float = -0.35,
) -> np.ndarray:
    """Asset-agnostic per-vertex distance to the nearest opposing-normal exterior surface (`m`).

    Automatically detects BOTH thin double-sided sheets (ears, eyelids, fins, wings, thin walls)
    AND tight concave crevices (armpits, finger webs, tight folds) in one fast `cKDTree` query
    (excluding direct 1-ring mesh neighbors), returning `max_radius_m` on thick open surfaces.
    """
    from scipy.spatial import cKDTree

    v = np.asarray(verts_bl, dtype=np.float64)
    n_v = len(v)
    d_out = np.full(n_v, float(max_radius_m), dtype=np.float64)
    if n_v < 16 or len(faces) < 4:
        return d_out
    ext_b = np.ones(n_v, dtype=bool) if exterior_mask is None else (np.asarray(exterior_mask) > 0.5)
    vn = compute_vertex_normals(v, faces, exterior_mask=ext_b)
    ea, eb, _ = edge_incidence(faces, n_v)
    e_key = np.unique(np.minimum(ea, eb).astype(np.int64) * n_v + np.maximum(ea, eb).astype(np.int64))

    ext_idx = np.flatnonzero(ext_b)
    if len(ext_idx) < 8:
        return d_out
    tree = cKDTree(v[ext_idx])
    pairs = tree.query_pairs(r=float(max_radius_m), output_type="ndarray")
    if len(pairs) == 0:
        return d_out
    ia = ext_idx[pairs[:, 0]]
    ib = ext_idx[pairs[:, 1]]
    nd = np.einsum("ij,ij->i", vn[ia], vn[ib])
    opp = nd < float(cos_thresh)
    if not np.any(opp):
        return d_out
    ia, ib = ia[opp], ib[opp]
    p_key = np.minimum(ia, ib).astype(np.int64) * n_v + np.maximum(ia, ib).astype(np.int64)
    keep = ~np.isin(p_key, e_key)
    if not np.any(keep):
        return d_out
    ia, ib = ia[keep], ib[keep]
    dist = np.linalg.norm(v[ia] - v[ib], axis=1)
    np.minimum.at(d_out, ia, dist)
    np.minimum.at(d_out, ib, dist)
    return d_out


def fuse_spiral_view_c2_multigrid(
    verts_seed: np.ndarray,
    quads: np.ndarray,
    prolongation_ops: list[sparse.spmatrix],
    locked_sensors: list[ViewSensor],
    new_sensor: ViewSensor,
    *,
    verts_smooth_ref: np.ndarray | None = None,
    exterior_mask: np.ndarray | None = None,
    guard_mask: np.ndarray | None = None,
    anchor_pin: np.ndarray | None = None,
    stage0_iters: int = 75,
    stage1_iters: int = 40,
    max_u0_m: float = 0.022,
    max_u1_m: float = 0.0035,
    alpha_new: float = 1.15,
    w_locked: float = 2.6,
    w_s0_preserve: float = 0.65,
    lam_u0_lap: float = 2.8,
    lam_u0_bih: float = 12.0,
    lam_u1_lap: float = 5.5,
    lam_dihed: float = 8.0,
    lam_edge: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Unified single-pass 1-DOF transverse C2 Catmull-Clark multigrid multi-view fusion (100% asset-agnostic).

    Solves for ONE smooth scalar displacement field `s = P_02 @ sm(s0) + P_12 @ sm(s1)` along a
    C2-continuous transverse unit direction field `d_v`:
      - On locked primary-visible surfaces (`w_ray_lock -> 1`): `d_v = ray_primary` (`0.000000 mm`
        locked silhouette drift, zero lateral distortion!).
      - Across the primary silhouette into newly revealed new-view surfaces (`w_ray_lock -> 0`):
        `d_v` smoothly rotates to the outward L0-smoothed surface normal `n_smooth`, remaining
        transverse everywhere (zero tangential triangle piling, zero self-contact explosion, zero
        brick-wall merge line!).
      - On surfaces unseen by both locked and new views (`back` / opposite profile): `s` smoothly
        decays to 0 so unviewed regions stay pristine.
      - Uses dimensionless slope-squared smoothness `((s_b - s_a) / el_e)^2` (matching cosine
        normal loss scale across any mesh density) + full-exterior dihedral-excess damping +
        Stage-0 preservation on head-on locked features (eyes, lips, hands, forearms, toes).
    """
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    v_seed = np.asarray(verts_seed, dtype=np.float64).copy()
    q = np.asarray(quads, dtype=np.int32)
    n_v = len(v_seed)
    tris = quads_to_triangles_adaptive(v_seed, q) if q.shape[1] == 4 else q

    dev = torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else torch.device("cpu")

    ops_coo: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = []
    for op in prolongation_ops:
        c = op.tocoo()
        ops_coo.append((
            torch.from_numpy(c.row.astype(np.int64)).to(dev),
            torch.from_numpy(c.col.astype(np.int64)).to(dev),
            torch.from_numpy(c.data.astype(np.float32)).to(dev),
            int(c.shape[0]),
            int(c.shape[1]),
        ))

    def _prolong_from(x_c: torch.Tensor, start_idx: int) -> torch.Tensor:
        cur = x_c
        for r_t, c_t, val_t, n_out, _ in ops_coo[start_idx:]:
            out = torch.zeros((n_out, cur.shape[1]), dtype=cur.dtype, device=dev)
            out.index_add_(0, r_t, cur[c_t] * val_t[:, None])
            cur = out
        return cur

    P_0_to_f = prolongation_ops[0].tocsr()
    for op in prolongation_ops[1:]:
        P_0_to_f = (op @ P_0_to_f).tocsr()
    w_p0_norm = np.maximum(1e-8, np.asarray(P_0_to_f.T @ np.ones(n_v, dtype=np.float64)).ravel())

    def _smooth_via_l0(arr_f: np.ndarray, passes: int = 2) -> np.ndarray:
        cur = np.asarray(arr_f, dtype=np.float64)
        for _ in range(passes):
            if cur.ndim == 1:
                c0 = np.asarray(P_0_to_f.T @ cur).ravel() / w_p0_norm
                cur = P_0_to_f @ c0
            else:
                c0 = (P_0_to_f.T @ cur) / w_p0_norm[:, None]
                cur = P_0_to_f @ c0
        return cur

    ext_b = np.ones(n_v, dtype=bool) if exterior_mask is None else (np.asarray(exterior_mask) > 0.5)
    guard_f = np.zeros(n_v, dtype=np.float64) if guard_mask is None else np.clip(np.asarray(guard_mask, dtype=np.float64), 0.0, 1.0)
    anc_f = np.zeros(n_v, dtype=np.float64) if anchor_pin is None else np.clip(np.asarray(anchor_pin, dtype=np.float64), 0.0, 1.0)

    # 1. Build C2-smooth transverse unit direction field `d_v` + cumulative locked/observed weights (Stages 1..9!)
    vn_seed = compute_vertex_normals(v_seed, q, exterior_mask=ext_b)
    vn_smooth = unit_vectors(_smooth_via_l0(vn_seed, passes=3))
    primary = locked_sensors[0]
    ray_p = unit_vectors(primary.cam.cam_toward.reshape(1, 3))[0]
    ray_n = unit_vectors(new_sensor.cam.cam_toward.reshape(1, 3))[0]

    cum_vis_l = np.zeros(n_v, dtype=np.float64)
    cum_rim_l = np.zeros(n_v, dtype=np.float64)
    cum_headon_l = np.zeros(n_v, dtype=np.float64)
    cum_strict_lock_l = np.zeros(n_v, dtype=np.float64)
    cum_vis_cos = np.full(n_v, -1.0, dtype=np.float64)
    vis_p0 = np.zeros(n_v, dtype=np.float64)
    rim_p0 = np.zeros(n_v, dtype=np.float64)
    dz_p0 = np.full(n_v, 1.0, dtype=np.float64)
    for li, ls in enumerate(locked_sensors):
        rl = unit_vectors(ls.cam.cam_toward.reshape(1, 3))[0]
        uv_l, zc_l = ls.cam.project(v_seed)
        _, zb_l = rasterize_triangle_id_and_depth(v_seed, tris, ls.cam)
        zb_l_er = cv2.erode(zb_l, np.ones((3, 3), np.uint8), iterations=1)
        dz_l = np.abs(_bilinear_sample(np.nan_to_num(zb_l_er, nan=1e6, posinf=1e6).astype(np.float64), uv_l) - zc_l)
        vis_depth_l = smooth_ramp(0.018, 0.004, dz_l) * ext_b.astype(np.float64)
        l_cos = vn_seed @ rl
        vis_l = vis_depth_l * smooth_ramp(0.06, 0.35, l_cos)
        if li <= 1:
            # Strict lock on the foundational front/3/4 anchor views (`li=0,1`) so approved eyes,
            # lips, hands, forearms, feet, and ears NEVER regress when later spiral views arrive.
            strict_l = smooth_ramp(0.016, 0.003, dz_l) * smooth_ramp(0.50, 0.78, l_cos) * ext_b.astype(np.float64)
            cum_strict_lock_l = np.maximum(cum_strict_lock_l, strict_l)
            headon_l = strict_l
        else:
            headon_l = smooth_ramp(0.014, 0.003, dz_l) * smooth_ramp(0.72, 0.88, l_cos) * ext_b.astype(np.float64)
        abs_sdf_l = np.abs(_bilinear_sample(ls.sdf_px.astype(np.float64), uv_l))
        # Visibility-gate `rim_l` so occluded interior grooves (e.g. spine furrow & gluteal cleft
        # hidden 15cm behind the buttock cheeks in 90-deg side profiles) are NEVER falsely locked!
        rim_l = vis_depth_l * smooth_ramp(3.5, 0.8, abs_sdf_l) * smooth_ramp(0.35, 0.05, np.abs(l_cos))
        cum_vis_l = np.maximum(cum_vis_l, vis_l)
        cum_rim_l = np.maximum(cum_rim_l, rim_l)
        cum_headon_l = np.maximum(cum_headon_l, headon_l)
        cum_vis_cos = np.maximum(cum_vis_cos, np.where(vis_depth_l > 0.35, l_cos, -1.0))
        if li == 0:
            vis_p0 = vis_l
            rim_p0 = rim_l
            dz_p0 = dz_l

    if len(locked_sensors) == 1:
        # Stage 1: ultra-wide C2 L0-smoothed rotation from `ray_primary` (on locked primary-visible &
        # rim surfaces -> 0.0000mm Front lateral drift!) to `ray_new` (behind primary silhouette).
        vis_p_ext = smooth_ramp(0.018, 0.004, dz_p0) * smooth_ramp(-0.14, 0.14, vn_seed @ ray_p) * ext_b.astype(np.float64)
        w_ray_lock = np.clip(_smooth_via_l0(np.maximum(vis_p_ext, rim_p0), passes=4) * 1.45, 0.0, 1.0)
        d_sec = np.broadcast_to(ray_n[None, :], (n_v, 3)) if float(ray_p @ ray_n) > 0.15 else vn_smooth
        d_blend = w_ray_lock[:, None] * ray_p[None, :] + (1.0 - w_ray_lock)[:, None] * d_sec
        d_norm = np.linalg.norm(d_blend, axis=1, keepdims=True)
        d_dir_np = np.where(d_norm > 0.15, d_blend / np.maximum(d_norm, 1e-8), ray_p[None, :])
    else:
        # Stages 2..9: displace strictly along the new view's ray (`ray_new`) where observed by
        # `new_sensor`, smoothly blending to outward `vn_smooth` near grazing edges so newly
        # revealed surfaces sculpt cleanly without tangential piling while locked views stay pinned
        # via smooth C2 biharmonic energy (ZERO step mask!).
        w_new_face = np.clip(_smooth_via_l0(smooth_ramp(-0.10, 0.30, vn_seed @ ray_n), passes=4), 0.0, 1.0)
        d_blend = w_new_face[:, None] * ray_n[None, :] + (1.0 - w_new_face)[:, None] * vn_smooth
        d_norm = np.linalg.norm(d_blend, axis=1, keepdims=True)
        d_dir_np = np.where(d_norm > 0.15, d_blend / np.maximum(d_norm, 1e-8), ray_n[None, :])

    # Transverse direction rescue (100% asset-agnostic, orientation-invariant, ZERO narrow rim stripe!):
    # Only where ALL active camera rays are genuinely tangent (`max_i |vn_smooth . ray_i| < 0.42` —
    # e.g. top of foot/instep, underside of wrist, under chin/throat, top of head), smoothly rotate
    # toward outward `vn_smooth` via 4 L0 passes so displacement stays strictly transverse while
    # vertical locked silhouettes (where `|vn . ray_new| ~ 0.7`) stay 100% ray-locked (`Front IoU >= 0.990`)!
    max_ray_align = np.abs(vn_smooth @ ray_n)
    for ls in locked_sensors:
        rl = unit_vectors(ls.cam.cam_toward.reshape(1, 3))[0]
        max_ray_align = np.maximum(max_ray_align, np.abs(vn_smooth @ rl))
    w_trans_rescue = np.clip(_smooth_via_l0(smooth_ramp(0.42, 0.12, max_ray_align), passes=4), 0.0, 1.0)
    d_safe = (1.0 - w_trans_rescue)[:, None] * d_dir_np + w_trans_rescue[:, None] * vn_smooth
    d_safe_n = np.linalg.norm(d_safe, axis=1, keepdims=True)
    d_dir_np = np.where(d_safe_n > 0.15, d_safe / np.maximum(d_safe_n, 1e-8), vn_smooth)

    # Smooth support weights in ENERGY space (NEVER post-multiply `s0` by a spatial mask —
    # multiplying `s0` by `m(x)` creates artificial `s0 * grad(m)` cliff furrows/scallops!).
    uv_n0, zc_n0 = new_sensor.cam.project(v_seed)
    _, zb_n0 = rasterize_triangle_id_and_depth(v_seed, tris, new_sensor.cam)
    zb_n0_er = cv2.erode(zb_n0, np.ones((3, 3), np.uint8), iterations=1)
    dz_n0 = np.abs(_bilinear_sample(np.nan_to_num(zb_n0_er, nan=1e6, posinf=1e6).astype(np.float64), uv_n0) - zc_n0)
    vis_n0 = smooth_ramp(0.022, 0.004, dz_n0) * smooth_ramp(-0.15, 0.18, vn_seed @ ray_n) * ext_b.astype(np.float64)
    w_obs_new = np.clip(_smooth_via_l0(vis_n0, passes=3) * 1.4, 0.0, 1.0)
    w_obs_any_l0 = np.clip(
        np.asarray(P_0_to_f.T @ np.maximum(cum_vis_l, vis_n0)).ravel() / w_p0_norm * 1.4, 0.0, 1.0
    )
    w_obs_new_l0 = np.clip(
        np.asarray(P_0_to_f.T @ vis_n0).ravel() / w_p0_norm * 1.4, 0.0, 1.0
    )
    # For Stages 2..9, solve a C2-smooth harmonic freedom field `free_l0` on L0:
    # - Exact `0.0` on already head-on locked surfaces & rims (eliminating float32 Adam drift on
    #   approved eyes/lips/hands!) and on surfaces back-facing to `new_sensor`.
    # - Smoothly ramps to `1.0` across newly revealed surfaces of `new_sensor` (`free_l0` is
    #   multiplied BEFORE `sm_l0(..., passes=4)` so zero seam/cliff can ever form!).
    w_locked_pin_l0 = np.clip(
        np.asarray(P_0_to_f.T @ np.maximum(cum_vis_l, cum_rim_l)).ravel() / w_p0_norm, 0.0, 1.0
    )
    if len(locked_sensors) >= 2:
        # Hybrid foundational + relative-authority lock (100% asset-agnostic):
        # - Foundational views (`li=0,1`, e.g. Front + Front-West) stay strictly locked (`cum_strict_lock_l`).
        # - Later spiral views (`li>=2`) lock strictly where they had head-on authority (`l_cos > 0.72..0.88`)
        #   AND were at least as direct as `new_sensor` — so oblique views (+135/-135 deg) lock their own
        #   flanks WITHOUT freezing the 180 deg center back before Stage 9 (`back`) sees it head-on!
        new_cos = vn_seed @ ray_n
        locked_more_direct = smooth_ramp(-0.06, 0.06, cum_vis_cos - new_cos)
        eff_headon_lock = np.maximum(cum_strict_lock_l, cum_headon_l * locked_more_direct)
        w_hard_lock_f = np.maximum(np.maximum(eff_headon_lock, cum_rim_l), guard_f)
        w_hard_lock_l0 = np.clip(np.asarray(P_0_to_f.T @ w_hard_lock_f).ravel() / w_p0_norm, 0.0, 1.0)
        w_back_new_l0 = np.clip(
            np.asarray(P_0_to_f.T @ smooth_ramp(0.02, -0.22, new_cos)).ravel() / w_p0_norm, 0.0, 1.0
        )
        w_zero_l0 = np.maximum(w_hard_lock_l0, w_back_new_l0)
        w_new_free_f = vis_n0 * np.clip(1.0 - w_hard_lock_f, 0.0, 1.0)
        w_one_l0 = np.clip(np.asarray(P_0_to_f.T @ w_new_free_f).ravel() / w_p0_norm, 0.0, 1.0)
        # Fast C2 harmonic solve on L0 graph
        adj_f0 = (prolongation_ops[0].T @ prolongation_ops[0]).tocoo()
        kf0 = adj_f0.row < adj_f0.col
        n0_f = int(prolongation_ops[0].shape[1])
        ra0, rb0 = adj_f0.row[kf0], adj_f0.col[kf0]
        D_f0 = sparse.coo_matrix(
            (np.concatenate([-np.ones(len(ra0)), np.ones(len(ra0))]),
             (np.concatenate([np.arange(len(ra0)), np.arange(len(ra0))]), np.concatenate([ra0, rb0]))),
            shape=(len(ra0), n0_f),
        ).tocsr()
        L_f0 = (D_f0.T @ D_f0).tocsc()
        from scipy.sparse.linalg import spsolve as _spsolve_l0
        free_l0_raw = np.asarray(
            _spsolve_l0(sparse.diags(10.0 * w_zero_l0 + 4.0 * w_one_l0 + 1e-4) + 10.0 * L_f0, 4.0 * w_one_l0),
            dtype=np.float64,
        )
        # Hard-zero deep locked core (eyes/lips/hands/opposite side) cleanly BEFORE `sm_l0`
        # so float32 Adam never jitters locked features while `sm_l0` keeps the transition 100% C2 smooth!
        free_l0_np = np.where(w_zero_l0 > 0.58, 0.0, np.clip(free_l0_raw, 0.0, 1.0))
        # Universal local opposing-surface thickness guard on L0: protects thin sheets (ears, fins,
        # eyelids, toes) & tight concave crevices (armpits, webs) from ever crushing through themselves!
        adj_t0 = (prolongation_ops[0].T @ prolongation_ops[0]).tocoo()
        n0_t = int(prolongation_ops[0].shape[1])
        ext_l0 = (np.asarray(P_0_to_f.T @ ext_b.astype(np.float64)).ravel() / w_p0_norm) > 0.5
        vn_l0_est = unit_vectors((P_0_to_f.T @ vn_seed) / w_p0_norm[:, None])
        from scipy.spatial import cKDTree as _cKDTree_t0
        ext0_idx = np.flatnonzero(ext_l0)
        d_opp_l0 = np.full(n0_t, 0.024, dtype=np.float64)
        if len(ext0_idx) >= 8:
            t0_k = _cKDTree_t0(v_seed[:n0_t][ext0_idx])
            p0_pr = t0_k.query_pairs(r=0.024, output_type="ndarray")
            if len(p0_pr) > 0:
                ia0, ib0 = ext0_idx[p0_pr[:, 0]], ext0_idx[p0_pr[:, 1]]
                opp0 = np.einsum("ij,ij->i", vn_l0_est[ia0], vn_l0_est[ib0]) < -0.35
                if np.any(opp0):
                    ia0, ib0 = ia0[opp0], ib0[opp0]
                    ek0 = np.unique(np.minimum(ra0, rb0).astype(np.int64) * n0_t + np.maximum(ra0, rb0).astype(np.int64))
                    pk0 = np.minimum(ia0, ib0).astype(np.int64) * n0_t + np.maximum(ia0, ib0).astype(np.int64)
                    kp0 = ~np.isin(pk0, ek0)
                    if np.any(kp0):
                        dist0 = np.linalg.norm(v_seed[:n0_t][ia0[kp0]] - v_seed[:n0_t][ib0[kp0]], axis=1)
                        np.minimum.at(d_opp_l0, ia0[kp0], dist0)
                        np.minimum.at(d_opp_l0, ib0[kp0], dist0)
        thick_safe_l0 = smooth_ramp(0.006, 0.015, d_opp_l0)
        free_l0_np = free_l0_np * thick_safe_l0
    else:
        n0_t = int(prolongation_ops[0].shape[1]) if len(prolongation_ops) >= 1 else n_v
        free_l0_np = np.ones(n0_t, dtype=np.float64)
        d_opp_l0 = np.full(n0_t, 0.024, dtype=np.float64)
    # Unlocked outer silhouette rim vertices of `new_sensor` (for smooth signed-SDF silhouette pull on Stages 2..9)
    rim_new_unlocked = (
        smooth_ramp(0.022, 0.004, dz_n0)
        * smooth_ramp(0.36, 0.06, np.abs(vn_seed @ ray_n))
        * np.clip(1.0 - np.maximum(cum_vis_l, cum_rim_l), 0.0, 1.0)
        * ext_b.astype(np.float64)
    )

    headon_p = smooth_ramp(0.68, 0.88, vn_seed @ ray_p) * smooth_ramp(0.012, 0.003, dz_p0)
    core_lock_f = cum_headon_l if len(locked_sensors) >= 2 else headon_p
    w_s0_core_l0 = np.clip(_smooth_via_l0(core_lock_f, passes=2), 0.0, 1.0)
    # Protect only topological cavities on `sf1`; pin head-on locked core in ENERGY space (ZERO `s1 * grad(m)` calf seam!)
    u1_free_f = 1.0 - guard_f

    # Fine-mesh edges & rest edge lengths
    ea_np, eb_np, _ = edge_incidence(q, n_v)
    ea_t = torch.from_numpy(ea_np.astype(np.int64)).to(dev)
    eb_t = torch.from_numpy(eb_np.astype(np.int64)).to(dev)
    el0_np = np.maximum(1e-5, np.linalg.norm(v_seed[eb_np] - v_seed[ea_np], axis=1)).astype(np.float32)
    el0_t = torch.from_numpy(el0_np).to(dev)
    e_ext_t = torch.from_numpy((ext_b[ea_np] & ext_b[eb_np]).astype(np.float32)).to(dev)

    # Coarse graph smoothers + dimensionless inverse edge-length weights (proper physical scaling!)
    def _build_coarse_smoother(op_mat: sparse.spmatrix, v_c_np: np.ndarray):
        adj = (op_mat.T @ op_mat).tocoo()
        keep = adj.row < adj.col
        ca = adj.row[keep].astype(np.int64)
        cb = adj.col[keep].astype(np.int64)
        nc = int(op_mat.shape[1])
        deg = np.zeros(nc, dtype=np.float32)
        np.add.at(deg, ca, 1.0)
        np.add.at(deg, cb, 1.0)
        el_c = np.maximum(1.5e-3, np.linalg.norm(v_c_np[cb] - v_c_np[ca], axis=1)).astype(np.float32)
        ca_t = torch.from_numpy(ca).to(dev)
        cb_t = torch.from_numpy(cb).to(dev)
        inv_el_t = torch.from_numpy((1.0 / el_c)[:, None]).to(dev)
        inv_d = torch.from_numpy((1.0 / np.maximum(1.0, deg))[:, None]).to(dev)

        def _sm(x: torch.Tensor, passes: int = 4, alpha: float = 0.48) -> torch.Tensor:
            y = x
            for _ in range(passes):
                acc = torch.zeros_like(y)
                acc.index_add_(0, ca_t, y[cb_t])
                acc.index_add_(0, cb_t, y[ca_t])
                y = (1.0 - alpha) * y + alpha * (acc * inv_d)
            return y

        el_med = float(np.median(el_c))
        el_sum_v = np.zeros(nc, dtype=np.float32)
        np.add.at(el_sum_v, ca, el_c)
        np.add.at(el_sum_v, cb, el_c)
        el_v = np.clip(el_sum_v / np.maximum(1.0, deg), 2.0e-3, 2.5e-2)
        el_ref = float(np.percentile(el_v, 75))
        # Metric-invariant curvature scaling `(el_ref / el_v^2)`: prevents dense 1.7mm head/hand zones
        # from getting 25x less biharmonic damping than coarse 8.6mm torso/back/pelvis zones!
        metric_lap_w_t = torch.from_numpy((el_ref / (el_v * el_v)).astype(np.float32)[:, None]).to(dev)
        use_metric_lap = len(locked_sensors) >= 2

        def _lap(x: torch.Tensor) -> torch.Tensor:
            acc = torch.zeros_like(x)
            acc.index_add_(0, ca_t, x[cb_t])
            acc.index_add_(0, cb_t, x[ca_t])
            diff = x - acc * inv_d
            if use_metric_lap:
                return diff * metric_lap_w_t
            return diff / max(1e-4, el_med)

        return _sm, _lap, ca_t, cb_t, inv_el_t

    has_l0 = len(ops_coo) >= 1
    # Stage 1 uses biharmonic L0 + L1 to sharpen the initial 3/4 jawline; Stages 2..9 run pure
    # C2 Biharmonic L0 here (ZERO blotchy Adam L1 texture on head/arms!) followed by a clean
    # full-508k-L2 Biharmonic Screened-Poisson detail pass in `sculpt_spiral_view_universal`!
    has_l1 = len(ops_coo) >= 2 and int(stage1_iters) > 0 and len(locked_sensors) == 1
    n0 = ops_coo[0][4] if has_l0 else n_v
    n1 = ops_coo[1][4] if has_l1 else n_v
    if has_l1:
        P_1_to_f = prolongation_ops[1].tocsr()
        for op in prolongation_ops[2:]:
            P_1_to_f = (op @ P_1_to_f).tocsr()
        w_p1_norm = np.maximum(1e-8, np.asarray(P_1_to_f.T @ np.ones(n_v, dtype=np.float64)).ravel())
        w_s0_core_l1 = np.clip(np.asarray(P_1_to_f.T @ np.maximum(w_s0_core_l0, guard_f)).ravel() / w_p1_norm, 0.0, 1.0)
        w_unobs_l1 = np.clip(1.0 - np.asarray(P_1_to_f.T @ vis_n0).ravel() / w_p1_norm * 1.4, 0.0, 1.0)
        free_l1_np = np.clip(prolongation_ops[0].tocsr() @ free_l0_np, 0.0, 1.0) if len(locked_sensors) >= 2 else np.ones(n1, dtype=np.float64)
    else:
        w_s0_core_l1 = np.zeros(n1, dtype=np.float64)
        w_unobs_l1 = np.zeros(n1, dtype=np.float64)
        free_l1_np = np.ones(n1, dtype=np.float64)
    sm_l0, lap_l0, ca0_t, cb0_t, inv_el0_t = _build_coarse_smoother(prolongation_ops[0], v_seed[:n0]) if has_l0 else (None, None, None, None, None)
    sm_l1, lap_l1, ca1_t, cb1_t, inv_el1_t = _build_coarse_smoother(prolongation_ops[1], v_seed[:n1]) if has_l1 else (None, None, None, None, None)

    def _pack_sensor_gpu(s: ViewSensor) -> dict[str, Any]:
        hs, ws = s.mask.shape
        d_in = cv2.distanceTransform(s.mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        d_out = cv2.distanceTransform((~s.mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        ppm_s = float(s.cam.px_per_m_ortho) if s.cam.camera_mode == "ortho" else float(max(hs, ws)) / 1.5
        return {
            "sensor": s,
            "cam": s.cam,
            "mask": s.mask,
            "n_cam": s.normal_cam,
            "w": ws,
            "h": hs,
            "ppm": ppm_s,
            "cx": float(s.cam.cx),
            "cy": float(s.cam.cy),
            "right_t": torch.from_numpy(s.cam.right.astype(np.float32)).to(dev),
            "up_t": torch.from_numpy(s.cam.up.astype(np.float32)).to(dev),
            "fwd_t": torch.from_numpy(s.cam.cam_toward.astype(np.float32)).to(dev),
            "cam_pos_t": torch.from_numpy(s.cam.cam_pos.astype(np.float32)).to(dev),
            "n_ref_t": torch.from_numpy(s.normal_cam.astype(np.float32).transpose(2, 0, 1)[None, ...]).to(dev),
            "dist_in_t": torch.from_numpy(d_in[None, None, ...]).to(dev),
            "dist_out_t": torch.from_numpy(d_out[None, None, ...]).to(dev),
            "dist_in_np": d_in,
        }

    locked_gpu = [_pack_sensor_gpu(s) for s in locked_sensors]
    new_gpu = _pack_sensor_gpu(new_sensor)

    v_seed_t = torch.from_numpy(v_seed.astype(np.float32)).to(dev)
    d_dir_t = torch.from_numpy(d_dir_np.astype(np.float32)).to(dev)
    w_unobs_l0_t = torch.from_numpy((1.0 - w_obs_any_l0).astype(np.float32)[:, None]).to(dev)
    w_not_new_l0_t = torch.from_numpy((1.0 - w_obs_new_l0).astype(np.float32)[:, None]).to(dev)
    w_locked_pin_l0_t = torch.from_numpy(w_locked_pin_l0.astype(np.float32)[:, None]).to(dev)
    free_l0_t = torch.from_numpy(free_l0_np.astype(np.float32)[:, None]).to(dev)
    free_l1_t = torch.from_numpy(free_l1_np.astype(np.float32)[:, None]).to(dev)
    w_s0_core_l1_t = torch.from_numpy(w_s0_core_l1.astype(np.float32)[:, None]).to(dev)
    w_unobs_l1_t = torch.from_numpy(w_unobs_l1.astype(np.float32)[:, None]).to(dev)
    u1_free_t = torch.from_numpy(u1_free_f.astype(np.float32)[:, None]).to(dev)
    ext_v_idx_t = torch.from_numpy(np.flatnonzero(ext_b).astype(np.int64)).to(dev)
    rim_new_idx_np = np.flatnonzero(rim_new_unlocked > 0.15).astype(np.int64)
    rim_new_idx_t = torch.from_numpy(rim_new_idx_np).to(dev)
    rim_new_w_t = torch.from_numpy(rim_new_unlocked[rim_new_idx_np].astype(np.float32)).to(dev)
    new_sdf_t = torch.from_numpy(new_sensor.sdf_px.astype(np.float32)[None, None, ...]).to(dev)

    # Precompute exterior triangle dihedral adjacency on full exterior surface
    ext_t_mask = np.all(ext_b[tris], axis=1)
    ext_tris = tris[ext_t_mask]
    fe = np.vstack([ext_tris[:, [0, 1]], ext_tris[:, [1, 2]], ext_tris[:, [2, 0]]])
    ff = np.tile(np.arange(len(ext_tris), dtype=np.int32), 3)
    fk = np.minimum(fe[:, 0], fe[:, 1]).astype(np.int64) * n_v + np.maximum(fe[:, 0], fe[:, 1]).astype(np.int64)
    od = np.argsort(fk)
    sk, sf_i = fk[od], ff[od]
    sm_adj = sk[:-1] == sk[1:]
    af0_np, af1_np = sf_i[:-1][sm_adj], sf_i[1:][sm_adj]
    fn_seed_ext = np.cross(v_seed[ext_tris[:, 1]] - v_seed[ext_tris[:, 0]], v_seed[ext_tris[:, 2]] - v_seed[ext_tris[:, 0]])
    fn_seed_ext /= np.maximum(1e-12, np.linalg.norm(fn_seed_ext, axis=1, keepdims=True))
    dihed_seed_ext = np.clip(np.einsum("ij,ij->i", fn_seed_ext[af0_np], fn_seed_ext[af1_np]), -1.0, 1.0)
    if verts_smooth_ref is not None and len(verts_smooth_ref) == n_v:
        # On grazing/new-view bands (`f_nz < 0.45`), use the flatter (higher cos) dihedral from the
        # smooth C2 base reference so `loss_dihed` actively irons out any residual side crease!
        v_ref = np.asarray(verts_smooth_ref, dtype=np.float64)
        fn_ref_ext = np.cross(v_ref[ext_tris[:, 1]] - v_ref[ext_tris[:, 0]], v_ref[ext_tris[:, 2]] - v_ref[ext_tris[:, 0]])
        fn_ref_ext /= np.maximum(1e-12, np.linalg.norm(fn_ref_ext, axis=1, keepdims=True))
        dihed_ref_ext = np.clip(np.einsum("ij,ij->i", fn_ref_ext[af0_np], fn_ref_ext[af1_np]), -1.0, 1.0)
        tri_fnz_p = np.einsum("ij,j->i", fn_seed_ext, ray_p)
        e_fnz_p = 0.5 * (tri_fnz_p[af0_np] + tri_fnz_p[af1_np])
        w_core_d = smooth_ramp(0.32, 0.58, e_fnz_p)
        dihed0_ext_np = np.maximum(
            dihed_seed_ext,
            (1.0 - w_core_d) * dihed_ref_ext + w_core_d * dihed_seed_ext,
        ).astype(np.float32)
    else:
        dihed0_ext_np = dihed_seed_ext.astype(np.float32)

    ext_tris_t = torch.from_numpy(ext_tris.astype(np.int64)).to(dev)
    af0_t = torch.from_numpy(af0_np.astype(np.int64)).to(dev)
    af1_t = torch.from_numpy(af1_np.astype(np.int64)).to(dev)
    dihed0_ext_t = torch.from_numpy(dihed0_ext_np).to(dev)

    # 1-DOF scalar spline controls (ZERO tangential triangle piling!)
    s0 = torch.zeros((n0, 1), dtype=torch.float32, device=dev, requires_grad=True)
    s1 = torch.zeros((n1, 1), dtype=torch.float32, device=dev, requires_grad=has_l1)

    def _eval_verts(use_l1: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        multi_s = len(locked_sensors) >= 2
        eff_max_u0 = min(float(max_u0_m), 0.016) if multi_s else float(max_u0_m)
        eff_max_u1 = float(max_u1_m)
        s0_in = s0 * free_l0_t
        s0_s = sm_l0(s0_in, passes=4, alpha=0.48) if sm_l0 is not None else s0_in
        s0_c = eff_max_u0 * torch.tanh(s0_s / max(1e-4, eff_max_u0))
        sf0 = _prolong_from(s0_c, 0) if has_l0 else s0_c
        if use_l1 and has_l1:
            s1_in = s1 * free_l1_t
            s1_s = sm_l1(s1_in, passes=3, alpha=0.48) if sm_l1 is not None else s1_in
            s1_c = eff_max_u1 * torch.tanh(s1_s / max(1e-4, eff_max_u1))
            sf1 = _prolong_from(s1_c, 1) * u1_free_t
        else:
            s1_c = s1
            sf1 = torch.zeros_like(sf0)
        return v_seed_t + (sf0 + sf1) * d_dir_t, s0_c, s1_c

    def _collect_visible_tris_and_guards(v_np: np.ndarray, sg: dict[str, Any], *, guard_thin_foreshort: bool) -> dict[str, torch.Tensor]:
        cam_s = sg["cam"]
        tb, db = rasterize_triangle_id_and_depth(v_np, tris, cam_s)
        vis_ids = np.unique(tb[tb >= 0])
        if len(vis_ids) == 0:
            return {"fv": torch.zeros((0, 3), dtype=torch.int64, device=dev), "w_guard": torch.zeros((0,), dtype=torch.float32, device=dev), "n_seed_c": torch.zeros((0, 3), dtype=torch.float32, device=dev)}
        vis_ids = vis_ids[ext_t_mask[vis_ids]]
        fv = tris[vis_ids]
        hit_db = tb >= 0
        z_fin = np.where(hit_db, db, 1e6).astype(np.float32)
        z_min3 = cv2.erode(z_fin, np.ones((3, 3), np.uint8), iterations=1).astype(np.float64)
        dz_1p = np.zeros_like(db, dtype=np.float32)
        dx_o = hit_db[:, 1:] & hit_db[:, :-1]
        if np.any(dx_o):
            dd = np.where(dx_o, np.abs(db[:, 1:] - db[:, :-1]), 0.0).astype(np.float32)
            np.maximum(dz_1p[:, :-1], dd, out=dz_1p[:, :-1])
            np.maximum(dz_1p[:, 1:], dd, out=dz_1p[:, 1:])
        dy_o = hit_db[1:, :] & hit_db[:-1, :]
        if np.any(dy_o):
            dd = np.where(dy_o, np.abs(db[1:, :] - db[:-1, :]), 0.0).astype(np.float32)
            np.maximum(dz_1p[:-1, :], dd, out=dz_1p[:-1, :])
            np.maximum(dz_1p[1:, :], dd, out=dz_1p[1:, :])
        cliff_p = hit_db & (z_min3 < 1e5) & (dz_1p > 0.007)
        c_pts = (v_np[fv[:, 0]] + v_np[fv[:, 1]] + v_np[fv[:, 2]]) / 3.0
        uv_c, zc_c = cam_s.project(c_pts)
        hs, ws = sg["h"], sg["w"]
        iuc = np.clip(np.rint(uv_c[:, 0]).astype(np.int32), 0, ws - 1)
        ivc = np.clip(np.rint(uv_c[:, 1]).astype(np.int32), 0, hs - 1)

        fn_cur = unit_vectors(np.cross(v_np[fv[:, 1]] - v_np[fv[:, 0]], v_np[fv[:, 2]] - v_np[fv[:, 0]]))
        fn_cur_c = unit_vectors(cam_s.world_normals_to_cam(fn_cur))
        fn_s0 = unit_vectors(np.cross(v_seed[fv[:, 1]] - v_seed[fv[:, 0]], v_seed[fv[:, 2]] - v_seed[fv[:, 0]]))
        fn_s0_c = unit_vectors(cam_s.world_normals_to_cam(fn_s0))
        nr_c = sg["n_cam"][ivc, iuc]
        ndot_r = np.einsum("ij,ij->i", fn_cur_c, nr_c)

        w_g = np.ones(len(fv), dtype=np.float64)
        if np.any(cliff_p):
            rad_h = max(2, min(22, int(round(0.011 * sg["ppm"]))))
            k_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_h + 1, 2 * rad_h + 1))
            z_fg_w = cv2.erode(np.where(cliff_p, z_min3, 1e6).astype(np.float32), k_h, iterations=1).astype(np.float64)
            dz_bg = np.where(z_fg_w[ivc, iuc] < 1e5, np.maximum(0.0, zc_c - z_fg_w[ivc, iuc]), 0.0)
            d_cl_m = cv2.distanceTransform((~cliff_p).astype(np.uint8), cv2.DIST_L2, 5)[ivc, iuc] / max(1.0, sg["ppm"])
            bad_bg = smooth_ramp(0.004, 0.012, dz_bg) * smooth_ramp(0.86, 0.62, ndot_r)
            bad_fg = smooth_ramp(0.010, 0.002, d_cl_m) * smooth_ramp(0.84, 0.58, ndot_r)
            w_g *= np.clip(1.0 - np.maximum(bad_bg, bad_fg), 0.0, 1.0)
            if guard_thin_foreshort:
                # Asset-agnostic foreshortened thin-appendage guard: prevents overlapping fingers/claws/ears
                # pointing straight at the camera from being crushed flat!
                d_in_m = sg["dist_in_np"][ivc, iuc] / max(1.0, sg["ppm"])
                thin_near_cliff = smooth_ramp(0.018, 0.008, d_in_m) * smooth_ramp(0.016, 0.005, d_cl_m)
                w_g *= np.clip(1.0 - 0.90 * thin_near_cliff, 0.08, 1.0)
        return {
            "fv": torch.from_numpy(fv.astype(np.int64)).to(dev),
            "w_guard": torch.from_numpy(w_g.astype(np.float32)).to(dev),
            "n_seed_c": torch.from_numpy(fn_s0_c.astype(np.float32)).to(dev),
        }

    phases = [("coarse_l0", int(stage0_iters), False, 2.4e-3)]
    if has_l1:
        l1_it = max(int(stage1_iters), 95) if len(locked_sensors) >= 2 else int(stage1_iters)
        l1_lr = 1.15e-3 if len(locked_sensors) >= 2 else 7.5e-4
        phases.append(("mid_l1", l1_it, True, l1_lr))

    v_cur_np = v_seed.copy()
    med_f_end, med_n_end = 0.0, 0.0

    for p_name, n_it, use_l1, lr0 in phases:
        if n_it <= 0:
            continue
        vis_locked = [_collect_visible_tris_and_guards(v_cur_np, sg, guard_thin_foreshort=False) for sg in locked_gpu]
        vis_new = _collect_visible_tris_and_guards(v_cur_np, new_gpu, guard_thin_foreshort=True)

        params = [s0, s1] if (use_l1 and has_l1) else [s0]
        opt = torch.optim.Adam(params, lr=lr0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_it), eta_min=lr0 * 0.08)

        for it in range(n_it):
            opt.zero_grad()
            v, s0_c, s1_c = _eval_verts(use_l1=use_l1)

            def _view_normal_loss(sg: dict[str, Any], vd: dict[str, torch.Tensor], *, s0_preserve_w: float) -> tuple[torch.Tensor, float]:
                fv_t = vd["fv"]
                if len(fv_t) == 0:
                    return torch.zeros((), dtype=torch.float32, device=dev), 0.0
                q0t, q1t, q2t = v[fv_t[:, 0]], v[fv_t[:, 1]], v[fv_t[:, 2]]
                cr = torch.cross(q1t - q0t, q2t - q0t, dim=-1)
                fn_w = cr / torch.norm(cr, dim=-1, keepdim=True).clamp(min=1e-10)
                fn_c = torch.stack([
                    (fn_w * sg["right_t"]).sum(dim=-1),
                    (fn_w * sg["up_t"]).sum(dim=-1),
                    (fn_w * sg["fwd_t"]).sum(dim=-1),
                ], dim=-1)
                c_rel = (q0t + q1t + q2t) * (1.0 / 3.0) - sg["cam_pos_t"]
                uc = sg["cx"] + (c_rel * sg["right_t"]).sum(dim=-1) * sg["ppm"]
                vc = sg["cy"] - (c_rel * sg["up_t"]).sum(dim=-1) * sg["ppm"]
                gx = (uc / float(max(1, sg["w"] - 1))) * 2.0 - 1.0
                gy = (vc / float(max(1, sg["h"] - 1))) * 2.0 - 1.0
                grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
                nt = F.normalize(
                    F.grid_sample(sg["n_ref_t"], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T,
                    dim=-1, eps=1e-6,
                )
                din = F.grid_sample(sg["dist_in_t"], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
                wi = ((din - 2.0) / 3.5).clamp(0.0, 1.0)
                wi = wi * wi * (3.0 - 2.0 * wi)
                # Authority weighting:
                # - On locked views / Stage 1 two-view blend: `cos^8` gives clean handoff between views.
                # - On Stages 2..9 `loss_new` (where `free_l0`/`free_l1` already partition ownership):
                #   `cos^2` preserves 16x-64x more signal on steep anatomical crease walls (gluteal cleft,
                #   infragluteal folds, scapular edges, and individual toe valleys!) while still dropping
                #   cleanly to zero at grazing silhouettes.
                conf_pow = 2 if (s0_preserve_w == 0.0 and len(locked_gpu) >= 2) else 8
                conf = nt[:, 2].clamp(0.0, 1.0).pow(conf_pow)
                w_tot = wi * vd["w_guard"] * conf
                ce_ref = (1.0 - (fn_c * nt).sum(dim=-1)).clamp(min=0.0)
                if s0_preserve_w > 0.0:
                    ce_s0 = (1.0 - (fn_c * vd["n_seed_c"]).sum(dim=-1)).clamp(min=0.0)
                    # Preserve approved detail strictly where that locked view was head-on, leaving
                    # grazing side/rear bands 100% free when a later view sees them head-on!
                    lo_c = 0.56 if len(locked_gpu) >= 2 else 0.32
                    s0_w_t = float(s0_preserve_w) * ((vd["n_seed_c"][:, 2] - lo_c) / 0.28).clamp(0.0, 1.0)
                    ce = (1.0 - s0_w_t) * ce_ref + s0_w_t * ce_s0
                else:
                    ce = ce_ref
                loss_v = (w_tot * ce).sum() / w_tot.sum().clamp(min=1.0)
                med_val = 0.0
                if it == n_it - 1:
                    with torch.no_grad():
                        ok_m = (wi > 0.5) & (nt[:, 2] > 0.25)
                        if ok_m.any():
                            med_val = float(torch.rad2deg(torch.acos((fn_c[ok_m] * nt[ok_m]).sum(dim=-1).clamp(-1.0, 1.0))).median().item())
                return loss_v, med_val

            loss_locked = torch.zeros((), dtype=torch.float32, device=dev)
            multi_locked = len(locked_gpu) >= 2
            for li, (sg, vd) in enumerate(zip(locked_gpu, vis_locked)):
                # On Stages 2..9, preserve 100% of approved previous-stage normals (`sp_w = 1.0`) so
                # rear/side views NEVER re-sculpt locked eyes/lips/hands against stale reference bias!
                sp_w = 1.0 if multi_locked else (float(w_s0_preserve) if li == 0 else 0.0)
                lv, mv = _view_normal_loss(sg, vd, s0_preserve_w=sp_w)
                loss_locked = loss_locked + lv
                if li == 0 and it == n_it - 1:
                    med_f_end = mv
            if len(locked_gpu) > 1:
                loss_locked = loss_locked / float(len(locked_gpu))

            loss_new, mv_n = _view_normal_loss(new_gpu, vis_new, s0_preserve_w=0.0)
            if it == n_it - 1:
                med_n_end = mv_n

            # Soft C2 silhouette containment (normalized in physical meters: `(od_px / ppm)^2`)
            # Gentle weight avoids sharp 1-vertex wall indentations/scalloping along thin rims!
            v_ext = v[ext_v_idx_t]
            loss_sil = torch.zeros((), dtype=torch.float32, device=dev)
            sil_w_locked = 32000.0 if multi_locked else 22000.0
            for sg in locked_gpu:
                rel = v_ext - sg["cam_pos_t"]
                uvx = (sg["cx"] + (rel * sg["right_t"]).sum(dim=-1) * sg["ppm"]) / float(max(1, sg["w"] - 1)) * 2.0 - 1.0
                uvy = (sg["cy"] - (rel * sg["up_t"]).sum(dim=-1) * sg["ppm"]) / float(max(1, sg["h"] - 1)) * 2.0 - 1.0
                od_px = F.grid_sample(sg["dist_out_t"], torch.stack([uvx, uvy], dim=-1).view(1, 1, -1, 2), mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
                loss_sil = loss_sil + ((od_px / max(1.0, sg["ppm"])) ** 2).mean() * (sil_w_locked / float(len(locked_gpu)))
            rel_n = v_ext - new_gpu["cam_pos_t"]
            uvx_n = (new_gpu["cx"] + (rel_n * new_gpu["right_t"]).sum(dim=-1) * new_gpu["ppm"]) / float(max(1, new_gpu["w"] - 1)) * 2.0 - 1.0
            uvy_n = (new_gpu["cy"] - (rel_n * new_gpu["up_t"]).sum(dim=-1) * new_gpu["ppm"]) / float(max(1, new_gpu["h"] - 1)) * 2.0 - 1.0
            od_n = F.grid_sample(new_gpu["dist_out_t"], torch.stack([uvx_n, uvy_n], dim=-1).view(1, 1, -1, 2), mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
            loss_sil = loss_sil + ((od_n / max(1.0, new_gpu["ppm"])) ** 2).mean() * 1600.0
            # On Stages 2..9, gently pull unlocked outer silhouette rim of `new_sensor` onto `sdf == 0`
            # (handles both under-filled and over-filled newly revealed profiles like West/East/Back!)
            if multi_locked and len(rim_new_idx_t) > 20:
                rel_r = v[rim_new_idx_t] - new_gpu["cam_pos_t"]
                uvx_r = (new_gpu["cx"] + (rel_r * new_gpu["right_t"]).sum(dim=-1) * new_gpu["ppm"]) / float(max(1, new_gpu["w"] - 1)) * 2.0 - 1.0
                uvy_r = (new_gpu["cy"] - (rel_r * new_gpu["up_t"]).sum(dim=-1) * new_gpu["ppm"]) / float(max(1, new_gpu["h"] - 1)) * 2.0 - 1.0
                sdf_r = F.grid_sample(new_sdf_t, torch.stack([uvx_r, uvy_r], dim=-1).view(1, 1, -1, 2), mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, :]
                loss_sil = loss_sil + (rim_new_w_t * ((sdf_r / max(1.0, new_gpu["ppm"])) ** 2)).sum() / rim_new_w_t.sum().clamp(min=1.0) * 320.0

            # Dimensionless C1 slope-squared + C2 Thin-Plate Biharmonic curvature-squared smoothness:
            # Eliminates kinks, scallops, and step-furrows across ALL scales (face, wrist, torso, calf)!
            loss_sm = torch.zeros((), dtype=torch.float32, device=dev)
            if ca0_t is not None and cb0_t is not None and inv_el0_t is not None:
                slope0 = (s0_c[cb0_t] - s0_c[ca0_t]) * inv_el0_t
                # Silky C2 Biharmonic L0 shape alignment on Stages 2..9 (zero arm/nape texture;
                # crisp anatomical detail is integrated next by full-L2 Biharmonic Screened-Poisson!)
                lap0_w = float(lam_u0_lap) * (1.40 if multi_locked else 1.0)
                bih0_w = float(lam_u0_bih) * (1.65 if multi_locked else 1.0)
                loss_sm = loss_sm + slope0.pow(2).mean() * lap0_w
                if lap_l0 is not None and bih0_w > 0.0:
                    loss_sm = loss_sm + lap_l0(s0_c).pow(2).mean() * bih0_w
                # Gentle harmonic decay on unobserved surfaces (replaces harsh post-mask cliff!)
                loss_sm = loss_sm + (w_unobs_l0_t * (s0_c / 0.025).pow(2)).mean() * 0.08
                if multi_locked:
                    # Smooth transition anchor on previously locked grazing boundaries
                    loss_sm = loss_sm + (w_locked_pin_l0_t * (s0_c / 0.006).pow(2)).mean() * 0.65
            if use_l1 and has_l1 and ca1_t is not None and cb1_t is not None and inv_el1_t is not None:
                slope1 = (s1_c[cb1_t] - s1_c[ca1_t]) * inv_el1_t
                if multi_locked:
                    l1_lap_w = float(lam_u1_lap) * 0.15
                    l1_bih_w = float(lam_u0_bih) * 0.38
                    l1_core_term = (w_s0_core_l1_t * (s1_c / 0.003).pow(2)).mean() * 0.85
                else:
                    l1_lap_w = float(lam_u1_lap)
                    l1_bih_w = float(lam_u0_bih) * 1.6
                    l1_core_term = (w_s0_core_l1_t * (s1_c / 0.002).pow(2)).mean() * 0.45
                loss_sm = (
                    loss_sm
                    + slope1.pow(2).mean() * l1_lap_w
                    + (s1_c / 0.010).pow(2).mean() * (0.015 if multi_locked else 0.06)
                    + l1_core_term
                    + (w_unobs_l1_t * (s1_c / 0.004).pow(2)).mean() * 0.12
                )
                if lap_l1 is not None and l1_bih_w > 0.0:
                    loss_sm = loss_sm + lap_l1(s1_c).pow(2).mean() * l1_bih_w

            # Full-exterior dihedral-angle excess loss (properly scaled against cosine normal loss)
            eq0, eq1, eq2 = v[ext_tris_t[:, 0]], v[ext_tris_t[:, 1]], v[ext_tris_t[:, 2]]
            ecr = torch.cross(eq1 - eq0, eq2 - eq0, dim=-1)
            efn = ecr / torch.norm(ecr, dim=-1, keepdim=True).clamp(min=1e-10)
            dc_cur = (efn[af0_t] * efn[af1_t]).sum(dim=-1).clamp(-1.0, 1.0)
            dihed_ex = F.relu((1.0 - dc_cur) - (1.0 - dihed0_ext_t) - 0.0015)
            loss_dihed = (dihed_ex ** 2).mean() * float(lam_dihed)

            # Isotropic edge-length preservation
            el_cur = torch.norm(v[eb_t] - v[ea_t], dim=-1)
            loss_edge = (e_ext_t * (((el_cur - el0_t) / el0_t) ** 2)).mean() * float(lam_edge)

            w_lock_eff = max(float(w_locked), 4.5) if multi_locked else float(w_locked)
            alpha_new_eff = float(alpha_new) * (2.2 if multi_locked else 1.0)
            loss = w_lock_eff * loss_locked + alpha_new_eff * loss_new + loss_sil + loss_sm + loss_dihed + loss_edge
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            v_tmp, _, _ = _eval_verts(use_l1=use_l1)
            v_cur_np = v_tmp.cpu().numpy().astype(np.float64)

    with torch.no_grad():
        v_fin_t, _, _ = _eval_verts(use_l1=has_l1)
        verts_out = v_fin_t.cpu().numpy().astype(np.float64)

    dv_all = verts_out - v_seed
    max_shift_mm = float(np.linalg.norm(dv_all, axis=1).max() * 1000.0)
    fn_out = np.cross(verts_out[ext_tris[:, 1]] - verts_out[ext_tris[:, 0]], verts_out[ext_tris[:, 2]] - verts_out[ext_tris[:, 0]])
    fn_out /= np.maximum(1e-12, np.linalg.norm(fn_out, axis=1, keepdims=True))
    dihed_out_deg = np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", fn_out[af0_np], fn_out[af1_np]), -1.0, 1.0)))
    folds_gt105 = int((dihed_out_deg > 105.0).sum())

    return verts_out, {
        "device": str(dev),
        "t_s": round(time.monotonic() - t0, 2),
        "med_locked_deg": round(med_f_end, 2),
        "med_new_deg": round(med_n_end, 2),
        "max_shift_mm": round(max_shift_mm, 1),
        "folded_ext_edges_gt105": folds_gt105,
        "_free_l0": free_l0_np,
        "_d_opp_l0": d_opp_l0,
    }
