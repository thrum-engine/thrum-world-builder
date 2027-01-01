"""Asset-agnostic GNM Body v4 multi-view shape + asymmetric pose + elastic ear/hull fitter.

Works across arbitrary adult human proportions — male, female, tall, petite, muscular,
slender, stocky, obese, young, and elderly — starting from neutral GNM rest pose (`betas=0`)
instead of any single character's body prior.

Stages:
  1A. 5 pose seeds (`spiral_open_a`, `relaxed_a_pose`, `makehuman_forward_w`, `tucked_elbow_w`,
      `neutral_t_pose`) + scale sweep against non-collapsed front/west/east/back masks.
  1B. Expanded shape (`body_0..27`, `skel_0..15`, `face_0..15`) + asymmetric left/right pose
      refinement via PyTorch Adam on differentiable 2D SDF silhouette + 512px Front GLR landmark
      loss (strictly guarded by Powell fallback & best-IoU selection).
  1C. Smooth cavity-protected biharmonic L0 elastic hull adaptation (preserving foot Y-span)
      plus elastic profile ear registration from `west`/`east` normal auricular relief onto the
      3D `ears` vertex group.

Outputs:
  - `<workspace>/mannequin_pose_fitted.glb` (exact 31,750-vert GNM SKIN order, Y-up)
  - `<workspace>/mannequin_makehuman.glb`   (aligned copy for 10-view camera solving)
  - `<workspace>/gnm_pose_fit.npz`          (fitted `body_identity`, `rotvecs`, `elastic_delta_bl`)
  - `<workspace>/inspection/gnm_pose_fit_check.png`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image, ImageDraw
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_mara_makehuman_guides import build_makehuman_pose_rotvecs
from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody, gnm_yup_to_blender_zup_torch
from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import blender_zup_to_gnm_yup_np, gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    edge_incidence,
    follow_frozen_cavities,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
    smooth_ramp,
    solve_spd_linear,
)


def _build_symmetric_rotvecs(
    joint_names: tuple[str, ...],
    base_rv: np.ndarray,
    params: np.ndarray,
) -> torch.Tensor:
    """Build symmetric rotvecs from 10 mirrored pose DOFs starting from `base_rv`."""
    rv = base_rv.copy()
    idx = {name: i for i, name in enumerate(joint_names)}

    def set_sym(left_name: str, right_name: str, rx_deg: float, ry_deg: float, rz_deg: float) -> None:
        if left_name in idx:
            rv[idx[left_name]] = np.deg2rad([rx_deg, ry_deg, rz_deg]).astype(np.float32)
        if right_name in idx:
            rv[idx[right_name]] = np.deg2rad([rx_deg, -ry_deg, -rz_deg]).astype(np.float32)

    set_sym("left_arm", "right_arm", float(params[0]), float(params[1]), float(params[2]))
    set_sym("left_elbow", "right_elbow", float(params[3]), float(params[4]), float(params[5]))
    set_sym("left_hand", "right_hand", float(params[6]), float(params[7]), float(params[8]))
    set_sym("left_leg", "right_leg", 0.0, 0.0, float(params[9]))
    return torch.from_numpy(rv)


def clean_floor_shadow_mask(mask: np.ndarray, rgb: np.ndarray | None = None) -> np.ndarray:
    """Generic bottom-of-mask studio floor-shadow trimmer (100% character/complexion agnostic)."""
    m = np.asarray(mask, dtype=bool).copy()
    if rgb is None or int(m.sum()) < 500:
        return m
    ys, xs = np.nonzero(m)
    y0, y1 = int(ys.min()), int(ys.max())
    fg_h = max(1, y1 - y0)
    # Never modify pixels above y1 - 0.020 * fg_h so pale/grey toes and plantar pads stay intact.
    band_y = max(y0, int(round(y1 - 0.020 * fg_h)))

    rgb_f = np.asarray(rgb, dtype=np.float32)
    if rgb_f.shape[:2] != m.shape[:2]:
        rgb_f = cv2.resize(rgb_f, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)

    h_im, w_im = m.shape[:2]
    bg_patch = np.zeros_like(m)
    bg_patch[: max(8, h_im // 12), : max(8, w_im // 8)] = True
    bg_patch[: max(8, h_im // 12), -max(8, w_im // 8) :] = True
    bg_px = rgb_f[bg_patch & (~m)]
    bg_luma = float(np.median(bg_px.mean(axis=-1))) if len(bg_px) >= 20 else 235.0
    if bg_luma < 170.0:
        return m

    sub_rgb = rgb_f[band_y : y1 + 1]
    luma = sub_rgb.mean(axis=-1)
    chroma = sub_rgb.max(axis=-1) - sub_rgb.min(axis=-1)
    # Compute image gradient magnitude inside a slightly padded strip to protect foot/toe skin edges
    pad_y0 = max(0, band_y - 6)
    pad_y1 = min(h_im, y1 + 2)
    gray_pad = cv2.cvtColor(np.clip(rgb_f[pad_y0:pad_y1], 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_pad, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray_pad, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    strong_edge = (grad_mag > 6.0).astype(np.uint8)
    k_protect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))  # 5 px radius around strong foot/toe edges
    edge_protect = (cv2.dilate(strong_edge, k_protect) > 0)[band_y - pad_y0 : (y1 + 1) - pad_y0]
    raw_shadow = ((chroma < 14.0) & (luma > max(165.0, bg_luma - 55.0))) & (~edge_protect)
    # Keep only low-gradient floor-shadow tails touching the bottom background (never interior toe pixels)
    is_shadow = raw_shadow & (grad_mag[band_y - pad_y0 : (y1 + 1) - pad_y0] <= 6.0)
    m_sub = m[band_y : y1 + 1] & (~is_shadow)
    k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_sub = cv2.morphologyEx(m_sub.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_sm) > 127
    m[band_y : y1 + 1] = m_sub

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_cc > 2:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = labels == largest
    return m


def clean_workspace_floor_shadows(ws: Path) -> dict[str, int]:
    """Clean floor-shadow puddles across all `maps/*_mask.png` in `<ws>`, backing up raw masks once."""
    maps_dir = Path(ws) / "maps"
    views_dir = Path(ws) / "views"
    raw_dir = maps_dir / "_raw_masks_backup"
    trimmed: dict[str, int] = {}
    for mp in sorted(maps_dir.glob("*_mask.png")):
        vn = mp.name[: -len("_mask.png")]
        vp = views_dir / f"{vn}.png"
        if not vp.is_file():
            continue
        raw_p = raw_dir / mp.name
        if not raw_p.is_file():
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_m = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8)
            Image.fromarray(raw_m).save(raw_p)
        else:
            raw_m = np.asarray(Image.open(raw_p).convert("L"), dtype=np.uint8)
        rgb = np.asarray(Image.open(vp).convert("RGB"), dtype=np.uint8)
        m_before = raw_m > 127
        m_after = clean_floor_shadow_mask(m_before, rgb)
        removed = int((m_before & (~m_after)).sum())
        trimmed[vn] = removed
        if removed > 0:
            Image.fromarray(m_after.astype(np.uint8) * 255).save(mp)
    return trimmed


def _register_ears_to_profiles(
    v_bl: np.ndarray,
    q0: np.ndarray,
    groups: dict[str, np.ndarray],
    cams_src: dict[str, dict],
    maps_dir: Path,
    eval_view_names: set[str],
    cav_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Elastically register GNM 3D `ears` onto `west`/`east` normal-Laplacian auricular relief.

    Prevents double-ear ghost stamping by aligning the 3D ear ridge directly over the observed
    side-profile ear (along camera horizontal Y and vertical Z) BEFORE Stage 0/5 normal sculpting.
    """
    ears_m = groups.get("ears", np.zeros(len(v_bl))) > 0.5
    if int(ears_m.sum()) < 40:
        return v_bl, {}

    ear_shifts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    offsets_mm: dict[str, float] = {}
    w_im, h_im = 512, 768
    lap_k = np.array([[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)

    for vname in ("west", "east"):
        if vname not in eval_view_names or vname not in cams_src:
            continue
        np_p = maps_dir / f"{vname}_normal.png"
        mp_p = maps_dir / f"{vname}_mask.png"
        if not np_p.is_file() or not mp_p.is_file():
            continue
        side_m = ears_m & ((v_bl[:, 0] > 0.0) if vname == "west" else (v_bl[:, 0] < 0.0))
        if int(side_m.sum()) < 20:
            continue

        # Build auto-centered profile camera matching `eval_views`
        mask_full = np.asarray(Image.open(mp_p).convert("L"), dtype=np.uint8) > 127
        n_rgb_full = np.asarray(Image.open(np_p).convert("RGB"), dtype=np.uint8)
        m_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w_im, h_im), interpolation=cv2.INTER_NEAREST) > 127
        n_w = decode_normal_map(cv2.resize(n_rgb_full, (w_im, h_im), interpolation=cv2.INTER_AREA), blur_sigma=0.35)
        cam_d = dict(cams_src[vname]["camera"])
        cam = CameraModel.from_orbit_dict(cam_d, width=w_im, height=h_im)
        ys_m, xs_m = np.nonzero(m_w)
        if len(xs_m) > 200:
            ym0, ym1 = int(ys_m.min()), int(ys_m.max())
            core = (ys_m >= ym0 + 0.18 * (ym1 - ym0)) & (ys_m <= ym0 + 0.72 * (ym1 - ym0))
            if int(core.sum()) > 50:
                du_m = (float(np.median(xs_m[core])) - cam.cx) / max(1.0, float(cam.px_per_m_ortho))
                dv_m = (0.5 * (ym0 + ym1) - cam.cy) / max(1.0, float(cam.px_per_m_ortho))
                t_bl = np.asarray(cam_d.get("target_blender_m", [0.0, 0.0, 0.0]), dtype=np.float64)
                t_bl = t_bl - du_m * cam.right + dv_m * cam.up
                cam_d["target_blender_m"] = [float(t_bl[0]), float(t_bl[1]), float(t_bl[2])]
                cam_d.pop("target_gltf_m", None)
                cam = CameraModel.from_orbit_dict(cam_d, width=w_im, height=h_im)

        ear_c = v_bl[side_m].mean(axis=0)
        uv_ear, _ = cam.project(ear_c.reshape(1, 3))
        eu, ev = float(uv_ear[0, 0]), float(uv_ear[0, 1])
        ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(w_im) / 1.5
        mm_per_px = 1000.0 / max(1.0, ppm)

        lr_ref = np.rad2deg(np.sqrt(sum(cv2.filter2D(n_w[..., c].astype(np.float32), cv2.CV_32F, lap_k) ** 2 for c in range(3))))
        r_x = int(round(48.0 / mm_per_px))
        r_z = int(round(36.0 / mm_per_px))
        x0, x1 = max(0, int(round(eu)) - r_x), min(w_im, int(round(eu)) + r_x)
        y0, y1 = max(0, int(round(ev)) - r_z), min(h_im, int(round(ev)) + r_z)
        if (x1 - x0) <= 12 or (y1 - y0) <= 12:
            continue
        sub_m = cv2.erode(m_w[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if int(sub_m.sum()) < 30:
            continue
        sub_l = np.where(sub_m, lr_ref[y0:y1, x0:x1], 0.0)
        pk_val = float(np.percentile(sub_l[sub_m], 97))
        med_val = float(np.median(sub_l[sub_m]))
        if pk_val < max(2.2, 2.0 * med_val):
            continue
        thr_e = float(np.percentile(sub_l[sub_m], 92))
        ey_pk, ex_pk = np.nonzero(sub_l >= thr_e)
        if len(ex_pk) < 4:
            continue
        ref_u = float(x0 + np.median(ex_pk))
        ref_v = float(y0 + np.median(ey_pk))
        du_m = (ref_u - eu) / ppm
        dv_m = -(ref_v - ev) / ppm
        # Clamp strictly to +/- 28mm in Y and +/- 16mm in Z (auricular shift only)
        du_m = float(np.clip(du_m, -0.028, 0.028))
        dv_m = float(np.clip(dv_m, -0.016, 0.016))
        shift_vec = du_m * cam.right + dv_m * cam.up
        # Pure Y/Z profile shift (zero lateral X shift)
        shift_vec[0] = 0.0
        offsets_mm[vname] = round(float(np.linalg.norm(shift_vec) * 1000.0), 1)
        if np.linalg.norm(shift_vec) > 0.0025:
            ear_shifts[vname] = (np.flatnonzero(side_m), shift_vec)

    if not ear_shifts:
        return v_bl, offsets_mm

    n_v = len(v_bl)
    a, b, D = edge_incidence(q0, n_v)
    L = (D.T @ D).tocsr()
    L2 = (L @ L).tocsr()
    rows, cols, vals = [], [], []
    rhs = np.zeros((n_v, 3), dtype=np.float64)
    w_pin = np.full(n_v, 0.08, dtype=np.float64)

    # Pin face front, nose, eyes, mouth, neck, and torso firmly; let ear & post-auricular skin glide
    head_m = groups.get("head", np.zeros(n_v)) > 0.5
    nose_m = groups.get("nose_region", np.zeros(n_v)) > 0.5
    eye_m = groups.get("eye_sockets", np.zeros(n_v)) > 0.5
    mouth_m = groups.get("mouth_sock", np.zeros(n_v)) > 0.5
    ear_c_all = v_bl[ears_m]
    d_ear, _ = cKDTree(ear_c_all).query(v_bl, k=1)
    free_halo = (d_ear < 0.048) & (~nose_m) & (~eye_m) & (~mouth_m) & (~cav_mask)
    w_pin[~free_halo] = 8.0
    w_pin[head_m & (~free_halo)] = 16.0

    for _, (idx_e, svec) in ear_shifts.items():
        w_e = 6.0
        w_pin[idx_e] = w_e
        rhs[idx_e] = w_e * svec[None, :]

    M = (18.0 * L + 16.0 * L2 + sparse.diags(w_pin + 1e-6)).tocsr()
    delta = solve_spd_linear(M, rhs)
    # Enforce pure Y/Z smooth shift capped at 30mm
    delta[:, 0] = 0.0
    dn = np.linalg.norm(delta, axis=1)
    over = dn > 0.030
    if np.any(over):
        delta[over] *= (0.030 / dn[over])[:, None]
    v_out = v_bl + delta
    if np.any(cav_mask):
        v_out = follow_frozen_cavities(v_bl, v_out, q0, cav_mask)
    return v_out, offsets_mm


def register_mannequin_ears_to_solved_cameras(
    ws: Path,
    solved: dict,
    *,
    min_iou: float = 0.70,
) -> dict[str, float]:
    """Re-register GNM 3D `ears` onto `west`/`east` normal relief using solved 5-DOF cameras.

    Pure Y/Z profile shift (`0.000 mm` Front X drift) persisted back to both
    `mannequin_pose_fitted.glb` and `mannequin_makehuman.glb`.
    """
    ws = Path(ws).resolve()
    maps_dir = ws / "maps"
    man_p = ws / "mannequin_pose_fitted.glb"
    if not man_p.is_file():
        return {}
    views_d = solved.get("views") or {}
    eval_names = {
        vn for vn in ("west", "east")
        if vn in views_d and float(((views_d[vn] or {}).get("stats") or {}).get("iou", 0.0)) >= float(min_iou)
    }
    if not eval_names:
        return {}

    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}
    q0 = full_to_skin[adapter.quads[np.all(skin_mask[adapter.quads], axis=1)]].astype(np.int32)
    cav_mask = (groups.get("mouth_sock", np.zeros(len(skin_vidx))) > 0.5) | (groups.get("skin_exterior", np.ones(len(skin_vidx))) < 0.5)

    m_in = trimesh.load(str(man_p), force="mesh")
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(m_in.vertices, dtype=np.float64))
    f_all = np.asarray(m_in.faces, dtype=np.int32)
    if len(v_bl) != len(skin_vidx):
        return {}

    ears_m = groups.get("ears", np.zeros(len(v_bl))) > 0.5
    if int(ears_m.sum()) < 40:
        return {}

    ear_shifts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    offsets_mm: dict[str, float] = {}
    w_im, h_im = 512, 768
    lap_k = np.array([[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)

    for vname in sorted(eval_names):
        np_p = maps_dir / f"{vname}_normal.png"
        mp_p = maps_dir / f"{vname}_mask.png"
        if not np_p.is_file() or not mp_p.is_file():
            continue
        side_m = ears_m & ((v_bl[:, 0] > 0.0) if vname == "west" else (v_bl[:, 0] < 0.0))
        if int(side_m.sum()) < 20:
            continue
        cam_d = dict(views_d[vname]["camera"])
        if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
            tg = cam_d["target_gltf_m"]
            cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
        cam = CameraModel.from_orbit_dict(cam_d, width=w_im, height=h_im)
        mask_full = np.asarray(Image.open(mp_p).convert("L"), dtype=np.uint8) > 127
        n_rgb_full = np.asarray(Image.open(np_p).convert("RGB"), dtype=np.uint8)
        m_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w_im, h_im), interpolation=cv2.INTER_NEAREST) > 127
        n_w = decode_normal_map(cv2.resize(n_rgb_full, (w_im, h_im), interpolation=cv2.INTER_AREA), blur_sigma=0.35)

        ear_c = v_bl[side_m].mean(axis=0)
        uv_ear, _ = cam.project(ear_c.reshape(1, 3))
        eu, ev = float(uv_ear[0, 0]), float(uv_ear[0, 1])
        ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(w_im) / 1.5
        mm_per_px = 1000.0 / max(1.0, ppm)

        lr_ref = np.rad2deg(np.sqrt(sum(cv2.filter2D(n_w[..., c].astype(np.float32), cv2.CV_32F, lap_k) ** 2 for c in range(3))))
        r_x = int(round(52.0 / mm_per_px))
        r_z = int(round(38.0 / mm_per_px))
        x0, x1 = max(0, int(round(eu)) - r_x), min(w_im, int(round(eu)) + r_x)
        y0, y1 = max(0, int(round(ev)) - r_z), min(h_im, int(round(ev)) + r_z)
        if (x1 - x0) <= 12 or (y1 - y0) <= 12:
            continue
        sub_m = cv2.erode(m_w[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if int(sub_m.sum()) < 30:
            continue
        sub_l = np.where(sub_m, lr_ref[y0:y1, x0:x1], 0.0)
        pk_val = float(np.percentile(sub_l[sub_m], 97))
        med_val = float(np.median(sub_l[sub_m]))
        if pk_val < max(2.2, 2.0 * med_val):
            continue
        thr_e = float(np.percentile(sub_l[sub_m], 92))
        ey_pk, ex_pk = np.nonzero(sub_l >= thr_e)
        if len(ex_pk) < 4:
            continue
        ref_u = float(x0 + np.median(ex_pk))
        ref_v = float(y0 + np.median(ey_pk))
        du_m = float(np.clip((ref_u - eu) / ppm, -0.032, 0.032))
        dv_m = float(np.clip(-(ref_v - ev) / ppm, -0.018, 0.018))
        shift_vec = du_m * cam.right + dv_m * cam.up
        shift_vec[0] = 0.0
        offsets_mm[vname] = round(float(np.linalg.norm(shift_vec) * 1000.0), 1)
        if np.linalg.norm(shift_vec) > 0.0020:
            ear_shifts[vname] = (np.flatnonzero(side_m), shift_vec)

    if not ear_shifts:
        return offsets_mm

    n_v = len(v_bl)
    _, _, D = edge_incidence(q0, n_v)
    L = (D.T @ D).tocsr()
    L2 = (L @ L).tocsr()
    rhs = np.zeros((n_v, 3), dtype=np.float64)
    w_pin = np.full(n_v, 0.08, dtype=np.float64)
    head_m = groups.get("head", np.zeros(n_v)) > 0.5
    nose_m = groups.get("nose_region", np.zeros(n_v)) > 0.5
    eye_m = groups.get("eye_sockets", np.zeros(n_v)) > 0.5
    mouth_m = groups.get("mouth_sock", np.zeros(n_v)) > 0.5
    d_ear, _ = cKDTree(v_bl[ears_m]).query(v_bl, k=1)
    free_halo = (d_ear < 0.052) & (~nose_m) & (~eye_m) & (~mouth_m) & (~cav_mask)
    w_pin[~free_halo] = 8.0
    w_pin[head_m & (~free_halo)] = 16.0
    for _, (idx_e, svec) in ear_shifts.items():
        w_e = 6.0
        w_pin[idx_e] = w_e
        rhs[idx_e] = w_e * svec[None, :]
    M = (18.0 * L + 16.0 * L2 + sparse.diags(w_pin + 1e-6)).tocsr()
    delta = solve_spd_linear(M, rhs)
    delta[:, 0] = 0.0
    dn = np.linalg.norm(delta, axis=1)
    over = dn > 0.032
    if np.any(over):
        delta[over] *= (0.032 / dn[over])[:, None]
    v_out = v_bl + delta
    if np.any(cav_mask):
        v_out = follow_frozen_cavities(v_bl, v_out, q0, cav_mask)

    mesh_out = trimesh.Trimesh(vertices=blender_zup_to_gnm_yup_np(v_out), faces=f_all, process=False)
    for fname in ("mannequin_pose_fitted.glb", "mannequin_makehuman.glb"):
        mesh_out.export(str(ws / fname))
    print(f"[PostCamEarReg {ws.name}] Y/Z offsets_mm={offsets_mm}", flush=True)
    return offsets_mm


def _elastic_multiview_hull_l0(
    v_bl: np.ndarray,
    q0: np.ndarray,
    eval_views_hi: list[tuple[str, CameraModel, np.ndarray]],
    cav_mask: np.ndarray,
    *,
    max_shift_m: float = 0.042,
    steps: int = 8,
) -> np.ndarray:
    """Smooth cavity-protected biharmonic L0 silhouette adaptation conserving foot Y-span."""
    v = v_bl.copy()
    tris = quads_to_triangles(q0)
    n_v = len(v)
    a, b, D = edge_incidence(q0, n_v)
    L = (D.T @ D).tocsr()
    L2 = (L @ L).tocsr()
    base_v = v_bl.copy()

    # Conserve foot Y-span so elastic adaptation never stretches feet
    zmin, zmax = float(base_v[:, 2].min()), float(base_v[:, 2].max())
    bh = max(0.2, zmax - zmin)
    foot_m = base_v[:, 2] < (zmin + 0.075 * bh)

    for _ in range(int(steps)):
        rhs = np.zeros((n_v, 3), dtype=np.float64)
        w_data = np.zeros(n_v, dtype=np.float64)
        for vn, cam, m_t in eval_views_hi:
            if vn not in ("front", "west", "east"):
                continue
            h, w = m_t.shape
            m_u8 = m_t.astype(np.uint8)
            dist_out = cv2.distanceTransform(~m_u8, cv2.DIST_L2, 5).astype(np.float64)
            dist_in = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5).astype(np.float64)
            sdf = dist_out - dist_in
            gy, gx = np.gradient(sdf)
            gn = np.maximum(1e-6, np.hypot(gx, gy))
            gx /= gn
            gy /= gn

            tb, _ = rasterize_triangle_id_and_depth(v, tris, cam)
            hit = tb >= 0
            er = cv2.erode(hit.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
            bnd = hit & (~er)
            ys, xs = np.nonzero(bnd)
            if len(xs) < 24:
                continue
            if len(xs) > 1600:
                st = max(1, len(xs) // 1600)
                ys, xs = ys[::st], xs[::st]
            ppm = float(cam.px_per_m_ortho)
            tids = tb[ys, xs]
            vids = tris[tids]
            d_m = (sdf[ys, xs] + 0.5) / max(1.0, ppm)
            ok = np.abs(d_m) < 0.045
            if not np.any(ok):
                continue
            vids = vids[ok]
            d_m = d_m[ok]
            n2d_x, n2d_y = gx[ys[ok], xs[ok]], gy[ys[ok], xs[ok]]
            du = -d_m * n2d_x
            dv = +d_m * n2d_y
            shift_3d = du[:, None] * cam.right[None, :] + dv[:, None] * cam.up[None, :]
            if vn != "front":
                # Side profiles adapt depth Y only (never corrupt front X/Z or feet Y!)
                shift_3d[:, 0] = 0.0
                shift_3d[:, 2] = 0.0
                w_v = 0.45
            else:
                shift_3d[:, 1] = 0.0
                w_v = 0.85
            w_samp = w_v / (1.0 + (d_m / 0.015) ** 2)
            for k in range(3):
                vi = vids[:, k]
                if vn != "front":
                    keep = ~foot_m[vi]
                    vi = vi[keep]
                    sw = w_samp[keep]
                    sh = shift_3d[keep]
                else:
                    sw = w_samp
                    sh = shift_3d
                np.add.at(w_data, vi, sw / 3.0)
                np.add.at(rhs, vi, (sw[:, None] / 3.0) * sh)

        if float(w_data.max()) < 1e-4:
            break
        w_pin = np.full(n_v, 0.12, dtype=np.float64)
        w_pin[foot_m] = 6.0
        M = (16.0 * L + 18.0 * L2 + sparse.diags(w_data + w_pin + 1e-6)).tocsr()
        step_d = solve_spd_linear(M, rhs)
        step_d = np.clip(step_d, -0.008, 0.008)
        prop = v + 0.65 * step_d
        tot = prop - base_v
        tot_n = np.linalg.norm(tot, axis=1)
        if max_shift_m > 1e-6:
            sc_s = (max_shift_m * np.tanh(tot_n / max_shift_m)) / np.maximum(tot_n, 1e-8)
            prop = base_v + tot * sc_s[:, None]
        v = prop
        if np.any(cav_mask):
            v = follow_frozen_cavities(base_v, v, q0, cav_mask)
    return v


def _detect_front_glr_head_anchors_fit(
    adapter: GNMBodyAdapter,
    full_to_skin: np.ndarray,
    groups: dict[str, np.ndarray],
    rgb_full: np.ndarray,
    mask_full: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Reuse Stage-0 Front GLR head/face landmark detector when available (gracefully returns [] otherwise)."""
    try:
        from scripts.build_mara_gnm_multires_stage0 import detect_front_head_glr_anchors

        return detect_front_head_glr_anchors(adapter, full_to_skin, groups, rgb_full, mask_full, 240, 360)
    except Exception:
        return []


def _torch_refine_shape_and_pose(
    body: DifferentiableGNMBody,
    skin_vidx: np.ndarray,
    joint_names: tuple[str, ...],
    base_rv: np.ndarray,
    x_pose_init: np.ndarray,
    b_pcs_init: np.ndarray,
    body_pc_indices: list[int],
    skel_pc_indices: list[int],
    face_pc_indices: list[int],
    eval_views_t: list[tuple[str, CameraModel, torch.Tensor, torch.Tensor, float]],
    front_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    num_steps: int = 160,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Differentiable PyTorch Adam refinement over expanded body/skel/face modes + asymmetric pose."""
    idx_j = {name: i for i, name in enumerate(joint_names)}
    n_id = len(body.adapter.identity_names)
    beta_init = np.zeros(n_id, dtype=np.float32)
    for k, bi in enumerate(body_pc_indices[: len(b_pcs_init)]):
        beta_init[bi] = float(b_pcs_init[k])

    # Active identity indices: body_0..27 + skel_0..15 + face_0..15
    act_id = sorted(set(body_pc_indices) | set(skel_pc_indices) | set(face_pc_indices))
    act_id_t = torch.tensor(act_id, dtype=torch.long)

    # Subsample skin vertices for super-fast differentiable Chamfer/SDF loss (~3,800 evenly spaced skin verts)
    step_s = max(1, len(skin_vidx) // 3800)
    sub_local = np.arange(0, len(skin_vidx), step_s, dtype=np.int64)
    sub_local_t = torch.tensor(sub_local, dtype=torch.long)

    b_sub = torch.tensor(beta_init[act_id], dtype=torch.float32, requires_grad=True)
    rv0 = _build_symmetric_rotvecs(joint_names, base_rv, x_pose_init[4:]).numpy()
    # Asymmetric upper-body joint set (keep feet/ankles flat & knees straight so shoes/feet never curl!)
    asym_names = [
        "left_arm", "right_arm", "left_elbow", "right_elbow", "left_hand", "right_hand",
        "left_leg", "right_leg",
        "spine_1", "spine_2", "spine_3", "neck", "head",
    ]
    asym_idx = [idx_j[n] for n in asym_names if n in idx_j]
    asym_idx_t = torch.tensor(asym_idx, dtype=torch.long)
    rv_base_t = torch.from_numpy(rv0.astype(np.float32))
    rv_delta = torch.zeros((len(asym_idx), 3), dtype=torch.float32, requires_grad=True)

    # Pairs for soft left-right arm/elbow/leg symmetry regularization
    sym_pairs = []
    for ln, rn in (("left_arm", "right_arm"), ("left_elbow", "right_elbow"), ("left_leg", "right_leg")):
        if ln in asym_names and rn in asym_names:
            sym_pairs.append((asym_names.index(ln), asym_names.index(rn)))

    sc_t = torch.tensor(float(x_pose_init[0]), dtype=torch.float32, requires_grad=True)
    tr_t = torch.tensor(x_pose_init[1:4].astype(np.float32), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [b_sub], "lr": 0.055},
            {"params": [rv_delta], "lr": 0.0075},
            {"params": [sc_t], "lr": 0.0035},
            {"params": [tr_t], "lr": 0.0025},
        ]
    )

    skin_vidx_t = torch.tensor(skin_vidx, dtype=torch.long)
    front_cam = next((c for vn, c, _, _, _ in eval_views_t if vn == "front"), None)

    for step in range(int(num_steps)):
        opt.zero_grad()
        beta_full = torch.zeros(n_id, dtype=torch.float32)
        beta_full = beta_full.index_copy(0, act_id_t, torch.clamp(b_sub, -3.5, 3.5))
        rv_full = rv_base_t.index_add(0, asym_idx_t, torch.clamp(rv_delta, -0.40, 0.40))

        v_rest, j_rest = body.evaluate_neutral(beta_full)
        v_yup = body.pose_lbs(v_rest, j_rest, rv_full)[skin_vidx_t]
        v_bl = gnm_yup_to_blender_zup_torch(v_yup)
        z_mid = 0.5 * (v_bl[:, 2].min() + v_bl[:, 2].max())
        v_bl_c = v_bl.clone()
        v_bl_c[:, 2] = v_bl[:, 2] - z_mid
        v_w = v_bl_c * torch.clamp(sc_t, 0.72, 1.45) + tr_t.unsqueeze(0)
        v_sub = v_w[sub_local_t]

        loss = torch.tensor(0.0, dtype=torch.float32)
        for vn, cam, sdf_grid, bnd_uv_t, wt in eval_views_t:
            h_v, w_v = sdf_grid.shape[2], sdf_grid.shape[3]
            right_t = torch.tensor(cam.right, dtype=torch.float32)
            up_t = torch.tensor(cam.up, dtype=torch.float32)
            tgt_t = torch.tensor(cam.cam_pos, dtype=torch.float32)
            ppm = float(cam.px_per_m_ortho)
            rel = v_sub - tgt_t.unsqueeze(0)
            u = ppm * (rel @ right_t) + float(cam.cx)
            v_px = -ppm * (rel @ up_t) + float(cam.cy)

            # 1. Forward containment: penalize vertices spilling outside SDF > 0 (smooth softplus)
            gx = 2.0 * (u / max(1.0, float(w_v - 1))) - 1.0
            gy = 2.0 * (v_px / max(1.0, float(h_v - 1))) - 1.0
            grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
            sdf_samp = F.grid_sample(sdf_grid, grid, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            spill_loss = F.relu(sdf_samp + 0.002).mean() * 14.0

            # 2. Reverse target-boundary coverage: pull nearest mesh vertex to each target boundary pixel
            uv_sub = torch.stack([u, v_px], dim=-1)
            dmat = torch.cdist(bnd_uv_t, uv_sub)  # (K, M)
            rev_loss = (dmat.min(dim=1).values / float(max(h_v, w_v))).mean() * 10.0

            loss = loss + float(wt) * (spill_loss + rev_loss)

        # Front 512px GLR head/face landmark loss
        if front_cam is not None and front_anchors:
            right_t = torch.tensor(front_cam.right, dtype=torch.float32)
            up_t = torch.tensor(front_cam.up, dtype=torch.float32)
            tgt_t = torch.tensor(front_cam.cam_pos, dtype=torch.float32)
            ppm = float(front_cam.px_per_m_ortho)
            for a_i, a_uv, a_w in front_anchors:
                ok = (a_i >= 0) & (a_i < len(skin_vidx)) & (a_w > 0.1)
                if int(ok.sum()) < 4:
                    continue
                ai_t = torch.tensor(a_i[ok], dtype=torch.long)
                auv_t = torch.tensor(a_uv[ok], dtype=torch.float32)
                aw_t = torch.tensor(a_w[ok], dtype=torch.float32)
                rel_a = v_w[ai_t] - tgt_t.unsqueeze(0)
                ua = ppm * (rel_a @ right_t) + float(front_cam.cx)
                va = -ppm * (rel_a @ up_t) + float(front_cam.cy)
                err_a = ((ua - auv_t[:, 0]) ** 2 + (va - auv_t[:, 1]) ** 2) / (float(front_cam.height) ** 2)
                loss = loss + 3.0 * (aw_t * err_a).mean()

        # Regularize identity modes, joint excursions, and left-right pose asymmetry
        sym_loss = torch.tensor(0.0, dtype=torch.float32)
        for li_p, ri_p in sym_pairs:
            # Mirror Y and Z components between left & right joints
            dl = rv_delta[li_p]
            dr = rv_delta[ri_p]
            sym_loss = sym_loss + (dl[0] - dr[0]) ** 2 + (dl[1] + dr[1]) ** 2 + (dl[2] + dr[2]) ** 2
        loss = loss + 0.006 * (b_sub ** 2).mean() + 0.04 * (rv_delta ** 2).mean() + 0.35 * sym_loss
        loss.backward()
        opt.step()

    beta_out = beta_init.copy()
    with torch.no_grad():
        beta_out[act_id] = torch.clamp(b_sub, -3.5, 3.5).cpu().numpy()
        rv_out = rv_base_t.index_add(0, asym_idx_t, torch.clamp(rv_delta, -0.40, 0.40)).cpu().numpy()
        sc_out = float(torch.clamp(sc_t, 0.72, 1.45).item())
        tr_out = tr_t.cpu().numpy().astype(np.float64)
    return beta_out, rv_out, sc_out, tr_out


def fit_shape_and_pose(
    ws: Path,
    *,
    work_w: int = 240,
    work_h: int = 360,
    num_body_pcs: int = 28,
    write_inspection_sheet: bool = True,
) -> dict:
    """Fit GNM Body v4 identity shape + asymmetric pose + elastic hull/ear registration."""
    t0 = time.perf_counter()
    ws = Path(ws).resolve()
    maps_dir = ws / "maps"
    views_dir = ws / "views"
    insp_dir = ws / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)

    clean_workspace_floor_shadows(ws)

    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}
    q_keep = np.all(skin_mask[adapter.quads], axis=1)
    q0 = full_to_skin[adapter.quads[q_keep]].astype(np.int32)
    tris_skin = quads_to_triangles(q0)
    cav_mask = (groups.get("mouth_sock", np.zeros(len(skin_vidx))) > 0.5) | (groups.get("skin_exterior", np.ones(len(skin_vidx))) < 0.5)

    body = DifferentiableGNMBody(device="cpu")
    joint_names = tuple(adapter.control_joint_names)
    body_pc_indices = [i for i, n in enumerate(adapter.identity_names) if n.startswith("body_")][: int(num_body_pcs)]
    skel_pc_indices = [i for i, n in enumerate(adapter.identity_names) if n.startswith("skel_")][:16]
    face_pc_indices = [i for i, n in enumerate(adapter.identity_names) if n.startswith("face_")][:16]
    base_rv = build_makehuman_pose_rotvecs(joint_names).numpy()

    cams_src = json.loads((ws / "cameras.json").read_text())
    w, h = int(work_w), int(work_h)
    diag_px = float(np.hypot(w, h))

    raw_masks_s: dict[str, np.ndarray] = {}
    for vn in ("front", "west", "east", "back"):
        mp = maps_dir / f"{vn}_mask.png"
        if mp.is_file() and vn in cams_src:
            m = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8) > 127
            raw_masks_s[vn] = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127

    def _mask_bbox_wh_and_centered(m_in: np.ndarray) -> tuple[float, float, np.ndarray]:
        ys_i, xs_i = np.nonzero(m_in)
        if len(xs_i) < 50:
            return 0.0, 0.0, np.zeros_like(m_in)
        bw = float(xs_i.max() - xs_i.min() + 1)
        bh = float(ys_i.max() - ys_i.min() + 1)
        cx_i = 0.5 * float(xs_i.min() + xs_i.max())
        cy_i = 0.5 * float(ys_i.min() + ys_i.max())
        M = np.array([[1.0, 0.0, 0.5 * w - cx_i], [0.0, 1.0, 0.5 * h - cy_i]], dtype=np.float32)
        shifted = cv2.warpAffine(m_in.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST) > 127
        return bw, bh, shifted

    f_bw, _, f_cent = _mask_bbox_wh_and_centered(raw_masks_s["front"]) if "front" in raw_masks_s else (0.0, 0.0, np.zeros((h, w), dtype=bool))

    eval_views: list[tuple[str, CameraModel, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for vn, wt in [("front", 0.48), ("west", 0.19), ("east", 0.19), ("back", 0.14)]:
        if vn not in raw_masks_s:
            continue
        m_s = raw_masks_s[vn]
        if vn in ("west", "east") and f_bw > 10.0:
            s_bw, _, s_cent = _mask_bbox_wh_and_centered(m_s)
            w_ratio = s_bw / max(1.0, f_bw)
            ov_iou = float((s_cent & f_cent).sum()) / max(1, int((s_cent | f_cent).sum()))
            if w_ratio > 0.78 and ov_iou > 0.72:
                print(
                    f"[GNM Shape+Pose Fit] Skipping collapsed side view '{vn}' "
                    f"(width_ratio={w_ratio:.2f}, front_overlap_iou={ov_iou:.2f})",
                    flush=True,
                )
                continue
        cam_d = dict(cams_src[vn]["camera"])
        cam = CameraModel.from_orbit_dict(cam_d, width=w, height=h)
        if vn in ("west", "east") and int(m_s.sum()) > 100:
            ys_m, xs_m = np.nonzero(m_s)
            ym0, ym1 = int(ys_m.min()), int(ys_m.max())
            core = (ys_m >= ym0 + 0.18 * (ym1 - ym0)) & (ys_m <= ym0 + 0.72 * (ym1 - ym0))
            if int(core.sum()) > 50:
                cx_m = float(np.median(xs_m[core]))
                cy_m = float(0.5 * (ym0 + ym1))
                du_m = (cx_m - cam.cx) / max(1.0, float(cam.px_per_m_ortho))
                dv_m = (cy_m - cam.cy) / max(1.0, float(cam.px_per_m_ortho))
                t_bl = np.asarray(cam_d.get("target_blender_m", [0.0, 0.0, 0.0]), dtype=np.float64)
                t_bl = t_bl - du_m * cam.right + dv_m * cam.up
                cam_d["target_blender_m"] = [float(t_bl[0]), float(t_bl[1]), float(t_bl[2])]
                cam_d.pop("target_gltf_m", None)
                cam = CameraModel.from_orbit_dict(cam_d, width=w, height=h)
        dt_out = cv2.distanceTransform((~m_s).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / diag_px
        dt_in = cv2.distanceTransform(m_s.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / diag_px
        eval_views.append((vn, cam, m_s, dt_out, dt_in, wt))

    if eval_views:
        w_tot = sum(ev[5] for ev in eval_views)
        eval_views = [(vn, cam, m_s, dt_out, dt_in, wt / w_tot) for (vn, cam, m_s, dt_out, dt_in, wt) in eval_views]
    if not eval_views:
        raise RuntimeError(f"No masks found in {maps_dir}")

    betas_full = np.zeros(len(adapter.identity_names), dtype=np.float32)

    def eval_mesh_bl(x_pose: np.ndarray, b_pcs: np.ndarray | None = None, *, beta_override: np.ndarray | None = None, rv_override: np.ndarray | None = None) -> np.ndarray:
        sc, dx, dy, dz = float(x_pose[0]), float(x_pose[1]), float(x_pose[2]), float(x_pose[3])
        if beta_override is not None:
            b_vec = beta_override.astype(np.float32)
        else:
            b_vec = betas_full.copy()
            if b_pcs is not None:
                for k, b_idx in enumerate(body_pc_indices[: len(b_pcs)]):
                    b_vec[b_idx] = float(np.clip(b_pcs[k], -4.5, 4.5))
        rv = torch.from_numpy(rv_override.astype(np.float32)) if rv_override is not None else _build_symmetric_rotvecs(joint_names, base_rv, x_pose[4:])
        with torch.no_grad():
            v_rest, j_rest = body.evaluate_neutral(torch.tensor(b_vec, dtype=torch.float32))
            v_yup = body.pose_lbs(v_rest, j_rest, rv).detach().cpu().numpy().astype(np.float64)[skin_vidx]
        v_bl = gnm_yup_to_blender_zup_np(v_yup)
        z_mid = 0.5 * (float(v_bl[:, 2].min()) + float(v_bl[:, 2].max()))
        v_bl[:, 2] -= z_mid
        return v_bl * sc + np.array([dx, dy, dz], dtype=np.float64)

    def eval_iou_loss(v_bl: np.ndarray) -> float:
        tot = 0.0
        for _, cam, m_t, dt_out, dt_in, wt in eval_views:
            tb, _ = rasterize_triangle_id_and_depth(v_bl, tris_skin, cam)
            hit = tb >= 0
            inter = int((hit & m_t).sum())
            union = max(1, int((hit | m_t).sum()))
            iou_loss = 1.0 - float(inter) / float(union)
            spill_d = float(dt_out[hit].mean()) if np.any(hit) else 0.5
            miss_m = m_t & (~hit)
            miss_d = float(dt_in[miss_m].mean()) if np.any(miss_m) else 0.0
            tot += wt * (iou_loss + 1.8 * (spill_d + miss_d))
        return float(tot)

    # ---- Stage 1A: 5 Pose Seeds + Scale Sweep ----
    def loss_pose(x: np.ndarray) -> float:
        if not (0.72 <= x[0] <= 1.45) or abs(x[1]) > 0.18 or abs(x[2]) > 0.18 or abs(x[3]) > 0.24:
            return 10.0
        v_bl = eval_mesh_bl(x, None)
        reg = 1e-5 * float(np.sum((x[10:13] - np.array([4.0, 6.0, -4.0])) ** 2))
        return eval_iou_loss(v_bl) + reg

    seeds = [
        np.array([1.02, 0.0, 0.0, 0.0, 0.0, -24.0, 2.0, 0.0, -14.0, 0.0, 8.0, 14.0, 0.0, -3.5], dtype=np.float64),     # spiral_open_a
        np.array([1.02, 0.0, 0.0, 0.0, 0.0, -5.0, -12.0, 4.0, -5.0, 14.0, 0.0, 0.0, 0.0, -3.5], dtype=np.float64),       # relaxed_a_pose
        np.array([1.02, 0.0, 0.0, 0.0, 0.0, -32.0, -10.0, 8.0, -12.0, 80.0, 8.0, 10.0, -4.0, -3.5], dtype=np.float64),   # makehuman_forward_w
        np.array([1.04, 0.0, 0.0, 0.0, 10.0, -18.0, -36.0, 15.0, -25.0, 112.0, 0.0, 5.0, -10.0, -2.0], dtype=np.float64),# tucked_elbow_w
        np.array([1.02, 0.0, 0.0, 0.0, 0.0, 0.0, 44.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0], dtype=np.float64),           # neutral_t_pose
    ]
    best_x = seeds[0].copy()
    best_l = 1e9
    for sd in seeds:
        for sc_try in (0.88, 0.98, 1.06, 1.16, 1.26):
            cand = sd.copy()
            cand[0] = sc_try
            lc = loss_pose(cand)
            if lc < best_l:
                best_l = lc
                best_x = cand

    res_p = minimize(loss_pose, x0=best_x, method="Powell", options={"maxiter": 5, "maxfev": 380, "xtol": 0.4, "ftol": 1e-3})
    x_pose_opt = res_p.x if res_p.fun < best_l else best_x

    # Coarse Powell shape init on top 12 body PCs
    b_init = np.zeros(min(12, len(body_pc_indices)), dtype=np.float64)

    def loss_shape(z: np.ndarray) -> float:
        x_try = x_pose_opt.copy()
        x_try[:4] = z[:4]
        b_try = z[4:]
        if not (0.72 <= x_try[0] <= 1.45) or abs(x_try[1]) > 0.18 or abs(x_try[2]) > 0.18 or abs(x_try[3]) > 0.24:
            return 10.0
        if float(np.max(np.abs(b_try))) > 4.5:
            return 10.0
        v_bl = eval_mesh_bl(x_try, b_try)
        return eval_iou_loss(v_bl) + 0.0010 * float(np.mean(b_try ** 2))

    z0 = np.concatenate([x_pose_opt[:4], b_init])
    res_s = minimize(loss_shape, x0=z0, method="Powell", options={"maxiter": 4, "maxfev": 280, "xtol": 0.15, "ftol": 1e-3})
    z_opt = res_s.x if res_s.fun < loss_shape(z0) else z0
    x_pose_opt[:4] = z_opt[:4]
    b_powell = np.clip(z_opt[4:], -4.5, 4.5)
    rv_powell = _build_symmetric_rotvecs(joint_names, base_rv, x_pose_opt[4:]).numpy()
    beta_powell = betas_full.copy()
    for k, b_idx in enumerate(body_pc_indices[: len(b_powell)]):
        beta_powell[b_idx] = float(b_powell[k])
    v_powell = eval_mesh_bl(x_pose_opt, beta_override=beta_powell, rv_override=rv_powell)
    l_powell = eval_iou_loss(v_powell)

    # ---- Stage 1B: Differentiable PyTorch Adam over body_0..27, skel_0..15, face_0..15 + Asymmetric Pose ----
    eval_views_t: list[tuple[str, CameraModel, torch.Tensor, torch.Tensor, float]] = []
    for vn, cam, m_t, dt_out, dt_in, wt in eval_views:
        sdf_np = (dt_out - dt_in).astype(np.float32)
        sdf_t = torch.from_numpy(sdf_np).view(1, 1, h, w)
        bnd_u8 = m_t.astype(np.uint8)
        m_bnd = m_t & (~(cv2.erode(bnd_u8, np.ones((3, 3), np.uint8), iterations=1) > 0))
        by, bx = np.nonzero(m_bnd)
        if len(bx) > 360:
            st = max(1, len(bx) // 360)
            by, bx = by[::st], bx[::st]
        bnd_uv_t = torch.tensor(np.column_stack([bx, by]), dtype=torch.float32) if len(bx) else torch.zeros((1, 2), dtype=torch.float32)
        eval_views_t.append((vn, cam, sdf_t, bnd_uv_t, wt))

    front_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if (views_dir / "front.png").is_file() and (maps_dir / "front_mask.png").is_file():
        rgb_f = np.asarray(Image.open(views_dir / "front.png").convert("RGB"), dtype=np.uint8)
        mask_f = np.asarray(Image.open(maps_dir / "front_mask.png").convert("L"), dtype=np.uint8) > 127
        front_anchors = _detect_front_glr_head_anchors_fit(adapter, full_to_skin, groups, rgb_f, mask_f)

    try:
        beta_adam, rv_adam, sc_adam, tr_adam = _torch_refine_shape_and_pose(
            body, skin_vidx, joint_names, base_rv, x_pose_opt, b_powell,
            body_pc_indices, skel_pc_indices, face_pc_indices,
            eval_views_t, front_anchors, num_steps=160,
        )
        x_adam = x_pose_opt.copy()
        x_adam[0] = sc_adam
        x_adam[1:4] = tr_adam
        v_adam = eval_mesh_bl(x_adam, beta_override=beta_adam, rv_override=rv_adam)
        l_adam = eval_iou_loss(v_adam)
    except Exception as exc:
        print(f"[GNM Shape+Pose Fit] PyTorch Adam refine skipped ({exc}); using Powell result.", flush=True)
        l_adam = 1e9

    if l_adam < l_powell:
        betas_full = beta_adam
        rv_opt = rv_adam
        x_pose_opt = x_adam
        v_lbs_bl = v_adam
        fit_winner = "adam"
    else:
        betas_full = beta_powell
        rv_opt = rv_powell
        v_lbs_bl = v_powell
        fit_winner = "powell"

    # ---- Stage 1C: Smooth Cavity-Protected Biharmonic L0 Elastic Hull + Profile Ear Registration ----
    eval_hi = [(vn, cam, m_t) for (vn, cam, m_t, _, _, _) in eval_views]
    v_fit_bl = _elastic_multiview_hull_l0(v_lbs_bl, q0, eval_hi, cav_mask, max_shift_m=0.042, steps=8)
    eval_names = {vn for vn, *_ in eval_views}
    v_fit_bl, ear_offsets_mm = _register_ears_to_profiles(
        v_fit_bl, q0, groups, cams_src, maps_dir, eval_names, cav_mask
    )
    elastic_delta_bl = (v_fit_bl - v_lbs_bl).astype(np.float64)

    tiles = []
    ious = {}
    for vn, cam, m_t, _, _, _ in eval_views:
        tb, _ = rasterize_triangle_id_and_depth(v_fit_bl, tris_skin, cam)
        hit = tb >= 0
        iou = float((hit & m_t).sum()) / max(1, int((hit | m_t).sum()))
        ious[vn] = round(iou, 4)
        if write_inspection_sheet and (views_dir / f"{vn}.png").is_file():
            ph = cv2.resize(np.asarray(Image.open(views_dir / f"{vn}.png").convert("RGB")), (w, h), interpolation=cv2.INTER_AREA)
            ov = (ph.astype(np.float32) * 0.55).astype(np.uint8)
            ov[hit & m_t] = np.clip(ov[hit & m_t].astype(np.int32) + np.array([0, 95, 25]), 0, 255).astype(np.uint8)
            ov[m_t & ~hit] = np.clip(ov[m_t & ~hit].astype(np.int32) + np.array([150, 20, 20]), 0, 255).astype(np.uint8)
            ov[hit & ~m_t] = np.clip(ov[hit & ~m_t].astype(np.int32) + np.array([25, 65, 165]), 0, 255).astype(np.uint8)
            card = np.full((h + 24, w, 3), 18, dtype=np.uint8)
            card[24:] = ov
            pil = Image.fromarray(card)
            ImageDraw.Draw(pil).text((6, 5), f"{vn} IoU={iou:.3f}", fill=(240, 244, 248))
            tiles.append(np.asarray(pil))

    if write_inspection_sheet and tiles:
        Image.fromarray(np.concatenate(tiles, axis=1)).save(insp_dir / "gnm_pose_fit_check.png")

    v_fit_yup = blender_zup_to_gnm_yup_np(v_fit_bl)
    mesh = trimesh.Trimesh(vertices=v_fit_yup, faces=tris_skin, process=False)
    for fname in ("mannequin_pose_fitted.glb", "mannequin_makehuman.glb"):
        mesh.export(str(ws / fname))

    np.savez(
        ws / "gnm_pose_fit.npz",
        body_identity=betas_full,
        rotvecs=rv_opt,
        scale=np.array([x_pose_opt[0]], dtype=np.float64),
        dx=np.array([x_pose_opt[1]], dtype=np.float64),
        dy=np.array([x_pose_opt[2]], dtype=np.float64),
        dz=np.array([x_pose_opt[3]], dtype=np.float64),
        params=x_pose_opt,
        elastic_delta_bl=elastic_delta_bl,
    )
    info = {
        "t_s": round(time.perf_counter() - t0, 1),
        "winner": fit_winner,
        "loss_powell": round(l_powell, 4),
        "loss_adam": round(l_adam, 4) if l_adam < 1e8 else None,
        "ious": ious,
        "scale": round(float(x_pose_opt[0]), 4),
        "beta_norm": round(float(np.linalg.norm(betas_full)), 3),
        "ear_reg_mm": ear_offsets_mm,
        "elastic_max_mm": round(float(np.linalg.norm(elastic_delta_bl, axis=1).max() * 1000.0), 1),
    }
    print(f"[GNM Shape+Pose Fit] {ws.name}: {info}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit GNM Body v4 identity shape + asymmetric pose + elastic ears to any character workspace.")
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--work-w", type=int, default=240)
    ap.add_argument("--work-h", type=int, default=360)
    ap.add_argument("--num-body-pcs", type=int, default=28)
    ap.add_argument("--sealed", action="store_true", help="Do not write visual preview PNGs (for sealed holdout characters)")
    args = ap.parse_args()
    fit_shape_and_pose(
        args.workspace,
        work_w=args.work_w,
        work_h=args.work_h,
        num_body_pcs=args.num_body_pcs,
        write_inspection_sheet=not bool(args.sealed),
    )


if __name__ == "__main__":
    main()
