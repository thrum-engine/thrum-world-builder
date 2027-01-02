"""100% Character-Agnostic End-to-End 10-View Ray-Locked Sculpt Pipeline CLI.

Runs the identical generic pipeline for ANY character workspace containing:
  - `<workspace>/views/{front,front_west,front_east,above,below,west,east,back_west,back_east,back}.png`
  - `<workspace>/maps/{view}_{mask,normal,depth}.png`
  - `<workspace>/cameras.json` (nominal 10-view guide cameras)

Stages:
  1. GNM Body v4 Identity Shape + 13-DOF Symmetric Pose Fit -> `mannequin_pose_fitted.glb`
  2. 10-View 5-DOF Rigid Orthographic Camera Solve -> `solved_cameras.json`
  3. Stage 0 (Front, 0 deg) Pure-Quad Multires Sculpt (508k verts) + 3D Spherical Eyeballs + LidMargins
  4. Stages 1..9 Spiral-Backward Carbon Hard-Subspace Gauss-Newton Ray-Locked Sculpt
  5. Hardened Empirical Audit (`audit_cli.py --gate-profile grind`) + Optional Sculpt Inspector Publish

Supports `--sealed` for zero-shot holdout characters (runs identical math, writes only JSON metrics,
never emits visual inspection sheets).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fit_character_gnm_shape_pose import (
    clean_workspace_floor_shadows,
    fit_shape_and_pose,
    register_mannequin_ears_to_solved_cameras,
)
from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from thrum_pipeline.sculpt.clay_body import (
    _build_eye_lid_margins,
    _enforce_globe_clearance,
    _fit_flush_eyeball_globes,
    _seat_eyeballs_flush,
    _unfold_lbs_joint_creases,
    detect_front_head_glr_anchors,
    export_clay_glb,
)
from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.normal_depth import (
    calibrate_normal_map_to_ortho,
    decode_normal_map,
    encode_normal_map,
)
from thrum_pipeline.sculpt.people_locks import (
    auto_orient_normal_map,
    blender_zup_to_gnm_yup_np,
    compute_people_freedom_mask,
    gnm_yup_to_blender_zup_np,
)
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    ViewSensor,
    catmull_clark_operator,
    compute_vertex_normals,
    feather_protection_mask,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
    refine_coarse_quads_conformal,
    smooth_ramp,
    unit_vectors,
)
from thrum_pipeline.sculpt.universal_sculpt import (
    SingleViewSculptConfig,
    SpiralViewSculptConfig,
    sculpt_single_view_universal,
    sculpt_spiral_view_universal,
)
from thrum_pipeline.verify.sculpt_fidelity.audit_cli import run_sculpt_audit

INSPECTOR_ROOT = ROOT / "web" / "public" / "sculpt-inspector"

STAGE_ORDER: list[tuple[str, str]] = [
    ("front", "Front (0°)"),
    ("west", "West Profile (+90°)"),
    ("east", "East Profile (-90°)"),
    ("back", "Back (180°)"),
    ("front_west", "Front West (+45°)"),
    ("front_east", "Front East (-45°)"),
    ("back_west", "Back West (+135°)"),
    ("back_east", "Back East (-135°)"),
    ("above", "Above (+28°)"),
    ("below", "Below (-22°)"),
]


SHEET_ORDER: list[str] = [
    "front", "front_west", "front_east", "above", "below",
    "west", "east", "back_west", "back_east", "back",
]


def render_turnaround_clay_sheet(
    v_bl: np.ndarray,
    quads: np.ndarray,
    solved: dict[str, Any],
    out_path: Path,
    *,
    title: str = "10-View Spiral Ray-Locked Sculpt Clay",
) -> None:
    """Render a labeled 2x5 clay turnaround proof sheet across all 10 calibrated views."""
    tris = quads_to_triangles(quads).astype(np.int32)
    vn = compute_vertex_normals(v_bl, quads)
    l_key = unit_vectors(np.array([[0.38, 0.36, 0.85]]))[0]
    tiles = []
    for vn_name in SHEET_ORDER:
        cd = dict(solved["views"][vn_name]["camera"])
        if "target_blender_m" not in cd and "target_gltf_m" in cd:
            tg = cd["target_gltf_m"]
            cd["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
        w, h = 360, 536
        cam = CameraModel.from_orbit_dict(cd, width=w, height=h)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, tris, cam)
        img = np.full((h, w, 3), (24, 28, 34), dtype=np.uint8)
        hit = tb >= 0
        if hit.any():
            tv = tris[tb[hit]]
            nw = unit_vectors(vn[tv[:, 0]] + vn[tv[:, 1]] + vn[tv[:, 2]])
            nc = unit_vectors(cam.world_normals_to_cam(nw))
            sh = np.clip(0.18 + 0.82 * np.maximum(0.0, nc @ l_key), 0.0, 1.0)
            img[hit] = (sh[:, None] * 235.0).astype(np.uint8)
        cv2.putText(img, vn_name, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
        tiles.append(img)
    grid = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])])
    hdr = np.full((36, grid.shape[1], 3), (18, 22, 26), dtype=np.uint8)
    cv2.putText(hdr, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 238, 245), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([hdr, grid])).save(out_path)


def solve_view_against_mannequin(
    v_bl: np.ndarray,
    f_all: np.ndarray,
    vn_bl: np.ndarray,
    vname: str,
    init_az: float,
    init_el: float,
    base_ortho: float,
    mask_full: np.ndarray,
    n_cam_full: np.ndarray,
) -> tuple[dict, dict]:
    """Solve 5-DOF rigid orthographic camera against the COMPLETE closed 3D mannequin."""
    ws, hs = 360, 540
    m_s = cv2.resize(mask_full.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    n_s = cv2.resize(n_cam_full.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    n_s /= np.maximum(1e-6, np.linalg.norm(n_s, axis=-1, keepdims=True))

    if vname == "front":
        cd = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": 0.0,
            "elevation_deg": 0.0,
            "distance_m": 4.0,
            "ortho_scale_m": base_ortho,
            "focal_mm": 85.0,
            "target_blender_m": [0.0, 0.0, 0.0],
            "target_gltf_m": [0.0, 0.0, 0.0],
            "width": mask_full.shape[1],
            "height": mask_full.shape[0],
        }
        cam = CameraModel.from_orbit_dict(cd, width=ws, height=hs)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, f_all, cam)
        hit = tb >= 0
        iou = float((hit & m_s).sum()) / max(1, int((hit | m_s).sum()))
        return cd, {"iou": round(iou, 4), "med_deg": 0.0, "clamped": False}

    # Wide, physically sensible bounds around each nominal turnaround angle
    if vname in ("above", "below"):
        az_lo, az_hi = -12.0, 12.0
        el_lo, el_hi = (2.0, 42.0) if vname == "above" else (-42.0, -2.0)
        az_grid = np.array([-4.0, 0.0, 4.0])
        el_grid = np.linspace(el_lo + 2.0, el_hi - 2.0, 9)
    elif vname == "back":
        az_lo, az_hi = 165.0, 195.0
        el_lo, el_hi = -6.0, 6.0
        az_grid = np.linspace(170.0, 190.0, 5)
        el_grid = np.array([0.0])
    elif vname in ("west", "east"):
        az_lo, az_hi = init_az - 20.0, init_az + 20.0
        el_lo, el_hi = -6.0, 6.0
        az_grid = np.linspace(az_lo + 2.0, az_hi - 2.0, 9)
        el_grid = np.array([0.0])
    else:
        # 3/4 obliques (front_west, front_east, back_west, back_east): search full ±36 deg window!
        az_lo, az_hi = init_az - 36.0, init_az + 36.0
        el_lo, el_hi = -8.0, 8.0
        az_grid = np.linspace(az_lo + 2.0, az_hi - 2.0, 13)
        el_grid = np.array([0.0])

    # Precompute torso+head core weight mask (y_frac < 0.88, ignore arms-only edge drift when finding yaw)
    def eval_x(x):
        az = float(np.clip(x[0], az_lo, az_hi))
        el = float(np.clip(x[1], el_lo, el_hi))
        sf = float(np.clip(x[2], 0.90, 1.12))
        tx = float(np.clip(x[3], -0.08, 0.08))
        tz = float(np.clip(x[4], -0.08, 0.08))
        az_r = np.deg2rad(az)
        el_r = np.deg2rad(el)
        # Translate target along camera right & world up so horizontal alignment works at ALL azimuths (incl. ±90°!)
        c_right = np.array([np.cos(az_r), np.sin(az_r), 0.0], dtype=np.float64)
        tb = c_right * tx + np.array([0.0, 0.0, tz], dtype=np.float64)
        tg = np.array([tb[0], tb[2], -tb[1]], dtype=np.float64)
        cd = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": az,
            "elevation_deg": el,
            "distance_m": 4.0,
            "ortho_scale_m": base_ortho * sf,
            "focal_mm": 85.0,
            "target_blender_m": tb.tolist(),
            "target_gltf_m": tg.tolist(),
            "width": mask_full.shape[1],
            "height": mask_full.shape[0],
        }
        cam = CameraModel.from_orbit_dict(cd, width=ws, height=hs)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, f_all, cam)
        hit = tb >= 0
        both = hit & m_s
        n_both = int(both.sum())
        if n_both < 300:
            return 200.0, cd, {"iou": 0.0, "med_deg": 99.0}
        iou = float(n_both) / max(1, int((hit | m_s).sum()))
        hy, hx = np.nonzero(both)
        tv = f_all[tb[hy, hx]]
        nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
        sn = unit_vectors(cam.world_normals_to_cam(nw))
        nr = n_s[hy, hx]
        core = (sn[:, 2] > 0.25) & (nr[:, 2] > 0.25)
        if np.any(core):
            ang = np.rad2deg(np.arccos(np.clip(np.sum(sn[core] * nr[core], axis=-1), -1.0, 1.0)))
            med = float(np.median(ang))
        else:
            med = 45.0
        # Jointly optimize silhouette overlap + surface normal orientation agreement
        loss = 0.85 * med + 60.0 * (1.0 - iou) + 8.0 * abs(sf - 1.0)
        return loss, cd, {"iou": round(iou, 4), "med_deg": round(med, 2)}

    best_x = np.array([init_az, init_el, 1.0, 0.0, 0.0], dtype=np.float64)
    best_l = 1e9
    for a in az_grid:
        for e in el_grid:
            cand = np.array([a, e, 1.0, 0.0, 0.0])
            lv, _, _ = eval_x(cand)
            if lv < best_l:
                best_l = lv
                best_x = cand

    step_vec = np.array([
        4.0 if vname not in ("above", "below") else 2.0,
        3.0 if vname in ("above", "below") else 1.5,
        0.03,
        0.04,
        0.04,
    ], dtype=np.float64)
    simplex = np.tile(best_x, (len(best_x) + 1, 1))
    for k in range(len(best_x)):
        simplex[k + 1, k] += step_vec[k]

    res = minimize(
        lambda x: eval_x(x)[0],
        x0=best_x,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 140, "xatol": 0.1, "fatol": 0.02},
    )
    _, best_cd, best_st = eval_x(res.x)
    az_f, el_f = best_cd["azimuth_deg"], best_cd["elevation_deg"]
    clamped = (
        abs(az_f - az_lo) < 0.2
        or abs(az_f - az_hi) < 0.2
        or (vname in ("above", "below") and (abs(el_f - el_lo) < 0.2 or abs(el_f - el_hi) < 0.2))
    )
    best_st["clamped"] = bool(clamped)
    return best_cd, best_st


def _load_character_gnm_reference_pose(
    ws: Path,
    adapter: GNMBodyAdapter,
    skin_vidx: np.ndarray,
    skin_bl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load THIS character's own full-GNM posed reference (`full_yup`, `rest_skin_bl`) from `<ws>/gnm_pose_fit.npz`.

    Never loads another character's `.npz`, ensuring eyes, mouth interiors, and LBS crease-unfold
    rest lengths match this exact character's body proportions and scale!
    """
    import torch

    fit_p = Path(ws) / "gnm_pose_fit.npz"
    if not fit_p.is_file():
        raise FileNotFoundError(f"Missing character pose/shape fit checkpoint: {fit_p}")
    fit = np.load(fit_p)
    betas = np.asarray(fit["body_identity"], dtype=np.float32)
    rv = np.asarray(fit["rotvecs"], dtype=np.float32)
    body = DifferentiableGNMBody(device="cpu")
    with torch.no_grad():
        v_rest, j_rest = body.evaluate_neutral(torch.from_numpy(betas))
        v_posed_yup = body.pose_lbs(v_rest, j_rest, torch.from_numpy(rv)).detach().cpu().numpy().astype(np.float64)
        v_rest_skin_bl_raw = gnm_yup_to_blender_zup_np(v_rest.detach().cpu().numpy().astype(np.float64)[skin_vidx])

    v_posed_bl = gnm_yup_to_blender_zup_np(v_posed_yup)
    p_skin = v_posed_bl[skin_vidx]
    # Exact similarity alignment `(scale, translation)` from posed GNM skin onto `skin_bl`
    # (captures both initial fit scale and any `solve_cameras_generic` alignment update!)
    c_p = np.median(p_skin, axis=0)
    c_s = np.median(skin_bl, axis=0)
    span_p = float(np.percentile(p_skin[:, 2], 98) - np.percentile(p_skin[:, 2], 2))
    span_s = float(np.percentile(skin_bl[:, 2], 98) - np.percentile(skin_bl[:, 2], 2))
    sc_al = span_s / max(1e-6, span_p)
    v_full_al_bl = (v_posed_bl - c_p[None, :]) * sc_al + c_s[None, :]
    full_ref_yup = blender_zup_to_gnm_yup_np(v_full_al_bl)
    v_rest_skin_bl = (v_rest_skin_bl_raw - np.median(v_rest_skin_bl_raw, axis=0)[None, :]) * sc_al + c_s[None, :]
    return full_ref_yup, v_rest_skin_bl


def solve_cameras_generic(ws: Path, *, write_sheet: bool = True) -> dict[str, Any]:
    """Solve 5-DOF rigid cameras for all 10 views against `<ws>/mannequin_makehuman.glb`."""
    t0 = time.perf_counter()
    views_dir = ws / "views"
    maps_dir = ws / "maps"
    insp_dir = ws / "inspection"
    clean_workspace_floor_shadows(ws)
    cams_guide = json.loads((ws / "cameras.json").read_text())
    base_ortho = float(cams_guide["front"]["camera"]["ortho_scale_m"])

    front_mask = np.asarray(Image.open(maps_dir / "front_mask.png").convert("L")) > 127
    mesh = trimesh.load(str(ws / "mannequin_makehuman.glb"), force="mesh")
    v_bl = gnm_yup_to_blender_zup_np(np.asarray(mesh.vertices, dtype=np.float64))
    f_all = np.asarray(mesh.faces, dtype=np.int32)

    ws_r, hs_r = 360, 540
    m_f = cv2.resize(front_mask.astype(np.uint8) * 255, (ws_r, hs_r), interpolation=cv2.INTER_NEAREST) > 127
    cam_f = CameraModel.from_orbit_dict(cams_guide["front"]["camera"], width=ws_r, height=hs_r)

    def eval_align(p: np.ndarray) -> float:
        sc, dx, dz = float(p[0]), float(p[1]), float(p[2])
        vv = v_bl * sc + np.array([dx, 0.0, dz], dtype=np.float64)
        tb, _ = rasterize_triangle_id_and_depth(vv, f_all, cam_f)
        hit = tb >= 0
        return 1.0 - float((hit & m_f).sum()) / max(1, int((hit | m_f).sum()))

    res = minimize(eval_align, x0=[1.0, 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 60})
    sc, dx, dz = [float(x) for x in res.x]
    v_al = v_bl * sc + np.array([dx, 0.0, dz], dtype=np.float64)
    vn_al = compute_vertex_normals(v_al, f_all)
    # Persist aligned mannequin `v_al` back to BOTH GLBs so Stage 0 and all 10 cameras share the exact same frame!
    v_al_yup = blender_zup_to_gnm_yup_np(v_al)
    mesh_al = trimesh.Trimesh(vertices=v_al_yup, faces=f_all, process=False)
    for fname in ("mannequin_pose_fitted.glb", "mannequin_makehuman.glb"):
        mesh_al.export(str(ws / fname))
    align_info = {"scale": sc, "dx_m": dx, "dz_m": dz, "front_iou": round(1.0 - float(res.fun), 4)}

    solved: dict[str, Any] = {"mannequin_align": align_info, "views": {}}
    tiles = []
    for vn in SHEET_ORDER:
        mask = np.asarray(Image.open(maps_dir / f"{vn}_mask.png").convert("L")) > 127
        n_rgb = np.asarray(Image.open(maps_dir / f"{vn}_normal.png").convert("RGB"))
        n_cam = decode_normal_map(n_rgb, blur_sigma=0.2)
        init_az = float(cams_guide[vn]["camera"]["azimuth_deg"])
        init_el = float(cams_guide[vn]["camera"]["elevation_deg"])
        cd, st = solve_view_against_mannequin(v_al, f_all, vn_al, vn, init_az, init_el, base_ortho, mask, n_cam)
        solved["views"][vn] = {"camera": cd, "stats": st}
        print(
            f"[CamSolve {ws.name}/{vn:10s}] ({cd['azimuth_deg']:+6.1f}/{cd['elevation_deg']:+5.1f}) "
            f"scale={cd['ortho_scale_m']/base_ortho:.3f} IoU={st['iou']:.3f} med={st['med_deg']:4.1f}deg",
            flush=True,
        )
        if write_sheet:
            tw, th = 260, 390
            cam = CameraModel.from_orbit_dict(cd, width=tw, height=th)
            tb, _ = rasterize_triangle_id_and_depth(v_al, f_all, cam)
            hit = tb >= 0
            m_t = cv2.resize(mask.astype(np.uint8) * 255, (tw, th), interpolation=cv2.INTER_NEAREST) > 127
            ph_t = cv2.resize(np.asarray(Image.open(views_dir / f"{vn}.png").convert("RGB")), (tw, th), interpolation=cv2.INTER_AREA)
            ov = (ph_t.astype(np.float32) * 0.55).astype(np.uint8)
            ov[hit & m_t] = np.clip(ov[hit & m_t].astype(np.int32) + np.array([0, 95, 25]), 0, 255).astype(np.uint8)
            ov[m_t & ~hit] = np.clip(ov[m_t & ~hit].astype(np.int32) + np.array([150, 20, 20]), 0, 255).astype(np.uint8)
            ov[hit & ~m_t] = np.clip(ov[hit & ~m_t].astype(np.int32) + np.array([25, 65, 165]), 0, 255).astype(np.uint8)
            card = np.full((th + 26, tw, 3), 18, dtype=np.uint8)
            card[26:] = ov
            pil = Image.fromarray(card)
            ImageDraw.Draw(pil).text(
                (6, 5), f"{vn} ({cd['azimuth_deg']:+.0f}/{cd['elevation_deg']:+.0f}) IoU={st['iou']:.2f}", fill=(240, 244, 248)
            )
            tiles.append(np.asarray(pil))

    (ws / "solved_cameras.json").write_text(json.dumps(solved, indent=2) + "\n")
    if write_sheet and len(tiles) == 10:
        insp_dir.mkdir(parents=True, exist_ok=True)
        sheet = np.concatenate([np.concatenate(tiles[:5], axis=1), np.concatenate(tiles[5:], axis=1)], axis=0)
        Image.fromarray(sheet).save(insp_dir / "camera_solve_vs_mannequin.png")
    print(f"[CamSolve {ws.name}] Done in {time.perf_counter()-t0:.1f}s", flush=True)
    return solved


def _compute_pose_consistency_and_ignore_mask(
    v_l0_bl: np.ndarray,
    q0: np.ndarray,
    groups: dict[str, np.ndarray],
    sensor: ViewSensor,
    *,
    arm_chain_masks: dict[str, np.ndarray],
) -> tuple[float, float, np.ndarray | None, list[str]]:
    """Measure torso+head IoU and per-arm overlap IoU; mask out discordant H3 arms."""
    from thrum_pipeline.sculpt.sparse_multires import quads_to_triangles

    tris0 = quads_to_triangles(q0)
    cam = sensor.cam
    mask = sensor.mask
    h, w = mask.shape
    tb_full, _ = rasterize_triangle_id_and_depth(v_l0_bl, tris0, cam)
    hit_full = tb_full >= 0
    global_iou = float((hit_full & mask).sum()) / max(1, int((hit_full | mask).sum()))

    # Build torso+head mask (exclude arms & hands)
    any_arm = np.zeros(len(v_l0_bl), dtype=bool)
    for am in arm_chain_masks.values():
        any_arm |= am
    torso_tris = tris0[~np.any(any_arm[tris0], axis=1)]
    tb_torso, _ = rasterize_triangle_id_and_depth(v_l0_bl, torso_tris, cam)
    hit_torso = tb_torso >= 0
    # Torso IoU compares torso projection against mask inside torso bbox (ignoring arms sticking out)
    if np.any(hit_torso):
        ys_t, xs_t = np.nonzero(hit_torso)
        pad = max(6, int(round(0.015 * h)))
        y0, y1 = max(0, int(ys_t.min()) - pad), min(h, int(ys_t.max()) + pad)
        x0, x1 = max(0, int(xs_t.min()) - pad), min(w, int(xs_t.max()) + pad)
        ht_c = hit_torso[y0:y1, x0:x1]
        mt_c = mask[y0:y1, x0:x1]
        torso_iou = float((ht_c & mt_c).sum()) / max(1, int((ht_c | mt_c).sum()))
    else:
        torso_iou = 0.0

    # Per-arm chain consistency check
    ignore_union = np.zeros((h, w), dtype=bool)
    masked_arms: list[str] = []
    torso_core = cv2.erode(hit_torso.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    for side, am in arm_chain_masks.items():
        if int(am.sum()) < 20:
            continue
        arm_tris = tris0[np.any(am[tris0], axis=1)]
        if len(arm_tris) == 0:
            continue
        tb_arm, _ = rasterize_triangle_id_and_depth(v_l0_bl, arm_tris, cam)
        hit_arm = tb_arm >= 0
        # Only score parts of the arm not buried inside torso
        arm_ext = hit_arm & (~torso_core)
        n_ext = int(arm_ext.sum())
        if n_ext < 120:
            continue
        arm_overlap = float((arm_ext & mask).sum()) / float(n_ext)
        if arm_overlap < 0.62:
            dil = cv2.dilate(arm_ext.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37)), iterations=1) > 0
            ignore_union |= dil & (~torso_core)
            masked_arms.append(f"{side}({arm_overlap:.2f})")

    return global_iou, torso_iou, (ignore_union if np.any(ignore_union) else None), masked_arms


def _load_sensor_generic(
    ws: Path,
    vname: str,
    solved: dict[str, Any],
    v_ref_bl: np.ndarray,
    q_ref: np.ndarray,
    *,
    work_res: int = 1024,
    calibrate_ortho: bool = True,
    cal_out_dir: Path | None = None,
) -> tuple[ViewSensor, dict[str, Any]]:
    maps_dir = ws / "maps"
    cam_d = dict(solved["views"][vname]["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    mask_full = np.asarray(Image.open(maps_dir / f"{vname}_mask.png").convert("L"), dtype=np.uint8) > 127
    n_rgb_full = np.asarray(Image.open(maps_dir / f"{vname}_normal.png").convert("RGB"), dtype=np.uint8)
    nh, nw = n_rgb_full.shape[:2]
    sc = float(work_res) / float(max(nh, nw))
    w, h = int(round(nw * sc)), int(round(nh * sc))

    mask_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    n_rgb_w = cv2.resize(n_rgb_full, (w, h), interpolation=cv2.INTER_AREA)
    cam_w = CameraModel.from_orbit_dict(cam_d, width=w, height=h)

    blur_sig = 0.60 if vname == "front" else 0.30
    n_dec = decode_normal_map(n_rgb_w, blur_sigma=blur_sig)
    n_cam, signs, sign_sc = auto_orient_normal_map(n_dec, v_ref_bl, q_ref, cam_w, mask_w)
    cal_info: dict[str, Any] = {"applied": False}
    if calibrate_ortho:
        n_cam, cal_info = calibrate_normal_map_to_ortho(n_cam, v_ref_bl, q_ref, cam_w, mask_w)
        if cal_out_dir is not None:
            cal_out_dir.mkdir(parents=True, exist_ok=True)
            cam_full = CameraModel.from_orbit_dict(cam_d, width=nw, height=nh)
            n_full_dec = decode_normal_map(n_rgb_full, blur_sigma=0.0)
            n_full_dec[..., 0] *= float(signs[0])
            n_full_dec[..., 1] *= float(signs[1])
            n_full_cal, _ = calibrate_normal_map_to_ortho(n_full_dec, v_ref_bl, q_ref, cam_full, mask_full)
            rgb_cal = encode_normal_map(n_full_cal, mask=mask_full, sign_x=-float(signs[0]), sign_y=float(signs[1]))
            Image.fromarray(rgb_cal).save(cal_out_dir / f"{vname}_normal.png")
            for suf in ("mask", "depth"):
                src_p = maps_dir / f"{vname}_{suf}.png"
                dst_p = cal_out_dir / f"{vname}_{suf}.png"
                if src_p.is_file() and not dst_p.is_file():
                    shutil.copy2(src_p, dst_p)

    sensor = ViewSensor(
        vname,
        cam_w,
        mask_w,
        normal_cam=n_cam,
        view_weight=1.4 if vname in ("front", "back") else 1.25,
        normal_weight=1.0,
        contour_weight=1.0,
        depth_weight=0.0,
        z_tol_m=0.016,
    )
    return sensor, {"w": w, "h": h, "signs": list(signs), "sign_score": round(float(sign_sc), 3), "ortho_cal": cal_info}


def build_stage0_generic(
    ws: Path,
    adapter: GNMBodyAdapter,
    skin_vidx: np.ndarray,
    full_to_skin: np.ndarray,
    q0: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    s0_dir: Path,
    work_res: int = 2240,
    levels: int = 2,
    limit_surface: bool = False,
) -> Path:
    """Run generic Stage 0 Front Lock for any character workspace."""
    t0 = time.monotonic()
    s0_dir.mkdir(parents=True, exist_ok=True)
    views_dir = ws / "views"
    maps_dir = ws / "maps"
    solved = json.loads((ws / "solved_cameras.json").read_text())

    m_base = trimesh.load(str(ws / "mannequin_pose_fitted.glb"), force="mesh")
    v0_bl = gnm_yup_to_blender_zup_np(np.asarray(m_base.vertices, dtype=np.float64))
    full_ref_yup, v_rest_skin_bl = _load_character_gnm_reference_pose(ws, adapter, skin_vidx, v0_bl)

    mouth_sock = np.clip(groups.get("mouth_sock", np.zeros(len(v0_bl))), 0.0, 1.0)
    skin_ext = np.clip(groups.get("skin_exterior", np.ones(len(v0_bl))), 0.0, 1.0)
    cav_init = (mouth_sock > 0.5) | (skin_ext < 0.5)
    v0_bl, _ = _unfold_lbs_joint_creases(v0_bl, v_rest_skin_bl, q0, cav_init)

    cam_d = dict(solved["views"]["front"]["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    rgb_full = np.asarray(Image.open(views_dir / "front.png").convert("RGB"), dtype=np.uint8)
    mask_full = np.asarray(Image.open(maps_dir / "front_mask.png").convert("L"), dtype=np.uint8) > 127
    n_rgb_full = np.asarray(Image.open(maps_dir / "front_normal.png").convert("RGB"), dtype=np.uint8)
    nh, nw = n_rgb_full.shape[:2]
    sc = float(work_res) / float(max(nh, nw))
    w, h = int(round(nw * sc)), int(round(nh * sc))
    mask_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    n_rgb_w = cv2.resize(n_rgb_full, (w, h), interpolation=cv2.INTER_AREA)
    cam_w = CameraModel.from_orbit_dict(cam_d, width=w, height=h)

    n_dec = decode_normal_map(n_rgb_w, blur_sigma=0.6)
    n_cam, _, _ = auto_orient_normal_map(n_dec, v0_bl, q0, cam_w, mask_w)
    n_cam, cal_info = calibrate_normal_map_to_ortho(n_cam, v0_bl, q0, cam_w, mask_w)

    depth_near = None
    dp = maps_dir / "front_depth.png"
    if dp.is_file():
        d_raw = np.asarray(Image.open(dp).convert("L"), dtype=np.float32) / 255.0
        depth_near = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)

    v_eyes_0 = _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, v0_bl, skin_quads_l0=q0, skin_groups_l0=groups)
    export_clay_glb(v0_bl, q0, s0_dir / "00_base_l0.glb", adapter=adapter, v_full_eyes_yup=v_eyes_0)

    inplane_anchors = detect_front_head_glr_anchors(adapter, full_to_skin, groups, rgb_full, mask_full, w, h)
    freedom_base = compute_people_freedom_mask(v0_bl, groups, scope="whole_body")
    cavity_mask = cav_init.astype(np.float64)
    ear_m = groups.get("ears", np.zeros(len(v0_bl)))
    ip_freedom = freedom_base * (1.0 - 0.20 * smooth_ramp(0.20, 0.75, ear_m))

    cfg = SingleViewSculptConfig(subdiv_levels=int(levels))
    res = sculpt_single_view_universal(
        v0_bl,
        q0,
        cam_w,
        mask_w,
        n_cam,
        depth_near=depth_near,
        inplane_anchors=inplane_anchors,
        freedom_mask=ip_freedom,
        cavity_mask=cavity_mask,
        exterior_mask=skin_ext,
        config=cfg,
        checkpoint_dir=s0_dir,
        verbose=True,
    )
    v_sculpt = res.verts_final
    f_solve = res.faces_final
    ext_b = (res.exterior_mask_final > 0.5) & (res.cavity_mask_final <= 0.5)

    v_full_eyes = _seat_eyeballs_flush(
        adapter,
        full_ref_yup,
        skin_vidx,
        v_sculpt[: len(v0_bl)],
        sculpted_skin_bl=v_sculpt,
        recess_behind_lid_m=0.00035,
        skin_quads_l0=q0,
        skin_groups_l0=groups,
    )
    eye_globes = _fit_flush_eyeball_globes(
        v_sculpt[: len(v0_bl)],
        q0,
        groups,
        v_full_eyes,
        adapter,
        clearance_m=0.00035,
        sculpted_skin_l2=v_sculpt,
        exterior_mask_l2=ext_b,
    )
    v_sculpt, n_push = _enforce_globe_clearance(v_sculpt, f_solve, eye_globes, ext_b, clearance_m=0.00025)
    lid_margins = _build_eye_lid_margins(v_sculpt[: len(v0_bl)], q0, groups, eye_globes)

    final_glb = s0_dir / "04_sculpt_l2.glb"
    export_clay_glb(
        v_sculpt,
        f_solve,
        final_glb,
        adapter=adapter,
        eye_globes=eye_globes,
        lid_margins=lid_margins,
        include_eyes=True,
        limit=limit_surface,
    )
    print(f"[Stage 0 {ws.name}] DONE in {time.monotonic()-t0:.1f}s eye_push={n_push} cal={cal_info.get('applied')}", flush=True)
    return final_glb


def _publish_character_inspector(
    char_slug: str,
    char_name: str,
    ws: Path,
    spiral_dir: Path,
    solved: dict[str, Any],
    stages_meta: list[dict[str, Any]],
    view_diags: dict[str, dict[str, Any]],
    lock_audit: dict[str, Any],
    *,
    through_stage: int,
    as_experiment: str = "",
    skipped_views: set[str] | None = None,
) -> Path:
    """Publish character stages to `web/public/sculpt-inspector/` without clobbering other characters."""
    skipped_set = set(skipped_views or ())
    sub_id = f"{char_slug}_h3_exp_{as_experiment}" if as_experiment else f"{char_slug}_h3_10view"
    pub_dir = INSPECTOR_ROOT / sub_id
    (pub_dir / "steps").mkdir(parents=True, exist_ok=True)
    (pub_dir / "refs").mkdir(parents=True, exist_ok=True)

    cal_dir = ws / "maps_ortho_cal"
    for st_m in stages_meta:
        fn = Path(st_m["glb"]).name
        if (spiral_dir / fn).is_file():
            shutil.copy2(spiral_dir / fn, pub_dir / "steps" / fn)

    for vn_c, _ in STAGE_ORDER:
        for suf, src_p in (
            ("photo", ws / "views" / f"{vn_c}.png"),
            ("mask", ws / "maps" / f"{vn_c}_mask.png"),
            ("depth", ws / "maps" / f"{vn_c}_depth.png"),
            ("normal", cal_dir / f"{vn_c}_normal.png" if (cal_dir / f"{vn_c}_normal.png").is_file() else ws / "maps" / f"{vn_c}_normal.png"),
        ):
            if src_p.is_file():
                shutil.copy2(src_p, pub_dir / "refs" / f"{vn_c}_{suf}.png")

    manifest_views = []
    for idx, (vn, nice_lbl) in enumerate(STAGE_ORDER):
        cd = dict(solved["views"][vn]["camera"])
        if "target_blender_m" not in cd and "target_gltf_m" in cd:
            tg = cd["target_gltf_m"]
            cd["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
        is_skipped = vn in skipped_set
        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cd['azimuth_deg']:+.1f}°/{cd['elevation_deg']:+.1f}°)" + (" [SKIPPED]" if is_skipped else ""),
                "view_kind": "skipped" if is_skipped else ("primary" if idx == 0 else ("lock" if idx <= through_stage else "pending")),
                "holdout": is_skipped or (idx > through_stage),
                "camera": cd,
                "channels": {
                    "photo": f"refs/{vn}_photo.png",
                    "mask": f"refs/{vn}_mask.png",
                    "normal": f"refs/{vn}_normal.png",
                    "normal_source": "lotus_normal_d_1024px_ortho_cal",
                    "depth": f"refs/{vn}_depth.png",
                    "depth_source": "occlusion_poisson",
                },
                "diagnostics": view_diags.get(vn, {}),
            }
        )

    stage_label = STAGE_ORDER[through_stage][1]
    manifest = {
        "subject_id": sub_id,
        "character_id": char_slug,
        "title": f"{char_name} (GNM Carbon Hard-Subspace GN Spiral — Stages 0..{through_stage}: {stage_label})",
        "scope": "whole_body",
        "sculpt_glb": stages_meta[-1]["glb"],
        "default_stage_idx": len(stages_meta) - 1,
        "lock_audit": lock_audit,
        "views": manifest_views,
        "stages": stages_meta,
    }
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    idx_p = INSPECTOR_ROOT / "index.json"
    idx_j = json.loads(idx_p.read_text()) if idx_p.is_file() else {"characters": []}
    chars = list(idx_j.get("characters", []))
    entry = next((c for c in chars if c.get("id") == char_slug), None)
    if entry is None:
        entry = {"id": char_slug, "name": char_name, "main": None, "experiments": []}
        chars.append(entry)
    item = {
        "subject_id": sub_id,
        "label": f"{'Exp ' + as_experiment if as_experiment else 'Full Body Spiral Ray-Locked'} (0..{through_stage})",
        "scope": "whole_body",
        "manifest": f"{sub_id}/manifest.json",
    }
    if as_experiment:
        exps = [e for e in entry.get("experiments", []) if e.get("subject_id") != sub_id]
        exps.append(item)
        entry["experiments"] = exps
    else:
        entry["main"] = item
    idx_j["characters"] = chars
    idx_p.write_text(json.dumps(idx_j, indent=2) + "\n")
    return pub_dir


def run_character_pipeline(
    char_slug: str,
    char_name: str,
    ws: Path,
    *,
    through: int = 9,
    work_res_s0: int = 2240,
    work_res_spiral: int = 1024,
    skip_pose_fit: bool = False,
    skip_cameras: bool = False,
    skip_stage0: bool = False,
    sealed: bool = False,
    publish: bool = False,
    publish_experiment: str = "",
    allow_publish_override: bool = False,
    limit_surface: bool = False,
    run_tag: str = "spiral_carbon_v1",
) -> dict[str, Any]:
    """Run the complete generic sculpt + hardened audit pipeline on `<ws>`."""
    t_all = time.monotonic()
    ws = Path(ws).resolve()
    s0_dir = ws / f"s0_{run_tag}"
    spiral_dir = ws / run_tag
    spiral_dir.mkdir(parents=True, exist_ok=True)
    cal_dir = ws / "maps_ortho_cal"

    if not skip_pose_fit or not (ws / "mannequin_pose_fitted.glb").is_file():
        fit_shape_and_pose(ws, write_inspection_sheet=not sealed)
    if not skip_cameras or not (ws / "solved_cameras.json").is_file():
        solve_cameras_generic(ws, write_sheet=not sealed)

    solved = json.loads((ws / "solved_cameras.json").read_text())
    register_mannequin_ears_to_solved_cameras(ws, solved)
    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    q0 = full_to_skin[adapter.quads[np.all(skin_mask[adapter.quads], axis=1)]].astype(np.int32)
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}
    n0 = len(skin_vidx)

    s0_glb = s0_dir / "04_sculpt_l2.glb"
    if not skip_stage0 or not s0_glb.is_file():
        s0_glb = build_stage0_generic(
            ws, adapter, skin_vidx, full_to_skin, q0, groups,
            s0_dir=s0_dir, work_res=work_res_s0, limit_surface=limit_surface,
        )

    m_base = trimesh.load(str(ws / "mannequin_pose_fitted.glb"), force="mesh")
    v0_bl = gnm_yup_to_blender_zup_np(np.asarray(m_base.vertices, dtype=np.float64))
    full_ref_yup, _ = _load_character_gnm_reference_pose(ws, adapter, skin_vidx, v0_bl)

    mouth_sock = np.clip(groups.get("mouth_sock", np.zeros(n0)), 0.0, 1.0)
    skin_ext = np.clip(groups.get("skin_exterior", np.ones(n0)), 0.0, 1.0)
    cav0 = ((mouth_sock > 0.5) | (skin_ext < 0.5)).astype(np.float64)
    ext0 = skin_ext.astype(np.float64)
    guard0 = feather_protection_mask(cav0, q0, rings=3, decay=0.72)

    ck01 = np.load(s0_dir / "ckpt_01_inplane_l0.npz")
    v_l0_in = ck01["verts_l0"]
    anc_pin_l0 = ck01["anc_pin_l0"].astype(np.float64) if "anc_pin_l0" in ck01.files else np.zeros(n0, dtype=np.float64)
    v_l1_oh = np.load(s0_dir / "ckpt_02b_overhang_l1.npz")["verts_l1"]

    op1, q1 = catmull_clark_operator(n0, q0, smooth=True)
    op1_m, _ = catmull_clark_operator(n0, q0, smooth=False)
    op2, q2 = catmull_clark_operator(op1.shape[0], q1, smooth=True)
    op2_m, _ = catmull_clark_operator(op1.shape[0], q1, smooth=False)
    P_02 = (op2 @ op1).tocsr()
    v_base_l2 = op2 @ v_l1_oh
    cav2 = op2_m @ (op1_m @ cav0)
    ext2 = op2_m @ (op1_m @ ext0)
    guard2 = np.clip(P_02 @ guard0, 0.0, 1.0)
    anc_pin2 = np.clip(P_02 @ anc_pin_l0, 0.0, 1.0)

    s0_cfg = SingleViewSculptConfig()
    prolong_ops = [op1, op2]
    f_solve = q2
    if float(s0_cfg.max_edge_mm) > 0.0:
        op_ad, f_solve = refine_coarse_quads_conformal(v_base_l2, q2, max_edge_m=float(s0_cfg.max_edge_mm) * 1e-3)
        cav2 = op_ad @ cav2
        ext2 = op_ad @ ext2
        guard2 = np.clip(op_ad @ guard2, 0.0, 1.0)
        anc_pin2 = np.clip(op_ad @ anc_pin2, 0.0, 1.0)
        prolong_ops.append(op_ad)
    ext_b2 = (ext2 > 0.5) & (cav2 <= 0.5)

    front_sensor, _ = _load_sensor_generic(ws, "front", solved, v_l0_in, q0, work_res=work_res_spiral, cal_out_dir=cal_dir)
    locked_sensors: list[ViewSensor] = [front_sensor]
    shutil.copy2(s0_glb, spiral_dir / "step_0_front.glb")

    sc_s0 = trimesh.load(str(s0_glb), force="scene")
    g_s0 = sc_s0.geometry["Body"] if (isinstance(sc_s0, trimesh.Scene) and "Body" in sc_s0.geometry) else sc_s0
    v_cur = gnm_yup_to_blender_zup_np(np.asarray(g_s0.vertices, dtype=np.float64))

    stages_meta = [{"key": "stage_0_front", "label": "0. Front Locked (0°)", "focus_view": "front", "glb": "steps/step_0_front.glb"}]
    view_diags: dict[str, dict[str, Any]] = {}
    stage_log: list[dict[str, Any]] = []
    skipped_views: list[dict[str, Any]] = []
    completed_views: list[str] = ["front"]
    last_glb_name = "step_0_front.glb"
    max_stage = min(int(through), len(STAGE_ORDER) - 1)
    cfg = SpiralViewSculptConfig()
    eye_globes_saved = None
    lid_margins_saved = None
    last_eye_head_v: np.ndarray | None = None
    head_l0_mask = (groups.get("head", np.zeros(n0)) > 0.5) | (groups.get("face", np.zeros(n0)) > 0.5)
    if not np.any(head_l0_mask):
        head_l0_mask = v_l0_in[:, 2] > float(np.percentile(v_l0_in[:, 2], 88))

    # Build arm-chain L0 masks once for pose-consistency & discordant-limb ignore_mask
    arm_chain_masks: dict[str, np.ndarray] = {}
    try:
        raw_gnm = np.load(adapter.npz_path, allow_pickle=True)
        w64_s = np.asarray(raw_gnm["skinning_weights"], dtype=np.float32)[:, skin_vidx]
        jn_s = list(adapter.control_joint_names)
        for side in ("left", "right"):
            j_idx = [i for i, n in enumerate(jn_s) if n.startswith(f"{side}_arm") or n.startswith(f"{side}_elbow") or n.startswith(f"{side}_hand")]
            am = (groups.get(f"{side}_forearm", np.zeros(n0)) > 0.4) | (groups.get(f"{side}_hand", np.zeros(n0)) > 0.4)
            if j_idx:
                am |= w64_s[j_idx].sum(axis=0) > 0.45
            arm_chain_masks[side] = am
    except Exception:
        pass

    # Preload & pose-consistency-filter all candidate spiral sensors (Stages 1..max_stage) so we
    # can pass `future_sensors` for full-sphere Voronoi sector ownership!
    preloaded_sensors: dict[int, tuple[ViewSensor, dict[str, Any]]] = {}
    for stage_idx in range(1, max_stage + 1):
        vn_name, _ = STAGE_ORDER[stage_idx]
        cam_stats = (solved.get("views", {}).get(vn_name) or {}).get("stats") or {}
        cam_iou = float(cam_stats.get("iou", 1.0))
        if cam_iou < 0.70:
            print(
                f"\n=== [{char_slug}] Stage {stage_idx} ({vn_name}): [Skip Collapsed View] "
                f"camera-solve IoU={cam_iou:.3f} < 0.70 (med={float(cam_stats.get('med_deg', 0.0)):.1f}deg) ===",
                flush=True,
            )
            skipped_views.append({
                "stage": stage_idx,
                "view": vn_name,
                "iou": round(cam_iou, 4),
                "med_deg": round(float(cam_stats.get("med_deg", 0.0)), 2),
                "reason": "camera_solve_iou_below_0.70",
            })
            continue
        sens_s, sinfo_s = _load_sensor_generic(
            ws, vn_name, solved, v_l0_in, q0, work_res=work_res_spiral, cal_out_dir=cal_dir
        )
        g_iou, t_iou, ign_m, m_arms = _compute_pose_consistency_and_ignore_mask(
            v_l0_in, q0, groups, sens_s, arm_chain_masks=arm_chain_masks
        )
        if t_iou < 0.74:
            print(
                f"\n=== [{char_slug}] Stage {stage_idx} ({vn_name}): [Skip Pose-Collapsed View] "
                f"torso_iou={t_iou:.3f} < 0.74 (global_iou={g_iou:.3f}) ===",
                flush=True,
            )
            skipped_views.append({
                "stage": stage_idx,
                "view": vn_name,
                "iou": round(cam_iou, 4),
                "torso_iou": round(t_iou, 4),
                "reason": "torso_iou_below_0.74",
            })
            continue
        if ign_m is not None:
            sens_s.ignore_mask = ign_m
            print(f"[{char_slug}] Stage {stage_idx} ({vn_name}): masked discordant arm(s) {m_arms} (torso_iou={t_iou:.3f})", flush=True)
        preloaded_sensors[stage_idx] = (sens_s, sinfo_s)

    for stage_idx in range(1, max_stage + 1):
        vn_name, nice_lbl = STAGE_ORDER[stage_idx]
        if stage_idx not in preloaded_sensors:
            continue
        t_s = time.monotonic()
        new_sensor, sinfo = preloaded_sensors[stage_idx]
        future_sens = [preloaded_sensors[k][0] for k in sorted(preloaded_sensors) if k > stage_idx]
        print(f"\n=== [{char_slug}] Stage {stage_idx}: + {nice_lbl} ({vn_name}) [future={len(future_sens)}] ===", flush=True)
        res = sculpt_spiral_view_universal(
            v_cur,
            f_solve,
            q0,
            prolong_ops,
            locked_sensors,
            new_sensor,
            future_sensors=future_sens,
            cavity_mask_l0=cav0,
            cavity_mask_fine=cav2,
            exterior_mask_fine=ext2,
            guard_mask_fine=guard2,
            anchor_pin_fine=anc_pin2,
            config=cfg,
            verbose=True,
        )
        v_cur = res.verts_final

        # Self-healing eyeball & lid-margin seating: skip clearance push whenever head moved <= 1e-6m!
        head_disp_m = (
            float("inf")
            if (eye_globes_saved is None or last_eye_head_v is None)
            else float(np.linalg.norm(v_cur[:n0][head_l0_mask] - last_eye_head_v, axis=1).max())
        )
        if eye_globes_saved is None or head_disp_m > 0.00015:
            v_full_eyes = _seat_eyeballs_flush(
                adapter, full_ref_yup, skin_vidx, v_cur[:n0],
                sculpted_skin_bl=v_cur, recess_behind_lid_m=0.00035,
                skin_quads_l0=q0, skin_groups_l0=groups,
            )
            eye_globes = _fit_flush_eyeball_globes(
                v_cur[:n0], q0, groups, v_full_eyes, adapter,
                clearance_m=0.00035, sculpted_skin_l2=v_cur, exterior_mask_l2=ext_b2,
            )
            v_cur, n_eye_push = _enforce_globe_clearance(v_cur, f_solve, eye_globes, ext_b2, clearance_m=0.00025)
            lid_margins = _build_eye_lid_margins(v_cur[:n0], q0, groups, eye_globes)
            eye_globes_saved = eye_globes
            lid_margins_saved = lid_margins
            last_eye_head_v = v_cur[:n0][head_l0_mask].copy()
        else:
            eye_globes = eye_globes_saved
            lid_margins = lid_margins_saved
            n_eye_push = 0

        locked_metrics_now: dict[str, dict[str, Any]] = {}
        for ls in locked_sensors:
            ls.clear_cache()
            ml = ls.evaluate_quick_metrics(v_cur, f_solve)
            view_diags[ls.name] = dict(ml)
            locked_metrics_now[ls.name] = ml
        new_sensor.clear_cache()
        m_new = new_sensor.evaluate_quick_metrics(v_cur, f_solve)
        view_diags[vn_name] = dict(m_new)

        glb_name = f"step_{stage_idx}_{vn_name}.glb"
        export_clay_glb(
            v_cur, f_solve, spiral_dir / glb_name,
            adapter=adapter, eye_globes=eye_globes, lid_margins=lid_margins,
            include_eyes=True, limit=limit_surface,
        )
        last_glb_name = glb_name
        completed_views.append(vn_name)
        stages_meta.append({"key": f"stage_{stage_idx}_{vn_name}", "label": f"{stage_idx}. + {nice_lbl}", "focus_view": vn_name, "glb": f"steps/{glb_name}"})
        stage_log.append({
            "stage": stage_idx, "view": vn_name, "eye_push": int(n_eye_push),
            "front_metrics": locked_metrics_now["front"], "view_metrics": m_new,
            "solver_metrics": res.metrics, "t_s": round(time.monotonic() - t_s, 2),
        })
        locked_sensors.append(new_sensor)

    final_glb = spiral_dir / last_glb_name
    audit_views = list(completed_views)
    audit_dir = spiral_dir / f"audit_stage{max_stage}"
    audit_rep = run_sculpt_audit(
        final_glb,
        ws / "solved_cameras.json",
        ws / "views",
        cal_dir,
        base_mesh=ws / "mannequin_pose_fitted.glb",
        views=audit_views,
        stages_dir=spiral_dir,
        out_dir=None if sealed else audit_dir,
        scope="whole_body",
        gate_profile="grind",
        work_res=1024,
    )
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "audit_report.json").write_text(json.dumps(audit_rep, indent=2) + "\n")

    audit_passed = bool(audit_rep.get("passed", False))
    audit_failed = int(audit_rep.get("failed_count", 0))
    lock_preserved = bool((audit_rep.get("locked_views") or {}).get("passed", False))
    skipped_names = [sv["view"] for sv in skipped_views]
    lock_audit = {
        "mode": "carbon_gauss_newton_spiral_v3_ortho_cal",
        "ortho_calibrated": True,
        "lock_preserved": lock_preserved,
        "audit_passed": audit_passed,
        "audit_failed_count": audit_failed,
        "front_iou": view_diags.get("front", {}).get("iou", 0.0),
        "front_normal_deg_p50": view_diags.get("front", {}).get("normal_deg_p50", 0.0),
        "through_stage": max_stage,
        "completed_views": completed_views,
        "skipped_views": skipped_names,
    }
    if not sealed:
        render_turnaround_clay_sheet(
            v_cur, f_solve, solved, spiral_dir / f"clay_10view_through_{max_stage}.png",
            title=f"{char_name} Carbon GN Spiral (0..{max_stage})",
        )
    if publish and (audit_passed or allow_publish_override):
        _publish_character_inspector(
            char_slug, char_name, ws, spiral_dir, solved, stages_meta, view_diags, lock_audit,
            through_stage=max_stage, skipped_views=set(skipped_names),
        )
    elif publish_experiment:
        _publish_character_inspector(
            char_slug, char_name, ws, spiral_dir, solved, stages_meta, view_diags, lock_audit,
            through_stage=max_stage, as_experiment=publish_experiment, skipped_views=set(skipped_names),
        )

    summary = {
        "character": char_slug,
        "sealed": bool(sealed),
        "elapsed_s": round(time.monotonic() - t_all, 1),
        "lock_audit": lock_audit,
        "skipped_views": skipped_views,
        "failed_checks": audit_rep.get("failed_checks", []),
        "stages": stage_log,
    }
    (spiral_dir / "stage_log.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"=== [{char_slug}] COMPLETE in {summary['elapsed_s']}s | audit_passed={audit_passed} "
        f"failed={audit_failed} lock_preserved={lock_preserved} ===",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generic 10-view ray-locked character sculpt pipeline.")
    ap.add_argument("--character", required=True, help="Character slug (e.g. ciara, darius)")
    ap.add_argument("--name", default="", help="Display name (defaults to capitalized slug)")
    ap.add_argument("--workspace", type=Path, required=True, help="Character workspace directory")
    ap.add_argument("--through", type=int, default=9)
    ap.add_argument("--work-res-s0", type=int, default=2240)
    ap.add_argument("--work-res-spiral", type=int, default=1024)
    ap.add_argument("--run-tag", default="spiral_carbon_v1")
    ap.add_argument("--skip-pose-fit", action="store_true")
    ap.add_argument("--skip-cameras", action="store_true")
    ap.add_argument("--skip-stage0", action="store_true")
    ap.add_argument("--sealed", action="store_true", help="Strict zero-shot holdout mode (JSON metrics only, zero sheets)")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--publish-experiment", default="")
    ap.add_argument("--allow-publish-override", action="store_true")
    ap.add_argument("--limit-surface", action="store_true")
    args = ap.parse_args()

    run_character_pipeline(
        args.character,
        args.name or args.character.replace("_", " ").title(),
        args.workspace,
        through=args.through,
        work_res_s0=args.work_res_s0,
        work_res_spiral=args.work_res_spiral,
        skip_pose_fit=args.skip_pose_fit,
        skip_cameras=args.skip_cameras,
        skip_stage0=args.skip_stage0,
        sealed=args.sealed,
        publish=args.publish,
        publish_experiment=args.publish_experiment,
        allow_publish_override=args.allow_publish_override,
        limit_surface=args.limit_surface,
        run_tag=args.run_tag,
    )


if __name__ == "__main__":
    main()
