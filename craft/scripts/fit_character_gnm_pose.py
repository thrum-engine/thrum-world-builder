"""Fit GNM Body v4 starting pose & scale to any character's multi-view turnaround masks.

Prevents the pose-mismatch trap where a character with upright/tucked hands (e.g., Ciara)
starts Stage 0 sculpting from a splayed-arm mannequin (IoU ~0.64 -> 0.80). Optimizes a
symmetric 13-DOF arm/elbow/hand/leg pose + global scale/offset against Front + West + East
masks, then writes:
  - `<workspace>/mannequin_pose_fitted.glb` (exact 31,750-vert GNM SKIN order, Y-up)
  - `<workspace>/mannequin_makehuman.glb`   (aligned copy for 10-view camera solving)
  - `<workspace>/gnm_pose_fit.npz`          (fitted `body_identity`, `rotvecs`, alignment)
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
import trimesh
from PIL import Image, ImageDraw
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_mara_makehuman_guides import build_makehuman_pose_rotvecs
from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.people_locks import blender_zup_to_gnm_yup_np, gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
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

    arm_rx, arm_ry, arm_rz = float(params[0]), float(params[1]), float(params[2])
    elb_rx, elb_ry, elb_rz = float(params[3]), float(params[4]), float(params[5])
    hnd_rx, hnd_ry, hnd_rz = float(params[6]), float(params[7]), float(params[8])
    leg_rz = float(params[9])

    set_sym("left_arm", "right_arm", arm_rx, arm_ry, arm_rz)
    set_sym("left_elbow", "right_elbow", elb_rx, elb_ry, elb_rz)
    set_sym("left_hand", "right_hand", hnd_rx, hnd_ry, hnd_rz)
    set_sym("left_leg", "right_leg", 0.0, 0.0, leg_rz)
    return torch.from_numpy(rv)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit GNM Body v4 starting pose to a character's turnaround masks.")
    ap.add_argument("--workspace", type=Path, required=True, help="Character workspace (e.g. workspace/ciara-makehuman-10view)")
    ap.add_argument("--work-w", type=int, default=200, help="Rasterization width for pose fitting")
    ap.add_argument("--work-h", type=int, default=300, help="Rasterization height for pose fitting")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ws = args.workspace.resolve()
    maps_dir = ws / "maps"
    views_dir = ws / "views"
    insp_dir = ws / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)

    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    q_keep = np.all(skin_mask[adapter.quads], axis=1)
    q0 = full_to_skin[adapter.quads[q_keep]].astype(np.int32)
    tris_skin = quads_to_triangles(q0)

    body = DifferentiableGNMBody(device="cpu")
    joint_names = tuple(adapter.control_joint_names)

    # Start from female body_identity prior if available, else neutral
    mara_fit_p = ROOT / "workspace/m0d-gnm-prediction/mara_gnm_fit.npz"
    if mara_fit_p.is_file():
        betas = np.asarray(np.load(mara_fit_p)["body_identity"], dtype=np.float32)
    else:
        betas = np.zeros(body.num_identity, dtype=np.float32)

    with torch.no_grad():
        v_rest, j_rest = body.evaluate_neutral(torch.tensor(betas, dtype=torch.float32))

    base_rv = build_makehuman_pose_rotvecs(joint_names).numpy()

    # Load cameras (prefer cameras.json canonical front/west/east so we fit against clean cardinals)
    cams_src = json.loads((ws / "cameras.json").read_text())
    w, h = int(args.work_w), int(args.work_h)

    eval_views: list[tuple[str, CameraModel, np.ndarray, float]] = []
    for vn, wt in [("front", 0.65), ("west", 0.175), ("east", 0.175)]:
        mp = maps_dir / f"{vn}_mask.png"
        if mp.is_file() and vn in cams_src:
            m = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8) > 127
            m_s = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
            cam = CameraModel.from_orbit_dict(cams_src[vn]["camera"], width=w, height=h)
            eval_views.append((vn, cam, m_s, wt))

    if not eval_views:
        raise RuntimeError(f"No masks found in {maps_dir}")

    # Vector x = [scale, dx, dz, arm_rx, arm_ry, arm_rz, elb_rx, elb_ry, elb_rz, hnd_rx, hnd_ry, hnd_rz, leg_rz]
    # Center base mannequin at Z=0 before applying dx/dz/scale so alignment matches cameras.json
    def eval_pose_bl(x: np.ndarray) -> np.ndarray:
        sc, dx, dz = float(x[0]), float(x[1]), float(x[2])
        rv = _build_symmetric_rotvecs(joint_names, base_rv, x[3:])
        with torch.no_grad():
            v_yup = body.pose_lbs(v_rest, j_rest, rv).detach().cpu().numpy().astype(np.float64)[skin_vidx]
        v_bl = gnm_yup_to_blender_zup_np(v_yup)
        # Center vertically around mid-height (same convention as build_mara_makehuman_guides)
        z_mid = 0.5 * (float(v_bl[:, 2].min()) + float(v_bl[:, 2].max()))
        v_bl[:, 2] -= z_mid
        v_bl = v_bl * sc + np.array([dx, 0.0, dz], dtype=np.float64)
        return v_bl

    def loss_fn(x: np.ndarray) -> float:
        # Keep parameters inside anatomically plausible bounds
        if not (0.80 <= x[0] <= 1.35):
            return 10.0
        if abs(x[1]) > 0.15 or abs(x[2]) > 0.20:
            return 10.0
        v_bl = eval_pose_bl(x)
        tot = 0.0
        for _, cam, m_t, wt in eval_views:
            tb, _ = rasterize_triangle_id_and_depth(v_bl, tris_skin, cam)
            hit = tb >= 0
            inter = int((hit & m_t).sum())
            union = max(1, int((hit | m_t).sum()))
            tot += wt * (1.0 - float(inter) / float(union))
        # Mild regularization on wrist/hand twist so palms stay clean
        reg = 1e-5 * float(np.sum((x[9:12] - np.array([8.0, 10.0, -4.0])) ** 2))
        return float(tot + reg)

    # Initial guess: MakeHuman base pose + slightly closer/higher elbows (common for upright open palms)
    x0 = np.array([1.04, 0.0, 0.0, 0.0, -32.0, -10.0, 8.0, -12.0, 80.0, 8.0, 10.0, -4.0, -3.5], dtype=np.float64)
    # Also test an upright-W arm starting guess so Powell doesn't get stuck in a splayed local minimum
    x_upright = np.array([1.06, 0.0, 0.0, 10.0, -18.0, -36.0, 15.0, -25.0, 112.0, 0.0, 5.0, -10.0, -2.0], dtype=np.float64)
    l0, lu = loss_fn(x0), loss_fn(x_upright)
    best_init = x_upright if lu < l0 else x0
    print(f"[GNM Pose Fit] Init loss: stock={l0:.4f}, upright={lu:.4f} -> starting from {'upright' if lu < l0 else 'stock'}", flush=True)

    # Stage 1: Coarse arm/elbow/scale grid sweep (fast, escapes splayed-arm local minima)
    best_x = best_init.copy()
    best_l = min(l0, lu)
    for arm_rz in (-48.0, -36.0, -24.0, -12.0):
        for elb_rz in (85.0, 105.0, 122.0):
            for arm_ry in (-28.0, -14.0):
                cand = best_init.copy()
                cand[4] = arm_ry
                cand[5] = arm_rz
                cand[8] = elb_rz
                lc = loss_fn(cand)
                if lc < best_l:
                    best_l = lc
                    best_x = cand
    print(f"[GNM Pose Fit] After coarse sweep: loss={best_l:.4f} (IoU~{1.0-best_l:.3f}) arm_rz={best_x[5]:.1f} elb_rz={best_x[8]:.1f}", flush=True)

    # Stage 2: Powell refinement across all 13 DOFs
    res = minimize(
        loss_fn,
        x0=best_x,
        method="Powell",
        options={"maxiter": 6, "maxfev": 320, "xtol": 0.5, "ftol": 1e-3},
    )
    x_opt = res.x if res.fun < best_l else best_x
    v_fit_bl = eval_pose_bl(x_opt)
    rv_opt = _build_symmetric_rotvecs(joint_names, base_rv, x_opt[3:]).numpy()

    # Evaluate final IoU per view & render verification strip
    tiles = []
    ious = {}
    for vn, cam, m_t, _ in eval_views:
        tb, _ = rasterize_triangle_id_and_depth(v_fit_bl, tris_skin, cam)
        hit = tb >= 0
        iou = float((hit & m_t).sum()) / max(1, int((hit | m_t).sum()))
        ious[vn] = round(iou, 4)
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

    sheet_p = insp_dir / "gnm_pose_fit_check.png"
    Image.fromarray(np.concatenate(tiles, axis=1)).save(sheet_p)

    # Export exact GNM SKIN mesh (Y-up) for both mannequin_pose_fitted.glb and mannequin_makehuman.glb
    v_fit_yup = blender_zup_to_gnm_yup_np(v_fit_bl)
    mesh = trimesh.Trimesh(vertices=v_fit_yup, faces=tris_skin, process=False)
    for fname in ("mannequin_pose_fitted.glb", "mannequin_makehuman.glb"):
        mesh.export(str(ws / fname))

    np.savez(
        ws / "gnm_pose_fit.npz",
        body_identity=betas,
        rotvecs=rv_opt,
        scale=np.array([x_opt[0]], dtype=np.float64),
        dx=np.array([x_opt[1]], dtype=np.float64),
        dz=np.array([x_opt[2]], dtype=np.float64),
        params=x_opt,
    )
    print(
        f"[GNM Pose Fit] DONE in {time.perf_counter()-t0:.1f}s | IoUs={ious} | "
        f"scale={x_opt[0]:.4f} arm=({x_opt[3]:.1f},{x_opt[4]:.1f},{x_opt[5]:.1f}) "
        f"elbow=({x_opt[6]:.1f},{x_opt[7]:.1f},{x_opt[8]:.1f}) -> {ws / 'mannequin_pose_fitted.glb'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
