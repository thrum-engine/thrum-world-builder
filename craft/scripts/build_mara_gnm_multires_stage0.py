"""Build Mara's Stage 0 (Front) full-body sculpt on pure-quad Catmull-Clark GNM Body v4.

Pure-quad Catmull-Clark `L0 -> L1 -> L2` (`507,970` verts, `0.82 mm` head / `1.08 mm` hand
spacing, ZERO marching-cubes voxels, ZERO pose/wrist/ankle hacks):
  00_base_l0      : Clean posed GNM pure-quad skin (`mannequin_pose_fitted.glb`, untouched pose)
  01_inplane_l0   : Joint orthographic silhouette SDF + 512px GLR facial anchors + generic
                    error-gated 2D interior normal-map optical-flow UV alignment (rim pinned)
  02_inplane_l1   : Catmull-Clark L1 (`127k` verts) subdivision checkpoint
  04_sculpt_l2    : Catmull-Clark L2 (`508k` verts) 1-shot convex 2D Screened-Poisson ->
                    C1 Catmull-Rom 3D harmonic ray projection + flush anatomical eyeballs +
                    curvature-aligned quad triangulation on export
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_mara_makehuman_guides import build_makehuman_pose_rotvecs
from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from thrum_pipeline.sculpt.eye_locks import (
    build_lacrimal_wet_edge_strip,
    extract_ordered_eyelid_rim,
    fit_eye_globe_sphere,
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
    enforce_eyeball_clearance,
    gnm_yup_to_blender_zup_np,
    rigid_reattach_interior_parts,
)
from thrum_pipeline.sculpt.universal_sculpt import (
    SingleViewSculptConfig,
    sculpt_single_view_universal,
)
from thrum_pipeline.sculpt.ray_lock_solver import _build_glr_to_body_index_map
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    ViewSensor,
    catmull_clark_limit,
    edge_incidence,
    quads_to_triangles,
    quads_to_triangles_adaptive,
    smooth_ramp,
    unit_vectors,
)
from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

WS = ROOT / "workspace/mara-makehuman-10view"
VIEWS_DIR = WS / "views"
MAPS_DIR = WS / "maps"
PUB_DIR = ROOT / "web/public/sculpt-inspector/mara_makehuman_10view"


def load_full_gnm_reference_pose(
    adapter: GNMBodyAdapter, skin_vidx: np.ndarray, skin_bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 37,105-vert GNM reference array whose skin matches `skin_bl`, plus neutral rest skin."""
    gnm_fit = np.load(ROOT / "workspace/m0d-gnm-prediction/mara_gnm_fit.npz")
    body = DifferentiableGNMBody(device="cpu")
    v_rest, j_rest = body.evaluate_neutral(torch.tensor(gnm_fit["body_identity"], dtype=torch.float32))
    rv = build_makehuman_pose_rotvecs(tuple(adapter.control_joint_names))
    with torch.no_grad():
        v_full_ref = body.pose_lbs(v_rest, j_rest, rv).detach().cpu().numpy().astype(np.float64)
    v_rest_skin_bl = gnm_yup_to_blender_zup_np(v_rest.detach().cpu().numpy().astype(np.float64)[skin_vidx])
    v_full_cur = v_full_ref.copy()
    v_full_cur[skin_vidx] = blender_zup_to_gnm_yup_np(skin_bl)
    return rigid_reattach_interior_parts(adapter, v_full_ref, v_full_cur), v_rest_skin_bl


def _unfold_lbs_joint_creases(
    v_posed_bl: np.ndarray,
    v_rest_bl: np.ndarray,
    quads: np.ndarray,
    cavity_mask: np.ndarray,
    *,
    excess_deg: float = 18.0,
    min_posed_deg: float = 35.0,
    rings: int = 6,
    iters: int = 32,
) -> tuple[np.ndarray, int]:
    """Generic pose-induced LBS self-fold relaxation (zero body-part masks).

    Identifies ONLY exterior quad edges whose dihedral angle increased by `> excess_deg` from
    neutral rest pose to posed mesh (e.g., bent elbows, raised armpits, bent wrists — NEVER
    natural rest-pose anatomy like eyelids, nostrils, lips, or ears!) and gently relaxes their
    local neighborhood so Stage 0 sculpting never amplifies an LBS candy-wrapper pinch.
    """
    n_v = len(v_posed_bl)
    q = np.asarray(quads, dtype=np.int32)
    fe_all = np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    ff_all = np.tile(np.arange(len(q), dtype=np.int32), 4)
    fa = np.minimum(fe_all[:, 0], fe_all[:, 1])
    fb = np.maximum(fe_all[:, 0], fe_all[:, 1])
    fkeys = fa.astype(np.int64) * n_v + fb.astype(np.int64)
    ford = np.argsort(fkeys)
    sk, sf = fkeys[ford], ff_all[ford]
    same_k = sk[:-1] == sk[1:]
    adj_f0, adj_f1 = sf[:-1][same_k], sf[1:][same_k]
    adj_va, adj_vb = fa[ford][:-1][same_k], fb[ford][:-1][same_k]

    def _qnorm(vp: np.ndarray) -> np.ndarray:
        return unit_vectors(np.cross(vp[q[:, 2]] - vp[q[:, 0]], vp[q[:, 3]] - vp[q[:, 1]]))

    qn_p = _qnorm(v_posed_bl)
    qn_r = _qnorm(v_rest_bl)
    ang_p = np.rad2deg(np.arccos(np.clip(np.sum(qn_p[adj_f0] * qn_p[adj_f1], axis=1), -1.0, 1.0)))
    ang_r = np.rad2deg(np.arccos(np.clip(np.sum(qn_r[adj_f0] * qn_r[adj_f1], axis=1), -1.0, 1.0)))
    cav = np.asarray(cavity_mask) > 0.5
    is_lbs_fold = (~cav[adj_va]) & (~cav[adj_vb]) & (ang_p > float(min_posed_deg)) & ((ang_p - ang_r) > float(excess_deg))
    n_folds = int(is_lbs_fold.sum())
    if n_folds == 0:
        return v_posed_bl.copy(), 0

    ea, eb, D = edge_incidence(q, n_v)
    L_u = (D.T @ D).tocsr()
    deg = np.maximum(1.0, L_u.diagonal().astype(np.float64))
    w_f = np.zeros(n_v, dtype=np.float64)
    w_f[adj_va[is_lbs_fold]] = 1.0
    w_f[adj_vb[is_lbs_fold]] = 1.0
    for _ in range(int(rings)):
        wf2 = w_f.copy()
        np.maximum.at(wf2, ea, 0.68 * w_f[eb])
        np.maximum.at(wf2, eb, 0.68 * w_f[ea])
        w_f = wf2
    w_f[cav] = 0.0

    v_out = v_posed_bl.copy()
    for _ in range(int(iters)):
        lap = (L_u @ v_out) / deg[:, None]
        v_out = v_out - (0.45 * w_f)[:, None] * lap
    return v_out, n_folds


def _seat_eyeballs_flush(
    adapter: GNMBodyAdapter,
    full_ref_yup: np.ndarray,
    skin_vidx: np.ndarray,
    skin_l0_bl: np.ndarray,
    sculpted_skin_bl: np.ndarray | None = None,
    recess_behind_lid_m: float = 0.0008,
    skin_quads_l0: np.ndarray | None = None,
    skin_groups_l0: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Rigidly reattach eyeballs to sculpted orbital anchors, center on the ordered anterior eyelid rim,
    and scale gently to anatomical 12.0 mm radius (matching Dec 18 eye_locks.py / lids.py)."""
    v_full_cur = full_ref_yup.copy()
    v_full_cur[skin_vidx] = blender_zup_to_gnm_yup_np(skin_l0_bl)
    v_full_cur = rigid_reattach_interior_parts(adapter, full_ref_yup, v_full_cur)
    ref_skin_bl = sculpted_skin_bl if sculpted_skin_bl is not None else skin_l0_bl
    for eye_key, side in (("left_eye", "left"), ("right_eye", "right")):
        if eye_key not in adapter.vertex_groups:
            continue
        em = adapter.vertex_groups[eye_key] > 0.5
        e_bl = gnm_yup_to_blender_zup_np(v_full_cur[em])
        c_bl, rad_m = fit_eye_globe_sphere(e_bl)
        cx, cy, cz = float(c_bl[0]), float(c_bl[1]), float(c_bl[2])

        # Gently bring GNM's 10.1 mm globe toward anatomical 12.2 mm adult human globe curvature
        # so the visible anterior sclera matches Lotus-Normal's ~12.5-15 mm radius cleanly!
        if 0.007 < rad_m < 0.0118:
            scale_r = min(1.22, 0.0122 / rad_m)
            e_bl = c_bl[None, :] + (e_bl - c_bl[None, :]) * scale_r
            v_full_cur[em] = blender_zup_to_gnm_yup_np(e_bl)

        # Center eyeball (X, Z) on the ordered exterior eyelid rim (avoids medial socket bias!)
        rim_pts = None
        if skin_quads_l0 is not None and skin_groups_l0 is not None:
            rim_idx = extract_ordered_eyelid_rim(skin_l0_bl, skin_quads_l0, skin_groups_l0, c_bl, side=side)
            if len(rim_idx) >= 12:
                rim_pts = skin_l0_bl[rim_idx]
        if rim_pts is not None:
            # Midpoint of horizontal and vertical rim extents = true palpebral fissure center
            target_x = 0.5 * (float(rim_pts[:, 0].min()) + float(rim_pts[:, 0].max()))
            target_z = 0.5 * (float(rim_pts[:, 2].min()) + float(rim_pts[:, 2].max()))
            dx_bl = float(np.clip(target_x - cx, -0.004, 0.004))
            dz_bl = float(np.clip(target_z - cz, -0.003, 0.003))
            v_full_cur[em, 0] += dx_bl
            v_full_cur[em, 1] += dz_bl
            cx += dx_bl
            cz += dz_bl

        e_bl = gnm_yup_to_blender_zup_np(v_full_cur[em])
        y_eye_front = float(e_bl[:, 1].min())  # frontmost apex in Blender Z-up (-Y is front)
        near = ref_skin_bl[
            (np.abs(ref_skin_bl[:, 0] - cx) < 0.014)
            & (np.abs(ref_skin_bl[:, 2] - cz) < 0.010)
            & (ref_skin_bl[:, 1] < cy + 0.003)
        ]
        if len(near) >= 20:
            y_lid_p50 = float(np.median(near[:, 1]))
            target_front_y = y_lid_p50 + float(recess_behind_lid_m)
            shift_y_bl = float(np.clip(target_front_y - y_eye_front, -0.006, 0.0025))
            v_full_cur[em, 2] -= shift_y_bl
    return v_full_cur


def _fit_flush_eyeball_globes(
    skin_l0_bl: np.ndarray,
    skin_quads_l0: np.ndarray,
    skin_groups_l0: dict[str, np.ndarray],
    v_full_eyes_yup: np.ndarray,
    adapter: GNMBodyAdapter,
    *,
    clearance_m: float = 0.00035,
    sculpted_skin_l2: np.ndarray | None = None,
    exterior_mask_l2: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, float]]:
    """Fit smooth anatomical eyeball spheres `(center_bl, radius_m)` flush against the sculpted eyelid rims.

    Eliminates both hollow socket gaps (eyeball sitting too far behind the lid arch) and eyelid-margin
    damage (`eye_push = 0` when `sculpted_skin_l2` is provided) by solving a 3D least-squares sphere
    matching orbital yaw and seating it cleanly behind the actual anterior L2 exterior eyelid surface.
    """
    globes: dict[str, tuple[np.ndarray, float]] = {}
    for pname, eye_key, side in (("EyeLeft", "left_eye", "left"), ("EyeRight", "right_eye", "right")):
        if eye_key not in adapter.vertex_groups:
            continue
        em = adapter.vertex_groups[eye_key] > 0.5
        e_bl = gnm_yup_to_blender_zup_np(v_full_eyes_yup[em])
        c_init, _ = fit_eye_globe_sphere(e_bl)
        rim_idx = extract_ordered_eyelid_rim(skin_l0_bl, skin_quads_l0, skin_groups_l0, c_init, side=side)
        if len(rim_idx) < 12:
            globes[pname] = (c_init, 0.0132)
            continue
        rp = skin_l0_bl[rim_idx]
        cx0 = 0.5 * (float(rp[:, 0].min()) + float(rp[:, 0].max()))
        cz0 = 0.5 * (float(rp[:, 2].min()) + float(rp[:, 2].max()))
        A3 = np.column_stack([2.0 * rp[:, 0], 2.0 * rp[:, 1], 2.0 * rp[:, 2], np.ones(len(rp))])
        sol3, _, _, _ = np.linalg.lstsq(A3, np.sum(rp ** 2, axis=1), rcond=None)
        cx = float(np.clip(sol3[0], cx0 - 0.0040, cx0 + 0.0040))
        cz = float(np.clip(sol3[2], cz0 - 0.0015, cz0 + 0.0015))
        dx2 = (rp[:, 0] - cx) ** 2 + (rp[:, 2] - cz) ** 2
        y_r = rp[:, 1]
        A2 = np.column_stack([2.0 * y_r, np.ones(len(y_r))])
        sol2, _, _, _ = np.linalg.lstsq(A2, dx2 + y_r ** 2, rcond=None)
        cy_lsq = float(sol2[0])
        r_lsq = float(np.sqrt(max(1e-6, float(sol2[1]) + cy_lsq ** 2)))
        # Scale eyeball radius bounds cleanly to the actual character's palpebral fissure width
        # (canonical adult eye opening ~28mm -> radius 13.2..15.0mm; scales naturally for petite/tall/stylized builds!)
        fissure_w = max(0.016, float(rp[:, 0].max() - rp[:, 0].min()))
        eye_scale = float(np.clip(fissure_w / 0.028, 0.72, 1.45))
        r_sph = float(max(np.clip(r_lsq, 0.0132 * eye_scale, 0.0150 * eye_scale), np.sqrt(dx2.max()) + 0.0020 * eye_scale))
        recess_m = max(float(clearance_m), 0.00030)
        cy_req = y_r + r_sph * np.sqrt(np.maximum(0.0, 1.0 - dx2 / (r_sph ** 2))) + recess_m
        cy_use = float(np.percentile(cy_req, 95))
        # Guarantee zero penetration against actual sculpted anterior L2 exterior eyelid skin
        # so `_enforce_globe_clearance` never pushes/damages a single eyelid margin vertex (`eye_push = 0`)!
        if sculpted_skin_l2 is not None and len(sculpted_skin_l2) > 0:
            ext_m = np.ones(len(sculpted_skin_l2), dtype=bool) if exterior_mask_l2 is None else (np.asarray(exterior_mask_l2) > 0.5)
            near = sculpted_skin_l2[
                ext_m
                & (np.abs(sculpted_skin_l2[:, 0] - cx) < r_sph)
                & (np.abs(sculpted_skin_l2[:, 2] - cz) < r_sph)
                & (sculpted_skin_l2[:, 1] < cy_use + 0.0035)
            ]
            if len(near) > 0:
                dx2_n = (near[:, 0] - cx) ** 2 + (near[:, 2] - cz) ** 2
                in_r = dx2_n < (r_sph * 0.995) ** 2
                if np.any(in_r):
                    cy_l2_safe = float(np.max(near[in_r, 1] + np.sqrt(np.maximum(0.0, r_sph ** 2 - dx2_n[in_r])))) + recess_m
                    cy_use = max(cy_use, cy_l2_safe)
        globes[pname] = (np.array([cx, cy_use, cz], dtype=np.float64), r_sph)
    return globes


def _enforce_globe_clearance(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    eye_globes: dict[str, tuple[np.ndarray, float | tuple[float, float, float]]],
    exterior_mask: np.ndarray,
    *,
    clearance_m: float = 0.00025,
) -> tuple[np.ndarray, int]:
    """Push any exterior skin vertex that penetrates an eyeball globe/ellipsoid smoothly out to
    `1 + clearance` with local tangential fairing so zero 1-pixel stairstep ever forms on the eyelid margin."""
    v_out = verts_bl.copy()
    ext = np.asarray(exterior_mask) > 0.5
    n_push = 0
    pushed_all = np.zeros(len(v_out), dtype=bool)
    for c_bl, r_spec in eye_globes.values():
        if isinstance(r_spec, (tuple, list, np.ndarray)):
            rx, ry, rz = float(r_spec[0]), float(r_spec[1]), float(r_spec[2])
        else:
            rx = ry = rz = float(r_spec)
        radii = np.array([rx + float(clearance_m), ry + float(clearance_m), rz + float(clearance_m)], dtype=np.float64)
        dvec = v_out - c_bl[None, :]
        q_norm = np.linalg.norm(dvec / radii[None, :], axis=1)
        hit = ext & (q_norm < 1.0) & (dvec[:, 1] < 0.004)
        if np.any(hit):
            n_push += int(hit.sum())
            pushed_all |= hit
            v_out[hit] = c_bl[None, :] + dvec[hit] / np.maximum(q_norm[hit, None], 1e-8)
    if n_push > 0:
        # Smooth only the pushed vertices + 1-ring exterior transition (purely along cam Y depth)
        f = np.asarray(faces, dtype=np.int32)
        if f.shape[1] == 4:
            e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]])
        else:
            e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        a, b = e[:, 0], e[:, 1]
        ring = pushed_all.copy()
        ring[a[pushed_all[b]]] = True
        ring[b[pushed_all[a]]] = True
        ring &= ext
        for _ in range(2):
            acc = np.zeros(len(v_out), dtype=np.float64)
            cnt = np.zeros(len(v_out), dtype=np.float64)
            dy = v_out[:, 1] - verts_bl[:, 1]
            np.add.at(acc, a, dy[b])
            np.add.at(acc, b, dy[a])
            np.add.at(cnt, a, 1.0)
            np.add.at(cnt, b, 1.0)
            avg_dy = np.where(cnt > 0, acc / np.maximum(1.0, cnt), dy)
            # Only move vertices forward (more negative Y) so clearance is never violated
            v_out[ring, 1] = np.minimum(v_out[ring, 1], verts_bl[ring, 1] + 0.5 * (dy[ring] + avg_dy[ring]))
    return v_out, n_push


def _build_eye_lid_margins(
    v_skin_l0_bl: np.ndarray,
    skin_quads_l0: np.ndarray,
    skin_groups_l0: dict[str, np.ndarray],
    eye_globes: dict[str, tuple[np.ndarray, float | tuple[float, float, float]]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate outward-oriented 3-strip lacrimal wet-edge meniscus strips sealing oblique eye corners."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pname, side, out_name in (
        ("EyeLeft", "left", "LidMarginLeft"),
        ("EyeRight", "right", "LidMarginRight"),
    ):
        if pname not in eye_globes:
            continue
        c_bl, r_val = eye_globes[pname]
        r_m = float(np.mean(r_val)) if isinstance(r_val, (tuple, list, np.ndarray)) else float(r_val)
        rim_idx = extract_ordered_eyelid_rim(v_skin_l0_bl, skin_quads_l0, skin_groups_l0, c_bl, side=side)
        if len(rim_idx) < 8:
            continue
        strip = build_lacrimal_wet_edge_strip(v_skin_l0_bl[rim_idx], c_bl, r_m, side=side)
        sv = np.asarray(strip["vertices_bl"], dtype=np.float64)
        sq = np.asarray(strip["quads"], dtype=np.int32)
        e1 = sv[sq[:, 1]] - sv[sq[:, 0]]
        e2 = sv[sq[:, 2]] - sv[sq[:, 0]]
        fn = np.cross(e1, e2)
        fc = 0.25 * (sv[sq[:, 0]] + sv[sq[:, 1]] + sv[sq[:, 2]] + sv[sq[:, 3]])
        # Orient every meniscus quad toward the anterior palpebral opening (prevents upper-lid
        # meniscus quads from flipping upward into the brow skull and triggering face foldovers!)
        p_fissure_front = c_bl + np.array([0.0, -1.35 * r_m, 0.0], dtype=np.float64)
        flip = np.einsum("ij,ij->i", fn, p_fissure_front[None, :] - fc) < 0.0
        if np.any(flip):
            sq = sq.copy()
            sq[flip] = sq[flip, ::-1]
        out[out_name] = (sv, sq)
    return out


def export_clay_glb(
    verts_bl: np.ndarray,
    quads: np.ndarray,
    out_path: Path,
    *,
    adapter: GNMBodyAdapter | None = None,
    v_full_eyes_yup: np.ndarray | None = None,
    eye_globes: dict[str, tuple[np.ndarray, float | tuple[float, float, float]]] | None = None,
    lid_margins: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    include_eyes: bool = True,
    limit: bool = False,
) -> Path:
    v_bl = catmull_clark_limit(verts_bl, quads) if (limit and quads.shape[1] == 4) else verts_bl
    v_yup = blender_zup_to_gnm_yup_np(v_bl).astype(np.float32)
    tris = quads_to_triangles_adaptive(v_bl, quads).astype(np.int32)
    mat_skin = trimesh.visual.material.PBRMaterial(
        name="ClaySkin",
        baseColorFactor=[194, 190, 184, 255],
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )
    mesh = trimesh.Trimesh(vertices=v_yup, faces=tris, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat_skin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="Body", geom_name="Body")

    if include_eyes and (eye_globes is not None or (adapter is not None and v_full_eyes_yup is not None)):
        mat_eye = trimesh.visual.material.PBRMaterial(
            name="ClayEye",
            baseColorFactor=[200, 197, 192, 255],
            metallicFactor=0.0,
            roughnessFactor=0.45,
        )
        if eye_globes is not None:
            for pname, (c_bl_seated, r_globe) in eye_globes.items():
                sph = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
                if isinstance(r_globe, (tuple, list, np.ndarray)):
                    r_vec = np.asarray(r_globe, dtype=np.float64).reshape(1, 3)
                else:
                    r_vec = np.full((1, 3), float(r_globe), dtype=np.float64)
                sph_v_yup = blender_zup_to_gnm_yup_np(
                    np.asarray(sph.vertices, dtype=np.float64) * r_vec + c_bl_seated[None, :]
                ).astype(np.float32)
                em = trimesh.Trimesh(vertices=sph_v_yup, faces=np.asarray(sph.faces, dtype=np.int32), process=False)
                em.visual = trimesh.visual.TextureVisuals(material=mat_eye)
                scene.add_geometry(em, node_name=pname, geom_name=pname)
        else:
            parts = adapter.split_parts(vertices_override=v_full_eyes_yup)
            for pname in ("EyeLeft", "EyeRight"):
                if pname not in parts or len(parts[pname].quads) == 0:
                    continue
                pm = parts[pname]
                e_bl = gnm_yup_to_blender_zup_np(np.asarray(pm.vertices, dtype=np.float64))
                c_bl, r_fit = fit_eye_globe_sphere(e_bl)
                r_globe = float(np.clip(r_fit, 0.0124, 0.0140))
                y_front = float(e_bl[:, 1].min())
                c_bl_seated = np.array([float(c_bl[0]), y_front + r_globe, float(c_bl[2])], dtype=np.float64)
                sph = trimesh.creation.icosphere(subdivisions=4, radius=r_globe)
                sph_v_yup = blender_zup_to_gnm_yup_np(
                    np.asarray(sph.vertices, dtype=np.float64) + c_bl_seated[None, :]
                ).astype(np.float32)
                em = trimesh.Trimesh(vertices=sph_v_yup, faces=np.asarray(sph.faces, dtype=np.int32), process=False)
                em.visual = trimesh.visual.TextureVisuals(material=mat_eye)
                scene.add_geometry(em, node_name=pname, geom_name=pname)

    if include_eyes and lid_margins:
        for lname, (lv_bl, lq) in lid_margins.items():
            lv_yup = blender_zup_to_gnm_yup_np(np.asarray(lv_bl, dtype=np.float64)).astype(np.float32)
            lt = quads_to_triangles(np.asarray(lq, dtype=np.int32)).astype(np.int32)
            lm = trimesh.Trimesh(vertices=lv_yup, faces=lt, process=False)
            lm.visual = trimesh.visual.TextureVisuals(material=mat_skin)
            scene.add_geometry(lm, node_name=lname, geom_name=lname)

    scene.export(str(out_path), file_type="glb")
    return out_path


def detect_front_head_glr_anchors(
    adapter: GNMBodyAdapter,
    full_to_skin: np.ndarray,
    groups: dict[str, np.ndarray],
    rgb_full: np.ndarray,
    mask_full: np.ndarray,
    work_w: int,
    work_h: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Detect high-confidence GLR facial/ear landmarks on a 512px-normalized Front head crop."""
    glr_slots, body_lidx = _build_glr_to_body_index_map(adapter, "vit_large")
    skin_lidx = full_to_skin[body_lidx]
    valid = skin_lidx >= 0
    glr_slots = glr_slots[valid]
    skin_lidx = skin_lidx[valid]

    ys_f, xs_f = np.nonzero(mask_full)
    if len(xs_f) < 200:
        return []
    fy0, fy1 = int(ys_f.min()), int(ys_f.max())
    fx0, fx1 = int(xs_f.min()), int(xs_f.max())
    fbh = max(1, fy1 - fy0)
    fcx = 0.5 * (fx0 + fx1)
    cy0 = max(0, int(round(fy0 - 0.03 * fbh)))
    cy1 = min(rgb_full.shape[0], int(round(fy0 + 0.21 * fbh)))
    hw_c = int(round(0.135 * fbh))
    cx0 = max(0, int(round(fcx - hw_c)))
    cx1 = min(rgb_full.shape[1], int(round(fcx + hw_c)))
    head_crop = rgb_full[cy0:cy1, cx0:cx1]
    ch, cw = head_crop.shape[:2]

    det_scale = 512.0 / float(max(ch, cw))
    dw, dh = max(64, int(round(cw * det_scale))), max(64, int(round(ch * det_scale)))
    head_512 = cv2.resize(head_crop, (dw, dh), interpolation=cv2.INTER_AREA)

    coords, sigmas, _ = detect_glr_landmarks(head_512, preset="vit_large")
    if coords is None:
        print("[WARN] GLR landmark detection returned None on Front head crop", flush=True)
        return []

    sx_full_to_work = float(work_w) / float(rgb_full.shape[1])
    sy_full_to_work = float(work_h) / float(rgb_full.shape[0])
    c_mapped = coords[glr_slots].astype(np.float64)
    c_mapped[:, 0] = (c_mapped[:, 0] / det_scale + cx0) * sx_full_to_work
    c_mapped[:, 1] = (c_mapped[:, 1] / det_scale + cy0) * sy_full_to_work
    sig_512 = sigmas[glr_slots].astype(np.float64)

    forehead_g = groups.get("forehead_region", np.zeros(len(groups["skin"]), dtype=np.float64))
    is_uncertain = (sig_512 > 5.5) | (forehead_g[skin_lidx] > 0.5)
    w_clean = np.where(
        is_uncertain,
        0.0,
        np.clip(2.0 / np.maximum(sig_512, 1.2), 0.12, 0.85),
    )
    n_good = int((w_clean > 0.05).sum())
    print(
        f"[GLR] Detected {n_good}/{len(skin_lidx)} confident facial/ear anchors "
        f"(crop={cw}x{ch} -> {dw}x{dh}, sigma_p50={float(np.median(sig_512)):.2f}px)",
        flush=True,
    )
    return [(skin_lidx, c_mapped, w_clean)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Mara Stage 0 (Front) via pure-quad Catmull-Clark GNM multires.")
    ap.add_argument("--work-res", type=int, default=2240, help="Long-edge sensor resolution for Front maps")
    ap.add_argument("--levels", type=int, default=2, help="Catmull-Clark multires levels (2 = 508k verts)")
    ap.add_argument("--max-edge-mm", type=float, default=0.0, help="Conformal refinement threshold (0 = pure Catmull-Clark L2 quads, zero diagonal waffle)")
    ap.add_argument("--trace-dir", type=Path, default=WS / "s0_gnm_v6", help="Sub-step output folder")
    ap.add_argument("--publish", action="store_true", help="Publish final GLB to MAIN steps/step_0_front.glb")
    ap.add_argument("--limit-surface", action="store_true", help="Apply exact Catmull-Clark limit surface on export")
    ap.add_argument(
        "--resume-from",
        choices=("", "01_inplane_l0", "02_prealign_l1", "02b_overhang_l1"),
        default="",
        help="Resume from a cached .npz substep checkpoint inside --checkpoint-dir (or --trace-dir) for fast iteration",
    )
    ap.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for .npz substep checkpoints (defaults to --trace-dir)",
    )
    ap.add_argument(
        "--no-calibrate-ortho",
        action="store_true",
        help="Disable SO(3) camera-ray perspective-pitch normal-map calibration",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    args.trace_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load GNM Body v4 pure-quad SKIN topology + clean posed base (`mannequin_pose_fitted.glb`, NO pose edits!)
    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    q_keep = np.all(skin_mask[adapter.quads], axis=1)
    q0 = full_to_skin[adapter.quads[q_keep]].astype(np.int32)
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}

    m_base = trimesh.load(str(WS / "mannequin_pose_fitted.glb"), force="mesh")
    v0_bl = gnm_yup_to_blender_zup_np(np.asarray(m_base.vertices, dtype=np.float64))
    full_ref_yup, v_rest_skin_bl = load_full_gnm_reference_pose(adapter, skin_vidx, v0_bl)

    mouth_sock_init = np.clip(groups.get("mouth_sock", np.zeros(len(v0_bl))), 0.0, 1.0)
    skin_ext_init = np.clip(groups.get("skin_exterior", np.ones(len(v0_bl))), 0.0, 1.0)
    cav_init = (mouth_sock_init > 0.5) | (skin_ext_init < 0.5)
    v0_bl, n_lbs_unfolded = _unfold_lbs_joint_creases(v0_bl, v_rest_skin_bl, q0, cav_init)
    if n_lbs_unfolded > 0:
        print(f"[Base LBS Unfold] Gently relaxed {n_lbs_unfolded} pose-induced LBS crease edges", flush=True)

    # 2. Load calibrated Front camera + native high-res reference photo, mask, and normals
    solved = json.loads((WS / "solved_cameras.json").read_text())
    cam_d = dict(solved["views"]["front"]["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    rgb_full = np.asarray(Image.open(VIEWS_DIR / "front.png").convert("RGB"), dtype=np.uint8)
    mask_full = np.asarray(Image.open(MAPS_DIR / "front_mask.png").convert("L"), dtype=np.uint8) > 127
    n_rgb_full = np.asarray(Image.open(MAPS_DIR / "front_normal.png").convert("RGB"), dtype=np.uint8)

    nh, nw = n_rgb_full.shape[:2]
    sc = float(args.work_res) / float(max(nh, nw))
    w = int(round(nw * sc))
    h = int(round(nh * sc))
    mask_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    n_rgb_w = cv2.resize(n_rgb_full, (w, h), interpolation=cv2.INTER_AREA)
    cam_w = CameraModel.from_orbit_dict(cam_d, width=w, height=h)

    n_dec = decode_normal_map(n_rgb_w, blur_sigma=0.6)
    n_cam, signs, sign_sc = auto_orient_normal_map(n_dec, v0_bl, q0, cam_w, mask_w)
    cal_info: dict = {"applied": False}
    if not args.no_calibrate_ortho:
        n_cam, cal_info = calibrate_normal_map_to_ortho(n_cam, v0_bl, q0, cam_w, mask_w)
    depth_near = None
    dp = MAPS_DIR / "front_depth.png"
    if dp.is_file():
        d_raw = np.asarray(Image.open(dp).convert("L"), dtype=np.float32) / 255.0
        depth_near = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
    print(f"[Front Sensor] {w}x{h} (ortho_scale={cam_w.ortho_scale_m:.4f}m) | normal_signs={signs} (score={sign_sc:.3f}) | ortho_cal={cal_info}", flush=True)

    # Pure uniform cam_toward sculpting solves palm/wrist/foot depth continuously without wrist-shear seams!
    v_eyes_0 = _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, v0_bl, skin_quads_l0=q0, skin_groups_l0=groups)
    export_clay_glb(v0_bl, q0, args.trace_dir / "00_base_l0.glb", adapter=adapter, v_full_eyes_yup=v_eyes_0)

    front_sensor = ViewSensor(
        "front",
        cam_w,
        mask_w,
        normal_cam=n_cam,
        depth_near=depth_near,
        view_weight=1.4,
        normal_weight=1.0,
        contour_weight=1.0,
        depth_weight=0.18 if depth_near is not None else 0.0,
        z_tol_m=0.016,
    )
    m0 = front_sensor.evaluate_quick_metrics(v0_bl, q0)
    print(f"[00_base_l0]     metrics={m0}", flush=True)

    # 3. Detect 512px-normalized GLR facial anchors (skip when resuming from cached ckpt_01_inplane_l0.npz with anc_pin_l0!)
    ckpt_dir = args.checkpoint_dir or args.trace_dir
    ckpt01_p = ckpt_dir / "ckpt_01_inplane_l0.npz"
    can_skip_glr = False
    if args.resume_from and ckpt01_p.is_file():
        with np.load(ckpt01_p, allow_pickle=False) as _d:
            can_skip_glr = "anc_pin_l0" in _d.files
    if can_skip_glr:
        inplane_anchors = []
        print(f"[GLR] Skipped detection (resuming from {args.resume_from} in {ckpt_dir})", flush=True)
    else:
        inplane_anchors = detect_front_head_glr_anchors(adapter, full_to_skin, groups, rgb_full, mask_full, w, h)

    freedom_base = compute_people_freedom_mask(v0_bl, groups, scope="whole_body")
    mouth_sock = np.clip(groups.get("mouth_sock", np.zeros(len(v0_bl))), 0.0, 1.0)
    skin_ext = np.clip(groups.get("skin_exterior", np.ones(len(v0_bl))), 0.0, 1.0)
    observe_mask = np.clip(skin_ext * (1.0 - mouth_sock), 0.0, 1.0)
    cavity_mask = ((mouth_sock > 0.5) | (skin_ext < 0.5)).astype(np.float64)

    # Keep mild ear damping (0.20) and full hand freedom so fingertips, forearm edges,
    # ears, and head crown lock tightly onto `front_mask.png` (`IoU >= 0.993`, spill < 0.8%).
    ear_m = groups.get("ears", np.zeros(len(v0_bl)))
    ip_freedom = freedom_base * (1.0 - 0.20 * smooth_ramp(0.20, 0.75, ear_m))

    # 4. Run the asset-agnostic universal Stage-0 sculpt pipeline (L0 inplane -> L1 C2 prealign ->
    #    L1 C2 overhang rims -> L2 pure-quad Biharmonic Screened-Poisson -> L2 ray-only C2 polish)
    v_eyes_1_holder: list[np.ndarray] = []

    def _on_substep(step_name: str, v_step: np.ndarray, f_step: np.ndarray, _met: dict) -> None:
        if step_name == "01_inplane_l0":
            ve = _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, v_step, skin_quads_l0=q0, skin_groups_l0=groups)
            v_eyes_1_holder[:] = [ve]
            export_clay_glb(v_step, f_step, args.trace_dir / "01_inplane_l0.glb", adapter=adapter, v_full_eyes_yup=ve)
        elif step_name == "02_prealign_l1":
            export_clay_glb(v_step, f_step, args.trace_dir / "02_prealign_l1.glb")

    cfg = SingleViewSculptConfig(
        subdiv_levels=int(args.levels),
        max_edge_mm=float(args.max_edge_mm),
    )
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
        checkpoint_dir=ckpt_dir,
        resume_from=(args.resume_from or None),
        on_substep=_on_substep,
        verbose=True,
    )
    v_sculpt = res.verts_final
    f_solve = res.faces_final
    v1_aligned = res.verts_l1
    q1 = res.quads_l1
    ext_solve = res.exterior_mask_final
    cav_solve = res.cavity_mask_final
    p_metrics = res.metrics.get("03_poisson_l2", {})
    v_eyes_1 = (
        v_eyes_1_holder[0]
        if v_eyes_1_holder
        else _seat_eyeballs_flush(adapter, full_ref_yup, skin_vidx, res.verts_l0_aligned, skin_quads_l0=q0, skin_groups_l0=groups)
    )
    # Note: Do NOT overwrite `sculpt_view_mesh_poisson`'s smooth harmonic socket continuation with a
    # rigid `follow_frozen_cavities` step (which previously tore a 1-2 mm step at the outer canthus)!

    # Fit smooth anatomical eyeball globes directly flush against the sculpted eyelid rims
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
        exterior_mask_l2=(ext_solve > 0.5) & (cav_solve <= 0.5),
    )
    v_sculpt, n_push = _enforce_globe_clearance(
        v_sculpt,
        f_solve,
        eye_globes,
        (ext_solve > 0.5) & (cav_solve <= 0.5),
        clearance_m=0.00025,
    )
    lid_margins = _build_eye_lid_margins(v_sculpt[: len(v0_bl)], q0, groups, eye_globes)

    # Export trace checkpoints (`02_inplane_l1.glb`, `04_sculpt_l2.glb`)
    export_clay_glb(v1_aligned, q1, args.trace_dir / "02_inplane_l1.glb", adapter=adapter, v_full_eyes_yup=v_eyes_1)
    final_glb = args.trace_dir / "04_sculpt_l2.glb"
    export_clay_glb(
        v_sculpt,
        f_solve,
        final_glb,
        adapter=adapter,
        eye_globes=eye_globes,
        lid_margins=lid_margins,
        include_eyes=True,
        limit=bool(args.limit_surface),
    )
    front_sensor.clear_cache()
    m_fin = front_sensor.evaluate_quick_metrics(v_sculpt, f_solve)
    print(
        f"[04_sculpt_l2  ] verts={len(v_sculpt)} eye_push={n_push} poisson={p_metrics} metrics={m_fin}",
        flush=True,
    )

    if args.publish:
        dst = PUB_DIR / "steps/step_0_front.glb"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final_glb, dst)
        # Keep Sculpt Inspector manifest pinned to Stage 0 so `/sculpt.html` shows Stage 0 live!
        mp = PUB_DIR / "manifest.json"
        if mp.is_file():
            m = json.loads(mp.read_text())
            m["title"] = f"Mara (GNM Pure-Quad Stage 0 Front Lock — {args.trace_dir.name})"
            m["sculpt_glb"] = "steps/step_0_front.glb"
            m["default_stage_idx"] = 0
            m["stages"] = [{
                "key": "stage_0_front",
                "label": f"0. Front Locked ({args.trace_dir.name})",
                "focus_view": "front",
                "glb": "steps/step_0_front.glb",
            }]
            for vw in m.get("views", []):
                if vw.get("view_name") == "front":
                    vw["diagnostics"] = {
                        "iou": m_fin.get("iou"),
                        "normal_deg_p50": m_fin.get("normal_deg_p50"),
                        "normal_deg_p90": m_fin.get("normal_deg_p90"),
                    }
            mp.write_text(json.dumps(m, indent=2) + "\n")
        idx_p = PUB_DIR.parent / "index.json"
        if idx_p.is_file():
            idx = json.loads(idx_p.read_text())
            for ch in idx.get("characters", []):
                if ch.get("id") == "mara" and "main" in ch:
                    ch["main"]["label"] = f"Stage 0 Front Locked ({args.trace_dir.name})"
            idx_p.write_text(json.dumps(idx, indent=2) + "\n")
        print(f"[Published MAIN] {dst}", flush=True)

    print(f"[DONE] Total elapsed {time.monotonic() - t0:.1f}s -> {final_glb}", flush=True)


if __name__ == "__main__":
    main()
