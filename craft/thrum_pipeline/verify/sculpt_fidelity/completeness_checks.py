"""Intrinsic 3D & off-axis completeness detectors for bare-clay character and generic sculpts.

Catches structural defects that global camera-view medians miss or misclassify on noisy H3 photos:
  1. 8-bisector raking-light seam-ridge chains (`max_bisector_seam_span_mm`) & 3D mesh ridges
  2. Punctured / cratered pockets in underarms, lateral ribcage, neck, cheek, behind ears
  3. Double-ear / anterior temple ghost-ear stamp & profile ear misregistration
  4. Arm / forearm cross-sectional thinning & posterior longitudinal step shelves
  5. Foot anterior-posterior stretch (vs body height and base mesh)
  6. Cranial crown flat-slice plateau
  7. Hand distortion (stretch, sharp creases, opposing-surface crush)
  8. Gluteal multi-slash / broken-cleft continuity & asymmetry
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ...gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from ...sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)

DEFAULT_COMPLETENESS_THRESHOLDS: dict[str, float] = {
    "max_bisector_seam_span_mm": 62.0,
    "max_crater_depth_mm": 9.5,
    "max_crater_count": 0.0,
    "max_ear_profile_offset_mm": 10.5,
    "max_temple_ghost_ear_deg": 4.2,
    "min_arm_roundness_ratio": 0.50,
    "min_arm_thinness_vs_base": 0.72,
    "max_arm_shelf_span_mm": 48.0,
    "max_foot_stretch_ratio": 1.15,
    "max_foot_len_to_height": 0.178,
    "min_forefoot_thickness_to_height": 0.0145,
    "max_foot_stagger_to_height": 0.024,
    "max_dorsal_foot_rough_deg": 5.0,
    "max_crown_flat_width_mm": 74.0,
    "max_hand_fold_edges": 45.0,
    "max_hand_area_stretch_p99": 3.2,
    "max_hand_twisted_verts_gt60": 115.0,
    "max_glute_extra_slashes": 0.0,
    "max_glute_asym_mm": 11.0,
    "min_glute_cleft_depth_mm": 6.0,
}

_GNM_CACHE: dict[str, Any] = {}


def _get_gnm_skin_groups() -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    if "groups" in _GNM_CACHE:
        return _GNM_CACHE["groups"]
    try:
        from ...sculpt.sparse_multires import quads_to_triangles

        adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
        skin_mask = adapter.vertex_groups["skin"] > 0.5
        skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
        groups = {k: np.asarray(v[skin_vidx], dtype=np.float32) for k, v in adapter.vertex_groups.items()}
        full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
        full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
        q0 = full_to_skin[adapter.quads[np.all(skin_mask[adapter.quads], axis=1)]].astype(np.int32)
        _GNM_CACHE["f0"] = quads_to_triangles(q0)
        # Derive upper-arm groups from LBS skinning weights (`left_arm`, `right_arm` excluding elbow/forearm/hand)
        raw = np.load(adapter.npz_path, allow_pickle=True)
        w64 = np.asarray(raw["skinning_weights"], dtype=np.float32)[:, skin_vidx]
        jnames = list(adapter.control_joint_names)
        for side in ("left", "right"):
            idx_arm = [i for i, n in enumerate(jnames) if n == f"{side}_arm" or n.startswith(f"{side}_arm_twist")]
            if idx_arm:
                groups[f"{side}_upper_arm"] = np.clip(w64[idx_arm].sum(axis=0), 0.0, 1.0)
        res = (skin_vidx, groups)
    except Exception:
        res = None
    _GNM_CACHE["groups"] = res
    return res


def _build_edges(faces: np.ndarray, n_v: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e_raw = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    ea = np.minimum(e_raw[:, 0], e_raw[:, 1])
    eb = np.maximum(e_raw[:, 0], e_raw[:, 1])
    keys = ea.astype(np.int64) * n_v + eb.astype(np.int64)
    _, uidx = np.unique(keys, return_index=True)
    ea, eb = ea[uidx].astype(np.int32), eb[uidx].astype(np.int32)
    deg = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg, ea, 1.0)
    np.add.at(deg, eb, 1.0)
    return ea, eb, 1.0 / np.maximum(1.0, deg)


def _laplacian_smooth(arr: np.ndarray, ea: np.ndarray, eb: np.ndarray, inv_d: np.ndarray, passes: int, alpha: float = 0.5) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for _ in range(int(passes)):
        acc = np.zeros_like(out)
        np.add.at(acc, ea, out[eb])
        np.add.at(acc, eb, out[ea])
        avg = acc * inv_d if out.ndim == 1 else acc * inv_d[:, None]
        out = (1.0 - alpha) * out + alpha * avg
    return out


def _render_smooth_normals(v_bl: np.ndarray, faces: np.ndarray, vn: np.ndarray, cam: CameraModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize `(hit, smooth_normals_cam, z_buf)` with fast frame culling."""
    uv_all, _ = cam.project(v_bl)
    pad = 24.0
    in_v = (
        (uv_all[:, 0] >= -pad)
        & (uv_all[:, 0] <= cam.width + pad)
        & (uv_all[:, 1] >= -pad)
        & (uv_all[:, 1] <= cam.height + pad)
    )
    keep_f = np.flatnonzero(in_v[faces].any(axis=1))
    h, w = cam.height, cam.width
    if len(keep_f) == 0:
        return np.zeros((h, w), dtype=bool), np.zeros((h, w, 3), dtype=np.float32), np.full((h, w), np.inf, dtype=np.float32)
    sub_f = faces[keep_f]
    uniq_v, inv_f = np.unique(sub_f.ravel(), return_inverse=True)
    local_f = inv_f.reshape(-1, 3).astype(np.int32)
    v_sub = v_bl[uniq_v]
    vn_sub = vn[uniq_v]
    tb, z_buf = rasterize_triangle_id_and_depth(v_sub, local_f, cam)
    hit = tb >= 0
    sn = np.zeros((h, w, 3), dtype=np.float32)
    ys, xs = np.nonzero(hit)
    if len(xs):
        tids = tb[ys, xs]
        uv = uv_all[uniq_v]
        tv = local_f[tids]
        p0, p1, p2 = uv[tv[:, 0]], uv[tv[:, 1]], uv[tv[:, 2]]
        px, py = xs.astype(np.float64), ys.astype(np.float64)
        v0x, v0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
        v1x, v1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
        v2x, v2y = px - p0[:, 0], py - p0[:, 1]
        denom = v0x * v1y - v1x * v0y
        safe = np.where(np.abs(denom) > 1e-8, denom, 1.0)
        b1 = np.clip(np.where(np.abs(denom) > 1e-8, (v2x * v1y - v1x * v2y) / safe, 1.0 / 3.0), 0.0, 1.0)
        b2 = np.clip(np.where(np.abs(denom) > 1e-8, (v0x * v2y - v2x * v0y) / safe, 1.0 / 3.0), 0.0, 1.0)
        b0 = np.clip(1.0 - b1 - b2, 0.0, 1.0)
        bs = np.maximum(1e-8, b0 + b1 + b2)
        nw = unit_vectors((b0 / bs)[:, None] * vn_sub[tv[:, 0]] + (b1 / bs)[:, None] * vn_sub[tv[:, 1]] + (b2 / bs)[:, None] * vn_sub[tv[:, 2]])
        sn[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)
    return hit, sn, z_buf


def _detect_ridge_chains_in_normal_image(
    sn: np.ndarray,
    hit: np.ndarray,
    z_buf: np.ndarray,
    mm_per_px: float,
    *,
    lap_thresh_deg: float = 4.6,
    min_aspect: float = 2.8,
    min_area_px: int = 12,
    depth_cliff_mm: float = 8.5,
) -> tuple[float, list[dict[str, Any]]]:
    """Find elongated narrow high-curvature ridge/seam/shelf chains on an interior normal buffer."""
    h, w = hit.shape
    dist_in = cv2.distanceTransform(hit.astype(np.uint8), cv2.DIST_L2, 5)
    dz = np.zeros((h, w), dtype=np.float32)
    ok_x = hit[:, 1:] & hit[:, :-1]
    if np.any(ok_x):
        dx = np.where(ok_x, np.abs(z_buf[:, 1:] - z_buf[:, :-1]) * 1000.0, 0.0).astype(np.float32)
        np.maximum(dz[:, :-1], dx, out=dz[:, :-1])
        np.maximum(dz[:, 1:], dx, out=dz[:, 1:])
    ok_y = hit[1:, :] & hit[:-1, :]
    if np.any(ok_y):
        dy = np.where(ok_y, np.abs(z_buf[1:, :] - z_buf[:-1, :]) * 1000.0, 0.0).astype(np.float32)
        np.maximum(dz[:-1, :], dy, out=dz[:-1, :])
        np.maximum(dz[1:, :], dy, out=dz[1:, :])
    cliff_dil = cv2.dilate((dz > depth_cliff_mm).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    interior = hit & (dist_in > 3.5) & (~cliff_dil)
    if int(interior.sum()) < 80:
        return 0.0, []

    lap_k = np.array([[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
    l2 = np.zeros((h, w), dtype=np.float32)
    for c in range(3):
        lc = cv2.filter2D(sn[..., c], cv2.CV_32F, lap_k)
        l2 += lc * lc
    lap_deg = np.rad2deg(np.sqrt(np.maximum(0.0, l2)))
    ridge_u8 = (interior & (lap_deg > float(lap_thresh_deg))).astype(np.uint8)
    ridge_u8 = cv2.morphologyEx(ridge_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(ridge_u8, connectivity=8)
    chains: list[dict[str, Any]] = []
    max_span = 0.0
    for cid in range(1, ncc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        ys, xs = np.nonzero(lbl == cid)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        cov = (pts_c.T @ pts_c) / max(1, len(pts))
        evals = np.linalg.eigvalsh(cov)
        aspect = float(np.sqrt(max(evals[1], 1e-6) / max(evals[0], 1e-2)))
        span_mm = float(np.hypot(st[cid, cv2.CC_STAT_WIDTH], st[cid, cv2.CC_STAT_HEIGHT])) * mm_per_px
        if aspect >= min_aspect or span_mm >= 48.0:
            pk = float(lap_deg[ys, xs].max())
            chains.append({"span_mm": round(span_mm, 1), "aspect": round(aspect, 2), "area_px": area, "peak_deg": round(pk, 1)})
            max_span = max(max_span, span_mm)
    chains.sort(key=lambda d: d["span_mm"], reverse=True)
    return round(max_span, 1), chains[:5]


def _check_bisector_seams(v_bl: np.ndarray, faces: np.ndarray, vn: np.ndarray) -> dict[str, Any]:
    bmin, bmax = v_bl.min(axis=0), v_bl.max(axis=0)
    center = 0.5 * (bmin + bmax)
    span_z = float(max(0.15, bmax[2] - bmin[2]))
    scale_m = span_z * 1.10
    tw, th = 320, 480
    mm_per_px = (scale_m * 1000.0) / float(tw)
    bisectors = [
        ("b1_p22", 22.5, 10.0),
        ("b2_m22", -22.5, 10.0),
        ("b3_p67", 67.5, 8.0),
        ("b4_m67", -67.5, 8.0),
        ("b5_p112", 112.5, -10.0),
        ("b6_m112", -112.5, -10.0),
        ("b7_p157", 157.5, 8.0),
        ("b8_m157", -157.5, -10.0),
    ]
    per_view: dict[str, float] = {}
    worst_span = 0.0
    worst_view = ""
    worst_chains: list[dict[str, Any]] = []
    for tag, az_d, el_d in bisectors:
        cam = CameraModel.from_orbit_dict(
            {"camera_mode": "ortho", "azimuth_deg": az_d, "elevation_deg": el_d, "distance_m": 2.5, "ortho_scale_m": scale_m, "target_blender_m": center.tolist()},
            width=tw,
            height=th,
        )
        hit, sn, zb = _render_smooth_normals(v_bl, faces, vn, cam)
        span, chains = _detect_ridge_chains_in_normal_image(sn, hit, zb, mm_per_px, lap_thresh_deg=4.6, min_aspect=3.0, min_area_px=12)
        per_view[tag] = span
        if span > worst_span:
            worst_span = span
            worst_view = tag
            worst_chains = chains
    # Targeted <=2.2mm/px raking views for lateral neck X-creases, back vertical seams, and outer calf zipper seams
    if span_z >= 0.8:
        z_min_b = float(bmin[2])
        cx_b, cy_b = float(center[0]), float(center[1])
        zoom_specs = [
            ("neck_p55", 55.0, 0.0, [cx_b, cy_b, z_min_b + 0.81 * span_z], 0.24 * span_z),
            ("neck_m55", -55.0, 0.0, [cx_b, cy_b, z_min_b + 0.81 * span_z], 0.24 * span_z),
            ("back_180", 180.0, 0.0, [cx_b, cy_b, z_min_b + 0.64 * span_z], 0.36 * span_z),
            ("back_p135", 135.0, 0.0, [cx_b, cy_b, z_min_b + 0.64 * span_z], 0.36 * span_z),
            ("back_m135", -135.0, 0.0, [cx_b, cy_b, z_min_b + 0.64 * span_z], 0.36 * span_z),
            ("calf_p135", 135.0, -5.0, [cx_b, cy_b, z_min_b + 0.17 * span_z], 0.28 * span_z),
            ("calf_m135", -135.0, -5.0, [cx_b, cy_b, z_min_b + 0.17 * span_z], 0.28 * span_z),
        ]
        zw, zh = 320, 320
        for tag, az_d, el_d, tgt_z, sc_z in zoom_specs:
            mm_px_z = (sc_z * 1000.0) / float(zw)
            cam_z = CameraModel.from_orbit_dict(
                {"camera_mode": "ortho", "azimuth_deg": az_d, "elevation_deg": el_d, "distance_m": 2.5, "ortho_scale_m": sc_z, "target_blender_m": tgt_z},
                width=zw,
                height=zh,
            )
            hit_z, sn_z, zb_z = _render_smooth_normals(v_bl, faces, vn, cam_z)
            span_z_r, chains_z = _detect_ridge_chains_in_normal_image(sn_z, hit_z, zb_z, mm_px_z, lap_thresh_deg=4.6, min_aspect=3.0, min_area_px=14)
            per_view[tag] = span_z_r
            if span_z_r > worst_span:
                worst_span = span_z_r
                worst_view = tag
                worst_chains = chains_z
    return {
        "max_bisector_seam_span_mm": round(worst_span, 1),
        "worst_view": worst_view,
        "per_view_span_mm": per_view,
        "top_chains": worst_chains,
    }


def _check_3d_craters(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    inv_d: np.ndarray,
    exclude_v: np.ndarray | None = None,
    *,
    v_base_bl: np.ndarray | None = None,
    passes_override: int | None = None,
) -> dict[str, Any]:
    """Detect deep un-evidenced concave holes/craters (underarm, side ribcage, behind-ear, neck, cheek).

    Dilates the local wall normal angle (`ang_1r`) by 1 ring so pit bottoms (where `d_in` peaks
    while local normal aligns with `vn_env`) inherit their surrounding crater wall slope. When
    `v_base_bl` with matching vertex count is supplied (e.g. L0 GNM prefix), measures *excess*
    inward depth above the base mesh's natural concavity.
    """
    n_v = len(v_bl)
    el_med = float(np.median(np.linalg.norm(v_bl[eb] - v_bl[ea], axis=1))) if len(ea) else 0.004
    if passes_override is not None:
        n_passes = int(passes_override)
    else:
        n_passes = int(np.clip(round((0.014 / max(0.001, el_med)) ** 2 / 0.45), 18, 80))
    v_env = _laplacian_smooth(v_bl, ea, eb, inv_d, passes=n_passes, alpha=0.55)
    vn_env = compute_vertex_normals(v_env, faces)
    d_in_mm = np.einsum("ij,ij->i", v_env - v_bl, vn_env) * 1000.0
    n_ang_deg = np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", vn, vn_env), -1.0, 1.0)))

    # Dilate wall normal angle 1 ring onto pit bottoms
    ang_1r = n_ang_deg.copy()
    np.maximum.at(ang_1r, ea, n_ang_deg[eb])
    np.maximum.at(ang_1r, eb, n_ang_deg[ea])

    use_excess = v_base_bl is not None and len(v_base_bl) == n_v
    if use_excess:
        v_env_b = _laplacian_smooth(v_base_bl, ea, eb, inv_d, passes=n_passes, alpha=0.55)
        vn_env_b = compute_vertex_normals(v_env_b, faces)
        d_in_base_mm = np.einsum("ij,ij->i", v_env_b - v_base_bl, vn_env_b) * 1000.0
        d_eff_mm = d_in_mm - np.maximum(0.0, d_in_base_mm)
    else:
        d_eff_mm = d_in_mm

    ok = np.ones(n_v, dtype=bool)
    if exclude_v is not None:
        ok &= ~exclude_v

    pit_v = ok & (d_eff_mm > 5.5) & (ang_1r > 24.0)
    pit_idx = np.flatnonzero(pit_v)
    min_verts = 3
    if len(pit_idx) < min_verts:
        return {"max_crater_depth_mm": round(float(d_eff_mm[ok].max()) if np.any(ok) else 0.0, 2), "crater_count": 0, "craters": []}

    pts = v_bl[pit_idx]
    vox = np.floor(pts / 0.045).astype(np.int64)
    uv, cnt = np.unique(vox, axis=0, return_counts=True)
    ord_i = np.argsort(-cnt)
    craters: list[dict[str, Any]] = []
    max_depth = 0.0
    for idx in ord_i:
        if int(cnt[idx]) < min_verts:
            continue
        mv = np.all(vox == uv[idx], axis=1)
        vi = pit_idx[mv]
        pk = float(d_eff_mm[vi].max())
        pk_ang = float(ang_1r[vi].max())
        c3 = pts[mv].mean(axis=0)
        if any(float(np.linalg.norm(c3 - np.asarray(cr["center_m"]))) < 0.055 for cr in craters):
            continue
        if use_excess:
            is_crater = (pk >= 7.8 and pk_ang >= 25.0) or (pk >= 6.2 and pk_ang >= 40.0)
        else:
            is_crater = pk >= 9.5 and pk_ang >= 25.0
        if not is_crater:
            continue
        craters.append(
            {
                "depth_mm": round(pk, 2),
                "max_wall_deg": round(pk_ang, 1),
                "verts": int(len(vi)),
                "center_m": [round(float(x), 4) for x in c3],
            }
        )
        max_depth = max(max_depth, pk)
    craters.sort(key=lambda d: d["depth_mm"], reverse=True)
    return {"max_crater_depth_mm": round(max_depth, 2), "crater_count": len(craters), "craters": craters[:8]}


def _check_double_ear_and_profile(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    gnm_groups: dict[str, np.ndarray],
    vdata_map: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Detect double-ear ghost stamping on the anterior temple & 3D-vs-profile ear misregistration."""
    n0 = len(gnm_groups["skin"])
    if len(v_bl) < n0 or vdata_map is None:
        return {"max_ear_profile_offset_mm": 0.0, "max_temple_ghost_ear_deg": 0.0, "sides": {}}

    ears_m = gnm_groups["ears"] > 0.5
    v_l0 = v_bl[:n0]
    sides_out: dict[str, Any] = {}
    max_off = 0.0
    max_ghost = 0.0
    for vname, sign_x in (("west", -1.0), ("east", +1.0)):
        if vname not in vdata_map:
            continue
        vd = vdata_map[vname]
        cam = vd["cam"]
        # GNM/Blender: left ear is +X (seen by west +90°), right ear is -X (seen by east -90°)
        side_m = ears_m & ((v_l0[:, 0] > 0.0) if vname == "west" else (v_l0[:, 0] < 0.0))
        if int(side_m.sum()) < 20:
            continue
        ear_pts = v_l0[side_m]
        ear_c = ear_pts.mean(axis=0)
        uv_ear, _ = cam.project(ear_c.reshape(1, 3))
        eu, ev = float(uv_ear[0, 0]), float(uv_ear[0, 1])
        ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(cam.width) / 1.5
        mm_per_px = 1000.0 / max(1.0, ppm)

        # Render zoomed side normal around ear + anterior temple (-45mm .. +35mm along camera right)
        box_m = 0.14
        cam_z = CameraModel.from_orbit_dict(
            {"camera_mode": "ortho", "azimuth_deg": 90.0 if vname == "west" else -90.0, "elevation_deg": 0.0, "distance_m": 2.0, "ortho_scale_m": box_m, "target_blender_m": ear_c.tolist()},
            width=220,
            height=220,
        )
        hit_z, sn_z, _ = _render_smooth_normals(v_bl, faces, vn, cam_z)
        # Band-pass relief (sigma=3.5px ~ 2.2mm vs broad cheek curvature) catches stamped ghost ears
        l_hp = np.rad2deg(np.sqrt(sum((sn_z[..., c] - cv2.GaussianBlur(sn_z[..., c], (0, 0), 3.5)) ** 2 for c in range(3))))
        # Direction from ear toward front of face in zoomed side camera
        front_sign = 1.0 if (cam_z.right @ np.array([0.0, -1.0, 0.0])) > 0.0 else -1.0
        px_per_mm_z = 220.0 / (box_m * 1000.0)
        cx_z, cy_z = 110.0, 110.0
        yy, xx = np.mgrid[0:220, 0:220]
        dx_front_mm = (xx - cx_z) * front_sign / px_per_mm_z
        dz_mm = (cy_z - yy) / px_per_mm_z

        # Anterior temple zone (14..42 mm in front of 3D ear root, same vertical span as ear)
        temple_m = hit_z & (dx_front_mm >= 14.0) & (dx_front_mm <= 42.0) & (np.abs(dz_mm) <= 26.0)
        cheek_ref_m = hit_z & (dx_front_mm >= 44.0) & (dx_front_mm <= 62.0) & (np.abs(dz_mm) <= 26.0)
        ghost_p95 = float(np.percentile(l_hp[temple_m], 95)) if int(temple_m.sum()) > 30 else 0.0
        base_p95 = float(np.percentile(l_hp[cheek_ref_m], 95)) if int(cheek_ref_m.sum()) > 30 else 1.5
        ghost_excess = max(0.0, ghost_p95 - max(1.8, 1.35 * base_p95))

        # Reference ear relief offset vs 3D ear centroid (in work image coords)
        lap_k = np.array([[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
        n_ref = vd["n_ref"]
        mask_r = vd["mask"]
        lr_ref = np.rad2deg(np.sqrt(sum(cv2.filter2D(n_ref[..., c].astype(np.float32), cv2.CV_32F, lap_k) ** 2 for c in range(3))))
        r_px_x = int(round(48.0 / mm_per_px))
        r_px_z = int(round(36.0 / mm_per_px))
        x0, x1 = max(0, int(round(eu)) - r_px_x), min(mask_r.shape[1], int(round(eu)) + r_px_x)
        y0, y1 = max(0, int(round(ev)) - r_px_z), min(mask_r.shape[0], int(round(ev)) + r_px_z)
        off_mm = 0.0
        if (x1 - x0) > 10 and (y1 - y0) > 10:
            sub_m = cv2.erode(mask_r[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            sub_l = np.where(sub_m, lr_ref[y0:y1, x0:x1], 0.0)
            if float(sub_l.max()) > 1.0:
                thr_e = float(np.percentile(sub_l[sub_m], 92)) if np.any(sub_m) else 1.0
                ey_pk, ex_pk = np.nonzero(sub_l >= thr_e)
                if len(ex_pk) >= 4:
                    ref_u = float(x0 + np.median(ex_pk))
                    off_mm = abs(ref_u - eu) * mm_per_px

        sides_out[vname] = {"ear_profile_offset_mm": round(off_mm, 1), "temple_ghost_ear_deg": round(ghost_excess, 2)}
        max_off = max(max_off, off_mm)
        max_ghost = max(max_ghost, ghost_excess)
    return {
        "max_ear_profile_offset_mm": round(max_off, 1),
        "max_temple_ghost_ear_deg": round(max_ghost, 2),
        "sides": sides_out,
    }


def _check_limb_tubes_and_shelves(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    v_base_bl: np.ndarray | None,
    gnm_groups: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Check left/right arm cross-sectional thickness/roundness and longitudinal posterior shelves."""
    n0 = len(gnm_groups["skin"])
    if len(v_bl) < n0:
        return {"min_arm_roundness_ratio": 1.0, "min_arm_thinness_vs_base": 1.0, "max_arm_shelf_span_mm": 0.0, "arms": {}}
    v_l0 = v_bl[:n0]
    vb_l0 = v_base_bl[:n0] if (v_base_bl is not None and len(v_base_bl) >= n0) else None
    arms_out: dict[str, Any] = {}
    min_round = 1.0
    min_thin = 1.0
    max_shelf = 0.0

    for side in ("left", "right"):
        for seg in ("forearm", "upper_arm"):
            gkey = f"{side}_{seg}"
            if gkey not in gnm_groups:
                continue
            sel = gnm_groups[gkey] > 0.55
            if int(sel.sum()) < 30:
                continue
            pts = v_l0[sel]
            c = pts.mean(axis=0)
            _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
            axis = vt[0]
            t_proj = (pts - c) @ axis
            t0, t1 = float(np.percentile(t_proj, 12)), float(np.percentile(t_proj, 88))
            if t1 - t0 < 0.04:
                continue
            u1, u2 = vt[1], vt[2]
            round_vals = []
            minor_vals = []
            minor_base_vals = []
            bins = np.linspace(t0, t1, 6)
            for bi in range(len(bins) - 1):
                in_b = (t_proj >= bins[bi]) & (t_proj < bins[bi + 1])
                if int(in_b.sum()) < 10:
                    continue
                p2 = np.column_stack([(pts[in_b] - c) @ u1, (pts[in_b] - c) @ u2])
                p2 -= p2.mean(axis=0, keepdims=True)
                ev = np.sort(np.linalg.eigvalsh((p2.T @ p2) / len(p2)))
                if ev[1] > 1e-6:
                    r_maj = float(np.sqrt(ev[1]))
                    r_min = float(np.sqrt(max(ev[0], 1e-8)))
                    round_vals.append(r_min / r_maj)
                    minor_vals.append(r_min)
                    if vb_l0 is not None:
                        pb = vb_l0[sel][in_b]
                        pb2 = np.column_stack([(pb - pb.mean(axis=0)) @ u1, (pb - pb.mean(axis=0)) @ u2])
                        evb = np.sort(np.linalg.eigvalsh((pb2.T @ pb2) / len(pb2)))
                        minor_base_vals.append(float(np.sqrt(max(evb[0], 1e-8))))
            r_ratio = float(np.min(round_vals)) if round_vals else 1.0
            thin_ratio = (
                float(np.median(np.array(minor_vals) / np.maximum(1e-4, np.array(minor_base_vals))))
                if (minor_vals and minor_base_vals and len(minor_vals) == len(minor_base_vals))
                else 1.0
            )
            # Check posterior & lateral zoomed views of this arm segment for longitudinal step shelves
            shelf_span = 0.0
            scale_m = max(0.24, (t1 - t0) * 1.45)
            for az_off in (0.0, 90.0, 180.0, -90.0):
                cam_a = CameraModel.from_orbit_dict(
                    {"camera_mode": "ortho", "azimuth_deg": az_off, "elevation_deg": 0.0, "distance_m": 2.0, "ortho_scale_m": scale_m, "target_blender_m": c.tolist()},
                    width=200,
                    height=200,
                )
                hit_a, sn_a, zb_a = _render_smooth_normals(v_bl, faces, vn, cam_a)
                sp, _ = _detect_ridge_chains_in_normal_image(sn_a, hit_a, zb_a, scale_m * 1000.0 / 200.0, lap_thresh_deg=5.2, min_aspect=3.2, min_area_px=10)
                shelf_span = max(shelf_span, sp)
            arms_out[gkey] = {"min_roundness": round(r_ratio, 3), "thinness_vs_base": round(thin_ratio, 3), "max_shelf_span_mm": round(shelf_span, 1)}
            min_round = min(min_round, r_ratio)
            min_thin = min(min_thin, thin_ratio)
            max_shelf = max(max_shelf, shelf_span)
    return {
        "min_arm_roundness_ratio": round(min_round, 3),
        "min_arm_thinness_vs_base": round(min_thin, 3),
        "max_arm_shelf_span_mm": round(max_shelf, 1),
        "arms": arms_out,
    }


def _check_feet_and_crown(
    v_bl: np.ndarray,
    vn: np.ndarray,
    v_base_bl: np.ndarray | None,
    faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check stretched/pancaked/staggered/crumpled feet and flat-sliced cranial crown plateau."""
    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    bh = max(0.2, z_max - z_min)

    # Feet: length, stretch vs base, forefoot vertical thickness (pancake check), & L/R Y stagger
    foot_band = v_bl[:, 2] < (z_min + 0.085 * bh)
    foot_band_ff = v_bl[:, 2] < (z_min + 0.042 * bh)
    foot_ratio_h = 0.0
    foot_stretch = 1.0
    min_ff_thick_h = 1.0
    y0_sides: dict[float, float] = {}
    y0_base_sides: dict[float, float] = {}
    bh0_base = bh
    for sgn in (-1.0, 1.0):
        fm = foot_band & ((v_bl[:, 0] < 0.0) if sgn < 0 else (v_bl[:, 0] >= 0.0))
        if int(fm.sum()) < 20:
            continue
        f_len = float(v_bl[fm, 1].max() - v_bl[fm, 1].min())
        foot_ratio_h = max(foot_ratio_h, f_len / bh)
        if v_base_bl is not None and len(v_base_bl) > 20:
            z0 = float(v_base_bl[:, 2].min())
            bh0_base = max(0.2, float(v_base_bl[:, 2].max()) - z0)
            fb_m = (v_base_bl[:, 2] < z0 + 0.085 * bh0_base) & ((v_base_bl[:, 0] < 0.0) if sgn < 0 else (v_base_bl[:, 0] >= 0.0))
            if int(fb_m.sum()) >= 20:
                f_len0 = float(v_base_bl[fb_m, 1].max() - v_base_bl[fb_m, 1].min())
                foot_stretch = max(foot_stretch, f_len / max(0.05, f_len0))
                y0_base_sides[sgn] = float(v_base_bl[fb_m, 1].min())

        ff_m = foot_band_ff & ((v_bl[:, 0] < 0.0) if sgn < 0 else (v_bl[:, 0] >= 0.0))
        if int(ff_m.sum()) >= 20:
            p2 = v_bl[ff_m]
            y0, y1 = float(p2[:, 1].min()), float(p2[:, 1].max())
            y0_sides[sgn] = y0
            front_h = p2[p2[:, 1] < y0 + 0.50 * (y1 - y0)]
            if len(front_h) >= 12:
                gx = np.floor(front_h[:, 0] / 0.012).astype(np.int64)
                gy = np.floor(front_h[:, 1] / 0.012).astype(np.int64)
                keys = gx * 100000 + gy
                uk, invk = np.unique(keys, return_inverse=True)
                z_max_c = np.full(len(uk), -1e9, dtype=np.float64)
                z_min_c = np.full(len(uk), 1e9, dtype=np.float64)
                np.maximum.at(z_max_c, invk, front_h[:, 2])
                np.minimum.at(z_min_c, invk, front_h[:, 2])
                dz_cells = z_max_c - z_min_c
                dz_cells = dz_cells[dz_cells > 0.002]
                if len(dz_cells) >= 3:
                    min_ff_thick_h = min(min_ff_thick_h, float(np.median(dz_cells)) / bh)

    stagger_h = 0.0
    if -1.0 in y0_sides and 1.0 in y0_sides:
        base_sym = True
        if -1.0 in y0_base_sides and 1.0 in y0_base_sides:
            base_sym = abs(y0_base_sides[1.0] - y0_base_sides[-1.0]) / bh0_base < 0.015
        if base_sym:
            stagger_h = abs(y0_sides[1.0] - y0_sides[-1.0]) / bh

    # Dorsal foot & toe-box normal roughness (catches melted/crumpled clay feet & sharp ankle creases)
    dorsal_rough_deg = 0.0
    if faces is not None and len(faces) >= 10:
        dorsal_sel = (v_bl[:, 2] > z_min + 0.010 * bh) & (v_bl[:, 2] < z_min + 0.058 * bh) & (vn[:, 2] > 0.25)
        if int(dorsal_sel.sum()) >= 30:
            d_idx = np.flatnonzero(dorsal_sel)
            f_keep = np.any(dorsal_sel[faces], axis=1)
            sf = faces[f_keep]
            if len(sf) >= 10:
                ea_d = np.concatenate([sf[:, 0], sf[:, 1], sf[:, 2]])
                eb_d = np.concatenate([sf[:, 1], sf[:, 2], sf[:, 0]])
                e_len = np.linalg.norm(v_bl[eb_d] - v_bl[ea_d], axis=1)
                n_v = len(v_bl)
                acc_n = np.zeros((n_v, 3), dtype=np.float64)
                acc_l = np.zeros(n_v, dtype=np.float64)
                cnt = np.zeros(n_v, dtype=np.float64)
                np.add.at(acc_n, ea_d, vn[eb_d])
                np.add.at(acc_n, eb_d, vn[ea_d])
                np.add.at(acc_l, ea_d, e_len)
                np.add.at(acc_l, eb_d, e_len)
                np.add.at(cnt, ea_d, 1.0)
                np.add.at(cnt, eb_d, 1.0)
                ok_d = cnt[d_idx] > 0
                if np.any(ok_d):
                    di = d_idx[ok_d]
                    avg_n = acc_n[di] / cnt[di, None]
                    avg_el = np.maximum(0.0005, acc_l[di] / cnt[di])
                    lap_mag = np.linalg.norm(vn[di] - avg_n, axis=1) * ((0.002 / avg_el) ** 2)
                    dorsal_rough_deg = float(np.percentile(np.rad2deg(lap_mag), 95))

    # Cranial crown flat-sliced roof: XY diagonal span of vertices within top 0.147% of body height
    # (~2.5mm on a 1.70m human; 1.0% on small spheres <0.5m). Round skull ~59-68mm, flat-sliced >=85mm.
    dz_frac = 0.00147 if bh >= 0.5 else 0.010
    top_pts = v_bl[v_bl[:, 2] >= (z_max - dz_frac * bh)]
    flat_w_mm = 0.0
    if len(top_pts) >= 6:
        xy = top_pts[:, :2]
        flat_w_mm = float(np.hypot(*(xy.max(axis=0) - xy.min(axis=0)))) * 1000.0
    return {
        "foot_len_to_height": round(foot_ratio_h, 4),
        "foot_stretch_ratio": round(foot_stretch, 3),
        "min_forefoot_thickness_to_height": round(min_ff_thick_h if min_ff_thick_h < 0.5 else 0.0, 4),
        "foot_toe_stagger_to_height": round(stagger_h, 4),
        "dorsal_foot_roughness_deg": round(dorsal_rough_deg, 2),
        "crown_flat_width_mm": round(flat_w_mm, 1),
    }


def _check_hands_integrity(
    v_bl: np.ndarray,
    faces: np.ndarray,
    v_base_bl: np.ndarray | None,
    gnm_groups: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Check hand exterior triangles for extreme stretch/distortion, sharp creases, and twisted fingers."""
    n0 = len(gnm_groups["skin"])
    if len(v_bl) < n0:
        return {"max_hand_fold_edges": 0, "max_hand_area_stretch_p99": 1.0, "max_hand_twisted_verts_gt60": 0, "hands": {}}

    v_l0 = v_bl[:n0]
    ext_l0 = gnm_groups.get("skin_exterior", np.ones(n0))
    hands_out: dict[str, Any] = {}
    max_folds = 0
    max_stretch = 1.0
    max_twisted = 0
    vb_ok = v_base_bl is not None and len(v_base_bl) == len(v_bl)
    f0 = _GNM_CACHE.get("f0")
    vn0_now = compute_vertex_normals(v_l0, f0) if (f0 is not None and v_base_bl is not None and len(v_base_bl) >= n0) else None
    vn0_base = compute_vertex_normals(v_base_bl[:n0], f0) if vn0_now is not None else None

    for side in ("left", "right"):
        h_l0 = (gnm_groups.get(f"{side}_hand", np.zeros(n0)) > 0.5) & (ext_l0 > 0.5)
        if int(h_l0.sum()) < 20:
            continue
        pts_h = v_l0[h_l0]
        bmin, bmax = pts_h.min(axis=0) - 0.015, pts_h.max(axis=0) + 0.015
        in_box = np.all((v_bl >= bmin) & (v_bl <= bmax), axis=1)
        f_sel = np.all(in_box[faces], axis=1)
        hf = faces[f_sel]
        if len(hf) < 20:
            continue
        p0, p1, p2 = v_bl[hf[:, 0]], v_bl[hf[:, 1]], v_bl[hf[:, 2]]
        cr = np.cross(p1 - p0, p2 - p0)
        area = 0.5 * np.linalg.norm(cr, axis=1)
        fn = cr / np.maximum(2.0 * area[:, None], 1e-12)

        stretch_p99 = 1.0
        if vb_ok:
            q0, q1, q2 = v_base_bl[hf[:, 0]], v_base_bl[hf[:, 1]], v_base_bl[hf[:, 2]]
            area0 = 0.5 * np.linalg.norm(np.cross(q1 - q0, q2 - q0), axis=1)
            valid_a = area0 > 1e-10
            if np.any(valid_a):
                stretch_p99 = float(np.percentile(area[valid_a] / area0[valid_a], 99))
        elif v_base_bl is not None and len(v_base_bl) >= n0:
            pts_b = v_base_bl[:n0][h_l0]
            span_now = np.linalg.norm(pts_h - pts_h.mean(axis=0), axis=1)
            span_bas = np.maximum(0.008, np.linalg.norm(pts_b - pts_b.mean(axis=0), axis=1))
            stretch_p99 = float(np.percentile(span_now / span_bas, 99))

        twisted_gt60 = 0
        if vn0_now is not None and vn0_base is not None:
            nd_deg = np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", vn0_now[h_l0], vn0_base[h_l0]), -1.0, 1.0)))
            twisted_gt60 = int((nd_deg > 60.0).sum())

        # Dihedral fold edges > 78 deg inside hand
        n_v = len(v_bl)
        fe = np.vstack([hf[:, [0, 1]], hf[:, [1, 2]], hf[:, [2, 0]]])
        ff = np.tile(np.arange(len(hf), dtype=np.int32), 3)
        fk = np.minimum(fe[:, 0], fe[:, 1]).astype(np.int64) * n_v + np.maximum(fe[:, 0], fe[:, 1]).astype(np.int64)
        od = np.argsort(fk)
        sk, sf = fk[od], ff[od]
        same = sk[:-1] == sk[1:]
        dots = np.einsum("ij,ij->i", fn[sf[:-1][same]], fn[sf[1:][same]])
        fold_edges = int((dots < np.cos(np.deg2rad(78.0))).sum())

        hands_out[side] = {
            "fold_edges_gt78": fold_edges,
            "area_stretch_p99": round(stretch_p99, 2),
            "twisted_verts_gt60": twisted_gt60,
        }
        max_folds = max(max_folds, fold_edges)
        max_stretch = max(max_stretch, stretch_p99)
        max_twisted = max(max_twisted, twisted_gt60)
    return {
        "max_hand_fold_edges": max_folds,
        "max_hand_area_stretch_p99": round(max_stretch, 2),
        "max_hand_twisted_verts_gt60": max_twisted,
        "hands": hands_out,
    }


def _check_glute_continuity(v_bl: np.ndarray) -> dict[str, Any]:
    """Check posterior gluteal dome slices for extra slashes, missing central cleft, & asymmetry."""
    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    bh = max(0.2, z_max - z_min)
    pelv_raw = (v_bl[:, 2] >= z_min + 0.45 * bh) & (v_bl[:, 2] <= z_min + 0.56 * bh)
    if int(pelv_raw.sum()) < 100:
        return {"glute_extra_slashes": 0, "glute_asym_mm": 0.0, "glute_cleft_depth_mm": None, "max_troughs_per_slice": 0}
    x_init = float(np.median(v_bl[pelv_raw, 0]))
    pelv_sel = pelv_raw & (np.abs(v_bl[:, 0] - x_init) <= 0.14 * bh)
    if int(pelv_sel.sum()) < 100:
        return {"glute_extra_slashes": 0, "glute_asym_mm": 0.0, "glute_cleft_depth_mm": None, "max_troughs_per_slice": 0}
    x_mid = float(np.median(v_bl[pelv_sel, 0]))
    y_mid = float(np.median(v_bl[pelv_sel, 1]))
    # Posterior = +Y in Blender Z-up
    max_troughs = 0
    asym_vals = []
    cleft_depths: list[float] = []
    xs_grid = x_mid + np.linspace(-0.095 * bh, 0.095 * bh, 64)
    dx_m = float(xs_grid[1] - xs_grid[0])

    # 1) Slash/asymmetry scan across full gluteal dome
    for zf in np.linspace(0.465, 0.530, 7):
        zc = z_min + zf * bh
        sl = (
            (np.abs(v_bl[:, 2] - zc) < 0.009)
            & (v_bl[:, 1] > y_mid + 0.005)
            & (np.abs(v_bl[:, 0] - x_mid) <= 0.105 * bh)
        )
        if int(sl.sum()) < 30:
            continue
        pts = v_bl[sl]
        # Bin posterior-most Y at each X coordinate
        prof = np.full(len(xs_grid), np.nan, dtype=np.float64)
        for bi, xg in enumerate(xs_grid):
            near = np.abs(pts[:, 0] - xg) <= 0.85 * dx_m
            if np.any(near):
                prof[bi] = float(np.percentile(pts[near, 1], 92))
        ok = np.isfinite(prof)
        if int(ok.sum()) < 26:
            continue
        prof = np.interp(np.arange(len(xs_grid)), np.flatnonzero(ok), prof[ok])
        # Smooth lightly (sigma ~ 3.4 mm) to ignore mesh triangulation noise without erasing narrow slashes
        p_sm = cv2.GaussianBlur(prof.astype(np.float32).reshape(1, -1), (0, 0), 0.65).ravel().astype(np.float64)
        # Count distinct local minima (concave clefts/slashes) at least 2.6 mm deep vs nearest side peaks
        troughs = []
        for i in range(3, len(p_sm) - 3):
            if p_sm[i] <= p_sm[i - 1] and p_sm[i] <= p_sm[i + 1]:
                l_pk = float(np.max(p_sm[max(0, i - 10) : i]))
                r_pk = float(np.max(p_sm[i + 1 : min(len(p_sm), i + 11)]))
                prom_mm = min(l_pk - p_sm[i], r_pk - p_sm[i]) * 1000.0
                if prom_mm >= 2.6:
                    if not troughs or (i - troughs[-1]) * dx_m >= 0.018:
                        troughs.append(i)
        max_troughs = max(max_troughs, len(troughs))
        # Left-vs-right posterior protrusion symmetry (centered on pelvis median x_mid)
        l_half = p_sm[: len(p_sm) // 2]
        r_half = p_sm[len(p_sm) // 2 :][::-1]
        asym_vals.append(float(np.percentile(np.abs(l_half - r_half), 90) * 1000.0))

    # 2) Mandatory central intergluteal cleft depth above the thigh gap (`zf in [0.500, 0.548]`)
    bilateral_span = float(v_bl[pelv_sel, 0].max() - v_bl[pelv_sel, 0].min())
    y_span_pelv = float(v_bl[pelv_sel, 1].max() - v_bl[pelv_sel, 1].min())
    y_floor_cleft = (y_mid + 0.005) if y_span_pelv > 0.08 else (float(v_bl[pelv_sel, 1].min()) - 1.0)
    if bilateral_span >= 0.10 * bh:
        for zf in np.linspace(0.500, 0.548, 5):
            zc = z_min + zf * bh
            sl = (
                (np.abs(v_bl[:, 2] - zc) < 0.009)
                & (v_bl[:, 1] > y_floor_cleft)
                & (np.abs(v_bl[:, 0] - x_mid) <= 0.105 * bh)
            )
            if int(sl.sum()) < 30:
                continue
            pts = v_bl[sl]
            dx_p = pts[:, 0] - x_mid
            mid_y = pts[np.abs(dx_p) <= 0.016 * bh, 1]
            l_ck = pts[(dx_p >= 0.022 * bh) & (dx_p <= 0.075 * bh), 1]
            r_ck = pts[(dx_p <= -0.022 * bh) & (dx_p >= -0.075 * bh), 1]
            if len(mid_y) >= 3 and len(l_ck) >= 4 and len(r_ck) >= 4:
                depth_mm = (min(float(np.percentile(l_ck, 90)), float(np.percentile(r_ck, 90))) - float(np.percentile(mid_y, 35))) * 1000.0
                cleft_depths.append(depth_mm)

    extra = max(0, max_troughs - 1)
    cleft_med = round(float(np.median(cleft_depths)), 2) if cleft_depths else None
    return {
        "glute_extra_slashes": int(extra),
        "max_troughs_per_slice": int(max_troughs),
        "glute_asym_mm": round(float(np.max(asym_vals)) if asym_vals else 0.0, 2),
        "glute_cleft_depth_mm": cleft_med,
    }


def audit_3d_completeness_and_anatomical_integrity(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    *,
    v_base_bl: np.ndarray | None = None,
    vdata_map: dict[str, dict[str, Any]] | None = None,
    scope: str = "whole_body",
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run intrinsic 3D + 8-bisector completeness audit and return metrics + failed checks."""
    thr = dict(DEFAULT_COMPLETENESS_THRESHOLDS)
    if thresholds:
        for k in DEFAULT_COMPLETENESS_THRESHOLDS:
            if k in thresholds:
                thr[k] = float(thresholds[k])

    n_v = len(v_bl)
    bis_rep = _check_bisector_seams(v_bl, faces, vn)

    gnm_info = _get_gnm_skin_groups() if scope in ("whole_body", "head") else None
    has_gnm = gnm_info is not None and len(v_bl) >= len(gnm_info[1]["skin"])
    gnm_groups = gnm_info[1] if (gnm_info is not None and has_gnm) else None

    f0_gnm = _GNM_CACHE.get("f0")
    if gnm_groups is not None and scope == "whole_body" and f0_gnm is not None:
        # Fast, physically scaled L0 excess-depth crater detector (~30mm bridging span)
        n0 = len(gnm_groups["skin"])
        v0 = v_bl[:n0]
        vn0 = compute_vertex_normals(v0, f0_gnm)
        ea0, eb0, inv_d0 = _build_edges(f0_gnm, n0)
        zmin0, zmax0 = float(v0[:, 2].min()), float(v0[:, 2].max())
        bh0 = max(0.2, zmax0 - zmin0)
        cav0 = (
            (gnm_groups.get("mouth_sock", np.zeros(n0)) > 0.5)
            | (gnm_groups.get("skin_exterior", np.ones(n0)) < 0.5)
            | (gnm_groups.get("eye_sockets", np.zeros(n0)) > 0.5)
            | (gnm_groups.get("nose_region", np.zeros(n0)) > 0.5)
            | (gnm_groups.get("ears", np.zeros(n0)) > 0.5)
        )
        x_mid0 = float(np.median(v0[:, 0]))
        glute_mid = (
            (np.abs(v0[:, 0] - x_mid0) < 0.030)
            & (v0[:, 1] > 0.0)
            & (v0[:, 2] > zmin0 + 0.43 * bh0)
            & (v0[:, 2] < zmin0 + 0.58 * bh0)
        )
        sternal_mid = (
            (np.abs(v0[:, 0] - x_mid0) < 0.026)
            & (v0[:, 1] < 0.0)
            & (v0[:, 2] > zmin0 + 0.66 * bh0)
            & (v0[:, 2] < zmin0 + 0.78 * bh0)
        )
        vb0 = v_base_bl[:n0] if (v_base_bl is not None and len(v_base_bl) >= n0) else None
        crater_rep = _check_3d_craters(
            v0, f0_gnm, vn0, ea0, eb0, inv_d0, exclude_v=(cav0 | glute_mid | sternal_mid), v_base_bl=vb0, passes_override=14
        )
    else:
        ea, eb, inv_d = _build_edges(faces, n_v)
        exclude_v = np.zeros(n_v, dtype=bool)
        if gnm_groups is not None and scope == "whole_body":
            n0 = len(gnm_groups["skin"])
            cav0 = (
                (gnm_groups.get("mouth_sock", np.zeros(n0)) > 0.5)
                | (gnm_groups.get("skin_exterior", np.ones(n0)) < 0.5)
                | (gnm_groups.get("eye_sockets", np.zeros(n0)) > 0.5)
                | (gnm_groups.get("nose_region", np.zeros(n0)) > 0.5)
                | (gnm_groups.get("ears", np.zeros(n0)) > 0.5)
            )
            if np.any(cav0):
                cav_pts = v_bl[:n0][cav0]
                dists_c, _ = cKDTree(cav_pts).query(v_bl, k=1)
                exclude_v = dists_c < 0.014
        crater_rep = _check_3d_craters(v_bl, faces, vn, ea, eb, inv_d, exclude_v=exclude_v)

    ear_rep: dict[str, Any] = {"max_ear_profile_offset_mm": 0.0, "max_temple_ghost_ear_deg": 0.0, "sides": {}}
    arm_rep: dict[str, Any] = {"min_arm_roundness_ratio": 1.0, "min_arm_thinness_vs_base": 1.0, "max_arm_shelf_span_mm": 0.0, "arms": {}}
    fc_rep: dict[str, Any] = {
        "foot_len_to_height": 0.0,
        "foot_stretch_ratio": 1.0,
        "min_forefoot_thickness_to_height": 0.0,
        "foot_toe_stagger_to_height": 0.0,
        "dorsal_foot_roughness_deg": 0.0,
        "crown_flat_width_mm": 0.0,
    }
    hand_rep: dict[str, Any] = {"max_hand_fold_edges": 0, "max_hand_area_stretch_p99": 1.0, "max_hand_twisted_verts_gt60": 0, "hands": {}}
    glute_rep: dict[str, Any] = {"glute_extra_slashes": 0, "max_troughs_per_slice": 0, "glute_asym_mm": 0.0, "glute_cleft_depth_mm": None}

    if scope == "whole_body":
        fc_rep = _check_feet_and_crown(v_bl, vn, v_base_bl, faces=faces)
        glute_rep = _check_glute_continuity(v_bl)
        if gnm_groups is not None:
            ear_rep = _check_double_ear_and_profile(v_bl, faces, vn, gnm_groups, vdata_map)
            arm_rep = _check_limb_tubes_and_shelves(v_bl, faces, vn, v_base_bl, gnm_groups)
            hand_rep = _check_hands_integrity(v_bl, faces, v_base_bl, gnm_groups)
    elif scope == "head" and gnm_groups is not None:
        ear_rep = _check_double_ear_and_profile(v_bl, faces, vn, gnm_groups, vdata_map)

    failed: list[str] = []
    if bis_rep["max_bisector_seam_span_mm"] > thr["max_bisector_seam_span_mm"]:
        failed.append(
            f"completeness/bisector_seam: {bis_rep['worst_view']} span={bis_rep['max_bisector_seam_span_mm']}mm>{thr['max_bisector_seam_span_mm']}mm"
        )
    if crater_rep["crater_count"] > int(thr["max_crater_count"]):
        failed.append(
            f"completeness/craters: count={crater_rep['crater_count']} max_depth={crater_rep['max_crater_depth_mm']}mm>{thr['max_crater_depth_mm']}mm"
        )
    if ear_rep["max_ear_profile_offset_mm"] > thr["max_ear_profile_offset_mm"]:
        failed.append(
            f"completeness/ear_offset: {ear_rep['max_ear_profile_offset_mm']}mm>{thr['max_ear_profile_offset_mm']}mm"
        )
    if ear_rep["max_temple_ghost_ear_deg"] > thr["max_temple_ghost_ear_deg"]:
        failed.append(
            f"completeness/double_ear_ghost: {ear_rep['max_temple_ghost_ear_deg']}deg>{thr['max_temple_ghost_ear_deg']}deg"
        )
    if scope == "whole_body":
        if arm_rep["min_arm_roundness_ratio"] < thr["min_arm_roundness_ratio"]:
            failed.append(
                f"completeness/arm_thin_flat: min_roundness={arm_rep['min_arm_roundness_ratio']}<{thr['min_arm_roundness_ratio']}"
            )
        if v_base_bl is not None and arm_rep["min_arm_thinness_vs_base"] < thr["min_arm_thinness_vs_base"]:
            failed.append(
                f"completeness/arm_thin_vs_base: ratio={arm_rep['min_arm_thinness_vs_base']}<{thr['min_arm_thinness_vs_base']}"
            )
        if arm_rep["max_arm_shelf_span_mm"] > thr["max_arm_shelf_span_mm"]:
            failed.append(
                f"completeness/arm_shelf: span={arm_rep['max_arm_shelf_span_mm']}mm>{thr['max_arm_shelf_span_mm']}mm"
            )
        if fc_rep["foot_stretch_ratio"] > thr["max_foot_stretch_ratio"]:
            failed.append(
                f"completeness/foot_stretch: ratio={fc_rep['foot_stretch_ratio']}>{thr['max_foot_stretch_ratio']}"
            )
        if fc_rep["foot_len_to_height"] > thr["max_foot_len_to_height"]:
            failed.append(
                f"completeness/foot_length: ratio={fc_rep['foot_len_to_height']}>{thr['max_foot_len_to_height']}"
            )
        if (
            fc_rep["min_forefoot_thickness_to_height"] > 0.0
            and fc_rep["min_forefoot_thickness_to_height"] < thr["min_forefoot_thickness_to_height"]
        ):
            failed.append(
                f"completeness/foot_pancake: thick_ratio={fc_rep['min_forefoot_thickness_to_height']}<{thr['min_forefoot_thickness_to_height']}"
            )
        if fc_rep["foot_toe_stagger_to_height"] > thr["max_foot_stagger_to_height"]:
            failed.append(
                f"completeness/foot_stagger: stagger_ratio={fc_rep['foot_toe_stagger_to_height']}>{thr['max_foot_stagger_to_height']}"
            )
        if fc_rep["dorsal_foot_roughness_deg"] > thr["max_dorsal_foot_rough_deg"]:
            failed.append(
                f"completeness/foot_crumpled: rough_deg={fc_rep['dorsal_foot_roughness_deg']}>{thr['max_dorsal_foot_rough_deg']}"
            )
        if fc_rep["crown_flat_width_mm"] > thr["max_crown_flat_width_mm"]:
            failed.append(
                f"completeness/crown_plateau: width={fc_rep['crown_flat_width_mm']}mm>{thr['max_crown_flat_width_mm']}mm"
            )
        if hand_rep["max_hand_fold_edges"] > int(thr["max_hand_fold_edges"]):
            failed.append(
                f"completeness/hand_folds: edges={hand_rep['max_hand_fold_edges']}>{int(thr['max_hand_fold_edges'])}"
            )
        if v_base_bl is not None and hand_rep["max_hand_area_stretch_p99"] > thr["max_hand_area_stretch_p99"]:
            failed.append(
                f"completeness/hand_stretch: p99={hand_rep['max_hand_area_stretch_p99']}>{thr['max_hand_area_stretch_p99']}"
            )
        if v_base_bl is not None and hand_rep["max_hand_twisted_verts_gt60"] > int(thr["max_hand_twisted_verts_gt60"]):
            failed.append(
                f"completeness/hand_twisted: verts_gt60={hand_rep['max_hand_twisted_verts_gt60']}>{int(thr['max_hand_twisted_verts_gt60'])}"
            )
        if glute_rep["glute_extra_slashes"] > int(thr["max_glute_extra_slashes"]):
            failed.append(
                f"completeness/glute_slashes: extra={glute_rep['glute_extra_slashes']} (troughs={glute_rep['max_troughs_per_slice']})"
            )
        if glute_rep["glute_asym_mm"] > thr["max_glute_asym_mm"]:
            failed.append(
                f"completeness/glute_asym: {glute_rep['glute_asym_mm']}mm>{thr['max_glute_asym_mm']}mm"
            )
        if (
            glute_rep.get("glute_cleft_depth_mm") is not None
            and glute_rep["glute_cleft_depth_mm"] < thr["min_glute_cleft_depth_mm"]
        ):
            failed.append(
                f"completeness/glute_cleft_missing: depth={glute_rep['glute_cleft_depth_mm']}mm<{thr['min_glute_cleft_depth_mm']}mm"
            )

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "bisector_seams": bis_rep,
        "craters": crater_rep,
        "ears": ear_rep,
        "arms": arm_rep,
        "feet_and_crown": fc_rep,
        "hands": hand_rep,
        "glutes": glute_rep,
    }
