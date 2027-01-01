"""Unified empirical sculpt audit, native zoomed-camera microscope, and sub-step forensics CLI.

Runs a single deterministic, offline pass over a sculpt GLB and its calibrated views:
  1. Mesh integrity (watertight, degenerate tris, self-contacts) & regional Nyquist spacing
     (explicitly checking Head/Face and Hands so coarse meshes fail before fitting).
  2. Locked-view drift & non-regression check against an earlier stage GLB.
  3. Native zoomed-camera microscopy (`~0.25-0.45 mm/px`, 320x320 per region, triangle-culled
     to each crop) across ALL high-risk regions: Full Face, Lips/Chin/Throat, Left & Right Ears,
     Left & Right Armpits, Forearm Rim, Left & Right Hands, Crotch/Pelvis, and Feet/Toes.
     Measures regional normal error, abrupt flat/smooth turns, high-frequency corduroy/striping
     excess (`hf_excess_deg`, `hf_ripple_pct` catching marching-cubes stairsteps and crinkled
     surfaces), silhouette rim error, and depth-layer occlusion edges, and writes a labeled
     microscope sheet (`audit_regions_zoom.png`).
  4. 360-degree surface damage, spatially blind 25mm worst-patch, rim-sawtooth, and mask-webbing
     audit (`audit_360_surface_damage`), plus `audit_hotspots.png`.
  5. Optional sub-step patch attribution (`--trace-steps` / `--trace-dir`) tracing the top
     failing regions at native zoomed resolution across solver sub-steps (`audit_substep_trace.png`).

Exit codes:
  0 = All empirical gates passed (or `--no-gate` was requested).
  2 = One or more empirical gates failed.
  1 = Invalid arguments or missing inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from thrum_pipeline.sculpt.normal_depth import decode_normal_map
from thrum_pipeline.sculpt.people_locks import auto_orient_normal_map, gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)
from thrum_pipeline.verify.sculpt_fidelity.body_diagnostics import audit_360_surface_damage
from thrum_pipeline.verify.sculpt_fidelity.completeness_checks import (
    DEFAULT_COMPLETENESS_THRESHOLDS,
    audit_3d_completeness_and_anatomical_integrity,
)


DEFAULT_THRESHOLDS: dict[str, Any] = {
    "require_watertight": True,
    "max_self_contacts": 0,
    "max_degenerate_tris": 0,
    "max_head_edge_mm": 1.35,
    "max_hand_edge_mm": 1.35,
    "max_body_edge_mm": 2.6,
    "max_locked_vertex_p99_mm": 0.05,
    "max_locked_normal_p95_deg": 0.25,
    "max_locked_depth_p95_mm": 0.20,
    "max_front_interior_med_deg": 5.0,
    "max_other_interior_med_deg": 9.0,
    "max_front_patch_deg": 7.5,
    "max_other_patch_deg": 12.5,
    "max_view_gouge_pct": 1.8,
    "max_rim_sawtooth_pct": 4.0,
    "max_region_med_deg_front": 6.5,
    "max_region_p95_deg_front": 22.0,
    "max_region_med_deg_other": 11.5,
    "max_region_p95_deg_other": 32.0,
    "max_region_abrupt_smooth_gt15_pct": 1.5,
    "max_region_abrupt_flat_gt20_pct": 2.5,
    "max_region_hf_excess_deg": 1.5,
    "max_region_hf_ripple_pct": 3.0,
    "max_region_false_crease_mm": 45.0,
    "max_false_crease_span_mm": 55.0,
    "max_foldover_cluster_tris": 8,
    "min_region_iou_front": 0.90,
    "min_front_global_iou": 0.985,
    "max_front_spill_pct": 1.0,
    "min_other_global_iou": 0.935,
    "max_other_spill_pct": 2.5,
    "max_grind_self_contacts": 650,
    "max_layer_edge_bad_pct": 12.0,
    "max_err25_blob_mm2": 18.0,
    "max_err25_blob_width_mm": 4.2,
    "max_clay_anom_blob_width_mm": 5.5,
    "max_seam_span_mm": 32.0,
    "max_artifact_area_mm2": 45.0,
    "max_detail_loss_area_mm2": 55.0,
    "max_thin_appendage_p95_turn_deg": 38.0,
    "max_generic_edge_mm": 4.5,
    "max_non_front_interior_med_deg": 12.5,
    **DEFAULT_COMPLETENESS_THRESHOLDS,
}


def _load_visible_clay_scene(glb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load all visible bare-clay meshes (`Body` + `EyeLeft`/`EyeRight`/`LidMargin*`) as one Blender Z-up mesh."""
    loaded = trimesh.load(str(glb_path), force=None)
    if not isinstance(loaded, trimesh.Scene):
        v_bl = gnm_yup_to_blender_zup_np(np.asarray(loaded.vertices, dtype=np.float64))
        return v_bl, np.asarray(loaded.faces, dtype=np.int32)
    visible_names = {"Body", "EyeLeft", "EyeRight", "LidMarginLeft", "LidMarginRight"}
    parts = [g for name, g in loaded.geometry.items() if name in visible_names]
    if not parts:
        parts = [max(loaded.geometry.values(), key=lambda g: len(g.vertices))]
    vs, fs = [], []
    off = 0
    for g in parts:
        vg = gnm_yup_to_blender_zup_np(np.asarray(g.vertices, dtype=np.float64))
        fg = np.asarray(g.faces, dtype=np.int32) + off
        vs.append(vg)
        fs.append(fg)
        off += len(vg)
    return np.vstack(vs), np.vstack(fs)


def _load_primary_mesh(glb_path: Path) -> tuple[np.ndarray, np.ndarray, trimesh.Trimesh]:
    """Load the primary body/head Trimesh and return (verts_blender_zup, faces, mesh)."""
    loaded = trimesh.load(str(glb_path), force=None)
    if isinstance(loaded, trimesh.Scene):
        if "Body" in loaded.geometry:
            mesh = loaded.geometry["Body"]
        else:
            mesh = max(loaded.geometry.values(), key=lambda g: len(g.vertices))
    else:
        mesh = loaded
    v_yup = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    v_bl = gnm_yup_to_blender_zup_np(v_yup)
    return v_bl, faces, mesh


def _compute_face_normals(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unit_face_normals, triangle_areas_m2)."""
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(cr, axis=1)
    areas = 0.5 * norms
    fn = cr / np.maximum(norms[:, None], 1e-12)
    return fn, areas


def _count_self_contacts(verts: np.ndarray, faces: np.ndarray) -> tuple[int | None, str | None]:
    """Count self-contacting triangles at Dec 18 storage_clearance via swept.contacts."""
    try:
        from depth.shell.safety import storage_clearance
        from swept import contacts
    except Exception as exc:
        return None, f"swept.contacts unavailable: {exc}"
    margin = storage_clearance(verts)
    hits = contacts([verts], faces.astype(np.int32), [[0, 0]], margin=margin)[0]
    return int(hits.sum()), None


def audit_mesh_health_and_nyquist(
    glb_path: Path,
    *,
    scope: str = "whole_body",
    check_contacts: bool = True,
    thresholds: dict[str, Any] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Check watertightness, self-contacts, degenerate faces, and regional edge spacing (mm)."""
    v_bl, faces, mesh = _load_primary_mesh(glb_path)
    _, areas = _compute_face_normals(v_bl, faces)
    degenerate_tris = int((areas < 1e-12).sum())
    is_watertight = bool(mesh.is_watertight)
    euler = int(mesh.euler_number)

    self_contacts: int | None = None
    contacts_note: str | None = None
    if check_contacts:
        self_contacts, contacts_note = _count_self_contacts(v_bl, faces)

    edges = np.unique(
        np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    el_mm = np.linalg.norm(v_bl[edges[:, 1]] - v_bl[edges[:, 0]], axis=1) * 1000.0
    emid = 0.5 * (v_bl[edges[:, 0]] + v_bl[edges[:, 1]])
    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    bh = max(0.15, z_max - z_min)
    zf = (emid[:, 2] - z_min) / bh
    x_abs = np.abs(emid[:, 0])
    x_max = float(np.abs(v_bl[:, 0]).max())

    if scope == "head":
        region_masks = {"head_face": np.ones(len(edges), dtype=bool)}
    elif scope == "generic":
        region_masks = {"surface": np.ones(len(edges), dtype=bool)}
    else:
        hand_x = max(0.24, 0.72 * x_max)
        is_hand = (zf >= 0.34) & (zf <= 0.86) & (x_abs >= hand_x)
        is_head = zf >= 0.86
        region_masks = {
            "head_face": is_head,
            "hands": is_hand,
            "upper_torso_arms": (zf >= 0.62) & (~is_head) & (~is_hand),
            "mid_torso_pelvis": (zf >= 0.42) & (zf < 0.62) & (~is_hand),
            "legs_feet": zf < 0.42,
        }

    regions: dict[str, dict[str, Any]] = {}
    for rname, rm in region_masks.items():
        if int(rm.sum()) < 10:
            continue
        vals = el_mm[rm]
        regions[rname] = {
            "edge_count": int(rm.sum()),
            "edge_med_mm": round(float(np.median(vals)), 3),
            "edge_p90_mm": round(float(np.percentile(vals, 90)), 3),
            "min_resolvable_feature_mm": round(float(np.median(vals)) * 2.2, 3),
        }

    failed: list[str] = []
    if thresholds.get("require_watertight", True) and not is_watertight:
        failed.append("mesh_not_watertight")
    if degenerate_tris > int(thresholds["max_degenerate_tris"]):
        failed.append(f"degenerate_tris={degenerate_tris} (limit {thresholds['max_degenerate_tris']})")
    if self_contacts is not None and self_contacts > int(thresholds["max_self_contacts"]):
        failed.append(f"self_contacts={self_contacts} (limit {thresholds['max_self_contacts']})")
    if "head_face" in regions and regions["head_face"]["edge_med_mm"] > float(thresholds["max_head_edge_mm"]):
        failed.append(
            f"head_face_edge_med={regions['head_face']['edge_med_mm']}mm "
            f"(limit {thresholds['max_head_edge_mm']}mm)"
        )
    if scope == "whole_body" and "hands" in regions:
        if regions["hands"]["edge_med_mm"] > float(thresholds["max_hand_edge_mm"]):
            failed.append(
                f"hands_edge_med={regions['hands']['edge_med_mm']}mm "
                f"(limit {thresholds['max_hand_edge_mm']}mm)"
            )
    for rname in ("upper_torso_arms", "mid_torso_pelvis", "legs_feet"):
        if rname in regions and regions[rname]["edge_med_mm"] > float(thresholds["max_body_edge_mm"]):
            failed.append(
                f"{rname}_edge_med={regions[rname]['edge_med_mm']}mm "
                f"(limit {thresholds['max_body_edge_mm']}mm)"
            )
    if scope == "generic" and "surface" in regions:
        lim_g = float(thresholds.get("max_generic_edge_mm", 4.5))
        if regions["surface"]["edge_med_mm"] > lim_g:
            failed.append(f"surface_edge_med={regions['surface']['edge_med_mm']}mm (limit {lim_g}mm)")

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "vertex_count": int(len(v_bl)),
        "triangle_count": int(len(faces)),
        "height_mm": round(bh * 1000.0, 1),
        "is_watertight": is_watertight,
        "euler_number": euler,
        "degenerate_tris": degenerate_tris,
        "self_contacts": self_contacts,
        "contacts_note": contacts_note,
        "regions": regions,
    }


def _in_mask_neighbor_turn_deg(n_img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Max 1-pixel neighbor normal turn angle (deg) across strictly in-mask 4-connected edges."""
    out = np.zeros(valid_mask.shape, dtype=np.float32)
    dx_ok = valid_mask[:, 1:] & valid_mask[:, :-1]
    if np.any(dx_ok):
        dot_x = np.clip(np.sum(n_img[:, 1:] * n_img[:, :-1], axis=-1), -1.0, 1.0)
        ang_x = np.where(dx_ok, np.rad2deg(np.arccos(dot_x)), 0.0).astype(np.float32)
        np.maximum(out[:, :-1], ang_x, out=out[:, :-1])
        np.maximum(out[:, 1:], ang_x, out=out[:, 1:])
    dy_ok = valid_mask[1:, :] & valid_mask[:-1, :]
    if np.any(dy_ok):
        dot_y = np.clip(np.sum(n_img[1:, :] * n_img[:-1, :], axis=-1), -1.0, 1.0)
        ang_y = np.where(dy_ok, np.rad2deg(np.arccos(dot_y)), 0.0).astype(np.float32)
        np.maximum(out[:-1, :], ang_y, out=out[:-1, :])
        np.maximum(out[1:, :], ang_y, out=out[1:, :])
    return out


def _in_mask_depth_step_mm(z_ren: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Max 1-pixel 4-neighbor physical depth jump (mm) across strictly in-mask pixels."""
    out = np.zeros(valid_mask.shape, dtype=np.float32)
    z_ok = valid_mask & np.isfinite(z_ren)
    dx_ok = z_ok[:, 1:] & z_ok[:, :-1]
    if np.any(dx_ok):
        dz_x = np.where(dx_ok, np.abs(z_ren[:, 1:] - z_ren[:, :-1]) * 1000.0, 0.0).astype(np.float32)
        np.maximum(out[:, :-1], dz_x, out=out[:, :-1])
        np.maximum(out[:, 1:], dz_x, out=out[:, 1:])
    dy_ok = z_ok[1:, :] & z_ok[:-1, :]
    if np.any(dy_ok):
        dz_y = np.where(dy_ok, np.abs(z_ren[1:, :] - z_ren[:-1, :]) * 1000.0, 0.0).astype(np.float32)
        np.maximum(out[:-1, :], dz_y, out=out[:-1, :])
        np.maximum(out[1:, :], dz_y, out=out[1:, :])
    return out


def _high_freq_striping_metrics(
    sn: np.ndarray,
    n_ref: np.ndarray,
    interior: np.ndarray,
    *,
    sigma_px: float = 3.0,
) -> tuple[float, float, np.ndarray]:
    """Measure un-evidenced high-frequency normal striping/corduroy excess in the ~0.5-4mm band.

    Returns `(hf_excess_deg, hf_ripple_pct, ripple_mask)`.
    Uses pixel-wise non-cancelling excess (`max(0, hp_sc - 1.35 * hp_rf)`) normalized strictly
    inside `interior` so crisp reference landmarks never mask corduroy striping on smooth skin.
    """
    m_f = interior.astype(np.float32)
    w_blur = cv2.GaussianBlur(m_f, (0, 0), sigma_px)
    ok = interior & (w_blur > 0.65)
    if int(ok.sum()) < 30:
        return 0.0, 0.0, np.zeros_like(interior)

    def _hp(img: np.ndarray) -> np.ndarray:
        num = cv2.GaussianBlur(np.where(interior[..., None], img, 0.0).astype(np.float32), (0, 0), sigma_px)
        lp = num / np.maximum(w_blur[..., None], 1e-4)
        return np.linalg.norm(img - lp, axis=-1)

    hp_sc = _hp(sn)
    hp_rf = _hp(n_ref)
    # Non-cancelling pixel-wise excess high-frequency energy
    excess_hp = np.maximum(0.0, hp_sc - 1.35 * hp_rf)
    hf_excess_deg = float(np.rad2deg(np.sqrt(np.mean(excess_hp[ok] ** 2))))
    # Per-pixel ripple mask: > ~2.6 deg (0.045 rad) AND > 1.75x reference high-freq energy
    ripple_mask = ok & (hp_sc > np.maximum(0.045, 1.75 * hp_rf))
    hf_ripple_pct = float(ripple_mask[ok].mean() * 100.0)
    return hf_excess_deg, hf_ripple_pct, ripple_mask


def _make_square_box(r0: float, r1: float, c0: float, c1: float, h: int, w: int) -> tuple[int, int, int, int]:
    """Expand shorter axis to a clean square crop clamped within `(h, w)`."""
    cy = 0.5 * (r0 + r1)
    cx = 0.5 * (c0 + c1)
    half = 0.5 * max(r1 - r0, c1 - c0, 24.0)
    half = min(half, 0.5 * min(h, w))
    cy = min(max(cy, half), h - half)
    cx = min(max(cx, half), w - half)
    ir0 = max(0, int(round(cy - half)))
    ir1 = min(h, max(ir0 + 24, int(round(cy + half))))
    ic0 = max(0, int(round(cx - half)))
    ic1 = min(w, max(ic0 + 24, int(round(cx + half))))
    # Force exact square side
    side = min(ir1 - ir0, ic1 - ic0)
    return (ir0, ir0 + side, ic0, ic0 + side)


def _detect_anatomical_boxes(
    mask: np.ndarray,
    *,
    scope: str = "whole_body",
) -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Locate pose-adaptive square anatomical crop boxes (y0, y1, x0, x1) in native mask coordinates."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return []
    y0m, y1m = int(ys.min()), int(ys.max())
    hm = max(32, y1m - y0m)
    cx_body = float(np.median(xs))

    if scope == "head":
        return [
            ("full_face", "Full Face", _make_square_box(y0m, y0m + 0.85 * hm, cx_body - 0.42 * hm, cx_body + 0.42 * hm, h, w)),
            ("eyes_nose", "Eyes & Nose", _make_square_box(y0m + 0.28 * hm, y0m + 0.62 * hm, cx_body - 0.30 * hm, cx_body + 0.30 * hm, h, w)),
            ("lips_chin_throat", "Lips / Chin / Throat", _make_square_box(y0m + 0.56 * hm, y0m + 0.96 * hm, cx_body - 0.28 * hm, cx_body + 0.28 * hm, h, w)),
        ]
    if scope == "generic":
        x0m, x1m = int(xs.min()), int(xs.max())
        ym = 0.5 * (y0m + y1m)
        xm = 0.5 * (x0m + x1m)
        return [
            ("full_asset", "Full Asset", _make_square_box(y0m, y1m, x0m, x1m, h, w)),
            ("upper_left", "Upper-Left Quadrant", _make_square_box(y0m, ym, x0m, xm, h, w)),
            ("upper_right", "Upper-Right Quadrant", _make_square_box(y0m, ym, xm, x1m, h, w)),
            ("lower_left", "Lower-Left Quadrant", _make_square_box(ym, y1m, x0m, xm, h, w)),
            ("lower_right", "Lower-Right Quadrant", _make_square_box(ym, y1m, xm, x1m, h, w)),
        ]

    head_sel = ys <= (y0m + 0.12 * hm)
    cx_head = float(np.median(xs[head_sel])) if np.any(head_sel) else cx_body
    # Ear x-extents from the ear vertical band (6.5%..11.5% down from crown)
    ear_band = (ys >= y0m + 0.062 * hm) & (ys <= y0m + 0.118 * hm)
    if np.any(ear_band):
        ex_min, ex_max = float(xs[ear_band].min()), float(xs[ear_band].max())
        ey_mid = y0m + 0.090 * hm
    else:
        ex_min, ex_max, ey_mid = cx_head - 0.055 * hm, cx_head + 0.055 * hm, y0m + 0.090 * hm

    def _find_armpit(side: int) -> tuple[float, float]:
        y_lo = int(round(y0m + 0.18 * hm))
        y_hi = int(round(y0m + 0.36 * hm))
        x_mid = int(round(cx_body))
        reach = int(round(0.165 * hm))
        seen_connected = False
        for ry in range(y_lo, min(h, y_hi)):
            row = mask[ry]
            limit = max(0, x_mid - reach) if side < 0 else min(w - 1, x_mid + reach)
            xs_scan = range(x_mid, limit - 1, -1) if side < 0 else range(x_mid, limit + 1, 1)
            in_fg = False
            gap_start: int | None = None
            reentered = False
            fg_span = 0
            for x in xs_scan:
                if row[x]:
                    if not in_fg:
                        in_fg = True
                    elif gap_start is not None:
                        reentered = True
                        break
                    fg_span += 1
                elif in_fg and gap_start is None:
                    gap_start = x
            if not reentered and fg_span >= int(0.11 * hm):
                seen_connected = True
            elif seen_connected and reentered and gap_start is not None and abs(gap_start - x_mid) <= int(0.135 * hm):
                return float(ry), float(gap_start)
        return y0m + 0.255 * hm, cx_body + side * 0.090 * hm

    ap_ly, ap_lx = _find_armpit(-1)
    ap_ry, ap_rx = _find_armpit(+1)

    # Crotch arch detector: scan downward from pelvis (y=0.44..0.60*hm) near cx_body for the first
    # background pixel separating the left and right thighs!
    crotch_y, crotch_x = y0m + 0.515 * hm, cx_body
    for ry in range(int(round(y0m + 0.44 * hm)), min(h, int(round(y0m + 0.60 * hm)))):
        x0_c = max(0, int(round(cx_body - 0.045 * hm)))
        x1_c = min(w, int(round(cx_body + 0.045 * hm)))
        row_c = mask[ry, x0_c:x1_c]
        if row_c.size > 6 and row_c[0] and row_c[-1] and not np.all(row_c):
            bg_idx = np.flatnonzero(~row_c)
            crotch_y = float(ry)
            crotch_x = float(x0_c + np.median(bg_idx))
            break

    # Distal hands detector
    arm_band = (ys >= y0m + 0.12 * hm) & (ys <= y0m + 0.62 * hm)
    ys_a, xs_a = ys[arm_band], xs[arm_band]
    if len(xs_a) >= 40:
        x_min_a, x_max_a = float(xs_a.min()), float(xs_a.max())
        l_sel = xs_a <= (x_min_a + 0.085 * hm)
        r_sel = xs_a >= (x_max_a - 0.085 * hm)
        lh_x = float(np.median(xs_a[l_sel])) if np.any(l_sel) else (cx_body - 0.25 * hm)
        lh_y = float(np.median(ys_a[l_sel])) if np.any(l_sel) else (y0m + 0.45 * hm)
        rh_x = float(np.median(xs_a[r_sel])) if np.any(r_sel) else (cx_body + 0.25 * hm)
        rh_y = float(np.median(ys_a[r_sel])) if np.any(r_sel) else (y0m + 0.45 * hm)
    else:
        lh_x, lh_y = cx_body - 0.25 * hm, y0m + 0.45 * hm
        rh_x, rh_y = cx_body + 0.25 * hm, y0m + 0.45 * hm

    # Mid-forearm point & left/right elbow bend points
    fa_x = 0.55 * rh_x + 0.45 * (cx_body + 0.14 * hm)
    fa_y = 0.55 * rh_y + 0.45 * (ap_ry + 0.10 * hm)
    le_x = 0.35 * lh_x + 0.65 * (cx_body - 0.16 * hm)
    le_y = max(ap_ly + 0.09 * hm, 0.55 * lh_y + 0.45 * (ap_ly + 0.12 * hm))
    re_x = 0.35 * rh_x + 0.65 * (cx_body + 0.16 * hm)
    re_y = max(ap_ry + 0.09 * hm, 0.55 * rh_y + 0.45 * (ap_ry + 0.12 * hm))

    ear_rad = 0.032 * hm
    ap_rad = 0.048 * hm
    hd_rad = 0.068 * hm
    cr_rad = 0.048 * hm
    fa_rad = 0.052 * hm
    el_rad = 0.055 * hm

    return [
        ("full_face", "Full Face", _make_square_box(y0m - 0.005 * hm, y0m + 0.155 * hm, cx_head - 0.078 * hm, cx_head + 0.078 * hm, h, w)),
        ("eyes_macro", "Eyes Macro", _make_square_box(y0m + 0.056 * hm, y0m + 0.092 * hm, cx_head - 0.036 * hm, cx_head + 0.036 * hm, h, w)),
        ("eyes_nose", "Eyes & Nose", _make_square_box(y0m + 0.048 * hm, y0m + 0.112 * hm, cx_head - 0.044 * hm, cx_head + 0.044 * hm, h, w)),
        ("lips_chin_throat", "Lips / Chin / Throat", _make_square_box(y0m + 0.088 * hm, y0m + 0.172 * hm, cx_head - 0.054 * hm, cx_head + 0.054 * hm, h, w)),
        ("bust_chest", "Chest / Bust", _make_square_box(y0m + 0.220 * hm, y0m + 0.375 * hm, cx_body - 0.115 * hm, cx_body + 0.115 * hm, h, w)),
        ("left_ear", "Screen-Left Ear", _make_square_box(ey_mid - ear_rad, ey_mid + ear_rad, ex_min - 0.4 * ear_rad, ex_min + 1.6 * ear_rad, h, w)),
        ("right_ear", "Screen-Right Ear", _make_square_box(ey_mid - ear_rad, ey_mid + ear_rad, ex_max - 1.6 * ear_rad, ex_max + 0.4 * ear_rad, h, w)),
        ("left_armpit", "Screen-Left Armpit", _make_square_box(ap_ly - ap_rad, ap_ly + ap_rad, ap_lx - ap_rad, ap_lx + ap_rad, h, w)),
        ("right_armpit", "Screen-Right Armpit", _make_square_box(ap_ry - ap_rad, ap_ry + ap_rad, ap_rx - ap_rad, ap_rx + ap_rad, h, w)),
        ("left_elbow", "Screen-Left Elbow", _make_square_box(le_y - el_rad, le_y + el_rad, le_x - el_rad, le_x + el_rad, h, w)),
        ("right_elbow", "Screen-Right Elbow", _make_square_box(re_y - el_rad, re_y + el_rad, re_x - el_rad, re_x + el_rad, h, w)),
        ("forearm_rim", "Forearm & Rim", _make_square_box(fa_y - fa_rad, fa_y + fa_rad, fa_x - fa_rad, fa_x + fa_rad, h, w)),
        ("left_hand", "Screen-Left Hand", _make_square_box(lh_y - hd_rad, lh_y + hd_rad, lh_x - hd_rad, lh_x + hd_rad, h, w)),
        ("right_hand", "Screen-Right Hand", _make_square_box(rh_y - hd_rad, rh_y + hd_rad, rh_x - hd_rad, rh_x + hd_rad, h, w)),
        ("crotch_pelvis", "Crotch Arch", _make_square_box(crotch_y - cr_rad, crotch_y + cr_rad, crotch_x - cr_rad, crotch_x + cr_rad, h, w)),
        ("feet_toes", "Feet & Toes", _make_square_box(y0m + 0.895 * hm, y0m + 1.005 * hm, cx_body - 0.095 * hm, cx_body + 0.095 * hm, h, w)),
    ]


def _make_zoomed_camera(cam_full: CameraModel, box_yxyx: tuple[int, int, int, int], zoom_px: int) -> CameraModel:
    """Create an exact zoomed sub-window CameraModel covering `(r0..r1, c0..c1)` at `zoom_px x zoom_px`."""
    r0, r1, c0, c1 = box_yxyx
    side = float(max(1, c1 - c0))
    scale = float(zoom_px) / side
    if cam_full.camera_mode == "ortho":
        return CameraModel(
            cam_pos=cam_full.cam_pos.copy(),
            right=cam_full.right.copy(),
            up=cam_full.up.copy(),
            fwd=cam_full.fwd.copy(),
            width=zoom_px,
            height=zoom_px,
            camera_mode="ortho",
            fx=0.0,
            cx=(cam_full.cx - float(c0)) * scale,
            cy=(cam_full.cy - float(r0)) * scale,
            ortho_scale_m=cam_full.ortho_scale_m * (side / float(cam_full.width)),
        )
    return CameraModel(
        cam_pos=cam_full.cam_pos.copy(),
        right=cam_full.right.copy(),
        up=cam_full.up.copy(),
        fwd=cam_full.fwd.copy(),
        width=zoom_px,
        height=zoom_px,
        camera_mode="pinhole",
        fx=cam_full.fx * scale,
        cx=(cam_full.cx - float(c0)) * scale,
        cy=(cam_full.cy - float(r0)) * scale,
        ortho_scale_m=0.0,
    )


def _barycentric_phong_normals_cam(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    cam: CameraModel,
    tri_ids: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
) -> np.ndarray:
    """Exact barycentric-interpolated Phong smooth normals matching Three.js / Blender shading."""
    uv, _ = cam.project(v_bl)
    tv = faces[tri_ids]
    p0 = uv[tv[:, 0]]
    p1 = uv[tv[:, 1]]
    p2 = uv[tv[:, 2]]
    px = xs.astype(np.float64)
    py = ys.astype(np.float64)
    v0x, v0y = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    v1x, v1y = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
    v2x, v2y = px - p0[:, 0], py - p0[:, 1]
    denom = v0x * v1y - v1x * v0y
    valid_d = np.abs(denom) > 1e-8
    safe = np.where(valid_d, denom, 1.0)
    b1 = np.where(valid_d, (v2x * v1y - v1x * v2y) / safe, 1.0 / 3.0)
    b2 = np.where(valid_d, (v0x * v2y - v2x * v0y) / safe, 1.0 / 3.0)
    b0 = 1.0 - b1 - b2
    b0 = np.clip(b0, 0.0, 1.0)
    b1 = np.clip(b1, 0.0, 1.0)
    b2 = np.clip(b2, 0.0, 1.0)
    bsum = np.maximum(1e-8, b0 + b1 + b2)
    b0, b1, b2 = (b0 / bsum)[:, None], (b1 / bsum)[:, None], (b2 / bsum)[:, None]
    nw_s = unit_vectors(b0 * vn[tv[:, 0]] + b1 * vn[tv[:, 1]] + b2 * vn[tv[:, 2]])
    return unit_vectors(cam.world_normals_to_cam(nw_s)).astype(np.float32)


def _rasterize_view_channels(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    cam: CameraModel,
    *,
    cull_to_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize (hit_mask, smooth_normals_cam, flat_normals_cam, depth_m)."""
    if cull_to_frame:
        uv_all, _ = cam.project(v_bl)
        pad = 24.0
        in_v = (
            (uv_all[:, 0] >= -pad)
            & (uv_all[:, 0] <= cam.width + pad)
            & (uv_all[:, 1] >= -pad)
            & (uv_all[:, 1] <= cam.height + pad)
        )
        keep_f = np.flatnonzero(in_v[faces].any(axis=1))
        if len(keep_f) == 0:
            h, w = cam.height, cam.width
            return (
                np.zeros((h, w), dtype=bool),
                np.zeros((h, w, 3), dtype=np.float32),
                np.zeros((h, w, 3), dtype=np.float32),
                np.full((h, w), np.inf, dtype=np.float32),
            )
        sub_f = faces[keep_f]
        uniq_v, inv_f = np.unique(sub_f.ravel(), return_inverse=True)
        local_f = inv_f.reshape(-1, 3).astype(np.int32)
        v_sub = v_bl[uniq_v]
        vn_sub = vn[uniq_v]
        tb_loc, z_ren = rasterize_triangle_id_and_depth(v_sub, local_f, cam)
        h, w = tb_loc.shape
        hit = tb_loc >= 0
        sn = np.zeros((h, w, 3), dtype=np.float32)
        fn_img = np.zeros((h, w, 3), dtype=np.float32)
        ys, xs = np.nonzero(hit)
        if len(xs):
            loc_tids = tb_loc[ys, xs]
            orig_tri_ids = keep_f[loc_tids]
            sn[ys, xs] = _barycentric_phong_normals_cam(v_sub, local_f, vn_sub, cam, loc_tids, ys, xs)
            fn_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(fn[orig_tri_ids])).astype(np.float32)
        return hit, sn, fn_img, z_ren

    tb, z_ren = rasterize_triangle_id_and_depth(v_bl, faces, cam)
    h, w = tb.shape
    hit = tb >= 0
    sn = np.zeros((h, w, 3), dtype=np.float32)
    fn_img = np.zeros((h, w, 3), dtype=np.float32)
    ys, xs = np.nonzero(hit)
    if len(xs):
        tri_ids = tb[ys, xs]
        sn[ys, xs] = _barycentric_phong_normals_cam(v_bl, faces, vn, cam, tri_ids, ys, xs)
        fn_img[ys, xs] = unit_vectors(cam.world_normals_to_cam(fn[tri_ids])).astype(np.float32)
    return hit, sn, fn_img, z_ren


def _prep_view_arrays(
    vspec: dict[str, Any],
    v_bl: np.ndarray,
    faces: np.ndarray,
    work_res: int,
) -> dict[str, Any]:
    """Load both native-resolution and work-resolution reference arrays and cameras."""
    cam_d = dict(vspec["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    # Native normal/mask resolution (e.g. 2218x3328 for full body, 320x320 for synthetic tests)
    n_rgb_nat = np.asarray(Image.open(vspec["normal_path"]).convert("RGB"), dtype=np.uint8)
    nh, nw = n_rgb_nat.shape[:2]
    rgb_full = np.asarray(Image.open(vspec["image_path"]).convert("RGB"), dtype=np.uint8)
    rgb_nat = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_AREA) if rgb_full.shape[:2] != (nh, nw) else rgb_full

    if vspec.get("mask_path") and Path(vspec["mask_path"]).is_file():
        m_raw = np.asarray(Image.open(vspec["mask_path"]).convert("L"), dtype=np.uint8) > 127
        mask_nat = cv2.resize(m_raw.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127 if m_raw.shape[:2] != (nh, nw) else m_raw
    else:
        mask_nat = np.any(rgb_nat < 245, axis=-1)

    cam_nat = CameraModel.from_orbit_dict(cam_d, width=nw, height=nh)

    # Work-resolution arrays for fast global & locked-view checks + orientation sign detection
    sc = float(work_res) / float(max(nh, nw))
    w, h = max(256, int(round(nw * sc))), max(256, int(round(nh * sc)))
    rgb = cv2.resize(rgb_nat, (w, h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask_nat.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    cam = CameraModel.from_orbit_dict(cam_d, width=w, height=h)
    n_rgb = cv2.resize(n_rgb_nat, (w, h), interpolation=cv2.INTER_AREA)
    n_ref, signs, _ = auto_orient_normal_map(decode_normal_map(n_rgb, blur_sigma=0.20), v_bl, faces, cam, mask)

    # Apply identical verified orientation signs to native normal map
    n_nat_raw = decode_normal_map(n_rgb_nat, blur_sigma=0.0)
    n_ref_nat = np.stack([n_nat_raw[..., 0] * signs[0], n_nat_raw[..., 1] * signs[1], n_nat_raw[..., 2]], axis=-1)
    n_ref_nat /= np.maximum(1e-6, np.linalg.norm(n_ref_nat, axis=-1, keepdims=True))

    depth_ref = None
    if vspec.get("depth_path") and Path(vspec["depth_path"]).is_file():
        d_raw = np.asarray(Image.open(vspec["depth_path"]).convert("L"), dtype=np.float32) / 255.0
        depth_ref = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_AREA)

    return {
        "view_name": str(vspec["view_name"]),
        "w": w,
        "h": h,
        "nw": nw,
        "nh": nh,
        "rgb": rgb,
        "mask": mask,
        "cam": cam,
        "n_rgb": n_rgb,
        "n_ref": n_ref.astype(np.float32),
        "rgb_nat": rgb_nat,
        "mask_nat": mask_nat,
        "cam_nat": cam_nat,
        "n_rgb_nat": n_rgb_nat,
        "n_ref_nat": n_ref_nat.astype(np.float32),
        "signs": signs,
        "depth_ref": depth_ref,
    }


def _evaluate_zoomed_box(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata: dict[str, Any],
    box_nat: tuple[int, int, int, int],
    *,
    zoom_px: int = 320,
) -> dict[str, Any]:
    """Rasterize one anatomical box with a native zoomed camera (`zoom_px x zoom_px`) and compute all metrics."""
    r0, r1, c0, c1 = box_nat
    cam_z = _make_zoomed_camera(vdata["cam_nat"], box_nat, zoom_px)
    hit, sn, fn_img, z_ren = _rasterize_view_channels(v_bl, faces, vn, fn, cam_z, cull_to_frame=True)

    rgb_z = cv2.resize(vdata["rgb_nat"][r0:r1, c0:c1], (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
    n_rgb_z = cv2.resize(vdata["n_rgb_nat"][r0:r1, c0:c1], (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
    n_ref_z = cv2.resize(vdata["n_ref_nat"][r0:r1, c0:c1], (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
    n_ref_z /= np.maximum(1e-6, np.linalg.norm(n_ref_z, axis=-1, keepdims=True))
    mask_z = cv2.resize(vdata["mask_nat"][r0:r1, c0:c1].astype(np.uint8) * 255, (zoom_px, zoom_px), interpolation=cv2.INTER_NEAREST) > 127

    both = hit & mask_z
    interior = cv2.erode(both.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    iou = float((hit & mask_z).sum()) / max(1, int((hit | mask_z).sum()))
    n_px = int(interior.sum())

    ppm = cam_z.px_per_m_ortho if cam_z.camera_mode == "ortho" else float(zoom_px) / 0.25
    mm_per_px = 1000.0 / max(10.0, ppm)

    # Separate two occlusion bands:
    # 1) `occ_band_hf` (>5:1 depth jump): excludes genuine thin 3D part gaps (eyelid-over-eyeball,
    #    nostril rim) from 1px abrupt-turn & 3px corduroy checks.
    # 2) `occ_band_ridge` (>14mm real overhang only): NEVER blindfolds 5-14mm false solver step
    #    ridges / creases on smooth limbs (like upper-forearm grooves)!
    dz_mm = _in_mask_depth_step_mm(z_ren, hit)
    occ_band_hf = cv2.dilate((hit & (dz_mm > max(2.0, 5.0 * mm_per_px))).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    occ_band_ridge = cv2.dilate((hit & (dz_mm > max(14.0, 12.0 * mm_per_px))).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    interior_smooth = interior & ~occ_band_hf
    interior_ridge = interior & ~occ_band_ridge

    ang_err = np.zeros((zoom_px, zoom_px), dtype=np.float32)
    if np.any(both):
        ang_err[both] = np.rad2deg(np.arccos(np.clip(np.sum(sn[both] * n_ref_z[both], axis=-1), -1.0, 1.0)))

    # Medium-scale vector band-pass false crease / ridge span (5.5mm physical scale, NEVER blindfolded by 5-14mm steps!)
    sig_c = max(2.2, 5.5 / max(0.05, mm_per_px))
    mf_b = both.astype(np.float32)
    den_b = np.maximum(1e-4, cv2.GaussianBlur(mf_b, (0, 0), sig_c))
    diff_z = np.where(both[..., None], sn - n_ref_z, 0.0).astype(np.float32)
    hp_diff_z = np.zeros_like(diff_z)
    for c_i in range(3):
        hp_diff_z[..., c_i] = diff_z[..., c_i] - cv2.GaussianBlur(diff_z[..., c_i] * mf_b, (0, 0), sig_c) / den_b
    hp_res_z = np.where(interior_ridge, np.rad2deg(np.linalg.norm(hp_diff_z, axis=-1)), 0.0).astype(np.float32)
    crease_z = interior_ridge & (hp_res_z > 8.5) & (ang_err > 6.5)
    false_crease_span_mm = 0.0
    if int(crease_z.sum()) >= 16:
        cc_n, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(crease_z.astype(np.uint8), connectivity=8)
        for cid in range(1, cc_n):
            if int(cc_st[cid, cv2.CC_STAT_AREA]) < 16:
                continue
            ry, rx = np.nonzero(cc_lbl == cid)
            sp = float(np.hypot(int(rx.max()) - int(rx.min()), int(ry.max()) - int(ry.min())) * mm_per_px)
            if sp > false_crease_span_mm:
                false_crease_span_mm = sp

    turn_ref = _in_mask_neighbor_turn_deg(n_ref_z, interior_smooth)
    turn_smooth = _in_mask_neighbor_turn_deg(sn, interior_smooth)
    turn_flat = _in_mask_neighbor_turn_deg(fn_img, interior_smooth)
    excess_smooth = np.where(interior_smooth, np.maximum(0.0, turn_smooth - 1.25 * turn_ref - 1.5), 0.0)
    excess_flat = np.where(interior_smooth, np.maximum(0.0, turn_flat - 1.25 * turn_ref - 2.0), 0.0)

    hf_excess_deg, hf_ripple_pct, ripple_mask = _high_freq_striping_metrics(sn, n_ref_z, interior_smooth, sigma_px=3.0)

    n_sm = int(interior_smooth.sum())
    ev = ang_err[interior] if n_px > 0 else np.zeros(1, dtype=np.float32)
    es = excess_smooth[interior_smooth] if n_sm > 0 else np.zeros(1, dtype=np.float32)
    ef = excess_flat[interior_smooth] if n_sm > 0 else np.zeros(1, dtype=np.float32)

    return {
        "px_count": n_px,
        "mm_per_px": round(mm_per_px, 3),
        "iou": round(iou, 4),
        "normal_med_deg": round(float(np.median(ev)), 2),
        "normal_p95_deg": round(float(np.percentile(ev, 95)), 2),
        "pct_gt_20deg": round(float((ev > 20.0).mean() * 100.0), 2),
        "pct_gt_30deg": round(float((ev > 30.0).mean() * 100.0), 2),
        "abrupt_smooth_gt5_pct": round(float((es > 5.0).mean() * 100.0), 2),
        "abrupt_smooth_gt15_pct": round(float((es > 15.0).mean() * 100.0), 2),
        "abrupt_smooth_p99_deg": round(float(np.percentile(es, 99)), 2),
        "abrupt_flat_gt10_pct": round(float((ef > 10.0).mean() * 100.0), 2),
        "abrupt_flat_gt20_pct": round(float((ef > 20.0).mean() * 100.0), 2),
        "abrupt_flat_p99_deg": round(float(np.percentile(ef, 99)), 2),
        "hf_excess_deg": round(hf_excess_deg, 2),
        "hf_ripple_pct": round(hf_ripple_pct, 2),
        "false_crease_span_mm": round(false_crease_span_mm, 1),
        "_vis": {
            "rgb": rgb_z,
            "n_rgb": n_rgb_z,
            "sn": sn,
            "hit": hit,
            "mask": mask_z,
            "both": both,
            "ang_err": ang_err,
            "excess_smooth": excess_smooth,
            "excess_flat": excess_flat,
            "ripple_mask": ripple_mask,
        },
    }


def audit_view_regions_and_turns(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata: dict[str, Any],
    *,
    scope: str = "whole_body",
    zoom_px: int = 320,
    thresholds: dict[str, Any] = DEFAULT_THRESHOLDS,
    out_zoom_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Score native zoomed-camera regional normal errors, abrupt turns, and corduroy striping."""
    vname = vdata["view_name"]
    mask = vdata["mask"]
    n_ref = vdata["n_ref"]
    cam = vdata["cam"]
    signs = vdata["signs"]

    # Fast global pass for full-view IoU and depth-layer occlusion boundary check
    hit_g, sn_g, fn_g, _ = _rasterize_view_channels(v_bl, faces, vn, fn, cam)
    both_g = hit_g & mask
    interior_g = cv2.erode(both_g.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    ang_g = np.zeros(mask.shape, dtype=np.float32)
    if np.any(both_g):
        ang_g[both_g] = np.rad2deg(np.arccos(np.clip(np.sum(sn_g[both_g] * n_ref[both_g], axis=-1), -1.0, 1.0)))
    turn_ref_g = _in_mask_neighbor_turn_deg(n_ref, interior_g)
    turn_sm_g = _in_mask_neighbor_turn_deg(sn_g, interior_g)
    turn_fl_g = _in_mask_neighbor_turn_deg(fn_g, interior_g)
    ex_sm_g = np.where(interior_g, np.maximum(0.0, turn_sm_g - 1.25 * turn_ref_g - 1.5), 0.0)
    ex_fl_g = np.where(interior_g, np.maximum(0.0, turn_fl_g - 1.25 * turn_ref_g - 2.0), 0.0)

    layer_edge_bad_pct: float | None = None
    layer_edge_px = 0
    if vdata["depth_ref"] is not None:
        d = vdata["depth_ref"]
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
        dmag = np.sqrt(gx * gx + gy * gy)
        step_edges = interior_g & (dmag > 0.045)
        step_band = (cv2.dilate(step_edges.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0) & interior_g
        layer_edge_px = int(step_band.sum())
        if layer_edge_px >= 25:
            bad_layer = step_band & ((ang_g > 25.0) | (ex_sm_g > 12.0))
            layer_edge_bad_pct = round(float(bad_layer.sum() / layer_edge_px * 100.0), 2)

    is_front = vname.lower() in {"front", "front_0", "step_0_front"}
    med_lim = float(thresholds["max_region_med_deg_front"] if is_front else thresholds["max_region_med_deg_other"])
    p95_lim = float(thresholds["max_region_p95_deg_front"] if is_front else thresholds["max_region_p95_deg_other"])
    smooth15_lim = float(thresholds["max_region_abrupt_smooth_gt15_pct"])
    flat20_lim = float(thresholds["max_region_abrupt_flat_gt20_pct"])
    hf_deg_lim = float(thresholds["max_region_hf_excess_deg"])
    hf_pct_lim = float(thresholds["max_region_hf_ripple_pct"])
    crease_mm_lim = float(thresholds["max_region_false_crease_mm"])
    iou_lim = float(thresholds["min_region_iou_front"]) if is_front else 0.0

    # Locate anatomical boxes directly on the NATIVE-resolution mask (e.g. 2218x3328)!
    boxes = _detect_anatomical_boxes(vdata["mask_nat"], scope=scope)
    regions_out: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    rows_img = []

    l_dir = unit_vectors(np.array([[0.42, 0.36, 0.83]]))[0]
    for rkey, rlabel, box_nat in boxes:
        zres = _evaluate_zoomed_box(v_bl, faces, vn, fn, vdata, box_nat, zoom_px=zoom_px)
        vis = zres.pop("_vis")
        if zres["px_count"] < 20:
            continue

        rflags: list[str] = []
        if zres["normal_med_deg"] > med_lim:
            rflags.append(f"med={zres['normal_med_deg']}deg>{med_lim:.1f}")
        if zres["normal_p95_deg"] > p95_lim:
            rflags.append(f"p95={zres['normal_p95_deg']}deg>{p95_lim:.1f}")
        if zres["abrupt_smooth_gt15_pct"] > smooth15_lim:
            rflags.append(f"sm>15={zres['abrupt_smooth_gt15_pct']}%>{smooth15_lim:.1f}%")
        if zres["abrupt_flat_gt20_pct"] > flat20_lim:
            rflags.append(f"fl>20={zres['abrupt_flat_gt20_pct']}%>{flat20_lim:.1f}%")
        if zres["hf_excess_deg"] > hf_deg_lim:
            rflags.append(f"hf_stripe={zres['hf_excess_deg']}deg>{hf_deg_lim:.1f}")
        if zres["hf_ripple_pct"] > hf_pct_lim:
            rflags.append(f"hf_ripple={zres['hf_ripple_pct']}%>{hf_pct_lim:.1f}%")
        if zres["false_crease_span_mm"] > crease_mm_lim:
            rflags.append(f"false_crease={zres['false_crease_span_mm']}mm>{crease_mm_lim:.0f}mm")
        if is_front and iou_lim > 0.0 and zres["iou"] < iou_lim:
            rflags.append(f"IoU={zres['iou']}<{iou_lim:.2f}")

        zres["label"] = rlabel
        zres["box_nat_yxyx"] = list(box_nat)
        zres["passed"] = len(rflags) == 0
        zres["flags"] = rflags
        regions_out[rkey] = zres
        if rflags:
            failed.append(f"{vname}/{rkey}: " + ", ".join(rflags))

        if out_zoom_sheet_path is not None:
            sn = vis["sn"]
            hit = vis["hit"]
            both = vis["both"]
            sn_vis = np.stack([-sn[..., 0] * signs[0], sn[..., 1] * signs[1], sn[..., 2]], axis=-1)
            sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
            sn_rgb[~hit] = 0
            lit = np.clip(np.sum(sn * l_dir[None, None, :], axis=-1) * 0.78 + 0.20, 0.05, 1.0)
            clay = np.where(hit[..., None], (lit[..., None] * np.array([208, 204, 199])).astype(np.uint8), 24)

            t_err = np.clip(vis["ang_err"] / 20.0, 0.0, 1.0)
            err_vis = np.full((zoom_px, zoom_px, 3), 24, dtype=np.uint8)
            err_vis[both, 0] = np.clip(np.minimum(1.0, t_err[both] * 2.0) * 235 + 20, 0, 255).astype(np.uint8)
            err_vis[both, 1] = np.clip(np.minimum(1.0, (1.0 - t_err[both]) * 2.0) * 215 + 20, 0, 255).astype(np.uint8)
            err_vis[both, 2] = 35
            err_vis[vis["ripple_mask"]] = [255, 255, 0]       # Yellow = corduroy / HF striping
            err_vis[vis["excess_smooth"] > 10.0] = [0, 245, 255]  # Cyan = abrupt smooth turn
            err_vis[vis["excess_flat"] > 20.0] = [255, 0, 220]    # Magenta = abrupt flat turn

            tile_sz = 260
            col_imgs = [
                ("1. Ref Photo", vis["rgb"]),
                ("2. Ref Normal", vis["n_rgb"]),
                ("3. Sculpt Clay (Zoom)", clay),
                ("4. Sculpt Normal (Zoom)", sn_rgb),
                ("5. Err / Yel=Stripe / Cyn=Sm / Mag=Fl", err_vis),
            ]
            panels = []
            for cname, img in col_imgs:
                tile = cv2.resize(img, (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, tile_sz - 22), (tile_sz, tile_sz), (16, 18, 22), -1)
                cv2.putText(tile, cname[:34], (5, tile_sz - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 232, 240), 1, cv2.LINE_AA)
                panels.append(tile)
            row = np.hstack(panels)
            hdr = np.full((28, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            color = (120, 235, 165) if zres["passed"] else (255, 120, 100)
            status = "PASS" if zres["passed"] else "FAIL"
            txt = (
                f"[{status}] {vname} / {rlabel} ({zres['mm_per_px']}mm/px) | "
                f"med={zres['normal_med_deg']} p95={zres['normal_p95_deg']} | "
                f"stripe={zres['hf_excess_deg']}deg ({zres['hf_ripple_pct']}%) | "
                f"ridge={zres['false_crease_span_mm']}mm | "
                f"sm>15={zres['abrupt_smooth_gt15_pct']}% fl>20={zres['abrupt_flat_gt20_pct']}% | IoU={zres['iou']}"
            )
            cv2.putText(hdr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, row]))

    if layer_edge_bad_pct is not None and layer_edge_bad_pct > float(thresholds["max_layer_edge_bad_pct"]):
        failed.append(
            f"{vname}/layer_edges: bad={layer_edge_bad_pct:.2f}% "
            f"(limit {thresholds['max_layer_edge_bad_pct']}%)"
        )

    global_iou = float((hit_g & mask).sum()) / max(1, int((hit_g | mask).sum()))
    spill_pct = float((hit_g & (~mask)).sum()) / max(1, int(mask.sum())) * 100.0
    if is_front:
        min_giou = float(thresholds.get("min_front_global_iou", 0.0))
        max_spill = float(thresholds.get("max_front_spill_pct", 100.0))
        if min_giou > 0.0 and global_iou < min_giou:
            failed.append(f"{vname}/silhouette: IoU={global_iou:.4f}<{min_giou:.3f}")
        if spill_pct > max_spill:
            failed.append(f"{vname}/silhouette_spill: spill={spill_pct:.2f}%>{max_spill:.1f}%")

    # Save a full-body Normal Error Heatmap matching `/sculpt.html` (teal->green->yellow->orange->red + magenta spill)
    heatmap_saved = None
    if out_zoom_sheet_path is not None and is_front:
        hm_path = out_zoom_sheet_path.parent / f"audit_{vname}_heatmap.png"
        hm_img = np.full((mask.shape[0], mask.shape[1], 3), (22, 26, 32), dtype=np.uint8)
        t_hm = np.clip(ang_g / 35.0, 0.0, 1.0)
        # Exact 5-stop ramp matching web/sculpt.js errorRamp()
        stops = np.array([0.0, 0.24, 0.50, 0.76, 1.0], dtype=np.float32)
        cols = np.array([
            [28, 158, 135],
            [56, 201, 107],
            [230, 207, 56],
            [240, 130, 41],
            [230, 51, 51],
        ], dtype=np.float32)
        if np.any(both_g):
            tv = t_hm[both_g]
            rgb_hm = np.stack([np.interp(tv, stops, cols[:, c]) for c in range(3)], axis=-1)
            shade_hm = np.clip(0.74 + 0.26 * np.sum(sn_g[both_g] * l_dir[None, :], axis=-1), 0.5, 1.0)
            hm_img[both_g] = np.clip(rgb_hm * shade_hm[:, None], 0, 255).astype(np.uint8)
        spill_px = hit_g & (~mask)
        if np.any(spill_px):
            hm_img[spill_px] = [242, 71, 158]  # Exact magenta silhouette spill from web/sculpt.js
        hm_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(hm_img).save(hm_path)
        heatmap_saved = str(hm_path)

    sheet_saved = None
    if out_zoom_sheet_path is not None and rows_img:
        out_zoom_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_zoom_sheet_path)
        sheet_saved = str(out_zoom_sheet_path)

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "view_name": vname,
        "silhouette_iou": round(global_iou, 4),
        "silhouette_spill_pct": round(spill_pct, 2),
        "global_interior_med_deg": round(float(np.median(ang_g[interior_g])), 2) if np.any(interior_g) else 0.0,
        "global_interior_p95_deg": round(float(np.percentile(ang_g[interior_g], 95)), 2) if np.any(interior_g) else 0.0,
        "global_abrupt_smooth_gt15_pct": round(float((ex_sm_g[interior_g] > 15.0).mean() * 100.0), 2) if np.any(interior_g) else 0.0,
        "global_abrupt_flat_gt20_pct": round(float((ex_fl_g[interior_g] > 20.0).mean() * 100.0), 2) if np.any(interior_g) else 0.0,
        "layer_edge_px": layer_edge_px,
        "layer_edge_bad_pct": layer_edge_bad_pct,
        "regions": regions_out,
        "zoom_sheet_path": sheet_saved,
        "heatmap_path": heatmap_saved,
    }


def audit_locked_views(
    locked_glb: Path | None,
    candidate_glb: Path,
    vdata_map: dict[str, dict[str, Any]],
    locked_view_names: list[str],
    *,
    locked_glb_map: dict[str, Path] | None = None,
    thresholds: dict[str, Any] = DEFAULT_THRESHOLDS,
    out_sheet_path: Path | None = None,
    zoom_px: int = 280,
) -> dict[str, Any]:
    """Verify zero drift / zero regression on previously locked views, with optional 16x regression plate.

    Supports both a single `locked_glb` and per-view `locked_glb_map` (from `--stages-dir` so each
    locked view `j` is verified against its own exact lock checkpoint `step_{j}_{view}.glb`).
    Compares primary vertices by index whenever `len(v0_p) == len(v1_p)` even if adaptive quad
    triangulation flipped a diagonal!
    """
    v1, f1 = _load_visible_clay_scene(candidate_glb)
    v1_p, f1_p, _ = _load_primary_mesh(candidate_glb)
    vn1 = compute_vertex_normals(v1, f1)
    fn1, _ = _compute_face_normals(v1, f1)

    _cache: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_locked(p: Path):
        if p not in _cache:
            va, fa = _load_visible_clay_scene(p)
            vp, fp, _ = _load_primary_mesh(p)
            vna = compute_vertex_normals(va, fa)
            fna, _ = _compute_face_normals(va, fa)
            _cache[p] = (va, fa, vp, fp, vna, fna)
        return _cache[p]

    per_view: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    sheet_rows = []
    for vn_name in locked_view_names:
        if vn_name not in vdata_map:
            continue
        ref_glb = (locked_glb_map or {}).get(vn_name) or locked_glb
        if ref_glb is None or not Path(ref_glb).is_file():
            continue
        v0, f0, v0_p, f0_p, vn0, fn0 = _get_locked(Path(ref_glb))
        same_topo = len(v0_p) == len(v1_p)
        vd = vdata_map[vn_name]
        cam = vd["cam"]
        mask = vd["mask"]
        signs = vd["signs"]
        h_w, w_w = mask.shape
        h_nat, w_nat = vd["mask_nat"].shape
        hit0, sn0, _, z0 = _rasterize_view_channels(v0, f0, vn0, fn0, cam)
        hit1, sn1, _, z1 = _rasterize_view_channels(v1, f1, vn1, fn1, cam)
        both = hit0 & hit1 & mask
        interior = cv2.erode(both.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        if not np.any(interior):
            continue
        ndiff_map = np.zeros((h_w, w_w), dtype=np.float32)
        ndiff_map[both] = np.rad2deg(np.arccos(np.clip(np.sum(sn0[both] * sn1[both], axis=-1), -1.0, 1.0)))
        ndiff = ndiff_map[interior]
        zdiff_mm = np.abs(z1[interior] - z0[interior]) * 1000.0
        iou0 = float((hit0 & mask).sum()) / max(1, int((hit0 | mask).sum()))
        iou1 = float((hit1 & mask).sum()) / max(1, int((hit1 | mask).sum()))

        n_p95 = float(np.percentile(ndiff, 95))
        z_p95 = float(np.percentile(zdiff_mm, 95))
        n_ref_v = vd["n_ref"]
        err0_ref = np.rad2deg(np.arccos(np.clip(np.sum(sn0[interior] * n_ref_v[interior], axis=-1), -1.0, 1.0)))
        err1_ref = np.rad2deg(np.arccos(np.clip(np.sum(sn1[interior] * n_ref_v[interior], axis=-1), -1.0, 1.0)))
        med_ref_before = float(np.median(err0_ref))
        med_ref_after = float(np.median(err1_ref))
        entry: dict[str, Any] = {
            "same_topology": same_topo,
            "normal_drift_med_deg": round(float(np.median(ndiff)), 4),
            "normal_drift_p95_deg": round(n_p95, 4),
            "normal_drift_pct_gt_1deg": round(float((ndiff > 1.0).mean() * 100.0), 3),
            "depth_drift_p95_mm": round(z_p95, 4),
            "iou_before": round(iou0, 4),
            "iou_after": round(iou1, 4),
            "iou_delta": round(iou1 - iou0, 4),
            "ref_err_before_med_deg": round(med_ref_before, 3),
            "ref_err_after_med_deg": round(med_ref_after, 3),
            "ref_err_delta_deg": round(med_ref_after - med_ref_before, 3),
        }

        if same_topo:
            tb0, _ = rasterize_triangle_id_and_depth(v0_p, f0_p, cam)
            vis_tris = np.unique(tb0[interior])
            vis_tris = vis_tris[vis_tris >= 0]
            if len(vis_tris):
                fn0_p, _ = _compute_face_normals(v0_p, f0_p)
                cam_fn = cam.world_normals_to_cam(fn0_p[vis_tris])
                # Match Macro-Horizon Voronoi owned head-on core (`>0.48` primary front, `>0.88` spiral views)
                # and exclude local concave groove walls owned by a more head-on later view!
                core_nz = 0.48 if vn_name == "front" else 0.88
                is_core_tri = cam_fn[:, 2] > core_nz
                if vn_name != "front":
                    later_rays = [
                        vdata_map[ov]["cam"].cam_toward
                        for ov in vdata_map
                        if ov != vn_name and ov not in locked_view_names[: locked_view_names.index(vn_name) + 1]
                    ]
                    if later_rays:
                        # Approximate macro sector ownership via local vertex normal smoothed 16 passes
                        vn0_sm = compute_vertex_normals(v0_p, f0_p)
                        ea_c = np.concatenate([f0_p[:, 0], f0_p[:, 1], f0_p[:, 2]])
                        eb_c = np.concatenate([f0_p[:, 1], f0_p[:, 2], f0_p[:, 0]])
                        deg_c = np.zeros(len(v0_p), dtype=np.float64)
                        np.add.at(deg_c, ea_c, 1.0)
                        np.add.at(deg_c, eb_c, 1.0)
                        inv_dc = 1.0 / np.maximum(1.0, deg_c)
                        for _ in range(16):
                            acc_c = np.zeros_like(vn0_sm)
                            np.add.at(acc_c, ea_c, vn0_sm[eb_c])
                            np.add.at(acc_c, eb_c, vn0_sm[ea_c])
                            vn0_sm = 0.5 * vn0_sm + 0.5 * (acc_c * inv_dc[:, None])
                        vn0_sm /= np.maximum(1e-12, np.linalg.norm(vn0_sm, axis=1, keepdims=True))
                        t_mac = (vn0_sm[f0_p[vis_tris, 0]] + vn0_sm[f0_p[vis_tris, 1]] + vn0_sm[f0_p[vis_tris, 2]]) / 3.0
                        t_mac /= np.maximum(1e-12, np.linalg.norm(t_mac, axis=1, keepdims=True))
                        dot_self = t_mac @ cam.cam_toward
                        dot_later = np.max(np.column_stack([t_mac @ r for r in later_rays]), axis=1)
                        is_core_tri &= (dot_self >= 0.88) & (dot_self >= dot_later)
                good_tris = vis_tris[is_core_tri]
                if len(good_tris):
                    vidx = np.unique(f0_p[good_tris])
                    dv_m = v1_p[vidx] - v0_p[vidx]
                    if vn_name == "front":
                        # Measure lateral `(right, up)` silhouette-plane drift for primary Front so
                        # Stage-1 intentional nullspace ray_0 depth alignment isn't misflagged!
                        dr = dv_m @ cam.right
                        du = dv_m @ cam.up
                        vdrift_mm = np.hypot(dr, du) * 1000.0
                    else:
                        vdrift_mm = np.linalg.norm(dv_m, axis=1) * 1000.0
                    vp99 = float(np.percentile(vdrift_mm, 99))
                    vmax = float(vdrift_mm.max())
                    entry["vertex_drift_p99_mm"] = round(vp99, 5)
                    entry["vertex_drift_max_mm"] = round(vmax, 5)
                    if vp99 > float(thresholds["max_locked_vertex_p99_mm"]):
                        failed.append(
                            f"locked_{vn_name}_vertex_drift_p99={vp99:.4f}mm "
                            f"(limit {thresholds['max_locked_vertex_p99_mm']}mm)"
                        )

        # Evaluate normal/depth drift on the Voronoi owned core pixels (`sn0_z > core_nz`) + global non-regression!
        core_nz_px = 0.48 if vn_name == "front" else 0.88
        core_int = interior & (sn0[..., 2] > core_nz_px)
        ndiff_core = ndiff_map[core_int] if np.any(core_int) else ndiff
        zdiff_core_mm = (np.abs(z1[core_int] - z0[core_int]) * 1000.0) if np.any(core_int) else zdiff_mm
        n_p95_core = float(np.percentile(ndiff_core, 95))
        z_p95_core = float(np.percentile(zdiff_core_mm, 95))
        entry["core_normal_drift_p95_deg"] = round(n_p95_core, 4)
        entry["core_depth_drift_p95_mm"] = round(z_p95_core, 4)
        if n_p95_core > float(thresholds["max_locked_normal_p95_deg"]):
            failed.append(
                f"locked_{vn_name}_normal_drift_p95={n_p95_core:.3f}deg "
                f"(limit {thresholds['max_locked_normal_p95_deg']}deg)"
            )
        if vn_name != "front" and z_p95_core > float(thresholds["max_locked_depth_p95_mm"]):
            failed.append(
                f"locked_{vn_name}_depth_drift_p95={z_p95_core:.3f}mm "
                f"(limit {thresholds['max_locked_depth_p95_mm']}mm)"
            )
        if (iou1 - iou0) < -0.005:
            failed.append(f"locked_{vn_name}_iou_drop={iou1 - iou0:+.4f} (limit -0.005)")
        if (med_ref_after - med_ref_before) > 0.35:
            failed.append(f"locked_{vn_name}_ref_err_regression={med_ref_after - med_ref_before:+.2f}deg (limit +0.35deg)")
        per_view[vn_name] = entry

        # Render Top-6 worst locked-view regression crops at 16x (Ref | Stage0 | Current | |Cur-S0|)
        if out_sheet_path is not None:
            reg_u8 = (interior & (ndiff_map > 6.0)).astype(np.uint8)
            n_l, lbls, st, cents = cv2.connectedComponentsWithStats(reg_u8, connectivity=8)
            sc_y = float(h_nat) / float(max(1, h_w))
            sc_x = float(w_nat) / float(max(1, w_w))
            cands = []
            for cid in range(1, n_l):
                apx = int(st[cid, cv2.CC_STAT_AREA])
                if apx < 4:
                    continue
                cm = lbls == cid
                pk = float(ndiff_map[cm].max())
                mean_d = float(ndiff_map[cm].mean())
                cx_n, cy_n = float(cents[cid][0]) * sc_x, float(cents[cid][1]) * sc_y
                sp_n = max(int(st[cid, cv2.CC_STAT_WIDTH]) * sc_x, int(st[cid, cv2.CC_STAT_HEIGHT]) * sc_y)
                side_n = int(np.clip(round(max(110.0, 3.2 * sp_n)), 110, 260))
                box_n = _make_square_box(cy_n - 0.5 * side_n, cy_n + 0.5 * side_n, cx_n - 0.5 * side_n, cx_n + 0.5 * side_n, h_nat, w_nat)
                cands.append((apx * mean_d, pk, mean_d, box_n))
            cands.sort(key=lambda x: x[0], reverse=True)
            picked_r: list[tuple[float, float, float, tuple[int, int, int, int]]] = []
            for item in cands:
                r0, r1, c0, c1 = item[3]
                cy, cx = 0.5 * (r0 + r1), 0.5 * (c0 + c1)
                if any(abs(cy - 0.5 * (p[3][0] + p[3][1])) < 0.45 * (p[3][1] - p[3][0]) and abs(cx - 0.5 * (p[3][2] + p[3][3])) < 0.45 * (p[3][3] - p[3][2]) for p in picked_r):
                    continue
                picked_r.append(item)
                if len(picked_r) >= 6:
                    break
            for ri, (_, pk, md, box_n) in enumerate(picked_r, start=1):
                zr0 = _evaluate_zoomed_box(v0, f0, vn0, fn0, vd, box_n, zoom_px=zoom_px)["_vis"]
                zr1 = _evaluate_zoomed_box(v1, f1, vn1, fn1, vd, box_n, zoom_px=zoom_px)["_vis"]
                def _n2rgb(sn_z: np.ndarray, h_z: np.ndarray) -> np.ndarray:
                    sv = np.stack([-sn_z[..., 0] * signs[0], sn_z[..., 1] * signs[1], sn_z[..., 2]], axis=-1)
                    out_c = np.clip((sv + 1.0) * 127.5, 0, 255).astype(np.uint8)
                    out_c[~h_z] = 24
                    return out_c
                b_z = zr0["hit"] & zr1["hit"] & zr1["mask"]
                df_z = np.zeros(zr1["mask"].shape, dtype=np.float32)
                if np.any(b_z):
                    df_z[b_z] = np.rad2deg(np.arccos(np.clip(np.sum(zr0["sn"][b_z] * zr1["sn"][b_z], axis=-1), -1.0, 1.0)))
                df_hm = _sculpt_error_heatmap_rgb(df_z, zr1["sn"], zr1["hit"], zr1["mask"], max_deg=20.0)
                panels = []
                for lbl_c, im_c in (
                    ("1. Ref Normal", zr1["n_rgb"]),
                    ("2. Stage 0 Locked", _n2rgb(zr0["sn"], zr0["hit"])),
                    ("3. Current Stage", _n2rgb(zr1["sn"], zr1["hit"])),
                    ("4. |Cur - S0| Diff (0-20d)", df_hm),
                ):
                    t = cv2.resize(im_c, (zoom_px, zoom_px), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(t, (0, zoom_px - 22), (zoom_px, zoom_px), (16, 18, 22), -1)
                    cv2.putText(t, lbl_c, (6, zoom_px - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 238, 245), 1, cv2.LINE_AA)
                    panels.append(t)
                row = np.hstack(panels)
                hdr = np.full((26, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
                cv2.putText(hdr, f"Locked Regression #{ri} ({vn_name}) | mean={md:.1f}d peak={pk:.1f}d", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 145, 120), 1, cv2.LINE_AA)
                sheet_rows.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_sheet_path is not None and sheet_rows:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(sheet_rows)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)

    return {"passed": len(failed) == 0, "failed_checks": failed, "views": per_view, "regression_sheet_path": sheet_saved}


def _studio_clay_rgb(n_cam: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Render exact 2-light bare-clay RGB + luminance matching `/sculpt.html`."""
    l1 = np.array([0.35, 0.55, 0.76], dtype=np.float32)
    l1 /= float(np.linalg.norm(l1))
    l2 = np.array([-0.60, 0.25, 0.75], dtype=np.float32)
    l2 /= float(np.linalg.norm(l2))
    lum = np.clip(
        0.14
        + 0.68 * np.clip(np.sum(n_cam * l1[None, None, :], axis=-1), 0.0, 1.0)
        + 0.22 * np.clip(np.sum(n_cam * l2[None, None, :], axis=-1), 0.0, 1.0),
        0.0,
        1.0,
    ).astype(np.float32)
    rgb = np.full((n_cam.shape[0], n_cam.shape[1], 3), 24, dtype=np.uint8)
    rgb[valid_mask] = np.clip(lum[valid_mask, None] * 235.0, 0, 255).astype(np.uint8)
    return rgb, lum


def _sculpt_error_heatmap_rgb(
    ang_deg: np.ndarray,
    sn: np.ndarray,
    hit: np.ndarray,
    mask: np.ndarray,
    *,
    max_deg: float = 25.0,
) -> np.ndarray:
    """Exact 5-stop Highlight Errors colormap matching `web/sculpt.js` (`0..25+ deg` + magenta spill)."""
    both = hit & mask
    hm = np.full((mask.shape[0], mask.shape[1], 3), (22, 26, 32), dtype=np.uint8)
    stops = np.array([0.0, 0.24, 0.50, 0.76, 1.0], dtype=np.float32)
    cols = np.array(
        [
            [28, 158, 135],
            [56, 201, 107],
            [230, 207, 56],
            [240, 130, 41],
            [230, 51, 51],
        ],
        dtype=np.float32,
    )
    l_dir = unit_vectors(np.array([[0.42, 0.36, 0.83]]))[0]
    if np.any(both):
        tv = np.clip(ang_deg[both] / float(max_deg), 0.0, 1.0)
        rgb = np.stack([np.interp(tv, stops, cols[:, c]) for c in range(3)], axis=-1)
        shade = np.clip(0.74 + 0.26 * np.sum(sn[both] * l_dir[None, :], axis=-1), 0.5, 1.0)
        hm[both] = np.clip(rgb * shade[:, None], 0, 255).astype(np.uint8)
    spill = hit & (~mask)
    if np.any(spill):
        hm[spill] = [242, 71, 158]
    return hm


def audit_top_error_blobs_16x(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata: dict[str, Any],
    *,
    max_blobs: int = 8,
    zoom_px: int = 280,
    out_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Asset-agnostic Top-K Error Blob & Clay-Anomaly 16x Microscope.

    Automatically discovers the worst connected interior error clusters (`err > 20 deg`) and
    clay-shading anomalies (`|mesh_clay - ref_clay| > 0.16`) anywhere on ANY 3D asset (zero
    body-part heuristics!), strips the 1-2px outer silhouette stairstep hairline, and renders
    true native 3D zoomed strips (`Ref Clay | Mesh Clay | Ref Normal | Mesh Normal | Highlight Errors`).
    """
    vname = vdata["view_name"]
    cam = vdata["cam"]
    mask = vdata["mask"]
    n_ref = vdata["n_ref"]
    signs = vdata["signs"]
    h_w, w_w = mask.shape
    h_nat, w_nat = vdata["mask_nat"].shape
    ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(max(h_w, w_w)) / 1.5
    px_area_mm2 = (1000.0 / max(1.0, ppm)) ** 2

    hit_g, sn_g, _, z_g = _rasterize_view_channels(v_bl, faces, vn, fn, cam)
    dist_m = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    both_g = hit_g & mask
    # Exclude internal 3D self-occlusion depth cliffs (`dz > 8mm`, dilated by Lotus-Normal's blur
    # radius) so valid 3D overhangs (chin over neck, breast over ribs, arm over torso) do not
    # trigger false-positive error-blob failures on clean ground-truth geometry!
    dz_1px = _in_mask_depth_step_mm(z_g, both_g)
    r_cliff = max(3, min(10, int(round(0.005 * ppm))))
    k_cliff = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cliff + 1, 2 * r_cliff + 1))
    cliff_dil = cv2.dilate((dz_1px > 8.0).astype(np.uint8), k_cliff, iterations=1) > 0
    interior_blob = both_g & (dist_m > 3.0) & (~cliff_dil)
    ang_g = np.zeros((h_w, w_w), dtype=np.float32)
    if np.any(both_g):
        ang_g[both_g] = np.rad2deg(np.arccos(np.clip(np.sum(sn_g[both_g] * n_ref[both_g], axis=-1), -1.0, 1.0)))

    _, ref_lum = _studio_clay_rgb(n_ref, mask)
    _, mesh_lum = _studio_clay_rgb(sn_g, hit_g)
    clay_diff = np.where(interior_blob, np.abs(mesh_lum - ref_lum), 0.0).astype(np.float32)

    err25_m = (interior_blob & (ang_g > 25.0)).astype(np.uint8)
    clay_m = (interior_blob & (clay_diff > 0.16)).astype(np.uint8)
    union_m = (interior_blob & ((ang_g > 20.0) | (clay_diff > 0.16))).astype(np.uint8)

    def _max_blob_stats(bin_u8: np.ndarray) -> tuple[float, float]:
        nl, _, st, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
        if nl <= 1:
            return 0.0, 0.0
        best_px = int(st[1:, cv2.CC_STAT_AREA].max())
        dt = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)
        max_w_mm = float(dt.max()) * 2.0 * (1000.0 / max(1.0, ppm))
        return round(best_px * px_area_mm2, 2), round(max_w_mm, 2)

    max_err25_mm2, max_err25_w_mm = _max_blob_stats(err25_m)
    max_clay_mm2, max_clay_w_mm = _max_blob_stats(clay_m)

    n_lab, labels, stats, centroids = cv2.connectedComponentsWithStats(union_m, connectivity=8)
    raw_blobs: list[dict[str, Any]] = []
    sc_y = float(h_nat) / float(max(1, h_w))
    sc_x = float(w_nat) / float(max(1, w_w))

    for cid in range(1, n_lab):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        if area_px < 3:
            continue
        cm = labels == cid
        e25 = int((cm & (ang_g > 25.0)).sum())
        e20 = int((cm & (ang_g > 20.0)).sum())
        cpx = int((cm & (clay_diff > 0.16)).sum())
        peak_deg = float(ang_g[cm].max())
        clay_p95 = float(np.percentile(clay_diff[cm], 95))
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx_nat = float(centroids[cid][0]) * sc_x
        cy_nat = float(centroids[cid][1]) * sc_y
        span_nat = max(bw * sc_x, bh * sc_y)
        side_nat = int(np.clip(round(max(96.0, 3.6 * span_nat)), 96, 260))
        box_nat = _make_square_box(
            cy_nat - 0.5 * side_nat,
            cy_nat + 0.5 * side_nat,
            cx_nat - 0.5 * side_nat,
            cx_nat + 0.5 * side_nat,
            h_nat,
            w_nat,
        )
        score = float(e25 * 3.0 + e20 + cpx * 2.0) * (1.0 + 0.015 * peak_deg)
        raw_blobs.append(
            {
                "score": score,
                "area_px": area_px,
                "area_mm2": round(area_px * px_area_mm2, 2),
                "err25_px": e25,
                "err25_mm2": round(e25 * px_area_mm2, 2),
                "clay_anom_px": cpx,
                "clay_anom_mm2": round(cpx * px_area_mm2, 2),
                "peak_deg": round(peak_deg, 1),
                "clay_diff_p95": round(clay_p95, 3),
                "centroid_work_xy": [round(float(centroids[cid][0]), 1), round(float(centroids[cid][1]), 1)],
                "box_nat_yxyx": list(box_nat),
            }
        )

    raw_blobs.sort(key=lambda b: b["score"], reverse=True)
    # Non-maximum suppression so two adjacent sub-clusters don't duplicate the same 16x crop
    picked: list[dict[str, Any]] = []
    for b in raw_blobs:
        r0, r1, c0, c1 = b["box_nat_yxyx"]
        cy, cx = 0.5 * (r0 + r1), 0.5 * (c0 + c1)
        dup = False
        for pb in picked:
            pr0, pr1, pc0, pc1 = pb["box_nat_yxyx"]
            pcy, pcx = 0.5 * (pr0 + pr1), 0.5 * (pc0 + pc1)
            if abs(cy - pcy) < 0.45 * (pr1 - pr0) and abs(cx - pcx) < 0.45 * (pc1 - pc0):
                dup = True
                break
        if not dup:
            picked.append(b)
        if len(picked) >= int(max_blobs):
            break

    rows_img = []
    blobs_out: list[dict[str, Any]] = []
    tile_sz = int(zoom_px)
    for bi, b in enumerate(picked, start=1):
        box_nat = tuple(b["box_nat_yxyx"])
        zres = _evaluate_zoomed_box(v_bl, faces, vn, fn, vdata, box_nat, zoom_px=tile_sz)
        vis = zres.pop("_vis")
        sn = vis["sn"]
        hit = vis["hit"]
        m_z = vis["mask"]
        n_ref_z = decode_normal_map(vis["n_rgb"], blur_sigma=0.0).astype(np.float32)
        n_ref_z = np.stack([n_ref_z[..., 0] * signs[0], n_ref_z[..., 1] * signs[1], n_ref_z[..., 2]], axis=-1)
        ref_clay, r_lum_z = _studio_clay_rgb(n_ref_z, m_z)
        mesh_clay, m_lum_z = _studio_clay_rgb(sn, hit)
        sn_vis = np.stack([-sn[..., 0] * signs[0], sn[..., 1] * signs[1], sn[..., 2]], axis=-1)
        sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
        sn_rgb[~hit] = 24
        err_hm = _sculpt_error_heatmap_rgb(vis["ang_err"], sn, hit, m_z, max_deg=25.0)
        both_z = hit & m_z
        cd_p95_z = float(np.percentile(np.abs(m_lum_z[both_z] - r_lum_z[both_z]), 95)) if np.any(both_z) else 0.0

        rec = {
            "rank": bi,
            "view_name": vname,
            "label": f"blob_{bi}",
            "area_mm2": b["area_mm2"],
            "err25_mm2": b["err25_mm2"],
            "clay_anom_mm2": b["clay_anom_mm2"],
            "peak_deg": b["peak_deg"],
            "clay_diff_p95": round(cd_p95_z, 3),
            "mm_per_px": zres["mm_per_px"],
            "normal_p95_deg": zres["normal_p95_deg"],
            "centroid_work_xy": b["centroid_work_xy"],
            "box_nat_yxyx": b["box_nat_yxyx"],
        }
        blobs_out.append(rec)

        if out_sheet_path is not None:
            col_imgs = [
                ("1. Ref Clay", ref_clay),
                ("2. Mesh Clay", mesh_clay),
                ("3. Ref Normal", vis["n_rgb"]),
                ("4. Mesh Normal", sn_rgb),
                ("5. Highlight Errors (0-25+)", err_hm),
            ]
            panels = []
            for cname, img in col_imgs:
                tile = cv2.resize(img, (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, tile_sz - 22), (tile_sz, tile_sz), (16, 18, 22), -1)
                cv2.putText(tile, cname, (6, tile_sz - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 238, 245), 1, cv2.LINE_AA)
                panels.append(tile)
            row = np.hstack(panels)
            hdr = np.full((28, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            txt = (
                f"Blob #{bi} ({vname}, {zres['mm_per_px']}mm/px) | area={b['area_mm2']}mm2 | "
                f"err>25={b['err25_mm2']}mm2 (peak={b['peak_deg']}d) | "
                f"clay_anom={b['clay_anom_mm2']}mm2 (p95={cd_p95_z:.2f}) | p95={zres['normal_p95_deg']}d"
            )
            col = (255, 130, 110) if (b["err25_mm2"] > 10.0 or b["clay_anom_mm2"] > 15.0) else (245, 220, 135)
            cv2.putText(hdr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_sheet_path is not None and rows_img:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)

    return {
        "view_name": vname,
        "max_err25_blob_mm2": max_err25_mm2,
        "max_err25_blob_width_mm": max_err25_w_mm,
        "max_clay_anom_blob_mm2": max_clay_mm2,
        "max_clay_anom_blob_width_mm": max_clay_w_mm,
        "blobs": blobs_out,
        "sheet_path": sheet_saved,
    }


def audit_surface_artifacts_16x(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata: dict[str, Any],
    *,
    max_seam_blobs: int = 8,
    max_loss_blobs: int = 2,
    zoom_px: int = 280,
    out_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Bias-invariant multi-scale asset-agnostic detector for merge seams, edge scallops/ripples, furrows, and detail loss.

    Global low-frequency normal bias (`∇bias = 0`) and smooth perspective tilt (`Δbias = 0`) produce
    ZERO false positives here. Combines 4 complementary signals:
      1. `ex_grad`: sharp 1px neighbor normal turn excess (seam lines, ear creases, palm pinches).
      2. `ex_hp2`: fine-band (sigma=2.0px, ~3-6mm) high-pass excess reaching to 1.5px from silhouettes
         (catches scalloped wrist ripples, neck pinches, armpit folds, and narrow indented leg furrows!).
      3. `ex_hp4`: medium-band (sigma=4.5px, ~7-15mm) high-pass excess (longitudinal limb ribs, flank seams).
      4. `ex_lap`: 2nd-derivative normal Laplacian oscillation excess (100% invariant to constant bias AND
         linear perspective tilt!).
      5. `loss_hp`: flattened/melted high-curvature anatomical detail (missing toes, flattened eyelids/lips).
    """
    vname = vdata["view_name"]
    cam = vdata["cam"]
    mask = vdata["mask"]
    n_ref = vdata["n_ref"]
    signs = vdata["signs"]
    h_w, w_w = mask.shape
    h_nat, w_nat = vdata["mask_nat"].shape
    ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(max(h_w, w_w)) / 1.5
    mm_per_px = 1000.0 / max(1.0, ppm)
    px_area_mm2 = mm_per_px ** 2

    hit_g, sn_g, _, z_g = _rasterize_view_channels(v_bl, faces, vn, fn, cam)
    dist_m = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    both_g = hit_g & mask
    dz_1px = _in_mask_depth_step_mm(z_g, both_g)
    cliff_dil = cv2.dilate((dz_1px > 8.0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    # Reach down to 1.6px from the silhouette so near-edge wrist scallops, neck pinches, and calf furrows are caught!
    interior_edge = both_g & (dist_m > 1.6) & (~cliff_dil)
    interior = both_g & (dist_m > 2.5) & (~cliff_dil)
    if int(interior.sum()) < 50:
        return {
            "view_name": vname,
            "max_seam_span_mm": 0.0,
            "max_artifact_area_mm2": 0.0,
            "artifact_pct": 0.0,
            "max_detail_loss_area_mm2": 0.0,
            "detail_loss_pct": 0.0,
            "artifacts": [],
            "sheet_path": None,
        }

    # 1. Sharp 1px gradient excess (merge seams, ear helix creases, palm pinches, bug-eye rim tears)
    g_sc = _in_mask_neighbor_turn_deg(sn_g, interior_edge)
    g_rf = _in_mask_neighbor_turn_deg(n_ref, interior_edge)
    ex_grad = np.where(interior_edge, np.maximum(0.0, g_sc - 1.38 * g_rf - 1.3), 0.0).astype(np.float32)

    # 2. Fine-band high-pass (sigma=2.0px -> ~3-6mm wrist scallops, neck pinches, armpit creases, calf furrows)
    m_fe = interior_edge.astype(np.float32)
    w_b2 = cv2.GaussianBlur(m_fe, (0, 0), 2.0)
    hp2_ok = interior_edge & (w_b2 > 0.48)
    lp2_sc = cv2.GaussianBlur(np.where(interior_edge[..., None], sn_g, 0.0).astype(np.float32), (0, 0), 2.0) / np.maximum(w_b2[..., None], 1e-4)
    lp2_rf = cv2.GaussianBlur(np.where(interior_edge[..., None], n_ref, 0.0).astype(np.float32), (0, 0), 2.0) / np.maximum(w_b2[..., None], 1e-4)
    hp2_sc_deg = np.rad2deg(np.linalg.norm(sn_g - lp2_sc, axis=-1)).astype(np.float32)
    hp2_rf_deg = np.rad2deg(np.linalg.norm(n_ref - lp2_rf, axis=-1)).astype(np.float32)
    ex_hp2 = np.where(hp2_ok, np.maximum(0.0, hp2_sc_deg - 1.38 * hp2_rf_deg - 1.7), 0.0).astype(np.float32)

    # 3. Medium-band high-pass excess & detail loss (sigma=4.5px -> ~7-15mm forearm ribs, side seam, toes)
    m_f = interior.astype(np.float32)
    w_blur = cv2.GaussianBlur(m_f, (0, 0), 4.5)
    hp_ok = interior & (w_blur > 0.60)
    lp_sc = cv2.GaussianBlur(np.where(interior[..., None], sn_g, 0.0).astype(np.float32), (0, 0), 4.5) / np.maximum(w_blur[..., None], 1e-4)
    lp_rf = cv2.GaussianBlur(np.where(interior[..., None], n_ref, 0.0).astype(np.float32), (0, 0), 4.5) / np.maximum(w_blur[..., None], 1e-4)
    hp_sc_deg = np.rad2deg(np.linalg.norm(sn_g - lp_sc, axis=-1)).astype(np.float32)
    hp_rf_deg = np.rad2deg(np.linalg.norm(n_ref - lp_rf, axis=-1)).astype(np.float32)

    ex_hp = np.where(hp_ok, np.maximum(0.0, hp_sc_deg - 1.42 * hp_rf_deg - 2.1), 0.0).astype(np.float32)
    loss_hp4 = np.where(hp_ok, np.maximum(0.0, hp_rf_deg - 1.55 * hp_sc_deg - 3.0), 0.0).astype(np.float32)

    # 3b. Medium-coarse contour-softening detector (sigma=7.5px -> ~12-22mm jawline/brow/muscle ridge washout)
    w_b7 = cv2.GaussianBlur(m_f, (0, 0), 7.5)
    hp7_ok = interior & (w_b7 > 0.65)
    lp7_sc = cv2.GaussianBlur(np.where(interior[..., None], sn_g, 0.0).astype(np.float32), (0, 0), 7.5) / np.maximum(w_b7[..., None], 1e-4)
    lp7_rf = cv2.GaussianBlur(np.where(interior[..., None], n_ref, 0.0).astype(np.float32), (0, 0), 7.5) / np.maximum(w_b7[..., None], 1e-4)
    hp7_sc_deg = np.rad2deg(np.linalg.norm(sn_g - lp7_sc, axis=-1)).astype(np.float32)
    hp7_rf_deg = np.rad2deg(np.linalg.norm(n_ref - lp7_rf, axis=-1)).astype(np.float32)
    loss_hp7 = np.where(hp7_ok, np.maximum(0.0, hp7_rf_deg - 1.45 * hp7_sc_deg - 3.2), 0.0).astype(np.float32)
    loss_hp = np.maximum(loss_hp4, loss_hp7)

    # 4. 2nd-derivative Laplacian oscillation excess (bias- & tilt-invariant ripple/furrow detector)
    lap_k = np.array([[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
    lap_ok = cv2.erode(interior_edge.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    l_sc = np.sqrt(sum(cv2.filter2D(sn_g[..., c].astype(np.float32), cv2.CV_32F, lap_k) ** 2 for c in range(3)))
    l_rf = np.sqrt(sum(cv2.filter2D(n_ref[..., c].astype(np.float32), cv2.CV_32F, lap_k) ** 2 for c in range(3)))
    ex_lap = np.where(lap_ok, np.maximum(0.0, np.rad2deg(l_sc) - 1.45 * np.rad2deg(l_rf) - 1.6), 0.0).astype(np.float32)

    seam_deg = np.maximum.reduce([ex_grad, ex_hp2, ex_hp, ex_lap])
    art_bin = (interior_edge & (seam_deg > 1.9)).astype(np.uint8)
    loss_bin = (interior & (loss_hp > 2.2)).astype(np.uint8)

    # Close 1px gaps so long seams/ribs merge into one continuous component
    k3 = np.ones((3, 3), np.uint8)
    art_closed = cv2.morphologyEx(art_bin, cv2.MORPH_CLOSE, k3)
    loss_closed = cv2.morphologyEx(loss_bin, cv2.MORPH_CLOSE, k3)

    sc_y = float(h_nat) / float(max(1, h_w))
    sc_x = float(w_nat) / float(max(1, w_w))

    def _extract_clusters(bin_u8: np.ndarray, val_map: np.ndarray, kind: str, max_k: int) -> tuple[list[dict[str, Any]], float, float]:
        nl, lbls, st, cents = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
        raw = []
        max_span = 0.0
        max_area = 0.0
        for cid in range(1, nl):
            apx = int(st[cid, cv2.CC_STAT_AREA])
            area_mm2 = apx * px_area_mm2
            if apx < 4 or area_mm2 < 6.0:
                continue
            bw = int(st[cid, cv2.CC_STAT_WIDTH])
            bh = int(st[cid, cv2.CC_STAT_HEIGHT])
            span_mm = float(np.hypot(bw, bh)) * mm_per_px
            cm = (lbls == cid) & interior_edge
            if not np.any(cm):
                continue
            pk = float(val_map[cm].max())
            p90 = float(np.percentile(val_map[cm], 90))
            if area_mm2 >= 12.0:
                max_span = max(max_span, span_mm)
            max_area = max(max_area, area_mm2)
            cx_n, cy_n = float(cents[cid][0]) * sc_x, float(cents[cid][1]) * sc_y
            sp_n = max(bw * sc_x, bh * sc_y)
            side_n = int(np.clip(round(max(110.0, 2.8 * sp_n)), 110, 300))
            box_n = _make_square_box(cy_n - 0.5 * side_n, cy_n + 0.5 * side_n, cx_n - 0.5 * side_n, cx_n + 0.5 * side_n, h_nat, w_nat)
            raw.append(
                {
                    "kind": kind,
                    "score": float(area_mm2 * (1.0 + 0.08 * p90) + 0.8 * span_mm),
                    "area_mm2": round(area_mm2, 2),
                    "span_mm": round(span_mm, 1),
                    "peak_deg": round(pk, 1),
                    "p90_deg": round(p90, 1),
                    "centroid_work_xy": [round(float(cents[cid][0]), 1), round(float(cents[cid][1]), 1)],
                    "box_nat_yxyx": list(box_n),
                }
            )
        raw.sort(key=lambda d: d["score"], reverse=True)
        picked: list[dict[str, Any]] = []
        for b in raw:
            r0, r1, c0, c1 = b["box_nat_yxyx"]
            cy, cx = 0.5 * (r0 + r1), 0.5 * (c0 + c1)
            if any(abs(cy - 0.5 * (p["box_nat_yxyx"][0] + p["box_nat_yxyx"][1])) < 0.45 * (p["box_nat_yxyx"][1] - p["box_nat_yxyx"][0]) and abs(cx - 0.5 * (p["box_nat_yxyx"][2] + p["box_nat_yxyx"][3])) < 0.45 * (p["box_nat_yxyx"][3] - p["box_nat_yxyx"][2]) for p in picked):
                continue
            picked.append(b)
            if len(picked) >= int(max_k):
                break
        return picked, round(max_span, 1), round(max_area, 2)

    seam_list, max_seam_span_mm, max_art_area_mm2 = _extract_clusters(art_closed, seam_deg, "seam_or_ripple", max_seam_blobs)
    loss_list, _, max_loss_area_mm2 = _extract_clusters(loss_closed, loss_hp, "detail_loss", max_loss_blobs)
    combined = seam_list + loss_list

    # Build full-frame artifact visualization map (Red=Seam/Rib excess, Cyan=Detail Loss)
    art_rgb = np.full((h_w, w_w, 3), (22, 26, 32), dtype=np.uint8)
    _, clay_lum = _studio_clay_rgb(sn_g, hit_g)
    base_gray = np.clip(clay_lum * 165.0, 28, 175).astype(np.float32)
    art_rgb[hit_g] = np.stack([base_gray[hit_g]] * 3, axis=-1).astype(np.uint8)
    t_seam = np.clip((seam_deg - 1.2) / 7.5, 0.0, 1.0)
    t_loss = np.clip((loss_hp - 1.5) / 8.0, 0.0, 1.0)
    m_s = interior_edge & (t_seam > 0.05)
    if np.any(m_s):
        a = t_seam[m_s, None]
        art_rgb[m_s] = np.clip(art_rgb[m_s] * (1.0 - a) + np.array([250, 45, 55], dtype=np.float32) * a, 0, 255).astype(np.uint8)
    m_l = interior & (t_loss > 0.05) & (~m_s)
    if np.any(m_l):
        a = t_loss[m_l, None]
        art_rgb[m_l] = np.clip(art_rgb[m_l] * (1.0 - a) + np.array([35, 215, 245], dtype=np.float32) * a, 0, 255).astype(np.uint8)

    rows_img = []
    tile_sz = int(zoom_px)
    for ai, item in enumerate(combined, start=1):
        box_nat = tuple(item["box_nat_yxyx"])
        zres = _evaluate_zoomed_box(v_bl, faces, vn, fn, vdata, box_nat, zoom_px=tile_sz)
        vis = zres.pop("_vis")
        sn = vis["sn"]
        hit = vis["hit"]
        sn_vis = np.stack([-sn[..., 0] * signs[0], sn[..., 1] * signs[1], sn[..., 2]], axis=-1)
        sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
        sn_rgb[~hit] = 24
        mesh_clay, _ = _studio_clay_rgb(sn, hit)
        r0w = max(0, int(round(box_nat[0] / sc_y)))
        r1w = min(h_w, max(r0w + 8, int(round(box_nat[1] / sc_y))))
        c0w = max(0, int(round(box_nat[2] / sc_x)))
        c1w = min(w_w, max(c0w + 8, int(round(box_nat[3] / sc_x))))
        art_crop = art_rgb[r0w:r1w, c0w:c1w]

        if out_sheet_path is not None:
            panels = []
            for cname, im_c in (
                ("1. Ref Normal", vis["n_rgb"]),
                ("2. Mesh Normal", sn_rgb),
                ("3. Mesh Clay", mesh_clay),
                ("4. Red=Seam/Rib Cyan=LostDetail", art_crop),
            ):
                t = cv2.resize(im_c, (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
                cv2.rectangle(t, (0, tile_sz - 22), (tile_sz, tile_sz), (16, 18, 22), -1)
                cv2.putText(t, cname, (6, tile_sz - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 238, 245), 1, cv2.LINE_AA)
                panels.append(t)
            row = np.hstack(panels)
            hdr = np.full((28, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            tag = "SEAM/RIB" if item["kind"] == "seam_or_ripple" else "DETAIL_LOSS"
            col = (255, 110, 100) if item["kind"] == "seam_or_ripple" else (90, 225, 250)
            txt = f"#{ai} [{tag}] ({vname}) | span={item['span_mm']}mm | area={item['area_mm2']}mm2 | p90={item['p90_deg']}d peak={item['peak_deg']}d"
            cv2.putText(hdr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_sheet_path is not None and rows_img:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)

    return {
        "view_name": vname,
        "max_seam_span_mm": max_seam_span_mm,
        "max_artifact_area_mm2": max_art_area_mm2,
        "artifact_pct": round(float(art_bin[interior].mean() * 100.0), 2),
        "max_detail_loss_area_mm2": max_loss_area_mm2,
        "detail_loss_pct": round(float(loss_bin[interior].mean() * 100.0), 2),
        "artifacts": combined,
        "sheet_path": sheet_saved,
    }


def audit_thin_appendages_15x(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    vdata: dict[str, Any],
    *,
    max_groups: int = 4,
    zoom_px: int = 320,
    out_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Asset-agnostic 15x Front+Back microscope of auto-detected thin appendages.

    Uses morphological opening (`r=10mm`, components >= 120 mm^2) on `mask` to locate fingers,
    claws, toes, horns, or ears on ANY asset, renders true 15x Front AND Back views, and scores
    silhouette contour curvature (`rim_p98_turn_deg`) to catch dipped tips, melted webs, and dents.
    """
    cam = vdata["cam"]
    mask = vdata["mask"]
    h_w, w_w = mask.shape
    ppm = float(cam.px_per_m_ortho) if cam.camera_mode == "ortho" else float(max(h_w, w_w)) / 1.5

    r_thin = max(3, min(24, int(round(0.010 * ppm))))
    k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_thin + 1, 2 * r_thin + 1))
    thick_open = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k_thin)
    raw_thin = (mask & (thick_open == 0)).astype(np.uint8)
    n_lab, labels, stats_cc, centroids = cv2.connectedComponentsWithStats(raw_thin, connectivity=8)
    min_area_px = max(24, int(round(0.00012 * ppm * ppm)))

    comps = []
    for cid in range(1, n_lab):
        area = int(stats_cc[cid, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            comps.append(
                {
                    "area": area,
                    "cx": float(centroids[cid][0]),
                    "cy": float(centroids[cid][1]),
                    "x0": int(stats_cc[cid, cv2.CC_STAT_LEFT]),
                    "y0": int(stats_cc[cid, cv2.CC_STAT_TOP]),
                    "x1": int(stats_cc[cid, cv2.CC_STAT_LEFT] + stats_cc[cid, cv2.CC_STAT_WIDTH]),
                    "y1": int(stats_cc[cid, cv2.CC_STAT_TOP] + stats_cc[cid, cv2.CC_STAT_HEIGHT]),
                }
            )
    if not comps:
        return {"groups": [], "max_p95_turn_deg": 0.0, "sheet_path": None}

    # Greedily merge nearby thin components (within 95 mm) into extremity groups (e.g. 4 fingers -> 1 hand)
    merge_px = max(25.0, 0.095 * ppm)
    used = [False] * len(comps)
    groups_2d: list[dict[str, Any]] = []
    for i in range(len(comps)):
        if used[i]:
            continue
        q = [i]
        used[i] = True
        members = []
        while q:
            cur = q.pop()
            members.append(comps[cur])
            for j in range(len(comps)):
                if not used[j]:
                    d = float(np.hypot(comps[cur]["cx"] - comps[j]["cx"], comps[cur]["cy"] - comps[j]["cy"]))
                    if d <= merge_px:
                        used[j] = True
                        q.append(j)
        groups_2d.append(
            {
                "area": sum(m["area"] for m in members),
                "x0": min(m["x0"] for m in members),
                "y0": min(m["y0"] for m in members),
                "x1": max(m["x1"] for m in members),
                "y1": max(m["y1"] for m in members),
                "count": len(members),
            }
        )
    groups_2d.sort(key=lambda g: g["area"], reverse=True)
    groups_2d = groups_2d[: int(max_groups)]

    uv_all, _ = cam.project(v_bl)
    fn_all, _ = _compute_face_normals(v_bl, faces)
    pad_px = max(8.0, 0.015 * ppm)

    def _render_15x_side(target_3d: np.ndarray, az_deg: float, el_deg: float, scale_m: float) -> tuple[np.ndarray, float]:
        cam_z = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": az_deg,
                "elevation_deg": el_deg,
                "distance_m": 2.0,
                "ortho_scale_m": scale_m,
                "target_blender_m": target_3d.tolist(),
            },
            width=zoom_px,
            height=zoom_px,
        )
        hit_z, sn_z, _, _ = _rasterize_view_channels(v_bl, faces, vn, fn_all, cam_z)
        rgb = np.full((zoom_px, zoom_px, 3), 24, dtype=np.uint8)
        rgb[hit_z] = np.clip((sn_z[hit_z] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        cnts, _ = cv2.findContours(hit_z.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p95_turn = 0.0
        if cnts:
            c = max(cnts, key=len)[:, 0, :].astype(np.float64)
            if len(c) > 20:
                step = 6
                mid = c[step:-step]
                v1 = mid - c[: -2 * step]
                v2 = c[2 * step :] - mid
                l1 = np.linalg.norm(v1, axis=1)
                l2 = np.linalg.norm(v2, axis=1)
                # Ignore artificial 90-deg turns where the silhouette clips the image border
                in_frame = (mid[:, 0] > 8) & (mid[:, 0] < zoom_px - 9) & (mid[:, 1] > 8) & (mid[:, 1] < zoom_px - 9)
                ok = in_frame & (l1 > 2.0) & (l2 > 2.0)
                if np.any(ok):
                    ct = np.clip(np.einsum("ij,ij->i", v1[ok], v2[ok]) / (l1[ok] * l2[ok]), -1.0, 1.0)
                    p95_turn = float(np.percentile(np.degrees(np.arccos(ct)), 95))
        return rgb, round(p95_turn, 1)

    groups_out: list[dict[str, Any]] = []
    rows_img = []
    max_turn = 0.0
    az0 = float(np.degrees(np.arctan2(cam.cam_toward[0], -cam.cam_toward[1])))
    el0 = float(np.degrees(np.arcsin(np.clip(cam.cam_toward[2], -1.0, 1.0))))

    for gi, g in enumerate(groups_2d, start=1):
        sel = (
            (uv_all[:, 0] >= g["x0"] - pad_px)
            & (uv_all[:, 0] <= g["x1"] + pad_px)
            & (uv_all[:, 1] >= g["y0"] - pad_px)
            & (uv_all[:, 1] <= g["y1"] + pad_px)
        )
        if int(sel.sum()) < 20:
            continue
        pts = v_bl[sel]
        tgt = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        span_m = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        scale_m = float(np.clip(span_m * 0.92, 0.072, 0.145))

        im_f, turn_f = _render_15x_side(tgt, az0, el0, scale_m)
        im_b, turn_b = _render_15x_side(tgt, (az0 + 180.0) % 360.0, -el0, scale_m)
        max_turn = max(max_turn, turn_f, turn_b)
        groups_out.append(
            {
                "group": gi,
                "components": g["count"],
                "target_blender_m": [round(float(x), 4) for x in tgt],
                "ortho_scale_m": round(scale_m, 4),
                "front_p95_turn_deg": turn_f,
                "back_p95_turn_deg": turn_b,
            }
        )
        if out_sheet_path is not None:
            for im, lbl in ((im_f, f"Group #{gi} Front 15x (p95_turn={turn_f}d)"), (im_b, f"Group #{gi} Back 15x (p95_turn={turn_b}d)")):
                cv2.rectangle(im, (0, 0), (zoom_px, 24), (12, 14, 18), -1)
                cv2.putText(im, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 242, 248), 1, cv2.LINE_AA)
            rows_img.append(np.hstack([im_f, im_b]))

    sheet_saved = None
    if out_sheet_path is not None and rows_img:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)

    return {
        "groups": groups_out,
        "max_p95_turn_deg": round(max_turn, 1),
        "sheet_path": sheet_saved,
    }


def audit_submesh_sockets_20x(
    mesh_path: Path,
    vdata: dict[str, Any],
    *,
    zoom_px: int = 280,
    out_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Asset-agnostic 20x full-scene detector for hollow socket gaps between secondary sub-meshes and primary shell.

    Catches black cavities between eyeballs and eyelid rims, receding teeth/mouth sockets, or recessed
    window frames on ANY multi-part scene GLB by rasterizing the FULL composite scene (`Body + submeshes`)
    at 20x orthographic zoom around each secondary sub-mesh and detecting deep shadowed socket drops
    (`dz > 3.0mm` & dark clay shading) directly bordering the visible sub-mesh opening.
    """
    sc = trimesh.load(str(mesh_path), force="scene")
    if not isinstance(sc, trimesh.Scene) or len(sc.geometry) <= 1:
        return {"sockets": [], "max_gap_px": 0, "max_gap_mm": 0.0, "sheet_path": None}

    prim_name = "Body" if "Body" in sc.geometry else max(sc.geometry, key=lambda k: len(sc.geometry[k].vertices))
    # Keep wet-edge meniscus strips (`LidMargin*`) grouped with primary skin shell (`pid = 0`)
    shell_names = [prim_name] + [k for k in sc.geometry if k != prim_name and k.startswith("LidMargin")]
    sub_names = [k for k in sc.geometry if k not in shell_names and len(sc.geometry[k].faces) > 0]
    if not sub_names:
        return {"sockets": [], "max_gap_px": 0, "max_gap_mm": 0.0, "sheet_path": None}

    # Build combined scene vertices/faces + per-face part id (0 = primary shell + lid margins, >=1 = sub-mesh)
    v_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    fid_parts: list[np.ndarray] = []
    sub_centers: list[tuple[str, int, np.ndarray, float]] = []
    v_off = 0
    for gname in shell_names:
        g = sc.geometry[gname]
        v_bl = gnm_yup_to_blender_zup_np(np.asarray(g.vertices, dtype=np.float64))
        f_g = np.asarray(g.faces, dtype=np.int32)
        v_parts.append(v_bl)
        f_parts.append(f_g + v_off)
        fid_parts.append(np.zeros(len(f_g), dtype=np.int32))
        v_off += len(v_bl)
    for pid, gname in enumerate(sub_names, start=1):
        g = sc.geometry[gname]
        v_bl = gnm_yup_to_blender_zup_np(np.asarray(g.vertices, dtype=np.float64))
        f_g = np.asarray(g.faces, dtype=np.int32)
        v_parts.append(v_bl)
        f_parts.append(f_g + v_off)
        fid_parts.append(np.full(len(f_g), pid, dtype=np.int32))
        c_m = 0.5 * (v_bl.min(axis=0) + v_bl.max(axis=0))
        span_m = float(np.linalg.norm(v_bl.max(axis=0) - v_bl.min(axis=0)))
        sub_centers.append((gname, pid, c_m, span_m))
        v_off += len(v_bl)

    v_all = np.vstack(v_parts)
    f_all = np.vstack(f_parts)
    f_pid = np.concatenate(fid_parts)
    vn_all = compute_vertex_normals(v_all, f_all)
    fn_all, _ = _compute_face_normals(v_all, f_all)

    cam = vdata["cam"]
    vname = vdata["view_name"]
    az0 = float(np.degrees(np.arctan2(cam.cam_toward[0], -cam.cam_toward[1])))
    el0 = float(np.degrees(np.arcsin(np.clip(cam.cam_toward[2], -1.0, 1.0))))

    sockets_out: list[dict[str, Any]] = []
    rows_img = []
    max_gap_px = 0
    max_gap_mm = 0.0

    for gname, pid, c_m, span_m in sub_centers:
        scale_m = float(np.clip(span_m * 2.1, 0.042, 0.085))
        cam_z = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": az0,
                "elevation_deg": el0,
                "distance_m": 2.0,
                "ortho_scale_m": scale_m,
                "target_blender_m": c_m.tolist(),
            },
            width=zoom_px,
            height=zoom_px,
        )
        tb, zb = rasterize_triangle_id_and_depth(v_all, f_all, cam_z)
        hit = tb >= 0
        if not np.any(hit):
            continue
        is_sub = hit & (f_pid[np.maximum(0, tb)] == pid)
        sub_px = int(is_sub.sum())
        if sub_px < 120:
            # Skip extreme 90°-profile grazing slivers where the nested sub-mesh is viewed edge-on
            # and adjacent screen pixels belong to distant background anatomy (e.g., nose bridge).
            continue

        # Render full-scene clay & normals at 20x
        ys, xs = np.nonzero(hit)
        sn = np.zeros((zoom_px, zoom_px, 3), dtype=np.float32)
        sn[ys, xs] = _barycentric_phong_normals_cam(v_all, f_all, vn_all, cam_z, tb[ys, xs], ys, xs)
        if float(np.median(np.abs(sn[is_sub, 2]))) < 0.35:
            continue
        clay_rgb, clay_lum = _studio_clay_rgb(sn, hit)
        nrm_rgb = np.full((zoom_px, zoom_px, 3), 24, dtype=np.uint8)
        nrm_rgb[hit] = np.clip((sn[hit] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

        # Detect hollow dark socket gaps bordering the visible sub-mesh by comparing each border
        # shell pixel directly against the LOCAL nearest visible sub-mesh depth (`z_sub_local`)!
        # An eyelid margin touching the eyeball sits in front of `z_sub_local` (`dz <= 0`), while
        # a true hollow black socket cavity plunges `> 3.5mm` behind the adjacent eyeball edge!
        sub_dil_near = cv2.dilate(is_sub.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0
        border_shell = hit & (~is_sub) & sub_dil_near
        gap_mask = np.zeros((zoom_px, zoom_px), dtype=bool)
        gap_mm_peak = 0.0
        if np.any(border_shell):
            z_sub_only = np.where(is_sub, zb, 1e6).astype(np.float32)
            z_sub_local = cv2.erode(z_sub_only, np.ones((9, 9), np.uint8), iterations=1).astype(np.float64)
            # Exclude pixels bordering the protruding convex corneal limb (`sn_sub_local_z < 0.35`)
            # where the eyeball naturally occludes the distant nose bridge in profile/oblique views!
            sn_sub_z = np.where(is_sub, np.abs(sn[..., 2]), 0.0).astype(np.float32)
            sn_sub_local_z = cv2.dilate(sn_sub_z, np.ones((5, 5), np.uint8), iterations=1)
            valid_loc = border_shell & (z_sub_local < 1e5) & (sn_sub_local_z >= 0.35)
            dz_drop_mm = np.where(valid_loc, (zb - z_sub_local) * 1000.0, 0.0)
            hole_px = (~hit) & (cv2.dilate(is_sub.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0)
            gap_mask = (valid_loc & (((dz_drop_mm > 3.5) & (clay_lum < 0.26)) | (dz_drop_mm > 7.5))) | hole_px
            if np.any(gap_mask):
                gap_mm_peak = float(dz_drop_mm[gap_mask].max()) if np.any(valid_loc & gap_mask) else 10.0

        gap_px = int(gap_mask.sum())
        max_gap_px = max(max_gap_px, gap_px)
        max_gap_mm = max(max_gap_mm, gap_mm_peak)
        sockets_out.append(
            {
                "part": gname,
                "view_name": vname,
                "visible_px": sub_px,
                "gap_px": gap_px,
                "max_gap_mm": round(gap_mm_peak, 2),
            }
        )

        if out_sheet_path is not None:
            ov = clay_rgb.copy()
            ov[is_sub] = np.clip(ov[is_sub].astype(np.float32) * 0.65 + np.array([50, 145, 235]) * 0.35, 0, 255).astype(np.uint8)
            ov[gap_mask] = [255, 40, 40]
            panels = []
            for cname, im_c in (("1. Full-Scene Clay 20x", clay_rgb), ("2. Full-Scene Normal 20x", nrm_rgb), ("3. Blue=Part Red=SocketGap", ov)):
                t = im_c.copy()
                cv2.rectangle(t, (0, zoom_px - 22), (zoom_px, zoom_px), (16, 18, 22), -1)
                cv2.putText(t, cname, (6, zoom_px - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 238, 245), 1, cv2.LINE_AA)
                panels.append(t)
            row = np.hstack(panels)
            hdr = np.full((26, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            col = (255, 110, 100) if gap_px > 6 else (125, 235, 165)
            txt = f"{vname} / {gname} (20x) | visible={sub_px}px | socket_gap={gap_px}px (peak={gap_mm_peak:.1f}mm)"
            cv2.putText(hdr, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_sheet_path is not None and rows_img:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)

    return {
        "view_name": vname,
        "sockets": sockets_out,
        "max_gap_px": max_gap_px,
        "max_gap_mm": round(max_gap_mm, 2),
        "sheet_path": sheet_saved,
    }


def audit_submesh_sockets_oblique_20x(
    mesh_path: Path,
    *,
    zoom_px: int = 280,
    out_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Unseen-angle oblique orbit (`el = -40deg`, `az = +/-25deg`) 20x socket-overhang detector.

    Catches hidden hollow tunnel overhangs between overhanging rims (eyelids, brow arches, eaves)
    and nested secondary sub-meshes even when none of the calibrated fitting cameras look upward
    from underneath the socket!
    """
    oblique_cams = [
        ("under_left", 25.0, -40.0),
        ("under_right", -25.0, -40.0),
    ]
    sc_chk = trimesh.load(str(mesh_path), force="scene")
    eye_part_names = (
        [k for k in sc_chk.geometry if "eye" in k.lower()]
        if isinstance(sc_chk, trimesh.Scene)
        else []
    )
    all_sockets: list[dict[str, Any]] = []
    max_gap_px = 0
    max_gap_mm = 0.0
    sheets_tmp: list[np.ndarray] = []
    for tag, az_d, el_d in oblique_cams:
        cam_o = CameraModel.from_orbit_dict(
            {"camera_mode": "ortho", "azimuth_deg": az_d, "elevation_deg": el_d, "distance_m": 2.0, "ortho_scale_m": 1.8, "target_blender_m": [0.0, 0.0, 0.0]},
            width=zoom_px,
            height=zoom_px,
        )
        vdata_o = {"view_name": f"oblique_{tag}", "cam": cam_o}
        tmp_p = (out_sheet_path.parent / f"_tmp_sock_{tag}.png") if out_sheet_path is not None else None
        r = audit_submesh_sockets_20x(mesh_path, vdata_o, zoom_px=zoom_px, out_sheet_path=tmp_p)
        all_sockets.extend(r.get("sockets", []))
        max_gap_px = max(max_gap_px, int(r.get("max_gap_px", 0)))
        max_gap_mm = max(max_gap_mm, float(r.get("max_gap_mm", 0.0)))
        if tmp_p is not None and tmp_p.is_file():
            sheets_tmp.append(np.asarray(Image.open(tmp_p).convert("RGB"), dtype=np.uint8))
            tmp_p.unlink(missing_ok=True)
    sheet_saved = None
    if out_sheet_path is not None and sheets_tmp:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(sheets_tmp)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)
    return {
        "sockets": all_sockets,
        "expected_eye_sockets": len(eye_part_names) * len(oblique_cams),
        "max_gap_px": max_gap_px,
        "max_gap_mm": round(max_gap_mm, 2),
        "sheet_path": sheet_saved,
    }


def audit_self_contacts_16x(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    *,
    max_clusters: int = 6,
    zoom_px: int = 240,
    out_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Asset-agnostic 16x 3D microscope of thin-shell crushes & opposing-surface self-contacts.

    Finds non-adjacent opposing-normal vertex pairs (`vn_i . vn_j < -0.35`) closer than `1.2mm`
    (e.g. crushed ears, pinched armpit folds, collapsed toe webs, intersecting thin walls),
    clusters them in 3D, and renders the top clusters from Front, Back, and Oblique Clay + Normal
    so self-intersections can NEVER hide behind a single global integer count!
    """
    from scipy.spatial import cKDTree

    n_v = len(v_bl)
    if n_v < 20 or len(faces) < 10:
        return {"clusters": [], "total_opp_pairs": 0, "sheet_path": None}

    # Build 1-ring & 2-ring adjacency sets for fast exclusion of legitimate sharp-crease neighbors
    f = np.asarray(faces, dtype=np.int32)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    # Subsample slightly if huge mesh, preserving exact spatial density
    tree = cKDTree(v_bl)
    pairs = tree.query_pairs(r=0.0012, output_type="ndarray")
    if len(pairs) == 0:
        return {"clusters": [], "total_opp_pairs": 0, "sheet_path": None}
    nd = np.einsum("ij,ij->i", vn[pairs[:, 0]], vn[pairs[:, 1]])
    opp = pairs[nd < -0.35]
    if len(opp) == 0:
        return {"clusters": [], "total_opp_pairs": 0, "sheet_path": None}

    # Filter out direct 1-ring mesh edges
    e_key = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * n_v + np.maximum(e[:, 0], e[:, 1]).astype(np.int64)
    e_set = np.unique(e_key)
    p_key = np.minimum(opp[:, 0], opp[:, 1]).astype(np.int64) * n_v + np.maximum(opp[:, 0], opp[:, 1]).astype(np.int64)
    keep = ~np.isin(p_key, e_set)
    opp = opp[keep]
    if len(opp) == 0:
        return {"clusters": [], "total_opp_pairs": 0, "sheet_path": None}

    pts = 0.5 * (v_bl[opp[:, 0]] + v_bl[opp[:, 1]])
    # Ignore interior mouth/eye socket cavities by clustering and ranking largest 45mm 3D voxels
    vox = np.floor(pts / 0.045).astype(np.int64)
    uv, cnt = np.unique(vox, axis=0, return_counts=True)
    ord_i = np.argsort(-cnt)
    clusters: list[dict[str, Any]] = []
    for idx in ord_i:
        if int(cnt[idx]) < 25:
            break
        mask_v = np.all(vox == uv[idx], axis=1)
        c3 = pts[mask_v].mean(axis=0)
        # Deduplicate clusters within 65mm of an already picked cluster
        if any(float(np.linalg.norm(c3 - np.asarray(cl["center_blender_m"]))) < 0.065 for cl in clusters):
            continue
        clusters.append(
            {
                "rank": len(clusters) + 1,
                "pair_count": int(cnt[idx]),
                "center_blender_m": [round(float(x), 4) for x in c3],
            }
        )
        if len(clusters) >= int(max_clusters):
            break

    rows_img = []
    if out_sheet_path is not None and clusters:
        fn_all, _ = _compute_face_normals(v_bl, f)
        for cl in clusters:
            c3 = np.asarray(cl["center_blender_m"], dtype=np.float64)
            # Determine outward azimuth from mesh center so Back/Side/Front angles frame the cluster clearly
            az_out = float(np.degrees(np.arctan2(c3[0], -c3[1])))
            views_c = [
                ("Outward Normal", az_out, 8.0, "normal"),
                ("Outward Clay", az_out, 8.0, "clay"),
                ("Oblique +60 Normal", (az_out + 60.0) % 360.0, 12.0, "normal"),
                ("Oblique -60 Clay", (az_out - 60.0) % 360.0, 12.0, "clay"),
            ]
            tiles = []
            for lbl, az_d, el_d, mode in views_c:
                cam_c = CameraModel.from_orbit_dict(
                    {"camera_mode": "ortho", "azimuth_deg": az_d, "elevation_deg": el_d, "distance_m": 2.0, "ortho_scale_m": 0.13, "target_blender_m": c3.tolist()},
                    width=zoom_px,
                    height=zoom_px,
                )
                hit_c, sn_c, _, _ = _rasterize_view_channels(v_bl, f, vn, fn_all, cam_c)
                if mode == "clay":
                    im_c, _ = _studio_clay_rgb(sn_c, hit_c)
                else:
                    im_c = np.full((zoom_px, zoom_px, 3), 24, dtype=np.uint8)
                    im_c[hit_c] = np.clip((sn_c[hit_c] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
                cv2.rectangle(im_c, (0, zoom_px - 22), (zoom_px, zoom_px), (16, 18, 22), -1)
                cv2.putText(im_c, lbl, (6, zoom_px - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (230, 238, 245), 1, cv2.LINE_AA)
                tiles.append(im_c)
            row = np.hstack(tiles)
            hdr = np.full((26, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            txt = f"#{cl['rank']} Self-Contact / Thin-Crush Cluster | pairs={cl['pair_count']} | XYZ=({c3[0]*1000:+.0f},{c3[1]*1000:+.0f},{c3[2]*1000:+.0f})mm"
            cv2.putText(hdr, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 115, 100), 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_sheet_path is not None and rows_img:
        out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(rows_img)).save(out_sheet_path)
        sheet_saved = str(out_sheet_path)
    return {
        "clusters": clusters,
        "total_opp_pairs": int(len(opp)),
        "sheet_path": sheet_saved,
    }


def render_overview_normals_sheet(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    vdata_map: dict[str, dict[str, Any]],
    per_view_dmg: dict[str, dict[str, Any]],
    per_view_artifacts: dict[str, dict[str, Any]],
    out_sheet_path: Path,
    *,
    tile_h: int = 440,
) -> str | None:
    """Render side-by-side `Ref Normal | Sculpt Normal` full-body overview across all audited views."""
    if not vdata_map:
        return None
    pairs_img = []
    for vname, vd in vdata_map.items():
        cam = vd["cam"]
        hit_g, sn_g, _, _ = _rasterize_view_channels(v_bl, faces, vn, fn, cam)
        h_w, w_w = vd["mask"].shape
        ref_rgb = np.full((h_w, w_w, 3), 18, dtype=np.uint8)
        ref_rgb[vd["mask"]] = np.clip((vd["n_ref"][vd["mask"]] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        sc_rgb = np.full((h_w, w_w, 3), 24, dtype=np.uint8)
        sc_rgb[hit_g] = np.clip((sn_g[hit_g] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        tw = max(120, int(round(tile_h * (w_w / max(1, h_w)))))
        t_ref = cv2.resize(ref_rgb, (tw, tile_h), interpolation=cv2.INTER_AREA)
        t_sc = cv2.resize(sc_rgb, (tw, tile_h), interpolation=cv2.INTER_AREA)
        pair = np.hstack([t_ref, np.full((tile_h, 3, 3), 55, dtype=np.uint8), t_sc])
        hdr = np.full((28, pair.shape[1], 3), (16, 20, 24), dtype=np.uint8)
        vdmg = per_view_dmg.get(vname, {})
        vart = per_view_artifacts.get(vname, {})
        med = vdmg.get("interior_med_deg", 0.0)
        loss_a = vart.get("max_detail_loss_area_mm2", 0.0)
        seam_a = vart.get("max_artifact_area_mm2", 0.0)
        col = (255, 125, 110) if (loss_a > 2500 or seam_a > 2500 or med > 9.0) else (150, 235, 175)
        txt = f"{vname} | Ref|Sc | med={med:.1f}d seam={seam_a:.0f} loss={loss_a:.0f}"
        cv2.putText(hdr, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        pairs_img.append(np.vstack([hdr, pair]))
    cols = 2 if len(pairs_img) <= 4 else 5
    rows_out = []
    for i in range(0, len(pairs_img), cols):
        chunk = pairs_img[i : i + cols]
        while len(chunk) < cols:
            chunk.append(np.full_like(chunk[0], 18))
        rows_out.append(np.hstack(chunk))
    out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows_out)).save(out_sheet_path)
    return str(out_sheet_path)


def render_bisector_raking_sheet(
    v_bl: np.ndarray,
    faces: np.ndarray,
    vn: np.ndarray,
    fn: np.ndarray,
    out_sheet_path: Path,
    *,
    tile_h: int = 440,
    tile_w: int = 300,
) -> str | None:
    """Render 8 intermediate half-angle bisector cameras under glossy Chavant raking light.

    Inspects the exact unseen angles BETWEEN fitting cameras (`+/-22.5, +/-67.5, +/-112.5, +/-157.5 deg`
    at `el=+15/-18 deg`) where view-handoff stitch rings, oblique overhangs, and seam creases hide!
    """
    if len(v_bl) < 20 or len(faces) < 10:
        return None
    bmin, bmax = v_bl.min(axis=0), v_bl.max(axis=0)
    center = 0.5 * (bmin + bmax)
    span_z = float(max(0.1, bmax[2] - bmin[2]))
    scale_m = span_z * 1.12
    # Glossy Chavant raking key + rim light (reveals subtle normal ripples & seam rings immediately!)
    l_key = np.array([0.74, 0.35, 0.57], dtype=np.float32)
    l_key /= float(np.linalg.norm(l_key))
    h_vec = l_key + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h_vec /= float(np.linalg.norm(h_vec))
    l_fill = np.array([-0.55, -0.25, 0.79], dtype=np.float32)
    l_fill /= float(np.linalg.norm(l_fill))

    bisectors = [
        ("B1 +22.5/+15", 22.5, 15.0),
        ("B2 -22.5/+15", -22.5, 15.0),
        ("B3 +67.5/+12", 67.5, 12.0),
        ("B4 -67.5/+12", -67.5, 12.0),
        ("B5 +112.5/-15", 112.5, -15.0),
        ("B6 -112.5/-15", -112.5, -15.0),
        ("B7 +157.5/+12", 157.5, 12.0),
        ("B8 -157.5/-15", -157.5, -15.0),
    ]
    tiles = []
    for lbl, az_d, el_d in bisectors:
        cam = CameraModel.from_orbit_dict(
            {"camera_mode": "ortho", "azimuth_deg": az_d, "elevation_deg": el_d, "distance_m": 2.5, "ortho_scale_m": scale_m, "target_blender_m": center.tolist()},
            width=tile_w,
            height=tile_h,
        )
        hit, sn, _, _ = _rasterize_view_channels(v_bl, faces, vn, fn, cam)
        im = np.full((tile_h, tile_w, 3), 22, dtype=np.uint8)
        if np.any(hit):
            n_h = sn[hit]
            diff = np.clip(n_h @ l_key, 0.0, 1.0)
            fill = np.clip(n_h @ l_fill, 0.0, 1.0)
            spec = np.clip(n_h @ h_vec, 0.0, 1.0) ** 32.0
            base = np.array([158.0, 146.0, 134.0], dtype=np.float32)
            col = base[None, :] * (0.14 + 0.72 * diff[:, None] + 0.18 * fill[:, None]) + 95.0 * spec[:, None]
            im[hit] = np.clip(col, 0, 255).astype(np.uint8)
        cv2.rectangle(im, (0, 0), (tile_w, 24), (14, 16, 20), -1)
        cv2.putText(im, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 248), 1, cv2.LINE_AA)
        tiles.append(im)
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_sheet_path)
    return str(out_sheet_path)


def trace_substeps(
    step_glbs: list[Path],
    vdata_map: dict[str, dict[str, Any]],
    patches: list[dict[str, Any]],
    *,
    zoom_px: int = 240,
    out_trace_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Trace failing zoomed regions across ordered solver sub-steps at native zoomed resolution."""
    if not step_glbs or not patches:
        return {"steps": [], "patches": [], "trace_sheet_path": None}

    step_names = [p.stem for p in step_glbs]
    step_meshes = []
    for p in step_glbs:
        v_bl, faces, _ = _load_primary_mesh(p)
        vn = compute_vertex_normals(v_bl, faces)
        fn, _ = _compute_face_normals(v_bl, faces)
        step_meshes.append((p.stem, v_bl, faces, vn, fn))

    results: list[dict[str, Any]] = []
    sheet_rows = []

    for patch in patches[:4]:
        vname = patch["view_name"]
        if vname not in vdata_map:
            continue
        vd = vdata_map[vname]
        box_nat = tuple(patch["box_nat_yxyx"])
        r0, r1, c0, c1 = box_nat
        signs = vd["signs"]

        series = []
        strip_tiles = []
        ref_tile = cv2.resize(vd["n_rgb_nat"][r0:r1, c0:c1], (180, 180), interpolation=cv2.INTER_AREA)
        cv2.rectangle(ref_tile, (0, 160), (180, 180), (16, 18, 22), -1)
        cv2.putText(ref_tile, "Ref Normal", (6, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 235, 180), 1, cv2.LINE_AA)
        strip_tiles.append(ref_tile)

        for sname, v_bl, faces, vn, fn in step_meshes:
            zres = _evaluate_zoomed_box(v_bl, faces, vn, fn, vd, box_nat, zoom_px=zoom_px)
            vis = zres.pop("_vis")
            both_z = vis["both"]
            ang_z = vis["ang_err"]
            n_ref_z = decode_normal_map(vis["n_rgb"], blur_sigma=0.0).astype(np.float32)
            n_ref_z = np.stack([n_ref_z[..., 0] * signs[0], n_ref_z[..., 1] * signs[1], n_ref_z[..., 2]], axis=-1)
            _, r_lum_z = _studio_clay_rgb(n_ref_z, vis["mask"])
            _, m_lum_z = _studio_clay_rgb(vis["sn"], vis["hit"])
            clay_p95_z = float(np.percentile(np.abs(m_lum_z[both_z] - r_lum_z[both_z]), 95)) if np.any(both_z) else 0.0
            rec = {
                "step": sname,
                "normal_med_deg": zres["normal_med_deg"],
                "normal_p95_deg": zres["normal_p95_deg"],
                "gt20_px": int((ang_z[both_z] > 20.0).sum()) if np.any(both_z) else 0,
                "gt25_px": int((ang_z[both_z] > 25.0).sum()) if np.any(both_z) else 0,
                "clay_diff_p95": round(clay_p95_z, 3),
                "hf_excess_deg": zres["hf_excess_deg"],
                "hf_ripple_pct": zres["hf_ripple_pct"],
                "abrupt_smooth_gt15_pct": zres["abrupt_smooth_gt15_pct"],
                "abrupt_flat_gt20_pct": zres["abrupt_flat_gt20_pct"],
            }
            series.append(rec)

            sn = vis["sn"]
            sn_vis = np.stack([-sn[..., 0] * signs[0], sn[..., 1] * signs[1], sn[..., 2]], axis=-1)
            sn_rgb = np.clip((sn_vis + 1.0) * 127.5, 0, 255).astype(np.uint8)
            sn_rgb[~vis["hit"]] = 0
            tile = cv2.resize(sn_rgb, (180, 180), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 160), (180, 180), (16, 18, 22), -1)
            cv2.putText(
                tile,
                f"{sname[:10]} st={rec['hf_excess_deg']:.1f}",
                (4, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (225, 232, 240),
                1,
                cv2.LINE_AA,
            )
            strip_tiles.append(tile)

        worst_jump_step = None
        worst_jump_score = 0.0
        for i in range(1, len(series)):
            prev, cur = series[i - 1], series[i]
            dp95 = cur["normal_p95_deg"] - prev["normal_p95_deg"]
            dsm = cur["abrupt_smooth_gt15_pct"] - prev["abrupt_smooth_gt15_pct"]
            dhf = cur["hf_excess_deg"] - prev["hf_excess_deg"]
            score = max(0.0, dp95) + 4.0 * max(0.0, dsm) + 8.0 * max(0.0, dhf)
            if score > worst_jump_score:
                worst_jump_score = score
                worst_jump_step = cur["step"]

        results.append(
            {
                "label": patch["label"],
                "view_name": vname,
                "box_nat_yxyx": list(box_nat),
                "largest_regression_step": worst_jump_step,
                "series": series,
            }
        )
        if strip_tiles:
            row = np.hstack(strip_tiles)
            hdr = np.full((26, row.shape[1], 3), (18, 22, 26), dtype=np.uint8)
            cv2.putText(
                hdr,
                f"Sub-step trace: {vname}/{patch['label']} | largest jump at: {worst_jump_step or 'none'}",
                (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (250, 200, 110),
                1,
                cv2.LINE_AA,
            )
            sheet_rows.append(np.vstack([hdr, row]))

    sheet_saved = None
    if out_trace_sheet_path is not None and sheet_rows:
        out_trace_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(sheet_rows)).save(out_trace_sheet_path)
        sheet_saved = str(out_trace_sheet_path)

    return {"steps": step_names, "patches": results, "trace_sheet_path": sheet_saved}


def _resolve_views(
    cameras_json: Path,
    views_dir: Path,
    maps_dir: Path,
    selected_views: list[str] | None,
) -> list[dict[str, Any]]:
    raw = json.loads(cameras_json.read_text())
    cam_views = raw["views"] if "views" in raw else raw
    names = selected_views if selected_views else list(cam_views.keys())
    specs: list[dict[str, Any]] = []
    for vn in names:
        if vn not in cam_views:
            raise ValueError(f"Requested view '{vn}' not found in {cameras_json}. Available: {list(cam_views.keys())}")
        cam_entry = cam_views[vn]
        cam_d = cam_entry["camera"] if isinstance(cam_entry, dict) and "camera" in cam_entry else cam_entry
        img_p = next((p for p in (views_dir / f"{vn}.png", views_dir / f"{vn}.jpg") if p.is_file()), None)
        nrm_p = maps_dir / f"{vn}_normal.png"
        msk_p = maps_dir / f"{vn}_mask.png"
        dep_p = maps_dir / f"{vn}_depth.png"
        if img_p is None or not nrm_p.is_file():
            if selected_views:
                raise ValueError(f"Missing photo or normal map for view '{vn}' in {views_dir} / {maps_dir}")
            continue
        specs.append(
            {
                "view_name": vn,
                "camera": cam_d,
                "image_path": str(img_p),
                "normal_path": str(nrm_p),
                "mask_path": str(msk_p) if msk_p.is_file() else None,
                "depth_path": str(dep_p) if dep_p.is_file() else None,
            }
        )
    if not specs:
        raise ValueError(f"No valid views found matching {cameras_json} in {views_dir} and {maps_dir}")
    return specs


def run_sculpt_audit(
    mesh_path: Path,
    cameras_json: Path,
    views_dir: Path,
    maps_dir: Path,
    *,
    views: list[str] | None = None,
    base_mesh: Path | None = None,
    locked_mesh: Path | None = None,
    locked_views: list[str] | None = None,
    stages_dir: Path | None = None,
    trace_steps: list[Path] | None = None,
    out_dir: Path | None = None,
    scope: str = "whole_body",
    gate_profile: str = "strict",
    work_res: int = 1200,
    zoom_px: int = 320,
    check_contacts: bool = True,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all empirical checks and return a structured JSON-serializable report."""
    thr = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    vspecs = _resolve_views(cameras_json, views_dir, maps_dir, views)
    v_bl, faces = _load_visible_clay_scene(mesh_path)
    vn = compute_vertex_normals(v_bl, faces)
    fn, _ = _compute_face_normals(v_bl, faces)

    health = audit_mesh_health_and_nyquist(
        mesh_path, scope=scope, check_contacts=check_contacts, thresholds=thr
    )
    if base_mesh is not None and check_contacts and health.get("self_contacts") is not None:
        vb_0, fb_0, _ = _load_primary_mesh(base_mesh)
        base_sc, _ = _count_self_contacts(vb_0, fb_0)
        if base_sc is not None:
            health["base_self_contacts"] = base_sc
            if len(fb_0) != len(faces):
                # Apples-to-apples L0-vs-L0 topology comparison when base_mesh is L0 and sculpt is L2
                vp_cur, _, _ = _load_primary_mesh(mesh_path)
                if len(vp_cur) >= len(vb_0):
                    cur_l0_sc, _ = _count_self_contacts(vp_cur[: len(vb_0)], fb_0)
                    if cur_l0_sc is not None:
                        health["cur_l0_self_contacts"] = cur_l0_sc
                        health["new_self_contacts"] = max(0, int(cur_l0_sc) - int(base_sc))
                    else:
                        health["new_self_contacts"] = max(0, int(health["self_contacts"]) - int(base_sc))
                else:
                    health["new_self_contacts"] = max(0, int(health["self_contacts"]) - int(base_sc))
            else:
                health["new_self_contacts"] = max(0, int(health["self_contacts"]) - int(base_sc))
    vdata_map = {
        vs["view_name"]: _prep_view_arrays(vs, v_bl, faces, work_res=work_res)
        for vs in vspecs
    }

    lock_rep = None
    locked_glb_map: dict[str, Path] = {}
    if stages_dir is not None and stages_dir.is_dir():
        for glb_p in sorted(stages_dir.glob("step_*.glb")):
            parts = glb_p.stem.split("_", 2)
            if len(parts) == 3:
                v_stage = parts[2]
                if v_stage in vdata_map and glb_p.resolve() != mesh_path.resolve():
                    locked_glb_map[v_stage] = glb_p
        if locked_glb_map and not locked_views:
            locked_views = list(locked_glb_map.keys())
    if (locked_mesh is not None or locked_glb_map) and locked_views:
        reg_p = (out_dir / "audit_locked_regression_16x.png") if out_dir is not None else None
        lock_rep = audit_locked_views(
            locked_mesh, mesh_path, vdata_map, locked_views, locked_glb_map=locked_glb_map or None, thresholds=thr, out_sheet_path=reg_p
        )

    per_view_regions: dict[str, dict[str, Any]] = {}
    per_view_blobs: dict[str, dict[str, Any]] = {}
    per_view_artifacts: dict[str, dict[str, Any]] = {}
    failed_regional: list[str] = []
    failed_blobs: list[str] = []
    failed_artifacts: list[str] = []
    zoom_sheets: dict[str, str] = {}
    blob_sheets: dict[str, str] = {}
    artifact_sheets: dict[str, str] = {}
    for vs in vspecs:
        vname = vs["view_name"]
        sheet_p = (
            (out_dir / f"audit_regions_{vname}.png")
            if out_dir is not None and len(vspecs) > 1
            else (out_dir / "audit_regions_zoom.png" if out_dir is not None else None)
        )
        rep = audit_view_regions_and_turns(
            v_bl,
            faces,
            vn,
            fn,
            vdata_map[vname],
            scope=scope,
            zoom_px=zoom_px,
            thresholds=thr,
            out_zoom_sheet_path=sheet_p,
        )
        per_view_regions[vname] = rep
        failed_regional.extend(rep["failed_checks"])
        if rep["zoom_sheet_path"]:
            zoom_sheets[vname] = rep["zoom_sheet_path"]

        blob_p = (
            (out_dir / f"audit_top_blobs_16x_{vname}.png")
            if out_dir is not None and len(vspecs) > 1
            else (out_dir / "audit_top_blobs_16x.png" if out_dir is not None else None)
        )
        brep = audit_top_error_blobs_16x(
            v_bl,
            faces,
            vn,
            fn,
            vdata_map[vname],
            out_sheet_path=blob_p,
        )
        per_view_blobs[vname] = brep
        if brep["sheet_path"]:
            blob_sheets[vname] = brep["sheet_path"]
        if brep["max_err25_blob_width_mm"] > float(thr["max_err25_blob_width_mm"]):
            failed_blobs.append(
                f"{vname}/top_blobs: max_err25_width={brep['max_err25_blob_width_mm']}mm>{thr['max_err25_blob_width_mm']}mm"
            )
        if brep["max_clay_anom_blob_width_mm"] > float(thr["max_clay_anom_blob_width_mm"]):
            failed_blobs.append(
                f"{vname}/top_blobs: max_clay_anom_width={brep['max_clay_anom_blob_width_mm']}mm>{thr['max_clay_anom_blob_width_mm']}mm"
            )

        art_p = (
            (out_dir / f"audit_surface_artifacts_16x_{vname}.png")
            if out_dir is not None and len(vspecs) > 1
            else (out_dir / "audit_surface_artifacts_16x.png" if out_dir is not None else None)
        )
        arep = audit_surface_artifacts_16x(
            v_bl,
            faces,
            vn,
            fn,
            vdata_map[vname],
            out_sheet_path=art_p,
        )
        per_view_artifacts[vname] = arep
        if arep["sheet_path"]:
            artifact_sheets[vname] = arep["sheet_path"]
        if arep["max_seam_span_mm"] > float(thr["max_seam_span_mm"]):
            failed_artifacts.append(
                f"{vname}/surface_artifacts: max_seam_span={arep['max_seam_span_mm']}mm>{thr['max_seam_span_mm']}mm"
            )
        if arep["max_artifact_area_mm2"] > float(thr["max_artifact_area_mm2"]):
            failed_artifacts.append(
                f"{vname}/surface_artifacts: max_artifact_area={arep['max_artifact_area_mm2']}mm2>{thr['max_artifact_area_mm2']}mm2"
            )
        if arep["max_detail_loss_area_mm2"] > float(thr["max_detail_loss_area_mm2"]):
            failed_artifacts.append(
                f"{vname}/surface_artifacts: max_detail_loss_area={arep['max_detail_loss_area_mm2']}mm2>{thr['max_detail_loss_area_mm2']}mm2"
            )

    # Auto-detected thin-appendage 15x microscope across EVERY audited view (catches hands/feet in F-W too!)
    primary_vname = next((vs["view_name"] for vs in vspecs if vs["view_name"].lower() in {"front", "front_0", "step_0_front"}), vspecs[0]["view_name"])
    thin_p = (out_dir / "audit_thin_appendages_15x.png") if out_dir is not None else None
    thin_rep = audit_thin_appendages_15x(v_bl, faces, vn, vdata_map[primary_vname], out_sheet_path=thin_p)
    thin_sheets: dict[str, str] = {}
    if thin_rep.get("sheet_path"):
        thin_sheets[primary_vname] = thin_rep["sheet_path"]
    for vs in vspecs:
        vname = vs["view_name"]
        if vname == primary_vname:
            continue
        tp_v = (out_dir / f"audit_thin_appendages_15x_{vname}.png") if out_dir is not None else None
        tr_v = audit_thin_appendages_15x(v_bl, faces, vn, vdata_map[vname], out_sheet_path=tp_v)
        if tr_v.get("sheet_path"):
            thin_sheets[vname] = tr_v["sheet_path"]
        if tr_v["max_p95_turn_deg"] > float(thr["max_thin_appendage_p95_turn_deg"]):
            failed_blobs.append(
                f"{vname}/thin_appendages_15x: max_p95_turn={tr_v['max_p95_turn_deg']}deg>{thr['max_thin_appendage_p95_turn_deg']}deg"
            )
    if thin_rep["max_p95_turn_deg"] > float(thr["max_thin_appendage_p95_turn_deg"]):
        failed_blobs.append(
            f"{primary_vname}/thin_appendages_15x: max_p95_turn={thin_rep['max_p95_turn_deg']}deg>{thr['max_thin_appendage_p95_turn_deg']}deg"
        )

    per_view_sockets: dict[str, dict[str, Any]] = {}
    socket_sheets: dict[str, str] = {}
    for vname in vdata_map:
        ss = (out_dir / f"audit_submesh_sockets_20x_{vname}.png") if out_dir is not None else None
        srep = audit_submesh_sockets_20x(mesh_path, vdata_map[vname], out_sheet_path=ss)
        per_view_sockets[vname] = srep
        if srep.get("sheet_path"):
            socket_sheets[vname] = srep["sheet_path"]
        if int(srep.get("max_gap_px", 0)) > int(thr.get("max_socket_gap_px", 8)):
            failed_artifacts.append(
                f"{vname}/submesh_socket_20x: gap={srep['max_gap_px']}px (peak={srep['max_gap_mm']}mm)>{thr.get('max_socket_gap_px', 8)}px"
            )
    oblique_sock_p = (out_dir / "audit_submesh_sockets_20x_oblique.png") if out_dir is not None else None
    oblique_sock_rep = audit_submesh_sockets_oblique_20x(mesh_path, out_sheet_path=oblique_sock_p)
    if oblique_sock_rep.get("sheet_path"):
        socket_sheets["oblique_under"] = oblique_sock_rep["sheet_path"]
    if int(oblique_sock_rep.get("max_gap_px", 0)) > int(thr.get("max_socket_gap_px", 8)):
        failed_artifacts.append(
            f"oblique_under/submesh_socket_20x: gap={oblique_sock_rep['max_gap_px']}px (peak={oblique_sock_rep['max_gap_mm']}mm)>{thr.get('max_socket_gap_px', 8)}px"
        )
    exp_eyes = int(oblique_sock_rep.get("expected_eye_sockets", 0))
    obs_socks = list(oblique_sock_rep.get("sockets") or [])
    if exp_eyes > 0:
        if len(obs_socks) < exp_eyes:
            failed_artifacts.append(
                f"oblique_under/submesh_socket_20x: eye_recessed (visible_sockets={len(obs_socks)}/{exp_eyes})"
            )
        for sk in obs_socks:
            vpx = int(sk.get("visible_px", 0))
            if vpx < 250:
                failed_artifacts.append(
                    f"oblique_under/{sk.get('part', 'eye')}: eye_recessed (visible_px={vpx}<250)"
                )
            elif vpx > 3200:
                failed_artifacts.append(
                    f"oblique_under/{sk.get('part', 'eye')}: eye_bulge (visible_px={vpx}>3200)"
                )

    self_contact_p = (out_dir / "audit_self_contacts_16x.png") if out_dir is not None else None
    self_contact_rep = audit_self_contacts_16x(v_bl, faces, vn, out_sheet_path=self_contact_p) if check_contacts else {"clusters": [], "total_opp_pairs": 0, "sheet_path": None}

    vb_comp = None
    if base_mesh is not None and Path(base_mesh).is_file():
        vb_comp, _, _ = _load_primary_mesh(base_mesh)
    comp_rep = audit_3d_completeness_and_anatomical_integrity(
        v_bl,
        faces,
        vn,
        v_base_bl=vb_comp,
        vdata_map=vdata_map,
        scope=scope,
        thresholds=thr,
    )

    hotspot_sheet = (out_dir / "audit_hotspots.png") if out_dir is not None else None
    dmg = audit_360_surface_damage(
        base_mesh,
        mesh_path,
        vspecs,
        work_res=work_res,
        out_hotspot_sheet_path=hotspot_sheet,
        max_view_gouge_pct=float(thr["max_view_gouge_pct"]),
        max_front_patch_deg=float(thr["max_front_patch_deg"]),
        max_other_patch_deg=float(thr["max_other_patch_deg"]),
        max_rim_sawtooth_pct=float(thr["max_rim_sawtooth_pct"]),
        max_false_crease_span_mm=float(thr["max_false_crease_span_mm"]),
        max_foldover_cluster_tris=int(thr["max_foldover_cluster_tris"]),
    )

    failed_medians: list[str] = []
    for vname, vd in dmg["per_view_damage"].items():
        is_front = vname.lower() in {"front", "front_0", "step_0_front"}
        lim = float(thr["max_front_interior_med_deg"] if is_front else thr["max_other_interior_med_deg"])
        if vd["interior_med_deg"] > lim:
            failed_medians.append(f"{vname}: interior_med={vd['interior_med_deg']}deg>{lim}deg")

    trace_rep = None
    if trace_steps:
        patches: list[dict[str, Any]] = []
        # Prioritize the actual worst 16x error/clay blobs first so sub-step attribution targets real defects!
        for vname, brep in per_view_blobs.items():
            for b in brep["blobs"][:2]:
                patches.append({"view_name": vname, "label": b["label"], "box_nat_yxyx": b["box_nat_yxyx"]})
                if len(patches) >= 4:
                    break
        for vname, rrep in per_view_regions.items():
            if len(patches) >= 4:
                break
            ranked = sorted(
                rrep["regions"].items(),
                key=lambda kv: (
                    not kv[1]["passed"],
                    kv[1]["hf_excess_deg"] * 12.0 + kv[1]["abrupt_smooth_gt15_pct"] * 8.0 + kv[1]["normal_p95_deg"],
                ),
                reverse=True,
            )
            for rkey, rm in ranked:
                if not rm["passed"] or len(patches) < 2:
                    patches.append({"view_name": vname, "label": rkey, "box_nat_yxyx": rm["box_nat_yxyx"]})
                if len(patches) >= 4:
                    break
        trace_sheet = (out_dir / "audit_substep_trace.png") if out_dir is not None else None
        trace_rep = trace_substeps(trace_steps, vdata_map, patches, out_trace_sheet_path=trace_sheet)

    if gate_profile == "grind":
        # Calibrated structural completeness + locked-view invariance gate:
        # Strict on watertightness, 0 degenerate tris, no new self-contacts, locked-view invariance,
        # 0 foldover clusters, eye sockets, Front fidelity, AND intrinsic 3D/bisector completeness!
        # Non-Front views use the same median and silhouette limits as the strict defaults; blob and
        # surface-artifact failures on non-Front character views are still reported but not gated.
        grind_failed: list[str] = []
        if thr.get("require_watertight", True) and not health["is_watertight"]:
            grind_failed.append("mesh_not_watertight")
        if health["degenerate_tris"] > int(thr["max_degenerate_tris"]):
            grind_failed.append(f"degenerate_tris={health['degenerate_tris']}")
        nsc_lim = 0 if scope == "generic" else int(thr.get("max_grind_new_self_contacts", 25))
        if health.get("new_self_contacts", 0) > nsc_lim:
            grind_failed.append(f"new_self_contacts={health['new_self_contacts']}")
        elif health.get("new_self_contacts") is None and health.get("self_contacts") is not None:
            sc_lim = int(thr.get("max_self_contacts", 0) if scope == "generic" else thr.get("max_grind_self_contacts", 650))
            if int(health["self_contacts"]) > sc_lim:
                grind_failed.append(f"self_contacts={health['self_contacts']}>{sc_lim}")
        if lock_rep:
            grind_failed.extend(lock_rep["failed_checks"])
        for vname, vd in dmg["per_view_damage"].items():
            is_front = vname.lower() in {"front", "front_0", "step_0_front"}
            if is_front:
                lim = float(thr["max_front_interior_med_deg"])
            else:
                lim = float(thr.get("max_non_front_interior_med_deg", 12.5))
            if vd["interior_med_deg"] > lim:
                grind_failed.append(f"{vname}: interior_med={vd['interior_med_deg']}deg>{lim}deg")
        for vname, rrep in per_view_regions.items():
            is_front = vname.lower() in {"front", "front_0", "step_0_front"}
            if is_front:
                min_iou = float(thr["min_front_global_iou"])
                max_sp = float(thr["max_front_spill_pct"])
            else:
                min_iou = float(thr.get("min_other_global_iou", 0.935))
                max_sp = float(thr.get("max_other_spill_pct", 2.5))
            if rrep["silhouette_iou"] < min_iou:
                grind_failed.append(f"{vname}/silhouette: IoU={rrep['silhouette_iou']}<{min_iou}")
            if rrep["silhouette_spill_pct"] > max_sp:
                grind_failed.append(f"{vname}/silhouette_spill: {rrep['silhouette_spill_pct']}%>{max_sp}%")
        # Strict 16x blob & surface-artifact gates on Front (primary anchor) + generic assets
        for bf in failed_blobs:
            if scope == "generic" or bf.startswith("front/") or bf.startswith("front_0/"):
                grind_failed.append(bf)
        for af in failed_artifacts:
            if (
                scope == "generic"
                or af.startswith("front/")
                or af.startswith("front_0/")
                or af.startswith("oblique_under/")
                or "submesh_socket_20x" in af
            ):
                grind_failed.append(af)
        grind_failed.extend(comp_rep["failed_checks"])
        for vname, vd in dmg["per_view_damage"].items():
            if int(vd.get("foldover_max_cluster_tris", 0)) > int(thr["max_foldover_cluster_tris"]):
                grind_failed.append(
                    f"{vname}/foldover: max_cluster={vd['foldover_max_cluster_tris']}tris>{thr['max_foldover_cluster_tris']}tris"
                )
        all_failed = grind_failed
    else:
        all_failed = (
            list(health["failed_checks"])
            + (list(lock_rep["failed_checks"]) if lock_rep else [])
            + failed_medians
            + list(dmg["failed_checks"])
            + failed_regional
            + failed_artifacts
            + list(comp_rep["failed_checks"])
        )
    overview_normals_sheet = (
        render_overview_normals_sheet(
            v_bl, faces, vn, fn, vdata_map, dmg["per_view_damage"], per_view_artifacts, out_dir / "audit_overview_normals.png"
        )
        if out_dir is not None
        else None
    )
    bisector_raking_sheet = (
        render_bisector_raking_sheet(v_bl, faces, vn, fn, out_dir / "audit_bisector_raking.png")
        if out_dir is not None
        else None
    )
    report = {
        "passed": len(all_failed) == 0,
        "gate_profile": gate_profile,
        "failed_count": len(all_failed),
        "failed_checks": all_failed,
        "mesh_path": str(mesh_path),
        "maps_dir": str(maps_dir),
        "scope": scope,
        "work_res": work_res,
        "zoom_px": zoom_px,
        "mesh_health": health,
        "locked_views": lock_rep,
        "damage_360": dmg,
        "regional_turns": per_view_regions,
        "top_blobs_16x": per_view_blobs,
        "surface_artifacts_16x": per_view_artifacts,
        "submesh_sockets_20x": per_view_sockets,
        "submesh_sockets_oblique_20x": oblique_sock_rep,
        "self_contacts_16x": self_contact_rep,
        "completeness_3d": comp_rep,
        "thin_appendages_15x": thin_rep,
        "substep_trace": trace_rep,
        "artifacts": {
            "overview_normals_sheet": overview_normals_sheet,
            "bisector_raking_sheet": bisector_raking_sheet,
            "self_contacts_16x_sheet": self_contact_rep.get("sheet_path"),
            "zoom_sheets": zoom_sheets,
            "top_blobs_16x_sheets": blob_sheets,
            "surface_artifacts_16x_sheets": artifact_sheets,
            "submesh_sockets_20x_sheets": socket_sheets,
            "thin_appendages_15x_sheet": thin_rep.get("sheet_path"),
            "thin_appendages_15x_sheets": thin_sheets,
            "locked_regression_16x_sheet": lock_rep.get("regression_sheet_path") if lock_rep else None,
            "hotspot_sheet": dmg.get("hotspot_sheet_path"),
            "trace_sheet": trace_rep.get("trace_sheet_path") if trace_rep else None,
        },
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audit_cli.py",
        description="Empirical sculpt audit, native zoomed-camera microscope, and sub-step forensics gate.",
        epilog=(
            "Examples:\n"
            "  THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli \\\n"
            "    --mesh web/public/sculpt-inspector/mara_makehuman_10view/steps/step_0_front.glb \\\n"
            "    --cameras workspace/mara-makehuman-10view/solved_cameras.json \\\n"
            "    --views-dir workspace/mara-makehuman-10view/views \\\n"
            "    --maps-dir workspace/mara-makehuman-10view/maps \\\n"
            "    --views front --out-dir workspace/mara-makehuman-10view/audit_s0\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mesh", type=Path, required=True, help="Sculpt GLB to audit.")
    p.add_argument("--cameras", type=Path, required=True, help="Calibrated cameras JSON (e.g. solved_cameras.json).")
    p.add_argument("--views-dir", type=Path, required=True, help="Directory of reference photos (<view>.png/.jpg).")
    p.add_argument("--maps-dir", type=Path, required=True, help="Directory of reference maps (<view>_{mask,normal,depth}.png).")
    p.add_argument("--views", type=str, default="", help="Comma-separated view names to audit (default: all with maps).")
    p.add_argument("--base-mesh", type=Path, default=None, help="Optional base GLB for 3D roughness comparison.")
    p.add_argument("--locked-mesh", type=Path, default=None, help="Optional earlier-stage GLB to check lock drift.")
    p.add_argument("--locked-views", type=str, default="", help="Comma-separated locked view names to verify non-regression.")
    p.add_argument("--stages-dir", type=Path, default=None, help="Optional directory containing step_{k}_{view}.glb to audit every locked view against its own exact lock stage.")
    p.add_argument("--trace-steps", type=str, default="", help="Comma-separated ordered sub-step GLBs for attribution.")
    p.add_argument("--trace-dir", type=Path, default=None, help="Directory of ordered *.glb sub-steps for attribution.")
    p.add_argument("--out-dir", type=Path, default=None, help="Directory to save JSON report and zoomed contact sheets.")
    p.add_argument("--scope", choices=("whole_body", "head", "generic"), default="whole_body")
    p.add_argument(
        "--gate-profile",
        choices=("strict", "grind"),
        default="strict",
        help="strict = full regional/nyquist gate; grind = zero-alarm-fatigue 16x error-blob, clay-anomaly & thin-appendage gate.",
    )
    p.add_argument("--work-res", type=int, default=1200, help="Global rasterization long-edge resolution (default: 1200).")
    p.add_argument("--zoom-px", type=int, default=320, help="Per-region zoomed-camera resolution (default: 320).")
    p.add_argument("--skip-contacts", action="store_true", help="Skip swept.contacts self-intersection check.")
    p.add_argument("--thresholds-json", type=Path, default=None, help="Optional JSON overriding default gate thresholds.")
    p.add_argument("--no-gate", action="store_true", help="Always exit 0 (diagnostic mode).")
    p.add_argument("--full-json", action="store_true", help="Print full report JSON to stdout instead of compact summary.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        for req_p, label in (
            (args.mesh, "--mesh"),
            (args.cameras, "--cameras"),
            (args.views_dir, "--views-dir"),
            (args.maps_dir, "--maps-dir"),
        ):
            if not req_p.exists():
                raise ValueError(f"{label} path does not exist: {req_p}")
        views = [v.strip() for v in args.views.split(",") if v.strip()] or None
        locked_views = [v.strip() for v in args.locked_views.split(",") if v.strip()] or None
        trace_list: list[Path] = []
        if args.trace_steps:
            trace_list.extend(Path(x.strip()) for x in args.trace_steps.split(",") if x.strip())
        if args.trace_dir is not None:
            if not args.trace_dir.is_dir():
                raise ValueError(f"--trace-dir is not a directory: {args.trace_dir}")
            trace_list.extend(sorted(args.trace_dir.glob("*.glb")))
        thresholds = json.loads(args.thresholds_json.read_text()) if args.thresholds_json else None

        report = run_sculpt_audit(
            args.mesh,
            args.cameras,
            args.views_dir,
            args.maps_dir,
            views=views,
            base_mesh=args.base_mesh,
            locked_mesh=args.locked_mesh,
            locked_views=locked_views,
            stages_dir=args.stages_dir,
            trace_steps=trace_list or None,
            out_dir=args.out_dir,
            scope=args.scope,
            gate_profile=args.gate_profile,
            work_res=args.work_res,
            zoom_px=args.zoom_px,
            check_contacts=not args.skip_contacts,
            thresholds=thresholds,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.full_json:
        print(json.dumps(report, indent=2))
    else:
        compact = {
            "passed": report["passed"],
            "failed_count": report["failed_count"],
            "failed_checks": report["failed_checks"],
            "mesh_health": {
                "vertices": report["mesh_health"]["vertex_count"],
                "watertight": report["mesh_health"]["is_watertight"],
                "self_contacts": report["mesh_health"]["self_contacts"],
                "regions_edge_med_mm": {
                    k: v["edge_med_mm"] for k, v in report["mesh_health"]["regions"].items()
                },
            },
            "views": {
                vn: {
                    "interior_med_deg": vd["interior_med_deg"],
                    "worst_patch_deg": vd["worst_patch_deg"],
                    "gouge_px_pct": vd["gouge_px_pct"],
                    "rim_max_cluster_mm": vd["rim_max_cluster_mm"],
                    "false_crease_max_span_mm": vd.get("false_crease_max_span_mm"),
                    "foldover_max_cluster_tris": vd.get("foldover_max_cluster_tris"),
                    "webbed_pockets": vd["webbed_pocket_count"],
                    "layer_edge_bad_pct": report["regional_turns"].get(vn, {}).get("layer_edge_bad_pct"),
                    "max_err25_blob_mm2": report["top_blobs_16x"].get(vn, {}).get("max_err25_blob_mm2"),
                    "max_err25_blob_width_mm": report["top_blobs_16x"].get(vn, {}).get("max_err25_blob_width_mm"),
                    "max_clay_anom_blob_width_mm": report["top_blobs_16x"].get(vn, {}).get("max_clay_anom_blob_width_mm"),
                    "max_seam_span_mm": report["surface_artifacts_16x"].get(vn, {}).get("max_seam_span_mm"),
                    "max_artifact_area_mm2": report["surface_artifacts_16x"].get(vn, {}).get("max_artifact_area_mm2"),
                    "max_detail_loss_area_mm2": report["surface_artifacts_16x"].get(vn, {}).get("max_detail_loss_area_mm2"),
                    "failed_regions": [
                        rk for rk, rv in report["regional_turns"].get(vn, {}).get("regions", {}).items() if not rv["passed"]
                    ],
                }
                for vn, vd in report["damage_360"]["per_view_damage"].items()
            },
            "thin_appendages_15x": {
                "groups": len(report["thin_appendages_15x"]["groups"]),
                "max_p95_turn_deg": report["thin_appendages_15x"]["max_p95_turn_deg"],
            },
            "completeness_3d": report["completeness_3d"],
            "locked_views": report["locked_views"],
            "substep_trace": (
                [
                    {"patch": f"{p['view_name']}/{p['label']}", "largest_regression_step": p["largest_regression_step"]}
                    for p in report["substep_trace"]["patches"]
                ]
                if report["substep_trace"]
                else None
            ),
            "artifacts": report["artifacts"],
        }
        print(json.dumps(compact, indent=2))

    if not args.no_gate and not report["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
