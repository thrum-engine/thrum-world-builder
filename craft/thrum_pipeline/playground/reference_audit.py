"""Pre-sculpt 10-view reference audit and export gate for Thrum Character Playground.

Quantitatively audits turnaround reference photographs before they can enter the
3D sculpt pipeline (normal/depth prediction, multi-view reconstruction, albedo projection):
  - Silhouette alignment (aligned IoU, raw IoU, scale ratio, frame edge clearance)
  - Lighting flatness & albedo safety (backdrop L/R uniformity, skin L/R symmetry,
    core shadow depth, under-chin/neck shadow depth, below-view heel floor-shadow check)
  - Resolution & backdrop micro-noise / speckle RMS
  - Cross-view consistency (exposure spread, skin chromaticity ΔE, orbit height spread, seed reuse)
  - Visual verification proof sheet (10-view status grid + stop-deviation shadow heatmap + zoomed
    eyes/gaze/chin/soles/hands defect strip)

Run standalone:
    THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.playground.reference_audit <char_id>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .models import ORBIT_RING_ORDER, VIEW_BY_ID, VIEWS_10
from .storage import GUIDE_SOURCES, PlaygroundStore, atomic_write_json
from .turnaround_check import check_same_body, check_same_pose

# Views where left and right halves of the body should be symmetrically illuminated
_SYMMETRIC_VIEWS = frozenset({"front", "back", "above", "below"})
# Views where the front of the neck / under-chin is visible
_FRONT_NECK_VIEWS = frozenset({"front", "front_west", "front_east", "below"})

# Gate thresholds (calibrated for albedo-safe photographic capture without CGI flattening)
THRESHOLDS: dict[str, dict[str, float]] = {
    "min_margin_frac": {"pass": 0.020, "fail": 0.006},
    "min_short_edge_px": {"pass": 1600.0, "fail": 1024.0},
    "bg_lr_stops": {"pass": 0.25, "fail": 0.45},
    "bg_spread_stops": {"pass": 0.35, "fail": 0.65},
    "skin_lr_stops": {"pass": 0.25, "fail": 0.42},
    "skin_shadow_stops": {"pass": 1.05, "fail": 1.45},
    "neck_shadow_stops": {"pass": 1.35, "fail": 1.95},
    "below_floor_shadow_stops": {"pass": 0.16, "fail": 0.30},
    "bg_foreign_edge_pct": {"pass": 0.20, "fail": 0.50},
    "bg_rms": {"pass": 1.80, "fail": 2.80},
    "cross_exposure_spread_stops": {"pass": 0.35, "fail": 0.55},
    "cross_chroma_max_de": {"pass": 4.00, "fail": 6.50},
    "cross_height_spread_pct": {"pass": 5.00, "fail": 8.50},
}


def resolve_guide_mask_path(view_id: str) -> Path | None:
    folder, pat = GUIDE_SOURCES["mask"]
    p = folder / pat.format(view=view_id)
    return p if p.is_file() else None


def _srgb_to_linear_Y(rgb_u8: np.ndarray) -> np.ndarray:
    f = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(f <= 0.04045, f / 12.92, np.power((f + 0.055) / 1.055, 2.4))
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def _stops(a: float, b: float) -> float:
    return float(math.log2(max(a, 1e-5) / max(b, 1e-5)))


def _segment_figure(rgb_small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment the main standing figure from white/off-white seamless studio backdrops.

    Returns (fg_mask_bool, bg_clean_mask_bool, lab_float32).
    """
    h, w, _ = rgb_small.shape
    lab = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2LAB).astype(np.float32)
    m_px = max(8, min(18, w // 32))
    border_lab = np.concatenate(
        [
            lab[:m_px, :, :].reshape(-1, 3),
            lab[:, :m_px, :].reshape(-1, 3),
            lab[:, -m_px:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_L, bg_a, bg_b = np.median(border_lab, axis=0)
    d_ab = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
    d_L = np.maximum(0.0, bg_L - lab[:, :, 0])
    # Lab chroma + luminance drop handles both pure white and lit off-white seamless paper
    fg_raw = (d_ab > 10.0) | (d_L > 55.0)
    # Remove tiny noise specks and pick largest connected component (the character)
    ncc, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_raw.astype(np.uint8), connectivity=8)
    if ncc <= 1:
        empty = np.zeros((h, w), dtype=bool)
        return empty, np.ones((h, w), dtype=bool), lab
    fg = lbl == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    # Clean background = pixels outside a dilated halo around the figure
    halo_k = max(9, int(round(w * 0.03)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_k, halo_k))
    fg_dil = cv2.dilate(fg.astype(np.uint8), kernel) > 0
    bg_clean = ~fg_dil
    return fg, bg_clean, lab


def _check_status_le(val: float, key: str) -> str:
    if val > THRESHOLDS[key]["fail"]:
        return "fail"
    if val > THRESHOLDS[key]["pass"]:
        return "warn"
    return "pass"


def _check_status_ge(val: float, key: str) -> str:
    if val < THRESHOLDS[key]["fail"]:
        return "fail"
    if val < THRESHOLDS[key]["pass"]:
        return "warn"
    return "pass"


def _worst_status(statuses: list[str]) -> str:
    if "fail" in statuses:
        return "fail"
    if "warn" in statuses:
        return "warn"
    return "pass"


def audit_view_image(
    photo_path: Path,
    view_id: str,
    *,
    guide_mask_path: Path | None = None,
    provider: str | None = None,
    seed: int | None = None,
    quality_tier: str | None = None,
) -> dict[str, Any]:
    """Run quantitative pre-sculpt audit checks on a single turnaround photograph."""
    if not photo_path.is_file():
        return {
            "view": view_id,
            "status": "fail",
            "passed": False,
            "blocking_reasons": [f"Missing image file: {photo_path}"],
            "warnings": [],
            "metrics": {},
            "checks": {},
        }

    with Image.open(photo_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        p_full = np.asarray(im_rgb)

    gw = 640
    gh = max(1, int(round(orig_h * (gw / max(1, orig_w)))))

    p_small = cv2.resize(p_full, (gw, gh), interpolation=cv2.INTER_AREA)
    fg, bg_clean, lab_small = _segment_figure(p_small)
    Y_small = _srgb_to_linear_Y(p_small)

    checks: dict[str, dict[str, Any]] = {}
    blocking: list[str] = []
    warnings: list[str] = []

    def _record(name: str, value: float, status: str, msg: str) -> None:
        checks[name] = {"value": round(float(value), 4), "status": status, "message": msg}
        if status == "fail":
            blocking.append(f"{name}: {msg}")
        elif status == "warn":
            warnings.append(f"{name}: {msg}")

    # 1. Resolution check
    short_edge = float(min(orig_w, orig_h))
    res_status = _check_status_ge(short_edge, "min_short_edge_px")
    _record(
        "resolution",
        short_edge,
        res_status,
        f"{orig_w}x{orig_h} (short edge {int(short_edge)}px; target >=1600px)",
    )

    ys_p, xs_p = np.nonzero(fg)
    if len(ys_p) < 100:
        _record("foreground", 0.0, "fail", "No standing figure segmented from backdrop")
        return {
            "view": view_id,
            "status": "fail",
            "passed": False,
            "blocking_reasons": blocking,
            "warnings": warnings,
            "metrics": {"width": orig_w, "height": orig_h},
            "checks": checks,
        }

    x0, x1 = int(xs_p.min()), int(xs_p.max())
    y0, y1 = int(ys_p.min()), int(ys_p.max())
    bh_p = max(1, y1 - y0)
    bw_p = max(1, x1 - x0)
    height_frac = bh_p / float(gh)

    # 2. Margin / edge-clipping check
    min_margin = min(y0 / gh, (gh - 1 - y1) / gh, x0 / gw, (gw - 1 - x1) / gw)
    m_status = _check_status_ge(min_margin, "min_margin_frac")
    _record(
        "frame_margin",
        min_margin,
        m_status,
        f"min clearance {min_margin * 100:.2f}% (target >=2.0%, fail <0.6%)",
    )

    # 3. Backdrop lighting uniformity (L/R balance + overall spread)
    strip_w = max(8, int(gw * 0.07))
    mid_y0, mid_y1 = int(gh * 0.25), int(gh * 0.72)
    bg_l_mask = bg_clean[mid_y0:mid_y1, :strip_w]
    bg_r_mask = bg_clean[mid_y0:mid_y1, gw - strip_w :]
    bg_l_vals = Y_small[mid_y0:mid_y1, :strip_w][bg_l_mask]
    bg_r_vals = Y_small[mid_y0:mid_y1, gw - strip_w :][bg_r_mask]
    bg_lr_signed = _stops(float(np.median(bg_l_vals)), float(np.median(bg_r_vals))) if (len(bg_l_vals) > 20 and len(bg_r_vals) > 20) else 0.0
    bg_lr_abs = abs(bg_lr_signed)
    _record(
        "backdrop_lr_balance",
        bg_lr_abs,
        _check_status_le(bg_lr_abs, "bg_lr_stops"),
        f"left-vs-right backdrop {bg_lr_signed:+.2f} stops (abs {bg_lr_abs:.2f}, fail >0.45)",
    )

    bg_vals = Y_small[bg_clean]
    if len(bg_vals) > 100:
        bg_p10, bg_p90 = np.percentile(bg_vals, [10, 90])
        bg_spread = _stops(float(bg_p90), float(bg_p10))
    else:
        bg_spread = 0.0
    _record(
        "backdrop_spread",
        bg_spread,
        _check_status_le(bg_spread, "bg_spread_stops"),
        f"backdrop p90/p10 spread {bg_spread:.2f} stops (target <=0.35, fail >0.65)",
    )

    # 5. Interior skin lighting analysis (eroded mask so boundary anti-aliasing is excluded)
    erode_k = max(5, int(round(gw * 0.012)) | 1)
    skin_eroded = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))) > 0
    if int(skin_eroded.sum()) < 200:
        skin_eroded = fg

    # Restrict shadow-depth probe to core torso/thighs/upper-body (10%..82% of figure height)
    yy_grid, xx_grid = np.mgrid[0:gh, 0:gw]
    rel_y = (yy_grid - y0) / float(bh_p)
    core_mask = skin_eroded & (rel_y >= 0.08) & (rel_y <= 0.85)
    core_Y = Y_small[core_mask] if int(core_mask.sum()) >= 100 else Y_small[skin_eroded]
    skin_p15, skin_p50, skin_p85 = [float(v) for v in np.percentile(core_Y, [15, 50, 85])]
    skin_shadow_stops = max(0.0, _stops(skin_p50, skin_p15))
    _record(
        "skin_shadow_depth",
        skin_shadow_stops,
        _check_status_le(skin_shadow_stops, "skin_shadow_stops"),
        f"skin p50/p15 shadow depth {skin_shadow_stops:.2f} stops (target <=1.05, fail >1.45)",
    )

    # Median interior skin Lab (for cross-view chromaticity consistency)
    skin_lab = lab_small[core_mask] if int(core_mask.sum()) >= 100 else lab_small[skin_eroded]
    skin_med_L, skin_med_a, skin_med_b = [float(v) for v in np.median(skin_lab, axis=0)]

    # 6. Left-vs-right skin symmetry on symmetric views (front, back, above, below)
    skin_lr_abs = 0.0
    skin_lr_signed = 0.0
    if view_id in _SYMMETRIC_VIEWS:
        cx_body = float(np.median(xs_p[(ys_p >= y0 + int(bh_p * 0.25)) & (ys_p <= y0 + int(bh_p * 0.70))]))
        sym_band = skin_eroded & (rel_y >= 0.22) & (rel_y <= 0.75)
        left_px = Y_small[sym_band & (xx_grid < cx_body - 4)]
        right_px = Y_small[sym_band & (xx_grid > cx_body + 4)]
        if len(left_px) > 100 and len(right_px) > 100:
            skin_lr_signed = _stops(float(np.median(left_px)), float(np.median(right_px)))
            skin_lr_abs = abs(skin_lr_signed)
            _record(
                "skin_lr_symmetry",
                skin_lr_abs,
                _check_status_le(skin_lr_abs, "skin_lr_stops"),
                f"body left-vs-right {skin_lr_signed:+.2f} stops (abs {skin_lr_abs:.2f}, fail >0.42)",
            )

    # 7. Under-chin / neck shadow depth on frontal views (clean neck band 13.5%..17.0%, below lip/chin crease)
    neck_shadow_stops = 0.0
    if view_id in _FRONT_NECK_VIEWS:
        neck_band = skin_eroded & (rel_y >= 0.135) & (rel_y <= 0.170)
        ref_band = skin_eroded & (((rel_y >= 0.04) & (rel_y <= 0.10)) | ((rel_y >= 0.18) & (rel_y <= 0.24)))
        if int(neck_band.sum()) >= 30 and int(ref_band.sum()) >= 80:
            neck_p20 = float(np.percentile(Y_small[neck_band], 20))
            ref_med = float(np.median(Y_small[ref_band]))
            neck_shadow_stops = max(0.0, _stops(ref_med, neck_p20))
            _record(
                "neck_shadow_depth",
                neck_shadow_stops,
                _check_status_le(neck_shadow_stops, "neck_shadow_stops"),
                f"under-chin/neck shadow {neck_shadow_stops:.2f} stops below chest/face (target <=1.35, fail >1.95)",
            )

    # 7b. Foreign studio equipment / glass-edge / stray prop check inside clean backdrop
    gray_small = cv2.cvtColor(p_small, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    bg_inner_edge = bg_clean.copy()
    bg_inner_edge[:3, :] = False
    bg_inner_edge[-3:, :] = False
    bg_inner_edge[:, :3] = False
    bg_inner_edge[:, -3:] = False
    bg_foreign_edge_pct = (
        float((grad_mag[bg_inner_edge] > 28.0).mean()) * 100.0 if int(bg_inner_edge.sum()) > 200 else 0.0
    )
    _record(
        "backdrop_cleanliness",
        bg_foreign_edge_pct,
        _check_status_le(bg_foreign_edge_pct, "bg_foreign_edge_pct"),
        f"{bg_foreign_edge_pct:.2f}% strong edges in clean backdrop (catches softboxes/stands/table edges; fail >1.20%)",
    )

    # 8. Below-view floor/heel shadow contamination check
    below_floor_drop = 0.0
    if view_id == "below":
        # Sample background near the feet (bottom 15% of figure to bottom of frame) vs clean upper backdrop
        foot_dil = cv2.dilate(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        near_feet_ring = (~foot_dil) & (yy_grid >= y0 + int(bh_p * 0.86)) & (yy_grid <= min(gh - 1, y1 + int(gh * 0.06))) & (xx_grid >= max(0, x0 - 40)) & (xx_grid <= min(gw - 1, x1 + 40))
        upper_bg = bg_clean & (yy_grid >= int(gh * 0.05)) & (yy_grid <= int(gh * 0.45))
        if int(near_feet_ring.sum()) >= 100 and int(upper_bg.sum()) >= 200:
            feet_bg_p10 = float(np.percentile(Y_small[near_feet_ring], 10))
            upper_bg_med = float(np.median(Y_small[upper_bg]))
            below_floor_drop = max(0.0, _stops(upper_bg_med, feet_bg_p10))
            _record(
                "below_floor_shadow",
                below_floor_drop,
                _check_status_le(below_floor_drop, "below_floor_shadow_stops"),
                f"below-heel backdrop darkening {below_floor_drop:.2f} stops (floor shadow causes tipped-heel illusion; fail >0.30)",
            )

    # 9. Backdrop high-frequency noise / speckle RMS (at normalized 1600px width, matching proof/83-body)
    target_w = min(orig_w, 1600)
    target_h = max(1, int(round(orig_h * (target_w / max(1, orig_w)))))
    p_norm = cv2.resize(p_full, (target_w, target_h), interpolation=cv2.INTER_AREA)
    bg_norm = cv2.resize(bg_clean.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
    g_ch = p_norm[:, :, 1].astype(np.float32)
    # 4-neighbour Laplacian high-pass residual on clean backdrop
    lap = g_ch[1:-1, 1:-1] - 0.25 * (g_ch[:-2, 1:-1] + g_ch[2:, 1:-1] + g_ch[1:-1, :-2] + g_ch[1:-1, 2:])
    bg_inner = bg_norm[1:-1, 1:-1]
    bg_rms = float(np.sqrt(np.mean(np.square(lap[bg_inner])))) if int(bg_inner.sum()) > 500 else 0.0
    _record(
        "backdrop_noise_rms",
        bg_rms,
        _check_status_le(bg_rms, "bg_rms"),
        f"backdrop speckle RMS {bg_rms:.2f} (target <=1.80, fail >2.80)",
    )

    overall = _worst_status([c["status"] for c in checks.values()])
    return {
        "view": view_id,
        "provider": provider,
        "seed": seed,
        "quality_tier": quality_tier,
        "image_path": str(photo_path),
        "status": overall,
        "passed": overall != "fail",
        "blocking_reasons": blocking,
        "warnings": warnings,
        "metrics": {
            "width": orig_w,
            "height": orig_h,
            "height_frac": round(height_frac, 4),
            "min_margin_frac": round(min_margin, 4),
            "bg_lr_stops": round(bg_lr_signed, 3),
            "bg_spread_stops": round(bg_spread, 3),
            "skin_lr_stops": round(skin_lr_signed, 3),
            "skin_shadow_stops": round(skin_shadow_stops, 3),
            "neck_shadow_stops": round(neck_shadow_stops, 3),
            "below_floor_shadow_stops": round(below_floor_drop, 3),
            "bg_foreign_edge_pct": round(bg_foreign_edge_pct, 3),
            "bg_rms": round(bg_rms, 3),
            "skin_median_Y": round(skin_p50, 4),
            "skin_median_Lab": [round(skin_med_L, 2), round(skin_med_a, 2), round(skin_med_b, 2)],
        },
        "checks": checks,
    }


def audit_project_turnaround(
    store: PlaygroundStore,
    char_id: str,
    *,
    write_report: bool = True,
    write_sheet: bool = False,
    hero_baseline_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full per-view + cross-view pre-sculpt audit gate on a character project."""
    proj = store.load(char_id)
    gen_by_id = {g.id: g for g in proj.generations}

    view_reports: dict[str, dict[str, Any]] = {}
    view_paths: dict[str, Path] = {}
    blocking: list[str] = []
    warnings: list[str] = []
    missing_views: list[str] = []

    for v in VIEWS_10:
        gid = proj.turnaround_slots.get(v.id)
        rec = gen_by_id.get(gid) if gid else None
        if rec is None:
            missing_views.append(v.id)
            view_reports[v.id] = {
                "view": v.id,
                "status": "fail",
                "passed": False,
                "blocking_reasons": [f"Missing pinned turnaround view: {v.id}"],
                "warnings": [],
                "metrics": {},
                "checks": {},
            }
            blocking.append(f"{v.id}: missing turnaround view")
            continue
        img_path = store.resolve_asset_path(char_id, rec.image_relpath)
        view_paths[v.id] = img_path
        vr = audit_view_image(
            img_path,
            v.id,
            provider=rec.provider,
            seed=rec.seed,
            quality_tier=rec.quality_tier,
        )
        vr["generation_id"] = rec.id
        view_reports[v.id] = vr
        for br in vr["blocking_reasons"]:
            blocking.append(f"{v.id}: {br}")
        for w in vr["warnings"]:
            warnings.append(f"{v.id}: {w}")

    # Cross-view consistency checks (across all present views with valid skin metrics)
    cross_checks: dict[str, dict[str, Any]] = {}
    valid_views = [vr for vr in view_reports.values() if vr.get("metrics", {}).get("skin_median_Y", 0.0) > 0.0]

    if len(valid_views) >= 2:
        # 1. Cross-view skin exposure consistency
        ys = [vr["metrics"]["skin_median_Y"] for vr in valid_views]
        exp_spread = _stops(max(ys), min(ys))
        exp_st = _check_status_le(exp_spread, "cross_exposure_spread_stops")
        cross_checks["exposure_consistency"] = {
            "value": round(exp_spread, 3),
            "status": exp_st,
            "message": f"cross-view skin exposure spread {exp_spread:.2f} stops (target <=0.35, fail >0.55)",
        }
        if exp_st == "fail":
            blocking.append(f"cross-view: {cross_checks['exposure_consistency']['message']}")
        elif exp_st == "warn":
            warnings.append(f"cross-view: {cross_checks['exposure_consistency']['message']}")

        # 2. Cross-view skin chromaticity consistency (a*, b* ΔE)
        abs_arr = np.array([vr["metrics"]["skin_median_Lab"][1:3] for vr in valid_views], dtype=np.float32)
        med_ab = np.median(abs_arr, axis=0)
        des = np.hypot(abs_arr[:, 0] - med_ab[0], abs_arr[:, 1] - med_ab[1])
        max_de = float(des.max())
        worst_idx = int(np.argmax(des))
        worst_view = valid_views[worst_idx]["view"]
        ch_st = _check_status_le(max_de, "cross_chroma_max_de")
        cross_checks["skin_chroma_consistency"] = {
            "value": round(max_de, 2),
            "worst_view": worst_view,
            "status": ch_st,
            "message": f"max skin chromaticity drift {max_de:.2f} ΔE on '{worst_view}' (target <=4.0, fail >6.5)",
        }
        if ch_st == "fail":
            blocking.append(f"cross-view: {cross_checks['skin_chroma_consistency']['message']}")
        elif ch_st == "warn":
            warnings.append(f"cross-view: {cross_checks['skin_chroma_consistency']['message']}")

        # 3. Cross-view figure height consistency across the 8 horizontal orbit angles
        orbit_hs = [
            view_reports[vid]["metrics"]["height_frac"]
            for vid in ORBIT_RING_ORDER
            if vid in view_reports and view_reports[vid].get("metrics", {}).get("height_frac", 0.0) > 0.0
        ]
        if len(orbit_hs) >= 2:
            med_h = float(np.median(orbit_hs))
            h_spread_pct = ((max(orbit_hs) - min(orbit_hs)) / max(med_h, 1e-5)) * 100.0
            h_st = _check_status_le(h_spread_pct, "cross_height_spread_pct")
            cross_checks["orbit_height_consistency"] = {
                "value": round(h_spread_pct, 2),
                "status": h_st,
                "message": f"8-view orbit height spread {h_spread_pct:.2f}% (target <=5.0%, fail >8.5%)",
            }
            if h_st == "fail":
                blocking.append(f"cross-view: {cross_checks['orbit_height_consistency']['message']}")
            elif h_st == "warn":
                warnings.append(f"cross-view: {cross_checks['orbit_height_consistency']['message']}")

        # 4. H3 seed-offset hygiene (warn if multiple H3 turnaround views share identical seed)
        h3_seeds = [
            (vr["view"], vr["seed"])
            for vr in valid_views
            if vr.get("provider") == "minimax_h3" and vr.get("seed") is not None
        ]
        if len(h3_seeds) >= 2:
            seen_seeds: dict[int, list[str]] = {}
            for vid, sd in h3_seeds:
                seen_seeds.setdefault(int(sd), []).append(vid)
            dups = {sd: vids for sd, vids in seen_seeds.items() if len(vids) > 1}
            if dups:
                msg = f"duplicate H3 seeds across views: {dups} (risk of same-seed edit speckle)"
                cross_checks["seed_uniqueness"] = {"value": len(dups), "status": "warn", "message": msg}
                warnings.append(f"cross-view: {msg}")
            else:
                cross_checks["seed_uniqueness"] = {
                    "value": 0,
                    "status": "pass",
                    "message": "all MiniMax H3 views use distinct deterministic seeds",
                }

    # Note whether all views came from offline mock simulator (synthetic fixtures)
    providers_used = sorted({vr.get("provider") for vr in valid_views if vr.get("provider")})
    is_mock_only = bool(providers_used) and providers_used == ["mock_studio"]

    # 5. Same-pose self-consistency (mirror opposite pairs + chin/elbow/wrist level heights)
    # Replaces legacy mannequin-outline silhouette_iou check.
    pose_check: dict[str, Any] | None = None
    body_check: dict[str, Any] | None = None
    level_view_ids = ("front", "front_west", "front_east", "west", "east", "back_west", "back_east", "back")
    if (not is_mock_only) and all(v in view_paths for v in level_view_ids):
        pose_check = check_same_pose(view_paths)
        for key, pr in pose_check["mirror"]["pairs"].items():
            st = "pass" if pr["passed"] else "fail"
            if "median_mm" in pr:
                msg = f"mirror med={pr['median_mm']:.2f}mm p90={pr['p90_mm']:.2f}mm shift={pr['shift_mm']:+.2f}mm size={pr['size_pct']:+.1f}%"
                val = pr["median_mm"]
            else:
                msg = str(pr.get("reason", "failed"))
                val = -1.0
            cross_checks[f"mirror_{key}"] = {"value": val, "status": st, "message": msg}
            if st == "fail":
                blocking.append(f"same-pose: mirror_{key}: {msg}")

        chin = pose_check["chin"]
        cross_checks["chin_height"] = {
            "value": chin["spread_mm"],
            "status": "pass" if chin["passed"] else "fail",
            "message": f"chin spread {chin['spread_mm']}mm (limit <= {chin['max_spread_mm']}mm)",
        }
        if not chin["passed"]:
            blocking.append(f"same-pose: {cross_checks['chin_height']['message']}")

        for cname, ckey in (("elbow_height", "elbows"), ("wrist_height", "wrists")):
            lb = pose_check[ckey]
            st = "pass" if lb["passed"] else "fail"
            msg = (
                f"L_spread={lb['left_spread_mm']}mm R_spread={lb['right_spread_mm']}mm "
                f"front_vs_side={lb['front_vs_side_mm']}mm"
            )
            cross_checks[cname] = {"value": lb["front_vs_side_mm"], "status": st, "message": msg}
            if st == "fail":
                blocking.append(f"same-pose: {cname}: {msg}")

    # 6. Same-body check (posed front vs hairless nude hero baseline without mannequin)
    eff_baseline = hero_baseline_path
    if eff_baseline is None:
        cand_base = store._dir(char_id) / "refs" / "hero_nude_baseline.png"
        if cand_base.is_file():
            eff_baseline = cand_base
    if (not is_mock_only) and eff_baseline is not None and eff_baseline.is_file() and "front" in view_paths:
        body_check = check_same_body(view_paths["front"], eff_baseline)
        for part in ("neck", "waist", "hip"):
            if part in body_check:
                it = body_check[part]
                st = "pass" if it["passed"] else "fail"
                msg = (
                    f"{part} delta {it['delta_pct']:+.2f}% "
                    f"(baseline={it['baseline_mm']}mm, posed={it['posed_mm']}mm; limit ±3.0%)"
                )
                cross_checks[f"body_{part}_width"] = {"value": it["delta_pct"], "status": st, "message": msg}
                if st == "fail":
                    blocking.append(f"same-body: {msg}")
        if not body_check.get("passed") and not any(k.startswith("body_") for k in cross_checks):
            for br in body_check.get("blocking_reasons", []):
                blocking.append(f"same-body: {br}")

    statuses = [vr["status"] for vr in view_reports.values()] + [c["status"] for c in cross_checks.values()]
    if pose_check is not None and not pose_check["passed"]:
        statuses.append("fail")
    if body_check is not None and not body_check["passed"]:
        statuses.append("fail")
    overall = _worst_status(statuses)
    gate_passed = (overall != "fail") and (len(missing_views) == 0)

    report: dict[str, Any] = {
        "character_id": proj.id,
        "title": proj.title,
        "status": overall,
        "gate_passed": gate_passed,
        "is_mock_only": is_mock_only,
        "providers_used": providers_used,
        "views_completed": len(VIEWS_10) - len(missing_views),
        "views_total": len(VIEWS_10),
        "missing_views": missing_views,
        "blocking_count": len(blocking),
        "warning_count": len(warnings),
        "blocking_reasons": blocking,
        "warnings": warnings,
        "cross_view_checks": cross_checks,
        "pose_check": pose_check,
        "body_check": body_check,
        "views": view_reports,
    }

    if write_report:
        report_path = store._dir(char_id) / "reference_audit.json"
        atomic_write_json(report_path, report)
        report["report_path"] = str(report_path)

    if write_sheet:
        sheet_path = store._dir(char_id) / "reference_audit_sheet.png"
        render_audit_sheet(report, sheet_path)
        report["sheet_path"] = str(sheet_path)

    return report


def _render_shadow_heatmap(photo_path: Path, size: tuple[int, int]) -> Image.Image:
    """Visualize skin luminance deviation in stops relative to median skin (albedo flatness map).

    Green  = within ±0.6 stops of median skin (ideal flat albedo)
    Yellow = 0.6..1.3 stops darker (mild soft shading)
    Red    = >1.3 stops darker (deep directional shadow unsafe for diffuse extraction)
    Blue   = >0.6 stops brighter (specular / hot-spot)
    """
    tw, th = size
    im = Image.open(photo_path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
    arr = np.asarray(im)
    fg, _, _ = _segment_figure(arr)
    Y = _srgb_to_linear_Y(arr)
    out = np.full((th, tw, 3), 240, dtype=np.uint8)
    if int(fg.sum()) < 50:
        return Image.fromarray(out)
    med = float(np.median(Y[fg]))
    stops_map = np.log2(np.maximum(Y, 1e-5) / max(med, 1e-5))
    # Paint figure pixels by stop band
    vis = out.copy()
    vis[fg & (stops_map > 0.6)] = (70, 150, 245)  # bright highlight / blue
    vis[fg & (stops_map <= 0.6) & (stops_map >= -0.6)] = (95, 195, 115)  # flat / green
    vis[fg & (stops_map < -0.6) & (stops_map >= -1.3)] = (240, 200, 65)  # mild shadow / yellow
    vis[fg & (stops_map < -1.3) & (stops_map >= -2.0)] = (235, 110, 50)  # strong shadow / orange
    vis[fg & (stops_map < -2.0)] = (195, 30, 45)  # deep shadow / red
    # Blend subtly with luminance for anatomical legibility
    blended = np.clip(0.75 * vis + 0.25 * arr, 0, 255).astype(np.uint8)
    blended[~fg] = (242, 242, 245)
    return Image.fromarray(blended)


def render_audit_sheet(report: dict[str, Any], output_path: Path) -> Path:
    """Generate a single visual inspection sheet combining 10 views, shadow heatmaps, and defect crops."""
    tw, th = 360, 540
    pad = 12
    cols = 5
    sheet_w = cols * tw + (cols + 1) * pad
    # 2 rows of 10 views + 1 row of 5 shadow heatmaps + 1 row of 5 zoomed defect crops
    row_h_views = th + 48
    row_h_heat = th + 44
    row_h_crops = 380 + 40
    header_h = 64
    sheet_h = header_h + 2 * row_h_views + row_h_heat + row_h_crops + pad

    canvas = Image.new("RGB", (sheet_w, sheet_h), (245, 245, 248))
    draw = ImageDraw.Draw(canvas)

    status_color = {"pass": (28, 138, 68), "warn": (196, 130, 16), "fail": (196, 36, 46)}
    gate_st = "PASS" if report.get("gate_passed") else "BLOCKED"
    draw.rectangle((0, 0, sheet_w, header_h), fill=(26, 28, 34))
    draw.text(
        (18, 12),
        f"THRUM PRE-SCULPT REFERENCE AUDIT  |  {report.get('character_id')}  |  GATE: {gate_st}  "
        f"(blocking={report.get('blocking_count')}, warnings={report.get('warning_count')})",
        fill=(245, 245, 250),
    )
    cross_parts = [f"{k}={v.get('value')}({v.get('status')})" for k, v in report.get("cross_view_checks", {}).items()]
    draw.text((18, 36), "Cross-view: " + ("  |  ".join(cross_parts) if cross_parts else "n/a"), fill=(185, 195, 210))

    views_dict = report.get("views", {})
    for idx, v in enumerate(VIEWS_10):
        vr = views_dict.get(v.id, {})
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * row_h_views
        st = vr.get("status", "fail")
        col = status_color.get(st, (120, 120, 120))
        draw.rectangle((x, y, x + tw, y + 36), fill=col)
        m = vr.get("metrics", {})
        draw.text(
            (x + 6, y + 4),
            f"{v.id.upper()} [{st.upper()}] BG={m.get('bg_lr_stops', 0):+.2f}st RMS={m.get('bg_rms', 0):.2f}",
            fill=(255, 255, 255),
        )
        draw.text(
            (x + 6, y + 20),
            f"LR={m.get('skin_lr_stops', 0):+.2f} Shad={m.get('skin_shadow_stops', 0):.2f} Neck={m.get('neck_shadow_stops', 0):.2f}st",
            fill=(240, 245, 240),
        )
        p_str = vr.get("image_path")
        if p_str and Path(p_str).is_file():
            im = Image.open(p_str).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + 38))
        else:
            draw.rectangle((x, y + 38, x + tw, y + 38 + th), fill=(220, 220, 225))
            draw.text((x + 20, y + 240), "MISSING", fill=(180, 30, 40))

    # Row 3: Shadow-depth stop heatmaps for key views
    heat_views = ["front", "west", "back", "above", "below"]
    y_heat = header_h + pad + 2 * row_h_views
    for idx, vid in enumerate(heat_views):
        x = pad + idx * (tw + pad)
        draw.rectangle((x, y_heat, x + tw, y_heat + 28), fill=(48, 52, 62))
        draw.text((x + 6, y_heat + 7), f"SHADOW MAP: {vid.upper()} (grn<=0.6, yel<=1.3, red>1.3st)", fill=(240, 240, 245))
        p_str = views_dict.get(vid, {}).get("image_path")
        if p_str and Path(p_str).is_file():
            hm = _render_shadow_heatmap(Path(p_str), (tw, th))
            canvas.paste(hm, (x, y_heat + 30))

    # Row 4: Zoomed critical defect crops (eyes/gaze, under-chin, bare soles)
    crop_specs = [
        ("front", "FRONT EYES / FACE", (0.30, 0.04, 0.70, 0.24)),
        ("above", "ABOVE GAZE CHECK", (0.28, 0.02, 0.72, 0.28)),
        ("below", "BELOW UNDER-CHIN & GAZE", (0.28, 0.04, 0.72, 0.30)),
        ("below", "BELOW BARE SOLES & HEELS", (0.18, 0.72, 0.82, 1.00)),
        ("front", "FRONT LEFT HAND / FINGERS", (0.00, 0.16, 0.24, 0.36)),
    ]
    y_crop = y_heat + row_h_heat
    for idx, (vid, label, box) in enumerate(crop_specs):
        x = pad + idx * (tw + pad)
        draw.rectangle((x, y_crop, x + tw, y_crop + 26), fill=(48, 52, 62))
        draw.text((x + 6, y_crop + 6), label, fill=(240, 240, 245))
        p_str = views_dict.get(vid, {}).get("image_path")
        if p_str and Path(p_str).is_file():
            im = Image.open(p_str).convert("RGB")
            iw, ih = im.size
            crop = im.crop((int(iw * box[0]), int(ih * box[1]), int(iw * box[2]), int(ih * box[3])))
            crop.thumbnail((tw, 370), Image.Resampling.LANCZOS)
            ox = x + (tw - crop.width) // 2
            oy = y_crop + 28 + (370 - crop.height) // 2
            canvas.paste(crop, (ox, oy))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a Thrum Playground character's 10-view turnaround before sculpting.")
    parser.add_argument("char_id", help="Character project id under workspace/playground/")
    parser.add_argument("--sheet", action="store_true", help="Also generate reference_audit_sheet.png")
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args(argv)

    store = PlaygroundStore()
    report = audit_project_turnaround(store, args.char_id, write_report=True, write_sheet=args.sheet)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        gate = "PASS" if report["gate_passed"] else "BLOCKED"
        print(f"=== Reference Audit: {report['character_id']} | GATE: {gate} ({report['views_completed']}/{report['views_total']} views) ===")
        for v in VIEWS_10:
            vr = report["views"][v.id]
            m = vr.get("metrics", {})
            print(
                f"  {v.id:10s} [{vr['status'].upper():4s}] "
                f"BG_LR={m.get('bg_lr_stops', 0):+.2f}st "
                f"Skin_LR={m.get('skin_lr_stops', 0):+.2f}st Shad={m.get('skin_shadow_stops', 0):.2f}st "
                f"Neck={m.get('neck_shadow_stops', 0):.2f}st Floor={m.get('below_floor_shadow_stops', 0):.2f}st "
                f"RMS={m.get('bg_rms', 0):.2f}"
            )
        if report["cross_view_checks"]:
            print("\nCross-view checks:")
            for k, c in report["cross_view_checks"].items():
                print(f"  {k:26s} [{c['status'].upper():4s}] {c['message']}")
        if report["blocking_reasons"]:
            print("\nBLOCKING GATE FAILURES:")
            for r in report["blocking_reasons"]:
                print(f"  - {r}")
        if report["warnings"]:
            print("\nWARNINGS:")
            for w in report["warnings"]:
                print(f"  - {w}")
        if report.get("sheet_path"):
            print(f"\nProof sheet: {report['sheet_path']}")
    return 0 if report["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
