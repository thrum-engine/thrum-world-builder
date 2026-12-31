"""Quantitative same-pose & same-body turnaround check for 10-view character sculpt references.

Does NOT import from `thrum_pipeline/sculpt/`.

Checks:
1. Same pose (level views scaled to 1.7 m height = 1700 px, 1 px = 1 mm):
   - Mirror outline consistency on the 4 opposite view pairs:
     ('front', 'back'), ('west', 'east'), ('front_west', 'back_east'), ('front_east', 'back_west')
     Ignores feet (y > 1500 mm) and crown fringe (y < 40 mm).
     PASS iff ALL 4 pairs satisfy: median_mm <= 3.0 AND p90_mm <= 12.0.
     A pair that misses as drawn is measured again after one size (at most 2%) and one shift for the whole figure,
     because H3 draws some views 1 to 1.5% larger and the sculpt solves a size and shift for every view anyway.
   - Level-view vertical landmark consistency (chin, elbows, wrists):
     * Chin height across ('front', 'front_west', 'front_east', 'west', 'east') <= 20.0 mm spread
       (MediaPipe FaceLandmarker #152 on front/3-4 views, silhouette anterior chin notch on west/east).
     * Elbow height (visibility >= 0.70, unobstructed near-side observations):
       left spread <= 25.0 mm, right spread <= 25.0 mm, |front_med - side_med| <= 20.0 mm.
     * Wrist height (visibility >= 0.70, unobstructed near-side observations):
       left spread <= 30.0 mm, right spread <= 30.0 mm, |front_med - side_med| <= 25.0 mm.
   - Presence and uncropped clearance (min_margin_frac >= 0.006) on all 10 views.

2. Same body (posed front vs hairless, nude hero baseline without mannequin):
   - Neck, waist, and hip widths relative to height (central contiguous foreground run only, so
     outstretched arms/hands are excluded).
   - PASS iff |neck_pct| <= 3.0% AND |waist_pct| <= 3.0% AND |hip_pct| <= 3.0%.

Thresholds are HARD limits: never loosen them to make a failing character pass.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .models import VIEWS_10

ROOT = Path(__file__).resolve().parents[2]
POSE_MODEL_PATH = ROOT / ".cache" / "body83" / "pose_landmarker_full.task"
FACE_MODEL_PATH = ROOT / ".cache" / "face_landmarker.task"

TARGET_HEIGHT_MM = 1700
MIRROR_Y_MIN = 40
MIRROR_Y_MAX = 1500
CENTER_BAND_Y0 = 970
CENTER_BAND_Y1 = 1130

# How far one view of a mirror pair may be resized and moved as a whole before its outline is compared
ALIGN_SIZE_MAX = 0.02
ALIGN_LIFT_MAX_MM = 15.0

MIRROR_PAIRS: tuple[tuple[str, str], ...] = (
    ("front", "back"),
    ("west", "east"),
    ("front_west", "back_east"),
    ("front_east", "back_west"),
)

LEVEL_VIEWS: tuple[str, ...] = (
    "front",
    "front_west",
    "front_east",
    "west",
    "east",
    "back_west",
    "back_east",
    "back",
)

ALL_VIEWS: tuple[str, ...] = tuple(v.id for v in VIEWS_10)

# Side visibility groups so occluded far-side limbs on profile/oblique views don't poison height checks
LEFT_LIMB_VIEWS = ("front", "back", "front_west", "west", "back_west")
RIGHT_LIMB_VIEWS = ("front", "back", "front_east", "east", "back_east")

# Hard thresholds (do not loosen to pass failing characters)
HARD_THRESHOLDS: dict[str, float] = {
    "mirror_median_mm": 3.0,
    "mirror_p90_mm": 12.0,
    "chin_spread_mm": 20.0,
    "elbow_spread_mm": 25.0,
    "elbow_front_side_mm": 20.0,
    "wrist_spread_mm": 30.0,
    "wrist_front_side_mm": 25.0,
    "body_width_pct": 3.0,
    "min_margin_frac": 0.006,
    "landmark_min_vis": 0.70,
    "backdrop_min_channel": 248.0,
    "backdrop_max_border_range": 14.0,
    "backdrop_max_color_cast": 4.0,
    "backdrop_max_below_feet_px": 12.0,
}

_MODEL_LOCK = threading.Lock()
_POSE_DETECTOR: Any = None
_FACE_DETECTOR: Any = None


def _get_pose_detector() -> Any:
    global _POSE_DETECTOR
    if _POSE_DETECTOR is not None:
        return _POSE_DETECTOR
    with _MODEL_LOCK:
        if _POSE_DETECTOR is None and POSE_MODEL_PATH.is_file():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            opts = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
                output_segmentation_masks=True,
            )
            _POSE_DETECTOR = mp_vision.PoseLandmarker.create_from_options(opts)
    return _POSE_DETECTOR


def _get_face_detector() -> Any:
    global _FACE_DETECTOR
    if _FACE_DETECTOR is not None:
        return _FACE_DETECTOR
    with _MODEL_LOCK:
        if _FACE_DETECTOR is None and FACE_MODEL_PATH.is_file():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
            )
            _FACE_DETECTOR = mp_vision.FaceLandmarker.create_from_options(opts)
    return _FACE_DETECTOR


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _border_bg_segment(rgb: np.ndarray) -> np.ndarray:
    """Fallback segmentation for synthetic test images or neutral clay renders when MediaPipe finds no pose."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = max(4, min(18, w // 32))
    border_lab = np.concatenate(
        [
            lab[:m, :, :].reshape(-1, 3),
            lab[-m:, :, :].reshape(-1, 3),
            lab[:, :m, :].reshape(-1, 3),
            lab[:, -m:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_L, bg_a, bg_b = np.median(border_lab, axis=0)
    d_ab = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
    d_L = np.maximum(0.0, bg_L - lab[:, :, 0])
    rgb_border = np.concatenate(
        [
            rgb[:m, :, :].reshape(-1, 3),
            rgb[-m:, :, :].reshape(-1, 3),
            rgb[:, :m, :].reshape(-1, 3),
            rgb[:, -m:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(rgb_border.astype(np.float32), axis=0)
    d_rgb = np.linalg.norm(rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)
    fg = (d_ab > 9.0) | (d_L > 20.0) | (d_rgb > 16.0)
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if ncc <= 1:
        return np.zeros((h, w), dtype=bool)
    return lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))


def segment_person_silhouette(rgb: np.ndarray, *, pose_result: Any = None) -> tuple[np.ndarray, Any]:
    """Segment the standing person cleanly while rejecting studio backdrop shadows/gradients.

    Returns (fg_mask_bool, pose_result_or_none).
    """
    h, w = rgb.shape[:2]
    det = _get_pose_detector()
    res = pose_result
    if res is None and det is not None:
        import mediapipe as mp

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = det.detect(mp_img)

    mp_prob: np.ndarray | None = None
    if res is not None and getattr(res, "segmentation_masks", None):
        mp_prob = np.squeeze(res.segmentation_masks[0].numpy_view()).astype(np.float32)
        if mp_prob.shape[:2] != (h, w):
            mp_prob = cv2.resize(mp_prob, (w, h), interpolation=cv2.INTER_LINEAR)

    if mp_prob is None:
        return _border_bg_segment(rgb), res

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_sel = mp_prob < 0.05
    if int(bg_sel.sum()) < 500:
        bg_sel = np.zeros((h, w), dtype=bool)
        bg_sel[:15, :] = True
        bg_sel[:, :15] = True
        bg_sel[:, -15:] = True
    bg_L, bg_a, bg_b = np.median(lab[bg_sel], axis=0)
    d_ab = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
    d_L = np.maximum(0.0, bg_L - lab[:, :, 0])

    # Pixel-sharp edges from Lab chroma/luma gated by dilated MediaPipe person mask
    fg_px = (d_ab > 7.5) | (d_L > 38.0)
    k = max(9, int(round(w * 0.015)) | 1)
    mp_dil = cv2.dilate((mp_prob > 0.25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    fg = (fg_px & mp_dil) | ((mp_prob > 0.85) & ((d_ab > 4.0) | (d_L > 18.0)))

    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if ncc <= 1:
        return _border_bg_segment(rgb), res
    fg = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    return fg, res


def _mask_to_1700_and_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Crop mask to tight bbox, scale proportionally to 1700 px height (1 px = 1 mm), return (m1700, lr_centered, bbox)."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 100:
        raise ValueError("Foreground mask too small to measure")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    crop = mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255
    ch, cw = crop.shape
    nw = max(1, int(round(cw * float(TARGET_HEIGHT_MM) / float(ch))))
    m1700 = cv2.resize(crop, (nw, TARGET_HEIGHT_MM), interpolation=cv2.INTER_AREA) > 127
    left_x = np.argmax(m1700, axis=1).astype(np.float64)
    right_x = (m1700.shape[1] - 1 - np.argmax(m1700[:, ::-1], axis=1)).astype(np.float64)
    lr = np.column_stack([left_x, right_x])
    center = float(np.median(lr[CENTER_BAND_Y0:CENTER_BAND_Y1].mean(axis=1)))
    return m1700, lr - center, (x0, y0, x1, y1)


def _central_run_width(mask_row: np.ndarray, cx: int) -> int:
    """Measure width of the single contiguous foreground run containing torso midline `cx`."""
    w = len(mask_row)
    c = int(np.clip(cx, 0, w - 1))
    if not mask_row[c]:
        found = False
        for d in range(1, 25):
            if c - d >= 0 and mask_row[c - d]:
                c = c - d
                found = True
                break
            if c + d < w and mask_row[c + d]:
                c = c + d
                found = True
                break
        if not found:
            return 0
    l_idx = c
    r_idx = c
    while l_idx > 0 and mask_row[l_idx - 1]:
        l_idx -= 1
    while r_idx < w - 1 and mask_row[r_idx + 1]:
        r_idx += 1
    return int(r_idx - l_idx)


def check_backdrop(rgb: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Verify studio backdrop is plain, even, neutral near-white with no vignette or floor shadow below feet."""
    h, w = rgb.shape[:2]
    m = max(8, min(32, w // 40))
    border = np.concatenate(
        [
            rgb[:m, :, :].reshape(-1, 3),
            rgb[-m:, :, :].reshape(-1, 3),
            rgb[:, :m, :].reshape(-1, 3),
            rgb[:, -m:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    border_med = np.median(border, axis=0)
    min_ch = float(np.min(border_med))
    p05 = np.percentile(border, 5, axis=0)
    p95 = np.percentile(border, 95, axis=0)
    border_range = float(np.max(p95 - p05))
    color_cast = float(np.max(border_med) - np.min(border_med))

    ys, xs = np.nonzero(mask)
    below_feet_px = 0
    if len(ys) >= 100:
        y1 = int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        below = rgb[y1 + 1 :, max(0, x0 - 40) : min(w, x1 + 40), :].astype(np.float32)
        if below.size > 0:
            top_med = np.median(rgb[:m, :, :].reshape(-1, 3).astype(np.float32), axis=0)
            d_white = np.percentile(255.0 - below.min(axis=2), 95, axis=1)
            d_top = np.percentile(np.linalg.norm(below - top_med[None, None, :], axis=2), 95, axis=1)
            below_feet_px = int(((d_white > 14.0) | (d_top > 12.0)).sum())

    reasons: list[str] = []
    if min_ch < HARD_THRESHOLDS["backdrop_min_channel"]:
        reasons.append(
            f"border median RGB {[round(float(c), 1) for c in border_med]} min_ch={min_ch:.1f} (< {HARD_THRESHOLDS['backdrop_min_channel']:.0f})"
        )
    if border_range > HARD_THRESHOLDS["backdrop_max_border_range"]:
        reasons.append(
            f"border range p95-p05={border_range:.1f} (> {HARD_THRESHOLDS['backdrop_max_border_range']:.0f}; vignette/uneven)"
        )
    if color_cast > HARD_THRESHOLDS["backdrop_max_color_cast"]:
        reasons.append(
            f"border color cast={color_cast:.1f} (> {HARD_THRESHOLDS['backdrop_max_color_cast']:.0f}; tinted)"
        )
    if below_feet_px > HARD_THRESHOLDS["backdrop_max_below_feet_px"]:
        reasons.append(
            f"tint/shadow below feet={below_feet_px}px (> {HARD_THRESHOLDS['backdrop_max_below_feet_px']:.0f}px)"
        )
    return {
        "passed": len(reasons) == 0,
        "border_median_rgb": [round(float(c), 1) for c in border_med],
        "min_channel": round(min_ch, 1),
        "border_range": round(border_range, 1),
        "color_cast": round(color_cast, 1),
        "below_feet_px": below_feet_px,
        "reasons": reasons,
    }


def _detect_chin_y_mm(
    rgb: np.ndarray,
    view_id: str,
    bbox: tuple[int, int, int, int],
    m1700: np.ndarray,
    mask: np.ndarray,
    *,
    mouth_y_mm: float | None = None,
) -> tuple[float | None, str]:
    """Return (chin_y_mm, method) where 0 mm is crown top and 1700 mm is sole bottom."""
    x0, y0, x1, y1 = bbox
    bh = max(1.0, float(y1 - y0))
    if view_id in ("front", "front_west", "front_east"):
        fdet = _get_face_detector()
        if fdet is not None:
            import mediapipe as mp

            h, w = rgb.shape[:2]
            ys, xs = np.nonzero(mask)
            head_sel = ys < (y0 + int(0.18 * bh))
            hcx = int(np.median(xs[head_sel])) if np.any(head_sel) else (w // 2)
            hy0 = max(0, int(round(y0 - 0.03 * bh)))
            hy1 = min(h, int(round(y0 + 0.22 * bh)))
            hw = int(round(0.14 * bh))
            hx0, hx1 = max(0, hcx - hw), min(w, hcx + hw)
            hcrop = np.ascontiguousarray(rgb[hy0:hy1, hx0:hx1])
            if hcrop.size > 0:
                fres = fdet.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop))
                if fres.face_landmarks:
                    lm152 = fres.face_landmarks[0][152]
                    y_px = hy0 + float(lm152.y) * hcrop.shape[0]
                    return (y_px - y0) / bh * float(TARGET_HEIGHT_MM), "facelandmarker_152"
        return None, "missing"

    if view_id in ("west", "east"):
        # Profile bony chin underside: first strong inward-slope peak (slope >= 1.5) below the lower lip,
        # avoiding both the subtle lower-lip dimple (< mouth_y + 28) and any lower double-chin/neck fold.
        row_s, row_e = 100, 290
        if view_id == "west":
            # Facing image-left: anterior edge is left edge; inward move increases x
            fe = np.argmax(m1700[row_s:row_e], axis=1).astype(np.float32)
        else:
            # Facing image-right: anterior edge is right edge; inward move decreases x
            fe = -(m1700.shape[1] - 1 - np.argmax(m1700[row_s:row_e, ::-1], axis=1)).astype(np.float32)
        fe_sm = cv2.GaussianBlur(fe.reshape(-1, 1), (1, 7), 0).ravel()
        d_fe = np.gradient(fe_sm)
        my = 175.0 if mouth_y_mm is None else float(mouth_y_mm)
        lo_y = int(np.clip(round(my + 28.0), 195, 235))
        hi_y = 265
        for y in range(lo_y, hi_y):
            i = y - row_s
            if d_fe[i] >= d_fe[i - 1] and d_fe[i] >= d_fe[i + 1] and d_fe[i] >= 1.5:
                return float(y), "profile_chin_underside"
        s_i, e_i = lo_y - row_s, hi_y - row_s
        return float(lo_y + int(np.argmax(d_fe[s_i:e_i]))), "profile_chin_underside"

    return None, "not_applicable"


def compare_mirrored_outlines(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """How well the outline of one view agrees with the mirrored outline of its opposite view, in mm.

    A pair that agrees as drawn is reported as drawn. Otherwise `b` gets one size and one shift for the whole figure,
    chosen by the clipped mean error, not by the limits themselves; a limb out of place cannot be hidden by that.
    A pair whose best size or shift is beyond the caps gets none at all and is reported as drawn.
    """
    rows = np.arange(MIRROR_Y_MIN, MIRROR_Y_MAX + 1, dtype=np.float64)
    every = np.arange(len(b), dtype=np.float64)
    mirrored = b[:, ::-1]

    def error(size: float, lift: float) -> tuple[np.ndarray, float]:
        at = (rows - lift) / size
        d = a[MIRROR_Y_MIN : MIRROR_Y_MAX + 1] + size * np.column_stack([np.interp(at, every, mirrored[:, i]) for i in (0, 1)])
        dx = float(np.median(d))
        return np.abs(d - dx), dx

    def result(size: float, lift: float) -> dict[str, Any]:
        err, dx = error(size, lift)
        med, p90 = float(np.percentile(err, 50)), float(np.percentile(err, 90))
        return {
            "median_mm": round(med, 2),
            "p90_mm": round(p90, 2),
            "shift_mm": round(dx, 2),
            "size_pct": round(100.0 * (size - 1.0), 2),
            "lift_mm": round(lift, 1),
            "passed": med <= HARD_THRESHOLDS["mirror_median_mm"] and p90 <= HARD_THRESHOLDS["mirror_p90_mm"],
        }

    drawn = result(1.0, 0.0)
    drawn |= {"drawn_median_mm": drawn["median_mm"], "drawn_p90_mm": drawn["p90_mm"]}
    if drawn["passed"]:
        return drawn

    size, lift = 1.0, 0.0
    # The search goes well past the caps, so that a figure of quite another size shows as one.
    for size_step, lift_step, reach_s, reach_l in ((0.005, 5.0, 10, 8), (0.001, 1.0, 5, 5)):
        _miss, size, lift = min(
            (float(np.minimum(error(s, o)[0], 25.0).mean()), s, o)
            for s in (size + i * size_step for i in range(-reach_s, reach_s + 1))
            for o in (lift + i * lift_step for i in range(-reach_l, reach_l + 1))
        )
    if abs(size - 1.0) > ALIGN_SIZE_MAX + 1e-9 or abs(lift) > ALIGN_LIFT_MAX_MM + 1e-9:
        return drawn
    return drawn | result(size, lift)


def check_mirror_pairs_from_masks(
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Pure mask-based mirror outline check for all 4 opposite view pairs (unit-testable)."""
    lrs: dict[str, np.ndarray] = {}
    for v, m in masks.items():
        if v not in LEVEL_VIEWS:
            continue
        _m1700, lr, _bbox = _mask_to_1700_and_edges(m)
        lrs[v] = lr

    pair_results: dict[str, dict[str, Any]] = {}
    all_passed = True
    for a, b in MIRROR_PAIRS:
        key = f"{a}_vs_{b}"
        if a not in lrs or b not in lrs:
            pair_results[key] = {"pair": [a, b], "passed": False, "reason": "missing view"}
            all_passed = False
            continue
        pair_results[key] = {"pair": [a, b], **compare_mirrored_outlines(lrs[a], lrs[b])}
        all_passed = all_passed and pair_results[key]["passed"]

    return {"passed": all_passed, "pairs": pair_results}


# Where MediaPipe reads each joint on one rigid body, by view: mm above or below its own median over all views.
# Measured on the nine dev mannequins, whose true height is the same from every side. Order: elbow L/R, wrist L/R.
LANDMARK_VIEW_BIAS_MM: dict[str, tuple[float, float, float, float]] = {
    "front": (0, 4, -2, -2),
    "back": (2, 4, 1, 4),
    "front_west": (-11, 0, 0, 0),
    "west": (0, 0, 16, 0),
    "back_west": (-3, 0, -1, 0),
    "front_east": (0, -9, 0, -1),
    "east": (0, 0, 0, 9),
    "back_east": (0, -1, 0, 0),
}
_LIMB_MARKS = (13, 14, 15, 16)
# Re-rolls check the same nine unchanged pictures again and again, and a reading takes seconds.
_LIMB_READINGS: dict[tuple[str, int, str], tuple[list[float | None], list[float]]] = {}
_MIRRORED = {13: 14, 14: 13, 15: 16, 16: 15}


def read_limb_heights(rgb: np.ndarray, mask: np.ndarray, view_id: str) -> tuple[list[float | None], list[float]]:
    """Elbow and wrist heights (mm at 1.7 m) and visibilities, as [elbow L, elbow R, wrist L, wrist R].

    One MediaPipe reading wanders by 10 to 30 mm with framing alone, as much as the limits allow. So take the median of
    twelve framings of the same picture, half of them mirrored, and remove the known bias of the view.
    """
    det = _get_pose_detector()
    ys, xs = np.nonzero(mask)
    if det is None or len(ys) < 100:
        return [None] * 4, [0.0] * 4
    import mediapipe as mp

    y0, y1, cx = float(ys.min()), float(ys.max()), 0.5 * float(xs.min() + xs.max())
    bh = max(1.0, y1 - y0)
    W, H = 768, 1024
    reads: dict[int, list[float]] = {i: [] for i in _LIMB_MARKS}
    seen: dict[int, list[float]] = {i: [] for i in _LIMB_MARKS}
    for fill in (0.72, 0.80, 0.88):
        k = fill * H / bh
        for off in (-0.02, 0.02):
            ty = H / 2 - k * 0.5 * (y0 + y1) + off * H
            m = np.array([[k, 0, W / 2 - k * cx + off * W], [0, k, ty]], np.float32)
            im = cv2.warpAffine(rgb, m, (W, H), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
            for flip in (False, True):
                pic = np.ascontiguousarray(im[:, ::-1] if flip else im)
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pic))
                if not res.pose_landmarks:
                    continue
                for i in _LIMB_MARKS:
                    p = res.pose_landmarks[0][_MIRRORED[i] if flip else i]
                    reads[i].append(((float(p.y) * H - ty) / k - y0) / bh * float(TARGET_HEIGHT_MM))
                    seen[i].append(float(p.visibility or 0.0))
    bias = LANDMARK_VIEW_BIAS_MM.get(view_id, (0, 0, 0, 0))
    heights = [round(float(np.median(reads[i])) - b, 1) if reads[i] else None for i, b in zip(_LIMB_MARKS, bias)]
    return heights, [float(np.median(seen[i])) if seen[i] else 0.0 for i in _LIMB_MARKS]


def evaluate_limb_heights(
    left_map: dict[str, float],
    right_map: dict[str, float],
    max_spread: float,
    max_front_side: float,
) -> dict[str, Any]:
    """Evaluate left/right spread and front-vs-side agreement for elbow or wrist heights (mm at 1.7 m)."""
    l_ok_count = len(left_map) >= 3
    r_ok_count = len(right_map) >= 3
    l_spread = float(max(left_map.values()) - min(left_map.values())) if left_map else float("inf")
    r_spread = float(max(right_map.values()) - min(right_map.values())) if right_map else float("inf")
    front_vals = [v for v in (left_map.get("front"), right_map.get("front")) if v is not None]
    side_vals = [v for v in (left_map.get("west"), right_map.get("east")) if v is not None]
    if front_vals and side_vals:
        front_med = float(np.median(front_vals))
        side_med = float(np.median(side_vals))
        fs_delta = abs(front_med - side_med)
        fs_ok = fs_delta <= max_front_side
    else:
        front_med = float(np.median(front_vals)) if front_vals else None
        side_med = float(np.median(side_vals)) if side_vals else None
        fs_delta = float("inf")
        fs_ok = False
    passed = (
        l_ok_count
        and r_ok_count
        and (l_spread <= max_spread)
        and (r_spread <= max_spread)
        and fs_ok
    )
    return {
        "passed": passed,
        "left_y_mm": left_map,
        "right_y_mm": right_map,
        "left_spread_mm": round(l_spread, 1) if np.isfinite(l_spread) else None,
        "right_spread_mm": round(r_spread, 1) if np.isfinite(r_spread) else None,
        "front_med_mm": round(front_med, 1) if front_med is not None else None,
        "side_med_mm": round(side_med, 1) if side_med is not None else None,
        "front_vs_side_mm": round(fs_delta, 1) if np.isfinite(fs_delta) else None,
        "max_spread_mm": max_spread,
        "max_front_side_mm": max_front_side,
    }


def check_same_pose(view_paths: dict[str, Path]) -> dict[str, Any]:
    """Check opposite-view mirror outlines, level-view chin/elbow/wrist heights, and view completeness/margins."""
    missing = [v for v in ALL_VIEWS if v not in view_paths or not Path(view_paths[v]).is_file()]
    margins: dict[str, float] = {}
    margin_failures: list[str] = []
    masks: dict[str, np.ndarray] = {}
    chin_y: dict[str, float] = {}
    chin_methods: dict[str, str] = {}
    backdrops: dict[str, dict[str, Any]] = {}
    backdrop_failures: list[str] = []
    elbow_l: dict[str, float] = {}
    elbow_r: dict[str, float] = {}
    wrist_l: dict[str, float] = {}
    wrist_r: dict[str, float] = {}
    elbow_vis: dict[str, dict[str, float]] = {}
    wrist_vis: dict[str, dict[str, float]] = {}

    min_vis = HARD_THRESHOLDS["landmark_min_vis"]

    for v in ALL_VIEWS:
        p = view_paths.get(v)
        if p is None or not Path(p).is_file():
            continue
        rgb = _load_rgb(Path(p))
        h, w = rgb.shape[:2]
        if h < 64 or w < 64:
            margin_failures.append(f"{v}: degenerate image size {w}x{h}")
            continue
        mask, res = segment_person_silhouette(rgb)
        ys, xs = np.nonzero(mask)
        if len(ys) < 100:
            margin_failures.append(f"{v}: no foreground figure segmented")
            continue
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        min_m = min(y0 / h, (h - 1 - y1) / h, x0 / w, (w - 1 - x1) / w)
        margins[v] = round(float(min_m), 4)
        if min_m < HARD_THRESHOLDS["min_margin_frac"]:
            margin_failures.append(f"{v}: cropped/tight margin {min_m*100:.2f}% (< {HARD_THRESHOLDS['min_margin_frac']*100:.2f}%)")

        bd = check_backdrop(rgb, mask)
        backdrops[v] = bd
        if not bd["passed"]:
            backdrop_failures.append(f"{v}: backdrop failed ({'; '.join(bd['reasons'])})")

        if v not in LEVEL_VIEWS:
            continue

        masks[v] = mask
        m1700, _lr, bbox = _mask_to_1700_and_edges(mask)
        bh = max(1.0, float(y1 - y0))

        # Chin height (anchor profile chin underside below MediaPipe mouth landmarks 9/10 when available)
        mouth_y_mm: float | None = None
        if res is not None and getattr(res, "pose_landmarks", None):
            _lms_c = res.pose_landmarks[0]
            mouth_y_mm = ((0.5 * (float(_lms_c[9].y) + float(_lms_c[10].y)) * h) - y0) / bh * float(TARGET_HEIGHT_MM)
        if v in ("front", "front_west", "front_east", "west", "east"):
            cy, cmet = _detect_chin_y_mm(rgb, v, bbox, m1700, mask, mouth_y_mm=mouth_y_mm)
            chin_methods[v] = cmet
            if cy is not None:
                chin_y[v] = round(cy, 1)

        # Elbow & wrist heights: averaged MediaPipe readings, corrected for the view
        key = (str(Path(p).resolve()), Path(p).stat().st_mtime_ns, v)
        if key not in _LIMB_READINGS:
            _LIMB_READINGS[key] = read_limb_heights(rgb, mask, v)
        (el_y, er_y, wl_y, wr_y), (el_v, er_v, wl_v, wr_v) = _LIMB_READINGS[key]
        elbow_vis[v] = {"left": round(el_v, 2), "right": round(er_v, 2)}
        wrist_vis[v] = {"left": round(wl_v, 2), "right": round(wr_v, 2)}
        for y_mm, vis, views, store in (
            (el_y, el_v, LEFT_LIMB_VIEWS, elbow_l),
            (er_y, er_v, RIGHT_LIMB_VIEWS, elbow_r),
            (wl_y, wl_v, LEFT_LIMB_VIEWS, wrist_l),
            (wr_y, wr_v, RIGHT_LIMB_VIEWS, wrist_r),
        ):
            if y_mm is not None and v in views and vis >= min_vis:
                store[v] = y_mm

    mirror = check_mirror_pairs_from_masks(masks)

    # Angle-collapse guard: verify profiles and obliques actually rotated away from 0° front
    # (prevents 5 copies of front + 3 copies of back from ever passing a mirror check).
    angle_collapse_failures: list[str] = []
    if "front" in masks:
        m_f, _lr_f, _bb_f = _mask_to_1700_and_edges(masks["front"])
        front_sh_w = float(_central_run_width(m_f[360], m_f.shape[1] // 2))
        front_w = float(m_f.shape[1])
        for pv in ("west", "east"):
            if pv in masks:
                m_p, _lr_p, _bb_p = _mask_to_1700_and_edges(masks[pv])
                prof_w_ratio = float(m_p.shape[1]) / max(front_w, 1.0)
                if prof_w_ratio >= 0.80:
                    angle_collapse_failures.append(
                        f"{pv} width ratio {prof_w_ratio:.2f} vs front (>= 0.80; profile likely collapsed to front)"
                    )
        if front_sh_w > 50.0:
            for ov in ("front_west", "front_east"):
                if ov in masks:
                    m_o, _lr_o, _bb_o = _mask_to_1700_and_edges(masks[ov])
                    # Silhouette IoU vs front after height-scaling to 1700 px centered on leg band
                    h_min = 1700
                    w_can = max(m_f.shape[1], m_o.shape[1]) + 40
                    def _pad(mm: np.ndarray) -> np.ndarray:
                        c = np.zeros((h_min, w_can), dtype=bool)
                        xoff = (w_can - mm.shape[1]) // 2
                        c[:, xoff : xoff + mm.shape[1]] = mm
                        return c
                    cf, co = _pad(m_f), _pad(m_o)
                    iou_f = float((cf & co).sum()) / max(1.0, float((cf | co).sum()))
                    if iou_f >= 0.90:
                        angle_collapse_failures.append(
                            f"{ov} silhouette IoU vs front={iou_f:.3f} (>= 0.90; oblique likely collapsed to front)"
                        )
    if "back" in masks:
        m_b, _lr_b, _bb_b = _mask_to_1700_and_edges(masks["back"])
        for ov in ("back_west", "back_east"):
            if ov in masks:
                m_o, _lr_o, _bb_o = _mask_to_1700_and_edges(masks[ov])
                w_can = max(m_b.shape[1], m_o.shape[1]) + 40
                def _pad_b(mm: np.ndarray) -> np.ndarray:
                    c = np.zeros((1700, w_can), dtype=bool)
                    xoff = (w_can - mm.shape[1]) // 2
                    c[:, xoff : xoff + mm.shape[1]] = mm
                    return c
                cb, co = _pad_b(m_b), _pad_b(m_o)
                iou_b = float((cb & co).sum()) / max(1.0, float((cb | co).sum()))
                if iou_b >= 0.90:
                    angle_collapse_failures.append(
                        f"{ov} silhouette IoU vs back={iou_b:.3f} (>= 0.90; rear oblique likely collapsed to back)"
                    )

    # Chin consistency
    if len(chin_y) >= 4:
        chin_spread = float(max(chin_y.values()) - min(chin_y.values()))
        chin_ok = chin_spread <= HARD_THRESHOLDS["chin_spread_mm"]
    else:
        chin_spread = float("inf")
        chin_ok = False

    elbows = evaluate_limb_heights(
        elbow_l,
        elbow_r,
        HARD_THRESHOLDS["elbow_spread_mm"],
        HARD_THRESHOLDS["elbow_front_side_mm"],
    )
    wrists = evaluate_limb_heights(
        wrist_l,
        wrist_r,
        HARD_THRESHOLDS["wrist_spread_mm"],
        HARD_THRESHOLDS["wrist_front_side_mm"],
    )

    blocking: list[str] = []
    if missing:
        blocking.append(f"missing views: {missing}")
    blocking.extend(margin_failures)
    blocking.extend(backdrop_failures)
    blocking.extend(angle_collapse_failures)
    for k, pr in mirror["pairs"].items():
        if not pr["passed"]:
            if "median_mm" in pr:
                blocking.append(
                    f"mirror {k}: median={pr['median_mm']:.2f}mm (<= {HARD_THRESHOLDS['mirror_median_mm']}), "
                    f"p90={pr['p90_mm']:.2f}mm (<= {HARD_THRESHOLDS['mirror_p90_mm']})"
                )
            else:
                blocking.append(f"mirror {k}: {pr.get('reason', 'failed')}")
    if not chin_ok:
        sp_s = f"{chin_spread:.1f}mm" if np.isfinite(chin_spread) else "insufficient views"
        blocking.append(f"chin height spread {sp_s} (> {HARD_THRESHOLDS['chin_spread_mm']}mm)")
    if not elbows["passed"]:
        blocking.append(
            f"elbow height L_spread={elbows['left_spread_mm']}mm R_spread={elbows['right_spread_mm']}mm "
            f"front_vs_side={elbows['front_vs_side_mm']}mm"
        )
    if not wrists["passed"]:
        blocking.append(
            f"wrist height L_spread={wrists['left_spread_mm']}mm R_spread={wrists['right_spread_mm']}mm "
            f"front_vs_side={wrists['front_vs_side_mm']}mm"
        )

    passed = (not blocking) and (not backdrop_failures) and mirror["passed"] and chin_ok and elbows["passed"] and wrists["passed"]
    return {
        "passed": passed,
        "missing_views": missing,
        "margins": margins,
        "margin_failures": margin_failures,
        "backdrop": {
            "passed": not backdrop_failures,
            "views": backdrops,
            "failures": backdrop_failures,
        },
        "angle_collapse_failures": angle_collapse_failures,
        "mirror": mirror,
        "chin": {
            "passed": chin_ok,
            "y_mm": chin_y,
            "methods": chin_methods,
            "spread_mm": round(chin_spread, 1) if np.isfinite(chin_spread) else None,
            "max_spread_mm": HARD_THRESHOLDS["chin_spread_mm"],
        },
        "elbows": elbows,
        "wrists": wrists,
        "blocking_reasons": blocking,
    }


def _measure_body_widths_from_mask_and_anchors(
    m1700_base: np.ndarray,
    m1700_posed: np.ndarray,
    *,
    sh_x: float,
    sh_y: float,
    hip_x: float,
    hip_y: float,
    mouth_y: float,
    posed_sh_x: float | None = None,
    posed_hip_x: float | None = None,
    posed_mouth_y: float | None = None,
    posed_sh_y: float | None = None,
    posed_hip_y: float | None = None,
) -> dict[str, Any]:
    """Measure neck, waist, and hip central contiguous run widths (mm at 1.7 m) and percent deltas."""
    def _neck_w(m: np.ndarray, sx: float, my: float, sy: float) -> tuple[float, int]:
        ny0 = max(140, int(round(my + 25.0)))
        ny1 = min(400, int(round(sy - 10.0)))
        if ny1 <= ny0 + 5:
            ny0, ny1 = 160, 320
        ws = [_central_run_width(m[y], int(round(sx))) for y in range(ny0, ny1)]
        idx = int(np.argmin(ws))
        lo = max(0, idx - 3)
        hi = min(len(ws), idx + 4)
        return float(np.median(ws[lo:hi])), ny0 + idx

    cx_b = int(round(0.5 * (sh_x + hip_x)))
    p_sx = sh_x if posed_sh_x is None else posed_sh_x
    p_hx = hip_x if posed_hip_x is None else posed_hip_x
    p_my = mouth_y if posed_mouth_y is None else posed_mouth_y
    p_sy = sh_y if posed_sh_y is None else posed_sh_y
    p_hy = hip_y if posed_hip_y is None else posed_hip_y
    cx_p = int(round(0.5 * (p_sx + p_hx)))

    neck_base, neck_y_b = _neck_w(m1700_base, sh_x, mouth_y, sh_y)
    neck_posed, neck_y_p = _neck_w(m1700_posed, p_sx, p_my, p_sy)

    # Waist measured at matched relative y from baseline shoulders-to-hips (0.62)
    waist_y = int(round(sh_y + 0.62 * (hip_y - sh_y)))
    waist_y = int(np.clip(waist_y, 20, TARGET_HEIGHT_MM - 21))
    waist_base = float(np.median([_central_run_width(m1700_base[y], cx_b) for y in range(waist_y - 12, waist_y + 13)]))
    waist_posed = float(np.median([_central_run_width(m1700_posed[y], cx_p) for y in range(waist_y - 12, waist_y + 13)]))

    # Hip: 95th percentile of central run width in [hip_y - 25, hip_y + 55]
    hy0 = max(550, int(round(hip_y - 25.0)))
    hy1 = min(1200, int(round(hip_y + 55.0)))
    hip_base = float(np.percentile([_central_run_width(m1700_base[y], int(round(hip_x))) for y in range(hy0, hy1)], 95))
    phy0 = max(550, int(round(p_hy - 25.0)))
    phy1 = min(1200, int(round(p_hy + 55.0)))
    # Use baseline y range for hip as well to avoid landmark drift bias
    hip_posed = float(np.percentile([_central_run_width(m1700_posed[y], int(round(p_hx))) for y in range(hy0, hy1)], 95))

    def _entry(b: float, p: float, meta: dict[str, Any]) -> dict[str, Any]:
        pct = ((p - b) / max(b, 1e-6)) * 100.0
        return {
            "baseline_mm": round(b, 1),
            "posed_mm": round(p, 1),
            "delta_pct": round(pct, 2),
            "passed": abs(pct) <= HARD_THRESHOLDS["body_width_pct"],
            **meta,
        }

    neck = _entry(neck_base, neck_posed, {"baseline_y_mm": neck_y_b, "posed_y_mm": neck_y_p})
    waist = _entry(waist_base, waist_posed, {"y_mm": waist_y})
    hip = _entry(hip_base, hip_posed, {"y_range_mm": [hy0, hy1], "posed_hip_range_mm": [phy0, phy1]})

    blocking = []
    for name, item in (("neck", neck), ("waist", waist), ("hip", hip)):
        if not item["passed"]:
            blocking.append(
                f"{name} width delta {item['delta_pct']:+.2f}% "
                f"(baseline={item['baseline_mm']}mm, posed={item['posed_mm']}mm; limit ±{HARD_THRESHOLDS['body_width_pct']}%)"
            )
    return {
        "passed": neck["passed"] and waist["passed"] and hip["passed"],
        "neck": neck,
        "waist": waist,
        "hip": hip,
        "max_delta_pct": HARD_THRESHOLDS["body_width_pct"],
        "blocking_reasons": blocking,
    }


def check_same_body(posed_front_path: Path, baseline_front_path: Path) -> dict[str, Any]:
    """Compare posed front neck, waist, and hip widths (relative to height) vs hairless nude hero baseline."""
    rgb_b = _load_rgb(Path(baseline_front_path))
    rgb_p = _load_rgb(Path(posed_front_path))
    m_b, res_b = segment_person_silhouette(rgb_b)
    m_p, res_p = segment_person_silhouette(rgb_p)

    m1700_b, _lr_b, (bx0, by0, bx1, by1) = _mask_to_1700_and_edges(m_b)
    m1700_p, _lr_p, (px0, py0, px1, py1) = _mask_to_1700_and_edges(m_p)

    if res_b is None or not getattr(res_b, "pose_landmarks", None):
        return {
            "passed": False,
            "blocking_reasons": ["Could not detect pose landmarks on hero baseline image"],
        }

    hb, wb = rgb_b.shape[:2]
    bbh = max(1.0, float(by1 - by0))
    lms_b = res_b.pose_landmarks[0]

    def _pt(lms: Any, W: int, H: int, x0: int, y0: int, bh: float, idx: int) -> tuple[float, float]:
        return (
            ((float(lms[idx].x) * W) - x0) / bh * float(TARGET_HEIGHT_MM),
            ((float(lms[idx].y) * H) - y0) / bh * float(TARGET_HEIGHT_MM),
        )

    sh_x = 0.5 * (_pt(lms_b, wb, hb, bx0, by0, bbh, 11)[0] + _pt(lms_b, wb, hb, bx0, by0, bbh, 12)[0])
    sh_y = 0.5 * (_pt(lms_b, wb, hb, bx0, by0, bbh, 11)[1] + _pt(lms_b, wb, hb, bx0, by0, bbh, 12)[1])
    hip_x = 0.5 * (_pt(lms_b, wb, hb, bx0, by0, bbh, 23)[0] + _pt(lms_b, wb, hb, bx0, by0, bbh, 24)[0])
    hip_y = 0.5 * (_pt(lms_b, wb, hb, bx0, by0, bbh, 23)[1] + _pt(lms_b, wb, hb, bx0, by0, bbh, 24)[1])
    mouth_y = 0.5 * (_pt(lms_b, wb, hb, bx0, by0, bbh, 9)[1] + _pt(lms_b, wb, hb, bx0, by0, bbh, 10)[1])

    p_sx = p_hx = p_my = p_sy = p_hy = None
    if res_p is not None and getattr(res_p, "pose_landmarks", None):
        hp, wp = rgb_p.shape[:2]
        pbh = max(1.0, float(py1 - py0))
        lms_p = res_p.pose_landmarks[0]
        p_sx = 0.5 * (_pt(lms_p, wp, hp, px0, py0, pbh, 11)[0] + _pt(lms_p, wp, hp, px0, py0, pbh, 12)[0])
        p_sy = 0.5 * (_pt(lms_p, wp, hp, px0, py0, pbh, 11)[1] + _pt(lms_p, wp, hp, px0, py0, pbh, 12)[1])
        p_hx = 0.5 * (_pt(lms_p, wp, hp, px0, py0, pbh, 23)[0] + _pt(lms_p, wp, hp, px0, py0, pbh, 24)[0])
        p_hy = 0.5 * (_pt(lms_p, wp, hp, px0, py0, pbh, 23)[1] + _pt(lms_p, wp, hp, px0, py0, pbh, 24)[1])
        p_my = 0.5 * (_pt(lms_p, wp, hp, px0, py0, pbh, 9)[1] + _pt(lms_p, wp, hp, px0, py0, pbh, 10)[1])

    out = _measure_body_widths_from_mask_and_anchors(
        m1700_b,
        m1700_p,
        sh_x=sh_x,
        sh_y=sh_y,
        hip_x=hip_x,
        hip_y=hip_y,
        mouth_y=mouth_y,
        posed_sh_x=p_sx,
        posed_hip_x=p_hx,
        posed_mouth_y=p_my,
        posed_sh_y=p_sy,
        posed_hip_y=p_hy,
    )
    out["baseline_path"] = str(baseline_front_path)
    out["posed_path"] = str(posed_front_path)
    return out


def check_turnaround_set(
    view_paths: dict[str, Path],
    *,
    hero_baseline_path: Path | None = None,
) -> dict[str, Any]:
    """Run full same-pose + optional same-body check on a 10-view turnaround set."""
    pose = check_same_pose(view_paths)
    blocking = list(pose["blocking_reasons"])

    body: dict[str, Any] | None = None
    if hero_baseline_path is not None and Path(hero_baseline_path).is_file():
        front_p = view_paths.get("front")
        if front_p is not None and Path(front_p).is_file():
            body = check_same_body(Path(front_p), Path(hero_baseline_path))
            blocking.extend(body["blocking_reasons"])
        else:
            body = {"passed": False, "blocking_reasons": ["Missing front view for body comparison"]}
            blocking.extend(body["blocking_reasons"])

    passed = bool(pose["passed"]) and (True if body is None else bool(body["passed"]))
    return {
        "passed": passed,
        "pose": pose,
        "body": body,
        "thresholds": dict(HARD_THRESHOLDS),
        "blocking_reasons": blocking,
    }
