"""Render one posed neutral clay mannequin from all 10 orthographic turntable angles.

Output directory: `workspace/turnaround-mannequin/`
  - `mannequin_<view>.png` (2048x3072 RGB PNG on pure #FFFFFF background, zero blue paint)
  - `cameras.json` (canonical 10-view ortho camera specs)
  - `mannequin_10view_sheet.png` (2x5 visual verification sheet)

The mannequin uses GNM neutral identity (beta = zeros) posed upright with:
  - Arms angled slightly outward and forward so side profiles keep the torso completely clear
  - Elbows slightly bent forward
  - Open palms facing forward with all five fingers clearly separated
  - Feet flat, parallel, hip-width apart, head level facing straight ahead
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(Path(__file__).resolve().parent)
# Avoid scripts/profile.py shadowing stdlib `profile` when torch/scipy imports it.
sys.path = [p for p in sys.path if str(Path(p).resolve()) != SCRIPTS_DIR] if sys.path else []
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)

VIEWS_10: list[tuple[str, float, float, str]] = [
    ("front", 0.0, 0.0, "Direct Front (0°)"),
    ("front_east", -45.0, 0.0, "Front-Right Three-Quarter (-45°)"),
    ("front_west", 45.0, 0.0, "Front-Left Three-Quarter (+45°)"),
    ("east", -90.0, 0.0, "Right Profile (-90°)"),
    ("west", 90.0, 0.0, "Left Profile (+90°)"),
    ("back_east", -135.0, 0.0, "Back-Right Three-Quarter (-135°)"),
    ("back_west", 135.0, 0.0, "Back-Left Three-Quarter (+135°)"),
    ("back", 180.0, 0.0, "Direct Back (180°)"),
    ("above", 0.0, 28.0, "Front High-Angle Above (+28° pitch)"),
    ("below", 0.0, -22.0, "Front Low-Angle Below (-22° pitch)"),
]


POSE_TAG = "a26_f25_t-80_b5"
FRONT_POSE_TAG = "front_outline_v2"  # the fixed pose above, then fitted to the character's own front outline
FRONT_GAP_LIMIT_MM = 6.0  # a median gap above this means the fit went wrong; the fixed pose is used instead


def build_open_forward_mannequin_rotvecs(joint_names: tuple[str, ...]) -> torch.Tensor:
    """Symmetric upright pose: arms slightly out & forward, gentle elbow bend, open forward palms, splayed fingers."""
    rv = np.zeros((len(joint_names), 3), dtype=np.float32)
    idx = {name: i for i, name in enumerate(joint_names)}

    def set_deg(name: str, rx: float, ry: float, rz: float) -> None:
        if name in idx:
            rv[idx[name]] = np.deg2rad([rx, ry, rz]).astype(np.float32)

    from scipy.spatial.transform import Rotation as R

    # GNM rest pose has upper arms abducted ~45 deg outward (+X left, -X right) and palms facing down/in.
    # Use clean world-space rotation composition matching the natural A-pose of the cohort heroes:
    # split palm supination (-80 deg total) across upper arm and forearm for smooth elbows with open
    # palms facing squarely forward, abduct to ~26 deg from down for wide hip clearance, pitch forward
    # 25 deg + gentle 5 deg elbow bend so forearms clear the torso in side profile while MediaPipe
    # agrees on chin/elbow/wrist heights across all 8 level views.
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        axis = np.array([sgn * 0.7071, -0.7071, 0.0], dtype=np.float64)
        r_twist = R.from_rotvec(np.deg2rad(-40.0 * sgn) * axis)
        r_abd = R.from_euler("z", -19.0 * sgn, degrees=True)
        r_fwd = R.from_euler("x", -25.0, degrees=True)
        rv[idx[f"{side}_arm"]] = (r_fwd * r_abd * r_twist).as_rotvec().astype(np.float32)

        r_sup = R.from_rotvec(np.deg2rad(-40.0 * sgn) * axis)
        r_bend = R.from_euler("x", -5.0, degrees=True)
        rv[idx[f"{side}_elbow"]] = (r_bend * r_sup).as_rotvec().astype(np.float32)

        rv[idx[f"{side}_hand"]] = np.zeros(3, dtype=np.float32)

    # Straight slightly wider-than-hip-width parallel legs with flat ankles.
    set_deg("left_leg", 0.0, 0.0, -6.5)
    set_deg("right_leg", 0.0, 0.0, 6.5)
    set_deg("left_foot", 0.0, 0.0, 6.5)
    set_deg("right_foot", 0.0, 0.0, -6.5)

    # Splay all five fingers apart clearly.
    set_deg("left_hand_thumb_1", -12.0, 18.0, -18.0)
    set_deg("right_hand_thumb_1", -12.0, -18.0, 18.0)
    set_deg("left_hand_index_1", 0.0, 14.0, 12.0)
    set_deg("right_hand_index_1", 0.0, -14.0, -12.0)
    set_deg("left_hand_middle_1", 0.0, 2.0, 2.0)
    set_deg("right_hand_middle_1", 0.0, -2.0, -2.0)
    set_deg("left_hand_ring_1", 0.0, -10.0, -8.0)
    set_deg("right_hand_ring_1", 0.0, 10.0, 8.0)
    set_deg("left_hand_pinky_1", 0.0, -20.0, -16.0)
    set_deg("right_hand_pinky_1", 0.0, 20.0, 16.0)

    return torch.from_numpy(rv)


def render_neutral_grey_mannequin(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    vn_bl: np.ndarray,
    cam: CameraModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Render smooth neutral matte grey clay (195,195,195) with soft even studio shading on pure #FFFFFF."""
    h, w = cam.height, cam.width
    tb, _zb = rasterize_triangle_id_and_depth(verts_bl, faces, cam)
    hit = tb >= 0
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)

    ys, xs = np.nonzero(hit)
    tv = faces[tb[ys, xs]]
    nw = unit_vectors(vn_bl[tv[:, 0]] + vn_bl[tv[:, 1]] + vn_bl[tv[:, 2]])
    nc = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

    # Soft, even, symmetrical wrap-around studio shading so 3D form reads cleanly without harsh shadows.
    l1 = unit_vectors(np.array([[0.30, 0.35, 0.89]]))[0]
    l2 = unit_vectors(np.array([[-0.35, 0.25, 0.90]]))[0]
    l3 = unit_vectors(np.array([[0.0, -0.55, 0.83]]))[0]
    diff = (
        0.34 * np.clip(nc @ l1, 0.0, 1.0)
        + 0.30 * np.clip(nc @ l2, 0.0, 1.0)
        + 0.14 * np.clip(nc @ l3, 0.0, 1.0)
        + 0.36
    )
    lit = np.clip(diff, 0.28, 0.98)
    base_grey = np.array([195.0, 195.0, 195.0], dtype=np.float32)
    rgb[ys, xs] = np.clip(lit[:, None] * base_grey[None, :], 0, 255).astype(np.uint8)
    return rgb, hit


_GNM_BODY_CACHE: DifferentiableGNMBody | None = None

FIT_Y_FRACS = np.array(
    [
        0.115, 0.125, 0.135, 0.145,
        0.20, 0.24, 0.28, 0.32, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46,
        0.48, 0.50, 0.52, 0.54,
        0.58, 0.62, 0.66, 0.70, 0.76, 0.80, 0.84, 0.88,
    ],
    dtype=np.float32,
)


def _get_gnm_body() -> DifferentiableGNMBody:
    global _GNM_BODY_CACHE
    if _GNM_BODY_CACHE is None:
        _GNM_BODY_CACHE = DifferentiableGNMBody(device="cpu")
    return _GNM_BODY_CACHE


def _extract_core_widths(mask: np.ndarray, y_fracs: np.ndarray) -> np.ndarray:
    h, _w = mask.shape
    ys_, xs_ = np.nonzero(mask)
    if len(ys_) < 100:
        return np.zeros(len(y_fracs), dtype=np.float32)
    y0_, y1_ = int(ys_.min()), int(ys_.max())
    bh_ = max(1.0, float(y1_ - y0_))
    cx_ = 0.5 * (float(xs_.min()) + float(xs_.max()))
    out: list[float] = []
    for yf in y_fracs:
        y = max(0, min(h - 1, int(round(y0_ + float(yf) * bh_))))
        row = mask[max(0, y - 3) : min(h, y + 4), :].any(axis=0)
        diff = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        if len(starts) == 0:
            out.append(0.0)
            continue
        if yf < 0.54:
            val = next((int(e - s) for s, e in zip(starts, ends) if s <= cx_ <= e), None)
            if val is None:
                val = max((int(e - s) for s, e in zip(starts, ends)), default=0)
            out.append(float(val) / bh_)
        else:
            runs = sorted(
                [(int(s), int(e), abs(0.5 * (s + e) - cx_)) for s, e in zip(starts, ends) if (e - s) >= 8],
                key=lambda r: r[2],
            )
            keep = runs[:2] if len(runs) >= 2 else runs
            out.append(float(max(r[1] for r in keep) - min(r[0] for r in keep)) / bh_)
    return np.array(out, dtype=np.float32)


def _outline_points(mask: np.ndarray, pad: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Outline points (px) and their normals for every contour of a mask, holes included."""
    contours, _ = cv2.findContours(np.pad(mask.astype(np.uint8), pad), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    pts, nrm = [], []
    for c in contours:
        q = c[:, 0].astype(np.float64)
        if len(q) < 60:
            continue
        t = np.roll(q, -6, 0) - np.roll(q, 6, 0)
        n = np.stack([t[:, 1], -t[:, 0]], 1)
        pts.append(q - pad)
        nrm.append(n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True)))
    return np.vstack(pts)[::3], np.vstack(nrm)[::3]


def _match_outline(a, an, b, bn, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point of outline `b` that faces the same way, for each point of outline `a`."""
    from scipy.spatial import cKDTree

    d, j = cKDTree(b).query(a, k=16, distance_upper_bound=reach)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    cost = np.where(ok & (np.einsum("ijk,ik->ij", bn[j], an) > 0.6), d, np.inf)
    pick, row = cost.argmin(1), np.arange(len(a))
    return np.isfinite(cost[row, pick]), j[row, pick]


def _chin_vertex(p: np.ndarray, z: np.ndarray, head: np.ndarray) -> int:
    """Lowest point of the chin: on the middle line of the head and no more than 45 mm behind the tip of the nose."""
    ids = np.where(head)[0]
    ids = ids[np.abs(p[ids, 0] - np.median(p[ids, 0])) < 6]
    ids = ids[z[ids] > z[ids].max() - 45]
    return int(ids[np.argmax(p[ids, 1])])


def fit_mannequin_to_front(body: DifferentiableGNMBody, mask: np.ndarray, pose_result, beta0: torch.Tensor, *, steps: int = 240, chin_y_mm: float | None = None) -> dict:
    """Pose and shape the mannequin so that its front outline is the character's own front outline.

    The rotated views follow the mannequin, and H3 leaves the front as it was photographed. So the mannequin has to
    take the character's stance: one fixed arm pose for everybody puts the front and the other nine views at odds.
    Movement out of the picture plane is penalised, because the front cannot show it: it keeps the arms ahead of the
    torso and the feet side by side in the side views. `chin_y_mm` is the chin height in the photo, which sets the
    tilt of the head.
    """
    from thrum_pipeline.playground.turnaround_check import _mask_to_1700_and_edges

    names, jnames = body.adapter.identity_names, tuple(body.adapter.control_joint_names)
    ix = {n: i for i, n in enumerate(jnames)}
    target, edges, _bbox = _mask_to_1700_and_edges(mask)
    target = cv2.morphologyEx(target.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    tp, tn = _outline_points(target)
    mid_x = 0.5 * target.shape[1]

    fingers = ("thumb", "index", "middle", "ring", "pinky")
    ids = [i for i, n in enumerate(names) if n.startswith("body_")][:60]
    ids += [i for i, n in enumerate(names) if n.startswith("skel_") and not any(f in n for f in fingers)]
    ids_t = torch.tensor(ids)
    b0 = beta0[ids_t].clone()
    moving = [ix[f"{s}_{j}"] for s in ("left", "right") for j in ("shoulder", "arm", "elbow", "hand", "leg", "knee", "foot")]
    moving_t = torch.tensor(moving + [ix["neck"], ix["head"], ix["spine_2"]])
    hands = torch.tensor([moving.index(ix[f"{s}_hand"]) for s in ("left", "right")])
    base = build_open_forward_mannequin_rotvecs(jnames).float()

    skin, faces = body.skin_mask_np, body.skin_triangles_np.astype(np.int64)
    skin_i = np.where(skin)[0]
    skin_t = torch.from_numpy(skin_i)
    weights = body.weights_64.detach().cpu().numpy()
    forearms = torch.from_numpy(np.where(weights[:, [ix[f"{s}_{j}"] for s in ("left", "right") for j in ("elbow", "hand")]].sum(1) > 0.5)[0])

    legs = torch.from_numpy(np.where(weights[:, [ix[f"{s}_{j}"] for s in ("left", "right") for j in ("leg", "knee", "foot")]].sum(1) > 0.5)[0])

    # Elbow, wrist and knuckle marks only seed the fit, so that no hand is matched to the wrong stretch of outline.
    rings = marks = None
    if pose_result is not None and getattr(pose_result, "pose_landmarks", None):
        ys, xs = np.nonzero(mask)
        k, lm = 1700.0 / (ys.max() - ys.min()), pose_result.pose_landmarks[0]
        h, w = mask.shape
        rings, marks = [], []
        for s, (el, wr, index, pinky) in (("left", (13, 15, 19, 17)), ("right", (14, 16, 20, 18))):
            for a, b, use in ((f"{s}_arm", f"{s}_elbow", (el,)), (f"{s}_elbow", f"{s}_hand", (wr,)), (f"{s}_hand", (f"{s}_hand_index_1", f"{s}_hand_pinky_1"), (index, pinky))):
                ends = (b,) if isinstance(b, str) else b
                rings.append(np.concatenate([np.argsort(-np.minimum(weights[:, ix[a]], weights[:, ix[e]]) * skin)[: 40 // len(ends)] for e in ends]))
                marks.append(np.mean([[(lm[i].x * w - xs.min()) * k, (lm[i].y * h - ys.min()) * k] for i in use], 0))
        rings, marks = torch.from_numpy(np.array(rings)), torch.tensor(np.array(marks)).float()

    b = b0.clone().requires_grad_(True)
    turn = torch.zeros(len(moving_t), 3, requires_grad=True)
    shift = torch.zeros(1, requires_grad=True)

    def pose():
        beta = beta0.index_copy(0, ids_t, b)
        rest, joints = body.evaluate_neutral(beta)
        rotvecs = base.index_add(0, moving_t, turn)
        v = body.pose_lbs(rest, joints, rotvecs)
        y0, y1 = v[skin_t, 1].min(), v[skin_t, 1].max()
        k = 1700.0 / (y1 - y0)
        return torch.stack([v[:, 0] * k + mid_x + shift * 10, (y1 - v[:, 1]) * k], 1), v[:, 2] * k, beta, rotvecs

    def silhouette(p: np.ndarray) -> np.ndarray:
        im = np.zeros((1701, target.shape[1] + 400), np.uint8)
        t = np.round((p[faces] + [200, 0]) * 16).astype(np.int64)
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        for tri in t[e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0].astype(np.int32):
            cv2.fillConvexPoly(im, tri, 1, shift=4)
        return cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def gap(p: np.ndarray) -> tuple[float, float]:
        _m, lr, _b = _mask_to_1700_and_edges(silhouette(p) > 0)
        e = (lr - edges)[40:1500]
        e = np.abs(e - np.median(e))
        return round(float(np.median(e)), 1), round(float(np.percentile(e, 90)), 1)

    rates = (0.06, 0.012, 0.1)
    opt = torch.optim.Adam([{"params": [x], "lr": r} for x, r in zip((b, turn, shift), rates)])
    z0 = before = None
    for it in range(steps):
        f = it / steps
        for g, r in zip(opt.param_groups, rates):
            g["lr"] = r * (1 - 0.85 * f)
        p, z, _beta, _rv = pose()
        if z0 is None:
            z0, before = z.detach().clone(), gap(p.detach().numpy())
            chin = _chin_vertex(p.detach().numpy(), z0.numpy(), skin & (weights[:, ix["head"]] > 0.5))
        if it % 5 == 0:
            from scipy.spatial import cKDTree

            pn = p.detach().numpy().astype(np.float64)
            mp_, mn = _outline_points(silhouette(pn))
            mp_ = mp_ - [200, 0]
            reach = 140 * (1 - f) ** 1.5 + 14
            g1, j1 = _match_outline(mp_, mn, tp, tn, reach)
            g2, j2 = _match_outline(tp, tn, mp_, mn, reach)
            here = np.vstack([mp_[g1], mp_[j2[g2]]])
            there = np.vstack([tp[j1[g1]], tp[g2]])
            vi = skin_i[cKDTree(pn[skin_i]).query(here)[1]]
            goal = torch.from_numpy(pn[vi] + there - here).float()
            along = torch.from_numpy(np.vstack([tn[j1[g1]], tn[g2]])).float()
            vi = torch.from_numpy(vi)
        e = ((p[vi] - goal) * along).sum(1)
        loss = ((torch.sqrt(1 + (e / 8) ** 2) - 1) * 64).mean() + 0.25 * ((b - b0) ** 2).mean() + 4 * (turn ** 2).sum()
        loss = loss + 0.002 * ((z[forearms] - z0[forearms]) ** 2).mean() + (12 * (1 - f) + 3) * (turn[hands] ** 2).sum()
        loss = loss + 0.01 * ((z[legs] - z0[legs]) ** 2).mean()
        if chin_y_mm is not None:
            loss = loss + 0.02 * (p[chin, 1] - chin_y_mm) ** 2
        if rings is not None:
            le = ((p[rings].mean(1) - marks) ** 2).sum(1)
            loss = loss + (max(0.0, 1 - f / 0.6) ** 2 + 0.001) * ((torch.sqrt(1 + le / 100) - 1) * 100).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p, _z, beta, rotvecs = pose()
    return {"beta": beta.detach(), "rotvecs": rotvecs.detach(), "gap_before_mm": before, "gap_mm": gap(p.numpy())}


def build_fitted_character_mannequin(
    baseline_path: Path,
    frame: str,
    out_dir: Path,
    *,
    width: int = 2048,
    height: int = 3072,
    fill_frac: float = 0.82,
    write_sheet: bool = False,
    force: bool = False,
    match_front: bool = True,
) -> Path:
    """Fit the GNM body to the baseline outline and render the 10-view neutral clay mannequin.

    With `match_front` the mannequin also takes the stance of the baseline, so that all ten views can agree.
    """
    out_dir = Path(out_dir)
    pose_tag = FRONT_POSE_TAG if match_front else POSE_TAG
    cam_meta_path = out_dir / "cameras.json"
    if (
        not force
        and cam_meta_path.is_file()
        and all((out_dir / f"mannequin_{vname}.png").is_file() for vname, _az, _el, _lbl in VIEWS_10)
    ):
        try:
            meta_existing = json.loads(cam_meta_path.read_text())
            if (meta_existing.get("_fit_meta") or {}).get("pose_tag") == pose_tag:
                return out_dir
        except Exception:
            pass

    fallback_dir = ROOT / "workspace" / "turnaround-mannequin"
    try:
        from thrum_pipeline.playground.turnaround_check import _detect_chin_y_mm, _load_rgb, _mask_to_1700_and_edges, segment_person_silhouette

        rgb_b = _load_rgb(baseline_path)
        mask_b, _res = segment_person_silhouette(rgb_b)
        if int(mask_b.sum()) < 500:
            raise RuntimeError(f"Empty baseline mask for {baseline_path}")

        target_w = _extract_core_widths(mask_b, FIT_Y_FRACS)
        if float(target_w.max()) <= 0.01:
            raise RuntimeError(f"Invalid extracted widths for {baseline_path}")

        body = _get_gnm_body()
        names = body.adapter.identity_names
        body_idxs = [i for i, n in enumerate(names) if n.startswith("body_")][:12]
        jnames = body.adapter.control_joint_names
        arm_j = [i for i, n in enumerate(jnames) if any(k in n for k in ("_arm", "_elbow", "_hand"))]
        arm_w = body.weights_64.detach().cpu().numpy()[:, arm_j].sum(axis=1)
        core_idx_t = torch.from_numpy(np.where(body.skin_mask_np & (arm_w < 0.25))[0])
        skin_idx_t = torch.from_numpy(np.where(body.skin_mask_np)[0])
        rotvecs = build_open_forward_mannequin_rotvecs(tuple(jnames))

        weights_y = np.ones_like(FIT_Y_FRACS)
        weights_y[0:4] = 2.5
        weights_y[8:18] = 2.5
        target_w_t = torch.from_numpy(target_w)
        weights_y_t = torch.from_numpy(weights_y)

        frame_low = (frame or "").strip().lower()
        b_opt = torch.zeros(len(body_idxs), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([b_opt], lr=0.18)
        loss_w = torch.tensor(1.0)
        for _step in range(90):
            opt.zero_grad()
            beta = torch.zeros(len(names), dtype=torch.float32)
            beta[body_idxs] = b_opt
            v_rest, j_rest = body.evaluate_neutral(beta)
            v_p = body.pose_lbs(v_rest, j_rest, rotvecs)
            vs = v_p[skin_idx_t]
            y_min_t = vs[:, 1].min()
            y_max_t = vs[:, 1].max()
            bh_m = (y_max_t - y_min_t).clamp(min=0.5)
            vc = v_p[core_idx_t]
            yf_v = (y_max_t - vc[:, 1]) / bh_m
            pred_ws = []
            for yf in FIT_Y_FRACS:
                band = (yf_v >= (float(yf) - 0.015)) & (yf_v <= (float(yf) + 0.015))
                if band.sum() >= 4:
                    pred_ws.append((vc[band, 0].max() - vc[band, 0].min()) / bh_m)
                else:
                    pred_ws.append(torch.tensor(0.0))
            pred_w = torch.stack(pred_ws)
            loss_w = (((pred_w - target_w_t) ** 2) * weights_y_t).mean()
            loss_reg = 4e-4 * (b_opt ** 2).mean()
            (loss_w + loss_reg).backward()
            opt.step()
            with torch.no_grad():
                b_opt.clamp_(-4.2, 4.2)
                if frame_low == "male":
                    b_opt[1].clamp_(-4.2, -0.3)
                elif frame_low == "female":
                    b_opt[1].clamp_(0.3, 4.2)

        loss_w_val = float(loss_w.detach().item())
        if loss_w_val > 0.025:
            print(
                f"  [mannequin] WARN: high fit loss_w={loss_w_val:.5f} (> 0.025) for {baseline_path.name}; "
                f"falling back to shared mannequin.",
                flush=True,
            )
            return fallback_dir

        b_vals = [round(float(x), 4) for x in b_opt.detach().cpu().numpy()]
        with torch.no_grad():
            beta = torch.zeros(len(names), dtype=torch.float32)
            beta[body_idxs] = b_opt.detach()
            v_rest, j_rest = body.evaluate_neutral(beta)
            v_yup = body.pose_lbs(v_rest, j_rest, rotvecs).cpu().numpy().astype(np.float64)

        front_gap = None
        if match_front:
            m1700, _lr, bbox_b = _mask_to_1700_and_edges(mask_b)
            chin_y, _how = _detect_chin_y_mm(rgb_b, "front", bbox_b, m1700, mask_b)
            fit = fit_mannequin_to_front(body, mask_b, _res, beta, chin_y_mm=chin_y)
            front_gap = {"before_mm": fit["gap_before_mm"], "after_mm": fit["gap_mm"]}
            if fit["gap_mm"][0] > FRONT_GAP_LIMIT_MM:
                pose_tag = POSE_TAG
                print(f"  [mannequin] WARN: front outline gap {fit['gap_mm']}mm after fitting; keeping the fixed pose.", flush=True)
            else:
                with torch.no_grad():
                    v_rest, j_rest = body.evaluate_neutral(fit["beta"])
                    v_yup = body.pose_lbs(v_rest, j_rest, fit["rotvecs"]).cpu().numpy().astype(np.float64)
                print(f"  [mannequin] front outline gap (median, p90) {fit['gap_before_mm']} -> {fit['gap_mm']}mm", flush=True)

        skin = body.skin_mask_np
        y_min, y_max = float(v_yup[skin, 1].min()), float(v_yup[skin, 1].max())
        body_h = y_max - y_min
        x_mid = 0.5 * (float(v_yup[skin, 0].min()) + float(v_yup[skin, 0].max()))
        z_torso = float(np.median(v_yup[skin & (np.abs(v_yup[:, 0]) < 0.15), 2]))
        v_yup -= np.array([x_mid, 0.5 * (y_min + y_max), z_torso], dtype=np.float64)

        faces = body.skin_triangles_np.astype(np.int32)
        v_bl = gnm_yup_to_blender_zup_np(v_yup)
        vn_bl = compute_vertex_normals(v_bl, faces)

        x_span = float(np.ptp(v_yup[skin, 0]))
        z_span = float(np.ptp(v_yup[skin, 2]))
        aspect = float(width) / float(height)
        ortho_scale_m = max((body_h / float(fill_frac)) * aspect, max(x_span, z_span) / 0.88)

        out_dir.mkdir(parents=True, exist_ok=True)
        front_elbow_y_mm = 551.5
        front_wrist_y_mm = 708.0
        cameras_meta: dict[str, dict] = {
            "_fit_meta": {
                "baseline_path": str(baseline_path),
                "frame": frame,
                "pose_tag": pose_tag,
                "front_gap": front_gap,
                "loss_w": round(loss_w_val, 6),
                "b_opt": b_vals,
                "ortho_scale_m": round(float(ortho_scale_m), 5),
                "front_elbow_y_mm": front_elbow_y_mm,
                "front_wrist_y_mm": front_wrist_y_mm,
                "width": int(width),
                "height": int(height),
            }
        }
        tiles: list[np.ndarray] = []
        for vname, az, el, label in VIEWS_10:
            cam_d = {
                "camera_mode": "ortho",
                "mode": "ortho",
                "azimuth_deg": float(az),
                "elevation_deg": float(el),
                "distance_m": 4.0,
                "ortho_scale_m": round(float(ortho_scale_m), 5),
                "focal_mm": 85.0,
                "target_gltf_m": [0.0, 0.0, 0.0],
                "target_blender_m": [0.0, 0.0, 0.0],
                "width": int(width),
                "height": int(height),
            }
            cam = CameraModel.from_orbit_dict(cam_d, width=width, height=height)
            rgb, hit = render_neutral_grey_mannequin(v_bl, faces, vn_bl, cam)
            if vname == "front":
                ys_hit = np.nonzero(hit)[0]
                if len(ys_hit) > 100:
                    y0_h, y1_h = int(ys_hit.min()), int(ys_hit.max())
                    bh_h = max(1.0, float(y1_h - y0_h))
                    _mf, res_f = segment_person_silhouette(rgb)
                    if res_f is not None and getattr(res_f, "pose_landmarks", None):
                        lms_f = res_f.pose_landmarks[0]
                        front_elbow_y_mm = round(
                            0.5 * (
                                ((float(lms_f[13].y) * height) - y0_h) / bh_h * 1700.0
                                + ((float(lms_f[14].y) * height) - y0_h) / bh_h * 1700.0
                            ),
                            1,
                        )
                        front_wrist_y_mm = round(
                            0.5 * (
                                ((float(lms_f[15].y) * height) - y0_h) / bh_h * 1700.0
                                + ((float(lms_f[16].y) * height) - y0_h) / bh_h * 1700.0
                            ),
                            1,
                        )
                        cameras_meta["_fit_meta"]["front_elbow_y_mm"] = front_elbow_y_mm
                        cameras_meta["_fit_meta"]["front_wrist_y_mm"] = front_wrist_y_mm
            Image.fromarray(rgb).save(out_dir / f"mannequin_{vname}.png")
            cameras_meta[vname] = {"label": label, "camera": cam_d}
            if write_sheet:
                th = cv2.resize(rgb, (360, 540), interpolation=cv2.INTER_AREA)
                im_t = Image.fromarray(th)
                dr = ImageDraw.Draw(im_t)
                dr.rectangle([0, 0, 360, 24], fill=(24, 28, 34))
                dr.text((8, 6), f"{vname} (az={az:+.0f}, el={el:+.0f})", fill=(235, 240, 245))
                tiles.append(np.asarray(im_t))

        (out_dir / "cameras.json").write_text(json.dumps(cameras_meta, indent=2) + "\n")
        if write_sheet and len(tiles) == 10:
            sheet = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])])
            Image.fromarray(sheet).save(out_dir / "mannequin_10view_sheet.png")
        print(
            f"  [mannequin] fitted 10-view clay mannequin -> {out_dir} "
            f"(frame={frame}, loss_w={loss_w_val:.5f}, b0..3={b_vals[:4]})",
            flush=True,
        )
        return out_dir
    except Exception as exc:
        print(
            f"  [mannequin] WARN: build_fitted_character_mannequin failed ({exc}); "
            f"falling back to shared mannequin.",
            flush=True,
        )
        return fallback_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 10-view neutral grey mannequin for H3 turnarounds.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "workspace/turnaround-mannequin")
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--height", type=int, default=3072)
    ap.add_argument("--fill-frac", type=float, default=0.82)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    body = DifferentiableGNMBody(device="cpu")
    beta = torch.zeros(len(body.adapter.identity_names), dtype=torch.float32)
    v_rest, j_rest = body.evaluate_neutral(beta)
    rotvecs = build_open_forward_mannequin_rotvecs(tuple(body.adapter.control_joint_names))
    v_posed_t = body.pose_lbs(v_rest, j_rest, rotvecs)
    v_yup = v_posed_t.detach().cpu().numpy().astype(np.float64)

    skin = body.skin_mask_np
    y_min, y_max = float(v_yup[skin, 1].min()), float(v_yup[skin, 1].max())
    body_h = y_max - y_min
    x_mid = 0.5 * (float(v_yup[skin, 0].min()) + float(v_yup[skin, 0].max()))
    z_torso = float(np.median(v_yup[skin & (np.abs(v_yup[:, 0]) < 0.15), 2]))
    v_yup -= np.array([x_mid, 0.5 * (y_min + y_max), z_torso], dtype=np.float64)

    faces = body.skin_triangles_np.astype(np.int32)
    v_bl = gnm_yup_to_blender_zup_np(v_yup)
    vn_bl = compute_vertex_normals(v_bl, faces)

    x_span = float(v_yup[skin, 0].max() - v_yup[skin, 0].min())
    z_span = float(v_yup[skin, 2].max() - v_yup[skin, 2].min())
    aspect = float(args.width) / float(args.height)
    world_h = body_h / float(args.fill_frac)
    ortho_scale_m = max(world_h * aspect, max(x_span, z_span) / 0.82)

    print(
        f"Neutral mannequin: height={body_h*100:.1f}cm, x_span={x_span*100:.1f}cm, "
        f"z_span={z_span*100:.1f}cm, ortho_scale_m={ortho_scale_m:.5f}, "
        f"size={args.width}x{args.height}",
        flush=True,
    )

    cameras_meta: dict[str, dict] = {}
    tiles: list[np.ndarray] = []

    for vname, az, el, label in VIEWS_10:
        cam_d = {
            "camera_mode": "ortho",
            "mode": "ortho",
            "azimuth_deg": float(az),
            "elevation_deg": float(el),
            "distance_m": 4.0,
            "ortho_scale_m": round(float(ortho_scale_m), 5),
            "focal_mm": 85.0,
            "target_gltf_m": [0.0, 0.0, 0.0],
            "target_blender_m": [0.0, 0.0, 0.0],
            "width": int(args.width),
            "height": int(args.height),
        }
        cam = CameraModel.from_orbit_dict(cam_d, width=args.width, height=args.height)
        rgb, hit = render_neutral_grey_mannequin(v_bl, faces, vn_bl, cam)
        ys, xs = np.nonzero(hit)
        min_margin = min(
            int(ys.min()) / args.height,
            (args.height - 1 - int(ys.max())) / args.height,
            int(xs.min()) / args.width,
            (args.width - 1 - int(xs.max())) / args.width,
        )
        out_path = out_dir / f"mannequin_{vname}.png"
        Image.fromarray(rgb).save(out_path)
        cameras_meta[vname] = {"label": label, "camera": cam_d}
        print(f"  rendered {out_path.name:28s} fg_h={(ys.max()-ys.min())/args.height:.3f} margin={min_margin*100:.2f}%", flush=True)

        th = cv2.resize(rgb, (360, 540), interpolation=cv2.INTER_AREA)
        im_t = Image.fromarray(th)
        dr = ImageDraw.Draw(im_t)
        dr.rectangle([0, 0, 360, 24], fill=(24, 28, 34))
        dr.text((8, 6), f"{vname} (az={az:+.0f}, el={el:+.0f})", fill=(235, 240, 245))
        tiles.append(np.asarray(im_t))

    (out_dir / "cameras.json").write_text(json.dumps(cameras_meta, indent=2) + "\n")
    row1 = np.hstack(tiles[:5])
    row2 = np.hstack(tiles[5:])
    sheet = np.vstack([row1, row2])
    sheet_path = out_dir / "mannequin_10view_sheet.png"
    Image.fromarray(sheet).save(sheet_path)
    print(f"Saved 2x5 contact sheet -> {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
