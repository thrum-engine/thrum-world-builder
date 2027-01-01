"""Pure thin 3D joint-line skeleton stick-guide generator (`stick_{view}.png`) for `spiral_open_a`.

Why this exists:
  Passing a shaded grey female mannequin in `<Picture 1>` causes MiniMax H3 to clone Mara's
  proportions and face across every character. This script renders ONLY crisp, thin, color-coded
  3D joint-line skeleton sticks on a pure `#FFFFFF` background — zero shaded torso volume, zero
  skin, zero clothing, zero face mesh — preserving camera azimuth/elevation, `spiral_open_a` arm
  abduction (~44° out, ~22° forward, ~18° elbow bend, splayed fingers), and exact frame margins.

Supports both:
  1. Generic neutral `spiral_open_a` 10-view stick guides (rendered once into `guides/spiral_open_a/`).
  2. Per-character body-adapted 10-view stick guides (`render_character_adapted_stick_guides(ws)`)
     that match the confirmed `front` photo's height, shoulder span, hip span, and crown/sole margins!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.sculpt.lbs_torch import DifferentiableGNMBody
from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import CameraModel

VIEWS_10: list[tuple[str, float, float, str]] = [
    ("front", 0.0, 0.0, "Direct Front (0°)"),
    ("front_west", 45.0, 0.0, "Front-Left Three-Quarter (+45°)"),
    ("front_east", -45.0, 0.0, "Front-Right Three-Quarter (-45°)"),
    ("above", 0.0, 28.0, "Front High-Angle Above (+28° pitch)"),
    ("below", 0.0, -22.0, "Front Low-Angle Below (-22° pitch)"),
    ("west", 90.0, 0.0, "Left Profile (+90°)"),
    ("east", -90.0, 0.0, "Right Profile (-90°)"),
    ("back_west", 135.0, 0.0, "Back-Left Three-Quarter (+135°)"),
    ("back_east", -135.0, 0.0, "Back-Right Three-Quarter (-135°)"),
    ("back", 180.0, 0.0, "Direct Back (180°)"),
]

# Crisp color-coded limb lines (OpenPose-inspired but ultra-clean thin lines on pure white)
BONE_EDGES: list[tuple[str, str, tuple[int, int, int], int]] = [
    # Spine / torso axis (slate blue-grey)
    ("hips", "spine_1", (70, 82, 100), 4),
    ("spine_1", "spine_2", (70, 82, 100), 4),
    ("spine_2", "spine_3", (70, 82, 100), 4),
    ("spine_3", "neck", (70, 82, 100), 4),
    ("neck", "head", (70, 82, 100), 4),
    # Shoulders / clavicle
    ("spine_3", "left_shoulder", (35, 130, 210), 4),
    ("left_shoulder", "left_arm", (35, 130, 210), 4),
    ("spine_3", "right_shoulder", (215, 70, 55), 4),
    ("right_shoulder", "right_arm", (215, 70, 55), 4),
    # Left arm (cool blue/teal — easy left/right disambiguation for Qwen3-VL!)
    ("left_arm", "left_elbow", (25, 125, 220), 4),
    ("left_elbow", "left_hand", (20, 165, 200), 4),
    # Right arm (warm red/orange)
    ("right_arm", "right_elbow", (220, 65, 50), 4),
    ("right_elbow", "right_hand", (235, 125, 40), 4),
    # Pelvis / hips bar
    ("hips", "left_leg", (40, 155, 115), 4),
    ("hips", "right_leg", (185, 95, 40), 4),
    # Legs
    ("left_leg", "left_knee", (35, 165, 110), 4),
    ("left_knee", "left_foot", (25, 145, 90), 4),
    ("left_foot", "left_toe_base", (25, 145, 90), 3),
    ("right_leg", "right_knee", (195, 90, 45), 4),
    ("right_knee", "right_foot", (170, 75, 40), 4),
    ("right_foot", "right_toe_base", (170, 75, 40), 3),
]

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def build_spiral_open_a_rotvecs(joint_names: tuple[str, ...]) -> torch.Tensor:
    """Symmetric `spiral_open_a` pose: ~44° abducted, ~22° forward, ~18° elbow bend, open palms."""
    rv = np.zeros((len(joint_names), 3), dtype=np.float32)
    idx = {n: i for i, n in enumerate(joint_names)}

    def set_deg(name: str, rx: float, ry: float, rz: float) -> None:
        if name in idx:
            rv[idx[name]] = np.deg2rad([rx, ry, rz]).astype(np.float32)

    # GNM rest pose already has upper arms abducted ~45° outward!
    # Pull inward slightly (-11° / +11°) to ~33° outward abduction, pitch ~24° forward,
    # and gently bend elbows ~14° forward so axillae, lateral chest, waist, and back stay 100% clear
    # in west/east profiles while all 10 splayed fingertips sit comfortably inside 2:3 frame margins.
    set_deg("left_arm", 0.0, -24.0, -11.0)
    set_deg("right_arm", 0.0, 24.0, 11.0)
    set_deg("left_elbow", 0.0, -14.0, 0.0)
    set_deg("right_elbow", 0.0, 14.0, 0.0)
    # Open palms facing forward with clean splayed fingers
    set_deg("left_hand", 8.0, 14.0, 0.0)
    set_deg("right_hand", 8.0, -14.0, 0.0)
    # Hip-width parallel legs
    set_deg("left_leg", 0.0, 0.0, -3.5)
    set_deg("right_leg", 0.0, 0.0, 3.5)
    # Splay fingers widely so gaps read unmistakably even at 1024px encoder resolution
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


def _compute_posed_joints_bl(
    beta: np.ndarray | None = None,
    width_scale: float = 1.0,
    hip_scale: float = 1.0,
    height_scale: float = 1.0,
) -> tuple[dict[str, np.ndarray], float]:
    """Compute posed 3D skeleton joint dict (Blender Z-up meters) and body height."""
    body = DifferentiableGNMBody(device="cpu")
    jnames = tuple(body.adapter.control_joint_names)
    b_t = torch.zeros(len(body.adapter.identity_names), dtype=torch.float32) if beta is None else torch.tensor(beta, dtype=torch.float32)
    v_rest, j_rest = body.evaluate_neutral(b_t)
    rv = build_spiral_open_a_rotvecs(jnames)

    # Evaluate FK joint world positions directly via pose_lbs on rest joints appended to verts!
    with torch.no_grad():
        from thrum_pipeline.sculpt.lbs_torch import rodrigues_batch

        R_loc = rodrigues_batch(rv)
        wR: list[torch.Tensor | None] = [None] * body.num_joints
        wt: list[torch.Tensor | None] = [None] * body.num_joints
        for j in body.fk_order:
            p = body.parents[j]
            if p < 0:
                wR[j] = R_loc[j]
                wt[j] = j_rest[j]
            else:
                off = j_rest[j] - j_rest[p]
                wR[j] = wR[p] @ R_loc[j]
                wt[j] = wt[p] + wR[p] @ off
        j_yup = torch.stack([t for t in wt if t is not None], dim=0).cpu().numpy().astype(np.float64)
        v_yup = body.pose_lbs(v_rest, j_rest, rv).cpu().numpy().astype(np.float64)

    j_bl = gnm_yup_to_blender_zup_np(j_yup)
    v_bl = gnm_yup_to_blender_zup_np(v_yup)
    z_min, z_max = float(v_bl[:, 2].min()), float(v_bl[:, 2].max())
    z_mid = 0.5 * (z_min + z_max)
    j_bl[:, 2] -= z_mid
    bh = max(0.5, z_max - z_min)

    # Optional subtle width/hip scaling to adapt the stick skeleton to a character's front photo
    j_bl[:, 2] *= float(height_scale)
    bh *= float(height_scale)
    jmap = {n: j_bl[i].copy() for i, n in enumerate(jnames)}
    if abs(width_scale - 1.0) > 1e-3:
        for k, p in jmap.items():
            if any(tok in k for tok in ("shoulder", "arm", "elbow", "hand")):
                p[0] *= float(width_scale)
    if abs(hip_scale - 1.0) > 1e-3:
        for k, p in jmap.items():
            if any(tok in k for tok in ("leg", "knee", "foot", "toe")):
                p[0] *= float(hip_scale)
    return jmap, bh


def render_stick_guide(
    jmap: dict[str, np.ndarray],
    cam: CameraModel,
    *,
    width: int = 1024,
    height: int = 1536,
) -> np.ndarray:
    """Render neutral off-white studio paper `(246, 246, 248)` with thin crisp color-coded 3D skeleton lines & orientation tick."""
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (246, 246, 248)
    s_lw = max(1.0, float(width) / 1024.0)

    def proj(p3: np.ndarray) -> tuple[int, int]:
        uv, _ = cam.project(p3.reshape(1, 3))
        return int(round(float(uv[0, 0]))), int(round(float(uv[0, 1])))

    # Subtle crown ellipse outline & nose-direction arrow tick (shows facing clearly without shading a face!)
    head_p = jmap.get("head")
    neck_p = jmap.get("neck")
    if head_p is not None and neck_p is not None:
        head_top = head_p + np.array([0.0, 0.0, 0.14])
        head_c = head_p + np.array([0.0, 0.0, 0.055])
        pt_c = proj(head_c)
        pt_t = proj(head_top)
        rx_px = max(12, int(round(0.072 * float(cam.px_per_m_ortho))))
        ry_px = max(16, int(round(abs(pt_c[1] - pt_t[1]) * 1.15)))
        cv2.ellipse(canvas, pt_c, (rx_px, ry_px), 0, 0, 360, (110, 118, 130), max(2, int(round(2.5 * s_lw))), cv2.LINE_AA)
        # Tiny forward nose tick (-Y in Blender Z-up is front!) so front/back/3-4/profile are 100% unambiguous
        nose_base = head_c + np.array([0.0, -0.070, -0.005])
        nose_tip = head_c + np.array([0.0, -0.120, -0.005])
        p_nb, p_nt = proj(nose_base), proj(nose_tip)
        cv2.line(canvas, p_nb, p_nt, (45, 50, 62), max(2, int(round(3.0 * s_lw))), cv2.LINE_AA)
        cv2.circle(canvas, p_nt, max(3, int(round(4.0 * s_lw))), (45, 50, 62), -1, cv2.LINE_AA)
        # Left/right ear dots (+X left blue, -X right red)
        for ex, col in ((0.072, (25, 125, 220)), (-0.072, (220, 65, 50))):
            pe = proj(head_c + np.array([ex, 0.0, -0.01]))
            cv2.circle(canvas, pe, max(3, int(round(4.5 * s_lw))), col, -1, cv2.LINE_AA)

    # Subtle toe-direction ticks so feet stay parallel pointing forward (-Y)
    for side, col in (("left", (25, 145, 90)), ("right", (170, 75, 40))):
        ft = jmap.get(f"{side}_foot")
        tb = jmap.get(f"{side}_toe_base")
        if ft is not None and tb is not None:
            tip = tb + np.array([0.0, -0.06, 0.0])
            cv2.line(canvas, proj(tb), proj(tip), col, max(2, int(round(3.0 * s_lw))), cv2.LINE_AA)

    # Draw primary bone lines
    for ja, jb, col, lw in BONE_EDGES:
        if ja in jmap and jb in jmap:
            cv2.line(canvas, proj(jmap[ja]), proj(jmap[jb]), col, max(2, int(round(lw * s_lw))), cv2.LINE_AA)

    # Draw splayed finger rays (thin crisp 2px rays for all 5 fingers!)
    for side, col in (("left", (20, 165, 200)), ("right", (235, 125, 40))):
        wrist = jmap.get(f"{side}_hand")
        if wrist is None:
            continue
        for fn in FINGER_NAMES:
            pts = [wrist]
            for seg in (1, 2, 3, 4):
                p = jmap.get(f"{side}_hand_{fn}_{seg}")
                if p is not None:
                    pts.append(p)
            if len(pts) >= 2:
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    cv2.line(canvas, proj(p0), proj(p1), col, max(1, int(round(2.0 * s_lw))), cv2.LINE_AA)

    # Crisp dark joint dots
    for jn in (
        "hips", "spine_2", "neck", "head",
        "left_arm", "right_arm", "left_elbow", "right_elbow", "left_hand", "right_hand",
        "left_leg", "right_leg", "left_knee", "right_knee", "left_foot", "right_foot",
    ):
        if jn in jmap:
            cv2.circle(canvas, proj(jmap[jn]), max(3, int(round(5.0 * s_lw))), (40, 44, 52), -1, cv2.LINE_AA)

    return canvas


def build_guides_dir(
    out_dir: Path,
    *,
    width: int = 1024,
    height: int = 1536,
    width_scale: float = 1.0,
    hip_scale: float = 1.0,
    height_scale: float = 1.0,
    fg_height_frac: float = 0.84,
) -> dict[str, Any]:
    """Render all 10 `stick_{view}.png` guides + `cameras.json` into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jmap, bh = _compute_posed_joints_bl(width_scale=width_scale, hip_scale=hip_scale, height_scale=height_scale)
    # CameraModel.ortho_scale_m is meters across IMAGE WIDTH (`px_per_m = width / ortho_scale_m`)!
    max_x_span = 2.0 * max((abs(float(p[0])) for p in jmap.values()), default=0.55) + 0.12
    aspect_w_over_h = float(width) / max(1.0, float(height))
    ortho_scale_m = float(max((bh / float(np.clip(fg_height_frac, 0.72, 0.90))) * aspect_w_over_h, max_x_span * 1.14))
    cameras: dict[str, Any] = {}
    for vn, az, el, label in VIEWS_10:
        cd = {
            "camera_mode": "ortho",
            "azimuth_deg": az,
            "elevation_deg": el,
            "distance_m": 4.0,
            "ortho_scale_m": ortho_scale_m,
            "target_blender_m": [0.0, 0.0, 0.0],
        }
        cam = CameraModel.from_orbit_dict(cd, width=width, height=height)
        im = render_stick_guide(jmap, cam, width=width, height=height)
        Image.fromarray(im).save(out_dir / f"stick_{vn}.png")
        cameras[vn] = {"label": label, "camera": cd}
    (out_dir / "cameras.json").write_text(json.dumps(cameras, indent=2) + "\n")
    return {"out_dir": str(out_dir), "ortho_scale_m": round(ortho_scale_m, 4), "views": len(cameras)}


def render_character_adapted_stick_guides(ws: Path, front_img_path: Path, out_dir: Path | None = None) -> dict[str, Any]:
    """Estimate character silhouette aspect/hip/shoulder scale from confirmed `front.png` and render 10-view stick guides."""
    ws = Path(ws)
    out_g = out_dir or (ws / "guides")
    rgb = np.asarray(Image.open(front_img_path).convert("RGB"), dtype=np.uint8)
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    mask = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2) > 15.0
    ncc, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if ncc > 1:
        mask = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    ys, xs = np.nonzero(mask)
    if len(xs) < 400:
        return build_guides_dir(out_g)
    y0, y1 = int(ys.min()), int(ys.max())
    bh = max(1.0, float(y1 - y0))
    fg_height_frac = float(np.clip(bh / max(1.0, float(rgb.shape[0])), 0.72, 0.90))
    # Measure shoulder band width (~20% down) & hip band width (~52% down) relative to height
    def band_w(frac: float) -> float:
        by = int(round(y0 + frac * bh))
        row = mask[max(0, by - 4) : min(mask.shape[0], by + 5), :]
        rxs = np.nonzero(row.any(axis=0))[0]
        return float(rxs.max() - rxs.min()) / bh if len(rxs) > 4 else 0.0

    sh_r = band_w(0.20)
    hp_r = band_w(0.52)
    w_sc = float(np.clip(sh_r / 0.28, 0.82, 1.12)) if sh_r > 0.1 else 1.0
    h_sc = float(np.clip(hp_r / 0.21, 0.82, 1.35)) if hp_r > 0.1 else 1.0
    res = build_guides_dir(out_g, width_scale=w_sc, hip_scale=h_sc, fg_height_frac=fg_height_frac)
    res["width_scale"] = round(w_sc, 3)
    res["hip_scale"] = round(h_sc, 3)
    res["fg_height_frac"] = round(fg_height_frac, 3)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Build thin 3D joint-line skeleton stick guides for spiral_open_a.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "workspace/spiral-open-a-guides")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1536)
    args = ap.parse_args()
    info = build_guides_dir(args.out_dir, width=args.width, height=args.height)
    print(f"[spiral_open_a stick guides] {info}", flush=True)


if __name__ == "__main__":
    main()
