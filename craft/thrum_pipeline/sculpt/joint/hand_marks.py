"""Finger joints in every photograph that shows a hand clearly, so the fingers start in the right places."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .fit import State, camera, pose_body, through_lens, view_rotvec
from .model import VIEW_ORDER, Skin

MODEL = Path(__file__).resolve().parents[3] / ".cache/body83/hand_landmarker.task"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def chain(skin: Skin, side: str) -> list[int]:
    """Body joints in the detector's order: wrist, then four per finger."""
    return [skin.joint[f"{side}_hand"]] + [skin.joint[f"{side}_hand_{f}_{k}"] for f in FINGERS for k in (1, 2, 3, 4)]


def posed_joints(skin: Skin, st: State, k: int) -> torch.Tensor:
    """Every joint in one view's pose, as world points."""
    from .model import to_world

    _, j = skin.rest(st.beta)
    R, t = skin.transforms(j, view_rotvec(skin, st, k))
    p = torch.einsum("jkl,jl->jk", R, j) + t
    return to_world(p - torch.stack([j[0, 0], j[0, 1] - 0.12, j[0, 2]]))


def project(p: torch.Tensor, cam, view, lens) -> torch.Tensor:
    r, u, _, ppm, cx, cy = cam
    q = through_lens(p, cam, view, lens)
    return torch.stack([ppm * (q @ r) + cx, -ppm * (q @ u) + cy], 1)


def detect(skin: Skin, ws: Path, st: State, views, log=print) -> dict[tuple[str, str], tuple[np.ndarray, float]]:
    """(view, side) to 21 points as fractions of the image. Each crop is tried at several sizes and turns and the answers must agree."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=1, min_hand_detection_confidence=0.3))
    out = {}
    for k, vw in enumerate(views):
        rgb = np.asarray(Image.open(ws / "views" / f"{vw.name}.png").convert("RGB"))
        H, W = rgb.shape[:2]
        uv = project(posed_joints(skin, st, k), camera(st, vw, k), vw, st.lens).detach().numpy() * [W / vw.width, H / vw.height]
        for side in ("left", "right"):
            p = uv[chain(skin, side)]
            c, half = (p.min(0) + p.max(0)) / 2, max(np.ptp(p, axis=0))
            tries = []
            for grow in (0.85, 1.05, 1.3):
                for turn in (0, 90, 180, 270):
                    s = 512 / (2 * half * grow)
                    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), turn, s)
                    M[:, 2] += 256 - c
                    im = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
                    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
                    if r.hand_landmarks:
                        q = np.array([[a.x * 512, a.y * 512] for a in r.hand_landmarks[0]])
                        tries.append((q - M[:, 2]) @ np.linalg.inv(M[:, :2]).T)
            if len(tries) < 4:
                continue
            T = np.stack(tries)
            med = np.median(T, 0)
            good = np.linalg.norm(T - med, axis=2).mean(1) < 0.08 * half
            if good.sum() < 4:
                continue
            q = np.median(T[good], 0)
            spread = np.median(np.linalg.norm(T[good] - q, axis=2), 0) / (2 * half)
            out[vw.name, side] = (q / [W, H], np.clip(0.012 / np.maximum(spread, 0.006), 0.1, 1.0))
            log(f"[hands] {vw.name:10s} {side:5s} {good.sum()}/12 agree, spread {np.median(spread) * 100:.1f}% of the hand, now {np.linalg.norm(q - p, axis=1).mean():.0f}px off")
        near, far = (vw.name, "left"), (vw.name, "right")
        if near in out and far in out:  # side on, both searches find the hand nearer the camera
            size = np.ptp(out[near][0], axis=0).max()
            if np.linalg.norm(out[near][0] - out[far][0], axis=1).mean() < 0.3 * size:
                t = camera(st, vw, k)[2]
                w = posed_joints(skin, st, k) @ t
                del out[far if w[skin.joint["left_hand"]] > w[skin.joint["right_hand"]] else near]
    return out
