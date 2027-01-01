"""Mannequin-guided 10-view MiniMax H3 turnaround runner for the 12-character cohort.

Strict guardrails:
  - Reads ALL character ages/descriptions from `scripts/cohort_h3_manifest.py` ONLY
    (never reads `workspace/playground/ciara/project.json`).
  - Uses one neutral grey mannequin rendered from all 10 angles in `workspace/turnaround-mannequin/`.
  - Generates a hairless, nude hero baseline (`refs/hero_nude_baseline.png`) WITHOUT the mannequin
    for the same-body width check (neck, waist, hip within ±3%).
  - Strictly enforces the non-overridable turnaround check (`scripts/check_turnaround_set.py` /
    `audit_project_turnaround`). Failing sets are NEVER exported or sculpted.
  - Strictly NEVER opens, displays, or renders contact/audit sheets for `sealed_holdout` characters.
  - Uses only eligible non-US/non-EU/non-UK/non-KR RunPod datacenters, prefers cheapest Tier-1
    (`NVIDIA A40` $0.59/hr), bounded `stopAt` lease, and stops/terminates the pod cleanly on exit
    (unless `--keep-pod` is passed during active tuning).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(Path(__file__).resolve().parent)
# Avoid scripts/profile.py shadowing stdlib `profile` when torch/scipy imports it.
sys.path = [p for p in sys.path if str(Path(p).resolve()) != SCRIPTS_DIR] if sys.path else []
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_turnaround_mannequin import build_fitted_character_mannequin
from scripts.cohort_h3_manifest import COHORT_11, COHORT_BY_SLUG, CohortCharacterSpec
from scripts.generate_cohort_h3_runpod import (
    _discover_local_playground_ports,
    _mask_width_height_metrics,
)
from thrum_pipeline.playground.models import (
    CharacterDNA,
    GenerationRecord,
    utc_now_iso,
)
from thrum_pipeline.playground.prompt_engine import compile_prompt
from thrum_pipeline.playground.providers import GenerationJobInput, MiniMaxH3RunPodProvider
from thrum_pipeline.playground.reference_audit import audit_project_turnaround
from thrum_pipeline.playground.runpod_client import (
    BOOTSTRAP_STATE,
    TUNNEL_MANAGER,
    _rp_request,
    check_comfy_h3_health,
    create_h3_pod,
    get_runpod_overview,
    pod_lifecycle_action,
    reset_h3_vram,
    start_h3_bootstrap,
    stop_behind,
)
from thrum_pipeline.playground.storage import PlaygroundStore, project_dir
from thrum_pipeline.playground.turnaround_check import (
    check_same_body,
    check_same_pose,
    check_turnaround_set,
)

ELIGIBLE_DC_PREFIXES = ("CA-", "EUR-NO-", "EUR-IS-", "AP-JP-", "OC-AU-")
OWN_POD_PREFIXES = ("thrum-h3-mannequin", "orla-turn")
EXISTING_A40_PODS = ("4d7n65hufal8d1", "ooz3munom2ogxi")
MANNEQUIN_DIR = ROOT / "workspace" / "turnaround-mannequin"
CIARA_HERO_PATH = ROOT / "workspace" / "playground" / "ciara" / "generations" / "confirm" / "front_gen-e505fe9b.png"

# Generation order requested by user:
# 1. front, 2. front_east (right 45°), 3. every other angle.
VIEW_GEN_ORDER: tuple[str, ...] = (
    "front",
    "front_east",
    "front_west",
    "east",
    "west",
    "back_east",
    "back_west",
    "back",
    "above",
    "below",
)

SHEET_ORDER: tuple[str, ...] = (
    "front",
    "front_east",
    "front_west",
    "east",
    "west",
    "back_east",
    "back_west",
    "back",
    "above",
    "below",
)

# Canonical pose description — MUST be included VERBATIM and UNCHANGED in every view prompt.
POSE_DESC = (
    "Standing upright and perfectly still, feet flat and parallel slightly wider than hip width, head level aligned with the torso, "
    "arms angled slightly outward and forward clear of the sides of the torso with nearly straight relaxed elbows, "
    "palms open facing forward with all five fingers relaxed and separated."
)

STUDIO_OPTICS_DESC = (
    "Shot on an 85 mm lens at f/8 in soft, even, symmetrical wrap-around neutral 5500K daylight studio lighting, "
    "preserving exact natural unretouched skin colour, neutral balanced white balance, matte cheeks with subtle natural "
    "warmth variation matching <Picture 1>, against an empty, uniformly bright pure white seamless studio background."
)

# Per-view explicit positive camera-angle cues: (short_cam, detail_cam, is_rear)
VIEW_CAMERA_SPECS: dict[str, tuple[str, str, bool]] = {
    "front": (
        "a direct 0-degree front angle facing straight toward the camera",
        "Both eyes are open looking straight toward the camera.",
        False,
    ),
    "front_east": (
        "a 45-degree front-right three-quarter angle (showing their front and right side together, facing diagonally toward image right)",
        "Their body, head, nose, and level gaze all point straight along the diagonal toward image right at 45 degrees from the camera, matching the exact rotation and limb positions of <Subject 2>. Keep both shoulders level and hold both elbows and open wrists at the exact same vertical height relative to the waist as in <Picture 1> and <Subject 2>.",
        False,
    ),
    "front_west": (
        "a 45-degree front-left three-quarter angle (showing their front and left side together, facing diagonally toward image left)",
        "Their body, head, nose, and level gaze all point straight along the diagonal toward image left at 45 degrees from the camera, matching the exact rotation and limb positions of <Subject 2>. Keep both shoulders level and hold both elbows and open wrists at the exact same vertical height relative to the waist as in <Picture 1> and <Subject 2>.",
        False,
    ),
    "east": (
        "a pure 90-degree right side profile angle (facing horizontally straight toward image right)",
        "Only their right side is toward the camera: their right ear, right cheek, nose silhouette, right shoulder, side of the ribcage, waist, hip, buttock, and right leg silhouette appear in exact side profile facing straight toward image right, with both arms angled slightly forward ahead of the torso matching <Subject 2>. Keep the shoulder level and hold the elbow and open wrist forward at the exact same vertical height relative to the waist and torso as in <Picture 1> and <Subject 2>, never dropping the arm straight down beside the hip.",
        False,
    ),
    "west": (
        "a pure 90-degree left side profile angle (facing horizontally straight toward image left)",
        "Only their left side is toward the camera: their left ear, left cheek, nose silhouette, left shoulder, side of the ribcage, waist, hip, buttock, and left leg silhouette appear in exact side profile facing straight toward image left, with both arms angled slightly forward ahead of the torso matching <Subject 2>. Keep the shoulder level and hold the elbow and open wrist forward at the exact same vertical height relative to the waist and torso as in <Picture 1> and <Subject 2>, never dropping the arm straight down beside the hip.",
        False,
    ),
    "back_east": (
        "a 135-degree rear-right three-quarter angle (viewed from behind and to the right, facing diagonally away toward image right)",
        "Their body and head face diagonally away toward image right showing the back of their smooth bald skull, back of their right ear, rear right shoulder blade, spine, right flank, buttocks, and heels matching <Subject 2>.",
        True,
    ),
    "back_west": (
        "a 135-degree rear-left three-quarter angle (viewed from behind and to the left, facing diagonally away toward image left)",
        "Their body and head face diagonally away toward image left showing the back of their smooth bald skull, back of their left ear, rear left shoulder blade, spine, left flank, buttocks, and heels matching <Subject 2>.",
        True,
    ),
    "back": (
        "a direct 180-degree rear angle facing straight away from the camera",
        "Showing the back of their smooth bald skull, both ears from behind, shoulder blades, spine, lower back, buttocks, calves, and heels matching <Subject 2>.",
        True,
    ),
    "above": (
        "a high front-above angle looking downward from 28 degrees elevation",
        "Camera positioned high above looking downward; because the camera is above their level head, their eyes appear cast downward toward the lower edge of the frame as they gaze horizontally straight ahead.",
        False,
    ),
    "below": (
        "a low front-below angle looking upward from 22 degrees below",
        "Camera positioned low looking upward; standing flat on an invisible horizontal plane in a pure white void so both flat bare soles and the underside of the chin are clearly visible while the head stays level gazing horizontally above the camera.",
        False,
    ),
}


UNDERWEAR = {
    "female": "a plain matte mid-grey seamless full-coverage bra top and matching high-waisted briefs",
    "male": "plain matte mid-grey seamless trunks",
}


def in_underwear(prompt: str, frame: str) -> str:
    """The same prompt with the person in plain grey base underwear, for experiments that will be looked at."""
    wear = UNDERWEAR["male" if frame.strip().lower() == "male" else "female"]
    for old, new in (
        ("and nude, with natural bare skin", f"and wear only {wear}"),
        ("nude with natural bare skin", f"wearing only {wear}"),
        ("bald nude ", "bald "),
    ):
        prompt = prompt.replace(old, new)
    if wear not in prompt:
        prompt += f" They wear only {wear}, exactly as in <Picture 1>."
    if frame.strip().lower() != "male":
        prompt += " The bra top has wide shoulder straps and a wide closed band across the back, and it looks the same from every side."
    if "nude" in prompt.lower():
        raise ValueError("An underwear prompt still asks for a nude figure")
    return prompt


def build_baseline_prompt(spec: CohortCharacterSpec | None = None) -> str:
    complexion_note = ""
    if spec is not None:
        parts_c = []
        if spec.ancestry_complexion.strip():
            parts_c.append(f"complexion: {spec.ancestry_complexion.strip()}")
        if spec.distinctive_marks.strip():
            parts_c.append(f"distinctive skin features: {spec.distinctive_marks.strip()}")
        if parts_c:
            complexion_note = f" ({'; '.join(parts_c)})"
    return (
        f"Show the exact same person from <Picture 1>{complexion_note} in the exact same standing pose, camera angle, and framing, "
        "as a full-length colour studio photo. They are completely hairless, with a smooth bald scalp and both ears bare, "
        "and nude, with natural bare skin. Keep their face, eyes open, exact natural skin tone, undertone, every distinctive "
        "skin mark, and body proportions exactly as in <Picture 1>. " + STUDIO_OPTICS_DESC
    )


def build_front_prompt(
    spec: CohortCharacterSpec,
    *,
    from_baseline: bool = True,
    extra_clause: str = "",
) -> str:
    _short_cam, detail_cam, _is_rear = VIEW_CAMERA_SPECS["front"]
    trait_bits = [spec.build.strip()]
    if spec.ancestry_complexion.strip():
        trait_bits.append(f"complexion: {spec.ancestry_complexion.strip()}")
    if spec.distinctive_marks.strip():
        trait_bits.append(f"distinctive skin features: {spec.distinctive_marks.strip()}")
    trait_str = "; ".join(trait_bits)
    if from_baseline:
        parts = [
            f"The bald nude {spec.age}-year-old person in <Picture 1> is <Subject 1> ({trait_str}).",
            "The standing pose, stance, and camera angle of the grey mannequin in <Picture 2> is <Subject 2>.",
            "The target image is a single unretouched full-length colour studio photo of <Subject 1> photographed from "
            "a direct 0-degree front angle facing straight toward the camera, matching the exact full-body pose and stance of <Subject 2>.",
            "<Subject 1> is partially preserved: their exact facial identity, head shape, neck thickness, shoulder width, chest, "
            "waist width, hip width, leg thickness, exact natural skin tone, undertone, and every distinctive skin mark remain "
            "unchanged from <Picture 1> while their full-body standing pose (arms, hands, legs, and feet) changes to match <Subject 2>.",
        ]
    else:
        parts = [
            f"The {spec.age}-year-old person in <Picture 1> is <Subject 1> ({trait_str}).",
            "The standing pose, stance, and camera angle of the grey mannequin in <Picture 2> is <Subject 2>.",
            "The target image is a single unretouched full-length colour studio photo of <Subject 1> photographed from "
            "a direct 0-degree front angle facing straight toward the camera, completely hairless with a smooth bald scalp "
            "and bare ears, nude with natural bare skin, matching the exact full-body pose and stance of <Subject 2>.",
            "<Subject 1> is partially preserved: their exact facial identity, head shape, neck thickness, shoulder width, chest, "
            "waist width, hip width, leg thickness, exact natural skin tone, undertone, and every distinctive skin mark remain "
            "unchanged from <Picture 1> while hair, clothing, and their full-body standing pose change to match <Subject 2>.",
        ]
    parts.append(
        "<Picture 2> (pose and angle guidance): attribute_transfer - transfer only the standing pose, "
        "leg stance, lowered outward-forward arm position, open splayed hands, and camera angle of <Subject 2> onto "
        "<Subject 1>; preserve the exact body proportions, complexion, and neutral colour of <Subject 1> from <Picture 1>."
    )
    if extra_clause:
        parts.append(extra_clause.strip())
    parts.append(POSE_DESC)
    parts.append(detail_cam)
    parts.append(STUDIO_OPTICS_DESC)
    return " ".join(parts)


def _join_pic_tags(count: int) -> str:
    tags = [f"<Picture {i}>" for i in range(1, count + 1)]
    if len(tags) == 1:
        return tags[0]
    if len(tags) == 2:
        return f"{tags[0]} and {tags[1]}"
    return ", ".join(tags[:-1]) + f", and {tags[-1]}"


def _progressive_extra_views(view_id: str) -> tuple[str, ...]:
    """Strategic already-made anchor views for progressive multi-ref (cites each explicitly per edit-en.txt)."""
    return {
        "front_east": (),
        "front_west": (),
        "east": ("front_east",),
        "west": ("front_west",),
        "back_east": ("front_east", "east"),
        "back_west": ("front_west", "west"),
        "back": ("east", "west"),
        "above": ("front_east", "front_west"),
        "below": ("front_east", "front_west"),
    }.get(view_id, ())


def build_other_view_prompt(
    spec: CohortCharacterSpec,
    view_id: str,
    *,
    mannequin_pic_idx: int = 2,
    extra_ref_note: str = "",
    extra_clause: str = "",
) -> str:
    short_cam, detail_cam, is_rear = VIEW_CAMERA_SPECS[view_id]
    n_identity_pics = max(1, mannequin_pic_idx - 1)
    pic_list = _join_pic_tags(n_identity_pics)
    use_back_profile = bool(
        getattr(spec, "back_profile", "").strip()
        and view_id in ("front_east", "front_west", "east", "west", "back_east", "back_west", "back", "above", "below")
    )
    trait_bits = [spec.build.strip()]
    if use_back_profile:
        trait_bits.append(spec.back_profile.strip())
    if spec.ancestry_complexion.strip():
        trait_bits.append(f"complexion: {spec.ancestry_complexion.strip()}")
    if spec.distinctive_marks.strip():
        trait_bits.append(f"distinctive skin features: {spec.distinctive_marks.strip()}")
    trait_summary = "; ".join(trait_bits)
    subj_intro = (
        f"The bald nude {spec.age}-year-old person shown from multiple angles in {pic_list} is <Subject 1> ({trait_summary})."
        if n_identity_pics > 1
        else f"The bald nude {spec.age}-year-old person in <Picture 1> is <Subject 1> ({trait_summary})."
    )
    keep_clause = (
        "<Subject 1> is partially preserved: their exact head shape, ears, neck thickness, shoulder width, spine, "
        f"waist width, hip width, leg shape, exact natural skin tone, undertone, and every distinctive skin mark remain unchanged while the camera rotates to {short_cam}."
        if is_rear
        else "<Subject 1> is partially preserved: their exact facial identity, head shape, neck thickness, shoulder width, chest, "
        f"waist width, hip width, leg shape, exact natural skin tone, undertone, and every distinctive skin mark remain unchanged while the camera rotates to {short_cam}."
    )
    parts = [
        subj_intro,
        f"The camera angle, body rotation, and pose of the grey mannequin in <Picture {mannequin_pic_idx}> is <Subject 2>.",
        f"The target image is a single unretouched full-length colour studio photo of <Subject 1> photographed from {short_cam}, "
        "matching the exact rotation and pose of <Subject 2>.",
        keep_clause,
        f"<Picture {mannequin_pic_idx}> (pose and angle guidance): attribute_transfer - transfer only the camera angle, "
        "body rotation, and limb pose of <Subject 2> onto <Subject 1>; where the two builds differ, the body proportions and complexion of <Subject 1> remain.",
    ]
    if extra_ref_note:
        parts.append(extra_ref_note.strip())
    if extra_clause:
        parts.append(extra_clause.strip())
    parts.append(detail_cam)
    parts.append(POSE_DESC)
    parts.append(STUDIO_OPTICS_DESC)
    return " ".join(parts)


# Exact 3D posed mannequin front MediaPipe joint heights at 1.7 m (from a26_f25_t-80_b5).
# Used in Step 1 (`front`) only to reject duds that stayed glued to the hero's old arm pose.
MANNEQUIN_ELBOW_Y_MM = 551.5
MANNEQUIN_WRIST_Y_MM = 708.0
FRONT_ELBOW_TOL_MM = 22.0
FRONT_WRIST_TOL_MM = 75.0


def _pad_image_to_target_fill(src_path: Path, dst_path: Path, target_fill: float = 0.803) -> Path:
    """White-composite backdrop to #FFFFFF, uniformly scale and center person matching mannequin height fill."""
    import cv2 as _cv2
    from thrum_pipeline.playground.turnaround_check import _load_rgb, segment_person_silhouette

    rgb = _load_rgb(src_path)
    h, w = rgb.shape[:2]
    mask, _res = segment_person_silhouette(rgb)
    ys, xs = np.nonzero(mask)
    if len(ys) < 100:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(src_path.read_bytes())
        return dst_path

    # Cleanly remove any tinted/vignetted backdrop or floor shadow while leaving 100% of person pixels intact.
    dil = _cv2.dilate(mask.astype(np.uint8), _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32)
    alpha = _cv2.GaussianBlur(dil, (0, 0), 1.2)
    alpha = np.where(mask, 1.0, alpha)
    clean_rgb = np.clip(rgb.astype(np.float32) * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None]), 0, 255).astype(np.uint8)

    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    bh = max(1.0, float(y1 - y0))
    bw = max(1.0, float(x1 - x0))
    scale = min((target_fill * h) / bh, (0.88 * w) / bw)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = _cv2.INTER_AREA if scale < 1.0 else _cv2.INTER_CUBIC
    resized = _cv2.resize(clean_rgb, (nw, nh), interpolation=interp)

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    cx_src = 0.5 * (x0 + x1) * scale
    cy_src = 0.5 * (y0 + y1) * scale
    ox = int(round(0.5 * w - cx_src))
    oy = int(round(0.5 * h - cy_src))

    sx0 = max(0, -ox)
    sy0 = max(0, -oy)
    sx1 = min(nw, w - ox)
    sy1 = min(nh, h - oy)
    dx0 = max(0, ox)
    dy0 = max(0, oy)
    canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = resized[sy0:sy1, sx0:sx1]

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(dst_path)
    return dst_path


def _measure_bare_skin_lab(rgb: np.ndarray, *, clothed_hero: bool = False) -> tuple[float, float, float] | None:
    """Return median OpenCV CIELAB (L, a, b) on bare skin interior."""
    import cv2 as _cv2
    from thrum_pipeline.playground.turnaround_check import segment_person_silhouette

    mask, _res = segment_person_silhouette(rgb)
    ys = np.nonzero(mask)[0]
    if len(ys) < 100:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    bh = max(1.0, float(y1 - y0))
    yy = np.arange(rgb.shape[0])[:, None]
    if clothed_hero:
        band = ((yy >= y0 + 0.04 * bh) & (yy <= y0 + 0.11 * bh)) | ((yy >= y0 + 0.68 * bh) & (yy <= y0 + 0.88 * bh))
    else:
        band = (yy >= y0 + 0.05 * bh) & (yy <= y0 + 0.88 * bh)
    m_er = (_cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & band
    if int(m_er.sum()) < 80:
        m_er = mask & band
    lab = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2LAB).astype(np.float32)
    fg = lab[m_er]
    if len(fg) < 50:
        return None
    sk = ((fg[:, 1] - 128.0) > 2.0) & (fg[:, 0] > 25.0)
    if int(sk.sum()) >= 50:
        fg = fg[sk]
    return float(np.median(fg[:, 0])), float(np.median(fg[:, 1])), float(np.median(fg[:, 2]))


_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _to_linear(rgb: np.ndarray) -> np.ndarray:
    """Light, as the lamp and lens add and multiply it, from 8-bit or 0-255 float sRGB."""
    f = np.asarray(rgb, np.float32) / 255.0
    return np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _to_srgb8(light: np.ndarray) -> np.ndarray:
    f = np.clip(light, 0.0, 1.0)
    return np.rint(np.where(f <= 0.0031308, f * 12.92, 1.055 * f ** (1 / 2.4) - 0.055) * 255.0).astype(np.uint8)


def _off_white(rgb: np.ndarray) -> np.ndarray:
    """1 on the person, falling to 0 on the pure white backdrop, so that the backdrop is never touched."""
    w = np.clip((242.0 - rgb.min(axis=2).astype(np.float32)) / 24.0, 0.0, 1.0)
    return (w * w * (3.0 - 2.0 * w))[..., None]


def _calibrate_png_bytes_to_hero_skin(
    png_bytes: bytes,
    hero_skin_lab: tuple[float, float, float] | None,
) -> bytes:
    """Undo H3's per-hop colour and brightness shift on the person while leaving #FFFFFF untouched.

    The correction multiplies the light, like an exposure and white balance setting. Taking a constant off the lightness
    instead, as this once did, darkens shadows more than lit skin: 0.1 to 0.2 stops deeper at every hop.
    """
    if hero_skin_lab is None:
        return png_bytes
    import io as _io
    import cv2 as _cv2

    with Image.open(_io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"))
    src_lab = _measure_bare_skin_lab(rgb, clothed_hero=False)
    if src_lab is None:
        return png_bytes

    def light(lab: tuple[float, float, float]) -> np.ndarray:
        px = np.array([[[lab[0] * 100.0 / 255.0, lab[1] - 128.0, lab[2] - 128.0]]], np.float32)
        return np.maximum(_to_linear(_cv2.cvtColor(px, _cv2.COLOR_LAB2RGB)[0, 0] * 255.0), 1e-4)

    ref, src = light(hero_skin_lab), light(src_lab)
    stops = float(np.clip(0.65 * np.log2((ref @ _LUMA) / (src @ _LUMA)), -1.0, 1.0))
    tint = np.clip(0.92 * np.log2((ref / (ref @ _LUMA)) / (src / (src @ _LUMA))), -0.5, 0.5)
    gain = 2.0**tint
    gain *= 2.0**stops * (src @ _LUMA) / ((src * gain) @ _LUMA)

    buf = _io.BytesIO()
    Image.fromarray(_to_srgb8(_to_linear(rgb) * (1.0 + _off_white(rgb) * (gain - 1.0)))).save(buf, format="PNG")
    return buf.getvalue()


SAMPLER = "lcm"  # every set so far; `--sampler euler` keeps more skin texture in pictures made from words alone

# How coarsely light is evened, as a share of body height: about 5 cm, so that skin marks smaller than that stay as they are.
EVEN_LIGHT_BLUR = 0.03


def _even_side_light(png_bytes: bytes) -> bytes:
    """Light a front picture from both sides alike, as if the same lamps also stood mirrored on the other side.

    H3 copies the side light of <Picture 1> into every view, from the same side of the frame even seen from behind. No
    lamp does that, so a key light in the casting picture spoils the whole set. A body has the same skin left and right,
    so what differs between the mirrored halves, once blurred, is light.
    """
    import io as _io
    import cv2 as _cv2
    from thrum_pipeline.playground.turnaround_check import segment_person_silhouette

    with Image.open(_io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"))
    mask, _res = segment_person_silhouette(rgb)
    ys = np.nonzero(mask)[0]
    if len(ys) < 100:
        return png_bytes
    y0, tall = int(ys.min()), float(np.ptp(ys))
    k = max(1, round(rgb.shape[0] / 600))
    light = _to_linear(rgb)

    def small(a: np.ndarray) -> np.ndarray:
        return _cv2.resize(a.astype(np.float32), None, fx=1 / k, fy=1 / k, interpolation=_cv2.INTER_AREA)

    def blur(a: np.ndarray) -> np.ndarray:
        return _cv2.GaussianBlur(a, (0, 0), EVEN_LIGHT_BLUR * tall / k)

    body = small(mask)
    h, w = body.shape
    rows = body[int((y0 + 0.2 * tall) / k) : int((y0 + 0.95 * tall) / k)] > 0.5
    middle = float(np.median([np.nonzero(r)[0][[0, -1]].mean() for r in rows if r.any()]))

    def mirrored(a: np.ndarray) -> np.ndarray:
        return _cv2.warpAffine(a, np.float32([[-1, 0, 2 * middle], [0, 1, 0]]), (w, h))

    share = blur(body)
    level = blur(small((light @ _LUMA) * mask)) / np.maximum(share, 1e-3)
    both = np.minimum(share, mirrored(share))
    ratio = np.log2(np.maximum(mirrored(level), 1e-4) / np.maximum(level, 1e-4))
    ratio = blur(ratio * both) / np.maximum(blur(both), 1e-3) * np.clip(both / 0.15, 0.0, 1.0)
    gain = np.clip((1.0 + 2.0**ratio) / 2.0, 0.5, 2.0).astype(np.float32)
    gain = _cv2.resize(gain, (rgb.shape[1], rgb.shape[0]), interpolation=_cv2.INTER_CUBIC)[..., None]

    buf = _io.BytesIO()
    Image.fromarray(_to_srgb8(light * (1.0 + _off_white(rgb) * (gain - 1.0)))).save(buf, format="PNG")
    return buf.getvalue()


def _is_grey_mannequin_collapse(img_path: Path) -> bool:
    """Detect when H3 literally copied the neutral grey mannequin instead of rendering the person."""
    import cv2 as _cv2
    from thrum_pipeline.playground.turnaround_check import _load_rgb, segment_person_silhouette

    rgb = _load_rgb(img_path)
    mask, _res = segment_person_silhouette(rgb)
    if int(mask.sum()) < 500:
        return False
    lab = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2LAB).astype(np.float32)
    fg = lab[mask]
    chroma = np.hypot(fg[:, 1] - 128.0, fg[:, 2] - 128.0)
    return float(np.median(chroma)) < 5.0


def _check_front_matches_mannequin_arms(
    img_path: Path,
    target_elbow_y: float = MANNEQUIN_ELBOW_Y_MM,
    target_wrist_y: float = MANNEQUIN_WRIST_Y_MM,
) -> tuple[bool, float, str]:
    from thrum_pipeline.playground.turnaround_check import _load_rgb, segment_person_silhouette

    rgb = _load_rgb(img_path)
    h, _w = rgb.shape[:2]
    mask, res = segment_person_silhouette(rgb)
    if res is None or not getattr(res, "pose_landmarks", None):
        return False, 999.0, "no_pose_landmarks"
    import numpy as _np

    ys, _xs = _np.nonzero(mask)
    if len(ys) < 100:
        return False, 999.0, "bad_mask"
    y0, y1 = int(ys.min()), int(ys.max())
    bh = max(1.0, float(y1 - y0))
    lms = res.pose_landmarks[0]

    def _y(idx: int) -> float:
        return ((float(lms[idx].y) * h) - y0) / bh * 1700.0

    el_l, el_r = _y(13), _y(14)
    el = 0.5 * (el_l + el_r)
    wr = 0.5 * (_y(15) + _y(16))
    d_el = max(abs(el_l - target_elbow_y), abs(el_r - target_elbow_y))
    d_wr = abs(wr - target_wrist_y)
    el_sym_diff = abs(el_l - el_r)
    el_sym = el_sym_diff <= 18.0
    arms_down = wr > (el + 85.0)
    in_band = (490.0 <= el <= 615.0) and (610.0 <= wr <= 835.0)
    ok = arms_down and el_sym and in_band
    return (
        ok,
        max(d_el, d_wr, el_sym_diff),
        f"elb={el_l:.1f}/{el_r:.1f}(d={d_el:.1f},sym={el_sym_diff:.1f}) wri={wr:.1f}(d={d_wr:.1f}) down={arms_down}",
    )


def mannequin_gap_mm(view_path: Path, mannequin_path: Path) -> float:
    """How far a rendered view strays from the mannequin it was asked to follow: p90 of the outline gap in mm.

    The mirror check says that two views disagree; this says which of them is wrong.
    """
    from thrum_pipeline.playground.turnaround_check import (
        MIRROR_Y_MAX,
        MIRROR_Y_MIN,
        _load_rgb,
        _mask_to_1700_and_edges,
        segment_person_silhouette,
    )

    clay = _load_rgb(mannequin_path).astype(np.int16)
    paper = np.median(np.concatenate([clay[:20].reshape(-1, 3), clay[:, :20].reshape(-1, 3)]), axis=0)
    _n, labels, stats, _c = cv2.connectedComponentsWithStats((np.abs(clay - paper).max(2) > 6).astype(np.uint8))
    clay_mask = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    mask, _pose = segment_person_silhouette(_load_rgb(view_path))
    d = _mask_to_1700_and_edges(mask)[1] - _mask_to_1700_and_edges(clay_mask)[1]
    d = d[MIRROR_Y_MIN : MIRROR_Y_MAX + 1]
    return float(np.percentile(np.abs(d - np.median(d)), 90))


def mirror_excess(pairs: dict[str, dict[str, Any]]) -> float:
    """Total miss over the mirror limits, all pairs together, so that a better view counts even beside a worse pair."""
    return round(
        sum(
            max(0.0, float(p.get("median_mm", 999.0)) / 3.0 - 1.0) + max(0.0, float(p.get("p90_mm", 999.0)) / 12.0 - 1.0)
            for p in pairs.values()
        ),
        2,
    )


_VIEW_MEASURES: dict[tuple[str, int, str], dict[str, Any]] = {}


def measure_view(path: Path, view_id: str) -> dict[str, Any]:
    """All that the pose gate needs from one picture, so that sets can be compared without reading pictures again."""
    from thrum_pipeline.playground.turnaround_check import (
        _load_rgb,
        _mask_to_1700_and_edges,
        check_same_pose,
        segment_person_silhouette,
    )

    key = (str(path), path.stat().st_mtime_ns, view_id)
    if key not in _VIEW_MEASURES:
        rep = check_same_pose({view_id: path})
        mask, _pose = segment_person_silhouette(_load_rgb(path))
        _VIEW_MEASURES[key] = {
            "edges": _mask_to_1700_and_edges(mask)[1],
            "sound": not rep["margin_failures"] and rep["backdrop"]["passed"],
            "chin": rep["chin"]["y_mm"].get(view_id),
            **{(j, s): rep[j][f"{s}_y_mm"].get(view_id) for j in ("elbows", "wrists") for s in ("left", "right")},
        }
    return _VIEW_MEASURES[key]


def best_combination(pool: dict[str, list[dict[str, Any]]], keep_pairs: int = 8) -> dict[str, int]:
    """The candidate of each view (as an index into `pool`) that together miss the pose limits by the least.

    Each opposite pair is judged alone for its outline, so only the best few of each pair go into the full search,
    which adds the chin, elbow and wrist heights that tie all the views together.
    """
    from thrum_pipeline.playground.turnaround_check import (
        HARD_THRESHOLDS as limit,
        MIRROR_PAIRS,
        compare_mirrored_outlines,
        evaluate_limb_heights,
    )

    options: list[list[tuple[float, dict[str, int]]]] = []
    for a, b in MIRROR_PAIRS:
        found = []
        for i, x in enumerate(pool[a]):
            for j, y in enumerate(pool[b]):
                miss = mirror_excess({"pair": compare_mirrored_outlines(x["edges"], y["edges"])})
                found.append((miss + 100.0 * (2 - x["sound"] - y["sound"]), {a: i, b: j}))
        options.append(sorted(found, key=lambda o: o[0])[:keep_pairs])

    best: tuple[float, dict[str, int]] = (float("inf"), {})
    for combo in itertools.product(*options):
        miss = sum(o[0] for o in combo)
        if miss >= best[0]:
            continue
        pick = {v: i for o in combo for v, i in o[1].items()}
        chosen = {v: pool[v][i] for v, i in pick.items()}
        chins = [m["chin"] for m in chosen.values() if m["chin"] is not None]
        if len(chins) > 1:
            miss += max(0.0, (max(chins) - min(chins)) / limit["chin_spread_mm"] - 1.0)
        for joint, name in (("elbows", "elbow"), ("wrists", "wrist")):
            sides = [{v: m[joint, s] for v, m in chosen.items() if m[joint, s] is not None} for s in ("left", "right")]
            spread, front_side = limit[f"{name}_spread_mm"], limit[f"{name}_front_side_mm"]
            got = evaluate_limb_heights(*sides, spread, front_side)
            for k, lim in (("left_spread_mm", spread), ("right_spread_mm", spread), ("front_vs_side_mm", front_side)):
                miss += 10.0 if got[k] is None else max(0.0, got[k] / lim - 1.0)
        if miss < best[0]:
            best = (miss, pick)
    return best[1]


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def _assemble_derived_refs(
    vid: str,
    view_paths: dict[str, Path],
    mannequin_path: Path,
    extra_ref_mode: str,
) -> tuple[list[Path], list[str], str]:
    front_p = view_paths["front"]
    refs: list[Path] = [front_p]
    roles: list[str] = ["anchor_front"]
    extra_ref_note = ""
    if extra_ref_mode == "progressive":
        for ev in _progressive_extra_views(vid):
            if ev in view_paths and view_paths[ev].is_file():
                refs.append(view_paths[ev])
                roles.append(f"anchor_{ev}")
    elif extra_ref_mode == "back_anchor" and vid in ("back_east", "back_west") and "back" in view_paths:
        refs.append(view_paths["back"])
        roles.append("anchor_back")
        extra_ref_note = (
            "Also keep the exact rear skin tone, shoulders, spine, and back proportions from <Picture 2> "
            "while rotating to the angle shown in <Picture 3>."
        )
    refs.append(mannequin_path)
    roles.append("pose_guide")
    return refs, roles, extra_ref_note


def _ensure_project_from_manifest(spec: CohortCharacterSpec, store: PlaygroundStore, *, underwear: bool = False):
    # Experiments live in a project of their own, so they can never replace or export an approved set.
    char_id = f"cohort_{spec.slug}" + ("_underwear" if underwear else "")
    pdir = project_dir(char_id)
    if (pdir / "project.json").is_file():
        proj = store.load(char_id)
    else:
        proj = store.create(
            spec.name,
            char_id=char_id,
            dna_override=spec.to_dna_dict(),
            character_group=spec.slug,
            character_name=spec.name,
        )
    proj.dna = CharacterDNA.from_dict(spec.to_dna_dict())
    proj.active_provider = "minimax_h3"
    proj.active_coverage = "unobstructed_anatomy"
    store.save(proj)
    return proj, pdir


def ensure_hero_front(
    spec: CohortCharacterSpec,
    store: PlaygroundStore,
    provider: MiniMaxH3RunPodProvider,
    endpoint_url: str,
    *,
    quality_tier: str = "confirm",
    force: bool = False,
) -> Path:
    if spec.slug == "ciara":
        if not CIARA_HERO_PATH.is_file():
            raise FileNotFoundError(f"Missing Ciara hero front: {CIARA_HERO_PATH}")
        return CIARA_HERO_PATH

    proj, pdir = _ensure_project_from_manifest(spec, store)
    hero_path = pdir / "refs" / "casting_studio_grey_front.png"
    if hero_path.is_file() and not force:
        return hero_path

    # Holdouts (or missing dev heroes): generate casting studio grey front from manifest ONLY.
    comp_cast = compile_prompt(
        proj,
        provider_id="minimax_h3",
        stage="explore",
        view_id="front",
        pose_preset=spec.pose_preset,
        coverage_mode="minimal_neutral_cover",
        framing="full_body",
        include_studio_wear=True,
        reference_bindings=[],
    )
    cast_prompt = (
        "Full-length studio casting photograph on an empty uninterrupted uniformly bright pure white seamless "
        "background, generous empty white margin above the head, below both bare feet, and outside both "
        "outstretched open hands. " + comp_cast.positive
    )
    cfg = {"endpoint_url": endpoint_url, "sampler": SAMPLER}
    best_out = None
    best_score = float("inf")
    best_seed = int(spec.base_seed)
    for attempt in range(3):
        seed_c = int(spec.base_seed + 50 * attempt)
        req_c = GenerationJobInput(
            prompt=cast_prompt,
            negative_prompt="",
            framing="full_body",
            quality_tier=quality_tier,
            seed=seed_c,
            view_id="front",
            stage="explore",
            coverage_mode="minimal_neutral_cover",
            reference_paths=[],
            reference_roles=[],
            dna_summary=proj.dna.to_dict(),
        )
        t0 = time.monotonic()
        out_c = provider.generate(req_c, cfg)
        dur = time.monotonic() - t0
        tmp_p = pdir / "refs" / "_tmp_hero.png"
        tmp_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p.write_bytes(out_c.png_bytes)
        met = _mask_width_height_metrics(tmp_p)
        tmp_p.unlink(missing_ok=True)
        uncropped = (met["fg_h"] < 0.955 * float(out_c.height)) and (met["fg_w"] < 0.935 * float(out_c.width))
        ok = uncropped and (met["armpit_gap_px"] >= 16.0)
        score = abs(met["fg_h"] / max(1.0, float(out_c.height)) - 0.80) + (0.5 if not uncropped else 0.0)
        if best_out is None or (ok and best_score > 0.0) or (not ok and score < best_score):
            best_out = out_c
            best_seed = seed_c
            best_score = 0.0 if ok else score
        print(
            f"  [{spec.slug}/hero_cast ] attempt {attempt+1}/3 seed={seed_c} "
            f"h_ratio={met['fg_h']/max(1.0, float(out_c.height)):.2f} gap={int(met['armpit_gap_px'])} "
            f"ok={ok} ({dur:.1f}s)",
            flush=True,
        )
        if ok:
            break
    assert best_out is not None
    hero_path.parent.mkdir(parents=True, exist_ok=True)
    hero_path.write_bytes(best_out.png_bytes)
    print(f"  [{spec.slug}/hero_cast ] saved {hero_path.name} seed={best_seed}", flush=True)
    return hero_path


def ensure_nude_baseline(
    spec: CohortCharacterSpec,
    hero_path: Path,
    pdir: Path,
    provider: MiniMaxH3RunPodProvider,
    endpoint_url: str,
    *,
    quality_tier: str = "confirm",
    force: bool = False,
    underwear: bool = False,
) -> Path:
    baseline_path = pdir / "refs" / ("hero_underwear_baseline.png" if underwear else "hero_nude_baseline.png")
    if baseline_path.is_file() and not force:
        return baseline_path
    cfg = {"endpoint_url": endpoint_url, "sampler": SAMPLER}
    prompt = build_baseline_prompt(spec)
    if underwear:
        prompt = in_underwear(prompt, spec.frame)
    seed = int(spec.base_seed + 1000)
    req = GenerationJobInput(
        prompt=prompt,
        negative_prompt="",
        framing="full_body",
        quality_tier=quality_tier,
        seed=seed,
        view_id="front",
        stage="turnaround",
        coverage_mode="unobstructed_anatomy",
        reference_paths=[hero_path],
        reference_roles=["anchor_front"],
        dna_summary=spec.to_dna_dict(),
    )
    t0 = time.monotonic()
    out = provider.generate(req, cfg)
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_bytes(out.png_bytes)
    baseline_path.with_suffix(".json").write_text(
        json.dumps({"seed": seed, "prompt": prompt, "source_hero": str(hero_path), "created_at": utc_now_iso()}, indent=2) + "\n"
    )
    print(f"  [{spec.slug}/baseline  ] {out.width}x{out.height} seed={seed} ({time.monotonic()-t0:.1f}s)", flush=True)
    return baseline_path


def _save_turnaround_view(
    store: PlaygroundStore,
    proj: Any,
    pdir: Path,
    view_id: str,
    out: Any,
    seed: int,
    prompt: str,
    dur: float,
    quality_tier: str,
    mannequin_name: str,
    ref_paths: list[Path],
) -> Path:
    gid = _new_id("gen")
    rel = f"generations/turnaround/{view_id}_{gid}.png"
    dst = pdir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(out.png_bytes)
    sha = hashlib.sha256(out.png_bytes).hexdigest()
    dst.with_suffix(".json").write_text(
        json.dumps(
            {
                "id": gid,
                "view": view_id,
                "seed": seed,
                "prompt": prompt,
                "references": [str(p) for p in ref_paths],
                "mannequin": mannequin_name,
                "duration_s": round(dur, 2),
                "sha256": sha,
                "created_at": utc_now_iso(),
            },
            indent=2,
        )
        + "\n"
    )
    rec = GenerationRecord(
        id=gid,
        character_id=proj.id,
        stage="turnaround",
        framing="full_body",
        view=view_id,
        provider="minimax_h3",
        model=out.model,
        seed=seed,
        seed_locked=True,
        width=out.width,
        height=out.height,
        quality_tier=quality_tier,
        prompt="",
        negative_prompt="",
        compiled_prompt=prompt,
        pose_preset="mannequin_open_forward",
        coverage_mode="unobstructed_anatomy",
        look_id=None,
        reference_ids=[],
        guide_used=mannequin_name,
        image_relpath=rel,
        sha256=sha,
        duration_s=round(dur, 2),
        pinned_turnaround=True,
        provider_meta=out.provider_meta,
        created_at=utc_now_iso(),
    )
    proj.generations.append(rec)
    proj.turnaround_slots[view_id] = gid
    if view_id == "front":
        proj.hero_front_id = gid
    store.save(proj)
    return dst


def write_dev_contact_sheet(
    spec: CohortCharacterSpec,
    view_paths: dict[str, Path],
    check_rep: dict[str, Any],
    out_path: Path,
) -> Path | None:
    if spec.split == "sealed_holdout":
        raise RuntimeError(f"REFUSED: Never write a visual contact sheet for sealed holdout '{spec.slug}'!")
    tw, th = 320, 480
    pad = 8
    cols, rows = 5, 2
    header_h = 56
    W = cols * tw + (cols + 1) * pad
    H = header_h + rows * (th + 24 + pad) + pad
    canvas = Image.new("RGB", (W, H), (242, 244, 247))
    dr = ImageDraw.Draw(canvas)
    st = "PASS" if check_rep.get("passed") else "FAIL"
    hdr_col = (26, 128, 68) if check_rep.get("passed") else (184, 40, 48)
    dr.rectangle([0, 0, W, header_h], fill=(24, 28, 34))
    dr.rectangle([W - 140, 10, W - 12, header_h - 10], fill=hdr_col)
    dr.text((14, 10), f"{spec.name} ({spec.slug}) | {spec.age}y {spec.frame} {spec.height_cm}cm | {spec.diversity_tag}", fill=(242, 245, 250))
    body = check_rep.get("body") or {}
    b_str = (
        f"neck={body['neck']['delta_pct']:+.1f}% waist={body['waist']['delta_pct']:+.1f}% hip={body['hip']['delta_pct']:+.1f}%"
        if "neck" in body
        else "body=n/a"
    )
    pairs = (check_rep.get("pose") or {}).get("mirror", {}).get("pairs", {})
    m_worst = max((p.get("p90_mm", 999.0) for p in pairs.values()), default=999.0)
    dr.text((14, 32), f"Body: {b_str}  |  Worst mirror p90={m_worst:.1f}mm  |  Chin spread={(check_rep.get('pose') or {}).get('chin', {}).get('spread_mm')}mm", fill=(190, 200, 215))
    dr.text((W - 108, 22), st, fill=(255, 255, 255))

    for i, vn in enumerate(SHEET_ORDER):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (th + 24 + pad)
        dr.rectangle([x, y, x + tw, y + 22], fill=(44, 50, 60))
        dr.text((x + 6, y + 5), vn.upper(), fill=(240, 244, 248))
        vp = view_paths.get(vn)
        if vp and vp.is_file():
            im = Image.open(vp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + 24))
        else:
            dr.rectangle([x, y + 24, x + tw, y + 24 + th], fill=(220, 222, 226))
            dr.text((x + 20, y + 220), "MISSING", fill=(180, 30, 40))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _ensure_eligible_pod(
    gpu_id: str,
    lease_minutes: int,
    reuse_pod_id: str = "",
) -> tuple[str, str, bool]:
    lease_capped = min(int(lease_minutes), 360)
    pods_raw = _rp_request("GET", "pods")
    all_pods = pods_raw.get("pods", []) if isinstance(pods_raw, dict) else (pods_raw or [])
    by_id = {str(p.get("id")): p for p in all_pods if isinstance(p, dict)}

    def _dc(p: dict[str, Any]) -> str:
        return str(p.get("dataCenterId") or p.get("datacenter_id") or "")

    def _st(p: dict[str, Any]) -> str:
        return str(p.get("status") or p.get("desiredStatus") or "").upper()

    pod_id = reuse_pod_id.strip()
    is_existing = False
    if pod_id and pod_id in by_id:
        is_existing = True
        dc = _dc(by_id[pod_id])
        if dc and not dc.startswith(ELIGIBLE_DC_PREFIXES):
            raise RuntimeError(f"Pod {pod_id} is in ineligible datacenter '{dc}' (MiniMax H3 license)")
        if _st(by_id[pod_id]) != "RUNNING":
            pod_lifecycle_action(pod_id, "start", lease_minutes=lease_capped)
    else:
        # 1) Reuse already RUNNING eligible pod
        for p in all_pods:
            if not isinstance(p, dict):
                continue
            dc = _dc(p)
            # Only pods made for turnarounds: another job's pod would be bootstrapped over, then stopped on exit.
            if _st(p) == "RUNNING" and dc.startswith(ELIGIBLE_DC_PREFIXES) and str(p.get("name") or "").startswith(OWN_POD_PREFIXES):
                pod_id = str(p["id"])
                is_existing = True
                print(f"[RunPod] Reusing RUNNING eligible pod {pod_id} ({dc})", flush=True)
                break
        # 2) Resume existing warm CA-MTL-1 A40 pod ($0.59/hr)
        if not pod_id:
            for cand_id in EXISTING_A40_PODS:
                if cand_id in by_id:
                    dc = _dc(by_id[cand_id])
                    if dc.startswith(ELIGIBLE_DC_PREFIXES):
                        try:
                            print(f"[RunPod] Resuming warm A40 pod {cand_id} ({dc}, lease={lease_capped}m)...", flush=True)
                            pod_lifecycle_action(cand_id, "start", lease_minutes=lease_capped)
                            pod_id = cand_id
                            is_existing = True
                            break
                        except Exception as exc:
                            print(f"[RunPod] Warm pod {cand_id} unavailable ({exc}); trying next...", flush=True)
        # 3) Create cheapest eligible Tier-1 pod (SECURE + COMMUNITY), then Tier-2 A100 burst, with retries
        if not pod_id:
            GV_DCS = ("CA-MTL-1", "CA-MTL-3", "EUR-IS-2", "EUR-IS-4", "OC-AU-1")
            ALL_ELIGIBLE = (
                "CA-MTL-1", "CA-MTL-3", "EUR-IS-2", "EUR-IS-4", "OC-AU-1",
                "EUR-IS-1", "EUR-IS-3", "EUR-IS-5", "CA-MTL-4", "CA-WPG-1",
                "EUR-NO-1", "EUR-NO-2", "AP-JP-1", "AP-IN-1", "AP-IN-2",
            )
            tier1 = [gpu_id] + [
                g for g in (
                    "NVIDIA A40",
                    "NVIDIA RTX A6000",
                    "NVIDIA L40",
                    "NVIDIA L40S",
                    "NVIDIA RTX 6000 Ada Generation",
                )
                if g != gpu_id
            ]
            tier2 = ["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB"]
            for round_idx in range(6):
                if pod_id:
                    break
                if round_idx > 0:
                    print(f"[RunPod] No eligible GPU in round {round_idx}/6; waiting 30s...", flush=True)
                    time.sleep(30)
                # Try warm pods each round
                for cand_id in EXISTING_A40_PODS:
                    if cand_id in by_id:
                        dc = _dc(by_id[cand_id])
                        if dc.startswith(ELIGIBLE_DC_PREFIXES):
                            try:
                                pod_lifecycle_action(cand_id, "start", lease_minutes=lease_capped)
                                pod_id = cand_id
                                is_existing = True
                                print(f"[RunPod] Resumed warm pod {cand_id} ({dc})", flush=True)
                                break
                            except Exception:
                                pass
                if pod_id:
                    break
                # Try Tier-1 (SECURE with GV -> SECURE no GV -> COMMUNITY no GV) then Tier-2 A100
                for g_try in (*tier1, *tier2):
                    for cloud, dcs, gv, disk in (
                        ("SECURE", GV_DCS, "auto", 100),
                        ("SECURE", ALL_ELIGIBLE, "none", 160),
                        ("COMMUNITY", ALL_ELIGIBLE, "none", 160),
                    ):
                        try:
                            created = create_h3_pod(
                                gpu_id=g_try,
                                datacenter_id="H3_GLOBAL" if gv == "none" else dcs[0],
                                lease_minutes=lease_capped,
                                disk_gb=disk,
                                cloud=cloud,
                                name="thrum-h3-mannequin-10v",
                                global_volume_id=gv,
                            )
                            pod_id = str(created["id"])
                            is_existing = False
                            print(f"[RunPod] Created pod {pod_id} ({g_try}, cloud={cloud}, gv={gv}, disk={disk}GB)", flush=True)
                            break
                        except Exception:
                            pass
                        if gv == "auto":
                            for dc_try in dcs[1:]:
                                try:
                                    created = create_h3_pod(
                                        gpu_id=g_try,
                                        datacenter_id=dc_try,
                                        lease_minutes=lease_capped,
                                        disk_gb=disk,
                                        cloud=cloud,
                                        name="thrum-h3-mannequin-10v",
                                        global_volume_id=gv,
                                    )
                                    pod_id = str(created["id"])
                                    is_existing = False
                                    print(f"[RunPod] Created pod {pod_id} ({g_try}, {dc_try}, cloud={cloud}, gv={gv})", flush=True)
                                    break
                                except Exception:
                                    pass
                        if pod_id:
                            break
                    if pod_id:
                        break
        if not pod_id:
            raise RuntimeError("Could not start or create any eligible non-US/EU Tier-1/Tier-2 RunPod GPU across 6 rounds")

    ep_default = "http://127.0.0.1:18188"
    hc = check_comfy_h3_health(ep_default)
    if hc.get("reachable") and hc.get("has_h3_node"):
        return pod_id, ep_default, is_existing

    print(f"[RunPod] Bootstrapping MiniMax H3 on {pod_id}...", flush=True)
    start_h3_bootstrap(pod_id)
    last_msg = ""
    for _ in range(260):
        snap = BOOTSTRAP_STATE.snapshot()
        phase = str(snap.get("phase") or "")
        msg = str(snap.get("message") or "")
        if msg and msg != last_msg:
            print(f"[Bootstrap/{phase}] {msg}", flush=True)
            last_msg = msg
        if phase == "error":
            raise RuntimeError(f"Bootstrap failed on {pod_id}: {msg}")
        ep = str(snap.get("endpoint_url") or ep_default)
        if phase == "ready":
            hc2 = check_comfy_h3_health(ep)
            if hc2.get("reachable") and hc2.get("has_h3_node"):
                return pod_id, ep, is_existing
        time.sleep(4)
    raise RuntimeError(f"Bootstrap timed out on {pod_id}")


def run_character(
    spec: CohortCharacterSpec,
    store: PlaygroundStore,
    provider: MiniMaxH3RunPodProvider,
    endpoint_url: str,
    *,
    quality_tier: str = "confirm",
    front_extra_clause: str = "",
    other_extra_clause: str = "",
    front_source: str = "hero",  # "hero" | "baseline"
    extra_ref_mode: str = "none",  # "none" | "back_anchor"
    mannequin_mode: str = "fitted",  # "fitted" | "shared"
    front_retries: int = 3,
    view_rerolls: int = 2,
    force_views: set[str] | None = None,
    force_all: bool = False,
    force_baseline: bool = False,
    force_hero: bool = False,
    only_views: set[str] | None = None,
    stop_after_front: bool = False,
    seed_bump: int = 0,
    match_front: bool = True,
    underwear: bool = False,
) -> dict[str, Any]:
    is_sealed = spec.split == "sealed_holdout"
    if underwear:
        if is_sealed:
            raise RuntimeError(f"REFUSED: no experiments on sealed holdout '{spec.slug}'")
        spec = dataclasses.replace(spec, back_profile="")
    proj, pdir = _ensure_project_from_manifest(spec, store, underwear=underwear)

    def _worded(text: str) -> str:
        return in_underwear(text, spec.frame) if underwear else text

    cfg = {"endpoint_url": endpoint_url, "sampler": SAMPLER}

    print(f"\n=== {spec.slug} ({spec.split}, {spec.age}y {spec.frame} {spec.height_cm}cm) ===", flush=True)
    if underwear:
        # Start from the clothed casting picture the character already has, not from a new face.
        cast = project_dir(f"cohort_{spec.slug}") / "refs" / "casting_studio_grey_front.png"
        own = pdir / "refs" / "casting_studio_grey_front.png"
        if cast.is_file() and not own.is_file():
            own.parent.mkdir(parents=True, exist_ok=True)
            own.write_bytes(cast.read_bytes())
    hero_path = ensure_hero_front(spec, store, provider, endpoint_url, quality_tier=quality_tier, force=force_hero)
    from thrum_pipeline.playground.turnaround_check import _load_rgb as _load_rgb_wb

    hero_skin_lab = _measure_bare_skin_lab(_load_rgb_wb(hero_path), clothed_hero=(spec.slug != "ciara"))
    if hero_skin_lab is not None:
        print(
            f"  [{spec.slug}/skin_ref  ] hero Lab({hero_skin_lab[0]*100/255:.1f}, "
            f"{hero_skin_lab[1]-128:+.1f}, {hero_skin_lab[2]-128:+.1f})",
            flush=True,
        )
    baseline_path = ensure_nude_baseline(
        spec, hero_path, pdir, provider, endpoint_url, quality_tier=quality_tier, force=force_baseline, underwear=underwear
    )

    if mannequin_mode == "fitted":
        char_mannequin_dir = build_fitted_character_mannequin(
            baseline_path,
            spec.frame,
            pdir / "refs" / ("mannequin_posed" if match_front else "mannequin"),
            write_sheet=False,
            force=force_baseline,
            match_front=match_front,
        )
    else:
        char_mannequin_dir = MANNEQUIN_DIR

    target_elbow_y = MANNEQUIN_ELBOW_Y_MM
    target_wrist_y = MANNEQUIN_WRIST_Y_MM
    cm_path = char_mannequin_dir / "cameras.json"
    if cm_path.is_file():
        try:
            fm = json.loads(cm_path.read_text()).get("_fit_meta") or {}
            if fm.get("front_elbow_y_mm") is not None:
                target_elbow_y = float(fm["front_elbow_y_mm"])
            if fm.get("front_wrist_y_mm") is not None:
                target_wrist_y = float(fm["front_wrist_y_mm"])
        except Exception:
            pass

    if spec.slug == "ciara":
        base_vs_hero = check_same_body(baseline_path, hero_path)
        print(
            f"  [ciara/baseline_vs_hero] waist={base_vs_hero.get('waist', {}).get('delta_pct')}% "
            f"hip={base_vs_hero.get('hip', {}).get('delta_pct')}% (neck excluded: hero has hair)",
            flush=True,
        )

    gen_by_id = {g.id: g for g in proj.generations}
    view_paths: dict[str, Path] = {}
    for v in VIEW_GEN_ORDER:
        gid = proj.turnaround_slots.get(v)
        if gid and gid in gen_by_id:
            p = pdir / gen_by_id[gid].image_relpath
            if p.is_file():
                view_paths[v] = p

    views_to_run = [v for v in VIEW_GEN_ORDER if (only_views is None or v in only_views)]
    if stop_after_front:
        views_to_run = ["front"]

    for v_idx, vid in enumerate(views_to_run):
        need_force = force_all or (force_views is not None and vid in force_views)
        if vid in view_paths and not need_force:
            print(f"  [{spec.slug}/{vid:10s}] cached ({view_paths[vid].name})", flush=True)
            continue

        mannequin_path = char_mannequin_dir / f"mannequin_{vid}.png"
        if not mannequin_path.is_file():
            raise FileNotFoundError(f"Missing mannequin render: {mannequin_path}")

        if vid == "front":
            if front_source == "baseline":
                framed_baseline = pdir / "refs" / "hero_nude_baseline_framed.png"
                pic1 = _pad_image_to_target_fill(baseline_path, framed_baseline, target_fill=0.803)
                pic1.write_bytes(_even_side_light(_calibrate_png_bytes_to_hero_skin(pic1.read_bytes(), hero_skin_lab)))
            else:
                framed_hero = pdir / "refs" / "hero_framed.png"
                pic1 = _pad_image_to_target_fill(hero_path, framed_hero, target_fill=0.803)
            refs = [pic1, mannequin_path]
            roles = ["anchor_front", "pose_guide"]
            prompt = build_front_prompt(
                spec,
                from_baseline=(front_source == "baseline"),
                extra_clause=front_extra_clause,
            )
            prompt = _worded(prompt)
            best_pack = None
            best_rank = (9, 999.0, 999.0)
            best_both_ok = False
            best_diag = "no_attempts"
            for attempt in range(max(1, front_retries)):
                seed = int(spec.base_seed + 2000 + seed_bump + 101 * attempt)
                req = GenerationJobInput(
                    prompt=prompt,
                    negative_prompt="",
                    framing="full_body",
                    quality_tier=quality_tier,
                    seed=seed,
                    view_id="front",
                    stage="turnaround",
                    coverage_mode="unobstructed_anatomy",
                    reference_paths=refs,
                    reference_roles=roles,
                    dna_summary=spec.to_dna_dict(),
                )
                t0 = time.monotonic()
                out = provider.generate(req, cfg)
                out.png_bytes = _calibrate_png_bytes_to_hero_skin(out.png_bytes, hero_skin_lab)
                dur = time.monotonic() - t0
                tmp_p = pdir / "generations" / "_tmp_front.png"
                tmp_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_p.write_bytes(out.png_bytes)
                bchk = check_same_body(tmp_p, baseline_path)
                pose_ok, pose_err, pose_diag = _check_front_matches_mannequin_arms(
                    tmp_p,
                    target_elbow_y=target_elbow_y,
                    target_wrist_y=target_wrist_y,
                )
                from thrum_pipeline.playground.turnaround_check import _load_rgb, check_backdrop, segment_person_silhouette

                _rgb_f = _load_rgb(tmp_p)
                _mask_f, _ = segment_person_silhouette(_rgb_f)
                bg_chk = check_backdrop(_rgb_f, _mask_f)
                bg_ok = bool(bg_chk["passed"])
                bg_diag = f"bg={bg_chk['min_channel']:.0f}/r={bg_chk['border_range']:.0f}/c={bg_chk['color_cast']:.0f}/sh={bg_chk['below_feet_px']}px"
                tmp_p.unlink(missing_ok=True)
                if "neck" in bchk:
                    max_err = max(
                        abs(bchk["neck"]["delta_pct"]),
                        abs(bchk["waist"]["delta_pct"]),
                        abs(bchk["hip"]["delta_pct"]),
                    )
                    diag = (
                        f"neck={bchk['neck']['delta_pct']:+.2f}% "
                        f"waist={bchk['waist']['delta_pct']:+.2f}% "
                        f"hip={bchk['hip']['delta_pct']:+.2f}%"
                    )
                else:
                    max_err = 999.0
                    diag = f"body_check_err={bchk.get('blocking_reasons')}"
                body_ok = bool(bchk["passed"])
                both_ok = body_ok and pose_ok and bg_ok
                rank = (
                    0 if both_ok else (1 if (body_ok and bg_ok) else (2 if body_ok else 3)),
                    pose_err if body_ok else max_err,
                    max_err,
                )
                print(
                    f"  [{spec.slug}/front     ] try {attempt+1}/{front_retries} seed={seed} "
                    f"src={front_source} {diag} {pose_diag} {bg_diag} body_ok={body_ok} pose_ok={pose_ok} bg_ok={bg_ok} ({dur:.1f}s)",
                    flush=True,
                )
                if rank < best_rank:
                    best_rank = rank
                    best_pack = (out, seed, dur)
                    best_both_ok = both_ok
                    best_diag = f"{diag} {pose_diag} {bg_diag} body_ok={body_ok} pose_ok={pose_ok} bg_ok={bg_ok}"
                if both_ok:
                    break
            assert best_pack is not None
            out, seed, dur = best_pack
            dst = _save_turnaround_view(
                store, proj, pdir, "front", out, seed, prompt, dur, quality_tier, mannequin_path.name, refs
            )
            view_paths["front"] = dst
            gen_by_id = {g.id: g for g in proj.generations}
            if (not best_both_ok) and (not stop_after_front) and (only_views is None):
                reason = (
                    f"Step 1 front failed to satisfy both body (±3%) and pose match "
                    f"after {front_retries} tries: {best_diag}"
                )
                fail_rep: dict[str, Any] = {
                    "passed": False,
                    "step1_fail_fast": True,
                    "blocking_reasons": [reason],
                    "body": check_same_body(dst, baseline_path),
                }
                (pdir / "turnaround_check.json").write_text(json.dumps(fail_rep, indent=2) + "\n")
                print(f"  [{spec.slug}] [FAIL-FAST] {reason}", flush=True)
                return {
                    "slug": spec.slug,
                    "split": spec.split,
                    "passed": False,
                    "audit_passed": False,
                    "exported": False,
                    "step1_fail_fast": True,
                    "check_report": str(pdir / "turnaround_check.json"),
                    "contact_sheet": None,
                    "blocking_reasons": [reason],
                    "audit_blocking": [reason],
                }
            continue

        # Derived view (Step 2 front_east, Step 3 all others)
        refs, roles, extra_ref_note = _assemble_derived_refs(vid, view_paths, mannequin_path, extra_ref_mode)
        prompt = build_other_view_prompt(
            spec,
            vid,
            mannequin_pic_idx=len(refs),
            extra_ref_note=extra_ref_note,
            extra_clause=other_extra_clause,
        )
        prompt = _worded(prompt)
        seed = int(spec.base_seed + 2100 + v_idx + seed_bump)
        req = GenerationJobInput(
            prompt=prompt,
            negative_prompt="",
            framing="full_body",
            quality_tier=quality_tier,
            seed=seed,
            view_id=vid,
            stage="turnaround",
            coverage_mode="unobstructed_anatomy",
            reference_paths=refs,
            reference_roles=roles,
            dna_summary=spec.to_dna_dict(),
        )
        t0 = time.monotonic()
        out = provider.generate(req, cfg)
        out.png_bytes = _calibrate_png_bytes_to_hero_skin(out.png_bytes, hero_skin_lab)
        dur = time.monotonic() - t0
        dst = _save_turnaround_view(
            store, proj, pdir, vid, out, seed, prompt, dur, quality_tier, mannequin_path.name, refs
        )
        view_paths[vid] = dst
        gen_by_id = {g.id: g for g in proj.generations}
        print(
            f"  [{spec.slug}/{vid:10s}] {out.width}x{out.height} seed={seed} nrefs={len(refs)} ({dur:.1f}s)",
            flush=True,
        )

    if stop_after_front:
        bchk = check_same_body(view_paths["front"], baseline_path)
        return {"slug": spec.slug, "split": spec.split, "front_only": True, "body": bchk}

    # Automated check + bounded per-view dud re-rolls (never overwrite a better candidate with a worse one)
    def _rep_score(r: dict[str, Any], views_map: dict[str, Path] | None = None) -> tuple[int, float, float]:
        pose = r.get("pose") or {}
        pairs = (pose.get("mirror") or {}).get("pairs", {})
        total_p90 = round(sum(float(p.get("p90_mm", 999.0)) for p in pairs.values()), 1)
        el = pose.get("elbows") or {}
        wr = pose.get("wrists") or {}
        ch = pose.get("chin") or {}
        lm_exc = (
            max(0.0, float(el.get("left_spread_mm") or 0.0) - 25.0)
            + max(0.0, float(el.get("right_spread_mm") or 0.0) - 25.0)
            + max(0.0, float(el.get("front_vs_side_mm") or 0.0) - 20.0)
            + max(0.0, float(wr.get("left_spread_mm") or 0.0) - 30.0)
            + max(0.0, float(wr.get("right_spread_mm") or 0.0) - 30.0)
            + max(0.0, float(wr.get("front_vs_side_mm") or 0.0) - 25.0)
            + max(0.0, float(ch.get("spread_mm") or 0.0) - 20.0)
        )
        grey_penalty = 0
        if views_map:
            for vn, vp in views_map.items():
                if vn != "front" and vp.is_file() and _is_grey_mannequin_collapse(vp):
                    grey_penalty += 100
        bg_penalty = len((pose.get("backdrop") or {}).get("failures") or []) * 20
        return (len(r.get("blocking_reasons") or []) + grey_penalty + bg_penalty, round(mirror_excess(pairs) + lm_exc / 25.0, 2), total_p90)

    def _landmark_outliers(
        sec: dict[str, Any],
        keys: tuple[str, ...],
        fvs_limit: float,
        spread_limit: float = 25.0,
    ) -> list[str]:
        out_views: list[tuple[float, str]] = []
        side_pairs = (
            ("left_y_mm", "left_spread_mm"),
            ("right_y_mm", "right_spread_mm"),
            ("y_mm", "spread_mm"),
        )
        picked_side = False
        for yk, sk in side_pairs:
            if yk in keys and float(sec.get(sk) or 0.0) > spread_limit:
                d = sec.get(yk) or {}
                if len(d) >= 2:
                    picked_side = True
                    vals = list(d.values())
                    med = float(np.median(vals))
                    for vn, yv in d.items():
                        if vn != "front":
                            out_views.append((abs(float(yv) - med), vn))
        if not picked_side:
            for k in keys:
                d = sec.get(k) or {}
                if len(d) >= 2:
                    med = float(np.median(list(d.values())))
                    for vn, yv in d.items():
                        if vn != "front":
                            out_views.append((abs(float(yv) - med), vn))
        out_views.sort(reverse=True)
        picked: list[str] = []
        for _dist, vn in out_views:
            if vn not in picked:
                picked.append(vn)
            if len(picked) >= 2:
                break
        fvs = sec.get("front_vs_side_mm")
        if fvs is not None and float(fvs) > fvs_limit:
            for sv in ("west", "east"):
                if sv not in picked:
                    picked.append(sv)
        return picked

    OPPOSITE_PARTNER = {
        "front": "back",
        "back": "front",
        "west": "east",
        "east": "west",
        "front_west": "back_east",
        "back_east": "front_west",
        "front_east": "back_west",
        "back_west": "front_east",
    }

    pool_dir = pdir / "generations" / "_reroll_pool"
    cand_pool: dict[str, list[dict[str, Any]]] = {
        vn: [
            {
                "path": vp,
                "out": None,
                "seed": None,
                "prompt": "",
                "dur": 0.0,
                "mannequin": "",
                "refs": [],
            }
        ]
        for vn, vp in view_paths.items()
    }

    def _trim_pool(vn: str, max_len: int = 6) -> None:
        entries = cand_pool.get(vn) or []
        if len(entries) <= max_len:
            return
        active_path = view_paths.get(vn)
        kept: list[dict[str, Any]] = []
        active_entries = [e for e in entries if e["path"] == active_path]
        other_entries = [e for e in entries if e["path"] != active_path]
        keep_other = max(0, max_len - len(active_entries))
        drop_entries = other_entries[:-keep_other] if keep_other > 0 else other_entries
        kept.extend(active_entries)
        kept.extend(other_entries[-keep_other:] if keep_other > 0 else [])
        for de in drop_entries:
            if de["out"] is not None:
                Path(de["path"]).unlink(missing_ok=True)
        cand_pool[vn] = kept

    def _use(vn: str, entry: dict[str, Any]) -> None:
        """Put a candidate into the set: save it if it is new, otherwise point the project's slot back at it."""
        if entry["out"] is not None:
            old = Path(entry["path"])
            entry["path"] = _save_turnaround_view(
                store,
                proj,
                pdir,
                vn,
                entry["out"],
                int(entry["seed"]),
                str(entry["prompt"]),
                float(entry["dur"]),
                quality_tier,
                str(entry["mannequin"]),
                list(entry["refs"]),
            )
            entry["out"] = None
            old.unlink(missing_ok=True)
        else:
            rel = Path(entry["path"]).relative_to(pdir).as_posix()
            proj.turnaround_slots[vn] = next(g.id for g in proj.generations if g.image_relpath == rel)
            store.save(proj)
        view_paths[vn] = Path(entry["path"])

    rep = check_turnaround_set(view_paths, hero_baseline_path=baseline_path)
    has_grey = any(vn != "front" and vp.is_file() and _is_grey_mannequin_collapse(vp) for vn, vp in view_paths.items())
    reroll_round = 0
    try:
        while ((not rep["passed"]) or has_grey) and reroll_round < view_rerolls and only_views is None:
            reroll_round += 1
            prioritized: list[str] = []

            def _add_pri(vn: str) -> None:
                if vn != "front" and vn in VIEW_GEN_ORDER and vn not in prioritized:
                    prioritized.append(vn)

            # Priority 0: literal grey-mannequin collapses and failing backdrops
            for vn in VIEW_GEN_ORDER:
                if vn != "front" and vn in view_paths and view_paths[vn].is_file() and _is_grey_mannequin_collapse(view_paths[vn]):
                    _add_pri(vn)
            for bf in ((rep["pose"].get("backdrop") or {}).get("failures") or []):
                _add_pri(bf.split(":", 1)[0].strip())

            # Priority 1: views of failing mirror pairs, the one furthest from its mannequin first
            failing_pairs = [
                pr for pr in rep["pose"]["mirror"]["pairs"].values() if not pr.get("passed") and "pair" in pr
            ]
            strays = {
                pv: mannequin_gap_mm(view_paths[pv], char_mannequin_dir / f"mannequin_{pv}.png")
                for pr in failing_pairs
                for pv in pr["pair"]
                if pv != "front"
            }
            for pv in sorted(strays, key=strays.get, reverse=True):
                _add_pri(pv)
            if strays:
                print(f"  [{spec.slug}] gap to mannequin (p90 mm): { {k: round(v) for k, v in strays.items()} }", flush=True)

            # Priority 2: margin and angle-collapse failures
            for mf in rep["pose"].get("margin_failures", []):
                _add_pri(mf.split(":", 1)[0].strip())
            for acf in rep["pose"].get("angle_collapse_failures", []):
                _add_pri(acf.split(" ", 1)[0].strip())

            # Priority 3: landmark outliers
            el = rep["pose"].get("elbows") or {}
            wr = rep["pose"].get("wrists") or {}
            ch = rep["pose"].get("chin") or {}
            if not el.get("passed", True):
                for vn in _landmark_outliers(el, ("left_y_mm", "right_y_mm"), 20.0, 25.0):
                    _add_pri(vn)
            if not wr.get("passed", True):
                for vn in _landmark_outliers(wr, ("left_y_mm", "right_y_mm"), 25.0, 30.0):
                    _add_pri(vn)
            if not ch.get("passed", True):
                for vn in _landmark_outliers(ch, ("y_mm",), 999.0, 20.0):
                    _add_pri(vn)

            fail_views_list = prioritized[:4]
            if not fail_views_list:
                break
            print(
                f"  [{spec.slug}] Check failed; dud re-roll round {reroll_round}/{view_rerolls} "
                f"for views (prioritized): {fail_views_list}",
                flush=True,
            )
            for vid in fail_views_list:
                v_idx = VIEW_GEN_ORDER.index(vid)
                mannequin_path = char_mannequin_dir / f"mannequin_{vid}.png"
                refs, roles, extra_ref_note = _assemble_derived_refs(vid, view_paths, mannequin_path, extra_ref_mode)
                prompt = build_other_view_prompt(
                    spec,
                    vid,
                    mannequin_pic_idx=len(refs),
                    extra_ref_note=extra_ref_note,
                    extra_clause=other_extra_clause,
                )
                prompt = _worded(prompt)
                seed = int(spec.base_seed + 2100 + v_idx + seed_bump + 300 * reroll_round)
                req = GenerationJobInput(
                    prompt=prompt,
                    negative_prompt="",
                    framing="full_body",
                    quality_tier=quality_tier,
                    seed=seed,
                    view_id=vid,
                    stage="turnaround",
                    coverage_mode="unobstructed_anatomy",
                    reference_paths=refs,
                    reference_roles=roles,
                    dna_summary=spec.to_dna_dict(),
                )
                t0 = time.monotonic()
                out = provider.generate(req, cfg)
                out.png_bytes = _calibrate_png_bytes_to_hero_skin(out.png_bytes, hero_skin_lab)
                dur = time.monotonic() - t0
                pool_dir.mkdir(parents=True, exist_ok=True)
                tmp_p = pool_dir / f"{vid}_r{reroll_round}_s{seed}.png"
                tmp_p.write_bytes(out.png_bytes)
                if _is_grey_mannequin_collapse(tmp_p):
                    tmp_p.unlink(missing_ok=True)
                    print(
                        f"  [{spec.slug}/{vid:10s}] RE-ROLL r{reroll_round} DROPPED (grey mannequin collapse) "
                        f"seed={seed} ({dur:.1f}s)",
                        flush=True,
                    )
                    continue
                from thrum_pipeline.playground.turnaround_check import _load_rgb, check_backdrop, segment_person_silhouette

                _cur_bg_ok = bool((((rep["pose"].get("backdrop") or {}).get("views") or {}).get(vid) or {}).get("passed", False))
                _crgb = _load_rgb(tmp_p)
                _cmask, _ = segment_person_silhouette(_crgb)
                _cbg = check_backdrop(_crgb, _cmask)
                if _cur_bg_ok and not _cbg["passed"]:
                    tmp_p.unlink(missing_ok=True)
                    print(
                        f"  [{spec.slug}/{vid:10s}] RE-ROLL r{reroll_round} DROPPED (regressed backdrop) "
                        f"seed={seed} {'; '.join(_cbg['reasons'])} ({dur:.1f}s)",
                        flush=True,
                    )
                    continue

                new_entry: dict[str, Any] = {
                    "path": tmp_p,
                    "out": out,
                    "seed": seed,
                    "prompt": prompt,
                    "dur": dur,
                    "mannequin": mannequin_path.name,
                    "refs": refs,
                }
                cand_pool.setdefault(vid, []).append(new_entry)
                _trim_pool(vid)

                cur_score = _rep_score(rep, view_paths)
                best_cand_views = dict(view_paths)
                best_cand_views[vid] = tmp_p
                best_cand_rep = check_turnaround_set(best_cand_views, hero_baseline_path=baseline_path)
                best_cand_score = _rep_score(best_cand_rep, best_cand_views)
                best_partner_entry: dict[str, Any] | None = None

                partner = OPPOSITE_PARTNER.get(vid)
                if partner and partner != "front" and len(cand_pool.get(partner, [])) > 1:
                    active_partner_path = view_paths.get(partner)
                    for pe in cand_pool[partner]:
                        if pe["path"] == active_partner_path:
                            continue
                        j_views = dict(view_paths)
                        j_views[vid] = tmp_p
                        j_views[partner] = pe["path"]
                        j_rep = check_turnaround_set(j_views, hero_baseline_path=baseline_path)
                        j_score = _rep_score(j_rep, j_views)
                        if j_score < best_cand_score:
                            best_cand_score = j_score
                            best_cand_rep = j_rep
                            best_cand_views = j_views
                            best_partner_entry = pe

                if best_cand_score < cur_score:
                    _use(vid, new_entry)
                    joint_tag = ""
                    if best_partner_entry is not None and partner is not None:
                        _use(partner, best_partner_entry)
                        joint_tag = f" +{partner}(seed={best_partner_entry['seed']})"
                    rep = best_cand_rep
                    has_grey = any(
                        vn != "front" and vp.is_file() and _is_grey_mannequin_collapse(vp) for vn, vp in view_paths.items()
                    )
                    print(
                        f"  [{spec.slug}/{vid:10s}] RE-ROLL r{reroll_round} KEPT{joint_tag} seed={seed} "
                        f"score={best_cand_score} ({dur:.1f}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{spec.slug}/{vid:10s}] RE-ROLL r{reroll_round} POOLED seed={seed} "
                        f"cand={best_cand_score} >= cur={cur_score} pool={len(cand_pool[vid])} ({dur:.1f}s)",
                        flush=True,
                    )
            if not rep["passed"] and all(v in view_paths for v in OPPOSITE_PARTNER):
                pick = best_combination({v: [measure_view(Path(e["path"]), v) for e in cand_pool[v]] for v in OPPOSITE_PARTNER})
                swaps = {v: cand_pool[v][i] for v, i in pick.items() if Path(cand_pool[v][i]["path"]) != view_paths[v]}
                if swaps:
                    j_views = {**view_paths, **{v: Path(e["path"]) for v, e in swaps.items()}}
                    j_rep = check_turnaround_set(j_views, hero_baseline_path=baseline_path)
                    if _rep_score(j_rep, j_views) < _rep_score(rep, view_paths):
                        rep = j_rep
                        for v, e in swaps.items():
                            _use(v, e)
                        print(f"  [{spec.slug}] best combination changes {sorted(swaps)} score={_rep_score(rep, view_paths)}", flush=True)
    finally:
        if pool_dir.exists():
            import shutil as _shutil

            _shutil.rmtree(pool_dir, ignore_errors=True)

    # Save JSON check report (always safe even for holdouts — numbers only!)
    (pdir / "turnaround_check.json").write_text(json.dumps(rep, indent=2) + "\n")

    # Full pre-sculpt audit (never writes visual sheet for holdouts!)
    audit_rep = audit_project_turnaround(
        store,
        proj.id,
        write_report=True,
        write_sheet=not is_sealed,
        hero_baseline_path=baseline_path,
    )

    sheet_path_str = None
    if not is_sealed:
        sheet_p = write_dev_contact_sheet(spec, view_paths, rep, pdir / "turnaround_contact_sheet.png")
        sheet_path_str = str(sheet_p) if sheet_p else None

    exported = False
    if underwear:
        print(f"  [{spec.slug}] underwear experiment: check_pass={rep['passed']} blocking={rep['blocking_reasons'][:6]}", flush=True)
    elif rep["passed"] and audit_rep.get("gate_passed"):
        store.export_sculpt_package(proj.id, audit_report=audit_rep)
        exported = True
        print(f"  [{spec.slug}] PASS (check + audit) -> EXPORTED!", flush=True)
    else:
        print(
            f"  [{spec.slug}] FAIL -> NOT EXPORTED. check_pass={rep['passed']} "
            f"audit_pass={audit_rep.get('gate_passed')} blocking={rep['blocking_reasons'][:6]}",
            flush=True,
        )

    return {
        "slug": spec.slug,
        "split": spec.split,
        "passed": bool(rep["passed"]),
        "audit_passed": bool(audit_rep.get("gate_passed")),
        "exported": exported,
        "check_report": str(pdir / "turnaround_check.json"),
        "contact_sheet": sheet_path_str,
        "blocking_reasons": rep["blocking_reasons"],
        "audit_blocking": audit_rep.get("blocking_reasons", []),
    }


def main() -> None:
    global SAMPLER
    ap = argparse.ArgumentParser(description="Run mannequin-guided 10-view MiniMax H3 turnarounds.")
    ap.add_argument("--slugs", required=True, help="Comma-separated slugs, 'dev', 'holdouts', or 'all'")
    ap.add_argument("--gpu", default="NVIDIA A40")
    ap.add_argument("--lease-minutes", type=int, default=240)
    ap.add_argument("--reuse-pod-id", default="")
    ap.add_argument("--keep-pod", action="store_true")
    ap.add_argument("--quality-tier", default="confirm", choices=("draft", "confirm", "master"))
    ap.add_argument("--front-source", default="baseline", choices=("hero", "baseline"))
    ap.add_argument("--extra-ref-mode", default="none", choices=("none", "back_anchor", "progressive"))
    ap.add_argument("--mannequin-mode", default="fitted", choices=("fitted", "shared"))
    ap.add_argument("--fixed-pose", action="store_true", help="Keep the mannequin in its one fixed arm pose (the old behaviour)")
    ap.add_argument("--sampler", choices=("lcm", "euler"), default=SAMPLER, help="H3 sampler for every picture of this run")
    ap.add_argument("--underwear", action="store_true", help="Experiment: grey base underwear, in a project of its own, never exported")
    ap.add_argument("--front-extra-clause", default="")
    ap.add_argument("--other-extra-clause", default="")
    ap.add_argument("--front-retries", type=int, default=4)
    ap.add_argument("--view-rerolls", type=int, default=2)
    ap.add_argument("--force-views", default="", help="Comma-separated view ids to regenerate")
    ap.add_argument("--only-views", default="", help="Comma-separated view ids to run")
    ap.add_argument("--force-all", action="store_true")
    ap.add_argument("--force-baseline", action="store_true")
    ap.add_argument("--force-hero", action="store_true")
    ap.add_argument("--stop-after-front", action="store_true")
    ap.add_argument("--seed-bump", type=int, default=0)
    args = ap.parse_args()
    SAMPLER = args.sampler

    if args.slugs == "dev":
        specs = [c for c in COHORT_11 if c.split == "dev"]
    elif args.slugs == "holdouts":
        specs = [c for c in COHORT_11 if c.split == "sealed_holdout"]
    elif args.slugs == "all":
        specs = list(COHORT_11)
    else:
        specs = [COHORT_BY_SLUG[s.strip()] for s in args.slugs.split(",") if s.strip()]

    force_views = {v.strip() for v in args.force_views.split(",") if v.strip()} or None
    only_views = {v.strip() for v in args.only_views.split(",") if v.strip()} or None

    ov_start = get_runpod_overview()
    bal_start = float(ov_start.get("balance_usd") or 0.0)
    print(f"[RunPod START] balance_usd=${bal_start:.2f} running={ov_start.get('running_count')}", flush=True)

    store = PlaygroundStore()
    provider = MiniMaxH3RunPodProvider()
    pod_state: dict[str, Any] = {"pod_id": "", "is_existing": True, "last_refresh": time.monotonic()}
    hb_stop = threading.Event()

    pg_servers = _discover_local_playground_ports()
    for port, orig_cfg in pg_servers:
        try:
            requests.put(f"http://127.0.0.1:{port}/api/runpod/auto-shutoff", json={"idle_timeout_min": 60}, timeout=3)
        except Exception:
            pass

    def _keep_alive() -> None:
        while not hb_stop.is_set():
            for port, _ in pg_servers:
                try:
                    requests.post(f"http://127.0.0.1:{port}/api/runpod/keep-alive", timeout=3)
                except Exception:
                    pass
            pid = str(pod_state.get("pod_id") or "")
            if pid and (time.monotonic() - float(pod_state["last_refresh"])) >= 15.0 * 60.0:
                try:
                    stop_behind({"id": pid}, time.time() + lease_capped_main * 60)
                    pod_state["last_refresh"] = time.monotonic()
                except Exception:
                    pass
            hb_stop.wait(20.0)

    lease_capped_main = max(60, min(int(args.lease_minutes), 360))
    threading.Thread(target=_keep_alive, daemon=True).start()
    results: list[dict[str, Any]] = []
    try:
        pod_id, endpoint_url, is_existing = _ensure_eligible_pod(
            args.gpu, lease_capped_main, reuse_pod_id=args.reuse_pod_id
        )
        pod_state["pod_id"] = pod_id
        pod_state["is_existing"] = is_existing
        try:
            stop_behind({"id": pod_id}, time.time() + lease_capped_main * 60)
        except Exception as exc:
            print(f"[RunPod Lease WARN] Initial refresh failed on {pod_id}: {exc}", flush=True)
        pod_state["last_refresh"] = time.monotonic()
        print(f"[RunPod READY] pod_id={pod_id} is_existing={is_existing} endpoint={endpoint_url} lease={lease_capped_main}m", flush=True)

        for spec in specs:
            res = run_character(
                spec,
                store,
                provider,
                endpoint_url,
                quality_tier=args.quality_tier,
                front_extra_clause=args.front_extra_clause,
                other_extra_clause=args.other_extra_clause,
                front_source=args.front_source,
                extra_ref_mode=args.extra_ref_mode,
                mannequin_mode=args.mannequin_mode,
                front_retries=args.front_retries,
                view_rerolls=args.view_rerolls,
                force_views=force_views,
                force_all=args.force_all,
                force_baseline=args.force_baseline,
                force_hero=args.force_hero,
                only_views=only_views,
                stop_after_front=args.stop_after_front,
                seed_bump=args.seed_bump,
                match_front=not args.fixed_pose,
                underwear=args.underwear,
            )
            results.append(res)
            reset_h3_vram(endpoint_url)
            ov_mid = get_runpod_overview()
            print(
                f"[RunPod PROGRESS] after {spec.slug}: balance_usd=${float(ov_mid.get('balance_usd') or 0.0):.2f} "
                f"(spent_this_run=${bal_start - float(ov_mid.get('balance_usd') or 0.0):.2f})",
                flush=True,
            )
    finally:
        hb_stop.set()
        pid = str(pod_state.get("pod_id") or "")
        if pid and not args.keep_pod:
            action = "stop" if pod_state.get("is_existing", True) else "terminate"
            print(f"[RunPod Safety] Performing '{action}' on pod {pid}...", flush=True)
            try:
                pod_lifecycle_action(pid, action)
                print(f"[RunPod Safety] {action} succeeded.", flush=True)
            except Exception as exc:
                print(f"[RunPod Safety WARN] {action} failed: {exc}", flush=True)
        for port, orig_cfg in pg_servers:
            try:
                body = {k: orig_cfg[k] for k in ("idle_timeout_min", "idle_action", "hard_cutoff_min") if k in orig_cfg}
                if "idle_timeout_min" in body and int(body["idle_timeout_min"] or 15) >= 60:
                    body["idle_timeout_min"] = 15
                if body:
                    requests.put(f"http://127.0.0.1:{port}/api/runpod/auto-shutoff", json=body, timeout=3)
            except Exception:
                pass
        ov_end = get_runpod_overview()
        bal_end = float(ov_end.get("balance_usd") or 0.0)
        print(
            f"[RunPod END] balance_usd=${bal_end:.2f} spent=${bal_start - bal_end:.2f} "
            f"running={ov_end.get('running_count')} hourly=${ov_end.get('active_hourly_usd')}",
            flush=True,
        )

    out_sum = ROOT / "workspace" / "playground" / "_mannequin_run_summary.json"
    out_sum.write_text(json.dumps({"start_usd": bal_start, "end_usd": bal_end, "results": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
