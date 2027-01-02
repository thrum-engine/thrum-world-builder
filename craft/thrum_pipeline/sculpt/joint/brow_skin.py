"""Which skin of a face lies under its brows, and what colour that skin has.

The body calls a band across the forehead "brows", 28 mm high and from temple to temple. Somebody's brows are a third of it, and between and above them lies skin like any other. Steps that leave the brows to
another step left the whole band to it. One of them darkened and blued it, another laid light on top until the page looked right again, and both went a little further with every run: in the end the skin there
took a quarter of the light too much, and a line across the forehead showed where it began. So brows are where their hairs lie. eyes_make.py notes one outline for each as soon as it has laid the hairs ("lie"
in lashes.json).

The pictures that skin is read from show brows too, and where their hairs were taken out dark dots are left. Skin under a brow goes on from the skin round it, before anything is measured there.
"""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WEB = Path(__file__).resolve().parents[3] / "web/public"
MM = 1000.0  # mm of a face to one width of the layout, near the brows
STROKE = 0.9  # of the light is left where a stroke lies
GAPS, LEAST = 2.0, 40.0  # mm between two strokes of one brow at most, and mm2 of the smallest brow
UNDER = 2.5  # mm beside the hairs as far as the pictures' own may have been left in the skin


def outlines(stain: np.ndarray, box: tuple) -> list:
    """One outline on the layout for each brow. `stain`: how much light its strokes leave, in a window of the layout (left, top, width, height)."""
    high, wide = stain.shape[:2]
    mm = MM * box[2] / wide
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r / mm) + 1,) * 2)
    edge = round(2 * GAPS / mm)
    dark = cv2.copyMakeBorder((stain.min(-1) < STROKE).astype(np.uint8), edge, edge, edge, edge, cv2.BORDER_CONSTANT)
    dark = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, disc(GAPS)), cv2.MORPH_OPEN, disc(0.6))
    out = []
    for c in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) * mm * mm > LEAST:
            p = cv2.approxPolyDP(c, 0.2 / mm, True)[:, 0] - edge + 0.5
            out.append((np.array(box[:2]) + p / (wide, high) * np.array(box[2:])).round(5).tolist())
    return out


def drawn(lie: list, size: int, beside: float = 0.0, window: tuple = (0.0, 0.0, 1.0)) -> np.ndarray:
    """1 within the outlines and `beside` mm round them, in a square window of the layout (left, top, width), `size` texels a side."""
    left, top, wide = window
    m = np.zeros((size, size), np.uint8)
    for q in lie:
        cv2.fillPoly(m, [np.rint(((np.array(q) - (left, top)) / wide * size - 0.5) * 16).astype(np.int32)], 1, shift=4)
    r = round(beside * size / wide / MM)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) if r > 0 else m


def noted(who: str) -> list | None:
    file = WEB / "lab/eyes" / who / "lashes.json"
    return json.loads(file.read_text())["brows"].get("lie") if file.is_file() else None


@cache
def on(who: str, size: int = 2048, beside: float = 0.0) -> np.ndarray:
    """True on the layout where somebody's brows lie, and `beside` mm round them. Without a note of it: the whole band."""
    lie = noted(who)
    if lie:
        return drawn(lie, size, beside) > 0
    from .close_ups import AREAS, areas_on

    band, r = (areas_on(size) == AREAS.index("brows") + 1).astype(np.uint8), round(beside * size / MM)
    return cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def filled(v: np.ndarray, hole: np.ndarray, texel: float) -> np.ndarray:
    """`v` with the hole filled from what lies round it, the nearest first and without an edge."""
    known = 1 - hole.astype(np.float32)
    out, left = np.zeros_like(v), np.ones_like(known)
    for mm in (0.7, 2.0, 5.0, 12.0):
        soft = lambda a: cv2.GaussianBlur(a, (0, 0), mm / texel).reshape(known.shape + (-1,))
        much = soft(known)
        share = (left * np.clip(much[..., 0] / 0.3, 0, 1))[..., None]
        out += share * soft(v * known[..., None]) / np.maximum(much, 1e-4)
        left = left - share[..., 0]
    k = np.maximum(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 0.5 / texel), hole)[..., None]
    return v * (1 - k) + (out / np.maximum(1 - left, 1e-3)[..., None]) * k


def cleaned(who: str, log=print) -> None:
    """Takes what is left of the pictures' brows out of somebody's skin: as the page shows it, and as it was baked."""
    folder, lie = WEB / "lab/skin" / who, noted(who)
    if not lie or not (folder / "skin.json").is_file():
        return
    about = json.loads((folder / "skin.json").read_text())
    for home in (folder, folder / "baked"):
        for name, window, many in ((about["pigment"], (0.0, 0.0, 1.0), 4), (about["face"], tuple(about["face_window"]), 2)):  # the face's other two say how it shines and where it is from a picture
            if not (home / name).is_file():
                continue
            im = np.asarray(Image.open(home / name)).copy()
            texel = MM * window[2] / im.shape[0]
            hole = drawn(lie, im.shape[0], UNDER, window)
            i, j = np.nonzero(hole)
            far = round(30 / texel)
            part = np.s_[max(0, i.min() - far) : i.max() + far, max(0, j.min() - far) : j.max() + far]
            grain = np.random.default_rng(5).random((*hole[part].shape, 1), np.float32)
            new = np.floor(filled(im[part][..., :many].astype(np.float32), hole[part], texel) + grain)
            k = cv2.dilate(hole[part], np.ones((3, 3), np.uint8), iterations=max(1, round(1.5 / texel))) > 0
            im[part][..., :many][k] = np.clip(new, 0, 255).astype(np.uint8)[k]
            out = home / f"{name}.new.webp"
            Image.fromarray(im).save(out, "WEBP", lossless=True, quality=60, method=2, exact=True)
            os.replace(out, home / name)
    log("[eyes] the skin under the brows goes on from the skin round them")
