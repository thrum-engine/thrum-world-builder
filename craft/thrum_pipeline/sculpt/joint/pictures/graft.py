"""What the tools share that carry marks from one picture of a face to another: light in logarithms, pigment read out of it, and a smooth map from one face to the other by 478 points."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator


STEADY = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,  # outline
          33, 133, 362, 263, 159, 145, 386, 374, 70, 105, 107, 336, 334, 300, 168, 6, 195, 4, 2, 98, 327, 61, 291, 0, 17, 13, 14, 50, 280, 101, 330, 205, 425, 117, 346, 187, 411, 151, 9, 108, 337, 69, 299, 18, 200, 199]


def flow(to: np.ndarray, frm: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of the picture with points `to`, the place in the picture with points `frm`. Smooth, and an even stretch away from the face."""
    A, *_ = np.linalg.lstsq(np.c_[to, np.ones(len(to))], frm, rcond=None)
    rest = frm - np.c_[to, np.ones(len(to))] @ A
    around = np.array([[x, y] for x in np.linspace(-.1 * w, 1.1 * w, 7) for y in np.linspace(-.1 * h, 1.1 * h, 8) if np.hypot(*(to - [x, y]).T).min() > .12 * w])
    f = RBFInterpolator(np.vstack([to, around]) / w, np.vstack([rest, np.zeros_like(around)]), smoothing=1e-4, kernel="thin_plate_spline")
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 57), np.linspace(0, h - 1, 71))
    g = np.c_[gx.ravel(), gy.ravel()]
    d = f(g / w).reshape(71, 57, 2).astype(np.float32)
    d = np.dstack([cv2.resize(d[..., i], (w, h), interpolation=cv2.INTER_CUBIC) for i in (0, 1)])
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return tuple((X * A[0, i] + Y * A[1, i] + A[2, i] + d[..., i]).astype(np.float32) for i in (0, 1))


PIGMENT = np.array([1.0, 1.455, 2.56], np.float32)  # how strongly pigment takes light from red, green and blue: absorption falls with wavelength to the power 3.33 (610, 545, 460 nm)


def marks(fine: np.ndarray, px: float, least: float = .035) -> np.ndarray:
    """Pigment in the detail `fine` (log of light, per channel): freckles and moles without shine, shade, pores and redness. Shade darkens all channels alike and
    blood darkens green and blue about equally, so what is left between green and blue is pigment. In units of PIGMENT."""
    d = cv2.GaussianBlur(fine[..., 1] - fine[..., 2], (0, 0), max(.8, .05 * px)) / (PIGMENT[2] - PIGMENT[1])
    # a hair or a pore is thinner than a freckle: only what is still there after a small opening counts, but with its own soft edge
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.09 * px)) + 1,) * 2)
    core = cv2.morphologyEx(np.clip(d, 0, None), cv2.MORPH_OPEN, k)
    near = cv2.dilate((core > least * 1.6).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.35 * px)) + 1,) * 2)).astype(np.float32)
    near = cv2.GaussianBlur(near, (0, 0), .12 * px)
    return np.clip(d - least, 0, 1.2) * near


def light(im: np.ndarray) -> np.ndarray:
    return np.log(np.clip(im.astype(np.float32) / 255, .004, 1) ** 2.2)


def picture(logs: np.ndarray) -> np.ndarray:
    return (np.exp(logs / 2.2).clip(0, 1) * 255).round().astype(np.uint8)
