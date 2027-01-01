"""The camera, read off the grid on the studio floor.

Lines that run away from the camera meet on the horizon. How fast the level lines crowd together toward it says how long the lens is, because the
squares are square. Both are found in the film's first picture; the body then only has to say how large a square is.
"""

from __future__ import annotations

import cv2
import numpy as np


def _segments(grey: np.ndarray, high: int = 2496) -> tuple[np.ndarray, np.ndarray]:
    H, W = grey.shape
    k = high / max(H, W)
    im = cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    d = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(im)[0]
    d = np.zeros((0, 4)) if d is None else np.asarray(d).reshape(-1, 4) / k
    n = np.hypot(d[:, 0] - d[:, 2], d[:, 1] - d[:, 3])
    ok = (n > 0.036 * H) & (d[:, [1, 3]].min(1) > 0.5 * H)
    return d[ok], n[ok]


def _dark(grey: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Which level lines are joints between tiles, darker than what they part. White stripes on a belt lie at a distance of their own."""
    u = np.linspace(0.1, 0.9, 9)
    x = (seg[:, None, 0] * (1 - u) + seg[:, None, 2] * u).round().astype(int).clip(0, grey.shape[1] - 1)
    y = seg[:, None, 1] * (1 - u) + seg[:, None, 3] * u
    k = len(grey) / 1248
    at = lambda d: np.median(grey[(y + d * k).round().astype(int).clip(0, len(grey) - 1), x], 1)
    near, far = np.stack([at(d) for d in (-3, -2, -1, 0, 1, 2, 3)]), np.stack([at(d) for d in (-9, -7, 7, 9)])
    return np.median(far, 0) - near.min(0) > near.max(0) - np.median(far, 0)


def _meet(seg: np.ndarray, n: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    one = np.ones(len(seg))
    l = np.cross(np.column_stack([seg[:, :2], one]), np.column_stack([seg[:, 2:], one]))
    mid, way = (seg[:, :2] + seg[:, 2:]) / 2, seg[:, 2:] - seg[:, :2]
    way = way / np.linalg.norm(way, axis=1, keepdims=True)

    def fits(v):
        t = v - mid
        t = t / np.linalg.norm(t, axis=1, keepdims=True)
        return np.abs(t[:, 0] * way[:, 1] - t[:, 1] * way[:, 0]) < np.radians(1.2)

    best, keep = 0.0, None
    for _ in range(4000):
        i, j = rng.choice(len(seg), 2, replace=False)
        v = np.cross(l[i], l[j])
        if abs(v[2]) > 1e-9:
            ok = fits(v[:2] / v[2])
            if n[ok].sum() > best:
                best, keep = n[ok].sum(), ok
    q = np.linalg.norm(l[keep, :2], axis=1)
    w = np.sqrt(n[keep])
    return np.linalg.lstsq(l[keep, :2] / q[:, None] * w[:, None], -l[keep, 2] / q * w, rcond=None)[0], keep


def drift(film: np.ndarray) -> dict:
    """How far the floor has moved sideways in each picture since the first, in pixels at one row. A camera that is asked to stand still may travel along all the same. Two strips of bare floor
    are watched, left and right of whoever is in the middle; where somebody steps into one, the other tells."""
    F, H, W = film.shape[:3]
    y, n = int(0.95 * H), int(0.30 * W)
    strip = film[:, y - 3 : y + 4].astype(np.float32).mean((1, 3))
    smooth = np.stack([np.convolve(np.pad(s, 20, mode="edge"), np.ones(41) / 41, "valid") for s in strip])
    way, sure = np.zeros((2, F)), np.zeros((2, F))
    for k, lo in enumerate((int(0.04 * W), int(0.66 * W))):
        a = (strip - smooth)[:, lo : lo + n] * np.hanning(n)
        A = np.fft.rfft(a, 2 * n)
        c = np.fft.irfft(A[:-1].conj() * A[1:], 2 * n)
        c = np.concatenate([c[:, -16:], c[:, :17]], 1) / np.maximum(np.linalg.norm(a[:-1], axis=1) * np.linalg.norm(a[1:], axis=1), 1e-6)[:, None]
        i = c.argmax(1).clip(1, 31)
        l, m, r = (c[np.arange(F - 1), i + q] for q in (-1, 0, 1))
        way[k, 1:], sure[k, 1:] = i - 16 + 0.5 * (l - r) / np.minimum(l - 2 * m + r, -1e-9), m
    w = np.maximum(sure, 0.01) ** 24
    return {"drift": np.cumsum((way * w).sum(0) / w.sum(0)), "drift_row": y}


def read(rgb: np.ndarray) -> dict | None:
    """Horizon (row), roll (degrees), focal length (pixels) or None where the squares do not say. Pixels of this picture."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H = len(grey)
    seg, n = _segments(grey)
    if len(seg) < 12:
        return None
    a = np.degrees(np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])) % 180
    steep = (a > 12) & (a < 168)
    if steep.sum() < 8:
        return None
    v, ok = _meet(seg[steep], n[steep], np.random.default_rng(0))
    out = {"horizon": float(v[1]), "agree": round(float(ok.mean()), 2), "roll": 0.0, "focal": None, "misfit": None}
    level = seg[~steep]
    if len(level):
        t = ((a[~steep] + 90) % 180) - 90
        near = np.abs(t) < 1.5  # the edge of a belt that runs askew is not a level line
        if n[~steep][near].sum() > 0.25 * n[~steep].sum():
            out["roll"] = float(np.average(t[near], weights=n[~steep][near]))
        level = level[near]
        dark = _dark(grey, level)
        if dark.sum() > 12:
            level = level[dark]
    r = seg[steep][ok]
    y0 = 0.93 * H
    x = np.sort(r[:, 0] + (y0 - r[:, 1]) / (r[:, 3] - r[:, 1]) * (r[:, 2] - r[:, 0]))
    x = x[np.r_[True, np.diff(x) > 0.005 * H]]
    if len(x) < 5 or len(level) < 5:
        return out
    m = np.median(np.diff(x)) / (y0 - v[1])  # squares per camera height
    y = np.sort(level[:, [1, 3]].mean(1))
    rows = np.array([c.mean() for c in np.split(y, np.flatnonzero(np.diff(y) > 0.0025 * H) + 1)])
    tries = []
    for F in np.geomspace(1.1 * H, 3.6 * H, 400):
        t = np.arctan((H / 2 - v[1]) / F)
        phi = t + np.arctan((rows - H / 2) / F)
        k = -np.diff(1 / np.tan(phi[phi > 0.01])) * np.cos(t) / m
        tries.append((np.median(np.abs(k - np.round(k).clip(1))) if len(k) > 3 else 1.0, F, np.median(k) if len(k) else 0))
    e, F, step = min(tries)
    out["misfit"] = round(float(e), 3)
    if e < 0.035 and 0.9 < step < 1.1:
        out["focal"], out["squares_high"] = float(F), round(float(1 / m), 2)
    return out
