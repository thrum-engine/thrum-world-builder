"""Skin round the eyes: read between lashes and brow hairs, and carried on under them.

Lids are where people look first, and they are full of fine lines. A sharp portrait shows most of them. What hides them are thin dark strokes, and those are taken out one by one; under a
stroke the lines from both sides are joined. Where strokes stand so close that no skin shows between them, or an edge of the form throws its shade, the skin stays calm.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import face
from .face import BROWS, LIDS, disk, smooth
from .fast import bank, blur

REACH = 16.0  # mm round the lids and brows that are looked at
WAYS = 16  # directions a line can have


def boxes(q: np.ndarray, size: tuple[int, int], mm: float) -> list[tuple[int, int, int, int]]:
    """Top, bottom, left, right of what is looked at round each eye."""
    out, e = [], REACH / mm
    for lid, brow in zip(LIDS, BROWS):
        p = np.vstack([q[list(lid)], q[list(brow)]])
        (x0, y0), (x1, y1) = p.min(0), p.max(0)
        out.append((max(0, int(y0 - 0.4 * e)), min(size[0], int(q[list(lid), 1].max() + e)), max(0, int(x0 - 0.6 * e)), min(size[1], int(x1 + 0.6 * e))))
    return out


def lines(dark: np.ndarray, along: float, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """How dark it stays along a straight line of this many mm, in the best direction, and which direction (radians) that is."""
    size, best, way = int(along / mm) | 1, np.zeros(dark.shape, np.float32), np.zeros(dark.shape, np.float32)
    for angle in np.arange(WAYS) * np.pi / WAYS:
        k, d, mid = np.zeros((size, size), np.uint8), (size // 2) * np.float32([np.cos(angle), np.sin(angle)]), np.float32([size // 2] * 2)
        cv2.line(k, tuple(int(v) for v in np.rint(mid - d)), tuple(int(v) for v in np.rint(mid + d)), 1, 1)
        v = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)
        way = np.where(v > best, angle, way)
        best = np.maximum(best, v)
    return best, way.astype(np.float32)


def look(pic: np.ndarray, q: np.ndarray, eye: int, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """pic: the part of the picture round one eye; q: landmarks in it. Returns how surely every place is skin that shows (0 under a lash, a brow hair, beside the eyeball), and how surely it is
    skin at all."""
    shape = pic.shape[:2]
    lid, brow = q[list(LIDS[eye])], q[list(BROWS[eye])]

    def off(p: np.ndarray) -> np.ndarray:
        a = np.zeros(shape, np.uint8)
        cv2.fillPoly(a, [np.rint(p).astype(np.int32)], 1)
        return (cv2.distanceTransform(1 - a, cv2.DIST_L2, 5) - cv2.distanceTransform(a, cv2.DIST_L2, 5)).astype(np.float32) * mm

    hole, hairs = off(lid), off(brow)
    outer, inner = lid[0], lid[8]
    axis = (inner - outer) / np.linalg.norm(inner - outer)
    side = np.array([-axis[1], axis[0]]) * (1 if axis[0] > 0 else -1)
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    below = (((x - inner[0]) * side[0] + (y - inner[1]) * side[1]) * mm).astype(np.float32)
    past = (((x - inner[0]) * axis[0] + (y - inner[1]) * axis[1]) * mm).astype(np.float32)  # beyond the inner corner, towards the nose
    wide = float(np.linalg.norm(inner - outer)) * mm

    fine = blur(face.light(pic) @ face.MIX, 0.03 / mm)
    dark = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, disk(0.17 / mm)) - fine
    stroke, way = lines(dark, 1.0, mm)
    # A lash starts at the lid and points away from the eye, a crease runs along it. None grow beside the inner corner, where the skin has its deepest lines.
    gy, gx = np.gradient(blur(hole, 0.5 / mm))
    turn = np.abs((np.arctan2(gy, gx) - way + np.pi / 2) % np.pi - np.pi / 2)
    from_lid = np.where(below < 0, smooth((15 - hole) / 2), smooth((8.5 - hole) / 1.5)) * smooth((-past - np.where(below < 0, 0.10, 0.27) * wide) / 1.0)
    points = np.maximum(smooth((np.deg2rad(62) - turn) / np.deg2rad(12)), smooth((stroke - 0.24) / 0.08))  # no line of the skin is as dark as that
    lash = stroke * points * from_lid
    hair = stroke * smooth((9 - hairs) / 2) * (hole > 3)
    keep = np.zeros(shape, bool)
    for v, start, reach in ((lash, hole, 2.8), (hair, hairs, 5.0)):
        n, which = cv2.connectedComponents((v > 0.075).astype(np.uint8), connectivity=8)
        first, most = np.full(n, 99.0), np.zeros(n)
        np.minimum.at(first, which.ravel(), start.ravel())
        np.maximum.at(most, which.ravel(), v.ravel())
        good = (first < reach) & (most > 0.14)
        good[0] = False
        keep |= good[which]
    hidden = np.clip(blur(cv2.dilate(keep.astype(np.float32), disk(0.11 / mm)), 0.04 / mm) * 1.3, 0, 1)
    dense = blur(hidden, 0.5 / mm)
    hidden = np.maximum(hidden, smooth((dense - 0.45) / 0.2))  # between lashes that stand this close there is only their shade
    hidden = np.maximum(hidden, smooth((0.2 - hairs) / 0.8))  # a brow
    roots = (below < 0) * smooth((-past - 0.12 * wide) / 1.0) * smooth((past + wide + 1.5) / 1.0)
    hidden = np.maximum(hidden, roots * smooth((2.4 - hole) / 0.8))  # where the upper lashes grow
    clear = (hidden < 0.1) & (hole > 1)
    usual = grown(fine, clear.astype(np.float32), mm, (1.5, 3.0, 6.0))
    hidden = np.maximum(hidden, blur(cv2.dilate(smooth((usual - fine - 0.30) / 0.12).astype(np.float32), disk(0.1 / mm)), 0.04 / mm) * from_lid)  # what is that much darker is a lash or its shade
    # The wet rim of the lid is no skin with lines. Below it is about a millimetre wide, above the lashes start at once.
    skin = smooth((hole - np.where(below < 0, 0.3, 0.7)) / 0.6)
    return (skin * (1 - hidden)).astype(np.float32), skin.astype(np.float32)


def wide_blur(v: np.ndarray, sigma: float) -> np.ndarray:
    """A blur of many pixels, worked out on a smaller copy."""
    k = int(sigma / 6)
    if k < 2:
        return blur(v, sigma)
    small = cv2.resize(v, (max(8, v.shape[1] // k), max(8, v.shape[0] // k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(blur(small, float(np.sqrt((sigma / k) ** 2 - 1 / 6))), v.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def grown(v: np.ndarray, known: np.ndarray, mm: float, reaches: tuple = (0.7, 1.5, 3.0, 6.0, 12.0)) -> np.ndarray:
    """What is known, averaged over as little as will do, and further and further out where nothing is known."""
    out, left = np.zeros_like(v, np.float32), np.ones(known.shape, np.float32)
    wide = lambda a: a[..., None] if v.ndim == 3 else a
    for r in reaches:
        w = wide_blur(known, r / mm)
        c = left * smooth((w - 0.12) / 0.3)
        out += wide(c / np.maximum(w, 1e-4)) * wide_blur(v * wide(known), r / mm)
        left = left - c
    return out + wide(left) * (v * wide(known)).reshape(-1, *v.shape[2:]).sum(0) / max(float(known.sum()), 1.0)


def carry_on(v: np.ndarray, known: np.ndarray, mm: float) -> np.ndarray:
    """v: fine light and shade; known: 0 to 1, 0 under a hair. The same with the lines on both sides of a hair joined under it. A gap much wider than a lash stays calm: what is there, no picture
    shows."""
    v, known = v.astype(np.float32), known.astype(np.float32)
    sure = cv2.erode(known, disk(0.1 / mm))
    s = 0.06 / mm
    calm = blur(v * known, s) / np.maximum(blur(known, s), 0.05)
    gy, gx = np.gradient(calm)
    J = grown(np.dstack([gx * gx, gx * gy, gy * gy]).astype(np.float32), sure, mm)
    ways = (0.5 * np.arctan2(2 * J[..., 1], J[..., 0] - J[..., 2]) + np.pi / 2) % np.pi  # along the lines
    # Along the line through every place: what is known on it, and how much of it is.
    half, at = int(1.3 / mm), ways / np.pi * WAYS
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32) * mm
    lines_ = [np.exp(-0.5 * (((xx * np.cos(t) + yy * np.sin(t)) / 0.45) ** 2 + ((-xx * np.sin(t) + yy * np.cos(t)) / (0.45 * mm)) ** 2)) for t in np.arange(WAYS) * np.pi / WAYS]
    along, share = np.zeros(v.shape, np.float32), np.zeros(v.shape, np.float32)
    for i, (one, much) in enumerate(bank((v * known, known), [k / k.sum() for k in lines_])):
        w = np.clip(1 - np.abs((at - i + WAYS / 2) % WAYS - WAYS / 2), 0, 1).astype(np.float32)
        along += w * one
        share += w * much
    most = 3 * np.sqrt(grown(v * v, sure, mm))  # a rest of a lash is no line
    return v * known + (1 - known) * smooth((share - 0.35) / 0.35) * np.clip(along / np.maximum(share, 0.05), -most, most)
