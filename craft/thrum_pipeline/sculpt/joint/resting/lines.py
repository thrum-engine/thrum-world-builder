"""Where a face has lines: folds that run on for a centimetre or so, told from the net of pores that is everywhere.

The normal model sees both. A fold bends the skin one way over a long stretch; between pores it bends every way. So a line is where the bend across a direction, averaged along it, stays large:
both halves of the stretch have to have it, or a line would run on past its end."""

from __future__ import annotations

import cv2
import numpy as np

from ..close.face import disk, smooth
from .flat import Skin, even

WAYS = 24  # directions a line can have
LONG = 9.0  # mm of a stretch that have to bend for it to be a line
MEAN = 6.0  # mm along a line over which what is seen beside it is averaged: a crease bends away from a longer stretch
BESIDE = 4.0  # mm on both sides of a line over which what belongs to it runs out
EDGE = (0.8, 2.0)  # mm: nearer than this to where the skin ends (lid, nostril, lip, hair) an edge bends as a line does; from here on lines count
CLEAR = (2.6, 4.2)  # times what the net of pores round about bends along any straight stretch: from here a line may be one, and here it is
SHORT = 8.0  # mm: what is shorter is no line
LEAST = 0.03  # 1/mm: a fold of a millimetre that bends less than this shows in no light


def bends(slopes: np.ndarray, w: np.ndarray, skin: Skin, sigma: float) -> np.ndarray:
    """How much the skin bends, 1/mm, valleys up: along the layout to the right, up it, and the mixed part. sigma: texels over which slopes are evened first."""
    out = []
    for i in (0, 1):
        a = even(slopes[..., i], w + 1e-4, sigma)
        gu, gv = np.zeros_like(a), np.zeros_like(a)
        gu[:, 1:-1], gv[1:-1] = (a[:, 2:] - a[:, :-2]) / 2, (a[:-2] - a[2:]) / 2
        gu = gu / skin.right
        out.append((gu, (gv - skin.lean * gu) / skin.up))
    return np.dstack([out[0][0], out[1][1], (out[0][1] + out[1][0]) / 2])


def strokes(texel: float, long: float = LONG) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For every direction (angle from the right, upwards) a stretch of a line: its two halves, and the whole."""
    r = int(np.ceil(long / 2 / texel))
    y, x = np.mgrid[r : -r - 1 : -1, -r : r + 1].astype(np.float32) * texel
    out = []
    for i in range(WAYS):
        c, s = np.cos(np.pi * i / WAYS), np.sin(np.pi * i / WAYS)
        t, n = x * c + y * s, -x * s + y * c
        k = np.exp(-0.5 * (n / (0.55 * texel)) ** 2) * np.clip(long / 2 + 0.5 * texel - np.abs(t), 0, texel) / texel
        a, b = k * (t >= 0), k * (t <= 0)
        out.append((a / a.sum(), b / b.sum(), k / k.sum()))
    return out


def find(views: list[tuple[np.ndarray, np.ndarray]], skin: Skin) -> tuple[np.ndarray, np.ndarray]:
    """views: slopes the portrait's normals give the skin, and how far they are believed. Returns how surely each place lies in a line, 0 to 1, and which way that runs (from the right, upwards).
    Every picture is searched by itself: they lie on each other to half a millimetre, and a fine line is no wider."""
    line, way = np.zeros(views[0][1].shape, np.float32), np.zeros(views[0][1].shape, np.float32)
    f = lambda v, k: cv2.filter2D(v.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
    for slopes, w in views:
        texel = float(np.median(skin.mm[w > 0.5]))
        known = np.clip(w, 0, 1)
        kernels = strokes(texel)
        seen = [(np.maximum(f(known, a), 0.4), np.maximum(f(known, b), 0.4)) for a, b, _ in kernels]
        amid = smooth((inside(w, texel) - EDGE[0]) / (EDGE[1] - EDGE[0])) * np.clip(w * 2, 0, 1)
        for sigma in (0.35, 0.8, 1.6):  # mm: fine folds and broad ones
            k = bends(slopes, w, skin, sigma / texel)
            best, at = np.zeros(w.shape, np.float32), np.zeros(w.shape, np.float32)
            net = np.zeros(w.shape, np.float32)
            for i, ((a, b, _), (wa, wb)) in enumerate(zip(kernels, seen)):
                c, s = np.cos(np.pi * i / WAYS), np.sin(np.pi * i / WAYS)
                v = np.clip(k[..., 0] * s * s + k[..., 1] * c * c - 2 * k[..., 2] * s * c, -0.03, 0.3) * known  # the bend across this direction
                both = np.minimum(f(v, a) / wa, f(v, b) / wb)
                at, best = np.where(both > best, np.pi * i / WAYS, at), np.maximum(best, both)
                net += np.maximum(both, 0) ** 2 / WAYS
            usual = np.sqrt(even(net, w + 1e-4, 6.0 / texel))  # what the net of pores reaches in any direction hereabouts
            v = smooth((best / (usual + 0.25 * LEAST) - CLEAR[0]) / (CLEAR[1] - CLEAR[0])) * smooth((best * (0.5 + sigma) / LEAST - 0.5) / 0.5) * amid
            c, s = np.cos(at), np.sin(at)
            head = skin.bend[..., 0] * s * s + skin.bend[..., 1] * c * c - 2 * skin.bend[..., 2] * s * c
            v = v * smooth((best + head) / (0.3 * LEAST))  # a bridge of the nose that ought to be flatter is no fold
            way, line = np.where(v > line, at, way), np.maximum(line, v)
    texel = float(np.median(skin.mm[views[0][1] > 0.5]))
    _, which, box, _ = cv2.connectedComponentsWithStats((line > 0.3).astype(np.uint8), connectivity=8)
    short = np.hypot(box[:, 2], box[:, 3]) * texel < SHORT  # pores that happen to stand in a row
    short[0] = False
    line[cv2.dilate(short[which].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    return line.astype(np.float32), way.astype(np.float32)


def inside(w: np.ndarray, texel: float) -> np.ndarray:
    """mm from every place to where the skin ends that a picture shows: at a lid, a brow, a lip, hair. A single lash is no end."""
    return cv2.distanceTransform(cv2.morphologyEx((w > 0.3).astype(np.uint8), cv2.MORPH_CLOSE, disk(1.2 / texel)), cv2.DIST_L2, 5) * texel


def beside(line: np.ndarray, way: np.ndarray, texel: float) -> tuple[np.ndarray, np.ndarray]:
    """What belongs to a line: 1 in it, running out to both sides; and which way the nearest line runs."""
    far, near = cv2.distanceTransformWithLabels((line <= 0.5).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ways = np.zeros(int(near.max()) + 1, np.float32)
    on = line > 0.5
    ways[near[on]] = way[on]
    return smooth(1.15 - far * texel / BESIDE).astype(np.float32), np.where(on, way, ways[near]).astype(np.float32)


def along(v: np.ndarray, w: np.ndarray, way: np.ndarray, texel: float, long: float = MEAN) -> np.ndarray:
    """v averaged along the lines' direction at every place, over what w lets count."""
    out, sure = np.zeros_like(v, np.float32), np.zeros(w.shape, np.float32)
    f = lambda a, k: cv2.filter2D(a.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
    at = way / np.pi * WAYS
    for i, (_, _, k) in enumerate(strokes(texel, long)):
        m = np.clip(1 - np.abs((at - i + WAYS / 2) % WAYS - WAYS / 2), 0, 1).astype(np.float32)
        if m.any():
            out += (m[..., None] if v.ndim == 3 else m) * f(v * (w[..., None] if v.ndim == 3 else w), k)
            sure += m * f(w, k)
    return out / np.maximum(sure, 0.05)[(...,) + (None,) * (v.ndim - 2)]
