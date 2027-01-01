"""Where a second pass may draw skin anew, and where the picture underneath must hold.

White: drawn from words alone, so the skin comes out as real as in a picture made from nothing. HOLD: held until the noise is down to about half, so eyes, lips,
nostrils, brows, outlines and the marks that are there stay exactly where they are.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import crops

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYES = ([463, 341, 256, 252, 253, 254, 339, 255, 359, 467, 260, 259, 257, 258, 286, 414], [243, 112, 26, 22, 23, 24, 110, 25, 130, 247, 30, 29, 27, 28, 56, 190])
BROWS = ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276])
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSTRILS = ([97, 98, 64, 240, 75, 60, 20, 242], [326, 327, 294, 460, 305, 290, 250, 462])
NOSE = [98, 97, 2, 326, 327, 294, 278, 344, 275, 4, 45, 115, 48, 64]


def skin(rgb: np.ndarray) -> np.ndarray:
    """Pixels with the colour of fair skin, without hair, cloth and paper."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    ok = (L > 28) & (L < 93) & (a > 4) & (a < 30) & (b > 4) & (b < 34) & (b < a * 1.9 + 6)
    return cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def marks(rgb: np.ndarray, px: float) -> np.ndarray:
    """Freckles and moles that are already there: small spots darker and browner than the skin around them. `px`: pixels per millimetre."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    out = np.zeros(rgb.shape[:2], np.uint8)
    for mm in (.6, 1.1):
        s = max(.6, mm * px)
        d = cv2.GaussianBlur(lab, (0, 0), s * .5) - cv2.GaussianBlur(lab, (0, 0), s * 2.2)
        hit = ((d[..., 0] < -1.6) & (d[..., 1] + d[..., 2] > .5)).astype(np.uint8)
        n, lab_, st, _ = cv2.connectedComponentsWithStats(hit)
        for i in range(1, n):
            w, h, area = st[i, 2], st[i, 3], st[i, 4]
            if max(w, h) < 5 * px and max(w, h) < 3 * min(w, h) + 1 and area >= 2:
                out[lab_ == i] = 1
    return out > 0


def face(rgb: np.ndarray, hold: float, keep_marks: bool = True, nose: bool = True) -> np.ndarray:
    """0 to 1 for a crop with one face, at the size of the crop. `nose` False leaves only the nostrils out, not the whole tip of the nose."""
    h, w = rgb.shape[:2]
    p = crops.face(rgb if w > 700 else cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))[:, :2] / (1 if w > 700 else 2)
    wide = float(np.hypot(*(p[454] - p[234])))
    fill = lambda idx: cv2.fillPoly(np.zeros((h, w), np.uint8), [np.round(p[idx]).astype(np.int32)], 1)
    grow = lambda m, share: cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(share * wide) + 1,) * 2))
    free = cv2.erode(fill(OVAL), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(.035 * wide) + 1,) * 2))
    for idx, share in ((EYES[0], .035), (EYES[1], .035), (BROWS[0], .05), (BROWS[1], .05), (LIPS, .03), *([(NOSE, .02)] if nose else [(NOSTRILS[0], .03), (NOSTRILS[1], .03)])):
        free[grow(fill(idx), share) > 0] = 0
    bare = skin(rgb)
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), .01 * wide).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    own = np.median(lab[(free > 0) & bare], 0)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    in_face = (chroma < np.hypot(own[1], own[2]) + 15) & (lab[..., 0] > own[0] - 45)  # inside the face only strands of hair are not skin, however deep the shadow
    bare &= (lab[..., 0] > own[0] - 24) & (chroma < np.hypot(own[1], own[2]) + 9)
    # the forehead above the face points and the neck below them, away from hair, cloth and the jaw
    rest = cv2.distanceTransform(cv2.morphologyEx(bare.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.DIST_L2, 5) > .045 * wide
    y = np.arange(h)[:, None]
    over = rest & (y < p[151][1]) & (np.arange(w)[None] > p[127][0]) & (np.arange(w)[None] < p[356][0])
    under = rest & (y > p[152][1]) & (grow(fill(OVAL), .05) == 0)
    free = ((free > 0) & in_face) | over | under
    if keep_marks:
        free &= cv2.dilate(marks(rgb, wide / 135).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    m = np.where(free, 1.0, hold).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), .006 * wide)
