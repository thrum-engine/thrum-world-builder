"""Procedural chart and streaked limewash for shop and landing surfaces."""

import cv2
import numpy as np

from ..harbour.tiles import relief


def limewash():
    rng = np.random.default_rng(4332)
    n = 512
    y, x = np.indices((n, n), dtype=np.float32) / n

    def grain(rows, cols):
        field = rng.normal(0.0, 1.0, (rows, cols)).astype("f")
        return cv2.resize(field, (n, n), interpolation=cv2.INTER_CUBIC)

    stucco = grain(12, 12) * 0.63 + grain(38, 38) * 0.29 + grain(74, 74) * 0.164
    grit = grain(416, 416)
    drips = np.maximum(0, grain(3, 92) * 0.7 + grain(18, 194) * 0.3)
    wet = (np.exp(-y * 9.0) + np.exp((y - 1) * 10)) * (0.32 + drips)
    damp = np.clip((y - 0.91) * 18 + 0.37 * stucco + grit * 0.09, 0, 1)
    tone = 233 + stucco * 12 + grit * 10 - wet * 21 - damp * 25
    rgb = tone[:, :, None] * np.stack((1 - damp * 0.098, 1 - damp * 0.042, 1 - damp * 0.046), 2)
    return rgb.round().clip(0, 255).astype("uint8"), relief(stucco * 0.004 + grit * 0.0007, (4.4, 5.2))


def chart():
    """Invented tidal survey in faded ink, no maps, captures or external art."""
    h, w = 256, 512
    y, x = np.indices((h, w), dtype=np.float32)
    rng = np.random.default_rng(883)
    y0 = 138 + 38 * np.sin(x / 113) + 11 * np.sin(x / 38)
    noise = rng.normal(0, 1, (44, 71)).astype("f")
    shoal = abs(y - y0) + 19 * np.sin(x / 38 + y / 98) + 7 * np.cos(x / 11)
    shoal += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * 3.1
    paper = np.empty((h, w, 3), dtype="uint8")
    paper[:] = (224, 206, 166)
    paper[shoal < 51] = (174, 191, 176)
    paper[shoal < 39] = (125, 163, 165)
    paper[shoal < 25] = (115, 145, 147)
    ink = (67, 74, 57)
    for threshold in (25, 39, 51):
        contours, _ = cv2.findContours(np.uint8(shoal < threshold), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(paper, contours, -1, ink, 1, cv2.LINE_AA)
    for dy in (7, 11):
        cv2.rectangle(paper, (dy, dy), (w - dy, h - dy), ink, 1, cv2.LINE_AA)
    for i in range(32, w - 24, 21):
        v = round(float(y0[0, i]))
        cv2.circle(paper, (i, v), 3, (150, 47, 28), -1, cv2.LINE_AA)
    cx, cy = 421, 57
    for radius in (13, 19, 24):
        cv2.circle(paper, (cx, cy), radius, ink, 1, cv2.LINE_AA)
    for i in range(8):
        angle = np.pi * i / 4
        end = (cx + round(29 * np.cos(angle)), cy + round(29 * np.sin(angle)))
        cv2.line(paper, (cx, cy), end, ink, 1, cv2.LINE_AA)
    for i in range(5):
        thick = 2 if i == 0 else 1
        cv2.line(paper, (29, 29 + i * 7), (112 - i * 6, 29 + i * 7), ink, thick, cv2.LINE_AA)
    grit = rng.normal(0.0, 4, (h, w, 1))
    return (paper + grit).round().clip(0, 255).astype("uint8"), relief(grit[:, :, 0] * 0.000008, (1.4, 0.74))
