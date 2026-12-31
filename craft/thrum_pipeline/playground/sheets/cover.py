"""Is she dressed? Colours alone, so it can run before a picture is ever saved. A picture that fails is not kept."""
from __future__ import annotations

import cv2
import numpy as np

LEAST = 0.80  # share of the places where cloth has to be that show grey cloth. Skin in any light has more colour than this
CHROMA = 9.0


def grey(rgb: np.ndarray) -> np.ndarray:
    """Pixels that can be grey cloth: hardly any colour, and neither the white ground nor black."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return (np.hypot(lab[..., 1], lab[..., 2]) < CHROMA) & (lab[..., 0] < 88)


def fields_covered(rgb: np.ndarray, cloth: np.ndarray, boxes: list[tuple[str, int, int, int, int]]) -> dict[str, float]:
    """For every box (id, x, y, w, h, in pixels of `cloth`): the share of the clay's cloth, less its rim, that is grey cloth in the picture. `cloth` may be smaller than the picture."""
    h, w = cloth.shape
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    is_grey, out = grey(small), {}
    for name, x, y, bw, bh in boxes:
        part = cloth[y:y + bh, x:x + bw].astype(np.uint8)
        r = max(3, round(bh / 1024 * 13)) | 1
        core = cv2.erode(part, np.ones((r, r), np.uint8)) > 0
        if core.sum() > 60:
            out[name] = float(is_grey[y:y + bh, x:x + bw][core].mean())
    return out


def figure_covered(rgb: np.ndarray) -> dict[str, float]:
    """One standing figure from the front on a plain ground: the share of chest and pelvis that is grey cloth."""
    from ...sculpt.joint.pictures import whole
    im, fg = whole.figure(rgb)
    ys = np.flatnonzero(fg.sum(1) > 4)
    if not len(ys):
        return {"chest": 0.0, "pelvis": 0.0}
    top, tall = ys[0], ys[-1] - ys[0]
    x = np.nonzero(fg[top + int(.62 * tall):top + int(.70 * tall)])[1].mean()  # between the legs; arms are above
    g = grey(im)
    zone = lambda a, b, half: float(g[top + round(a * tall):top + round(b * tall), round(x - half * tall):round(x + half * tall)].mean())
    return {"chest": zone(.262, .295, .072), "pelvis": zone(.475, .515, .035)}
