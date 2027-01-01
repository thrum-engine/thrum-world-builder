"""Extract a single blade and its attachment from an isolated concept view."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ..geometry.isolate import bounds, read_subject as isolate_subject


def read_subject(path, crop=None, *, one_leaf=True):
    return isolate_subject(path, crop, single=one_leaf)


def neck(mask):
    # Follow the central narrow stalk from below. A palmately lobed
    # leaf can have large basal lobes lower than the attachment.
    left, top, right, bottom = bounds(mask)
    w, h = right-left, bottom-top
    x = float(np.where(mask[bottom-1])[0].mean())
    shaft = []
    for y in range(bottom-1, bottom-1-int(.50*h), -1):
        ix = np.flatnonzero(mask[y])
        if not ix.size:
            break
        k = int(ix[np.abs(ix-x).argmin()])
        if abs(k-x) > max(w*.055, 4):
            break
        gaps = np.where(~mask[y])[0]
        lo = gaps[gaps < k].max(initial=-1) + 1
        hi = gaps[gaps > k].min(initial=mask.shape[1])
        if hi-lo > w * .12:
            break
        x = (lo + hi - 1) * .5
        shaft.append(hi-lo)
    n = len(shaft)
    # A narrow, almost constant width followed by a sudden flare
    # differentiates most petioles from the tapering blade tip.
    if n < max(3, h*.02) or np.median(shaft) > .086*w:
        n = 0
        x = np.where(mask[bottom-1])[0].mean()
    return float(x), bottom-1-n, n, n/h


def orient(rgb, alpha, tip):
    def score(i):
        mask = np.rot90(alpha, i) > .5
        x0, y0, x1, y1 = bounds(mask)
        x, _, _, shaft = neck(mask)
        alignment = abs((x-x0)/(x1-x0)-.5)
        return min(.3, shaft) - .16*alignment + .04 * min(2, (y1-y0)/(x1-x0))
    tips = ["up", "right", "down", "left"]
    k = max(range(4), key=score) if tip == "auto" else tips.index(tip)
    return np.rot90(rgb, k), np.rot90(alpha, k).copy(), tips[k]


def isolate(rgb, alpha, width_m, size):
    mask = alpha > .5
    x, y, stalk, _ = neck(mask)
    _, top, _, end = bounds(mask)
    pigment, diameter_px = None, 0
    if stalk:
        labels, _ = ndi.label(mask[y+1:], structure=np.ones((3, 3)))
        # Retain downward lobes, discarding only the component that
        # reaches the end of the stalk.
        roots = labels[end-y-2]
        stem = np.isin(labels, np.unique(roots[roots != 0]))
        # Sample only opaque interior tissue. The outer pixels of a
        # thin stalk often borrow colour from a bright studio backdrop.
        core = ndi.binary_erosion(stem) & (alpha[y+1:] > .94)
        if core.sum() > 5:
            pigment = np.median(rgb[y+1:][core], axis=0).astype(float).round(5).tolist()
        diameter_px = float(np.median(stem[:stalk].sum(axis=1)))
        alpha[y+1:][ndi.binary_dilation(stem)] = 0
    mask = alpha > .5
    x0, y0, x1, y1 = bounds(mask)
    w, h = x1-x0, y1-y0
    if w < 24 or y-top < 42 or not .09 < w/(y-top) < 2.45:
        raise ValueError("Need a blade at least 24 × 42 px, tip above stalk. Set tip or crop as needed.")
    tip_x = np.where(mask[y0:y0+max(2, int(.018*h))])[1].mean()
    if abs(tip_x-x) > w*.51:
        raise ValueError("Align the petiole and tip vertically or choose another tip direction.")
    pp = (y-top)/w
    length_m = pp*width_m
    # Project onto a square texture without changing the blade aspect.
    # A four percent transparent border protects the adjacent age tiles.
    scale = size*.92/max(w, h)
    span = (max(2, round(w*scale)), max(2, round(h*scale)))
    a, b = (size-span[0])//2, (size-span[1])//2
    src = np.concatenate([rgb, alpha[..., None]], axis=2)[y0:y1, x0:x1]
    core = Image.fromarray((src*255+.5).astype("uint8")).resize(span, Image.Resampling.LANCZOS)
    tex = np.zeros((size, size, 4), dtype=np.float32)
    tex[b:b+span[1], a:a+span[0]] = np.asarray(core) / 255.0
    u0 = (a+(x+.5-x0)*span[0]/w)/size
    v0 = (b+(y+.5-y0)*span[1]/h)/size
    u1 = (a+(tip_x+.5-x0)*span[0]/w)/size
    return tex, {
        "width_m": width_m, "length_m": length_m, "petiole_m": width_m*stalk/w,
        "petiole_srgb": pigment, "petiole_diameter_m": width_m*diameter_px/w,
        "width_px": w, "length_px": y-top, "petiole_px": stalk, "base": [float(u0), float(v0)],
        "tip": [float(u1), (b+.5)/size], "m_per_uv": width_m*size/span[0],
        "area_m2": float(mask.sum()) * (width_m/w)**2,
        "coverage": float(mask.sum()/(w*h)),
    }


def crown(path):
    _, alpha, metadata = read_subject(path, one_leaf=False)
    mask = alpha > .5
    a, b, c, d = bounds(mask)
    scale = c-a
    bands = []
    for row in np.array_split(mask[b:d, a:c][::-1], 16):
        ix = np.where(row)[1]
        if len(ix):
            left, right = np.quantile(ix, [.018, .982])
            bands.append([round(float(left)/scale, 4), round(float(right+1)/scale, 4)])
        else:
            bands.append([.5, .5])
    return {**metadata, "width_height": scale/(d-b), "bottom_up": bands}
