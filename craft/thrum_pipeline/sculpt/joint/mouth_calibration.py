"""Measure enamel in recorded speech, using the speaker's own cheek as the reference.

Bared-teeth stills reveal colour differences between teeth. They are often
exposed differently from a talking face. Sample the central incisors of each
arch independently. Lighting is never animated by this module.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from . import film


@lru_cache(maxsize=1)
def cheeks():
    """The same head vertices as the two cheek regions in mouth_fit.colours."""
    from .face_reader import HEAD
    from .model import Skin

    adapter = Skin().adapter
    ids, body = adapter.compute_head_correspondence()
    groups = adapter.vertex_groups
    side = (np.asarray(groups["left_cheek_region"]) > .5) | (np.asarray(groups["right_cheek_region"]) > .5)
    ids = ids[side[body]]
    with np.load(HEAD, allow_pickle=True) as f:
        return (f["template_vertex_positions"][ids].copy(), f["vertex_identity_basis"][:, ids].copy(),
                f["expression_basis"][:, ids].copy())


def projected(track):
    rest, identity, shapes = cheeks()
    p = rest + np.tensordot(track["beta"], identity, 1) + np.tensordot(track["psi"], shapes, 1)
    q = np.einsum("tjk,tlk->tjl", p, track["turn"]) + track["place"][:, None]
    return q[..., :2] / q[..., 2:] * track["focal"] + track["size"][::-1]/2


def core(mask, box, centre, scale, size, *, lower=False):
    """Erode in the recording's pixels to reject red bleed from the lips."""
    from .filmed import LOWER_TEETH, UPPER_TEETH

    h, w = size
    r = len(mask) / box[2]
    # Restrict the search to the two incisors. The halo is for erosion only.
    width = max(1, int(np.ceil(9*scale)))
    x0, y0 = np.floor(centre).astype(int)
    height = max(1, int(np.ceil(24*scale)))
    left, top = max(x0-width, 0), max(y0-height, 0)
    x = np.arange(left, min(x0+width+1, w))
    y = np.arange(top, min(y0+height+1, h))
    if not len(x) or not len(y):
        return None
    ix = np.rint((x + .5 - box[0])*r - .5).astype(int)
    iy = np.rint((y + .5 - box[1])*r - .5).astype(int)
    label = LOWER_TEETH if lower else UPPER_TEETH
    row = mask[np.ix_(iy.clip(0, len(mask)-1), ix.clip(0, len(mask)-1))] == label
    row[:, (ix<0)|(ix>=len(mask))] = False
    row[(iy<0)|(iy>=len(mask))] = False
    clear = cv2.distanceTransform(row.astype("u1"), cv2.DIST_L2, 5)
    v, u = np.where((clear >= max(1.5, .9*scale)) & (abs(x-centre[0]) < 6*scale))
    if len(u) < max(4, 2*scale*scale):
        return None
    return y[v], x[u]


def sample(image, where, facing):
    """Ratio of tooth exitance to nearby skin in linear scene light."""
    h, w = image.shape[:2]
    p = np.rint(facing).astype(int)
    valid = np.all(np.isfinite(facing), 1) & np.all((p>=0)&(p<[w,h]), 1)
    if not len(p) or valid.sum() < len(p)/2:
        return None
    x, y = p[valid].T
    v, u = where
    skin = np.median(film.scene(film.linear(image[y,x,::-1])), 0)
    tooth = np.median(film.scene(film.linear(image[v,u,::-1])), 0)
    if (skin<=0).any() or (tooth<=0).any() or not np.isfinite(skin+tooth).all():
        return None
    return tooth/skin


def read(path: Path, *, basis=None, edges=None):
    """Read both arches from the verified panel, decoding each exposure once."""
    from . import mouth_edges
    from .speech import aperture

    stem = path.name.removesuffix("_clean.npz")
    with np.load(path) as a:
        if "capture" not in a or len(a["cameras"]) < 2 or stem != "paired_"+str(a["capture"])[:24]:
            raise ValueError(f"Unregistered dental references in {path}")
        points, factors, down, right = aperture.registered_projection(a, basis)
        facing = projected(a)
        h, w = a["size"]
    with np.load(path.with_name(stem+"_seen.npz")) as s:
        boxes, labels = s["parts_box"], s["parts"]
    if len(facing) != len(labels) or len(boxes) != len(labels):
        raise ValueError("Dental video frames and labels disagree")
    # Identical calibrations can share the same lossless panel in several
    # library snapshots. The head digest in the filename identifies its fit.
    front = next(iter(sorted((path.parent/"capture").glob("*/"+stem+".mov"))), None)
    if not front:
        raise FileNotFoundError(f"Missing registered dental panel for {path}")
    upper, lower = [], []
    video = cv2.VideoCapture(str(front))
    try:
        for i, (m, b, q, k) in enumerate(zip(labels, boxes, points, factors, strict=True)):
            ok, image = video.read()
            if not ok or image.shape[:2] != (h,w):
                raise ValueError(f"Missing dental exposure {i} of {front}")
            if edges is not None:
                edge = mouth_edges.frame(i, m, b, q, k, right[i], down[i], image)
                if edge is not None:
                    edges.append(edge)
            centre = q[:, aperture.CENTRE].mean(0)
            for is_lower, samples in ((False, upper), (True, lower)):
                where = core(m, b, centre, k, (h,w), lower=is_lower)
                if where is None:
                    continue
                ratio = sample(image, where, facing[i])
                if ratio is not None:
                    samples.append(ratio)
        if video.grab():
            raise ValueError(f"Unlabelled exposures in {front}")
    finally:
        video.release()
    if not upper and not lower:
        return None
    result = dict(capture=stem, frames=len(upper))
    if upper:
        result["relative"] = np.median(upper, 0).tolist()
    if lower:
        result["lower"] = dict(frames=len(lower), relative=np.median(lower, 0).tolist())
    return result


def balanced(observations, *, lower=False):
    """A long grin in one take must not outweigh the other readings."""
    distinct = {}
    for q in observations:
        if q:
            arch = q.get("lower") if lower else q
            if arch and arch["frames"] > 0:
                distinct[q["capture"]] = arch
    if not distinct:
        return None
    values = np.asarray([s["relative"] for s in distinct.values()], dtype=float)
    if values.shape != (len(distinct), 3) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError("Invalid measured enamel reflectance")
    return np.median(values, 0)


def arch_colours(observations, cheek):
    """Keep the per-tooth variations measured in the stills. Specify a
    separate base only where speech reveals the actual incisor surfaces.
    """
    from .mouth_fit import ENAMEL, natural, rgb

    observations = list(observations)
    result = {}
    for lower, key in ((False, "enamel_film"), (True, "enamel_lower_film")):
        relative = balanced(observations, lower=lower)
        if relative is not None:
            result[key] = rgb(natural(relative * cheek, ENAMEL)).round(5).tolist()
    return result
