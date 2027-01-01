"""Recover the biting edges hidden by a closed bite from an open, filmed jaw.

This is evidence about the relative shape of one row. The fit of teeth to
skull and the jaw hinge still come from the subject. Measurements here use the
frontal exposure of an accepted multi-camera take and its fitted camera axes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mouth_anatomy import ALL, NAMES

# Follow the cutting edge through the premolars. The rear molars cannot
# be separated reliably from cheek and tongue in frontal views.
LOWER = (45, 44, 43, 42, 41, 31, 32, 33, 34, 35)
MIDDLE = (41, 31)


def opened(down: np.ndarray, separation: np.ndarray, pivot: np.ndarray,
           top: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate about the actual jaw joint until the central edges span the measured gap."""
    a = low - pivot
    # (down . turn(x, angle) . a) + down . (pivot-top) = separation
    sine = down[:, 2] * a[1] - down[:, 1] * a[2]
    cosine = down[:, 1:] @ a[1:]
    rhs = separation - down @ (pivot - top) - down[:, 0] * a[0]
    amplitude = np.hypot(sine, cosine)
    theta = np.arcsin(np.clip(rhs / np.maximum(amplitude, 1.e-9), -1, 1)) - np.arctan2(cosine, sine)
    valid = (amplitude > abs(rhs)) & (theta >= 0) & (theta < np.pi / 4)
    return theta, valid


def rotated(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.column_stack((axis[:, 0], axis[:, 1]*c + axis[:, 2]*s, axis[:, 2]*c - axis[:, 1]*s))


def visible(mask: np.ndarray, box: np.ndarray, centre: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """Measured inner edge of the lower row, with clear mouth above it. Millimetres."""
    from .filmed import LOWER_TEETH, UPPER_TEETH, UPPER_LIP, LOWER_LIP

    scale = len(mask) / box[2]
    mm = px * scale
    origin = (centre - box[:2] + .5)*scale - .5
    tooth = mask == LOWER_TEETH
    row = tooth.argmax(0)
    # A white strip alone may be the two rows together. Require a clear
    # separation from upper enamel and from either occluding lip.
    occludes = (mask == UPPER_TEETH) | (mask == UPPER_LIP) | (mask == LOWER_LIP)
    n = max(1, int(np.ceil(mm)))
    has_room = (tooth.sum(0) >= n) & (row >= n)
    cols = np.arange(len(mask))
    for j in range(1, n+1):
        has_room &= ~occludes[np.maximum(0, row-j), cols]
    i = cols[has_room]
    return (i-origin[0])/mm, (row[i]-origin[1]-.5)/mm


def sample(x: np.ndarray, y: np.ndarray, at: float, half: float) -> float:
    # A lone column at the end of the opening is almost always an occlusion.
    keep = abs(x - at) <= half
    if keep.sum() < 3 or x[keep].min() >= at or x[keep].max() <= at:
        return np.nan
    return float(np.median(y[keep]))


@dataclass
class Edge:
    index: int
    columns: np.ndarray
    heights: np.ndarray
    px: float
    gap: float
    right: np.ndarray
    down: np.ndarray


def read(path: Path, *, basis=None) -> list[Edge]:
    from .speech import aperture

    if not path.name.endswith("_clean.npz"):
        raise ValueError(f"Expected fitted film track, got {path.name}")
    with np.load(path) as a:
        if "capture" not in a or len(a["cameras"]) < 2:
            raise ValueError("Dental movement requires a multiview performance")
        points, px, down, right = aperture.registered_projection(a, basis)
    with np.load(path.with_name(path.name.removesuffix("_clean.npz") + "_seen.npz")) as s:
        boxes, masks = s["parts_box"], s["parts"]
    if len(points) != len(boxes) or len(points) != len(masks):
        raise ValueError("Dental video frames and labels disagree")
    out = []
    for i, (m, b, p, k) in enumerate(zip(masks, boxes, points, px)):
        _, _, upper, lower, high, low = aperture.observe(m, b, p, k)[0]
        if high > 1 and low > 1 and lower-upper > 2:
            x, y = visible(m, b, p[:, aperture.CENTRE].mean(0), k)
            if len(x):
                out.append(Edge(i, x, y, k, lower-upper, right[i], down[i]))
    return out


def vertices(teeth, p: np.ndarray, k: int) -> np.ndarray:
    """Centre of the tip, excluding worn sides and rounded corners."""
    s = teeth.slice(k)
    height = p[s, 1] * (1 if k > 30 else -1)
    return s.start + np.flatnonzero(height >= height.max() - .25)


class Evidence:
    def __init__(self, pivot: np.ndarray, takes: list[list[Edge]]):
        self.pivot = np.asarray(pivot, dtype=float)
        self.takes = takes
        self.summary = []

    def terms(self, teeth, p: np.ndarray, J: np.ndarray | None = None):
        ids = {k: vertices(teeth, p, k) for k in (*LOWER, 11, 21)}
        t = {k: p[i].mean(0) for k, i in ids.items()}
        top = (t[11] + t[21]) * .5
        low = (t[41] + t[31]) * .5
        self.summary = []
        for num, take in enumerate(self.takes):
            if not take:
                continue
            down, right = (np.stack([getattr(e, key) for e in take]) for key in ("down", "right"))
            theta, ok = opened(down, np.array([e.gap for e in take]), self.pivot, top, low)
            d, r = rotated(down, theta), rotated(right, theta)
            obs = {}
            for k in LOWER:
                x = r @ (t[k] - low)
                # The tongue can hide one lateral without hiding its neighbour.
                obs[k] = np.array([sample(e.columns, e.heights, u, 1.5) for u, e in zip(x, take)])
            mid = (obs[41]+obs[31])*.5
            metric = np.array([1/e.px for e in take])
            for k in LOWER:
                if k == 31:  # the two central offsets sum to zero
                    continue
                residual = obs[k] - mid - d @ (t[k]-low)
                good = ok & np.isfinite(residual)
                if good.sum() < 3:
                    continue
                m = np.median(residual[good])
                scatter = 1.4826 * np.median(abs(residual[good]-m))
                pixel = np.median(metric[good])
                keep = good & (abs(residual - m) <= 2.5 * np.hypot(scatter, pixel))
                # Include quantisation and a common boundary uncertainty as
                # well as the scatter between the independent observations.
                sd = np.sqrt((pixel*.25)**2 + (pixel**2 + scatter**2)/keep.sum())
                self.summary.append(dict(take=num, number=k, frames=int(keep.sum()), mm=round(float(m), 3),
                                         uncertainty=round(float(sd), 3)))
                if J is None:
                    continue
                axis = np.median(d[keep], axis=0)
                row = np.zeros(len(ALL) * len(NAMES))
                for j, weight in ((k, 1.), (41, -.5), (31, -.5)):
                    row.reshape(len(ALL), -1)[ALL.index(j)] += weight * axis @ J[ids[j]].mean(0)
                i = np.flatnonzero(row)
                yield i, row[i] / sd, m / sd

    def add(self, teeth, p: np.ndarray, J: np.ndarray, H: np.ndarray, g: np.ndarray):
        for i, row, r in self.terms(teeth, p, J):
            g[i] += r * row
            H[np.ix_(i, i)] += np.outer(row, row)

