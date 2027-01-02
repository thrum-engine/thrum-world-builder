"""Measure both cutting edges from calibrated films of speech.

The two rows supply independent evidence of relative crown height. The fit of teeth to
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
UPPER = (15, 14, 13, 12, 11, 21, 22, 23, 24, 25)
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


def visible(mask: np.ndarray, box: np.ndarray, centre: np.ndarray, px: float, *, upper: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The cutting edge where the opposite row and lips leave a clear view. Millimetres."""
    from .filmed import LOWER_TEETH, UPPER_TEETH, UPPER_LIP, LOWER_LIP

    scale = len(mask) / box[2]
    mm = px * scale
    origin = (centre - box[:2] + .5)*scale - .5
    # Orient the rows alike with the enamel below its cutting edge.
    if upper:
        mask = mask[::-1]
    tooth = mask == (UPPER_TEETH if upper else LOWER_TEETH)
    row = tooth.argmax(0)
    # A white strip alone may be the two rows together. Require a clear
    # separation from the opposite row and from either occluding lip.
    occludes = (mask == (LOWER_TEETH if upper else UPPER_TEETH)) | (mask == UPPER_LIP) | (mask == LOWER_LIP)
    n = max(1, int(np.ceil(mm)))
    has_room = tooth.any(0) & (row >= n) & (row + n <= len(mask))
    cols = np.arange(len(mask))
    for j in range(1, n+1):
        has_room &= ~occludes[np.maximum(0, row-j), cols]
        has_room &= tooth[np.minimum(len(mask)-1, row+j-1), cols]
    i = cols[has_room]
    level = len(mask)-row[i] if upper else row[i]
    return (i-origin[0])/mm, (level-origin[1]-.5)/mm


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
    top: tuple[np.ndarray, np.ndarray] | None = None


def refine(image: np.ndarray, centre: np.ndarray, px: float, columns, *, upper=False):
    """Locate a labelled edge on the original camera pixels.

    A generator or a segmenter can draw a straight band of enamel across a
    dark contact. Use only a transition from shadow into a brighter surface
    in the expected direction. The two sides of the probe span less than
    the one millimetre of free view required by visible().
    """
    import cv2

    x, y = columns
    if not len(x):
        return columns
    sign = -1 if upper else 1
    height, width = image.shape[:2]
    base = np.rint(centre[0] + x*px)
    # A high-resolution label is still only one sample per film column.
    base = np.unique(base[(base >= 0) & (base < width)])
    if not len(base):
        return x[:0], y[:0]
    u = (base-centre[0])/px
    rows = (np.interp(u, x, y)*px + centre[1])[:, None]
    shift = np.linspace(-2., 2., 65)[None]
    col = np.broadcast_to(base[:, None], (len(u), shift.shape[1])).astype("f")
    green = image[..., 1].astype("f")

    def at(offset):
        v = (rows + sign*px*(shift+offset)).astype("f")
        return cv2.remap(green, col, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    near, far = at(-.38), at(.38)
    power = far-near
    # Prefer the nearest of equally strong edges. A maximum on the
    # search boundary is censored, not a measured cutting edge.
    i = np.arange(len(u))
    k = np.argmax(power - 11.*abs(shift), axis=1)
    peak = power[i, k]
    # The contrast is constant across a sharp edge narrower than
    # the probe. Locate the half-height crossing within that interval
    # instead of biasing the answer towards the original mask.
    dark = near[i, k]
    half = dark + .5*peak
    centreline = shift[0, k][:, None]
    left, right = centreline-.38, centreline+.38
    for _ in range(6):
        middle = (left+right)*.5
        v = (rows + sign*px*middle).astype("f")
        value = cv2.remap(green, col[:, :1], v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        low = value < half[:, None]
        left, right = np.where(low, middle, left), np.where(low, right, middle)
    level = rows[i, 0] + (left+right)[:, 0]*.5*sign*px
    good = ((peak > 28.) & (far[i, k] > 74.) & (k > 0) & (k < shift.size-1)
            & (level > px) & (level+px < height))
    return u[good], (level[good]-centre[1])/px


def frame(i, labels, box, points, px, right, down, image=None) -> Edge | None:
    from .speech import aperture

    _, _, upper, lower, high, low = aperture.observe(labels, box, points, px)[0]
    # The lower row needs a measured opening to resolve the hinge.
    # An upper central pair can be read even when the lower lip hides
    # the other row, provided the cutting edges themselves are clear.
    if not high > 1:
        return None
    centre = points[:, aperture.CENTRE].mean(0)
    top = visible(labels, box, centre, px, upper=True)
    gap = lower-upper if low > 1 and lower-upper > 2 else 0.
    bottom = visible(labels, box, centre, px) if gap else (np.empty(0), np.empty(0))
    if image is not None:
        top = refine(image, centre, px, top, upper=True)
        bottom = refine(image, centre, px, bottom)
        # When both central edges are exposed, fit the hinge to the
        # same optical boundaries as the individual crowns.
        if gap:
            separation = sample(*bottom, 0., 3.) - sample(*top, 0., 3.)
            if np.isfinite(separation) and separation > 0:
                gap = separation
    if len(bottom[0]) or len(top[0]):
        return Edge(i, *bottom, px, gap, right, down, top)
    return None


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
        if (edge := frame(i, m, b, p, k, right[i], down[i])) is not None:
            out.append(edge)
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
        upper = UPPER if any(e.top is not None for t in self.takes for e in t) else (11, 21)
        ids = {k: vertices(teeth, p, k) for k in (*LOWER, *upper)}
        t = {k: p[i].mean(0) for k, i in ids.items()}
        top = (t[11] + t[21]) * .5
        low = (t[41] + t[31]) * .5
        self.summary = []
        observations = []
        for num, take in enumerate(self.takes):
            if not take:
                continue
            down, right = (np.stack([getattr(e, key) for e in take]) for key in ("down", "right"))
            theta, ok = opened(down, np.array([e.gap for e in take]), self.pivot, top, low)
            d, r = rotated(down, theta), rotated(right, theta)
            observations.extend(self._row(take, num, LOWER, t, d, r, ok, low, *MIDDLE,
                                          lambda e: (e.columns, e.heights)))
            # The maxilla stays fixed in the skull even in a wide vowel.
            seen = np.array([e.top is not None for e in take])
            if np.any(seen):
                frames = [e for e in take if e.top is not None]
                observations.extend(self._row(frames, num, UPPER, t, down[seen], right[seen],
                                              np.ones(len(frames), bool), top, 11, 21, lambda e: e.top))
        # Frames within one take can share a systematic error. Estimate
        # the excess variance between independent takes for each tooth.
        groups = {}
        for _, k, _, _, m, sd, *_ in observations:
            groups.setdefault(k, []).append((m, sd))
        spread = {}
        for k, entries in groups.items():
            error, sigma = np.asarray(entries).T
            if len(error) > 1:
                spread[k] = max(0., np.var(error, ddof=1) - np.mean(sigma**2))
        for num, k, left, right, m, sd, count, axis in observations:
            sd = np.sqrt(sd**2 + spread.get(k, 0.))
            self.summary.append(dict(take=num, number=k, frames=count, mm=round(float(m), 3),
                                     uncertainty=round(float(sd), 3)))
            if J is None:
                continue
            row = np.zeros(len(ALL) * len(NAMES))
            for j, weight in ((k, 1.), (left, -.5), (right, -.5)):
                row.reshape(len(ALL), -1)[ALL.index(j)] += weight * axis @ J[ids[j]].mean(0)
            i = np.flatnonzero(row)
            yield i, row[i] / sd, m / sd

    @staticmethod
    def _row(take, num, numbers, t, d, r, ok, centre, left, right, points):
        obs = {}
        for k in numbers:
            x = r @ (t[k] - centre)
            # The tongue can hide one lateral without hiding its neighbour.
            obs[k] = np.array([sample(*points(e), u, 1.5) for u, e in zip(x, take)])
        mid = (obs[left]+obs[right])*.5
        metric = np.array([1/e.px for e in take])
        for k in numbers:
            if k == right:  # the two central offsets sum to zero
                continue
            residual = obs[k] - mid - d @ (t[k]-centre)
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
            yield num, k, left, right, m, sd, int(keep.sum()), np.median(d[keep], axis=0)

    def add(self, teeth, p: np.ndarray, J: np.ndarray, H: np.ndarray, g: np.ndarray):
        for i, row, r in self.terms(teeth, p, J):
            g[i] += r * row
            H[np.ix_(i, i)] += np.outer(row, row)
