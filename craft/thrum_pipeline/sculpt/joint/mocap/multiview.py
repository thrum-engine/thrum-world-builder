"""Calibrated motion plates. Keep exposure time, camera and the identity of each mark.

An image pair does not guarantee two views of one event. Rays should meet at the
same instant. Test that before combining observations. Missing marks remain missing.
The rig is in metres, the two Three.js camera orientations are xyzw, y up.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class View:
    size: tuple[int, int]
    focal: float
    eye: np.ndarray
    world: np.ndarray

    @classmethod
    def load(cls, d: dict) -> "View":
        size = int(d["width"]), int(d["height"])
        f, eye = float(d["focal"]), np.asarray(d["eye"], dtype=float)
        if min(size) <= 0 or f <= 0 or eye.shape != (3,) or not np.isfinite(np.r_[f, eye]).all():
            raise ValueError("An observation needs a finite camera and panel size")
        return cls(size, f, eye, Rotation.from_quat(d["quaternion"]).as_matrix())

    def project(self, xyz: np.ndarray) -> np.ndarray:
        p = (xyz - self.eye) @ self.world
        depth = np.where(p[..., 2:] < 0, -p[..., 2:], np.nan)
        return p[..., :2] * [self.focal, -self.focal] / depth + np.asarray(self.size) / 2

    def rays(self, uv: np.ndarray) -> np.ndarray:
        s = (uv - np.asarray(self.size) / 2) / [self.focal, -self.focal]
        d = np.concatenate((s, -np.ones_like(s[..., :1])), axis=-1) @ self.world.T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def triangulate(a: View, u: np.ndarray, b: View, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint of the common perpendicular and signed miss distance, in metres."""
    x, y = a.rays(u), b.rays(v)
    n = np.cross(x, y)
    denom = np.sum(n * n, axis=-1)
    # A degenerate baseline or two rays separated by less than a pixel of
    # angle cannot establish depth. Never turn a point behind a lens into a mark.
    denom = np.where(denom > (1 / min(a.focal, b.focal)) ** 2, denom, np.nan)
    w = b.eye - a.eye
    t = np.sum(np.cross(w, y) * n, axis=-1) / denom
    s = np.sum(np.cross(w, x) * n, axis=-1) / denom
    ok = (t > 0) & (s > 0)
    p = (a.eye + b.eye + t[..., None] * x + s[..., None] * y) / 2
    distance = np.sum(w * n, axis=-1) / np.sqrt(denom)
    return np.where(ok[..., None], p, np.nan), np.where(ok, distance, np.nan)


def time_test(a: View, u: np.ndarray, b: View, v: np.ndarray, fps: float) -> list[dict]:
    """Does frame i in one panel look more like i or an earlier/later exposure?

    Keep identical interior times for every lag. Report the measured offsets.
    Do not retime a video and call it synchronized.
    """
    if fps <= 0 or not np.isfinite(fps) or len(u) != len(v):
        raise ValueError("Panels must share a frame clock")
    n = len(u)
    r = min(round(fps * .35), n // 5)
    if r < 1:
        return []
    i = np.arange(r, n - r)
    out = []
    for lag in range(-r, r + 1):
        _, err = triangulate(a, u[i], b, v[i + lag])
        valid = np.isfinite(err)
        if valid.any():
            mm = 1000 * np.abs(err[valid])
            out.append(dict(lag=lag, n=int(valid.sum()), median=float(np.median(mm)),
                            p90=float(np.quantile(mm, .9))))
    return out


BANDS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")
BAND_VERSION = "bands-4"


def _candidate(x, y, h, side, pose):
    """Match the marker to a wrist or ankle, including overhead gestures.

    The colour gives the side. Use either side's observed joint to identify
    the limb type, since an occluded profile can confuse detector handedness.
    """
    ok = np.zeros(4, dtype=bool)
    if pose is not None:
        p = np.asarray(pose)[[15, 16, 27, 28]]
        ok = np.isfinite(p).all(1) & (p[:, 2] >= .4)
        delta = np.where(ok, np.linalg.norm(p[:, :2] - [x, y], axis=1), np.inf)
        if delta.min() < .09 * h:
            return side + (2 if delta.argmin() >= 2 else 0), True

        # When one joint is occluded the body tracker often still gives
        # a location with low visibility. A plausible coloured component
        # can confirm this hypothesis, but never promote a distant patch
        # of hair to a wrist just because they share a colour.
        usable = np.isfinite(p).all(1) & (p[:, 2] > 0)
        if usable.any():
            distance = np.where(usable, np.linalg.norm(p[:, :2] - [x, y], axis=1), np.inf)
            if distance.min() < .09 * h:
                return side + (2 if distance.argmin() >= 2 else 0), False
            if ok.any():
                return None, False

    # Height is weak evidence. Don't let a larger patch on a shirt or head
    # win over a cuff, or claim a missing one when both joints are elsewhere.
    if .26 < y/h < .62 and not ok[:2].all():
        return side, False
    if .62 <= y/h < .97 and not ok[2:].all():
        return side + 2, False
    return None, False


def band_slot(x, y, w, h, side, pose):
    return _candidate(x, y, h, side, pose)[0]


def bands(rgb: np.ndarray, *, moments: bool = False, pose=None) -> np.ndarray:
    """Blue on anatomical left, orange on right, at wrists and ankles.

    Only observed image marks can classify a cuff. A cuff has to be compact and
    distinctly coloured. These cuts apply only to the lab's marked gait attire.
    """
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    height, width = rgb.shape[:2]
    result = np.full((len(BANDS), 6 if moments else 3), np.nan)
    result[:, 2] = 0
    best = [(False, 0)] * len(BANDS)
    for side, (lo, hi) in enumerate((((94, 171, 83), (125, 255, 255)), ((0, 164, 108), (15, 255, 255)))):
        mask = cv2.inRange(hsv, lo, hi)
        _, labels, boxes, mid = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for label, ((left, top, dx, dy, count), (x, y)) in enumerate(zip(boxes[1:], mid[1:]), 1):
            scale = count / height ** 2
            if (not .00015 < scale < .0045 or max(dx, dy) > .09 * height or
                    count < dx * dy * .32 or not .1 * width < x < .9 * width):
                continue
            k, located = _candidate(x, y, height, side, pose)
            if k is None:
                continue
            if (located, count) > best[k]:
                best[k] = (located, count)
                result[k, :3] = x + .5, y + .5, count
                if moments:
                    iy, ix = np.nonzero(labels[top:top+dy, left:left+dx] == label)
                    cov = np.cov([ix, iy], ddof=0)
                    result[k, 3:] = cov[0, 0], cov[0, 1], cov[1, 1]
    return result



def band_observations(centres: np.ndarray, marks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A colour band is a 2D measurement even when its elbow is hidden.

    Use a cylinder centre where two views resolve the axis. In each
    remaining view use its own visible patch, with position uncertainty
    equal to the RMS extent of the patch. No point or depth is filled
    in on an unseen side. Variance is in pixel² until projection.
    """
    exact = np.isfinite(centres).all(-1)
    seen = (marks[..., 2] > 0) & np.isfinite(marks).all(-1)
    observed = exact | seen
    target = np.where(exact[..., None], centres, marks[..., :2])
    variance = np.maximum(0., marks[..., 3] + marks[..., 5])
    return np.where(observed[..., None], target, np.nan), observed, np.where(seen & ~exact, variance, 0.)


def band_centres(a: View, u: np.ndarray, b: View, v: np.ndarray,
                 proximal_a: np.ndarray, proximal_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover the centres of cylindrical markers from the visible surface.

    A slanted band seen from the front is a curved strip. Its visible points are
    closer to the camera than the axis of the cylinder. Across a projected
    diameter the mean visible depth is the area of a semicircle divided by
    the diameter, pi*r/4. Use the transverse second moment to measure r.
    The two views see different surfaces. Preserve gaps and uncertain axes.
    """
    def unit(q):
        length = np.linalg.norm(q, axis=-1, keepdims=True)
        return q / np.where(length > 1e-8, length, np.nan)

    end, _ = triangulate(a, u[..., :2], b, v[..., :2])
    start, _ = triangulate(a, proximal_a, b, proximal_b)
    axis = unit(start - end)

    def back(c: View, marks: np.ndarray, joint: np.ndarray) -> np.ndarray:
        screen = unit(joint - marks[..., :2])
        x, y = screen[..., 1], -screen[..., 0]
        xx, xy, yy = marks[..., 3], marks[..., 4], marks[..., 5]
        radius_px = np.sqrt(np.maximum(0, 3 * (x*x*xx + 2*x*y*xy + y*y*yy)))
        radius = radius_px * ((c.eye - end) @ c.world)[..., 2] / c.focal
        toward = c.eye - end
        facing = unit(toward - (toward * axis).sum(-1, keepdims=True) * axis)
        delta = (np.pi / 4) * radius[..., None] * facing
        shift = c.project(end + delta) - c.project(end)
        return marks[..., :2] - shift

    return back(a, u, proximal_a), back(b, v, proximal_b)
