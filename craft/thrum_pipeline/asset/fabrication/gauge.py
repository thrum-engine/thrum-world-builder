"""Orthographic measurements from a sealed or open reference mesh.

Pick a coordinate frame once. Depth maps sampled in that frame are useful both
as calipers (e.g. at stations along a vehicle) and as a separate regression
target for an independently built mesh. No topology or UVs are copied.
"""

from __future__ import annotations

import numpy as np
from .clearance import Clearance


def align_mesh(vertices, *, front=(0, 0, -1), up=(0, 1, 0), length=None):
    """Align the longitudinal axis to -Z with the base at y=0. Preserve aspect."""
    v = np.asarray(vertices, dtype=float)
    f = np.array(front, dtype=float)
    u = np.array(up, dtype=float)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not len(v)
        or not np.isfinite(v).all()
        or f.shape != (3,)
        or u.shape != (3,)
        or not np.isfinite([f, u]).all()
    ):
        raise ValueError("use finite xyz vertices and two axes")
    x = np.cross(f, u)
    if np.linalg.norm(x) < 1.0e-9:
        raise ValueError("the front and up axes must be independent")
    f /= np.linalg.norm(f)
    x /= np.linalg.norm(x)
    w = v @ np.array([x, np.cross(x, f), -f]).T
    lo, hi = np.min(w, axis=0), np.max(w, axis=0)
    w -= [(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5]
    if length is not None:
        if hi[2] - lo[2] <= 1.0e-9 or not np.isfinite(length) or length <= 0:
            raise ValueError("expected positive mesh depth and target length")
        w *= length / (hi[2] - lo[2])
    return w


class Gauge:
    """World-space signed coordinates of the first surface from either side.

    The two input arrays can be broadcast (including meshgrid inputs). A miss
    returns NaN. Axis order in the plane is cyclic, X(y,z), Y(z,x), Z(x,y).
    """

    def __init__(self, vertices, faces):
        self.probe = Clearance(vertices, faces)
        self.lo = np.min(vertices, axis=0)
        self.hi = np.max(vertices, axis=0)
        self.margin = max(1.0, np.max(self.hi - self.lo)) * 0.01

    def face(self, axis, u, v, *, positive=True):
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        a, b = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        sign = 1.0 if positive else -1.0
        o = (self.hi if positive else self.lo)[axis] + self.margin * sign
        p = np.empty((a.size, 3))
        p[:, axis] = o
        p[:, (axis + 1) % 3] = a.ravel()
        p[:, (axis + 2) % 3] = b.ravel()
        t = self.probe.distances(
            p,
            -sign * np.eye(3)[axis],
            self.hi[axis] - self.lo[axis] + self.margin * 2.0,
        )
        return np.where(np.isfinite(t), o - sign * t, np.nan).reshape(a.shape)

    def symmetrical_width(self, y, z):
        """Mean half beam over both flanks, accepting a hit on just one side."""
        left = -self.face(0, y, z, positive=False)
        right = self.face(0, y, z)
        return np.where(
            np.isnan(left), right, np.where(np.isnan(right), left, (left + right) * 0.5)
        )


def silhouette_scores(a, b):
    """First-hit arrays compared on the same grid. Errors use the model units."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not a.size:
        raise ValueError("expected matching rasters")
    ma, mb = np.isfinite(a), np.isfinite(b)
    both = ma & mb
    union = np.count_nonzero(ma | mb)
    n = np.count_nonzero(both)
    d = np.abs(a[both] - b[both])
    return dict(
        iou=float(n / union) if union else 1.0,
        common=int(n),
        median=float(np.median(d)) if n else None,
        p90=float(np.quantile(d, 0.90)) if n else None,
    )
