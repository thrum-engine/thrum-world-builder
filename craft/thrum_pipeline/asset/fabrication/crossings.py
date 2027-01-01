"""Narrow-phase witnesses for surface pairs reported by a triangle BVH."""

from __future__ import annotations

import numpy as np


def crossings(first, second, *, tolerance=1e-6):
    """Return (pair index, position) arrays for intersections of triangle edges
    with opposite faces in two matching N by 3 by 3 arrays.

    Both ends of a transverse crossing are returned. Shared vertices may produce
    several witnesses. A missing pair is inconclusive (parallel or degenerate
    faces, for example). Callers testing clearance must retain any such pairs.
    `tolerance` is a dimensionless allowance on segment and barycentric bounds.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[1:] != (3, 3)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("two matching arrays of finite triangle coordinates required")
    if not (0 <= tolerance < 1.0):
        raise ValueError("expected a fractional tolerance")

    def stab(edge, triangle):
        # Relative incidence test keeps small, well shaped joinery measurable.
        v = np.roll(edge, -1, axis=1) - edge
        origin = triangle[:, 0, None, :]
        u = triangle[:, 1, None, :] - origin
        w = triangle[:, 2, None, :] - origin
        p = np.cross(v, w)

        def dot(a, b):
            return np.einsum("...i,...i->...", a, b)

        det = dot(p, u)
        lengths = np.sqrt(dot(v, v) * dot(w, w) * dot(u, u))
        keep = abs(det) > lengths * 1e-12
        scale = 1.0 / np.where(keep, det, 1.0)
        s = edge - origin
        q = np.cross(s, u)
        x = dot(p, s) * scale
        y = dot(q, v) * scale
        alpha = dot(q, w) * scale
        keep &= (x >= -tolerance) & (y >= -tolerance) & (x + y <= 1 + tolerance)
        keep &= (alpha >= -tolerance) & (alpha <= 1 + tolerance)
        i, j = np.where(keep)
        return i, edge[i, j] + np.clip(alpha[i, j, None], 0.0, 1.0) * v[i, j]

    i, p = stab(a, b)
    j, q = stab(b, a)
    return np.r_[i, j], np.concatenate([p, q])
