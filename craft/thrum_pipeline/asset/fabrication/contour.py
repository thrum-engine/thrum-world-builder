"""Cross sections of triangle meshes for top-down contact and clearance tests."""

from __future__ import annotations

import numpy as np


def section_xz(vertices, faces, height):
    """Intersect a Y-up mesh with a horizontal plane.

    Return (N,2,2) float32 line segments in XZ, and the original face indices.
    End points on the plane belong to the lower half. Coplanar faces, point
    contacts and degenerate segments are excluded. Both windings are accepted.
    This is a slice of the surface, so cavities and gaps remain open.
    """
    v, f = np.asarray(vertices, float), np.asarray(faces)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "ui"
        or (f.size and (f.max() >= len(v) or f.min() < 0))
        or not np.isscalar(height)
        or not np.isfinite(height)
    ):
        raise ValueError(
            "use finite xyz vertices, valid triangle indices and a finite height"
        )
    above = v[:, 1] > height
    count = above[f].sum(axis=1)
    ids = np.flatnonzero((count > 0) & (count < 3))
    if not ids.size:
        return np.empty((0, 2, 2), np.float32), ids
    tri = f[ids]
    a = v[tri]
    b = np.roll(a, -1, axis=1)
    cross = (a[:, :, 1] > height) != (b[:, :, 1] > height)
    a = a[cross]
    b = b[cross]
    t = (height - a[:, 1]) / (b[:, 1] - a[:, 1])
    points = (
        (a[:, ::2] + (b[:, ::2] - a[:, ::2]) * t[:, None])
        .reshape(-1, 2, 2)
        .astype(np.float32)
    )
    keep = np.any(points[:, 0] != points[:, 1], axis=1)
    return points[keep], ids[keep]
