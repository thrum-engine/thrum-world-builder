"""Supply glTF tangent frames for editors and renderers which consume them.

Thrum reconstructs them from derivatives. Keeping the UV axes in the GLB
gives Studio tools and downstream interchange the same convention. Recipes
put a seam at a UV discontinuity or mirror.
"""

import numpy as np

from .assembly import unit


def frames(points, normals, uv, faces):
    """Average increasing UV directions over the incident face areas.

    Faces with collapsed UVs have no direction to contribute. Give poles
    and unreferenced vertices a stable orthogonal axis in that case.
    """
    p = points.astype(np.float64, copy=False)
    n = unit(normals.astype(np.float64, copy=False))
    st = uv.astype(np.float64, copy=False)
    i, j, k = faces.T
    a, b = p[j] - p[i], p[k] - p[i]
    s, t = st[j] - st[i], st[k] - st[i]
    det = s[:, 0] * t[:, 1] - t[:, 0] * s[:, 1]
    weight = (np.sign(det) * np.linalg.norm(np.cross(a, b), axis=1))[:, None]

    def average(delta):
        vectors = unit(delta) * weight
        total = np.zeros_like(p)
        for corners in (i, j, k):
            np.add.at(total, corners, vectors)
        return total

    u = average(a * t[:, 1:2] - b * s[:, 1:2])
    v = average(b * s[:, 0:1] - a * t[:, 0:1])
    u -= n * np.sum(n * u, axis=1, keepdims=True)
    missing = (u * u).sum(axis=1) < 1e-22
    if missing.any():
        w = n[missing]
        axis = np.eye(3)[np.argmin(np.abs(w), axis=1)]
        u[missing] = np.cross(w, axis)
    u = unit(u)
    sign = np.where(np.sum(np.cross(n, u) * v, axis=1) < 0, -1.0, 1.0)
    return np.column_stack((u, sign)).astype(np.float32)
