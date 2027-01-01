"""Probe a sampled volume in cooked spatial groups without starting a viewport."""

from __future__ import annotations

import numpy as np


class Clearance:
    """Triangle surface probes built once per group. Only the constructor needs Blender."""

    def __init__(self, vertices, faces):
        import bpy  # noqa: F401  -- registers mathutils in the headless wheel
        from mathutils.bvhtree import BVHTree

        xyz = np.asarray(vertices, dtype=float)
        tri = np.asarray(faces)
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or not np.isfinite(xyz).all()
            or tri.ndim != 2
            or tri.shape[1] != 3
            or tri.size == 0
            or tri.dtype.kind not in "ui"
            or tri.min() < 0
            or tri.max() >= len(xyz)
        ):
            raise ValueError("use finite xyz vertices and triangle indices")
        self.tree = BVHTree.FromPolygons(xyz.tolist(), tri.tolist(), all_triangles=True)

    def distances(self, origins, direction=(0, 1, 0), reach=3.0):
        """Return the distance to the first face along each ray, infinity if clear.

        These are surface hits, independent of face winding. A ray entirely
        inside a solid is clear. Use crossed rays to check walls and floors.
        """
        p = np.asarray(origins, dtype=float)
        d = np.asarray(direction, dtype=float)
        length = np.linalg.norm(d)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or d.shape != (3,)
            or not np.isfinite(d).all()
            or not np.isfinite(p).all()
            or length <= 1.0e-9
            or not np.isfinite(reach)
            or reach <= 0
        ):
            raise ValueError(
                "use finite xyz origins, nonzero direction and positive reach"
            )
        axis = tuple(d / length)
        dist = np.full(len(p), np.inf)
        for i, v in enumerate(p.tolist()):
            hit = self.tree.ray_cast(v, axis, float(reach))[-1]
            if hit is not None:
                dist[i] = hit
        return dist
