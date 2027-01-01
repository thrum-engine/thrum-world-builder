"""Print a flat design on curved, articulated geometry in its closed pose."""

import numpy as np


def _clip(vertices, signed):
    """Sutherland-Hodgman in projector space. Carry normals across every cut."""
    out = []
    prev = vertices[-1]
    a = signed(prev)
    for vertex in vertices:
        b = signed(vertex)
        if (a < 0) != (b < 0):
            out.append(prev + a / (a - b) * (vertex - prev))
        if b >= 0:
            out.append(vertex)
        prev, a = vertex, b
    return out


class Transfer:
    """A triangular stencil for tampography, signs and markings across separate parts.

    Coordinates on the plate and the depth interval are in assembly units.
    The two unit axes define the normal by the right hand rule. Use one projector
    across all pieces in their assembled positions, before parenting to pivots.
    Each result belongs to its recipient. No new triangle can bridge a seam.

    This is a geometric projection. Limit the depth and the finishes to the intended
    facing surfaces, since this does not remove occluded faces by ray testing.
    """

    def __init__(
        self,
        triangles,
        *,
        origin=(0, 0, 0),
        u=(1, 0, 0),
        v=(0, 1, 0),
        depth=(-0.05, 0.05),
    ):
        xy = np.asarray(triangles, dtype=float)
        self.origin = np.array(origin, dtype=float)
        axes = np.asarray([u, v], dtype=float)
        reach = np.asarray(depth, dtype=float)
        if (
            xy.ndim != 3
            or xy.shape[1:] != (3, 2)
            or not len(xy)
            or not np.isfinite(xy).all()
        ):
            raise ValueError("use finite triangles of plate coordinates")
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("use a finite 3D origin")
        if axes.shape != (2, 3) or not np.allclose(
            axes @ axes.T, np.eye(2), atol=1.0e-6
        ):
            raise ValueError("use two perpendicular unit axes")
        if reach.shape != (2,) or not np.isfinite(reach).all() or reach[0] >= reach[1]:
            raise ValueError("give the back and front depths in order")
        n = np.cross(axes[0], axes[1])
        self.frame = np.vstack([axes, n])
        self.lo, self.hi = reach
        self.min = xy.min((0, 1))
        self.size = xy.max((0, 1)) - self.min
        self.cells = []
        for tri in xy:
            edges = np.roll(tri, -1, axis=0) - tri
            area = edges[0, 0] * edges[1, 1] - edges[0, 1] * edges[1, 0]
            if abs(area) < 1.0e-12:
                raise ValueError("each stencil cell must have area")
            planes = np.c_[-edges[:, 1], edges[:, 0]] * np.sign(area)
            self.cells.append(
                (tri.min(0), tri.max(0), np.c_[planes, (planes * tri).sum(1)])
            )

    def apply(
        self,
        part,
        ink,
        *,
        where=lambda material: True,
        lift=0.001,
        min_cos=0.1,
        flip_v=False,
    ):
        """Add a conforming print, returning the number of triangles created.

        The outer plate bounds define a common [0,1] UV rectangle across all recipients.
        Set flip_v for textures with row zero at the top of the printed image.
        Lift along the projector normal keeps smooth and hard edges watertight.
        """
        if not np.isfinite(lift) or lift < 0 or not 0 <= min_cos <= 1:
            raise ValueError(
                "use a non-negative lift and a cosine between zero and one"
            )
        result = []
        for material, (points, normals, _, indices) in part.batches():
            if material == ink or not where(material):
                continue
            local = (points - self.origin) @ self.frame.T
            tris = local[indices]
            face = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            facing = (face[:, 2] > 0) & (
                face[:, 2] >= min_cos * np.linalg.norm(face, axis=1)
            )
            low = tris.min(1)
            high = tris.max(1)
            valid = facing & (high[:, 2] >= self.lo) & (low[:, 2] <= self.hi)
            for a, b, planes in self.cells:
                hit = valid & (low[:, :2] <= b).all(1) & (high[:, :2] >= a).all(1)
                for f in indices[hit]:
                    poly = _clip(np.c_[local[f], normals[f]], lambda v: v[2] - self.lo)
                    if poly:
                        poly = _clip(poly, lambda v: self.hi - v[2])
                    for u, v, c in planes:
                        if not poly:
                            break
                        poly = _clip(poly, lambda p: u * p[0] + v * p[1] - c)
                    for i in range(1, len(poly) - 1):
                        t = np.asarray([poly[0], poly[i], poly[i + 1]])
                        ab, ac = t[1:, :2] - t[0, :2]
                        if ab[0] * ac[1] - ab[1] * ac[0] > 1.0e-10:
                            result.extend(t)
        if not result:
            return 0
        data = np.asarray(result)
        data[:, 2] += lift
        ns = data[:, 3:]
        length = np.linalg.norm(ns, axis=1)
        if np.any(length <= 1.0e-8):
            raise ValueError("opposed normals within one triangle")
        xyz = self.origin + data[:, :3] @ self.frame
        uv = (data[:, :2] - self.min) / self.size
        if flip_v:
            uv[:, 1] = 1.0 - uv[:, 1]
        part.mesh(
            ink, xyz, ns / length[:, None], uv, np.arange(len(data)).reshape(-1, 3)
        )
        return len(data) // 3
