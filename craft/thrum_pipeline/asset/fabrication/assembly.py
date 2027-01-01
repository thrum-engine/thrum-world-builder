"""Generate joined, UV-mapped parts. Keep the recipe editable and batch by finish at export."""

from collections import defaultdict
from functools import lru_cache

import numpy as np


def unit(v):
    v = np.asarray(v)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


@lru_cache(maxsize=256)
def _strip(rows, cols):
    i = (
        np.arange(rows * cols, dtype=np.uint32)
        .reshape(rows, cols)[:-1, :-1]
        .reshape(-1, 1)
    )
    return (i + np.array([0, 1, cols + 1, cols + 1, cols, 0], np.uint32)).reshape(-1, 3)


def _frame(z):
    z = unit(z)
    a = [0, 1, 0] if abs(z[1]) < 0.96 else [0, 0, 1]
    x = unit(np.cross(a, z))
    return np.array([x, np.cross(z, x), z])


def _loft(p, axis):
    return np.gradient(p, axis=axis)


class Assembly:
    """One local space. Emitters can work in their own basis and be placed as a group."""

    def __init__(self, name):
        self.name = name
        self.parts = defaultdict(list)

    def mesh(self, finish, xyz, normals, uv, faces):
        xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
        normals = np.asarray(normals, np.float32).reshape(-1, 3)
        uv = np.asarray(uv, np.float32).reshape(-1, 2)
        faces = np.asarray(faces, np.uint32).reshape(-1, 3)
        if len(normals) != len(xyz) or len(uv) != len(xyz) or not len(xyz):
            raise ValueError(f"{self.name} needs a normal and UV at every vertex")
        # Check the indices here. After merging parts, an invalid local
        # index could silently land in the next part of the same batch.
        if not len(faces) or faces.max() >= len(xyz):
            raise ValueError(f"{self.name} needs triangles with valid vertex indices")
        self.parts[finish].append((xyz, normals, uv, faces))

    def join(self, part, center=(0, 0, 0), basis=None):
        """Rows of basis are the new local X, Y, Z axes, including optional stretch."""
        if part is self:
            raise ValueError("place the part in a different assembly")
        b = np.eye(3) if basis is None else np.asarray(basis)
        if (
            b.shape != (3, 3)
            or not np.isfinite(b).all()
            or abs(np.linalg.det(b)) < 1e-14
        ):
            raise ValueError("the placement needs three independent axes")
        normal = np.linalg.inv(b).T
        flip = np.linalg.det(b) < 0
        for finish, (p, n, uv, f) in part.batches():
            self.mesh(
                finish, p @ b + center, unit(n @ normal), uv, f[:, ::-1] if flip else f
            )

    def without(self, inside, *, where=lambda finish: True):
        """Prune triangles with a corner in the supplied keep-clear volume.

        Predicates work on arrays of world-space points. Remove unused vertices
        as well, so the discarded branches cannot enlarge the culling bounds.
        This trims cards and strands without cutting solids or capping holes.
        """
        result = Assembly(self.name)
        for finish, (points, normals, uv, faces) in self.batches():
            if where(finish):
                remove = np.asarray(inside(points), dtype=bool)
                if remove.shape != (len(points),):
                    raise ValueError(
                        "the clearance test must return one bool per point"
                    )
                faces = faces[~remove[faces].any(axis=1)]
                if not len(faces):
                    continue
                keep, faces = np.unique(faces.ravel(), return_inverse=True)
                points, normals, uv = points[keep], normals[keep], uv[keep]
            result.mesh(finish, points, normals, uv, faces)
        return result

    def batches(self):
        for finish, chunks in self.parts.items():
            first = 0
            indices = []
            for p, _, _, f in chunks:
                indices.append(f + first)
                first += len(p)
            p, n, uv = [np.concatenate(a) for a in list(zip(*chunks))[:3]]
            f = np.concatenate(indices)
            if not all(np.isfinite(a).all() for a in (p, n, uv)) or f.max() >= len(p):
                raise ValueError(f"invalid mesh in {self.name} / {finish.name}")
            if (np.linalg.norm(n, axis=1) < 1.0e-8).any():
                raise ValueError(f"zero normal in {self.name} / {finish.name}")
            n = unit(n)
            # Drop collapsed triangles at a pole or a closed tip.
            a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
            valid = np.sum(np.cross(b - a, c - a) ** 2, axis=1) > 1e-18
            if valid.any():
                yield finish, (p, n, uv, f[valid])

    def grid(self, mat, points, uv=None, normal=None, flip=False, *, cells=None):
        """Surface normals follow increasing columns crossed with increasing rows.

        To leave openings, supply a boolean array of retained cells with
        shape (rows - 1, columns - 1). Compute normals on the original sheet
        first, so an aperture does not change the shading of the surrounding
        panels. Interior vertices unused by any triangle are not emitted.
        """
        p = np.asarray(points, np.float32)
        h, w, _ = p.shape
        if w < 2 or h < 2:
            raise ValueError("a surface needs at least two rows and columns")
        if normal is None:
            normal = unit(np.cross(_loft(p, 1), _loft(p, 0)))
        if uv is None:
            uv = np.stack(
                np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)), axis=-1
            )
        f = _strip(h, w)
        if cells is not None:
            mask = np.asarray(cells)
            if mask.dtype != np.bool_ or mask.shape != (h - 1, w - 1):
                raise ValueError("cells must contain one boolean per grid cell")
            f = f.reshape(h - 1, w - 1, 2, 3)[mask]
            if not f.size:
                return
            keep, inverse = np.unique(f.reshape(-1), return_inverse=True)
            p = p.reshape(-1, 3)[keep]
            normal = np.asarray(normal).reshape(h * w, 3)[keep]
            uv = np.asarray(uv).reshape(h * w, 2)[keep]
            f = inverse.reshape(-1, 3)
        if flip:
            normal = -np.asarray(normal)
            f = f[:, ::-1]
        self.mesh(mat, p, normal, uv, f)

    def plate(self, mat, a, b, c, d, repeat=(1, 1), origin=(0, 0)):
        """A quad, given counterclockwise as seen from outside."""
        p = np.array([a, b, c, d])
        n = unit(np.cross(p[1] - p[0], p[3] - p[0]))
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * repeat + origin
        self.mesh(mat, p, np.broadcast_to(n, p.shape), uv, [[0, 1, 2], [2, 3, 0]])

    def box(self, mat, center, size, basis=None, scale=None):
        """Crisp panel with a right-handed local frame. Scale is metres per tile."""
        axes = np.eye(3) if basis is None else np.array(basis)
        if np.linalg.det(axes) <= 0 or np.min(size) <= 0:
            raise ValueError("box axes must be right handed and sizes positive")
        xyz = np.array(center)
        r = (np.array(size) / 2)[:, None] * axes
        for i in range(3):
            u, v = r[(i + 1) % 3], r[(i + 2) % 3]
            repeat = (1, 1) if scale is None else np.roll(size, -i - 1)[:2] / scale
            for sign in (-1, 1):
                k = xyz + r[i] * sign
                dx = sign * u
                self.plate(mat, k - dx - v, k + dx - v, k + dx + v, k - dx + v, repeat)

    def revolve(
        self,
        mat,
        center,
        profile,
        axis=(0, 0, 1),
        sides=24,
        arc=(0.0, np.pi * 2),
        repeat=(1, 1),
        ellipse=(1, 1),
        flip=False,
    ):
        """Turn ordered (axial distance, radius) pairs into metalwork or a fairing."""
        if (
            sides < 1
            or abs(arc[1] - arc[0]) >= np.pi * sides
            or len(profile) < 2
            or min(ellipse) <= 0
            or np.linalg.norm(axis) < 1e-10
        ):
            raise ValueError("a revolution needs a profile, positive radii and an axis")
        a = np.linspace(*arc, sides + 1)
        zz, rr = np.asarray(profile).T
        theta, z = np.meshgrid(a, zz)
        if (rr < 0).any() or not (np.diff(zz).any() or np.diff(rr).any()):
            raise ValueError(
                "a revolution needs a nonzero profile with nonnegative radii"
            )
        x = np.cos(theta) * rr[:, None] * ellipse[0]
        y = np.sin(theta) * rr[:, None] * ellipse[1]
        basis = _frame(axis)
        p = np.stack([x, y, z], axis=-1) @ basis + center
        dz = np.gradient(zz)[:, None]
        dr = np.gradient(rr)[:, None]
        n = (
            np.stack(
                [
                    np.cos(theta) * dz / ellipse[0],
                    np.sin(theta) * dz / ellipse[1],
                    np.broadcast_to(-dr, x.shape),
                ],
                axis=-1,
            )
            @ basis
        )
        lengths = np.r_[0, np.hypot(np.diff(rr), np.diff(zz)).cumsum()]
        uv = np.stack(
            np.meshgrid(np.linspace(0, 1, sides + 1), lengths / lengths[-1]), axis=-1
        )
        self.grid(mat, p, uv * repeat, unit(n), flip)

    def bar(self, mat, a, b, radius, sides=10, cap=True):
        a = np.asarray(a)
        delta = np.asarray(b) - a
        d = np.linalg.norm(delta)
        if d < 1e-6 or radius <= 0:
            raise ValueError("a round bar needs length and radius")
        self.revolve(mat, a, [(0, radius), (d, radius)], delta, sides)
        if cap:
            for z, sign in ((0, -1), (d, 1)):
                self.revolve(mat, a, [(z, radius), (z, 0)], delta, sides, flip=sign < 0)

    def hose(self, mat, points, radius, sides=10):
        """Parallel-transport a circular section without twisting at bends."""
        points = np.asarray(points)
        tangents = unit(np.gradient(points, axis=0))
        side = _frame(tangents[0])[0]
        frames = []
        for t in tangents:
            side = unit(side - np.dot(t, side) * t)
            frames.append([side, np.cross(t, side)])
        a = np.linspace(0, np.pi * 2, sides + 1)
        n = np.stack([np.cos(a), np.sin(a)], axis=-1) @ np.asarray(frames)
        self.grid(mat, points[:, None, :] + radius * n, normal=n)

    def ball(self, mat, center, radii, sides=20, rows=12):
        t = np.linspace(-np.pi / 2, np.pi / 2, rows + 1)
        self.revolve(
            mat,
            center,
            np.stack((radii[2] * np.sin(t), np.cos(t)), -1),
            sides=sides,
            ellipse=radii[:2],
        )

    def save(self, path):
        from .delivery import deliver

        return deliver(self, path)
