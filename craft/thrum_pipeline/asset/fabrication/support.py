"""Collect tagged support triangles from the same assemblies used for rendering.

The caller chooses which surfaces carry weight and which are just decoration.
Use the final coordinate system of the level, including the rest pose of any
bridge. Query tags select its current layer. No renderer material IDs are needed.
"""

from contextlib import contextmanager
from operator import index

import numpy as np


class SupportMesh:
    """Upward-facing triangles for tyre, foot or placement queries.

    The packed form is an array of little-endian records, each with a uint32 tag
    followed by three xyz float32 vertices. The input winding is preserved.
    """

    dtype = np.dtype([("tag", "<u4"), ("points", "<f4", (3, 3))])

    def __init__(self):
        self._pieces = []
        self._active = set()

    def add(self, tag, vertices, faces, *, min_up=0.16):
        """Add triangles with an upward normal component of at least min_up."""
        tag = index(tag)
        if not (0 <= tag <= 0xFFFFFFFF and 0 < min_up <= 1):
            raise ValueError("use an unsigned 32-bit tag and min_up in (0,1]")
        v, f = np.asarray(vertices, np.float32), np.asarray(faces)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "ui"
            or (f.size and (f.max() >= len(v) or f.min() < 0))
        ):
            raise ValueError("support faces need finite xyz and valid triangle indices")
        corners = v[f]
        n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = np.linalg.norm(n, axis=1)
        keep = (area > 1e-9) & (n[:, 1] >= min_up * area)
        if keep.any():
            piece = np.empty(keep.sum(), dtype=self.dtype)
            piece["tag"] = tag
            piece["points"] = corners[keep]
            self._pieces.append(piece)

    @contextmanager
    def capture(self, assembly, tag, *, min_up=0.16):
        """Record new faces in this block, even when reusing an existing finish."""
        if assembly in self._active:
            raise ValueError(
                "finish capturing this assembly before starting another tag"
            )
        start = {m: len(chunks) for m, chunks in assembly.parts.items()}
        count = len(self._pieces)
        self._active.add(assembly)
        try:
            yield assembly
            for m, chunks in assembly.parts.items():
                for v, _, _, f in chunks[start.get(m, 0) :]:
                    self.add(tag, v, f, min_up=min_up)
        except Exception:
            del self._pieces[count:]
            raise
        finally:
            self._active.remove(assembly)

    def triangles(self):
        """A new, contiguous array suitable for saving with tobytes()."""
        return (
            np.concatenate(self._pieces)
            if self._pieces
            else np.empty(0, dtype=self.dtype)
        )
