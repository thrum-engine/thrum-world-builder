"""Directional weights for diffuse transport within one fitted tooth.

The viewer can see both sides of a cutting edge in profile. Sharing one
normal between them makes the underside abruptly go dark as the crown
turns away from the opening. Integrate over each side of the actual cast
separately. Direct and room light can then use the same two directions.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


# The pre-existing spread of a shadow on enamel in the mouth shader, metres.
SPREAD = .0014


def surfaces(positions, normals, triangles, crowns, axis, *, spread=SPREAD):
    """Return two N by 4 arrays of unit normals and shares, in the rest jaw.

    A row belongs to one anatomical tooth. Use a zero label for soft tissue.
    Area weights prevent dense triangulation along a rim from taking most
    of the light. Block the integral to bound scratch space on dense casts.
    """
    p, normal, axis = [np.asarray(v, dtype=float) for v in (positions, normals, axis)]
    f, labels = np.asarray(triangles), np.asarray(crowns)
    if (p.ndim != 2 or p.shape[1] != 3 or normal.shape != p.shape or axis.shape != (2,)
            or labels.shape != (len(p),) or f.ndim != 2 or f.shape[1] != 3
            or not np.issubdtype(f.dtype, np.integer) or (f < 0).any() or (f >= len(p)).any()
            or not np.isfinite(spread) or spread <= 0 or not np.isfinite(axis).all()
            or not np.isfinite(p).all() or not np.isfinite(normal).all()):
        raise ValueError("Invalid crown geometry or diffusion length")
    a, b, c = p[f].transpose(1, 0, 2)
    share = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
    area = np.bincount(f.ravel().astype(np.intp), np.repeat(share, 3), minlength=len(p))
    outward = ((p[:, [0, 2]] - axis) * normal[:, [0, 2]]).sum(1) > 0
    outside, inside = np.zeros((2, len(p), 4), dtype=np.float32)
    for tooth in np.unique(labels[labels > 0]):
        ids = np.flatnonzero((labels == tooth) & (area > 0))
        front = outward[ids]
        for offset in range(0, len(ids), 256):
            sample = ids[offset:offset+256]
            # The diffusion length describes energy per unit radius. At
            # distance r that energy is shared around an annulus of
            # circumference 2*pi*r. Integrate over each sample's own
            # area, including at the origin where 1/r would be singular.
            radius2 = cdist(p[sample], p[ids], metric="sqeuclidean")
            disk = area[ids] / np.pi
            lo = np.sqrt(np.maximum(radius2 - .5*disk, 0.))
            hi = np.sqrt(lo*lo + disk)
            kernel = np.exp(-lo/spread) * -np.expm1(-(hi-lo)/spread)
            kernel /= kernel.sum(1, keepdims=True)
            for out, keep in ((outside, front), (inside, ~front)):
                if not keep.any():
                    continue
                w = kernel[:, keep]
                n = w @ normal[ids[keep]]
                length = np.linalg.norm(n, axis=1, keepdims=True)
                out[sample, :3] = np.divide(n, length, where=length > 0, out=np.zeros_like(n))
                out[sample, 3] = w.sum(1)
    return outside, inside

def _outline(stations, hull):
    """Approximate each view of one convex crown by an equal solid-angle cap.

    For a convex solid only triangles facing the viewer contribute. Spherical
    excess gives their solid angles. The vector area of the spherical polygon
    is half the edge integral of r cross dr. Internal edges cancel, including
    on a retriangulated surface. Keep the angular size, never a world-space
    radius that supposes that all teeth are the same shape.
    """
    face = hull.simplices.copy()
    va, vb, vc = hull.points[face].transpose(1, 0, 2)
    flip = (np.cross(vb-va, vc-va) * hull.equations[:, :3]).sum(1) < 0
    face[flip] = face[flip, ::-1]
    result = np.zeros((len(stations), 4))
    dot = lambda u, v: np.einsum("...i,...i->...", u, v)
    for start in range(0, len(stations), 96):
        p = stations[start:start+96]
        i, j = np.nonzero(p @ hull.equations[:, :3].T + hull.equations[:, 3] > 0)
        if not len(i):
            continue
        v = hull.points[face[j]] - p[i, None]
        v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1.e-15)
        a, b, c = v.transpose(1, 0, 2)
        abc = dot(a, np.cross(b, c))
        half = np.arctan2(-abc, 1 + dot(a,b) + dot(b,c) + dot(c,a))
        area = np.bincount(i, np.maximum(half, 0.), minlength=len(p)) / np.pi
        # The visible winding is clockwise from each sample.
        axes = np.zeros((len(p), 3))
        for x, y in ((b, a), (c, b), (a, c)):
            w = np.cross(x, y)
            s = np.linalg.norm(w, axis=1)
            w *= (np.arctan2(s, dot(x, y)) / np.maximum(s, 1.e-15))[:, None]
            for k in range(3):
                axes[:, k] += np.bincount(i, w[:, k], minlength=len(p))
        length = np.linalg.norm(axes, axis=1, keepdims=True)
        dst = result[start:start+len(p)]
        dst[:, :3] = axes / np.maximum(length, 1.e-15)
        dst[:, 3] = np.where(length[:, 0] > 1.e-12, np.minimum(area, 1.), 0.)
    return result


def neighbours(positions, normals, crowns, axis):
    """The adjacent crown with most angular coverage in front of this facet.

    xyz is the direction in jaw space. w is solid angle / (2 pi), equivalently
    1 - cos(half angle). Zero rows leave the film looking at the room or wall.
    """
    from scipy.spatial import ConvexHull, QhullError

    p, normal, origin = (np.asarray(v, dtype=float) for v in (positions, normals, axis))
    labels = np.asarray(crowns)
    if (p.ndim != 2 or p.shape[1] != 3 or normal.shape != p.shape or origin.shape != (2,)
            or labels.shape != (len(p),) or not np.isfinite(origin).all()
            or not np.isfinite(p).all() or not np.isfinite(normal).all()):
        raise ValueError("Invalid dental arch for reflections")
    outlines = []
    result = np.zeros((len(p), 4), dtype=np.float32)
    for key in np.unique(labels[labels > 0]):
        ids = np.flatnonzero(labels == key)
        x, z = np.mean(p[ids], axis=0)[[0, 2]] - origin
        try:
            hull = ConvexHull(p[ids])
        except QhullError:
            hull = None
        outlines.append((np.arctan2(x, z), ids, hull))
    outlines.sort(key=lambda t: t[0])
    for j, (_, ids, _) in enumerate(outlines):
        best = np.zeros(len(ids))
        for i in (j-1, j+1):
            if not 0 <= i < len(outlines) or outlines[i][2] is None:
                continue
            cap = _outline(p[ids], outlines[i][2])
            # Use projected coverage to choose between the two neighbours.
            centre = np.arccos(np.clip((cap[:, :3] * normal[ids]).sum(1), -1., 1.))
            radius = np.arccos(1. - cap[:, 3])
            score = cap[:, 3] * np.maximum(0., np.pi / 2 + radius - centre)
            more = score > best
            result[ids[more]] = cap[more]
            best[more] = score[more]
    return result

