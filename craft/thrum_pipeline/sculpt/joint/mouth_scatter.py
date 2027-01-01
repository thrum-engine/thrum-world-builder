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


def _access(normal, adjacent):
    """Fraction of the projected hemisphere not taken by the adjacent tooth.

    The stored spherical cap has solid angle 2π times its fourth component.
    Its area projected perpendicular to its axis is π sin²(theta). Use the
    same cosine projection and convention as the runtime diffuse return.
    """
    cap = np.asarray(adjacent, float)
    if (cap.shape != (len(normal), 4) or not np.isfinite(cap).all()
            or np.any((cap[:, 3] < 0) | (cap[:, 3] > 1))):
        raise ValueError("Invalid crown contact coverage")
    facing = (normal * cap[:, :3]).sum(1).clip(0, 1)
    return 1. - facing * cap[:, 3] * (2. - cap[:, 3])


def surfaces(positions, normals, triangles, crowns, axis, *, spread=SPREAD, adjacent=None):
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
    radial = p[:, [0, 2]] - axis
    outward = (radial * normal[:, [0, 2]]).sum(1) > 0
    exposed = _access(normal, adjacent) if adjacent is not None else np.ones(len(p))
    outside, inside = np.zeros((2, len(p), 4), dtype=np.float32)
    for tooth in np.unique(labels[labels > 0]):
        ids = np.flatnonzero((labels == tooth) & (area > 0))
        if not len(ids):
            continue
        front = outward[ids]
        # The two diffuse lobes represent the cheek and tongue faces.
        # Integrate each in its projected area. A narrow edge running
        # along the ray does not gather as much incident energy as a
        # broad face, even when both have the same triangle area.
        toward = radial[ids]
        radius = np.linalg.norm(toward, axis=1, keepdims=True)
        unit = np.divide(toward, radius, out=np.zeros_like(toward), where=radius > 0)
        pole = np.average(unit, axis=0, weights=area[ids])
        length = np.linalg.norm(pole)
        availability = exposed[ids]
        if length > 0:
            pole /= length
            along = abs(normal[ids][:, [0, 2]] @ pole)
            if np.any(along > 1.e-8):
                availability = availability * along
        depth = toward @ pole
        for offset in range(0, len(ids), 256):
            sample = ids[offset:offset+256]
            # The depth integral through parallel plates a distance h
            # apart is exp(-h / spread). Let light diffuse transversely
            # with a finite Gaussian footprint of the same length. This
            # keeps the response of a flat plate without a 1/r peak at
            # the origin that makes a sharp edge reflect mainly itself.
            r2 = cdist(p[sample], p[ids], metric="sqeuclidean")
            axial = abs(depth[offset:offset+len(sample), None] - depth)
            lateral2 = np.maximum(0., r2 - axial**2)
            kernel = np.exp(-axial/spread - .5*lateral2/spread**2) * area[ids]
            projected = kernel * availability
            total = projected.sum(1, keepdims=True)
            # If no exposed patch is reachable, keep the local directions.
            # The contact term in the shader still sees the blocked surface.
            weights = np.where(total > 0, projected, kernel)
            kernel = weights / weights.sum(1, keepdims=True)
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
