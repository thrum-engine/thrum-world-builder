"""Continuous opposing surfaces for a dental cast in millimetres.

The height difference over two projected triangles is affine. Its
minimum occurs at a vertex of their common polygon, either a vertex
of one triangle in the other, or an intersection of two edges.
Use the corresponding two barycentric samples, never a pair of
unrelated heights quantised to the same horizontal bin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Patch:
    upper: np.ndarray
    lower: np.ndarray
    a: np.ndarray
    b: np.ndarray
    normal: np.ndarray
    height: np.ndarray

    @property
    def gap(self):
        return self.normal[:, 1] * self.height


def _cross(a, b):
    return a[..., 2]*b[..., 0] - a[..., 0]*b[..., 2]


def _layer(p, faces):
    q = p[faces]
    lo, hi = q.min(1), q.max(1)
    return q, lo, hi


def _pairs(p, upper, lower, near):
    # Bins only reject disjoint bounding boxes. The measurements
    # themselves are independent of pixel size and grid offset.
    a, lo, hi = _layer(p, upper)
    b, low, high = _layer(p, lower)
    first = np.flatnonzero(lo[:, 1] <= high[:, 1].max() + near)
    last = np.flatnonzero(high[:, 1] >= lo[:, 1].min() - near)
    if not len(first) or not len(last):
        return
    x, y = (lo[first, ::2]+hi[first, ::2])*.5, (low[last, ::2]+high[last, ::2])*.5
    rx = (hi[first, ::2] - x).max(1)
    ry = (high[last, ::2] - y).max(1)
    # Query the larger triangles separately so a long edge at the gum
    # cannot set the search radius for the entire crown.
    buckets = np.frexp(rx)[1]
    others = np.frexp(ry)[1]
    for k in np.unique(buckets):
        group = np.flatnonzero(buckets == k)
        tree = cKDTree(x[group])
        for h in np.unique(others):
            sel = np.flatnonzero(others == h)
            radius = rx[group].max() + ry[sel].max() + 1.e-10
            pairs = cKDTree(y[sel]).sparse_distance_matrix(tree, radius, p=np.inf, output_type="ndarray")
            i, j = first[group[pairs["j"]]], last[sel[pairs["i"]]]
            use = ((lo[i, ::2] <= high[j, ::2]).all(1) & (hi[i, ::2] >= low[j, ::2]).all(1)
                   & (lo[i, 1] <= high[j, 1]+near))
            if use.any():
                yield i[use], j[use], a[i[use]], b[j[use]]


def _hits(A, B):
    eye = np.eye(3)
    # A vertex in a triangle, in either direction.
    for flip, (p, q) in enumerate(((A, B), (B, A))):
        x, y = q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]
        area = _cross(x, y)
        valid = abs(area) > 1.e-10
        divisor = np.where(valid, area, 1.)[:, None]
        d = p - q[:, :1]
        a, b = _cross(d, y[:, None])/divisor, _cross(x[:, None], d)/divisor
        i, j = np.nonzero(valid[:, None] & (a >= -1.e-8) & (b >= -1.e-8) & (a+b <= 1.+1.e-8))
        if len(i):
            v, w = a[i, j], b[i, j]
            one, two = eye[j], np.stack([1.-v-w, v, w], 1)
            yield i, *((two, one) if flip else (one, two)), np.cross(x[i], y[i])
    # Transverse edges. Coincident or touching endpoints were included above.
    u = np.roll(A, -1, 1) - A
    v = np.roll(B, -1, 1) - B
    extent = _cross(u[:, :, None], v[:, None])
    ok = abs(extent) > 1.e-10
    div = np.where(ok, extent, 1.)
    delta = B[:, None] - A[:, :, None]
    a = _cross(delta, v[:, None])/div
    b = _cross(delta, u[:, :, None])/div
    i, j, k = np.nonzero(ok & (a>0.) & (a<1.) & (b>0.) & (b<1.))
    if len(i):
        s, t = a[i, j, k, None], b[i, j, k, None]
        w = (1.-s)*eye[j] + s*eye[(j+1)%3]
        z = (1.-t)*eye[k] + t*eye[(k+1)%3]
        yield i, w, z, np.cross(u[i, j], v[i, k])


def contacts(p, upper, lower, near=1.):
    """Contact candidates between two sets of triangles on shared vertices.

    The return includes the normals at which to apply forces. At an
    edge crossing the common normal is perpendicular to both edges.
    The units of near and the returned heights equal those of p.
    """
    if not len(upper) or not len(lower):
        return None
    if not np.isfinite(near) or near < 0:
        raise ValueError("Invalid contact search distance")
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Invalid dental positions")
    cols = []
    for u, l, A, B in _pairs(p, upper, lower, near):
        for i, wa, wb, n in _hits(A, B):
            dh = ((A[i,:,1] - B[i,:1,1])*wa - (B[i,:,1] - B[i,:1,1])*wb).sum(1)
            keep = dh <= near
            if keep.any():
                cols.append((upper[u[i[keep]]], lower[l[i[keep]]], wa[keep], wb[keep], n[keep], dh[keep]))
    if not cols:
        return None
    u, l, a, b, normal, height = (np.concatenate(q) for q in zip(*cols))
    normal *= np.sign(normal[:, 1:2]) / np.linalg.norm(normal, axis=1, keepdims=True)
    return Patch(u, l, a, b, normal, height)


def wear(p, triangles, lower, *, rounds=12, spare=.02):
    """Residual occlusal adjustment on the tessellated crown faces, in mm.

    Use a single displacement bound for all three corners of each
    intersecting face. In particular leave a clear tooth untouched.
    """
    top, bottom = triangles[~lower], triangles[lower]
    result = np.array(p, dtype=float, copy=True)
    for _ in range(rounds):
        patch = contacts(result, top, bottom, near=spare)
        if patch is None:
            break
        bad = patch.height < spare-1.e-6
        if not bad.any():
            break
        delta = (spare - patch.height[bad])*.5
        for tri, sign in ((patch.upper, 1.), (patch.lower, -1.)):
            d = np.zeros(len(p))
            np.maximum.at(d, tri[bad].ravel(), np.repeat(delta, 3))
            result[:, 1] += sign*d
    else:
        residual = contacts(result, top, bottom, near=spare)
        if residual is not None and np.any(residual.height < spare-1.e-6):
            raise ValueError("Unresolved overlap of opposing crowns")
    return result, float(abs(result-p).max(initial=0.))
