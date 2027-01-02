"""Identify the same material on the lip rolls, their lining and the rim.

Coordinates in the registered actor are millimetres. Horizontal distances
on the wet edge are fractions of the actor's neutral width. Signed height
distinguishes the rolls even where they meet or overlap at rest.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .mouth_membrane import Membrane
from .mouth_registration import arc, smooth


def between(size, a, b, fraction):
    """Sample a series of line segments at their material coordinates."""
    a, b, t = np.asarray(a), np.asarray(b), np.asarray(fraction)
    if (a.ndim != 1 or a.shape != b.shape or t.shape != a.shape
            or not np.isfinite(t).all() or np.any((t < 0) | (t > 1))):
        raise ValueError("Invalid lip edge coordinates")
    j = np.column_stack((a, b)).ravel()
    if not np.issubdtype(j.dtype, np.integer) or (j < 0).any() or (j >= size).any():
        raise ValueError("Unbound mouth edge")
    w = np.column_stack((1.-t, t)).ravel()
    return csr_matrix((w, (np.arange(len(a)).repeat(2), j)), (len(a), size))


def chart(data, position):
    """Mouth width, height, depth and roll membership on the fitted body."""
    seam = arc(data, position).mean(0)
    if not np.all(np.diff(seam[:, 0]) > 0):
        raise ValueError("Mouth stations do not run from one corner to the other")
    half = .5 * (seam[-1, 0] - seam[0, 0])
    x = (position[:, 0] - .5*(seam[-1, 0]+seam[0, 0])) / half
    y = np.interp(position[:, 0], seam[:, 0], seam[:, 1]) - position[:, 1]
    z = position[:, 2] - np.interp(position[:, 0], seam[:, 0], seam[:, 2])
    membership = data["follow"][:, 1] - data["follow"][:, 2]
    near = (np.abs(x) < 1.02) & (np.abs(membership) > .35)
    lower = np.where(near, membership < 0., y > 0.)
    # Use the same nominal 48 mm chart as the multi-view motion basis.
    signed = np.where(lower, np.maximum(y, 1.e-6), np.minimum(y, -1.e-6))
    return x, signed * (24./half), z, seam[16], lower


def edges(tri):
    a, b = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    return np.unique(np.stack((np.minimum(a, b), np.maximum(a, b))), axis=1)


class Patch(Membrane):
    """Weld the texture cuts while keeping the open mouth free to move."""

    def __init__(self, data, position):
        x, y, z, center, lower = chart(data, position)
        follow, inside, faces = data["follow"], data["inside"], data["faces"]
        self.region = ((np.abs(x) < 1.70) & (np.abs(y) < 24) & (z > -9)
                       & (follow[:, 3] > -.5))
        active = self.region & (~inside | ((z > -4) & (np.abs(y) < 3)))
        self.source = faces[active[faces].all(1)]
        self.emit = np.unique(self.source)
        _, first, indices = np.unique(
            data["skin"][self.emit], return_index=True, return_inverse=True
        )
        self.local = np.full(len(position), -1)
        self.local[self.emit] = indices
        self.v = v = self.emit[first]
        self.center = center
        self.x, self.y, self.z, self.lower = x[v], y[v], z[v], lower[v]
        self.ext = ~inside[v]
        self.faces = self.local[self.source]
        super().__init__(position[v]-center, self.faces)
        self.rim_map = between(len(v), *self.local[data["edge"]].reshape(-1, 2).T,
                               data["share"].ravel())
        self.rim = (self.rim_map @ self.p).reshape(2, 33, 3)
        self.seam = self.rim.mean(0)
        # Occluding edges in the side camera. Interior surfaces and teeth
        # can become visible in the gap but cannot locate its outer profile.
        exterior = ~inside & (np.abs(x) < 1.13) & (np.abs(y) < 22) & (z > -10)
        boundary = self.local[edges(faces[exterior[faces].all(1)])]
        self.support = boundary[:, (boundary >= 0).all(0)]
        self.bands = self._bands(follow[v])
        # Blend into the native rig on the cheek, chin and interior wall.
        self.coverage = (smooth(1.6, 1.2, np.abs(self.x))
                         * smooth(22., 15., np.abs(self.y)) * smooth(-8., -3., self.z))
        self.coverage *= np.where(self.ext, 1., smooth(-4., -1., self.z))

    def _bands(self, follow):
        roll = (follow[:, 1] - follow[:, 2]) / np.maximum(.05, follow[:, 1] + follow[:, 2])
        near = (self.z > -4) & (np.abs(self.y) < 6.5) & (np.abs(self.x) < 1.07)
        tri = self.faces[near[self.faces].all(1)]
        sign = roll[tri].mean(1)
        return tri[sign > .035], tri[sign < -.035]


def front_edge(p, triangles, x, lower):
    """Visible wet edge on each frontal ray, with image y positive down."""
    a, b, c = p[triangles].transpose(1, 0, 2)
    face = triangles[(b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])
                     < (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])]
    u, v = face.ravel(), np.roll(face, 1, axis=1).ravel()
    good = np.abs(p[v, 0]-p[u, 0]) > 1.e-6
    u, v = u[good], v[good]
    i, j = np.where((np.minimum(p[u, 0], p[v, 0])[None] <= x[:, None])
                    & (np.maximum(p[u, 0], p[v, 0])[None] > x[:, None]))
    a, b = u[j], v[j]
    r = (x[i]-p[a, 0])/(p[b, 0]-p[a, 0])
    heights = p[a, 1] + r*(p[b, 1]-p[a, 1])
    order = np.lexsort((heights if lower else -heights, i))
    indices, first = np.unique(i[order], return_index=True)
    return indices, heights[order[first]]


def profile_edge(camera, p, support, levels):
    """Sagittal envelope and perspective-correct material support."""
    denominator = 1. + p[:, 0]*camera[2]
    if np.any(denominator <= 0):
        raise ValueError("Mouth crosses profile camera")
    y = (-p[:, 1]+p[:, 0]*camera[0])/denominator
    z = (p[:, 2]+p[:, 0]*camera[1])/denominator
    a, b = support
    low, high = np.minimum(y[a], y[b]), np.maximum(y[a], y[b])
    ok = (high > levels.min()) & (low < levels.max()) & (high-low > 1.e-6)
    i, j = np.where((low[None, ok] <= levels[:, None]) & (levels[:, None] < high[None, ok]))
    u, v = a[ok][j], b[ok][j]
    fraction = (levels[i]-y[u])/(y[v]-y[u])
    value = z[u] + (z[v]-z[u])*fraction
    order = np.lexsort((-value, i))
    rows, first = np.unique(i[order], return_index=True)
    top = order[first]
    a, b, t = u[top], v[top], fraction[top]
    ratio = t*denominator[a] / ((1.-t)*denominator[b] + t*denominator[a])
    return rows, value[top], a, b, ratio, (z[b]-z[a])/(y[b]-y[a])
