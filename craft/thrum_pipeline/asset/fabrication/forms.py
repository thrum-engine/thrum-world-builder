"""Round over a block, loft an oval section, and scatter a groomed field of tapered ribbons."""

from __future__ import annotations

import itertools

import numpy as np
from .assembly import Assembly, unit


def chamfer(part, finish, centre, size, inset, *, basis=None, repeat=None):
    """A closed, single-cut bevel box with 44 triangles at any aspect ratio.

    The tangent planes meet at the requested size. The flat lands have
    constant normals. The twelve narrow bands and eight corner triangles
    interpolate between them. UVs are planar per patch so even the corner
    triangles have a stable tangent frame. Pass repeat in tiles per metre.
    """
    half = np.asarray(size, dtype=float) * 0.5
    inner = half - inset
    if (
        half.shape != (3,)
        or not np.isfinite(half).all()
        or not np.isfinite(inset)
        or inset <= 0
        or np.min(inner) <= 0
    ):
        raise ValueError(
            "chamfer needs a positive inset smaller than every half extent"
        )
    if repeat is not None and (not np.isfinite(repeat) or repeat <= 0):
        raise ValueError("chamfer needs a positive repeat")
    # Each clipped corner contributes three vertices, one per tangent plane.
    # Split the texture coordinates at patch boundaries, keep normals shared.
    points, normals, coords, triangles = [], [], [], []
    axes = np.eye(3)

    def patch(vertices):
        signs, ids = zip(*vertices)
        normal = axes[list(ids)] * signs
        pos = inner * np.asarray(signs) + inset * normal
        w = unit(np.sum(normal, axis=0))
        u = unit(pos[1] - pos[0])
        v = np.cross(w, u)
        tex = pos @ np.stack([u, v]).T
        if repeat is None:
            tex -= tex.min(axis=0)
            tex /= tex.max(axis=0)
        else:
            tex *= repeat
        base = len(points)
        points.extend(pos)
        normals.extend(normal)
        coords.extend(tex)
        for i in range(1, len(vertices) - 1):
            t = [base, base + i, base + i + 1]
            if np.dot(w, np.cross(pos[i] - pos[0], pos[i + 1] - pos[0])) < 0:
                t.reverse()
            triangles.append(t)

    signs = (-1, 1)
    for k in range(3):
        for s in signs:
            patch(
                [
                    (np.roll([s, x, y], k), k)
                    for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                ]
            )
            for t in signs:
                i = (k + 1) % 3
                p, q = (np.roll([s, t, l], k) for l in signs)
                patch([(p, k), (q, k), (q, i), (p, i)])
    for p in itertools.product(signs, repeat=3):
        patch([(p, k) for k in range(3)])
    body = Assembly("chamfer")
    body.mesh(finish, points, normals, coords, triangles)
    part.join(body, centre, basis)


def fillet(part, finish, centre, size, radius, *, steps=2, basis=None, repeat=None):
    """Emit a solid with circular fillets and spherical octants, including continuous normals.

    The outside dimensions are size. Set repeat to the number of UV tiles per metre.
    Use a basis with unit rows to preserve dimensions when rotating.
    """
    half = np.asarray(size, dtype=float) * 0.5
    inner = half - radius
    if (
        half.shape != (3,)
        or not np.isfinite(half).all()
        or not np.isfinite(radius)
        or radius <= 0
        or (inner < 0).any()
        or steps < 1
    ):
        raise ValueError(
            "fillet needs positive dimensions, at least one step, and a radius within every half extent"
        )
    body = Assembly("fillet")
    edge = np.linspace(0, radius, steps + 1)

    def coords(axis):
        v = inner[axis] + edge
        return np.unique(np.r_[-v[::-1], v])

    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        u, v = np.meshgrid(coords(i), coords(j))
        uv = np.stack([u, v], -1)
        if repeat is None:
            uv = uv / half[[i, j]] * 0.5 + 0.5
        else:
            uv = uv * repeat
        for sign in (-1, 1):
            xyz = np.roll(
                np.stack([u, v, np.full_like(u, sign * half[k])], -1), i, axis=-1
            )
            base = np.clip(xyz, -inner, inner)
            normal = unit(xyz - base)
            body.grid(finish, base + radius * normal, uv, normal * sign, flip=sign < 0)
    part.join(body, centre, basis)


def loft(part, finish, sections, *, power=2.0, sides=32, repeat=(1, 1), closed=True):
    """Join (z, half width, bottom, top) sections with smooth, seam-matched normals.

    Power 2 is an ellipse. Larger powers have flatter sides and tighter corners.
    Use a second assembly and join to point the result along another axis.
    """
    spec = np.asarray(sections, dtype=float)
    if (
        spec.ndim != 2
        or spec.shape[1] != 4
        or len(spec) < 2
        or sides < 8
        or not np.isfinite(spec).all()
        or not 1.1 <= power <= 24
    ):
        raise ValueError(
            "expected at least two finite sections, eight sides and a power between 1.1 and 24"
        )
    z, w, lo, hi = spec.T
    if (np.diff(z) <= 0).any() or (w <= 0).any() or (hi <= lo).any():
        raise ValueError("sections need positive area and increasing z")
    a = np.linspace(0, np.pi * 2, sides + 1)

    def shell(x):
        return np.where(abs(x) < 1e-10, 0, np.sign(x) * abs(x) ** (2 / power))

    c, s = shell(np.cos(a)), shell(np.sin(a))
    x = w[:, None] * c
    y = 0.5 * ((lo + hi)[:, None] + (hi - lo)[:, None] * s)
    p = np.stack([x, y, np.broadcast_to(z[:, None], x.shape)], -1)
    # The implicit gradient of the superellipse remains accurate at the axes.
    dx = np.sign(c) * abs(c) ** (power - 1) / w[:, None]
    dy = 2 * np.sign(s) * abs(s) ** (power - 1) / (hi - lo)[:, None]
    dz = -dx * np.gradient(x, z, axis=0) - dy * np.gradient(y, z, axis=0)
    n = unit(np.stack([dx, dy, dz], -1))
    u = np.r_[0, np.linalg.norm(np.diff(p, axis=1), axis=2).mean(axis=0).cumsum()]
    uv = np.stack(np.meshgrid(u / u[-1], (z - z[0]) / (z[-1] - z[0])), -1)
    part.grid(finish, p, uv * repeat, n)
    if closed:
        ring = np.arange(1, sides + 1)
        tri = np.stack([np.zeros_like(ring), ring, np.roll(ring, -1)], axis=1)
        uv = np.vstack([[0.5, 0.5], np.stack([c[:-1], s[:-1]], -1) * 0.5 + 0.5])
        for i, side in ((0, -1), (-1, 1)):
            pts = np.vstack([[0, 0.5 * (lo[i] + hi[i]), z[i]], p[i, :-1]])
            norm = np.tile([0, 0, side], (len(pts), 1))
            part.mesh(finish, pts, norm, uv * repeat, tri[:, ::side])


def tufts(
    part,
    finish,
    roots,
    directions,
    widths,
    *,
    seed=1,
    bend=(0, 0, 0),
    normals=None,
    segments=2,
):
    """Emit a batch of thin tapered ribbons with randomized facing and quadratic bends.

    Directions include the height. Widths are full widths at the root. A two-sided
    finish keeps them visible from every side. Optional normals follow a host surface.
    UV v is zero at the root and one at the tip for a shared colour ramp.
    """
    p = np.asarray(roots, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or segments < 1:
        raise ValueError("expected rows of xyz roots and positive segments")
    if len(p) == 0:
        return
    d = np.broadcast_to(directions, p.shape)
    b = np.broadcast_to(bend, p.shape)
    w = np.broadcast_to(widths, (len(p),))
    if (
        not all(np.isfinite(v).all() for v in (p, d, b, w))
        or np.any(w <= 0)
        or np.any(np.linalg.norm(d, axis=1) < 1e-8)
    ):
        raise ValueError(
            "tufts need finite coordinates, positive width and nonzero height"
        )
    rand = np.random.default_rng(seed)
    t = np.linspace(0, 1, segments + 1)[None, :, None]
    up = unit(d)
    across = unit(np.cross(up, rand.normal(size=p.shape)))
    centre = p[:, None] + d[:, None] * t + b[:, None] * t**2
    delta = 0.5 * w[:, None, None] * across[:, None] * (1.0 - 0.94 * t)
    xyz = np.stack([centre - delta, centre + delta], axis=2)
    if normals is None:
        n = unit(np.cross(across[:, None], d[:, None] + 2 * t * b[:, None]))
    else:
        n = unit(np.broadcast_to(normals, p.shape))[:, None]
    uv = np.stack(np.meshgrid([0.0, 1.0], t.ravel()), -1)
    offsets = (np.arange(len(p), dtype=np.uint32)[:, None] + 0) * (2 * segments + 2)
    roots = offsets + np.arange(segments, dtype=np.uint32)[None, :] * 2
    f = roots[:, :, None] + np.array([0, 1, 3, 3, 2, 0], np.uint32)
    part.mesh(
        finish,
        xyz,
        np.broadcast_to(n[:, :, None, :], xyz.shape),
        np.broadcast_to(uv, xyz.shape[:3] + (2,)),
        f,
    )
