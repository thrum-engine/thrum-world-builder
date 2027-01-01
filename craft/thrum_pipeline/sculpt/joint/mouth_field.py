"""Motion basis on the connected surface of the lips.

Use the actual triangle areas. The very fine, uneven sampling at each
commissure otherwise gives almost collapsed edges as much influence as
a well-resolved piece of skin. Distances are geodesic on exterior skin;
opposing lips never become neighbours just because the mouth closes.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra


def distances(position, faces):
    """Undirected graph supplied to Dijkstra with each edge stored once."""
    pairs = np.stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()), -1)
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    d = np.linalg.norm(position[pairs[:, 0]] - position[pairs[:, 1]], axis=1)
    return sparse.csr_matrix((d, tuple(pairs.T)), shape=(len(position),)*2)


def coordinates(x, faces, reach, use, fade, *, ridge=.04):
    """Per-sample affine reconstruction of the displacement, in rest space.

    The constant term is unpenalised. On a near-flat patch a depth
    derivative is poorly observed. Use a small isotropic gradient prior
    in the dimensionless local coordinates. Disconnected components have
    infinite distance. They make no contribution to the reconstruction.
    """
    g = distances(x, faces)
    a, b, c = x[faces].transpose(1, 0, 2)
    face_area = np.linalg.norm(np.cross(b-a, c-a), axis=1) * .5
    area = np.bincount(faces.ravel(), np.repeat(face_area / 3., 3), minlength=len(x))
    if not len(use):
        return sparse.csr_matrix((0, len(x)))
    batches = []
    for group in range(0, len(use), 128):
        ids = use[group:group+128]
        d = dijkstra(g, directed=False, indices=ids, limit=reach)
        i, j = np.nonzero(d < reach)
        r = d[i, j] / reach
        # Wendland C2, identically zero outside the neighbourhood.
        w = (1-r)**4 * (1+4*r) * area[j]
        B = np.c_[np.ones(len(i)), (x[j]-x[ids[i]])/(reach/3)]
        M = np.zeros((len(ids), 4, 4))
        np.add.at(M, i, w[:, None, None] * B[:, :, None] * B[:, None, :])
        if (M[:, 0, 0] <= 0.).any():
            raise ValueError("Isolated vertex in mouth surface")
        M[:, 1:, 1:] += np.eye(3)[None] * M[:, 0, 0, None, None] * ridge
        coeff = np.linalg.solve(M, np.broadcast_to(np.eye(4)[:, :1], (len(ids), 4, 1)))[:, :, 0]
        weights = w * (B * coeff[i]).sum(1)
        # Shader accumulates relative to the centre sample. Its own
        # coefficient is therefore implied, including the boundary falloff.
        ws = weights * fade[ids[i]]
        ok = (j != ids[i]) & (abs(ws) > 1.e-7)
        batches.append(sparse.csr_matrix((ws[ok], (i[ok], j[ok])), shape=(len(ids), len(x))))
    return sparse.vstack(batches, format="csr")


def binding(vertices, faces, p, follow, exterior, ends):
    """Bind the final, dressed GLB's local mouth patch to motion samples.

    p and ends are in metres, after fitting the neutral portrait. Triangles
    are local indices into p. The stored row and link ids reference body
    vertices directly. An extra slot per vertex is unnecessary because the
    centre coefficient follows from translation invariance.
    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    p, follow, ends = (np.asarray(z, dtype=float) for z in (p, follow, ends))
    exterior = np.asarray(exterior, bool)
    m = len(p)
    if (p.shape != (m, 3) or m < 3 or follow.shape != (m, 4)
            or ends.shape != (2, 3) or vertices.shape != (m,) or exterior.shape != (m,)
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or (faces < 0).any() or (faces >= m).any()
            or not np.issubdtype(vertices.dtype, np.integer) or (vertices < 0).any()
            or (vertices >= 2**24).any() or len(np.unique(vertices)) != m
            or not all(np.isfinite(q).all() for q in (p, follow, ends))):
        raise ValueError("Invalid exterior lip patch")
    use = exterior & (follow[:, 3] > 0.)
    tri = faces[use[faces].all(axis=1)]
    visible = np.unique(tri)
    x = p[visible]
    ids = vertices[visible]
    tri = np.searchsorted(visible, tri)
    dist = np.min(np.linalg.norm(x[:, None] - np.asarray(ends)[None], axis=-1), axis=1)
    fraction = np.linalg.norm(ends[1] - ends[0]) / 6
    around = visible[dist < fraction]
    if not len(around):
        raise ValueError("No exterior support near the corners")
    support = np.median(follow[around, 3])
    # Include the transition to the cheek. Follow is the remaining layer
    # thickness under load and limits how far a patch can carry strain.
    band = 2 * support
    reach = 1.5 * support
    # The wet edge needs the same treatment as the corners. The sum of
    # upper and lower membership tends towards zero on the fixed cheek.
    close = follow[visible, 1:3].sum(1)
    dist = np.minimum(dist, band*(1.-close))
    t = np.clip(2.-2.*dist/band, 0., 1.)
    fade = t*t*(3.-2.*t)
    target = np.flatnonzero(fade > 0.)
    result = coordinates(x, tri, reach, target, fade)
    row = np.column_stack((ids[target], result.indptr[:-1], np.diff(result.indptr)))
    weights = np.column_stack((ids[result.indices], result.data))
    if len(weights) >= 2**24 or not np.isfinite(weights).all():
        raise ValueError("Lip coefficients exceed the precision of the GPU index table")
    return row.astype(np.uint32), weights.astype(np.float32)
