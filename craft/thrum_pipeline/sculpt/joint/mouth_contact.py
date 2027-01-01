"""An opposing pair of crown surfaces must share a contact in 3D.

Two extrema along the dental arch need not have the same height
or depth. A common separating plane also locates the active contact
patches and gives the derivative of their clearance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Contact:
    distance: float
    normal: np.ndarray
    first: np.ndarray
    second: np.ndarray


def clearance(a, b, toward) -> Contact:
    """Signed separation of adjacent convex envelopes along a common normal.

    Let X point along the row from a to b. Maximise the space between
    parallel planes X + uY + vZ = h against each surface. The two sets
    of dual weights give points of support. Their weighted vertices
    provide a local contact Jacobian without differentiating a lookup.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if any(p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all()
           for p in (a, b)):
        raise ValueError("Expected two finite 3D surfaces")
    direction = np.asarray(toward, float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1.e-9:
        raise ValueError("Missing contact direction")
    x = direction / np.linalg.norm(direction)
    z = np.cross(x, np.eye(3)[np.argmin(np.abs(x))])
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    basis = np.stack([x, y, z])
    centre = (a.mean(0) + b.mean(0)) * .5
    p, q = (a-centre) @ basis.T, (b-centre) @ basis.T
    # Bound the slope to exclude an unrelated plane above or below
    # the row. The two free offsets lie on opposite sides of the gap.
    A = np.zeros((len(a) + len(b), 4))
    A[:len(a), :2] = p[:, 1:]
    A[:len(a), 2] = -1.
    A[len(a):, :2] = -q[:, 1:]
    A[len(a):, 3] = 1.
    fit = linprog([0., 0., 1., -1.], A, np.r_[-p[:, 0], q[:, 0]],
                  bounds=[(-1., 1.)]*2 + [(None, None)]*2, method="highs")
    if not fit.success:
        raise ValueError("Crown support plane did not converge")
    v = x + fit.x[0]*y + fit.x[1]*z
    norm = np.linalg.norm(v)
    weights = -fit.ineqlin.marginals
    return Contact(float(-fit.fun / norm), v / norm, weights[:len(a)], weights[len(a):])
