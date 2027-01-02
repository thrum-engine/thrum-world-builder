"""Local metric for a recorded performance on the fitted mouth, in mm.

Lumped mass and triangle gradients integrate over the surface of each
individual lip. In particular a pair of opposed lip rolls in contact have
no shared edges, while both meet at the corners. The caller welds the UV
splits of the same piece of tissue before constructing this operator.
"""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu


def rotations(jacobian):
    """Closest proper rotation of each local tangent frame."""
    u, _, vt = np.linalg.svd(jacobian)
    u[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1., 1.)[:, None]
    return u @ vt


def project_gradients(matrix, bound):
    """Euclidean projection of 2 by 3 blocks onto a spectral norm ball."""
    blocks = matrix.reshape(-1, 2, 3)
    # The Frobenius norm is a cheap upper bound.
    indices = np.flatnonzero((blocks**2).sum((1, 2)) > bound**2)
    if not len(indices):
        return matrix
    u, s, vt = np.linalg.svd(blocks[indices], full_matrices=False)
    high = s[:, 0] > bound
    if not high.any():
        return matrix
    result = matrix.copy()
    result.reshape(-1, 2, 3)[indices[high]] = (
        u[high] * np.minimum(s[high], bound)[:, None, :]
    ) @ vt[high]
    return result


def largest_slope(matrix):
    """Largest singular value over all local displacement derivatives."""
    a = matrix.reshape(-1, 2, 3)
    g = a @ a.transpose(0, 2, 1)
    x, y = g[:, 0, 0], g[:, 1, 1]
    return np.sqrt(.5 * np.max(x + y + np.hypot(x - y, 2*g[:, 0, 1])))


class Membrane:
    """One sparse metric per actor, shared by every exposure and take."""

    def __init__(self, rest, faces):
        p, f = np.asarray(rest, float), np.asarray(faces)
        if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
                or f.ndim != 2 or f.shape[1] != 3 or not len(f)
                or not np.issubdtype(f.dtype, np.integer)
                or f.min() < 0 or f.max() >= len(p)):
            raise ValueError("Invalid lip surface")
        a, b, c = p[f].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        size = np.linalg.norm(normal, axis=1)
        # Some mouths have coincident samples at the join.
        valid = size > 1.e-6
        if not valid.any():
            raise ValueError("No non-degenerate triangles on the lip surface")
        f = f[valid]
        size = size[valid]
        unit = normal[valid] / size[:, None]
        area = size / 2.
        self.p, self.tri = p, f
        m, n = len(f), len(p)
        # Gradient of a piecewise linear field on the actual triangle.
        # Opposite edge lengths matter on long, thin corner triangles.
        edges = p[f[:, [2, 0, 1]]] - p[f[:, [1, 2, 0]]]
        weights = np.cross(unit[:, None], edges) / size[:, None, None]
        rows = np.arange(3*m).repeat(3)
        cols = np.tile(f, (1, 3)).ravel()
        self.gradient = gradient = csr_matrix(
            (weights.transpose(0, 2, 1).ravel(), (rows, cols)), (3*m, n)
        )
        self.lift = gradient.T @ diags(area.repeat(3))
        share = csr_matrix(
            ((area / 3.).repeat(3), (f.ravel(), np.repeat(np.arange(m), 3))), (n, m)
        )
        mass = share @ np.ones(m)
        self.mass = mass.clip(.01, 2.)
        self.average = diags(1. / np.maximum(mass, 1.e-5)) @ share
        laplace = self.lift @ gradient
        self.curvature = laplace @ p
        self.bend = (.85 * laplace.T) @ diags(1. / np.maximum(mass, .015))
        self.penalty = laplace + self.bend @ laplace
        self.basis = (gradient @ p).reshape(-1, 3, 3)
        self.reference = self.penalty @ p

        # Express gradients in an orthonormal tangent basis. The bound
        # on displacement is independent of the recorded camera axes.
        tangent = (b-a)[valid]
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        frame = np.stack((tangent, np.cross(unit, tangent)), 1)
        cols = np.tile(np.arange(3*m).reshape(m, 3), (1, 2)).ravel()
        proj = csr_matrix(
            (frame.ravel(), (np.arange(2*m).repeat(3), cols)), (2*m, 3*m)
        )
        self.slope = proj @ gradient
        # Equalise the constraint iterations across slivers without
        # changing the integrated objective. Factor only on first use.
        rho = 3. * np.maximum(area, np.median(area))
        self.dual = self.slope.T @ diags(rho.repeat(2))
        self.metric = diags(self.mass) + .5 * laplace
        self._factor = None

    def bending(self, posed):
        """Right hand side of the co-rotated membrane and bending terms."""
        jac = (self.gradient @ posed).reshape(-1, 3, 3).transpose(0, 2, 1)
        turn = rotations(jac)
        local = self.average @ turn.reshape(-1, 9)
        strain = self.lift @ (self.basis @ turn.transpose(0, 2, 1)).reshape(-1, 3)
        target = np.einsum("nij,nj->ni", local.reshape(-1, 3, 3), self.curvature)
        return strain + self.bend @ target - self.reference

    def constrain(self, delta, *, bound=.82):
        """Closest admissible motion in the mass and strain metric.

        A displacement derivative of norm below one cannot reverse a
        projected triangle in its own rest plane. Leave margin for the
        codec, interpolation and downstream contact. This is a local
        property, separate from checking lip contact or tooth clearance.
        """
        delta = np.asarray(delta, float)
        if delta.shape != self.p.shape or not np.isfinite(delta).all() or not 0 < bound < 1:
            raise ValueError("Invalid mouth deformation")
        gradient = self.slope @ delta
        limit = project_gradients(gradient, bound)
        multiplier = gradient - limit
        if not multiplier.any():
            return delta
        if self._factor is None:
            self._factor = splu((self.metric + self.dual @ self.slope).tocsc())
        start = self.metric @ delta
        # Alternating direction method of multipliers. Only the small
        # per-triangle proximal step needs a nonlinear decomposition.
        for iteration in range(96):
            moved = self._factor.solve(start + self.dual @ (limit-multiplier))
            gradient = self.slope @ moved
            limit = project_gradients(gradient + multiplier, bound)
            residual = gradient - limit
            multiplier += residual
            if iteration >= 8 and largest_slope(residual) < .003:
                break
            if iteration == 31 and largest_slope(gradient) < bound+.02:
                break
        if not largest_slope(gradient) < 1.:
            raise ValueError("Unable to keep lip triangles oriented")
        return moved
