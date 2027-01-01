"""Lower limits inside the banded pose solve.

Eliminate fixed joint coordinates from the system. Keep contact constraints,
shared camera parameters and whole-sequence observations in the same solve.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded


def system(ab, B, A, rhs, shared):
    """Solve the usual arrowhead system for the pose and shared parameters."""
    c = cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)
    x = cho_solve_banded((c, True), np.column_stack((rhs, B)), check_finite=False)
    if not len(A):
        return x[:, 0], np.empty(0)
    s = np.linalg.solve(A - B.T @ x[:, 1:], shared - B.T @ x[:, 0])
    return x[:, 0] - x[:, 1:] @ s, s


def fixed(ab, B, A, rhs, shared, ids, values):
    """Solve with the selected coordinates fixed. Return the constraint reactions."""
    if not len(ids):
        x, s = system(ab, B, A, rhs, shared)
        return x, s, np.empty(0)
    width, n = ab.shape
    d = np.arange(1-width, width)
    js = ids[:, None] + d
    valid = (js >= 0) & (js < n)
    js = js.clip(0, n-1)
    row = np.abs(d)
    col = np.minimum(js, ids[:, None])
    block = ab[row, col] * valid
    # Subtract every fixed value exactly once from each free equation.
    r = rhs - np.bincount(js.ravel(), weights=(block * values[:, None]).ravel(), minlength=n)
    C = B.copy()
    C[ids] = 0.
    h = ab.copy()
    h[np.broadcast_to(row, col.shape)[valid], col[valid]] = 0.
    h[0, ids] = 1.
    r[ids] = values
    x, s = system(h, C, A, r, shared - B[ids].T @ values)
    return x, s, (block * x[js]).sum(axis=1) + B[ids] @ s - rhs[ids]


class Lower:
    """Active-set solve for a few bounded pose coordinates in all frames.

    Reuse the active coordinates across Gauss-Newton iterations. A candidate
    constraint is released when it would have to pull the joint into its stop.
    """
    def __init__(self, columns):
        self.columns = np.asarray(columns, dtype=int)
        if self.columns.ndim != 1 or len(np.unique(self.columns)) != len(self.columns):
            raise ValueError("Expected distinct bounded coordinates")
        self.active = None

    def solve(self, ab, B, A, rhs, shared, shape, minimum):
        frames, size = shape
        if np.any((self.columns < 0) | (self.columns >= size)):
            raise ValueError("Joint index outside the pose")
        ids = (np.arange(frames)[:, None] * size + self.columns).ravel()
        floor = np.broadcast_to(np.asarray(minimum), (frames, len(self.columns))).ravel()
        if not np.isfinite(floor).all():
            raise ValueError("Expected finite joint limits")
        active = self.active
        if active is None or len(active) != len(ids):
            active = np.zeros(len(ids), bool)
        seen = set()
        # The block updates normally settle together. If they ever repeat,
        # switch to a feasible line search with one change at a time.
        previous = None
        for _ in range(4 * len(ids) + 10):
            key = active.tobytes()
            if key in seen and previous is None:
                previous = floor.copy()
                active = np.ones(len(ids), bool)
            seen.add(key)
            x, s, reactions = fixed(ab, B, A, rhs, shared, ids[active], floor[active])
            now = x[ids]
            violate = ~active & (now < floor - 1e-10)
            release = reactions < -1e-8
            if not (violate.any() or release.any()):
                self.active = active
                return x, s
            if previous is None:
                updated = active | violate
                updated[active] = ~release
                active = updated
            elif violate.any():
                t = np.divide(previous-floor, previous-now, where=violate, out=np.full(len(ids), np.inf))
                hit = int(np.argmin(t))
                previous += max(0., t[hit]) * (now-previous)
                previous[hit] = floor[hit]
                active[hit] = True
            else:
                previous = now
                active[np.flatnonzero(active)[np.argmin(reactions)]] = False
        raise RuntimeError("Unable to resolve the joint limits")

