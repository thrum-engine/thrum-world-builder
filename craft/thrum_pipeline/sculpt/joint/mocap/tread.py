"""The contact geometry the browser actually tests.

The decimated fitting mesh gives the area and velocity of heel, ball and toe.
For the limit of bare-foot compression use the exact positions and skin weights
from the full export. See web/lab/motion/tread.js.
"""
from __future__ import annotations

import numpy as np
import torch

from .solve import D


def samples(pivot, at, vertices, joints, weights) -> dict:
    """One lowest vertex per 12 mm cell of each foot, before decimation."""
    out = {}
    for side in ("Left", "Right"):
        foot, toe = at[side+"Foot"], at[side+"ToeBase"]
        ankle = pivot[foot]
        x, y, z = np.asarray(vertices, dtype=np.float64).T
        mine = ((x > 0) == (ankle[0] > 0)) & (y < ankle[1])
        if not mine.any():
            raise ValueError(f"No {side} sole below ankle")
        low = y[mine].min()
        cell = {}
        for v in np.flatnonzero(mine & (y <= low + .022)):
            # JavaScript Math.round resolves ties toward +infinity.
            key = int(np.floor(x[v]/.012+.5)), int(np.floor(z[v]/.012+.5))
            if key not in cell or y[v] < y[cell[key]]:
                cell[key] = v
        v = list(cell.values())
        a, b = [np.where(joints[v] == j, weights[v], 0.).sum(axis=1) for j in (foot, toe)]
        mix = np.divide(b, a+b, out=np.zeros_like(b, dtype=float), where=a+b>0)
        out["tread"+side] = np.column_stack((vertices[v], mix))
    return out


def anchored_floor(clearance: np.ndarray, load: np.ndarray, stiffness: float, loop: bool) -> np.ndarray:
    """Minimum change of the vertical track consistent with the skin floor.

    Use a banded temporal quadratic with a lower obstacle per frame. Active
    rows are eliminated exactly. Retain the hard bound as contacts change.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    clearance = np.asarray(clearance, dtype=float)
    load = np.asarray(load, dtype=float)
    if clearance.ndim != 1 or load.shape != clearance.shape or not np.isfinite(clearance).all():
        raise ValueError("A finite floor obstacle and weight are required for every pose")
    if not (load > 0).all() or not np.isfinite(load).all() or not (np.isfinite(stiffness) and stiffness >= 0):
        raise ValueError("Invalid weight or stiffness for the floor solve")
    n = len(clearance)
    if n < 3:
        return np.maximum(clearance,0.)
    lap = diags([np.ones(n-1),-2*np.ones(n),np.ones(n-1)],[-1,0,1],shape=(n,n),format="lil")
    if loop:
        lap[0,n-1]=lap[n-1,0]=1.
    else:
        lap = lap[1:-1]
    lap = lap.tocsr()
    H = (diags(load) + stiffness * (lap.T @ lap)).tocsc()
    out = np.maximum(0.,clearance.copy())
    active = clearance > 0.
    # Bound-constrained quadratic. Move from each feasible point toward
    # the unconstrained optimum of the free variables.
    for _ in range(3*n + 1):
        free = ~active
        trial = out.copy()
        if free.any():
            trial[free] = spsolve(H[free][:,free], -(H[free][:,active] @ out[active]))
        cross = free & (trial < clearance-1.e-11)
        if cross.any():
            times = np.divide(out-clearance, out-trial, out=np.full(n,np.inf), where=cross)
            hit = np.argmin(times)
            out += times[hit]*(trial-out)
            out[hit] = clearance[hit]
            active[hit] = True
            continue
        out = trial
        force = H @ out
        bad = active & (force < -1.e-8)
        if not bad.any():
            return out
        active[np.argmin(np.where(bad,force,np.inf))] = False
    raise RuntimeError("Unable to resolve vertical ground reaction")


class Tread:
    """Full-resolution support geometry in the skeleton's rest coordinates."""
    def __init__(self, m, raw):
        self.sides = []
        for side in ("Left", "Right"):
            mark = torch.as_tensor(raw["tread" + side], dtype=D)
            j = torch.tensor([m.body.at[side+n] for n in ("Foot", "ToeBase")])
            w = torch.stack((1 - mark[:, 3], mark[:, 3]), 1)
            offset = mark[:, None, :3] - m.pivot[j]
            self.sides.append((j, w, offset))

    def bottom(self, p):
        """Lowest point in each weighted foot surface, per frame."""
        out = []
        for joints, weights, offsets in self.sides:
            y = torch.einsum("fkc,nkc->fnk", p["G"][:, joints, 1, :], offsets)
            height = ((y + p["P"][:, None, joints, 1]) * weights).sum(dim=-1)
            out.append(height.min(dim=1).values)
        return torch.stack(out, 1)

