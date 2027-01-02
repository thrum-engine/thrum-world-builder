"""The smoothest change of a skin that does what a few places of it ask. onto_cast.py and onto_side.py solve a head with it.

What lies between the places that ask goes along as a bent sheet would, so a face that was sculpted well keeps its form. Each solution is the whole way from the sculpt: there is no going on from the last
one, and nothing adds up.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

FIRM = 250.0  # how much more what is asked counts than smoothness
KEPT = 0.02  # how strongly everything that nobody asks anything of stays as it was


def bending(x: np.ndarray, T: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """How much a height bends at each point (1/mm), and the surface round each point, mm2. x in mm."""
    n = len(x)
    e = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    size = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) + 1e-6
    area = np.zeros(n)
    np.add.at(area, T.ravel(), np.repeat(np.linalg.norm(np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]), axis=1) / 6, 3))
    A = sp.coo_matrix((np.r_[1 / size, 1 / size], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    near = np.bincount(e.ravel(), np.repeat(size**2, 2), n) / np.maximum(np.bincount(e.ravel(), minlength=n), 1)
    bend = sp.diags(4 / np.maximum(near, 1e-6)) @ (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A - sp.identity(n))
    return bend, np.maximum(area, 1e-2)


def smoothest(x: np.ndarray, T: np.ndarray, asked: list[tuple], still: np.ndarray, wide: float, ways: int = 1) -> np.ndarray:
    """How many mm each point goes each of its `ways` ways. x: points in mm, T: triangles. asked: rows of (points, what a millimetre of each does there, how much it should come to, how surely); with several
    ways the second has one number for each of them. still: what has to stay, and how firmly. wide: mm over which a change spreads."""
    bend, area = bending(x, T)
    n = len(x)
    one = (wide**4 * (bend.T @ sp.diags(area) @ bend) + sp.diags(area * (KEPT + still))) / area.mean()
    S = sp.block_diag([one] * ways) if ways > 1 else one
    i, j, v, r = [], [], [], 0
    for p, does, *_ in asked:
        does = np.asarray(does, float).reshape(*p.shape, ways)
        for k in range(ways):
            i.append(np.repeat(r + np.arange(len(p)), p.shape[1]))
            j.append((p + k * n).ravel())
            v.append(does[..., k].ravel())
        r += len(p)
    if not r:
        return np.zeros((n, ways)) if ways > 1 else np.zeros(n)
    J = sp.csr_matrix((np.concatenate(v), (np.concatenate(i), np.concatenate(j))), (r, ways * n))
    b, w = (np.concatenate([q[k] for q in asked]) for k in (2, 3))
    w = w * FIRM
    k = w
    for loose in (8.0, 4.0, 2.0, 1.0):  # mm: what stays so far off although all is done for it was not the same place
        h = splu((J.T @ sp.diags(k) @ J + S).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(J.T @ (k * b))
        k = w / (1 + ((b - J @ h) / loose) ** 2)
    return h.reshape(ways, n).T if ways > 1 else h
