"""What stands out from a chest, found from the sculpt alone: a breast, or the fat on a heavy man's. A flat chest has nothing there.

The bones cannot say it. Under a bra or a close top the skin runs straight from one breast to the other, well in front of the breastbone, so the
chest is measured against the smoothest wall that meets the skin around it, above, below and at the sides, and that nowhere stands in front of the
skin. That last part matters: left to itself the smoothest wall bends out with the slope of the breast above it, passes in front of the ribs below
the fold, and takes a fifth of the breast for chest."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .anatomy import Chart, Layers, ramp, smooth
from .subject import areas

LOW, HIGH, WIDE = 0.50, 0.90, 80.0  # where to look: from the lower ribs to below the collar bones, and this many degrees round from the front


def _bend(ch: Chart) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """How far each point lies off the middle of its neighbours; and the same squared, weighted for how close they stand."""
    x, (i, j), n = ch.sub.x, ch.top.edges.T, len(ch.sub.x)
    e = np.maximum(np.linalg.norm(x[i] - x[j], axis=1), 1e-3)
    both = lambda v: sparse.csr_matrix((np.r_[v, v], (np.r_[i, j], np.r_[j, i])), (n, n))
    A = both(1 / e)
    L = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A - sparse.identity(n)
    size = np.asarray(both(e).sum(1)).ravel() / np.asarray(both(np.ones(len(e))).sum(1)).ravel()
    C = sparse.diags((0.010 / size) ** 2) @ L
    return L.tocsr(), (C.T @ C).tocsr()


def mound(ch: Chart, lay: Layers) -> tuple[np.ndarray, np.ndarray]:
    """Metres of breast at each point, and the fat that would lie there without one."""
    x, d, t = ch.sub.x, lay.inward, ch.parts["torso"]
    R = np.flatnonzero((t.share > 0.5) & (t.s > LOW) & (t.s < HIGH) & (np.abs(t.a) < WIDE))
    O = np.setdiff1d(np.arange(len(x)), R)
    L, LL = _bend(ch)
    D = [sparse.diags(d[:, c]).tocsc()[:, R] for c in range(3)]
    A, b = sum(D[c].T @ LL @ D[c] for c in range(3)).tocsc(), -sum(D[c].T @ (LL @ x[:, c]) for c in range(3))
    high, free = np.zeros(len(x)), np.ones(len(R), bool)
    for _ in range(40):  # where the wall would come out in front of the skin it lies at the skin, for as long as it pushes against it
        depth = np.zeros(len(R))
        depth[free] = splu(A[free][:, free]).solve(b[free])
        now = np.where(free, depth > -1e-6, A @ depth - b < 0)
        if (now == free).all():
            break
        free = now
    high[R] = depth
    inner = splu(L[R][:, R].tocsc())

    def across(f: np.ndarray) -> np.ndarray:
        """This layer as it runs on under the mound from all around it."""
        out = f.copy()
        out[R] = inner.solve(-(L[R][:, O] @ f[O]))
        return out

    # Chest muscle is thicker than what lies around it, and that much of the mound is muscle.
    high = np.maximum(high - np.maximum(lay.muscle - across(lay.muscle), 0), 0)
    high = np.maximum(smooth(ch.top, high, 3), 0) * ramp(0.002, 0.008, high)
    high = high * ramp(0.0, 0.028, np.abs(x[:, 0] - ch.J["Spine2"][0]))  # over the breastbone the skin is tied down, and what bridges there is cloth and air
    fat = np.minimum(across(lay.fat), lay.fat)
    return high, fat + (lay.fat - fat) * ramp(0.010, 0.0, high)


def sizes(ch: Chart, breast: np.ndarray) -> list[float]:
    """How large the left one is and the right one, in cm³: its depth over the chest, summed up along the way it points."""
    out, area = [], areas(ch.sub.x, ch.top.tris) * breast
    for side in (1, -1):
        m = side * ch.sub.x[:, 0] > 0
        way = area[m] @ ch.n[m]
        out.append(round(1e6 * float(area[m] @ np.maximum(ch.n[m] @ way, 0)) / max(float(np.linalg.norm(way)), 1e-12), 1))
    return out
