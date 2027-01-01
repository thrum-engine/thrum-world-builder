"""The clefts between the toes: tight clean folds instead of valleys that the rows of the mesh cross at random.

Between two toes the fitted skin is a shallow valley, above and below, and its points lie wherever the rows happen to run: one on this wall, the next on that one. The lighter mesh
that is animated then bridges the valley with triangles that stand up like teeth. Here a chain of the mesh's own edges is laid along the bottom of each valley, from where it begins on the
back of the foot over the notch between the tips to where it ends on the sole, on a smooth curve and deeper, as deep as two toes that touch let one see. The walls on either side are
then drawn smooth from the toe down to it, each for itself. Nothing is set per person.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import splev, splprep
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, uniform_filter1d
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..sparse_multires import catmull_clark_operator, compute_vertex_normals, quads_to_triangles_adaptive
from .ears import _raster, _unit, ramp
from .model import Skin
from .nails import _edges, _share, _toes

MM = 1000.0
RHO = 0.25  # mm, the fineness at which valleys are looked for
FADES = 0.7  # mm: where a valley is less deep than this it ends
WEB = 2.2  # mm of the foot that are left between the fold above and the one below
DEEPER = 3.5  # mm at most by which a valley is made deeper
BACK = 5.0  # mm by which the notch between two tips goes back
GAP = 0.25  # mm: so far apart is skin that lies on skin
PARTS = ("left_hand", "right_hand", "left_foot", "right_foot")
EDGE = 0.8  # mm: so far from the bottom of a fold its walls have their own normals
ROUND = 3.5  # mm from the bottom of a fold to where the lighter mesh is shaded as the wall lies
SHARP = 50.0  # degrees from one triangle of the fine skin to the next, more than skin bends there
FILM = 3.5  # mm: thinner than this the skin between two toes is not theirs
WALL = 6.5  # mm to either side that are drawn anew


def _heights(X: np.ndarray, T: np.ndarray, up: float, lo: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The skin's height (mm) seen from above (`up` 1) or from below (-1), over across and along. nan where there is none."""
    q = np.stack([(X[:, 0] - lo[0]) / RHO - 0.5, (X[:, 1] - lo[1]) / RHO - 0.5], 1)
    _, _, z = _raster(q, X[:, 2] * up, T, size, np.ones(len(T), bool))
    z = z.reshape(size[1], size[0])
    return np.where(np.isfinite(z), z * up, np.nan)


def _track(cost: np.ndarray, stiff: float, reach: int = 3) -> np.ndarray:
    """One column for each row, so that the sum of costs is least and the column changes little from row to row."""
    n, m = cost.shape
    best, came = cost[0].copy(), np.zeros((n, m), int)
    steps = np.arange(-reach, reach + 1)
    for r in range(1, n):
        near = np.full((len(steps), m), np.inf)
        for i, s in enumerate(steps):
            near[i, max(0, s) : m + min(0, s)] = best[max(0, -s) : m - max(0, s)] + stiff * s * s
        k = near.argmin(0)
        came[r], best = np.arange(m) - steps[k], near[k, np.arange(m)] + cost[r]
    out = np.zeros(n, int)
    out[-1] = best.argmin()
    for r in range(n - 1, 0, -1):
        out[r - 1] = came[r, out[r]]
    return out


def _valley(h: np.ndarray, up: float, start: int) -> tuple[np.ndarray, np.ndarray]:
    """From the notch backward, row by row: the column of the valley that begins at column `start`, and how much lower it lies than what rises within a toe's width on either side."""
    n, m = h.shape
    z = np.where(np.isfinite(h), h * up, np.nanmin(h * up) - 5)
    even = gaussian_filter(z, (3, 1.5))
    low = even - uniform_filter1d(even, int(9 / RHO), axis=1)  # below the middle of what is round it
    # Only the valley that begins at the notch: no way over a toe into the next one.
    hollow = low < -0.15
    hollow[0, max(0, start - 4) : start + 5] = True
    which = label(hollow)[0]
    cost = np.clip(low, -4, 4) + 50 * (which != which[0, start])
    cost[0] = np.where(np.arange(m) == start, 0, 1e3)
    v, w = _track(cost, 0.25, 1), int(8 / RHO)
    beside = [min(z[r, max(0, c - w) : c + 1].max(), z[r, c : c + w + 1].max()) for r, c in enumerate(v)]
    return v, np.array(beside) - z[np.arange(n), v]


def _spline(p: np.ndarray, smooth: float) -> tuple:
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return splprep(p.T, u=d, s=len(p) * smooth**2, k=3)[0], d[-1]


def _curves(X: np.ndarray, T: np.ndarray, tips: np.ndarray, log=print) -> list[dict]:
    """For each pair of neighbouring toes the bottom of their valley: from its end on the back of the foot, over the notch, to its end on the sole. X: across, along (toward the tips), up."""
    lo, hi = X[:, :2].min(0) - 1, X[:, :2].max(0) + 1
    size = tuple(np.ceil((hi - lo) / RHO).astype(int))
    row = lambda y: int(np.clip(round((y - lo[1]) / RHO), 0, size[1] - 1))
    col = lambda x: int(np.clip(round((x - lo[0]) / RHO), 0, size[0] - 1))
    sides = {up: cv2.GaussianBlur(np.where(np.isfinite(h := _heights(X, T, up, lo, size)), h, -999 * up).astype(np.float32), (0, 0), 0.01) for up in (1.0, -1.0)}
    sides = {up: np.where(np.abs(h) > 500, np.nan, h) for up, h in sides.items()}
    order = np.argsort(tips[:, 0])
    tips, out = tips[order], []
    end = max(0, row(tips[:, 1].max() - 52))
    for i in range(len(tips) - 1):
        found, (a, b) = {}, sorted((col(tips[i][0]), col(tips[i + 1][0])))
        for up, h in sides.items():
            r = min(row(tips[i][1]), row(tips[i + 1][1]))
            while r > end + 8 and not np.isfinite(h[r, a : b + 1]).all():  # there the two toes begin to hang together
                r -= 1
            z = h[end : r + 1][::-1]
            v, deep = _valley(z, up, a + int(np.argmin(gaussian_filter1d(z[0, a : b + 1] * up, 2))))
            good = np.r_[gaussian_filter1d(deep, 4, mode="nearest") > FADES, False]
            first = int(np.argmax(good[: int(5 / RHO)]))
            k = np.arange(first, first + int(np.argmin(good[first:])))
            found[up] = dict(p=np.stack([lo[0] + (v[k] + 0.5) * RHO, lo[1] + (r - k + 0.5) * RHO, z[k, v[k]]], 1), deep=deep[k])
        up, down = found[1.0], found[-1.0]
        if min(len(up["p"]), len(down["p"])) < 16:
            log(f"[clefts] no valley between toe {i + 1} and {i + 2}")
            continue
        out.append(dict(toes=(i, i + 1), up=up["p"], down=down["p"]))
    return out


def _deepen(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """The curve as it is, and as it shall be, from the back of the foot over the notch to the sole."""
    a, b = (np.stack([gaussian_filter1d(p[:, k], 7, mode="nearest") for k in range(3)], 1) for p in (c["up"], c["down"]))
    n = min(len(a), len(b))
    thick = gaussian_filter1d(np.r_[a[:n, 2] - b[:n, 2]], 6, mode="nearest")

    # The notch goes back, at least to where the skin between the toes is no mere film.
    film = int(np.argmax(thick > FILM)) * RHO if (thick > FILM).any() else 0.4 * n * RHO

    def moved(p, sign):
        far = np.arange(len(p)) * RHO
        long = far[-1]
        back = max(min(BACK, 0.2 * long) * ramp(0, 6.0, thick[0]), min(film + 1.5, 0.5 * long) if film else 0)
        at = far + back * (1 - ramp(0, min(3 * back + 1, 0.95 * long), far))
        q = np.stack([np.interp(at, far, p[:, k]) for k in range(3)], 1)
        fade = ramp(0, min(9.0, 0.6 * long), long - at)  # 0 where the valley begins, 1 from nine millimetres on
        q[:, 2] -= sign * np.clip(0.5 * (np.interp(at, np.arange(n) * RHO, thick) - WEB), 0, DEEPER) * fade
        return q

    # Both ends of the notch are joined by a half round.
    def joined(a, b):
        m, r = 0.5 * (a[0] + b[0]), 0.5 * (a[0] - b[0])
        t = np.linspace(0, np.pi, 14)[1:-1]
        bow = m + np.cos(t)[:, None] * r + np.sin(t)[:, None] * np.array([0, 0.5 * np.linalg.norm(r), 0])
        return np.concatenate([a[::-1], bow, b])

    return joined(a, b), joined(moved(a, 1), moved(b, -1))


def clefts(skin: Skin, fine, x: np.ndarray, *, still: np.ndarray | None = None, log=print) -> tuple[np.ndarray, np.ndarray]:
    """The fine resting points (m) with tight clean folds between the toes of both feet, and which points lie at the bottom of the folds. `still`: 1 where the skin must stay.
    Only toes move."""
    out, light = x.copy(), catmull_clark_operator(len(skin.index), skin.quads)[1]
    n1 = int(light.max()) + 1
    child = fine.quads.reshape(len(light), 4, 4)  # four fine quads for each light one: corner, edge, middle, edge
    still, bottom = np.zeros(len(x)) if still is None else still, []
    for side, sign in (("left", 1), ("right", -1)):
        foot = np.flatnonzero(_share(skin, fine, [f"{side}_foot", f"{side}_toe_base"]) > 0.5)
        local = np.full(len(x), -1)
        local[foot] = np.arange(len(foot))
        T, Q, L = local[fine.tris], local[fine.quads], local[light]
        T, Q, whole = T[(T >= 0).all(1)], Q[(Q >= 0).all(1)], (L >= 0).all(1)
        L, C = L[whole], local[child[whole]]
        p = x[foot] * MM
        way, _, far = _toes(p, T, sign)
        across = np.cross([0, 1.0, 0], way)
        F = np.stack([across, way, [0, 1.0, 0]])  # across, along, up
        X = p @ F.T
        tips = X[np.flatnonzero(far == 0)]
        curves = _curves(X, T, tips, log)
        # The light mesh's edges and the diagonals of its quads, each with the fine point in its middle.
        ways = np.concatenate([np.stack([L[:, k], C[:, k, 1], L[:, (k + 1) % 4]], 1) for k in range(4)] + [np.stack([L[:, k], C[:, k, 2], L[:, k + 2]], 1) for k in (0, 1)])
        dear = np.r_[np.ones(4 * len(L)), np.full(2 * len(L), 1.6)]
        if not curves:
            continue
        for _ in range(8):
            Y, crossed = _fold(X, Q, L, ways, dear, curves, np.maximum(still[foot], 0))
            if not crossed.any():
                break
            dear[crossed] *= 6  # the mesh would be cut the other way there: go round by the edges
        out[foot] = (Y @ F) / MM
        bottom += [foot[c["chain"]] for c in curves]
        moved = np.linalg.norm(Y - X, axis=1)
        log(f"[clefts] {side}: {len(curves)} folds between the toes, {sum(len(c['chain']) // 2 + 1 for c in curves)} points of the light mesh along them; moved the skin {moved.max():.1f} mm at most")
    return out, np.concatenate(bottom) if bottom else np.zeros(0, int)


def _fold(X: np.ndarray, Q: np.ndarray, L: np.ndarray, ways: np.ndarray, dear: np.ndarray, curves: list[dict], still: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points with every chain laid down and the walls drawn to it, and which of the `ways` a chain takes along a diagonal that the light mesh is not cut along."""
    Y, fixed, taken = X.copy(), np.zeros(len(X), bool), np.zeros(len(ways), bool)
    index = {(min(a, b), max(a, b)): i for i, (a, _, b) in enumerate(ways)}
    for c in curves:
        was, shall = _deepen(c)
        tck, total = _spline(shall, 0.35)
        s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(was, axis=0), axis=1))]
        d = np.linalg.norm(X[:, None] - was[None, ::2], axis=2) if len(X) * len(was) < 6e7 else None
        near, at = d.min(1), s0[::2][d.argmin(1)]
        m = near[ways[:, [0, 2]]].max(1) < 9
        W, more = ways[m], dear[m]
        long = np.linalg.norm(X[W[:, 0]] - X[W[:, 2]], axis=1)
        cost = long * (0.2 + 0.5 * (near[W[:, 0]] ** 2 + near[W[:, 2]] ** 2)) * more
        G = sparse.coo_matrix((cost, (W[:, 0], W[:, 2])), (len(X), len(X))).tocsr()
        corner = np.zeros(len(X), bool)
        corner[L] = True
        pick = lambda q: int(np.flatnonzero(corner)[np.argmin(np.linalg.norm(X[corner] - q, axis=1))])
        notch = int(np.argmax(was[:, 1]))
        stops = [pick(was[0]), pick(was[notch]), pick(was[-1])]
        path = [stops[0]]
        for a, b in zip(stops, stops[1:]):
            _, before = dijkstra(G, directed=False, indices=a, return_predecessors=True)
            leg = [b]
            while leg[-1] != a:
                leg.append(int(before[leg[-1]]))
            path += leg[::-1][1:]
        path = np.array(path)
        used = np.array([index[min(a, b), max(a, b)] for a, b in zip(path, path[1:])])
        taken[used], mids = True, ways[used, 1]
        # In order along the curve: half by where each point lay, half by how long the way from one to the next is.
        place, step = np.maximum.accumulate(at[path]) / s0[-1], np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[path], axis=0), axis=1))]
        place = 0.5 * place + 0.5 * step / step[-1]
        place = (place - place[0]) / (place[-1] - place[0])
        both = np.empty(len(path) + len(mids), int)
        both[::2], both[1::2] = path, mids
        u = np.empty(len(both))
        u[::2] = place
        u[1::2] = 0.5 * (place[1:] + place[:-1])
        bottom = np.stack(splev(u * total, tck), 1)
        Y[both] = bottom
        fixed[both[2:-2]] = True  # the first and the last one find their place by themselves
        c["chain"] = both
    Y = _walls(X, Y, Q, fixed, still)
    cut = quads_to_triangles_adaptive(Y / MM, L)
    have = {(min(a, b), max(a, b)) for t in (cut[:, [0, 1]], cut[:, [1, 2]], cut[:, [2, 0]]) for a, b in t.tolist()}
    return Y, taken & np.array([(min(a, b), max(a, b)) not in have for a, _, b in ways.tolist()])


def _walls(X: np.ndarray, Y: np.ndarray, Q: np.ndarray, chain: np.ndarray, still: np.ndarray) -> np.ndarray:
    """The skin to either side of the chains drawn smooth from where it stays to where the chain lies. The surface may bend sharply at a chain and nowhere else."""
    E, n = _edges(Q), len(X)
    long = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    G = sparse.csr_matrix((np.r_[long, long], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n))
    far = dijkstra(G, indices=np.flatnonzero(chain), min_only=True)
    hold = ramp(1.8, WALL, far) ** 2 * 4 + (far > WALL + 1) * 1e4 + still**3 * 1e3
    use = np.flatnonzero(far < WALL + 6)
    local = np.full(n, -1)
    local[use] = np.arange(len(use))
    A = sparse.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n))
    lap = (sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A - sparse.eye(n)).tocsr()
    rows = np.flatnonzero((far < WALL + 1) & ~chain)
    B = lap[rows][:, use] * 2.0
    w = np.where(chain[use], 1e6, hold[use])
    # What the smoothing would change even far from a fold stays: only what is new is drawn smooth there.
    want = np.where(chain[use, None], Y[use], X[use])
    H = (B.T @ B + sparse.diags(w)).tocsc()
    out = X.copy()
    out[use] = splu(H).solve(w[:, None] * want)
    return out


def evened(skin: Skin, fine, x: np.ndarray, still: np.ndarray, folds: np.ndarray, log=print) -> np.ndarray:
    """The fine resting points (m) with every place of hands and feet that crosses itself, or bends more sharply than skin does, drawn anew from what lies round it. Such places come
    from fingers that touched in the pictures. still: the points that stay, nails with what lies round them; folds: the bottoms of the folds between the toes, which stay too."""
    out, stays, bottom = x.copy(), cKDTree(x[np.unique(np.r_[still, folds])] * MM), cKDTree(x[folds] * MM)
    for part in PARTS:
        ids, T, near, lap, border = _limb(skin, fine, part)
        X = out[ids] * MM
        may, was = stays.query(X, distance_upper_bound=3)[0] > 1.5, X.copy()
        found, look = [], T
        for i in range(5):
            bad = np.zeros(len(ids), bool)
            if len(look):
                bad[_sharp(X, look, SHARP if i == 0 else SHARP + 20)] = True  # what the first round leaves is as tight as the skin between two fingers is
            bad &= may
            found.append(int(bad.sum()))
            if not bad.any():
                break
            for _ in range(3 + 2 * i):  # and some rows round it, more each time
                bad = (near @ bad > 0) & may & ~border
            _drawn(X, bad, near, lap)
            look = T[cKDTree(X[bad]).query(X[T].mean(1), distance_upper_bound=5)[0] < 5]
        X = _apart(X, T, lap, may & ~border)
        # A nail's own grooves are steep and stay so. Only where the skin cuts through itself there, hardly more than a triangle or two, is it drawn anew as well.
        loose, look = ~border & (bottom.query(X, distance_upper_bound=1)[0] > 0.01), T
        for i in range(6):
            bad = np.zeros(len(ids), bool)
            if len(look):
                bad[_sharp(X, look, 180)] = True
            bad &= loose
            if not bad.any():
                break
            for _ in range(i // 2 + 1):
                bad = (near @ bad > 0) & loose
            _drawn(X, bad, near, lap)
            look = T[cKDTree(X[bad]).query(X[T].mean(1), distance_upper_bound=5)[0] < 5]
        out[ids] = X / MM
        if found[0]:
            log(f"[clefts] {part}: {found[0]} points where the skin crossed itself or bent sharply ({found[-1]} in the end), moved {np.linalg.norm(X - was, axis=1).max():.1f} mm at most")
    return out


def _drawn(X: np.ndarray, new: np.ndarray, near, lap) -> None:
    """Put the points `new` of X where a surface lies that goes on from what is round them as evenly as it can."""
    B = lap[np.flatnonzero(near @ new + new > 0)].tocsc()
    u, v = np.flatnonzero(new), np.flatnonzero(~new)
    X[u] = splu((B[:, u].T @ B[:, u] + 1e-9 * sparse.eye(len(u))).tocsc()).solve(-(B[:, u].T @ (B[:, v] @ X[v])))


def apart(skin: Skin, fine, x: np.ndarray, still: np.ndarray) -> np.ndarray:
    """The fine resting points (m) with skin that lies on skin, between two fingers, held a little apart, so that it stays apart when either side gets its creases."""
    out, stays = x.copy(), cKDTree(x[still] * MM)
    for part in PARTS:
        ids, T, _, lap, border = _limb(skin, fine, part)
        X = x[ids] * MM
        new = _apart(X, T, lap, (stays.query(X, distance_upper_bound=3)[0] > 1.5) & ~border)
        moved = (new != X).any(1)
        out[ids[moved]] = new[moved] / MM
    return out


def _limb(skin: Skin, fine, part: str) -> tuple:
    """One hand or foot by itself: its points, its triangles in those points' own numbers, who is whose neighbour, how far each point lies from the middle of its neighbours (as a matrix),
    and the points at its end, which know only half of what lies round them."""
    side, kind = part.split("_")
    ids = np.flatnonzero(_share(skin, fine, [n for n in skin.joint if n.startswith(part) or (kind == "foot" and n == f"{side}_toe_base")]) > 0.5)
    local = np.full(int(fine.quads.max()) + 1, -1)
    local[ids] = np.arange(len(ids))
    T, Q = local[fine.tris], local[fine.quads]
    T, E = T[(T >= 0).all(1)], _edges(Q[(Q >= 0).all(1)])
    near = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (len(ids), len(ids))).tocsr()
    lap = (sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near - sparse.eye(len(ids))).tocsr()
    border = np.zeros(len(ids), bool)
    border[np.setdiff1d(np.arange(len(ids)), np.unique(T))] = True
    return ids, T, near, lap, border


def _apart(X: np.ndarray, T: np.ndarray, lap, may: np.ndarray) -> np.ndarray:
    """The points (mm) moved so that skin facing skin is GAP apart. What lies round them comes along evenly."""
    X = X.copy()
    for _ in range(4):
        n = compute_vertex_normals(X, T)
        a, b = cKDTree(X).query_pairs(2 * GAP + 0.3, output_type="ndarray").T
        a, b = np.r_[a, b], np.r_[b, a]
        k = may[a] & ((n[a] * n[b]).sum(1) < -0.3)
        a, b = a[k], b[k]
        way = X[b] - X[a]
        ahead = (way * n[a]).sum(1)
        k = (ahead < GAP) & (ahead > -GAP / 2) & (np.linalg.norm(way - ahead[:, None] * n[a], axis=1) < 0.35)
        if not k.any():
            break
        short = np.zeros(len(X))
        np.maximum.at(short, a[k], GAP - ahead[k])
        hit = np.flatnonzero(short > 0.02 * GAP)
        if not len(hit):
            break
        use = np.flatnonzero((cKDTree(X[hit]).query(X, distance_upper_bound=4)[0] < 4) & may)
        w = np.where(short[use] > 0, 1.0, 1e-3)
        B = lap[:, use].tocsc()
        X[use] += splu((B.T @ B * 4 + sparse.diags(w)).tocsc()).solve(w[:, None] * (-0.55 * short[use, None] * n[use]))
    return X


def _sharp(X: np.ndarray, T: np.ndarray, most: float) -> np.ndarray:
    """The points (mm) of triangles that cut through others, and of edges at which the surface bends by more than `most` degrees."""
    n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    E, k = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), np.tile(np.arange(len(T)), 3)
    o = np.lexsort((E[:, 1], E[:, 0]))
    E, k = E[o], k[o]
    same = np.flatnonzero((E[1:] == E[:-1]).all(1))
    bent = E[same][(n[k[same]] * n[k[same + 1]]).sum(1) < np.cos(np.radians(most))]
    # Pairs of triangles that have no corner in common, one of them pierced by an edge of the other.
    p = X[T]
    c = p.mean(1)
    r = np.linalg.norm(p - c[:, None], axis=2).max(1)
    a, b = cKDTree(c).query_pairs(2 * float(np.percentile(r, 99.5)), output_type="ndarray").T
    k = (np.linalg.norm(c[a] - c[b], axis=1) < r[a] + r[b]) & ~(T[a][:, :, None] == T[b][:, None]).any((1, 2))
    a, b = np.r_[a[k], b[k]], np.r_[b[k], a[k]]
    k = ((p[a].min(1) <= p[b].max(1)) & (p[b].min(1) <= p[a].max(1))).all(1)
    a, b = a[k], b[k]
    v, e, f = p[b, 0], p[b, 1] - p[b, 0], p[b, 2] - p[b, 0]
    m, hit = np.cross(e, f), np.zeros(len(a), bool)
    size = np.maximum((m * m).sum(1), 1e-30)
    for i in range(3):
        o, d = p[a, i], p[a, (i + 1) % 3] - p[a, i]
        den = (m * d).sum(1)
        s = (m * (v - o)).sum(1) / np.where(np.abs(den) < 1e-18, 1e-18, den)
        q = o + s[:, None] * d - v
        g, h = (np.cross(q, f) * m).sum(1) / size, (np.cross(e, q) * m).sum(1) / size
        hit |= (s > 0) & (s < 1) & (g > 0) & (h > 0) & (g + h < 1)
    return np.unique(np.r_[bent.ravel(), T[a[hit]].ravel(), T[b[hit]].ravel()])


def soft_folds(fine, x: np.ndarray, folds: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The normals `n` of the first points of the fine skin `x` (m), the lighter mesh that is animated, turning evenly from the bottom of each fold to its walls.

    A point of the bottom has one normal for both walls, halfway between them. The next points lie now nearer to it and now farther off, so that what a renderer draws between
    them stood along the fold like teeth. A change that goes evenly with the distance from the bottom looks the same whatever the triangles are. The normal map, which is measured
    against these normals, gives the walls their true ones (`two_walls`)."""
    line, up = bottoms_of(x, folds)
    d, i = cKDTree(line).query(x[: len(n)] * MM, distance_upper_bound=ROUND)
    k = np.flatnonzero(np.isfinite(d))
    s = (d[k] / ROUND)[:, None]
    out = n.copy()
    out[k] = _unit((1 - s) * up[i[k]] + s * n[k])
    return out


def bottoms_of(x: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Places close together (mm) all along the bottoms of the folds, and which way each fold opens there."""
    A, B = x[folds[:-1]] * MM, x[folds[1:]] * MM
    along = np.linalg.norm(B - A, axis=1) < 8  # not from the end of one fold to the beginning of the next
    t = np.linspace(0, 1, 9)[None, :, None]
    line = (A[along][:, None] * (1 - t) + B[along][:, None] * t).reshape(-1, 3)
    way = np.repeat(_unit((B - A)[along]), 9, 0)
    # The two walls look at each other, so where a fold opens is read from where its skin lies, not from how it faces.
    near = x[cKDTree(line).query(x * MM, distance_upper_bound=5)[0] < 5] * MM
    up = np.stack([(near[k].mean(0) - p) if len(k) else [0, 0, 0] for p, k in zip(line, cKDTree(near).query_ball_point(line, 4.0))])
    up = np.stack([up[k].mean(0) for k in cKDTree(line).query_ball_point(line, 3.0)])
    return line, _unit(up - (up * way).sum(1, keepdims=True) * way)


def far_from_ends(line: np.ndarray) -> np.ndarray:
    """For each of the places that `bottoms_of` gives, how many mm of its fold lie between it and the nearer end."""
    step = np.linalg.norm(np.diff(line, axis=0), axis=1)
    first = np.r_[0, np.flatnonzero(step > 4) + 1, len(line)]
    out = np.zeros(len(line))
    for a, b in zip(first, first[1:]):
        s = np.r_[0, np.cumsum(step[a : b - 1])]
        out[a:b] = np.minimum(s, s[-1] - s)
    return out


def two_walls(fine, x: np.ndarray, folds: np.ndarray, sheet: tuple, n: np.ndarray) -> np.ndarray:
    """The normals `n` of the texels of `sheet` (`atlas(fine.quads, ...)`) with each wall of a fold keeping its own up to the very bottom. Averaged over both walls, as everywhere else,
    they would point out of the fold there, and the walls would shine in small teeth. folds: from `clefts`, in order along each fold."""
    _, q, w = sheet
    Q, bottom = fine.quads, np.zeros(len(x), bool)
    bottom[folds] = True
    mine = np.flatnonzero(bottom[Q].any(1))
    slot = np.full(len(Q), -1)
    slot[mine] = np.arange(len(mine))
    along = {(min(a, b), max(a, b)) for a, b in zip(folds.tolist(), folds[1:].tolist())}
    split = np.array([0 if (min(a, c), max(a, c)) in along else 1 if (min(b, d), max(b, d)) in along else 2 for a, b, c, d in Q[mine].tolist()])
    # Each quad in halves. A quad the fold does not cross counts as two halves of one side.
    halves = {0: ((0, 1, 2), (0, 2, 3)), 1: ((0, 1, 3), (1, 2, 3)), 2: ((0, 1, 2), (0, 2, 3))}
    faces = [tuple(Q[mine[i]][list(h)].tolist()) for i in range(len(mine)) for h in halves[split[i]]]
    P = x[np.array(faces)] * MM
    flat = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    around: dict[int, list[int]] = {}
    for i, f in enumerate(faces):
        for v in f:
            if bottom[v]:
                around.setdefault(v, []).append(i)
    own = {}
    for v, near in around.items():  # the faces round a point of the bottom hang together where they share an edge the fold does not follow
        side, left = {}, set(near)
        while left:
            heap = [left.pop()]
            part = list(heap)
            while heap:
                a = heap.pop()
                more = [b for b in left if any(r != v and r in faces[a] and (min(r, v), max(r, v)) not in along for r in faces[b])]
                left -= set(more)
                heap += more
                part += more
            m = flat[part].sum(0)
            side.update({i: m / max(np.linalg.norm(m), 1e-12) for i in part})
        own[v] = side
    t = np.flatnonzero(slot[q] >= 0)
    k, W = slot[q[t]], w[t]
    u, v = W[:, 1] + W[:, 2], W[:, 2] + W[:, 3]
    second = np.where(split[k] == 1, u + v > 1, v > u)
    # How much each corner of its half counts for a texel.
    B = np.zeros((len(t), 3))
    a, b = split[k] != 1, second
    for m, c in ((a & ~b, (1 - u, u - v, v)), (a & b, (1 - v, u, v - u)), (~a & ~b, (1 - u - v, u, v)), (~a & b, (1 - v, u + v - 1, 1 - u))):
        B[m] = np.stack(c, 1)[m]
    face = 2 * k + second
    corner = np.array(faces)[face]
    smooth = compute_vertex_normals(x, fine.tris)
    table = {(i, v): m for v, side in own.items() for i, m in side.items()}
    N = smooth[corner]
    for j in range(3):
        on = np.flatnonzero(bottom[corner[:, j]])
        N[on, j] = [table[f, v] for f, v in zip(face[on].tolist(), corner[on, j].tolist())]
    out = n.copy()
    out[t] = _unit(np.einsum("nk,nkc->nc", B, N))
    # Right at the bottom one wall's normal turns into the other's, over a little more than a texel, or the texels would show as steps.
    line, up = bottoms_of(x, folds)
    at = np.einsum("nk,nkc->nc", w[t], x[Q[q[t]]]) * MM
    d, i = cKDTree(line).query(at)
    s = ramp(0, EDGE, d)[:, None]
    out[t] = _unit((1 - s) * up[i] + s * out[t])
    return out
