"""Cut the panels: cover each outline with even triangles, notch the seams so both sides count the same, and write down
what the solver needs to know about threads, folds and long spans.

Two meshes come out of one cut. `Pieces` still lie apart, with a stitch for every pair of notches; `sewn` joins each pair
into one point, which is what is worn. Every triangle keeps the shape it had on the table in both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from .pattern import Cut, Panel, fabrics

TRI = np.dtype([("v", "<u4", 3), ("part", "<u4"), ("flat", "<f4", 4), ("soft", "<f4", 3), ("slack", "<f4")])
TAUT = np.dtype([("tri", TRI), ("held", "<f4", 4)])
FOLD = np.dtype([("v", "<u4", 4), ("k", "<f4", 4), ("soft", "<f4"), ("most", "<f4"), ("pad", "<f4", 2)])
LOOP = 0.6  # how round the tightest fold of a cloth is that lies loose, against the length over which it gives way under its own weight: the root of fold / weight
FAR = np.dtype([("a", "<u4"), ("b", "<u4"), ("most", "<f4"), ("pad", "<f4")])
STITCH = np.dtype([("a", "<u4"), ("b", "<u4"), ("gap", "<f4"), ("pad", "<f4")])


def inside(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Which points `p` lie inside the closed outline `q`."""
    a, b = q, np.roll(q, -1, 0)
    out = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        hit = (y0 > p[:, 1]) != (y1 > p[:, 1])
        if hit.any():
            out[hit] ^= p[hit, 0] < (x1 - x0) * (p[hit, 1] - y0) / (y1 - y0) + x0
    return out


def cover(rim: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangles over an outline given by its notches, which come first in the result and never move."""
    lo, hi = rim.min(0), rim.max(0)
    rows = np.arange(lo[1], hi[1] + h, h * np.sqrt(3) / 2)
    grid = np.concatenate([np.column_stack([np.arange(lo[0] - h, hi[0] + h, h) + (i % 2) * h / 2, np.full(len(np.arange(lo[0] - h, hi[0] + h, h)), y)]) for i, y in enumerate(rows)])
    dense = np.concatenate([a + (b - a) * t for a, b in zip(rim, np.roll(rim, -1, 0)) for t in (np.linspace(0, 1, 5)[:-1, None],)])
    space = np.minimum(h, np.linalg.norm(np.roll(rim, -1, 0) - rim, axis=1).max())
    grid = grid[inside(rim, grid)]
    grid = grid[cKDTree(dense).query(grid)[0] > 0.62 * space]
    p, n = np.vstack([rim, grid]), len(rim)
    for turn in range(9):
        t = Delaunay(p).simplices
        a, b, c = (p[t[:, k]] for k in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        t = np.where((area < 0)[:, None], t[:, [0, 2, 1]], t)[abs(area) > 1e-4 * h * h]
        t = t[inside(rim, p[t].mean(1))]
        if turn == 8:
            break
        e = np.unique(np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
        total, count = np.zeros_like(p), np.zeros(len(p))
        for i, j in (e.T, e.T[::-1]):
            np.add.at(total, i, p[j])
            np.add.at(count, i, 1)
        free = np.arange(len(p)) >= n
        p[free] += 0.8 * (total[free] / np.maximum(1, count[free])[:, None] - p[free])
    have = {tuple(e) for e in np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1).tolist()}
    lost = [i for i in range(n) if tuple(sorted((i, (i + 1) % n))) not in have]
    if lost:
        raise ValueError(f"{len(lost)} of {n} notches along the outline lost their edge; use a finer mesh")
    return p, t


@dataclass
class Pieces:
    cut: Cut
    uv: np.ndarray  # metres, on each point's own panel
    panel: np.ndarray  # which panel a point belongs to
    tris: np.ndarray
    part: np.ndarray  # which panel a triangle belongs to
    stitches: np.ndarray
    runs: dict[str, np.ndarray]  # the notches along each edge, in the edge's direction
    names: list[str] = field(default_factory=list)

    @property
    def joined(self) -> np.ndarray:
        """The number each point has once the seams are closed."""
        n = len(self.uv)
        s = self.stitches
        _, part = connected_components(coo_matrix((np.ones(len(s)), s.T), (n, n)), directed=False)
        first = np.unique(part, return_index=True)[1]
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return rank[part]


def lay_out(cut: Cut, h: float) -> Pieces:
    """`h`: how far apart points lie on the table, in millimetres."""
    count = {}
    for a, b in cut.seams:
        k = max(1, int(np.ceil(max(cut.edge(a).length, cut.edge(b).length) / h)))
        count[a] = count[b] = k
    uv, panel, tris, part, runs, start = [], [], [], [], {}, 0
    names = list(cut.panels)
    for i, p in enumerate(cut.panels.values()):
        rim, spans = [], []
        for e in p.edges:
            ref = f"{p.name}.{e.name}"
            k = count.get(ref) or max(1, int(np.ceil(e.length / h)))
            spans.append((ref, len(rim), k))
            rim.extend(e.evenly(k)[:-1])
        rim = np.array(rim)
        v, t = cover(rim, h)
        for ref, at, k in spans:
            runs[ref] = (at + np.arange(k + 1)) % len(rim) + start
        uv.append(v / 1000)
        panel.append(np.full(len(v), i))
        tris.append(t + start)
        part.append(np.full(len(t), i))
        start += len(v)
    stitches = np.concatenate([np.column_stack([runs[a], runs[b][::-1]]) for a, b in cut.seams])
    return Pieces(cut, np.vstack(uv), np.concatenate(panel), np.vstack(tris), np.concatenate(part), stitches, runs, names)


def _begins(panel: str, edges, refs) -> dict[str, float]:
    """Metres sewn before each edge, so that stitches run on where one edge meets the next. Counting starts where no such row comes in."""
    own = [f"{panel}.{e.name}" in refs for e in edges]
    first = next((i for i in range(len(edges)) if own[i] and not own[i - 1]), 0)
    turn = list(edges[first:]) + list(edges[:first])
    return dict(zip((e.name for e in turn), np.cumsum([0] + [e.length / 1000 for e in turn])))


def _span(p: Pieces, refs, reach: float) -> np.ndarray:
    """Points closer than `reach` metres to any of these edges, on the same panel."""
    out = np.zeros(len(p.uv), bool)
    for ref in refs:
        run = p.runs[ref]
        here = np.flatnonzero(p.panel == p.panel[run[0]])
        d, _ = cKDTree(p.uv[run]).query(p.uv[here])
        out[here[d < reach]] = True
    return out


STEP, LAG = 0.0022, 9.0  # the longest small step (LONGEST in outfit.js), and how far a strip may overshoot in one


def spacing(cut: Cut, count: int) -> float:
    """How far apart points must lie, in millimetres, for a garment to have about so many. So every body costs the same to dress."""
    area = 0.0
    for panel in cut.panels.values():
        x, y = np.concatenate([e.evenly(24)[:-1] for e in panel.edges]).T
        area += abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    return float(np.sqrt(area / (0.866 * count)))


def cloth(p: Pieces, sewn: bool) -> dict[str, np.ndarray]:
    """Tables for the solver, over the pieces as they lie or as they are sewn."""
    kinds = fabrics()
    stuff = [kinds[p.cut.panels[k].fabric] for k in p.names]
    of = lambda key: np.array([s[key] for s in stuff])
    name = p.joined if sewn else np.arange(len(p.uv))
    n = int(name.max()) + 1
    T, uv = p.tris, p.uv
    a, b, c = (uv[T[:, k]] for k in range(3))
    D = np.stack([b - a, c - a], 2)  # columns are the two sides
    det = np.linalg.det(D)
    inv = np.linalg.inv(D)
    area = det / 2
    # Cloth is doubled at a hem and along a seam: heavier, and much harder to fold.
    hem = np.zeros(len(uv), bool)
    for ref, wide in p.cut.hems.items():
        hem |= _span(p, [ref], wide / 1000 + 1e-4)
    seam = _span(p, [r for s in p.cut.seams for r in s], 0.0065)
    thick = 1 + 1.6 * hem[T].all(1) + 0.9 * seam[T].any(1)
    stiff = thick ** np.where(hem[T].all(1), 2.3, 1.6)  # a hem's layers are stitched to each other and cannot slide, so it bends as one thick sheet
    mass, bulk, heft = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(3):
        np.add.at(mass, name[T[:, k]], of("weight")[p.part] * area * thick / 3)
        np.add.at(bulk, name[T[:, k]], (of("weight") * of("calm"))[p.part] * area * thick / 3)
        np.add.at(heft, name[T[:, k]], area / 3)
    tri = np.zeros(len(T), TRI)
    tri["v"], tri["part"] = name[T], p.part
    # e and f are the sides; along u: e * inv[0,0] + f * inv[1,0], along v: e * inv[0,1] + f * inv[1,1]
    tri["flat"] = np.column_stack([inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 0], inv[:, 1, 1]])
    tri["soft"] = 1 / (np.column_stack([of("across")[p.part], of("along")[p.part], of("bias")[p.part]]) * area[:, None] * (0.5 + 0.5 * thick[:, None]))
    tri["slack"] = of("slack")[p.part]
    tight = of("tight")[p.part] > 0
    taut = np.zeros(int(tight.sum()), TAUT)
    taut["tri"] = tri[tight]
    # A tight strip answers a small step late, and flutters if its points are light for its pull. They are given as much more inertia as that
    # needs, and no more weight.
    if len(taut):
        t = taut["tri"]
        kb, kc = t["flat"][:, 0], t["flat"][:, 2]
        room = (np.column_stack([kb + kc, kb, kc]) ** 2 / bulk[t["v"]]).sum(1)
        short = np.ones(n)
        np.maximum.at(short, t["v"].reshape(-1), np.repeat(room / (t["soft"][:, 0] / STEP**2) / LAG, 3))
        bulk *= short
    out = {"tri": tri[~tight], "taut": taut, "light": (1 / bulk).astype("<f4"), "weigh": (mass / bulk).astype("<f4"), "heft": heft.astype("<f4"), "fold": folds(name[T], uv[T], area, of("fold")[p.part] * stiff, LOOP * np.cbrt(of("fold")[p.part] * stiff / (9.81 * of("weight")[p.part] * thick))), "far": spans(p, name, of("give"))}
    if not sewn:
        s = np.zeros(len(p.stitches), STITCH)
        s["a"], s["b"] = p.stitches.T
        out["stitch"] = s
    gap = np.zeros(n)
    np.maximum.at(gap, name, of("gap")[p.panel])
    # Where two fabrics meet, the point takes the thinner one's distance, so a band lies flat against the skin.
    least = np.full(n, 1.0)
    np.minimum.at(least, name, of("gap")[p.panel])
    out["gap"] = np.minimum(gap, least).astype("<f4")
    grip = np.zeros(n)
    np.maximum.at(grip, name, of("rub")[p.panel])
    out["grip"] = grip.astype("<f4")
    stick = np.zeros(n)
    np.maximum.at(stick, name, np.array([s.get("stick", s["rub"]) for s in stuff])[p.panel])
    out["stick"] = stick.astype("<f4")
    return out


def folds(T: np.ndarray, flat: np.ndarray, area: np.ndarray, stiff: np.ndarray, round_: np.ndarray) -> np.ndarray:
    """One row for each side shared by two triangles, with the weights of Bergou and others 2006 for a flat rest shape. `round_`: the smallest radius the cloth folds to, in metres."""
    side = np.concatenate([T[:, [0, 1, 2]], T[:, [1, 2, 0]], T[:, [2, 0, 1]]])
    P = np.concatenate([flat[:, [0, 1, 2]], flat[:, [1, 2, 0]], flat[:, [2, 0, 1]]])
    tri = np.tile(np.arange(len(T)), 3)
    key = np.sort(side[:, :2], 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    same = np.flatnonzero((key[order][1:] == key[order][:-1]).all(1))
    i, j = order[same], order[same + 1]
    # Cotangent of the angle at each end of the side, in the triangle's own flat shape.
    d = P[:, 1] - P[:, 0]
    e = P[:, 2] - P[:, 0]
    g = P[:, 2] - P[:, 1]
    twice = np.abs(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0])
    at0, at1 = (d * e).sum(1) / twice, -(d * g).sum(1) / twice
    back = side[i, 0] == side[j, 1]  # neighbours run their shared side in opposite directions
    b0, b1 = np.where(back, at1[j], at0[j]), np.where(back, at0[j], at1[j])
    out = np.zeros(len(i), FOLD)
    out["v"] = np.column_stack([side[i, 0], side[i, 1], side[i, 2], side[j, 2]])
    out["k"] = np.column_stack([at1[i] + b1, at0[i] + b0, -at0[i] - at1[i], -b0 - b1])
    out["soft"] = (area[tri[i]] + area[tri[j]]) / (3 * np.sqrt(stiff[tri[i]] * stiff[tri[j]]))
    # Two triangles at an angle a make the sum that the solver keeps small 2 sin(a / 2) times as long as their side. Round a fold of that radius they are at this angle:
    long = np.linalg.norm(d[i], axis=1)
    angle = (area[tri[i]] + area[tri[j]]) / long / (0.5 * (round_[tri[i]] + round_[tri[j]]))
    out["most"] = 2 * long * np.sin(np.minimum(angle, 3.1) / 2)
    return out[(out["v"][:, 2] != out["v"][:, 3])]


def spans(p: Pieces, name: np.ndarray, give: np.ndarray) -> np.ndarray:
    """Pairs of points on one panel, 4 to 30 cm apart, that may come closer but not further apart than on the table."""
    out = []
    ways = np.array([[0, -1.0], [0.5, -0.866], [-0.5, -0.866]])
    for i, k in enumerate(p.names):
        if give[i] > 0.3:
            continue
        here = np.flatnonzero(p.panel == i)
        uv = p.uv[here]
        tree = cKDTree(uv)
        step = np.median(tree.query(uv, k=2)[0][:, 1])
        rim = np.concatenate([p.cut.panels[k].edges[j].evenly(24)[:-1] for j in range(len(p.cut.panels[k].edges))]) / 1000
        for reach, use in ((0.30, ways[:1]), (0.15, ways), (0.075, ways), (0.038, ways[:1])):
            for w in use:
                d, j = tree.query(uv + reach * w)
                ok = np.flatnonzero((d < 0.75 * step) & (j != np.arange(len(uv))))
                if not len(ok):
                    continue
                q = uv[ok], uv[j[ok]]
                clear = np.all([inside(rim, q[0] * (1 - t) + q[1] * t + 1e-7) for t in (0.2, 0.4, 0.6, 0.8)], axis=0)
                a, b = ok[clear], j[ok][clear]
                r = np.zeros(len(a), FAR)
                r["a"], r["b"] = name[here[a]], name[here[b]]
                r["most"] = np.linalg.norm(uv[a] - uv[b], axis=1) * (1 + give[i])
                out.append(r)
    out = np.concatenate(out) if out else np.zeros(0, FAR)
    return out[out["a"] != out["b"]]


def neighbours(T: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Up to eight neighbours of each point, and which points lie on an open edge. A rim point's first neighbour is one further in."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = np.sort(e, 1)
    uniq, count = np.unique(key, axis=0, return_counts=True)
    rim = np.zeros(n, bool)
    rim[uniq[count == 1].ravel()] = True
    both = np.concatenate([uniq, uniq[:, ::-1]])
    both = both[np.lexsort((rim[both[:, 1]], both[:, 0]))]
    start = np.searchsorted(both[:, 0], np.arange(n + 1))
    out = np.tile(np.arange(n)[:, None], (1, 8))
    at = np.arange(len(both)) - start[both[:, 0]]
    ok = at < 8
    out[both[ok, 0], at[ok]] = both[ok, 1]
    return out.astype("<u4"), rim


def seam_lines(p: Pieces) -> list[tuple[np.ndarray, bool]]:
    """The seams as lines of sewn points, and whether each closes on itself. A line runs on over a corner of a piece where the outline does,
    as the collar does past the shoulders."""
    sewn, name, out = {r for s in p.cut.seams for r in s}, p.joined, []
    for k, panel in p.cut.panels.items():
        edges = panel.edges
        n = len(edges)
        turn = lambda e, f: abs(np.degrees(np.angle(complex(*(f.at([0.02])[0] - f.a)) / complex(*(e.b - e.at([0.98])[0])))))
        on = [f"{k}.{e.name}" in sewn and f"{k}.{edges[(i + 1) % n].name}" in sewn and turn(e, edges[(i + 1) % n]) < 35 for i, e in enumerate(edges)]
        for i, e in enumerate(edges):
            if f"{k}.{e.name}" not in sewn or on[i - 1] and not all(on):
                continue
            line, j = [p.runs[f"{k}.{e.name}"]], i
            while on[j] and (j + 1) % n != i:
                j = (j + 1) % n
                line.append(p.runs[f"{k}.{edges[j].name}"][1:])
            q = name[np.concatenate(line)]
            out.append((q[:-1], True) if q[0] == q[-1] else (q, False))
    return sorted(out, key=lambda l: -len(l[0]))


def _nearest(e, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far points are from an edge, and how far along it the nearest place is, in metres."""
    q = e.evenly(max(2, int(e.length / 2))) / 1000
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    best, j = cKDTree(q).query(x)
    at = s[j]
    for i in (np.maximum(j - 1, 0), np.minimum(j, len(q) - 2)):
        a, d = q[i], q[i + 1] - q[i]
        t = np.clip(((x - a) * d).sum(1) / (d * d).sum(1), 0, 1)
        far = np.linalg.norm(x - a - t[:, None] * d, axis=1)
        at, best = np.where(far < best, s[i] + t * (s[i + 1] - s[i]), at), np.minimum(best, far)
    return best, at


def beside(p: Pieces, uv: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """How far each drawn point is from the nearest seam and hem, for stitching, and how far along it."""
    hems = set(p.cut.hems)
    sewn = {r for s in p.cut.seams for r in s}
    tips = {}  # a dart is sewn to itself and ends in a point, where the cloth is whole again: its line fades out towards that
    for a, b in p.cut.seams:
        if a.partition(".")[0] == b.partition(".")[0] and (ends := [q for q in (p.cut.edge(a).a, p.cut.edge(a).b) if min(np.linalg.norm(q - p.cut.edge(b).a), np.linalg.norm(q - p.cut.edge(b).b)) < 1e-6]):
            tips[a] = tips[b] = ends[0] / 1000
    lines = np.full((len(uv), 4), 1.0)
    for i, k in enumerate(p.names):
        here = np.flatnonzero(panel == i)
        edges = p.cut.panels[k].edges
        for slot, refs in ((0, sewn), (2, hems)):
            begins = _begins(k, edges, refs)
            for e in edges:
                if f"{k}.{e.name}" not in refs:
                    continue
                d, at = _nearest(e, uv[here])
                if slot == 0 and f"{k}.{e.name}" in tips:
                    d = d + 0.0035 * np.clip(1 - np.linalg.norm(uv[here] - tips[f"{k}.{e.name}"], axis=1) / 0.028, 0, 1)
                nearer = d < lines[here, slot]
                lines[here[nearer], slot] = d[nearer]
                lines[here[nearer], slot + 1] = begins[e.name] + at[nearer]
        if any(a in p.cut.topstitched and b.startswith(k + ".") for s in p.cut.seams for a, b in (s, s[::-1])):
            lines[here, 2] = 2  # the band that is sewn on there: all of it counts as beside that seam
        begins = _begins(k, edges, p.cut.topstitched)
        # A seam with a line of stitches beside it goes in the hems' place, counted down from 2, so that no triangle between can look like a hem.
        for e in edges:
            if f"{k}.{e.name}" in p.cut.topstitched:
                d, at = _nearest(e, uv[here])
                by = (d < 0.05) & (d < np.where(lines[here, 2] > 1.5, 2 - lines[here, 2], lines[here, 2]))  # nearer than the hem, or than the row it has
                lines[here[by], 2], lines[here[by], 3] = 2 - d[by], begins[e.name] + at[by]
    return lines


def picture(p: Pieces) -> dict[str, np.ndarray]:
    """The mesh that is drawn: every triangle split in four (Loop), each point a mix of up to eight worn points.

    The mixes are done on the graphics card. `uv` is in metres on the panel, so weave and stitches have their true size.
    """
    name, T = p.joined, p.tris
    W = name[T]
    n, m = int(name.max()) + 1, len(p.uv)
    ends = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]])
    over = np.concatenate([W[:, 2], W[:, 0], W[:, 1]])
    key = np.sort(ends, 1)
    uniq, inv, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    wing = np.zeros((len(uniq), 2), np.int64)
    order = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(count)]
    wing[:, 0] = over[order[start[:-1]]]
    two = count == 2
    wing[two, 1] = over[order[start[:-1][two] + 1]]
    near = [[] for _ in range(n)]
    for a, b in uniq:
        near[a].append(b)
        near[b].append(a)
    edge_near = [[] for _ in range(n)]
    for a, b in uniq[count == 1]:
        edge_near[a].append(b)
        edge_near[b].append(a)
    idx, wt = np.zeros((n + len(uniq), 8), np.int64), np.zeros((n + len(uniq), 8))
    for i in range(n):
        if edge_near[i]:
            row = [(i, 0.75), *((j, 0.25 / len(edge_near[i])) for j in edge_near[i])]
        else:
            ring = near[i][:7]
            k = len(ring)
            beta = (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / k)) ** 2) / k
            row = [(i, 1 - k * beta), *((j, beta) for j in ring)]
        for s, (j, w) in enumerate(row[:8]):
            idx[i, s], wt[i, s] = j, w
    at = n + np.arange(len(uniq))
    idx[at, 0], idx[at, 1] = uniq.T
    wt[at, :2] = np.where(two, 0.375, 0.5)[:, None]
    idx[at, 2:4] = np.where(two[:, None], wing, uniq)
    wt[at, 2:4] = np.where(two, 0.125, 0.0)[:, None]
    # A seam is a line, and stiffer than the cloth beside it: its points follow the line alone, evened out a little.
    side = {tuple(e): k for k, e in enumerate(uniq.tolist())}
    done = set()
    for q, closed in seam_lines(p):
        k = len(q)
        at = lambda j: q[j % k] if closed else q[min(max(j, 0), k - 1)]
        for j in range(0 if closed else 1, k if closed else k - 1):
            if q[j] in done:
                continue
            done.add(q[j])
            idx[q[j]], wt[q[j]] = 0, 0
            idx[q[j], :5], wt[q[j], :5] = [at(j + d) for d in (-2, -1, 0, 1, 2)], np.array([1, 8, 14, 8, 1]) / 32
        for j in range(k if closed else k - 1):
            e = side.get(tuple(sorted((int(at(j)), int(at(j + 1))))))
            if e is None or ("side", e) in done:
                continue
            done.add(("side", e))
            idx[n + e], wt[n + e] = 0, 0
            idx[n + e, :4], wt[n + e, :4] = [at(j + d) for d in (-1, 0, 1, 2)], np.array([1, 3, 3, 1]) / 8
    # Drawn points are split by panel, because each panel has its own flat coordinates.
    lone = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    cuts, back = np.unique(lone, axis=0, return_inverse=True)
    back = back.ravel()
    from_edge = np.empty(len(cuts), np.int64)
    from_edge[back] = inv
    mix = np.concatenate([name, n + from_edge])
    uv = np.vstack([p.uv, p.uv[cuts].mean(1)])
    panel = np.concatenate([p.panel, p.panel[cuts[:, 0]]])
    e = m + back.reshape(3, -1)
    small = np.concatenate([np.column_stack([T[:, 0], e[0], e[2]]), np.column_stack([T[:, 1], e[1], e[0]]), np.column_stack([T[:, 2], e[2], e[1]]), np.column_stack([e[0], e[1], e[2]])])
    lines = beside(p, uv, panel)
    # Where two seams meet, a side of a small triangle leads from one to the other. Both its ends are on a seam, so all of it would be as dark as a seam is.
    # It gets a point in its middle, which knows how far away they are.
    e = np.sort(np.concatenate([small[:, [1, 2]], small[:, [2, 0]], small[:, [0, 1]]]), 1)
    e, of = np.unique(e, axis=0, return_inverse=True)
    of = of.reshape(3, -1).T  # the side across from each corner
    amid = np.zeros(len(e), np.int64)
    both = np.flatnonzero((lines[e][:, :, 0] < 2e-4).all(1))
    between = beside(p, uv[e[both]].mean(1), panel[e[both, 0]])
    away = between[:, 0] > 5e-4
    if away.any():
        cut = both[away]
        amid[cut] = len(uv) + np.arange(len(cut))
        at, much = np.zeros((len(cut), 8), np.int64), np.zeros((len(cut), 8))
        for r, corners in enumerate(mix[e[cut]]):
            which, where = np.unique(idx[corners], return_inverse=True)
            total = np.bincount(where.ravel(), (wt[corners] / wt[corners].sum(1, keepdims=True)).ravel())
            top = np.argsort(-total)[:8]
            at[r, : len(top)], much[r, : len(top)] = which[top], total[top]
        mix, idx, wt = np.r_[mix, len(idx) + np.arange(len(cut))], np.vstack([idx, at]), np.vstack([wt, much])
        uv, panel, lines = np.vstack([uv, uv[e[cut]].mean(1)]), np.r_[panel, panel[e[cut, 0]]], np.vstack([lines, between[away]])
        split = []
        for t, new in zip(small.tolist(), amid[of].tolist()):
            if any(new):  # round the triangle, with the points in its sides; then off with a corner that has a new point next to it, until three are left
                ring = [v for k in range(3) for v in (t[k], new[(k + 2) % 3]) if v or v == t[k]]
                while len(ring) > 3:
                    k = max(range(len(ring)), key=lambda k: (ring[k - 1] in new) + (ring[(k + 1) % len(ring)] in new) - 9 * (ring[k] in new))
                    split.append([ring[k - 1], ring[k], ring[(k + 1) % len(ring)]])
                    del ring[k]
                split.append(ring)
            else:
                split.append(t)
        small = np.array(split)
    # Open edges, for the rolled lip that gives them thickness: which drawn points lie on them, two by two along the edge with the cloth on
    # the left, and for each the worn points just inside.
    sides, third = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    open_ = np.flatnonzero(count[inv] == 1)
    a, b, amid, inner = sides[open_, 0], sides[open_, 1], m + back[open_], name[third[open_]]
    ends = np.concatenate([np.column_stack([a, amid]), np.column_stack([amid, b])])
    lip = np.unique(ends)
    inside = np.full((len(lip), 2), -1, np.int64)
    inside[np.searchsorted(lip, amid)] = inner[:, None]
    inside[np.searchsorted(lip, b), 0] = inner  # a corner between two sides has one from each; one at the end of its panel has only one
    inside[np.searchsorted(lip, a), 1] = inner
    inside = np.where(inside < 0, inside[:, ::-1], inside)
    w16 = np.rint(wt / wt.sum(1, keepdims=True) * 65535).astype(np.int64)
    w16[:, 0] += 65535 - w16.sum(1)
    return {"mix": idx[mix].astype("<u2"), "share": w16[mix].astype("<u2"), "uv": uv.astype("<f4"), "part": panel.astype("<u1"), "lines": lines.astype("<f4"), "index": small.astype("<u4"),
            "lip": lip.astype("<u4"), "lipIn": inside.astype("<u2"), "lipEnds": np.searchsorted(lip, ends).astype("<u4")}
