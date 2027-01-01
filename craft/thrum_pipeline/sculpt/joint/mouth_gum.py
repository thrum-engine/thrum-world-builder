"""The gum round a person's crowns: a scalloped edge that lies on every tooth with a rounded rim, points that fill the space between two teeth up to where they touch, soft
bulges over the roots with shallow valleys between them, and the palate and the floor behind.

Each row has two bands of quads that share the line along the tops of the points between the teeth: one outside, towards the lip, one inside, towards the tongue. Their first
line runs along the gum's edge on the crowns (`mouth_anatomy.Crown.gum_line`), just under the enamel, so that the two surfaces cut each other in a clean line. Heights are
counted towards the root, `up` is 1 in the upper row and -1 in the lower one. Millimetres in the mouth's axes: x to the person's left, y up, z forward.

Thickness of gum over a front tooth's neck about 1 mm: Eghbali and others, J Clin Periodontol 36 (2009), 958; a free edge of 0.3 to 0.5 mm.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline, LinearNDInterpolator, NearestNDInterpolator, PchipInterpolator

from .mouth_anatomy import ALL, AXES, NAMES, ROWS, Crown

RIM = ((0.09, 0.03), (0.21, 0.16), (0.32, 0.45))  # the rounded edge: away from the tooth, towards the root
THICK = 1.05  # over the root, and over the crown's neck a little way in from the edge
OUT = np.array([1.0, 1.9, 3.0, 4.4, 6.0, 8.0, 10.0])  # further lines on the lip side: distance from the edge
IN_UPPER = np.array([0.08, 0.17, 0.30, 0.46, 0.64, 0.82, 1.0])  # on the palate: share of the way to its middle
IN_LOWER = np.array([1.0, 2.2, 3.8, 6.0, 9.0])
TAIL = ((2.0, 0.6), (4.5, 1.6), (8.0, 2.6))  # behind the last tooth: back, towards the root


class Arch:
    """Places along a row of teeth: how far along it, how far outside it."""

    def __init__(self, middles: np.ndarray) -> None:
        a, b = middles[0] - middles[1], middles[-1] - middles[-2]
        q = np.vstack([middles[0] + a / np.linalg.norm(a) * 12, middles, middles[-1] + b / np.linalg.norm(b) * 12])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        self.curve = CubicSpline(s, q, axis=0)
        self.s = np.linspace(0, s[-1], 3000)
        self.q, d = self.curve(self.s), self.curve(self.s, 1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.n = np.stack([-d[:, 1], d[:, 0]], 1)  # to the left of the way from right to left as seen from above: outward
        if (self.n @ [0, 1])[len(d) // 2] < 0:
            self.n = -self.n

    def of(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy.spatial import cKDTree

        i = cKDTree(self.q).query(p)[1]
        return self.s[i], ((p - self.q[i]) * self.n[i]).sum(1)

    def at(self, s: np.ndarray, r: np.ndarray) -> np.ndarray:
        q = np.stack([np.interp(s, self.s, self.q[:, k]) for k in range(2)], 1)
        n = np.stack([np.interp(s, self.s, self.n[:, k]) for k in range(2)], 1)
        return q + n / np.linalg.norm(n, axis=1, keepdims=True) * r[:, None]


def root(c: Crown, v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The middle of the lip side of a tooth from the edge down along its root, as points in the mouth."""
    o = c._own(v)
    H, D = o["H"], o["D"]
    lip = c.profile[0]
    bow = np.exp(o["g"]["bow"])
    h = np.clip(t / H, 0, 1)
    chord = c.form.lip[0] + (c.form.lip[6] - c.form.lip[0]) * np.clip(h / 0.85, 0, 1)
    y = (chord + (lip(h) - chord) * np.where(h < 0.85, bow, 1)) * D - 0.07 * np.maximum(0, t - H)
    return c.place(v, np.stack([np.full(len(t), o["tip"] * 0), y, t], 1))


def root_limit(arch: Arch, scaffold: tuple[np.ndarray, ...], lower_row: bool):
    """Outer gum on the actor's fitted dental mesh, in the coordinates of the crowns.

    A photographed crown determines its exposed wall. Its inclination does
    not determine where a hidden root ends. In particular extending the tilt
    of a premolar all the way to the jaw can put gum outside the cheek.
    """
    from scipy.spatial import cKDTree

    old, quads, enamel, lower = scaffold
    up = -1 if lower_row else 1
    ids = np.flatnonzero((lower == lower_row) & (enamel < .4))
    if len(ids) < 3:
        raise ValueError("No fitted gum for this dental arch")
    faces = np.cross(old[quads[:, 2]] - old[quads[:, 0]], old[quads[:, 3]] - old[quads[:, 1]])
    normals = np.zeros_like(old)
    for k in range(4):
        np.add.at(normals, quads[:, k], faces)
    s, r = arch.of(old[ids][:, [0, 2]])
    outward = arch_dir(arch, s)
    outside = np.sum(outward * normals[ids],axis=1) > 0
    use = outside & (r > 0)
    if use.sum() < 3:
        raise ValueError("The fitted gum has no outer surface")
    # Local support over one gum thickness along the arch. Past the last
    # row follow the closest end of the scaffold, without extrapolating.
    coord = np.column_stack((s[use], up * old[ids[use], 1]))
    tree = cKDTree(coord)
    radius = r[use]

    def fitted(where, height, desired, depth):
        d, j = tree.query(np.column_stack((where, height)), k=min(len(coord), 12))
        weight = np.exp(-(d**2 - d[:, :1]**2) / (2 * THICK**2))
        edge = np.sum(weight * radius[j], axis=1) / weight.sum(1)
        # Leave the hidden continuation of the enamel and the thin rim alone.
        t = np.clip((depth - max(Crown.UNDER)) / (2 * THICK), 0, 1)
        return desired - t*t*(3-2*t) * np.maximum(0, desired-edge)
    return fitted


def build(crowns: dict[int, Crown], V: np.ndarray, p: dict[int, np.ndarray], row: str, roof=None, *, scaffold=None) -> dict:
    """Points, faces and how far each point lies from the edge, for one row. p: the points of each crown."""
    ks, up = ROWS[row], 1 if row == "upper" else -1
    rings = {k: p[k][crowns[k].gum_ring] for k in ks}
    arch = Arch(np.array([rings[k][:, [0, 2]].mean(0) for k in ks]))
    support = root_limit(arch, scaffold, row == "lower") if scaffold is not None else None
    line, way = [], {}
    out_cols, in_cols = [], []  # each column: (first point, its direction away from the tooth, share of the half width, tooth, number round the crown)
    centre = {}
    for k in ks:
        c, g = crowns[k], rings[k]
        f = c.front
        s, r = arch.of(g[:, [0, 2]])
        # which end of the lip side lies towards the person's right
        order = np.arange(f) if s[0] < s[f - 1] else np.arange(f)[::-1]
        back = np.r_[0, np.arange(f, c.round_)[::-1], f - 1]
        back = back if s[0] < s[f - 1] else back[::-1]
        # outward from the crown: across the ring, in the plane of the edge
        q = p[k].reshape(-1, 3)
        ring = q[c.gum_ring]
        below = q[c.gum_ring + c.round_]
        nxt, prv = np.roll(ring, -1, 0), np.roll(ring, 1, 0)
        n = np.cross(nxt - prv, below - ring)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        mid = ring.mean(0)
        n *= np.sign(((ring - mid) * n).sum(1))[:, None]
        centre[k] = (s[order], r[order], g[order])
        for j in order:
            out_cols.append((ring[j], n[j], c.c[j] * (1 if s[0] < s[f - 1] else -1), k, j))
        for j in back:
            in_cols.append((ring[j], n[j], c.c[j] * (1 if s[0] < s[f - 1] else -1), k, j))
        out_cols.append(None), in_cols.append(None)  # between this tooth and the next
    out_cols.pop(), in_cols.pop()

    heights = lambda k: root(crowns[k], V[ALL.index(k)], np.linspace(0, crowns[k]._own(V[ALL.index(k)])["H"] + 16, 60))
    face = {}
    for k in ks:
        q = heights(k)
        s, r = arch.of(q[:, [0, 2]])
        h = np.maximum.accumulate(up * q[:, 1])
        one = np.r_[True, np.diff(h) > 1e-6]
        face[k] = (float(np.median(s[:35])), PchipInterpolator(h[one], r[one], extrapolate=True), h[0], h[-1])
    at = np.array([face[k][0] for k in ks])
    zenith = np.array([up * rings[k][: crowns[k].front, 1] for k in ks], dtype=object)
    zen = np.array([float(np.max(z)) for z in zenith])

    # ---- both bands as grids of points: first the edge
    def edge(cols):
        P, N, C, K = [], [], [], []
        for i, c in enumerate(cols):
            if c is None:
                a, b = cols[i - 1], cols[i + 1]
                P.append((a[0] + b[0]) / 2 - [0, up * 0.10, 0]), N.append(np.zeros(3)), C.append(1.0), K.append(-1)
            else:
                P.append(c[0]), N.append(c[1]), C.append(c[2]), K.append(c[3])
        return np.array(P), np.array(N), np.array(C), np.array(K)

    def tails(P, first):
        """Points behind the last tooth on either side."""
        e = P[0] if first else P[-1]
        s, r = arch.of(e[None, [0, 2]])
        out = []
        for d, low in TAIL:
            q = arch.at(s + (-d if first else d), r)
            out.append([q[0, 0], e[1] + up * low, q[0, 1]])
        return np.array(out[::-1] if first else out)

    PO, NO, CO, KO = edge(out_cols)
    PI, NI, CI, KI = edge(in_cols)
    ta, tb = tails(PO, True), tails(PO, False)
    wrap = lambda P, a, b: np.vstack([a, P, b])
    pad = lambda x, v: np.concatenate([np.full((len(ta), *x.shape[1:]), v), x, np.full((len(tb), *x.shape[1:]), v)])
    PO, NO, CO, KO = wrap(PO, ta, tb), pad(NO, 0.0), pad(CO, 1.0), pad(KO, -1)
    PI, NI, CI, KI = wrap(PI, ta, tb), pad(NI, 0.0), pad(CI, 1.0), pad(KI, -1)

    # ---- the lip side
    s0, r0 = arch.of(PO[:, [0, 2]])
    h0 = up * PO[:, 1]
    between = (at[1:] + at[:-1]) / 2
    knots = np.r_[at[0] - 14, at[0] - 7, np.stack([at[:-1], between], 1).ravel(), at[-1], at[-1] + 7, at[-1] + 14]

    def body(s, h, tip):
        """How far outside the arch the gum's lip side lies there, once clear of the edge."""
        out = np.zeros(len(s))
        lift = np.clip(1.0, 0, 1)
        r = np.stack([face[k][1](np.clip(h, face[k][2], face[k][3])) for k in ks])  # (teeth, points)
        over = np.stack([np.clip((h - (zen[i] - 0.4)) / 1.6, 0, 1) for i in range(len(ks))])
        r = r + THICK * over * lift
        for j in range(len(s)):
            v = np.zeros(len(knots))
            v[2 : 2 + 2 * len(ks) - 1 : 2] = r[:, j]
            zz = (zen[1:] + zen[:-1]) / 2
            up_to = np.clip((zz - h[j]) / np.maximum(zz - tip, 1.0), 0, 1)
            fade = np.clip((h[j] - zz) / 9.0, 0, 1)
            dip = 0.30 * (1 - 0.65 * fade) + 0.80 * up_to**1.1
            v[3 : 3 + 2 * (len(ks) - 1) : 2] = (r[1:, j] + r[:-1, j]) / 2 - dip
            v[[0, 1]] = r[0, j] - np.array([3.0, 0.9])
            v[[-2, -1]] = r[-1, j] - np.array([0.9, 3.0])
            out[j] = PchipInterpolator(knots, v)(s[j])
        return out

    tips = np.array([(up * rings[a][:, 1]).min() * 0.5 + (up * rings[b][:, 1]).min() * 0.5 for a, b in zip(ks, ks[1:])])
    labial = arch_dir(arch, s0)
    lines = [PO - np.where((KO >= 0)[:, None], NO, 0) * 0.10]
    side = np.clip((abs(CO) - 0.55) / 0.40, 0, 1)[:, None]
    side = side * side * (3 - 2 * side)
    away = NO * (1 - side) + labial * side
    away /= np.maximum(1e-9, np.linalg.norm(away, axis=1, keepdims=True))
    even = spread(s0, KO, at)  # where columns stand once they are clear of the scallops
    level = np.interp(s0, at, zen)
    done = [lines[0]]
    dist = [np.zeros(len(PO))]
    for out, low in RIM:
        w = np.where(KO >= 0, 1.0, 1.0)
        q = PO + away * out * w[:, None] + np.array([0, up, 0]) * low * (1 + 0.8 * side)
        done.append(q), dist.append(np.full(len(PO), low + out * 0.5))
    for i, d in enumerate(OUT):
        k = np.clip(d / 6.4, 0, 1)
        k = k * k * (3 - 2 * k)
        s = s0 + (even - s0) * np.clip(d / 4.4, 0, 1)
        h = (h0 + d * (1 + 0.15 * side[:, 0])) * (1 - k) + (level + d) * k
        r = body(s, h, tips.mean() if len(tips) else 0)
        base = r0 + (1 - side[:, 0]) * 0.0
        near = 1 - np.exp(-(d + 0.2) / 0.85)
        # over a crown's neck the edge is thin and the gum gains its thickness over two millimetres; between teeth it stands on its own
        rr = np.where(KO >= 0, r * near + (r0 + RIM[-1][0]) * (1 - near), r * near + (r0 + RIM[-1][0]) * (1 - near))
        if support is not None:
            rr = support(s, h, rr, d)
        q = arch.at(s, rr)
        done.append(np.stack([q[:, 0], up * h, q[:, 1]], 1)), dist.append(np.full(len(PO), d))
    outer = np.stack(done)

    # ---- the tongue side
    s1, r1 = arch.of(PI[:, [0, 2]])
    inward = -arch_dir(arch, s1)
    side = np.clip((abs(CI) - 0.55) / 0.40, 0, 1)[:, None]
    side = side * side * (3 - 2 * side)
    away = NI * (1 - side) + inward * side
    away /= np.maximum(1e-9, np.linalg.norm(away, axis=1, keepdims=True))
    done, dist2 = [PI - np.where((KI >= 0)[:, None], NI, 0) * 0.10], [np.zeros(len(PI))]
    for out, low in RIM:
        done.append(PI + away * out + np.array([0, up, 0]) * low * (1 + 0.8 * side)), dist2.append(np.full(len(PI), low + out * 0.5))
    last = done[-1]
    middle = float(np.mean([rings[ks[6]][:, 0].mean(), rings[ks[7]][:, 0].mean()]))
    front = max(rings[ks[6]][:, 2].min(), rings[ks[7]][:, 2].min())
    if row == "upper":
        goal_z = np.minimum(last[:, 2] - 1.5, front - 17.0)
        inner = np.stack([np.full(len(last), middle), goal_z], 1)
        first = up * last[:, 1]
        way = np.linalg.norm(inner - last[:, [0, 2]], axis=1)
        steps = IN_UPPER
        start = roof(last[:, 0], last[:, 2])
        for f in steps:
            q = last[:, [0, 2]] * (1 - f) + inner * f
            d = way * f
            y = roof(q[:, 0], q[:, 1]) + (first - start) * np.exp(-d / 3.0)
            y = np.maximum(y, first + 0.55 * np.minimum(d, 2.0) * np.exp(-d / 9))
            done.append(np.stack([q[:, 0], y, q[:, 1]], 1)), dist2.append(d)
    else:
        h1 = up * PI[:, 1]
        level = np.interp(s1, at, [float(np.max(up * rings[k][crowns[k].front :, 1])) for k in ks])
        even = spread(s1, KI, at)
        ref = np.interp(s1, at, [float(arch.of(rings[k][crowns[k].front :][:, [0, 2]])[1].min()) for k in ks])
        for d in IN_LOWER:
            k = np.clip(d / 5.0, 0, 1)
            k = k * k * (3 - 2 * k)
            s = s1 + (even - s1) * np.clip(d / 4.0, 0, 1)
            h = (h1 + d) * (1 - k) + (level + d) * k
            near = 1 - np.exp(-(d + 0.2) / 0.9)
            r = ref - 0.95 - 0.10 * d
            r = r * near + (r1 - RIM[-1][0]) * (1 - near)
            q = arch.at(s, r)
            done.append(np.stack([q[:, 0], up * h, q[:, 1]], 1)), dist2.append(np.full(len(PI), d))
    inner_ = np.stack(done)

    # ---- one net; the tops of the points between the teeth and the tails belong to both bands
    no, ni = outer.shape[1], inner_.shape[1]
    ido = np.arange(outer.shape[0] * no).reshape(outer.shape[0], no)
    idi = ido.size + np.arange(inner_.shape[0] * ni).reshape(inner_.shape[0], ni)
    # shared: ends of the teeth's sides, middles and tails, in the same order in both
    eo, ei = np.flatnonzero((KO < 0) | (abs(CO) > 0.9999)), np.flatnonzero((KI < 0) | (abs(CI) > 0.9999))
    assert len(eo) == len(ei)
    idi[0, ei] = ido[0, eo]
    P = np.vstack([outer.reshape(-1, 3), inner_.reshape(-1, 3)])
    D = np.r_[np.repeat([d.mean() for d in dist], no), np.concatenate(dist2)]
    grid = lambda I: np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4)
    qo, qi = grid(ido), grid(idi)[:, ::-1]
    if up < 0:
        qo, qi = qo[:, ::-1], qi[:, ::-1]
    Q = np.vstack([qo, qi])
    fixed = np.zeros(len(P), bool)
    fixed[ido[:3].ravel()] = fixed[idi[:3].ravel()] = True
    fixed[ido[-1]] = fixed[idi[-1]] = True
    P = smooth(P, Q, fixed, 5)
    deep = np.clip((D - 1.2) / 2.0, 0, 1)  # soft folds only, further from the edge
    even_ = smooth(P, Q, fixed | (D < 1.2), 40)
    P = P + (even_ - P) * deep[:, None]
    used = np.unique(Q)
    to = np.full(len(P), -1)
    to[used] = np.arange(len(used))
    edge_ = np.zeros(len(P), bool)
    edge_[ido[0]] = edge_[idi[0]] = True
    # Which place on a crown the first lines lie against, by the number of the gum line's point there: the thin edge of the gum takes its light from the tooth under it.
    on = np.full((len(P), 2), -1)
    for ids, cols in ((ido, out_cols), (idi, in_cols)):
        start_ = len(ta)
        for j, c in enumerate(cols):
            if c is not None:
                on[ids[: 1 + len(RIM), start_ + j]] = c[3], c[4]
    line_ = np.full(len(P), 9)
    for ids in (idi, ido):
        for r in range(1 + len(RIM)):
            line_[ids[r]] = r
    return {"points": P[used], "quads": to[Q], "far": D[used], "rim": edge_[used], "arch": arch, "on": on[used], "line": line_[used]}


def arch_dir(arch: Arch, s: np.ndarray) -> np.ndarray:
    n = np.stack([np.interp(s, arch.s, arch.n[:, k]) for k in range(2)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return np.stack([n[:, 0], np.zeros(len(n)), n[:, 1]], 1)


def spread(s: np.ndarray, tooth: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The same columns at even steps along the row, so that lines far from the edge do not bunch up where two teeth touch."""
    out = np.maximum.accumulate(s + 1e-6 * np.arange(len(s)))
    soft = out.copy()
    for _ in range(60):
        soft[1:-1] = 0.5 * soft[1:-1] + 0.25 * (soft[2:] + soft[:-2])
    return soft


def smooth(p: np.ndarray, q: np.ndarray, fixed: np.ndarray, rounds: int) -> np.ndarray:
    e = np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(p),) * 2).tocsr()
    A = ((A + A.T) > 0).astype(float)
    A = sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
    p = p.copy()
    for _ in range(rounds):
        for w in (0.5, -0.45):
            p = np.where(fixed[:, None], p, p + w * (A @ p - p))
    return p


def palate(old: np.ndarray, quads: np.ndarray, enamel: np.ndarray, lower: np.ndarray):
    """Height of the model's palate over any place, looking up from the tongue; `old` in millimetres."""
    f = np.cross(old[quads[:, 2]] - old[quads[:, 0]], old[quads[:, 3]] - old[quads[:, 1]])
    n = np.zeros_like(old)
    for k in range(4):
        np.add.at(n, quads[:, k], f)
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    m = np.flatnonzero(~lower & (n[:, 1] < -0.12) & (enamel < 0.4))[::3]
    a, b = LinearNDInterpolator(old[m][:, [0, 2]], old[m, 1]), NearestNDInterpolator(old[m][:, [0, 2]], old[m, 1])

    def at(x, z):
        y = a(x, z)
        return np.where(np.isfinite(y), y, b(x, z))

    return at
