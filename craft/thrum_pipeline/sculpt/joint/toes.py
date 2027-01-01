"""Real toes for the body model, whose own feet are smooth mittens.

Each toe is a rounded finger of flesh inside the mitten, touching its neighbours as toes at rest do. About forty numbers
say where each one starts and ends, where it meets the next and how high it stands. They begin at an ordinary foot's and
are then found by drawing the foot and comparing the drawing with every photograph that shows it.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..sparse_multires import compute_vertex_normals
from .fit import _freeze, camera
from .model import Skin, raster
from .surface import frames, graph_laplacian

# An ordinary left foot on the resting template, in metres, big toe first. Edges are where one toe meets the next.
EDGE_ROOT = np.array([0.1535, 0.1810, 0.1980, 0.2115, 0.2245, 0.2385])
EDGE_TIP = np.array([0.1595, 0.1885, 0.2055, 0.2185, 0.2300, 0.2405])
TIP = np.array([0.1500, 0.1465, 0.1345, 0.1170, 0.1020])
ROOT = np.array([0.1150, 0.1180, 0.1090, 0.0960, 0.0840])
WEB = np.array([0.1130, 0.1150, 0.1040, 0.0910])
LOWER = np.array([0.0, -0.002, -0.003, -0.003, -0.003])  # lesser toes stand lower than the mitten does

PIVOT = np.array([0.195, 0.105])  # the ball of the foot, which the set of toes turns about

PARTS = {"turn": 1, "shift": 2, "wide": 1, "edge_root": 6, "edge_tip": 6, "length": 5, "top_tip": 5, "top_mid": 5, "bottom": 5, "web": 4, "blunt": 5}
SPREAD = {"turn": 0.2, "shift": 0.007, "wide": 0.10, "edge_root": 0.004, "edge_tip": 0.005, "length": 0.006, "top_tip": 0.003, "top_mid": 0.003, "bottom": 0.002, "web": 0.005, "blunt": 0.0015}  # how far each may ordinarily move
TOGETHER = {"edge_root": 0.0025, "edge_tip": 0.003, "length": 0.004, "web": 0.003, "top_tip": 0.003}  # and how far from its neighbour
AT = {}
for _name, _size in PARTS.items():
    AT[_name] = slice(sum(s.stop - s.start for s in AT.values()), sum(s.stop - s.start for s in AT.values()) + _size)
COUNT = sum(PARTS.values())


def _step(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def _line(x: np.ndarray) -> np.ndarray:
    """How far forward the toes start, across the foot."""
    return np.interp(x, (EDGE_ROOT[1:] + EDGE_ROOT[:-1]) / 2, ROOT)


def _ease(x: np.ndarray, z: np.ndarray, back: float = 0.0) -> np.ndarray:
    """0 on the foot, 1 on the toes, by how far out and how far forward a point lies."""
    return _step((z - _line(x) + 0.014 + back * np.clip((x - 0.165) / 0.07, 0, 1)) / 0.012)


def region(skin: Skin) -> np.ndarray:
    """0 to 1 for each skin point: how far it may belong to the toes, whose own shape comes later. Generous toward the
    little toe, because feet turn out by different amounts."""
    v = skin.v0.numpy().astype(np.float64)
    w = (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint[f"{s}_{b}"] for s in ("left", "right") for b in ("foot", "toe_base")])).sum(1)
    return _ease(np.abs(v[:, 0]), v[:, 2], 0.022) * (w > 0.5)


class Toes:
    """The toe end of the resting template's left foot, as a function of the numbers above."""

    def __init__(self, x: np.ndarray, normal: np.ndarray, foot: np.ndarray) -> None:
        self.ids = np.flatnonzero(foot & (_ease(np.abs(x[:, 0]), x[:, 2], 0.022) > 0) & (x[:, 0] > 0))
        self.x = p = x[self.ids]
        self.most = _ease(p[:, 0], p[:, 2], 0.022)
        near = np.flatnonzero(foot & (x[:, 0] > 0) & (x[:, 2] > x[foot, 2].max() - 0.13))
        plan = x[near][:, [0, 2]]
        # A smooth sheet through the middle of the mitten, drawn in from its rim. Skin moves along lines that leave it.
        turn = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        out = np.stack([np.cos(turn), np.sin(turn)], 1)
        reach = np.max(plan @ out.T, 0)
        kernel = np.exp(-0.5 * (np.minimum(np.arange(720), 720 - np.arange(720)) / 14.0) ** 2)
        reach = np.fft.irfft(np.fft.rfft(reach) * np.fft.rfft(kernel / kernel.sum()), 720) - 0.0075
        slope = (np.roll(reach, -1) - np.roll(reach, 1)) / (2 * (turn[1] - turn[0]))
        rim = reach[:, None] * out + slope[:, None] * np.stack([-out[:, 1], out[:, 0]], 1)
        dense = np.concatenate([rim + (np.roll(rim, -1, 0) - rim) * f for f in np.linspace(0, 1, 6, endpoint=False)])
        q = p[:, [0, 2]]
        outside = ((q @ out.T) > reach + 1e-6).any(1)
        at = np.where(outside[:, None], dense[cKDTree(dense).query(q)[1]], q)

        def height(up: bool):
            i = near[(normal[near, 1] > 0.3) if up else (normal[near, 1] < -0.3)]
            a, b = LinearNDInterpolator(x[i][:, [0, 2]], x[i, 1]), NearestNDInterpolator(x[i][:, [0, 2]], x[i, 1])
            return lambda c: np.where(np.isfinite(v := a(c)), v, b(c))

        self.top, self.bottom = height(True), height(False)
        origin = np.column_stack([at[:, 0], (self.top(at) + self.bottom(at)) / 2, at[:, 1]])
        ray = p - origin
        self.r0 = np.linalg.norm(ray, axis=1)
        self.ray = ray / np.maximum(1e-6, self.r0)[:, None]
        self.origin = origin
        self.t = np.linspace(0.0010, 0.0300, 59)
        q = origin[:, None] + self.t[None, :, None] * self.ray[:, None]
        self.q = q
        self.qy = q[..., 1].astype(np.float32)
        self.memo: dict = {}

    @staticmethod
    def _frame(th: np.ndarray):
        """The set of toes as laid on this foot: turned outward, moved and widened."""
        a = th[AT["turn"]][0]
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * [1 + th[AT["wide"]][0], 1.0]
        return R, PIVOT + th[AT["shift"]]

    def _inward(self, th: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """From where a point is on the foot to where it is in the set of toes."""
        R, c = self._frame(th)
        I = np.linalg.inv(R)
        x, z = x - c[0], z - c[1]
        return I[0, 0] * x + I[0, 1] * z + PIVOT[0], I[1, 0] * x + I[1, 1] * z + PIVOT[1]

    def _toe(self, k: int, th: np.ndarray) -> np.ndarray:
        """Below 1 inside toe `k`, for every sample along every line."""
        g = lambda n: th[AT[n]]
        left, right = [], []
        for e, keep in ((k, left), (k + 1, right)):
            a, b = max(0, e - 1), min(4, e)
            keep += [EDGE_ROOT[e] + g("edge_root")[e], EDGE_TIP[e] + g("edge_tip")[e], (ROOT[a] + ROOT[b]) / 2, (TIP[a] + TIP[b]) / 2 + (g("length")[a] + g("length")[b]) / 2]
        key = tuple(np.round([*th[:4], *left, *right, *(g(n)[k] for n in ("length", "top_tip", "top_mid", "bottom", "blunt"))], 7))
        if self.memo.get(k, (None,))[0] == key:
            return self.memo[k][1]
        x, z = self.memo["q"][1]
        L, R = (e[0] + (e[1] - e[0]) * np.clip((z - e[2]) / (e[3] - e[2]), -0.3, 1.15) for e in (left, right))
        tip = TIP[k] + g("length")[k]
        # Heights along the middle of the toe start from the mitten's own.
        line = np.linspace(ROOT[k] - 0.02, tip, 40)
        mid = (left[0] + (left[1] - left[0]) * np.clip((line - left[2]) / (left[3] - left[2]), -0.3, 1.15) + right[0] + (right[1] - right[0]) * np.clip((line - right[2]) / (right[3] - right[2]), -0.3, 1.15)) / 2
        turn, at = self._frame(th)
        c = np.column_stack([mid, np.minimum(line, tip - 0.008)]) - PIVOT
        c = c @ turn.T + at
        s = (line - ROOT[k]) / (tip - ROOT[k])
        hump, end = np.exp(-(((s - 0.45) / 0.22) ** 2)), _step((s - 0.4) / 0.45)
        top = self.top(c) + g("top_mid")[k] * hump + (LOWER[k] + g("top_tip")[k]) * end + LOWER[k] * 0.5 * hump * (1 - end)
        low = self.bottom(c) + 0.002 * np.exp(-(((s - 0.25) / 0.2) ** 2)) + g("bottom")[k] * end
        T, B = np.interp(z, line, top).astype(np.float32), np.interp(z, line, low).astype(np.float32)
        half = 0.5 * (left[1] - right[1])
        cap = np.clip(abs(half) * 1.05 + g("blunt")[k], 0.004, 0.02)
        a = np.abs((x - (L + R) / 2) / np.maximum(0.002, (R - L) / 2 * 1.01))
        b = np.abs((self.qy - (T + B) / 2) / np.maximum(0.002, (T - B) / 2))
        d = np.maximum(0, (z - (tip - cap)) / cap)
        f = (a * a * np.sqrt(a) + b * b * np.sqrt(b) + d * d * np.sqrt(d)).astype(np.float32)
        self.memo[k] = (key, f)
        return f

    def __call__(self, th: np.ndarray) -> np.ndarray:
        """Displacement of the toe points."""
        key = tuple(np.round(th[:4], 7))
        if self.memo.get("q", (None,))[0] != key:
            self.memo["q"] = key, tuple(a.astype(np.float32) for a in self._inward(th, self.q[..., 0], self.q[..., 2]))
        f = np.minimum.reduce([self._toe(k, th) for k in range(5)])
        inside = f < 1
        n = len(self.t)
        last = n - 1 - np.argmax(inside[:, ::-1], 1)
        some = inside.any(1)
        i = np.arange(len(f))
        nxt = np.minimum(last + 1, n - 1)
        a, b = f[i, last], f[i, nxt]
        r = np.where(some, self.t[last] + np.clip((1 - a) / np.maximum(1e-6, b - a), 0, 1) * (self.t[nxt] - self.t[last]), 0.0)
        # Behind the webs the foot goes on as it was, then slopes down between the toes.
        edge = EDGE_ROOT + th[AT["edge_root"]]
        x, z = self._inward(th, self.x[:, 0], self.x[:, 2])
        web = np.interp(x, edge, np.r_[ROOT[0], WEB + th[AT["web"]], ROOT[4]])
        w = self.r0 - 1.3 * np.maximum(0, z - web)
        r = np.maximum(0.0015, (r + w + np.sqrt((r - w) ** 2 + 0.0012**2)) / 2)
        return ((r - self.r0) * np.minimum(self.most, _ease(x, z)))[:, None] * self.ray


def _local(skin: Skin, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How each point's surroundings are turned and scaled on this body, against the template."""
    from .lock import polar

    v0 = skin.v0.numpy().astype(np.float64)
    a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
    e0, e = v0[b] - v0[a], rest[b] - rest[a]
    n = len(v0)
    C = np.stack([np.bincount(a, (e[:, i] * e0[:, j]), n) + np.bincount(b, (e[:, i] * e0[:, j]), n) for i in range(3) for j in range(3)], 1)
    m = np.bincount(a, (e0**2).sum(1), n) + np.bincount(b, (e0**2).sum(1), n)
    L = graph_laplacian(skin.quads, n)
    spread = sparse.diags(1.0 / L.diagonal()) @ (sparse.diags(L.diagonal()) - L)
    for _ in range(12):
        C, m = C + spread @ C, m + spread @ m
    C = C.reshape(n, 3, 3)
    R = polar(C)
    return R, np.einsum("nij,nij->n", R, C) / np.maximum(1e-15, m)


def _mitten(skin: Skin, st) -> np.ndarray:
    """The resting body with any half-formed toes smoothed back into a mitten."""
    rest = skin.rest(st.beta)[0].numpy().astype(np.float64)
    off = st.offset.numpy().astype(np.float64)
    e = region(skin)
    L = graph_laplacian(skin.quads, len(rest))
    keep = sparse.diags(1.0 - e + 1.5 * e)  # smooths what is narrower than about two toes and leaves the mitten where its outlines put it
    return rest + splu((keep + sparse.diags(e) @ (L.T @ L)).tocsc()).solve(keep @ off)


class _Shot:
    """One photograph's sight of one set of toes."""

    def __init__(self, skin, fine, st, vw, k, part, ids, tris, foot, body) -> None:
        M, t = frames(skin, st, k)
        self.A, self.T = (fine.P[ids] @ M.reshape(len(M), 9)).reshape(-1, 3, 3), fine.P[ids] @ t
        self.vw, self.tris, self.lens, self.goals = vw, tris, float(st.lens), {}
        self.cam = _freeze(camera(st, vw, k))
        rest, base = body[0], body[1]
        px, _ = self.place(base[ids])
        self.lo = lo = np.maximum(np.floor(px.min(0)).astype(int) - 16, 0)
        self.w, self.h = (int(v) for v in np.minimum(np.ceil(px.max(0)).astype(int) + 16, [vw.width, vw.height]) - lo)
        self.weight = 0.0
        if min(self.w, self.h) < 20:
            return
        r, u, tw, ppm, cx, cy = self.cam

        def draw(y, tri):
            p, z = self._see(y)
            flat = ((p[:, :1] - cx) / ppm) * r + ((cy - p[:, 1:]) / ppm) * u + z[:, None] * tw  # where a camera with no lens would need it
            tid, away = raster(flat, tri, r, u, tw, ppm, cx - lo[0], cy - lo[1], self.w, self.h)[1]
            return tid, np.where(tid >= 0, 4.0 - away, -np.inf)  # `raster` measures from a camera four metres off

        # The mitten says where to look, the rest of the foot joins on, and the rest of the body may stand in front.
        still, joined = foot
        yf = np.einsum("nij,nj->ni", (fine.P[still] @ M.reshape(len(M), 9)).reshape(-1, 3, 3), base[still]) + fine.P[still] @ t
        tid, self.zfoot = draw(yf, joined)
        yb = np.einsum("nij,nj->ni", M, rest) + t
        far, self.zfar = draw(yb, body[2])
        toe, depth = draw(self.y, tris)
        n = np.cross(yf[joined[:, 1]] - yf[joined[:, 0]], yf[joined[:, 2]] - yf[joined[:, 0]])
        n = n / np.maximum(1e-14, np.linalg.norm(n, axis=1, keepdims=True)) @ np.stack([r, u, tw], 1)
        self.under = np.zeros((self.h, self.w, 4), np.float32)
        hit = tid >= 0
        self.under[hit] = np.column_stack([n[tid[hit]], np.ones(hit.sum())])
        shown = (toe >= 0) & (depth > np.maximum(self.zfoot, self.zfar) - 0.001)
        wide = lambda m, k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        other = (far >= 0) & ((self.zfar > np.maximum(self.zfoot, depth)) | ~((toe >= 0) | hit))
        self.care = (wide(shown, 21) & ~wide(other, 7)).astype(np.float32)
        box = np.s_[lo[1] : lo[1] + self.h, lo[0] : lo[0] + self.w]
        on = vw.mask[box].astype(np.float32)[..., None]
        self.photo = np.concatenate([vw.normal[box] * on, on], 2).astype(np.float32)
        self.weight = 1.0
        close = vw.close(part) if hasattr(vw, "close") else None
        if close is not None:  # sharper, and free of the floor's shadow
            self.photo, self.weight = close.onto(lo, self.w, self.h, vw.height), 2.0
        if shown.sum() < 200:
            self.weight = 0.0

    def goal(self, blur: float) -> np.ndarray:
        if blur not in self.goals:
            self.goals[blur] = cv2.GaussianBlur(self.photo, (0, 0), blur)
        return self.goals[blur]

    def _see(self, y):
        r, u, tw, ppm, cx, cy = self.cam
        mx, my = self.vw.middle
        a0, b0 = (mx - cx) / ppm, -(my - cy) / ppm
        z = y @ tw
        m = 1 / (1 - self.lens * z)
        return np.stack([cx + ppm * ((y @ r) * m - a0 * (m - 1)), cy - ppm * ((y @ u) * m - b0 * (m - 1))], 1), z

    def place(self, p):
        self.y = np.einsum("nij,nj->ni", self.A, p) + self.T
        return self._see(self.y)

    def picture(self, p, blur: float, look: bool = True) -> np.ndarray:
        """The toes as this photograph would show them, blurred: normals in the first three channels, coverage in the last.

        `look` decides afresh which skin is in sight. Without it the last answer stands, so small changes compare cleanly.
        """
        px, z = self.place(p)
        T, y = self.tris, self.y
        r, u, tw, ppm = self.cam[:4]
        if look:
            c = np.cross(y[T[:, 1]] - y[T[:, 0]], y[T[:, 2]] - y[T[:, 0]]) @ tw
            q, zc = px[T].mean(1) - self.lo, z[T].mean(1)
            i = np.clip(np.rint(q).astype(int), 0, [self.w - 1, self.h - 1])
            wall = np.full((self.h, self.w), -1e3)
            for a in (0, 1, 2):  # skin finer than a pixel, so its own corners make a depth picture
                j = np.clip(np.rint(px[T[:, a]] - self.lo).astype(int), 0, [self.w - 1, self.h - 1])
                np.maximum.at(wall, (j[:, 1], j[:, 0]), np.where(c > 0, z[T[:, a]], -1e3))
            self.over = cv2.erode(cv2.dilate(wall, np.ones((3, 3))), np.ones((3, 3)))
            block = np.maximum(self.over, np.maximum(self.zfoot, self.zfar))
            near = cv2.erode(block, np.ones((3, 3)))
            self.seen = np.flatnonzero((c > 0) & (zc > near[i[:, 1], i[:, 0]] - 0.0015))
            self.rest = self.under * (self.over < self.zfoot - 0.0005)[..., None]
        T = T[self.seen]
        c = np.cross(y[T[:, 1]] - y[T[:, 0]], y[T[:, 2]] - y[T[:, 0]]) / 2
        size = np.linalg.norm(c, axis=1)
        area = np.maximum(0, c @ tw) * ppm * ppm
        val = np.column_stack([(c @ np.stack([r, u, tw], 1)) / np.maximum(1e-16, size)[:, None], np.ones(len(T))]) * area[:, None]
        q = px[T].mean(1) - self.lo
        i = np.floor(q).astype(int)
        f = q - i
        img = np.zeros((self.h * self.w, 4))
        for dx in (0, 1):
            for dy in (0, 1):
                a, b = np.clip(i[:, 0] + dx, 0, self.w - 1), np.clip(i[:, 1] + dy, 0, self.h - 1)
                g = np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1])
                for ch in range(4):
                    img[:, ch] += np.bincount(b * self.w + a, g * val[:, ch], self.h * self.w)
        img = cv2.GaussianBlur((img.reshape(self.h, self.w, 4) + self.rest).astype(np.float32), (0, 0), blur)
        return img / np.maximum(1.0, img[..., 3:])


def _prior() -> np.ndarray:
    """What an ordinary foot says about the numbers: each has its range, and neighbours move together."""
    Q = np.diag(np.concatenate([np.full(n, SPREAD[k] ** -2.0) for k, n in PARTS.items()]))
    for name, far in TOGETHER.items():
        for i in range(AT[name].start, AT[name].stop - 1):
            Q[np.ix_([i, i + 1], [i, i + 1])] += np.array([[1, -1], [-1, 1]]) / far**2
    return Q


def _ways() -> np.ndarray:
    """The large ways feet differ, one per row, each as far as it ordinarily goes."""
    ways = np.zeros((10, COUNT))
    ramp = np.array([0, 1, 0.75, 0.5, 0.25, 0])
    ways[0, AT["turn"]] = 0.17
    ways[1, AT["shift"].start] = 0.005
    ways[2, AT["shift"].start + 1] = 0.006
    ways[3, AT["wide"]] = 0.08
    ways[4, AT["edge_root"]] = ways[4, AT["edge_tip"]] = 0.004 * ramp  # a broad big toe
    ways[5, AT["length"]] = 0.004
    ways[6, AT["length"]] = 0.005 * np.linspace(1, -1, 5)  # steeply shorter toward the little toe
    ways[7, AT["web"]] = 0.004
    ways[8, AT["top_tip"]] = 0.0025
    ways[9, AT["bottom"]] = 0.002
    return ways


def _miss(shots, p, blur) -> float:
    r = [((s.picture(p, blur) - s.goal(blur)) ** 2).sum(2) * s.care for s in shots]
    return float(sum(s.weight * (e / (0.5 + e)).sum() / max(1.0, s.care.sum()) for s, e in zip(shots, r)) / sum(s.weight for s in shots))


def search(shots, put, *, blur: float = 6.0, crowd: int = 20, rounds: int = 18, log=print) -> np.ndarray:
    """Try feet that differ in the large ways, breeding from the best, so the fit starts with every toe on its own picture."""
    ways, rng = _ways(), np.random.default_rng(5)
    d = len(ways)
    keep = crowd // 2
    w = np.log(keep + 0.5) - np.log(np.arange(1, keep + 1))
    w /= w.sum()
    mean, C, step = np.zeros(d), np.eye(d), 0.8
    best = (np.inf, mean)
    for g in range(rounds):
        root = np.linalg.cholesky(C + 1e-6 * np.eye(d))
        z = rng.standard_normal((crowd, d))
        if g == 0:
            z[0] = 0
        a = np.clip(mean + step * z @ root.T, -2.5, 2.5)
        cost = np.array([_miss(shots, put(v @ ways), blur) + 0.0015 * float(v @ v) for v in a])
        o = np.argsort(cost)[:keep]
        if g == 0:
            first = cost[0]
        if cost[o[0]] < best[0]:
            best = (cost[o[0]], a[o[0]].copy())
        moved = (a[o] - mean) / step
        mean = mean + step * w @ moved
        C = 0.7 * C + 0.3 * (moved.T * w) @ moved
        step *= 0.93
    log(f"   ordinary foot misses by {first:.3f}, best of {crowd * rounds} by {best[0]:.3f}: {np.round(best[1], 1).tolist()}")
    return best[1] @ ways


NET = (6, 3, 2)  # across the toes, along them and up through them


def _net(toes: Toes, th: np.ndarray) -> np.ndarray:
    """How far each toe point follows each knot of a loose net around the toes. The net ends where the foot begins."""
    p = toes.x + toes(th)
    x, z = toes._inward(th, p[:, 0], p[:, 2])
    at = np.stack([(x - EDGE_TIP[0]) / (EDGE_TIP[5] - EDGE_TIP[0]) * 5, (z - _line(x) + 0.008) / 0.014, p[:, 1] / 0.022], 1)
    knots = np.stack(np.meshgrid(np.arange(6.0), np.arange(4.0), [0.0, 1.0], indexing="ij"), -1).reshape(-1, 3)
    w = np.exp(-0.5 * ((at[:, None] - knots[None]) ** 2).sum(2) / 0.75**2)
    w /= np.maximum(1e-12, w.sum(1, keepdims=True))
    return w[:, knots[:, 1] > 0] * np.minimum(toes.most, _ease(x, z))[:, None]


def _net_prior(far: float = 0.003, apart: float = 0.002) -> np.ndarray:
    i = np.arange(int(np.prod(NET))).reshape(NET)
    Q = np.eye(i.size) / far**2
    for ax in range(3):
        a, b = np.take(i, np.arange(NET[ax] - 1), ax).ravel(), np.take(i, np.arange(1, NET[ax]), ax).ravel()
        for u, v in zip(a, b):
            Q[np.ix_([u, v], [u, v])] += np.array([[1, -1], [-1, 1]]) / apart**2
    return np.kron(Q, np.eye(3))


def fit(shots: list[_Shot], put, th: np.ndarray, blurs, Q: np.ndarray, step: np.ndarray, log=print) -> np.ndarray:
    """All the numbers at once, coarse picture first. `Q` is what is ordinarily true of them, `step` how far each may go in one round."""
    damp = 1e-2
    for it, blur in enumerate(blurs):
        see = lambda t, look: [(s.picture(put(t), blur, look) - s.goal(blur)) * s.care[..., None] for s in shots]
        r0 = see(th, True)
        # Pixels a blur apart say the same thing, so each picture counts by how many separate patches it holds.
        gain = [np.sqrt(s.weight / (2 * np.pi * blur**2) / (0.12**2 + 0.5 * (r**2).sum(2))) for s, r in zip(shots, r0)]
        flat = lambda r: np.concatenate([(b * g[..., None]).ravel() for b, g in zip(r, gain)])
        e = flat(r0)
        J = np.zeros((len(e), len(th)), np.float32)
        for c in range(len(th)):
            up = th.copy()
            up[c] += 0.1 * step[c]
            J[:, c] = (flat(see(up, False)) - e) / (0.1 * step[c])
        cost = float(e @ e) + float(th @ Q @ th)
        H, gr = (J.T @ J).astype(np.float64), J.T @ e
        for _ in range(4):
            new = th + np.clip(np.linalg.solve(H + Q + damp * np.diag(np.diag(H)), -(gr + Q @ th)), -step, step)
            e2 = flat(see(new, True))
            c2 = float(e2 @ e2) + float(new @ Q @ new)
            if c2 < cost:
                th, damp = new, max(1e-4, damp / 4)
                break
            damp *= 6
        log(f"   {it} blur {blur} px: cost {cost:.1f} to {min(c2, cost):.1f} | " + " ".join(f"{s.vw.name} {np.sqrt((b**2).sum() / max(1, s.care.sum())):.2f}" for s, b in zip(shots, r0)))
    return th


def _rig(skin: Skin, fine, views, st, side: str, rest: np.ndarray, R: np.ndarray, scale: np.ndarray):
    """Everything needed to dress one foot at one fineness: its toe points, how numbers move them, and the photographs."""
    v0 = skin.v0.numpy().astype(np.float64)
    x0, sign = fine.P @ v0, 1.0 if side == "left" else -1.0
    own = [skin.joint[f"{side}_foot"], skin.joint[f"{side}_toe_base"]]
    feet = own + [skin.joint[f"{s}_{b}"] for s in ("left", "right") for b in ("foot", "toe_base")]
    share = lambda j: (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), j)).sum(1)
    foot = fine.P @ share(feet) > 0.5
    mirror = np.array([sign, 1.0, 1.0])  # the right foot is worked out as a left one
    toes = Toes(x0 * mirror, compute_vertex_normals(x0, fine.tris) * mirror, foot)
    ids = toes.ids
    base = fine.P @ rest
    turn, size = (fine.P[ids] @ R.reshape(-1, 9)).reshape(-1, 3, 3), fine.P[ids] @ scale
    lay = lambda d: base[ids] + np.einsum("nij,nj->ni", turn, d * mirror) * size[:, None]
    mine, this = np.zeros(len(x0), bool), foot & (x0[:, 0] * sign > 0)
    mine[ids] = True
    some, whole = mine[fine.tris].any(1), this[fine.tris].all(1)
    reach = np.unique(fine.tris[some & whole])
    place = np.full(len(x0), -1)
    place[reach] = np.arange(len(reach))
    order = place[ids]
    put = lambda d: _with(base[reach], order, lay(d))
    still = np.flatnonzero(this)
    spot = np.full(len(x0), -1)
    spot[still] = np.arange(len(still))
    away = ~(share(own) > 0.5)[skin.tris].any(1)
    tris, joined = place[fine.tris[some & whole]].astype(np.int32), spot[fine.tris[whole & ~some]].astype(np.int32)
    shots = [_Shot(skin, fine, st, vw, k, f"{side}_foot", reach, tris, (still, joined), (rest, base, skin.tris[away])) for k, vw in enumerate(views)]
    shots[0].weight *= 1.5  # the front photograph has the last word
    return toes, lay, put, [s for s in shots if s.weight > 0]


def wear(skin: Skin, fine, views, st, *, only=("left", "right"), log=print) -> np.ndarray:
    """The fine resting surface with toes on, each foot's fitted to the photographs."""
    rest = _mitten(skin, st)
    R, scale = _local(skin, rest)
    out = fine.P @ rest
    half = type(fine)(skin, levels=1)  # the search needs no more than this
    step = np.concatenate([np.full(n, SPREAD[k]) for k, n in PARTS.items()])
    knots = int(np.prod(NET)) * 3
    for side in only:
        log(f"[toes] {side}")
        toes, _, put, shots = _rig(skin, half, views, st, side, rest, R, scale)
        of = lambda th: put(toes(th))
        th = fit(shots, of, search(shots, of, log=log), (5, 4, 3.5, 3), _prior(), step, log)
        for name, at in AT.items():
            log(f"   {name:10s} {np.round(th[at] * 1000, 1).tolist()}")
        # Then the set as a whole gives a little, the way flesh does, until it lies on the photographs.
        bend = lambda toes, put: (lambda d, w=_net(toes, th): lambda q: put(d + w @ q.reshape(-1, 3)))(toes(th))
        q = fit(shots, bend(toes, put), np.zeros(knots), (4, 3, 2.5), _net_prior(), np.full(knots, 0.002), log)
        toes, lay, put, shots = _rig(skin, fine, views, st, side, rest, R, scale)
        q = fit(shots, bend(toes, put), q, (2,), _net_prior(), np.full(knots, 0.002), log)
        log(f"   the net moved {np.median(np.linalg.norm(q.reshape(-1, 3), axis=1)) * 1e3:.1f} mm (median), {np.linalg.norm(q.reshape(-1, 3), axis=1).max() * 1e3:.1f} mm at most")
        out[toes.ids] = lay(toes(th) + _net(toes, th) @ q.reshape(-1, 3))
    return out


def _with(a: np.ndarray, i: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.copy()
    a[i] = b
    return a
