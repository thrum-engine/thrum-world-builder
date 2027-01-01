"""Crowns as tall, as square and as flat as a person's films show them.

The fit (`mouth_fit`) takes the form of the teeth from stills with bared teeth. Films of the same person, made by the same model, draw them taller and squarer: the
lips part by eleven millimetres over the upper middle teeth and neither gum nor a gap comes into sight, where the stills have the gum line at nine and the gum
reaching half way down between two teeth. People see this person talk, so a crown is made at least as tall as the most of it that any film moment shows
(`mouth_film`), within what people have, the gum between two teeth is drawn back with it, and the incisors get straight sides that touch and a flat face.
The biting edges, the widths and the arch stay where the fit put them."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

SPARE = 0.4  # mm of crown that the lip still hides in the moment that shows most
PEOPLE = {"upper": (10.5, 0.9), "lower": (8.9, 0.9)}  # height of a middle front tooth out of the gum in adults, mean and spread, mm (Magne, Gallucci and Belser 2003; Gillen and others 1994)
SHARE = {1: 1.0, 2: 1.0, 3: 0.8, 4: 0.6, 5: 0.5, 6: 0.3, 7: 0.3, 8: 0.3}  # how much of what a middle tooth gains the others gain
SCALLOP = {1: 0.45, 2: 0.45, 3: 0.45, 4: 0.5, 5: 0.7}  # how much is left of the gum's reach down between two teeth, all of it further back
CORNER = {1: (0.55, 1.6), 2: (0.9, 2.0)}  # mm, how round the corners of a biting edge are, towards the middle and away from it: middle and side incisor above
CORNER_LOW = (0.45, 0.8)
SQUARE = {1: 2.6, 2: 2.4, 3: 2.2}  # exponent of the front half of a crown's cross-section; 2 is an ellipse
STRAIGHT = 0.62  # share of its height over which a crown keeps its full width


def wanted(films: list[dict]) -> dict:
    """The most tooth that talking shows, in mm, of the upper and the lower middle teeth. The second highest moment, as one may be misread."""
    out = {}
    for row in ("upper", "lower"):
        seen = sorted((r["marks"][f"{row}_high"] for r in films if r.get("marks") and r["marks"].get(f"{row}_high")), reverse=True)
        if len(seen) > 10:
            mean, spread = PEOPLE[row]
            out[row] = round(float(min(seen[1] + SPARE, mean + 2 * spread)), 2)
    return out


class Crown:
    """One tooth in its own axes, in mm: x along the row, y outward, t away from the biting edge."""

    def __init__(self, arches, p: np.ndarray, k: int) -> None:
        self.i = i = np.unique(arches.quads[arches.number == k])
        q = p[i] * 1e3
        self.sign = 1 if k < 30 else -1
        edge = q[:, 1].min() if k < 30 else q[:, 1].max()
        self.t = abs(q[:, 1] - edge)
        self.c = q[:, [0, 2]].mean(0)
        flat = q[:, [0, 2]] - self.c
        u = np.linalg.svd(flat[self.t < 0.5 * self.t.max()], full_matrices=False)[2][0]
        row = p[np.unique(arches.quads[(arches.number > 0) & ((arches.number < 30) == (k < 30))])][:, [0, 2]].mean(0) * 1e3
        o = np.array([-u[1], u[0]])
        if o @ (self.c - row) < 0:
            u, o = -u, -o
        self.u, self.o, self.edge = u, o, edge
        self.x, self.y = flat @ u, flat @ o
        self.rim = abs(arches.enamel[i] - 0.5) < 1e-6  # on the gum line

    @property
    def tall(self) -> float:
        return float(self.t.max())

    def points(self) -> np.ndarray:
        flat = self.c + self.x[:, None] * self.u + self.y[:, None] * self.o
        return np.c_[flat[:, 0], self.edge + self.sign * self.t, flat[:, 1]] * 1e-3

    def grow(self, gain: float, scallop: float = 1.0) -> None:
        """Moves the gum line away from the biting edge, more between the teeth than in the middle of their faces."""
        at = np.arctan2(self.y, self.x)
        r = np.argsort(at[self.rim])
        a, b = at[self.rim][r], self.t[self.rim][r]
        a, b = np.r_[a[-3:] - 2 * np.pi, a, a[:3] + 2 * np.pi], np.r_[b[-3:], b, b[:3]]
        rim = np.interp(at, a, b)
        high = self.tall
        self.t = self.t * np.minimum(((high + gain) - scallop * (high - rim)) / np.maximum(rim, 1.0), 2.2)

    def square(self, corner: tuple[float, float]) -> None:
        """Straight sides from the biting edge up to where the crown turns to the gum, and an edge with round corners, the outer one rounder."""
        near = -1 if abs((self.c + self.u)[0]) > abs((self.c - self.u)[0]) else 1  # the side towards the middle of the mouth
        bins = np.arange(0.0, self.tall + 0.2, 0.2)
        scale = np.ones(len(self.i))
        for side in (-1, 1):
            s = np.maximum(side * self.x, 0)
            wide = np.array([s[abs(self.t - b) < 0.3].max(initial=0) for b in bins])
            W = wide.max()
            r = corner[0 if side == near else 1]
            lost = np.where(bins < r, r - np.sqrt(np.maximum(r**2 - (r - bins) ** 2, 0)), 0)
            k = np.clip((W - lost) / np.maximum(wide, 0.2), 0.7, 1.5)
            h = bins / self.tall
            k = 1 + (k - 1) * np.clip((0.95 - h) / (0.95 - STRAIGHT), 0, 1)
            k = np.convolve(np.pad(k, 2, mode="edge"), np.ones(5) / 5, mode="valid")
            scale = np.where(side * self.x > 0, np.interp(self.t, bins, k), scale)
        self.x = self.x * scale

    def flatten(self, n: float) -> None:
        """A flat face with a turn at either side, in place of a round one: the front half of the cross-section as a superellipse."""
        bins = np.arange(0.0, self.tall + 0.25, 0.25)
        near = [abs(self.t - b) < 0.5 for b in bins]
        low, high, wide = (np.array([f(self, m) if m.any() else np.nan for m in near]) for f in (lambda s, m: s.y[m].min(), lambda s, m: s.y[m].max(), lambda s, m: abs(s.x[m]).max()))
        ok = ~np.isnan(low)
        soft = lambda v: np.convolve(np.pad(np.interp(bins, bins[ok], v[ok]), 2, mode="edge"), np.ones(5) / 5, mode="valid")
        low, high, wide = soft(low), soft(high), soft(wide)
        mid, half = (low + high) / 2, np.maximum((high - low) / 2, 0.3)
        m, d, w = (np.interp(self.t, bins, v) for v in (mid, half, wide))
        a, b = self.x / w, np.maximum((self.y - m) / d, 0)
        r2, rn = np.hypot(a, b), (abs(a) ** n + b**n) ** (1 / n)
        f = np.where(b > 0, r2 / np.maximum(rn, 1e-6), 1)
        self.x = self.x * (1 + (f - 1) * 0.35 * (b > 0))  # mostly outward, so that neighbours stay apart
        self.y = np.where(b > 0, m + (self.y - m) * f, self.y)


def shaped(arches, p: np.ndarray, want: dict, square: bool = True, log=None) -> np.ndarray:
    """p: the fine points of both rows. Returns them with crowns as tall as wanted and the incisors squared; the gums follow and come to rest within a centimetre."""
    n = len(p)
    move, count = np.zeros((n, 3)), np.zeros(n)
    for row, ks, middle in (("upper", range(11, 29), (11, 21)), ("lower", range(31, 49), (31, 41))):
        high = float(np.mean([Crown(arches, p, k).tall for k in middle]))
        gain = max(0.0, want.get(row, 0) - high)
        if log:
            log(f"{row} middle teeth {high:.1f} mm tall, {high + gain:.1f} wanted")
        if not gain:
            continue
        for k in ks:
            j = k % 10
            if j in (0, 9):
                continue
            c = Crown(arches, p, k)
            c.grow(gain * SHARE[j], SCALLOP.get(j, 1.0))
            if square and j <= 2:
                c.square(CORNER[j] if k < 30 else CORNER_LOW)
            if square and j <= 3:
                c.flatten(SQUARE[j])
            move[c.i] += c.points() - p[c.i]
            count[c.i] += 1
    fixed = count > 0
    move[fixed] /= count[fixed][:, None]
    q = arches.quads
    e = np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    L = (sparse.diags(np.asarray(A.sum(1)).ravel() * 1.004) - A).tocsr()
    free = ~fixed
    lu = splu(L[free][:, free].tocsc())
    move[free] = np.stack([lu.solve(-(L[free][:, fixed] @ move[fixed][:, a])) for a in range(3)], 1)
    return p + move
