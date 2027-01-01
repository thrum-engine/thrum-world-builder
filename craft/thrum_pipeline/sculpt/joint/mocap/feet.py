"""Feet on the ground: which part of a sole stands when, and rows that make it stand.

A foot rolls. It lands on the round back of the heel, lies flat, and leaves over ball and toes. So a patch of sole is not one point: in every picture the
part of it that is lowest carries the weight, that part may not move over the ground, and it presses a few millimetres into its own padding.
"""

from __future__ import annotations

import numpy as np
import torch

from .rig import SIDES, Body
from .solve import D, GROW, Moves, Rows

PARTS = ("Heel", "Ball", "Toes")
PRESS = {"Heel": 0.002, "Ball": 0.0015, "Toes": 0.0005}  # how far the padding gives under a standing person; the lowest skin comes out 2 mm deeper, and the soft body takes about that away again
TOUCHES = 0.003  # a sole that only just touches, or is about to leave, is read this high and half as much again as it moves up or down from one picture to the next, because a sudden stop is read as a soft one
SOFT = 0.0025  # points within about this height of the lowest one share the contact


def support_step(X: torch.Tensor, J: torch.Tensor, ground: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Motion of the loaded skin of one foot, with derivatives in the two poses.

    X contains the sole points by frame, J their derivatives by joint, ground the displacement per frame.
    A turn can pivot about a planted heel while the ball, still touching the ground, slides sideways.
    Include the redistribution of load so a toe can leave the ground before swinging away.
    """
    w = torch.softmax(-X[..., 1] / SOFT, 1)
    h = 0.5 * (w[1:] + w[:-1])
    step = (X[1:] - X[:-1])[..., [0, 2]]

    def mean(q):
        return torch.einsum("fn,fnc->fc", q, step)

    def slope(a, d, sign):
        contrast = step - mean(a)[:, None]
        high = torch.einsum("fn,fnc,fnk->fck", a, contrast, d[..., 1])
        tangent = torch.einsum("fn,fnkc->fck", h, d[..., [0, 2]])
        return sign * tangent - 0.5 / SOFT * high

    return mean(h) - ground, slope(w[:-1], J[:-1], -1), slope(w[1:], J[1:], 1)


def rolling_support(on: np.ndarray, low: np.ndarray, velocity: np.ndarray, fps: float) -> np.ndarray:
    """Find a pivot through a gap in measured contact on a stationary floor.

    The filming pass already ruled out leaps. During a turn a foot can roll
    continuously while none of its patches stays still for four pictures.
    Follow the lowest, slowest patch through that interval, allowing a roll
    from one patch to another more readily than a transfer to the other foot.
    """
    out = on.copy()
    gaps = np.flatnonzero(np.diff(np.r_[False, ~on.any(1), False].astype(int)))
    k = np.arange(on.shape[1])
    change = (k[:, None] != k).astype(float) + (k[:, None] // len(PARTS) != k // len(PARTS))
    for a, b in zip(gaps[::2], gaps[1::2]):
        if a == 0 or b == len(on) or b - a < 3:
            continue
        h = low[a:b]
        if np.max(h.min(1)) > 0.02 or not np.isfinite(h).all():
            continue
        # Both height and travel are distances. Charge one contact tolerance
        # for switching patches, two for changing feet.
        score = (h - h.min(1, keepdims=True) + np.linalg.norm(velocity[a:b], axis=2) / fps) / TOUCHES
        cost = change[on[a - 1]].min(0)
        prior = []
        for row in score:
            reach = cost[:, None] + change
            prior.append(reach.argmin(0))
            cost = reach.min(0) + row
        c = int((cost + change[on[b]].min(0)).argmin())
        for i in reversed(range(a, b)):
            out[i, c] = True
            c = prior[i - a][c]
    return out


def terminal_support(on: np.ndarray, low: np.ndarray, marks: np.ndarray, fps: float) -> np.ndarray:
    """Recover a planted foot at a film cut with independent image evidence.

    A turn can finish before the trailing foot has come round. The clip has
    no later pictures to anchor a rolling pivot. Look for an entire *other*
    foot whose heel and toe hold still in the film. Both must be visible,
    low for the whole gap and consistent with the stance just before it.
    marks are [frame, side, heel/toe, x/y/confidence] in metres on the
    image plane of the actor, corrected for camera motion.
    """
    out = on.copy()
    occupied = np.flatnonzero(on.any(axis=1))
    if not len(occupied):
        return out
    for backwards in (False, True):
        # Work towards the cut, in either direction.
        last = len(on) - 1 - occupied[0] if backwards else occupied[-1]
        gap = len(on) - last - 1
        if gap < 3 or gap > 0.5 * fps:
            continue
        view = slice(None, None, -1 if backwards else 1)
        begin = max(0, last + 1 - round(0.16 * fps))
        frame = marks[view][begin:]
        if len(frame) < round(0.2 * fps):
            continue
        votes = []
        for i in range(len(SIDES)):
            q = frame[:, i]
            if not np.isfinite(q).all() or q[..., 2].min() < 0.5:
                continue
            xy = q[..., :2]
            drift = np.linalg.norm(xy - np.median(xy, axis=0), axis=-1)
            if np.quantile(drift, 0.95) > 0.015 or drift.max() > 0.025:
                continue
            h = low[view][last + 1:, 3*i:3*i+3]
            if not np.isfinite(h).all() or h.min(axis=1).max() > 0.02 or h.min() > TOUCHES:
                continue
            c = int(np.argmin(h.mean(axis=0)))
            votes.append((drift.mean() + h[:, c].mean(), 3 * i + c))
        if votes:
            out[view][last + 1:, min(votes)[1]] = True
    return out


def landing_at_cut(on: np.ndarray, low: np.ndarray, marks: np.ndarray, fps: float) -> np.ndarray:
    """Find a *new* footprint inside an unobserved contact interval at a cut.

    A moving foot may come to rest after the last contact the 3-D tracker saw.
    The whole gap is then too long and too mobile for terminal_support. Use only
    the suffix where heel and toe stop in the picture and approach the floor.
    A pivot can continue up to this landing, never past the end of the video.
    """
    out = on.copy()
    occupied = np.flatnonzero(on.any(1))
    if not occupied.size:
        return out
    for backwards in (False, True):
        start = len(on) - occupied[0] if backwards else occupied[-1] + 1
        view = slice(None, None, -1 if backwards else 1)
        if len(on) - start <= fps * .5:
            continue
        votes = []
        for i in range(len(SIDES)):
            q = marks[view][:, i]
            for a in range(max(start + 1, len(on) - round(.5 * fps)), len(on) - round(.2 * fps) + 1):
                tail = q[a:]
                if not np.isfinite(tail).all() or tail[..., 2].min() < .5:
                    continue
                place = np.median(tail[..., :2], axis=0)
                drift = np.linalg.norm(tail[..., :2] - place, axis=-1)
                if np.quantile(drift, .95) > .015 or drift.max() > .025:
                    continue
                # With no observed swing we cannot tell when to start a new plant.
                before = q[start:a]
                seen = np.isfinite(before).all((1, 2)) & (before[..., 2].min(1) >= .5)
                moved = np.linalg.norm(before[..., :2] - place, axis=-1).max(1)
                if (seen & (moved > .025)).sum() < 2:
                    continue
                h = low[view][a:, 3*i:3*i+3]
                if not np.isfinite(h).all() or h.min(1).max() > .02 or h.min() > TOUCHES:
                    continue
                c = int(np.argmin(h.mean(0)))
                votes.append((a, drift.mean() + h[:, c].mean(), 3*i + c))
                break
        if votes:
            a, _, c = min(votes)
            out[view][a:, c] = True
    return out


def sole(body: Body) -> dict[str, np.ndarray]:
    """For each foot the skin points under heel, ball and toes, the round edges with them."""
    v, at = body.v, body.at
    out = {}
    for s in SIDES:
        a, b = at[s + "Foot"], at[s + "ToeBase"]
        share = np.where((body.j == a) | (body.j == b), body.w, 0).sum(1)
        toe = np.where(body.j == b, body.w, 0).sum(1)
        mine = share > 0.9
        low = v[mine, 1].min()
        under = mine & (body.n[:, 1] < -0.75) & (v[:, 1] < low + 0.022)
        rim = mine & (body.n[:, 1] < -0.15) & (v[:, 1] < low + 0.030)
        z = v[:, 2]
        lo, hi = z[under].min(), z[under].max()
        out[s + "Heel"] = np.flatnonzero(rim & (z < lo + 0.24 * (hi - lo)))
        out[s + "Ball"] = np.flatnonzero(rim & (z > lo + 0.54 * (hi - lo)) & (z < lo + 0.82 * (hi - lo)) & (toe < 0.8))
        out[s + "Toes"] = np.flatnonzero(rim & (toe > 0.8))
    return out


def tidy(on: np.ndarray, gap: int = 3, least: int = 4, loop: bool = False) -> np.ndarray:
    """No gaps shorter than `gap` pictures, no touches shorter than `least`."""
    on = on.copy()
    F = len(on)
    for c in range(on.shape[1]):
        x = np.concatenate([on[:, c]] * 3) if loop else on[:, c].copy()
        for value, n in ((False, gap), (True, least)):
            r = np.flatnonzero(np.diff(np.r_[-1, x.astype(int), -1]))
            for a, b in zip(r[:-1], r[1:]):
                if x[a] == value and b - a < n and a > 0 and b < len(x):
                    x[a:b] = not value
        on[:, c] = x[F : 2 * F] if loop else x
    return on


def grip(on: np.ndarray, fps: float, loop: bool = False, lands: float = 0.035, leaves: float = 0.035) -> np.ndarray:
    """How firmly each patch is held: fully while it stands, softer and softer around that, so that a body is neither caught nor let go with a jerk."""
    out = on.astype(float)
    F = len(on)
    for n, way in ((max(1, round(leaves * fps)), 1), (max(1, round(lands * fps)), -1)):
        for j in range(1, n + 1):
            near = np.roll(on, way * j, 0).astype(float)
            if not loop:
                near[: j] = near[: j] if way < 0 else 0
                near[F - j :] = near[F - j :] if way > 0 else 0
            out = np.maximum(out, near * 10 ** (-3.6 * j / (n + 1)))
    return out


class Feet:
    def __init__(self, body: Body, m: Moves) -> None:
        self.m, self.names = m, [s + p for s in SIDES for p in PARTS]
        idx = sole(body)
        i = np.concatenate([idx[n] for n in self.names])
        self.group = torch.as_tensor(np.concatenate([np.full(len(idx[n]), k) for k, n in enumerate(self.names)]))
        self.x, self.j, self.w = m.v[i], m.j[i], m.w[i]
        self.press = torch.tensor([PRESS[n[len("Left") if n.startswith("Left") else len("Right"):]] for n in self.names], dtype=D)
        self.hot = torch.nn.functional.one_hot(self.group, len(self.names)).to(D)
        # The side of each ball that lies under the big toe.
        self.inner = torch.zeros(len(i), 2, dtype=torch.bool)
        for k, s in enumerate(SIDES):
            c = np.flatnonzero(self.group.numpy() == self.names.index(s + "Ball"))
            x = np.abs(body.v[i[c], 0])
            self.inner[c, k] = torch.as_tensor(x < np.quantile(x, 0.35))

    def where(self, p: dict, slopes: bool = False):
        """All sole points (F, N, 3), and with slopes what moves them."""
        if "soles" not in p:
            F, N = len(p["P"]), len(self.x)
            e = lambda a: a[None].expand(F, *a.shape)
            p["soles"] = self.m.rows(p, torch.arange(F)[:, None].expand(-1, N), e(self.x), e(self.j), e(self.w))
        return p["soles"] if slopes else p["soles"][0]

    def share(self, y: torch.Tensor) -> torch.Tensor:
        """How much of its patch's weight each point carries: the lowest most. (F, N)"""
        out = torch.zeros_like(y)
        for k in range(len(self.names)):
            c = self.group == k
            out[:, c] = torch.softmax(-y[:, c] / SOFT, 1)
        return out

    def travel(self, p: dict, fps: float) -> tuple[np.ndarray, np.ndarray]:
        """For each patch: how low it is (F, 6), and how fast the part that would carry moves (F, 6, 3)."""
        X = self.where(p)
        s = self.share(X[..., 1])
        low = ((s * X[..., 1]) @ self.hot).numpy()
        h = 0.5 * (s[1:] + s[:-1])
        V = (torch.einsum("fn,fnc,nk->fkc", h, X[1:] - X[:-1], self.hot) * fps).numpy()
        self.steps = V  # from each picture to the next
        V = np.concatenate([V[:1], 0.5 * (V[1:] + V[:-1]), V[-1:]])
        return low, V

    @staticmethod
    def above(low: np.ndarray, fps: float) -> np.ndarray:
        """How high each patch is over the lowest place it had within 0.7 s: that needs no floor, which a film from one side shows badly."""
        n = int(0.7 * fps)
        around = np.pad(low, ((n, n), (0, 0)), mode="edge")
        return low - np.stack([around[t : t + 2 * n + 1].min(0) for t in range(len(low))])

    def leaps(self, p: dict, fps: float) -> bool:
        """Whether both feet leave the floor at once. To be asked before anybody was told where feet stand, because from then on they are held down."""
        up = self.above(self.travel(p, fps)[0], fps).min(1)
        e = np.flatnonzero(np.diff(np.r_[0, (up > 0.010).astype(int), 0]))
        return any(a > 0 and b < len(up) and b - a >= 3 and up[a:b].max() > 0.02 for a, b in zip(e[::2], e[1::2]))

    def edges(self, on: np.ndarray, high: np.ndarray, v: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
        """A film shows few pictures a second, and a foot that has just touched, or is about to leave on its toes, still seems to hover. So every contact goes on at both ends for as long as that patch goes
        with the ground and is no higher than a sudden touch is read (TOUCHES), two pictures at most. The moment itself lies between two pictures, where the height crosses that line: the second answer is
        above 0.5 while it touches."""
        F, on, most = len(on), on.copy(), 0.6 * max(0.15, np.linalg.norm(v)) + 0.05
        slip, up = np.linalg.norm(self.steps[..., [0, 2]] - v, axis=2), self.steps[..., 1]
        line = lambda t, c, way: TOUCHES + min(0.025, max(0.0, (up[min(t, F - 2), c] if way > 0 else -up[max(t - 1, 0), c]) * 0.5 / fps))
        when = on.astype(float)
        for c in range(on.shape[1]):
            r = np.flatnonzero(np.diff(np.r_[0, on[:, c].astype(int), 0]))
            for a, b in zip(r[::2], r[1::2]):
                for _ in range(2):
                    if a > 0 and not on[a - 1, c] and high[a - 1, c] < line(a - 1, c, -1) and slip[a - 1, c] < most:
                        a -= 1
                    if b < F and not on[b, c] and high[b, c] < line(b, c, 1) and slip[b - 1, c] < most:
                        b += 1
                on[a:b, c], when[a:b, c] = True, 1.0
                for out, last, way in ((a - 1, a, -1), (b, b - 1, 1)):
                    if 0 <= out < F and not on[out, c]:
                        h0, h1, h = high[out, c], high[last, c], line(last, c, way)
                        r_ = float(np.clip((h0 - h) / (h0 - h1), 0.05, 0.9)) if h0 > h > h1 else 0.5  # how far from the picture outside to the one inside
                        when[out, c] = (0.5 - r_) / (1 - r_)
        return on, when

    def plant(self, p: dict, fps: float, belt: bool, level: float | None = 0.012, leaps: bool = False, last: bool = False, marks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Which patch stands in which picture, and how fast the ground runs: it moves as the ground does and, once the floor is known, lies on it. `last`: nothing is read again after this, so the
        ends of every contact are looked at closely; `self.when` has them to a fraction of a picture."""
        low, V = self.travel(p, fps)
        F = len(low)
        k = np.ones(3) / 3
        V = np.stack([np.convolve(np.pad(c, 1, mode="edge"), k, mode="valid") for c in V.reshape(F, -1).T], 1).reshape(V.shape)
        flat, v = V[..., [0, 2]], np.zeros(2)
        if belt:  # the commonest speed of soles that are low and neither rising nor falling
            near = low < np.quantile(low, 0.30, axis=0) + 0.02
            pool = flat[near & (np.abs(V[..., 1]) < 0.10)]
            v = np.median(pool, 0)
            for wide in (0.4, 0.3, 0.2) + (0.12,) * 20:
                g = np.exp(-(((pool - v) / (wide * max(0.4, np.linalg.norm(v)))) ** 2).sum(1) / 2)
                v = (pool * g[:, None]).sum(0) / g.sum()
        gait = max(0.15, np.linalg.norm(v))
        on = (np.linalg.norm(flat - v, axis=2) < 0.30 * gait + 0.04) & (np.abs(V[..., 1]) < 0.22 * gait + 0.06)
        if leaps:  # at the top of a leap a foot is as slow as on the floor, and it lands as fast as it fell: what tells is how high it is above the lowest place nearby
            on = self.above(low, fps) < min(level or 1.0, 0.02)
        if level is not None:  # a floor that is read a degree askew lifts one foot and sinks the other, so each patch is measured from where it usually stands
            base = np.array([np.quantile(low[on[:, c], c], 0.3) if on[:, c].sum() > 3 else 0.0 for c in range(on.shape[1])]).clip(-0.01, 0.025)
            on &= low - base < (level + 0.03 if leaps else level)
        on = tidy(on, *((3, 4) if fps < 40 else (6, 8)))
        if not belt and not leaps and level is not None:
            if marks is not None:
                on = landing_at_cut(on, low - base, marks, fps)
            on = rolling_support(on, low - base, V, fps)
            if marks is not None:
                on = terminal_support(on, low - base, marks, fps)
        self.when = on.astype(float)
        if last and level is not None and not leaps:
            on, self.when = self.edges(on, low - base, v, fps)
        return on, v

    def rows(self, R: Rows, p: dict, on: np.ndarray, belt: torch.Tensor, fps: float, weight: float, shared: int, S: dict | None = None, *, height: float = 0.0015, slide: float = 0.0006, deep: float = 0.0015) -> dict:
        """Standing patches lie on the floor and do not slip; nothing is further under it than its padding gives."""
        X, J, dg = self.where(p, True)
        F, N, K = J.shape[:3]
        G = len(self.names)
        s = self.share(X[..., 1])
        on = torch.as_tensor(on).to(D)
        give = self.press[self.group]
        grow = lambda a: a if S is None else a  # lengths only matter where they are unknown
        # height of the carrying part
        r = (s * X[..., 1]) @ self.hot + self.press
        A = torch.einsum("fn,fnk,ng->fgk", s, J[..., 1], self.hot)
        Js = torch.zeros(F, G, shared, dtype=D)
        if S:
            Js[..., S["grow"]] = torch.einsum("fn,fnk,ng->fgk", s, dg[..., 1], self.hot)
        R.add("height", r, A, weight * on / height**2, Js)
        # A ball that stands lies on both its sides, on that of the big toe above all: only in the first moment after landing is the outer edge down alone. No film shows
        # the few degrees that a foot is rolled, but the shadow under its inner edge does.
        n = max(1, round(0.05 * fps))
        ball = on[:, [self.names.index(q + "Ball") for q in SIDES]]
        ball = torch.stack([torch.cat([ball[:1].expand(k, -1), ball[: F - k]]) for k in range(n + 1)]).min(0).values
        inner = torch.stack([torch.where(self.inner[:, k], torch.softmax(torch.where(self.inner[:, k], -X[..., 1] / SOFT, -torch.inf), 1), 0.0) for k in range(2)], 2)
        r1 = torch.einsum("fn,fng->fg", X[..., 1], inner) + PRESS["Ball"]
        Js = torch.zeros(F, 2, shared, dtype=D)
        if S:
            Js[..., S["grow"]] = torch.einsum("fnk,fng->fgk", dg[..., 1], inner)
        R.add("level", r1, torch.einsum("fnk,fng->fgk", J[..., 1], inner), weight * ball / (1.5 * height) ** 2, Js)
        # nothing deeper than its padding, standing or not
        r2 = X[..., 1] + give + 0.001
        Js = torch.zeros(F, N, shared, dtype=D)
        if S:
            Js[..., S["grow"]] = dg[..., 1]
        R.add("under", r2, J[..., 1], weight * (r2 < 0).to(D) / deep**2 / 8, Js)
        # the carrying part stays where the ground takes it
        h = 0.5 * (s[1:] + s[:-1])
        step = (X[1:] - X[:-1])[..., [0, 2]]
        r3 = torch.einsum("fn,fnc,ng->fgc", h, step, self.hot) - (belt if belt.dim() == 1 else belt[:, None]) / fps  # one speed, or one for every step in time
        a, b = (torch.einsum("fn,fnkc,ng->fgck", h, q[..., [0, 2]], self.hot).reshape(F - 1, 2 * G, K) for q in (J[:-1], J[1:]))
        Js = torch.zeros(F - 1, G, 2, shared, dtype=D)
        if S:
            Js[..., S["grow"]] = torch.einsum("fn,fnkc,ng->fgck", h, (dg[1:] - dg[:-1])[..., [0, 2]], self.hot)
            Js[..., 0, S["belt"].start] = Js[..., 1, S["belt"].start + 1] = -1 / fps
        both = (on[1:] * on[:-1]).sqrt()[..., None].expand(-1, -1, 2).reshape(F - 1, -1)
        R.pair("slide", r3.reshape(F - 1, -1), -a, b, weight * both / (slide * 24 / fps) ** 2, Js.reshape(F - 1, 2 * G, shared))
        # Once the body and belt have been fitted, also keep contact through
        # changes of patch. The heel, ball and toes share the load continuously.
        if S is None:
            for side in range(len(SIDES)):
                points = self.group // len(PARTS) == side
                load = on[:, side * len(PARTS) : (side + 1) * len(PARTS)].amax(1)
                pressure = (load[:-1] * load[1:]).sqrt()
                if not pressure.any():
                    continue
                drift, before, after = support_step(X[:, points], J[:, points], belt / fps)
                R.pair("rolling contact", drift, before, after, weight * pressure[:, None].expand(-1, 2) / (slide * 24 / fps) ** 2)
        k = both > 0.99
        return {"slide_mm": float(r3.reshape(F - 1, -1)[k].abs().mean() * 1000) if k.any() else 0.0, "height_mm": float(((r - 0) * on).abs().sum() / on.sum().clamp_min(1) * 1000), "deepest_mm": float(-X[..., 1].min() * 1000)}

    def stay(self, R: Rows, p: dict, on: np.ndarray, fps: float, weight: float, shared: int, S: dict | None = None, *, place: float = 0.0012, least: float = 1.0) -> dict:
        """Whoever stands for a second or longer does not drift either: from one picture to the next that is too little to notice, in ten seconds it is a centimetre."""
        X, J, dg = self.where(p, True)
        F, N, K = J.shape[:3]
        runs = []
        for g in range(len(self.names)):
            e = np.flatnonzero(np.diff(np.r_[0, (np.asarray(on)[:, g] > 0.99).astype(int), 0]))
            runs += [(g, a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= least * fps]
        if not runs:
            return {}
        off = []
        for g in sorted({q[0] for q in runs}):
            c = self.group == g
            C, A, B = X[:, c].mean(1)[:, [0, 2]], J[:, c].mean(1)[..., [0, 2]].transpose(1, 2), dg[:, c].mean(1)[..., [0, 2]].transpose(1, 2)
            for q, a, b in runs:
                if q != g:
                    continue
                r = C[a:b] - C[a:b].mean(0)
                Js = torch.zeros(b - a, 2, shared, dtype=D)
                if S:
                    Js[..., S["grow"]] = B[a:b] - B[a:b].mean(0)
                R.add("stay", r, A[a:b], torch.full((b - a, 2), weight * 24 / fps / place**2, dtype=D), Js, slice(a, b))
                off.append(float(r.norm(dim=1).max()))
        return {"drift_mm": round(max(off) * 1000, 1)}

    def judge(self, p: dict, on: np.ndarray, ground: np.ndarray, fps: float) -> dict:
        """How far a standing foot creeps over the ground from landing to leaving, how high it floats and how deep it goes, in millimetres."""
        X = self.where(p)
        s = self.share(X[..., 1])
        h = 0.5 * (s[1:] + s[:-1])
        step = (torch.einsum("fn,fnc,ng->fgc", h, X[1:] - X[:-1], self.hot)[..., [0, 2]]).numpy() - (ground if ground.ndim == 1 else ground[: len(X) - 1, None]) / fps
        low = ((s * X[..., 1]) @ self.hot).numpy()
        worst = [0.0]
        for c in range(on.shape[1]):
            e = np.flatnonzero(np.diff(np.r_[0, on[:, c].astype(int), 0]))
            for a, b in zip(e[::2], e[1::2]):
                if b - a > 2:
                    way = np.cumsum(step[a : b - 1, c], 0)
                    worst.append(np.linalg.norm(way - way.mean(0), axis=1).max() * 1000)
        any_foot = on.any(1)
        return {"creep_mm": round(float(max(worst)), 2), "float_mm": round(float(max(0.0, low[on].max()) * 1000) if on.any() else 0.0, 2), "deepest_mm": round(float(-min(0.0, float(X[..., 1].min())) * 1000), 1), "stands": round(float(any_foot.mean()), 2)}
