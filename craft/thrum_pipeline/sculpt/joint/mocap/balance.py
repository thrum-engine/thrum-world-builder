"""Weight. The push of the floor has to pass through a foot that stands on it.

A picture hardly shows whether somebody leans toward the camera by five degrees, but five degrees more and she would fall over. So the body's weight is
worked out from its own shape, bone by bone, and the point on the floor through which weight and acceleration press must lie inside the standing soles.
The same rule gives planned movements, such as the way into a walk, the lean and the shift of weight that make them look heavy.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull, cKDTree

from .feet import Feet
from .rig import HOME, Body
from .solve import D, Moves, Rows

G = 9.81


def inside(v: np.ndarray, f: np.ndarray, cell: float = 0.02) -> np.ndarray:
    """Points evenly spread through the body: upright lines through it, filled between where they enter and where they leave."""
    lo, hi = v.min(0), v.max(0)
    a, b, c = (v[f[:, k]][:, [0, 2]] for k in range(3))
    ya, yb, yc = (v[f[:, k], 1] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    out = []
    for x in np.arange(lo[0] + cell / 3, hi[0], cell):
        near = np.flatnonzero((np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0]) <= x) & (np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0]) > x) & (np.abs(area) > 1e-12))
        for z in np.arange(lo[2] + cell / 3, hi[2], cell):
            u = ((b[near, 0] - x) * (c[near, 1] - z) - (b[near, 1] - z) * (c[near, 0] - x)) / area[near]
            w = ((c[near, 0] - x) * (a[near, 1] - z) - (c[near, 1] - z) * (a[near, 0] - x)) / area[near]
            t = 1 - u - w
            k = near[(u >= 0) & (w >= 0) & (t >= 0)]
            if len(k) < 2:
                continue
            q = (u >= 0) & (w >= 0) & (t >= 0)
            y = u[q] * ya[k] + w[q] * yb[k] + t[q] * yc[k]
            o = np.argsort(y)
            wind = np.cumsum(np.sign(area[k])[o])
            full = np.abs(wind) > 0.5
            for y0, y1, s in zip(y[o][:-1], y[o][1:], full[:-1]):
                if s and y1 - y0 < 1.0:
                    out += [(x, h, z) for h in np.arange(np.ceil(y0 / cell) * cell, y1, cell)]
    return np.array(out)


class Balance:
    def __init__(self, body: Body, m: Moves, feet: Feet) -> None:
        self.m, self.feet = m, feet
        self.leap = 0.12  # seconds without any touch that count as a leap; less may be a contact that was missed, unless the film was seen to show leaps
        self.even = 0.12  # how far the push of the floor strays from the weight in somebody who walks or stands, in body weights
        cache = HOME / "body" / f"{body.who}_weight.npz"
        if not cache.is_file() or str(np.load(cache)["sha"]) != body.sha:
            x = inside(body.v, body.f)
            i = cKDTree(body.v).query(x)[1]
            share, at = np.zeros(len(body.names)), np.zeros((len(body.names), 3))
            # Lungs are light, so the chest weighs less for its size.
            chest = np.isin(np.array(body.names)[body.j[i, body.w[i].argmax(1)]], ("Spine1", "Spine2"))
            for k in range(4):
                w = body.w[i, k] * np.where(chest, 0.86, 1.0)
                np.add.at(share, body.j[i, k], w)
                np.add.at(at, body.j[i, k], w[:, None] * x)
            np.savez(cache, sha=body.sha, share=share / share.sum(), at=at / np.maximum(share, 1e-9)[:, None], litres=len(x) * 0.02**3 * 1000)
        d = np.load(cache)
        self.litres = float(d["litres"])
        k = np.flatnonzero(d["share"] > 1e-6)
        self.j, self.w, self.x = torch.as_tensor(k), torch.as_tensor(d["share"][k]), torch.as_tensor(d["at"][k])
        self.held = None  # how much of the weight something else than the floor carries in each picture, see seat.py
        # People keep their balance with feet, hips and trunk. Arms and head weigh what they weigh, but nobody walks with an arm held out for it.
        self.may = torch.ones(m.size, dtype=D)
        for name, i in m.slot.items():
            if any(s in name for s in ("Shoulder", "Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Pinky", "Neck", "Head", "Jaw")):
                self.may[i] = 0

    def heart(self, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """The middle of all weight (F, 3), and what moves it (F, K, 3)."""
        F, n = len(p["P"]), len(self.j)
        X, J, _ = self.m.rows(p, torch.arange(F), self.x[None].expand(F, n, 3), self.j[None].expand(F, n), self.w[None].expand(F, n))
        return X, J

    def stir(self, p: dict, fps: float) -> float:
        """How hard her weight is pushed up and down as the pictures show it, before any rule about weight had its say; body weights."""
        y = self.heart(p)[0][:, 1].numpy()
        a = np.diff(gaussian_filter1d(y, 0.7, mode="nearest"), 2) * fps**2 / G
        return float(np.sqrt(np.mean(np.sort(a**2)[: max(1, int(0.97 * len(a)))])))

    def bounce(self, stir: float) -> None:
        """Whoever bounces that much runs or hops, even where the pictures are too few to show both feet off the ground: nothing may press that flat."""
        self.even = float(np.clip(stir, 0.12, 0.8))
        if stir > 0.45:
            self.leap = min(self.leap, 0.07)

    def press(self, p: dict, on: np.ndarray, fps: float, rush: np.ndarray | None = None):
        """Where the floor pushes back (F-2, 2), and where it can: the middle of the standing soles, how far they reach each way, and the nearest place in them."""
        c, J = self.heart(p)
        # How hard the floor pushes just now, in body weights: more while the body is caught, nothing while it flies.
        y = c[:, 1].numpy()
        push = 1 + gaussian_filter1d((y[:-2] - 2 * y[1:-1] + y[2:]) * fps**2 / G, max(0.4, 0.025 * fps), mode="nearest")
        push = torch.as_tensor(push.clip(0.2, 5.0))[:, None]
        k = c[1:-1, 1:2] / (G * push) * fps**2
        way = c[:, [0, 2]]
        z = (1 + 2 * k) * way[1:-1] - k * (way[:-2] + way[2:])
        if rush is not None:  # the ground itself speeds up under a body that is shown on the spot
            z = z - k / fps**2 * torch.as_tensor(rush[1:-1], dtype=D)
        X, S, _ = self.feet.where(p, True)
        low = self.feet.share(X[..., 1]).numpy()
        X, group, at = X.numpy()[..., [0, 2]], self.feet.group.numpy(), z.numpy()
        # Weight goes from one patch to the next within about an eighth of a second, not from one picture to the next.
        n = max(1, int(round(0.06 * fps)))
        e = np.vstack([on[:1]] * n + [on] + [on[-1:]] * n).astype(float)
        load = np.stack([np.convolve(e[:, q], np.hanning(2 * n + 3)[1:-1] / np.hanning(2 * n + 3).sum(), "valid") for q in range(on.shape[1])], 1)
        mid, wide, near, stands, part = np.zeros_like(at), np.tile(np.eye(2), (len(at), 1, 1)), at.copy(), np.zeros(len(at), bool), np.zeros((len(at), len(group)))
        for t in range(len(at)):
            w = low[t + 1] * load[t + 1][group]
            if w.sum() < 0.2:
                continue
            stands[t] = True
            w = part[t] = w / w.sum()
            mid[t] = w @ X[t + 1]
            d = X[t + 1] - mid[t]
            wide[t] = 0.6 * (d * w[:, None]).T @ d + 0.015**2 * np.eye(2)
            touch = np.isin(group, np.flatnonzero(on[t : t + 3].any(0))) & (low[t + 1] > 1e-3)
            if touch.sum() > 2:
                near[t] = closest(X[t + 1][touch], at[t])
        flies = np.stack([load[t : t + 3].sum(1).max() < 0.05 for t in range(len(at))]) if len(at) else np.zeros(0, bool)
        for a, b in flights(on, max(4 if self.leap > 0.1 else 3, int(self.leap * fps))):
            flies[a : b - 2] = True
        step = torch.einsum("fn,fnkc->fkc", torch.as_tensor(part), S[1:-1][..., [0, 2]])  # whoever moves the feet moves the target
        return c, (J, step, push, flies), k, z, torch.as_tensor(mid), torch.as_tensor(wide), torch.as_tensor(near), stands

    def rows(self, R: Rows, p: dict, on: np.ndarray, fps: float, weight: float, shared: int, rush: np.ndarray | None = None) -> dict:
        c, (J, step, push, flies), k, z, mid, wide, near, stands = self.press(p, on, fps, rush)
        J, step = J * self.may[:, None], step * self.may[:, None]
        A = J[..., [0, 2]].transpose(1, 2)
        on_ = torch.as_tensor(stands, dtype=D)[:, None]
        L = torch.linalg.inv(torch.linalg.cholesky(wide))
        r = (L @ (z - mid)[..., None])[..., 0]
        far = r.norm(dim=1, keepdim=True)
        w = weight * on_ * push**2 / (1 + (far / 12) ** 2)  # not while the first guess is wild
        own = torch.ones_like(w) if self.held is None else torch.as_tensor(1 - self.held[1:-1], dtype=D)[:, None] ** 2
        w = w * own
        q = k[..., None]
        R.triple("weight", r, -q * L @ A[:-2], L @ ((1 + 2 * q) * A[1:-1] - step.transpose(1, 2)), -q * L @ A[2:], w.expand(-1, 2))
        # Up and down: nothing holds a body in the air, and on the ground the floor pushes about a sixth more or less than the weight in walking, twice as much in running.
        a = fps**2 / G
        y, U, air = c[:, 1], J[..., 1][:, None], torch.as_tensor(flies, dtype=D)[:, None]
        usual, spread = (torch.as_tensor(q, dtype=D)[:, None] for q in load(flies, fps, self.even))
        R.triple("rise", (a * (y[:-2] - 2 * y[1:-1] + y[2:]))[:, None] + air - (1 - air) * usual, a * U[:-2], -2 * a * U[1:-1], a * U[2:], min(1.0, weight) * own * (air * 60 + (1 - air) / spread**2))
        e = ((z - near).norm(dim=1) * own[:, 0])[torch.as_tensor(stands)]
        return {"falls_mm": round(float(e.mean() * 1000), 1) if len(e) else 0.0}

    def slow(self, p: dict, on: np.ndarray, fps: float) -> dict:
        """How much too slow a film runs, from the way she falls in it: nobody falls slower than gravity has it. Empty for a film in which nobody flies."""
        y, top, low, high = self.heart(p)[0][:, 1].numpy(), [], [], 0.0
        for a, b in flights(on, 4):
            if b - a > 5:  # the first and the last picture may still have touched
                a, b = a + 1, b - 1
            t = np.arange(a, b) / fps
            t = t - t.mean()
            A = np.column_stack([np.ones_like(t), t, -0.5 * t * t])
            c, *_ = np.linalg.lstsq(A, y[a:b], rcond=None)
            top.append(c[2])
            low.append((A[:, 2] - A[:, 2].mean()) @ (A[:, 2] - A[:, 2].mean()))
            high = max(high, y[a:b].max() - max(y[a], y[b - 1]))
        if not top:
            return {}
        pull = float(np.average(top, weights=low))
        if pull < (0.7 if high > 0.10 else 1.5):  # nobody hangs in the air: a foot stood there that was not seen to, unless she clearly rises and falls again
            return {}
        return {"flights": len(top), "falls_m_s2": round(pull, 2), "rate": float(np.clip(np.sqrt(G / max(pull, 0.6)), 0.8, 3.5))}

    def judge(self, p: dict, on: np.ndarray, fps: float, rush: np.ndarray | None = None) -> dict:
        """How far outside the standing soles the floor would have to push."""
        _, (_, _, push, _), _, z, _, _, near, stands = self.press(p, on, fps, rush)
        stands = stands & (push[:, 0].numpy() > 0.6)  # a foot that hardly presses may press anywhere
        if self.held is not None and len(self.held) == len(on):
            stands = stands & (self.held[1:-1] < 0.05)
        e = (z - near).norm(dim=1).numpy()[stands] * 1000
        return {"outside_mm": round(float(e.mean()), 1), "worst_mm": round(float(np.quantile(e, 0.98)), 1), "outside_share": round(float((e > 15).mean()), 2)} if len(e) else {}


def flights(on: np.ndarray, least: int = 3) -> list[tuple[int, int]]:
    """From which picture to which nothing of her touches the ground."""
    e = np.flatnonzero(np.diff(np.r_[0, (~np.asarray(on).any(1)).astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b - a >= least and a > 0 and b < len(on)]


def load(flies: np.ndarray, fps: float, even: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """How much more than her weight the floor carries as a rule, and how far that may be off, in body weights. Whoever flies has to be caught and thrown up again:
    the shorter the time on the ground, the harder. Whoever stands or walks is carried evenly."""
    usual, spread = np.zeros(len(flies)), np.full(len(flies), even)
    e = np.flatnonzero(np.diff(np.r_[1, flies.astype(int), 1]))
    if not flies.any():
        return usual, spread
    for a, b in zip(e[::2], e[1::2]):  # on the ground
        before = next((q for q in range(a - 1, -1, -1) if not flies[q]), -1)
        after = next((q for q in range(b, len(flies)) if not flies[q]), len(flies))
        air = [a - 1 - before if a > 0 else None, after - b if b < len(flies) else None]
        known = [q for q in air if q is not None]
        if b - a <= 0.5 * fps:
            usual[a:b], spread[a:b] = (np.mean(known) if known else 0) / (b - a), 0.8
        else:  # a long stand between: only its ends are pushed
            n = int(0.4 * fps)
            if air[0] is not None:
                spread[a : a + n] = 0.8
            if air[1] is not None:
                spread[b - n : b] = 0.8
    return usual, spread


def closest(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The place in the hull of flat points q that is nearest to x."""
    try:
        h = q[ConvexHull(q).vertices]
    except Exception:  # all in one line
        return q[np.linalg.norm(q - x, axis=1).argmin()]
    a, b = h, np.roll(h, -1, 0)
    d = b - a
    if (d[:, 0] * (x[1] - a[:, 1]) - d[:, 1] * (x[0] - a[:, 0]) >= 0).all():
        return x
    t = (((x - a) * d).sum(1) / np.maximum(1e-12, (d * d).sum(1))).clip(0, 1)
    s = a + t[:, None] * d
    return s[np.linalg.norm(s - x, axis=1).argmin()]
