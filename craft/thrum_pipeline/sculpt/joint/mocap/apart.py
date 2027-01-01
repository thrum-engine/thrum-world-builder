"""Arms and hands stay outside the trunk and the legs. The filmed person's hips are not quite ours, so an arm that brushes hers can end up inside ours.

Near the armpit skin always lies on skin. From the elbow down there must be room for a shirt, or the cloth is caught between arm and trunk and climbs."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from .rig import FINGERS, SIDES, Body
from .solve import D, Moves, Rows


BESIDE, BENT = 0.015, 14 * np.pi / 180  # the armpit holds the weight of a hanging arm this far out, and its elbow is never quite straight


def hanging(m: Moves, p: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where the weight of each arm is, seen from its shoulder (F, 2, 3), what moves it (F, 2, unknowns, 3), and how much the arm hangs instead of being held up (F, 2)."""
    P, at, F = m.pivot, m.body.at, len(p["P"])
    x, j = [], []
    for s in SIDES:
        a, e, h, k = (at[s + n] for n in ("Arm", "ForeArm", "Hand", "HandMiddle1"))
        x += [P[a], P[a] + 0.44 * (P[e] - P[a]), P[e] + 0.43 * (P[h] - P[e]), P[k]]
        j += [a, a, e, h]
    x, j = torch.stack(x), torch.as_tensor(j)
    X, J, _ = m.rows(p, torch.arange(F)[:, None].expand(-1, 8), x[None].expand(F, -1, -1), j[None, :, None].expand(F, -1, 1), torch.ones(F, 8, 1, dtype=D))
    share = torch.tensor([-1.0, 0.56, 0.32, 0.12], dtype=D)
    c, Jc = torch.einsum("n,fsnc->fsc", share, X.reshape(F, 2, 4, 3)), torch.einsum("n,fsnkc->fskc", share, J.reshape(F, 2, 4, -1, 3))
    elbow, wrist = (torch.stack([p["P"][:, at[s + n], 1] for s in SIDES], 1) for n in ("ForeArm", "Hand"))
    return c, Jc, torch.sigmoid((elbow - wrist - 0.12) / 0.025)


def let_hang(R: Rows, m: Moves, p: dict, th: torch.Tensor, still: torch.Tensor) -> None:
    """The arms of somebody who stands there and does nothing with them: their weight under the shoulders, as far as hips and shirt let them. The films' own arms
    are read a few degrees off, and our hips are not hers, which leaves the hands in the air beside the thighs. `still` (F, 2): how much this counts for each arm."""
    c, Jc, low = hanging(m, p)
    side = torch.tensor([1.0, -1.0], dtype=D)
    w = low * still
    R.add("hang", c[..., 0] - side * BESIDE, Jc[..., 0], w / 0.008**2)
    R.add("hang before", c[..., 2] - 0.010, Jc[..., 2], w / 0.020**2)
    k = [m.slot[s + "ForeArm bend"] for s in SIDES]
    A = torch.zeros(len(th), 2, th.shape[1], dtype=D)
    A[:, [0, 1], k] = 1
    R.add("elbow", th[:, k] - BENT, A, w / (6 * np.pi / 180) ** 2)


class Apart:
    def __init__(self, body: Body, m: Moves, *, shins: bool = False) -> None:
        self.m = m
        lead = np.array([body.names[i] for i in body.j[np.arange(len(body.v)), body.w.argmax(1)]])
        limb, gap = [], []
        for s in SIDES:
            a, b = body.pivot[body.at[s + "Arm"]], body.pivot[body.at[s + "ForeArm"]]
            along = (body.v - a) @ (b - a) / ((b - a) @ (b - a))
            upper = np.char.startswith(lead, s + "Arm") & (along > 0.55)
            lower = np.char.startswith(lead, s + "ForeArm") | np.char.startswith(lead, s + "Hand")
            hand = np.char.startswith(lead, s + "Hand")
            for k, g in ((upper, -0.004 + 0.010 * ((along - 0.55) / 0.35).clip(0, 1)), (lower, np.where(hand, 0.003, 0.006))):
                i = np.flatnonzero(k)
                limb.append(i), gap.append(g[i])
        self.limb, self.gap = np.concatenate(limb), np.concatenate(gap)
        self.room = np.zeros(len(body.v))
        self.room[self.limb] = self.gap
        self.free: np.ndarray | None = None  # pictures × sides: metres by which a hand may lie deeper, because it is meant to touch, see touch.py
        self.arms = torch.zeros(m.size, dtype=D)  # what gives way is the arm, and not the trunk or the leg it meets
        self.arms[[k for n, k in m.slot.items() if n.startswith(tuple(s + q for s in SIDES for q in ("Shoulder", "Arm", "ForeArm", "Hand", *FINGERS)))]] = 1
        self.hand = [np.isin(self.limb, np.flatnonzero(np.char.startswith(lead, s + "Hand"))) for s in SIDES]
        self.core = np.flatnonzero(np.char.startswith(lead, "Spine") | (lead == "Hips") | (np.char.find(lead, "UpLeg") >= 0))
        self.core = self.core[(body.v[self.core, 1] < body.pivot[body.at["LeftArm"]][1] - 0.07)]

        if shins:
            # At the depth of a squat the forearm passes the knee and shin.
            # Ending the contact surface on the thigh gives an open boundary.
            self.core = np.union1d(self.core, np.flatnonzero(
                (np.char.find(lead, "Leg") >= 0) | (np.char.find(lead, "Foot") >= 0)))

    def find(self, x: np.ndarray, n: np.ndarray, most: int = 48):
        """For every picture the limb points that are deepest inside: limb point, core point, how deep (F, most), 0 where there is none."""
        F = len(x)
        a, b, r = np.zeros((F, most), int), np.zeros((F, most), int), np.zeros((F, most))
        for f in range(F):
            d, i = cKDTree(x[f, self.core]).query(x[f, self.limb], distance_upper_bound=0.09)
            ok = np.flatnonzero(np.isfinite(d))
            c = self.core[i[ok]]
            depth = ((x[f, self.limb[ok]] - x[f, c]) * n[f, c]).sum(1) - self.gap[ok]
            if self.free is not None and len(self.free) == F:
                for i_, free in enumerate(self.free[f]):
                    depth[self.hand[i_][ok]] += free
            k = ok[depth < 0]
            if len(k):
                depth = depth[depth < 0]
                o = np.argsort(depth)[:most]
                a[f, : len(o)], b[f, : len(o)], r[f, : len(o)] = self.limb[k[o]], self.core[i[k[o]]], depth[o]
        return a, b, r

    def rows(self, R: Rows, p: dict, shared: int, weight: float = 1.0, sigma: float = 0.003) -> dict:
        x, n = p.get("skin") or self.m.skin(p)
        a, b, r = self.find(x.numpy(), n.numpy())
        F, N = r.shape
        ff = torch.arange(F)[:, None].expand(-1, N)
        T = torch.as_tensor
        _, Ja, _ = self.m.rows(p, ff, self.m.v[T(a)], self.m.j[T(a)], self.m.w[T(a)])
        _, Jb, _ = self.m.rows(p, ff, self.m.v[T(b)], self.m.j[T(b)], self.m.w[T(b)])
        A = torch.einsum("fnkc,fnc->fnk", Ja - Jb, n[ff, T(b)]) * self.arms
        w = weight * T((r < 0).astype(float)) / sigma**2 / 4
        R.add("apart", T(r), A, w, torch.zeros(F, N, shared, dtype=D))
        return {"inside_mm": round(float(-r.min() * 1000), 1)}

    def round(self, p: dict, fps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """A hand whose way leads through her hip goes round it, outward. Left to the nearest way out it would stop before the widest place and dart past. Where each hand is asked to be (F, 2, 3), the level
        direction along her skin there, and how much that counts (F, 2)."""
        x, n = self.m.skin(p)
        a, _, r = self.find(x.numpy(), n.numpy())
        into = np.stack([((r < -0.003) & np.isin(a, self.limb[h])).any(1) for h in self.hand], 1).astype(float)
        if not into.any():
            return None
        k = np.hanning(2 * int(0.12 * fps) + 3)[1:-1]
        wide = maximum_filter1d(into, 2 * int(0.2 * fps) + 1, axis=0, mode="nearest")
        w = np.stack([np.convolve(np.pad(wide[:, i], len(k) // 2, mode="edge"), k / k.sum(), "valid") for i in (0, 1)], 1)
        hands = p["P"][:, [self.m.body.at[s + "Hand"] for s in SIDES]]
        out = (hands - p["P"][:, self.m.body.at["Hips"], None]) * torch.tensor([1.0, 0.0, 1.0], dtype=D)
        out = out / out.norm(dim=-1, keepdim=True).clamp_min(0.05)
        return hands.clone(), torch.stack([out[..., 2], 0 * out[..., 1], -out[..., 0]], -1), torch.as_tensor(w, dtype=D)

    def past(self, R: Rows, p: dict, way: tuple[torch.Tensor, torch.Tensor, torch.Tensor], sigma: float = 0.006) -> None:
        there, along, w = way
        j, F = torch.as_tensor([self.m.body.at[s + "Hand"] for s in SIDES]), len(there)
        X, J, _ = self.m.rows(p, torch.arange(F)[:, None].expand(-1, 2), self.m.pivot[j][None].expand(F, -1, -1), j[None, :, None].expand(F, -1, 1), torch.ones(F, 2, 1, dtype=D))
        R.add("past", ((X - there) * along).sum(-1), torch.einsum("fnkc,fnc->fnk", J, along), w / sigma**2)

    def judge(self, p: dict) -> dict:
        x, n = self.m.skin(p)
        a, _, r = self.find(x.numpy(), n.numpy(), 400)
        deep = np.where(r < 0, r + self.room[a], 1.0).min(1)  # skin against skin
        return {"arm_inside_mm": round(float(max(0.0, -deep.min() * 1000)), 1), "pictures_inside": round(float((deep < -0.006).mean()), 2), "too_close_mm": round(float(-r.min() * 1000), 1)}
