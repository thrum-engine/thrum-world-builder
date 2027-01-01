"""Takes ripples out of a solved pose that are finer than the skin's points can show.

Where a pose squeezes thin skin, as on top of a raised shoulder, the solve lets it buckle from one point to the next. Real skin there lies on
muscle that thickens evenly. A ripple stands out and in by turns from one point to the next; a bend keeps to one side over a stretch. Only what
alternates is eased out, against the way the resting sculpt has each point among its neighbours. Closed creases, whose two sides touch, are left alone.
In armpit and groin the sculpt itself is crumpled, out of sight as long as the limb hangs. Skin unfolds when the limb is lifted, so there nothing of
the sculpt's own roughness is kept.

A short neck has nowhere to go when its shoulder comes up, and the solve folds its skin right over. Where the bones alone would have kept that skin
the right way round, `calm` goes back towards them just far enough to unfold it.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import rig
from .anatomy import Chart, Layers, normals, ramp, smooth
from .core import Core
from .subject import ARM, LEG, SIDES


class Fair:
    def __init__(self, ch: Chart, lay: Layers) -> None:
        if lay.carry is None:
            raise ValueError("Solve the skin binding with Solid(ch, lay) before smoothing the poses")
        self.ch, top, x = ch, ch.top, ch.sub.x
        t, names = rig.skeleton(ch)
        self.core = Core(t | rig.bind(ch, lay.carry, x, names) | dict(rest=rig.four(x)), shapes=0, live=0)
        near = top.neighbours.tocsr()
        many = np.asarray(near.sum(1)).ravel()
        self.off = (sparse.identity(len(x)) - sparse.diags(1 / many) @ near).tocsr()  # how far a point stands off its neighbours' middle
        i, j = top.edges.T
        far = np.linalg.norm(x[i] - x[j], axis=1)
        self.edge = (np.bincount(i, far, len(x)) + np.bincount(j, far, len(x))) / many
        stand = self.off @ x
        ball = np.zeros(len(x))
        for side in SIDES:
            for chain in (ARM, LEG):
                limb = top.carried(*[side + k for k in chain])
                ball = np.maximum(ball, 4 * limb * (1 - limb))
        ball, own = np.clip(1.5 * smooth(top, ball, 3), 0, 1), stand - smooth(top, stand, 4)
        self.stand, self.rest = stand - ball[:, None] * own, stand
        # Skin that is crumpled at rest and may unfold: a pucker there is several points wide.
        self.loose = np.clip(2 * smooth(top, ball * ramp(0.04, 0.12, np.linalg.norm(own, axis=1) / self.edge), 5), 0, 1)[:, None]
        head = top.carried("Head", "Jaw", "EyeLeft", "EyeRight")
        fine = top.carried(*[n for n in top.names if "Hand" in n], "LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")
        self.neck = top.carried("Neck", "Head", "Jaw")
        self.still = self._over(x, Rotation.identity(len(x)))
        self.free = ramp(0.6, 0.2, smooth(top, head + fine, 3))  # hands, feet and face have points enough

    def __call__(self, offset: np.ndarray, turns: np.ndarray, times: int = 36) -> np.ndarray:
        """`offset`, as bake.py leaves it, with the ripples gone."""
        top, x = self.ch.top, self.ch.sub.x
        self.core.pose(turns, self.ch.sub.pivot[0])
        goal, q = self.core.goal[:, :3].astype(float), Rotation.from_quat(self.core.spin)
        p = goal + q.apply(offset)
        want = q.apply(self.stand)
        # Skin that lies as it does at rest stays as it is, crumpled or not.
        bent = smooth(top, ramp(0.01, 0.06, np.linalg.norm(self.off @ p - q.apply(self.rest), axis=1) / self.edge), 3)
        open_ = np.clip(2 * bent, 0, 1) * (1 - np.clip(1.5 * smooth(top, self._shut(p), 1), 0, 1))
        w = None
        for k in range(times):
            e = self.ripple(p, want)
            if k % 6 == 0:
                w = ramp(0.03, 0.10, np.linalg.norm(e, axis=1) / self.edge) * self.free
                w = (np.clip(1.6 * smooth(top, w, 3), 0, 1) * open_)[:, None]
            p = p - 0.6 * w * e
        return self.calm(goal, q, q.inv().apply(p - goal))

    def calm(self, goal: np.ndarray, q: Rotation, off: np.ndarray, times: int = 14) -> np.ndarray:
        """`off`, less of it where it turns skin of the neck over that lay right without it."""
        top, tris = self.ch.top, self.ch.top.tris
        # Where bones alone fold skin over or press it against other skin they are no better, and where the solve moved it far they are wrong.
        poor = np.zeros(len(off))
        own = self._over(goal, q)
        poor[tris[own & ~self.still].ravel()] = 1
        fit = (smooth(top, np.maximum(poor, self._shut(goal)), 6) < 0.1) & (self.neck > 0.05)
        near = smooth(top, ramp(0.030, 0.022, np.linalg.norm(off, axis=1)), 3)
        keep, best = np.ones(len(off)), (1 << 30, None)
        for _ in range(times):
            bad = self._over(goal + q.apply(keep[:, None] * off), q) & ~own & fit[tris].all(1)
            if bad.sum() < best[0]:
                best = (bad.sum(), keep)
            if not bad.any():
                break
            w = np.zeros(len(off))
            w[tris[bad].ravel()] = 1
            keep = np.clip(np.minimum(keep, smooth(top, keep, 1)) - 0.2 * near * np.clip(2.5 * smooth(top, w, 5), 0, 1), 0, 1)
        return best[1][:, None] * off

    def _over(self, p: np.ndarray, q: Rotation) -> np.ndarray:
        """Triangles that face away from where their own points face."""
        a, b, c = p[self.ch.top.tris].transpose(1, 0, 2)
        f = np.cross(b - a, c - a)
        return ((f * q.apply(self.ch.n)[self.ch.top.tris].sum(1)).sum(1) < 0) & ((f * f).sum(1) > 4e-14)

    def ripple(self, p: np.ndarray, want: np.ndarray) -> np.ndarray:
        """How far each point stands off its neighbours, beyond rest and beyond what the skin around it does too."""
        d = self.off @ p - want
        near = smooth(self.ch.top, d, 4)
        return d - near - self.loose * (smooth(self.ch.top, near, 12) - near)

    def _shut(self, p: np.ndarray) -> np.ndarray:
        """1 for points that lie against skin from somewhere else on the body."""
        x, n = self.ch.sub.x, normals(p, self.ch.top.tris)
        out = np.zeros(len(p))
        i, j = cKDTree(p).query_pairs(0.009, output_type="ndarray").T
        ok = (np.linalg.norm(x[i] - x[j], axis=1) > 0.03) & ((n[i] * n[j]).sum(1) < -0.2)
        out[i[ok]] = out[j[ok]] = 1
        return out
