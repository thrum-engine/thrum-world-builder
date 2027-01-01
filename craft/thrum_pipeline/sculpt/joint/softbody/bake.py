"""Shapes of bent joints and working muscles, solved once from fat, muscle, bone and skin, and stored as offsets of the resting body.

Between skin and bone lie two layers of tetrahedra: fat under the skin, muscle under the fat. The bones are put in a pose, each muscle
gets the length its path now has, and the flesh finds its rest: fat and muscle keep their volume, skin resists being stretched and slides
over what is below, and folded parts press against each other instead of passing through. What is left over from plain dual quaternion
skinning becomes a shape that the page blends in.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import rig
from .anatomy import KINDS, MUSCLES, SKIN, Chart, Layers, curve, prisms, ramp, smooth, turn
from .core import Core, native
from .subject import ARM, LEG, SIDES, areas, normals, unit

# Slow deformation, so softer than the wobble in rig.py. Pascals. P: fat 0.4 to 1 kPa, muscle at rest 2 to 5 kPa under slow load.
FAT, MUSCLE, KEEP = 600.0, 2500.0, 0.487  # shear stiffness of each, and Poisson's ratio
HOLLOW = 0.4  # Poisson's ratio in the hollow of elbow and knee. The pad of fat there slips away between the muscles, further than these layers can follow. G
SLIDE = 0.4  # share of fat's shear stiffness left once the loose layer under the skin is counted, so that skin glides over what is below. G
BURSA = 0.03  # share of the hold that remains along bare bone, where a bursa lets skin glide, and in the hollows, where muscles slide along the bone. G
SKIN_PULL, SLACK = 45e3 * SKIN, 0.2  # N/m: how skin resists stretch, and what is left of that when it is let loose
STIFF = 45.0  # N/m against folds finer than the points can show
HELD = 4e6  # Pa/m, how firmly flesh is fixed to bone
TOUCH = 3e6  # Pa/m, flesh against flesh


def _energy():
    lib = ctypes.CDLL(str(native(Path(__file__).with_name("solve.rs"))))
    lib.energy.restype = ctypes.c_double
    p, z = ctypes.c_void_p, ctypes.c_size_t
    lib.energy.argtypes = [z, p, z, p, p, p, p, p, z, p, p, p, ctypes.c_double, ctypes.c_double, p, p]
    return lib.energy


class Solid:
    """The body as layers of tetrahedra, ready to be solved in any pose."""

    def __init__(self, ch: Chart, lay: Layers) -> None:
        self.ch, self.lay, top = ch, lay, ch.top
        x, n = ch.sub.x, len(ch.sub.x)
        self.n = n
        self.X = np.vstack([x, x + lay.inward * lay.fat[:, None], x + lay.inward * lay.deep[:, None]])
        self.area = areas(x, top.tris)
        self.face = top.carried("Head", "Jaw", "EyeLeft", "EyeRight")
        free = self.face < 0.98
        t = np.sort(top.tris[free[top.tris].any(1)], 1)
        a, b, c = t.T
        tet, layer = [], []
        for k in (0, 1):
            u, v = k * n, (k + 1) * n
            tet += [np.stack([a + u, b + u, c + u, c + v], 1), np.stack([a + u, b + u, c + v, b + v], 1), np.stack([a + u, b + v, c + v, a + v], 1)]
            layer += [np.full(3 * len(t), k)]
        tet, layer = np.vstack(tet), np.concatenate(layer)
        P = self.X
        D = np.stack([P[tet[:, i]] - P[tet[:, 0]] for i in (1, 2, 3)], 2)
        # Which way each piece is wound in the resting body.
        whole = np.concatenate([self._good(top, free, x, 0), self._good(top, free, x, 1)])
        flip = np.linalg.det(D) < 0
        tet[flip] = tet[flip][:, [0, 2, 1, 3]]
        D[flip] = D[flip][:, :, [1, 0, 2]]
        vol = abs(np.linalg.det(D)) / 6
        longest = np.max([np.linalg.norm(P[tet[:, i]] - P[tet[:, j]], axis=1) for i in range(4) for j in range(i)], axis=0)
        good = whole & (vol > 0.004 * longest**3 / 6)
        self.tet, self.layer = tet[good].astype(np.uint32), layer[good]
        self.vol, self.inv0 = vol[good].astype(np.float32), np.linalg.inv(D[good])
        pad = np.ones(n)
        for side in SIDES:
            pad += 7 * top.carried(side + "Foot", side + "ToeBase") * ramp(-0.2, -0.7, ch.n[:, 1]) + 3 * top.carried(side + "Hand", *[m for m in top.names if m.startswith(side + "Hand")])
        soft = pad[self.tet % n].mean(1)
        keep = KEEP + (HOLLOW - KEEP) * np.clip(1.5 * self._hollow(0.22)[self.tet % n].mean(1), 0, 1)
        self.lam = 2 * np.where(self.layer == 0, FAT, MUSCLE) * soft * keep / (1 - 2 * keep)
        self.mu = np.where(self.layer == 0, FAT * SLIDE, MUSCLE) * soft
        self.pull = lay.pull[self.tet % n].mean(1)
        # Skin: sides and diagonals of every quad.
        q = top.quads[free[top.quads].any(1)]
        e = np.concatenate([np.sort(q[:, k], 1) for k in ([0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3])])
        qa = 0.5 * np.linalg.norm(np.cross(x[q[:, 2]] - x[q[:, 0]], x[q[:, 3]] - x[q[:, 1]]), axis=1)
        share = np.concatenate([0.35 * qa] * 4 + [0.3 * qa] * 2)
        e, at = np.unique(e, axis=0, return_inverse=True)
        self.edge = e.astype(np.uint32)
        self.len0 = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1).astype(np.float32)
        self.stiff = (SKIN_PULL * np.bincount(at.ravel(), share) / np.maximum(self.len0, 1e-4) ** 2).astype(np.float32)
        self._hold(free)
        self.energy = _energy()
        self._factor()
        lay.carry = self._carry()
        self.skin, self.names = self._cores()
        self.n0 = normals(x, top.tris)

    def _good(self, top, free, x, k) -> np.ndarray:
        n = self.n
        v = prisms(top, self.X[k * n : (k + 1) * n], self.X[(k + 1) * n : (k + 2) * n])[free[top.tris].any(1)]
        return (v > 0).T.ravel()

    def _hold(self, free: np.ndarray) -> None:
        """How firmly each point of the inner wall is fixed to a bone, and to which."""
        ch, lay, top, n = self.ch, self.lay, self.ch.top, self.n
        w = ch.sub.w
        trunk = [top.at[k] for k in ("Hips", "Spine", "Spine1", "Spine2")]
        sharp = w**3 / (w**3).sum(1, keepdims=True)
        t = w[:, trunk].sum(1, keepdims=True)
        out = sharp.copy()
        out[:, trunk] = sharp[:, trunk].sum(1, keepdims=True) * w[:, trunk] / np.maximum(t, 1e-9)  # the spine bends evenly
        hold = np.ones(n)
        for side in SIDES:
            for chain, part in ((ARM, "arm"), (LEG, "leg")):
                a, b = top.at[side + chain[0]], top.at[side + chain[1]]
                p = ch.parts[side, part]
                back = np.clip(-np.cos(np.radians(p.a)), 0, 1)
                front = np.clip(np.cos(np.radians(p.a)), 0, 1)
                # The point of the elbow belongs to the forearm. The kneecap rides between thigh and shin.
                mid = 1 - 0.055 * back if part == "arm" else np.ones(n)
                wide = 0.030 if part == "arm" else 0.035 + 0.035 * front
                low = ramp(mid - wide, mid + wide, p.s)
                both = out[:, a] + out[:, b]
                limb = np.clip((p.s - 0.4) / 0.2, 0, 1) * np.clip((1.7 - p.s) / 0.2, 0, 1)
                share = limb * low + (1 - limb) * out[:, b] / np.maximum(both, 1e-9)
                out[:, a], out[:, b] = both * (1 - share), both * share
                crease = 4 * share * (1 - share) * (both > 0.5) * (back if part == "leg" else front)
                hold *= 1 - 0.95 * np.clip(crease * 1.5, 0, 1)
                root = out[:, a] + out[:, b] + out[:, top.at[side + chain[2]]]
                m = 4 * root * (1 - root)  # armpit, groin, the fold under the seat: slung between two bones and fixed to neither
                hold *= (1 - np.clip(1.5 * m, 0, 1)) ** 2
        self.wb = out / out.sum(1, keepdims=True)
        hold = np.maximum(smooth(top, hold * (1 - 0.985 * lay.gut), 2), smooth(top, lay.bony, 1))
        self.hold = np.maximum(hold, 0.0004) * HELD * self.area
        self.slip = np.maximum(np.clip(lay.bony, 0, 1), self._hollow(0.6))
        self.fixed = np.concatenate([~free] * 3)

    def _hollow(self, far: float) -> np.ndarray:
        """0..1 in the hollow of elbow and knee and round to its sides, fading out at `far` of the limb's length above and below."""
        out = np.zeros(self.n)
        for side in SIDES:
            for part, way in (("arm", 1), ("leg", -1)):
                p = self.ch.parts[side, part]
                inner = np.clip(1.4 * (way * np.cos(np.radians(p.a)) + 0.45), 0, 1)
                out = np.maximum(out, np.clip(1.6 * (1 - abs(p.s - 1) / far), 0, 1) * (p.share > 0.6) * inner)
        return smooth(self.ch.top, out, 2)

    def _cores(self):
        t, names = rig.skeleton(self.ch)
        self.tables = t
        skin = Core(t | rig.bind(self.ch, self.lay.carry, self.ch.sub.x, names) | dict(rest=rig.four(self.ch.sub.x)), shapes=0, live=0)
        self.wall = Core(t | rig.bind(self.ch, self.wb, self.X[2 * self.n :], names) | dict(rest=rig.four(self.X[2 * self.n :])), shapes=0, live=0)
        return skin, names

    def _factor(self) -> None:
        """A fixed, simple stand-in for the stiffness, factored once, that turns forces into good steps in every pose."""
        g = np.concatenate([-self.inv0.sum(1, keepdims=True), self.inv0], 1)  # slope of each corner's share
        k = (self.mu + 0.35 * self.lam) * self.vol
        m = 3 * self.n
        i, j = np.repeat(np.arange(4), 4), np.tile(np.arange(4), 4)
        v = np.einsum("tad,tbd,t->tab", g, g, k)
        A = sparse.csr_matrix((v[:, i, j].ravel(), (self.tet[:, i].ravel(), self.tet[:, j].ravel())), (m, m))
        a, b = self.edge.T.astype(int)
        s = 0.6 * self.stiff
        A = A + sparse.csr_matrix((np.r_[s, s, -s, -s], (np.r_[a, b, a, b], np.r_[a, b, b, a])), (m, m))
        d = np.full(m, 1e-3 * np.median(A.diagonal()[A.diagonal() > 0]))
        d[2 * self.n :] += self.hold
        self.tie = d.copy()
        self.tie[2 * self.n :] -= self.hold
        k = np.asarray(self.ch.top.neighbours.sum(1)).ravel()
        self.lap = (sparse.identity(self.n) - sparse.diags(1 / k) @ self.ch.top.neighbours).tocsr()
        L = sparse.block_diag([self.lap.T @ self.lap * STIFF, sparse.csr_matrix((2 * self.n, 2 * self.n))])
        self.free = np.flatnonzero(~self.fixed)
        self.A0 = (A + L).tocsr()
        self.A = (self.A0 + sparse.diags(d)).tocsr()
        self.lu = self._ready(d)

    def _ready(self, hold: np.ndarray):
        """The stand-in for the stiffness with each point held this firmly, ready to divide by. About 2 seconds."""
        return splu((self.A0 + sparse.diags(hold)).tocsr()[self.free][:, self.free].tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0)

    def _carry(self) -> np.ndarray:
        """Which bones carry each piece of skin: the resting body with only its bones held, pulled by one bone at a time.

        Skin over bone follows that bone. Flesh slung between two, as in the armpit and the groin, shares them smoothly. Head, hands
        and toes keep the weights they were published with, because other studies build on those.
        """
        n, w, top = self.n, self.ch.sub.w, self.ch.top
        pull = np.zeros((3 * n, w.shape[1]))
        pull[2 * n :] = self.hold[:, None] * self.wb
        use = np.flatnonzero(self.wb.sum(0) > 1e-6)
        known = np.vstack([w] * 3)[self.fixed][:, use]
        b = pull[self.free][:, use] - self.A[self.free][:, np.flatnonzero(self.fixed)] @ known
        out = np.zeros_like(w)
        first = self.free[self.free < n]
        out[np.ix_(first, use)] = self.lu.solve(b)[: len(first)]
        out = np.maximum(out, 0)
        out /= np.maximum(out.sum(1, keepdims=True), 1e-9)
        hands = [m for m in top.names if "Hand" in m]
        keep = np.clip(smooth(top, 1.5 * (self.face + w[:, [top.at[m] for m in hands]].sum(1) + top.carried("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")), 6), 0, 1)
        keep = np.where(self.fixed[:n], 1, keep)[:, None]
        return out * (1 - keep) + w * keep

    # ---- muscles

    def lengths(self, turns: np.ndarray, root: np.ndarray) -> np.ndarray:
        """How long each muscle's belly is in a pose, against the resting body. One number a muscle, left then right."""
        out = np.ones(2 * len(KINDS))
        self.wall.pose(turns, root)
        at, pivot, place = self.ch.top.at, self.ch.sub.pivot, self.wall.place[:, :3].astype(float)
        goal, spin = self.wall.goal[:, :3].astype(float), Rotation.from_quat(self.wall.spin)
        up = -self.lay.inward * (0.5 * self.lay.muscle)[:, None]
        rest = self.X[2 * self.n :] + up

        def put(part, side, s, a):
            """A point of a muscle's path at rest and now, and which way is out. Ends sit on bones, and a bone does not bend."""
            i = self.ch.find(part, side, s, a)
            bone = dict(arm="Arm", fore="ForeArm", thigh="UpLeg", shank="Leg").get(part)
            if not bone:
                return rest[i], goal[i] + spin[i].apply(up[i]), self.ch.n[i], spin[i].apply(self.ch.n[i])
            if part == "arm":
                bone = "Shoulder" if s < 0 else "ForeArm" if s > 0.94 and abs(a) > 150 else bone  # the tip of the shoulder, the point of the elbow
            j, q = at[side + bone], Rotation.from_quat(turns[at[side + bone]])
            return rest[i], place[j] + q.apply(rest[i] - pivot[j]), self.ch.n[i], q.apply(self.ch.n[i])

        for k, (name, (paths, _, belly)) in enumerate(MUSCLES.items()):
            for s, side in enumerate(SIDES):
                now = was = 0.0
                for path in paths:
                    p0, p1, o0, o1 = (np.array(v) for v in zip(*(put(part, side, a, b) for part, a, b in path)))
                    was += taut(p0, o0)
                    now += taut(p1, o1)
                share = belly[1] - belly[0]
                out[k + s * len(KINDS)] = np.clip(1 + (now / was - 1) / share, 0.62, 1.45)
        return out

    def rest_inverse(self, belly: np.ndarray) -> np.ndarray:
        """Each piece's resting shape after its muscle has shortened: thicker by as much as it is shorter."""
        n, k = self.n, self.lay.kind
        side = (self.ch.sub.x[:, 0] < 0) * len(KINDS)
        change = np.zeros(n)
        for j in (0, 1):
            ok = k[:, j] >= 0
            change[ok] += self.lay.pull[ok, j] * (belly[k[ok, j] + side[ok]] - 1)
        change = smooth(self.ch.top, change, 2)
        f = self.lay.grain
        f = unit(smooth(self.ch.top, f, 1) + 1e-9)
        m = self.layer == 1
        tet = self.tet[m] % n
        ratio = 1 + change[tet].mean(1)
        d = f[tet].sum(1)
        l = np.linalg.norm(d, axis=1)
        d = d / np.maximum(l, 1e-9)[:, None]
        ratio = np.where(l > 0.5, ratio, 1)
        ff = d[:, :, None] * d[:, None, :]
        G = ff / ratio[:, None, None] + (np.eye(3) - ff) * np.sqrt(ratio)[:, None, None]
        out = self.inv0.copy()
        out[m] = np.einsum("tij,tjk->tik", out[m], G)
        return out.astype(np.float32)

    # ---- one pose

    def solve(self, turns: np.ndarray, root: np.ndarray | None = None, work: np.ndarray | None = None, start: np.ndarray | None = None, rounds: int = 9, each: int = 16, quiet: bool = True) -> "Solved":
        """`turns`: each joint's turn in the world. `work`: extra shortening of each muscle's belly. `start`: offsets to begin from."""
        n = self.n
        root = self.ch.sub.pivot[0] if root is None else root
        belly = self.lengths(turns, root)
        if work is not None:
            belly = belly * (1 - work)
        inv = self.rest_inverse(belly).reshape(-1, 9)
        inv = np.ascontiguousarray(inv)
        self.skin.pose(turns, root)
        goal, q = self.skin.goal[:, :3].astype(float), Rotation.from_quat(self.skin.spin)
        wall = self.wall.goal[:, :3].astype(float)
        d = np.zeros((n, 3)) if start is None else start
        x = np.vstack([goal + q.apply(d), goal + q.apply(d + self.X[n : 2 * n] - self.X[:n]), wall])
        still = self.fixed
        vol, mu, lam = self.vol, self.mu.astype(np.float32), self.lam.astype(np.float32)
        g, rep = np.zeros((3 * n, 3)), np.zeros(2)
        P = lambda a: a.ctypes.data
        Q = q.as_matrix()
        # Where a deep bend would push the walls of both bones into the same place, neither is held: that flesh is squeezed out of the fold.
        planes = self.planes()
        grip = self.hold.copy()
        for i, c, m, _ in planes:
            grip[i] *= np.maximum(np.clip(((wall[i] - c) @ m) / 0.014, 0, 1) ** 2, 2e-4)
        # The wall begins where the bones put it only where it is really fixed; elsewhere it follows the skin's smoother turn.
        loose = np.clip(1 - grip / (0.3 * HELD * self.area), 0, 1)[:, None]
        follow = goal + q.apply(d + self.X[2 * n :] - self.X[:n])
        x[2 * n :] = wall * (1 - loose) + follow * loose
        anchor = x.copy()
        anchor[2 * n :] = wall
        planes = planes + [(i + 2 * n, c, m, k) for i, c, m, k in planes]
        hold = np.r_[self.tie[: 2 * n], grip + self.tie[2 * n :]][:, None]

        up = Rotation.from_quat(self.wall.spin).apply(self.ch.n)  # which way is off the bone
        glide = (1 - (1 - BURSA) * self.slip)[:, None]

        def cost(x, pairs):
            e = self.energy(3 * n, P(x), len(self.tet), P(self.tet), P(inv), P(vol), P(mu), P(lam), len(self.edge), P(self.edge), P(self.len0), P(self.stiff), SLACK, firm, P(g), P(rep))
            off = x - anchor
            pull = hold * off
            level = off[2 * n :]
            level = (level - (level * up).sum(1, keepdims=True) * up) * (1 - glide)
            pull[2 * n :] -= hold[2 * n :] * level
            e += 0.5 * float((pull * off).sum())
            out = g + pull
            fold = self.lap @ np.einsum("nji,nj->ni", Q, x[:n] - goal)
            e += 0.5 * STIFF * float((fold * fold).sum())
            out[:n] += STIFF * np.einsum("nij,nj->ni", Q, self.lap.T @ fold)
            for i, c, m, k in planes:  # each half of a bent hinge keeps to its own side
                deep = np.minimum(0, (x[i] - c) @ m)
                e += 0.5 * float((k * deep * deep).sum())
                out[i] += (k * deep)[:, None] * m
            if len(pairs[0]):
                i, j, m, k = pairs
                deep = np.minimum(0, ((x[i] - x[j]) * m).sum(1) - 5e-4)
                e += 0.5 * float((k * deep * deep).sum())
                f = (k * deep)[:, None] * m
                np.add.at(out, i, f)
                np.add.at(out, j, -f)
            out[still] = 0
            return e, out

        t0 = time.time()
        moved, firm, extra = 0.0, 60.0, 0
        lu = self._ready(hold[:, 0])
        for r in range(rounds + 9):
            if r >= rounds or extra:
                # Settled except for the odd piece crushed in a deep fold: let go of the wall there and make it push back harder.
                crushed = np.flatnonzero(self.ratio(x) < 0.12)
                if not (rep[1] or extra == 0) or not len(crushed):
                    break
                at = np.unique(self.tet[crushed])
                at = at[at >= 2 * n]
                hold[at] = np.maximum(hold[at] * 0.01, self.tie[at][:, None])
                firm, extra = min(firm * 3, 2000.0), extra + 1
                if extra < 4:
                    lu = self._ready(hold[:, 0])
            pairs = self.pairs(x)
            e, gr = cost(x, pairs)
            begin = x.copy()
            S, Y = [], []
            for it in range(each):
                step = -gr[self.free]
                al = []
                for s, y, rho in zip(reversed(S), reversed(Y), [1 / (s * y).sum() for s, y in zip(reversed(S), reversed(Y))]):
                    a = rho * (s * step).sum()
                    al.append((a, rho))
                    step = step - a * y
                step = lu.solve(step)
                for (a, rho), s, y in zip(reversed(al), S, Y):
                    step = step + (a - rho * (y * step).sum()) * s
                far = np.linalg.norm(step, axis=1).max()
                step *= min(1, 0.012 / max(far, 1e-9))  # no point jumps more than a centimetre at once
                slope = float((step * gr[self.free]).sum())
                if slope >= 0:
                    S, Y = [], []
                    break
                a = 1.0
                for _ in range(9):
                    y = x.copy()
                    y[self.free] += a * step
                    e1, g1 = cost(y, pairs)
                    if e1 <= e + 1e-4 * a * slope:
                        break
                    a *= 0.45
                else:
                    break
                s_, y_ = a * step, (g1 - gr)[self.free]
                if (s_ * y_).sum() > 1e-14:
                    S.append(s_)
                    Y.append(y_)
                    S, Y = S[-6:], Y[-6:]
                gain = e - e1
                x, e, gr = y, e1, g1
                if gain < 2e-6 * abs(e) and it > 3:
                    break
            moved = np.percentile(np.linalg.norm(x - begin, axis=1)[: n], 99.5) * 1000
            if not quiet:
                print(f"    round {r}: energy {e:.5f} J, moved {moved:.2f} mm, touching {len(pairs[0])}, inside out {int(rep[1])}, {time.time() - t0:.1f}s")
            if moved < 0.25 and not extra:
                if not rep[1]:
                    break
                extra = 1
            if extra > 8 or (extra and not rep[1] and moved < 1):
                break
        back = q.inv().apply(x[:n] - goal)
        back[self.face >= 0.98] = 0
        return Solved(x, back, int(rep[1]), float(rep[0]), float(moved), time.time() - t0)

    def ratio(self, x: np.ndarray) -> np.ndarray:
        """Volume of every piece against its volume at rest. Below nothing it is inside out."""
        p = x[self.tet]
        d = p[:, 1:] - p[:, :1]
        return np.einsum("ti,ti->t", d[:, 0], np.cross(d[:, 1], d[:, 2])) / (6 * self.vol)

    def planes(self) -> list:
        """For every bent elbow and knee, the plane that halves its angle, and which points must stay on which side of it."""
        top, place, out = self.ch.top, self.skin.place[:, :3].astype(float), []
        for side in SIDES:
            for chain, part in ((ARM, "arm"), (LEG, "leg")):
                a, b, c = (place[top.at[side + k]] for k in chain)
                u, v = unit(a - b), unit(c - b)
                if u @ v < -0.93:
                    continue
                m = unit(u - v)
                p = self.ch.parts[side, part]
                inner = np.cos(np.radians(p.a)) * (1 if part == "arm" else -1) > -0.25
                near = np.flatnonzero((p.share > 0.6) & inner & (p.s > 0.35) & (p.s < 1.75))
                for up, w in ((near[p.s[near] <= 1], m), (near[p.s[near] > 1], -m)):
                    out.append((up, b, w, TOUCH * self.area[up]))
        return out

    def pairs(self, x: np.ndarray):
        """Pieces of skin that have come up against each other although they are far apart along the body."""
        n = self.n
        use = np.flatnonzero(self.face < 0.9)
        if not hasattr(self, "hinged"):
            self.hinged = np.zeros(n, int)
            for k, (side, part) in enumerate((s, q) for s in SIDES for q in ("arm", "leg")):
                p = self.ch.parts[side, part]
                self.hinged[(p.share > 0.6) & (p.s > 0.35) & (p.s < 1.75)] = k + 1
        p, X = x[:n], self.X[:n]
        nr = normals(p, self.ch.top.tris)
        d, j = cKDTree(p[use]).query(p[use], k=14, distance_upper_bound=0.045)
        i = np.repeat(use, 14)
        ok = np.isfinite(d.ravel())
        i, j = i[ok], use[j.ravel()[ok]]
        now, was = p[i] - p[j], np.linalg.norm(X[i] - X[j], axis=1)
        far = np.linalg.norm(now, axis=1)
        ok = (was > np.maximum(2.2 * far, 0.012)) & ((nr[i] * nr[j]).sum(1) < -0.15) & ~((self.hinged[i] > 0) & (self.hinged[i] == self.hinged[j]))
        i, j, now = i[ok], j[ok], now[ok]
        gap = (now * nr[j]).sum(1)
        side = np.linalg.norm(now - gap[:, None] * nr[j], axis=1)
        ok = (gap < 0.003) & (gap > -0.04) & (side < 0.014)
        i, j, gap, side = i[ok], j[ok], gap[ok], side[ok]
        order = np.lexsort((side, i))
        i, j = i[order], j[order]
        first = np.r_[True, i[1:] != i[:-1]] if len(i) else np.zeros(0, bool)
        i, j = i[first], j[first]
        return i, j, nr[j], TOUCH * np.minimum(self.area[i], 2e-4)


def taut(p: np.ndarray, out: np.ndarray) -> float:
    """Length of a string through these points that may lift off on the hollow side of a bend but not cut through the bone."""
    keep, k = list(range(len(p))), 1
    while k < len(keep) - 1:
        a, b, c = (p[keep[i]] for i in (k - 1, k, k + 1))
        t = np.clip((b - a) @ (c - a) / max((c - a) @ (c - a), 1e-12), 0, 1)
        if (a + t * (c - a) - b) @ out[keep[k]] > 0 or (b - a) @ (c - b) < 0:  # lifts off, or would double back on itself
            keep.pop(k)
            k = max(1, k - 1)
        else:
            k += 1
    return float(np.linalg.norm(np.diff(p[keep], axis=0), axis=1).sum())


@dataclass
class Solved:
    x: np.ndarray  # all three layers in the world
    offset: np.ndarray  # what to add to the resting skin before it is carried by the bones
    inside_out: int
    least: float  # smallest volume ratio
    moved: float
    seconds: float
