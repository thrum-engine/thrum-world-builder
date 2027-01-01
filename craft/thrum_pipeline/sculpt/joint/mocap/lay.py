"""Hands laid where they belong, finger by finger, once everything else has found its place.

`settle` moves a whole body at once, and there a hand that rests on a thigh ends some millimetres inside it or as many above it. Here all but arms and fingers stands still, and skin
meets skin: a hand that lies somewhere has its heel, the pads under the knuckles and every finger tip a hair above what is under them; no finger goes into anything, be it a thigh,
the other hand or her own palm; and fingers stay fingers, see joints.py. Everything else keeps to the movement it came from.

It needs nothing but the clip. So when a character gets other hands, all her clips are laid again at once: `python -m thrum_pipeline.sculpt.joint.mocap.fit <id> lay`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .apart import Apart
from .clip import RAD, Take
from .follow import brisk, habits
from .joints import Fingers, Limits
from .rig import FINGERS, SIDES, Body
from .solve import D, GROW, Moves, Rows
from .touch import Touch, swell

GAP = 0.001  # metres between a hand and what it lies on: there is cloth, and flesh that gives way is somebody else's business
REACH = 0.045  # metres: skin further off than this is not looked at
LIFTED = (0.020, 0.040, 0.012, 0.012, 0.012, 0.012, 0.012)  # metres: a heel, the knuckles' pads and fingers that the film holds this far off are asked to lie down four times less
SOON = 0.15  # seconds in which a finger settles once the hand is down
# How far each angle may go from the movement it came from, degrees
GIVES = {"Shoulder": 0.4, "Arm bend": 2.5, "Arm side": 2.5, "Arm turn": 2.5, "ForeArm bend": 3.0, "ForeArm turn": 6.0, "Hand": 6.0, "Thumb": 12.0, "bend": 13.0, "spread": 2.0}
LIES, SKIN = 0.0022, 0.0007  # metres: how strictly a hand lies on what it lies on, and how strictly nothing goes into skin
CALM = (1.5, 25.0)  # degrees a second: how fast the change may come and go, for a hand that keeps still and for one that moves by a fifth of a metre a second
# A hand that lies flat, degrees: the thumb beside the palm, where a film hardly ever shows it and at rest it is not, and open fingers, of which a film from above says more (so much is still its word)
FLAT = {"Thumb": (0.0, {"bend 1": -40.0, "bend 2": 5.0, "bend 3": 5.0, "spread": -8.0})} | dict.fromkeys(FINGERS[1:], (0.4, {"bend 1": 4.0, "bend 2": 10.0, "bend 3": 5.0}))
PACE = 20.0  # pictures a second that are enough for it


class Lay:
    def __init__(self, body: Body, m: Moves) -> None:
        self.body, self.m, self.touch, self.apart, self.fingers, self.limits = body, m, Touch(body, m), Apart(body, m), Fingers(body), Limits(m)
        from . import pads
        parent = body.j[np.arange(len(body.v)), body.w.argmax(1)]
        lead = np.array(body.names)[parent]
        starts = np.char.startswith
        self.points, self.part, self.palm, self.tips = {}, {}, {}, {}
        for s in SIDES:
            own = np.flatnonzero(starts(lead, s + "Hand"))
            names = [s + "Hand"] + [f"{s}Hand{f}{k}" for f in FINGERS for k in (1, 2, 3)]
            part = pads.parts(body, s, body.v[own], parent[own])
            self.points[s], self.part[s] = own, part
            self.palm[s] = np.flatnonzero((lead == s + "Hand") | (lead == s + "HandThumb1"))
            self.tips[s] = np.flatnonzero(np.isin(part, [names.index(f"{s}Hand{f}3") for f in FINGERS[1:]]))
        free = np.zeros(m.size)
        for n, k in m.slot.items():
            if n.startswith(SIDES) and (key := next((q for q in GIVES if q in n and (q.startswith("Fore") or "ForeArm" not in n)), None)) and not any(q in n for q in ("Leg", "Foot", "Toe")):
                free[k] = GIVES[key]
        self.gives = free * RAD
        # What brings a hand down onto what it lies on: arm and wrist its heel and knuckles, and every finger its own tip, by bending. Turning towards the thumb or spreading would only wander.
        self.brings, self.aside, self.frees = {}, {}, torch.as_tensor((free > 0) & ~np.array(["spread" in n and "Thumb" not in n for n in m.names]), dtype=D)
        for s in SIDES:
            way, a = np.zeros((7, m.size)), body.axes[s + "palm"][0]
            for n, k in m.slot.items():
                if free[k] and n.startswith(s):
                    finger = next((i for i, f in enumerate(FINGERS) if n.startswith(s + f)), None)
                    way[slice(0, 2) if finger is None else 2 + finger, k] = 0.0 if "spread" in n else 1.0
            self.brings[s] = torch.as_tensor(way, dtype=D)
            side = np.zeros(m.size)
            side[[m.slot[f"{s}Hand {c}"] for c in "xyz"]] = a
            self.aside[s] = torch.as_tensor(side, dtype=D)

    def near(self, x: np.ndarray, n: np.ndarray, s: str, points: np.ndarray, core: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For these points in these pictures the skin of `core` under each, and how far off it is; REACH where there is none."""
        c, d = np.zeros((len(f), len(points)), int), np.full((len(f), len(points)), REACH)
        for k, i in enumerate(f):
            mid = x[i, points].mean(0)
            some = core[np.abs(x[i, core] - mid).max(1) < 0.17]
            if not len(some):
                continue
            far, q = cKDTree(x[i, some]).query(x[i, points], distance_upper_bound=REACH)
            ok = np.isfinite(far)
            q = some[q[ok]]
            c[k, ok], d[k, ok] = q, ((x[i, points[ok]] - x[i, q]) * n[i, q]).sum(1)
        return c, d

    def slopes(self, p: dict, f: np.ndarray, a: np.ndarray, b: np.ndarray, n: torch.Tensor, gives: np.ndarray) -> torch.Tensor:
        """How the distances between points a and skin b (pictures × rows) change with every unknown that may move here. Fingers get out of the way by bending, for sideways they would slip off a thigh; a thumb may do both."""
        T, ff = torch.as_tensor, torch.as_tensor(f)[:, None].expand(-1, a.shape[1])
        J = [self.m.rows(p, ff, self.m.v[T(q)], self.m.j[T(q)], self.m.w[T(q)])[1] for q in (a, b)]
        return torch.einsum("fnkc,fnc->fnk", J[0] - J[1], n[ff, T(b)]) * self.frees * T(gives > 0)

    def off(self, th: np.ndarray, lies: dict[str, np.ndarray]) -> dict:
        """Millimetres between skin and skin: the deepest a hand goes into anything, and for a hand that lies somewhere how far heel, knuckles and finger tips are off it, in the middle over that time."""
        p = self.m.pose(torch.as_tensor(th), torch.zeros(len(GROW), dtype=D))
        x, n = (q.numpy() for q in self.m.skin(p))
        out, few = {}, np.arange(0, len(th), max(1, len(th) // 80))
        for s in SIDES:
            _, d = self.near(x, n, s, self.points[s], self.touch.core[s], few)
            row = {"deepest_mm": round(1000 * float(-d.min()), 1) if d.min() < 0 else 0.0}
            if lies[s].any() and len(f := few[lies[s][few]]):
                _, d = self.near(x, n, s, self.touch.pads[s], self.touch.core[s], f)
                row["lies_mm"] = [round(1000 * float(np.median(d[:, self.touch.group[s] == g].min(1))), 1) for g in range(7)]
            out[s.lower()] = row
        return out

    def __call__(self, take: Take, lies: dict[str, np.ndarray] | None = None, ends: tuple[bool, bool] = (False, False), laid: bool = False, rounds: int = 24, log=print) -> Take:
        """`lies`: picture by picture whether each hand is meant to lie on her; else it is found. `ends`: the first or last picture stays, because another clip joins there.
        `laid`: a piece of a movement whose hands lie already, but whose legs or trunk have moved a little since."""
        m, T = self.m, torch.as_tensor
        grow = torch.zeros(len(GROW), dtype=D)
        if lies is None:
            lies = self.lying(take)
        was = self.off(take.th, lies)
        if not any(v.any() for v in lies.values()) and not self.needed(take, was):
            return replace(take, bare=take.th, notes=take.notes | {"hands": was | {"moved_deg": 0.0}, "lies": {s: [] for s in SIDES}})
        # An arm that lies nowhere and goes into nothing stays as it is, and only its fingers are looked after.
        gives = self.gives.copy()
        for s in SIDES:
            if not lies[s].any() and was[s.lower()]["deepest_mm"] < 0.5:
                gives[[k for n, k in m.slot.items() if n.startswith(s) and not n.startswith(tuple(s + f for f in FINGERS))]] = 0
        # The change is small and slow, so it is looked for in fewer pictures than the clip has.
        all_n, every = len(take.th), max(1, int(round(take.fps / PACE)))
        at = np.linspace(0, all_n, max(8, int(round(all_n / every))), endpoint=False) if take.loop else np.linspace(0, all_n - 1, max(8, int(round(all_n / every)) + 1))
        whole = np.asarray(take.th)
        few = (CubicSpline(np.arange(all_n + 1), np.vstack([whole, whole[:1]]), bc_type="periodic") if take.loop else CubicSpline(np.arange(all_n), whole))(at)
        n, fps = len(at), take.fps / (at[1] - at[0])
        pad = min(n, int(0.5 * fps)) if take.loop else 0
        pick = np.arange(-pad, n + pad) % n
        want = T(few)[pick]
        F, K = want.shape
        th, move = want.clone(), T(gives > 0)
        keep = T(np.where(gives > 0, np.maximum(gives, 1e-9), 1e-6) ** -2.0)[None].expand(F, -1).clone()
        for e, last in zip(ends, (slice(0, 2), slice(F - 2, F))):
            if e:
                keep[last] = (0.01 * RAD) ** -2
        on = {s: lies[s][np.round(at).astype(int).clip(0, all_n - 1)][pick] for s in SIDES}
        down = {s: swell(distance_transform_edt(on[s]) / fps / SOON) if on[s].any() and not on[s].all() else on[s].astype(float) for s in SIDES}
        (_, _, low, high), stiff = habits(m), brisk(m, fps)
        aim = want.clone()
        for s in SIDES:
            for finger, (film, angles) in () if laid else FLAT.items():
                for k, to in angles.items():
                    k = m.slot[f"{s}{finger} {k}"]
                    aim[:, k] += T(down[s]) * (1 - film) * (to * RAD - want[:, k])
        some, box = np.flatnonzero(gives > 0), T(2.5 * gives)
        eye = torch.eye(K, dtype=D)[None, some].expand(F - 1, -1, -1) if F > 1 else None
        self.apart.free = np.ones((F, 2))
        p = m.pose(th, grow)
        fast = np.stack([np.linalg.norm(np.diff(p["P"][:, m.body.at[s + "Hand"]].numpy(), axis=0), axis=1) * fps for s in SIDES], 1)
        fast = np.stack([np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, "valid") for v in fast.T], 1)
        calm = (CALM[0] + (CALM[1] - CALM[0]) * ((fast - 0.03) / 0.17).clip(0, 1))[:, [0 if m.names[k].startswith("Left") else 1 for k in some]] * RAD / fps
        x, nn = m.skin(p)
        first = {s: self.near(x.numpy(), nn.numpy(), s, self.points[s], self.touch.core[s], np.arange(F))[1].min(1) for s in SIDES}
        busy = {s: np.flatnonzero((first[s] < 0.03) | on[s]) for s in SIDES}
        fist = {s: np.flatnonzero(self.near(x.numpy(), nn.numpy(), s, self.points[s][self.tips[s]], self.palm[s], np.arange(F))[1].min(1) < 0.02) for s in SIDES}
        for r in range(rounds):
            if r:
                p = m.pose(th, grow)
                x, nn = m.skin(p)
            X, N, R, hard, worst = x.numpy(), nn.numpy(), Rows(F, K, 1), min(1.0, 0.1 * 2.0**r), 1.0
            for s in SIDES:
                if len(f := busy[s]):
                    c, d = self.near(X, N, s, self.points[s], self.touch.core[s], f)
                    a, b, deep = self.deepest(s, c, d)
                    worst = min(worst, float(deep.min()))
                    R.add("into", T(np.minimum(deep - GAP, 0)), self.slopes(p, f, a, b, nn, gives), T(hard * (deep < GAP) / SKIN**2), None, T(f))
                if len(f := np.flatnonzero(down[s] > 0.01)):
                    pads, g = self.touch.pads[s], torch.nn.functional.one_hot(T(self.touch.group[s]), 7).to(D)
                    c, d = self.near(X, N, s, pads, self.touch.core[s], f)
                    share = torch.zeros(len(f), len(pads), dtype=D)
                    for k in range(7):
                        q = self.touch.group[s] == k
                        share[:, q] = torch.softmax(-T(d)[:, q] / 0.0015, 1)
                    A = torch.einsum("fn,fnk,ng->fgk", share, self.slopes(p, f, np.broadcast_to(pads, c.shape), c, nn, gives), g) * self.brings[s]
                    A = A - (A @ self.aside[s])[..., None] * self.aside[s]
                    e = (share * T(d)) @ g - GAP
                    w = hard * T(down[s][f])[:, None] * torch.tensor([0.7, 2.0, 0.6, 1, 1, 1, 1], dtype=D) / LIES**2 / (1 + (e / T(LIFTED)) ** 2) ** 2
                    R.add("lies", e, A, w, None, T(f))
                if len(f := fist[s]):
                    tips = self.points[s][self.tips[s]]
                    c, d = self.near(X, N, s, tips, self.palm[s], f)
                    a, b, deep = self.deepest(s, c, d, self.tips[s])
                    R.add("fist", T(np.minimum(deep, 0)), self.slopes(p, f, a, b, nn, gives), T(hard * (deep < 0) / SKIN**2), None, T(f))
            self.apart.rows(R, p, 1, 1.0)
            for H in (R.H0,):  # what the forearm asks for is asked of what may move here
                H *= move[:, None] * move[None, :]
            R.g *= move
            R.plain("film", th - aim, keep)
            for s in SIDES:  # a wrist hardly gives way towards thumb or little finger
                R.add("aside", ((th - want) @ self.aside[s])[:, None], self.aside[s][None, None].expand(F, 1, -1), torch.full((F, 1), (1.2 * RAD) ** -2, dtype=D))
            over = torch.where(th > high, th - high, torch.where(th < low, th - low, torch.zeros((), dtype=D))) * move
            R.plain("limit", over, (over != 0).to(D) / RAD**2)
            far = (th - aim) - (th - aim).clamp(-box, box)
            R.plain("box", far, (far != 0).to(D) / (0.5 * RAD) ** 2)
            self.limits.rows(R, th, RAD)
            self.fingers.rows(R, m, p, 0.0006)
            R.smooth("smooth", th - want, stiff)
            R.pair("calm", (th - want)[1:, some] - (th - want)[:-1, some], -eye, eye, T(calm**-2.0))
            small = Rows(F, len(some), 1)
            for name in ("H0", "H1", "H2"):
                setattr(small, name, getattr(R, name)[:, some][:, :, some])
            small.g = R.g[:, some]
            step = torch.zeros(F, K, dtype=D)
            step[:, some] = small.solve(torch.full((len(some),), 1e-3, dtype=D), torch.ones(1, dtype=D))[0]
            most = float(step.abs().max())
            if r > 9 and worst > -0.001 and most < 0.7 * RAD:
                break
            th = th + step * min(1.0 if r < 10 else 0.6, 10 * RAD / max(1e-9, most))  # what touches in one round and not in the next comes to rest between the two
        self.apart.free = None
        all_ = (th - want).numpy()
        by = all_[pad : pad + n].copy()
        if h := pad // 2:  # as in settle(): both ends were solved twice
            w = (0.5 + 0.5 * np.arange(h) / h)[:, None]
            by[:h] = w * all_[pad : pad + h] + (1 - w) * all_[pad + n : pad + n + h]
            w = w[::-1]
            by[n - h :] = w * all_[pad + n - h : pad + n] + (1 - w) * all_[pad - h : pad]
        out = whole + (CubicSpline(np.r_[at, all_n], np.vstack([by, by[:1]]), bc_type="periodic") if take.loop else CubicSpline(at, by))(np.arange(all_n))
        new = replace(take, th=out, bare=take.th, notes=dict(take.notes))
        now, by = self.off(out, lies), np.degrees(np.abs(out - whole)).max(0)
        for s in SIDES:  # a hand that finds no good way stays as it was, and the check will find it
            old, got = was[s.lower()], now[s.lower()]
            if got["deepest_mm"] > max(4.0, old["deepest_mm"]) or np.abs(got.get("lies_mm", 0)).mean() > np.abs(old.get("lies_mm", 0)).mean() + 5:
                log(f"[lay] {s.lower()} hand stays as it was: {old}, laid it would be {got}")
                own = [k for n, k in m.slot.items() if n.startswith(s) and self.gives[k] > 0]
                out[:, own] = whole[:, own]
                now, by = self.off(out, lies), np.degrees(np.abs(out - whole)).max(0)
        k = int(by[3:].argmax()) + 3
        new.notes["hands"] = {s: now[s] | {"before": was[s]["deepest_mm"]} for s in now} | {"moved_deg": round(float(by[k]), 1)}
        new.notes["lies"] = {s: [[round(a / take.fps, 3), round(b / take.fps, 3)] for a, b in stretches(lies[s])] for s in SIDES}
        log(f"[lay] deepest {was['left']['deepest_mm']} and {was['right']['deepest_mm']} mm before, {now['left']['deepest_mm']} and {now['right']['deepest_mm']} now;", ", ".join(f"{s} hand lies {was[s].get('lies_mm')} -> {now[s]['lies_mm']}" for s in now if "lies_mm" in now[s]) or "no hand lies anywhere", f"; at most {by[k]:.1f} degrees, {next(q for q, i in m.slot.items() if i == k)}")
        return new

    def needed(self, take: Take, was: dict) -> bool:
        """Does any finger go into something in this clip?"""
        if max(v["deepest_mm"] for v in was.values()) > 0.5:
            return True
        p = self.m.pose(torch.as_tensor(np.asarray(take.th[:: max(1, len(take.th) // 60)])), torch.zeros(len(GROW), dtype=D))
        if any(((self.fingers.NEAR * wide - d).max() > 0.0005) for _, _, _, wide, d, _, _ in self.fingers.between(p["P"].numpy())):
            return True
        x, n = (q.numpy() for q in self.m.skin(p))
        return any(self.near(x, n, s, self.points[s][self.tips[s]], self.palm[s], np.arange(len(x)))[1].min() < -0.0005 for s in SIDES)

    def meet(self, take: Take, first: np.ndarray | None = None, last: np.ndarray | None = None, over: float = 0.3) -> Take:
        """The arms of a clip whose first or last picture is one of another clip, when that one's hands have been laid anew."""
        th, k = np.array(take.th), np.flatnonzero(self.gives > 0)
        w = swell(np.arange(len(th)) / take.fps / over)[:, None]
        if first is not None:
            th[:, k] += (1 - w) * (first - th[0])[k]
        if last is not None:
            th[:, k] += (1 - w[::-1]) * (last - th[-1])[k]
        return replace(take, th=th)

    def deepest(self, s: str, c: np.ndarray, d: np.ndarray, some: np.ndarray | None = None, each: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of every bone of the hand the points that are deepest: point, skin under it, metres."""
        points, part = (self.points[s], self.part[s]) if some is None else (self.points[s][some], self.part[s][some])
        a, b, r = [], [], []
        for g in np.unique(part):
            q = np.flatnonzero(part == g)
            o = q[np.argpartition(d[:, q], min(each, len(q)) - 1, 1)[:, : min(each, len(q))]]
            a.append(points[o]), b.append(np.take_along_axis(c, o, 1)), r.append(np.take_along_axis(d, o, 1))
        return np.concatenate(a, 1), np.concatenate(b, 1), np.concatenate(r, 1)

    def lying(self, take: Take) -> dict[str, np.ndarray]:
        """When each hand lies on her: as was noted when the film was read, or found on this body."""
        n = len(take.th)
        if "lies" in take.notes:
            out = {}
            for s in SIDES:
                out[s] = np.zeros(n, bool)
                for a, b in take.notes["lies"].get(s, []):
                    out[s][int(round(a * take.fps)) : int(round(b * take.fps))] = True
            return out
        self.touch.find(self.m.pose(torch.as_tensor(np.asarray(take.th)), torch.zeros(len(GROW), dtype=D)), take.fps, always=take.loop)
        return {s: self.touch.on[s].copy() for s in SIDES}


def stretches(on: np.ndarray) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2])]
