"""One person's walk from several films, and from both of her sides.

A film from the side sees how a leg swings and hardly how the hips sway; one from the front sees the opposite. No two films show the same step, but the
same person walks the same way in both, so what they share is the average step. For every moment of it each film says which angles it saw and which it
left open, all of them together, because what a picture shows is a place and not an angle. The first film's average step is then moved toward the other
films' only in the directions that it left open and they saw. Its own unevenness, step by step, stays.

On a movement that is known exactly this halves what is wrong with a film from the side: workspace/studies/motion/tools/known_both.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .clip import cycle_length, turned
from .follow import Follow, Found, habits
from .rig import SIDES, Body
from .solve import D, GROW, Moves

RAD = np.pi / 180
WAVES, PLACES = 7, 60
BLIND = 5.0  # a film's errors come from its camera, its clothes and its person's build, and repeat in every picture: it is this much less sure than its points say
OWN = 2.0  # but what repeats in every picture cannot make one step differ from the next, so differences between steps are trusted more
SEEN = dict(deep=0.01, marks=0.06, outline=0.25, reach=12, soft=3, hands=0.1, curl=0.3, face=0.25)  # what counts as seen: the many points of one hand or face are one witness


def mirror(body: Body, m: Moves) -> tuple[np.ndarray, np.ndarray]:
    """Which unknown stands on the other side for which, and with which sign."""
    to, sign = np.arange(m.size), np.ones(m.size)
    flip = np.array([1.0, -1.0, -1.0])
    for k in ("x", "yaw", "roll"):
        sign[m.slot[k]] = -1
    for n, k in m.slot.items():
        if k < 6:
            continue
        other = n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")
        to[k] = m.slot[other]
        bone, _, part = n.partition(" ")
        if part in ("x", "y", "z"):
            sign[k] = flip["xyz".index(part)]
        elif bone in body.axes:
            ax = {"bend": 0, "side": 1, "turn": 2}[part]
            sign[k] = np.sign((body.axes[bone][ax] * flip) @ body.axes[other.partition(" ")[0]][ax])
        elif part:
            s = "Left" if bone.startswith("Left") else "Right"
            f = bone[len(s):]
            o = "Right" if s == "Left" else "Left"
            ax = 1 if part == "spread" else 0
            sign[k] = np.sign((body.axes[f"{s}Hand{f}"][ax] * flip) @ body.axes[f"{o}Hand{f}"][ax])
    return to, sign


def phase(planted: np.ndarray, names: list[str]) -> np.ndarray:
    """From the landings of both heels: a left one starts a cycle, a right one is its middle."""
    F = len(planted)
    at = []
    for side, half in (("Left", 0.0), ("Right", 0.5)):
        k = names.index(side + "Heel")
        c = planted[:, k : k + 3].any(1)  # runners may land on the ball
        at += [(f, half) for f in np.flatnonzero(np.diff(c.astype(int)) == 1) + 1]
    at.sort()
    f, h = np.array([a for a, _ in at], float), np.array([b for _, b in at])
    if len(f) < 3:
        raise ValueError("fewer than three landings in this film")
    v = [h[0]]
    for a in range(1, len(f)):  # every landing is half a cycle after the one before, unless one was missed
        v.append(v[-1] + (0.5 if h[a] != h[a - 1] else 1.0))
    v = np.array(v)
    slope = np.polyfit(f, v, 1)[0]
    t = np.arange(F)
    out = np.interp(t, f, v)
    out[t < f[0]] = v[0] + (t[t < f[0]] - f[0]) * slope
    out[t > f[-1]] = v[-1] + (t[t > f[-1]] - f[-1]) * slope
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(3):  # no corner at a landing
        out[1:-1] = np.convolve(out, k, mode="valid")
    return out


def waves(p: np.ndarray, n: int = WAVES) -> np.ndarray:
    a = 2 * np.pi * np.asarray(p)[:, None] * np.arange(1, n + 1)
    return np.column_stack([np.ones(len(a)), np.cos(a), np.sin(a)])


@dataclass
class Step:
    """How somebody takes a step, at PLACES equal parts of a cycle, walking along +z."""

    mid: np.ndarray  # parts × unknowns; the hips as they sway about their way
    open: np.ndarray  # parts × unknowns × unknowns: what the pictures leave open, as a covariance


def drift(w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """On a belt people drift forward and back and look round. That belongs to no step: hips and facing (x, y, z, yaw), averaged over a cycle."""
    n = max(3, int(round(1 / np.diff(p).mean())))
    one = np.ones(n) / n
    out = np.zeros_like(w)
    for c in range(4):
        x = w[:, c]
        out[:, c] = np.convolve(np.r_[np.full(n, x[:n].mean()), x, np.full(n, x[-n:].mean())], one, mode="same")[n:-n]
    return out


def average(w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The average step in a film whose person walks along +z, at PLACES parts of a cycle; the hips about their drift."""
    b = waves(p)
    keep = np.r_[0, np.arange(1, WAVES + 1), np.arange(1, WAVES + 1)] ** 2 * 2e-3 * len(b)
    return waves(np.arange(PLACES) / PLACES) @ np.linalg.solve(b.T @ b + np.diag(keep), b.T @ (w - drift(w, p)))


def around(p: np.ndarray) -> np.ndarray:
    """How much each picture says about each of the PLACES of a step; rows add up to 1."""
    near = np.exp(-(((np.arange(PLACES)[:, None] / PLACES - p[None] + 0.5) % 1 - 0.5) / 0.03) ** 2 / 2)
    return near / near.sum(1, keepdims=True)


@dataclass
class Walked:
    """A solved film of somebody walking."""

    th: np.ndarray
    planted: np.ndarray
    belt: np.ndarray
    sure: dict[str, np.ndarray]  # from Follow.evidence(**SEEN)
    fps: float = 24.0
    at: np.ndarray | None = None  # where in her step she is, if lend() found it
    hers: dict[str, np.ndarray] | None = None  # how long her limbs are and what she wears

    @classmethod
    def load(cls, home: Path, lo: int = 0, hi: int | None = None) -> "Walked":
        d, s = np.load(home / "found.npz"), np.load(home / "sure.npz")
        return cls(d["th"][lo:hi], d["planted"][lo:hi], d["belt"], {k: (s[k][lo:hi] if k in ("own", "tied") else s[k]).astype(np.float64) for k in s.files},
                   float(np.load(home.parent / "seen.npz")["fps"]), d["at"][lo:hi] if "at" in d.files else None, {k: d[k] for k in ("grow", "thick")})

    def phase(self, names: list[str]) -> np.ndarray:
        return phase(self.planted, names) if self.at is None else self.at

    @property
    def head(self) -> float:
        return float(np.arctan2(-self.belt[0], -self.belt[1]))

    @property
    def straight(self) -> np.ndarray:
        """The movement as if she walked along +z."""
        return turned(self.th, -self.head, (self.th[:, 0].mean(), self.th[:, 2].mean()))

    def held(self, m: Moves) -> tuple[np.ndarray, np.ndarray]:
        """What the pictures say about every angle (pictures × unknowns × unknowns), as if she walked along +z, and how that hangs on camera, lengths and cloth."""
        R = np.eye(m.size)
        c, s = np.cos(-self.head), np.sin(-self.head)
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
        near = lambda E: np.stack([E[max(0, t - 2) : t + 3].sum(0) for t in range(len(E))]) / BLIND**2  # neighbours in time hold each other
        return near(R @ self.sure["own"] @ R.T), near(R @ self.sure["tied"])

    def step(self, m: Moves, names: list[str]) -> Step:
        p, (E, B) = self.phase(names), self.held(m)
        near = around(p)
        E, B = ((near @ q.reshape(len(q), -1)).reshape(PLACES, *q.shape[1:]) for q in (E, B))
        own = np.minimum(habits(m)[1].numpy(), 60 * RAD)
        own[:3] = 0.3
        C = np.linalg.inv(E + np.diag(own**-2.0))
        # Camera, lengths and cloth are wrong by the same amount in every picture. How far they may be is what all pictures together leave open, and it opens the angles with them.
        G, before = C @ B, self.sure["before"]
        say = (self.sure["all"] - before) / BLIND**2 - len(p) / 5 / PLACES * np.einsum("pks,pkt->st", B, G)
        L = np.linalg.inv(np.linalg.cholesky(before))
        w, V = np.linalg.eigh(L @ (0.5 * (say + say.T)) @ L.T)
        V = L.T @ V
        open_ = (V / (1 + w.clip(0))) @ V.T
        self.shared = np.sqrt(np.diag(open_))
        return Step(average(self.straight, p), C + G @ open_ @ G.transpose(0, 2, 1))


def other_side(s: Step, body: Body, m: Moves) -> Step:
    """The same step as the mirror shows it, half a cycle later."""
    to, sign = mirror(body, m)
    half, g = PLACES // 2, sign[to]
    return Step(np.roll(s.mid[:, to] * g, half, 0), np.roll(s.open[:, to][:, :, to] * g[:, None] * g, half, 0))


def differ(m: Moves, sides: bool) -> np.ndarray:
    """How much one film's average step differs from the next one's, or with `sides` how much left differs from right in the same person."""
    w = np.full(m.size, 2.0 if not sides else 15.0)  # nobody holds the trunk even, so the mirror says nothing about it
    for n, k in m.slot.items():
        if any(s in n for s in ("Leg", "Foot", "Toe")):
            w[k] = 2.0 if not sides else 8.0
        if any(s in n for s in ("Arm", "Shoulder")):
            w[k] = 4.0 if not sides else 13.0
        if any(s in n for s in ("Hand", "Thumb", "Index", "Middle", "Ring", "Pinky")):
            w[k] = 6.0 if not sides else 18.0
        if n in ("yaw", "Head y", "Neck y"):
            w[k] = 4.0 if not sides else 15.0
    w = w * RAD
    w[:3] = 0.003 if not sides else 0.03
    return w


def alike(s: Step, body: Body, m: Moves) -> np.ndarray:
    """How much two films of one person's walk may differ, at every part of the step (parts × unknowns × unknowns): some degrees in each angle, but no more than
    about a centimetre in where hips, chest, head and joints are. Without the second, a film that cannot see how far a trunk leans would make it rock."""
    far = {"Hips": 0.006, "Spine2": 0.008, "Head": 0.008} | {q + n: v for q in SIDES for n, v in (("Arm", 0.010), ("ForeArm", 0.015), ("Hand", 0.020), ("Leg", 0.010), ("Foot", 0.010))}
    F, n, j = len(s.mid), len(far), torch.as_tensor([body.at[k] for k in far])
    p = m.pose(torch.as_tensor(s.mid), torch.zeros(len(GROW), dtype=D))
    _, J, _ = m.rows(p, torch.arange(F)[:, None].expand(-1, n), m.pivot[j][None].expand(F, -1, -1), j[None, :, None].expand(F, -1, 1), torch.ones(F, n, 1, dtype=D))
    firm = torch.einsum("fnkc,fnlc,n->fkl", J, J, torch.as_tensor(list(far.values()), dtype=D) ** -2).numpy()
    return np.linalg.inv(firm + np.diag(differ(m, False) ** -2.0))


def fuse(first: Step, others: list[tuple[Step, np.ndarray]]) -> Step:
    """The first step, moved toward each of the others as far as it left things open and they did not. With each comes how much two steps may differ anyway."""
    x, C = first.mid.copy(), first.open.copy()
    for s, own in others:
        G = C @ np.linalg.inv(C + s.open + (np.diag(own**2) if own.ndim == 1 else own))
        x, C = x + (G @ (s.mid - x)[..., None])[..., 0], C - G @ C
    return Step(x, C)


def lend(f: Follow, now: Found, first: Walked, log=print) -> None:
    """What one film taught about somebody's walk, lent to the reading of the next one of the same person.

    For every picture of the new film: where in her step she is (the smoothest way through all pictures on which both films agree about arms and legs). From
    that come the angles which the first film saw, held as firmly as it saw them; which part of which sole stands; and how fast the ground runs, because the same
    person takes steps of the same length. What only the new film sees is then free to follow it.
    """
    m, names = f.m, f.feet.names
    step, p1 = first.step(m, names), first.phase(names)
    T = cycle_length(now.th.numpy())
    x = now.th.numpy().copy()
    yaw = float(np.mean(x[:, 3])) - float(step.mid[:, 3].mean())
    fast = np.linalg.norm(first.belt) / first.fps / np.diff(p1).mean() / T * f.fps  # metres a second
    belt = -fast * np.array([np.sin(yaw), np.cos(yaw)])
    here = Walked(x, f.planted, belt, {k: v.astype(np.float64) for k, v in f.evidence(now, **SEEN).items()}, f.fps)
    w = here.straight
    limbs = [k for n, k in m.slot.items() if k > 5 and any(q in n for q in ("Leg", "Foot", "Arm")) and "Shoulder" not in n]
    own = np.minimum(habits(m)[1].numpy(), 60 * RAD)
    own[:3] = 0.3
    C = np.linalg.inv(here.held(m)[0] + np.diag(own**-2.0))[:, limbs][:, :, limbs]
    d = (w[:, None] - step.mid[None])[..., limbs]
    S = C[:, None] + step.open[:, limbs][:, :, limbs][None] + np.diag(differ(m, False)[limbs] ** 2)
    miss = np.einsum("tpi,tpi->tp", d, np.linalg.solve(S, d[..., None])[..., 0]) / len(limbs)
    # The way through the pictures: PLACES states, and a pace that hardly changes.
    F, pace = len(w), PLACES / T
    jump = np.arange(0, int(2 * pace) + 2)
    toll = ((jump - pace) / (0.35 * pace)) ** 2 * 0.5
    best, back = miss[0].copy(), np.zeros((F, PLACES), int)
    for t in range(1, F):
        c = np.stack([np.roll(best, j) + q for j, q in zip(jump, toll)])
        back[t] = c.argmin(0)
        best = c.min(0) + miss[t]
    at = [int(best.argmin())]
    for t in range(F - 1, 0, -1):
        at.append(at[-1] - jump[back[t][at[-1] % PLACES]])
    at = np.array(at[::-1], float) / PLACES
    line = np.polyfit(np.arange(F), at, 1)
    r = at - np.polyval(line, np.arange(F))
    k = np.hanning(int(T / 2) | 1)
    r = np.convolve(np.pad(r, len(k) // 2, mode="edge"), k / k.sum(), mode="valid")
    p = np.polyval(line, np.arange(F)) + r
    f.at = p
    i = (p % 1) * PLACES
    a, u = np.floor(i).astype(int) % PLACES, (i % 1)[:, None]
    of = lambda q: q[a] * (1 - u) + q[(a + 1) % PLACES] * u
    f.planted = of(around(p1) @ first.planted) > 0.5
    now.belt = torch.as_tensor(belt, dtype=D)
    if first.hers:
        T_ = lambda a: torch.as_tensor(np.asarray(a), dtype=D)
        f.hers = {"grow": (T_(first.hers["grow"]), 0.01), "thick": (T_(first.hers["thick"]), 0.5 * f.build_wide)}
    along = belt / fast  # its speed is known to some percent, which way it runs only as well as which way she faces
    f.belt_known = belt, (np.outer(along, along) / 0.04**2 + (np.eye(2) - np.outer(along, along)) / 0.15**2) / fast**2
    # Her pose at that moment of the step, in this film's room, about the way that she drifts here.
    mid = turned(of(step.mid) + drift(w, p), here.head)
    mid[:, 0] += x[:, 0].mean()
    mid[:, 2] += x[:, 2].mean()
    spare = differ(m, False)
    spare[:3], spare[3] = 0.02, 5 * RAD
    f.like = torch.as_tensor(mid, dtype=D), torch.as_tensor(np.linalg.inv(step.open + np.diag(spare**2))[a] * BLIND**2 / 5, dtype=D)  # five neighbours count as one, see held()
    log(f"[gait] known from {len(first.th)} pictures of another film: {T:.1f} pictures a cycle here, the ground should run at {fast:.2f} m/s; arms and legs of both films differ by {np.sqrt(miss[np.arange(F), np.round(i).astype(int) % PLACES].mean()):.2f} of what is usual")


def unhide(f: Follow, now: Found, log=print) -> None:
    """Seen from the side the far arm is behind the body for half of every step, and a solver finds it there by luck only. The near arm does the same half
    a cycle later and is always seen: where the far one is hidden it starts out as the near one's mirror image, from the last picture that showed it to the
    next one that does. From there the pictures have their say again."""
    m, names = f.m, f.feet.names
    sure = np.nan_to_num(f.seen["pose"][:, [13, 14, 15, 16], 2]).reshape(-1, 2, 2).min(1)  # elbow and wrist, left and right
    x = now.th.numpy()
    try:
        p = phase(f.planted, names)
    except ValueError:
        return
    to, sign = mirror(f.body, m)
    mid = average(x, p)
    i = (p % 1) * PLACES
    a, u = np.floor(i).astype(int) % PLACES, (i % 1)[:, None]
    for s, side in enumerate(SIDES):
        hid = sure[:, s] < 0.3
        if hid.mean() < 0.15 or hid.mean() > 0.9 or (sure[:, 1 - s] < 0.3).mean() > 0.5 * hid.mean():
            continue
        k = np.array([q for n, q in m.slot.items() if n.startswith((side + "Shoulder", side + "Arm", side + "ForeArm", side + "Hand"))])
        other = np.roll(mid[:, to[k]] * sign[to[k]], PLACES // 2, 0)
        other = other[a] * (1 - u) + other[(a + 1) % PLACES] * u
        off, t = x[:, k] - other, np.flatnonzero(~hid)
        near = np.exp(-(((np.arange(len(x))[:, None] - t[None]) / 2.0) ** 2) / 2) + 1e-9  # what differs in the pictures around that do show it
        gap = np.stack([np.interp(np.arange(len(x)), t, ((near[t] @ off[t]) / near[t].sum(1, keepdims=True))[:, c]) for c in range(len(k))], 1)
        was = x[hid][:, k].copy()
        x[np.ix_(hid, k)] = (other + gap)[hid]
        log(f"[gait] the {side.lower()} arm is hidden in {hid.mean():.0%} of the pictures; there it starts from the other one's swing, {np.degrees(np.sqrt(((x[hid][:, k] - was) ** 2).mean())):.0f} degrees from where it was lost")
    now.th = torch.as_tensor(x)


def uneven(m: Moves) -> np.ndarray:
    """How much one step usually differs from the next in the same walk."""
    w = np.full(m.size, 1.5)
    for n, k in m.slot.items():
        if any(s in n for s in ("Leg", "Foot", "Toe")):
            w[k] = 2.5
        if any(s in n for s in ("Arm", "Shoulder", "Head", "Neck", "Hand", "Thumb", "Index", "Middle", "Ring", "Pinky")):
            w[k] = 3.5
    w = w * RAD
    w[:3] = 0.01
    return w


def together(films: list[Walked], body: Body, m: Moves, names: list[str], mirrored: bool = True, log=print) -> np.ndarray:
    """The first film's movement with its average step put right by the others, or if there are none by her own other side. (pictures, unknowns)

    The others were read with what the first one knew, see lend(). What makes one of the first film's steps differ from the next is kept as far as its pictures
    show it. An arm behind the body, which they do not, takes the average step.
    """
    first, *more = films
    said = [first.step(m, names)]
    if more:
        best = fuse(said[0], [(q.step(m, names), alike(said[0], body, m)) for q in more])
    else:
        best = fuse(said[0], [(other_side(said[0], body, m), differ(m, True))] if mirrored else [])
    p, w = first.phase(names), first.straight
    at = (p % 1) * PLACES
    i, u = np.floor(at).astype(int) % PLACES, (at % 1)[:, None]
    now = lambda s: s.mid[i] * (1 - u) + s.mid[(i + 1) % PLACES] * u
    slow = drift(w, p)
    own = w - slow - now(said[0])
    E = first.held(m)[0] * (BLIND / OWN) ** 2
    kept = np.linalg.solve(E + np.diag(uneven(m) ** -2.0), (E @ own[..., None]))[..., 0]
    out = slow + now(best) + kept
    change = np.degrees(np.sqrt(((out - w)[:, 6:] ** 2).mean(0)))
    name = {k: n for n, k in m.slot.items()}
    log("[gait] put right most, degrees:", {name[k + 6]: round(float(change[k]), 1) for k in np.argsort(-change)[:8]}, f"; hips {(np.sqrt(((out - w)[:, :3] ** 2).mean(0)) * 1000).round(1)} mm;",
        f"arms' own unevenness kept: {', '.join(f'{s.lower()} {np.linalg.norm(kept[:, k]) / max(1e-9, np.linalg.norm(own[:, k])):.0%}' for s in SIDES for k in [[q for n, q in m.slot.items() if n.startswith(s) and 'Arm ' in n]])}")
    return turned(out, first.head) + np.eye(m.size)[0] * first.th[:, 0].mean() + np.eye(m.size)[2] * first.th[:, 2].mean()
