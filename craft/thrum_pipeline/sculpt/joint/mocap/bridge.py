"""Ways from one clip into another that no film shows: from standing into a walk, and from a walk back to standing.

The way is planned as an animator would: which foot stands when, where the next one lands, how the body picks up speed. In between the angles come from
the walk itself, growing out of or sinking into the standing pose; then the same solver that reads films makes feet, floor and bones agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline, PchipInterpolator

from .apart import Apart
from .balance import Balance
from .clip import RAD, RATE, Take, calm, landings, settle, turned
from .feet import Feet, tidy
from .rig import SIDES
from .solve import D, GROW, Moves

ease = lambda x: (lambda t: t * t * t * (t * (6 * t - 15) + 10))(np.clip(x, 0, 1))


class Walk:
    """A walk by its phase: 0 where a left heel lands, half where a right one does. Its several steps are read one after the other."""

    def __init__(self, take: Take, names: list[str]) -> None:
        n = len(take.th)
        self.take, self.long = take, n / take.fps
        self.left = landings(take, names)
        self.way = CubicSpline(np.arange(n + 1) / take.fps, np.vstack([take.th, take.th[:1]]), bc_type="periodic")
        self.period = np.diff(np.r_[self.left, self.left[0] + self.long])
        self.cycle = float(self.period.mean())

    def from_stride(self, number: int) -> "Walk":
        """Choose the source stride for a transition, sharing the same periodic spline."""
        from copy import copy
        if not 0 <= number < len(self.left):
            raise IndexError(number)
        other = copy(self)
        other.left = np.r_[self.left[number:], self.left[:number] + self.long]
        other.period = np.roll(self.period, -number)
        return other

    def exits(self, name):
        """One exit per left-to-left interval. Only the first is addressable by name."""
        names = [name] + [f"{name}Stride{i + 1}" for i in range(1, len(self.left))]
        for i, key in enumerate(names):
            meta = {} if len(names) == 1 else (dict(strides=names) if i == 0 else dict(strideFrom=name, stride=i))
            yield key, self.from_stride(i), meta

    def time(self, phase: np.ndarray, start: int = 0) -> np.ndarray:
        # A phase can cross either boundary while a foot stays planted.
        # Each stride has its own duration, even within the same recording.
        p = np.asarray(phase) + start
        lap, at = np.divmod(np.floor(p).astype(int), len(self.left))
        return lap * self.long + self.left[at] + (p - np.floor(p)) * self.period[at]

    def phase(self, seconds: np.ndarray) -> np.ndarray:
        """Invert the landing clock even as the stride duration changes."""
        lap, offset = np.divmod(np.asarray(seconds) - self.left[0], self.long)
        index = np.searchsorted(self.left - self.left[0], offset, side="right") - 1
        return lap * len(self.left) + index + (offset - (self.left[index] - self.left[0])) / self.period[index]

    def seconds(self, phase: float) -> float:
        return float(self.period[int(np.floor(phase)) % len(self.period)])

    def at(self, phase: np.ndarray, start: int = 0) -> np.ndarray:
        return self.way(self.time(phase, start) % self.long)

    def stands(self, phase: np.ndarray, start: int = 0) -> np.ndarray:
        # A half-frame belongs to the later sample. Repeating the same
        # stride across a wrap must not change contact by roundoff.
        sample = self.time(phase, start) * self.take.fps
        k = np.floor(sample + 0.5 + 1e-9).astype(int) % len(self.take.th)
        return self.take.planted[k]


def _solve(m: Moves, feet: Feet, apart: Apart, weight: Balance, want: np.ndarray, on: np.ndarray, pace: np.ndarray, ends: tuple[bool, bool], log) -> Take:
    """Settle a movement whose first and last pictures may not change, because another clip stands there.

    It is solved as the room sees it, the body really going forward and the floor at rest. `pace` is only a first guess: how fast somebody of this weight can
    get going or stop on these feet comes out of it. Afterwards the way is taken out again and given to the ground.
    """
    way = np.concatenate([[0.0], np.cumsum(0.5 * (pace[1:] + pace[:-1]))]) / RATE
    go = want.copy()
    go[:, 2] += way
    got = settle(m, Take(go, float(RATE), on, np.zeros(2), False, {}), feet, apart, weight, heavy=2.0, rounds=18, ends=ends, loose=2.5, roam=(0.05, 0.12), log=log)
    real = got.th[:, 2] - want[:, 2]
    th = got.th.copy()
    th[:, 2] = want[:, 2]
    speed = CubicSpline(np.arange(len(real)) / RATE, real)(np.arange(len(real)) / RATE, 1)
    notes = dict(got.notes) | {"speed": [round(float(v), 2) for v in speed[:: max(1, len(speed) // 8)]]}
    return Take(th, float(RATE), on, np.column_stack([np.zeros(len(speed)), -speed]), False, notes)


def start(m: Moves, feet: Feet, apart: Apart, weight: Balance, stand: np.ndarray, walk: Walk, *, shift: float = 0.42, first: float = 0.62, log=print) -> tuple[Take, float]:
    """Weight onto the left leg, the right one swings out, and by its landing the walk has begun. Returns the clip and the walk's time where it goes on."""
    v0, C = float(np.linalg.norm(walk.take.ground)), walk.cycle
    swing = 0.40 * C * 1.12  # the first step takes a little longer than one in full walk
    more = 0.55 * C  # go on into the next step, until everything is up to speed
    T = shift + swing + more
    t = np.arange(int(round(T * RATE)) + 1) / RATE
    # Which moment of the walk the legs borrow from: the right foot leaves at about a tenth of the cycle and lands at half.
    p = np.interp(t, [0, shift, shift + swing, T], [0.02, 0.11, 0.5, 0.5 + more / C])
    grown = ease((t - 0.10) / (shift + swing - 0.10))
    speed = v0 * ease((t - 0.12) / (shift + swing + 0.18 * C - 0.12))
    ref = walk.at(p)
    ref[:, 0] -= 0
    want = stand + grown[:, None] * (ref - stand)
    # The hips move over the standing foot before the other can leave the ground.
    lean = 0.055 * np.exp(-(((t - shift) / 0.20) ** 2)) * (t < shift + swing)
    want[:, 0] += lean * (1 - grown) * 1.3
    want[:, 2] += 0
    on = walk.stands(p)
    on[t < shift - 0.04] = True
    k = feet.names.index("RightHeel")
    on[(t >= shift - 0.14) & (t < shift + swing), k] = False  # the heel goes first
    on[(t >= shift) & (t < shift + swing), k + 1 : k + 3] = False
    on[t < shift + swing - 0.02, :3] = True
    on = tidy(on, 6, 6)
    got = _solve(m, feet, apart, weight, want, on, speed, (True, True), log)
    return got, float(walk.time(p[-1:])[0] % walk.long)


@dataclass
class Filmed:
    """Somebody who gets going or comes to a stop, as a film shows it: along +z, with every landing and every foot that leaves in pictures of the film."""

    way: CubicSpline
    stands: np.ndarray  # pictures × parts of soles, above 0.5 while they touch
    fps: float
    rate: float  # how much too slow the film runs
    lands: list[tuple[float, int]]  # which picture, which foot (0 left)
    leaves: list[tuple[float, int]]

    @classmethod
    def load(cls, home: Path) -> "Filmed":
        d = np.load(home / "found.npz")
        th, stands, fps = d["th"].copy(), d["stands"], float(np.load(home.parent / "seen.npz")["fps"])
        if "way" in d.files:  # the camera went along
            th[:, [0, 2]] -= d["way"]
        go = th[-1, [0, 2]] - th[0, [0, 2]]
        th = turned(th, -float(np.arctan2(go[0], go[1])), (float(th[0, 0]), float(th[0, 2])))
        fine = np.arange(0, len(th) - 1 + 1e-9, 0.02)
        lands, leaves = [], []
        for i in (0, 1):
            c = np.stack([np.interp(fine, np.arange(len(th)), stands[:, 3 * i + k]) > 0.5 for k in range(3)], 1).any(1).astype(int)
            e = np.diff(c)
            lands += [(float(fine[t + 1]), i) for t in np.flatnonzero(e == 1)]
            leaves += [(float(fine[t + 1]), i) for t in np.flatnonzero(e == -1)]
        return cls(CubicSpline(np.arange(len(th)), th), stands, fps, float(d["rate"]), sorted(lands), sorted(leaves))

    def seen(self, m: Moves, s: np.ndarray) -> np.ndarray:
        """Her angles at these pictures, one after the other at RATE. A film that has to be played several times faster plays its guesses faster, too, above all those about an arm that is
        hidden behind her: so arms and trunk keep only what an arm or a trunk can do, in swings a second. Legs may be quicker, for the floor stops them."""
        th = self.way(s)
        out = calm(th, RATE, False, 7.0, 11.0)
        for names, keep, gone in ((("Spine", "Neck", "Head", "yaw", "pitch", "roll"), 3.0, 6.0), (tuple(q + k for q in SIDES for k in ("Shoulder", "Arm", "ForeArm", "Hand")), 2.2, 4.5)):
            k = [i for n, i in m.slot.items() if n.startswith(names)]
            out[:, k] = calm(th[:, k], RATE, False, keep, gone)
        return out

    def on(self, s: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(s, np.arange(len(self.stands)), self.stands[:, c]) > 0.5 for c in range(self.stands.shape[1])], 1)


def begin(m: Moves, feet: Feet, apart: Apart, weight: Balance, stand: np.ndarray, walk: Walk, film: Filmed, *, shift: float = 0.50, log=print) -> tuple[Take, float]:
    """From standing into the walk as the person did it in her film: weight over, the first foot out, down, and from there on the walk grows out of it, in step.
    `shift`: seconds in which the weight goes over before the first foot leaves; slow films hardly show it. Returns the clip and the walk's time where it goes on."""
    off, foot = film.leaves[0]
    down = next(t for t, i in film.lands if i == foot and t > off)
    then = next((t for t, i in film.lands if i != foot and t > down), None)
    fast, half = film.fps * film.rate, (then - down if then else 0.5 * walk.cycle * film.fps * film.rate)  # pictures a second, pictures a step
    s0 = max(0.0, off - shift * fast)
    slow = max(0.0, 2 * (off - s0) / shift - fast)
    last, at = len(film.stands) - 1.0, 0.5 if foot else 1.0  # a right foot lands half a cycle after a left one
    s, w, dt = [s0], [0.0], 1 / RATE
    while len(s) < 400:
        t = len(s) * dt
        p = at + 0.5 * (s[-1] - down) / half
        g = float(ease((p - at - 0.04) / 0.62))
        pace = slow + (fast - slow) * t / shift if t < shift else (1 - g) * fast + g * half / (0.5 * walk.cycle)
        if s[-1] + pace * dt > last or p > at + 0.75:
            break
        s.append(s[-1] + pace * dt), w.append(g)
    s, w = np.array(s), np.array(w)
    t, p = np.arange(len(s)) * dt, at + 0.5 * (s - down) / half
    rest = 1 - ease(t / (shift + 0.7 * (down - off) / fast))
    seen = film.seen(m, s)
    path = np.gradient(seen[:, 2], dt)
    seen += rest[:, None] * (stand - seen[0])
    late = p > at - 0.05
    ref = seen.copy()
    ref[late] = walk.at(p[late])
    want = (1 - w)[:, None] * seen + w[:, None] * ref
    want[:, 2] = stand[2] + (w * (ref[:, 2] - stand[2]))
    v0 = float(np.linalg.norm(walk.take.ground))
    speed = ((1 - w) * path + w * v0) * ease(t / (0.5 * shift))
    on = np.where((w > 0.5)[:, None], walk.stands(np.maximum(p, at)), film.on(s))
    on[t < 0.5 * shift] = True
    log(f"[bridge] begins with the {('left', 'right')[foot]} foot: film {film.rate:.2f} times too slow, off after {t[np.searchsorted(s, off)]:.2f} s, down after {t[min(len(s) - 1, np.searchsorted(s, down))]:.2f} s, {len(s) / RATE:.2f} s in all, walk grown to {w[-1]:.2f}")
    got = _solve(m, feet, apart, weight, want, tidy(on, 6, 6), speed, (True, True), log)
    return got, float(walk.time(p[-1:])[0] % walk.long)


def end(m: Moves, feet: Feet, apart: Apart, weight: Balance, stand: np.ndarray, walk: Walk, film: Filmed, *, log=print) -> tuple[Take, float]:
    """From the walk to standing as the person did it in her film: one foot stands, the other comes beside it, the weight settles. The walk goes on until the film can take over,
    and where the last foot is set down, and how she stands in the end, is where the clip of her standing begins. Returns the clip and the walk's phase it starts at."""
    b, foot = film.lands[-1]
    a = [t for t, i in film.leaves if i == foot and t < b][-1]
    fast, dt = film.fps * film.rate, 1 / RATE
    grid = np.arange(0, 1, 0.002)
    c = walk.stands(grid)[:, 3 * foot : 3 * foot + 3].any(1).astype(int)
    off = float(grid[np.flatnonzero(np.diff(np.r_[c, c[:1]]) == -1)[0]])  # where in the walk that foot leaves
    enter = 0.75 if foot else 0.25  # it stands and the other one swings through
    ahead = float(walk.time(enter + (off - enter) % 1) - walk.time(enter))  # seconds until it leaves
    last = len(film.stands) - 1.0
    t = np.arange(int(round((ahead + (last - a) / fast) * RATE)) + 1) * dt
    p, s = walk.phase(walk.time(enter) + t), a + fast * (t - ahead)
    since = max(0.0, ahead - a / fast)
    w, s = ease((t - since) / (ahead - since + 0.12)), s.clip(0, last)
    seen, close = film.seen(m, s), (b - a) / fast
    path = np.gradient(seen[:, 2], dt) * (1 - ease((t - ahead - close) / 0.5))
    seen += ease((t - ahead) / (close + 0.2))[:, None] * (stand - seen[-1])
    want = (1 - w)[:, None] * walk.at(p) + w[:, None] * seen
    want[:, 2] = (1 - w) * walk.at(p)[:, 2] + w * stand[2]
    v0 = float(np.linalg.norm(walk.take.ground))
    on = np.where((w > 0.5)[:, None], film.on(s), walk.stands(p))
    on[t > ahead + close] = True
    log(f"[bridge] stops with the {('left', 'right')[foot]} foot: film {film.rate:.2f} times too slow, it leaves after {ahead:.2f} s, is down after {ahead + close:.2f} s, {t[-1]:.2f} s in all")
    return _solve(m, feet, apart, weight, want, tidy(on, 6, 6), (1 - w) * v0 + w * path, (True, True), log), enter


def _stance(walk: Walk, cycle: int = 0) -> list[tuple[float, float] | None]:
    """From where to where in the cycle each part of the soles stands, counted on from the landing of its foot (0 left, a half right); None for a heel that never touches."""
    n = 400
    out = []
    for foot in (0, 1):
        # Centre the window on the actual stride. A right toe can continue
        # into the next left step. Wrapping the first cycle repeats a
        # different footfall and can omit the ball of the foot altogether.
        c = walk.stands(cycle + foot / 2 + np.arange(n) / n - 0.25)
        for part in c[:, 3 * foot : 3 * foot + 3].T:
            k = np.flatnonzero(part)
            out.append((k[0] / n - 0.25, (k[-1] + 1) / n - 0.25) if len(k) else None)
    return out


def _mixed(m: Moves, a: Walk, b: Walk, p: np.ndarray, w: np.ndarray, catch: bool) -> tuple[np.ndarray, np.ndarray]:
    """The pose and the standing soles while one gait grows out of the other. How long a foot stands goes over landing by landing, and each leg goes through its own
    cycle so that it leaves the ground when its foot does. `catch`: she slows down into a gait without a flight; then the first foot reaches for the floor a little
    early and stays until the other one is down, as in everybody who brakes."""
    share = lambda q: float(max(np.interp(q, p, w), 0.0 if q < p[0] else 0.62 if catch else 0.0))
    on, want = np.zeros((len(p), 6), bool), (1 - w)[:, None] * a.at(p) + w[:, None] * b.at(p)
    # The warp dies away towards both ends, where another clip stands.
    inside = (ease((p - p[0]) / 0.2) * ease((p[-1] - p) / 0.2))[:, None]
    for i in (0, 1):
        lands = 0.5 * i + np.arange(np.floor(p[0]) - 1, np.ceil(p[-1]) + 2)
        leg = [k for n, k in m.slot.items() if n.startswith(SIDES[i]) and any(q in n for q in ("Leg", "Foot", "Toe"))]
        knots, ka, kb = [], [], []
        for q in lands:
            sa, sb = _stance(a, int(np.floor(q))), _stance(b, int(np.floor(q)))
            v, early = share(q), 0.03 if catch and p[0] < q < p[0] + 0.5 else 0.0
            for part in range(3 * i, 3 * i + 3):
                x, y = sa[part], sb[part]
                x, y = x or (sum(y) / 2,) * 2 if y else x, y or (sum(x) / 2,) * 2 if x else y
                if x and y:
                    on[(p >= q + (1 - v) * x[0] + v * y[0] - early) & (p < q + (1 - v) * x[1] + v * y[1]), part] = True
            ea, eb = (max(s[1] for s in g[3 * i : 3 * i + 3] if s) for g in (sa, sb))
            knots += [q, q + (1 - v) * ea + v * eb]
            ka += [q, q + ea]
            kb += [q, q + eb]
        own = (1 - w)[:, None] * a.at(PchipInterpolator(knots, ka)(p))[:, leg] + w[:, None] * b.at(PchipInterpolator(knots, kb)(p))[:, leg]
        want[:, leg] += inside * (own - want[:, leg])
    return want, on


def change(m: Moves, feet: Feet, apart: Apart, weight: Balance, a: Walk, b: Walk, *, steps: int = 3, log=print) -> tuple[Take, float, float]:
    """From one gait into another, walk to run or back, over a few steps. Both go on in step with each other, a left landing for a left landing, while the one
    grows out of the other: longer or shorter contact, quicker or slower steps, trunk and arms with them. Returns the clip, the phase of the first gait at which
    it begins and the time in the second at which that goes on."""
    first = 0.25  # weight on the left foot, the right one swinging through: in every gait the calmest moment
    v0, v1 = (float(np.linalg.norm(q.take.ground)) for q in (a, b))
    N, dt = 0.5 * steps, 1 / RATE
    p, mix = [first], [0.0]
    while p[-1] < first + N:  # half a step of the old gait, then more and more of the new one, and the last half step is all new
        w = float(ease((p[-1] - first - 0.15) / (N - 0.35)))
        mix.append(w)
        p.append(p[-1] + dt / (a.seconds(p[-1]) * (1 - w) + b.seconds(p[-1]) * w))
    p, w = np.array(p), np.array(mix)
    w[-3:] = 1
    want, on = _mixed(m, a, b, p, w, v1 < v0 and all(_stance(b)[k] and _stance(b)[k][1] > 0.5 for k in (2, 5)))
    speed = v0 + (v1 - v0) * w
    # The body leans into what makes it quicker and against what makes it slower, trunk and all.
    want[:, m.slot["pitch"]] += 0.6 * np.arctan(np.gradient(speed, dt) / 9.81)
    got = _solve(m, feet, apart, weight, want, tidy(on, 3, 5), speed, (True, True), log)
    return got, first, float(b.time(p[-1:])[0] % b.long)


def stop(m: Moves, feet: Feet, apart: Apart, weight: Balance, stand: np.ndarray, walk: Walk, *, log=print) -> tuple[Take, float]:
    """From the landing of the right heel: a shorter left step, then the right foot comes beside it and the weight settles. Returns the clip and the phase it starts at."""
    v0, C = float(np.linalg.norm(walk.take.ground)), walk.cycle
    a, b, rest = 0.50 * walk.seconds(0.5), 0.56 * walk.seconds(1.0), 0.55  # one step, the closing step, settling
    T = a + b + rest
    t = np.arange(int(round(T * RATE)) + 1) / RATE
    p = np.interp(t, [0, a, a + b, T], [0.5, 1.0, 1.44, 1.47])
    left = 1 - ease((t - 0.10) / (a + b - 0.05))
    # The body rolls out over the last foot: how far is given by where that foot lands.
    speed = v0 * (1 - ease((t - 0.05) / (a + 0.75 * b)))
    ref = walk.at(p)
    want = stand + left[:, None] * (ref - stand)
    on = walk.stands(p)
    kl, kr = feet.names.index("LeftHeel"), feet.names.index("RightHeel")
    on[t > a + 0.02, kl : kl + 3] = True
    on[t > a + b, kr : kr + 3] = True
    on[(t > a + 0.12 * C) & (t < a + b - 0.03), kr : kr + 3] = False
    on = tidy(on, 6, 6)
    return _solve(m, feet, apart, weight, want, on, speed, (True, True), log), 0.5
