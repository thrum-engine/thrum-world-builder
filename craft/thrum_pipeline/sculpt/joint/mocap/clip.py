"""From a solved film to a clip that plays: a loop of several cycles or one clean act, on our own body's lengths, feet exactly where they stand."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import minimum_filter1d
from scipy.spatial.transform import Rotation

from ....contract import ROOT
from .apart import Apart, hanging, let_hang
from .balance import Balance, flights
from .feet import Feet, grip, tidy
from .follow import Follow, Found, brisk, habits
from .joints import Fingers, Knees, Limits
from .rig import Body
from .seat import Seat
from .touch import Touch
from .solve import D, GROW, ROOT_SIZE, Moves, Rows

RAD = np.pi / 180
OUT = Path(os.environ["THRUM_MOTION_OUT"]) if "THRUM_MOTION_OUT" in os.environ else ROOT / "web/public/lab/motion"  # a machine that fits while a page is drawn there puts its clips elsewhere
RATE = 60


@dataclass
class Take:
    """Angles in time, in the character's own directions: it looks along +z and starts above the origin."""

    th: np.ndarray  # samples × unknowns
    fps: float
    planted: np.ndarray  # samples × six patches of sole
    ground: np.ndarray  # how fast the ground runs under the body, metres a second (x, z); nothing for a body that travels itself
    loop: bool
    notes: dict = field(default_factory=dict)
    seated: np.ndarray | None = None  # when something else than the floor carries the body, and how high that is
    seat: float = 0.0
    bare: np.ndarray | None = None  # the angles before the hands were laid, see lay.py


def turned(th: np.ndarray, angle: float, at=(0.0, 0.0)) -> np.ndarray:
    """The whole movement turned about the vertical and moved, so that it begins where every clip begins."""
    out = th.copy()
    c, s = np.cos(angle), np.sin(angle)
    x, z = th[:, 0] - at[0], th[:, 2] - at[1]
    out[:, 0], out[:, 2] = c * x + s * z, -s * x + c * z
    out[:, 3] += angle
    return out


def weigh(th: np.ndarray) -> np.ndarray:
    """What counts as a difference: a few degrees, or two centimetres, or what the angle does anyway."""
    w = np.maximum(th.std(0), 1.5 * RAD)
    w[:3] = 0.02
    return w


def cycle_length(th: np.ndarray, log=print) -> float:
    """Pictures from one left step to the next left step, to a fraction of a picture."""
    F, wide = len(th), weigh(th)
    t = np.arange(F)

    def miss(T, w=5):
        p = 2 * np.pi * t[:, None] * np.arange(1, w + 1) / T
        A = np.column_stack([np.ones(F), (t - F / 2) / F, np.cos(p), np.sin(p)])
        x, *_ = np.linalg.lstsq(np.vstack([A, 1e-3 * np.eye(A.shape[1])]), np.vstack([th, np.zeros((A.shape[1], th.shape[1]))]), rcond=None)
        return (((A @ x - th) / wide) ** 2).mean()

    score = [(np.mean(((th[k:, 3:] - th[:-k, 3:]) / wide[3:]) ** 2), k) for k in range(8, int(F * 0.62))]
    low = min(score)[0]
    k = next(k for s, k in score if s < 1.6 * low + 0.02)
    k = min((s, q) for s, q in score if abs(q - k) <= max(3, 0.12 * k))[1]
    return float(min((miss(T), T) for T in np.linspace(0.93 * k, 1.07 * k, 57))[1])


def calm(th: np.ndarray, fps: float, loop: bool, keep: float = 6.0, gone: float = 11.0) -> np.ndarray:
    """Without what is quicker than a person moves (swings a second): the guesses for one picture and the next are never quite the same, and bodies would tremble with it."""
    n = len(th)
    far = 0 if loop else min(n - 1, int(fps))
    x = th if loop else np.concatenate([2 * th[:1] - th[far:0:-1], th, 2 * th[-1:] - th[-2 : -far - 2 : -1]])
    f = np.fft.rfftfreq(len(x), 1 / fps)
    let = 0.5 + 0.5 * np.cos(np.pi * ((f - keep) / (gone - keep)).clip(0, 1))
    return np.fft.irfft(np.fft.rfft(x, axis=0) * let[:, None], n=len(x), axis=0)[far : far + n]


def loop(th: np.ndarray, planted: np.ndarray, fps: float, rate: float = 1.0, cycles: int | None = None, length: float | None = None, when: np.ndarray | None = None, log=print) -> tuple[np.ndarray, np.ndarray, dict]:
    """Several cycles as they were filmed, no two alike, cut where the end fits the beginning best; the last difference is taken up near the cut. `when` has the contacts to a fraction of a picture (Feet.edges)."""
    F, wide = len(th), weigh(th)
    way = CubicSpline(np.arange(F), th)
    if length is None:
        T = cycle_length(th)
        most = int((F - 1) // T)
        tries = []
        for n in range(1, (cycles or most) + 1):
            for L in np.linspace(0.96, 1.04, 33) * n * T:
                for a in np.arange(0, F - 1 - L, 0.5):
                    d0, d1 = (way(a + L) - way(a)) / wide, (way(a + L, 1) - way(a, 1)) / wide * T / 6
                    tries.append((np.sqrt((d0**2).mean() + (d1**2).mean()) * (1 + 2.0 / n), n, a, L))
        miss, n, a, L = min(tries)
        log("[clip] how well each number of cycles closes:", {k: round(min(q[0] for q in tries if q[1] == k) / (1 + 2.0 / k), 3) for k in sorted({q[1] for q in tries})})
    else:  # a film that ends as it begins
        T, n, a, L, miss = length, 1, 0.0, F - 1.0, 0.0
    N = max(8, int(round(L / fps / rate * RATE)))
    u = np.arange(N) / N
    D0, D1 = way(a + L) - way(a), way(a + L, 1) - way(a, 1)
    # Half of the difference goes to each side of the cut and fades within half a cycle; the difference in speed goes within a few pictures.
    since, until = u * L, (1 - u) * L
    w0, w1 = min(0.5 * T, 0.45 * L), min(0.3 * T, 0.45 * L)
    fade = lambda x: 1 - (x.clip(0, 1) ** 2 * (3 - 2 * x.clip(0, 1)))
    bump = lambda x: 0.5 * x.clip(0, 1) * (1 - x.clip(0, 1)) ** 2
    out = way(a + u * L) + D0 * (0.5 * fade(since / w0) - 0.5 * fade(until / w0))[:, None] + D1 * (w1 * (bump(since / w1) + bump(until / w1)))[:, None]
    each = T / fps / rate  # seconds a cycle, as it plays
    out = calm(out, RATE, True, 6.0 / each, 11.0 / each) if length is None else calm(out, RATE, True, 4.0, 8.0)
    s = np.clip(np.interp(a + u * L, np.arange(F), np.arange(F)), 0, F - 1)
    on = np.stack([np.interp(s, np.arange(F), (planted if when is None else when)[:, c].astype(float)) > 0.5 for c in range(planted.shape[1])], 1)
    k = RATE / fps * rate
    on = tidy(on, int(4 / k * RATE / 24 + 3), int(5 / k * RATE / 24 + 3), loop=True)
    size = float(np.abs(D0[3:]).max() / RAD)
    log(f"[clip] {n} cycles of {T:.1f} pictures from picture {a:.1f}, {L / fps:.2f} s in the film, {N / RATE:.2f} s here; end and beginning differ by {size:.1f} degrees at most")
    return out, on, {"cycles": int(n), "pictures": round(float(T), 2), "from": float(a), "length": float(L), "seam_deg": round(size, 1)}


def paced(planted: np.ndarray, fps: float, rate: float, high: list[float] | None = None, *, rest: float = 0.4, near: float = 0.28, ease: float = 0.35) -> np.ndarray:
    """A film that shows a jump `rate` times too slowly: which of its pictures each sample of the clip is. How slow it is in the air is known, because a body falls as it falls; pushing off and being
    caught belong to that by their speed, `near` seconds of her own time before and after. Further off, where somebody bends her knees or stands up again, such films are less slow: rate to the power `rest`.
    `high`: what share of its height each flight keeps (landing.able); a lower one is a shorter one, by its root."""
    F = len(planted)
    fine = np.linspace(0, F - 1, 20 * (F - 1) + 1)
    off = np.min([np.clip(np.maximum(a - fine, fine - b), 0, None) for a, b in flights(planted)], 0) / fps / rate
    u = ((off - near) / ease).clip(0, 1)
    local = rate ** (1 - (1 - rest) * u * u * (3 - 2 * u))
    for (a, b), s in zip(flights(planted), high or []):
        local *= 1 + (1 / s - 1) * np.where((fine > a - 0.5) & (fine < b - 0.5), np.sin(np.pi * (fine - a + 0.5) / (b - a)) ** 2, 0)
    t = np.r_[0, np.cumsum(np.diff(fine) / fps * 0.5 * (1 / local[1:] + 1 / local[:-1]))]
    return np.interp(np.linspace(0, t[-1], int(round(t[-1] * RATE)) + 1), t, fine)


def once(th: np.ndarray, planted: np.ndarray, fps: float, rate: float = 1.0, when: np.ndarray | None = None, at: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """The whole film as one act; `at`: which picture of it every sample is, where that is not even."""
    F = len(th)
    N = max(8, int(round((F - 1) / fps / rate * RATE)) + 1)
    s = np.linspace(0, F - 1, N) if at is None else at
    keep, gone = (9.0, 13.0) if flights(planted) else (6.0, 11.0)  # a landing is as sudden as the film's own pictures can show it
    out = calm(CubicSpline(np.arange(F), th)(s), RATE, False, keep, gone)
    k = RATE / fps * rate
    on = np.stack([np.interp(s, np.arange(F), (planted if when is None else when)[:, c].astype(float)) > 0.5 for c in range(planted.shape[1])], 1)
    return out, tidy(on, int(4 / k * RATE / 24 + 3), int(5 / k * RATE / 24 + 3)), {"from": 0.0, "length": float(F - 1)}


def rush(take: Take) -> np.ndarray | None:
    """How a body shown on the spot speeds up over the ground, metres a second squared."""
    return -np.gradient(take.ground, 1 / take.fps, axis=0) if take.ground.ndim == 2 else None


def unused(m: Moves, want: torch.Tensor, take: Take, pick: np.ndarray) -> torch.Tensor:
    """Which arm hangs and does nothing, picture by picture (F, 2), 0 to 1: low, slow, and not on her thighs while she sits."""
    p = m.pose(want, torch.zeros(len(GROW), dtype=D))
    at = m.body.at
    hand = torch.stack([p["P"][:, at[s + "Hand"]] - p["P"][:, at["Spine2"]] for s in ("Left", "Right")], 1).numpy()
    speed = np.linalg.norm(np.gradient(hand, 1 / take.fps, axis=0), axis=2)
    w = hanging(m, p)[2].numpy() * (1 - ((speed - 0.12) / 0.30).clip(0, 1))
    if take.seated is not None:
        w *= 1 - np.convolve(take.seated, np.ones(2 * int(0.4 * take.fps) + 1), "same")[pick, None].clip(0, 1)
    n = max(1, int(0.3 * take.fps))
    k = np.hanning(2 * n + 3)[1:-1]
    low = minimum_filter1d(w, 2 * n + 1, axis=0, mode="nearest")  # only where it has hung there for a while
    return torch.as_tensor(np.stack([np.convolve(np.pad(low[:, a], n, mode="edge"), k / k.sum(), "valid") for a in (0, 1)], 1), dtype=D)


def settle(m: Moves, take: Take, feet: Feet, apart: Apart | None = None, weight: Balance | None = None, *, heavy: float = 1.0, rounds: int = 12, ends: tuple[bool, bool] = (False, False), loose: float = 1.0, roam: tuple[float, float] | None = None, hold: float = 0.005, touch: Touch | None = None, log=print) -> Take:
    """Give the movement to a body of these exact lengths: every angle as near as can be, standing feet stand, nothing under the floor, no arm inside,
    and with `weight` the floor pushes back only where a sole stands on it.

    `ends` holds the first or the last pictures where they are, because another clip joins there. `loose` lets legs and hips go further from what is asked, and
    `roam` lets the whole body come out so many metres further left or right, and further on or back, than asked, if its weight wants it; at the last picture too.
    `hold` is how far chest and head may be from where the film has them over the ground, in metres: legs and hips are to do the rest, as in a person, whose head stays
    where it is while the feet work. `touch` knows when a hand is meant to lie on her own body.
    """
    n = len(take.th)
    pad = min(n, int(0.9 * take.fps)) if take.loop else 0
    pick = np.arange(-pad, n + pad) % n
    want, on = torch.as_tensor(take.th[pick]), take.planted[pick]
    F, K = want.shape
    th = want.clone()
    trust = np.full(K, 1.5 * RAD)
    trust[:3] = (0.012, 0.03, 0.012)
    for k, i in m.slot.items():
        if any(s in k for s in ("UpLeg", "Leg", "Foot")):
            trust[i] = (4.0 if "bend" in k or k.endswith("x") else 1.5) * RAD
        if "ToeBase" in k:
            trust[i] = 6 * RAD
        if k in ("LeftArm side", "RightArm side"):
            trust[i] = 3 * RAD
        if "Leg side" in k and "Up" not in k or "Leg turn" in k and "Up" not in k:
            trust[i] = 0.7 * RAD
    trust[:3] *= loose
    for k, i in m.slot.items():
        if any(s in k for s in ("UpLeg", "Leg", "Foot", "ToeBase")):
            trust[i] *= loose
    if roam:
        trust[0], trust[2] = roam
    keep = torch.as_tensor(trust**-2.0)[None].expand(F, -1).clone()
    for e, at in zip(ends, (slice(0, 3), slice(F - 3, F))):
        if e:
            keep[at] = (0.02 * RAD) ** -2
            if roam and at.start:  # where the way ends is open
                keep[at, 2] = roam[1] ** -2
    touch = touch if touch and touch.any else None
    if touch:
        for s, there_ in touch.on.items():
            near = torch.as_tensor(np.convolve(there_, np.ones(2 * int(0.25 * take.fps) + 1), "same")[pick] > 0)
            for k in touch.arm(s):
                keep[near, k] /= 9
        if apart:
            apart.free = touch.eases(pick)
    idle = None if roam or not apart or np.any(take.ground) or flights(on, 3) else unused(m, want, take, pick)
    if idle is not None:  # an arm that hangs is asked less strictly to keep the film's own angles
        for a, s in enumerate(("Left", "Right")):
            for k in ("Arm bend", "Arm side", "ForeArm bend"):
                wide = torch.as_tensor((3.0 if k == "Arm side" else 6.0) * RAD, dtype=D)
                k = m.slot[s + k]
                held = keep[:, k] > (0.1 * RAD) ** -2  # the ends that another clip joins
                keep[:, k] = torch.where(held, keep[:, k], (1 - idle[:, a]) * keep[:, k] + idle[:, a] * wide**-2)
            idle[keep[:, m.slot[s + "Arm side"]] > (0.1 * RAD) ** -2, a] = 0
    (_, _, low, high), limits, knees, fingers = habits(m), Limits(m), Knees(m), Fingers(m.body)
    stiff = brisk(m, take.fps) * 1.5
    stiff[:3] *= 2
    firm = grip(take.planted, take.fps, take.loop)[pick]
    grow, rushes = torch.zeros(len(GROW), dtype=D), rush(take)
    from .joints import Extension
    extension = Extension(m)
    from .tread import Tread
    skin = m.body.contact_surface()
    tread = Tread(m, skin) if skin is not None else None
    top = torch.as_tensor([m.body.at[k] for k in ("Spine2", "Head")])
    joints = lambda p: m.rows(p, torch.arange(F)[:, None].expand(-1, 2), m.pivot[top][None].expand(F, -1, -1), top[None, :, None].expand(F, -1, 1), torch.ones(F, 2, 1, dtype=D))
    there = joints(m.pose(want, grow))[0][..., [0, 2]]
    way = apart.round(m.pose(want, grow), take.fps) if apart else None
    chair = Seat(m.body, m)
    if take.seated is not None:
        chair.on, chair.high = take.seated[pick], take.seat
    if weight:
        weight.held = chair.carried(take.fps)
    ground = torch.as_tensor(take.ground, dtype=D)  # one speed, or one for every picture
    if ground.dim() == 2:
        ground = 0.5 * (ground[1:] + ground[:-1])
    # A gait change solves the root and the contacts together. Only
    # compare costs after all terms have reached their final stiffness.
    from .descent import Descent
    hard = 5
    line = Descent() if roam is not None and rounds > hard else None
    for r in range(rounds + int(line is not None)):
        p = m.pose(th, grow)
        R = Rows(F, K, 1)
        # Once everything has found its place the floor is hard: no skin goes deeper than it gives way.
        feet.rows(R, p, firm, ground, take.fps, min(1.0, 0.02 * 4.0**r), 1, None, deep=0.0015 if r < hard else 0.0004)
        if not np.any(take.ground):
            feet.stay(R, p, on, take.fps, min(1.0, 0.02 * 4.0**r), 1)
            chair.rows(R, p, take.fps, min(1.0, 0.02 * 4.0**r), 1)
        if apart and r >= 2:
            apart.rows(R, p, 1, 4.0)
            if way:
                apart.past(R, p, way)
        if idle is not None:
            let_hang(R, m, p, th, idle)
        if touch:
            told = touch.rows(R, p, pick, min(1.0, 0.05 * 2.0**r), 1)
        if weight and r >= 1:
            weight.rows(R, p, on, take.fps, heavy, 1, None if rushes is None else rushes[pick])
        R.plain("film", th - want, keep)
        if hold and not roam:
            X, J, _ = joints(p)
            R.add("hold", (X[..., [0, 2]] - there).reshape(F, -1), J[..., [0, 2]].transpose(2, 3).reshape(F, 4, K), torch.full((F, 4), hold**-2.0, dtype=D))
        over = torch.where(th > high, th - high, torch.where(th < low, th - low, torch.zeros((), dtype=D)))
        R.plain("limit", over, (over != 0).to(D) / RAD**2)
        limits.rows(R, th, RAD)
        knees.rows(R, p, 0.003)
        fingers.rows(R, m, p, 0.0006)
        R.smooth("smooth", th - want, stiff)
        if line is not None and r >= hard:
            improved, th = line.consider(th, R.cost)
            if r == rounds:
                th = line.best
                break
            if not improved:
                continue
        step, _ = R.solve(torch.full((K,), 1e-3, dtype=D), torch.ones(1, dtype=D), **extension.step(th))
        th = th + step * min(1.0, 12 * RAD / max(1e-9, float(step[:, 3:].abs().max())))
    all_ = th.numpy()
    th = all_[pad : pad + n].copy()
    if h := pad // 2:  # both ends were solved twice, once in the middle and once at the edge: they go over into each other, so that nothing is left at the cut
        w = (0.5 + 0.5 * np.arange(h) / h)[:, None]
        th[:h] = w * all_[pad : pad + h] + (1 - w) * all_[pad + n : pad + n + h]
        w = w[::-1]
        th[n - h :] = w * all_[pad + n - h : pad + n] + (1 - w) * all_[pad - h : pad]
    if tread is not None:
        from .tread import anchored_floor
        from .feet import PRESS
        h = tread.bottom(m.pose(torch.as_tensor(th), grow))
        clearance = -max(PRESS.values())-h.min(dim=1).values.numpy()
        th[:,1] += anchored_floor(clearance,keep[pad:pad+n,1].numpy(),float(stiff[1]),take.loop)
    out = Take(th, take.fps, take.planted, take.ground, take.loop, dict(take.notes), take.seated, take.seat)
    if apart:
        apart.free = None
    out.notes |= judge(m, out, feet, apart, weight) | (told if touch else {})
    log(f"[clip] on our own lengths: {out.notes['feet']}, {out.notes.get('arms')}, weight {out.notes.get('weight')}, off the film by {np.degrees(np.abs(out.th[:, 3:] - take.th[:, 3:]).max()):.1f} degrees at most, {np.degrees(np.sqrt(((out.th[:, 3:] - take.th[:, 3:]) ** 2).mean())):.2f} in general")
    return out


def judge(m: Moves, take: Take, feet: Feet, apart: Apart | None = None, weight: Balance | None = None) -> dict:
    """Creeping soles, floating and sinking, arms inside, weight that falls beside the feet, and whether a loop closes."""
    wrap = 3 if take.loop else 0
    th = np.vstack([take.th, take.th[:wrap]]) if wrap else take.th
    on = np.vstack([take.planted, take.planted[:wrap]]) if wrap else take.planted
    p = m.pose(torch.as_tensor(th), torch.zeros(len(GROW), dtype=D))
    out = {"feet": feet.judge(p, on, take.ground, take.fps)}
    if apart:
        out["arms"] = apart.judge(m.pose(torch.as_tensor(take.th[:: max(1, len(take.th) // 120)]), torch.zeros(len(GROW), dtype=D)))
    if weight:
        q = rush(take)
        chair = Seat(m.body, m)
        if take.seated is not None:
            chair.on = np.r_[take.seated, take.seated[:wrap]]
        weight.held = chair.carried(take.fps)
        out["weight"] = weight.judge(p, on, take.fps, q if q is None or not wrap else np.vstack([q, q[:wrap]]))
    a = np.diff(take.th, 2, axis=0)
    if take.loop:
        d = np.diff(np.vstack([take.th[-2:], take.th[:2]]), 2, axis=0)
        usual = np.quantile(np.abs(a), 0.98, axis=0) + 1e-4
        out["seam"] = round(float((np.abs(d).max(0) / usual).max()), 2)  # below about 1.5 nobody can find it
    # Jolts: how hard the hips are pushed up or down, in body weights, and what trembles faster than a person can.
    P = p["P"].numpy()
    hips = P[:, m.body.at["Hips"], 1]
    out["kick_g"] = round(float(np.abs(np.diff(hips, 2)).max() * take.fps**2 / 9.81), 2)
    if take.fps > 40:
        ends = [m.body.at[s + k] for s in ("Left", "Right") for k in ("Leg", "Foot", "ForeArm", "Hand")]
        x = P[: len(take.th), ends].reshape(len(take.th), -1)
        off = (x - calm(x, take.fps, take.loop, 8.0, 10.0)).reshape(len(x), -1, 3)
        out["tremble_mm"] = round(float(np.sqrt((off**2).sum(2).mean(0)).max() * 1000), 2)
    v = np.degrees(np.abs(np.diff(take.th[:, 3:], axis=0)).max() * take.fps)
    out["fastest_deg_s"] = round(float(v))
    return out


def landings(take: Take, names: list[str], side: str = "Left") -> np.ndarray:
    """Times (s) at which a heel, or whatever part of that foot comes down first, lands in a loop."""
    k = names.index(side + "Heel")
    c = take.planted[:, k : k + 3].any(1).astype(int)
    return np.flatnonzero(np.diff(np.r_[c[-1], c]) == 1) / take.fps


def runs(planted: np.ndarray) -> bool:
    """Somebody runs who is in the air more often than on both feet."""
    left, right = planted[:, :3].any(1), planted[:, 3:].any(1)
    return bool((~left & ~right).mean() > (left & right).mean())


def natural_rate(speed: float, seconds: float, tall: float, running: bool = False, most: float = 2.5) -> float:
    """Films run slow. How much too slow, from how people of this height move.

    Walking, the length of a step and the number of steps a minute keep one proportion. Running, the number of steps hardly changes with speed: about 160 a
    minute at 1.66 m.
    """
    step, cadence = speed * seconds / 2, 120 / seconds
    if running:
        return float(np.clip(160 * (1.66 / tall) ** 0.5 / cadence, 1.0, most))
    return float(np.clip(step / cadence / (0.0061 * tall / 1.66), 1.0, most))


@contextlib.contextmanager
def listing(d: Path):
    """The list of clips a page reads, to be changed. It changes in one go, and every file has a name of its own, so whoever loads the page meanwhile finds the old clips or the new ones and never half of both."""
    d.mkdir(parents=True, exist_ok=True)
    with (d / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index, new = d / "clips.json", d / ".clips.new"
        rows = json.loads(index.read_text()) if index.is_file() else []
        files = lambda: {r["file"] for r in rows} | {r["face"]["file"] for r in rows if r.get("face")}
        was = files()
        yield rows
        new.write_text(json.dumps(rows, indent=1))
        os.replace(new, index)
        for f in d.glob("*.bin"):
            if f.name in was - files():
                os.utime(f)  # a page may be about to ask for it
            elif f.name not in files() and time.time() - f.stat().st_mtime > 1200:
                f.unlink()


def put(rows: list[dict], row: dict) -> None:
    """A partial rebuild must preserve the order of the complete library."""
    name = row["name"]
    for i, current in enumerate(rows):
        if current["name"] == name:
            rows[i:] = [row] + [r for r in rows[i+1:] if r["name"] != name]
            return
    rows.append(row)


def write(body: Body, m: Moves, take: Take, name: str, source: dict, home: Path = OUT, shelf: list[dict] | None = None, **more) -> dict:
    """The clip for the page: 60 turns a second for every bone that moves, as 16-bit numbers. With `shelf` its line goes there, for a whole list that is published at once."""
    th = torch.as_tensor(take.th)
    q = body.quats(m.pose(th, torch.zeros(len(GROW), dtype=D))["L"])
    q[:, body.at["Hips"]] = Rotation.from_euler("YXZ", take.th[:, 3:6]).as_quat()
    flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(2) < 0, -1, 1), axis=0)
    q[1:] *= flip[..., None]
    move = [k for k, n in enumerate(body.names) if "Twist" not in n and np.abs(q[:, k] - [0, 0, 0, 1]).max() > 1e-5]
    d = home / body.who
    d.mkdir(parents=True, exist_ok=True)
    raw = np.rint(q[:, move].reshape(-1, 4) * 32767).astype("<i2").tobytes() + take.th[:, :3].astype("<f4").tobytes()
    pace = take.ground.ndim == 2
    if pace:  # the ground's own speed, picture by picture
        raw += take.ground.astype("<f4").tobytes()
        more["pace"] = True
    file = f"{name}.{hashlib.sha1(raw).hexdigest()[:8]}.bin"
    (d / f".{file}").write_bytes(raw)
    os.replace(d / f".{file}", d / file)
    edges = lambda c: np.flatnonzero(np.diff(np.r_[0, take.planted[:, c].astype(int), 0]))
    names = [s + p for s in ("Left", "Right") for p in ("Heel", "Ball", "Toes")]
    # A foot has left with the last sample that has it on the floor: from there to the next one it is on its way already.
    over = lambda b: b - 0.9 if b < len(take.planted) else b
    touch = [dict(part=k, start=round(a / take.fps, 3), end=round(over(b) / take.fps, 3)) for c, k in enumerate(names) for a, b in zip(edges(c)[::2], edges(c)[1::2])]
    reach = {k: [round(float(np.degrees(take.th[:, i].min()))), round(float(np.degrees(take.th[:, i].max())))] for k, i in m.slot.items() if i > 5 and any(s in k for s in ("Arm bend", "Arm side", "Leg bend", "Leg side", "Hand x", "Hand z", "Foot x", "turn", "Spine1 y", "Neck y", "Head y")) and np.abs(take.th[:, i]).max() > 20 * RAD}
    if take.loop and (land := landings(take, names)).size:
        more["landings"] = [round(float(v), 3) for v in land]  # a left heel comes down: where one clip can go over into another in step
    if take.seated is not None:
        chair = Seat(body, m)
        chair.on = take.seated
        k = np.flatnonzero(take.seated)
        more["seat"] = chair.block(m.pose(th, torch.zeros(len(GROW), dtype=D)), take.seat) | take.notes.get("place", {}) | {"from": round(k[0] / take.fps, 3), "to": round((k[-1] + 1) / take.fps, 3)}
    row = dict(name=name, file=file, samples=len(q), fps=take.fps, loop=take.loop, bones=[body.names[k] for k in move], ground=None if pace else [round(float(v), 4) for v in take.ground], speed=round(float(np.linalg.norm(take.ground, axis=-1).max()), 3), contacts=touch, reach=reach, notes=take.notes, source=source, bytes=len(raw), body=body.sha, **more)
    if shelf is not None:
        put(shelf, row)
    else:
        with listing(d) as rows:
            put(rows, row)
    return row
