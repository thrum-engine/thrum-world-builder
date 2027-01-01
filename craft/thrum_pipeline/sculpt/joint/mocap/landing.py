"""A landing as hard as it has to be.

Twenty-four pictures a second spread a blow over three of them, and every smoothing after that takes more of it away. But the blow is known. In the air
nothing holds a body, so it falls with gravity and comes down as fast as its time in the air says. On the ground the floor has to turn that speed into the one
she leaves with, in the time that her feet stand. How hard it pushes at every moment is what is asked for here: never less than nothing, nothing at the instant
of touching, one blow after landing, and otherwise as evenly as the way of her weight in the film allows. Hips and everything on them follow that way; the
feet stay where they are and the legs bend as they must.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

from .balance import G, Balance, flights
from .rig import SIDES
from .solve import D, GROW, Moves

FINE = 240  # steps a second in which the push is worked out
BLOW, WIDE = 0.075, 0.022  # seconds from touching to the blow, and how long it lasts
PUSH, BEAR = 2.3, 3.2  # body weights: what two legs give on average, at the most, on their way up to a jump, and what somebody who lands softly lets the floor give at any moment
CAUGHT = 0.40  # share of the fall that the blow alone takes up, where there is time for more than one push


def pose(m: Moves, th: np.ndarray) -> dict:
    return m.pose(torch.as_tensor(th), torch.zeros(len(GROW), dtype=D))


def heart(m: Moves, weight: Balance, th: np.ndarray) -> np.ndarray:
    """How high the middle of all weight is in every picture."""
    p, j = pose(m, th), weight.j
    x = (p["G"][:, j] @ (weight.x - m.pivot[j])[None, ..., None])[..., 0] + p["P"][:, j]
    return (x[..., 1] @ weight.w).numpy()


def able(m: Moves, weight: Balance, th: np.ndarray, on: np.ndarray, rate: float) -> list[float]:
    """What share of its height every flight keeps. A film lets people fly higher than their legs could throw them from where they crouched: the speed to leave with comes from the way up and from what
    legs can push."""
    H, out, last = heart(m, weight, th), [], 0
    for a, b in flights(on, max(3, int(0.05 * rate))):
        T = (b - a) / rate
        # Support changes halfway between adjacent samples. Use the same
        # instants for the launch velocity and push distance as for landing.
        start, end = .5 * (H[a-1] + H[a]), .5 * (H[b-1] + H[b])
        fast = (end - start) / T + 0.5 * G * T
        way = start - H[max(last, a - int(0.8 * rate)) : a].min()
        out.append(float(min(1.0, 2 * G * max(way, 0.02) * (PUSH - 1) / max(fast, 0.1) ** 2)))
        last = b
    return out


def lower(m: Moves, weight: Balance, th: np.ndarray, on: np.ndarray, rate: float, share: list[float]) -> np.ndarray:
    """The same movement with flights that keep only that share of their height."""
    H, out = heart(m, weight, th), th.copy()
    for (a, b), s in zip(flights(on, max(3, int(0.05 * rate))), share):
        k = np.arange(a, b)
        start, end = .5 * (H[a-1] + H[a]), .5 * (H[b-1] + H[b])
        out[k, 1] -= (1 - s) * (H[k] - np.interp(k, [a-.5, b-.5], [start, end]))
    return out


def airborne(m: Moves, weight: Balance, th: np.ndarray, on: np.ndarray, rate: float, picture: np.ndarray | float, log=print) -> np.ndarray:
    """When she is really in the air. A film shows to about one of its pictures when a foot leaves and lands, and half of that already makes her jump off a third too fast. But the middle of her weight
    is known the whole time, and in the air it goes along one parabola, into which it goes with the speed that it had on the ground. `picture`: how long one picture of the film lasts, here or everywhere, in seconds."""
    H, time, on = heart(m, weight, th), np.arange(len(th)) / rate, on.copy()
    speed, most = np.gradient(gaussian_filter1d(H, 0.9, mode="nearest"), 1 / rate), int(round(0.07 * rate))
    moved = []
    for a, b in flights(on, max(3, int(0.05 * rate))):
        one = float(np.mean(np.broadcast_to(picture, len(th))[a:b]))
        best = (np.inf, 0, 0)
        for p in range(-most, most + 1):
            for q in range(-most, most + 1):
                t0, t1 = (a + p - 0.5) / rate, (b + q - 0.5) / rate
                if a + p < 2 or b + q > len(th) - 3 or t1 - t0 < 0.08:
                    continue
                y0, y1 = np.interp([t0, t1], time, H)
                mid, up = 0.5 * (t0 + t1), (y1 - y0) / (t1 - t0)
                k = np.linspace(t0, t1, 16)
                y = 0.5 * (y0 + y1) + 0.5 * G * (0.5 * (t1 - t0)) ** 2 + up * (k - mid) - 0.5 * G * (k - mid) ** 2
                fast = np.array([up + G * (mid - t0), up - G * (t1 - mid)]) - np.interp([t0, t1], time, speed)
                cost = np.mean((y - np.interp(k, time, H)) ** 2) / 0.006**2 + (fast**2).sum() / 0.2**2 + (p * p + q * q) / (one * rate) ** 2
                best = min(best, (cost, p, q))
        _, p, q = best
        left, back = on[a - 1].copy(), on[min(b, len(on) - 1)].copy()
        on[a : a + max(0, p)] = left
        on[a + min(0, p) : a] = False
        on[b : b + max(0, q)] = False
        on[b + min(0, q) : b] = back
        moved.append((p / rate, q / rate))
    if moved:
        log("[landing] in the air, off the floor and back later than read by", ", ".join(f"{1000 * p:+.0f} and {1000 * q:+.0f}" for p, q in moved), "ms")
    return on


def push(T: float, start: tuple[float, float], end: tuple[float, float], t: np.ndarray, y: np.ndarray, ends: tuple[float, float], film: float) -> tuple[np.ndarray, np.ndarray]:
    """How hard the floor pushes from touching to leaving, in body weights, and where that takes the weight at the times t.

    start, end: height and speed there. y: the way the film has it, at t, and `film` how near to keep to it (m); right after touching it says nothing, because its
    pictures are too far apart for that. ends: the push at both ends, nothing where she flies and her weight where she stands.
    """
    n = max(16, int(round(T * FINE)))
    h = T / n
    mid = (np.arange(n) + 0.5) * h
    s = np.r_[t, T][:, None]
    since = np.clip(s - (mid - h / 2), 0, None)
    way = G * np.where(since < h, 0.5 * since**2, h * (since - h / 2))  # what one step of the push has moved her by at time s
    free = start[0] + start[1] * s[:, 0] - 0.5 * G * s[:, 0] ** 2
    fell = max(0.0, -start[1]) if ends[0] == 0 else 0.0
    blow = np.exp(-(((mid - BLOW) / WIDE) ** 2) / 2) * CAUGHT * fell / (G * WIDE * np.sqrt(2 * np.pi)) if T > 0.30 else np.zeros(n)
    bend = np.diff(np.eye(n), 2, axis=0) / h**2 * np.sqrt(h / T) / 550
    first, last = np.eye(n)[:1], np.eye(n)[-1:]
    say = (np.clip((t - 0.05) / 0.10, 0, 1) if ends[0] == 0 else np.ones(len(t))) / film
    A = [way[:-1] * say[:, None], way[-1:] / 2e-4, np.full((1, n), G * h) / 2e-3, bend, first / 0.1, last / 0.1]
    b = [(y - free[:-1]) * say, (end[0] - free[-1:]) / 2e-4, np.array([end[1] - start[1] + G * T]) / 2e-3, bend @ blow, [ends[0] / 0.1], [ends[1] / 0.1]]
    f = lsq_linear(np.vstack(A), np.concatenate([np.ravel(q) for q in b]), bounds=(0, BEAR if T > 0.30 else 8)).x
    return f, (free + way @ f)[:-1]


def bounded_step(normal: torch.Tensor, force: torch.Tensor, joint: int, lower: torch.Tensor) -> torch.Tensor:
    """Least squares with one constrained joint, in every frame independently.

    The free angles must absorb what the bend limit disallows. Clamping a knee
    after the solve leaves the hip and foot rotations for a different leg.
    """
    step = torch.linalg.solve(normal, force)
    fixed = step[:, joint, 0] < lower
    if fixed.any():
        # Enforce x[joint] = lower via the Schur complement. The correction
        # follows the inverse Hessian, so the remaining equations still hold.
        rhs = torch.zeros_like(force[fixed])
        rhs[:, joint, 0] = 1
        direction = torch.linalg.solve(normal[fixed], rhs)
        scale = (lower[fixed] - step[fixed, joint, 0]) / direction[:, joint, 0]
        step[fixed] += direction * scale[:, None, None]
    return step[..., 0]


def legs(m: Moves, th: np.ndarray, was: np.ndarray, along: dict[str, np.ndarray], rounds: int = 9) -> np.ndarray:
    """The same movement with every foot where `was` has it, wherever the hips are now; `along`: how much of the hips' way (0 to 1) each foot goes with them."""
    names, at = m.body.names, m.body.at
    out = torch.as_tensor(th).clone()
    frames, spots = torch.arange(len(th)), {}
    for s in SIDES:
        a, b = m.pivot[at[s + "Foot"]], m.pivot[at[s + "ToeBase"]]
        x = torch.stack([a, b, a + torch.tensor([0.0, -0.05, -0.04], dtype=D)])
        j = torch.tensor([at[s + "Foot"]] * 3)
        spots[s] = x, j, [m.slot[s + k] for k in ("UpLeg bend", "UpLeg side", "UpLeg turn", "Leg bend", "Foot x", "Foot y", "Foot z")]
    look = lambda p, s: m.rows(p, frames[:, None].expand(-1, 3), spots[s][0][None].expand(len(th), -1, -1), spots[s][1][None, :, None].expand(len(th), -1, 1), torch.ones(len(th), 3, 1, dtype=D))
    p0 = pose(m, was)
    up = torch.as_tensor(th[:, 1] - was[:, 1])
    goal = {s: look(p0, s)[0] + torch.stack([0 * up, up * torch.as_tensor(along[s]), 0 * up], 1)[:, None] for s in SIDES}
    # The ball holds its place. Where a leg is not long enough for all of the foot, the heel comes up a little, as heels do.
    firm = torch.tensor([0.12, 1.0, 0.12], dtype=D).repeat_interleave(3)[:, None]
    dear = torch.tensor([1.0, 3.0, 12.0, 1.0, 1.0, 3.0, 3.0], dtype=D) * 2e-6  # a knee is bent before a leg is turned
    # Nobody pushes off until her knees are locked: a leg goes hardly straighter than it does in the film, and what is missing then is the heel's to give.
    bend = {s: torch.as_tensor(was[:, m.slot[s + "Leg bend"]]) for s in SIDES}
    straight = {s: torch.minimum(b, (b - 0.07).clamp_min(-0.02)) for s, b in bend.items()}
    for _ in range(rounds):
        p = pose(m, out.numpy())
        for s in SIDES:
            X, J, _ = look(p, s)
            k = spots[s][2]
            J, r = firm * J[:, :, k].transpose(2, 3).reshape(len(th), 9, len(k)), firm * (X - goal[s]).reshape(len(th), 9, 1)
            knee = m.slot[s + "Leg bend"]
            step = bounded_step(J.transpose(1, 2) @ J + torch.diag(dear), -J.transpose(1, 2) @ r,
                                k.index(knee), straight[s] - out[:, knee])
            out[:, k] += step.clamp(-0.25, 0.25)
    return out.numpy()


def land(m: Moves, weight: Balance, take, log=print, most: float | None = None):
    """The take with its flights falling freely and its landings caught as hard as they have to be. `most`: metres a second, faster than which she never comes down;
    where the way of her weight would have it so, she meets the floor on a longer leg and sinks from there."""
    rate, n = take.fps, len(take.th)
    turns = 3 if take.loop else 1
    th = np.concatenate([take.th] * turns)
    on = np.concatenate([take.planted] * turns)
    air = flights(on, max(3, int(0.05 * rate)))
    if not air:
        return take
    time = np.arange(len(th)) / rate
    was = heart(m, weight, th)
    goal, told = was.copy(), []
    # In the air: the one parabola from where she leaves to where she lands.
    curve, P = [], pose(m, th)["P"].numpy() if most else None
    at_, long = m.body.at, np.linalg.norm(m.body.pivot[m.body.at["LeftUpLeg"]] - m.body.pivot[m.body.at["LeftLeg"]]) + np.linalg.norm(m.body.pivot[m.body.at["LeftLeg"]] - m.body.pivot[m.body.at["LeftFoot"]])

    def room(k: int) -> float:
        """How much higher the hips could be in picture k before the legs that stand there are straight."""
        free = []
        for i, s in enumerate(SIDES):
            if on[k, 3 * i : 3 * i + 3].any():
                d = P[k, at_[s + "UpLeg"]] - P[k, at_[s + "Foot"]]
                free.append(np.sqrt(max(0.0, (0.997 * long) ** 2 - d[0] ** 2 - d[2] ** 2)) - d[1])
        return max(0.0, min(free, default=0.0))

    for a, b in air:
        t0, t1 = (a - 0.5) / rate, (b - 0.5) / rate
        mid, t = 0.5 * (t0 + t1), time[a:b]
        y0, y1 = (np.interp([s - 1 / rate, s, s + 1 / rate], time, goal).mean() for s in (t0, t1))
        if most and (up := (0.5 * G * (t1 - t0) - most) * (t1 - t0) - (y1 - y0)) > 0:
            up = min(up, 0.88 * min(room(q) for q in range(b, min(b + 4, len(th)))))  # with her weight, not only her hips
            y1 += up
            u = ((time - t1) / 0.35).clip(0, 1)
            goal += np.where(time >= t1, up * (1 - u * u * (3 - 2 * u)), 0)
        c1 = (y1 - y0) / (t1 - t0)
        c0 = 0.5 * (y0 + y1) + 0.5 * G * (0.5 * (t1 - t0)) ** 2
        at = lambda s, c0=c0, c1=c1, mid=mid: (c0 + c1 * (s - mid) - 0.5 * G * (s - mid) ** 2, c1 - G * (s - mid))
        curve.append((t0, t1, at))
        goal[a:b] = at(t)[0]
    film, was = was, np.where(np.any([(time >= (a - 0.5) / rate) & (time < (b - 0.5) / rate) for a, b in air], 0), was, goal)
    slope = np.gradient(was, 1 / rate)
    carried = (1 + np.gradient(slope, 1 / rate) / G).clip(0, 3)
    # On the ground between two flights, before the first and after the last.
    parts = [(curve[i][1], curve[i + 1][0], curve[i][2](curve[i][1]), curve[i + 1][2](curve[i + 1][0]), (0.0, 0.0)) for i in range(len(curve) - 1)]
    if not take.loop:
        k = max(0, int(curve[0][0] * rate) - int(0.55 * rate))
        parts.insert(0, (time[k], curve[0][0], (was[k], slope[k]), curve[0][2](curve[0][0]), (1.0 if k else float(carried[2]), 0.0)))
        k = min(len(th) - 1, int(curve[-1][1] * rate) + int(0.9 * rate))
        parts.append((curve[-1][1], time[k], curve[-1][2](curve[-1][1]), (was[k], slope[k]), (0.0, 1.0 if k + 1 < len(th) else float(carried[-3]))))
    for t0, t1, start, end, ends in parts:
        k = np.flatnonzero((time >= t0) & (time <= t1))
        if t1 - t0 < 0.08 or not len(k):
            continue
        short = t1 - t0 < 0.30  # one push, as in running: there is no time to sink any other way than the push itself has it
        for near in (0.04, 0.025) if short else (0.02, 0.012, 0.008):
            f, y = push(t1 - t0, start, end, time[k] - t0, was[k], ends, near)
            if y.min() > was[k].min() - (0.025 if short else 0.008):  # hardly deeper than the film shows
                break
        goal[k] = y
        if ends[0] == 0:
            early = f[: int(0.2 * FINE)]
            told.append((start[1], f.max(), early.argmax() / FINE, early.max(), start[0] - y.min(), start[0] - was[k].min()))
    was = film
    lift = goal - was
    if np.abs(lift).max() > 0.25:
        raise ValueError(f"a jump that cannot be right: weight and time in the air are {np.abs(lift).max():.2f} m apart (does the film run slower than it was read?)")
    # A foot that stands stays, one that is in the air goes with the hips, and between the two it takes a moment.
    along = {}
    for i, s in enumerate(SIDES):
        stands = np.flatnonzero(on[:, 3 * i : 3 * i + 3].any(1))
        k = np.arange(len(th))[:, None] - stands[None]
        since, until = (np.where(q >= 0, q, 9 * rate).min(1) / rate if len(stands) else np.full(len(th), 1.0) for q in (k, -k))
        # It leaves with the hips at once where they are higher than in the film, but never follows them into the floor, and it comes down to its place in good time.
        quick = np.where(lift > 0, 0.03, 0.07)
        u = np.minimum((since - np.where(lift > 0, 0.5, 1.0) / rate) / quick, (until - 1.0 / rate) / 0.07).clip(0, 1)
        along[s] = u * u * (3 - 2 * u)
        sole = weight.feet.where(pose(m, th))[:, (weight.feet.group >= 3 * i) & (weight.feet.group < 3 * i + 3), 1].min(1).values.numpy()
        along[s] = np.where(lift < 0, np.minimum(along[s], (sole + 0.003).clip(0) / np.maximum(-lift, 1e-6)), along[s])
    out = th.copy()
    up = np.zeros(len(th))
    for _ in range(3):
        up += (lift - (heart(m, weight, out) - was)) / 0.88  # the legs do not go along all the way
        out = th.copy()
        out[:, 1] += up
        out = legs(m, out, th, along)
    cut = slice(n, 2 * n) if take.loop else slice(0, n)
    told = np.array(told)
    if len(told):
        v, top, at, early, deep, before = np.median(told, 0)
        log(f"[landing] {len(told) // turns or 1} landings: down at {-v:.2f} m/s, the floor pushes with {early:.1f} body weights after {at * 1000:.0f} ms, {top:.1f} at most; her weight sinks {deep * 1000:.0f} mm, {before * 1000:.0f} in the film; hips moved by {np.abs(up[cut]).max() * 1000:.0f} mm at most")
    take.th = out[cut]
    take.notes = dict(take.notes) | {"landing": {k: round(float(q), 3) for k, q in zip(("falls_m_s", "most", "after_s", "blow", "sinks_m", "film_sinks_m"), np.median(told, 0))}} if len(told) else take.notes
    return take
