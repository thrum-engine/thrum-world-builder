"""Does she move like a person? What the page shows of a character, 60 times a second, measured against what people do; every fault with its moment.

    python -m thrum_pipeline.sculpt.joint.mocap.check <actor id> [Clip …] [again] [all]      each clip out of standing and back, and the gaits into each other
    … check <actor id> Film=Walk@3,Run@9,Idle@15 …                                           one sequence as somebody asks for it, under a name of its own

It looks at the bones after everybody has moved them (web/lab/motion/tools/trace.mjs), so it judges clips, what lies between them, and whoever adds to them.
`--surfaces` also measures both arms against the posed torso and legs, including transitions.
`again` judges the traces that are there. Whoever adds a clip, a person or a layer runs it before anybody looks.
"""

from __future__ import annotations

import json
import os
import subprocess as sp
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ....contract import ROOT
from .clip import OUT
from .joints import Fingers, beyond
from .rig import HOME, SIDES, Body, unit

RATE, G = 60, 9.81
TRACE = ROOT / "web/lab/motion/tools/trace.mjs"
# What nobody does, or only somebody who falls. Degrees, metres, seconds.
STRAIGHT, KNEE_IN, WRIST, NECK = -5.0, 8.0, 72.0, (80.0, 58.0, 48.0)
SLIP, DROP, STILL, PEAK, FALL = 0.014, 0.025, 0.5, 0.125, 0.15
TIGHT = 0.90  # of the radii of two fingers of one hand together: nearer than that their middle lines never come
TURNS = 250.0  # degrees a second: the trunk of somebody who runs reaches 170, in a hop 120
ASIDE = 6.0  # degrees that hips, chest and head may on average be turned away from the way she goes
SOLE = (-3.0, 1.0)  # millimetres between which the lowest skin of a foot lies while it stands, the soft body's own part included
LEAST = {"Hips": (2.5, 45.0), "Head": (3.0, 55.0), "LeftHand": (14.0, 330.0), "RightHand": (14.0, 330.0)}  # pushes (m/s²) and jerks (m/s³) that nobody would notice


@dataclass
class Fault:
    way: str
    time: float
    clip: str
    what: str
    size: float  # 1 is just at the limit

    def __str__(self) -> str:
        return f"{self.size:5.1f} ×  {self.way:<11} {self.time:6.2f} s  {self.clip:<14} {self.what}"


class Seen:
    """One trace of the page."""

    def __init__(self, folder: Path, name: str, body: Body) -> None:
        d = json.loads((folder / f"{name}.json").read_text())
        X = np.fromfile(folder / f"{name}.f32", "<f4").astype(np.float64).reshape(len(d["rows"]), len(d["bones"]), 7)
        i = [d["bones"].index(n) for n in body.names]
        self.name, self.body, self.P, self.q = name, body, X[:, i, :3], X[:, i, 3:]
        r = d["rows"]
        self.clip = np.array([q[0] for q in r])
        num = np.array([[float(v) for v in q[1:]] for q in r])
        self.t, self.rest, self.plant, self.ground, self.way, self.load = num[:, 0], num[:, 1], num[:, 2:4] > 0.5, num[:, 4:6], num[:, 6:8], num[:, 8]
        self.contact = d.get("contact", [])
        self.clearance = d.get("clearance")
        self.low = num[:, 9:11] if num.shape[1] > 10 else None  # the lowest skin of each foot as it is drawn, millimetres
        self.F, self.time = len(r), np.arange(len(r)) / RATE
        self.clips, self.acts = {c["name"]: c for c in d["clips"]}, d["acts"]
        self.at = body.at
        self.over = self.P + np.stack([self.way[:, 0], np.zeros(self.F), self.way[:, 1]], 1)[:, None]  # where she is on the ground that she has covered

    def turned(self, bone: str, v) -> np.ndarray:
        return Rotation.from_quat(self.q[:, self.at[bone]]).apply(np.asarray(v, float))

    def between(self, a: str, b: str) -> Rotation:
        """How bone b is turned as bone a sees it."""
        return Rotation.from_quat(self.q[:, self.at[a]]).inv() * Rotation.from_quat(self.q[:, self.at[b]])

    def skin(self, x: np.ndarray, j: np.ndarray, w: np.ndarray, P: np.ndarray) -> np.ndarray:
        out = np.zeros((self.F, len(x), 3))
        for b in np.unique(j[w > 0]):
            share = np.where(j == b, w, 0).sum(1)
            k = np.flatnonzero(share)
            R = Rotation.from_quat(self.q[:, b]).as_matrix()
            out[:, k] += share[k][None, :, None] * (np.einsum("fab,nb->fna", R, x[k] - self.body.pivot[b]) + P[:, b][:, None])
        return out

    @property
    def changes(self) -> list[tuple[int, str, str]]:
        k = np.flatnonzero(self.clip[1:] != self.clip[:-1]) + 1
        return [(int(i), str(self.clip[i - 1]), str(self.clip[i])) for i in k]

    def steady(self, clip: str) -> np.ndarray:
        """Where this clip plays by itself, away from what came before and comes after."""
        on = self.clip == clip
        for i, _, _ in self.changes:
            on[max(0, i - 3) : i + 36] = False
        return on

    def leaps(self, clip: str) -> bool:
        """Whether this clip leaves the ground: it has moments in which no part of a sole touches."""
        c = self.clips.get(clip)
        if not c:
            return False
        if "leaps" not in c:
            t = np.arange(0, c["long"], 1 / RATE)
            c["leaps"] = bool(c["contacts"]) and int((~np.any([(t >= q["start"]) & (t < q["end"]) for q in c["contacts"]], axis=0)).sum()) > 4
        return c["leaps"]

    def says(self, i: int) -> str:
        return f"{self.clip[i]} {self.t[i]:.2f}"


def knees(s: Seen, side: str) -> tuple[np.ndarray, np.ndarray]:
    """How far a knee is bent, and how far it has fallen inward, seen from where hips and foot face; degrees."""
    H, K, A = (s.P[:, s.at[side + n]] for n in ("UpLeg", "Leg", "Foot"))
    t, c = unit(K - H), unit(A - K)
    axis = s.turned(side + "UpLeg", [1, 0, 0])
    bend = np.degrees(np.arctan2((np.cross(t, c) * axis).sum(1), (t * c).sum(1)))
    f = unit((s.turned("Hips", [0, 0, 1]) + s.turned(side + "Foot", [0, 0, 1])) * [1, 0, 1])
    left = np.cross([0, 1, 0], f)
    lean = lambda v: np.degrees(np.arctan2((v * left).sum(1), np.maximum(-v[:, 1], 0.05)))
    inward = (lean(c) - lean(t)) * (1 if side == "Left" else -1)
    flat = np.minimum(np.linalg.norm(t - (t * f).sum(1)[:, None] * f, axis=1), np.linalg.norm(c - (c * f).sum(1)[:, None] * f, axis=1))
    return bend, np.where(flat > 0.6, inward, np.nan)


def elbows(s: Seen, side: str) -> np.ndarray:
    S, E, W = (s.P[:, s.at[side + n]] for n in ("Arm", "ForeArm", "Hand"))
    u, l = unit(E - S), unit(W - E)
    a = s.turned(side + "Arm", s.body.axes[side + "ForeArm"][0])
    return np.degrees(np.arctan2((np.cross(u, l) * a).sum(1), (u * l).sum(1)))


def runs_of(on: np.ndarray, least: int = 1) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b - a >= least]


def arm_clearance(frames, samples, worst):
    """Minimum signed distances to posed triangles, upper arm to hand, left then right."""
    if samples is None:
        return {}
    gaps = np.asarray(samples, dtype=float)
    if not frames or gaps.shape != (frames, 6) or not np.isfinite(gaps).all():
        raise ValueError("Invalid arm surface measurements")
    for i, side in enumerate(("left", "right")):
        for j, part in enumerate(("upper arm", "forearm", "hand")):
            worst(-gaps[:, 3*i+j], 1., f"{side} {part} through body by {{:.2f}} mm", 1)
    return {"arm gap mm": gaps.min(axis=0).tolist()}


def hand_contacts(frames, samples, worst):
    """Signed surface distances on the page, in mm. Keep transient hits."""
    if not samples:
        return {}
    values = np.asarray(samples, dtype=float)
    if values.shape != (len(samples), 7) or not np.isfinite(values).all():
        raise ValueError("Invalid hand contact measurements")
    ids = values[:, 0].astype(int)
    weights = values[:, [1, 4]]
    if (np.any(ids != values[:, 0]) or ids[0] < 0 or ids[-1] >= frames
            or np.any(np.diff(ids) <= 0) or (weights < 0).any() or (weights > 1).any()):
        raise ValueError("Invalid hand measurement time or grip")
    each = np.full((frames, 6), np.nan)
    each[ids] = values[:, 1:]
    result = {}
    for i, side in enumerate(SIDES):
        grip, gap, floor = each[:, 3*i:3*i+3].T
        held = grip >= .9
        name = side.lower() + " hand"
        # Millimetre review threshold for hard props and the ground.
        # Always include the actual extrema in the report.
        worst(-gap, 1., name + " through ball by {:.2f} mm", 1)
        worst(-floor, 1., name + " through floor by {:.2f} mm", 1)
        worst(np.where(held, gap, np.nan), 1., name + " clear of held ball by {:.2f} mm", 1)
        note = f"min ball {np.nanmin(gap):.2f}, floor {np.nanmin(floor):.2f}"
        if held.any():
            note += f", held {gap[held].min():.2f} to {gap[held].max():.2f} over {held.sum()} frames"
        result[name + ", mm"] = note
    return result


class Check:
    def __init__(self, who: str) -> None:
        from .balance import Balance
        from .feet import Feet
        from .solve import Moves

        self.body = Body(who)
        m = Moves(self.body)
        self.feet = Feet(self.body, m)
        w = Balance(self.body, m, self.feet)
        self.heavy = w.j.numpy(), w.w.numpy(), w.x.numpy()
        self.sole = self.feet.x.numpy(), self.feet.j.numpy(), self.feet.w.numpy(), self.feet.group.numpy()
        self.usual: dict[str, dict[str, tuple[float, float]]] = {}  # clip → point → its own hardest push and jerk
        self.tall: dict[str, float] = {}  # clip → the lowest the head comes in it
        P = self.body.pivot
        self.bow = {}
        for side in SIDES:
            t, c = (P[self.body.at[side + b]] - P[self.body.at[side + a]] for a, b in (("UpLeg", "Leg"), ("Leg", "Foot")))
            lean = lambda v: np.degrees(np.arctan2(v[0], -v[1]))
            self.bow[side] = (lean(c) - lean(t)) * (1 if side == "Left" else -1)

    # ---- what a clip does when it is left alone

    def learn(self, s: Seen) -> None:
        for clip in dict.fromkeys(s.clip):
            on = s.steady(clip)
            if on.sum() < 20:
                continue
            mine = self.usual.setdefault(str(clip), {})
            for n in LEAST:
                a, j = self.pushes(s, n)
                was = mine.get(n, (0.0, 0.0))
                mine[n] = max(was[0], float(np.quantile(a[on], 0.995))), max(was[1], float(np.quantile(j[on], 0.995)))
            self.tall[str(clip)] = min(self.tall.get(str(clip), 9), float(s.P[on, s.at["Head"], 1].min()))

    @staticmethod
    def pushes(s: Seen, bone: str) -> tuple[np.ndarray, np.ndarray]:
        x = gaussian_filter1d(s.over[:, s.at[bone]], 0.8, axis=0, mode="nearest")
        a = np.gradient(np.gradient(x, 1 / RATE, axis=0), 1 / RATE, axis=0)
        return np.linalg.norm(a, axis=1), np.linalg.norm(np.gradient(a, 1 / RATE, axis=0), axis=1)

    # ---- faults

    def judge(self, s: Seen) -> tuple[list[Fault], dict]:
        out: list[Fault] = []
        told: dict = {}
        add = lambda i, what, size: out.append(Fault(s.name, float(s.time[i]), s.says(i), what, float(size)))

        def worst(x: np.ndarray, limit: float, what: str, least: int = 2) -> None:
            """The worst moment of every stretch in which x is over its limit."""
            for a, b in runs_of(np.nan_to_num(x, nan=-1e9) > limit, least):
                i = a + int(np.nanargmax(x[a:b]))
                add(i, what.format(x[i]), x[i] / limit)

        told.update(hand_contacts(s.F, s.contact, worst))
        told.update(arm_clearance(s.F, s.clearance, worst))

        # Joints
        bent = {}
        for side in SIDES:
            low = side.lower()
            bent[side], inward = knees(s, side)
            worst(-bent[side], -STRAIGHT, f"{low} knee {{:.0f}}° beyond straight")
            worst(np.where(bent[side] > 8, inward - self.bow[side], np.nan), KNEE_IN, f"{low} knee {{:.0f}}° inward", 3)
            worst(-elbows(s, side), -STRAIGHT, f"{low} elbow {{:.0f}}° beyond straight")
            worst(np.degrees(s.between(side + "ForeArm", side + "Hand").magnitude()), WRIST, f"{low} wrist bent {{:.0f}}°")
        for what, angle, over in beyond(s.body, {n: s.q[:, s.at[n]] for n in s.body.names}):
            for a, b in runs_of(over > 0, 3):
                i = a + int(np.argmax(over[a:b]))
                add(i, what.format(angle[i]), 1 + over[i] / 10)
        for side, a, b, wide, d, _, _ in Fingers(s.body).between(s.P):
            into = (TIGHT * wide - d).reshape(s.F, -1).max(1)  # metres deeper than flesh gives way
            both = "the thumb goes" if a == "Thumb" else f"the {a.lower()} finger goes"
            worst(1 + 100 * into, 1.0, f"{side.lower()} hand: {both} {1000 * max(0.0, float(into.max())):.0f} mm too deep into the {b.lower()} finger", 3)
        yaw, pitch, roll = np.degrees(np.abs(s.between("Spine2", "Head").as_euler("YXZ"))).T
        for x, limit, what in zip((yaw, pitch, roll), NECK, ("turned", "bowed or thrown back", "tilted")):
            worst(x, limit, f"head {what} {{:.0f}}° on the chest")

        # How fast the trunk and the head turn, from every picture to the next: flesh tears long before a joint does
        for bone, limit, what in (("Hips", TURNS, "hips turn"), ("Spine1", TURNS, "belly turns"), ("Spine2", TURNS, "chest turns"), ("Neck", TURNS, "neck turns"), ("Head", 1.5 * TURNS, "head turns")):
            q = Rotation.from_quat(s.q[:, s.at[bone]])
            fast = np.degrees((q[1:] * q[:-1].inv()).magnitude()) * RATE
            worst(np.r_[fast[:1], fast], limit, what + " at {:.0f}° a second", 1)

        # Nobody walks or stops looking at the ground in front of the feet for long
        look = np.degrees(np.arcsin(np.clip(-s.turned("Head", [0, 0, 1])[:, 1], -1, 1)))
        level = float(np.median(look[:30]))
        told["head bows"] = f"{float((look - level).max()):.0f}°"
        for a, b in runs_of(look - level > 14, 30):
            i = a + int(look[a:b].argmax())
            add(i, f"head bowed {look[i] - level:.0f}° for {(b - a) / RATE:.1f} s", (look[i] - level) / 14)

        # Pushes and jerks, against what the clips on both sides of a change do by themselves
        for n, (a0, j0) in LEAST.items():
            a, j = self.pushes(s, n)
            top_a, top_j = np.full(s.F, np.nan), np.full(s.F, np.nan)
            for i, x, y in s.changes:
                k = slice(max(0, i - 6), min(s.F, i + 60))
                near = [self.usual.get(str(c), {}).get(n, (0, 0)) for c in {x, y, *s.clip[k]}]
                top_a[k], top_j[k] = max([a0, *(q[0] for q in near)]), max([j0, *(q[1] for q in near)])
            name = {"LeftHand": "left hand", "RightHand": "right hand"}.get(n, n.lower())
            for x, top, unit_, f in ((a, top_a, "g", 1 / G), (j, top_j, "m/s³", 1)):
                r = np.nan_to_num(x / top)
                for p, q in runs_of(r > 1.35):
                    i = p + int(r[p:q].argmax())
                    add(i, f"{name} {'pushed with' if f != 1 else 'jerks'} {x[i] * f:.2f} {unit_}, its clips do {top[i] * f:.2f} at most", r[i] / 1.35)

        # The head hardly drops when somebody starts, stops or changes pace
        y = s.P[:, s.at["Head"], 1]
        for i, x, z in s.changes:
            if x.startswith("Sit") or z.startswith("Sit"):
                continue
            k = slice(i, min(s.F, i + 72))
            usual = [self.tall[c] for c in {x, z, *map(str, s.clip[k])} if c in self.tall]
            if usual:
                n = i + int(y[k].argmin())
                drop = min(usual) - y[n]
                if drop > 0.008:
                    told[f"head drops {x} to {z}"] = f"{drop * 1000:.0f} mm"
                if drop > DROP:
                    add(n, f"head drops {drop * 1000:.0f} mm below both clips", drop / DROP)

        # Soles
        x, j, w, group = self.sole
        X = s.skin(x, j, w, s.over)
        low = X[..., 1].min(1)
        for k, side in enumerate(SIDES):
            y = s.low[:, k] if s.low is not None else X[:, np.isin(group, (0, 1, 2) if side == "Left" else (3, 4, 5)), 1].min(1) * 1000
            firm = np.zeros(s.F, bool)
            for a, b in runs_of(s.plant[:, k], 7):
                firm[a + 2 : b - 2] = True
            told[f"{side.lower()} sole, mm"] = "{:.1f} to {:.1f}".format(*np.quantile(y[firm], (0.05, 0.95))) if firm.any() else ""
            worst(np.where(firm, -y, np.nan), -SOLE[0], f"{side.lower()} sole {{:.1f}} mm in the floor", 3)
            worst(np.where(firm, y, np.nan), SOLE[1], f"{side.lower()} sole {{:.1f}} mm off the floor while it stands", 3)
        flies = low > 0.006
        may = np.array([not p.any() and s.leaps(str(c)) for p, c in zip(s.plant, s.clip)])
        for a, b in runs_of(flies & ~may, 3):
            i = a + int(low[a:b].argmax())
            add(i, f"both feet {low[i] * 1000:.0f} mm off the floor for {(b - a) / RATE:.2f} s", 1 + low[i] / 0.02)
        slips = []
        for k, side in enumerate(SIDES):
            Y = X[:, np.isin(group, (0, 1, 2) if side == "Left" else (3, 4, 5))]
            share = np.exp(-(Y[..., 1] - Y[..., 1].min(1, keepdims=True)) / 0.0025)
            share /= share.sum(1, keepdims=True)
            v = np.einsum("fn,fnc->fc", 0.5 * (share[1:] + share[:-1]), Y[1:] - Y[:-1])
            slip = np.r_[0, np.hypot(v[:, 0], v[:, 2])]
            stands = (Y[..., 1].min(1) < 0.0045) & (s.plant[:, k] | (s.rest > 0.5))
            for a, b in runs_of(stands, 4):
                d = slip[a + 1 : b]
                total = float(np.where(d > 0.0004, d, 0).sum())
                slips.append(total)
                if total > SLIP:
                    add(a + 1 + int(d.argmax()), f"{side.lower()} foot slips {total * 1000:.0f} mm while it stands, fastest here", total / SLIP)
        told["feet slip in a contact, mm"] = f"{1000 * float(np.median(slips)):.1f}, at most {1000 * max(slips):.1f}" if slips else ""
        heel = np.minimum(*(X[..., 1][:, group == g].min(1) for g in (0, 3)))
        for a, b in runs_of((heel > 0.018) & (low < 0.006) & (np.hypot(*s.ground.T) < 0.2) & ~may, 9):
            i = a + int(heel[a:b].argmax())
            if not any(s.leaps(str(c)) for c in s.clip[max(0, a - 30) : b + 30]):
                add(i, f"both heels {heel[i] * 1000:.0f} mm up although she stands", heel[i] / 0.018)

        # Weight: free fall in the air, and how the floor catches it
        j, share, at = self.heavy
        C = sum(share[k] * (s.over[:, b] + Rotation.from_quat(s.q[:, b]).apply(at[k] - self.body.pivot[b])) for k, b in enumerate(j))
        bends = lambda x: np.gradient(np.gradient(gaussian_filter1d(x, 0.6, mode="nearest"), 1 / RATE), 1 / RATE) / G
        g, hips, v = 1 + bends(C[:, 1]), bends(s.P[:, s.at["Hips"], 1]), np.gradient(C[:, 1], 1 / RATE)
        lands = []
        for a, b in runs_of(~s.plant.any(1) & np.array([s.leaps(str(c)) for c in s.clip]), 4):
            if b + 20 > s.F or a < 2:
                continue
            t = np.arange(a + 1, b - 1) / RATE
            fall = -2 * np.polyfit(t - t.mean(), C[a + 1 : b - 1, 1], 2)[0] if len(t) > 4 else G
            if abs(fall / G - 1) > FALL:
                add((a + b) // 2, f"falls with {fall / G:.2f} g in the air", abs(fall / G - 1) / FALL)
            e = b + next((q for q in range(3, 60) if b + q >= s.F or not s.plant[b + q].any()), 60)
            hard = g[b : min(e, b + 24)]
            top = b + int((hard >= 0.95 * hard.max()).argmax())
            lands.append(dict(clip=str(s.clip[b]), at=float(s.time[b]), falls=float(v[b - 1]), air=(b - a) / RATE, ground=(e - b) / RATE, peak=float(g[top]), after=(top - b) / RATE,
                              hips=float(hips[b : min(e, b + 24)].max()), dips=float(C[b, 1] - C[b : min(e, b + 36), 1].min())))
        for q in lands:
            late = max(PEAK, 0.5 * q["ground"]) if q["ground"] < 0.7 else PEAK  # who goes straight into the next jump springs: hardest in the middle
            if q["after"] > late:
                add(int(round(q["at"] * RATE)), f"lands at {-q['falls']:.2f} m/s, but the floor pushes hardest only {q['after'] * 1000:.0f} ms later ({q['peak']:.1f} body weights)", q["after"] / late)
        if lands:
            m = lambda k: float(np.median([q[k] for q in lands]))
            told["landings"] = (f"{len(lands)}, down at {-m('falls'):.2f} m/s after {m('air') * 1000:.0f} ms in the air, floor pushes with {m('peak'):.1f} body weights after {m('after') * 1000:.0f} ms, "
                                f"hips up with {m('hips'):.1f} g, weight sinks {m('dips') * 1000:.0f} mm, {m('ground') * 1000:.0f} ms on the ground")
        told["lands"] = lands
        self.gaits(s, C, lands, add, told)

        # Left and right alike, within reason
        for clip in dict.fromkeys(map(str, s.clip)):
            on, c = s.steady(clip), s.clips.get(clip, {})
            if c.get("speed", 0) > 0 and c["loop"] and on.sum() > 100:
                fore = {q: ((s.P[:, s.at[q + "Hand"]] - s.P[:, s.at["Spine2"]]) * s.turned("Hips", [0, 0, 1])).sum(1)[on] for q in SIDES}
                pairs = {"knees bend": [np.quantile(bent[q][on], 0.98) for q in SIDES], "hands swing": [np.ptp(fore[q]) for q in SIDES], "time on the ground": [s.plant[on, k].mean() for k in (0, 1)]}
                for what, (l, r) in pairs.items():
                    off = abs(l - r) / max(1e-6, 0.5 * (l + r))
                    told[f"{clip}, {what} left {l:.2f} right"] = f"{r:.2f}"
                    limit = 0.35 if what == "hands swing" else 0.15
                    if off > limit:
                        add(int(np.flatnonzero(on)[0]), f"{what}: left {l:.2f}, right {r:.2f}", off / limit)

        self.goes(s, add, told)

        # A photograph: nothing at all moves
        n = int(STILL * RATE)
        far = [s.at[k] for k in ("Head", "Spine2", "Hips", "LeftHand", "RightHand", "LeftLeg", "RightLeg")]
        Z = np.concatenate([s.P[:, far], s.turned("Head", [0, 0, 1])[:, None] * 0.3], 1)
        moves = np.array([np.linalg.norm(np.ptp(Z[i : i + n], axis=0), axis=1).max() for i in range(s.F - n)])
        for a, b in runs_of(moves < 0.0012):
            add(a, f"stands like a photograph for {(b - a + n) / RATE:.1f} s: nothing moves more than {moves[a:b].max() * 1000:.1f} mm in half a second", (b - a + n) / n)
        told["least movement in half a second"] = f"{float(moves.min() * 1000):.1f} mm"
        return out, told


    def filmed(self, clip: str, bones: tuple[str, ...]) -> list[Rotation]:
        """How these bones are turned in the clip itself, before anybody on the page has joined in."""
        row = next(r for r in json.loads((OUT / self.body.who / "clips.json").read_text()) if r["name"] == clip)
        n, names = row["samples"], row["bones"]
        q = np.frombuffer((OUT / self.body.who / row["file"]).read_bytes(), np.int16, 4 * n * len(names)).reshape(n, len(names), 4) / 32767
        out = []
        for b in bones:
            chain = [b]
            while (up := self.body.parent[self.body.at[chain[-1]]]) >= 0:
                chain.append(self.body.names[up])
            R = Rotation.identity(n)
            for c in reversed([c for c in chain if c in names]):
                R = R * Rotation.from_quat(q[:, names.index(c)])
            out.append(R)
        return out

    def goes(self, s: Seen, add, told: dict) -> None:
        """Whoever walks or runs faces the way she goes, and her head moves with her steps as it did in the film: neither held still nor nodding."""
        for clip in dict.fromkeys(map(str, s.clip)):
            on, c = s.steady(clip), s.clips.get(clip, {})
            if not (c.get("speed", 0) > 0 and c.get("loop")) or on.sum() < 60:
                continue
            i0, way = int(np.flatnonzero(on)[0]), -s.ground[on].mean(0)
            to = np.degrees(np.arctan2(way[0], way[1]))
            for b in ("Hips", "Spine2", "Head"):
                z = s.turned(b, [0, 0, 1])[on].mean(0)
                off = (np.degrees(np.arctan2(z[0], z[2])) - to + 180) % 360 - 180
                told[f"{clip}: {b} faces"] = f"{off:.0f}° aside of the way she goes"
                if abs(off) > ASIDE:
                    add(i0, f"goes one way and faces another: {b} turned {off:.0f}° aside", abs(off) / ASIDE)
            sways = lambda R: float(np.degrees(np.sqrt((np.unwrap(R.as_euler("YXZ"), axis=0).std(0) ** 2).sum())))
            here, film = sways(Rotation.from_quat(s.q[on, s.at["Head"]])), sways(self.filmed(clip, ("Head",))[0])
            told[f"{clip}: head sways"] = f"{here:.1f}°, {film:.1f}° in the film"
            if film > 0.5 and not 0.6 < here / film < 1.5:
                add(i0, f"head sways {here:.1f}° with her steps, {film:.1f}° in the film", max(here / film / 1.5, 0.6 * film / max(here, 1e-3)))

    def gaits(self, s: Seen, C: np.ndarray, lands: list[dict], add, told: dict) -> None:
        """What speed, steps, flight and the rise and fall of the body have to do with each other, whoever it is. Somebody runs who goes faster than her legs can walk (v² over g and leg length
        above a half); a push that grows and fades like half a sine carries her weight over a whole step; and from both follow how far she sinks and how hard she comes down."""
        leg = float(self.body.pivot[self.body.at["LeftUpLeg"], 1])
        for clip in dict.fromkeys(map(str, s.clip)):
            on, c = s.steady(clip), s.clips.get(clip, {})
            if not (c.get("speed", 0) > 0 and c.get("loop")) or on.sum() < 60:
                continue
            i0 = int(np.flatnonzero(on)[0])
            quick, mine = c["speed"] ** 2 / G / leg, [q for q in lands if q["clip"] == clip]
            starts = np.flatnonzero(np.diff(s.plant[:, 0].astype(int)) == 1)
            pairs = [(a, b) for a, b in zip(starts[:-1], starts[1:]) if on[a : b + 1].all()]
            step = float(np.median([b - a for a, b in pairs])) / RATE / 2 if pairs else None
            if quick > 0.55 and not s.leaps(clip):
                add(i0, f"{c['speed']:.1f} m/s without ever leaving the ground", quick / 0.55)
            if quick < 0.35 and s.leaps(clip):
                add(i0, f"leaves the ground at a walking pace of {c['speed']:.1f} m/s", 1.5)
            if not step:
                continue
            k = slice(pairs[0][0], pairs[-1][1])
            rise = float(np.median([np.ptp(C[a:b, 1]) for a, b in pairs]))
            if s.leaps(clip) and mine:
                air = float(np.median([q["air"] for q in mine]))
                stand = max(0.05, step - air)
                should = G * air**2 / 8 + G * stand * (step / 2 / np.pi - stand / 8)
                peak, top = np.pi / 2 * step / stand, float(np.median([q["peak"] for q in mine]))
                told[f"{clip}: push"] = f"{top:.1f} body weights, {peak:.1f} is usual with {stand:.2f} s on the ground"
                if top > 1.3 * peak:
                    add(int(mine[0]["at"] * RATE), f"the floor pushes with {top:.1f} body weights, {peak:.1f} would carry her", top / peak / 1.3)
                down = float(np.median([-q["falls"] for q in mine]))
                if abs(down - G * air / 2) > 0.3:
                    add(int(mine[0]["at"] * RATE), f"comes down at {down:.2f} m/s after {air * 1000:.0f} ms in the air, {G * air / 2:.2f} would fit", abs(down - G * air / 2) / 0.3)
            else:
                long = c["speed"] * step
                should = 0.55 * long**2 / 8 / leg
            told[f"{clip}: weight rises and falls"] = f"{rise * 1000:.0f} mm at {60 / step:.0f} steps a minute, {should * 1000:.0f} is usual"
            off = max(rise / should, should / max(rise, 1e-4))
            if off > 1.6:
                add(k.start, f"weight rises and falls by {rise * 1000:.0f} mm, {should * 1000:.0f} is usual", off / 1.6)


def ways(rows: list[dict]) -> dict[str, tuple[list, float]]:
    """What she is asked to do, and for how long: every clip out of standing and back into it, and the gaits into each other."""
    out = {}
    long = lambda r: r["samples"] / r["fps"]
    for r in rows:
        if r.get("line"):
            out[r["name"]] = [[0, "Idle"], [1.5, "say:" + r["line"]]], long(r) + 5
        elif not r.get("hidden") and r["name"] != "Idle":
            stay = (max(4.0, 1.5 * long(r)) if r["speed"] else long(r) * 0.6) if r["loop"] else long(r) + 1
            out[r["name"]] = [[0, "Idle"], [1.5, r["name"]], *([[round(1.5 + stay, 2), "Idle"]] if r["loop"] else [])], stay + 6.5
    gaits = [g for g in ("Walk", "Jog", "Run") if g in {r["name"] for r in rows}]
    if len(gaits) > 1:
        acts, t = [[0, "Idle"], [1, gaits[0]]], 5.0
        for g in (*gaits[1:], *gaits[-2::-1], "Idle"):
            acts.append([t, g])
            t += 4.0
        out["Gaits"] = acts, t
    return out


def main(who: str, only: list[str], again: bool, show: int, *, surfaces: bool = False) -> None:
    folder = HOME / "check" / who
    folder.mkdir(parents=True, exist_ok=True)
    rows = json.loads((OUT / who / "clips.json").read_text())
    every = ways(rows)
    for a in [a for a in only if "=" in a]:
        name, acts = a.split("=")
        acts = [[float(q.split("@")[1]), q.split("@")[0]] for q in acts.split(",")]
        every[name] = [[0, "Idle"], *acts], acts[-1][0] + 7.0
        only = [name if o == a else o for o in only]
    todo = {k: v for k, v in every.items() if not only or k in only}
    if unknown := sorted(set(only) - set(todo)):
        raise ValueError(f"No check for {', '.join(unknown)} in {who}")
    if not todo:
        raise ValueError(f"No playable motion in {who}")
    if not again:
        for name, (acts, long) in todo.items():
            r = sp.run(["node", str(TRACE), who, name, json.dumps(acts), str(round(long, 2)), *([os.environ["EXTRA"]] if "EXTRA" in os.environ else [])], env={**os.environ, "OUT": str(folder), "THRUM_ARM_CLEARANCE": str(int(surfaces))}, capture_output=True, text=True)
            if r.returncode or ":off" in r.stdout:
                raise RuntimeError(f"Trace failed for {name}: {r.stdout[-400:]} {r.stderr[-600:]}")
    missing = [k for k in todo if not all((folder / f"{k}.{ext}").is_file() for ext in ("json", "f32"))]
    if missing:
        raise FileNotFoundError(f"Missing motion traces for {', '.join(missing)}")
    c = Check(who)
    seen = [Seen(folder, name, c.body) for name in every if (folder / f"{name}.json").is_file()]
    for s in seen:
        c.learn(s)
    faults, told = [], {}
    for s in seen:
        if s.name in todo:
            if surfaces and s.clearance is None:
                raise ValueError(f"{s.name} needs a new trace with --surfaces")
            f, told[s.name] = c.judge(s)
            faults += f
    for name, t in told.items():
        print(f"[check] {name}:", "; ".join(f"{k} {v}" for k, v in t.items() if v and k != "lands"))
    faults.sort(key=lambda f: -f.size)
    print(f"[check] {len(faults)} faults, the worst first" if faults else "[check] nothing to complain about")
    for f in faults[:show]:
        print("  ", f)
    (folder / "faults.json").write_text(json.dumps({"faults": [vars(f) for f in faults], "told": told, "usual": c.usual}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1], [x for x in sys.argv[2:] if x not in ("again", "all", "--surfaces")],
         "again" in sys.argv, 400 if "all" in sys.argv else 45, surfaces="--surfaces" in sys.argv)
