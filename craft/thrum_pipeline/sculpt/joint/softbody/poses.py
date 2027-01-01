"""Which poses are solved offline, how their shapes are shared out between joints, and how a new pose mixes them.

A joint's pose is where its bone points, seen from a steadier bone, plus how far it is rolled. Poses are written for the left side in the
chest's or the pelvis's own directions (x outward, y up, z forward) and mirrored, so they do not depend on the pose a character was sculpted in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import rig
from .shoulder import collar
from .anatomy import KINDS, Chart, ramp, smooth
from .bake import Solid
from .core import record
from .subject import ARM, LEG, SIDES, unit

I = Rotation.identity()
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
NEAR = 0.24  # a sample this close to the resting pose adds nothing

SHOULDER = {"hang": (0.12, -1, 0.03), "back": (0.12, -0.8, -0.6), "out": (1, 0.02, 0.05), "high": (0.72, 0.7, 0.05), "up": (0.16, 1, 0.08), "fore low": (0.15, -0.72, 0.7), "fore": (0.16, 0.03, 1),
            "fore high": (0.18, 0.72, 0.7), "slant": (0.72, -0.05, 0.7), "across": (-0.5, -0.12, 0.86), "out back": (0.84, -0.05, -0.52), "low out": (0.72, -0.70, 0.02)}
HIP = {"step": (0.06, -0.75, 0.66), "sit": (0.10, -0.05, 1), "tuck": (0.14, 0.31, 0.94), "back": (0.06, -0.92, -0.40), "wide": (0.66, -0.75, 0.05), "in": (-0.26, -0.94, 0.20), "squat": (0.66, 0.02, 0.75), "wide step": (0.5, -0.62, 0.6), "stand": (0.03, -1, 0.0), "sweep": (0.32, -0.93, 0.16)}
TILT = {"fore": (0, 0.72, 0.70), "back": (0, 0.80, -0.60), "left": (0.60, 0.80, 0), "right": (-0.60, 0.80, 0)}


@dataclass
class Driver:
    """One joint: the poses sampled for it, and the shape each of them needs."""

    name: str
    start: str  # the bone it is seen from
    bone: str
    axis: np.ndarray
    middle: np.ndarray
    roll: float
    round: float = 0.25
    side: float = 0.0
    points: list = field(default_factory=list)  # (4,) direction and roll
    shapes: list = field(default_factory=list)  # (n, 3)
    labels: list = field(default_factory=list)


class Book:
    """Everything the offline solves need to know about one body's poses."""

    def __init__(self, body: Solid) -> None:
        self.ch, self.top = body.ch, body.ch.top
        J = self.ch.J
        self.J = J
        flat = np.array([0, 0, 0, 1.0])
        self.drivers: dict[str, Driver] = {}
        add = lambda d: self.drivers.__setitem__(d.name, d)
        for side, s in zip(SIDES, (1, -1)):
            way = lambda a, b: unit(J[side + b] - J[side + a])
            bend = lambda low: Rotation.from_rotvec(rig.hinge(self.ch, side, low)[0] * np.radians(70)).as_quat()
            a = way("Arm", "ForeArm")
            add(Driver(side + "Arm", "Spine2", side + "Arm", a, rig.arc(a, unit(np.array([0.55 * s, -0.35, 0.6]))), 0.35, 0.35, s))
            add(Driver(side + "ForeArm", side + "Arm", side + "ForeArm", way("ForeArm", "Hand"), bend("ForeArm"), 0.0))
            add(Driver(side + "Hand", side + "ForeArm", side + "Hand", way("Hand", "HandMiddle1"), flat, 0.0))
            a = way("UpLeg", "Leg")
            add(Driver(side + "UpLeg", "Hips", side + "UpLeg", a, rig.arc(a, unit(np.array([0.1 * s, -0.8, 0.55]))), 0.25, 0.35))
            add(Driver(side + "Leg", side + "UpLeg", side + "Leg", way("Leg", "Foot"), bend("Leg"), 0.0))
            add(Driver(side + "Foot", side + "Leg", side + "Foot", way("Foot", "ToeBase"), flat, 0.0))
            add(Driver(side + "ToeBase", side + "Foot", side + "ToeBase", way("Foot", "ToeBase"), flat, 0.0))
            for f in FINGERS:
                add(Driver(f"{side}{f}", side + "Hand", f"{side}Hand{f}2", way(f"Hand{f}2", f"Hand{f}3"), flat, 0.0))
        up = np.array([0, 1.0, 0])
        add(Driver("Neck", "Spine2", "Head", up, flat, 0.6, 0.3))
        add(Driver("Spine", "Hips", "Spine2", up, flat, 0.6, 0.3))
        self.masks = self._masks()

    # ---- poses

    def turns(self, local: dict[str, Rotation]) -> np.ndarray:
        """World turns of every joint. The collar bones follow the arms exactly as `pose` in flesh.rs makes them."""
        local = dict(local)
        for side, s in zip(SIDES, (1, -1)):
            if side + "Arm" not in local:
                continue
            d = local[side + "Arm"].apply(self.drivers[side + "Arm"].axis)  # poses write the arm as the chest sees it
            q = collar(d, s) * collar(self.drivers[side + "Arm"].axis, s).inv()
            local[side + "Shoulder"], local[side + "Arm"] = q, q.inv() * local[side + "Arm"]
        q: list = []
        for j, n in enumerate(self.top.names):
            l, p = local.get(n, I), self.top.parent[j]
            q.append(l if p < 0 else q[p] * l)
        return np.array([a.as_quat() for a in q])

    def toward(self, d: Driver, goal, roll: float = 0.0) -> Rotation:
        """Turn of a ball joint that points its bone at `goal` by way of the middle direction."""
        goal = unit(np.array(goal, float))
        mid = Rotation.from_quat(d.middle)
        c = mid.apply(d.axis)
        return Rotation.from_quat(rig.arc(c, goal)) * mid * Rotation.from_rotvec(d.axis * np.radians(roll))

    def arms(self, key: str, roll: float = 0.0) -> dict[str, Rotation]:
        out = {}
        for side, s in zip(SIDES, (1, -1)):
            out[side + "Arm"] = self.toward(self.drivers[side + "Arm"], np.array(SHOULDER[key]) * (s, 1, 1), s * roll)
        return out

    def legs(self, key: str, knee: float = 0.0) -> dict[str, Rotation]:
        """Both legs alike, or left/right."""
        out = {}
        for side, s, k in zip(SIDES, (1, -1), (key.split("/") * 2)[:2]):
            out[side + "UpLeg"] = self.toward(self.drivers[side + "UpLeg"], np.array(HIP[k]) * (s, 1, 1))
            if knee:
                out[side + "Leg"] = Rotation.from_rotvec(rig.hinge(self.ch, side, "Leg")[0] * np.radians(knee))
        return out

    def bend(self, elbow: float, knee: float) -> dict[str, Rotation]:
        out = {}
        for side in SIDES:
            for low, a in (("ForeArm", elbow), ("Leg", knee)):
                out[side + low] = Rotation.from_rotvec(rig.hinge(self.ch, side, low)[0] * np.radians(a))
        return out

    def fist(self, side: str, c: float) -> dict[str, Rotation]:
        J, palm = self.J, self.ch.front[side + "Hand"]
        across = unit(J[side + "HandPinky1"] - J[side + "HandIndex1"])
        out = {}
        for f in FINGERS:
            n = f"{side}Hand{f}"
            d = unit(J[n + "2"] - J[n + "1"])
            axis = unit(np.cross(d, 0.75 * palm + 0.65 * across if f == "Thumb" else palm))
            for k, a in zip("123", (22, 38, 55) if f == "Thumb" else (78, 95, 60)):
                out[n + k] = Rotation.from_rotvec(axis * np.radians(a * c * {"Index": 0.85, "Pinky": 1.08}.get(f, 1)))
        return out

    def wrist(self, fold: float = 0.0, tip: float = 0.0) -> dict[str, Rotation]:
        out = {}
        for side in SIDES:
            J = self.J
            a, palm = unit(J[side + "HandMiddle1"] - J[side + "Hand"]), self.ch.front[side + "Hand"]
            palm = unit(palm - palm @ a * a)
            out[side + "Hand"] = Rotation.from_rotvec(np.cross(a, palm) * np.radians(fold)) * Rotation.from_rotvec((1 if side == "Left" else -1) * palm * np.radians(tip))
        return out

    def ankle(self, down: float = 0.0, toes: float = 0.0) -> dict[str, Rotation]:
        out = {}
        for side in SIDES:
            axis = unit(np.cross([0, 1.0, 0], self.J[side + "ToeBase"] - self.J[side + "Foot"]))
            out[side + "Foot"] = Rotation.from_rotvec(axis * np.radians(down))
            out[side + "ToeBase"] = Rotation.from_rotvec(axis * np.radians(-toes))
        return out

    def neck(self, tilt=(0, 1, 0), roll: float = 0.0, chain=(("Neck", 0.45), ("Head", 0.55))) -> dict[str, Rotation]:
        q = Rotation.from_quat(rig.arc(np.array([0, 1.0, 0]), unit(np.array(tilt, float)))) * Rotation.from_euler("y", roll, degrees=True)
        v = q.as_rotvec()
        return {n: Rotation.from_rotvec(v * k) for n, k in chain}

    def spine(self, tilt=(0, 1, 0), roll: float = 0.0) -> dict[str, Rotation]:
        return self.neck(tilt, roll, (("Spine", 0.3), ("Spine1", 0.35), ("Spine2", 0.35)))

    def plan(self) -> list[tuple[str, dict[str, Rotation], list[str], str | None]]:
        """(name, joint turns, drivers this pose is a sample for, pose to start from)."""
        two = lambda n: ["Left" + n, "Right" + n]
        fingers = [s + f for s in SIDES for f in FINGERS]
        t = TILT
        out = [
            ("bend 1", self.bend(45, 45) | self.neck(t["fore"]), two("ForeArm") + two("Leg") + ["Neck"], None),
            ("bend 2", self.bend(90, 90) | self.neck(t["back"]), two("ForeArm") + two("Leg") + ["Neck"], "bend 1"),
            ("bend 3", self.bend(138, 135) | self.neck(t["left"]), two("ForeArm") + two("Leg") + ["Neck"], "bend 2"),
            # Fingers are small and stiff and would hold the rest of the body back, so they are solved on their own.
            ("fist 1", self.fist("Left", 0.5) | self.fist("Right", 0.5), fingers, None),
            ("fist 2", self.fist("Left", 1.0) | self.fist("Right", 1.0), fingers, "fist 1"),
            ("wrist in", self.wrist(65) | self.neck(t["right"]) | self.ankle(35, 0), two("Hand") + ["Neck"] + two("Foot"), None),
            ("wrist back", self.wrist(-60) | self.neck(roll=60) | self.ankle(-34, 0), two("Hand") + ["Neck"] + two("Foot"), None),
            ("wrist out", self.wrist(0, 25) | self.neck(roll=-60) | self.ankle(0, 40), two("Hand") + ["Neck"] + two("ToeBase"), None),
            ("wrist thumb", self.wrist(0, -20) | self.spine(t["fore"]) | self.ankle(0, -20), two("Hand") + ["Spine"] + two("ToeBase"), None),
            ("trunk back", self.spine((0, 0.9, -0.42)), ["Spine"], None),
            ("trunk left", self.spine((0.5, 0.87, 0)), ["Spine"], None),
            ("trunk right", self.spine((-0.5, 0.87, 0)), ["Spine"], None),
            ("trunk round left", self.spine(roll=42), ["Spine"], None),
            ("trunk round right", self.spine(roll=-42), ["Spine"], None),
        ]
        arm = [("hang", 0), ("back", 0), ("out", 0), ("high", 0), ("up", 0), ("fore low", 0), ("fore", 0), ("fore high", 0), ("slant", 0), ("across", 0), ("out back", 0), ("low out", 0), ("hang", 60), ("hang", -60), ("out", 60), ("out", -60)]
        leg = [("step", 40), ("back", 25), ("sit", 90), ("wide", 0), ("tuck", 110), ("in/sweep", 0), ("wide step", 30), ("squat", 90), ("stand", 0), ("sweep/in", 0)]  # one leg crosses in while the other makes room
        begin = {"up": "arm high", "high": "arm out", "fore high": "arm fore", "tuck": "sit", "squat": "sit"}
        for k in range(max(len(arm), len(leg))):
            local, who, name, start = {}, [], [], None
            if k < len(arm):
                key, roll = arm[k]
                local |= self.arms(key, roll)
                who += two("Arm")
                name.append(f"arm {key}" + (f" {roll:+d}" if roll else ""))
            if k < len(leg):
                key, knee = leg[k]
                local |= self.legs(key, knee)
                who += two("UpLeg")
                name.append(f"leg {key}")
            out.append((", ".join(name), local, who, None))
        return out

    # ---- who gets which part of a solved pose

    def _masks(self) -> dict[str, np.ndarray]:
        ch, top, w = self.ch, self.top, self.ch.sub.w
        x = ch.sub.x
        P = lambda *n: w[:, [top.at[k] for k in n]].sum(1)
        head = P("Head", "Jaw", "EyeLeft", "EyeRight")
        trunk = ch.parts["torso"]
        low = ramp(0.46, 0.18, trunk.s)
        out = {}
        for side, s in zip(SIDES, (1, -1)):
            half = ramp(-0.03, 0.03, s * x[:, 0])
            arm, leg = P(*[side + k for k in ARM]) + P(*[n for n in top.names if n.startswith(side + "Hand") and n != side + "Hand"]), P(*[side + k for k in LEG], side + "ToeBase")
            hand = P(*[n for n in top.names if n.startswith(side + "Hand")])
            body = np.clip(1 - P(*[a + k for a in SIDES for k in (*ARM, *LEG)], *[n for n in top.names if "Hand" in n and not n.endswith("Hand")], "LeftToeBase", "RightToeBase") - head, 0, 1)
            out[side + "Arm"] = arm + body * half * (1 - low)
            out[side + "UpLeg"] = leg + body * half * low
            wrist = ch.parts[side, "arm"].s
            out[side + "ForeArm"] = np.clip(arm - hand, 0, 1)
            out[side + "Hand"] = np.clip(arm * ramp(1.25, 1.6, wrist) + hand, 0, 1)
            out[side + "Leg"] = leg
            shin = ch.parts[side, "leg"].s
            foot = P(side + "Foot", side + "ToeBase")
            toe = np.clip(P(side + "ToeBase") * 1.6, 0, 1)
            out[side + "Foot"] = np.clip(leg * ramp(1.3, 1.65, shin) + foot, 0, 1)
            out[side + "ToeBase"] = np.clip(foot, 0, 1)
            tips = np.stack([P(*[f"{side}Hand{f}{k}" for k in "1234"]) for f in FINGERS], 1)
            near = smooth(top, tips, 6) + 1e-6
            part = near / near.sum(1, keepdims=True)
            for f, name in enumerate(FINGERS):
                out[side + name] = part[:, f] * np.clip(hand, 0, 1) * (np.clip(tips.sum(1) * 2, 0, 1) + ramp(0.0, 0.05, near.sum(1)) * 0.5).clip(0, 1)
        shoulders = P("LeftShoulder", "RightShoulder")
        out["Neck"] = np.clip(P("Neck") + head + (P("Spine2") + shoulders) * ramp(0.75, 0.95, trunk.s), 0, 1)
        out["Spine"] = np.clip(P("Hips", "Spine", "Spine1", "Spine2") + shoulders + 0.6 * P("LeftUpLeg", "RightUpLeg", "LeftArm", "RightArm"), 0, 1)
        return out

    def feel(self, d: Driver, turns: np.ndarray) -> np.ndarray:
        """Where this pose lies for a driver, as flesh.rs reads it."""
        q = Rotation.from_quat(turns[self.top.at[d.start]]).inv() * Rotation.from_quat(turns[self.top.at[d.bone]])
        return np.r_[q.apply(d.axis), d.roll * roll(q, d.axis, Rotation.from_quat(d.middle))]


def roll(q: Rotation, axis: np.ndarray, middle: Rotation) -> float:
    a = middle.apply(axis)
    read = lambda r: 2 * np.arctan2(r.as_quat()[:3] @ a, r.as_quat()[3])
    t = read(q * middle.inv()) - read(middle.inv())
    return float((t + np.pi) % (2 * np.pi) - np.pi)


def mix(points: np.ndarray, round_: float) -> np.ndarray:
    """Weights of the samples as a function of place: 1 at each sample's own place, 0 at the others, adding up to 1."""
    n = len(points)
    near = np.sqrt(((points[:, None] - points[None]) ** 2).sum(2) + round_**2)
    A = np.block([[near, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    return np.linalg.inv(A)[:n].T[:, :].T  # rows: samples, columns: distances to every sample, then 1
