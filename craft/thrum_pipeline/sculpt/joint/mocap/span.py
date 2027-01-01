"""Everything a body should survive, one after the other: the clip `Range`, for any character.

    python -m thrum_pipeline.sculpt.joint.mocap.span <actor id>

Studios put every rig through such a movement before anybody animates it. Arms overhead, a deep squat with the heels down, elbows and knees fully bent, forearms
turned both ways, wrists, a head turned far, a twisted and a bent trunk, fists. The poses are written as directions, so they mean the same on every body;
feet, floor and weight are then made right by the solver that reads films.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..softbody.shoulder import collar
from .apart import Apart
from .balance import Balance
from .clip import RAD, RATE, Take, settle, write
from .feet import Feet
from .rig import FINGERS, SIDES, Body, unit
from .solve import D, GROW, Moves

HANG, UP, OUT, FORE = (0.14, -1.0, 0.04), (0.10, 1.0, 0.02), (1.0, 0.0, 0.0), (0.10, 0.0, 1.0)


def arc(a, b) -> Rotation:
    """The shortest turn from direction a to direction b."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    return Rotation.from_quat(np.r_[np.cross(a, b), 1 + a @ b])


@dataclass
class Key:
    """One pose. Arms point as the chest sees them, thighs and shins as the room does. Pairs are left and right; one entry counts for both."""

    name: str
    arm: tuple = (HANG,)
    elbow: tuple = (12.0,)
    turn: tuple = (0.0,)  # of the forearm, palm up is positive
    wrist: tuple = ((0.0, 0.0),)  # toward the palm, toward the thumb
    fist: float = 0.25
    thigh: tuple = ((0.10, -1.0, 0.0),)
    shin: tuple = ((0.0, -1.0, 0.0),)
    hips: tuple = (0.0, 0.0, 0.0)  # forward, round to the left, over to the right; degrees
    trunk: tuple = (0.0, 0.0, 0.0)
    head: tuple = (0.0, 0.0, 0.0)
    feet: str = "both"
    heel: float = 0.0  # degrees off the floor
    hold: float = 0.55
    way: float = 0.85  # seconds from the pose before


def book() -> list[Key]:
    legs = dict(thigh=((0.34, 0.10, 1.0),), shin=((0.02, -1.0, -0.62),))
    return [
        Key("stand", hold=0.6),
        Key("arms out", arm=(OUT,), elbow=(4.0,)),
        Key("arms up", arm=(UP,), elbow=(6.0,), way=1.0),
        Key("arms fore", arm=(FORE,), elbow=(4.0,), way=1.0),
        Key("elbows full", arm=((0.12, -0.05, 1.0),), elbow=(140.0,), turn=(35.0,)),
        Key("palms up", arm=(HANG,), elbow=(92.0,), turn=(80.0,), fist=0.1),
        Key("palms down", arm=(HANG,), elbow=(92.0,), turn=(-75.0,), fist=0.1),
        Key("wrists in", arm=(HANG,), elbow=(92.0,), turn=(-40.0,), wrist=((60.0, 0.0),)),
        Key("wrists back", arm=(HANG,), elbow=(92.0,), turn=(-40.0,), wrist=((-60.0, 0.0),), fist=0.1),
        Key("fists", arm=(HANG,), elbow=(92.0,), turn=(10.0,), fist=1.0),
        Key("across", arm=((-0.42, -0.12, 0.9),), elbow=(60.0,), turn=(-20.0,), way=1.0),
        Key("behind", arm=((0.15, -0.8, -0.6),), elbow=(20.0,), way=1.0),
        Key("head left", head=(0.0, 65.0, 0.0), way=1.0),
        Key("head right", head=(0.0, -65.0, 0.0), way=1.2),
        Key("head down", head=(45.0, 0.0, 0.0), way=1.0),
        Key("head back", head=(-40.0, 0.0, 0.0)),
        Key("head aside", head=(0.0, 0.0, 35.0)),
        Key("round left", arm=((0.8, -0.5, 0.2),), trunk=(0.0, 42.0, 0.0), way=1.0),
        Key("round right", arm=((0.8, -0.5, 0.2),), trunk=(0.0, -42.0, 0.0), way=1.2),
        Key("over", arm=((0.3, -1.0, 0.1), (0.2, 1.0, 0.1)), trunk=(0.0, 0.0, -28.0), way=1.2),
        Key("back", arm=((0.3, -1.0, -0.1),), trunk=(-24.0, 0.0, 0.0)),
        Key("squat", arm=(FORE,), elbow=(10.0,), hips=(28.0, 0.0, 0.0), trunk=(16.0, 0.0, 0.0), head=(-22.0, 0.0, 0.0), hold=0.9, way=1.5, **legs),
        Key("rise", hold=0.2, way=1.3),
        Key("knee up", arm=(HANG, (0.3, -0.8, 0.5)), thigh=((0.04, -1.0, 0.0), (0.10, 0.42, 1.0)), shin=((0.0, -1.0, 0.0), (0.0, -1.0, -0.25)), feet="Left", way=1.1),
        Key("heel to seat", thigh=((0.04, -1.0, 0.0), (0.06, -1.0, 0.02)), shin=((0.0, -1.0, 0.0), (0.0, 0.78, -1.0)), feet="Left", way=1.0),
        Key("stand", hold=0.4, way=1.1),
        Key("on the toes", arm=(HANG,), heel=32.0, hold=0.5, way=0.9),
        Key("stand", hold=0.6, way=0.9),
    ]


class Poser:
    def __init__(self, body: Body, m: Moves) -> None:
        self.b, self.m = body, m

    def angles(self, k: Key) -> np.ndarray:
        """All unknowns for one pose; the hips as high as the standing leg lets them be."""
        b, P = self.b, lambda n: self.b.pivot[self.b.at[n]]
        two = lambda x: (x * 2)[:2]
        L = {n: Rotation.identity() for n in b.names}
        euler = lambda a: Rotation.from_euler("YXZ", [a[1], a[0], a[2]], degrees=True)
        root = euler(k.hips)
        for n, w in (("Spine", 0.30), ("Spine1", 0.35), ("Spine2", 0.35)):
            L[n] = Rotation.from_rotvec(euler(k.trunk).as_rotvec() * w)
        for n, w in (("Neck", 0.45), ("Head", 0.55)):
            L[n] = Rotation.from_rotvec(euler(k.head).as_rotvec() * w)
        add = {}
        for i, (s, sign) in enumerate(zip(SIDES, (1, -1))):
            mirror = np.array([sign, 1.0, 1.0])
            up, low = P(s + "ForeArm") - P(s + "Arm"), P(s + "Hand") - P(s + "ForeArm")
            goal, mid = unit(np.array(two(k.arm)[i]) * mirror), unit(np.array([0.55 * sign, -0.35, 0.6]))
            whole = arc(mid, goal) * arc(up, mid)
            q = collar(goal, sign) * collar(unit(up), sign).inv()
            L[s + "Shoulder"], L[s + "Arm"] = q, q.inv() * whole
            has = np.degrees(np.arccos(np.clip(unit(up) @ unit(low), -1, 1)))
            L[s + "ForeArm"] = Rotation.from_rotvec(b.axes[s + "ForeArm"][0] * (two(k.elbow)[i] - has) * RAD)
            add[s + "ForeArm turn"] = -sign * two(k.turn)[i] * RAD
            palm, across, along = b.axes[s + "palm"]
            fold, tip = two(k.wrist)[i]
            L[s + "Hand"] = Rotation.from_rotvec(np.cross(along, palm) * fold * RAD) * Rotation.from_rotvec(np.cross(along, across) * tip * RAD)
            for f in FINGERS:
                for c, a in zip(("bend 1", "bend 2", "bend 3"), (22, 38, 55) if f == "Thumb" else (78, 95, 60)):
                    add[f"{s}{f} {c}"] = k.fist * a * RAD
            # Legs as the room sees them, feet flat unless the heel is up.
            hip = root
            for bone, child, goal in ((s + "UpLeg", s + "Leg", two(k.thigh)[i]), (s + "Leg", s + "Foot", two(k.shin)[i])):
                d = unit(P(child) - P(bone))
                here = arc(hip.apply(d), np.array(goal) * mirror) * hip
                L[bone] = hip.inv() * here
                hip = here
            flat = Rotation.from_euler("x", k.heel, degrees=True) if k.feet in ("both", s) else Rotation.from_euler("x", 30, degrees=True) * hip
            L[s + "Foot"] = hip.inv() * flat
            L[s + "ToeBase"] = Rotation.from_euler("x", -k.heel if k.feet in ("both", s) else 0, degrees=True)
        q = np.array([[L[n].as_quat() for n in b.names]])
        th = np.concatenate([[0, 0, 0], np.radians([k.hips[1], k.hips[0], k.hips[2]]), b.angles(q)[0]])
        for n, v in add.items():
            th[self.m.slot[n]] += v
        p = self.m.pose(torch.as_tensor(th[None]), torch.zeros(len(GROW), dtype=D))["P"][0].numpy()
        stands = [s for s in SIDES if k.feet in ("both", s)]
        ball = "ToeBase"  # the ball of the foot stays, whatever the heel does
        th[:3] = np.mean([[P(s + ball)[0] * (0.62 if k.feet == "both" else 0.62), P(s + ball)[1], P(s + ball)[2]] - p[b.at[s + ball]] for s in stands], axis=0)
        return th


def span(body: Body, *, every: int = 3, log=print) -> tuple[Take, list[dict]]:
    m = Moves(body)
    feet, apart = Feet(body, m), Apart(body, m)
    weight, make = Balance(body, m, feet), Poser(body, m)
    keys, t, at, hold = book(), 0.0, [], []
    for k in keys:
        t += k.way if at else 0.0
        at.append(t)
        t += k.hold
        hold.append(t)
    poses = np.array([make.angles(k) for k in keys])
    fps = RATE / every
    n = int(round(t * fps)) + 1
    s = np.arange(n) / fps
    ease = lambda x: x**3 * (x * (6 * x - 15) + 10)
    want, on = np.zeros((n, m.size)), np.zeros((n, len(feet.names)), bool)
    for i, x in enumerate(s):
        k = max(0, int(np.searchsorted(at, x + 1e-9) - 1))
        u = 0.0 if x <= hold[k] or k + 1 == len(keys) else ease((x - hold[k]) / (at[k + 1] - hold[k]))
        want[i] = poses[k] if u == 0 else poses[k] * (1 - u) + poses[k + 1] * u
        now, then = keys[k], keys[min(k + 1, len(keys) - 1)]
        for j, name in enumerate(feet.names):
            side, part = ("Left", name[4:]) if name.startswith("Left") else ("Right", name[5:])
            up = [side not in (q.feet, "Left" if q.feet == "both" else "") and q.feet != "both" or (part == "Heel" and q.heel > 0) for q in (now, then)]
            on[i, j] = not (up[0] if u <= 0 else (up[0] or up[1]))
    take = settle(m, Take(want, fps, on, np.zeros(2), False, {}), feet, apart, weight, heavy=5.0, rounds=16, loose=2.5, log=log)
    way = CubicSpline(np.arange(n) / fps, take.th)
    N = int(round((n - 1) / fps * RATE)) + 1
    out = Take(way(np.arange(N) / RATE), float(RATE), np.repeat(on, every, 0)[:N], np.zeros(2), False, take.notes)
    marks = [dict(name=k.name, start=round(a, 2), end=round(b, 2)) for k, a, b in zip(keys, at, hold)]
    asked = {}
    for i, (k, a, b) in enumerate(zip(keys, at, hold)):
        got = out.th[int(round((a + b) / 2 * RATE))]
        off = np.degrees(np.abs(got - poses[i])[3:])
        asked[k.name] = round(float(off.max()), 1)
    log("[span] degrees that floor, weight and limits took from each pose at most:", asked)
    return out, marks


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    body = Body(sys.argv[1])
    take, marks = span(body)
    write(body, Moves(body), take, "Range", {"made": "written as directions, span.py"}, marks=marks, hidden=True)
    print("[span]", take.notes, f"{len(take.th) / RATE:.1f} s")
