"""Follow a film: what the pictures show, turned into rows for the solver, step by step from coarse to fine."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .apart import Apart, hanging
from .balance import Balance
from .feet import Feet, tidy
from .joints import Fingers, Knees, Limits
from .look import HAIR, LEFT, NONE, RIGHT, SHIRT, SKIN
from .rig import FINGERS, HOME, SIDES, Body, unit
from .seat import Seat
from .touch import Touch
from .solve import D, GROW, ROOT_SIZE, Camera, Moves, Rows

RAD = np.pi / 180


def palm_directions(x, jacobian, reference, confidence, camera):
    """Directions from wrist to knuckles and tips, in the camera's 3D frame.

    In a raised hand an image fit can fold the palm forward, trading depth
    for finger length. The hand detector already estimates these directions
    for curl. They carry information even when the arm is foreshortened.
    Subtract the wrist on both sides and use unit vectors so the detector
    supplies neither the hand's position nor its size.
    """
    frames = len(x)
    loc = x.reshape(frames, 2, 21, 3)
    j = jacobian.reshape(frames, 2, 21, -1, 3)
    ref = torch.as_tensor(reference, dtype=x.dtype, device=x.device)
    use = (5, 8, 9, 12, 13, 16, 17, 20)
    r = loc[:, :, use] - loc[:, :, :1]
    d = j[:, :, use] - j[:, :, :1]
    length = r.norm(dim=-1, keepdim=True).clamp_min(.001)
    unit = r / length
    target = ref[:, :, use] - ref[:, :, :1]
    span = target.norm(dim=-1, keepdim=True)
    basis = torch.stack((camera.r, camera.u, -camera.f))
    goal = torch.nan_to_num(target / span.clamp_min(.001)) @ basis
    along = (unit[..., None, :] * d).sum(-1, keepdim=True)
    slope = (d - unit[..., None, :] * along) / length[..., None]
    good = torch.nan_to_num(confidence.reshape(frames, 2, 21))
    valid = torch.isfinite(span[..., 0]) & (span[..., 0] > .015)
    weight = torch.minimum(good[:, :, use], good[:, :, :1]) * valid
    return ((unit - goal).reshape(frames, -1),
            slope.transpose(-1, -2).reshape(frames, -1, d.shape[-2]),
            weight.repeat_interleave(3, -1).reshape(frames, -1))
# Points of the face detector that neither jaw, lips nor brows move: corners of the eyes, nose, forehead, temples, cheek bones.
FIRM = (33, 133, 362, 263, 1, 2, 4, 5, 6, 168, 197, 195, 98, 327, 19, 10, 9, 8, 151, 67, 297, 109, 338, 103, 332, 54, 284, 127, 356, 116, 345, 117, 346, 50, 280)
# What lies between the sculpt and the outline: cloth, and a build that is never quite the sculpt's. One number for each place on trunk and legs, alike on both sides.
HIGH, LONG = 4, 5  # places from hips to neck, and from hip to ankle
THICK = tuple(f"trunk {h} {w}" for h in range(HIGH) for w in ("fore", "back", "side")) + tuple(f"leg {h} {w}" for h in range(LONG) for w in ("fore", "back", "side")) + ("sleeve", "skin")
# Detector joint to a place on the body: a bone and a point at rest, or the name of a joint.
PLACES = {0: "nose", 2: "EyeLeft", 5: "EyeRight", 7: "left ear", 8: "right ear", 11: "LeftArm", 12: "RightArm", 13: "LeftForeArm", 14: "RightForeArm", 15: "LeftHand", 16: "RightHand", 23: "LeftUpLeg", 24: "RightUpLeg",
          25: "LeftLeg", 26: "RightLeg", 27: "LeftFoot", 28: "RightFoot", 29: "left heel", 30: "right heel", 31: "left toes", 32: "right toes"}


def spots(body: Body) -> dict[str, tuple[str, np.ndarray]]:
    """Places on the body that a detector knows: the bone that carries each and where it is at rest."""
    v, at, P = body.v, body.at, body.pivot
    lead = body.j[np.arange(len(v)), body.w.argmax(1)]
    out = {}
    head = v[lead == at["Head"]]
    eye = (P[at["EyeLeft"]] + P[at["EyeRight"]]) / 2
    mid = head[np.abs(head[:, 0]) < 0.012]
    out["nose"] = ("Head", mid[(mid[:, 1] < eye[1] - 0.01) & (mid[:, 1] > eye[1] - 0.06)][:, :].max(0) * [0, 0, 1] + [0, eye[1] - 0.038, 0])
    for s, sign in zip(SIDES, (1, -1)):
        out["Eye" + s] = ("Head", P[at["Eye" + s]] + [0, 0, 0.012])
        band = head[(np.abs(head[:, 1] - eye[1] + 0.01) < 0.02) & (np.abs(head[:, 2] - eye[2] + 0.085) < 0.03)]
        out[s.lower() + " ear"] = ("Head", np.array([sign * np.abs(band[:, 0]).max(), eye[1] - 0.012, eye[2] - 0.085]))
        foot = v[np.isin(lead, [at[s + "Foot"], at[s + "ToeBase"]])]
        low = foot[foot[:, 1] < foot[:, 1].min() + 0.03]
        heel = low[low[:, 2] < low[:, 2].min() + 0.02].mean(0)
        toe = low[low[:, 2] > low[:, 2].max() - 0.02].mean(0)
        out[s.lower() + " heel"], out[s.lower() + " toes"] = (s + "Foot", heel + [0, 0.012, 0.012]), (s + "ToeBase", toe - [0, 0, 0.012])
    return out


def dressed(body: Body) -> tuple[np.ndarray, np.ndarray]:
    """What each skin point may show in a film (a bit for each garment), and which thickness lies on it."""
    v, at, P = body.v, body.at, body.pivot
    lead = np.array([body.names[i] for i in body.j[np.arange(len(v)), body.w.argmax(1)]])
    may, thick = np.zeros(len(v), int), np.full(len(v), 3)
    bit = lambda k: 1 << k
    hem = P[at["Hips"]][1] - 0.02
    for s, leg in zip(SIDES, (LEFT, RIGHT)):
        a, b = P[at[s + "Arm"]], P[at[s + "ForeArm"]]
        along = (v - a) @ (b - a) / ((b - a) @ (b - a))
        arm = np.array([n.startswith(s + "Arm") for n in lead])
        may[arm & (along < 0.62)] |= bit(SHIRT)
        may[arm & (along > 0.36)] |= bit(SKIN)
        thick[arm & (along < 0.5)] = 1
        low = np.array([n.startswith((s + "ForeArm", s + "Hand")) for n in lead])
        may[low] |= bit(SKIN)
        ankle = P[at[s + "Foot"]][1]
        limb = np.array([n.startswith((s + "UpLeg", s + "Leg")) for n in lead])
        may[limb & (v[:, 1] > ankle - 0.005)] |= bit(leg)
        thick[limb] = 2
        foot = np.array([n.startswith((s + "Foot", s + "ToeBase")) for n in lead]) | (limb & (v[:, 1] < ankle + 0.075))
        may[foot] |= bit(SKIN)
    trunk = np.array([n in ("Hips", "Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder") for n in lead])
    may[trunk & (v[:, 1] > hem - 0.05)] |= bit(SHIRT)
    side = v[:, 0] > 0
    may[trunk & (v[:, 1] < hem + 0.06) & side] |= bit(LEFT)
    may[trunk & (v[:, 1] < hem + 0.06) & ~side] |= bit(RIGHT)
    thick[trunk] = np.where(v[trunk, 1] < hem, 2, 0)
    may[np.array([n in ("Neck", "Head", "Jaw") for n in lead])] |= bit(SKIN)
    head = np.array([n in ("Head",) for n in lead])
    eye = P[at["EyeLeft"]]
    may[head & (v[:, 2] < eye[2] - 0.07)] = 0  # under hair
    may[head & (v[:, 1] > eye[1] + 0.045)] = 0
    return may, thick


def build(body: Body, lie: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much each skin point belongs to each place of THICK (rows add up to 1), and what is usual there: the middle and how far from it, in metres."""
    v, n, at, P = body.v, body.n, body.at, body.pivot
    out = np.zeros((len(v), len(THICK)))
    way = np.column_stack([n[:, 2].clip(0, None) ** 2, n[:, 2].clip(None, 0) ** 2, n[:, 0] ** 2]) + 0.02
    way /= way.sum(1, keepdims=True)

    def place(on, t, count, first):
        t = t.clip(0, count - 1)
        i = np.minimum(np.floor(t).astype(int), count - 2)
        for k, w in ((i, 1 - (t - i)), (i + 1, t - i)):
            for c in range(3):
                np.add.at(out, (np.flatnonzero(on), first + 3 * k + c), w * way[on, c])

    lo, hi = P[at["Hips"]][1], P[at["Neck"]][1]
    side = np.where(v[:, 0] > 0, 0, 1)
    hip, knee, foot = (np.array([P[at[s + b]] for s in SIDES]) for b in ("UpLeg", "Leg", "Foot"))
    long = np.where(v[:, 1] > knee[side, 1], 0.5 * (hip[side, 1] - v[:, 1]) / (hip[side, 1] - knee[side, 1]), 0.5 + 0.5 * (knee[side, 1] - v[:, 1]) / (knee[side, 1] - foot[side, 1]))
    place(lie == 0, ((v[:, 1] - lo) / (hi - lo) * (HIGH - 1))[lie == 0], HIGH, 0)
    place(lie == 2, (long * (LONG - 1))[lie == 2], LONG, 3 * HIGH)
    out[lie == 1, THICK.index("sleeve")] = 1
    out[lie == 3, THICK.index("skin")] = 1
    mid = np.array([0.008] * 3 * HIGH + [0.002] * 3 * LONG + [0.010, 0.003])
    wide = np.array([0.014] * 3 * HIGH + [0.009] * 3 * LONG + [0.005, 0.004])
    return out, mid, wide


def own_legs(seen: dict, log=print) -> dict:
    """The film may have put the orange leg on the left. Then the colours change places, so that RIGHT means her right leg again."""
    e, pose = seen["edge"], np.nan_to_num(seen["pose"][..., :2])
    score = {}
    for k in (RIGHT, LEFT):
        r = e[(e[:, 5] == k) & (e[:, 6] == NONE)]
        f = r[:, 0].astype(int)
        far = []
        for knee, foot in ((26, 28), (25, 27)):  # her right shin, her left
            a, b = pose[f, knee], pose[f, foot]
            d = b - a
            t = (((r[:, 1:3] - a) * d).sum(1) / np.maximum(1.0, (d * d).sum(1))).clip(0, 1)
            far.append(np.linalg.norm(r[:, 1:3] - a - t[:, None] * d, axis=1))
        close = np.minimum(*far) < 0.05 * seen["size"][1]
        score[k] = (np.median(far[0][close]), np.median(far[1][close]))
    right_is_orange = score[RIGHT][0] + score[LEFT][1]
    left_is_orange = score[RIGHT][1] + score[LEFT][0]
    if left_is_orange < 0.8 * right_is_orange:
        log(f"[follow] the orange leg is the left one here ({left_is_orange:.0f} against {right_is_orange:.0f} px)")
        e = e.copy()
        for c in (5, 6):
            a, b = e[:, c] == RIGHT, e[:, c] == LEFT
            e[a, c], e[b, c] = LEFT, RIGHT
        return {**seen, "edge": e}
    return seen


# ---- what a body does by itself: (middle, spread) in degrees for every angle, and hard ends

def stride_width(body: Body) -> float:
    """How far apart the ankles of a walker pass, in metres: 9 cm for slim thighs, more where thighs would rub."""
    v, at, P = body.v, body.at, body.pivot
    hip, knee = P[at["LeftUpLeg"]], P[at["LeftLeg"]]
    y = 0.65 * hip[1] + 0.35 * knee[1]
    ring = v[(np.abs(v[:, 1] - y) < 0.02) & (v[:, 0] > 0.005) & np.char.startswith(np.array(body.names)[body.j[np.arange(len(v)), body.w.argmax(1)]], "LeftUpLeg")]
    thick = float(np.sqrt(np.ptp(ring[:, 0]) * np.ptp(ring[:, 2]))) if len(ring) > 8 else 0.16
    return 0.09 + 0.8 * max(0.0, thick - 0.165)


def habits(m: Moves) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mid, wide, low, high = np.zeros(m.size), np.full(m.size, 60.0), np.full(m.size, -400.0), np.full(m.size, 400.0)

    def put(name, c, w, a=-400.0, b=400.0):
        for s in SIDES if name[0] == "*" else ("",):
            k = m.slot[s + name.lstrip("*")]
            mid[k], wide[k], low[k], high[k] = c, w, a, b

    wide[:3] = 1e6
    put("yaw", 0, 1e6)
    put("pitch", 0, 12)  # seen from the front a tilted pelvis with thighs and back tilted the other way looks like a straight one
    put("roll", 0, 8)
    for n, w in (("Spine", (9, 5, 5)), ("Spine1", (9, 6, 6)), ("Spine2", (9, 6, 6)), ("Neck", (12, 12, 9)), ("Head", (13, 14, 9))):
        for c, x in zip("xyz", w):
            put(f"{n} {c}", 0, x)
    for n, w in (("*Shoulder", (4, 9, 9)), ("*Hand", (22, 14, 22)), ("*Foot", (20, 9, 9))):  # how far these joints go at most says joints.py
        for c, x in zip("xyz", w):
            put(f"{n} {c}", 0, x)
    put("*Arm bend", 0, 60), put("*Arm turn", 0, 30, -95, 95)
    for s, sign in zip(SIDES, (1, -1)):  # left to itself an arm hangs about ten degrees off the plumb line, not straight out as at rest
        d = unit(m.body.pivot[m.body.at[s + "ForeArm"]] - m.body.pivot[m.body.at[s + "Arm"]])
        hang = np.array([sign * np.sin(10 * RAD), -np.cos(10 * RAD), 0])
        put(f"{s}Arm side", np.degrees(np.arccos(d @ hang)) * np.sign(np.cross(d, hang) @ m.body.axes[s + "Arm"][1]), 40)
    put("*ForeArm bend", 2, 50, -19, 138), put("*ForeArm side", 0, 4, -10, 10), put("*ForeArm turn", 0, 45, -95, 95)
    put("*UpLeg bend", 0, 70, -130, 45), put("*UpLeg side", 0, 25, -60, 60), put("*UpLeg turn", 0, 15, -50, 50)
    put("*Leg bend", 15, 70, -3, 150), put("*Leg side", 0, 3, -8, 8), put("*Leg turn", 0, 7, -25, 25)
    put("*ToeBase", 0, 14, -60, 25)
    for f in FINGERS:  # a hand that does nothing is curled, twice as much at the middle joints as at the knuckles and more toward the little finger, and its thumb hangs beside it; at rest the sculpt's stands off
        more = {"Index": 0, "Middle": 4, "Ring": 7, "Pinky": 8}.get(f)
        for q, (c, w, a, b) in enumerate(((20 + (more or 0), 32, -25, 90), (48 + (more or 0), 38, -8, 110), (20, 30, -8, 80)) if f != "Thumb" else ((2, 16, -50, 50), (4, 15, -22, 60), (9, 20, -15, 75)), 1):
            put(f"*{f} bend {q}", c, w, a, b)
        put(f"*{f} spread", *((0, 6, -25, 25) if f != "Thumb" else (-24, 14, -60, 25)))
    T = lambda a: torch.as_tensor(a * RAD, dtype=D)
    out = [T(mid), T(wide), T(low), T(high)]
    out[1][:3] = 1e3
    return tuple(out)


def curls(x: np.ndarray) -> np.ndarray:
    """How far the joints of a hand are bent, from where the detector has them in space (…, 21, 3): knuckle, middle and end joint of the four fingers, then the
    two outer joints of the thumb; (…, 14), radians. Its points in the picture say where a finger ends, but not whether it points at us or is closed."""
    d = lambda a, b: unit(x[..., b, :] - x[..., a, :])
    out, across = [], unit(x[..., 17, :] - x[..., 5, :])
    for f in range(4):
        way = [d(a, b) for a, b in zip((0, *range(5 + 4 * f, 8 + 4 * f)), range(5 + 4 * f, 9 + 4 * f))]
        for a, b in zip(way[:-1], way[1:]):
            ax = unit(across - (across * a).sum(-1, keepdims=True) * a)
            out.append(np.arctan2((np.cross(a, b) * ax).sum(-1), (a * b).sum(-1)))
    way = [d(a, a + 1) for a in (1, 2, 3)]
    out += [np.arccos((a * b).sum(-1).clip(-1, 1)) for a, b in zip(way[:-1], way[1:])]
    return np.stack(out, -1)


def tendons(m: Moves) -> torch.Tensor:
    """What the bends of one hand have to do with each other, as a weight matrix about their middle: the last joint of a finger follows the one before it, and
    the three outer fingers curl together. The hand as a whole may open and close as it likes."""
    W = np.zeros((m.size, m.size))

    def tie(parts: dict[str, float], off: float) -> None:
        a = np.zeros(m.size)
        for n, k in parts.items():
            a[m.slot[n]] = k
        W[:] += np.outer(a, a) / (off * RAD) ** 2

    for s in SIDES:
        for f in FINGERS[1:]:
            tie({f"{s}{f} bend 3": 1, f"{s}{f} bend 2": -0.6}, 10)
            tie({f"{s}{f} bend 2": 1, f"{s}{f} bend 1": -0.9}, 24)
        for a, b, off in (("Index", "Middle", 30), ("Middle", "Ring", 10), ("Ring", "Pinky", 10)):
            for q in (1, 2):
                tie({f"{s}{a} bend {q}": 1, f"{s}{b} bend {q}": -1}, off)
    return torch.as_tensor(W, dtype=D)


@dataclass
class Found:
    """The answer so far."""

    th: torch.Tensor
    cam: torch.Tensor
    grow: torch.Tensor
    thick: torch.Tensor
    marks: torch.Tensor  # where the detector sets its joints, seen from ours, in the bone's directions
    belt: torch.Tensor  # metres a second that the ground runs: x, z
    size: torch.Tensor = None  # how much bigger than ours she looks in each picture, seen from where she stands

    def save(self, path, **more) -> None:
        np.savez(path, **{k: getattr(self, k).numpy() for k in ("th", "cam", "grow", "thick", "marks", "belt", "size")}, **more)

    @classmethod
    def load(cls, path) -> "Found":
        d = np.load(path)
        return cls(*(torch.as_tensor(d[k]) for k in ("th", "cam", "grow", "thick", "marks", "belt")), torch.as_tensor(d["size"]) if "size" in d else torch.zeros(len(d["th"]), dtype=D))


# Spread of the second differences between pictures 1/24 s apart, in degrees (millimetres for the hips): how briskly each part may change its speed.
def brisk(m: Moves, fps: float = 24.0) -> torch.Tensor:
    s = np.full(m.size, 2.5)
    s[:3] = (5, 6, 5)
    for n, a in m.slot.items():
        if n in ("yaw", "pitch", "roll"):
            s[a] = 1.2
        for key, w in (("Spine", 0.7), ("Neck", 1.0), ("Head", 1.3), ("Shoulder", 0.8), ("Arm bend", 2.5), ("Arm side", 2.5), ("Arm turn", 2.0), ("ForeArm bend", 3.0), ("ForeArm turn", 2.0), ("Hand x", 2.5), ("Hand y", 1.5), ("Hand z", 2.5),
                       ("UpLeg bend", 2.5), ("UpLeg side", 1.5), ("UpLeg turn", 1.0), ("Leg bend", 5.0), ("Leg turn", 0.7), ("Leg side", 0.3), ("ForeArm side", 0.4), ("Foot x", 4.0), ("Foot y", 1.0), ("Foot z", 1.5), ("ToeBase", 4.0),
                       ("Thumb", 1.5), ("Index", 1.5), ("Middle", 1.5), ("Ring", 1.5), ("Pinky", 1.5)):
            if key in n and not (key in ("Arm bend", "Arm side", "Arm turn") and "ForeArm" in n) and not (key.startswith("Leg") and "UpLeg" in n):
                s[a] = w
    s = s * (24.0 / fps) ** 2
    s[:3] *= 1e-3
    s[3:] *= RAD
    return torch.as_tensor(s**-2, dtype=D)


class Follow:
    def __init__(self, body: Body, seen: dict, *, belt: bool = False, log=print) -> None:
        self.body, self.m, self.seen, self.log, self.belt = body, Moves(body), own_legs(seen, log), log, belt
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=D)
        self.fps, self.size = float(seen["fps"]), tuple(int(k) for k in seen["size"])
        pose = seen["pose"]
        self.F = len(pose)
        self.tall = float(np.nanmedian(pose[:, 27:33, 1].max(1) - pose[:, :11, 1].min(1)) * 1.09)
        places = spots(body)
        self.marks = list(PLACES)
        bone = [places[n][0] if n in places else n for n in PLACES.values()]
        self.mark_bone = torch.as_tensor([body.at[b] for b in bone])
        self.mark_at = T(np.array([places[n][1] if n in places else body.pivot[body.at[n]] for n in PLACES.values()]))
        self.mark_wide = T(np.array([0.03 if k in (23, 24) else 0.02 if k in (11, 12) else 0.012 for k in self.marks]))
        self.may, self.lie = (torch.as_tensor(a) for a in dressed(body))
        self.build, self.build_mid, self.build_wide = (T(a) for a in build(body, self.lie.numpy()))
        self.mid, self.wide, self.low, self.high = habits(self.m)
        self.limits, self.knees, self.fingers = Limits(self.m), Knees(self.m), Fingers(body)
        self.stiff, self.tendons = brisk(self.m, self.fps), tendons(self.m)
        self.hand_bone = torch.as_tensor([[body.at[s + "Hand"]] + [body.at[f"{s}Hand{f}{k}"] for f in FINGERS for k in (1, 2, 3, 4)] for s in SIDES])
        known = HOME / "body" / f"{body.who}_face.npz"  # from tools/faces.py: this detector's points on this character's skin
        self.face_at = None
        if known.is_file():
            k = np.load(known)
            self.firm = np.array([i for i in FIRM if k["sure"][i] and k["spread"][i] < 6])
            self.face_at = T(k["at"][self.firm])
        # Shared unknowns in one row: camera, lengths, thickness, marks, belt.
        n = 0
        self.S = {}
        for name, k in (("cam", 4), ("grow", len(GROW)), ("thick", len(THICK)), ("marks", 3 * len(self.marks)), ("belt", 2)):
            self.S[name] = slice(n, n + k)
            n += k
        self.shared = n
        self._outline(200)
        self.feet, self.apart = Feet(body, self.m), Apart(body, self.m)
        self.seat, self.touch = Seat(body, self.m), Touch(body, self.m)
        self.balance, self.rate = Balance(body, self.m, self.feet), 1.0  # how much too slow the film runs, which matters to everything that falls
        self.planted = np.zeros((self.F, len(self.feet.names)), bool)
        self.stir = 0.0  # how hard her weight is pushed up and down in the pictures, at the film's own speed
        self.leaps = False  # whether both feet leave the floor at once
        self.way, self.lo = None, 0  # how far the floor has moved under a camera that travels; how many pictures were left out at the beginning
        self.like, self.at, self.belt_known = None, None, None  # what another film of the same person taught, see gait.lend
        self.hers = {"grow": (torch.zeros(len(GROW), dtype=D), 0.02), "thick": (self.build_mid, self.build_wide)}  # her limbs and what she wears: the usual, or what that film found

    def _outline(self, most: int) -> None:
        """The same number of outline points for every picture, spread evenly over what it shows."""
        e = self.seen["edge"]
        e = e[(e[:, 5] != HAIR) & (e[:, 6] == NONE)]  # against the backdrop only
        rows, rng = np.zeros((self.F, most, 6)), np.random.default_rng(0)
        self.has = np.zeros((self.F, most), bool)
        for f in range(self.F):
            r = e[e[:, 0] == f][:, 1:]
            low = r[:, 1] > self.size[1] - 3
            r = r[~low]
            pick = rng.permutation(len(r))[:most]
            rows[f, : len(pick)], self.has[f, : len(pick)] = r[pick], True
        self.edge = rows

    # ---- a first guess

    def start(self, floor: dict | None = None, away: float = 4.0) -> Found:
        F, m = self.F, self.m
        self.floor = floor or {}
        pose, deep = self.seen["pose"], self.seen["deep"]
        t = np.arange(F)
        fill = lambda a: np.stack([np.interp(t, t[np.isfinite(c)], c[np.isfinite(c)]) for c in a.reshape(F, -1).T], 1).reshape(a.shape)
        pose, deep = fill(pose), fill(deep)
        W, H = self.size
        body_tall = self.body.v[:, 1].max()
        long = self.floor.get("focal") or self.tall / body_tall * away
        away = float(body_tall * long / self.tall)
        down = np.arctan((H / 2 - self.floor["horizon"]) / long) if "horizon" in self.floor else 0.0
        feet = np.median(np.sort(pose[:, 27:33, 1], 1)[:, -2:].mean(1))
        high = away * np.tan(down + np.arctan((feet - H / 2) / long))
        d = (deep[:, 11] - deep[:, 12]) + 1.6 * (deep[:, 23] - deep[:, 24])
        yaw = np.unwrap(np.arctan2(-d[:, 2], d[:, 0]))
        yaw = np.convolve(np.pad(yaw, 4, mode="edge"), np.ones(9) / 9, mode="valid")
        th = torch.zeros(F, m.size, dtype=D)
        th[:] = self.mid
        hip = pose[:, 23:25, :2].mean(1)
        th[:, 0] = torch.as_tensor((hip[:, 0] - W / 2) * away / long)
        th[:, 1] = torch.as_tensor(high - away * np.tan(down + np.arctan((hip[:, 1] - H / 2) / long)))
        th[:, 2] = -away
        th[:, 3] = torch.as_tensor(yaw)
        self.deep = torch.as_tensor(deep, dtype=D)
        self.cam0 = torch.tensor([float(a) for a in (np.log(long), high, down, np.radians(self.floor.get("roll", 0.0)))], dtype=D)
        self.log(f"[follow] {F} pictures, {self.tall:.0f} pixels tall, focal length {long:.0f} px{' from the floor' if self.floor.get('focal') else ''}, {away:.2f} m away, camera {high:.2f} m high, looking {np.degrees(down):.1f} degrees down, facing {np.degrees(yaw[0]):.0f} to {np.degrees(yaw[-1]):.0f} degrees")
        return Found(th, self.cam0.clone(), torch.zeros(len(GROW), dtype=D), self.build_mid.clone(), torch.zeros(len(self.marks), 3, dtype=D), torch.zeros(2, dtype=D), torch.zeros(F, dtype=D))

    # ---- rows

    def _seen_points(self, R: Rows, name: str, now: Found, p: dict, cam: Camera, f, x, j, w, target, weight, sigma, soft, marks: bool = False, foot=None) -> torch.Tensor:
        """Points that should appear at given pixels. Shapes (F, N, …). Returns how far off they are, in pixels."""
        X, J, dg = self.m.rows(p, f, x, j, w)
        if name == "hands" and "hand_deep" in self.seen:
            # About a fingertip of uncertainty over the length of the palm.
            diff, slope, sure = palm_directions(X, J, self.seen["hand_deep"], weight, cam)
            R.add("palms", diff, slope, sure / (9 * RAD) ** 2)
        q, dx, dc = cam.see(X, True)
        odd = q - foot[:, None]
        r = q + now.size[:, None, None] * odd - target
        e = r.norm(dim=-1)
        k = weight * (soft**2 / (soft**2 + e**2)) ** 2 / sigma**2
        F, N = r.shape[:2]
        A = torch.einsum("fnab,fnkb->fnak", dx, J).reshape(F, 2 * N, -1)
        Js = torch.zeros(F, N, 2, self.shared, dtype=D)
        Js[..., self.S["cam"]] = dc
        Js[..., self.S["grow"]] = torch.einsum("fnab,fngb->fnag", dx, dg)
        if marks:
            G = p["G"][:, self.mark_bone]
            M = dx @ G  # F N 2 3
            s = self.S["marks"].start
            for n in range(N):
                Js[:, n, :, s + 3 * n : s + 3 * n + 3] = M[:, n]
        R.add(name, r.reshape(F, -1), A, k[..., None].expand(F, N, 2).reshape(F, -1), Js.reshape(F, 2 * N, -1), odd=odd.reshape(F, -1))
        return e

    def _rims(self, p: dict, cam: Camera):
        """Where the body's own outline lies in every picture: points between two skin points, one facing the camera and one not."""
        m = self.m
        x, n = p.setdefault("skin", None) or p.update(skin=m.skin(p)) or p["skin"]
        s = (n * (cam.at - x)).sum(-1)
        a, b = m.edge.T
        f, e = torch.nonzero((s[:, a] > 0) != (s[:, b] > 0), as_tuple=True)
        a, b = a[e], b[e]
        t = s[f, a] / (s[f, a] - s[f, b])
        X = x[f, a] + t[:, None] * (x[f, b] - x[f, a])
        N = n[f, a] + t[:, None] * (n[f, b] - n[f, a])
        flat = torch.stack([N @ cam.r, -(N @ cam.u)], 1)
        flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-9)
        return f, a, b, t, cam.see(X), flat, (X - cam.at) @ cam.f

    def _behind(self, p: dict, cam: Camera, f: torch.Tensor, at: torch.Tensor, way: torch.Tensor, deep: torch.Tensor, cell: float = 6.0) -> np.ndarray:
        """Which points of the body's outline lie behind another part of it. An arm behind the back has an outline too, but no picture shows it: just outside of
        such a line there is something nearer to the camera, where a line that can be seen has the room behind it."""
        x, (a, b) = p["skin"][0], self.m.edge.T
        W, H = int(self.size[0] / cell) + 3, int(self.size[1] / cell) + 3
        spot = lambda u: (u[:, 1] / cell + 1).long().clamp(0, H - 1) * W + (u[:, 0] / cell + 1).long().clamp(0, W - 1)
        near = np.full((self.F, H * W), np.inf)
        for t in range(self.F):
            q = torch.cat([x[t], 0.5 * (x[t, a] + x[t, b])])
            np.minimum.at(near[t], spot(cam.see(q)).numpy(), ((q - cam.at) @ cam.f).numpy())
        return deep.numpy() > near[f.numpy(), spot(at + 1.3 * cell * way).numpy()] + 0.03

    def _outlines(self, R: Rows, now: Found, p: dict, cam: Camera, reach: float, soft: float, weight: float, foot: torch.Tensor) -> dict:
        m = self.m
        f, a, b, t, at, way, away = self._rims(p, cam)
        shown = np.flatnonzero(~self._behind(p, cam, f, at, way, away))
        f, a, b, t, at, way = (q[shown] for q in (f, a, b, t, at, way))
        at = at + now.size[f][:, None] * (at - foot[f])
        f, a, b, t, at, way = (q.numpy() for q in (f, a, b, t, at, way))
        may, lie = self.may.numpy(), self.lie.numpy()
        turnover = 0.7 * reach
        cut = np.searchsorted(f, np.arange(self.F + 1))
        E, most = self.edge, self.edge.shape[1]
        pick, ok = np.zeros((self.F, most), int), np.zeros((self.F, most), bool)
        for i in range(self.F):
            lo, hi = cut[i], cut[i + 1]
            spot = np.column_stack([at[lo:hi], turnover * way[lo:hi]])
            shows = may[a[lo:hi]] & may[b[lo:hi]]
            for k in (SHIRT, RIGHT, LEFT, SKIN):
                own = np.flatnonzero((shows >> k) & 1)
                q = np.flatnonzero(self.has[i] & (E[i, :, 4] == k))
                if len(own) < 4 or not len(q):
                    continue
                d, g = cKDTree(spot[own]).query(np.column_stack([E[i, q, :2], turnover * E[i, q, 2:4]]), distance_upper_bound=reach)
                good = np.isfinite(d)
                pick[i, q[good]], ok[i, q[good]] = lo + own[g[good]], True
        T = torch.as_tensor
        aa, bb, tt = T(a[pick]), T(b[pick]), T(t[pick])
        x = m.v[aa] * (1 - tt)[..., None] + m.v[bb] * tt[..., None]
        j, w = merge(m.j[aa], m.w[aa] * (1 - tt)[..., None], m.j[bb], m.w[bb] * tt[..., None])
        kind = T(lie[a[pick]])
        own = self.build[aa]
        dev = own @ now.thick
        sigma = torch.tensor([5.0, 5.0, 2.0, 1.6], dtype=D)[kind]
        off_all = torch.zeros(self.F, most, dtype=D)
        S = self.S
        for lo in range(0, self.F, 32):
            at_ = slice(lo, min(self.F, lo + 32))
            ff = torch.arange(lo, at_.stop)[:, None].expand(-1, most)
            X, J, dg = m.rows(p, ff, x[at_], j[at_], w[at_])
            q, dx, dc = cam.see(X, True)
            n = T(E[at_, :, 2:4])
            scale = cam.long / ((X - cam.at) @ cam.f)
            odd = ((q - foot[at_][:, None]) * n).sum(-1)
            r = ((q - T(E[at_, :, :2])) * n).sum(-1) + dev[at_] * scale + now.size[at_][:, None] * odd
            nd = torch.einsum("fna,fnab->fnb", n, dx)
            A = torch.einsum("fnb,fnkb->fnk", nd, J)
            Js = torch.zeros(*r.shape, self.shared, dtype=D)
            Js[..., S["cam"]] = torch.einsum("fna,fnab->fnb", n, dc)
            Js[..., S["grow"]] = torch.einsum("fnb,fngb->fng", nd, dg)
            Js[..., S["thick"]] = own[at_] * scale[..., None]
            s = sigma[at_]
            wt = weight * 420 / most * T(ok[at_]).to(D) * (1 / (1 + (r / (soft * s)) ** 2)) ** 2 / s**2
            R.add("outline", r, A, wt, Js, at_, odd=odd)
            off_all[at_] = r
        good = T(ok)
        return {"outline_px": float(off_all[good].abs().median()), "matched": float(good.to(D).sum() / self.has.sum())}

    # ---- feet on the ground

    def travels(self, now: Found) -> None:
        """How far the floor has moved under the camera, in metres: known in pixels at one row (floor.drift), and how far away that row of the floor is follows from the camera."""
        px, self.way = self.floor.get("drift"), None
        if px is None or self.belt or np.ptp(px) < 0.01 * self.size[0]:
            return
        long, high, down, _ = (float(v) for v in now.cam)
        long = float(np.exp(long))
        v = (self.floor["drift_row"] - self.size[1] / 2) / long
        self.way = torch.stack([torch.as_tensor(np.asarray(px) * high / (np.sin(down) + v * np.cos(down)) / long, dtype=D), torch.zeros(len(px), dtype=D)], 1)[self.lo : self.lo + self.F]
        self.log(f"[follow] the camera travels: the floor moves {np.ptp(px):.0f} px, {np.ptp(self.way[:, 0].numpy()):.2f} m")

    def grounded(self, p: dict) -> dict:
        """The same poses seen from the floor, where the camera travels: feet stand there, and weight rests there."""
        if self.way is None:
            return p
        d = torch.stack([self.way[:, 0], torch.zeros(self.F, dtype=D), self.way[:, 1]], 1)[:, None]
        return {**{k: v for k, v in p.items() if k != "soles"}, "P": p["P"] - d, "hub": p["hub"] - d}

    def plant(self, now: Found, level: float | None = 0.012, last: bool = False) -> dict:
        self.travels(now)
        p = self.grounded(self.m.pose(now.th, now.grow))
        if level is None:
            self.stir = self.balance.stir(p, self.fps)
            self.leaps = not self.belt and self.feet.leaps(p, self.fps)
        marks = None
        if not self.belt and not self.leaps and level is not None and self.tall > 0:
            marks = self.seen["pose"][:, [29, 31, 30, 32], :].reshape(self.F, 2, 2, 3).copy()
            if self.floor.get("drift") is not None:
                marks[..., 0] -= np.asarray(self.floor["drift"])[self.lo:self.lo + self.F, None, None]
            marks[..., :2] *= np.ptp(self.body.v[:, 1]) / self.tall
        self.planted, v = self.feet.plant(p, self.fps, self.belt, level, self.leaps, last, marks)
        self.when = self.feet.when
        self.balance.leap = 0.08 if self.leaps else 0.12
        if self.leaps:  # a light hop lifts the toes by two centimetres, which the picture shows better than any solution
            off = ~self._toes_down(now)
            for i in (0, 1):
                self.planted[:, 3 * i + 2] = ~off[:, i]
                self.planted[off[:, i], 3 * i : 3 * i + 2] = False
            self.when = self.planted.astype(float)
        now.belt = torch.as_tensor(v, dtype=D)
        return {"belt": v.round(3).tolist(), "planted": dict(zip(self.feet.names, self.planted.mean(0).round(2).tolist()))}

    def _toes_down(self, now: Found, high: float = 0.010, slow: float = 0.45, spot: float = 0.018) -> np.ndarray:
        """In which pictures the toes of each foot are where they stood shortly before or after. Only for a camera and a floor that do not move."""
        q, n = self.seen["pose"][:, [31, 32, 11, 12, 23, 24], :2], int(0.7 * self.fps)
        q = np.stack([np.interp(np.arange(self.F), np.flatnonzero(np.isfinite(c)), c[np.isfinite(c)]) for c in q.reshape(self.F, -1).T], 1).reshape(self.F, 6, 2) * float(-now.th[:, 2].mean() / now.cam[0].exp())
        y = q[:, :2, 1]
        around = np.pad(y, ((n, n), (0, 0)), mode="edge")
        rest = np.stack([np.quantile(around[t : t + 2 * n + 1], 0.75, axis=0) for t in range(self.F)])
        down = rest - y < high
        # Whoever jumps from one place to another, or with the feet apart and together, stands at different heights of the picture. There the toes keep to one spot for a while and the body is caught or
        # pushed off meanwhile, whereas somebody in the air only ever falls faster.
        step, rise = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=2) * self.fps, -np.gradient(gaussian_filter1d(q[:, 2:, 1].mean(1), 0.04 * self.fps, mode="nearest"), 1 / self.fps)
        for i in (0, 1):
            e = np.flatnonzero(np.diff(np.r_[0, (step[:, i] < slow).astype(int), 0]))
            for a, b in zip(e[::2], e[1::2]):
                at = q[a : b + 1, i]
                k = a + np.flatnonzero(np.diff(np.r_[0, (np.linalg.norm(at - np.median(at, 0), axis=1) < spot).astype(int), 0]))
                for c, d in zip(k[::2], k[1::2] - 1):
                    if d - c >= 3 and rise[d] > rise[c]:
                        down[c : d + 1, i] = True
        return tidy(down, 2, 3)

    def _habits(self, R: Rows, now: Found, weight: float) -> None:
        r = now.th - self.mid
        if self.like is None:
            R.plain("habit", r, (weight / self.wide**2)[None].expand(self.F, -1))
        else:
            q, W = now.th - self.like[0], self.like[1]
            Wq = (W @ q[..., None])[..., 0]
            R.H0 += weight * W
            R.g += weight * Wq
            R.cost["habit"] = weight * float((q * Wq).sum())
        R.H0 += weight * self.tendons
        R.g += weight * (now.th - self.mid) @ self.tendons
        over = torch.where(now.th > self.high, now.th - self.high, torch.where(now.th < self.low, now.th - self.low, torch.zeros((), dtype=D)))
        R.plain("limit", over, (over != 0).to(D) / (1.5 * RAD) ** 2)
        self.limits.rows(R, now.th, 1.5 * RAD)

    def _gauge(self, R: Rows, now: Found, p: dict, cam: Camera, weight: float) -> dict:
        """How wide somebody walks hardly shows from the side: both ankles pass each other at a hand's breadth, unless the film insists. From the front it shows."""
        b, F = now.belt, self.F
        weight = weight * float(((cam.f[2] * b[0] - cam.f[0] * b[1]) / b.norm().clamp_min(1e-6)) ** 2)
        left = torch.stack([-b[1], torch.zeros((), dtype=D), b[0]]) / b.norm().clamp_min(1e-6)
        bone = torch.as_tensor([self.body.at["LeftFoot"], self.body.at["RightFoot"]])
        X, J, _ = self.m.rows(p, torch.arange(F)[:, None].expand(-1, 2), self.m.pivot[bone][None].expand(F, -1, -1), bone[None, :, None].expand(F, -1, 1), torch.ones(F, 2, 1, dtype=D))
        r = (X[:, 0] - X[:, 1]) @ left - stride_width(self.body)
        R.add("gauge", r[:, None], ((J[:, 0] - J[:, 1]) @ left)[:, None], torch.full((F, 1), weight / 0.008**2, dtype=D))
        return {"gauge_mm": round(float((r.mean() + stride_width(self.body)) * 1000))}

    def _hang(self, R: Rows, now: Found, p: dict, weight: float, spread: float = 0.035) -> dict:
        """An arm that nobody holds up hangs with its weight under the shoulder. One film cannot tell a hand beside the thigh from one a little further
        back and out; this can. In a walk it only counts sideways, since arms swing, and not at all for an arm that is lifted."""
        (c, Jc, low), F = hanging(self.m, p), self.F
        if (sits := self.seat.carried(self.fps, 0.7)) is not None:  # her hands lie on her thighs then
            low = low * torch.as_tensor(1 - sits, dtype=D)[:, None]
        out = torch.tensor([[1.0, 0, 0], [0, 0, 1.0]], dtype=D)
        if self.belt:
            b = now.belt / now.belt.norm().clamp_min(1e-6)
            out = torch.stack([-b[1], torch.zeros((), dtype=D), b[0]])[None]
        r = (c @ out.T).reshape(F, -1)
        R.add("hang", r, torch.einsum("fskc,ac->fsak", Jc, out).reshape(F, -1, self.m.size), (weight * low / spread**2)[..., None].expand(-1, -1, len(out)).reshape(F, -1))
        return {"arms_out_mm": round(float((r.abs() * low[..., None].expand(-1, -1, len(out)).reshape(F, -1)).sum() / low.sum().clamp_min(1e-6) / len(out)) * 1000)}

    def _deep(self, R: Rows, p: dict, cam: Camera, weight: float, still: float = 0.06) -> dict:
        """A film from one side shows how fast a hand goes across the picture and hardly how fast it goes towards the lens. But no way is likelier than another: what keeps its place in the picture stays
        where it is, and what moves goes about as fast into the depth as across. Whoever travels as a whole takes her hands along. For neck and head it holds all the more: nothing throws them."""
        at, m, F = self.body.at, self.m, self.F
        j = torch.as_tensor([at[s + k] for s in SIDES for k in ("Hand", "ForeArm")] + [at["Neck"], at["Head"]])
        n, heavy = len(j), torch.tensor([1.0, 1.0, 1.0, 1.0, 3.0, 3.0], dtype=D)
        X, J, _ = m.rows(p, torch.arange(F)[:, None].expand(-1, n), m.pivot[j][None].expand(F, -1, -1), j[None, :, None].expand(F, -1, 1), torch.ones(F, n, 1, dtype=D))
        ray = X - cam.at
        ray = ray / ray.norm(dim=-1, keepdim=True)
        ray = 0.5 * (ray[1:] + ray[:-1])
        step, hips = (X[1:] - X[:-1]) * self.fps, ((p["P"][1:, at["Hips"]] - p["P"][:-1, at["Hips"]]) * self.fps).norm(dim=-1, keepdim=True)
        far = (step * ray).sum(-1)
        across = (step - far[..., None] * ray).norm(dim=-1)
        calm = lambda v: torch.as_tensor(gaussian_filter1d(v.numpy(), 0.05 * self.fps, axis=0, mode="nearest"))
        wide = still + calm(across) + calm(hips)
        A, B = (torch.einsum("fnkc,fnc->fnk", q, ray) * self.fps for q in (J[:-1], J[1:]))
        R.pair("depth", far, -A, B, weight * heavy * (24 / self.fps) / wide**2)
        # Nor does it start or stop there more suddenly than across: a hand that gets past a thigh goes round it, and is not all at once in front.
        ray = X[1:-1] - cam.at
        ray = ray / ray.norm(dim=-1, keepdim=True)
        kick = (X[2:] - 2 * X[1:-1] + X[:-2]) * self.fps**2
        jolt = (kick * ray).sum(-1)
        much = 5.0 + (kick - jolt[..., None] * ray).norm(dim=-1)
        A, B, C = (torch.einsum("fnkc,fnc->fnk", q, ray) * self.fps**2 for q in (J[:-2], J[1:-1], J[2:]))
        R.triple("depth", jolt, A, -2 * B, C, 5 * weight * (24 / self.fps) / much**2)
        return {"into_depth_m_s": round(float((far.abs() / wide).max()), 1)}

    def _shared_habits(self, R: Rows, now: Found, free: float) -> None:
        def put(name, value, middle, wide):
            s = self.S[name]
            k = torch.arange(s.start, s.stop)
            w = 1 / torch.as_tensor(wide, dtype=D) ** 2 * torch.ones(len(k), dtype=D)
            R.HS[k, k] += w
            R.gS[k] += w * (value - middle).reshape(-1)

        n, was = self.F / 24, R.HS.clone()  # so that a long film cannot shout these down more than a short one
        put("cam", now.cam, self.cam0, torch.tensor([0.012 if self.floor.get("focal") else 0.12, 0.25, 0.06, 0.003 if self.floor else 0.01]) * free / n**0.5)
        if "horizon" in self.floor:  # focal length and tilt together must keep the horizon where the floor shows it
            c, F_ = self.S["cam"], torch.exp(now.cam[0])
            r = self.size[1] / 2 - F_ * torch.tan(now.cam[2]) - self.floor["horizon"]
            j = torch.zeros(self.shared, dtype=D)
            j[c.start], j[c.start + 2] = -F_ * torch.tan(now.cam[2]), -F_ / torch.cos(now.cam[2]) ** 2
            R.HS += n * j[:, None] * j / 4.0**2
            R.gS += n * j * r / 4.0**2
        for k, (middle, wide) in self.hers.items():
            put(k, getattr(now, k), middle, wide * free / n**0.5)
        put("marks", now.marks, torch.zeros_like(now.marks), (self.mark_wide[:, None].expand(-1, 3).reshape(-1) * free / n**0.5).numpy())
        if self.belt_known is None:
            put("belt", now.belt, torch.zeros(2, dtype=D), 3.0 if self.belt else 1e-4)
        else:
            b, W = (torch.as_tensor(q, dtype=D) for q in self.belt_known)
            s = self.S["belt"]
            R.HS[s, s] += W * n / free**2
            R.gS[s] += W @ (now.belt - b) * n / free**2
        self._before = R.HS - was

    def trim(self, lo: int, hi: int) -> None:
        """Leave out the pictures before lo and from hi on."""
        if lo or hi < self.F:
            e = self.seen["edge"]
            k = (e[:, 0] >= lo) & (e[:, 0] < hi)
            e = e[k].copy()
            e[:, 0] -= lo
            self.seen = {a: (b[lo:hi] if a in ("pose", "deep", "hand", "hand_deep", "face", "area") else b) for a, b in self.seen.items()} | {"edge": e}
            self.F, self.lo = hi - lo, self.lo + lo
            self.deep = self.deep[lo:hi]
            self._outline(self.edge.shape[1])
            self.planted = np.zeros((self.F, len(self.feet.names)), bool)

    def _curls(self, R, now, weight) -> None:
        """The hand as the detector sees it in space: how far each finger is closed, firmly as a whole and loosely in each joint."""
        q = curls(np.nan_to_num(self.seen["hand_deep"]).astype(np.float64))
        q[:, 1, :12] *= -1  # the right hand is the left one in a mirror
        sure = np.nan_to_num(self.seen["hand"])[..., 2].mean(-1)
        sure = np.where(np.isfinite(q).all(-1), sure, 0) ** 2
        F, m, r, A, w = self.F, self.m, [], [], []
        for i, s in enumerate(SIDES):
            slots = [m.slot[f"{s}{f} bend {k}"] for f in FINGERS[1:] for k in (1, 2, 3)] + [m.slot[f"{s}Thumb bend {k}"] for k in (2, 3)]
            seen = torch.as_tensor(np.nan_to_num(q[:, i]), dtype=D)
            for some, off in [([n], 24 if n < 12 else 20) for n in range(14)] + [([3 * n, 3 * n + 1, 3 * n + 2], 14) for n in range(4)]:
                a = torch.zeros(m.size, dtype=D)
                a[[slots[n] for n in some]] = 1
                r.append(now.th @ a - seen[:, some].sum(1)), A.append(a), w.append(weight * torch.as_tensor(sure[:, i], dtype=D) / (off * RAD) ** 2)
        R.add("curl", torch.stack(r, 1), torch.stack(A)[None].expand(F, -1, -1), torch.stack(w, 1))

    # ---- how firmly the pictures hold each angle

    def evidence(self, now: Found, **k) -> dict[str, np.ndarray]:
        """The pictures' own say, without habits, smoothness or feet: in every angle of every picture (`own`: F, unknowns, unknowns), in how each picture ties them to
        what does not change through the film, camera, lengths, cloth and marks (`tied`: F, unknowns, shared), and in those themselves (`all`, with what was known before)."""
        R = self.step(now, **k, only=True)
        F = self.F
        self.F = 24  # what was known before counts once, however long the film
        self._shared_habits(R, now, 1.0)
        self.F = F
        return {"own": R.H0.numpy().astype(np.float32), "tied": R.Hs.numpy().astype(np.float32), "all": R.HS.numpy(), "before": self._before.numpy()}

    # ---- one step

    def step(self, now: Found, *, deep: float = 0.0, marks: float = 1.0, outline: float = 0.0, reach: float = 40.0, soft: float = 3.0, hands: float = 0.0, far: float = 14.0, habit: float = 1.0, smooth: float = 1.0, curl: float = 0.0, just: torch.Tensor | None = None, free: float = 1e-3, contact: float = 0.0, face: float = 0.0, apart: float = 0.0, balance: float = 0.0, most: float = 25.0, hold: float = 1.0, only: bool = False) -> dict:
        m, F = self.m, self.F
        p, cam = m.pose(now.th, now.grow), Camera(self.size, now.cam)
        R, rep = Rows(F, m.size, self.shared), {}
        ff = torch.arange(F)[:, None]
        px = self.tall / 1000
        # Her build is not quite ours, so how big she looks says little about how far away she is. Where her feet touch the floor says it.
        X = p["P"][:, [self.body.at[s + b] for s in SIDES for b in ("Foot", "ToeBase")]]
        low = torch.softmax(-X[..., 1] / 0.03, 1)
        foot = cam.see((X * low[..., None]).sum(1))
        if marks:
            N = len(self.marks)
            pose = torch.as_tensor(np.nan_to_num(self.seen["pose"][:, self.marks]), dtype=D)
            rel = torch.tensor([1.2 if k < 11 else 1.6 if k in (23, 24) else 1.0 for k in self.marks], dtype=D)
            sure = (pose[..., 2] * (pose[..., 0] != 0)).clamp(0, 1) ** 2
            e = self._seen_points(R, "marks", now, p, cam, ff.expand(-1, N), (self.mark_at + now.marks)[None].expand(F, -1, -1), self.mark_bone[None, :, None].expand(F, -1, 1), torch.ones(F, N, 1, dtype=D), pose[..., :2], marks * sure / rel**2, 9 * px, 40 * px, True, foot)
            rep["marks_px"] = float((e * sure).sum() / sure.sum())
        if deep:
            idx = [i for i, k in enumerate(self.marks) if k >= 11]
            bone = self.mark_bone[idx]
            X, J, dg = m.rows(p, ff.expand(-1, len(idx)), self.mark_at[idx][None].expand(F, -1, -1), bone[None, :, None].expand(F, -1, 1), torch.ones(F, len(idx), 1, dtype=D))
            h = [idx.index(self.marks.index(k)) for k in (23, 24)]
            size = 1.0
            r = (X - X[:, h].mean(1, keepdim=True)) - size * (self.deep[:, [self.marks[i] for i in idx]])
            Jr = (J - J[:, h].mean(1, keepdim=True)).transpose(2, 3)
            w = torch.full(r.shape, deep / 0.06**2, dtype=D) * (1 / (1 + (r.norm(dim=-1, keepdim=True) / 0.25) ** 2)) ** 2
            R.add("deep", r.reshape(F, -1), Jr.reshape(F, -1, m.size), w.reshape(F, -1))
            rep["deep_mm"] = float(r.norm(dim=-1).median() * 1000)
        if outline:
            rep |= self._outlines(R, now, p, cam, reach * px, soft, outline, foot)
        if hands:
            h = torch.as_tensor(np.nan_to_num(self.seen["hand"]), dtype=D).reshape(F, 42, 3)
            bone = self.hand_bone.reshape(-1)
            e = self._seen_points(R, "hands", now, p, cam, ff.expand(-1, 42), m.pivot[bone][None].expand(F, -1, -1), bone[None, :, None].expand(F, -1, 1), torch.ones(F, 42, 1, dtype=D), h[..., :2], hands * h[..., 2], 5 * px, far * px, foot=foot)
            on = h[..., 2] > 0
            rep["hands_px"] = float(e[on].median()) if on.any() else 0.0
        if curl:
            self._curls(R, now, curl)
        if face and self.face_at is not None:
            q = self.seen["face"][:, self.firm]
            on = np.isfinite(q[..., 0])
            N, b = len(self.firm), torch.full((F, len(self.firm), 1), self.body.at["Head"])
            e = self._seen_points(R, "face", now, p, cam, ff.expand(-1, N), self.face_at[None].expand(F, -1, -1), b, torch.ones(F, N, 1, dtype=D), torch.as_tensor(np.nan_to_num(q), dtype=D), face * torch.as_tensor(on, dtype=D) / 6, 2.5 * px, 9 * px, foot=foot)
            rep["face_px"] = float(e[torch.as_tensor(on)].median()) if on.any() else 0.0
        R.forget(now.size, 0.012 if contact or only else 1e-6)
        if apart:
            rep |= self.apart.rows(R, p, self.shared, apart, 0.006)
        if balance and self.belt:
            rep |= self._gauge(R, now, p, cam, 1.0)
            rep |= self._heading(R, now, p)
        lens, p = p, self.grounded(p)
        if balance:
            self.balance.bounce(self.stir * self.rate**2)
            rep |= self.balance.rows(R, p, self.planted, self.fps * self.rate, balance, self.shared)
        if contact:
            rep |= self.feet.rows(R, p, self.planted, now.belt, self.fps, contact, self.shared, self.S, height=0.003, slide=0.0012)
            if not self.belt:
                rep |= self.feet.stay(R, p, self.planted, self.fps, contact, self.shared, self.S, place=0.002)
                rep |= self.seat.rows(R, p, self.fps, contact, self.shared, self.S)
        if self.touch.any:  # the pictures say where the hand is, this says how far away
            rep |= self.touch.rows(R, p, np.arange(F), 1.0, self.shared, 0.004)
        if only:
            return R
        if outline or hands:
            rep |= self._deep(R, lens, cam, 0.2)
        if outline:
            rep |= self._hang(R, now, p, 1.0)
        self._habits(R, now, habit)
        rep["knees_deg"] = round(self.knees.rows(R, p, 0.004), 1)
        if hands:
            rep["fingers_mm"] = round(self.fingers.rows(R, self.m, p, 0.0008), 1)
        self.seat.back(R, now.th, self.fps)
        self._shared_habits(R, now, free)
        R.smooth("smooth", now.th, smooth * self.stiff)
        firm = hold / self.wide.clamp_max(60 * RAD) ** 2 * 0.3 + 1e-6
        dth, ds = R.solve(firm if just is None else torch.where(just, firm, 1e14), torch.full((self.shared,), 1e-6 if just is None else 1e14, dtype=D))
        big = float(dth[:, 3:].abs().max() / RAD)
        k = min(1.0, most / max(big, 1e-9))
        S = self.S
        new = Found(now.th + k * dth, now.cam + k * ds[S["cam"]], now.grow + k * ds[S["grow"]], now.thick + k * ds[S["thick"]], now.marks + k * ds[S["marks"]].reshape(-1, 3), now.belt + k * ds[S["belt"]], now.size + k * R.recall(dth, ds))
        rep["size_%"] = round(float(new.size.mean() * 100), 2)
        rep |= {"step_deg": round(big * k, 2), "cost": {a: round(b, 1) for a, b in R.cost.items()}}
        return new, rep


    def _heading(self, R: Rows, now: Found, p: dict) -> dict:
        """Fit a forward gait's average bearing with the speed and direction of the belt.

        Side views can put the far hip in front of the near one throughout the
        take. Solving this only after tracking forces planted feet to travel
        sideways. The hips and chest can turn freely on each step. Left and
        right toe-out cancel when the two planted-foot bearings are averaged.
        This observation applies only to forward cycles, never to turns.
        """
        b = now.belt
        speed2 = float(b @ b)
        if speed2 < 1e-6:
            return {}
        travel = torch.atan2(-b[0], -b[1])
        shared = torch.zeros(self.shared, dtype=D)
        shared[self.S["belt"]] = torch.stack((-b[1], b[0])) / speed2

        def bearing(joint: int, direction: torch.Tensor, on: torch.Tensor):
            x, z = (direction * on[:, None]).sum(0)[[0, 2]]
            length2 = x * x + z * z
            if length2 < 1e-8:
                return None
            delta = torch.atan2(x, z) - travel
            error = float(torch.atan2(delta.sin(), delta.cos()))
            # Linearise the direction, which rotates only about axes upstream
            # of its bone. Pure translations leave it unchanged.
            d = torch.linalg.cross(p["om"], direction[:, None, :])
            J = (z * d[..., 0] - x * d[..., 2]) / length2
            J *= on[:, None] * self.m.reach[joint]
            J[:, :3] = 0
            return error, J

        rows = {}
        all_frames = torch.ones(self.F, dtype=D)
        for name in ("Hips", "Spine2"):
            joint = self.body.at[name]
            if (pair := bearing(joint, p["G"][:, joint, :, 2], all_frames)) is not None:
                rows[name] = pair
        feet = []
        for i, side in enumerate(SIDES):
            ankle, toes = (self.body.at[side + part] for part in ("Foot", "ToeBase"))
            on = torch.as_tensor(self.planted[:, 3 * i + 1], dtype=D)
            if (pair := bearing(ankle, p["P"][:, toes] - p["P"][:, ankle], on)) is not None:
                feet.append(pair)
        if len(feet) == 2:
            (a, Ja), (c, Jc) = feet
            if abs(a - c) < np.pi:
                rows["Feet"] = ((a + c) * .5, (Ja + Jc) * .5)
        for name, (error, J) in rows.items():
            R.across(name, error, J, shared, 3 * RAD / self.F**.5)
        return {key + "_deg": round(error / RAD, 2) for key, (error, _) in rows.items()}


def merge(ja, wa, jb, wb):
    """Two sets of four bones made one, the four that matter."""
    j, w = torch.cat([ja, jb], -1), torch.cat([wa, wb], -1)
    same = j[..., :, None] == j[..., None, :]
    total = (same * w[..., None, :]).sum(-1)
    first = torch.tril(same, -1).any(-1).logical_not()
    v, k = torch.topk(total * first, 4, dim=-1)
    return torch.gather(j, -1, k), v / v.sum(-1, keepdim=True)
