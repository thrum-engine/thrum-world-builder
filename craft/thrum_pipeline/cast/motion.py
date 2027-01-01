"""Generate reusable movement in model space. Solve contacts against each new rig."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..export.skinned import Clip, Rig, unit
from .form import smooth

FPS = 60
SIDES = (("Left", 1), ("Right", -1))
CONTACT = .58  # fraction of a stride during which a foot is on the floor


def frames(seconds):
    return np.linspace(0, 1, round(seconds * FPS) + 1)


def axis(which, degrees):
    return Rotation.from_euler(which, np.asarray(degrees)[..., None], degrees=True)


def aim(direction, goal):
    """Minimal rotation from a bind direction to one or more posed directions."""
    a, b = unit(np.asarray(direction)), unit(np.asarray(goal))
    q = np.column_stack((np.cross(a, b), 1 + np.sum(a * b, axis=-1)))
    if np.min(np.linalg.norm(q, axis=1)) < 1e-8:
        raise ValueError("Antipodal aim needs a specified pole")
    return Rotation.from_quat(q)


def pack(rig: Rig, name, seconds, root, turns):
    """Convert specified world rotations to local tracks. Unspecified joints inherit."""
    n = len(root)
    local = np.zeros((n, len(rig.names), 4))
    local[:, :, 3] = 1

    def parent_turn(index):
        if index < 0:
            return Rotation.identity()
        key = rig.names[index]
        return turns[key] if key in turns else parent_turn(rig.parent[index])

    for key, motion in turns.items():
        i = rig.names.index(key)
        local[:, i] = (parent_turn(rig.parent[i]).inv() * motion).as_quat()
    return Clip(name, seconds, root, local)


def _leg(rig, turns, side, top, ankle, pitch, yaw):
    """Two rigid segments of their measured lengths. Knees bend toward the toes."""
    thigh, shin, foot = (side + name for name in ("UpLeg", "Leg", "Foot"))
    up = rig.at(shin) - rig.at(thigh)
    low = rig.at(foot) - rig.at(shin)
    a, b = np.linalg.norm(up), np.linalg.norm(low)
    reach = np.linalg.norm(ankle - top, axis=1, keepdims=True)
    along = unit(ankle - top)
    front = axis("y", yaw).apply([0, 0, 1])
    pole = unit(front - np.sum(front * along, axis=1, keepdims=True) * along)
    depth = (a * a + reach * reach - b * b) / (2 * reach)
    if np.any(depth > a + 1e-6):
        raise ValueError("Foot out of reach, lower the hips")
    knee = top + along * depth + pole * np.sqrt(np.maximum(0, a * a - depth * depth))
    turns[thigh] = aim(up, knee - top)
    turns[shin] = aim(low, ankle - knee)
    turns[foot] = axis("y", yaw) * axis("x", pitch)


def _step(phase, stride, ankle_height):
    """A fixed linear plant, with a raised cycloidal return through swing."""
    contact = CONTACT
    air = np.clip((phase - contact) / (1 - contact), 0, 1)
    lift = np.sin(np.pi * air) ** 2
    # Hold the ground velocity a little beyond each endpoint. Then accelerate
    # and brake while the toe is clear. No translation keys on the leg bones.
    sweep = smooth((air - .11) / .78)
    z = stride * (contact / 2 - phase + sweep)
    y = ankle_height + .107 * lift * (1.15 - .28 * air)
    pitch = 23.0 * lift * np.cos(np.pi * (air - .12))
    return z, y, pitch


def _arms(rig, turns, yaw, swing, greeting, wag, breath, out=.155):
    for side, sign in SIDES:
        arm, fore, hand = (side + s for s in ("Arm", "ForeArm", "Hand"))
        lift = greeting if sign == -1 else np.zeros_like(greeting)
        upper = unit(np.column_stack((sign * (out + (.835 - out) * lift), -.99 + .78 * lift,
                                      sign * swing - .105 + .57 * lift)))
        # Sweep through a horizontal forearm on the way up. Linear blends
        # between near-opposing directions snap near the middle of the arc.
        pitch = np.arctan2(.26 + sign * .85 * swing + .02 * breath, .92)
        pitch = pitch * (1. - lift) + 2.98 * lift
        lower = unit(np.column_stack((sign * (.025 + wag * lift), -np.cos(pitch), np.sin(pitch))))
        wrist = np.arctan2(.16 + sign * .67 * swing, .96) * (1. - lift) + np.pi * lift
        palm = unit(np.column_stack((sign * (.02 + 1.6 * wag * lift), -np.cos(wrist), np.sin(wrist))))
        rotations = axis("y", yaw)
        turns[arm] = rotations * aim(rig.at(fore) - rig.at(arm), upper)
        turns[fore] = rotations * aim(rig.at(hand) - rig.at(fore), lower)
        # Keep the five fingers in the original, coherent hand frame.
        neutral = rig.at(hand + "Middle1") - rig.at(hand)
        turns[hand] = rotations * aim(neutral, palm)


def human_motion(rig: Rig, name: str, *, stride=1.11, seconds=None, arms_out=.155, feet_out=(.085, .13)):
    """Transfer identical gait intent to different heights, limb lengths and builds."""
    durations = {"Idle": 4.5, "Walk": 1.0, "Wave": 2.5}
    if name not in durations:
        raise ValueError(f"Unknown worker movement {name}")
    seconds = durations[name] if seconds is None else seconds
    walking = name == "Walk"
    t = frames(seconds)
    theta = 2 * np.pi * t
    greeting = smooth((t - .05) / .28) * smooth((.92 - t) / .25) if name == "Wave" else 0 * t
    wag = .234 * np.sin(2.5 * theta)
    breath = np.sin(theta)
    sway = np.cos(theta - .29 * 2 * np.pi) if walking else -.3 * breath
    turn = np.cos(theta) if walking else .22 * breath
    nod = np.sin(2 * theta)
    root = np.broadcast_to(rig.at("Hips"), (len(t), 3)).copy()
    root[:, 0] += .022 * sway
    if walking:
        # Lowest between the two planted feet, highest over the supporting foot.
        # A stride has two intervals of double support, each CONTACT - 1/2 long.
        low = (CONTACT - .5) / 2
        root[:, 1] -= .015 + .024 * (1 + np.cos(2 * (theta - 2 * np.pi * low)))
    else:
        root[:, 1] -= .011 + .003 * breath
    root[:, 2] += .003 * breath
    turns = {
        "Hips": axis("y", -5 * turn) * axis("z", -2.4 * sway),
        "Spine": axis("x", 1.7 + .6 * breath) * axis("y", -1 * turn),
        "Spine1": axis("x", 2 + .75 * breath) * axis("y", 2 * turn),
        "Spine2": axis("x", 2.8 + .6 * breath) * axis("y", 5 * turn) * axis("z", sway),
        "Neck": axis("y", 3 * turn) * axis("x", 1.2 + .6 * breath),
        "Head": axis("y", (1.6 if walking else 7.5) * breath) * axis("x", 1.5 + 1.7 * nod - 3 * greeting),
    }
    glance = smooth((t - .05) / .04) - smooth((t - .28) / .03)
    glance -= smooth((t - .52) / .04) - smooth((t - .79) / .03)
    for side, sign in SIDES:
        turns["Eye" + side] = turns["Head"] * axis("y", (1.5 if walking else 5.) * glance - .5 * sign)
    # Fit the whole stride to both legs. Clamping independently at each sample
    # made the pelvis reverse whenever the limiting foot changed, transmitting
    # a sharp jolt through the spine even while both soles stayed on the floor.
    legs = []
    lower_by = 0.0
    for side, sign in SIDES:
        phase = (t + (0 if sign > 0 else .5)) % 1
        height = rig.at(side + "Foot")[1]
        if walking:
            z, y, pitch = _step(phase, stride, height)
        else:
            z = np.full_like(t, .027 * sign)
            y = np.full_like(t, height)
            pitch = t * 0
        ankle = np.column_stack((np.full_like(t, sign * feet_out[0 if walking else 1]), y, z))
        joint = rig.at(side + "UpLeg")
        top = turns["Hips"].apply(joint - rig.at("Hips"))
        knee = rig.at(side + "Leg")
        length = np.linalg.norm(joint - knee) + np.linalg.norm(knee - rig.at(side + "Foot"))
        planar = (top + root - ankle)[:, [0, 2]]
        height = np.sqrt(np.maximum(0, (length - .003) ** 2 - (planar * planar).sum(1)))
        bound = ankle[:, 1] + height - top[:, 1]
        if walking:
            lower_by = max(lower_by, float((root[:, 1] - bound).max()))
        else:
            root[:, 1] -= np.logaddexp(0, (root[:, 1] - bound) * 145) / 145
        legs.append((side, top, ankle, pitch, sign * (3 if walking else 7)))
    root[:, 1] -= lower_by
    for side, top, ankle, pitch, yaw in legs:
        _leg(rig, turns, side, top + root, ankle, pitch, yaw)
    _arms(rig, turns, 5 * turn, -.32 * turn if walking else .08 * turn, greeting, wag, breath, arms_out)
    return pack(rig, name, seconds, root, turns)
