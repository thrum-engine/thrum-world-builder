"""Articulated wader wings. The same feather fans fold against the body and open in flight."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..export.skinned import unit
from .motion import SIDES, axis


@dataclass(frozen=True)
class Fan:
    """One feather's bind frame and desired orientation in the spread wing."""
    name: str
    carrier: str
    sign: int
    start: np.ndarray
    folded: np.ndarray
    spread: np.ndarray
    width: float
    primary: bool


def _frame(direction, normal):
    along = unit(np.asarray(direction))
    width = unit(np.cross(along, normal))
    up = np.cross(width, along)
    return Rotation.from_matrix(np.stack([width, along, up], axis=1))


def wing_rig(bones):
    fans = []
    for side, sign in SIDES:
        reflect = np.array([sign, 1, 1])
        shoulder = [.052, .625, .105] * reflect
        elbow = [.071, .572, -.079] * reflect
        wrist = [.097, .588, .141] * reflect
        palm = [.106, .551, .012] * reflect
        bones[side + "Wing"] = ("Breast", shoulder)
        bones[side + "Forewing"] = (side + "Wing", elbow)
        bones[side + "Handwing"] = (side + "Forewing", wrist)

        def feather(index, start, closed, opened, width, primary, tertiary=False):
            parent = side + ("Wing" if tertiary else "Handwing" if primary else "Forewing")
            name = side + ("Tertiary" if tertiary else "Primary" if primary else "Secondary") + str(index)
            bones[name] = (parent, start)
            fans.append(Fan(name, parent, sign, start, closed * reflect, opened * reflect, width, primary))

        # Tertials close the flight surface between the shoulder and the ulna.
        for i, t in enumerate(np.linspace(.05, .96, 7)):
            start = shoulder + t * (elbow - shoulder)
            length = .307 - .11 * t
            closed = unit(np.array([.008 + .016 * t, -.12 + .037 * t, -.22])) * length
            opened = unit(np.array([-.018 - .057 * t, 0, -.3])) * length
            feather(i, start, closed, opened, .041, False, tertiary=True)
        # Secondaries grow from the ulna. Shortest beside the body.
        for i, t in enumerate(np.linspace(.055, .99, 11)):
            start = elbow + t * (wrist - elbow)
            length = .20 + .115 * t
            end = np.array([.037, .451 + .015 * t, -.232 + .048 * t])
            closed = unit(end - start * reflect) * length
            opened = unit(np.array([-.11 + .16 * t, 0, -.3])) * length
            feather(i, start, closed, opened, .034, False)
        # Primaries rotate individually at the hand, opening into separated fingers.
        for i, t in enumerate(np.linspace(.02, 1., 10)):
            start = wrist + t * (palm - wrist)
            length = .313 + .098 * np.sin(.82 * np.pi * t)
            closed = unit(np.array([-.038 - .014 * t, -.123 + .055 * t, -.33])) * length
            angle = np.radians(83 - 82 * t)
            opened = np.array([np.cos(angle), 0., -np.sin(angle)]) * length
            feather(i, start, closed, opened, .046 if i < 7 else .040, True)
    return fans


def vane(forms, color, start, direction, normal, width, joint, *, sweep=.004, curve=.01):
    """Cambered vane with a swept tip and a small rise at its shaft."""
    frame = _frame(direction, normal)
    left, along, up = frame.as_matrix().T
    t = np.array([0., .14, .43, .73, .90, .965, 1.])[:, None]
    s = np.array([-1., -.47, 0., .45, 1.])[None, :]
    taper = np.array([.19, .62, .94, 1., .86, .57, .025])[:, None]
    x = s * taper * width + sweep * t ** 2
    y = np.linalg.norm(direction) * t
    z = (.0038 * (1 - np.abs(s)) * taper + curve * np.sin(np.pi * t)) * min(1., width / .021)
    points = start + x[..., None] * left + y[..., None] * along + z[..., None] * up
    forms.grid(color, points, joint)


def wing_mesh(forms, fans):
    for side, sign in SIDES:
        shoulder, elbow, wrist = [forms.rig.at(side + key) for key in ("Wing", "Forewing", "Handwing")]
        for joint, a, b, color, r in (
            (side + "Wing", shoulder, elbow, "mantle", .050),
            (side + "Forewing", elbow, wrist, "coverts", .039),
        ):
            t = np.array([-.08, .03, .32, .68, .94, 1.08])
            centers = a + t[:, None] * (b - a)
            radii = r * np.array([.2, .85, 1, 1, .84, .19])
            forms.loft(color, centers, radii * .68, joint, radii, sides=12)
        forms.oval("shoulder", wrist + [sign * .005, .006, -.018], (.023, .039, .048),
                   side + "Handwing", sides=12)
    for i, fan in enumerate(fans):
        normal = np.array([fan.sign, 0, 0])
        color = "primary" if fan.primary else "secondary"
        vane(forms, color, fan.start, fan.folded, normal, fan.width, fan.name,
             sweep=.004 * fan.sign, curve=.004)
        # The shorter coverts overlap the flight feathers and turn with them.
        for layer, fraction in enumerate((.66, .39)):
            start = fan.start + normal * (.011 + layer * .009)
            color = "coverts" if (i + layer) % 3 else "mantle"
            vane(forms, color, start, fan.folded * fraction, normal,
                 fan.width * (.97 - layer * .06), fan.name, curve=.012)


def flying_wings(rig, fans, phase):
    turns = {}
    spread = {}
    for side, sign in SIDES:
        def opening(start, end, axis_goal):
            return _frame(np.array(axis_goal) * [sign, 1, 1], [0, 1, 0]) * (
                _frame(rig.at(side + end) - rig.at(side + start), [sign, 0, 0]).inv()
            )

        upper = opening("Wing", "Forewing", [.178, .01, -.066])
        lower = opening("Forewing", "Handwing", [.209, 0., .078])
        # A heron's downstroke sweeps through the arm first, then wrist and fingers.
        arm = axis("z", sign * (9 + 41 * np.cos(phase))) * axis("x", 5 * np.sin(phase))
        fore = axis("z", sign * (6 + 44 * np.cos(phase - .29))) * axis("x", 9 * np.sin(phase - .2))
        palm = axis("z", sign * (-5 + 48 * np.cos(phase - .63))) * axis("x", 12 * np.sin(phase - .4))
        hand = _frame([sign * .129, 0, -.026], [0, 1, 0]) * _frame(
            [sign * .009, -.037, -.129], [sign, 0, 0]).inv()
        turns[side + "Wing"] = arm * upper
        turns[side + "Forewing"] = fore * lower
        turns[side + "Handwing"] = palm * hand
        spread[side + "Wing"] = arm
        spread[side + "Forewing"] = fore
        spread[side + "Handwing"] = palm
    for fan in fans:
        opened = _frame(fan.spread, [0, 1, 0]) * _frame(fan.folded, [fan.sign, 0, 0]).inv()
        turns[fan.name] = spread[fan.carrier] * opened
    return turns
