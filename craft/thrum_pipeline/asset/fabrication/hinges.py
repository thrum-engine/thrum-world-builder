"""Editable rigid closures with one local pivot for render, playback and clearance.

Author in the common closed coordinate system. Public axes use the right-hand
rule. A part stores all of its own surfaces, including attached glass, pulls
and trim. An open assembly never contains the original closed surface.
"""

from dataclasses import dataclass

import numpy as np

from .assembly import Assembly


def _vector(value):
    vector = np.array(value, dtype=float, copy=True)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("use a finite 3D vector")
    vector.setflags(write=False)
    return vector


@dataclass(frozen=True, eq=False)
class Turn:
    """A signed angular stroke during a normalized interval of a control."""

    axis: np.ndarray
    travel: float
    start: float = 0.0
    end: float = 1.0

    def __post_init__(self):
        if not 0 <= self.start < self.end <= 1:
            raise ValueError("the angular interval must lie within the control range")
        n = _vector(self.axis)
        length = np.linalg.norm(n)
        if length < 1e-8 or not np.isfinite(length):
            raise ValueError("hinge direction cannot be zero")
        angle = float(self.travel)
        if not np.isfinite(angle) or abs(angle) < 1e-8:
            raise ValueError("a hinge needs a finite nonzero travel")
        object.__setattr__(self, "axis", _vector(n / length))
        object.__setattr__(self, "travel", angle)

    def rotation(self, fraction):
        """Column-vector rotation. A mechanical stop is an explicit bound."""
        fraction = float(fraction)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("travel must be between zero and one")
        t = float(np.clip((fraction - self.start) / (self.end - self.start), 0.0, 1.0))
        if self.start > 0.0 or self.end < 1.0:
            t = t * t * (3.0 - 2.0 * t)
        a = self.travel * t
        x, y, z = self.axis
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * (cross @ cross)


@dataclass(frozen=True, eq=False, init=False)
class Hinge:
    """One or two nested rotations around a single fixed point.

    A preliminary swing ending partway through the control range allows a
    second bearing on the knuckle to clear an adjacent panel before lifting.
    Both strokes ease to a stop at the handoff. A single stroke stays linear.
    """

    pivot: np.ndarray
    turns: tuple[Turn, ...]

    def __init__(self, pivot, axis, travel, *, pre=None):
        if pre is not None and (
            not isinstance(pre, Turn) or pre.start != 0 or pre.end >= 1
        ):
            raise ValueError("the preliminary swing begins at zero and ends before one")
        main = Turn(axis, travel, pre.end if pre is not None else 0.0)
        object.__setattr__(self, "pivot", _vector(pivot))
        object.__setattr__(self, "turns", (main,) if pre is None else (pre, main))

    def rotation(self, fraction):
        result = self.turns[0].rotation(fraction)
        for turn in self.turns[1:]:
            result = result @ turn.rotation(fraction)
        return result

    def pose(self, fraction):
        """Assembly.join translation and row-vector basis, for closed vertices."""
        rot = self.rotation(fraction)
        return self.pivot - rot @ self.pivot, rot.T

    def apply(self, xyz, fraction):
        offset, basis = self.pose(fraction)
        return np.asarray(xyz) @ basis + offset


class Leaf(Assembly):
    """The exposed moving shell and any details visible only inside it."""

    def __init__(self, key, label, hinge):
        super().__init__(label)
        self.key = key
        self.hinge = hinge
        self.inside = Assembly(label + " • inner face")

    def local(self, *, details=True):
        """Return meshes in the hinge frame. Parent at pivot before rotating."""
        result = Assembly(self.name)
        result.join(self, -self.hinge.pivot)
        if details:
            result.join(self.inside, -self.hinge.pivot)
        return result


class Spindle(Leaf):
    """A driven part. Ratio is signed turns per turn of the common drive."""

    def __init__(self, key, label, pivot, axis, ratio):
        self.ratio = float(ratio)
        if not np.isfinite(self.ratio) or not self.ratio:
            raise ValueError("use a finite nonzero drive ratio")
        super().__init__(key, label, Hinge(pivot, axis, 2 * np.pi))

    def phase(self, angle):
        if not np.isfinite(angle):
            raise ValueError("use a finite drive angle")
        return (angle * self.ratio / (2 * np.pi)) % 1


class Mechanism(Assembly):
    """Permanent structure, recessed detail and individually keyed rigid leaves."""

    def __init__(self, name):
        super().__init__(name)
        self.leaves = {}
        self.drives = {}
        self.inside = Assembly(name + " • contents")

    def _check(self, key):
        if (
            not isinstance(key, str)
            or not key
            or key in self.leaves
            or key in self.drives
        ):
            raise ValueError("each joint needs a unique nonempty key")

    def joints(self):
        yield from self.leaves.values()
        yield from self.drives.values()

    def spindle(self, key, label, pivot, axis, ratio):
        self._check(key)
        part = Spindle(key, label, pivot, axis, ratio)
        self.drives[key] = part
        return part

    def leaf(self, key, label, pivot, axis, travel, *, pre=None):
        self._check(key)
        leaf = Leaf(key, label, Hinge(pivot, axis, travel, pre=pre))
        self.leaves[key] = leaf
        return leaf

    def frame(self, *, details=True):
        """A separately exportable fixed part. No moving geometry."""
        result = Assembly(self.name)
        result.join(self)
        if details:
            result.join(self.inside)
        return result

    def sample(self, positions=None, *, details=True, drive=0.0):
        positions = {} if positions is None else positions
        if set(positions) - self.leaves.keys():
            raise KeyError("unrecognised moving part")
        out = self.frame(details=details)
        for key, part in self.leaves.items():
            placement = part.hinge.pose(positions.get(key, 0.0))
            out.join(part, *placement)
            if details:
                out.join(part.inside, *placement)
        if details:
            for part in self.drives.values():
                out.join(
                    part.local(),
                    part.hinge.pivot,
                    part.hinge.rotation(part.phase(drive)).T,
                )
        return out
