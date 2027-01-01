"""An equal-length parallel-link rig shared by geometry, clearance and animation.

Local X points to the right of the vehicle. Y points up. Negative Z is forward.
A pair of equal-length wishbones attaches to an upright, with a remote spring
eye along the lower link. All vectors accept batches along the leading axes.
"""

from dataclasses import dataclass
import numpy as np


def arc_offset(span, rise, outward, up):
    """Match thrum::ride::ParallelArm. The last two inputs are projections
    onto road up of the two axes of the moving chassis in the swing plane.
    Return outboard shift and local lift at the outer ball (metres).
    """
    if not np.isfinite(span) or span <= 0:
        raise ValueError("the arm span must be positive")
    rise, outward, up = np.broadcast_arrays(rise, outward, up)
    norm = np.hypot(outward, up)
    fixed = (norm <= 1e-7) | (rise == 0)
    norm = np.where(fixed, 1.0, norm)
    x, y = outward / norm, up / norm
    h = np.clip(x + rise / span / norm, -1.0, 1.0)
    w = np.copysign(np.sqrt(np.maximum(0.0, 1.0 - h * h)), y)
    run = x * h + y * w
    lift = y * h - x * w
    lift = np.where(run < 0.0, np.sign(lift), lift)
    return span * np.stack(
        (
            np.where(fixed, 0.0, np.clip(run, 0.0, 1.0) - 1.0),
            np.where(fixed, 0.0, lift),
        ),
        axis=-1,
    )


@dataclass(frozen=True)
class ParallelLinks:
    """One side in chassis space. Start with a level pair of wishbones.
    The outboard pivot is inboard of the centre of the hub by the stub length.
    The lower eye lies at a fraction of the span and may be staggered along Z.
    """

    centre: tuple[float, float, float]
    stub: float
    pivot_x: float
    half_height: float
    attachment: float
    eye_z: float
    tower: tuple[float, float, float]

    def __post_init__(self):
        if not (
            self.half_height > 0.0
            and self.span > 0.0
            and self.stub > 0.0
            and self.pivot_x >= 0.0
            and 0.0 <= self.attachment <= 1.0
            and self.tower[1] > self.centre[1] - self.half_height
        ):
            raise ValueError("impossible arm geometry or spring eye")

    @property
    def side(self):
        return float(np.sign(self.centre[0]))

    @property
    def span(self):
        return abs(self.centre[0]) - self.stub - self.pivot_x

    def anchor(self, upper=False):
        _, y, z = self.centre
        return np.array(
            [self.side * self.pivot_x, y + self.half_height * (1 if upper else -1), z]
        )

    def offset(self, height, pitch, roll, pivot):
        """Chassis-space hub shift, given desired absolute hub Y minus body heave.
        Pitch is positive nose up. Roll is positive right side up. Height is
        measured in the road frame. Pivot is the roll centre Y in the chassis.
        """
        x, y, z = self.centre
        x_up = np.sin(roll) * np.cos(pitch)
        y_up = np.cos(roll) * np.cos(pitch)
        neutral = pivot + x * x_up + (y - pivot) * y_up - z * np.sin(pitch)
        delta = arc_offset(self.span, height - neutral, self.side * x_up, y_up)
        return np.stack(
            (self.side * delta[..., 0], delta[..., 1], np.zeros_like(delta[..., 1])),
            axis=-1,
        )

    def pickup(self, delta, upper=False):
        """Outboard pivot. The upright translates, keeping its camber to the body."""
        return (
            self.anchor(upper) + [self.side * self.span, 0.0, 0.0] + np.asarray(delta)
        )

    def eye(self, delta):
        """Shock attachment on a pin parallel to the lower arm pivot."""
        return (
            self.anchor()
            + [self.attachment * self.side * self.span, 0.0, self.eye_z]
            + np.asarray(delta) * self.attachment
        )

    def angle(self, delta):
        return np.arctan2(
            np.asarray(delta)[..., 1], self.span + self.side * np.asarray(delta)[..., 0]
        )

    @property
    def rest_length(self):
        return np.linalg.norm(np.asarray(self.tower) - self.eye([0.0, 0.0, 0.0]))
