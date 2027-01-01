"""Shoulder blades: where they lie under the skin of this back and how much of them the flesh over them lets through.

Nothing at rest, because the resting back is as the sculpt has it. When the arm rises, reaches forward or pulls back, flesh.rs turns and slides the blade
round the ribs, and what it pushes out moves under the skin instead of with it. Sizes P from anatomy texts, written from memory: 14 to 16 cm tall, its
ridge starts about 7 cm from the spine level with the third rib, and it turns up one degree for every two of the arm. How much shows is G.
"""

from __future__ import annotations

import numpy as np

from .anatomy import Chart, Layers, ramp, smooth
from .core import record
from .subject import SIDES, unit

HIGH = 0.0085  # m, under thin fat


def blades(ch: Chart, lay: Layers) -> dict[str, np.ndarray]:
    top, sub, J, x = ch.top, ch.sub, ch.J, ch.sub.x
    tall = lay.size["tall"]
    trunk = top.carried("Hips", "Spine", "Spine1", "Spine2", "Neck", "LeftShoulder", "RightShoulder")
    rows, points, high = [], [], []
    for side, sign in zip(SIDES, (1, -1)):
        arm = J[side + "Arm"]
        # The rib cage as a round post: half its depth and half its width where the blade lies, without the breast.
        level = (abs(x[:, 1] - (arm[1] - 0.045 * tall)) < 0.015) & (trunk > 0.8)
        back = x[level & (abs(x[:, 0]) < 0.03 * tall), 2].min()
        wide = np.quantile(x[level, 0] * sign, 0.98)
        radius = 0.5 * (wide + 0.068 * tall)
        centre = back + radius
        hub = np.array([sign * 0.043 * tall, arm[1] - 0.004 * tall, 0.0])
        near = x[(abs(x[:, 0] - hub[0]) < 0.012) & (abs(x[:, 1] - hub[1]) < 0.012) & (x[:, 2] < centre)]
        hub[2] = near[:, 2].mean()
        long = 0.088 * tall * (1.04 - 0.05 * lay.size["womanly"])
        fat, meat = lay.fat, lay.muscle
        share = trunk * ramp(0.1, -0.35, ch.n[:, 2]) * ramp(-0.35, -0.05, 0.05 - abs(x[:, 1] - hub[1] + 0.3 * long) / tall)
        share = share * ((x[:, 0] * sign) > -0.004) * np.exp(-np.maximum(0, fat - 0.004) / 0.012) * np.exp(-np.maximum(0, meat - 0.018) / 0.03)
        share = smooth(top, share, 2)
        use = np.flatnonzero(share > 0.02)
        axis = unit(J[side + "ForeArm"] - arm)
        rows.append(record([("u", [top.at["Spine2"], top.at[side + "Arm"], len(points), len(points) + len(use)]), ("f", [*axis, 0]), ("f", [*hub, sign]), ("f", [centre, radius, long, 0])]))
        points += use.tolist()
        high += (HIGH * share[use]).tolist()
    return dict(blade=np.array(rows), blade_point=np.array(points, np.uint32), blade_high=np.array(high, np.float32))
