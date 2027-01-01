"""Small non-heightfield landforms for Craft. Units are metres, up is +Y.

A jointed mass can be taller than it is wide and can overhang the ground.
For broad, walkable catchments use the erosion tools in Landscapes.
"""

from math import tau

import numpy as np


def joints(
    part,
    mat,
    foot,
    radii,
    height,
    seed,
    *,
    sides=11,
    tilt=(0, 0),
    repeat=8.0,
    weathering=0.21,
):
    """Grow one weathered elliptical rock with shared vertical fractures and ledges."""
    if sides < 5 or min(*radii, height, repeat) <= 0 or not 0 <= weathering <= 0.5:
        raise ValueError(
            "use positive radii, height and repeat, at least five sides and weathering in [0,.5]"
        )
    rng = np.random.default_rng(seed)
    rx, rz = radii
    phases = rng.uniform(-0.45, 0.45, sides)
    radial = rng.uniform(1 - weathering, 1 + weathering, sides)
    cap = rng.uniform(-0.179, 0.241, sides)
    a = (np.arange(sides) + phases) * (tau / sides)
    ox, oz = rng.uniform(0.0, 2.0, 2)
    shoulder = rng.uniform(0.36, 0.78)
    crown = rng.uniform(0.42, 0.91)
    bands = [
        (0.0, 1.22),
        (shoulder * 0.56, 1.04),
        (shoulder, 0.98),
        (shoulder * 0.56 + 0.41, 0.94),
        (0.88, crown),
        (0.96, crown * 0.48),
        (1.0, 0.0),
    ]
    points = []
    uv = []
    for y, r in bands:
        t = r * (radial + rng.normal(0.0, weathering * 0.48, sides))
        h = y + cap * min(1, r) * y + rng.normal(size=sides) * y * r * 0.033
        p = np.stack(
            (
                rx * t * np.cos(a) + tilt[0] * y,
                height * h,
                rz * t * np.sin(a) + tilt[1] * y,
            ),
            axis=1,
        )
        ring = np.vstack((p, p[:1]))
        points.append(ring + foot)
        uv.append(
            np.stack(
                (
                    ox + np.linspace(0, np.pi * (rx + rz) / repeat, sides + 1),
                    oz + ring[:, 1] / repeat,
                ),
                axis=1,
            )
        )
    # Cap pole normals come from the last nonzero ring. The position is shared.
    p = np.asarray(points)
    dx = np.roll(p[:, :-1], -1, axis=1) - np.roll(p[:, :-1], 1, axis=1)
    dx[-1] = dx[-2]
    dx = np.concatenate((dx, dx[:, :1]), axis=1)
    normals = np.cross(dx, np.gradient(p, axis=0))
    normals[-1] = [0, -1, 0]
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    part.grid(mat, p, uv, normals, flip=True)
