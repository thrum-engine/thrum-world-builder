"""Drape ribbons and open profiles through surveyed stations in the XZ plane."""

import numpy as np

from .assembly import unit


def ribbon(
    part,
    finish,
    stations,
    low,
    high,
    metres=(4.0, 4.0),
    reverse=False,
    uv_origin=(0, 0),
):
    """Between two world-space edges. U crosses the profile, V follows the stations."""
    s = np.asarray(stations)
    lo, hi = np.asarray(low), np.asarray(high)
    if lo.shape != (len(s), 3) or hi.shape != lo.shape or not np.all(np.diff(s) > 0):
        raise ValueError("two edges and strictly increasing stations required")
    if min(metres) <= 0:
        raise ValueError("the texture repeat must be positive in both directions")
    p = np.stack((lo, hi), axis=1)
    u = np.linalg.norm(hi - lo, axis=1) / metres[0]
    v = (s - s[0]) / metres[1]
    uv = np.stack(
        (np.stack((np.zeros_like(u), u), axis=1), np.stack((v, v), axis=1)), axis=2
    )
    part.grid(finish, p, uv + uv_origin, flip=reverse)


def basis(tangent):
    """Right, up and back for a part whose nose points along -Z."""
    direction = unit(np.asarray(tangent))
    right = unit(np.cross(direction, [0.0, 1.0, 0.0]))
    if np.linalg.norm(right) < 0.99:
        raise ValueError("a vertical tangent has no horizontal right vector")
    return np.array([right, np.cross(right, direction), -direction])
