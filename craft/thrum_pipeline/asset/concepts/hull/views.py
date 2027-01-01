"""Camera convention shared by the fit, UV charts and mesh inspection.

Each signed axis is one-based. Right is screen right, down is image-down.
The ground pivot is +Y up, the front looks towards +Z.
"""
from __future__ import annotations

import numpy as np

CHARTS = {
    # Right, down, surface facing the camera
    "front": (1, -2, 3), "profile": (-3, -2, 1), "top": (1, 3, 2),
    "back": (-1, -2, -3), "left": (3, -2, -1), "base": (1, -3, -2),
}
ALIASES = {"right": "profile", "bottom": "base"}


def index(axis):
    return abs(axis) - 1


def direction(axis):
    return np.eye(3, dtype=np.float32)[index(axis)] * np.sign(axis)


def axes(view):
    return np.array([direction(v) for v in CHARTS[view]], dtype=np.float32)


def project(points, size, view):
    # Metric vertices with the base at y=0 map to unit image coordinates.
    centre = np.asarray([0, size[1]/2, 0], dtype=np.float32)
    return ((points - centre) / np.asarray(size, dtype=np.float32)) @ axes(view)[:2].T + .5


def images(task):
    yield "front", task.primary
    seen = {"front"}
    for slot, path in task.views.items():
        name = ALIASES.get(slot, slot)
        if name not in CHARTS or name in seen:
            raise ValueError(f"Choose one image per distinct orthographic view. Unexpected slot {slot}.")
        seen.add(name)
        yield name, path
