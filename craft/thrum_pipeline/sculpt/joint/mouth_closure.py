"""Spectral light loss at the contact between the lips of the face master."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, median_filter

from . import film


def fit(sections, distance):
    """Fit the two sides independently. RGB see one crease of the same width.

    Remove the local gradient of the lip itself in log radiance. Each
    observation is the median of several short parallel sections, so a
    highlight or a fine vertical wrinkle cannot set the depth of the line.
    """
    w = np.arange(0.15, 1.65, 0.025)
    shape = np.exp(-((distance[None] / w[:, None]) ** 1.5))
    # A gentle penalty on a steep slope keeps the baseline identifiable if
    # a lip is narrow. The slope and intercept are nuisance terms only.
    design = np.stack([np.ones_like(shape), np.broadcast_to(distance, shape.shape), -shape], axis=2)
    extra = np.broadcast_to([0.0, np.sqrt(len(distance)) * 0.3, 0.0], (len(w), 1, 3))
    solve = np.linalg.pinv(np.concatenate((design, extra), axis=1))[:, :, :-1]
    result = solve[None] @ sections[:, None]
    residual = design[None] @ result - sections[:, None]
    errors = (residual ** 2).mean((2, 3)) + 0.09 * (result[:, :, 1] ** 2).mean(2)
    i = np.argmin(errors, axis=1)
    return np.c_[np.maximum(0, result[np.arange(len(i)), i, 2]), w[i]]


def measure(path, points, width_mm):
    """Return RGB log loss and width (mm) on each side at each material station.

    Inputs are the master image, its measured contact in full-resolution
    pixel coordinates, and the distance between the fitted corners in mm.
    """
    x, y = np.asarray(points, float).T
    if not (np.all(np.diff(x) > 0) and np.isfinite(y).all() and np.isfinite(width_mm) and width_mm > 0):
        raise ValueError("Invalid lip contact coordinates")
    px = (x[-1] - x[0]) / width_mm
    left, top = np.floor([x[0] - 4 * px, min(y) - 5 * px]).astype(int)
    right, bottom = np.ceil([x[-1] + 4 * px, max(y) + 5 * px]).astype(int)
    with Image.open(path) as face:
        if left < 0 or top < 0 or right > face.width or bottom > face.height:
            raise ValueError("Contact section outside face master")
        rgb = np.asarray(face.crop((left, top, right, bottom)).convert("RGB"))
    # Apply the camera inverse before estimating a ratio of light. Black
    # bytes are intervals beneath the sensor floor.
    light = film.scene(film.linear(np.maximum(rgb, 1)))
    log = gaussian_filter(np.log(light), (0.04 * px, 0.14 * px, 0.0))
    at = np.linspace(x[0], x[-1], (len(x) - 1) * 12 + 1)
    high = np.interp(at, x, y)
    slope = np.gradient(high, at)
    scale = px / np.hypot(1, slope)

    def sample(offset):
        yy = high[:, None] - top + offset * scale[:, None]
        xx = at[:, None] - left - offset * (scale * slope)[:, None]
        return np.stack([map_coordinates(c, [yy, xx], order=1, mode="nearest")
                         for c in np.moveaxis(log, -1, 0)], -1)

    # Recenter each section on the local trough within the registered arc.
    near = np.linspace(-0.55, 0.55, 23)
    shade = sample(near) @ [0.2126, 0.7152, 0.0722]
    shift = near[np.argmin(shade, 1)]
    shift = median_filter(shift, 3, mode="nearest")
    distance = np.linspace(0, 2.6, 53)
    table = []
    for side in (-1, 1):
        q = sample(shift[:, None] + side * distance)
        sections = np.stack([np.median(q[np.abs(at - t) <= 0.65 * px], 0) for t in x])
        table.append(fit(sections, distance))
    return gaussian_filter1d(np.stack(table, 1), 0.4, axis=0, mode="nearest").round(5).tolist()
