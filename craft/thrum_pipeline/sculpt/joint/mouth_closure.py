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


def pressure(images, points, scales, gap, centre, rest):
    """Changes in contact loss relative to this recording's own start.

    At contact, compression changes how much of the wet edge is visible.
    Estimate the difference *within* the movie to cancel the lower camera
    resolution. Compare with the dry lip independently above and below.
    A dark opening, tongue or tooth is not evidence of deeper contact.
    """
    count, width = gap.shape
    if (len(images) != count or points.shape != (count, 2, width, 2)
            or scales.shape != (count,) or centre.shape != gap.shape
            or not np.isfinite(points).all() or not np.isfinite(centre).all()
            or not np.isfinite(scales).all() or np.any(scales <= 0.)
            or not np.isfinite(gap).all()):
        raise ValueError("Invalid lip contact samples")
    weight = np.clip(1.-gap, 0., 1.)
    depth = np.zeros((count, width, 2))
    stations = np.linspace(0., 1., width)
    distance = np.linspace(-3.5, 3.5, 71)
    for i, (frame, pixel, mm) in enumerate(zip(images, points, scales, strict=True)):
        if not weight[i].any():
            continue
        a, b = pixel[:, [0, -1], 0].mean(0)
        x = a+(b-a)*stations
        y = pixel[:, width//2, 1].mean()+mm*centre[i]
        lum = film.scene(film.linear(np.maximum(frame[..., ::-1], 1))) @ [.2126, .7152, .0722]
        light = gaussian_filter(np.log(lum), (.12*mm, .35*mm))
        yy = y[:, None]+mm*distance
        xx = np.broadcast_to(x[:, None], yy.shape)
        trace = map_coordinates(light, [yy, xx], order=1, mode="nearest")
        peak = np.argmin(trace+.12*distance**2, axis=1)
        shift = distance[peak]
        d = distance[None]-shift[:, None]
        dark = trace[np.arange(width), peak]
        weight[i] *= np.clip(1.6-abs(shift), 0., 1.)
        weight[i] *= (x >= 0.) & (x < light.shape[1]) & (y >= 3.5*mm) & (y < len(light)-3.5*mm)
        for k, side in enumerate((-1., 1.)):
            band = (side*d >= 1.3) & (side*d <= 2.2)
            dry = (trace*band).sum(1)/np.maximum(1, band.sum(1))
            depth[i, :, k] = np.maximum(0., dry-dark)
    # Spatial regularisation in millimetre-sized stations, never in
    # time across the beginning or end of contact.
    smooth = lambda field: gaussian_filter1d(field, 1., axis=1, mode="nearest")
    support = smooth(weight)[:, :, None]
    loss = smooth(depth*weight[:, :, None])/np.maximum(support, 1e-8)
    base = np.median(loss[rest], axis=0)
    reliable = np.median(support[rest], axis=0)
    # Dampen estimates where the original seam was barely visible.
    noise = np.median(abs(loss[rest]-base), axis=0)
    ratio = (loss-base)*base / (base**2 + (3.*noise)**2 + .01)
    confidence = support*reliable
    return (1.+confidence*np.clip(ratio, -1., 1.)).astype(np.float32)
