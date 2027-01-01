"""Motion of the wet edges and the outer borders in a moving skull frame.

The measured gap is absolute. The centreline and red boundary are
displacements from the same material at rest. A closed lip need not be
horizontal, and an actor's tooth height cannot locate either lip.
"""
from __future__ import annotations

import numpy as np


def relative(values: np.ndarray, track, scale: float, rest) -> np.ndarray:
    """Append projected displacements to actor-space aperture measurements.

    Work on the whole exposure sequence, before trimming or retiming it.
    Columns following WITH_RAYS are a presence flag, centre x and y,
    two horizontal changes in span, the inner line, then both borders.
    All distances are in actor millimetres. See mouth/capture.js.
    """
    from .aperture import BORDER, CENTRE, COUNT, WITH_BORDER, WITH_CONTACT, WITH_RAYS, rim

    n = len(values)
    if (values.shape != (n, WITH_RAYS) or len(track["psi"]) != n or not len(values[rest])
            or not np.isfinite(values).all() or not 0 < scale < np.inf):
        raise ValueError("Expected complete, registered mouth exposures and a resting interval")
    base, identity, shapes = rim()
    person = base + np.tensordot(track["beta"], identity, 1)
    neutral = person + np.tensordot(np.median(track["psi"][rest], axis=0), shapes, 1)
    middle = neutral[:, CENTRE].mean(0)
    posed = person + np.tensordot(track["psi"], shapes, 1)
    turn, shift = track["turn"], track["place"]

    def place(p):
        return np.einsum("tij,tknj->tkni", turn, p) + shift[:, None, None]

    # Send the moving AND neutral rim through each exposure's own pose.
    # This removes projected pitch, roll, yaw and camera distance. The
    # scale must equal registered_projection() for the moving rim.
    moving = place(posed)
    fixed = place(np.broadcast_to(neutral, posed.shape))
    origin = turn @ middle + shift
    if not all(np.isfinite(p).all() and (p[..., 2] > 0).all() for p in (moving, fixed, origin)):
        raise ValueError("Cannot project the mouth in this exposure")
    unit = 1000. * moving[..., 2].mean(axis=(1, 2)) * scale

    def uv(p):
        return p[..., :2] / p[..., 2:]

    def change(a):
        return a - np.median(a[rest], axis=0)

    delta = change((uv(moving)[:, :, CENTRE].mean(1) - uv(origin)) * unit[:, None])
    projected = (uv(fixed).mean(1) - uv(origin)[:, None]) * unit[:, None, None]
    x = projected[:, :, 0]
    if np.any(x[:, 0] >= x[:, -1]):
        raise ValueError("The fixed lips must span the front panel")
    # Same horizontal ray sampling as aperture.profiles(), including
    # sorting in projection if two near-corner vertices have crossed.
    def sample(points):
        order = np.argsort(points[:, 0])
        a, b = points[[0, -1], 0]
        return np.interp(np.linspace(a, b, COUNT), points[order, 0], points[order, 1])

    baseline = np.stack([sample(p) for p in projected])
    corners = values[:, WITH_CONTACT-4:WITH_CONTACT-2]
    tips = change(corners) - change(x[:, [0, -1]])
    curve = values[:, 9+COUNT:9+2*COUNT]
    line = delta[:, 1, None] + change(curve) - change(baseline)
    # The outer observations are relative to the measured central ray.
    # A missing border is distinct from a measured zero displacement.
    confidence = values[:, WITH_CONTACT]
    borders = values[:, WITH_CONTACT+1:WITH_BORDER]
    result = values.copy()
    ok = confidence[rest] > 0
    outer = np.zeros_like(borders)
    if ok.any():
        zero = np.median(borders[rest][ok], axis=0)
        across = np.linspace(0, COUNT-1, BORDER+2)[1:-1]
        rotation = np.stack([np.interp(across, np.arange(COUNT), d) for d in change(baseline)])
        movement = delta[:, 1] + change(curve)[:, CENTRE]
        outer[:] = borders - zero + movement[:, None] - np.tile(rotation, (1, 2))
        outer[confidence <= 0] = 0.
    else:
        result[:, WITH_CONTACT] = 0.
    return np.column_stack((result, np.ones(n), delta[:, 0], line[:, CENTRE], tips, line, outer))
