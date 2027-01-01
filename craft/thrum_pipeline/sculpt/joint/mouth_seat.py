"""Register an observed bite to the neutral head before fitting crowns.

Close-up dental views locate enamel well relative to the lens. With a
different lens distance per crop, a common translation of both arches is
ambiguous. Use the rest head's anterior support along its sagittal axis.
"""
from __future__ import annotations

import numpy as np


def translation(reference, fitted, faces, number):
    """Use the foremost enamel on the central pair as the depth landmark."""
    ids = np.unique(faces[np.isin(number, (11,21))])
    if not ids.size or not (np.isfinite(reference[ids]).all() and np.isfinite(fitted[ids]).all()):
        raise ValueError("Both dental casts need a finite anterior surface")
    return np.array([0.,0.,min(0., np.max(reference[ids,2])-np.max(fitted[ids,2]))])


def register(fit, views, bite):
    """Seat the whole cast in one piece, preserving the photographed bite.

    Geometry and world-to-camera translations are in metres. The three
    translation parameters of each jaw transform are in millimetres. The
    lower row can already be rotated in an open picture, so translate each
    posed row once, without changing its rotation, pivot or tooth spacing.
    """
    delta = translation(fit.fine0, bite, fit.arches.quads, fit.arches.number)
    if np.any(delta):
        for v in views:
            v.low = v.low.copy()
            v.low[:3] += delta*1000
            v.t = v.t - v.R @ delta
        fit.up[:3] += delta*1000
        fit.bite[:3] += delta*1000
    return float(delta[2]*1000)

