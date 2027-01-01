"""Visible separation of the tongue from the upper incisors in a frontal film.

The parser labels the whole inter-dental space as tongue, even its dark
recesses. Use the original pixels to distinguish a lit red surface by
the lower teeth with a dark space above. There is no depth estimate when
the blade is hidden or the aperture is too small to resolve both.
"""
from __future__ import annotations

import numpy as np

from ..film import linear
from ..filmed import TONGUE


def below(image, labels, box, centre, px):
    """Is there a clear lower surface across the central incisor strip?

    image is the unscaled BGR camera frame. The square parser crop has a
    different resolution. Sample in camera pixels to avoid counting the
    same pixel many times. Discard mixed boundary pixels at both ends.
    """
    left, top, size = box
    if not np.isfinite([*box, centre, px]).all() or size <= 0 or px <= 0:
        return False
    h, w = image.shape[:2]
    # The central 8 mm sits within the two inner incisors.
    x = np.arange(max(0, int(np.ceil(centre-4*px))), min(w, int(centre+4*px)+1))
    y = np.arange(max(0, int(np.ceil(top))), min(h, int(top+size)))
    ix = np.floor((x-left+.5)*len(labels)/size).astype(int)
    iy = np.floor((y-top+.5)*len(labels)/size).astype(int)
    if len(x) < 3 or len(y) < 6:
        return False
    mask = labels[np.ix_(iy.clip(0, len(labels)-1), ix.clip(0, len(labels)-1))] == TONGUE
    mask[:, (ix<0)|(ix>=len(labels))] = False
    mask[(iy<0)|(iy>=len(labels))] = False
    yes = 0
    for column, use in zip(x, mask.T):
        indices = y[use]
        if len(indices) < 6 or indices[-1] - indices[0] + 1 != len(indices):
            continue
        band = image[indices[1:-1], column].astype(float)
        # Test red against green as well as brightness. Require a stop
        # of contrast in linear light. A reflection
        # on white enamel cannot supply the evidence by itself.
        half = len(band)//2
        upper, lower = band[:half], band[-half:]
        ur, lr = np.median(upper, axis=0), np.median(lower, axis=0)
        # Separation has to exceed variation inside both patches as
        # well as quantisation in this 8-bit source.
        spread = np.median(abs(upper-ur), axis=0)+np.median(abs(lower-lr), axis=0)
        if (lr[2]-ur[2] > max(2, spread[2]) and lr[2]-lr[1] > max(2, spread[1])
                and lr[1] > ur[1] and lr[2] > lr[0] and 2*linear(ur[2]) < linear(lr[2])):
            yes += 1
    return 2*yes > len(x)


def pack(times, seen):
    """Keep only uninterrupted, corroborated runs on the exposure clock."""
    t, valid = np.asarray(times, float), np.asarray(seen, bool)
    if (t.ndim != 1 or len(t)<2 or t.shape != valid.shape or not np.isfinite(t).all()
            or np.any(np.diff(t.round(4))<=0)):
        raise ValueError("Invalid tongue observations or clock")
    samples = np.flatnonzero(valid)
    jumps = np.flatnonzero((np.diff(samples)>1) | (np.diff(t[samples])>1.5*np.median(np.diff(t))))
    windows = [[round(float(t[g[0]]),4), round(float(t[g[-1]]),4)]
               for g in np.split(samples,jumps+1) if len(g)>=2]
    return {"tongueLow": windows} if windows else {}

