"""Visible separation of the tongue from the upper incisors in a frontal film.

The parser labels the whole inter-dental space as tongue, even its dark
recesses. Use the original pixels to distinguish a lit red surface by
the lower teeth with a dark space above. There is no depth estimate when
the blade is hidden or the aperture is too small to resolve both.
"""
from __future__ import annotations

import numpy as np

from ..film import linear, scene
from ..filmed import LOWER_TEETH, TONGUE, UPPER_TEETH


def columns(image, labels, box, centre, px):
    """Erode in camera pixels. A sub-pixel strip on the parser's square
    crop may contain many repeated labels but no useful colour samples.
    """
    left, top, size = box
    if not np.isfinite([*box, centre, px]).all() or size <= 0 or px <= 0:
        return []
    h, w = image.shape[:2]
    # The central 8 mm sits within the two inner incisors.
    x = np.arange(max(0, int(np.ceil(centre-4*px))), min(w, int(centre+4*px)+1))
    y = np.arange(max(0, int(np.ceil(top))), min(h, int(top+size)))
    ix = np.floor((x-left+.5)*len(labels)/size).astype(int)
    iy = np.floor((y-top+.5)*len(labels)/size).astype(int)
    if len(x) < 3 or len(y) < 6:
        return []
    mask = labels[np.ix_(iy.clip(0, len(labels)-1), ix.clip(0, len(labels)-1))].copy()
    mask[:, (ix<0)|(ix>=len(labels))] = 0
    mask[(iy<0)|(iy>=len(labels))] = 0
    result = []
    for column, parts in zip(x, mask.T, strict=True):
        indices = np.flatnonzero(parts == TONGUE)
        n = len(indices)
        if n < 3 or indices[-1] - indices[0] + 1 != n:
            result.append((None, False))
            continue
        bounded = (indices[0] > 0 and indices[-1]+1 < len(parts)
                   and parts[indices[0]-1] == UPPER_TEETH
                   and parts[indices[-1]+1] == LOWER_TEETH)
        result.append((image[y[indices[1:-1]], column].astype(float), bounded))
    return result


def blade(image, labels, box, centre, px, *, strips=None):
    """Fraction of the open incisor strip occupied by lit blade, or zero."""
    heights, colours = [], []
    samples = columns(image, labels, box, centre, px)
    for band, bounded in samples:
        if band is None:
            continue
        if strips is not None and bounded:
            size = max(1, len(band)//3)
            colours.append([np.median(band[:size, 2]), np.median(band[-size:, 2]),
                            *np.median(band[:, ::-1], axis=0)])
        if len(band) < 4:
            continue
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
            # Between the two plateaux, a camera pixel may see both
            # surfaces. Integrate the fraction of the foreground in
            # scene light. Normalise each column separately so exposure,
            # lateral shading and magnification cancel. The two omitted
            # edge pixels count as one in shadow and one on the blade.
            red = scene(linear(band[:, 2]))
            n = max(1, len(red)//4)
            back = np.median(red[:n])
            front = np.median(red[-n:])
            if front > back:
                cover = np.clip((red-back)/(front-back), 0., 1.)
                heights.append((1.+cover.sum()) / (len(band)+2))
    if strips is not None:
        strips.append(np.median(colours, axis=0) if colours and 2*len(colours) >= len(samples)
                      else np.full(5, np.nan))
    return float(np.median(heights)) if 2*len(heights) > len(samples) else 0.


def clearance(heights, strips):
    """Avoid snapping up to the palate as the incisors approach.

    With only one or two reliable pixels vertically we can no longer
    resolve the separate blade and shadow. The lit red band between the
    two enamel edges still gives evidence against a tip closure. Estimate
    its colour and the recess colour from this recording's resolved frames.
    Never turn this weaker evidence into a blade height.
    """
    seen = np.asarray(heights, float) > 0.
    cues = np.asarray(strips, float)
    if cues.shape != (len(seen), 5):
        raise ValueError("Different tongue strips and exposure counts")
    good = np.isfinite(cues).all(1)
    known = seen & good
    if known.sum() < 3:
        return seen
    upper, lower, red, green, blue = cues.T
    dark, bright = scene(linear(np.median(cues[known, :2], axis=0)))
    if bright <= dark:
        return seen
    # Require at least one quarter of the resolved foreground in scene
    # light and half its typical excess red. Reject the reverse gradient:
    # a bright upper tip can itself be in contact.
    excess = red - np.maximum(green, blue)
    limit = np.median(excess[known])
    if limit <= 0.:
        return seen
    clear = ((scene(linear(red)) > dark+.25*(bright-dark))
             & (excess > .5*limit) & (lower >= .9*upper))
    return seen | (good & clear)


def below(image, labels, box, centre, px):
    return blade(image, labels, box, centre, px) > 0.


def pack(times, seen, *, heights=None):
    """Keep only uninterrupted, corroborated runs on the exposure clock."""
    t, valid = np.asarray(times, float), np.asarray(seen, bool)
    if (t.ndim != 1 or len(t)<2 or t.shape != valid.shape or not np.isfinite(t).all()
            or np.any(np.diff(t.round(4))<=0)):
        raise ValueError("Invalid tongue observations or clock")
    samples = np.flatnonzero(valid)
    jumps = np.flatnonzero((np.diff(samples)>1) | (np.diff(t[samples])>1.5*np.median(np.diff(t))))
    groups = [g for g in np.split(samples,jumps+1) if len(g)>=2]
    result = {}
    if groups:
        result["tongueLow"] = [[round(float(t[g[0]]),4), round(float(t[g[-1]]),4)] for g in groups]
    if heights is not None:
        h = np.asarray(heights, float)
        if (h.shape != t.shape or not np.isfinite(h).all() or np.any((h<0) | (h>1))
                or not np.array_equal(h>0, valid)):
            raise ValueError("Invalid visible tongue heights")
        if groups:
            result["tongueBlade"] = np.column_stack((t, h))[np.concatenate(groups)].round(4).tolist()
    return result
