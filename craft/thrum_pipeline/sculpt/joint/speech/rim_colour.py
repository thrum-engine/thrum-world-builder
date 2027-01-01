"""Cross-check a lower incisor label against the colour of the same tooth in the same take.

When the lip rolls out, a narrow strip of wet tissue can get the label of
the tooth it hides. A segmentation is an upper bound on visible enamel in
that case. The film tells us how much of a mixed pixel is actually pale.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Strip:
    centres: np.ndarray
    colour: np.ndarray
    span: float
    scale: float


def strip(frame, centre, scale, mark):
    """Sample the central pair across the same three millimetres on each side as the label."""
    top, bottom, upper, lower, _, visible = mark
    if not (visible>0 and np.isfinite(lower+bottom+top) and scale>0):
        return None
    h, w = frame.shape[:2]
    # Coordinates are in original camera pixels, zero at the wet edge.
    x, y = centre
    y += bottom*scale
    span = (bottom-lower)*scale
    if span<=0:
        return None
    x0, x1 = max(0,round(x-3*scale)), min(w,round(x+3*scale)+1)
    y0, y1 = max(0,int(np.floor(y-span))), min(h,int(np.ceil(y+4*scale))+1)
    if x0>=x1 or y0>=y1:
        return None
    rgb = np.median(frame[y0:y1,x0:x1,::-1], axis=1)
    # The camera image is BGR. Chroma eliminates a common exposure change.
    colour = rgb[:,1:] / np.maximum(1.,rgb[:,0:1])
    return Strip(np.arange(y0,y1)-y, colour, span, scale)


def anchors(samples):
    """Use only the interior, excluding each boundary by a whole pixel."""
    ivory, pink = [], []
    for s in samples:
        if s is None:
            continue
        t = s.centres
        hard = s.colour[(t>=1-s.span)&(t<=-1)]
        soft = s.colour[(t>=1)&(t<=4*s.scale)]
        if len(hard)>=2 and len(soft):
            ivory.append(np.median(hard,0))
            pink.append(np.median(soft,0))
    if len(ivory)<3:
        return None
    tooth, tissue = np.median(ivory,0), np.median(pink,0)
    d = tooth - tissue
    # No usable colour separation in this recording. Keep the labels untouched.
    if d.min() <= 0 or np.median(np.linalg.norm(ivory-tooth, axis=-1)) >= np.linalg.norm(d)/2:
        return None
    # Account for the chroma blurred out of a wide, well-labelled tooth
    # at its two boundaries. Measure that loss on this recording.
    lost = []
    for s in samples:
        if s is None:
            continue
        area, peak = projection(s,tooth,tissue)
        if peak >= 1. and s.span >= 4:
            lost.append(s.span-area)
    return tooth, tissue, np.median(lost) if lost else 0.


def projection(s, tooth, tissue):
    """Integrate the foreground fraction over the actual pixel footprints."""
    t = s.centres
    weights = np.maximum(0.,np.minimum(t+.5, 0.)-np.maximum(t-.5, -s.span))
    if not np.any(weights > 0) or abs(weights.sum()-s.span) > .01:
        return s.span, 0.
    d = tooth - tissue
    fraction = (s.colour-tissue) @ d / (d@d)
    inside = weights > 0
    signal = np.clip(fraction,0.,1.)
    return float(weights @ signal), float(np.max(fraction[inside]))


def amount(s, anchor):
    tooth, tissue, loss = anchor
    area, peak = projection(s,tooth,tissue)
    return min(s.span, area+loss*np.clip(peak,0.,1.))


def measured(marks, strips):
    if len(marks)!=len(strips):
        raise ValueError("Missing dental measurements")
    reference = anchors(strips)
    out = marks.copy()
    if reference is None:
        return out
    for row,s in zip(out,strips):
        if s is None:
            continue
        # The tooth must have its own visible biting edge. When the teeth
        # overlap or touch, colour alone says nothing about either boundary.
        if not (np.isfinite(row[2]) and (row[3]-row[2])*s.scale>1):
            continue
        visible = amount(s,reference)/s.scale
        if visible < row[1]-row[3]:
            row[3] = row[1]-visible
            row[5] = min(row[5],visible)
    return out

