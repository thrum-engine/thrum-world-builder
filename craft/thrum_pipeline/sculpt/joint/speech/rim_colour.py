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


def shadow(image, centre, px, columns):
    """Check a shadowed pair on the same rays through the original film.

    In a rounded mouth even real enamel can be darker than the lip.
    A warm cavity between the two rows still marks a pair of opposed
    edges. Require both the change in light and the loss of redness on
    *each* side. Keep the label coordinates only where the film supports
    them. A single bright stripe, a seal or a lamp glint cannot do that.
    """
    import cv2

    (a, top), (b, bottom) = columns
    x, u, v = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    top, bottom = top[u], bottom[v]
    clear = (abs(x) <= 3.+.5/px) & ((bottom-top)*px > 2.)
    if not clear.any():
        return None
    rays = np.unique(np.rint(centre[0]+px*x[clear]))
    if (len(rays) < max(4, 3.*px) or rays[0] > centre[0]-px or rays[-1] < centre[0]+px
            or rays[0] < 0 or rays[-1] >= image.shape[1]):
        return None
    y = np.stack([np.interp((rays-centre[0])/px, x, h) for h in (top, bottom)])
    edges = np.median(y, axis=1)
    if np.max(np.median(abs(y-edges[:, None]), axis=1))*px > 1.:
        return None
    q = centre[1]+px*y
    if q.min() < px or q.max()+px >= image.shape[0]:
        return None
    # Stay within one mm of the visible edge and on this side of
    # the midpoint of the intervening shadow.
    offset = np.minimum(.5*px, .48*(q[1]-q[0]))*np.array([[-1.], [1.]])
    cols = np.broadcast_to(rays, q.shape).astype('f')

    def at(k):
        return cv2.remap(image, cols, (q+k*offset).astype('f'), cv2.INTER_LINEAR).astype(float)

    crown = .5*(at(1.)+at(1.6))
    shadowed = .5*(at(-1.)+at(-.7))

    def pale(rgb):
        return rgb[..., :2].mean(2)/np.maximum(1., rgb[..., 2]+4.)

    # Test the median contrast against spatial noise on each side.
    delta = crown[..., 1]-shadowed[..., 1]
    strength = np.median(delta, axis=1)
    spread = np.median(abs(delta-strength[:, None]), axis=1)
    contrast = np.median((pale(crown)-pale(shadowed))*crown[..., 2], axis=1)
    if (np.any(strength <= 2.*np.maximum(4., spread)) or np.any(contrast <= 3.)
            or np.any((delta > 0).mean(1) < .75)):
        return None
    return edges
