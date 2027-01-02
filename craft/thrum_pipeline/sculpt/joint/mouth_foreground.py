"""Identify the tongue in front of the lower arch in a dental view."""

import cv2
import numpy as np


def foreground(image: np.ndarray, opening: np.ndarray) -> np.ndarray | None:
    """The lower row may lie behind the tongue even with teeth visible on both sides.

    Measure the colour of the front teeth and of the lower half of this
    particular opening. A dark gap, an isolated gum or a glimpse of tongue
    between visible teeth must leave the evidence for the teeth intact.
    """
    inside = opening > 0
    _, x = np.nonzero(inside)
    if not len(x):
        return None
    h, w = inside.shape
    span = int(np.ptp(x))
    top = inside.argmax(0)
    depth = h-inside[::-1].argmax(0)-top
    u = (np.arange(w)-x.min()) / max(1., span)
    t = (np.arange(h)[:,None]-top+.5) / np.maximum(1, depth)
    mid = inside & (np.abs(u-.5)<.2)
    if not mid.any() or np.median(depth[mid.any(0)]) < .40*span:
        return None
    radius = max(1, round(span/180.))
    rgb = cv2.medianBlur(image, 2*radius+1).astype(float)
    red, green, _ = np.moveaxis(rgb,-1, 0)
    light = np.sqrt((green+1.)*(red+1.))
    warm = np.log((red+4.)/(green+4.))
    above = inside & (t<.35)
    below = mid & (t>.55) & (t<.92)
    if min(above.sum(), below.sum())<32:
        return None
    ivory = above & (light>=np.quantile(light[above], .8))
    tissue = below & (light>=np.median(light[below]))
    hard, soft = np.median(warm[ivory]), np.median(warm[tissue])

    def mad(k, v):
        return 1.4826*np.median(abs(warm[k]-v))

    noise = max(.01, mad(ivory, hard), mad(tissue, soft))
    if soft-hard < 3.*noise or np.median(red[tissue])<np.median(red[ivory])/2.:
        return None
    # Retain soft material connected to a broad lower central patch.
    mask = inside & (warm>(hard+soft)/2.) & (red >= np.median(red[tissue])*.25)
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    counts = np.bincount(labels[below])
    if len(counts)<2 or counts[1:].max() < .60*below.sum():
        return None
    component = labels == (1+np.argmax(counts[1:]))
    low = mid & (t>.87)
    if not low.any() or np.sum(component & low) < .50*np.sum(low):
        return None
    return component
