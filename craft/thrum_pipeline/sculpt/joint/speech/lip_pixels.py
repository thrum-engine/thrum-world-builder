"""Locate the inner lip margin in a calibrated frontal exposure.

The dense tissue labels sometimes include the rolled surface in the hole.
Where a separate Google lip landmark lies inside that interval, use the
camera colours to locate the transition. A mark alone never erases a slit.
"""

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


# Face Landmarker inner rim, in increasing image x in the frontal view.
UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]


def load(path, count, size, fps):
    """Check that the calibrated panel, frames and media clock correspond."""
    with np.load(path) as a:
        rects, times = a["rects"], a["seconds"]
        points = a["points"]
        if (len(rects) not in (2, 3) or tuple(rects[0, 2:]) != tuple(size[::-1])
                or float(a["fps"]) != fps or points.shape != (count, len(rects), 478, 3)
                or times.shape != (count,) or not np.isfinite(times).all()
                or np.max(np.abs(times - np.arange(count)/fps)) > .001):
            raise ValueError("The lip landmarks and the segmented panel have different cameras or clocks")
    return points[:, 0, :, :2].astype(float)


def boundary(image, x, edge, gap, sign, px, markers):
    """Integrate observed tissue coverage in a short strip, in camera pixels."""
    if not np.all(np.isfinite(markers)) or np.any(np.diff(markers[:, 0]) <= 0):
        return np.zeros_like(gap)
    observed = PchipInterpolator(*markers.T, extrapolate=False)(x)
    span = np.nan_to_num(np.clip((observed-edge)*sign, 0., gap))
    if not span.any():
        return np.zeros_like(gap)

    # Read a pixel and its neighbour on either side of the uncertain strip.
    # Stay on this side of the opposite rim if the lips nearly touch.
    offsets = np.array([-.5, -1.5])[:, None]
    inside = span + np.minimum(-offsets, np.maximum(0., gap-span)/2)
    steps = (np.arange(12) + .5)/12
    y = edge + sign*np.vstack([offsets[::-1] + np.zeros_like(x), span*steps[:, None], inside])
    xx = x[None, None, :] + np.array([-px, 0., px])[:, None, None]
    xx, yy = np.broadcast_arrays(xx, y)
    h, w = image.shape[:2]
    good = ((xx.min((0, 1)) >= 0.) & (xx.max((0, 1)) <= w-1)
            & (y.min(0) >= 0.) & (y.max(0) <= h-1))
    # Bilinear sampling on the 8-bit image rounds half-pixels in one
    # direction. Convert just the strip once before interpolation.
    xx = np.where(good, xx, 0.)
    yy = np.where(good, yy, 0.)
    x0 = int(xx.min())
    y0 = int(yy.min())
    x1 = int(xx.max()) + 2
    y1 = int(yy.max()) + 2
    region = image[y0:y1, x0:x1].astype(np.float32)
    xx, yy = xx-x0, yy-y0
    sample = cv2.remap(region, xx.astype("f").reshape(-1, len(x)),
                       yy.astype("f").reshape(-1, len(x)), cv2.INTER_LINEAR)
    colours = np.median(sample.reshape(*xx.shape, 3), 0)
    outside = colours[:2].mean(0)
    contrast = colours[-2:].mean(0) - outside
    signal = np.sum(contrast**2, 1)
    noise = np.maximum(np.sum((colours[0]-colours[1])**2, 1),
                       np.sum((colours[-1]-colours[-2])**2, 1))
    # A local gradient as strong as the transition has no resolving power.
    # Let that confidence go continuously to zero at the noise floor.
    confidence = np.maximum(0., signal-noise)/np.maximum(signal, 1.)
    blend = np.sum((colours[2:-2]-outside)*contrast, 2)/np.maximum(signal, 1.)
    cover = 1.-np.clip(blend, 0., 1.).mean(0)
    return np.where(good, span*cover*confidence, 0.)


def observe(image, points, px, marks, gap, centre):
    """Return two inward offsets in mm. Preserve the observed corner endpoints."""
    n = len(gap)
    x = np.linspace(*points[:, [0, -1], 0].mean(0), n)
    mid = points[:, n//2, 1].mean() + px*centre
    extent = px*gap
    change = np.stack([
        boundary(image, x, mid-.5*extent, extent, 1, px, marks[UPPER]),
        boundary(image, x, mid+.5*extent, extent, -1, px, marks[LOWER]),
    ])
    dx = (x[-1]-x[0])/(n-1)
    if dx <= 0:
        return np.zeros_like(change)
    # Share over the same one millimetre radius as the segmentation strips.
    change = gaussian_filter1d(change, px/dx, axis=1, mode="nearest")
    change[:, [0, -1]] = 0.
    return change/px



def enamel_ceiling(image, points, px, gap, centre, labels):
    """How far the visible rim can roll inward without covering enamel.

    A landmark may sit in the mouth interior, beyond the cutting edge.
    For each labelled crown compare the chromaticity towards the inside
    of this tooth with that of the lip on the very same image ray. Count
    fractional tissue out to the first enamel. A dark, unresolvable strip
    supplies no constraint.
    """
    n = len(gap)
    x = np.linspace(*points[:, [0, -1], 0].mean(0), n)
    mid = points[:, n//2, 1].mean()+px*centre
    sides = np.array([[1.], [-1.]])
    origin = mid-.5*sides*gap*px
    tip = points[:, n//2, 1].mean()+px*labels[:, 2:4].T
    span = np.maximum(0., np.minimum(px*gap, (tip-origin)*sides))
    span = np.minimum(np.nan_to_num(span), px*labels[:, 4:6].T)
    valid = np.isfinite(span) & (span >= 2.)
    span = np.where(valid, np.minimum(4.*px, span), 0.)
    # Do not let the next dark boundary or the opposite incisor provide
    # either colour sample. Keep the two sides of each incisor separate.
    steps = (np.arange(20)+.5)/20
    tissue = np.linspace(-2.5*px, -px, 7)[:, None, None]+np.zeros_like(span)
    offset = np.concatenate((tissue, steps[:, None, None]*np.maximum(0., span-.5)))
    rows = origin+sides*offset
    cols = x+np.array([-.65, 0., .65])[:, None, None, None]*px
    xx, yy = np.broadcast_arrays(cols, rows)
    h, w = image.shape[:2]
    valid &= ((xx.min((0, 1)) >= 0.) & (xx.max((0, 1)) <= w-1) &
              (rows.min(0) >= 0.) & (rows.max(0) <= h-1))
    if not valid.any():
        return np.full_like(span, np.inf)
    xx, yy = np.where(valid, xx, xx[..., valid].min()), np.where(valid, yy, yy[..., valid].min())
    tx, ty = int(xx.min()), int(yy.min())
    region = image[ty:int(yy.max())+2, tx:int(xx.max())+2].astype("f")
    colours = cv2.remap(region, (xx-tx).astype("f").reshape(-1,n),
                        (yy-ty).astype("f").reshape(-1,n), cv2.INTER_LINEAR)
    rgb = np.median(colours.reshape(*xx.shape, 3), 0)[...,::-1]
    chroma = rgb[..., 1:] / np.maximum(1., rgb[..., :1])
    lip = np.median(chroma[:7],0)
    strip = chroma[7:]
    tooth = np.median(strip[-8:],0)
    delta = tooth-lip

    def variance(q, base):
        return np.median(np.sum((q-base)**2, -1), 0)

    noise = np.maximum(variance(chroma[:7], lip), variance(strip[-8:], tooth))
    power = np.sum(delta**2,axis=-1)
    valid &= (delta.min(-1)>0.) & (power>9.*noise) & (power>1.e-6)
    fraction = np.sum((strip-lip)*delta,-1)/np.maximum(power,1.e-6)
    fraction = np.maximum.accumulate(np.clip(fraction,0.,1.),axis=0)
    length = (1.-fraction.mean(0))*np.maximum(0.,span-.5)
    return np.where(valid, length/px, np.inf)


def adjust(gap, centre, middle, changes, sigma, *, ceiling=None):
    """Narrow the hole without crossing a seal or moving either cutting edge."""
    changes = np.asarray(changes)
    if (changes.shape != (len(gap), 2, gap.shape[1]) or np.any(changes < 0.)
            or not np.isfinite(changes).all()):
        raise ValueError("Missing or invalid lip strip")
    if ceiling is not None:
        ceiling = np.asarray(ceiling)
        if ceiling.shape != changes.shape or not np.all(ceiling >= 0.):
            raise ValueError("Invalid visible enamel limits")
        changes = np.minimum(changes, ceiling)
    delta = gaussian_filter1d(changes, sigma, axis=0, mode="nearest")
    if ceiling is not None:
        delta = np.minimum(delta, ceiling)
    delta *= np.minimum(1., gap / np.maximum(delta.sum(1), 1e-12))[:, None]
    opening = np.maximum(0., gap-delta.sum(1))
    line = centre + .5*(delta[:, 0]-delta[:, 1])

    # The central tooth observation is wider than a contour sample. Its
    # supported lip interval can be smaller still. Limit it independently.
    result = middle.astype(float, copy=True)
    total = np.maximum(0., result[:, 1]-result[:, 0])
    central = delta[:, :, gap.shape[1]//2]
    room = np.nan_to_num(total)/np.maximum(central.sum(1), 1e-12)
    shift = central * np.minimum(1., room[:, None])
    result[:, 0] += shift[:, 0]
    result[:, 1] -= shift[:, 1]
    result[:, 4:] = np.minimum(result[:, 4:], np.nan_to_num(np.maximum(0., np.column_stack([
        result[:, 2]-result[:, 0], result[:, 1]-result[:, 3]]))))
    return opening, line, result
