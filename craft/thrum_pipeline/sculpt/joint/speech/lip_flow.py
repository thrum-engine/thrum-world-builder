"""Track skin texture across the two panels of an accepted performance.

The parametric head predicts where to look. A fresh match to the initial
exposure keeps the incremental tracker from carrying drift into a pause.
Occlusion, weak texture, reversibility and agreement control how strongly
the image can change the prediction. All tracking takes place in pixels.
"""
import cv2
import numpy as np


def detail(image):
    """Normalise local contrast so a changing shadow is a weaker feature."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    value = cv2.GaussianBlur(gray, (0, 0), .7)
    high = value - cv2.GaussianBlur(value, (0, 0), 5.)
    variance = cv2.GaussianBlur(high**2, (0, 0), 5.)
    return np.clip(128. + high*42./np.sqrt(variance + 6.**2), 0, 255).astype(np.uint8)


def _track(previous, current, x, y, window):
    a = np.asarray(x, np.float32).reshape(-1, 1, 2).copy()
    opts = dict(winSize=(window, window), maxLevel=1, criteria=(3, 20, .02),
                minEigThreshold=2.e-6, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
                | cv2.OPTFLOW_LK_GET_MIN_EIGENVALS)
    b, ok, signal = cv2.calcOpticalFlowPyrLK(
        previous, current, a, np.asarray(y, np.float32).reshape(a.shape).copy(), **opts
    )
    failed = ~np.isfinite(b[:, 0]).all(1) | ~ok.ravel().astype(bool)
    b[failed, 0] = y[failed]
    back, found, other = cv2.calcOpticalFlowPyrLK(current, previous, b, a.copy(), **opts)
    residual = np.linalg.norm(a-back, axis=2).ravel()
    minimum = np.minimum(signal, other).ravel()
    good = (~failed & found.ravel().astype(bool) & np.isfinite(residual)
            & np.isfinite(minimum) & (minimum > 0.))
    reliability = np.zeros(len(a))
    reliability[good] = minimum[good]/(minimum[good]+.002)/(1.+residual[good]**2)
    return b[:, 0].astype(float), reliability


def _patch(image, centers, offsets):
    grid = (centers[:, None]+offsets).astype(np.float32)
    values = cv2.remap(image, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    values = values.astype(float)
    return values - values.mean(1, keepdims=True)


def _correlation(reference, current):
    divisor = np.sqrt(((reference**2).mean(1)+16.)*((current**2).mean(1)+16.))
    return np.clip((reference*current).mean(1)/divisor, 0., 1.)


def track(images, prior, pixels_per_mm):
    """Return image positions and confidence for each material point."""
    if (len(images) == 0 or prior.ndim != 3 or len(prior) != len(images)
            or not prior.shape[1] or prior.shape[2] != 2 or not np.isfinite(prior).all()
            or not 0 < pixels_per_mm < np.inf):
        raise ValueError("Invalid predicted lip track")
    base = detail(images[0])
    old = base
    positions = np.empty(prior.shape, float)
    weights = np.empty(prior.shape[:2], float)
    original = previous = prior[0]
    radius = 2.7*pixels_per_mm
    window = max(3, 2*int(radius)+1)
    steps = np.linspace(-radius*.85, radius*.85, 9)
    offsets = np.stack(np.meshgrid(steps, steps), 2).reshape(-1, 2)
    reference = _patch(base, original, offsets)
    h, w = base.shape

    def visible(points):
        return ((points >= radius) & (points < [w-radius, h-radius])).all(1)

    initial = visible(original)
    for i, image in enumerate(images):
        now = detail(image) if i else base
        if now.shape != base.shape:
            raise ValueError("Motion crop changed within one recording")
        predicted = prior[i]
        change = predicted-prior[max(0, i-1)]
        step, step_weight = _track(old, now, previous, previous+change, window)
        direct, strength = _track(base, now, original, predicted, window)
        score = _correlation(reference, _patch(now, direct, offsets))
        reliability = strength*score**2*initial*visible(direct)
        difference = np.linalg.norm(step-direct, axis=1)
        positions[i] = direct
        weights[i] = reliability / (1. + (difference/2.5)**2)
        # Re-seed near the registered prediction on the next exposure.
        mix = reliability / np.maximum(1., step_weight+reliability)
        previous = step + (direct-step)*mix[:, None]
        offset = previous-predicted
        previous = predicted + offset/np.maximum(1., np.linalg.norm(offset, axis=1)/10.)[:, None]
        old = now
    return positions, weights


def displacements(images, fixed, proposed, pixels_per_mm, rest):
    """Measure relative to the neutral material in the *current* skull pose."""
    positions, weight = track(images, proposed, pixels_per_mm[0])
    delta = (positions-fixed)/pixels_per_mm[:, None, None]
    delta -= np.median(delta[rest], axis=0)
    return delta, weight
