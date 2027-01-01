"""Measure rotation of a visible facial profile without tracking the hair or jaw.

The calibrated first frame supplies the outline at the nose and forehead.
Use the body detector only to find the search window. Allow both translations
and apparent size to vary, so depth and the inferred position of an invisible
ear cannot by themselves turn the head.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares


STEP = .35  # scan spacing in pixels, for subpixel localisation of the contour


def strip(image, centre, mirror, angle, width):
    """Exterior-to-interior scan lines, in approximately the starting orientation."""
    c, s = np.cos(angle), np.sin(angle)
    y = np.arange(-1.75*width, 1.42*width, STEP, dtype='f')
    x = np.arange(-1.60*width, .92*width, STEP, dtype='f')
    xx, yy = np.meshgrid(x, y)
    u = centre[0] - .5 + mirror*(xx*c + yy*s)
    v = centre[1] - .5 - xx*s + yy*c
    band = cv2.remap(image, u.astype('f'), v.astype('f'), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    outside = x < -width
    back = np.median(band[:, outside], axis=(0, 1))
    diff = np.linalg.norm(band-back, axis=2)
    contrast = np.median(diff[:, x > .3*width])
    noise = np.median(diff[:, outside])
    if not contrast > max(1., 6*noise):
        return y[:0], x[:0]
    # Centre of the colour transition. No assumed background or skin colour.
    cross = np.argmax(diff > max(.25*contrast, 4*noise), axis=1)
    grad = np.maximum(0., np.gradient(diff, axis=1))
    weight = grad * (abs(x[None, :] - x[cross, None]) <= 1.7)
    amp = weight.sum(1)
    reach = (weight @ x)/np.maximum(amp, .001)
    ok = (amp > .20*contrast) & (x[cross] > -width) & (x[cross] < width*.82)
    return y[ok], reach[ok]


def estimate(model, obs, width):
    """Fit the upper outline only, including the tip but excluding the lips."""
    v, u = model
    keep = (v >= -.82*width) & (v <= .16*width)
    v, u = v[keep], u[keep]
    y, x = obs
    if len(v)*STEP < .7*width or len(y)*STEP < width:
        return None

    def residual(p):
        a, b, theta, k = p
        c, s = k*np.cos(theta), k*np.sin(theta)
        return a+c*u+s*v-np.interp(b-s*u+c*v, y, x)

    def run(off):
        a = np.median(np.interp(v+off, y, x)-u)
        return least_squares(residual, [a, off, 0., 1.], loss='soft_l1', f_scale=.6,
                             bounds=([-width*2, -width, -.55, .8], [width*2, width, .55, 1.2]),
                             max_nfev=24)

    low = (y > -.5*width) & (y < .56*width)
    seeds = [0.]
    if low.any():
        b0 = y[low][np.argmin(x[low])] - v[np.argmin(u)]
        if 1.5 < abs(b0) < width:
            seeds.append(b0)
    fit = min((run(a) for a in seeds), key=lambda q:q.cost)
    a, b, delta, k = fit.x
    rms = np.sqrt(np.mean(fit.fun**2))
    if (np.max(abs(fit.active_mask)) or rms > 1. or abs(a) > .5*width or abs(b) > .5*width
            or np.linalg.cond(fit.jac) >= 1./np.sqrt(np.finfo(np.float32).eps)):
        return None
    # Subpixel samples are correlated. Count at most one independent
    # observation per image pixel, with half a pixel of localisation error.
    cov = np.linalg.pinv(fit.jac.T @ fit.jac, hermitian=True)
    se = np.sqrt(max(0., cov[2, 2])/STEP)*max(.5, rms)
    if not 0 < se < .12:
        return None
    return delta, se


def measure(frames, index, points, valid):
    """Image rotation in radians since the slate and its error. Infinity means unseen."""
    change = np.zeros(len(points))
    sigma = np.full(len(points), np.inf)
    nose = points[:, 0]
    ear = points[:, 1:].mean(1)
    width = np.linalg.norm(ear[0]-nose[0])
    mirror = np.sign(ear[0, 0]-nose[0, 0])
    if (not valid[0] or not np.isfinite(width) or not mirror or width < 10
            or width > min(frames[0].shape[:2])/3):
        return change, sigma
    model = strip(frames[index[0]], nose[0], mirror, 0., width)
    if not len(model[0]):
        return change, sigma
    angle = np.arctan2(nose[:, 1]-ear[:, 1], mirror*(ear[:, 0]-nose[:, 0]))
    for t in np.flatnonzero(valid & np.isfinite(points).all((1, 2))):
        theta = angle[t]-angle[0]
        if abs(theta) >= np.pi/2:
            continue
        frame = strip(frames[index[t]], nose[t], mirror, theta, width)
        value = estimate(model, frame, width)
        if value is not None:
            correction, sigma[t] = value
            change[t] = -mirror*(theta + correction)
    # The slate is the shared reference for every subsequent exposure.
    sigma = np.hypot(sigma, sigma[0])
    return change, sigma

