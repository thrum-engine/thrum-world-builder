"""Motion of the lip to skin colour transition in a calibrated recording.

Use the master only to identify material on the fitted face. Locate the
same edge in the original exposures so compression, release and a moving
corner can be independent of the inner contour and the jaw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import csr_matrix

from ..mouth_registration import smooth, trace
from .aperture import BORDER, COUNT


@dataclass
class ColourTracks:
    binding: csr_matrix
    weight: np.ndarray
    down: np.ndarray
    rays: np.ndarray | None = None


def signal(bgr):
    """Cues for a red lip even where a shadow crosses the upper border."""
    b, g, r = np.moveaxis(np.asarray(bgr, float), 2, 0)
    # Opponent colour and red-to-green ratio respond differently to
    # a shadow. A luminance edge alone is never sufficient.
    return .35*np.log((r+5.)/(g+5.)) + (.50*(r-g) + .35*(r-2.*g+b))/255.


def locate(image, point, direction, px):
    """Subpixel position and strength of the outside colour transition."""
    # Pick a vertical peak near the semantic prior. The blur averages
    # several columns to avoid following an individual line or highlight.
    sigma = px*np.array([.78, .68])
    field = gaussian_filter(signal(image), sigma, order=(1, 0)) * px
    off = np.linspace(-4.5, 4.5, 91)
    y = point[:, 1, None] + px*off
    x = np.broadcast_to(point[:, 0, None], y.shape)
    # Linear interpolation puts each peak on an integer pixel. The
    # smooth derivative must be evaluated continuously before finding
    # its maximum, especially when a lip drifts slowly through a pixel.
    slope = direction[:, None]*map_coordinates(field, [y, x], order=3, mode="nearest")
    # The semantic mask chooses a lobe, never a point on its slope.
    # Refine the chosen maximum on the unweighted colour derivative.
    peaks = (slope[:, 1:-1] >= slope[:, :-2]) & (slope[:, 1:-1] > slope[:, 2:])
    score = np.where(peaks, np.maximum(0., slope[:, 1:-1]), 0.)/(1.+(off[1:-1]/3.)**2)
    where = np.argmax(score, axis=1) + 1
    row = np.arange(len(score))
    a, peak, c = (slope[row, where+i] for i in (-1, 0, 1))
    fraction = .5*(c-a)/np.maximum(2.*peak-a-c, 1.e-9)
    level = off[where] + np.clip(fraction, -.5, .5)*(off[1]-off[0])
    visible = ((point > 3.*px) & (point < np.array(image.shape[1::-1])-3.*px)).all(1)
    # A spline may ring slightly past a boundary of the opposite
    # polarity. The measured samples must corroborate its direction.
    native = map_coordinates(field, [point[:, 1]+px*level, point[:, 0]], order=1, mode="nearest")
    ok = visible & (score[row, where-1] > 0.) & (direction*native > 0.)
    return point[:, 1]+px*level, peak*ok


def material(data, position, patch, projection):
    """Barycentric anchors on the visible outer edge of each lip."""
    uv = np.broadcast_to(data["want"], (2, COUNT, 2)).copy()
    uv[:, :, 1] += np.array([[-1.], [1.]])*data["red"]
    ray, triangle, weights = trace(data, projection, position, uv.reshape(-1, 2), binding=True)
    indices = patch.local[triangle]
    good = (indices >= 0).all(1) & (weights.min(1) >= -1.e-6)
    ray, indices, weights = ray[good], indices[good], weights[good]
    rows = np.arange(len(ray)).repeat(3)
    anchors = csr_matrix((weights.ravel(), (rows, indices.ravel())), (len(ray), len(patch.p)))
    return anchors, ray


def measure(data, position, patch, poses, prior, images, offset, pixels, samples, rest):
    from .lip_capture import project

    anchors, ray = material(data, position, patch, poses[0, 0])
    if not len(ray):
        return None
    lip = ray // COUNT
    origin = anchors @ patch.p
    sign = 1.-2.*lip
    field = (anchors @ prior.transpose(1, 0, 2).reshape(len(patch.p), -1))
    field = field.reshape(len(ray), len(prior), 3).transpose(1, 0, 2)
    at = origin + patch.center
    neutral = project(poses[:, 0], np.broadcast_to(at, field.shape)) - offset
    projected = project(poses[:, 0], at + field) - offset
    height = np.zeros(projected.shape[:2])
    strength = np.zeros_like(height)
    grid = np.arange(1., BORDER+1.)
    for i, (frame, row, scale) in enumerate(zip(images, samples, pixels, strict=True)):
        predicted = projected[i].copy()
        if row[83] > 0.:
            x = (origin+field[i]) @ row[76:79] - row[105] - row[102]
            x *= (BORDER+1.)/(row[103]-row[102])
            edge = row[-2*BORDER:].reshape(2, BORDER)
            dy = np.where(lip == 0, np.interp(x, grid, edge[0]), np.interp(x, grid, edge[1]))
            predicted[:, 1] = neutral[i, :, 1]+scale*dy
        y, strength[i] = locate(frame, predicted, sign, scale)
        height[i] = (y-neutral[i, :, 1])/scale
    height -= np.median(height[rest], axis=0)
    response = np.median(strength[rest], axis=0)
    weight = smooth(.012, .06, response)*smooth(.012, .06, strength)
    weight *= smooth(0., 3., np.minimum(ray % COUNT, COUNT-1-ray % COUNT))
    # Pool nearby samples in the material chart, preserving the true
    # phase of a press or a vowel onset. Keep the two rolls separate.
    def along(q):
        table = np.zeros((len(q), 2*COUNT))
        table[:, ray] = q
        return gaussian_filter1d(table.reshape(-1, COUNT), .82, axis=1,
                                 mode="nearest").reshape(table.shape)[:, ray]

    total = along(weight)
    observed = along(weight*height)/np.maximum(total, 1.e-8)
    weight /= 1.+((height-observed)/.85)**2
    return ColourTracks(anchors, weight, observed, ray)
