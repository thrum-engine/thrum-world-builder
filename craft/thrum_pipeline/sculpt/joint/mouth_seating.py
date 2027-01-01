"""Fit one rigid dental cast to the upper cutting edge visible during speech.

Distances here are millimetres. Each row describes the camera's right and
down directions in the fitted skull. The lips report their position relative
to the centre of contact at rest, so a moving upper lip does not move the
maxilla. Keep the two dental arches together and rebuild the bite, tongue,
palate and lining in that coordinate system.
"""

from __future__ import annotations

import numpy as np


def edge(points, faces, right, down, centre, *, half_width=3.0, columns=39):
    """Median lower envelope of the central upper pair in the measured strip.

    Evaluate the exact projected edges. Diastemas and views without visible
    incisors leave missing rays, never invented crowns at those locations.
    """
    x, y = points @ right, points @ down
    u, v = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    # A boundary edge may have no opposite face in the enamel subset.
    reverse = x[v] < x[u]
    u, v = np.where(reverse, v, u), np.where(reverse, u, v)
    dx = x[v] - x[u]
    good = (dx > 1.0e-7) & (x[v] > centre - half_width) & (x[u] < centre + half_width)
    u, v = u[good], v[good]
    samples = np.linspace(centre - half_width, centre + half_width, columns)
    row, i = np.where((samples[:, None] >= x[u]) & (samples[:, None] < x[v]))
    a, b = u[i], v[i]
    ys = y[a] + (y[b] - y[a]) * (samples[row] - x[a]) / (x[b] - x[a])
    ends = np.full(len(samples), -np.inf)
    np.maximum.at(ends, row, ys)
    keep = np.isfinite(ends)
    return float(np.median(ends[keep])) if np.count_nonzero(keep) > 0.6 * columns else np.nan


def fit(rows, points, faces, origin, log=print):
    """Estimate vertical shift, giving one vote to each independent film.

    d[4] measures upper exposure from the visible upper edge. d[106]
    is the aperture centre. d[26] is its height on the central ray.
    Require all three and the upper-to-lower tooth gap to be observed.
    """
    shifts = []
    for track in rows:
        d = np.asarray(track, float)
        if d.ndim != 2 or d.shape[1] != 160:
            continue
        keep = (d[:, 104] > 0.999) & (d[:, 5] > 0.9) & (d[:, 9] > 0.9) & (d[:, 8] > 1.0) & (d[:, 2] < -0.5)
        height = d[:, 106] - 0.5 * d[:, 26] + d[:, 4]
        guesses = []
        for r, v in zip(d[keep], height[keep], strict=True):
            observed = edge(points - origin, faces, r[76:79], r[1:4], r[105])
            guesses.append((v - observed) / r[2])
        good = np.asarray(guesses)
        good = good[np.isfinite(good)]
        if len(good) < 3:
            continue
        middle = np.median(good)
        scatter = 1.4826 * np.median(np.abs(good - middle))
        log("Upper incisor height", len(good), "exposures, shift and MAD (mm)", np.round([middle, scatter], 3))
        shifts.append(middle)
    if not shifts:
        raise ValueError("No unobstructed upper central incisor measurements")
    if np.ptp(shifts) > 1.5 or np.max(np.abs(shifts)) > 4.0:
        raise ValueError(f"Unresolved maxilla placement {shifts}")
    return float(np.median(shifts))


def seat(crowns, anchor, rows, log=print):
    """Return one translation in dental coordinates. Never animate it."""
    from .mouth_teeth import Teeth

    t = Teeth(21, 13)
    p = t.points(crowns)
    f = t.quads[np.isin(t.number, [11, 21]) & ~t.under]
    return np.array([0.0, fit(rows, p, f, anchor, log), 0.0])
