"""Measure an exposed rolling surface from orthographic cross-sections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import binary_closing


@dataclass(frozen=True)
class WheelTrace:
    centre: float
    height: float
    radius: float
    samples: int
    median_error: float


def _runs(row):
    return np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)


def trace_wheel(z, y, side, *, window, outside, radii):
    """Fit the outer tyre arc above the lowest patch in a longitudinal window.

    Inputs are increasing longitudinal and vertical distances, plus a (Y, Z)
    array of half widths (e.g. Gauge.symmetrical_width). Choose `outside` to
    exclude the floorpan, `window` to isolate one axle, `radii` for the
    plausible radius interval. All parameters use the scan's length unit.
    Missing depths may be NaN. Only the two external boundaries are traced.
    Spokes, through holes and tread cuts do not constitute a tyre edge.

    A fit describes the visible tyre, including any distortion in the scan.
    Check it against another view before assigning a mechanical radius.
    """
    z, y, side = (np.asarray(v, dtype=float) for v in (z, y, side))
    if (
        z.ndim != 1
        or y.ndim != 1
        or min(z.size, y.size) < 4
        or side.shape != (y.size, z.size)
        or not all(np.isfinite(v).all() and (np.diff(v) > 0).all() for v in (z, y))
    ):
        raise ValueError(
            "use increasing coordinate axes and a matching (Y, Z) depth array"
        )
    lo, hi = radii
    front, back = window
    if not (
        np.isfinite([lo, hi, front, back, outside]).all()
        and 0 < lo < hi
        and front < back
        and outside >= 0
    ):
        raise ValueError("invalid radius range, longitudinal limits or depth threshold")
    dx, dy = np.median(np.diff(z)), np.median(np.diff(y))
    step = max(dx, dy)
    mask = (z >= front) & (z <= back) & np.isfinite(side) & (side > outside)
    # Small voids between individual tread blocks should not derail the
    # tracked boundary. A padded close preserves the tyre's ground line.
    r = max(1, int(round(0.124 * lo / step)))
    size = (2 * r + 1, 2 * r + 1)
    if r > min(mask.shape) // 4:
        raise ValueError("the grid must cover the wheel")
    mask = binary_closing(np.pad(mask, r), structure=np.ones(size, dtype=bool))[
        r:-r, r:-r
    ]
    base = np.flatnonzero(mask.any(axis=1))
    if not len(base):
        raise ValueError("no outer surface in the selected window")
    low = y[base[0]]
    # The bottom can be split by mould marks. Use its footprint over a
    # short vertical interval to seed both outlines and bridge the grooves.
    foot = mask[y <= low + max(3 * dy, 0.29 * lo)].any(axis=0)
    a, b = max(_runs(foot), key=lambda run: run[1] - run[0])
    x0 = (z[a] + z[b - 1]) * 0.5
    left, right = z[a], z[b - 1]
    reaches = []
    last = low
    for j in np.flatnonzero((y > low + max(3 * dy, 0.244 * lo)) & (y <= low + hi)):
        pieces = _runs(mask[j])
        if not len(pieces):
            continue
        # The tyre can split into two visible crescents above an open hub.
        # Follow each outer edge independently. Stop on a large change such
        # as reaching the running board or the return lip of a wheel well.
        starts = z[pieces[:, 0]] - 0.5 * dx
        ends = z[pieces[:, 1] - 1] + 0.5 * dx
        if not reaches:
            p, q = min(zip(starts, ends), key=lambda ab: abs(ab[0] + ab[1] - 2 * x0))
        else:
            p = starts[np.argmin(np.abs(starts - left))]
            q = ends[np.argmin(np.abs(ends - right))]
            reach = max(
                5 * step,
                (0.168 if y[j] - low < 0.77 * lo else 0.105) * (right - left),
                0.08 * np.sqrt((right - left) * lo),
            )
            if abs(p - left) > reach or abs(q - right) > reach:
                if y[j] - last > max(step * 5, 0.15 * (right - left)):
                    break
                continue
        if not p < x0 < q:
            continue
        if q - p > 2.19 * hi:
            break
        left, right = p, q
        last = y[j]
        reaches.append((p, q, y[j]))
    if len(reaches) < 5:
        raise ValueError("too little visible arc for a wheel measurement")
    left, right, levels = np.array(reaches).T
    # A Cauchy loss keeps a few torn tread blocks from dominating the fit.
    positions = np.r_[left, right]
    vertical = np.tile(levels - low, 2)
    radius = np.clip(np.max(right - left) * 0.5, lo, hi)
    guess = np.clip(np.median((left + right) * 0.5), front, back)

    def residual(params):
        return np.hypot(positions - params[0], vertical - params[1]) - params[2]

    tol = max(2 * step, 0.026 * radius)
    fitted = least_squares(
        residual,
        [guess, radius, radius],
        loss="cauchy",
        f_scale=tol,
        bounds=([front, lo * 0.75, lo], [back, hi * 1.25, hi]),
    )
    centre, height, r = fitted.x
    err = float(np.median(np.abs(residual(fitted.x))))
    if abs(height - r) > max(4 * step, 0.38 * r) or err > max(3 * step, 0.097 * r):
        raise ValueError("the visible contour does not describe a supported wheel")
    return WheelTrace(float(centre), float(low + height), float(r), len(positions), err)
