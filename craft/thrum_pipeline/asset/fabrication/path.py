"""Distance sampling for tracks, camera paths, trails and guides."""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline, PchipInterpolator

from .assembly import unit
from .sweep import basis


class Path3:
    """An interpolating cubic spline, addressed in metres rather than knot indices.

    Supply each knot once, including at the seam of a loop. A table constructed
    once from the derivative maps physical arc length back to spline time.
    The frame keeps an unbanked horizon, so don't use it at a vertical tangent.
    """

    def __init__(self, points, *, closed=False, subdivisions=48):
        p = np.asarray(points, dtype=np.float64)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or len(p) < (3 if closed else 2)
            or not np.isfinite(p).all()
        ):
            raise ValueError(
                "use finite xyz knots, at least three for loops and two for open paths"
            )
        if not isinstance(subdivisions, int) or subdivisions < 4:
            raise ValueError("at least four subdivisions per interval are required")
        self.closed = bool(closed)
        if self.closed:
            p = np.vstack([p, p[0]])
        ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
        if np.any(ds <= 1e-8):
            raise ValueError(
                "consecutive knots must be distinct, including at the seam"
            )
        t = np.r_[0.0, ds.cumsum()]
        self._curve = CubicSpline(
            t, p, bc_type="periodic" if self.closed else "natural"
        )
        sub = np.linspace(0.0, 1.0, subdivisions, endpoint=False)
        clock = np.r_[(t[:-1, None] + ds[:, None] * sub).ravel(), t[-1]]
        speed = np.linalg.norm(self._curve(clock, 1), axis=1)
        length = cumulative_simpson(speed, x=clock, initial=0.0)
        if np.any(np.diff(length) <= 0.0) or np.any(speed < 1e-8):
            raise ValueError(
                "invalid or stationary interval, move the reversing knots apart"
            )
        self._inverse = PchipInterpolator(length, clock)
        self.stations = length[::subdivisions].copy()
        self.stations.setflags(write=False)
        self.length = float(length[-1])

    def _time(self, metres):
        s = np.asarray(metres, dtype=float)
        if not np.isfinite(s).all():
            raise ValueError("a station must be finite")
        station = (
            np.remainder(s, self.length)
            if self.closed
            else np.clip(s, 0.0, self.length)
        )
        return self._inverse(station)

    def at(self, metres):
        """One position or an array of positions. Clip at open ends, wrap on loops."""
        return self._curve(self._time(metres))

    def direction(self, metres):
        """The unit tangent pointing along increasing distance."""
        d = self._curve(self._time(metres), 1)
        if np.any(np.linalg.norm(d, axis=-1) < 1e-8):
            raise ValueError("no direction at a stationary point")
        return unit(d)

    def frame(self, metres):
        """The local right, up and back rows for Assembly.join, at one station."""
        return basis(self.direction(float(metres)))

    def offset(self, metres, right=0.0, up=0.0):
        """Place one point in a cross-section perpendicular to the path."""
        axes = self.frame(metres)
        return self.at(metres) + right * axes[0] + up * axes[1]
