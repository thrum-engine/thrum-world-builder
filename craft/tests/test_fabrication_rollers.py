import unittest

import numpy as np

from thrum_pipeline.asset.fabrication.rollers import trace_wheel


class Rollers(unittest.TestCase):
    def setUp(self):
        self.z = np.linspace(-1.6, 1.6, 641)
        self.y = np.linspace(0.0, 2.2, 441)
        self.x, self.up = np.meshgrid(self.z, self.y)

    def tyre(self, x, r, solid):
        u, v = self.x - x, self.up - r
        h = np.hypot(u, v)
        openings = (
            (h < 0.67 * r) & (h > 0.17 * r) & (abs(np.sin(np.arctan2(v, u) * 7)) > 0.23)
        )
        tyre = (h <= r) & (solid | ~openings)
        return np.where(tyre, 0.771, np.nan)

    def fit(self, a, window=(-1.5, -0.1)):
        return trace_wheel(
            self.z, self.y, a, window=window, outside=0.52, radii=(0.13, 0.53)
        )

    def test_the_contact_radius_is_independent_of_spokes(self):
        for solid in (True, False):
            m = self.tyre(-0.92, 0.403, solid)
            fit = self.fit(m)
            self.assertAlmostEqual(fit.centre, -0.92, delta=0.003)
            self.assertAlmostEqual(fit.radius, 0.403, delta=0.003)
            self.assertAlmostEqual(fit.height, 0.403, delta=0.003)
            self.assertGreater(fit.samples, 60)
            self.assertLess(fit.median_error, 0.003)

    def test_an_outer_bumper_cannot_supply_a_wheel_radius(self):
        a = self.tyre(-0.785, 0.224, True)
        a[(abs(self.x) < 1.17) & (self.up > 0.19)] = 0.866
        fit = self.fit(a)
        self.assertAlmostEqual(fit.radius, 0.224, delta=0.018)
        self.assertAlmostEqual(fit.centre, -0.785, delta=0.003)

    def test_separate_the_two_axles_of_a_tandem(self):
        a = np.fmax(self.tyre(0.48, 0.27, False), self.tyre(1.072, 0.284, False))
        for window, x, r in [((0.18, 0.76), 0.48, 0.27), ((0.78, 1.43), 1.072, 0.284)]:
            fit = self.fit(a, window)
            self.assertAlmostEqual(fit.centre, x, delta=0.004)
            self.assertAlmostEqual(fit.radius, r, delta=0.005)

    def test_no_contact_is_not_a_zero_radius(self):
        a = np.zeros_like(self.x)
        for selection in [a, a[1:, :], np.full_like(a, np.nan)]:
            with self.assertRaises(ValueError):
                self.fit(selection)
        with self.assertRaises(ValueError):
            self.fit(a, (1.0, -0.1))
        with self.assertRaises(ValueError):
            trace_wheel(
                self.z[::-1], self.y, a, window=(-1, 0), outside=0.0, radii=(0.2, 0.3)
            )
