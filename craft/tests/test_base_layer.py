"""The leg openings follow the hip landmarks of the exported body."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.clothing.under import Uncut, leg_openings


class BaseLayer(unittest.TestCase):
    def setUp(self):
        self.hips = np.array([[-.1, .9, .0], [.1, .91, .001]])
        self.points = np.array([[x, y, .08] for x in np.linspace(-.2, .2, 41)
                                for y in np.linspace(.7, 1.1, 21)])
        self.arms = np.zeros(len(self.points))
        self.worn = np.full(len(self.points), -.09)

    def cut(self, offset=0., mirror=False):
        points, hips = self.points.copy(), self.hips.copy()
        for array in (points, hips):
            if mirror:
                array[:, 0] *= -1
            array[:, 0] += offset
        return leg_openings(points, self.worn, self.arms, hips, .77, 1.02)

    def test_reflection_and_translation_of_asymmetric_body(self):
        np.testing.assert_allclose(self.cut(), self.cut(1.02, True), atol=1e-14)
        np.testing.assert_allclose(self.cut(), self.cut(-.09), atol=1e-14)

    def test_increase_coverage_only_at_the_hip(self):
        self.worn[::15] = .04
        self.arms[::6] = 1.
        old = self.worn.copy()
        new = self.cut()
        self.assertTrue(np.all(new >= old))
        self.assertTrue(np.any((old < 0) & (new > 0)))
        self.assertTrue(np.all(new[self.points[:, 1] > 1.] <= np.maximum(0, old[self.points[:, 1] > 1.])))
        np.testing.assert_array_equal(new[::6], old[::6])
        np.testing.assert_array_equal(old, self.worn)

    def test_do_not_guess_a_badly_measured_opening(self):
        for bad in (.75, 1.05):
            self.hips[0, 1] = bad
            with self.assertRaises(Uncut):
                self.cut()
