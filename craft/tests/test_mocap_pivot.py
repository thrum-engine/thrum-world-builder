"""An untracked foot can still be carrying weight during a pivot on the spot."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mocap.feet import rolling_support


class RollingSupportTests(unittest.TestCase):
    def setUp(self):
        self.on = np.zeros((24, 6), bool)
        self.on[:3, 3] = self.on[-3:, 4] = True
        self.height = np.full(self.on.shape, 0.045)
        self.speed = np.zeros((*self.on.shape, 3))

    def test_pivot_rolls_from_heel_to_ball_without_pinching_the_swing_foot(self):
        self.height[:12, 3] = self.height[12:, 4] = 0.002
        self.height[:, 0] = 0.0  # grazing the floor while moving
        self.speed[:, 0, 0] = 0.55
        before = self.on.copy()
        p = rolling_support(self.on, self.height, self.speed, 24.0)
        np.testing.assert_array_equal(self.on, before)
        self.assertTrue(p[:12, 3].all() and p[12:, 4].all())
        self.assertEqual(p.sum(), 24)

    def test_keeps_measured_support_and_short_flight(self):
        self.on[:, 0] = True
        self.on[6:8, 0] = False
        p = rolling_support(self.on, 0 * self.height, self.speed, 30)
        np.testing.assert_array_equal(p, self.on)

    def test_no_contact_added_above_the_floor_or_beyond_the_film(self):
        for on, h in ((self.on, self.height), (self.on[:10], 0 * self.height[:10]), (self.on[6:], 0 * self.height[6:])):
            np.testing.assert_array_equal(rolling_support(on, h, self.speed[:len(on)], 24), on)

    def test_swinging_arm_or_no_feet_cannot_give_contact(self):
        lost = self.height.copy()
        lost[7] = np.nan
        np.testing.assert_array_equal(rolling_support(self.on, lost, self.speed, 24), self.on)
        empty = np.zeros_like(self.on)
        np.testing.assert_array_equal(rolling_support(empty, self.height * 0, self.speed, 24), empty)
