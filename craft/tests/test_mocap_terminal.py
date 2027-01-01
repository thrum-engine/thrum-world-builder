"""The leading and trailing edges of a recording can cut a pivot short."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.mocap.feet import landing_at_cut, rolling_support, terminal_support


class AtTheCut(unittest.TestCase):
    def test_pivot_and_new_landing_are_distinct_contacts(self):
        on = np.zeros((36, 6), bool)
        on[:12, 4] = True
        h = np.full((36, 6), .038)
        h[:26, 4] = .002
        h[26:, 0] = .001
        marks = np.zeros((36, 2, 2, 3))
        marks[..., 2] = .96
        marks[:26, 0, :, 0] = -.03 * np.arange(26, 0, -1)[:, None]
        for way in (slice(None), slice(None, None, -1)):
            end = landing_at_cut(on[way], h[way], marks[way], 24.)[way]
            np.testing.assert_array_equal(end[:26], on[:26])
            self.assertTrue(end[26:, 0].all())
            held = rolling_support(end, h, np.zeros((36, 6, 3)), 24.)
            self.assertTrue(held[:26, 4].all())
            self.assertFalse(held[26:, 4].any())
            self.assertFalse(held[:26, 0].any())
        for bad in (np.nan, .1):
            marks[-1, 0, 0, 2] = bad
            np.testing.assert_array_equal(landing_at_cut(on, h, marks, 24.), on)
        marks[..., 2] = .96
        marks[..., 0] = 0
        np.testing.assert_array_equal(landing_at_cut(on, h, marks, 24.), on)

    def setUp(self):
        self.on = np.zeros((24, 6), bool)
        self.on[:-6, 4] = True
        self.low = np.full((24, 6), .038)
        self.low[:, 0] = .002
        self.marks = np.zeros((24, 2, 2, 3))
        self.marks[..., 2] = .95
        self.marks[:, 1, :, 0] = np.arange(24)[:, None] * .012

    def solve(self, view=slice(None)):
        return terminal_support(self.on[view], self.low[view], self.marks[view], 24.)[view]

    def test_confirmed_plant_is_direction_independent_and_preserves_input(self):
        for view in (slice(None), slice(None, None, -1)):
            found = self.solve(view)
            self.assertTrue(found[-6:, 0].all())
            self.assertFalse(found[-6:, 1:].any())
            self.assertFalse(self.on[-6:].any())
            np.testing.assert_array_equal(found[:-6], self.on[:-6])

    def test_no_anchor_without_contact(self):
        self.on[:] = False
        self.assertFalse(self.solve().any())

    def test_do_not_extend_into_a_jump_or_a_moving_foot(self):
        for height in (.028, .009, np.nan):
            self.low[-6:, 0] = height
            np.testing.assert_array_equal(self.solve(), self.on)
        self.low[:, 0] = 0
        self.marks[:, 0, 1, 0] = np.arange(24) * .014
        np.testing.assert_array_equal(self.solve(), self.on)

    def test_occluded_toe_or_uncertain_heel(self):
        for index in (0, 1):
            self.marks[-1, 0, index, 2] = .4
            np.testing.assert_array_equal(self.solve(), self.on)
            self.marks[-1, 0, index, 2] = .95

    def test_short_internal_gaps_and_long_missing_tails_are_separate_problems(self):
        self.on[2:4] = False
        self.on[:-2, 4] = True
        self.on[2:4] = False
        np.testing.assert_array_equal(self.solve(), self.on)
        self.on[9:] = False
        np.testing.assert_array_equal(self.solve(), self.on)
