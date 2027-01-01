"""What skin_sheets.py takes from which picture."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thrum_pipeline.sculpt.joint.skin_sheets import ENDS, before_the_end


class WhereAPictureEnds(unittest.TestCase):
    def setUp(self):
        self.on = np.zeros((1500, 1200), bool)
        self.on[200:, 300:900] = True  # a head with ground above it and beside it, cut off below
        self.mm = 0.2

    def test_nothing_is_taken_where_a_head_is_cut_off_and_all_of_it_well_inside(self):
        y = np.array([1499, 1499 - ENDS[0] / self.mm, 1499 - (ENDS[0] + ENDS[1] / 2) / self.mm, 1499 - (ENDS[0] + ENDS[1]) / self.mm, 700])
        got = before_the_end(np.column_stack([np.full(5, 600.0), y]), self.on, self.mm)
        np.testing.assert_allclose(got, [0, 0, 0.5, 1, 1], atol=1e-6)

    def test_empty_ground_beside_a_head_takes_nothing_away(self):
        top_and_sides = np.array([[600.0, 201.0], [301.0, 700.0], [899.0, 700.0]])
        np.testing.assert_allclose(before_the_end(top_and_sides, self.on, self.mm), 1)
        whole = np.zeros_like(self.on)
        whole[200:1400, 300:900] = True
        np.testing.assert_allclose(before_the_end(np.array([[600.0, 1399.0]]), whole, self.mm), 1)

    def test_it_goes_over_without_a_step(self):
        y = np.arange(900.0, 1500.0)
        got = before_the_end(np.column_stack([np.full(len(y), 600.0), y]), self.on, self.mm)
        self.assertLess(np.abs(np.diff(got)).max(), 2 * self.mm / ENDS[1])


if __name__ == "__main__":
    unittest.main()
