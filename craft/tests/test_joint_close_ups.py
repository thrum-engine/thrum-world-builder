"""Picture and page beside each other, area by area (close_ups.py): what the sheets are made of, on made-up pictures. No browser."""

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import close_ups


class Whole(unittest.TestCase):
    def test_single_pixels_that_are_nowhere_are_filled_and_what_lies_off_the_skin_stays_empty(self):
        y, x = np.mgrid[:40, :60]
        at = np.dstack([x / 60, y / 40]).astype(np.float64)
        at[10, 10] = at[20, 5:9] = np.nan
        at[:, 40:] = np.nan  # beside the face
        got = close_ups.whole(at)
        self.assertFalse(np.isnan(got[10, 10]).any())
        self.assertFalse(np.isnan(got[20, 5:9]).any())
        self.assertLess(np.abs(got[10, 10] - [10 / 60, 10 / 40]).max(), 0.03)
        self.assertTrue(np.isnan(got[:, 50:]).all())
        np.testing.assert_array_equal(got[30, :40], at[30, :40])


if __name__ == "__main__":
    unittest.main()
