"""How far the lids stand open, read from two pictures the same way."""

from __future__ import annotations

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import lids_open as L


def face(up: float, low: float, size: float = 90.0) -> np.ndarray:
    """The points of a face whose irises are `size` pixels wide, its lids so many mm above the middle of them."""
    p = np.zeros((478, 3))
    for (middle, sides, upper, lower), x in zip(L.EYES, (800.0, 1400.0)):
        p[middle, :2] = x, 1000
        p[sides[0], :2], p[sides[1], :2] = (x - size / 2, 1000), (x + size / 2, 1000)
        for ids, mm in ((upper, up), (lower, low)):
            p[list(ids), :2] = np.c_[x + np.array([-9.0, 0.0, 9.0]), np.full(3, 1000 - mm * size / L.IRIS)]
    return p


class LidsOpen(unittest.TestCase):
    def test_reads_millimetres_whatever_the_size_of_the_picture(self) -> None:
        for size in (60.0, 90.0, 210.0):
            np.testing.assert_allclose(L.heights(face(3.6, -5.4, size)), (3.6, -5.4), atol=1e-6)

    def test_says_what_each_lid_has_to_be_moved_by(self) -> None:
        now, off = L.short(face(3.9, -5.5), face(3.6, -5.2, 130.0))
        self.assertEqual(now, {"upper": 0.3, "lower": -0.3})
        self.assertAlmostEqual(off, 0.3)

    def test_goes_on_from_what_was_moved_before_and_never_far(self) -> None:
        now, off = L.short(face(3.9, -5.5), face(3.85, -5.45), {"upper": 0.3, "lower": -0.3})
        self.assertEqual(now, {"upper": 0.35, "lower": -0.35})
        self.assertLess(off, L.ENOUGH)
        self.assertEqual(L.short(face(9.0, -5.5), face(3.0, -5.5))[0]["upper"], L.MOST)


if __name__ == "__main__":
    unittest.main()
