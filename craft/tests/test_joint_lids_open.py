"""How far the lids stand open, read from two pictures the same way."""

from __future__ import annotations

import unittest
from unittest import mock

import cv2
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


PER_MM, MIDDLE = 12.0, np.array([180.0, 150.0])


def line(mm: float, upper: bool) -> np.ndarray:
    """The edge of a lid `mm` above the middle of the iris, from corner to corner."""
    x = np.arange(-120.0, 121.0, 2.0)
    return np.c_[MIDDLE[0] + x, MIDDLE[1] - mm * PER_MM * (1 - (x / 150) ** 2)][:: 1 if upper else -1]


def painted(up: float, low: float) -> np.ndarray:
    im = np.full((300, 360, 3), (222, 176, 158), np.uint8)
    opening = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(opening, [np.r_[line(up, True), line(low, False)].round().astype(np.int32)], 1)
    ball = np.full(im.shape, (226, 226, 228), np.uint8)
    cv2.circle(ball, tuple(MIDDLE.astype(int)), int(L.IRIS / 2 * PER_MM), (96, 140, 92), -1)
    im[opening > 0] = ball[opening > 0]
    return cv2.GaussianBlur(im, (0, 0), 1.0)


class LidsOpen(unittest.TestCase):
    def test_reads_lids_at_their_own_edge(self) -> None:
        """One lid stands 0.5 mm higher in the picture than it was built, the other 0.4 mm lower; on the page both stand where they were built."""
        built = {"upper": line(3.4, True), "lower": line(-5.2, False), "iris": np.r_[MIDDLE, L.IRIS / 2 * PER_MM], "per_mm": PER_MM, "nose": 1}
        with mock.patch.object(L, "lines", return_value=built):
            photo, page = L.at_the_edge(painted(3.9, -5.6), painted(3.4, -5.2), [None], {})
        np.testing.assert_allclose(np.subtract(photo, page), (0.5, -0.4), atol=0.12)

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
