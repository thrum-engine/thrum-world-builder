"""Distance and frame behaviour on straight, steep and periodic curves."""

import unittest

import numpy as np

from thrum_pipeline.asset.fabrication.path import Path3


class TestPath3(unittest.TestCase):
    def test_open_ends_and_offset(self):
        a = Path3([(0, 2, 1), (0, 2, 0), (0, 2, -15)])
        self.assertAlmostEqual(a.length, 16)
        np.testing.assert_allclose(a.offset(2, 1.5, 3), [1.5, 5, -1])
        np.testing.assert_allclose(a.at([-100, 17]), [[0, 2, 1], [0, 2, -15]])
        np.testing.assert_allclose(a.frame(8), np.eye(3))

    def test_closed_on_uneven_grade(self):
        p = np.array(
            [(0, 3, 0), (0, 2, -18), (10, 1, -27), (57, 0, -12), (55, 0, 9), (3, 3, 5)]
        )
        a = Path3(p, closed=True)
        np.testing.assert_allclose(a.at(a.stations[:-1]), p, atol=1.0e-7)
        np.testing.assert_allclose(a.direction(-0.01), a.direction(a.length - 0.01))
        np.testing.assert_allclose(
            a.frame(0.1) @ a.frame(0.1).T, np.eye(3), atol=1.0e-6
        )
        np.testing.assert_allclose(a.at(a.length), a.at(0))
        v = np.linalg.norm(np.diff(a.at(np.arange(0, a.length, 0.1)), axis=0), axis=-1)
        np.testing.assert_allclose(v, 0.1, atol=0.00025)

    def test_vertical_is_sampleable(self):
        a = Path3([(0, 4, 0), (0, 8, 0)])
        np.testing.assert_allclose(a.direction(2), [0, 1, 0])
        with self.assertRaises(ValueError):
            a.frame(2)

    def test_bad_knots(self):
        for bad in [
            [],
            [[0, 0, 0]] * 3,
            [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
            [[1, 2, 3], [2, 2, np.nan], [0, 0, 0]],
        ]:
            with self.assertRaises(ValueError):
                Path3(bad, closed=True)
        with self.assertRaises(ValueError):
            Path3([(0, 0, 0), (0, 0, 1)]).at(np.nan)
