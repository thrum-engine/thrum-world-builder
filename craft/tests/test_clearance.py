"""Surface probes respect positions and maximum reach."""

import unittest

import numpy as np
from thrum_pipeline.asset.fabrication.clearance import Clearance


class TestClearance(unittest.TestCase):
    def test_ray_both_ways(self):
        c = Clearance([[0, 2, 0], [1, 2, 0], [0, 2, 1]], [[0, 1, 2]])
        np.testing.assert_allclose(
            c.distances([[0.2, 0, 0.2], [0, 3, 1], [9, 0, 9]]), [2, np.inf, np.inf]
        )
        np.testing.assert_allclose(c.distances([[0.2, 3, 0.2]], [0, -3, 0]), [1])
        self.assertTrue(np.isinf(c.distances([[0.2, 0, 0.2]], reach=0.5)[0]))
        with self.assertRaises(ValueError):
            c.distances([[1, 2, 3]], [0, 0, 0])

    def test_indices(self):
        with self.assertRaises(ValueError):
            Clearance([[0, 0, 0]], [[0, 1, 2]])
