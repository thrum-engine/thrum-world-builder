import unittest

import numpy as np
from thrum_pipeline.asset.fabrication.crossings import crossings


class CrossingTests(unittest.TestCase):
    def test_endpoints_are_on_the_intersection_not_the_centroid(self):
        desk = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        cutter = np.array([[0.25, -1.0, 0.08], [0.25, 1.0, 0.08], [0.25, 0.0, 1.02]])
        for size in (1e-6, 0.01, 1.0, 1000.0):
            for a, b in [(desk, cutter), (cutter, desk[::-1])]:
                rows, p = crossings(
                    np.array([a, a]) * size, np.array([b + 2, b]) * size
                )
                np.testing.assert_array_equal(rows, [1, 1])
                np.testing.assert_allclose(
                    p[np.argsort(p[:, 2])] / size,
                    [[0.25, 0.0, 0.08], [0.25, 0.0, 0.75]],
                    atol=1e-9,
                )

    def test_parallel_and_empty_report_no_witnesses(self):
        a = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        for batch in (a, a[:0], a * 0):
            indices, points = crossings(batch, batch)
            self.assertEqual(indices.size, 0)
            self.assertEqual(points.shape, (0, 3))
        with self.assertRaises(ValueError):
            crossings(a, a[0])
