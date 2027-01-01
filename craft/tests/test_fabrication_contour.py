import unittest

import numpy as np

from thrum_pipeline.asset.fabrication.contour import section_xz


class ContourTests(unittest.TestCase):
    def test_interior_and_material(self):
        points = [[0, 0, 0], [4, 2, 1], [0, 2, 3], [-1, 0, 1]]
        cut, ids = section_xz(points, [[0, 3, 3], [0, 1, 2], [0, 2, 3]], 1)
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(cut, [[[2, 0.5], [0, 1.5]], [[0, 1.5], [-0.5, 2]]])
        self.assertEqual(cut.dtype, np.float32)

    def test_floor_contact_does_not_make_a_wall(self):
        v = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 0]]
        f = [[0, 2, 1], [0, 3, 4], [0, 1, 4], [3, 4, 0]]
        cut, ids = section_xz(v, f, 0.0)
        np.testing.assert_array_equal(ids, [2])
        self.assertEqual(cut.shape, (1, 2, 2))
        for y in (1.0, -1.0, 9.0):
            self.assertEqual(section_xz(v, f, y)[0].shape, (0, 2, 2))

    def test_rejects_bad_indices_and_heights(self):
        v = [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
        for f, y in (
            ([[0, 1, -1]], 1.0),
            ([[0, 1, 6]], 1.0),
            ([[0, 1, 2]], float("nan")),
        ):
            self.assertRaises(ValueError, section_xz, v, f, y)
