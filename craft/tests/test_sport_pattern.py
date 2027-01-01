"""An offset can take neighbours through one another before a trouser pattern is cut."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.clothing.sport import untangle
from thrum_pipeline.sculpt.joint.clothing.under import flat, folds


def swatch():
    i, j = np.mgrid[-5:6, -5:6]
    points = 0.01 * np.c_[i.ravel(), j.ravel(), np.zeros(i.size)]
    a = np.arange(i.size).reshape(i.shape)[:-1, :-1].ravel()
    return points, a[:, None] + [0, 11, 12, 1], np.ones(i.size)


def least_area(x, q):
    a, b, c, d = x[q].transpose(1, 0, 2)
    return min(np.cross(b - a, c - a)[:, 2].min(), np.cross(c - a, d - a)[:, 2].min())


class SportPatternTests(unittest.TestCase):
    def test_smooth_material_is_unchanged(self):
        x, q, worn = swatch()
        x[:, 2] = 8 * (x[:, 0]**2 - x[:, 1]**2)
        np.testing.assert_array_equal(x, untangle(x, q, worn))

    def test_shifted_neighbour_cannot_reverse_a_seam(self):
        x, q, worn = swatch()
        old = x.copy()
        bad = len(x) // 2
        old[bad, 0] += .017
        self.assertLess(least_area(old, q), 0)
        rot = Rotation.from_rotvec([1.7, -.3, 1.2])
        for scale in (.01, 1, 10):
            source = rot.apply(old * scale) + [2, -1, 0]
            kept = source.copy()
            repaired = untangle(source, q, worn)
            got = rot.inv().apply(repaired - [2, -1, 0]) / scale
            self.assertGreater(least_area(got, q), 0)
            np.testing.assert_array_equal(kept, source)
            np.testing.assert_allclose(got[:, 2], x[:, 2], atol=1e-10)
            held = np.max(abs(x), axis=1) > .035
            np.testing.assert_array_equal(repaired[held], kept[held])
            np.testing.assert_array_equal(untangle(repaired, q, worn), repaired)

    def test_nothing_outside_the_cloth_changes(self):
        x, q, worn = swatch()
        x[len(x)//2, 0] += .017
        worn[abs(x[:, 0]) < .02] = -1
        np.testing.assert_array_equal(untangle(x, q, worn), x)

    def test_deep_saddle_cut_does_not_close_or_overlap(self):
        # A radial cut with a five degree opening. The surface has
        # more angle around its centre than fits on a flat table.
        angle = np.deg2rad(np.linspace(0, 355, 21))
        rim = np.c_[np.cos(angle), np.sin(angle), 0.3 * np.cos(2 * angle)]
        x = np.vstack(([0., 0., 0.], rim))
        t = np.c_[np.zeros(20, int), np.arange(1, 21), np.arange(2, 22)]
        edge = np.arange(len(x))

        def lengths(vertices):
            tri = vertices[t]
            return np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)

        for scale in (.025, .4):
            cut = flat(scale * x, t, edge)
            self.assertEqual(len(folds(cut, t, edge)), 0)
            a, b = cut[1] - cut[0], cut[-1] - cut[0]
            self.assertLess(a[0] * b[1] - a[1] * b[0], 0)
            np.testing.assert_allclose(lengths(cut) / scale, lengths(x), rtol=.05)

    def test_outline_can_cross_without_flipped_faces(self):
        q = np.array([[0., 0.], [1., 1.], [0., 1.], [1., 0.]])
        t = np.array([[0, 1, 2]])
        self.assertEqual(set(folds(q, t, np.arange(4))), {0, 1, 2, 3})
        self.assertEqual(len(folds(q, t, np.arange(3))), 0)
        self.assertEqual(set(folds(q, t[:, ::-1], np.arange(3))), {0, 1, 2})
