"""Surface contact at the height of the actual opposing tooth."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_occlusion as occlusion


class Occlusion(unittest.TestCase):
    def setUp(self):
        self.up = np.array([[0, 1, 2]])
        self.low = np.array([[3, 4, 5]])
        # One horizontal and one vertical sliver seen from overhead.
        # All six projected corners are outside the other triangle.
        self.p = np.array([[-2., 0., 0.], [2., 0., 0.], [0., 3., 1.],
                           [.2, .2, -2.], [.2, .2, 2.], [-.2, .2, -.8]])

    def test_intersecting_edges(self):
        f = occlusion.contacts(self.p, self.up, self.low)
        self.assertAlmostEqual(f.height.min(), -.2)
        self.assertAlmostEqual(f.gap.min(), -.2)
        self.assertTrue(np.all((f.a>1.e-8).sum(1)==2))
        self.assertTrue(np.all((f.b>1.e-8).sum(1)==2))

    def test_disjoint_but_same_grid_cell(self):
        p = self.p.copy()
        p[3:, 0] += 2.201
        self.assertIsNone(occlusion.contacts(p, self.up, self.low))
        q, cut = occlusion.wear(p, np.vstack([self.up, self.low]), np.array([False, True]))
        self.assertEqual(cut, 0.)
        np.testing.assert_array_equal(q, p)

    def test_tilted_surface_and_vertex(self):
        # The lower peak touches inside a sloping upper triangle.
        p = np.array([[-2., -.5, -2.], [2., .5, -2.], [0., 0., 2.],
                      [0., .1, 0.], [.4, -1., 0.], [0., -1., -.4]])
        for offset in (0., np.array([0., 1592., 30.])):
            f = occlusion.contacts(p+offset, self.up, self.low)
            j = f.gap.argmin()
            self.assertAlmostEqual(f.height[j], -.1)
            n = np.array([-.25, 1., 0.])/np.sqrt(1.+.25**2)
            np.testing.assert_allclose(f.normal[j], n)
            np.testing.assert_allclose(f.a[j], [.25, .25, .5])
            # Translating either surface must agree with the contact Jacobian.
            for axis, delta in enumerate(np.eye(3)*1.e-5):
                shifted = p.copy()
                shifted[3:] += delta
                touch = occlusion.contacts(shifted, self.up, self.low)
                self.assertAlmostEqual((touch.gap.min()-f.gap.min())/1.e-5, -n[axis], places=6)

    def test_wear_is_local_and_idempotent(self):
        p = np.vstack([self.p, np.array([[99., 10., 50.]])])
        tri = np.vstack([self.up, self.low])
        q, cut = occlusion.wear(p, tri, np.array([False, True]))
        self.assertAlmostEqual(cut, .11)
        np.testing.assert_array_equal(q[-1], p[-1])
        np.testing.assert_array_equal(q[:, ::2], p[:, ::2])
        result, again = occlusion.wear(q, tri, np.array([False, True]))
        np.testing.assert_array_equal(result, q)
        self.assertEqual(again, 0.)

    def test_no_projected_area_and_empty_sets(self):
        p = self.p.copy()
        p[:, 2] = 0.
        self.assertIsNone(occlusion.contacts(p, self.up, self.low))
        self.assertIsNone(occlusion.contacts(p, self.up[:0], self.low))

    def test_subdivision_does_not_change_occlusion(self):
        p = np.vstack([self.p, self.p[:3].mean(0)])
        split = np.array([[0, 1, 6], [1, 2, 6], [2, 0, 6]])
        for f in (self.up, split, split[:, ::-1]):
            patch = occlusion.contacts(p, f, self.low)
            self.assertAlmostEqual(patch.height.min(), -.2)
            self.assertAlmostEqual(patch.gap.min(), -.2)

    def test_bad_positions_and_failed_correction(self):
        with self.assertRaises(ValueError):
            occlusion.contacts(self.p*np.nan, self.up, self.low)
        with self.assertRaises(ValueError):
            occlusion.contacts(self.p, self.up, self.low, near=-1.)
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            occlusion.wear(self.p, np.vstack([self.up, self.low]), np.array([False, True]), rounds=0)
