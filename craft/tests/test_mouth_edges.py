"""An open photograph observes an edge only when the opposing row clears it."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint import mouth_edges as edges, mouth_seat as seat
from thrum_pipeline.sculpt.joint.filmed import LOWER_TEETH, UPPER_TEETH, LOWER_LIP


class Seat(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[-.006, .015, .07], [.006, .015, .071], [.006, .007, .071],
                              [-.006, .007, .07], [.021, .03, .11]])
        self.cast = self.rest + [.002, .004, .003]
        self.cast[-1, 2] += .007
        self.fit = SimpleNamespace(arches=SimpleNamespace(quads=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
                                                         number=np.array([21, 14])),
                                   fine0=self.rest, up=np.zeros(6), bite=np.arange(6, dtype=float))

    def test_seating_both_rows_preserves_rotated_and_rest_projections(self):
        views = []
        for a in (0., .86, -.68):
            views.append(SimpleNamespace(R=Rotation.from_rotvec([.08, a, .015]).as_matrix(),
                                         t=np.array([.01, .02, .7]), low=np.array([1., .32, 1., 12., 1., 0.])))
        def projected(view):
            p = self.cast[:4]+self.fit.up[:3]*.001
            q = self.cast[:4] @ Rotation.from_rotvec(np.deg2rad(view.low[3:])).as_matrix().T+view.low[:3]*.001
            return np.vstack((p,q)) @ view.R.T + view.t
        before = [projected(v) for v in views]
        self.assertAlmostEqual(seat.register(self.fit, views, self.cast), -3.)
        for v, was in zip(views, before):
            np.testing.assert_allclose(projected(v), was, atol=1e-10)
        np.testing.assert_allclose(self.fit.bite, [0.,1.,-1.,3.,4.,5.], atol=1e-10)

    def test_already_supported_not_pulled_out(self):
        self.assertEqual(seat.register(self.fit, [], self.rest-[0, 0, .002]), 0.)
        np.testing.assert_array_equal(self.fit.up, np.zeros(6))

    def test_no_invented_front_edge(self):
        self.fit.arches.number[:] = 15
        with self.assertRaises(ValueError):
            seat.register(self.fit, [], self.cast)


class Film(unittest.TestCase):
    def test_hinge_recovery_accounts_for_oblique_pitch(self):
        pivot, tip, upper = np.array([.1, 9, -72]), np.array([0., 1, 0]), np.array([0., 0., 2.])
        angles = np.radians([8., 14., 22.])
        down = Rotation.from_euler("YXZ", [[4,-6,5], [12,2,-1], [-7,6,2]], degrees=True).as_matrix()[:, 1]*-1
        opened = Rotation.from_euler("X", angles[:, None]).apply(tip-pivot)+pivot
        observed = ((opened-upper)*down).sum(1)
        theta, valid = edges.opened(down, observed, pivot, upper, tip)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(theta, angles)
        np.testing.assert_allclose(edges.rotated(down, theta) @ (tip-pivot), ((opened-pivot)*down).sum(1))
        self.assertFalse(edges.opened(down, observed+100, pivot, upper, tip)[1].any())

    def test_covered_crowns_are_not_constraints(self):
        m = np.zeros((48,48), np.uint8)
        m[24:31, 4:44] = LOWER_TEETH
        m[13:24, 4:12] = UPPER_TEETH
        m[21:24, 36:44] = LOWER_LIP
        m[24:31, 19:29] = 0
        m[25, 19:29] = LOWER_TEETH
        x,y = edges.visible(m, np.array([0,0,48]), np.array([24,24]), 2)
        self.assertTrue(len(x) > 5)
        self.assertTrue(np.all((x>=-6) & (x<6) & (abs(x)>2)))
        self.assertTrue(np.isnan(edges.sample(x,y,0,1.5)))
        self.assertTrue(np.isfinite(edges.sample(x,y,-4.,1.5)))

    def test_unsupported_single_view_rejected(self):
        with TemporaryDirectory() as home:
            fn = Path(home)/"shot_clean.npz"
            np.savez(fn, cameras=np.eye(3)[None])
            with self.assertRaisesRegex(ValueError, "multiview"):
                edges.read(fn)

    def test_edge_rows_constrain_shape_but_not_placement(self):
        class Teeth:
            def slice(self, k):
                i = edges.ALL.index(k)
                return slice(i,i+1)
        p = np.zeros((len(edges.ALL), 3))
        J = np.zeros((len(edges.ALL), 3, len(edges.NAMES)))
        J[:, :, :3] = np.eye(3)[None]
        for k, x in zip(edges.LOWER, [-20,-16,-12,-8,-3,3,8,12,16,20], strict=True):
            p[edges.ALL.index(k),0] = x
        pivot = np.array([0,0,-80.])
        x = np.arange(-14.,14.1,.25)
        data = [edges.Edge(i,x,-(x < -10).astype(float),4.,10.,
                           np.array([1.,0.,0.]),np.array([0.,-1.,0.])) for i in range(5)]
        raster = edges.Evidence(pivot, [data])
        rows = list(raster.terms(Teeth(), p, J))
        self.assertEqual(len(rows),5)
        self.assertLess(rows[0][2],0)
        for i, a, _ in rows:
            self.assertAlmostEqual(np.sum(a[i%len(edges.NAMES)==1]), 0., places=6)
        self.assertFalse(list(edges.Evidence(pivot, [data[:2]]).terms(Teeth(), p, J)))

    def test_upper_reverses_sampling_and_excludes_lip_contact(self):
        m = np.zeros((48, 48), np.uint8)
        m[12:20, 6:42] = UPPER_TEETH
        m[20:32, 6:16] = LOWER_TEETH
        m[20:25, 32:42] = LOWER_LIP
        m[18, 19:25] = 0  # isolated label in front of a broken band
        x, y = edges.visible(m, np.array([0, 0, 48]), np.array([24, 24]), 2, upper=True)
        self.assertEqual(len(x), 10)
        self.assertTrue(np.all((x >= -4) & (x < 4)))
        np.testing.assert_allclose(y, (19.5-24)/2)

    def test_signal_refines_either_edge_on_original_pixels(self):
        for upper in (True, False):
            image = np.zeros((45, 28, 3), np.uint8)
            image[:20, :15] = [150, 182, 191]
            if not upper:
                image = image[::-1].copy()
            x = np.arange(28)/4
            # The label extends a full pixel into the occluded side.
            height = -1.5 if upper else 1.5
            u, y = edges.refine(image, np.array([0, 22]), 4., (x, np.full_like(x, height/4)), upper=upper)
            self.assertEqual(len(u), 15)
            np.testing.assert_allclose(y*4, -2.5 if upper else 2.5, atol=.21)

    def test_upper_is_independent_of_lower_visibility_and_jaw_rotation(self):
        class Teeth:
            def slice(self, k):
                i = edges.ALL.index(k)
                return slice(i, i+1)
        p = np.zeros((len(edges.ALL), 3))
        J = np.zeros((len(edges.ALL), 3, len(edges.NAMES)))
        J[:, :, :3] = np.eye(3)[None]
        for k, x in zip(edges.UPPER, [-25, -21, -17, -11, -4, 4, 11, 17, 21, 25], strict=True):
            p[edges.ALL.index(k), 0] = x
        pivot = np.array([0., 0., -80.])
        x = np.arange(-14., 14.1, .25)

        def take(height):
            upper = x, (abs(x) > 8)*height
            return [edges.Edge(i, x[:0], x[:0], 4., gap,
                               np.array([1., 0., 0.]), np.array([0., -1., 0.]), upper)
                    for i, gap in enumerate([0., 6., 12., 200.])]

        fit = edges.Evidence(pivot, [take(-1.)])
        terms = list(fit.terms(Teeth(), p, J))
        self.assertEqual([s["number"] for s in fit.summary], [12, 11, 22])
        self.assertEqual([s["frames"] for s in fit.summary], [4, 4, 4])
        self.assertEqual([s["mm"] for s in fit.summary], [-1., 0., -1.])
        for indices, weights, _ in terms:
            self.assertTrue(all(edges.ALL[i//len(edges.NAMES)] < 30 for i in indices))
            self.assertAlmostEqual(weights[indices%len(edges.NAMES) == 1].sum(), 0.)
        # A long run of the same error must not overrule a conflicting take.
        mixed = edges.Evidence(pivot, [take(-1.)*10, take(1.)])
        list(mixed.terms(Teeth(), p))
        for s in mixed.summary:
            if s["number"] == 12:
                self.assertGreater(s["uncertainty"], 1.)
