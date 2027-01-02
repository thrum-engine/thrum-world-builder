"""Projection and support of filmed incisor edges, without any actor assets."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_edges as optical
from thrum_pipeline.sculpt.joint import mouth_incisal as incisal
from thrum_pipeline.sculpt.joint.mouth_teeth import ALL, NAMES, Teeth


class Projection(unittest.TestCase):
    def test_only_the_exposed_edge_has_derivatives(self):
        x = np.array([3., 1., 1., 1., 3., 3.])
        y = np.array([1., 2., -2., 0., 0., 3.])
        edges = np.array([[0, 3, 5], [1, 4, 4]])
        positions = np.array([-1., 1., 2.5, 3., 4.])
        ids, level, a, b, t, slope = incisal.silhouette(x, y, edges, positions)
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(level, [2., 1.25])
        np.testing.assert_array_equal(a, [1, 1])
        np.testing.assert_array_equal(b, [0, 0])
        np.testing.assert_allclose(t, [0., .75])
        np.testing.assert_allclose(slope, -.5)
        self.assertEqual(len(incisal.silhouette(x, y, edges, positions[:1])[0]), 0)

    def test_shape_derivative_accounts_for_lateral_motion(self):
        x, y = np.array([0., 2.]), np.array([2., 3.])
        uv = np.array([[0], [1]])
        ray = np.array([.6])
        _, baseline, _, _, t, slope = incisal.silhouette(x, y, uv, ray)
        dx, dy = np.array([.3, -.8]), np.array([.7, -.1])
        expected = np.array([1.-t[0], t[0]]) @ (dy-slope*dx)
        eps = 1.e-6
        _, moved, *_ = incisal.silhouette(x+eps*dx, y+eps*dy, uv, ray)
        np.testing.assert_allclose((moved - baseline)/eps, expected, rtol=2.e-6)

    def test_translations_drop_out_even_on_a_straight_edge(self):
        x = np.linspace(-1., 1., 11)
        w = np.linspace(.1, 1., len(x))
        for slope in (np.zeros(len(x)), 2.*x):
            shift = np.column_stack([np.ones(len(x)), -slope])
            matrix = np.column_stack([shift, x**2])
            A, b = incisal.remove_shift(matrix, x**2 + shift @ [13., .8], shift, w)
            np.testing.assert_allclose(A[:, :2], 0., atol=1.e-12)
            np.testing.assert_allclose(A[:, 2], b, atol=1.e-12)
            self.assertGreater(np.linalg.norm(b), .2)

    def test_film_count_not_duplicate_frames_determines_support(self):
        teeth = Teeth()
        full = incisal.Contours(teeth)
        v = np.zeros((len(ALL), len(NAMES)))
        for k in ALL:
            v[ALL.index(k), 0] = (k % 10 - .5) * 8. * (1 if k//10 in (2, 3) else -1)
        p = teeth.points(v)
        right, down = np.array([1., 0., 0.]), np.array([0., -1., 0.])
        col = np.arange(-12., 12., .28)
        level = .15 * np.cos(col)
        views = [optical.Edge(i, col[:0], level[:0], 4., 0., right, down, (col, level)) for i in range(6)]
        J = np.zeros((len(p), 3, len(NAMES)))
        J[:, :, :3] = np.eye(3)
        def normal_equations(takes):
            H, g = np.zeros((v.size, v.size)), np.zeros(v.size)
            full.add(p, J, optical.Evidence(np.array([0., 0., -70.]), takes), H, g)
            return H, g
        evidence = lambda rows: optical.Evidence(np.array([0., 0., -70.]), [rows])
        valid = full.supported(p, evidence(views))
        self.assertIn(11, valid)
        self.assertIn(21, valid)
        self.assertTrue(all(k < 30 and k % 10 <= 2 for k in valid))
        self.assertFalse(full.supported(p, evidence([views[0]]*8)))
        empty = normal_equations([views[:2]])
        self.assertFalse(any(np.any(m) for m in empty))
        first = normal_equations([views])
        repeated = normal_equations([views*4])
        independent = normal_equations([views, views])
        for a, b, c in zip(first, repeated, independent, strict=True):
            self.assertGreater(np.linalg.norm(a), 1.e-4)
            np.testing.assert_allclose(a, b, atol=1.e-9)
            np.testing.assert_allclose(2.*a, c, atol=1.e-9)
            self.assertFalse(a.reshape(len(ALL), -1)[np.array(ALL)>30].any())
        for axis in (0, 1, 2):
            np.testing.assert_allclose(first[0][:, axis::len(NAMES)].sum(1), 0., atol=1.e-8)

    def test_only_hidden_crowns_move_and_an_exposure_cannot_shift_the_bite(self):
        teeth = Teeth()
        full = incisal.Contours(teeth)
        v = np.zeros((len(ALL), len(NAMES)))
        points = teeth.points(v)
        jac = np.zeros((len(points), 3, len(NAMES)))
        jac[:, :, :3] = np.eye(3)
        n = v.size + 6
        rhs = np.ones(n)
        rhs[ALL.index(31)*len(NAMES)] = 3.
        for active in ({41, 31}, {41}, {32, 33}):
            fit = incisal.Refinement(full, points, active, {})
            delta = fit.step(np.eye(n), rhs, points, jac)
            self.assertFalse(delta[v.size:].any())
            dv = delta[:v.size].reshape(v.shape)
            for k, row in zip(ALL, dv, strict=True):
                self.assertEqual(bool(row.any()), k in active)
            pair = dv[[ALL.index(k) for k in (41, 31)], :3]
            np.testing.assert_allclose(pair.sum(0), 0., atol=1.e-10)
            if len(active) == 2 and 41 in active:
                np.testing.assert_allclose(pair[:, 0], [-1., 1.])
