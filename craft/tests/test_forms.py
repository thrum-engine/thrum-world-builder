"""Check geometry, seam orientation and repeatability of smooth parts."""

import unittest
import numpy as np
from thrum_pipeline.asset.fabrication import Assembly, Finish
from thrum_pipeline.asset.fabrication.forms import chamfer, fillet, loft, tufts

m = Finish("red", (200, 40, 28))


class Forms(unittest.TestCase):
    def setUp(self):
        self.p = Assembly("test")

    def check_faces(self):
        _, (p, n, uv, f) = next(self.p.batches())
        a, b, c = p[f].transpose(1, 0, 2)
        dots = (np.cross(b - a, c - a) * n[f].mean(axis=1)).sum(axis=1)
        self.assertTrue((dots > 0).all())
        self.assertTrue(np.isfinite(uv).all())
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1.0e-6)
        return p, n

    def test_rounding_keeps_outer_bounds_even_at_full_radius(self):
        fillet(self.p, m, [1, 2, 3], [2, 4, 6], 1.0)
        p, _ = self.check_faces()
        np.testing.assert_allclose(p.min(axis=0), [0, 0, 0])
        np.testing.assert_allclose(p.max(axis=0), [2, 4, 6])

    def test_loft_seam_and_end_faces(self):
        loft(self.p, m, [(-2, 1, -1, 1), (0.1, 2, -1, 1), (2, 2, -1, 2)], power=5)
        p, n = self.check_faces()
        for v in p, n:
            np.testing.assert_allclose(v[::33][:3], v[32::33][:3], atol=1e-6)

    def test_window_keeps_smooth_normals_uvs_and_compacts_vertices(self):
        y, x = np.indices((6, 7))
        p = np.stack([x, y, 0.17 * (x - 3) ** 2], axis=2)
        intact = Assembly("intact")
        intact.grid(m, p)
        _, (_, n, uv, _) = next(intact.batches())
        mask = np.ones((5, 6), bool)
        mask[1:4, 2:5] = False
        self.p.grid(m, p, flip=True, cells=mask)
        self.check_faces()
        _, (q, n2, uv2, f) = next(self.p.batches())
        self.assertEqual(len(f), 2 * mask.sum())
        self.assertEqual(len(q), 42 - 4)
        self.assertEqual(len(np.unique(f)), len(q))
        ids = (q[:, 1] * 7 + q[:, 0]).astype(int)
        np.testing.assert_allclose(-n2, n[ids])
        np.testing.assert_array_equal(uv2, uv[ids])
        centres = q[f].mean(axis=1).astype(int)
        self.assertTrue(mask[centres[:, 1], centres[:, 0]].all())

    def test_grid_refuses_ambiguous_cell_masks(self):
        p = np.zeros((4, 5, 3))
        for bad in (np.ones((4, 5), bool), np.ones((3, 4)), False):
            with self.assertRaisesRegex(ValueError, "one boolean"):
                self.p.grid(m, p, cells=bad)
        self.p.grid(m, p, cells=np.zeros((3, 4), bool))
        self.assertFalse(self.p.parts)

    def test_chamfer_has_low_fixed_cost_and_closed_geometric_edges(self):
        for scale in (None, 2.5):
            self.p = Assembly("cast")
            chamfer(
                self.p,
                m,
                (2, 1, -1),
                (2, 3, 4),
                0.43,
                basis=np.diag([-1, 1, 1]),
                repeat=scale,
            )
            p, _ = self.check_faces()
            np.testing.assert_allclose(p.max(axis=0), [3, 2.5, 1])
            np.testing.assert_allclose(p.min(axis=0), [1, -0.5, -3])
            _, (_, _, uv, f) = next(self.p.batches())
            self.assertEqual(len(f), 44)
            a, b, c = uv[f].transpose(1, 0, 2)
            self.assertTrue(
                (abs(np.linalg.det(np.stack([b - a, c - a], axis=-1))) > 1.0e-7).all()
            )
            _, ids = np.unique(p, axis=0, return_inverse=True)
            edges = np.stack([ids[f], np.roll(ids[f], 1, axis=1)], -1).reshape(-1, 2)
            _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
            self.assertEqual(len(counts), 66)
            self.assertTrue((counts == 2).all())

    def test_chamfer_rejects_empty_edges(self):
        for inset in (0, -1, 1, np.nan):
            with self.assertRaises(ValueError):
                chamfer(self.p, m, (0, 0, 0), (2, 3, 4), inset)
        with self.assertRaises(ValueError):
            chamfer(self.p, m, (0, 0, 0), (2, 3, 4), 0.2, repeat=0)

    def test_seed_controls_ribbons(self):
        def make(seed):
            part = Assembly("batch")
            tufts(part, m, [(1, 1, 1), (2, 2, 2)], (0, 1, 0), (0.1, 0.2), seed=seed)
            return next(part.batches())[1]

        a = make(2)
        self.assertEqual(len(a[-1]), 8)
        np.testing.assert_array_equal(a[0], make(2)[0])
        self.assertFalse(np.array_equal(a[0], make(1)[0]))

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            fillet(self.p, m, (0, 0, 0), (2, 3, 2), 1.2)
        with self.assertRaises(ValueError):
            loft(self.p, m, [(0, 1, 0, 1), (0, 1, 0, 1)])
        with self.assertRaises(ValueError):
            tufts(self.p, m, [(1, 2, 3)], (0, 0, 0), 1)
