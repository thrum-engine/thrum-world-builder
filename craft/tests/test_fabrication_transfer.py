import unittest

import numpy as np

from thrum_pipeline.asset.fabrication import Assembly, Finish
from thrum_pipeline.asset.fabrication.transfer import Transfer


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.body = Finish("Steel")
        self.ink = Finish("Print")
        self.mask = [[[-1, -1], [1, -1], [-1, 1]], [[1, 1], [1, -1], [-1, 1]]]

    def test_label_reads_from_top_with_outward_normals(self):
        leaf = Assembly("Number")
        leaf.box(self.body, (0, 0, 0), (1.2, 1.3, 0.04))
        Transfer(self.mask).apply(leaf, self.ink, flip_v=True)
        p, n, uv, _ = dict(leaf.batches())[self.ink]
        np.testing.assert_allclose(p[:, 1], 1.0 - 2.0 * uv[:, 1], atol=1.0e-6)
        self.assertTrue(np.all(n[:, 2] > 0.99))

    def test_swinging_parts_keep_separate_marks_and_aligned_uvs(self):
        tool = Transfer(self.mask, depth=(-0.2, 0.2))
        area = 0.0
        for s in (-1, 1):
            leaf = Assembly("Door")
            leaf.box(self.body, (s * 0.55, 0.0, 0.0), (0.9, 3.0, 0.1))
            self.assertGreater(tool.apply(leaf, self.ink), 0)
            p, n, uv, f = dict(leaf.batches())[self.ink]
            self.assertTrue(np.all(p[:, 0] * s >= 0.09999))
            np.testing.assert_allclose(p[:, :2], uv * 2.0 - 1.0, atol=1.0e-6)
            np.testing.assert_allclose(p[:, 2], 0.051, atol=1.0e-6)
            self.assertTrue((n[:, 2] > 0.999).all())
            a, b, c = p[f].transpose(1, 0, 2)
            area += np.cross(b - a, c - a)[:, 2].sum() * 0.5
        self.assertAlmostEqual(area, 3.6, places=5)

    def test_slope_preserves_depth_and_cuts_through_the_middle_of_faces(self):
        piece = Assembly("Slope")
        piece.grid(
            self.body, np.array([[[-1, -1, -1], [1, -1, 1]], [[-1, 1, -1], [1, 1, 1]]])
        )
        press = Transfer(self.mask, depth=(-0.15, 0.22))
        self.assertFalse(press.apply(piece, self.ink, where=lambda m: False))
        self.assertFalse(press.apply(piece, self.ink, min_cos=0.98))
        self.assertGreater(press.apply(piece, self.ink, lift=0.007), 0)
        p, n, _, _ = dict(piece.batches())[self.ink]
        np.testing.assert_allclose(p[:, 2], p[:, 0] + 0.007, atol=1.0e-6)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)
        np.testing.assert_allclose([p[:, 0].min(), p[:, 0].max()], [-0.15, 0.22])

    def test_invalid_stencils_cannot_create_empty_meshes(self):
        for bad in [[], np.ones((2, 3, 2)), np.zeros((2, 3, 3))]:
            with self.assertRaises(ValueError):
                Transfer(bad)
        with self.assertRaises(ValueError):
            Transfer(self.mask, u=(0, 1, 0))
        with self.assertRaises(ValueError):
            Transfer(self.mask, depth=(1, -1))
        with self.assertRaises(ValueError):
            Transfer(self.mask).apply(None, None, lift=-1)
