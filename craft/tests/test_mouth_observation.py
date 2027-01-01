"""Distinguish a visible incisal edge from the tongue and inner lining."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from thrum_pipeline.sculpt.joint import mouth_data, mouth_moods


class Observation(unittest.TestCase):
    def setUp(self):
        # Four central teeth. Projected crowns end at 6 and begin at 11 mm.
        x = np.arange(10., 51., 1.)
        self.points = np.concatenate([np.column_stack([x + dx, np.full(len(x), y)])
                                      for y in (60, 110) for dx in (0, 40)])
        a = SimpleNamespace(quads=np.arange(len(self.points)).reshape(4, -1), number=np.array([11, 21, 41, 31]))
        self.fit = SimpleNamespace(rows=lambda v: None, arches=a)
        self.photo = SimpleNamespace(scale=1., corner=(0., 0.), crop=np.zeros((200, 101, 3), np.uint8))
        self.photo.crop[:67] = 220
        self.photo.crop[67:123] = 38
        self.photo.crop[80:122, :, 0] = 245
        self.photo.crop[123:] = 220
        self.edges = {"upper": np.array([[0, 35], [100, 35]]), "lower": np.array([[0, 154], [100, 154]])}

    def observe(self, lower=True):
        with patch.object(mouth_moods, "in_picture", return_value=(self.points, 10.)):
            return mouth_moods.incisal(self.fit, self.photo, None, self.edges, lower=lower)[0]

    def test_signed_contrast_separates_both_edges(self):
        self.assertAlmostEqual(self.observe(lower=False), .7, delta=.06)
        self.assertAlmostEqual(self.observe(), 1.3, delta=.06)

    def test_one_visible_incisor_does_not_move_the_whole_row(self):
        self.photo.crop[:, 49:] = 38
        self.assertIsNone(self.observe())

    def test_ignore_the_lower_edge_behind_closed_lips(self):
        self.edges["lower"][:, 1] = 95
        self.assertIsNone(self.observe())

    def test_only_deep_material_behind_the_arch_is_excluded(self):
        class Arch:
            axis = np.zeros(2)

            def __call__(self, x):
                return np.full(len(x), .03)

        points = np.array([[0, 0, -.01], [0, 0, -.01], [.029, 0, -.01]])
        inside = mouth_data.inner_surface(points, np.array([4, 1, 4]), [Arch(), Arch()])
        np.testing.assert_array_equal(inside, [True, False, False])
