"""An internal glint need not be the edge of a lip."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mouth_lips import pigment_edge


class Vermilion(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0, 14, 281)
        self.red = np.clip(.5 - (self.x - 9) / 2, 0, 1)

    def test_internal_glint(self):
        red = self.red.copy()
        red[(self.x>5) & (self.x<5.4)] = 0.
        edge, width = pigment_edge(self.x, red, 9.2, 1., .3)
        self.assertAlmostEqual(edge, 9.)
        self.assertAlmostEqual(width, 2.)

    def test_weak_colour_retains_the_traced_edge(self):
        for contrast, line in ((.01, self.red), (.1, np.ones_like(self.red)), (.1, self.red*.7)):
            edge, width = pigment_edge(self.x, line, 9.3, 1., contrast)
            self.assertEqual(edge, 9.3)
            self.assertTrue(np.isnan(width))

    def test_resolution_only_changes_units(self):
        edge, width = pigment_edge(self.x*6, self.red, 8.9*6, 6., .3)
        self.assertAlmostEqual(edge/6, 9.)
        self.assertAlmostEqual(width/6, 2.)
