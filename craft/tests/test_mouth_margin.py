"""Visible dental margins and exclusions, with synthetic views."""
import unittest

import numpy as np
from scipy.special import expit

from thrum_pipeline.sculpt.joint import mouth_margin as margin
from thrum_pipeline.sculpt.joint.mouth_teeth import Teeth


class DentalMargins(unittest.TestCase):
    def setUp(self):
        self.pixels = 10.
        self.centre = np.array([53., 49.])
        self.xy = np.stack(np.mgrid[:100, :112][::-1], -1)-self.centre
        self.clear = np.full(self.xy.shape[:2], 100.)

    def find(self, field, root=(0., 1.), mask=None):
        d = np.array(root)
        r = np.array([d[1], -d[0]])
        return margin.transition(field, self.clear if mask is None else mask,
                                 self.centre, r, d, self.pixels)

    def test_gingival_boundary_tracks_the_camera_and_arch(self):
        for d in ((0., 1.), (0., -1.), (.6, .8), (-.8, -.6)):
            for offset in (-1.45, -.25, 1.2):
                distance = self.xy @ d - offset*self.pixels
                found = self.find(expit(-2.*distance), d)
                self.assertIsNotNone(found)
                self.assertAlmostEqual(found[0], offset, delta=.11)
                self.assertGreater(found[1], .60)

    def test_lip_and_contact_lines_are_not_gum(self):
        y = self.xy[..., 1]
        enamel = expit(-2.*y)
        self.assertIsNone(self.find(enamel, mask=-y))
        self.assertIsNone(self.find((abs(y) > 1.).astype(float)))
        self.assertIsNone(self.find(1.-enamel))
        self.assertIsNone(self.find(np.full_like(y, .5)))
        self.assertIsNone(self.find(np.where(abs(self.xy[..., 0]) < 6., 1., enamel)))

    def test_single_false_early_crossing_does_not_move_the_tip(self):
        x, y = self.xy.transpose(2, 0, 1)
        p = expit(-3.*(y-5.))
        p[x == 0] = 1.*(y[x == 0] < -7.)
        self.assertAlmostEqual(self.find(p)[0], .5, delta=.12)

    def test_coverage_requires_visible_opposite_crown_inside_the_lips(self):
        teeth = Teeth()
        xy = np.full((teeth.count, 2), -8.)
        xy[teeth.slice(41)] = [48., 50.]
        for k, clearance, expected in ((11, 40., {41}), (11, 0., set()), (0, 40., set()),
                                       (-1, 40., set()), (31, 40., set())):
            labels = np.full_like(self.clear, k, dtype=int)
            self.assertEqual(margin.obscured(teeth, xy, labels, self.clear*0.+clearance, self.pixels), expected)
