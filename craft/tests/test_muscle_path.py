"""An arm and trunk can share one surface vertex at the shoulder."""
import unittest

import numpy as np
from scipy.interpolate import PchipInterpolator

from thrum_pipeline.sculpt.joint.softbody.anatomy import curve


class SurfaceCurveTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0., 0., 0.], [.04, .11, .01], [.08, .20, -.04], [.11, .26, -.05]])

    def test_adjacent_landmarks_can_share_an_attachment(self):
        expected = curve(self.p)
        for k in range(len(self.p)):
            with self.subTest(k=k):
                sampled = curve(np.insert(self.p, [k,k], self.p[k], axis=0))
                np.testing.assert_array_equal(sampled, expected)
                self.assertGreater(np.linalg.norm(np.diff(sampled, axis=0), axis=1).min(), 0.)

    def test_keeps_turns_and_returns_to_the_same_vertex(self):
        p = self.p[[0,1,2,1,3]]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        expected = PchipInterpolator(length,p)(np.linspace(0,length[-1],87))
        np.testing.assert_array_equal(curve(p,87), expected)

    def test_zero_extent_and_invalid_measurements_fail(self):
        for p in (np.zeros((4,3)), self.p[:1], self.p[:0], np.array([[0.,0.,0.],[0.,np.nan,1.]])):
            with self.assertRaisesRegex(ValueError, "muscle path"):
                curve(p)
