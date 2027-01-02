"""An aperture measurement should refer to a real pair of cutting edges."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import filmed
from thrum_pipeline.sculpt.joint.speech import aperture


class IncisorExposure(unittest.TestCase):
    def setUp(self):
        # The lower label begins 0.75 mm late. The photos resolve both
        # enamel edges, including the poorly lit bottom row.
        self.px = 4.
        self.box = np.array([0., 0., 112.])
        self.origin = np.array([55.5, 55.5])
        self.labels = np.zeros((112, 112), dtype=np.uint8)
        self.labels[25:36] = filmed.UPPER_LIP
        self.labels[36:53] = filmed.UPPER_TEETH
        self.labels[63:75] = filmed.LOWER_TEETH
        self.labels[75:89] = filmed.LOWER_LIP
        self.image = np.full((112, 112, 3), 24, dtype=np.uint8)
        self.image[36:52] = 192
        self.image[60:75] = 108

    def detect(self):
        return aperture.cutting_edges(self.image, self.labels, self.box, self.origin, self.px)

    def test_contact_and_hinge_share_the_same_exposed_edge(self):
        tips = self.detect()
        np.testing.assert_allclose(tips, [-1., 1.], atol=.05)
        old = np.array([[-5., 4.75, -.75, 2.8, 4.25, 1.95]])
        before = old.copy()
        found = aperture.register_edges(old, [tips], [self.px])
        np.testing.assert_equal(before, old)
        y = aperture.exposures(found)[0]
        np.testing.assert_allclose(y, [4., 1., 3.75, 1., 2., 1.], atol=.06)
        self.assertAlmostEqual(y[0]+y[2]+y[4], 9.75)

    def test_shared_column_support_is_required(self):
        self.labels[36:53, 56:] = 0
        self.labels[63:75, :56] = 0
        self.assertIsNone(self.detect())

    def test_single_highlight_does_not_locate_a_tooth(self):
        self.image[60:75] = 24
        self.image[60:75, 54:58] = 174
        self.assertIsNone(self.detect())

    def test_visible_enamel_must_end_in_the_opening(self):
        self.labels[53:63] = filmed.LOWER_LIP
        self.assertIsNone(self.detect())

    def test_registration_respects_incomplete_or_occluded_measurements(self):
        old = np.array([[-2., 2., 0., 1., 1., 1.]]*3)
        tips = [None, [-2., 1.], [-1., 2.5]]
        np.testing.assert_equal(old, aperture.register_edges(old, tips, [self.px]*len(old)))
