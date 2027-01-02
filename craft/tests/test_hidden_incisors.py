"""Only positive evidence can change a hidden bite."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint import filmed, mouth_performance as performance
from thrum_pipeline.sculpt.joint.mouth_patch import Patch
from tests.test_mouth_patch import fixture, row


class TissueInFront(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((128, 128), np.uint8)
        self.labels[28:48] = filmed.UPPER_LIP
        self.labels[60:71] = filmed.TONGUE
        self.labels[71:92] = filmed.LOWER_LIP
        self.box = np.array([18., 25., 64.])

    def coverage(self):
        return performance.concealed(self.labels, self.box, 50., 2.)

    def test_unbroken_tongue_against_lower_lip(self):
        self.assertEqual(self.coverage(), 1.)
        self.labels[69] = 0
        self.assertEqual(self.coverage(), 0.)

    def test_either_an_incisor_or_a_missing_lip_invalidates_a_ray(self):
        self.labels[60:64, :64] = filmed.LOWER_TEETH
        self.assertAlmostEqual(self.coverage(), 13./25)
        self.labels[28:48, 64:] = 0
        self.assertEqual(self.coverage(), 0.)
        self.labels[:] = 0
        self.assertEqual(self.coverage(), 0.)

    def test_no_inference_from_a_crop_or_a_thin_sliver(self):
        self.assertEqual(performance.concealed(self.labels, self.box, 19., 2.), 0.)
        self.labels[68:71] = filmed.TONGUE
        self.labels[45:68] = filmed.UPPER_LIP
        self.assertEqual(self.coverage(), 0.)

    def test_invalid_segmentation_cannot_silently_hide_the_lower_row(self):
        for bad in [0., -1., np.nan]:
            with self.assertRaisesRegex(ValueError, 'crop'):
                performance.concealed(self.labels, self.box, 50., bad)

    def test_limit_is_an_absolute_distance_to_the_projected_wet_edge(self):
        # The lower lip moves 8 mm down. A hidden upper incisor 2 mm
        # above the seam therefore needs nearly 10 mm of clearance.
        patch_surface = Patch(*fixture())
        origin = patch_surface.center + np.array([0., 2., 0.])
        contact = SimpleNamespace(cut=[origin])
        motion = np.zeros((2, *patch_surface.p.shape))
        motion[:, patch_surface.lower.astype(bool), 1] = -8.
        samples = np.stack([row(), row()])
        samples[1, 7] = 1.
        points = np.full((2, 2, 33, 2), 50.)
        with TemporaryDirectory() as tmp:
            source = SimpleNamespace(track=Path(tmp)/'test_clean.npz', projection=None, samples=samples)
            np.savez(source.track)
            np.savez(Path(tmp)/'test_seen.npz', parts_box=np.stack([self.box]*2),
                     parts=np.stack([self.labels]*2))
            with patch.object(performance.aperture, 'registered_projection',
                              return_value=(points, np.array([2., 2.]))):
                limit = performance.lower_limit(source, patch_surface, contact, motion)
        np.testing.assert_allclose(limit, [[9.88, 1.], [0., 0.]], atol=.01)
