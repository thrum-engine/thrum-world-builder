"""Identify the wrist even in a low crouch or a foreshortened profile."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mocap.multiview import bands


class MarkedLimb(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((600, 400, 3), np.uint8)
        self.pose = np.zeros((33, 3))
        self.pose[[15, 16, 27, 28]] = [[265, 300, .9], [130, 474, .85],
                                        [260, 533, .91], [140, 533, .92]]
        self.orange = [244, 77, 12]
        self.frame[522:536, 130:150] = self.orange

    def test_large_unrelated_patch_does_not_replace_a_low_wrist(self):
        self.frame[260:291, 175:207] = self.orange
        self.frame[465:481, 123:137] = self.orange
        a = bands(self.frame, pose=self.pose, moments=True)
        np.testing.assert_allclose(a[1, :3], [130, 473, 224])
        np.testing.assert_allclose(a[3, :3], [140, 529, 280])
        self.assertTrue(np.all(np.isfinite(a[[1, 3]])))

    def test_missing_cuff_stays_missing_despite_other_orange_patch(self):
        self.frame[260:291, 175:207] = self.orange
        # The ankle is hidden on the other side. Both wrists are in view.
        self.pose[27, 2] = .08
        a = bands(self.frame, pose=self.pose)
        self.assertEqual(a[1, 2], 0)
        self.assertTrue(np.isnan(a[1, 0]))

    def test_trust_marker_handedness_when_detector_swaps_sides(self):
        self.frame[465:481, 123:137] = [11, 57, 245]
        a = bands(self.frame, pose=self.pose)
        np.testing.assert_allclose(a[0], [130, 473, 224])
        self.assertEqual(a[1, 2], 0)

    def test_unseen_far_hand_does_not_make_a_larger_patch_win(self):
        self.pose[15, 2] = .05
        self.frame[260:291, 175:207] = self.orange
        self.frame[465:481, 123:137] = self.orange
        a = bands(self.frame, pose=self.pose)
        np.testing.assert_allclose(a[1], [130, 473, 224])

    def test_an_occluded_wrist_is_not_the_orange_patch_above_the_shoulder(self):
        self.frame[166:188, 198:215] = self.orange
        self.pose[15] = [224, 335, .98]
        self.pose[16] = [225, 332, .11]
        self.pose[12] = [223, 215, .94]
        a = bands(self.frame, pose=self.pose)
        self.assertEqual(a[1, 2], 0)
        np.testing.assert_allclose(a[3], [140, 529, 280])

    def test_far_wrist_remains_usable_next_to_its_low_confidence_projection(self):
        self.frame[286:306, 167:184] = self.orange
        self.pose[15] = [244, 356, .97]
        self.pose[16] = [179, 306, .16]
        a = bands(self.frame, pose=self.pose)
        np.testing.assert_allclose(a[1], [175.5, 296, 340])

    def test_absent_pose_retains_height_fallback(self):
        self.frame[297:318, 155:175] = self.orange
        for p in (None, self.pose * np.nan):
            a = bands(self.frame, pose=p)
            np.testing.assert_allclose(a[[1,3],2], [420, 280])
