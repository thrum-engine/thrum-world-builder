"""An empty third Face Landmarker track alone is never permission to use a film."""
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.speech import profile


class SideCamera(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(120) / 24.
        at = np.arange(120)
        events = [12, 19, 34, 39, 59, 75, 96, 106]
        self.g = sum(np.maximum(0., 1.-np.abs(at-f)/3) for f in events)*16
        self.gap = np.column_stack((self.g, self.g*1.1 + .6, self.g*.75 + .3))
        self.iris = np.ones(120)*13
        self.sigma = np.ones(120)

    def report(self, front=None):
        return profile.time_profile(self.t, 24., self.gap, self.iris, self.sigma, front or [])

    def test_profile_orientation_is_measured_from_the_calibrated_axis(self):
        from scipy.spatial.transform import Rotation
        for direction in (1, -1):
            slate = {"views": [{"yaw": a*direction} for a in [0,45,90]]}
            def cameras(angle):
                return Rotation.from_euler("y", [[0], [44*direction], [angle*direction]], degrees=True).as_matrix()
            for angle in (85, 90, 94):
                profile.validate_axis(cameras(angle), slate)
            for angle in (0, 50, 72, -90, 120, np.nan):
                with self.assertRaises(ValueError):
                    profile.validate_axis(cameras(angle), slate)

    def test_only_the_missing_profile_in_a_triple_can_use_a_second_tracker(self):
        slate = {"views":[{"yaw": a} for a in [0,45,-90]]}
        track = dict(points=np.zeros((120,3,478,3)), scores=np.zeros((120,3,52)), rects=np.ones((3,4)))
        self.assertFalse(profile.use_profile(track, slate))
        track["points"][:, 2] = np.nan
        self.assertTrue(profile.use_profile(track, slate))
        self.assertFalse(profile.use_profile(profile.pair(track), slate))
        slate["views"][-1]["yaw"] = -45
        self.assertFalse(profile.use_profile(track, slate))
        np.testing.assert_array_equal(profile.pair(track)["scores"].shape, (120, 2, 52))

    def test_an_isolated_side_detection_has_no_timing(self):
        from thrum_pipeline.sculpt.joint.speech import agreement

        slate = {"views": [{"yaw": a} for a in (0, 40, 90)]}
        track = dict(points=np.zeros((124, 3, 478, 3)))
        p = track["points"]
        p[:, 2] = np.nan
        p[39, 2] = 0.
        self.assertTrue(profile.use_profile(track, slate))
        p[39:39+agreement.MIN_LAG_PAIRS, 2] = 1.
        self.assertFalse(profile.use_profile(track, slate))
        p[:, 0] = np.nan
        self.assertFalse(profile.use_profile(track, slate))
        p[:, 2] = np.nan
        slate["views"][2]["yaw"] = 60
        self.assertFalse(profile.use_profile(track, slate))

    def test_only_detections_on_the_comparable_clock_count_for_timing(self):
        # The end of a word is all the detector can see at a true profile.
        # Seven marks, but only four on the common interval of the lag scan.
        slate = {"views": [{"yaw": a} for a in (0, 45, 90)]}
        track = dict(points=np.zeros((73, 3, 478, 3)), fps=24.)
        p = track["points"]
        p[:, 2] = np.nan
        p[[63, 64, 65, 66, 70, 71, 72], 2] = 1.
        self.assertTrue(profile.use_profile(track, slate))
        p[61:63, 2] = 1.
        self.assertFalse(profile.use_profile(track, slate))
        # Never route a failed frontal or oblique panel to the profile tracker.
        p[:, 0] = np.nan
        self.assertFalse(profile.use_profile(track, slate))

    def test_isolated_redetections_have_no_continuous_motion(self):
        slate = {"views": [{"yaw": 0}, {"yaw": -90}]}
        p = np.zeros((96, 2, 478, 3))
        track = dict(points=p, fps=24.)
        p[:, 1] = np.nan
        p[::3, 1] = 0.
        self.assertTrue(profile.use_profile(track, slate))
        p[19, 1] = 0.
        self.assertFalse(profile.use_profile(track, slate))
        p[:, 1] = np.nan
        p[::2, 1] = 0.
        self.assertFalse(profile.use_profile(track, slate))

    def test_visible_eye_and_original_fps(self):
        self.assertEqual(self.report()["reasons"],[])
        self.iris[41:44] = [4,1,6]
        self.assertIn("blink", str(self.report()["reasons"]))
        self.assertEqual(self.report([43/24])["reasons"],[])
        self.assertIn("blink", str(self.report([44/24])["reasons"]))
        self.sigma[:20] = 15
        self.assertIn("resolve", str(self.report()["reasons"]))

    def test_onset_in_lag_margin_requires_both_other_views(self):
        # The first word starts on frame 32. The 12..35 window covers
        # its onset, but the equal-interior correlation only sees 16..31.
        self.gap[:32] = self.gap[0]
        self.assertEqual(self.report()["reasons"], [])
        self.gap[32:36, 1] = self.gap[0, 1]
        self.assertIn("near 0.50s", str(self.report()["reasons"]))
        self.gap[32:36, 2] = self.gap[0, 2]
        self.assertIn("near 0.50s", str(self.report()["reasons"]))

    def test_unmatched_word_despite_high_global_correlation(self):
        self.gap[56:63,2]=.3
        r = self.report()
        self.assertGreater(r["timing"][0]["together"],.8)
        self.assertIn("Missing profile", str(r["reasons"]))
        self.gap[:,2]=np.roll(self.g,5)
        self.assertIn("follow", str(self.report()["reasons"]))
        self.gap[58,2]=np.nan
        with self.assertRaises(ValueError):
            self.report()

    def test_changing_visible_eye_is_not_allowed_mid_take(self):
        u = np.empty((3, 120, 4))
        u[:] = [1., 1., 4., 4.]
        u[:,0] = [2.,2.,.5,.5]
        p = np.zeros((3,120,4,2))
        p[:,:,:,1] = [20.,32.,19.,23.]
        data = dict(points=p, unsure=u, index=np.arange(4))
        with patch.object(profile, "bands", return_value=[("near", [[0],[1]]),("far", [[2],[3]])]):
            name, gap, _ = profile.near_eye(data)
        self.assertEqual(name, "near")
        np.testing.assert_array_equal(gap, np.full(120,12.))

    def test_failing_oblique_camera_still_blocks_profile(self):
        track = dict(seconds=self.t, fps=24, names=["eyeBlinkLeft", "eyeBlinkRight"],
                     scores=np.zeros((120, 3, 2)), points=np.zeros((120, 3, 2, 2)))
        failed = dict(usable=False, blinks=[[], []], reasons=["oblique disagreement"])
        raw = dict(usable=False, tracked=[120, 120, 0], reasons=["Missing profile marks"])
        with patch.object(profile.agreement, "comparison", return_value=failed), \
             patch.object(profile, "near_eye", return_value=("left", self.iris, self.sigma)):
            result = profile.review(raw, track, dict(fps=24), self.gap)
        self.assertFalse(result["usable"])
        self.assertEqual(result["reasons"], ["oblique disagreement"])
        self.assertEqual(result["tracked"], [120, 120, 0])
        self.assertEqual(result["profile"]["tracked"], 120)

    def test_profile_measures_open_lid_on_the_same_exposures(self):
        opened = np.arange(len(self.t)) < 45
        self.iris[~opened] = 9.
        self.iris[57:59] = 5.
        a = profile.time_profile(self.t, 24., self.gap, self.iris, self.sigma, [], opened=opened)
        self.assertIn("blink", str(a["reasons"]))
        self.assertEqual(len(a["blinks"]), 1)
        with self.assertRaises(ValueError):
            profile.time_profile(self.t, 24., self.gap, self.iris, self.sigma, [], opened=opened[:-1])
