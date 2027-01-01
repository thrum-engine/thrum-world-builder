"""Replay checks must see a missing wrist even when the pose estimator cannot."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mocap import multiview, projection


class FilmTracking(unittest.TestCase):
    def setUp(self):
        shape = (3, 10, len(multiview.BANDS))
        self.uv = np.zeros((*shape, 2))
        self.raw = np.zeros((*shape, 6))
        self.raw[..., 2] = 100
        self.raw[..., 3] = self.raw[..., 5] = 10**2 / 12
        self.rays = np.broadcast_to(np.eye(3)[:, None, None], (*shape, 3)).copy()
        self.seen = np.ones(10, dtype=bool)

    def report(self, n=3, fps=24):
        return projection.review(self.raw[:n], self.uv[:n], self.seen, [2, 0, 1][:n], fps, self.rays[:n])

    def test_only_one_exposed_view_can_reveal_a_miss(self):
        self.raw[1:, :, 0, 2] = 0
        self.uv[0, 3:6, 0, 1] = [30, 50, 20]
        r = self.report()
        self.assertEqual(r["misses"], [dict(camera=2, marker=multiview.BANDS[0],
                                            first=3, last=5, worst=4, widths=5.)])
        self.assertEqual(r["rows"][0]["observed"], 10)
        self.assertEqual(r["rows"][0]["worst_tick"], 4)
        with self.assertRaisesRegex(ValueError, "view 2"):
            projection.require(r)

    def test_only_two_independent_other_cameras_can_isolate_a_conflict(self):
        self.uv[0, :3, 0] = 55
        self.assertTrue(self.report(2)["misses"])
        r = self.report()
        projection.require(r)
        self.assertEqual(len(r["conflicts"]), 1)
        self.assertEqual(r["conflicts"][0]["camera"], 2)
        for sign in (-1, 1):
            self.rays[2] = self.rays[1]*sign
            self.assertTrue(self.report()["misses"])

    def test_corroboration_required_for_the_entire_interval(self):
        self.uv[0, -3:, 1] = 55
        self.raw[-1, -2, 1] = np.nan
        r = self.report()
        self.assertFalse(r["conflicts"])
        self.assertEqual(r["misses"][0]["last"], 9)

    def test_a_sliver_does_not_shrink_the_error_limit(self):
        self.raw[0, 2:5, 0, 3:] *= .001
        self.uv[0, 2:5, 0, 0] = 12.
        projection.require(self.report(2))

    def test_repeated_exposures_cannot_turn_an_outlier_into_a_segment(self):
        self.uv[0, 4:7, 0] = 60.
        self.seen[5] = False
        r = self.report(2)
        self.assertEqual(r["observed"], 9)
        self.assertEqual(r["rows"][0]["observed"], 9)
        projection.require(r)

    def test_very_fast_film_uses_a_longer_window(self):
        self.uv[0, 4:7, 0] = 60.
        self.assertTrue(self.report(2)["misses"])
        self.assertFalse(self.report(2, 60)["misses"])

    def test_missing_marker_or_invalid_clock_fails_closed(self):
        self.raw[:, :, -1, 2] = 0
        with self.assertRaisesRegex(ValueError, "No visible"):
            projection.require(self.report())
        for n, fps in ((1, 24), (2, np.nan), (2, 0)):
            with self.assertRaisesRegex(ValueError, "exposure clock"):
                self.report(n, fps)
        self.uv[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "exposure clock"):
            self.report()
