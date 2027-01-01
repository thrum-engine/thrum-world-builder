"""Repeatable tests for the filmed prop and the motion clock. No actor is needed."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint.mocap import ball


CAMERA = dict(position=[0, 1, 4], right=[1, 0, 0], up=[0, 1, 0], back=[0, 0, 1], fov_y=90)


class Observation(unittest.TestCase):
    @staticmethod
    def frame(x=140, y=190, occluded=False):
        image = np.full((256, 320, 3), 110, np.uint8)
        cv2.rectangle(image, (0, 0), (250, 45), (24, 20, 200), -1)
        cv2.circle(image, (x, y), 23, (24, 32, 176), -1)
        if occluded:
            image[y - 24:y + 5, x - 8:x + 8] = (120, 144, 164)
        return image

    def test_round_region_beats_larger_non_round_object_and_colour_is_rgb(self):
        circle, colour = ball.initial_ball(self.frame())
        np.testing.assert_allclose(circle, [140, 190, 23], atol=.6)
        self.assertEqual(colour, 0xb02018)

    def test_empty_frame_never_fabricates_a_prop(self):
        with self.assertRaisesRegex(ValueError, "opening frame"):
            ball.initial_ball(np.zeros((256, 320, 3), np.uint8))

    def test_tracking_follows_the_uncovered_arc(self):
        with patch.object(ball.cv2, "VideoCapture") as capture:
            reader = capture.return_value
            reader.read.side_effect = [(True, self.frame(140 + n, 190 - n * 2, n > 0)) for n in range(10)] + [(False, None)]
            circles, _ = ball.track(Path("test.mp4"))
            reader.release.assert_called_once()
        np.testing.assert_allclose(circles[:, 0], 140 + np.arange(10), atol=.3)
        np.testing.assert_allclose(circles[:, 1], 190 - np.arange(10) * 2, atol=.3)
        np.testing.assert_allclose(circles[:, 2], 23, atol=.7)

    def test_releases_reader_on_loss_or_incomplete_take(self):
        for rows, reason in [
            ([], "Cannot read"),
            ([self.frame()], "No pick-up"),
            ([self.frame(), self.frame(), self.frame() * 0], "lost in frame 2"),
        ]:
            with self.subTest(reason=reason), patch.object(ball.cv2, "VideoCapture") as capture:
                reader = capture.return_value
                reader.read.side_effect = [(True, r) for r in rows] + [(False, None)]
                with self.assertRaisesRegex(ValueError, reason):
                    ball.track(Path("test.mp4"))
                reader.release.assert_called_once()

    def test_straight_line_is_not_a_valid_arc(self):
        edge = np.column_stack((np.arange(100), np.zeros(100)))
        self.assertIsNone(ball.arc_fit(edge, np.array([45, 0, 26])))


class Geometry(unittest.TestCase):
    def test_floor_contact_determines_size_and_motion(self):
        # A radius of .1 at 3 m, then at 2 m. The projected area varies
        # with off-axis angle, even at a constant optical depth.
        pos = np.array([[.2, .1, 1.]] * 4 + [[-.15, .95, 2.]])
        delta = pos - CAMERA["position"]
        depth = -delta[:, 2]
        ray = delta / depth[:, None]
        uv = ray[:, :2] * [300., -300.] + [400., 300.]
        obs = np.c_[uv, 30 / depth * np.sqrt(np.linalg.norm(ray, axis=1))]
        radius, path, _, _ = ball.sight(CAMERA, [800, 600], obs)
        self.assertAlmostEqual(radius, .1)
        np.testing.assert_allclose(path, pos, atol=1e-10)

    def test_above_horizon_cannot_supply_a_floor(self):
        with self.assertRaisesRegex(ValueError, "ground"):
            ball.sight(CAMERA, [800, 600], np.array([[400, 200, 8]] * 9))

    def test_stationary_object_rejected_without_adjusting_pose(self):
        with self.assertRaisesRegex(ValueError, "stationary"):
            ball.grasp(SimpleNamespace(body=None), None, dict(camera=CAMERA, fps=30),
                       [800, 600], np.array([[400, 400, 9]] * 18))

    def test_loop_is_not_a_gesture(self):
        with self.assertRaisesRegex(ValueError, "non-looping"):
            ball.pick_up(None, SimpleNamespace(loop=True), {}, None, None)
