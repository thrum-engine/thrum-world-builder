"""Hand and expression measurements from performance capture."""
import unittest

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.mocap.follow import palm_directions
from thrum_pipeline.sculpt.joint.mocap.acting import smile_marks, smile_weights
from thrum_pipeline.sculpt.joint.mocap.solve import Camera, D


class Palms(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(128)
        self.p = torch.tensor(rng.normal(size=(2, 42, 3)) / 10, dtype=D)
        self.j = torch.tensor(rng.normal(size=(2, 42, 3, 3)), dtype=D)
        self.w = torch.ones(2, 42, dtype=D)
        self.c = Camera([720, 1280], [7, 1, .14, -.07])
        axes = torch.stack((self.c.r, self.c.u, -self.c.f))
        self.hands = ((self.p @ axes.T).reshape(2, 2, 21, 3) * .8 + .1).numpy()

    def read(self, p):
        return palm_directions(p, self.j, self.hands, self.w, self.c)

    def test_positions_and_scale_do_not_move_the_wrist(self):
        error, _, confidence = self.read(self.p + 4)
        self.assertGreater(torch.count_nonzero(confidence).item(), 0)
        self.assertLess(float((error * confidence).abs().max()), 1e-10)

    def test_direction_derivative_matches_finite_difference(self):
        _, slope, _ = self.read(self.p)
        eps = 1e-6
        for i in range(3):
            step = self.j[:, :, i] * eps
            actual = (self.read(self.p + step)[0] - self.read(self.p - step)[0]) / (2 * eps)
            torch.testing.assert_close(actual, slope[:, :, i], rtol=2e-6, atol=1e-7)

    def test_empty_hand_or_missing_wrist_carries_no_weight(self):
        self.hands[0, 0] = np.nan
        self.hands[0, 1] = 0
        self.w[1, 21] = 0
        err, slope, weight = self.read(self.p)
        self.assertTrue(bool(err.isfinite().all() and slope.isfinite().all()))
        self.assertFalse(weight[0].any())
        self.assertFalse(weight[1, 24:].any())
        self.assertTrue(weight[1, :24].any())

    def test_depth_distinguishes_foreshortened_palm(self):
        self.hands[0, 0, :, 2] *= -1
        error, _, confidence = self.read(self.p)
        diff = (error * confidence).abs()
        self.assertGreater(float(diff[0, :24].max()), .1)
        self.assertLess(float(diff[0, 24:].max()), 1e-10)


class PhotographedSmile(unittest.TestCase):
    def setUp(self):
        self.poses = np.array([[.50, -.02, .01], [.63, .08, .01], [.71, .1, .2]])

    def test_scale_translation_and_roll_are_irrelevant(self):
        p = np.zeros((478, 2))
        p[[33, 263, 152, 2, 61, 291, 13, 14]] = [
            [-50, 0], [50, 0], [0, 135], [0, 55], [-30, 78], [30, 78], [0, 79], [0, 87],
        ]
        value = smile_marks(p)
        np.testing.assert_allclose(value, [.6, .0625, .1])
        np.testing.assert_allclose(value, smile_marks((p @ [[.6, .8], [-.8, .6]]) * 3 + 54))

    def test_blend_tracks_the_performers_own_photos_and_stays_inside_them(self):
        x = self.poses
        s = np.repeat([x[0], x[1], (x[1] + x[2]) / 2, x[2], 2 * x[2] - x[0]], 24, axis=0)
        weights = smile_weights(s + [.03, .04, 0], x, 24)
        self.assertIsNotNone(weights)
        np.testing.assert_allclose(weights[12::24], [[0, 0], [1, 0], [.5, .5], [0, 1], [0, 1]], atol=1e-5)
        self.assertTrue((weights >= 0).all())
        self.assertTrue((weights.sum(1) <= 1 + 1e-6).all())

    def test_no_spurious_smile_from_speech_or_turning(self):
        s = np.tile(self.poses[0], (100, 1))
        s[15:30, 2] += .2
        s[38:53, 0] += .2
        s[60:85] = np.nan
        self.assertIsNone(smile_weights(s, self.poses, 24))
        self.assertIsNone(smile_weights(np.full_like(s, np.nan), self.poses, 24))
        self.assertIsNone(smile_weights(s, np.ones_like(self.poses), 24))
