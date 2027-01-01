"""Camera-relative material motion without any model or film files."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.speech import aperture as cap
from thrum_pipeline.sculpt.joint.speech.lip_motion import relative


class LipMotionTests(unittest.TestCase):
    def setUp(self):
        self.rest = slice(0, 2)
        x = np.linspace(-.025, .025, cap.COUNT)
        line = np.stack((x, .003 * np.sin(x * 150), -.009 * (x / .025)**2), axis=-1)
        self.rim = np.stack((line, line))
        self.pose = np.zeros((1,) + self.rim.shape)
        self.pose[0, :, :, :2] = [.002, .003]
        model = patch.object(cap, "rim", return_value=(self.rim, np.zeros_like(self.pose), self.pose))
        model.start()
        self.addCleanup(model.stop)
        self.track = dict(beta=np.zeros(1), psi=np.zeros((4, 1)),
                          turn=Rotation.from_euler("xyz", [[0, 0, 0]] * 2 + [[6, -12, 4], [-7, 9, -4]], degrees=True).as_matrix(),
                          place=np.array([[0., 0., 1.]] * 2 + [[.09, -.04, 1.15], [-.08, .02, .94]]),
                          size=(700, 500), focal=1200.)
        self.scale = 1.25

    def observed(self):
        # Independent pixel observations. Look down the current camera
        # and mark the same line and the two edges 5 and 7 mm away.
        xy, unit, down, right = cap.projection(self.track)
        rays = cap.ray_interval(xy, unit)
        values = np.zeros((len(xy), cap.WITH_RAYS))
        values[:, :3] = down
        values[:, 75:78] = right
        values[:, 78:80] = rays
        values[:, 80] = 1
        values[:, 82] = 1
        values[:, -2:] = rays
        for i, p in enumerate(xy.mean(1)):
            x, y = ((p - p[cap.CENTRE]) / unit[i]).T
            line = np.interp(np.linspace(x[0], x[-1], cap.COUNT), x, y)
            values[i, 42:75] = line
            border = np.linspace(0, cap.COUNT-1, cap.BORDER+2)[1:-1]
            outer = np.interp(border, np.arange(cap.COUNT), line) - line[cap.CENTRE]
            values[i, 83:101] = np.r_[outer - 5., outer + 7.]
        return cap.on_actor(values, self.scale, np.eye(3))

    def test_turn_nod_roll_and_dolly_do_not_move_any_rim(self):
        a = self.observed()
        out = relative(a, self.track, self.scale, self.rest)
        self.assertEqual(out.shape, (4, cap.WITH_MOTION))
        np.testing.assert_array_equal(out[:, :cap.WITH_RAYS], a)
        np.testing.assert_array_equal(out[:, cap.WITH_RAYS], 1.)
        np.testing.assert_allclose(out[:, cap.WITH_RAYS+1:], 0., atol=1e-10)

    def test_head_space_slide_and_a_separate_upper_roll(self):
        self.track["turn"][:] = np.eye(3)
        self.track["place"][:] = [0., 0., 1.]
        self.rim[:, :, 2] = 0.
        self.track["psi"][2:] = 1.
        a = self.observed()
        a[2:, 83:92] -= .61
        out = relative(a, self.track, self.scale, self.rest)
        np.testing.assert_allclose(out[2:, 104], 2.5)
        np.testing.assert_allclose(out[2:, 105], 3.75)
        np.testing.assert_allclose(out[2:, 106:108], 0., atol=1e-10)
        np.testing.assert_allclose(out[2:, 108:141], 3.75)
        np.testing.assert_allclose(out[2:, 141:150], 3.75 - .61)
        np.testing.assert_allclose(out[2:, 150:], 3.75)

    def test_missing_outer_observation_does_not_inflate_a_lip(self):
        a = self.observed()
        a[:2, 82:101] = 0
        out = relative(a, self.track, self.scale, self.rest)
        np.testing.assert_array_equal(out[:, 82], 0.)
        np.testing.assert_array_equal(out[:, 141:], 0.)
        self.assertTrue((a[2:, 82] == 1.).all())
        a = self.observed()
        a[2, 82:101] = 0.
        out = relative(a, self.track, self.scale, self.rest)
        np.testing.assert_array_equal(out[2, 141:], 0.)

    def test_pack_retimes_motion_once_without_invalidating_ray_checks(self):
        a = relative(self.observed(), self.track, self.scale, self.rest)
        time = np.arange(4) * .1
        row = dict(film="take", **cap.pack(a, time))
        got = cap.transfer(row, {"film": "take"}, (2*time, time))
        np.testing.assert_allclose(np.array(got["mouth"])[:, 0], 2*time)
        np.testing.assert_array_equal(np.array(got["mouth"])[:, 1:], a.round(4))
        for column in (101, 102, 103):
            broken = a.copy()
            broken[1, column] = 0.
            with self.assertRaises(ValueError):
                cap.pack(broken, time)
        with self.assertRaises(ValueError):
            cap.on_actor(a, self.scale, np.eye(3))

    def test_reject_incomplete_or_impossible_data(self):
        a = self.observed()
        with self.assertRaises(ValueError):
            relative(a[:-1], self.track, self.scale, self.rest)
        with self.assertRaises(ValueError):
            relative(a, self.track, self.scale, slice(5, 6))
        self.track["place"][2, 2] = 0.
        with self.assertRaises(ValueError):
            relative(a, self.track, self.scale, self.rest)
