"""A change of pace must attach to the stride its destination actually plays."""
import unittest
from types import SimpleNamespace

import numpy as np

from thrum_pipeline.sculpt.joint.mocap.bridge import Walk, _mixed, _stance
from thrum_pipeline.sculpt.joint.mocap.clip import Take

PATCHES = [s + k for s in ("Left", "Right") for k in ("Heel", "Ball", "Toes")]


def steps():
    # Film of two distinct strides. The first is a little shorter. Its right
    # ball never lands, while the second one bears weight on ball and toes.
    on = np.zeros((90, 6), bool)
    on[:14, 1:3] = True
    on[21:32, 5] = True
    on[40:58, 1:3] = True
    on[65:78, 4] = True
    on[66:81, 5] = True
    x = np.arange(len(on)) / len(on) * (2 * np.pi)
    return Walk(Take(np.column_stack([np.cos(x), np.sin(x)]), 60., on, np.array([0., -2.]), True), PATCHES)


class Stride(unittest.TestCase):
    def test_per_stride_exits_follow_both_pictures_and_contact_clock(self):
        walk = steps()
        choices = list(walk.exits("Stop"))
        self.assertEqual(choices[0][2]["strides"], ["Stop", "StopStride2"])
        p = np.linspace(-2.33, 3.87, 293)
        for i, (name, stride, meta) in enumerate(choices):
            np.testing.assert_allclose(stride.at(p), walk.at(p+i), atol=1e-10)
            np.testing.assert_allclose(stride.phase(stride.time(p)), p, atol=1e-10)
            np.testing.assert_array_equal(stride.stands(p), walk.stands(p+i))
            self.assertAlmostEqual(stride.seconds(.5), walk.seconds(.5+i))
        with self.assertRaises(IndexError):
            walk.from_stride(2)

    def test_instant_and_derivative_follow_actual_left_landings(self):
        walk = steps()
        np.testing.assert_allclose(walk.time(np.array([0, .5, 1, 1.5, 2]))*60, [0, 20, 40, 65, 90])
        for p in (0, .2, 1.25, 2.71, 5.3, -.55):
            derivative = (walk.time(p+1e-4) - walk.time(p)) / 1e-4
            self.assertAlmostEqual(walk.seconds(p), derivative)
        self.assertAlmostEqual(walk.seconds(.75), 40/60)
        self.assertAlmostEqual(walk.seconds(1.75), 50/60)

    def test_periodic_pose_including_previous_and_next_strides(self):
        walk = steps()
        p = np.array([-.65, -.02, .04, .47, 1.55, 2.3])
        np.testing.assert_allclose(walk.at(p), walk.at(p, start=6), atol=1e-11)
        np.testing.assert_array_equal(walk.stands(p), walk.stands(p+8))

    def test_second_right_ball_contact_is_in_the_join(self):
        walk = steps()
        self.assertIsNone(_stance(walk)[4])
        self.assertIsNotNone(_stance(walk, 1)[4])
        p = np.linspace(.25, 1.75, 120)
        m = SimpleNamespace(slot={"LeftLeg bend": 0, "RightLeg bend": 1})
        pose, on = _mixed(m, walk, walk, p, np.linspace(0, 1, len(p)), False)
        np.testing.assert_allclose(pose, walk.at(p), atol=1e-10)
        self.assertFalse(on[(p > .55) & (p < .70), 4].any())
        self.assertTrue(on[(p > 1.55) & (p < 1.70), 4].all())

    def test_right_foot_can_roll_over_a_loop_boundary(self):
        walk = steps()
        walk.take.planted[:3, 5] = True
        walk.take.planted[81:, 5] = True
        self.assertLess(_stance(walk, 0)[5][1], .45)
        self.assertGreater(_stance(walk, 1)[5][1], .53)
        self.assertEqual(_stance(walk, 1), _stance(walk, -1))
