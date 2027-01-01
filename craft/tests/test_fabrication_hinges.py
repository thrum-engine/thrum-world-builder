import unittest

import numpy as np

from thrum_pipeline.asset.fabrication import Finish
from thrum_pipeline.asset.fabrication.hinges import Hinge, Mechanism


class JointTests(unittest.TestCase):
    def test_signed_rotation_preserves_pins_and_lengths(self):
        for direction in [-1, 1]:
            pivot = np.array([3.0, 1.0, 5.0])
            joint = Hinge(pivot, [0, 3, 0], direction * np.pi / 2)
            xyz = np.array([[3.0, 1.0, 7.0], [3.0, 5.0, 5.0]])
            for t in (0, 0.001, 0.5, 0.999, 1):
                rotated = joint.apply(xyz, t)
                np.testing.assert_allclose(rotated[1], xyz[1], atol=1e-10)
                np.testing.assert_allclose(
                    np.linalg.norm(rotated[0] - rotated[1]), np.sqrt(20)
                )
            np.testing.assert_allclose(
                joint.apply(xyz[0], 1), [3 + direction * 2, 1, 5]
            )

    def test_one_leaf_moves_once_while_glass_and_inner_trim_follow(self):
        from thrum_pipeline.asset.fabrication.assembly import Assembly

        frame = Mechanism("Test case")
        finish = Finish("Steel")
        frame.box(finish, (0, 0, 0), (1, 1, 1))
        frame.inside.box(finish, (0, 0.1, 0), (0.1, 0.1, 0.1))
        leaf = frame.leaf("cover", "Lid", [0, 0.5, 0.5], [1, 0, 0], np.pi / 2)
        leaf.box(finish, (0, 0.6, 0.0), (1, 0.1, 1))
        leaf.inside.box(finish, (0, 0.55, -0.1), (0.1, 0.04, 0.1))

        def mesh(a):
            return next(iter(a.batches()))[1]

        for t in [0, 0.23, 1]:
            expected = frame.frame()
            expected.join(leaf.local(), leaf.hinge.pivot, leaf.hinge.rotation(t).T)
            visible = mesh(frame.sample({"cover": t}))
            np.testing.assert_allclose(visible[0], mesh(expected)[0], atol=1e-6)
            self.assertEqual(len(visible[-1]), 48)
            self.assertEqual(
                len(mesh(frame.sample({"cover": t}, details=False))[-1]), 24
            )
            self.assertIsInstance(expected, Assembly)
        with self.assertRaises(ValueError):
            frame.leaf("cover", "Other", [1, 0, 0], [1, 0, 0], 1)
        with self.assertRaises(KeyError):
            frame.sample({"invented": 1})

    def test_knuckle_swing_then_lift(self):
        from thrum_pipeline.asset.fabrication.hinges import Turn

        joint = Hinge(
            [0, 2, 0], [-1, 0, 0], np.pi / 2, pre=Turn([0, 1, 0], np.pi / 2, end=0.3)
        )
        np.testing.assert_allclose(joint.apply([0, 2, 1], 0.3), [1, 2, 0], atol=1.0e-7)
        np.testing.assert_allclose(joint.apply([0, 2, 1], 1.0), [0, 3, 0], atol=1.0e-7)
        np.testing.assert_allclose(joint.apply([0, 2, 0], 0.72), [0, 2, 0], atol=1.0e-7)
        np.testing.assert_allclose(
            joint.rotation(0.3 - 1.0e-5), joint.rotation(0.3 + 1.0e-5), atol=1.0e-7
        )
        with self.assertRaises(ValueError):
            Hinge([0, 2, 0], [-1, 0, 0], 1, pre=Turn([0, 1, 0], 1.0))
        with self.assertRaises(ValueError):
            Turn([0, 1, 0], 1.0, start=0.3, end=0.3)

    def test_continuous_drives_are_separate_from_user_stops(self):
        a = Mechanism("clock")
        m = Finish("metal")
        a.box(m, (0, 0, 0), (1, 1, 1))
        gear = a.spindle("gear", "Idler", [0.0, 1.0, 0.0], [0, 1, 0], -0.5)
        gear.box(m, (1.0, 1.0, 0.0), (0.1, 0.1, 0.1))
        self.assertAlmostEqual(gear.phase(np.pi), 0.75)
        pts = next(iter(a.sample(drive=np.pi).batches()))[1][0]
        np.testing.assert_allclose(pts[-24:].mean(0), [0, 1, 1], atol=1.0e-6)
        self.assertEqual(len(next(iter(a.sample(details=False).batches()))[1][-1]), 12)
        with self.assertRaises(ValueError):
            a.leaf("gear", "Door", [0, 0, 0], [1, 0, 0], 1.0)
        with self.assertRaises(ValueError):
            a.spindle("stuck", "Idler", [0, 1, 0], [0, 1, 0], 0.0)

    def test_refuse_invalid_lines_and_poses(self):
        for axis in [[0, 0, 0], [float("inf"), 2, 3], [2]]:
            with self.assertRaises(ValueError):
                Hinge([0, 0, 0], axis, 1)
        for f in [-1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                Hinge([0, 0, 0], [1, 0, 0], 1).pose(f)
