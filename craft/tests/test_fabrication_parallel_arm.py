import unittest
import numpy as np
from thrum_pipeline.asset.fabrication.parallel_arm import ParallelLinks, arc_offset


class ArmTests(unittest.TestCase):
    def make(self, s):
        return ParallelLinks(
            (s * 0.79, 0.42, -0.8),
            0.3,
            0.14,
            0.08,
            0.72,
            -0.16,
            (s * 0.31, 0.91, -0.92),
        )

    def test_closed_chain_and_motion_ratio(self):
        for s in (-1, 1):
            limb = self.make(s)
            for roll in (-0.24, 0.0, 0.24):
                for pitch in (-0.17, 0.0, 0.17):
                    y = (
                        0.42
                        + s * 0.79 * roll
                        + 0.8 * pitch
                        + np.linspace(-0.19, 0.14, 26)
                    )
                    delta = limb.offset(y, pitch, roll, 0.31)
                    for upper in (True, False):
                        v = limb.pickup(delta, upper) - limb.anchor(upper)
                        np.testing.assert_allclose(
                            np.linalg.norm(v, axis=-1), limb.span, atol=1.0e-11
                        )
                    x, h, z = (limb.centre + delta).T
                    np.testing.assert_allclose(
                        0.31
                        + np.cos(pitch) * (np.sin(roll) * x + np.cos(roll) * (h - 0.31))
                        - np.sin(pitch) * z,
                        y,
                        atol=1.0e-10,
                    )
                    np.testing.assert_allclose(
                        limb.eye(delta) - limb.eye(np.zeros(3)),
                        delta * 0.72,
                        atol=1.0e-12,
                    )
                    np.testing.assert_allclose(
                        np.sin(limb.angle(delta)), delta[:, 1] / limb.span, atol=1.0e-11
                    )

    def test_mirror_and_zero(self):
        l, r = self.make(-1), self.make(1)
        np.testing.assert_array_equal(l.offset(0.42, 0.0, 0.0, 0.42), np.zeros(3))
        np.testing.assert_allclose(
            l.offset(0.31, 0.12, -0.01, 0.42) * np.array([-1, 1, 1]),
            r.offset(0.31, 0.12, 0.01, 0.42),
        )
        self.assertAlmostEqual(r.rest_length, l.rest_length)
        self.assertGreater(l.rest_length, 0.0)

    def test_controls_respect_end_of_arc(self):
        np.testing.assert_allclose(arc_offset(0.25, -2.0, 0.0, 1.0), [-0.25, -0.25])
        np.testing.assert_allclose(arc_offset(0.25, 0.6, 0.0, 0.0), [0.0, 0.0])
        with self.assertRaises(ValueError):
            arc_offset(0.0, 0.6, 0.0, 1.0)
        with self.assertRaises(ValueError):
            ParallelLinks((0.5, 0.4, 0.3), 0.4, 0.2, 0.08, 0.5, 0.1, (0.3, 0.78, 0.3))
