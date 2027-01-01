"""Skinning on a generated chain, with no assets or paid services."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.export.reduction import sparse_top, sparse_twists
from thrum_pipeline.export.skinned import Rig
from thrum_pipeline.sculpt.joint.motion_check import Mover


class TwistReduction(unittest.TestCase):
    def setUp(self):
        names = ("Root", "Torso", "Shoulder", "Arm", "GuideA", "GuideB")
        self.rig = Rig("chain", names, np.arange(-1, 5).clip(max=3),
                       np.array([(0, 0, 0), (0, .3, 0), (.05, .6, 0),
                                 (.18, .6, 0), (.18, .6, 0), (.28, .6, 0)]),
                       {4: (np.array([1., 0, 0]), -1.), 5: (np.array([1., 0, 0]), -2/3)})
        self.vertex = np.array([[.175, .526, .026]])
        self.w = np.array([[.06, .33, .34, 0, .13, .14]])

    def reduce(self, points=None, weights=None, budget=4):
        r = self.rig
        return sparse_twists(self.vertex if points is None else points,
                             self.w if weights is None else weights,
                             r.pivot, r.parent, r.twists, budget=budget)

    def test_raise_and_roll_an_arm(self):
        # A torso weight can easily be less than either of two almost redundant helpers.
        r = self.rig
        m = Mover.of(r.names, r.parent, r.pivot)
        weights = np.vstack((self.w, sparse_top(self.w, 4), self.reduce()))
        errors = []
        for i in range(1, 4):
            for axis in np.eye(3):
                q = np.tile([0, 0, 0, 1.], (6, 1))
                q[i] = Rotation.from_rotvec(axis * .9).as_quat()
                R, t = m.pose(r.follow(q), m.offset)
                result = weights @ (R @ self.vertex[0] + t)
                errors.append(np.linalg.norm(result[1:] - result[0], axis=1))
        simple, reduced = np.max(errors, axis=0)
        self.assertGreater(simple, .01)
        self.assertLess(reduced, simple / 4)

    def test_convex_and_idempotent_for_mixed_sizes(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(2081, 3))
        w = rng.uniform(size=(len(v), 6))
        w[0, 1:] = 0
        w[1:30, 2:4] = 0
        w[30:130, 5] = 0
        w /= w.sum(1, keepdims=True)
        for k in (1, 3, 4):
            out = self.reduce(v, w, k)
            self.assertTrue(np.all(out >= 0))
            np.testing.assert_allclose(out.sum(1), 1)
            self.assertLessEqual((out > 0).sum(1).max(), k)
            np.testing.assert_array_equal(out, self.reduce(v, out, k))
            self.assertFalse(np.any(out[w == 0]))

    def test_same_weights_after_translation_and_rotation(self):
        q = Rotation.from_rotvec([.5, 1.2, -.8])
        expected = self.reduce()
        self.rig.pivot = 4 + q.apply(self.rig.pivot)
        self.rig.twists = {k: (q.apply(axis), extra) for k, (axis, extra) in self.rig.twists.items()}
        np.testing.assert_allclose(self.reduce(4 + q.apply(self.vertex)), expected, atol=1e-12)

    def test_invalid_input_fails_before_the_fit(self):
        for bad in (self.w * 0, -self.w, self.w * np.nan):
            with self.assertRaises(ValueError):
                self.reduce(weights=bad)
        self.rig.twists[5] = (np.array([0., 1, 0]), -1)
        with self.assertRaisesRegex(ValueError, "axis"):
            self.reduce()
