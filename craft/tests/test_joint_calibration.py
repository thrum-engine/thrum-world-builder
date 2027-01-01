"""Numerical rig calibration on independent draws of the parametric body. No character files required."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.actor import rig_for
from thrum_pipeline.sculpt.joint.softbody.subject import JOINT_FIT, fit_joints, topology


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.top = topology()
        cls.skin = cls.top.skin
        names = [cls.skin.adapter.identity_names[i] for i in cls.skin.identity]
        cls.indices = [k for k, n in enumerate(names) if "body" in n.lower()][:20]

    def model(self, seed):
        beta = torch.zeros(len(self.skin.identity))
        beta[self.indices] = torch.from_numpy(np.random.default_rng(seed).normal(size=len(self.indices)).astype(np.float32))
        x, joints = self.skin.rest(beta)
        p = joints.numpy().astype(float)
        return SimpleNamespace(beta=beta), x.numpy().astype(float), np.vstack((p, p[self.top.at["Head"]]))

    def test_joints_already_predicted_for_a_body_stay_put(self):
        initial = self.top.pivot.copy()
        for seed in range(5):
            _, x, pivot = self.model(seed)
            centers, _ = fit_joints(self.top, x, x, pivot)
            np.testing.assert_allclose(centers, pivot, atol=1e-8)
        np.testing.assert_array_equal(initial, self.top.pivot)

    def test_carry_a_local_elbow_but_not_its_wrist_or_the_opposite_arm(self):
        _, x, pivot = self.model(55)
        k = self.top.at["LeftForeArm"]
        active = (4 * self.top.w[:, self.top.parent[k]] * self.top.w[:, k]) > .3
        y = x.copy()
        y[active, 2] += .005
        p, _ = fit_joints(self.top, x, y, pivot)
        self.assertAlmostEqual(float(p[k, 2] - pivot[k, 2]), .005, delta=.0003)
        anchored = [self.top.at[n] for n in ("RightForeArm", "LeftHand", "Head", "Jaw", "RightUpLeg", "LeftFoot")]
        np.testing.assert_allclose(p[anchored], pivot[anchored], atol=1e-8)

    def test_export_preserves_skin_mass_and_attachment_weights(self):
        st, x, _ = self.model(20)
        orig, old = rig_for(self.skin, st)
        deform = x.copy()
        deform[:, 1] *= 1.01
        rig, weight = rig_for(self.skin, st, deform)
        self.assertEqual(rig.extras["thrumJointFit"], JOINT_FIT)
        self.assertEqual(orig.names, rig.names)
        for i, n in enumerate(rig.names):
            if n in ("Head", "EyeLeft", "EyeRight", "Jaw"):
                np.testing.assert_allclose(orig.pivot[i], rig.pivot[i], atol=1e-12)
                np.testing.assert_array_equal(old[:, i], weight[:, i])
            if "ToeBase" in n or ("Hand" in n and not n.endswith("Hand")):
                np.testing.assert_array_equal(old[:, i], weight[:, i])
        np.testing.assert_allclose(weight.sum(1), old.sum(1), atol=1e-8)
        self.assertTrue(np.all(weight >= 0))
        for j, (axis, correction) in rig.twists.items():
            self.assertAlmostEqual(float(np.linalg.norm(axis)), 1.0, places=7)
            self.assertLess(correction, 0)
            self.assertTrue(rig.names[j].startswith(rig.names[rig.parent[j]] + 'Twist'))

    def test_distal_and_intermediate_joints_follow_their_own_digit(self):
        _, x, pivot = self.model(55)
        k = [self.top.at[f"LeftHandIndex{n}"] for n in (1, 2, 3, 4)]
        selected = self.top.w[:, k].sum(1) > 0.05
        q = self.top.at["LeftHandPinky4"]
        y = x.copy()
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        transform = lambda v: (v - pivot[k[0]]) @ rotation * 1.05 + pivot[k[0]] + [.003, -.004, .002]
        y[selected] = transform(x[selected])
        p, _ = fit_joints(self.top, x, y, pivot)
        np.testing.assert_allclose(p[k], transform(pivot[k]), atol=1e-7)
        np.testing.assert_allclose(p[q], pivot[q], atol=1e-8)

    def test_rejects_mismatched_data_before_export(self):
        _, x, pivot = self.model(7)
        with self.assertRaises(ValueError):
            fit_joints(self.top, x, x[:-1], pivot)
        bad = x.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_joints(self.top, x, bad, pivot)
