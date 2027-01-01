"""A direction belongs to the whole gait. Check the derivative and band solve independently."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.mocap.follow import Follow
from thrum_pipeline.sculpt.joint.mocap.solve import D, Rows


class SequenceRows(unittest.TestCase):
    def test_across_matches_dense_least_squares(self):
        gen = np.random.default_rng(42)
        for shared in (0, 3):
            frames, count = 7, 5
            n = frames*count + shared
            normal = Rows(frames, count, shared)
            hold = np.linspace(.2, 1, count)
            firm = np.full(shared, .25)
            P = np.diag(np.r_[np.tile(hold, frames), firm])
            g = np.zeros(n)
            r, j, s = gen.normal(size=(frames, 2)), gen.normal(size=(frames, 2, count)), gen.normal(size=(frames, 2, shared))
            normal.add("local", torch.tensor(r), torch.tensor(j), torch.ones((frames, 2), dtype=D), torch.tensor(s))
            for i in range(frames):
                a = np.zeros((2, n))
                a[:, i*count:i*count+count] = j[i]
                a[:, frames*count:] = s[i]
                P += a.T @ a
                g += a.T @ r[i]
            for z in range(3):
                a, b, sigma = gen.normal(size=n), float(gen.normal()), .5 + z
                normal.across("camera", b, torch.tensor(a[:frames*count].reshape(frames, count)),
                              torch.tensor(a[frames*count:]), sigma)
                P += np.outer(a, a) / sigma**2
                g += a * b / sigma**2
            x, y = normal.solve(torch.tensor(hold), torch.tensor(firm))
            np.testing.assert_allclose(np.r_[x.numpy().ravel(), y.numpy()], np.linalg.solve(P, -g), atol=1e-10)

    @staticmethod
    def measure(yaw, belt, feet=False):
        names = ("Hips", "Spine2", "LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
        n = len(yaw)
        f = SimpleNamespace(shared=4, F=n, S={"belt": slice(1, 3)},
                            body=SimpleNamespace(at={k: i for i, k in enumerate(names)}),
                            m=SimpleNamespace(reach=torch.ones((len(names), 4), dtype=D)),
                            planted=np.full((n, 6), feet))
        th = torch.zeros((len(yaw), 4), dtype=D)
        th[:, 3] = torch.tensor(yaw, dtype=D)
        v = SimpleNamespace(th=th, belt=torch.tensor(belt, dtype=D))
        eq = Rows(f.F, 4, f.shared)
        axis = torch.zeros((n, 4, 3), dtype=D)
        axis[:, 3, 1] = 1
        pose = {"om": axis, "G": torch.zeros((n, 6, 3, 3), dtype=D), "P": torch.zeros((n, 6, 3), dtype=D)}
        angle = th[:, 3]
        pose["G"][:, :, 0, 2] = angle.sin()[:, None]
        pose["G"][:, :, 2, 2] = angle.cos()[:, None]
        for i, a in ((3, angle + .2), (5, angle - .2)):
            pose["P"][:, i, 0] = a.sin()*.1
            pose["P"][:, i, 2] = a.cos()*.1
        return Follow._heading(f, eq, v, pose), eq

    def test_treadmill_near_angle_wrap_keeps_side_to_side_hip_motion(self):
        cycle = np.radians([174, 178, -178, -174])
        result, rows = self.measure(cycle, [0., 1.], feet=True)
        self.assertEqual(result, {"Hips_deg": 0., "Spine2_deg": 0., "Feet_deg": 0.})
        x, y = rows.solve(torch.ones(4, dtype=D), torch.ones(4, dtype=D))
        self.assertLess(float(x.abs().max()), 1e-12)
        self.assertLess(float(y.abs().max()), 1e-12)

    def test_jacobian_matches_perturbations_of_body_and_belt(self):
        yaw, belt = np.array([-.57, -.52, -.29]), np.array([1.13, -2.42])
        result, eq = self.measure(yaw, belt)
        e, J, S, _ = eq._across[0]
        self.assertLess(abs(result["Hips_deg"]), 2)
        self.assertNotIn("Feet_deg", result)
        for i in range(5):
            dy, db = np.zeros(3), np.zeros(2)
            if i < 3:
                dy[i] = 1e-6
            else:
                db[i-3] = 1e-6
            v = self.measure(yaw + dy, belt + db)[1]._across[0][0]
            slope = J[i, 3] if i < 3 else S[i-2]
            self.assertAlmostEqual((v-e)/1e-6, float(slope), places=6)

    def test_still_or_circular_performance_has_no_linear_heading(self):
        self.assertEqual(self.measure([.2], [0., 0.])[0], {})
        self.assertEqual(self.measure([0., np.pi], [0., -1.])[0], {})
