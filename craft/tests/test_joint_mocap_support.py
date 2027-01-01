"""Pressure under a planted foot as it leaves the ground."""

import unittest

import torch

from thrum_pipeline.sculpt.joint.mocap.feet import support_step


class RollingSupport(unittest.TestCase):
    def test_pivot_around_heel(self):
        sole = torch.tensor([[[0., 0., 0.], [0., 0., .2]], [[0., 0., 0.], [.01, 0., .2]]], dtype=torch.float64)
        J = torch.zeros(2, 2, 1, 3, dtype=sole.dtype)
        J[:, 1, 0, 1] = 1  # raise the ball of the foot
        belt = torch.zeros(2, dtype=sole.dtype)
        v, a, b = support_step(sole, J, belt)
        self.assertAlmostEqual(float(v[0, 0]), .005)
        self.assertLess(float(a[0, 0, 0]), 0)
        self.assertLess(float(b[0, 0, 0]), 0)
        sole[:, 1, 1] = .04
        self.assertLess(float(support_step(sole, J, belt)[0].abs().max()), 1e-8)

    def test_rolls_with_moving_ground(self):
        belt = torch.tensor([[.012, -.018], [.009, -.012]], dtype=torch.float64)
        ground = torch.vstack([torch.zeros_like(belt[:1]), belt.cumsum(0)])
        points = torch.zeros(3, 5, 3, dtype=belt.dtype)
        points[..., [0, 2]] = ground[:, None, :]
        points[:, 0, 1] = .002
        J = torch.zeros(3, 5, 1, 3, dtype=belt.dtype)
        v, _, _ = support_step(points, J, belt)
        torch.testing.assert_close(v, torch.zeros_like(v))

    def test_derivatives_include_weight_transfer(self):
        generator = torch.Generator().manual_seed(7)
        rand = lambda shape: torch.randn(*shape, generator=generator, dtype=torch.float64)
        points, J, belt = .003 * rand((5, 7, 3)), rand((5, 7, 4, 3)), rand((4, 2)) * .001
        _, before, after = support_step(points, J, belt)
        speed = rand((5, 4))
        change = torch.einsum("fnkc,fk->fnc", J, speed)
        delta = 1e-8
        plus, minus = [support_step(points + change * dx, J, belt)[0] for dx in (delta, -delta)]
        actual = (plus - minus) / (2 * delta)
        predicted = (before @ speed[:-1, :, None] + after @ speed[1:, :, None]).squeeze(-1)
        torch.testing.assert_close(predicted, actual, rtol=1e-7, atol=1e-8)
