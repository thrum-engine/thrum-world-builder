"""A change in the photographed slope should change geometry, not pigment."""
from types import SimpleNamespace
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_roll as roll
from thrum_pipeline.sculpt.joint.mouth_patch import Patch
from thrum_pipeline.sculpt.joint.speech import lip_prior
from tests.test_mouth_patch import fixture, row, observations


def portrait():
    return SimpleNamespace(
        weights=np.ones(6)/1.5, map=np.ones((6, 3))*.37, dome=np.vstack([np.eye(3), -np.eye(3)]),
        direct=np.array([.88, 1., .78]), direction=np.array([0., .6, .8]), width=.18,
    )


def capture():
    patch = Patch(*fixture())
    count = 15
    frames = np.full((count, 72, 196, 3), [89, 113, 165], np.uint8)
    view = np.tile([[4., 0, 0, 98], [0, -4., 0, 36], [0, 0, -.001, 1.]], (count, 1, 1))
    measured = observations()
    measured.pixels_per_mm = np.full(count, 4.)
    measured.camera = np.tile(measured.camera, (count, 1))
    measured.curve = np.tile(measured.curve, (count, 1))
    track = np.tile(row(), (count, 1))
    return (patch, np.full((2, 33), 7.), portrait(), measured, (frames, np.zeros(2)),
            view, track, np.zeros((count, *patch.p.shape)))


class Direction(unittest.TestCase):
    def test_isotropic_light_has_no_preferred_slope(self):
        room = portrait()
        room.direct[:] = 0.
        value, gradient = roll.irradiance(room, np.eye(3))
        np.testing.assert_allclose(np.exp(value), .37)
        np.testing.assert_allclose(gradient, 0., atol=1.e-12)

    def test_oblique_gradient_matches_reprojection(self):
        patch, pigment, room, *_ = capture()
        rng = np.random.default_rng(42)
        points = patch.p + rng.normal(0., .24, patch.p.shape)
        ids = np.arange(2, len(points), 3)
        basis = roll.controls(patch, *roll.chart(patch, pigment))
        ray = np.array([-.05, .13, 1.])
        coefficients = rng.normal(0., .21, basis.shape[1])
        direction = (basis @ coefficients)[:, None]*ray

        def light(p):
            return roll.irradiance(room, lip_prior.normals(p, patch.faces)[ids])

        _, gradient = light(points)
        change = roll.derivative(patch, ids, basis)(points, ray, gradient)
        plus, minus = [light(points + sign*1.e-5*direction)[0] for sign in (1, -1)]
        np.testing.assert_allclose(change @ coefficients, (plus-minus)/2.e-5, atol=1.e-8)

    def test_stationary_pigment_and_unseen_samples_do_not_move(self):
        sample = capture()
        frames = sample[4][0]
        frames[:, :, :98] = [120, 140, 171]
        np.testing.assert_allclose(roll.fit(*sample), 0., atol=1.e-11)
        frames[8:] = [130, 165, 205]
        sample[5][8:, 0, 3] += 300.
        np.testing.assert_allclose(roll.fit(*sample), 0., atol=1.e-11)

    def test_pressed_lip_can_turn_toward_light_without_lifting(self):
        sample = capture()
        patch = sample[0]
        sample[4][0][8:, :30] = [119, 147, 204]
        delta = roll.fit(*sample)
        np.testing.assert_allclose(delta[:, :, :2], 0.)
        np.testing.assert_allclose(delta[:3], 0., atol=1.e-8)
        top = (patch.p[:, 1] > 2.) & (abs(patch.x) < .6)
        n = lip_prior.normals(patch.p+delta[-1], patch.faces)
        self.assertGreater(np.median(n[top, 1]), .01)
        self.assertLess(np.max(abs(delta)), 2.)

    def test_empty_signal_leaves_fit_unchanged(self):
        sample = capture()
        sample[4][0][:] = 0
        np.testing.assert_array_equal(roll.fit(*sample), 0.)
