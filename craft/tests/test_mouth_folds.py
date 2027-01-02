"""An expression crease should travel with the tissue that gathers."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from thrum_pipeline.sculpt.joint import mouth_folds as folds
from thrum_pipeline.sculpt.joint.mouth_membrane import Membrane
from thrum_pipeline.sculpt.joint.mouth_patch import Patch
from tests.test_mouth_patch import fixture


def data():
    x, y = np.mgrid[-9:10, -9:10]
    p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    n = len(x)
    a = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
    f = np.concatenate([a[:, None]+row for row in ([0, n, 1], [1, n, n+1])])
    sheet = Membrane(p, f)
    inside = np.max(abs(p), axis=1) < 9
    return sheet, np.flatnonzero(inside)


def fields():
    direction = np.tile([0., 0., 1.], (12, 1))
    normal = np.tile([0., 0., 1.], (12, 4, 1))
    height = np.zeros((12, 4))
    weight = np.ones_like(height)
    colour = np.full((12, 4, 3), [105., 145., 175.])
    kernel = csr_matrix(np.full((4, 4), .25))
    return colour, direction, weight, normal, height, kernel


class Light(unittest.TestCase):
    def test_constant_contrast_and_head_rotation_make_no_fold(self):
        image, view, weight, normal, crown, spatial = fields()
        view[8:] = [.6, 0., .8]
        normal[:, 2] = [.6, 0., .8]
        image[:, 2] -= 18.
        read = folds.read_view(image, view, weight, normal, crown, spatial)
        np.testing.assert_allclose(read.target, 0., atol=1.e-12)
        np.testing.assert_allclose(folds.occlusion([read], normal, crown, spatial, np.ones(4)), 0.)

    def test_occluded_side_and_pigment_changes_do_not_train_the_surface(self):
        image, view, weight, normal, crown, spatial = fields()
        normal[:, 2] = [0., 0., -1.]
        image[8:, 0, 1] = 15.
        read = folds.read_view(image, view, weight, normal, crown, spatial)
        self.assertEqual(read.weight[0, 2], 0.)
        self.assertLess(read.weight[-1, 0], .001)
        self.assertGreater(read.weight[-1, 1], .9)
        normal[:, 2] = [0., 0., 1.]
        self.assertIsNone(folds.read_view(image, -view, weight, normal, crown, spatial))

    def test_fit_does_not_follow_isolated_extreme_measurements(self):
        rng = np.random.default_rng(42)
        gradient = rng.normal(0., .2, (13, 74, 3))
        beta = [.72, .35, .22]
        y = gradient @ beta
        y[::3, 0] = 5.
        y[:, -1] = 50.
        w = np.ones(y.shape)
        w[:, -1] = 0.
        np.testing.assert_allclose(folds.lighting(y, gradient, w), beta, atol=.008)

    def test_light_loss_is_local_and_released_outside_a_valley(self):
        image, view, weight, normal, crown, spatial = fields()
        image[8:, 1:3] *= .83
        crown[8:, 1] = -.28
        crown[8:, 2] = .28
        read = folds.read_view(image, view, weight, normal, crown, spatial)
        loss = folds.occlusion([read], normal, crown, spatial, np.ones(4))
        self.assertGreater(loss[-1, 1], .08)
        self.assertEqual(loss[-1, 2], 0.)
        self.assertEqual(loss[-1, 0], 0.)
        np.testing.assert_allclose(loss[:4], 0., atol=1.e-8)


class Displacement(unittest.TestCase):
    def test_control_region_does_not_include_the_lip(self):
        patch = Patch(*fixture())
        ids, confidence = folds.support(patch, np.full((2, 33), 2.))
        self.assertTrue(len(ids))
        self.assertTrue((abs(patch.p[ids, 1]) > 2.).all())
        self.assertTrue((confidence[abs(patch.x[ids]) < .3] == 0.).all())

    def test_inverse_gradient_recovers_a_depression_and_preserves_boundary(self):
        patch, ids = data()
        p, w = patch.p[ids], patch.mass[ids]
        mid, nearby = (folds.kernel(p, w, width) for width in (2.4, 5.))
        y = p[:, 1]
        height = -.7*np.exp(-.5*((p[:, 0]/3.)**2 + (y/2.)**2))
        # Analytic differential of the Gaussian, projected on an overhead lamp.
        light = .42*height*y/4. + .18*(height-mid @ height)
        target = np.zeros((14, len(ids)))
        target[8:] = light - nearby @ light
        view = folds.View(np.tile([0., 0., 1.], (14, 1)), np.ones_like(target),
                          target, np.array([.65, .42, .18]), target)
        moved, taper = folds.estimate(patch, ids, [view], mid, nearby)
        self.assertLess(moved[-1, np.argmin(height)], -.3)
        self.assertGreater(np.corrcoef(moved[-1], height)[0, 1], .94)
        self.assertLess(taper[0], .3)
        self.assertLess(np.max(abs(moved[-1, taper < .3])), .08)
        np.testing.assert_allclose(np.median(moved[1:6], axis=0), 0., atol=1.e-12)
