"""Anatomical continuity and orientation of the measured lip patch."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.mouth_membrane import (
    Membrane, largest_slope, project_gradients, rotations,
)


def tissue():
    # Narrow triangles at a mouth corner need the same constraint as
    # large ones even though they have very little integrated area.
    x, y = np.meshgrid([0., .04, 1., 2.8], [0., .7, 2.])
    p = np.column_stack((x.ravel(), y.ravel(), .17*(x*y).ravel()))
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.concatenate([a[:, None] + b for b in ((0, 1, 4), (5, 4, 1))])
    return p, f


class MembraneTest(unittest.TestCase):
    def test_exact_tangential_derivative(self):
        p, f = tissue()
        s = Membrane(p, f)
        a, b, c = p[f].transpose(1, 0, 2)
        n = np.cross(b-a, c-a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        expected = np.eye(3) - n[:, :, None]*n[:, None, :]
        got = (s.gradient @ p).reshape(-1, 3, 3)
        np.testing.assert_allclose(got, expected, atol=1e-12)
        np.testing.assert_allclose(s.slope @ np.ones(len(p)), 0., atol=1e-12)

    def test_rigid_pose_has_no_internal_force(self):
        p, f = tissue()
        s = Membrane(p, f)
        turn = Rotation.from_rotvec([.2, -.15, .12]).as_matrix()
        target = p @ turn.T + [.75, -3., 1.]
        residual = s.penalty @ (target-p) - s.bending(target)
        np.testing.assert_allclose(residual, 0., atol=1e-10)
        np.testing.assert_array_equal(s.constrain(target-p), target-p)

    def test_no_contact_across_gap(self):
        p, f = tissue()
        s = Membrane(np.vstack([p, p + (0., 0., .02)]), np.vstack([f, f+len(p)]))
        delta = np.zeros_like(s.p)
        delta[:len(p)] = [.12, 3., 1.]
        delta[len(p):] = [-.02, -4., 1.]
        np.testing.assert_allclose(s.constrain(delta), delta)
        delta[0, 0] += .2
        limited = s.constrain(delta)
        np.testing.assert_allclose(limited[len(p):], delta[len(p):], atol=1e-8)
        self.assertLess(largest_slope(s.slope @ limited), 1.)

    def test_local_turn_and_inbetweens(self):
        p, f = tissue()
        s = Membrane(p, np.vstack((f, [1, 1, 3])))
        delta = np.zeros_like(p)
        delta[0, 0] = .16
        delta[3, 1] = 1.2
        self.assertGreater(largest_slope(s.slope @ delta), 1.)
        a, b = s.constrain(delta), s.constrain(-delta)
        def normal(x):
            q, r, t = x[f].transpose(1, 0, 2)
            return np.cross(r-q, t-q)
        before = normal(p)
        for t in np.linspace(0, 1, 11):
            field = (1-t)*a + t*b
            self.assertLess(largest_slope(s.slope @ field), 1.)
            self.assertTrue(((normal(p+field)*before).sum(1) > 0).all())

    def test_updates_invariant_under_change_of_camera(self):
        p, f = tissue()
        turn = Rotation.from_rotvec([1.37, -.42, .62]).as_matrix()
        delta = np.zeros_like(p)
        delta[0] = [.13, -.1, .2]
        result = Membrane(p, f).constrain(delta)
        other = Membrane(p @ turn.T, f).constrain(delta @ turn.T)
        np.testing.assert_allclose(result, other @ turn, atol=1e-7)

    def test_nearest_rotation_and_projection(self):
        q = rotations(np.array([np.diag([-2., 1., .01])]))
        np.testing.assert_allclose(np.linalg.det(q), 1.)
        a = np.array([[.3, .1, 0.], [0., 0., 0.], [0., 2., 0.], [.7, 0., 0.]])
        b = project_gradients(a, .8)
        np.testing.assert_allclose(b[:2], a[:2])
        np.testing.assert_allclose(b[2:], [[0., .8, 0.], [.7, 0., 0.]])
        self.assertAlmostEqual(largest_slope(b), .8)
        self.assertEqual(a[2, 1], 2.)

    def test_invalid_patch(self):
        p, f = tissue()
        for bad in (f*0, f-1, f.astype(float), f+2, f[:, 1:]):
            with self.assertRaises(ValueError):
                Membrane(p, bad)
        s = Membrane(p, f)
        with self.assertRaises(ValueError):
            s.constrain(p, bound=1.1)
        with self.assertRaises(ValueError):
            s.constrain(np.full_like(p, np.nan))
