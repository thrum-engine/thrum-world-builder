"""Contact, occlusion and pose constraints in the actor's dental fit."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint import mouth_teeth as mt
from thrum_pipeline.sculpt.joint.mouth_contact import clearance


class CrownContact(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[0., 0., 0.], [-1., -1., 0.], [-1., 1., 1.], [-1., 1., -1.]])
        self.b = np.array([[1., 1., -1.], [1., -1., -1.], [1., 0., 1.], [2., 0., 0.]])
        self.direction = np.array([1., 0., 0.])

    def test_signed_contact_and_crossing(self):
        for distance in (1., 0., -.2):
            b = self.b + (distance-1.)*self.direction
            plane = clearance(self.a, b, self.direction)
            self.assertAlmostEqual(plane.distance, distance)
            np.testing.assert_allclose(plane.normal, self.direction, atol=1.e-10)
            np.testing.assert_allclose(plane.second @ b - plane.first @ self.a,
                                       plane.distance*plane.normal, atol=1.e-10)
            for w in (plane.first, plane.second):
                self.assertAlmostEqual(w.sum(), 1.)
                self.assertGreaterEqual(w.min(), 0.)

    def test_separating_plane_handles_a_staggered_arch(self):
        b = self.b + [-1.25, 0., 1.8]
        plane = clearance(self.a, b, self.direction)
        self.assertGreater(plane.distance, 0.)
        projected = (b @ plane.normal).min() - (self.a @ plane.normal).max()
        self.assertAlmostEqual(projected, plane.distance)
        # A check of only extrema would have reported penetration.
        self.assertLess(b[:, 0].min(), self.a[:, 0].max())

    def test_rotated_and_translated_in_the_mouth(self):
        R = Rotation.from_rotvec([.2, -.1, .3]).as_matrix()
        p = self.a @ R.T + [3., 1500., 127.]
        q = self.b @ R.T + [3., 1500., 127.]
        plane = clearance(p, q, R @ self.direction)
        self.assertAlmostEqual(plane.distance, 1.)
        np.testing.assert_allclose(plane.normal, R @ self.direction, atol=1.e-10)

    def test_invalid_inputs(self):
        for a, b, d in ((self.a[:2], self.b, self.direction), (self.a, self.b, np.zeros(3)),
                        (self.a, self.b, [0., np.inf, 0.]), (self.a*np.nan, self.b, self.direction)):
            with self.assertRaises(ValueError):
                clearance(a, b, d)


class PoseDerivative(unittest.TestCase):
    def test_rotation_vector_increments(self):
        def place(a, p):
            return Rotation.from_rotvec(np.deg2rad(a)).apply(p)
        for degrees in (np.zeros(3), np.array([13., -15., 4.]), np.array([.0001, .0002, -.0003])):
            jac = mt.rotation_jacobian(degrees)
            p, normal = np.array([1., 1.5, 5.]), np.array([1.3, .7, -.2])
            row = np.deg2rad(np.cross(place(degrees, p), normal)) @ jac
            for i, diff in enumerate(1.e-4*np.eye(3)):
                finite = normal @ (place(degrees+diff,p)-place(degrees-diff,p)) / 2.e-4
                self.assertAlmostEqual(finite, row[i], places=9)
