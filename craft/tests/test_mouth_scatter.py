"""Cross section, coverage and jaw-space invariants of fitted enamel."""
import unittest

import numpy as np
from thrum_pipeline.sculpt.joint.mouth_scatter import SPREAD, surfaces


def layers(distance=SPREAD):
    # Two equal parallel equilateral triangles centered on the axis.
    # A vertex on one side has the same distances to the other two
    # vertices on that side as to their images apart from the depth.
    face = SPREAD * np.array([[-1., 0, 6], [1., 0, 6], [0, np.sqrt(3), 6]])
    points = np.vstack([face, face - [0., 0., distance]])
    normals = np.repeat([[0., 0., 1.], [0., 0., -1.]], 3, 0)
    faces = np.array([[0,1,2], [3,5,4]])
    return points, normals, faces, np.full(len(points), 11), np.zeros(2)


class Diffusion(unittest.TestCase):
    def test_one_wall_gets_light_from_the_other(self):
        front, back = surfaces(*layers())
        # Equal samples on opposite sides have equal lateral weights.
        # Only attenuation over the thickness separates their responses.
        np.testing.assert_allclose(front[:3, 3], 1/(1+np.exp(-1)))
        np.testing.assert_allclose(front[:3, 3], back[3:, 3])
        np.testing.assert_allclose(front[:, 3] + back[:, 3], 1)
        np.testing.assert_allclose(front[:, 2], 1)
        np.testing.assert_allclose(back[:, 2], -1)
        thick = surfaces(*layers(4*SPREAD))[1]
        np.testing.assert_allclose(thick[:3, 3], 1/(1+np.exp(4)))

    def test_neighbours_and_gums_do_not_share_enamel(self):
        p, n, f, labels, axis = layers()
        labels[3:] = 12
        outer, inner = surfaces(p, n, f, labels, axis)
        np.testing.assert_array_equal(inner[:3], 0)
        np.testing.assert_array_equal(outer[3:], 0)
        labels[3:] = 0
        np.testing.assert_array_equal(surfaces(p, n, f, labels, axis)[1], 0)

    def test_equal_walls_exchange_light_according_to_their_distance(self):
        # Each parallel face has unit integral before depth attenuation.
        # Sample size covers over six spread lengths in every direction.
        steps = 33
        u = np.linspace(-6, 6, steps)
        x, y = np.meshgrid(u, u)
        n = len(x.ravel())
        plane = SPREAD * np.column_stack([x.ravel(), y.ravel(), np.repeat(30., n)])
        p = np.vstack([plane, plane - [0, 0, SPREAD]])
        normal = np.repeat([[0., 0., 1.], [0., 0., -1.]], n, 0)
        index = np.arange(n).reshape(steps, steps)[:-1, :-1].ravel()
        f = np.concatenate([index[:, None]+ids for ids in ((0,1,steps), (steps+1,steps,1))])
        triangles = np.vstack([f, f[:, ::-1]+n])
        outer, inner = surfaces(p, normal, triangles, np.full(2*n, 31), np.zeros(2))
        centre = n // 2
        self.assertAlmostEqual(inner[centre, 3], 1/(np.e+1), delta=.015)
        self.assertAlmostEqual(outer[n+centre, 3], inner[centre, 3], places=6)

    def test_no_preferred_camera_or_character_size(self):
        p, n, f, labels, axis = layers()
        turn = np.array([[0, 0, -1.], [0, 1., 0], [1., 0, 0]])
        first = surfaces(p, n, f, labels, axis)
        second = surfaces(2*p@turn+[.5, 1., .7], n@turn, f, labels, [.5, .7], spread=2*SPREAD)
        for a,b in zip(first, second, strict=True):
            np.testing.assert_allclose(a[:, :3]@turn, b[:, :3])
            np.testing.assert_allclose(a[:, 3], b[:, 3])

    def test_lateral_footprint_with_unequal_patches(self):
        p, n, f, labels, origin = layers()
        # The farther triangle has a quarter of the area. Its three
        # vertices are at different lateral distances from the exit.
        p[3:, :2] *= .5
        a, b = surfaces(p, n, f, labels, origin)
        front = 1 + 2*np.exp(-2.)
        back = .25*np.exp(-1.) * (np.exp(-.125) + np.exp(-1.125) + np.exp(-.875))
        np.testing.assert_allclose(b[0, 3]/a[0, 3], back/front, rtol=2.e-6)

    def test_contact_filters_incident_not_exit_area(self):
        p, n, f, labels, origin = layers()
        cap = np.zeros((len(p), 4))
        cap[3:, :3] = n[3:]
        cap[3:, 3] = .5
        a, b = surfaces(p, n, f, labels, origin)
        outer, inner = surfaces(p, n, f, labels, origin, adjacent=cap)
        # Half of a hemisphere in solid angle projects to 75% of a disk.
        np.testing.assert_allclose(inner[:, 3]/outer[:, 3], .25*b[:, 3]/a[:, 3], rtol=2.e-6)
        np.testing.assert_allclose(outer[:, 3]+inner[:, 3], 1.)
        cap[3:, :3] *= -1
        for before, after in zip((a, b), surfaces(p, n, f, labels, origin, adjacent=cap)):
            np.testing.assert_allclose(before, after)

    def test_narrow_rim_does_not_replace_the_two_broad_surfaces(self):
        p, n, f, labels, origin = layers()
        # A third patch tangent to the arch direction, midway between them.
        x = np.concatenate((p, (p[:3]+p[3:])*.5))
        normal = np.concatenate((n, np.tile((1., 0., 0.), (3,1))))
        a, b = surfaces(x, normal, np.vstack((f, [6, 7, 8])), np.full(9,11), origin)
        np.testing.assert_allclose(a[:, :2], 0., atol=1.e-6)
        np.testing.assert_allclose(b[:, :2], 0., atol=1.e-6)
        np.testing.assert_allclose(a[6:, 3], .5)
        np.testing.assert_allclose(b[6:, 3], .5)

    def test_covered_and_invalid_contact(self):
        p, n, f, labels, origin = layers()
        cap = np.c_[n, np.ones(len(p))]
        for a, b in zip(surfaces(*layers()), surfaces(*layers(), adjacent=cap)):
            np.testing.assert_allclose(a, b)
        for bad in (cap[1:], cap[:, :3], cap*2, cap+np.nan):
            with self.assertRaises(ValueError):
                surfaces(*layers(), adjacent=bad)

    def test_invalid_inputs(self):
        p, n, f, labels, axis = layers()
        for d in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                surfaces(p, n, f, labels, axis, spread=d)
        for bad in [f-1, f+1, f[:, :2], f.astype(float)]:
            with self.assertRaises(ValueError):
                surfaces(p, n, bad, labels, axis)
        p[0, 2] = np.nan
        with self.assertRaises(ValueError):
            surfaces(p, n, f, labels, axis)


class Contact(unittest.TestCase):
    def test_solid_angle_of_square_and_axis(self):
        from scipy.spatial import ConvexHull
        from itertools import product
        from thrum_pipeline.sculpt.joint.mouth_scatter import _outline
        cube = np.array(list(product([-1., 1.], repeat=3)))
        eyes = np.array([[0., 0., 2.], [0., 0., 3.], [-2., 0., 0.]])
        cap = _outline(eyes, ConvexHull(cube))
        np.testing.assert_allclose(cap[:, :3], [[0.,0.,-1.], [0.,0.,-1.], [1.,0.,0.]], atol=1e-10)
        # One of the six equal faces of a unit cube seen from its centre
        # occupies one third of a hemisphere.
        np.testing.assert_allclose(cap[[0,2], 3], 1./3., atol=1e-10)
        np.testing.assert_allclose(cap[1, 3], 2./np.pi*np.arctan(1./np.sqrt(24.)), atol=1e-10)
        self.assertTrue(np.all(_outline(np.zeros((1,3)), ConvexHull(cube)) == 0))

    def test_adjacent_is_independent_of_fdi_order_and_scale(self):
        from itertools import product
        from thrum_pipeline.sculpt.joint.mouth_scatter import neighbours
        a = np.array(list(product([-1., 1.], repeat=3)))
        p = np.vstack((a, a+[3.,0.,0.], [6.,1.,0.]))
        n = np.vstack((a, a, [1.,0.,0.]))/np.sqrt(3.)
        ids = np.array([21]*8 + [11]*8 + [0])
        base = np.array([1.5, -12.])
        cap = neighbours(p, n, ids, base)
        self.assertEqual(cap.dtype, np.float32)
        np.testing.assert_array_equal(cap[-1], 0.)
        self.assertTrue((cap[4:8, 0] > 0).all() and (cap[8:12, 0] < 0).all())
        self.assertTrue((cap[4:12, 3] > 0).all())
        other = neighbours(p*.001+[2.,-.3,5.], n, ids*2, base*.001+[2.,5.])
        np.testing.assert_allclose(cap, other, atol=1e-6)
        np.testing.assert_array_equal(neighbours(p[:8], n[:8], ids[:8], base), 0.)

    def test_degenerate_contact_and_bad_input(self):
        from thrum_pipeline.sculpt.joint.mouth_scatter import neighbours
        p,n,_,ids,axis = layers()
        ids[3:] = 21
        np.testing.assert_array_equal(neighbours(p, n, ids, axis), 0.)
        with self.assertRaises(ValueError):
            neighbours(p, n[:-1], ids, axis)
