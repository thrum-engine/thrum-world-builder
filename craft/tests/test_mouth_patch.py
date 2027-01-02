"""Visible boundaries on a head with an open seam and overlapping rolls."""
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_motion as motion
from thrum_pipeline.sculpt.joint import mouth_patch as patch


def fixture():
    # Two planar lips facing the camera. The two inner edges overlap at
    # rest, while a pair of vertices is duplicated at the texture cut.
    count = 33
    x = np.linspace(-22., 22., count)
    y = np.array([4., -.12, .12, -4.])
    p = np.column_stack((np.tile(x, 4), np.repeat(y, count), np.zeros(count*4)))
    quads = np.r_[0:count-1, 2*count:3*count-1]
    f = np.concatenate([quads[:, None]+d for d in [(0, count, 1), (count+1, 1, count)]])
    edge = np.arange(count, count*3).reshape(2, count)
    follow = np.zeros((len(p), 4))
    follow[:2*count, 1] = 1.
    follow[2*count:, 2] = 1.
    follow[:, 3] = .002
    # Split the upper edge across two GLB vertices.
    f = f.copy()
    f[(f == count+16) & (np.arange(len(f))[:, None] == 16)] = len(p)
    skin = np.r_[np.arange(len(p)), count+16]
    data = dict(skin=skin, faces=f, edge=np.repeat(edge[:, :, None], 2, axis=2),
                share=np.zeros((2, count, 1)), inside=np.zeros(len(skin), bool),
                follow=follow[skin])
    return data, p[skin]


def row():
    a = np.zeros(160)
    a[2], a[76], a[104] = -1., 1., 1.
    a[102:104] = [-26., 26.]
    return a


def observations():
    empty = np.empty((1, 0, 2))
    w = np.empty((1, 0))
    return motion.Observations(
        np.array([], int), np.array([2.]), (empty, empty), (w, w),
        np.zeros((1, 3)), np.array([-20., 20.]), np.zeros((1, 2)), 0., 0.
    )


class VisibleSurface(unittest.TestCase):
    def test_texture_split_has_one_deformation(self):
        surface = patch.Patch(*fixture())
        self.assertEqual(len(surface.emit), 133)
        self.assertEqual(surface.local[49], surface.local[-1])
        self.assertEqual(len(surface.v), 132)
        self.assertFalse(surface.lower[surface.local[49]])
        self.assertTrue(surface.lower[surface.local[82]])
        self.assertEqual(len(surface.support), 2)

    def test_material_ends_and_seal(self):
        surface = patch.Patch(*fixture())
        sample = row()
        sample[105:109] = [.4, .25, -2., 1.5]
        sample[109:142] = .25
        sample[10:43] = 4.
        target, x, gap, _ = motion.rim_targets(
            surface, motion.Exposure(sample), np.zeros_like(surface.p)
        )
        self.assertAlmostEqual(x[0], -22. - 2. + .4)
        self.assertAlmostEqual(x[-1], 22. + 1.5 + .4)
        np.testing.assert_array_equal(gap[[0, -1]], 0.)
        np.testing.assert_allclose(target[[0, 32, 33, 65], 1], .25)
        # When open, measure the visible interval in the frontal plane.
        self.assertAlmostEqual(target[49, 1]-target[16, 1]-.24, 4.)

    def test_each_station_follows_its_own_camera_ray(self):
        surface = patch.Patch(*fixture())
        sample = row()
        # The opening ends inside the crease on both sides. A tilt and a
        # unilateral pull shift it off centre in different directions.
        sample[102:104] = [-16., 18.]
        sample[105:109] = [3., 0., -1., 3.]
        rays = np.linspace(-16., 18., 33)
        sample[10:43] = 4.-.1*rays
        sample[109:142] = .2*rays
        _, x, gap, line = motion.rim_targets(
            surface, motion.Exposure(sample), np.zeros_like(surface.p)
        )
        observed = x - sample[105]
        inside = (observed >= -16.) & (observed <= 18.)
        self.assertGreater((~inside).sum(), 2)
        np.testing.assert_array_equal(gap[~inside], 0.)
        np.testing.assert_allclose(gap[inside], 4.-.1*observed[inside])
        np.testing.assert_allclose(line, .2*np.clip(observed, -16., 18.), atol=1e-12)

    def test_front_keeps_the_visible_edge(self):
        p = np.array([[0., 0.], [1., 0.], [0., 1.], [0., 2.]])
        triangles = np.array([[0, 2, 1], [0, 3, 1]])
        x = np.array([-.1, .25, .75, 1.1])
        i, top = patch.front_edge(p, triangles, x, False)
        _, bottom = patch.front_edge(p, triangles, x, True)
        np.testing.assert_array_equal(i, [1, 2])
        np.testing.assert_allclose(top, [1.5, .5])
        np.testing.assert_allclose(bottom, 0.)
        self.assertFalse(len(patch.front_edge(p, triangles[:, ::-1], x, False)[0]))

    def test_perspective_support_reprojects_to_the_same_location(self):
        p = np.array([[0., 2., 1.], [2., -4., 1.], [1., 6., -1.], [0., -3., -2.]])
        cam = np.array([.15, -.3, .04])
        levels = np.array([-.9, 0., 1.1])
        i, z, a, b, t, _ = patch.profile_edge(cam, p, np.array([[0, 2], [1, 3]]), levels)
        np.testing.assert_array_equal(a, 0)
        q = patch.between(len(p), a, b, t) @ p
        w = 1. + q[:, 0]*cam[2]
        np.testing.assert_allclose((q[:, 0]*cam[0]-q[:, 1])/w, levels[i], atol=1e-12)
        np.testing.assert_allclose((q[:, 0]*cam[1]+q[:, 2])/w, z)

    def test_motion_includes_profile_and_keeps_corners_together(self):
        surface = patch.Patch(*fixture())
        camera = np.array([[2., 0., 0., 0.], [0., -2., 0., 0.], [0., 0., 0., 1.]])
        rest = np.zeros_like(surface.p)
        sample = row()
        def solve():
            return motion.solve(surface, rest, observations(), sample, [camera, camera],
                                0, np.full((2, 33), 4.))
        np.testing.assert_allclose(solve(), 0., atol=1.e-10)
        sample[10:43] = 6.*np.sin(np.linspace(0., np.pi, 33))**2
        moved = solve()
        self.assertTrue(np.all(np.isfinite(moved)))
        seam = surface.rim + (surface.rim_map @ moved).reshape(2, 33, 3)
        opening = seam[0, :, 1]-seam[1, :, 1]
        self.assertGreater(opening[16], 5.5)
        self.assertLess(np.max(opening[[0, -1]]), 0.)

    def test_missing_calibration_does_not_drive_motion(self):
        bad = row()
        bad[104] = 0.
        for value in (bad, row()[:-1], np.full(160, np.nan)):
            with self.assertRaises(ValueError):
                motion.Exposure(value)
        with self.assertRaises(ValueError):
            patch.between(2, [0], [-1], [.25])
        data, p = fixture()
        data["edge"][:, 2] = data["edge"][:, 1]
        with self.assertRaises(ValueError):
            patch.Patch(data, p)

    def test_only_the_observed_roll_receives_colour_motion(self):
        from types import SimpleNamespace
        # The right neighbour is invisible. Its height must not be used
        # even by a vertex between the two stations.
        shape = SimpleNamespace(p=np.array([[15.], [15.5], [16.], [15.]]),
                                lower=np.array([0, 0, 0, 1]),
                                seam=np.arange(33.)[:, None])
        edge = SimpleNamespace(rays=np.array([15, 16]), weight=np.array([[1., 0.]]),
                               down=np.array([[2., 12.]]))
        height = np.full(4, -1.)
        np.testing.assert_allclose(motion.material_border(shape, height, edge, 0), [2., .5, -1., -1.])
        np.testing.assert_array_equal(motion.material_border(shape, height, None, 0), height)
        self.assertTrue(np.all(height == -1.))


class IncisorRegistration(unittest.TestCase):
    def test_constant_offset_in_an_open_take(self):
        surface = patch.Patch(*fixture())
        a = np.broadcast_to(row(), (7, 160)).copy()
        a[:, 4:10] = [3., 1., 1., 1., 2., 1.]
        a[:, 10:43] = 6.
        shift = motion.registration(surface, surface.center + [0., -.65, 0.],
                                    a, np.full(len(a), 4.), 24.)
        # Both edges translate together. The requested six millimetres
        # of open space cannot be changed by seating the two arches.
        np.testing.assert_allclose(shift, .65, atol=1e-8)

    def test_a_single_bad_edge_cannot_translate_the_mouth(self):
        values = np.full((19, 2), .35)
        confidence = np.ones_like(values)
        values[9] += 4.
        shift = motion.register_shifts(values, confidence, np.full(19, 3.8), 24.)
        self.assertLess(np.max(abs(shift-.35)), .25)
        self.assertLess(np.max(abs(np.diff(shift, n=2, axis=0))), .3)
        np.testing.assert_array_equal(values[9], 4.35)

    def test_a_hidden_lower_row_only_receives_the_common_translation(self):
        surface = patch.Patch(*fixture())
        a = np.tile(row(), (19, 1))
        a[:, 4:10] = [3., 1., 1., 1., 2., 1.]
        a[:, 10:43] = 6.
        a[5:13, 6:10] = [12., 0., 18., 0.]
        shift = motion.registration(surface, surface.center + [0., -.7, 0.],
                                    a, np.full(len(a), 4.), 24.)
        np.testing.assert_allclose(shift[5:13], .7, atol=1e-7)
        a[:, 5] = 0.
        a[:, 9] = 0.
        shift = motion.registration(surface, surface.center, a, np.full(len(a), 4.), 24.)
        np.testing.assert_array_equal(shift, 0.)

    def test_a_seal_and_both_corner_tangents_are_protected(self):
        x = np.linspace(-24., 24., 4801)
        opened = np.ones_like(x)
        opened[500:1031] = 0.
        shift = np.array([1.2, -.6])
        h = motion.anchor_shift(x, opened, 2., shift)
        np.testing.assert_array_equal(h[:, [0, -1]], 0.)
        np.testing.assert_array_equal(h[:, 500:1031], 0.)
        np.testing.assert_allclose(h[:, 2400], shift)
        self.assertLess(np.max(abs(h[:, [1, -2]])), 2e-6)
        np.testing.assert_array_equal(motion.anchor_shift(x, opened, -24., shift), 0.)

    def test_two_frames_of_enamel_do_not_define_an_independent_registration(self):
        confidence = np.zeros((12, 2))
        confidence[4:6] = 1.
        shift = motion.register_shifts(np.ones((12, 2)), confidence, np.ones(12), 30.)
        np.testing.assert_array_equal(shift, 0.)
        with self.assertRaises(ValueError):
            motion.register_shifts(np.ones((12, 2)), confidence, np.ones(12), 0.)
