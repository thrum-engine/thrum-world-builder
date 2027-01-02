"""Motion from two original views and the corresponding actor patch."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint import mouth_performance as performance
from thrum_pipeline.sculpt.joint.mouth_membrane import Membrane
from thrum_pipeline.sculpt.joint.mouth_patch import Patch
from thrum_pipeline.sculpt.joint.speech import lip_capture, lip_flow, lip_prior
from tests.test_mouth_patch import fixture, row


class MaterialMotion(unittest.TestCase):
    def test_texture_follows_a_shift_through_a_light_change_and_returns(self):
        image = np.random.default_rng(42).integers(50, 165, (80, 120, 3), dtype=np.uint8)
        shifted = np.roll(image, (3, -4), axis=(0, 1)) + 42
        base = np.array([[60., 55.], [2., 4.], [30., 25.]])
        guess = np.stack((base, base+[-3., 2.], base))
        seen, weight = lip_flow.track([image, shifted, image], guess, 2.8)
        np.testing.assert_allclose(seen[1, [0, 2]], base[[0, 2]]+[-4., 3.], atol=.12)
        np.testing.assert_allclose(seen[-1, [0, 2]], base[[0, 2]], atol=.03)
        self.assertTrue((weight[:, [0, 2]] > .45).all())
        self.assertTrue((weight[:, 1] == 0).all())

    def test_blank_material_and_invalid_inputs(self):
        image = np.full((32, 32, 3), 110, np.uint8)
        xy = np.array([[[15., 16.]], [[16., 16.]]])
        _, weight = lip_flow.track([image]*2, xy, 2.)
        np.testing.assert_array_equal(weight, 0)
        for images, p in (([], xy), ([image], xy), ([image, image[:28]], xy),
                          ([image]*2, xy*np.nan)):
            with self.assertRaises(ValueError):
                lip_flow.track(images, p, 2.)

    def test_material_uses_the_moving_skull_frame(self):
        fixed = np.array([[[10., 20.]], [[16., 22.]]])
        measured = fixed + [[[1., 1.]], [[1.5, 4.5]]]
        with patch.object(lip_flow, "track", return_value=(measured, np.ones((2, 1)))):
            delta, _ = lip_flow.displacements([], fixed, fixed, np.array([2., 3.]), slice(1))
        np.testing.assert_allclose(delta[:, 0], [[0., 0.], [0., 1.]])

    def test_pose_preserves_rigid_anchor_and_calibration(self):
        turn = Rotation.from_euler("y", [[17.], [21.], [29.]], degrees=True).as_matrix()
        anchor = np.array([.01, -.02, .014])
        centre = np.array([13., 1600., 10.])
        track = dict(turn=turn, place=[0., 0., 1.] - turn @ anchor)
        camera = np.array([[70., 0., 25., 3.], [0., 80., 30., 4.], [0., 0., 1., 200.]])
        views = np.stack([camera, camera*1.1])
        calibrated = lip_capture.moving_cameras(
            track, dict(headToActor=np.eye(3), actorScale=1.), anchor, centre, views
        )
        np.testing.assert_allclose(calibrated[0], views, atol=1e-10)
        self.assertFalse(np.allclose(calibrated[0], calibrated[-1]))
        pivot = calibrated @ np.r_[centre, 1.]
        np.testing.assert_allclose(pivot, np.broadcast_to(pivot[:1], pivot.shape))

    def test_decoding_checks_camera_clock_count_and_bounds(self):
        panels = [(0, 0, 64, 48), (64, 0, 64, 48)]
        projected = np.full((1, 2, 33, 2), 25.)
        image = np.zeros((48, 128, 3), np.uint8)
        image[:, 64:] = 110
        with patch.object(cv2, "VideoCapture") as open_clip:
            decoder = open_clip.return_value
            decoder.get.return_value = 24.

            def read(at, frames=1):
                decoder.read.side_effect = [(True, image)]*frames+[(False, None)]
                return lip_capture.decode("movie", at, (48, 64), 24., projected, np.ones(1))

            front, side = read(panels)
            self.assertEqual(front[0][0].mean(), 0.)
            self.assertEqual(side[0][0].mean(), 110.)
            self.assertRaises(ValueError, read, panels, 2)
            self.assertRaises(ValueError, read, panels, 0)
            self.assertRaises(ValueError, read, [panels[0], (70, 0, 64, 48)])
            decoder.get.return_value = 25.
            self.assertRaises(ValueError, read, panels)
            self.assertEqual(decoder.release.call_count, 5)


class Projection(unittest.TestCase):
    def test_perspective_derivative_in_actor_units(self):
        eye = np.eye(3)
        axes = Rotation.from_euler("z", .1).as_matrix()
        track = dict(turn=eye[None], place=np.array([[0., 0., 2.]]), cameras=np.stack(
            [eye, Rotation.from_euler("y", .8).as_matrix()]), offsets=np.zeros((2, 3)),
            size=[128, 140], focal=2100.)
        points = np.array([[[.08, .03, -.09], [-.02, .02, -.14]]])
        scale = np.array([1.3])
        for k in range(2):
            image, camera = lip_prior._projection(track, points, k)
            derivative = lip_prior._derivative(track, axes, 1000., camera, k, scale)
            for i, d in enumerate(axes):
                new, _ = lip_prior._projection(track, points+d*1e-7, k)
                np.testing.assert_allclose(derivative[..., i], (new-image)/(.0001*scale), atol=1e-6)

    def test_upper_and_lower_are_independent_at_centre(self):
        basis = lip_prior.basis(np.array([0., 0., -3., 2.]), np.array([-.01, .01, 30., -30.]))
        np.testing.assert_allclose(basis.sum(1), 1.)
        self.assertAlmostEqual(basis[[0]].multiply(basis[[1]]).sum(), 0.)
        penalty = lip_prior.regularization()
        np.testing.assert_allclose(penalty @ np.ones(penalty.shape[1]), 0., atol=1.e-12)
        body = Patch(*fixture())
        r = row()
        r[10:43] = 4.
        r[109:142] = 2.
        motion = np.zeros((1, basis.shape[1], 3))
        start = lip_prior.initial(body, [r], motion)[0]
        self.assertAlmostEqual(start[body.local[49], 1], 0.)
        self.assertAlmostEqual(start[body.local[82], 1], -4.)


class Pack(unittest.TestCase):
    def test_encoding_preserves_signed_offsets_and_splits(self):
        body = Patch(*fixture())
        pose = np.broadcast_to([1.5272, -2.8128, .0441], (2, *body.p.shape))
        packed, decoded = performance.encode(body, body.local[body.emit], pose)
        self.assertEqual(packed.dtype, np.uint16)
        np.testing.assert_allclose(decoded, pose, atol=.0005)
        np.testing.assert_array_equal(packed[:, 49], packed[:, -1])
        np.testing.assert_allclose(packed.view(np.int16)[0, 0], [1527, -2813, 44])

    def test_rounding_cannot_collapse_a_thin_triangle(self):
        p = np.array([[0., 0., 0.], [.001, 0., 0.], [0., 5., 0.]])
        body = Membrane(p, [[0, 1, 2]])
        ids = np.arange(3)
        pose = np.zeros((1, 3, 3))
        pose[0, 1, 0] = -.0007
        field, _ = performance.encode(body, ids, pose)
        self.assertEqual(field.dtype, np.float32)
        pose[0, 1, 0] = -.0012
        self.assertRaises(ValueError, performance.encode, body, ids, pose)
        self.assertRaises(ValueError, performance.encode, body, ids, pose*np.nan)

    def test_seating_only_pushes_on_contact_and_never_at_rest(self):
        body = Patch(*fixture())
        atlas = dict(span=90., axis=[0., -.025], pivot=[0., .02, -.08], reach=dict(
            heights=4, angles=8, base=[-.01, -.01], step=.005))
        tables = {k: np.full(32, .024) for k in ("reach_upper", "reach_lower")}
        tables.update(edge_upper=np.array([[0., .024]]*4),edge_lower=np.array([[-.001, .023]]*4))
        thickness = np.full(len(body.p), 2.)
        teeth = performance.ArchContact(body, thickness, atlas, tables)
        sample = row()
        rest = np.zeros_like(body.p)
        np.testing.assert_array_equal(teeth.settle(rest, sample), rest)
        np.testing.assert_array_equal(teeth.settle(rest+[0., 0., 1.], sample), rest+[0., 0., 1.])
        moved = rest-[0., 0., 1.2]
        gap = teeth.room(teeth.rest+moved, 0)[0]
        result = teeth.room(teeth.rest+teeth.settle(moved, sample), 0)[0]
        self.assertGreater(result.min(), gap.min()+.85)

        # At a known gap the two cutting edges determine the hinge angle.
        sample[8:10] = [8., 1.]
        rotation = teeth.hinge(sample)
        upper, lower = teeth.cut
        rotated = rotation @ (lower-teeth.pivot)+teeth.pivot
        self.assertAlmostEqual(sample[1:4] @ (rotated-upper), 8.)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)

        # A lower tooth can be the sole support during a visible bite.
        tables["reach_upper"].fill(0.)
        only = performance.ArchContact(body, thickness, atlas, tables)
        sample[9] = 0.
        np.testing.assert_allclose(only.settle(moved, sample), moved)
        sample[8:10] = [1., 1.]
        contact = only.settle(moved, sample)
        self.assertGreater((contact-moved)[:, 2].max(), .85)
