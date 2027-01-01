"""Two fixed observations of a fitted head in the original panel pixels."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tests.test_film_distance import example
from thrum_pipeline.sculpt.joint.speech import registration


def pair(yaw):
    head, body, data, scale, axes, _ = example()
    turn = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    offset = np.r_[.011, -.009, 1.48] - turn @ data["place"][0]
    q = head.mean @ data["turn"].transpose(0, 2, 1) + data["place"][:, None]
    other = q @ turn.T + offset
    pixels = other[..., :2] * (data["focal"] / other[..., 2:]) + np.array(data["size"])[::-1] / 2
    data.update(cameras=np.stack([np.eye(3), turn]), offsets=np.stack([np.zeros(3), offset]),
                other_points=pixels[None], other_sigmas=np.ones((1, *pixels.shape[:2])))
    basis = dict(actorScale=scale, headToActor=axes.tolist())
    return data, basis, body, np.arange(len(body)), head, slice(1, 5)


def project(camera, body):
    uv = np.c_[body * 1000., np.ones(len(body))] @ camera.matrix.T
    return uv[:, :2] / uv[:, 2:]


class MasterRegistration(unittest.TestCase):
    def test_signed_profiles_and_exported_millimetres(self):
        for yaw in (-81., 82.):
            with self.subTest(yaw=yaw):
                args = pair(yaw)
                data, _, body, *_ = args
                front, profile = registration.fit(*args)
                np.testing.assert_allclose(project(front, body), data["points"][0], atol=1e-6)
                np.testing.assert_allclose(project(profile, body), data["other_points"][0, 0], atol=1e-6)
                np.testing.assert_allclose(profile.rotation @ front.rotation.T, data["cameras"][1], atol=1e-7)
                self.assertLess(profile.error, 1.e-6)

    def test_unreliable_points_and_later_motion_do_not_steer_the_mount(self):
        args = pair(85.)
        d, _, body, _, head, _ = args
        expected = d["other_points"][0, 0].copy()
        head.rigid[:10] = False
        head.eye[10:20] = 0
        d["other_points"][0, :, :20] += 90
        d["other_sigmas"][0, 0, 20:25] = 0
        d["other_points"][0, 0, 20:25] -= 50
        d["other_points"][0, 0, 25:30] = np.nan
        d["other_points"][0, 1:] += 100
        d["place"][1:] += .25
        _, side = registration.fit(*args)
        np.testing.assert_allclose(project(side, body), expected, atol=1e-6)

    def test_missing_anchors_do_not_reuse_the_front_camera(self):
        args = pair(80.)
        args[0]["other_sigmas"][:] = 0
        with self.assertRaisesRegex(ValueError, "visible skull points"):
            registration.fit(*args)

    def test_invalid_reflection_and_degenerate_skull(self):
        args = pair(90.)
        args[0]["cameras"][1, 0] *= -1
        with self.assertRaisesRegex(ValueError, "input camera"):
            registration.fit(*args)
        args = pair(80.)
        args[4].mean[:, 1:] = 0
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            registration.fit(*args)
