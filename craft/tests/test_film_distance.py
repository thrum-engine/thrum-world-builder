"""An actor's head and a landmark track need not have the same size or axes."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.speech import posture, aperture


def example():
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(90, 3)) * [.04, .05, .02]
    xyz -= xyz.mean(0)
    head = SimpleNamespace(mean=xyz, shape=np.zeros((1, *xyz.shape)), face=np.zeros((2, *xyz.shape)),
                           rigid=np.ones(len(xyz), dtype=bool), eye=np.full(len(xyz), -1))
    zoom = .87
    q = Rotation.from_euler("YXZ", [12., -4., 1.], degrees=True).as_matrix()
    body = zoom * xyz @ q.T + [.05, 1.6, .1]
    nod = Rotation.from_euler("x", np.array([0.]*5+[13., 7.])[:,None], degrees=True).as_matrix()
    turn = np.diag([1., -1., -1.]) @ nod @ q
    place = np.tile([0., 0., 1.55], (len(nod), 1))
    p = xyz @ turn.transpose(0, 2, 1) + place[:, None]
    uv = 1400. * p[..., :2] / p[..., 2:] + [400., 350.]
    r = dict(points=uv, unsure=np.ones(uv.shape[:2]), turn=turn, place=place,
             psi=np.zeros((len(turn), 2)), beta=np.zeros(1), focal=1400., size=[700,800])
    return head, body, r, zoom, q, nod


class SkullCalibration(unittest.TestCase):
    def test_equal_scale_for_the_whole_performance(self):
        h, actor, r, scale, q, nod = example()
        r["points"][0, :20] = np.nan
        r["points"][4, 22:26] = 100000.
        r["unsure"][4, 22:26] = 1.e6
        poses, ratio, axes, error = posture.register(r, actor, np.arange(len(actor)), h, slice(5))
        self.assertAlmostEqual(ratio, scale, places=6)
        np.testing.assert_allclose(axes, q, atol=1e-6)
        np.testing.assert_allclose(poses.as_matrix(), nod, atol=1e-6)
        self.assertLess(error, 1e-6)

    def test_untracked_rest_cannot_set_the_scale(self):
        h, actor, r, *_ = example()
        r["points"][:5] = np.nan
        with self.assertRaisesRegex(ValueError, "resting skull"):
            posture.register(r, actor, np.arange(len(actor)), h, slice(5))

    def test_projection_commutes_with_measuring_a_displacement(self):
        h, actor, r, scale, axes, _ = example()
        samples = np.arange(2*aperture.COLUMNS, dtype=float).reshape(2, -1) / 17
        orig = samples.copy()
        changed = aperture.on_actor(samples, scale, axes)
        np.testing.assert_equal(samples, orig)
        # Confidence is dimensionless. Both cutting edges, the gap,
        # all 33 sections and the corner offsets are distances.
        np.testing.assert_equal(changed[:, [4,6,8,80]], orig[:, [4,6,8,80]])
        mm = np.r_[3,5,7,9:75,78,79]
        np.testing.assert_allclose(changed[:, mm], scale*orig[:, mm])
        for k in (0,75):
            a = h.mean[2]-h.mean[3]
            b = actor[2]-actor[3]
            np.testing.assert_allclose(changed[:, k:k+3] @ b, scale * (orig[:, k:k+3] @ a))

    def test_crown_fit_and_articulation_share_camera_units(self):
        from unittest.mock import patch

        h, actor, r, scale, axes, _ = example()
        basis = dict(actorScale=scale, headToActor=axes.tolist())
        points = np.zeros((2, 2, 33, 2))
        px = np.array([3.1, 2.8])
        down = r["turn"][:2, 1]
        right = r["turn"][:2, 0]
        with patch.object(aperture, "projection", return_value=(points, px, down, right)):
            pos, density, v, u = aperture.registered_projection(r, basis)
        self.assertIs(points, pos)
        np.testing.assert_allclose(density, px/scale)
        for actual, old in ((v, down), (u, right)):
            np.testing.assert_allclose(
                (actual @ (actor[5]-actor[2])) * density, (old @ (h.mean[5]-h.mean[2])) * px
            )

    def test_no_reflections_or_degenerate_transforms(self):
        a = np.zeros((2, aperture.COLUMNS))
        for s, q in [(0., np.eye(3)), (1., np.diag([1.,1.,-1.])), (1., 2.*np.eye(3))]:
            with self.assertRaises(ValueError):
                aperture.on_actor(a, s, q)
