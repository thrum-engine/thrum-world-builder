"""Known simultaneous projections, exposure timing and contact through a lift."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.mocap import library, sphere
from thrum_pipeline.sculpt.joint.mocap.multiview import View


def camera(yaw):
    R = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    return View((400, 480), 950, R @ [0., 0., 3.] + np.array([0., .45, 0.]), R)


class MovingBall(unittest.TestCase):
    def setUp(self):
        self.v = list(map(camera, [0, 90, -120]))
        self.radius = .05
        self.q = np.repeat([[-.12, self.radius, .22]], 20, axis=0)
        self.q[8:, 1] += np.linspace(.03, .7, 12)
        self.q[8:, 0] += np.linspace(0, .13, 12)
        self.info = dict(ticks=list(range(20)), fps=24, scale=1, rate=1, head=0, origin=[0, 0], mid=[0, 0])

    def readings(self):
        cols = []
        for v in self.v:
            size = self.radius * v.focal / ((v.eye - self.q) @ v.world[:, 2])
            cols.append(np.c_[v.project(self.q), size, np.full(len(size), .9)])
        return np.stack(cols, axis=1)

    def test_two_views_recover_depth_and_exclude_missing_or_inconsistent_third(self):
        obs = self.readings()
        obs[5, 0] = np.nan
        obs[7, 2, 1] += 65
        xyz, errors = sphere.locate(self.v, obs, self.radius)
        np.testing.assert_allclose(xyz, self.q, atol=1e-10)
        self.assertTrue(np.isnan(errors[7, 2]))
        obs[2, :2] = np.nan
        self.assertTrue(np.isnan(sphere.locate(self.v, obs, self.radius)[0][2]).all())

    def test_colour_from_opening_and_partially_covered_rim(self):
        v = self.v[0]
        uv = v.project(self.q[0])
        centre = np.round(uv-.5).astype(int)
        for paint in ((115, 15, 235), (21, 239, 209), (3, 5, 241)):
            p = np.zeros((480, 400, 3), np.uint8)
            cv2.circle(p, centre, 17, paint, -1)
            key = sphere.paint(v, p, self.q[0], self.radius)
            p[:, :centre[0]-7] = 0
            found = sphere.outline(p, key)
            np.testing.assert_allclose(found[:2], uv, atol=1.5)
            self.assertGreater(found[-1], .45)
            self.assertTrue(np.isnan(sphere.outline(p*0, key)).all())

    def test_path_follows_exposure_map_and_uses_the_body_transform(self):
        self.info.update(head=np.pi/2, scale=1.5, origin=[.1, .2], mid=[.05, .01],
                         clock=[0, 2, 4, 6, 8, 12, 14, 17, 19])
        r, path, i = sphere.trajectory(self.q, self.q[0], self.radius, self.info, 12, 60)
        self.assertEqual(i, 4)
        self.assertAlmostEqual(r, .075)
        self.assertAlmostEqual(path[1, 1], r)
        a, b, c = self.q[12]*1.5
        np.testing.assert_allclose(path[5], [.2 - c - .05, b, a - .1 - .01])
        np.testing.assert_allclose(path[-1], path[8])

    def test_duplicate_exposure_and_short_hole(self):
        self.info["ticks"][6] = 5
        q = self.q.copy()
        q[6] = 78.
        q[13] = np.nan
        _, path, first = sphere.trajectory(q, self.q[0], self.radius, self.info, 20, 24)
        self.assertEqual(first, 8)
        np.testing.assert_allclose(path, self.q)
        q[11:15] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            sphere.trajectory(q, self.q[0], self.radius, self.info, 20, 24)

    def test_visible_lift_and_anatomical_side(self):
        h = np.zeros((20, 2, 21, 3))
        with self.assertRaisesRegex(ValueError, "Neither hand"):
            sphere.carrying(h, self.radius, self.q, 8, 24)
        for side in range(2):
            h[:] = 0
            h[5:, side, :] = self.q[5:, None] + [0., self.radius, 0.]
            grip = sphere.carrying(h, self.radius, self.q, 8, 24)
            self.assertEqual(grip[0, side], 0)
            np.testing.assert_array_equal(grip[8:, side], 1)
            np.testing.assert_array_equal(grip[:, 1-side], 0)

    def test_contract(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "record.mp4"
            path.touch()
            path.with_suffix(".json").touch()
            library.check_pair(path, dict(prop="sphere", kind="act"))
            for k, shape in [("cycle","sphere"), ("act","red_ball"), ("act","box")]:
                with self.assertRaisesRegex(ValueError, "sphere"):
                    library.check_pair(path, dict(prop=shape, kind=k))
        with self.assertRaisesRegex(ValueError, "floor"):
            sphere.calibration(dict(prop=dict(shape="sphere", radius=.04, position=[0,.43,0])))
