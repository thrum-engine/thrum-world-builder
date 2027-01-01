"""Two panels count as one exposure only if geometry and time agree."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from thrum_pipeline.sculpt.joint.mocap.multiview import View, triangulate, time_test, band_centres, band_observations


def camera(yaw):
    R = Rotation.from_euler("YX", [yaw, -4], degrees=True)
    return dict(width=640, height=896, focal=1781.2, quaternion=R.as_quat(),
                eye=R.apply([0., 0., 4.]) + np.array([0., .9, 0.]))


class TwoCameras(unittest.TestCase):
    def setUp(self):
        self.a, self.b = map(View.load, [camera(0), camera(90)])
        t = np.arange(121)/24.
        self.p = np.stack((.1*np.cos(t*7), .45+.17*np.sin(t*7), .28*np.cos(t*7+.25)), axis=1)
        self.u, self.v = self.a.project(self.p), self.b.project(self.p)

    def test_roundtrip(self):
        p, d = triangulate(self.a, self.u, self.b, self.v)
        np.testing.assert_allclose(p, self.p, atol=1e-12)
        np.testing.assert_allclose(d, 0, atol=1e-12)

    def test_hidden_elbow_keeps_every_visible_wrist_measurement(self):
        # The far arm disappears behind the torso in profile. The front
        # wrist is visible throughout. A valid wrist may still be seen
        # in profile when the elbow is occluded in that view.
        marks = np.array([[[40., 82., 45, 4., 1., 9.],
                           [43., 83., 31, 3., 1., 2.]],
                          [[np.nan, np.nan, 0, np.nan, np.nan, np.nan],
                           [50., 84., 20, 1., 0., 2.]]])
        centres = np.full(marks.shape[:-1]+(2,), np.nan)
        target, valid, variance = band_observations(centres, marks)
        np.testing.assert_array_equal(valid, [[True, True], [False, True]])
        np.testing.assert_array_equal(target[valid], marks[..., :2][valid])
        np.testing.assert_array_equal(variance, [[13., 5.], [0., 3.]])
        self.assertTrue(np.isnan(target[1, 0]).all())

    def test_resolved_axis_beats_centroid_without_borrowing_another_view(self):
        marks = np.array([[82., 64., 72., 8., 1., 15.],
                          [74., 66., 30., 5., 1., 15.],
                          [np.nan, np.nan, 0., 0., 0., 0.]])
        centres = np.array([[80., 63.], [np.nan, np.nan], [np.nan, np.nan]])
        target, valid, variance = band_observations(centres, marks)
        np.testing.assert_array_equal(target[:2], [[80., 63.], [74., 66.]])
        np.testing.assert_array_equal(variance, [0., 20., 0.])
        np.testing.assert_array_equal(valid, [True, True, False])
        self.assertTrue(np.isnan(target[2]).all())

    def test_panel_delayed_four_frames(self):
        delayed = np.roll(self.v, 4, axis=0)
        scores = time_test(self.a, self.u, self.b, delayed, 24.)
        self.assertEqual(min(scores, key=lambda s:s["median"])["lag"], 4)
        self.assertGreater(next(s["p90"] for s in scores if s["lag"] == 0), 50)
        self.assertEqual(min(time_test(self.a,self.u,self.b,self.v,24), key=lambda s:s["median"])["lag"], 0)

    def test_missing_and_parallel_rays_are_not_combined(self):
        p, d = triangulate(self.a, self.u, self.a, self.u)
        self.assertTrue(np.isnan(p).all() and np.isnan(d).all())
        self.u[3] = np.nan
        p, d = triangulate(self.a, self.u, self.b, self.v)
        self.assertTrue(np.isnan(p[3]).all() and np.isnan(d[3]))
        self.assertTrue(np.isfinite(p[4]).all())

    def test_invalid_plate(self):
        with self.assertRaises(ValueError):
            View.load(dict(camera(0), focal=0))
        with self.assertRaises(ValueError):
            time_test(self.a, self.u, self.b, self.v[1:], 24.)

    def test_recover_axes_from_the_visible_faces_of_tilted_markers(self):
        p = self.p
        endpoint = p + [.055, .315, .186]
        axis = endpoint - p
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)

        def observed(view):
            toward = view.eye - p
            normal = toward - (toward * axis).sum(1,keepdims=True) * axis
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            side = view.project(p + .035 * (np.pi/4) * normal)
            r = .035*view.focal / (toward @ view.world)[:,2]
            return np.column_stack((side, r, r*r/3, np.zeros(len(r)), r*r/3))

        u, v = observed(self.a), observed(self.b)
        front, side = band_centres(self.a, u, self.b, v, self.a.project(endpoint), self.b.project(endpoint))
        recovered, miss = triangulate(self.a,front,self.b,side)
        before, _ = triangulate(self.a,u[:,:2],self.b,v[:,:2])
        self.assertLess(np.linalg.norm(recovered-p), .2*np.linalg.norm(before-p))
        self.assertLess(np.max(np.abs(miss)), .003)
