import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.speech import torso


class Shoulders(unittest.TestCase):
    def setUp(self):
        self.cams = Rotation.from_euler("Y", [[0.], [45.]], degrees=True).as_matrix()
        self.axes = self.cams[:, :2] @ np.diag([1., -1., -1.])

    def track(self, dx, dy, dz, yaw, roll, stretch):
        result = []
        for camera in self.axes:
            a = camera[:, 0]
            m = np.stack([a, a[::-1]*[-1, 1]], axis=1)
            u, v = np.linalg.solve(m, camera @ [stretch, roll, -yaw])
            x, y = camera @ [dx,dy,dz] / np.linalg.norm(a)
            result.append(np.tile([x,y,u,v,0.], (24,1)))
        return np.array(result)

    def test_motion_ignores_apparent_scale(self):
        source = [.03,.01,-.02,.08,.019]
        flow = self.track(*source,.017)
        flow[0,6] = np.nan
        out = torso.motion(flow, self.cams, 24)
        np.testing.assert_allclose(out, np.tile(source, (24,1)), atol=1e-8)

    def test_inconsistent_performances_or_views(self):
        flow = self.track(0,0,0,0,0,0)
        flow[1,:,1] = .15
        with self.assertRaisesRegex(ValueError, "disagrees"):
            torso.motion(flow, self.cams, 24)
        flow[1,:6] = np.nan
        with self.assertRaisesRegex(ValueError, "lost"):
            torso.motion(flow, self.cams, 24)
        with self.assertRaisesRegex(ValueError, "parallax"):
            torso.motion(flow, self.cams[[0,0]], 24)

    def test_fabric_traces_ignore_outlier(self):
        ref = np.random.default_rng(42).uniform(-120.,120.,(40,2))
        shift = np.array([3.,-4.])
        delta = shift + .01*ref[:,::-1]*[-1,1]
        delta[0] += 25
        params, error = torso.fit(ref, delta, np.zeros(2), 300.)
        np.testing.assert_allclose(params[:2]*300,shift,atol=.02)
        self.assertAlmostEqual(params[3],.01,places=4)
        self.assertLess(error,.0001)

    def test_second_voice_retimes_knots(self):
        source = {"shoulders":[[0.,0.,0.,0.,0.,0.],[.5,.1,0.,0.,0.,0.],[1.,0.,0.,0.,0.,0.]]}
        timing = (np.array([0.,.75,1.]),np.array([0.,.50,1.]))
        out = torso.transfer(source, timing)
        self.assertAlmostEqual(out["shoulders"][1][0],.75)
        self.assertEqual(source["shoulders"][1][0],.5)
        self.assertEqual(torso.transfer({},timing),{})


    def test_sleeve_does_not_turn_shoulders(self):
        # A brightly stitched sleeve can furnish many more corners than
        # the line of the shoulders. Its forward motion belongs to the arm.
        top = np.array([[-180,-6], [-165,2], [-10,-10], [4,2], [160,8], [164,-7]])
        sleeve = np.random.default_rng(42).uniform([-220,50],[-150,110],(110,2))
        ref = np.vstack((top,sleeve)).astype(float)
        partial = np.tile([5.,-2.],(len(ref),1))
        partial[len(top):] += [55.,18.]
        out, spread = torso.observe(ref, partial, np.zeros(2), 320.)
        np.testing.assert_allclose(out*320,[5.,-2.,0.,0.],atol=1.e-6)
        self.assertTrue((spread>0).all())
        out, spread = torso.observe(ref[4:], partial[4:], np.zeros(2), 320.)
        self.assertTrue(np.isinf(spread).all())

    def test_relative_observations_bridge_an_occlusion_without_drift(self):
        target = np.zeros((12,4))
        target[:,0] = [0,0,.01,.03,.04,.05,.06,.04,.03,.02,.01,0]
        direct = target.copy()
        absolute = np.full_like(target,.001)
        direct[4:9] = np.nan
        absolute[4:9] = np.inf
        change = np.diff(target,axis=0,prepend=target[:1])
        delta = np.full_like(target,.001)
        delta[0] = np.inf
        out = torso.combine(target, np.full(4,.01), (direct,absolute), (change,delta))
        np.testing.assert_allclose(out,target,atol=1.e-10)
        # With one extreme misplaced bone, a well measured step each side
        # must still agree. The slate remains the exact origin.
        noisy = target.copy()
        noisy[6,0] += .1
        out = torso.combine(noisy, np.full(4,.01), (direct,absolute), (change,delta))
        np.testing.assert_allclose(out[0],0.,atol=1.e-12)
        np.testing.assert_allclose(out,target,atol=.002)

    def test_projected_joint_motion_and_slate_origin(self):
        ends = np.array([[153.,28.],[-147.,26.]])
        line = ends[0]-ends[1]
        span = np.linalg.norm(line)
        pose = np.broadcast_to(ends,(24,2,2)).copy()
        pose[8:]+=np.array([.012,-.01])*span
        pose[8:]+=.03*(ends-ends.mean(0))[:,::-1]*[-1,1]
        pose[13]=np.nan
        x, sigma = torso.line_pose(pose,ends,span)
        np.testing.assert_allclose(x[:8],0.,atol=1.e-12)
        np.testing.assert_allclose(x[8:],np.tile([.012,-.01,0.,.03],(16,1)),atol=1.e-12)
        self.assertTrue((sigma>0).all())

    def test_no_fabric_evidence_or_invalid_camera(self):
        gray = np.zeros((12,180,300),dtype="u1")
        pose = np.zeros((12,33,3))
        pose[:,11:13]=[[220.,95.,1.],[80.,95.,1.]]
        with self.assertRaisesRegex(ValueError, "texture"):
            torso.follow(gray,pose)
        pose[6:,11,2]=0
        with self.assertRaisesRegex(ValueError, "visible"):
            torso.follow(gray,pose)
