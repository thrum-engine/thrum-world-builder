"""Camera calibration, exposure masks and temporally sparse image constraints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from thrum_pipeline.sculpt.joint.mocap import plates, multiview
from thrum_pipeline.sculpt.joint.mocap.contours import intervals
from thrum_pipeline.sculpt.joint.mocap.solve import Rows, D
from thrum_pipeline.sculpt.joint.mocap.stereo import camera


def fixture():
    poses = {name:[.01*i,.2*i,0.] for i,name in enumerate((*multiview.BANDS,
             "LeftForeArm","RightForeArm","LeftLeg","RightLeg"))}
    def view(yaw):
        R = Rotation.from_euler("y",yaw)
        spec = dict(width=320,height=448,focal=800,eye=R.apply([0,.7,3]).tolist(),
                    quaternion=R.as_quat().tolist())
        v = multiview.View.load(spec)
        spec["joints"] = {name:v.project(np.array(x)).tolist() for name,x in poses.items()}
        return spec
    return dict(cameras=[view(0),view(np.pi/2)],model="body",wear="sport",pose=poses,size=[640,448])


class GaitPlates(unittest.TestCase):
    def test_slow_jump_uses_measured_centre_of_mass_and_one_clock(self):
        from types import SimpleNamespace
        from thrum_pipeline.sculpt.joint.mocap import balance, clip, stereo
        fps = 24
        stamps = np.arange(60)
        support = np.ones((len(stamps),4),dtype=bool)
        support[20:40] = False
        # A half-speed take with a short flight on a fixed camera.
        t = (stamps-29.5)/(fps*2)
        point = np.zeros((len(stamps),3))
        point[:,1] = 1.15 - .5*balance.G*t*t
        engine = SimpleNamespace(heart=lambda pose:(torch.tensor(point),))
        read = balance.Balance.slow(engine, {}, support, fps)
        self.assertAlmostEqual(read["rate"], 2.)
        flight = dict(planted=support, **read)
        rate = stereo.playback_rate("act",flight)
        self.assertAlmostEqual(rate,2.)
        self.assertEqual(stereo.playback_rate("act",flight,1.),1.)
        self.assertEqual(stereo.playback_rate("cycle",flight),1.)
        self.assertEqual(stereo.playback_rate("act",dict(planted=~np.zeros_like(support))),1.)
        when = clip.paced(support,fps,rate)
        np.testing.assert_array_equal(when[[0,-1]],[0,len(stamps)-1])
        self.assertTrue(np.all(np.diff(when)>0))
        mid = np.interp([22.,38.],when,np.arange(len(when)))/clip.RATE
        self.assertAlmostEqual(mid[1]-mid[0],16/(fps*rate),delta=1/clip.RATE)
        for bad in (0,-1,np.nan):
            with self.assertRaises(ValueError):
                stereo.playback_rate("act",flight,bad)

    def test_select_unambiguous_synchronous_pair(self):
        def row(lag, body=0, wrist=0):
            return dict(LeftFoot={"valid":32}, RightFoot={"valid":31},
                        ankles=dict(best=dict(lag=lag), median_mm=10.),
                        opposite_ankles=dict(median_mm=92.),
                        joints=dict(best=dict(lag=body)), wrists=dict(best=dict(lag=wrist)))
        pairs = {(0,1):row(-1), (0,2):row(-1), (1,2):row(0)}
        self.assertEqual(plates.cycle_panels(pairs),[1,2])
        for bad in (row(0,1), row(0,0,-1), row(-1), dict(row(0), wrists={})):
            with self.assertRaises(ValueError):
                plates.cycle_panels({**pairs, (1,2):bad})
        pairs[0,2] = row(0)
        with self.assertRaises(ValueError):
            plates.cycle_panels(pairs)
        pairs[0,1] = row(0)
        self.assertEqual(plates.cycle_panels(pairs),[0,1,2])

    def test_select_keeps_camera_pixels_and_markers_together(self):
        meta = dict(size=[18, 8], cameras=["x","y","z"])
        frames = np.concatenate([np.full((4,8,6,3),i) for i in range(3)],axis=2)
        data = dict(marks=np.arange(3), pose=10 + np.arange(3), deep=20 + np.arange(3), fps=24)
        sheet, d, panels = plates.restrict(meta, data, frames, [1,2])
        self.assertEqual(sheet, dict(size=[12,8], cameras=["y","z"]))
        np.testing.assert_array_equal(panels,frames[:,:,6:])
        for tag in ("marks","pose","deep"):
            np.testing.assert_array_equal(d[tag], data[tag][1:])
        self.assertEqual(d["fps"],24)
        self.assertEqual(meta["size"],[18,8])
        for bad in ([2],[0,0],[-1,0],[1,3]):
            with self.assertRaises(ValueError):
                plates.restrict(meta, data, frames, bad)

    def test_wave_timing_observes_wrist_even_when_elbow_is_hidden(self):
        a, b = [multiview.View.load(x) for x in fixture()["cameras"]]
        t = np.arange(96)/24
        x = np.zeros((len(t), 4, 3))
        x[:,1,1] = 1.+.2*np.sin(t*5)+.1*np.cos(t*2)
        m = np.zeros((2,len(t),4,6))
        m[0,:,:,:2], m[1,:,:,:2] = a.project(x), b.project(x)
        data = dict(marks=m, pose=np.zeros((2,len(t),33,3)), fps=24)
        check = lambda: plates.check_motion((a,b),data,"act")
        r = check()
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["markers"],["RightHand"])
        m[1] = np.roll(m[1],4,axis=0)
        self.assertFalse(check()["ok"])
        m[:,:,1] = np.nan
        self.assertFalse(check()["ok"])

    def test_only_first_pose_is_available(self):
        with TemporaryDirectory() as d:
            file = Path(d)/"control.json"
            start = fixture()
            file.write_text(json.dumps([start,{"invalid": True}]))
            self.assertEqual(plates.first(file),start)
            start["cameras"][1]["joints"]["LeftHand"][0] += 5
            file.write_text(json.dumps(start))
            with self.assertRaisesRegex(ValueError,"projection"):
                plates.first(file)
            start["wear"] = ""
            file.write_text(json.dumps(start))
            with self.assertRaisesRegex(ValueError,"dressed"):
                plates.first(file)

    def test_raise_or_cross_a_hand(self):
        from thrum_pipeline.sculpt.joint.mocap import multiview
        p = np.zeros((33,3))
        p[[15,16,27,28]]=[[216,90,1],[190,592,1],[216,682,1],[180,660,1]]
        self.assertEqual(multiview.band_slot(211,94,512,704,0,p),0)
        self.assertEqual(multiview.band_slot(190,578,512,704,1,p),1)
        self.assertEqual(multiview.band_slot(198,679,512,704,0,p),2)

    def test_transfer_changes_stride_retains_angles_timing_and_source(self):
        from thrum_pipeline.sculpt.joint.mocap import stereo
        names=["x","y","z","yaw","pitch"]
        th=np.arange(20,dtype=float).reshape(4,5)
        track=dict(th=th.copy(),belt=np.array([.5,-1.]),leg=.7,channels=names,ticks=np.arange(4))
        result=stereo.transfer(track,names,1.05)
        np.testing.assert_array_equal(track["th"],th)
        np.testing.assert_array_equal(result["th"][:,3:],th[:,3:])
        np.testing.assert_allclose(result["th"][:,:3],th[:,:3]*1.5)
        np.testing.assert_allclose(result["belt"],[.75,-1.5])
        np.testing.assert_array_equal(result["ticks"],track["ticks"])
        with self.assertRaisesRegex(ValueError,"Incompatible"):
            stereo.transfer(track,names[::-1],.72)

    def test_camera_and_jacobian(self):
        rng = np.random.default_rng(39)
        for cfg in fixture()["cameras"]:
            view = multiview.View.load(cfg)
            c = camera(view)
            points = rng.normal(size=(8,3))*.4
            uv, slope, _ = c.see(torch.tensor(points), True)
            np.testing.assert_allclose(uv.numpy(),view.project(points),atol=1.e-10)
            for i, d in enumerate(np.eye(3)*.00001):
                diff = (view.project(points+d) - view.project(points-d))/.00002
                np.testing.assert_allclose(slope[:,:,i],diff,atol=1.e-6)

    def test_clock_omits_repetition_and_preserves_a_missing_tick(self):
        ticks = np.r_[0,np.cumsum([0,1,1,2,1]*9)]
        p = ticks[:,None,None]*np.array([[[1.,5.],[2.,4.],[-5.,0.],[8.,1.]]])
        cuffs = np.stack((p,-p))
        clock = plates.Clock.from_marks(cuffs, np.diff(ticks)*12.)
        np.testing.assert_array_equal(clock.ticks,ticks)
        self.assertTrue(np.isnan(clock.track(p)[3]).all())
        edge = np.column_stack((np.arange(len(p)), p[:,0,:]))
        got = clock.edges(edge)
        np.testing.assert_array_equal(got[:,0],np.unique(ticks))
        np.testing.assert_array_equal(got[:,1],np.unique(ticks))

    def test_sparse_flow_is_the_full_system(self):
        rng = np.random.default_rng(22)
        p = np.array([0,1,3,4,6,8])
        F,K,N = 9,5,4
        shape = (len(p)-1,N)
        J = rng.normal(size=(*shape,K))
        Q = rng.normal(size=J.shape)
        w, r = rng.uniform(size=shape),rng.normal(size=shape)
        T = torch.tensor
        R = Rows(F,K,0)
        intervals(R,T(p[:-1]),T(np.diff(p)),T(r),T(J),T(Q),T(w))
        H = np.eye(F*K)
        g = np.zeros(F*K)
        for i,(a,b) in enumerate(zip(p,p[1:])):
            u = np.zeros((N,F*K))
            u[:,a*K:(a+1)*K], u[:,b*K:(b+1)*K] = J[i], Q[i]
            H += u.T @ (w[i,:,None]*u)
            g += u.T @ (w[i]*r[i])
        dx, _ = R.solve(torch.ones(K,dtype=D),torch.empty(0,dtype=D))
        np.testing.assert_allclose(dx.numpy().ravel(),np.linalg.solve(H,-g),atol=1e-10)
        np.testing.assert_array_equal(dx.numpy()[[2,5,7]],np.zeros((3,K)))

    def test_coloured_floor_is_not_a_foot(self):
        frame = np.full((220,200,3),245,np.uint8)
        frame[160:,15:-15] = [40,46,51]
        frame[77:197,75:95] = [126,93,76]
        pose = np.zeros((1,33,3))
        pose[0,11:13,1] = 70
        rows = plates.edges(frame[None],pose)
        self.assertGreater(len(rows),10)
        self.assertTrue(np.all((rows[:,1] > 72) & (rows[:,1] < 98)))
        self.assertAlmostEqual(rows[:,2].max(),197,delta=2.)

    def test_async_or_crossed_plates_are_refused(self):
        report = dict(LeftFoot={"valid":32}, RightFoot={"valid":33},
                      ankles={"median_mm":8.,"best":{"lag":0}}, opposite_ankles={"median_mm":90.})
        plates.check(report)
        report["ankles"]["best"]["lag"] = 2
        with self.assertRaisesRegex(ValueError,"time"):
            plates.check(report)
        report["opposite_ankles"]["median_mm"] = 2.
        with self.assertRaisesRegex(ValueError,"left and right"):
            plates.check(report)
