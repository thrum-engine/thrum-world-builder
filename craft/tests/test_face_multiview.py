"""Camera order, VIDEO layout, exposure agreement, and common GNM motion."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from thrum_pipeline.sculpt.joint.speech import agreement, landmarks
from thrum_pipeline.sculpt.joint.speech import multiview as rig
from thrum_pipeline.sculpt.joint.speech import posture


class Live(unittest.TestCase):
    def test_speaking_keeps_starting_pose_and_later_nods(self):
        baseline = Rotation.from_euler("YXZ", [-8., 4., 1.], degrees=True)
        nod = Rotation.from_euler("x", 3., degrees=True)
        ray = np.array([.03, .14, -1.])
        target = np.array([0., 1.6, .1])
        aim = posture.toward(ray)
        views = []
        for r in (baseline, baseline, nod*baseline):
            cam = aim.inv()*r
            x, y, z = cam.as_matrix()
            views.append(dict(position=target-cam.inv().apply(ray), right=x, up=y, back=z))
        turns = posture.placed(views, target, slice(0,2))
        np.testing.assert_allclose(turns[0].as_matrix(), baseline.as_matrix(), atol=1e-10)
        np.testing.assert_allclose((turns[-1]*turns[0].inv()).as_matrix(), nod.as_matrix(), atol=1e-10)
        with self.assertRaises(ValueError):
            posture.toward(np.array([0., 0., 1.]))

    def test_isolated_early_mouth_release_survives_whole_line_check(self):
        take = self.demo()
        gaps = take["points"][:, :, 14, 1]
        gaps[31:40] = 0.
        gaps[40:45, 0] = [.10, .15, .16, .14, .12]
        gaps[38:45, 1] = [.06, .12, .15, .165, .16, .14, .12]
        whole = agreement.lag(*gaps.T, 24)
        self.assertEqual(whole["lag"], 0)
        self.assertGreater(whole["together"], .9)
        review = agreement.comparison(take)
        self.assertFalse(review["usable"])
        self.assertTrue(any("stroke" in r for r in review["reviews"]))
        # An independent pixel track can confirm an isolated delay.
        wet = gaps * [103., 80.] + [.4, .9]
        report = agreement.comparison(take, central=wet)
        self.assertFalse(report["usable"])
        self.assertTrue(any("stroke" in r for r in report["reasons"]))
        # A tracker missing the event cannot clear the recording.
        wet[37:43, 1] = np.nan
        self.assertFalse(agreement.comparison(take, central=wet)["usable"])
        # If the edge pixels coincide, retain the review and the measured clock.
        wet[:, 1] = .83*wet[:, 0] + .7
        self.assertTrue(agreement.comparison(take, central=wet)["usable"])

    def test_release_and_seal_are_time_reversals(self):
        a = np.r_[np.zeros(13), .04, .11, .13, .12, .08, .03, np.zeros(13)]
        b = .91*np.roll(a, 2)+.012
        for direction in (1, -1):
            x, y = a[::direction], b[::direction]
            edges = list(agreement.stroke_times(x, y, 24.))
            self.assertEqual(len(edges), 2)
            for pair in edges:
                np.testing.assert_allclose(agreement.offsets([x, y], pair), 2*direction)
                self.assertIsNone(agreement.offsets([x, np.zeros_like(y)], pair))

    def test_small_movements_and_lost_edges_do_not_create_strokes(self):
        a = np.r_[np.zeros(10), .03, .05, .06, .04, .03, np.zeros(10)]
        self.assertFalse(list(agreement.stroke_times(a, a, 24.)))
        g = np.r_[np.zeros(10), .03, .06, .1, .08, .04, np.zeros(10)]
        other = g.copy()
        other[11:14] = np.nan
        self.assertFalse(list(agreement.stroke_times(g, other, 24.)))

    def test_single_closure_can_only_be_timed_at_crossings(self):
        x = np.linspace(0, 1, 24)
        a = (1-x)**2
        self.assertAlmostEqual(agreement.passage(a, a*.8+.1), 0.)
        self.assertGreater(agreement.passage(a, 1.-x**2), 2.)
        self.assertIsNone(agreement.passage(a, 1.-a))
        self.assertIsNone(agreement.passage(a, np.abs(x-.6)))
        self.assertIsNone(agreement.passage(a, np.zeros_like(x)))
        a[5] = np.nan
        self.assertIsNone(agreement.passage(a, 1.-x))

    def test_reserved_indices_and_local_coordinates(self):
        points = [SimpleNamespace(x=.25,y=.8,z=-.3)] * 478
        labels = [SimpleNamespace(category_name=f"key{i}",score=i/52) for i in range(52)]
        packet = SimpleNamespace(face_landmarks=[points], face_blendshapes=[labels],
                                 facial_transformation_matrixes=[np.eye(4)])
        names, xyz, weights, r = landmarks.frame(packet,360,400)
        self.assertEqual(len(names),52)
        self.assertEqual(names[21],"key21")
        self.assertEqual(xyz.shape,(478,3))
        np.testing.assert_allclose(xyz[477],[90,320,-108])
        self.assertAlmostEqual(weights[21],21/52)
        np.testing.assert_array_equal(r,np.eye(4))
        labels[5].category_name = "key6"
        with self.assertRaises(ValueError):
            landmarks.frame(packet,360,400)
        packet.face_landmarks = []
        self.assertIsNone(landmarks.frame(packet,360,400))

    def test_distinct_cameras(self):
        size = [800,512]
        p = dict(version=1,size=size,views=[dict(yaw=0,panel=[0,0,400,512]),
                                       dict(yaw=45,panel=[400,0,400,512])])
        self.assertEqual(landmarks.rectangles(size,p)[1],p["views"][1]["panel"])
        p["views"][1]["yaw"]=0
        with self.assertRaisesRegex(ValueError,"distinct"):
            landmarks.rectangles(size,p)
        p["views"][1].update(yaw=-45,panel=[399,0,400,512])
        with self.assertRaisesRegex(ValueError,"overlap"):
            landmarks.rectangles(size,p)
        p["views"][1]["panel"][0] = 401
        with self.assertRaisesRegex(ValueError,"outside"):
            landmarks.rectangles(size,p)

    @staticmethod
    def demo():
        t=np.arange(128)/24
        z=.09+.03*np.sin(t*np.pi*3)+.04*np.sin(t*np.pi*5.125)
        p=np.zeros((len(t),2,478,3))
        p[:,:,263,0] = 1.
        p[:,:,14,1] = z[:,None]
        return dict(points=p,names=["jawOpen","mouthSmileLeft","mouthSmileRight","eyeBlinkLeft",
                      "eyeBlinkRight","browInnerUp"],seconds=t,scores=np.zeros((len(t),2,6)),fps=24.)

    def test_onset_in_a_discarded_margin_needs_both_camera_tracks(self):
        track = self.demo()
        # At 24Hz the first local comparison uses frames 4 through 19.
        # The word starts at 20. Both real observations still include it.
        q = track["points"][:, 0, 14, 1].copy()
        q[:20] = 0.
        q[20:27] = [.03, .065, .097, .12, .13, .121, .095]
        track["points"][:, :, 14, 1] = q[:, None]
        wet = np.column_stack((q, q * 1.1))
        first = agreement.comparison(track)
        self.assertFalse(first["usable"])
        self.assertEqual(first["reviews"][0]["margin"], 4)
        together = agreement.comparison(track, central=wet)
        self.assertTrue(together["usable"])
        self.assertEqual(together["reviews"][0]["glr"]["lag"], 0)
        wet[:, 1] = np.roll(q, 3)
        self.assertFalse(agreement.comparison(track, central=wet)["usable"])
        wet[:, 1] = 0
        self.assertFalse(agreement.comparison(track, central=wet)["usable"])

    def test_window_keeps_real_samples_beyond_local_boundary(self):
        q = np.r_[np.zeros(20), .02, .09, .12, .14, .12, .03, np.zeros(26)]
        self.assertIsNone(agreement.lag(q[:24], q[:24], 24))
        for sign in (-1, 0, 1, 3):
            delayed = np.roll(q, sign)
            read = agreement.lag(q, delayed, 24, window=slice(0, 24))
            self.assertEqual(read["lag"], sign)
            reverse = agreement.lag(q[::-1], delayed[::-1], 24,
                                    window=slice(len(q)-24, len(q)))
            self.assertEqual(reverse["lag"], -sign)

    def test_reject_a_different_reading_of_one_word(self):
        d = self.demo()
        self.assertTrue(agreement.comparison(d)["usable"])
        d["points"][48:72,1] = d["points"][43:67,1]
        bad = agreement.comparison(d)
        self.assertFalse(bad["usable"])
        self.assertTrue(any("local" in s for s in bad["reasons"]))
        self.assertFalse(agreement.comparison(d, central=np.tile(d["seconds"][:,None], (1,2)))["usable"])

    def test_monotone_delay_needs_independent_corroboration(self):
        d = self.demo()
        # A long terminal closure at different apparent speeds across views.
        t = np.linspace(0,1,24)
        d["points"] = d["points"][:120].copy()
        d["scores"] = d["scores"][:120].copy()
        d["seconds"] = d["seconds"][:120]
        d["points"][96:,0,14,1] = .12*(1-t)**2
        d["points"][96:,1,14,1] = .12*(1-t)**4
        report = agreement.comparison(d)
        self.assertTrue(report["reviews"])
        self.assertFalse(report["usable"])
        wet = np.tile(d["points"][:,0,14,1:2], (1,2))
        self.assertTrue(agreement.comparison(d, central=wet)["usable"])
        with self.assertRaises(ValueError):
            agreement.comparison(d, central=wet[1:])

    def test_motion_inside_a_sustained_closed_lid_is_not_a_new_blink(self):
        time = np.arange(120) / 24
        gap = np.full((120, 2), .09)
        score = np.full(120, .11)
        # One short closure, followed by a prolonged look down with small
        # tracking fluctuations in both lids but no reopening.
        gap[13:16] *= .2
        score[14] = .83
        gap[34:] = .013
        score[34:] = .61
        gap[49:52] = .004
        gap[94:98] = .003
        blink = agreement.blink_times(time, 24., score, gap)
        self.assertIn(14/24, blink)
        self.assertFalse(any(t > 40/24 for t in blink))

    def test_match_lids_with_different_views_of_sustained_downward_gaze(self):
        data = self.demo()
        lids = [374, 380, 373, 145, 144, 153]
        p = data["points"][..., 1]
        p[:, :, lids] = .10
        p[15:18, 0, lids] = .02
        p[15:18, 1, lids] = .045
        data["scores"][16, 0, 3:5] = .8
        data["scores"][16, 1, 3:5] = .3
        # Both views show the same downward gaze for most of the shot.
        p[30:, 0, lids] = .009
        p[30:, 1, lids] = .04
        data["scores"][30:, 0, 3:5] = .63
        data["scores"][30:, 1, 3:5] = .32
        p[72:75, 1, lids] = .014
        data['scores'][73, 1, 3:5] = .60
        report = agreement.comparison(data)
        self.assertTrue(report["usable"], report["reasons"])
        self.assertEqual(report["blinks"], [[16/24], [16/24]])
        # Keeping the other eye pair wide open for that blink must fail.
        p[15:18, 1, lids] = .10
        self.assertFalse(agreement.comparison(data)["usable"])

    def test_an_extra_blink_cannot_hide_behind_accurate_lips(self):
        for cam in (0, 1):
            data = self.demo()
            data["scores"][49, cam, 3:5] = .91
            bad = agreement.comparison(data)
            self.assertTrue(any("blink" in s for s in bad["reasons"]))
            self.assertFalse(agreement.comparison(data, central=data["points"][:,:,14,1])["usable"])
            data["scores"][50, 1-cam, 3:5] = .8
            self.assertTrue(agreement.comparison(data)["usable"])

    def test_oblique_camera_loses_classifier_but_both_lids_close(self):
        for cam in (0, 1):
            data = self.demo()
            p = data["points"][..., 1]
            left, right = [374, 380, 373], [145, 144, 153]
            p[:, :, left] = .08
            p[:, :, right] = .05
            data["scores"][90, cam, 3:5] = .28
            p[89:92, cam, left] *= np.array([.6,.4,.6])[:, None]
            self.assertTrue(agreement.comparison(data)["usable"])  # one eye only
            p[90, cam, right] *= .4
            self.assertTrue(agreement.comparison(data)["usable"])  # a single bad frame
            p[89, cam, right] *= .6
            report = agreement.comparison(data)
            self.assertEqual(report["blinks"][cam], [90/24])
            self.assertFalse(report["usable"])
            p[91, 1-cam, left+right] *= .55
            self.assertTrue(agreement.comparison(data)["usable"])

    def test_loss_and_constant_time(self):
        d = self.demo()
        d["points"][15:,1] = np.nan
        self.assertFalse(agreement.comparison(d)["usable"])
        d = self.demo()
        d["seconds"][5]=d["seconds"][4]
        self.assertFalse(agreement.comparison(d)["usable"])

    def test_measure_matches_despite_camera_roll_and_pan(self):
        p=self.demo()
        p["points"][:,1]=p["points"][:,1]@Rotation.from_euler("z",.3).as_matrix()*52+[3,5,0]
        m=landmarks.measures(p)
        np.testing.assert_allclose(m["opening"][:,0],m["opening"][:,1])
        self.assertTrue(agreement.comparison(p)["usable"])

    def test_camera_calibration_recovers_fixed_baselines(self):
        r=Rotation.from_euler("YXZ",np.random.default_rng(42).normal(size=(20,3))*.1).as_matrix()
        th=np.zeros((20,rig.N+10))
        th[:,rig.PLACE]=np.random.default_rng(27).normal(size=(20,3))*.1+[.1,.1,1]
        rel=Rotation.from_euler("Y",[[-.65],[.85]]).as_matrix()
        offsets=np.array([[.4,.1,.3],[-.1,-.4,.95]])
        turns,heads=[r],[th]
        for a,b in zip(rel,offsets):
            qa,ra=zip(*(rig.move_to_camera(q,t,a,b) for q,t in zip(th,r)))
            turns.append(np.array(ra))
            heads.append(np.array(qa))
        a,b,diags=rig.camera_fit(np.array(heads),np.array(turns))
        np.testing.assert_allclose(a[1:],rel,atol=1.e-12)
        np.testing.assert_allclose(b[1:],offsets,atol=1.e-12)
        self.assertLess(float(np.max(abs(diags))),1.e-9)

    def test_synchronised_lips_cannot_excuse_different_head_turns(self):
        keys = rig.calibrated_frames(90)
        n = len(keys)
        # A steady turn, simultaneously observed in three views. The
        # profile turns less than half as far in the second recording.
        motion = np.linspace(0., -25., n)
        def poses(last):
            return Rotation.from_euler("y", np.array([motion, 45.+motion, 90.+last]).reshape(-1,1),
                                       degrees=True).as_matrix().reshape(3,n,3,3)
        th = np.zeros((3,n,rig.N+10))
        p = np.broadcast_to(np.array([[80.,0.],[-80.,0.],[0.,80.],[0.,-80.]]), (3,n,4,2))
        noise = np.ones(p.shape[:-1])*1.5
        def read(last):
            errors = rig.camera_fit(th, poses(last))[2]
            return rig.rotation_check(p, noise, errors, keys)
        self.assertTrue(all(c["usable"] for c in read(motion)))
        good, bad = read(.4*motion)
        self.assertTrue(good["usable"])
        self.assertFalse(bad["usable"])
        self.assertEqual(bad["panel"], 3)
        self.assertIn(bad["frame"], [0,89])

    def test_rigid_camera_uncertainty_follows_the_image_scale(self):
        p = np.broadcast_to(np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]), (2,1,4,2))
        u = np.full((2,1,4), .02)
        residual = np.array([[[0.,0.]], [[.75,2.]]])
        a = rig.rotation_check(p,u,residual,[23])
        self.assertEqual(a,rig.rotation_check(10*p + 5,10*u,residual,[23]))
        for invalid in [np.zeros_like(u), np.full_like(u,np.inf), u[:1]]:
            with self.assertRaises(ValueError):
                rig.rotation_check(p,invalid,residual,[23])
        with self.assertRaises(ValueError):
            rig.rotation_check(np.zeros_like(p),u,residual,[23])
