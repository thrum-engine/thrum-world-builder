"""Source-clock ball contact, independent of the height and reach of the receiving actor."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.mocap import grip
from thrum_pipeline.sculpt.joint.mocap.sphere import source_clock


class GraspTests(unittest.TestCase):
    def setUp(self):
        self.covered = np.zeros((24,3))
        self.covered[7:13] = np.arange(6)[:,None] / 6 * [.08, .11, .6]
        self.covered[13:]=[.08,.11,.6]
        self.radius = .04
        self.d = np.ones((24,2)) * .64
        self.d[7:,1] = .17
        self.reach = np.array([.21,.21])
        self.ticks = np.arange(24)

    def estimate(self):
        return grip.events(self.covered, self.d, self.reach, self.radius, self.ticks, 16, 24)

    def test_observed_side_survives_mirror_and_a_single_bad_frame(self):
        self.covered[3] = [.7,.5,.5]
        self.d[2,0] = .01
        self.d[22,1] = np.nan
        a=self.estimate()
        np.testing.assert_array_equal(a[0],[-1,-1])
        self.assertIn(a[1,0], [7,8,9])
        self.assertIn(a[1,1], [12,13,14])
        self.d = self.d[:,::-1]
        np.testing.assert_array_equal(self.estimate(), a[::-1])

    def test_a_nearby_foot_and_one_camera_cannot_declare_a_grip(self):
        self.covered[:,:2] = 0
        with self.assertRaisesRegex(ValueError,"camera"):
            self.estimate()

    def test_a_hand_crossing_the_foot_just_once_cannot_carry(self):
        self.d[17:]=.71
        with self.assertRaisesRegex(ValueError,"hand"):
            self.estimate()

    def test_two_hands_must_both_arrive_before_lift(self):
        self.d[11:,0] = .18
        a = self.estimate()
        self.assertGreater(a[0,0],a[1,0])
        self.assertGreaterEqual(a[0,1],a[0,0]+1)

    def test_missing_lift_mixed_sentinel_and_unobserved_ticks_rejected(self):
        for bad in ([[-1,0],[1,2]], [[-1,-1],[-1,-1]], [[-1,-1],[5,4]], [[-1,-1],[0,24]], [[-1,-1],[5,9.1]]):
            with self.assertRaises(ValueError):
                grip.check(np.asarray(bad),self.ticks)
        ticks=self.ticks.copy()
        ticks[9]=8
        with self.assertRaises(ValueError):
            grip.check(np.asarray([[-1,-1],[8,9]]),ticks)

    def test_holds_and_custom_clock_are_shared_with_sphere(self):
        a = np.array([[-1,-1],[3,7]])
        info=dict(clock=[0,1,1.9,3,5,7,9], fps=24, rate=.8)
        samples = source_clock(info, self.ticks, 10, 60)
        contact = grip.sample(a, self.ticks, samples, 6)
        np.testing.assert_array_equal(contact[:,0],np.zeros(10))
        np.testing.assert_allclose(contact[:,1],[0,0,0,0,.5,1,1,1,1,1])
        with self.assertRaisesRegex(ValueError, "lift"):
            grip.sample(a,self.ticks,samples,4)
        line = source_clock(dict(fps=24,rate=1), self.ticks, 70, 60)
        self.assertEqual(line[-1],23)
        self.assertEqual(line[0],0)
        self.assertEqual(len(line),70)

    def test_incomplete_or_reversed_clock_refused(self):
        for clock in ([0,1,3,2],[0,np.nan,2],[]):
            with self.assertRaises(ValueError):
                source_clock(dict(clock=clock),self.ticks,10,60)

    def test_shifted_output_contact_and_earlier_reach_are_caught(self):
        from thrum_pipeline.sculpt.joint.mocap import verify
        ticks = self.ticks
        events = np.array([[-1,-1],[7,12]])
        contact = grip.sample(events, ticks, ticks, 16)
        info = dict(ticks=ticks.tolist(), grasp=events.tolist(), fps=24., rate=1.)
        ball = dict(grip=contact.round(4).tolist(), reach=8/24, clearance=np.zeros_like(contact).tolist())
        row = dict(samples=len(ticks), fps=24., ball=ball)
        verify.grasp(row, info)
        for key, wrong in [('clearance', None), ('clearance', [[0,0]]), ('clearance', -np.ones_like(contact)),
                           ('clearance', np.full_like(contact, np.nan)), ('reach', 7/24), ('grip', np.roll(contact,1,axis=0).round(4).tolist()),
                           ('grip', [list(v[::-1]) for v in contact]), ('grip', contact[:-1].tolist())]:
            with self.assertRaisesRegex(ValueError, "grasp"):
                verify.grasp(dict(row, ball=dict(ball, **{key:wrong})), info)

    def test_disagreeing_real_wrist_rays_are_rejected(self):
        from types import SimpleNamespace
        def camera(x):
            def rays(u):
                d = np.concatenate((u - [x,0], np.ones_like(u[...,:1])),axis=-1)
                return d / np.linalg.norm(d, axis=-1, keepdims=True)
            return SimpleNamespace(eye=np.array([x,0,0]),focal=640,rays=rays)
        marks = np.array([[[[.25,.04],[.65,.04]]],[[[.25,.04],[.65,-.25]]]])
        d = grip.wrist_distances((camera(-1),camera(1)), marks, np.array([[.25,0.,1.]]),.04)
        self.assertAlmostEqual(d[0,0],.04)
        self.assertTrue(np.isnan(d[0,1]))

    def test_confirmed_lift_is_not_the_first_movement_of_the_object(self):
        from thrum_pipeline.sculpt.joint.mocap import sphere
        q = np.tile([0.,.04,0.],(24,1))
        q[3,1] += .0008
        q[9:,0] += .002
        q[11:15,1] = [.039,.041,.045,.049]
        q[15:,1] += np.linspace(.015,.18,9)
        info = dict(ticks=self.ticks, fps=24, rate=1., origin=[0.,0.], head=0., mid=[0.,0.],
                    scale=1., grasp=[[-1,-1],[7,11]])
        _, path, lift = sphere.trajectory(q,q[0],.04,info,24,24)
        self.assertEqual(lift,15)
        self.assertEqual(path[3,1],.04)
        self.assertGreaterEqual(path[:,1].min(),.04)
        np.testing.assert_allclose(path[12:],q[12:])
        self.assertAlmostEqual(path[10,0],.002)

if __name__=="__main__":
    unittest.main()

