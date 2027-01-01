"""Camera time is measured before inverse kinematics. Both views keep one clock."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.mocap.exposures import exposures, events


class FrameTimes(unittest.TestCase):
    def record(self, t):
        v = np.array([[2,1],[9,0],[-8,4],[12,-2],[.5,-6.]])
        return t[:,None,None]*v[None], 14*np.sqrt(np.diff(t))

    def test_uniform(self):
        ticks = np.arange(53)
        np.testing.assert_array_equal(exposures(*self.record(ticks)),ticks)

    def test_gaps_preserve_both_ends(self):
        t = np.r_[0,np.cumsum([0,1,1,2,1]*9)]
        p,delta = self.record(t)
        p[7:16,1]=np.nan
        out = exposures(p,delta)
        np.testing.assert_array_equal(out,t)
        self.assertEqual(len(np.unique(out)),37)

    def test_foot_halts_while_another_marker_moves(self):
        t = np.r_[0,np.cumsum([0,1,1,2,1]*9)]
        p,delta = self.record(t)
        # An intermittent tracker can repeat marks on its own.
        np.testing.assert_array_equal(exposures(p,np.ones(len(delta))),np.arange(len(t)))

    def test_single_stop_or_stationary_pose_does_not_change_timing(self):
        x = np.arange(30)
        t = x.copy()
        t[6]=t[5]
        for times in (t,np.zeros(len(t)),np.r_[x[:12],np.repeat(11,10),x[12:20]]):
            np.testing.assert_array_equal(exposures(*self.record(times)),x)
