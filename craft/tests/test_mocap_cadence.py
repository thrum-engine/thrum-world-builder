"""Visible events are independent observations from a common exposure clock."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.mocap.cadence import lifts, match_events, compare_lifts


class TestCadence(unittest.TestCase):
    def setUp(self):
        time = np.arange(120)
        self.m = np.full((2, len(time), 4, 6), np.nan)
        self.m[:, :, 2, 1] = 720 + 33*np.cos(time*2*np.pi/24)
        self.m[:, :, 3, 1] = 720 - 33*np.cos(time*2*np.pi/24)

    def test_swap(self):
        self.m[1] = self.m[1, :, [0,1,3,2], :].transpose(1,0,2)
        d = compare_lifts(self.m,24,896)
        self.assertEqual(d["same"]["left"]["offsets"], [])
        self.assertEqual(d["opposite"]["left"]["offsets"], [0]*5)

    def test_delay_and_recovery(self):
        self.m[1,:60] = np.roll(self.m[1,:60],3,0)
        d = compare_lifts(self.m,24,896)
        self.assertEqual(d["same"]["left"]["offsets"], [3,3,0,0,0])

    def test_hidden(self):
        y = self.m[0,:,2,1].copy()
        y[8:17] = np.nan
        y[35] = np.nan
        self.assertEqual(lifts(y,24,896), [36,60,84,108])
        self.assertEqual(lifts(np.full_like(y,np.nan),24,896), [])
        self.assertEqual(lifts(np.ones_like(y),24,896), [])
        self.assertEqual(match_events([], [3],24.)["unpaired_side"], [3])

    def test_never_explain_two_events_with_one(self):
        pairs = match_events([7,13,30],[11,28],24.)
        self.assertEqual(pairs["offsets"], [-2,-2])
        self.assertEqual(pairs["unpaired_front"], [7])
