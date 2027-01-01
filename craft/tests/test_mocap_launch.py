"""Height, elapsed time and support must refer to the same contact instants."""
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.mocap import landing, make
from thrum_pipeline.sculpt.joint.mocap.balance import flights


class Launch(unittest.TestCase):
    def setUp(self):
        self.rate = 60.
        self.a, self.b = 22, 56
        self.stance = np.ones((89, 6), bool)
        self.stance[self.a:self.b] = False
        self.H = np.ones(len(self.stance))
        self.H[10] = .75
        self.H[self.a-1:self.a+1] = (.94, .98)
        self.H[self.b-1:self.b+1] = (1.01, .97)

    def test_limit_uses_both_half_sample_contacts(self):
        t = (self.b-self.a)/self.rate
        v = (.99 - .96)/t + .5 * landing.G * t
        expected = 2 * landing.G * (.96-.75) * (landing.PUSH-1) / v**2
        with patch.object(landing, 'heart', return_value=self.H):
            share = landing.able(None, None, None, self.stance, self.rate)
        self.assertLess(expected, 1)
        self.assertAlmostEqual(share[0], expected)

    def test_shorter_flight_preserves_observed_contact_time_in_original_clock(self):
        # The ankle becomes visible after the toe has left the floor.
        base = np.linspace(0, 40., len(self.stance))
        tuned = self.stance.copy()
        tuned[self.a:self.a+2] = tuned[self.a-1]
        new, stands = make.launch_clock(base, tuned, [.64])
        self.assertTrue((np.diff(new) > 0).all())
        np.testing.assert_allclose(new[[0,-1]], base[[0,-1]])
        ((left, right),) = flights(stands)
        self.assertAlmostEqual(right-left, .8*(self.b-self.a-2), delta=1)
        for actual, original in ((left, self.a+2), (right, self.b)):
            self.assertAlmostEqual(new[actual-1:actual+1].mean(), base[original-1:original+1].mean(),
                                   delta=(base[1]-base[0])*.65)
        np.testing.assert_array_equal(stands[:, 0], stands[:, 5])
