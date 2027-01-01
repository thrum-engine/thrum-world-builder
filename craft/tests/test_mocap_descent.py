"""An extra solver round must not undo the contact it just achieved."""
import unittest
import numpy as np


class Backtrack(unittest.TestCase):
    def test_swing_passing_the_floor_does_not_lift_a_planted_foot(self):
        from thrum_pipeline.sculpt.joint.mocap.descent import Descent

        fit = Descent()
        both = np.array([-.002, .010])
        def cost(y):
            # One soft contact and a unilateral floor for both feet.
            return dict(height=(y[0]+.002)**2, under=np.minimum(y+.002,0.) @ np.minimum(y+.002,0.),
                        film=(y[1]-.001)**2)
        accepted, x = fit.consider(both, cost(both))
        self.assertTrue(accepted)
        # A linearised change at the swing toe need not be feasible.
        toe = np.array([-.002, -.030])
        accepted, x = fit.consider(toe, cost(toe))
        self.assertFalse(accepted)
        np.testing.assert_array_equal(fit.best, both)
        self.assertTrue(np.all(x>=toe) and np.all(x<=both))
        accepted, x = fit.consider(x, cost(x))
        self.assertFalse(accepted)
        accepted, x = fit.consider(x, cost(x))
        self.assertTrue(accepted)
        self.assertLess(sum(cost(fit.best).values()), sum(cost(both).values()))

    def test_never_return_an_unevaluated_or_nonfinite_pose(self):
        from thrum_pipeline.sculpt.joint.mocap.descent import Descent

        fit = Descent()
        with self.assertRaises(ValueError):
            fit.consider(np.array([1.]), {"solver": np.nan})
        fit.consider(np.array([1.]), {"solver": 2.})
        self.assertFalse(fit.consider(np.array([2.]), {"solver": np.inf})[0])
        self.assertFalse(fit.consider(np.array([.5]), {"solver": 3.})[0])
        np.testing.assert_array_equal(fit.best, [1.])
        self.assertTrue(fit.consider(np.array([1.5]), {"film": .25, "feet": .8})[0])
        np.testing.assert_array_equal(fit.best, [1.5])
