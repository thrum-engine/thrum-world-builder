"""An open loop cannot be used as the observed lip contour."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from thrum_pipeline.sculpt.joint.lip_boundary import lip_loop


def mesh(quads, upper, lower):
    n = 1+max(max(q) for q in quads)
    points=Mock()
    points.numpy.return_value=np.array([[-2.,0,0],[0.,-1,0],[2.,0,0],[0.,1.,0]]*(n//4))
    return SimpleNamespace(
        v0=points, quads=np.asarray(quads),
        groups=dict(skin_exterior=np.ones(n),upper_lip=np.isin(np.arange(n), upper),
                    lower_lip=np.isin(np.arange(n),lower))
    )


class MouthBoundary(unittest.TestCase):
    def test_follow_names_across_the_two_corners_even_if_the_lips_overlap(self):
        for order in [[0,1,2,3], [3,2,1,0]]:
            upper, lower = lip_loop(mesh([order], [0,1,2],[0,2,3]))
            self.assertEqual(upper.tolist(),[0,1,2])
            self.assertEqual(lower.tolist(),[0,3,2])

    def test_bad_topology_stops_instead_of_traversing_forever(self):
        for bad in [mesh([[0,1,2,3]],[],[]),
                    mesh([[0,1,2,3]],[0,1],[2]),
                    mesh([[0,1,2,3],[4,5,6,7]],range(8),[])]:
            with self.assertRaises(ValueError):
                lip_loop(bad)

