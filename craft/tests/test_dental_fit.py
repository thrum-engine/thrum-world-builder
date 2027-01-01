"""Camera calibration must use the exact same dental cast at every iteration."""
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_teeth as mt


class FixedCast(unittest.TestCase):
    def test_only_the_picture_moves_on_an_unseen_frame(self):
        t = mt.Teeth()
        v = np.zeros((len(mt.ALL), mt.N))
        v[:, 0] = np.tile(np.arange(len(v)//2), 2) * 7
        # The shape prior would otherwise change this incisor.
        v[mt.ALL.index(21), mt.AXES["wide"]] = 0.06
        p = mt.Picture("film_camera", np.zeros((1, 1, 3)), np.eye(3),
                       np.array([0., 0., 500.]), 750., np.zeros(2),
                       (np.eye(3), np.zeros(3)), np.zeros((1, 1)), False)
        fit = mt.Fit(t, [p], v, log=None)
        points = t.points(v)
        one = np.flatnonzero(t.number == 21)[:1]
        sample = dict(points=points, face=one, n=np.array([[1., 0.]]),
                      mm=1.5, off=np.array([.25]), w=np.ones(1),
                      number=t.number[one], asked=np.ones(1))
        with patch.object(fit, "_look", return_value=[sample]):
            for reach in (1., .5):
                fit.round_(reach, hold=True)
                np.testing.assert_array_equal(fit.V, v)
        self.assertGreater(np.linalg.norm(p.move), 0.)
