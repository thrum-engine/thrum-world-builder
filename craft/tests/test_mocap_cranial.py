"""An anatomical direction can be reliable even when the inferred ears are too far forward."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.mocap import cranial
from thrum_pipeline.sculpt.joint.mocap.solve import D


class Pitch(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0,0,0],[.03,.06,.08],[-.03,.06,.08]])
        self.points = np.array([[0,.025,.115],[.066,.05,.01],[-.066,.05,.01]])

    def test_known_camera_returns_its_initial_orientation(self):
        from scipy.spatial.transform import Rotation
        r = Rotation.from_euler("YXZ", [.35,-.3,.4]).as_matrix()
        d = np.array([3,5,7])
        observed = self.rest @ r.T + d
        actual = cranial.on_slate(self.rest, observed, self.points)
        np.testing.assert_allclose(actual, self.points @ r.T + d, atol=1e-10)
        with self.assertRaises(ValueError):
            cranial.on_slate(self.rest, np.zeros_like(observed), self.points)

    def test_axis_is_independent_of_translation_and_magnification(self):
        # The detector puts the middle of the ears too far forward.
        observed = np.array([[[40,9],[20,10],[20,8]],[[90,60],[75,46],[75,44]]],float)
        first = np.array([[40,12],[0,13],[0,11]],float)
        bearing = cranial.Bearing.fit(first, observed, np.ones((2,3)), 40.)
        self.assertIsNotNone(bearing)
        measured = torch.tensor(observed,dtype=D)
        jac = torch.randn(2,3,2,6,generator=torch.Generator().manual_seed(7),dtype=D)
        err,J,w = bearing.rows(3.2*measured+29,jac)
        self.assertTrue(torch.all(w>0))
        torch.testing.assert_close(err,torch.zeros_like(err))
        for k in range(6):
            def error(dx):
                return bearing.rows(3.2*measured+29+dx*jac[...,k],jac)[0]
            slope = (error(1e-5)-error(-1e-5))/2e-5
            torch.testing.assert_close(J[...,k],slope,rtol=1e-5,atol=1e-8)

    def test_an_oblique_initial_offset_does_not_change_a_nod(self):
        initial = np.array([[9.,1],[1.,0.],[1,0.]])
        obs = np.array([[[20.,9],[12.,9],[12.,9]],[[.0,12.],[.0,5.],[.0,5.]]])
        target = cranial.Bearing.fit(initial, obs, np.ones((2,3)), 9.)
        model = torch.tensor(np.broadcast_to(initial,(2,3,2)).copy(),dtype=D)
        err,_,_ = target.rows(model, torch.zeros(2,3,2,2,dtype=D))
        np.testing.assert_allclose(err.flatten().numpy(), [0.,-np.pi/2], atol=1.e-10)

    def test_front_cannot_vote_for_side_and_missing_samples_have_no_influence(self):
        obs = np.array([[[40,9],[20,10],[20,8]],[[90,60],[75,46],[75,44]]],float)
        first = np.array([[40,12],[0,13],[0,11]],float)
        self.assertIsNone(cranial.Bearing.fit(first * .15, obs, np.ones((2,3)), 40.))
        for change in (np.nan, 0.):
            confidence = np.ones((2,3))
            confidence[1,2] = change
            target = cranial.Bearing.fit(first, obs, confidence, 40.)
            _,_,weight = target.rows(torch.tensor(obs,dtype=D),torch.zeros((2,3,2,1),dtype=D))
            self.assertEqual(weight[1].item(),0.)
        obs[1]=0.
        target = cranial.Bearing.fit(first, obs, np.ones((2,3)),40.)
        err,J,w = target.rows(torch.tensor(obs,dtype=D),torch.ones((2,3,2,1),dtype=D))
        self.assertTrue(torch.isfinite(J).all() and torch.isfinite(err).all())
        self.assertEqual(w[1].item(),0.)
