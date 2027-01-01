"""The offline stance follows the same skin weights as the player's Tread."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from thrum_pipeline.sculpt.joint.mocap.tread import samples, Tread, anchored_floor
from thrum_pipeline.sculpt.joint.mocap.solve import D


class SkinFloor(unittest.TestCase):
    def test_cells_and_joint_normalisation(self):
        names = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
        at = {n:k for k,n in enumerate(names)}
        p = np.array([[.09,.09,0],[.09,.04,.16],[-.09,.09,0],[-.09,.04,.16]])
        v = np.array([[.091,.011,.10],[.092,.005,.10],[.09,.04,.15],
                      [-.091,0.,.11],[-.09,.021,.15],[-.09,.09,.16]])
        j = np.tile([0,1,1,8],(len(v),1))
        j[3:,:3] += 2
        w = np.tile([.3,.25,.35,.1],(len(v),1))
        w[4] = [0,0,0,1]
        marks = samples(p,at,v,j,w)
        np.testing.assert_allclose(marks["treadLeft"], [[.092,.005,.10,2/3]])
        np.testing.assert_allclose(marks["treadRight"], [[-.091,0.,.11,2/3],[-.09,.021,.15,0.]])
        solver = Tread(SimpleNamespace(pivot=torch.tensor(p),body=SimpleNamespace(at=at)),marks)
        pos = torch.tensor(p).expand(2,-1,-1).clone()
        pos[1,1,1] += .009
        pos[1,3,1] += .06
        rotation = torch.eye(3,dtype=D).expand(2,len(p),3,3)
        low = solver.bottom(dict(P=pos,G=rotation))
        np.testing.assert_allclose(low, [[.005,0.],[.011,.021]],atol=1.e-10)

    def test_full_surface_missing(self):
        with self.assertRaisesRegex(ValueError, "Left"):
            samples(np.zeros((2,3)),{"LeftFoot":0,"LeftToeBase":1},
                    np.ones((1,3)),np.zeros((1,4)),np.ones((1,4)))

    def test_reactions_and_closure(self):
        rng = np.random.default_rng(7)
        for n in (1, 2, 3, 6, 43, 74):
            for loop in (False,True):
                for stiffness in (0.,75.,5200.):
                    low = rng.normal(size=n)*.002
                    load = rng.uniform(.7,12.,n)
                    got = anchored_floor(low, load, stiffness, loop)
                    L = np.eye(n)
                    L = np.roll(L,1,0) + np.roll(L,-1,0) - 2*L
                    if not loop or n < 3:
                        L = L[1:-1]
                    force = load*got+stiffness*(L.T @ (L @ got))
                    self.assertTrue((got >= low-1e-10).all())
                    self.assertTrue((force >= -1.1e-8).all())
                    np.testing.assert_allclose((got-low)*force, 0., atol=1e-8)

    def test_clean_track_untouched(self):
        for loop in (True,False):
            np.testing.assert_array_equal(anchored_floor(-np.arange(20),np.ones(20),600.,loop),
                                          np.zeros(20))
        with self.assertRaises(ValueError):
            anchored_floor([.02,np.nan],[1,1],1.,True)
