import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from thrum_pipeline.sculpt.joint.mocap import pads


class FingerSurface(unittest.TestCase):
    def test_select_whole_hand_by_the_largest_weight_regardless_of_slot(self):
        names = ["Head", "LeftHand", "RightHandPinky3", "RightForeArm"]
        xyz = np.arange(12).reshape(4,3)
        j = np.array([[0,1],[0,2],[2,3],[1,1]])
        w = np.array([[.9,.1],[.2,.8],[.45,.55],[.5,.5]])
        keep = pads.capture(names, xyz, j, w)
        for key, x in zip(("hand_v","hand_j","hand_w"),(xyz,j,w)):
            np.testing.assert_array_equal(keep[key], x[[1,3]])

    def test_sparse_skin_matches_weighted_rotations_then_find_two_distinct_contacts(self):
        rng = np.random.default_rng(42)
        frames, bones, points = 13, 8, 314
        rot = Rotation.random(frames*bones,random_state=rng).as_matrix().reshape(frames,bones,3,3)
        pos = rng.normal(size=(frames,bones,3))
        v = rng.normal(size=(points,3))
        j = rng.integers(bones, size=(points,4))
        w = rng.integers(1,250,size=(points,4))
        pivot = rng.normal(size=(bones,3))
        part = rng.choice([0,2,11], size=points)
        centres = rng.normal(size=(frames,3))
        expected = (((rot[:,j] @ (v[:,None]-pivot[j])[None,...,None])[...,0]+pos[:,j])
                    * (w/w.sum(axis=1,keepdims=True))[None,:,:,None]).sum(2)
        mesh = pads.Surface(pivot,v,j,w,part)
        np.testing.assert_allclose(mesh.posed(rot,pos),expected,atol=1.e-12)
        sphere, floor = mesh.nearest(rot,pos,centres)
        for k, group in enumerate([0,2,11]):
            only=np.where(part==group)[0]
            dist=np.linalg.norm(expected[:,only]-centres[:,None],axis=-1)
            np.testing.assert_array_equal(sphere[:,k], only[np.argmin(dist,axis=1)])
            np.testing.assert_array_equal(floor[:,k], only[np.argmin(expected[:,only,1],axis=1)])
        self.assertTrue(np.any(sphere != floor))

    def test_empty_or_invalid_finger_weights_are_not_a_contact_surface(self):
        for w in ([0.,0.],[-.2,1.2],[np.nan,1.]):
            with self.assertRaises(ValueError):
                pads.Surface(np.zeros((2,3)), np.zeros((1,3)),
                             np.array([[0,1]]), np.array([w]), np.zeros(1,int))


if __name__=="__main__":
    unittest.main()

