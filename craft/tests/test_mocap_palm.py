import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.mocap import palm, pads


class LivePalm(unittest.TestCase):
    def test_use_closest_vertex_per_hand_at_each_frame_before_rounding_clearance(self):
        from thrum_pipeline.sculpt.joint.mocap.ball import clearance
        class Mesh:
            def __init__(self,x):
                self.x = x
            def posed(self, rotation, pos):
                return np.array([[[0.,0.,.20],[.001,0.,0.]],
                                 [[0.,0.,self.x],[0.,0.,.35]]])
        import torch
        pose = dict(P=torch.ones(2,1,3), G=torch.ones(2,1,3,3))
        centre = np.array([[0.,0.,0.],[0.,0.,.1]])
        got = clearance([Mesh(.19),Mesh(.28)],pose,centre,.04)
        np.testing.assert_allclose(got, [[0.,0.],[.05,.14]])

    def test_vertex_numbers_survive_selection_of_a_sparse_hand(self):
        take = pads.capture(["RightHand","Hips"], np.eye(3), np.array([[0],[1],[0]]), np.ones((3,1)))
        np.testing.assert_array_equal(take["hand_index"], [0,2])

    def test_submesh_keeps_driver_ranges_and_weights_when_nodes_change_number(self):
        data = dict(parent=np.array([-1,0]), pivot=np.zeros((2,4)), limb=np.empty(0),
                    driver=np.empty(0),driver_data=np.empty(0),rest=np.eye(3),
                    bind_start=np.array([0,2,3,4]),bind_joint=np.array([1,0,1,0]),
                    bind_weight=np.array([.5,.50012,1.,1.]),shape_point=np.array([1,2,0,1,2]),
                    shape_start=np.array([0,1,3,5]),shape_move=np.arange(15).reshape(5,3))
        t = palm.submesh(data, np.array([0,2]))
        np.testing.assert_array_equal(t["shape_point"], [1,0,1])
        np.testing.assert_array_equal(t["shape_start"], [0,0,2,3])
        np.testing.assert_array_equal(t["shape_move"].reshape(-1,3),data["shape_move"][[1,2,4]])
        np.testing.assert_array_equal(t["bind_start"],[0,2,3])
        np.testing.assert_allclose(t["bind_weight"][:2].sum(),1.)
        np.testing.assert_array_equal(t["bind_joint"],[1,0,0])
        data["bind_weight"][0]=.07
        with self.assertRaisesRegex(ValueError,"weights"):
            palm.submesh(data,np.array([0,2]))

    def test_each_drawn_vertex_follows_all_its_rotating_support_points(self):
        v=np.array([[.3,.5,.7],[.2,.1,.4],[0,.2,.3]])
        near=np.array([[0,1,-1,-1],[0,-1,-1,-1],[0,2,1,-1]])
        rest=np.array([[0.,0.,0.],[0.,.1,.2],[0.,0.,.1]])
        xyz=np.arange(18).reshape(2,3,3)*.035
        r=Rotation.from_rotvec(np.eye(3)*.4)
        q=np.stack([r.as_quat(),r.inv().as_quat()])
        actual=palm.positions(palm.binding(v,near,rest),q,xyz)
        expected=[]
        for i,spins in enumerate([r,r.inv()]):
            rotated=[]
            for x,ids in zip(v,near):
                ix=ids[ids>=0]
                rotated.append((spins[ix].apply(x-rest[ix])+xyz[i,ix]).mean(0))
            expected.append(rotated)
        np.testing.assert_allclose(actual,expected,atol=1e-10)
        for malformed in (np.full_like(near,-1), np.where(near<0,32,near)):
            with self.assertRaises(ValueError):
                palm.binding(v,malformed,rest)


if __name__=="__main__":
    unittest.main()
