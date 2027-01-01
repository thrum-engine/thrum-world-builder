"""Bounds from the actor's underlying dental mesh and topology."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint import mouth_data, mouth_gum


class Gum(unittest.TestCase):
    @staticmethod
    def cast():
        arch = mouth_gum.Arch(np.array([[-8.,0.],[0.,0.],[8.,0.]]))
        # Two different widths at the same location, in millimetres.
        p = np.array([[-7.,-4.,2.],[7.,-4.,2.],[7.,4.,2.],[-7.,4.,2.]])
        mesh = np.vstack((p, p+[0.,0.,3.]))
        faces = np.array([[0,1,2,3], [4,5,6,7]])
        return arch, (mesh, faces, np.zeros(8), np.arange(8)>=4)

    def test_follow_each_own_root_without_trimming_crown_or_adding_bulk(self):
        arch, scaffold = self.cast()
        for low, edge in ((False,2.),(True,5.)):
            fit = mouth_gum.root_limit(arch, scaffold, low)
            arc, _ = arch.of(np.zeros((4,2)))
            desired = np.array([12.,1.,12.,12.])
            stop = max(mouth_gum.Crown.UNDER)
            depth = stop + np.array([0.,4.,mouth_gum.THICK,5.])
            actual = fit(arc, np.zeros(4), desired, depth)
            np.testing.assert_allclose(actual, [12.,1.,(12.+edge)/2,edge])

    def test_missing_and_reversed_surfaces(self):
        arch, (p, q, e, side) = self.cast()
        for rows, enamel in [(q, np.ones_like(e)),(q[:,::-1], e)]:
            with self.assertRaisesRegex(ValueError, "gum"):
                mouth_gum.root_limit(arch,(p,rows,enamel,side),False)

    def test_only_deep_material_behind_the_arch_is_interior(self):
        class Arch:
            axis = np.array([1.,2.])

            def __call__(self,p):
                return np.full(len(p), .05)

        x = np.array([[1.,0.,2.01],[1.,0.,2.01],[1.,0.,2.052]])
        inside = mouth_data.inner_surface(x,np.array([4,1,8]),[Arch(),Arch()])
        np.testing.assert_array_equal(inside,[True,False,False])
