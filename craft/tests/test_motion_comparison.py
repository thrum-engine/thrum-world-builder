"""A reference panel must follow the actual, possibly cropped/re-timed take."""
import math
import unittest

import numpy as np
from thrum_pipeline.sculpt.joint.mocap import comparison


class MotionComparison(unittest.TestCase):
    def setUp(self):
        self.sheet = dict(size=[1536,704],wear="sport",cameras=[
            dict(width=512,height=704,yaw=a) for a in (0.,math.pi/2,-math.pi*2/3)])
        self.row = dict(name="Stride",samples=8,fps=60.,loop=True)
        self.info = {"from":1.5,"to":4.5,"head":.1,"rate":1,"ticks":[0,1,1,3,4,5],
                     "retained":[1,2],"loop":True,"fps":24.}

    def test_fractional_trim_and_missing_front_camera(self):
        record = comparison.timeline(self.sheet,self.row,self.info)
        self.assertEqual([v["yaw"] for v in record["views"]],[90,-120])
        self.assertEqual(record["views"][0]["panel"],[512,0,512,704])
        self.assertAlmostEqual(record["views"][0]["bearing"],math.pi/2-.1)
        self.assertEqual(record["ticks"],[0,1,1,3,4,5])
        self.assertEqual(record["path"],np.linspace(1.5,4.5,9).tolist())

    def test_take_with_a_hold_preserves_the_measured_contact_clock(self):
        self.row["loop"]=False
        self.info.update(loop=False,clock=[0.,.6,2.,4.,5.])
        take=comparison.timeline(self.sheet,self.row,self.info)
        self.assertEqual(take["path"],[0.,.6,2.,4.,5.,5.,5.,5.])
        self.assertEqual(take["hz"],60.)
        self.assertEqual(take["fps"],24.)

    def test_comparison_uses_the_solved_floor_and_scale(self):
        # A camera with a 90 degree vertical field 2 m away, 1 m above ground.
        lens=dict(position=[0.,1.,2.],right=[1.,0.,0.],up=[0.,1.,0.],back=[0.,0.,1.],
                  fov_y=90.,aspect=512/704)
        self.info["cameras"]=[lens,{**lens,"position":[0.,2.,4.]},lens]
        views=comparison.timeline(self.sheet,self.row,self.info)["views"]
        self.assertAlmostEqual(views[0]["field"],8.)
        self.assertAlmostEqual(views[1]["field"],4.)
        for view in views:
            np.testing.assert_allclose(view["floor"],[.5,.75])
        for pos in ([0.,0.,0.],[0.,0.,-1.],[0.,1.,float('nan')]):
            self.info["cameras"][1]={**lens,"position":pos}
            with self.assertRaises(ValueError):
                comparison.timeline(self.sheet,self.row,self.info)

    def test_bad_panels_and_broken_clocks_cannot_be_compared(self):
        for changed in (dict(retained=[0,0]),dict(retained=[-1,2]),dict(retained=[3]),
                        dict(loop=False),dict(ticks=[0,1,3,1,4,5]),dict(to=7),dict(fps=0)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                comparison.timeline(self.sheet,self.row,{**self.info,**changed})
        for sheet in ({**self.sheet,"size":[1500,704]}, {**self.sheet,"cameras":self.sheet["cameras"][:-1]}):
            with self.assertRaises(ValueError):
                comparison.timeline(sheet,self.row,self.info)
