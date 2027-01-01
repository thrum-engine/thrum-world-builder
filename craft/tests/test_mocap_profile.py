"""An independent outline between the brow and the nose on a profile plate."""
import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint.mocap.silhouette import estimate, measure


def example(degree, mirror=1, move=(0.,0.), scale=1., background=(234,235,237)):
    y,x=np.mgrid[:180,:180]
    nose=np.array([80.+move[0],92.+move[1]])
    x=mirror*(x+.5-nose[0])
    y=y+.5-nose[1]
    a=np.deg2rad(degree)
    u=(x*np.cos(a)-y*np.sin(a))/scale
    v=(x*np.sin(a)+y*np.cos(a))/scale
    # Deliberately displace the hidden ears and the nose marker differently.
    edge=np.interp(v,[-60,-30,-16,-11,0,2,7,30],[25,8,6,7,0,1.5,6,9])
    image=np.where((u>=edge)[...,None],np.array([106,138,169]),np.array(background)).astype('uint8')
    ear=nose+np.array([mirror*36*np.cos(a*.74),-36*np.sin(a*.74)])
    return cv2.GaussianBlur(image,(3,3),.65), np.array([nose+[0.,2.],ear+[.4,1.],ear-[.4,1.]])


class Profile(unittest.TestCase):
    def test_signed_rotation_from_the_outline_not_detector_ears(self):
        for sign in (-1,1):
            pairs=[example(d,sign,move=(.3*d,-.5*d),scale=1.+d/500)
                   for d in [0.,16.,32.,-11.]]
            frames,marks=map(np.stack,zip(*pairs))
            delta,uncertainty=measure(frames,np.arange(4),marks,np.ones(4,bool))
            np.testing.assert_allclose(np.rad2deg(delta),-sign*np.array([0.,16.,32.,-11.]),atol=2.2)
            self.assertTrue(np.all(uncertainty>0) and np.all(np.isfinite(uncertainty)))

    def test_missing_data_or_no_edge_has_no_weight(self):
        frames,marks=map(np.stack,zip(*[example(0.),example(4.),example(7.),example(14.)]))
        frames[1]=0
        marks[2]=np.nan
        delta,sigma=measure(frames,np.arange(4),marks,np.array([1,1,1,0],bool))
        self.assertTrue(np.isfinite(delta).all() and np.isfinite(sigma[0]))
        self.assertTrue(np.isinf(sigma[1:]).all())
        _,sigma=measure(frames[1:],np.arange(3),marks[1:],np.ones(3,bool))
        self.assertTrue(np.isinf(sigma).all())

    def test_unobservable_scale_on_a_straight_edge_is_rejected(self):
        y=np.arange(-65.,66.,.35)
        self.assertIsNone(estimate((y,.1*y),(y,.1*y+.5),32.))

    def test_only_exposures_with_a_trustworthy_brow_and_nose(self):
        frames,marks=map(np.stack,zip(*[example(0.),example(18.)]))
        delta,se=measure(frames,np.array([0,0,1]),marks[[0,0,1]],np.array([1,0,1],bool))
        self.assertTrue(np.isinf(se[1]))
        self.assertAlmostEqual(np.degrees(delta[2]),-18.,delta=2.2)

