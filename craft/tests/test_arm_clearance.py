"""Report clearance on the posed surface at full playback frequency."""
import unittest
from thrum_pipeline.sculpt.joint.mocap.check import arm_clearance


class ArmClearance(unittest.TestCase):
    def test_one_frame_contact_locates_the_correct_limb(self):
        faults=[]
        def record(x, limit, text, least):
            if x.max() > limit:
                faults.append((x.argmax(),text.format(x.max()),least))
        result=arm_clearance(2, [[1.1,3,2,.8,4,2],[.4,1,2,-1.7,-.2,.1]],record)
        self.assertEqual(faults,[(1,"right upper arm through body by 1.70 mm",1)])
        self.assertEqual(result["arm gap mm"],[.4,1.,2.,-1.7,-.2,.1])

    def test_invalid_missing_or_incomplete_rows(self):
        self.assertEqual(arm_clearance(2, None, None),{})
        for samples in ([],[[1]*6],[[1]*5]*2,[[float("nan")]*6]*2):
            with self.subTest(samples=samples),self.assertRaises(ValueError):
                arm_clearance(2, samples, None)
