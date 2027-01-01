import unittest

from thrum_pipeline.sculpt.joint.mocap.check import hand_contacts


def sample(frame=3, touch=0, floor=8., hold=1.):
    return [frame,0.,90.,10.,hold,touch,floor]


class MeasuredHands(unittest.TestCase):
    def test_check_touch_and_clearance_in_real_frame_numbers(self):
        findings=[]
        def record(x,limit,what,least):
            for i,z in enumerate(x):
                if z>limit: findings.append((i,what.format(z),least))

        result=hand_contacts(12,[sample(1,-2.),sample(3,3.),sample(5,20.,-3.,0),sample(10,.2)],record)
        self.assertIn('right hand',str(result))
        self.assertEqual(len(findings),3)
        self.assertEqual({i for i,_,_ in findings},{1,3,5})
        self.assertTrue(all('right' in s and n==1 for i,s,n in findings))

    def test_no_contact_claim_for_old_or_unrelated_recordings(self):
        quiet=lambda *args: self.fail(args)
        self.assertEqual(hand_contacts(2,[],quiet),{})

    def test_incomplete_or_corrupt_hand_measurements_do_not_pass(self):
        for rows in ([sample(2)], [sample(0),sample(0)], [sample(0,None)],
                     [sample(0,floor=float('nan'))],[sample(0,hold=2.)],[[0,0,0]]):
            with self.assertRaises(ValueError):
                hand_contacts(2,rows,lambda *args: None)


if __name__=="__main__":
    unittest.main()
