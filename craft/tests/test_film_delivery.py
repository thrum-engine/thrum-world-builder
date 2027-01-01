"""Directing the speaker does not change timestamps or scale the rig."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.speech import delivery


class Direction(unittest.TestCase):
    def test_graph_keeps_both_cameras(self):
        for style in ["aside", "listening"]:
            brief = delivery.conversation("They finish a story.", style=style)
            self.assertEqual(brief.count("<Picture 1>"), 1)
            self.assertIn("45 degrees", brief)
            self.assertIn("track", brief)
            self.assertNotIn("clear diction", brief)
            self.assertIn("They finish a story.", brief)
        with self.assertRaises(ValueError):
            delivery.conversation(" ")
        self.assertIn("test words", delivery.conversation("Waiting.", line="test words"))

    def test_dialogue_is_shared_at_the_start_of_the_prompt(self):
        for moment,line in (("", "A reply"), ("Their friend waits.", " ")):
            with self.assertRaises(ValueError):
                delivery.two_cameras(moment, line)
        sentence = "I thought you'd gone."
        text = delivery.two_cameras("A friend walks in.", sentence)
        self.assertEqual(text.count(sentence), 1)
        self.assertLess(text.index("two-camera"), text.index(sentence))
        self.assertIn("entire line", text)
        self.assertNotIn("clear diction", text)

    def test_only_the_speaking_interval_counts(self):
        n = 30
        points = np.zeros((n, 2, 478, 3))
        points[:, :, 263, 0] = 128
        points[:, :, 14, 1] = 50
        points[5:25, :, 14, 1] = np.arange(20)[:, None]
        d = dict(points=points, seconds=np.arange(n)*.1, fps=10.)
        measure = delivery.motion(d, lead=.5, tail=.5)
        self.assertEqual(measure['frames'],20)
        self.assertAlmostEqual(measure['path'],19/128)
        self.assertAlmostEqual(measure['opening50'],9.5/128)
        d['points'] = points*2 + 5
        self.assertEqual(measure, delivery.motion(d, lead=.5, tail=.5))
        # Two groups of three exposures. The pause does not enter the path.
        speaking = delivery.motion(d, lead=.5, tail=.5, words=[[0,1,0.,.3],[2,4,1.7,2.]])
        self.assertEqual(speaking['frames'], 6)
        self.assertAlmostEqual(speaking['path'], 4/128)
        for bad in ([], [[0,1,1.,1.]], [[0,1,2.,3.],[1,2,1.,1.5]]):
            with self.assertRaises(ValueError):
                delivery.motion(d, lead=.5, tail=.5, words=bad)
        d['points'][8:12, 0] = np.nan
        with self.assertRaises(ValueError):
            delivery.motion(d, lead=.5)
