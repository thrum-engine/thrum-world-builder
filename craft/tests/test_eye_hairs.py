"""Lashes and brows read off a portrait: strokes are followed, no hair stands out from its neighbours, none cross, and the check of the tear line judges."""

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import brow_hairs, eyes_check, irises, lashes, strokes


class Hairs(unittest.TestCase):
    def test_a_drawn_stroke_is_followed_to_its_tip(self):
        step = strokes.STEP
        flat = np.random.default_rng(1).uniform(0, 0.02, (120, 240)).astype(np.float32)
        rows = np.arange(100)
        want = 90 + 0.35 * rows
        for r, c in zip(rows, want):
            flat[r] += 0.8 * np.exp(-(((np.arange(240) - c) / 1.0) ** 2))
        found = strokes.follow(flat, 0.10, 0.22, 2.0, 5)
        self.assertGreaterEqual(len(found), 1)
        s = found[0]
        self.assertGreater(s.away[-1], 4.5)
        self.assertLess(np.abs(np.interp(s.away, rows * step, want * step) - s.along).max(), 0.15)

    def test_an_empty_picture_has_no_strokes(self):
        self.assertEqual(strokes.follow(np.zeros((120, 240), np.float32), 0.10, 0.22, 2.0, 5), [])

    def test_the_one_thick_hair_is_thinned_and_the_others_stay(self):
        at = np.stack([np.arange(30) * 0.3, np.zeros(30)], 1)
        much = np.ones(30)
        much[14] = 5
        keep = brow_hairs.evened(at, much, np.full(30, 1.2))
        self.assertAlmostEqual(keep[14], 0.24, places=2)
        self.assertTrue((np.delete(keep, 14) == 1).all())

    def test_of_two_that_cross_the_surer_stays(self):
        line = lambda a, b: np.linspace(a, b, 8)
        path = np.stack([line((0, 0), (10, 10)), line((0, 10), (10, 0)), line((20, 0), (30, 10))])
        self.assertEqual(brow_hairs.crossing(path, np.array([1.0, 2.0, 1.0])).tolist(), [True, False, False])

    def test_a_gap_between_the_hairs_does_not_end_a_brow(self):
        x = np.r_[np.arange(0, 20, 1.0), np.arange(26, 40, 1.0), [20.0, 21.0]]
        y = np.r_[np.zeros(34), [15.0, 15.0]]  # the last two are a crease of the lid, on no patch of hair
        at, much = np.c_[x, y], np.ones(36)
        self.assertEqual(int(brow_hairs.in_line(at, much)[20:34].sum()), 0)  # the hairs alone do not hang together
        on = brow_hairs.in_line(at, much, patch=np.r_[np.ones(34, int), 0, 0])
        self.assertTrue(on[:34].all())
        self.assertFalse(on[34:].any())

    def test_a_tail_of_haze_without_strokes_belongs_to_the_brow(self):
        k, much, strokes, may = 8.0, np.zeros((120, 400), np.float32), np.zeros((120, 400), np.uint8), np.ones((120, 400), bool)
        much[50:70, 60:300] = 0.8  # the brow: its last third is a brown haze
        strokes[52:68:4, 60:220] = 1
        much[95:110, 100:160] = 0.9  # a hollow beside it, as dark
        may[:, 290:] = False
        whole = brow_hairs.haze(much, strokes, may, k)
        self.assertGreater(whole[55:65, 222:240].min(), 0.9)
        self.assertEqual(whole[97:108, 105:155].max(), 0)
        self.assertEqual(whole[55:65, 296:].max(), 0)

    def test_strokes_of_a_row_stand_where_it_is_darkest_and_keep_apart(self):
        v = np.zeros(60)
        v[[5, 7, 20, 41]] = [1.0, 0.9, 0.5, 0.2]
        self.assertEqual(lashes.peaks(v, 4, 0.3).tolist(), [5, 20])
        self.assertEqual(lashes.peaks(v, 1.5, 0.1).tolist(), [5, 7, 20, 41])
        self.assertEqual(len(lashes.peaks(0 * v, 4, 0.3)), 0)

    def test_the_pupil_is_as_wide_as_in_the_picture(self):
        y, x = np.mgrid[:240, :240].astype(np.float32)
        r = np.hypot(x - 120, y - 118) / 80
        light = np.where(r < 0.34, 0.02, np.where(r < 1, 0.2 + 0.03 * np.sin(20 * np.arctan2(y - 118, x - 120)), 0.6)).astype(np.float32)
        light[70:80, 110:125] = 2.0  # the lamp in the eye
        self.assertAlmostEqual(irises.pupil_of(light, 120, 118, 80), 0.34, delta=0.02)

    def test_eyes_without_their_wet_line_fail_and_like_ones_pass(self):
        hers = [{"bright": 1.5, "share": 0.4, "mm": 8.0, "wide": 0.25}] * 2
        dry = [{"bright": 1.0, "share": 0.0, "mm": 0.0, "wide": 0.0}] * 2
        self.assertEqual(eyes_check.judge(hers, hers)[1], [])
        self.assertTrue(eyes_check.judge(hers, dry)[1])


if __name__ == "__main__":
    unittest.main()
