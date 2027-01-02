"""Hair in the casting picture: the sums, and that Python and the page read the same file alike."""

import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from thrum_pipeline.sculpt.joint import hair_traced as h

PAGE = Path(h.__file__).resolve().parents[3] / "web/lab/hair/strands.js"


class Colour(unittest.TestCase):
    def test_bytes_hold_eight_doublings(self):
        raw = np.frombuffer(h.bytes_of(np.array([[[0.0, 1.0, -1.0]]])), np.uint8)
        self.assertEqual(raw.tolist(), [128, 160, 96, 255])


class SameOnThePage(unittest.TestCase):
    def test_both_sides_count_alike(self):
        js = PAGE.read_text()
        number = lambda name: float(re.search(rf"\b{name}=([\d.]+)", js)[1])
        self.assertEqual((number("P"), number("LIT"), number("FINE")), (h.POINTS, h.LIT, h.FINE))
        self.assertEqual(float(re.search(r"const int ROUND=(\d+)", js)[1]), h.ROUND)
        self.assertAlmostEqual(2000 * number("HAIR"), h.HAIR, places=6)


class Hairline(unittest.TestCase):
    def test_hairs_at_the_edge_take_the_colour_of_the_hair_behind_them(self):
        from types import SimpleNamespace

        own = np.full((200, 160, 3), (0.20, 0.09, 0.03), np.float32)
        own[:60] = (0.45, 0.30, 0.22)  # at the hairline skin shines through between them
        rim = np.zeros((200, 160), np.float32)
        rim[:60] = np.linspace(1, 0, 60, dtype=np.float32)[:, None]
        got = h.inward(SimpleNamespace(own=own, rim=rim, mm=0.25), np.ones((200, 160), bool))
        np.testing.assert_allclose(got[0, 80], (0.20, 0.09, 0.03), atol=0.02)
        np.testing.assert_allclose(got[150, 80], (0.20, 0.09, 0.03), atol=1e-4)


class Hairlines(unittest.TestCase):
    def test_hair_that_runs_along_the_bare_skin_is_told_from_hair_that_sets_out_from_it(self):
        y, x = np.mgrid[:240, :240].astype(float)
        mass = x > 100
        deep = np.where(mass, (x - 100) * 0.25, 0).astype(np.float32)
        for wave, want in ((y, 1.0), (x, 0.0)):
            lab = np.zeros((240, 240, 3), np.float32)
            lab[..., 0] = 50 + 20 * np.sin(wave * 0.6)
            got = h.across(SimpleNamespace(lab=lab, mm=0.25), mass, deep)[40:-40, 106:116]
            self.assertAlmostEqual(float(np.median(got)), want, delta=0.25)


if __name__ == "__main__":
    unittest.main()
