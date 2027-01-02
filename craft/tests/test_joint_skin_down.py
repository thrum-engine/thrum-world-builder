"""How much down lights up an outline: no page, only the sums."""

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import skin_down as d


class Down(unittest.TestCase):
    def test_light_is_read_by_millimetres_in_from_an_outline_wherever_the_picture_has_it(self):
        mm, edge = 0.125, 200.0
        x = np.tile(np.arange(600, dtype=np.float32), (400, 1))
        log = -0.5 * np.exp(-np.maximum((x + 0.5 - edge) * mm, 0) / 2)  # darker toward the outline on the left
        at = np.column_stack([np.full(50, edge - 4), np.linspace(50, 350, 50)])  # the page has it half a millimetre further out
        way = np.tile([-1.0, 0.0], (50, 1))
        got = d.profile(log, at, way, np.full(50, -0.5), mm)
        far = -0.5 * np.exp(-np.array(d.WITHIN) / 2).mean()
        np.testing.assert_allclose(got, -0.5 * np.exp(-d.IN / 2) - far, atol=0.01)

    def test_finds_the_strength_between_two_tries(self):
        glow = 0.4 * np.exp(-d.IN / 2)
        pages = np.array([[-glow + w / 3 * glow, -1.2 * glow + w / 3 * 1.2 * glow] for w in d.TRIES])
        much, off = d.best(np.zeros((2, len(d.IN))), pages)
        self.assertAlmostEqual(much, 3.0, delta=0.2)
        self.assertLess(off, 0.02)


if __name__ == "__main__":
    unittest.main()
