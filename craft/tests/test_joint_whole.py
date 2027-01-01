from __future__ import annotations

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import whole as W


def face(middle: tuple[float, float], size: float) -> np.ndarray:
    """Points that lie about where those of a face do: the outline on a circle, every part round its own middle."""
    out = np.zeros((478, 2), np.float64) + middle
    turn = np.linspace(0, 2 * np.pi, len(W.OVAL), endpoint=False)
    out[W.OVAL] = np.array(middle) + size * np.column_stack([0.8 * np.sin(turn), -np.cos(turn)])
    for part, spots in (("eyes", ((-0.35, -0.2), (0.35, -0.2))), ("brows", ((-0.35, -0.45), (0.35, -0.45))), ("nose", ((0, 0.05),)), ("mouth", ((0, 0.45),))):
        for ring, (x, y) in zip(W.PART[part][0], spots):
            t = np.linspace(0, 2 * np.pi, len(ring), endpoint=False)
            out[ring] = np.array(middle) + size * np.column_stack([x + 0.14 * np.cos(t), y + 0.07 * np.sin(t)])
    return out


class Swap(unittest.TestCase):
    def setUp(self) -> None:
        self.a, self.b = np.full((300, 240, 3), 200, np.uint8), np.full((300, 240, 3), 40, np.uint8)
        self.p, self.q = face((120, 140), 90), face((124, 146), 90)

    def test_only_the_part_changes(self) -> None:
        out = W.swapped(self.a, self.p, self.b, self.q, "eyes")
        x, y = (np.array((120, 140)) + 90 * np.array((-0.35, -0.2))).astype(int)
        self.assertLess(out[y, x].max(), 60)
        self.assertTrue((out[int(140 + 0.45 * 90), 120] == 200).all())  # the mouth
        self.assertTrue((out[5, 5] == 200).all())

    def test_a_part_comes_from_where_the_other_picture_has_it(self) -> None:
        b = self.b.copy()
        x, y = (np.array((124, 146)) + 90 * np.array((0, 0.45))).astype(int)
        b[y - 2 : y + 3, x - 2 : x + 3] = 255
        out = W.swapped(self.a // 4, self.p, b, self.q, "mouth")
        spot = np.argwhere(out[..., 0] > 200)
        self.assertLess(np.abs(spot.mean(0) - (y - 6, x - 4)).max(), 1.0)

    def test_skin_is_what_no_other_part_has_and_hair_is_no_face(self) -> None:
        size = (300, 240)
        skin, hair = W.mask(self.p, "skin", size), W.mask(self.p, "hair", size)
        eyes = W.mask(self.p, "eyes", size)
        self.assertLess((skin * (eyes > 0.9)).max(), 0.35)
        self.assertGreater(skin[int(140 + 0.75 * 90), 120], 0.95)  # the chin
        self.assertGreater(hair[5, 5], 0.99)
        self.assertLess(hair[140, 120], 0.01)

    def test_tones_tell_how_much_darker_a_place_is(self) -> None:
        a, b = W.tones(self.a, self.p), W.tones(self.b, self.q)
        self.assertEqual(set(a), set(W.PLACES))
        self.assertTrue(all((a[n] - b[n])[0] > 50 for n in a))


if __name__ == "__main__":
    unittest.main()
