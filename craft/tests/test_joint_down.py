"""Does down.py read the way, length and light of fine hairs from a picture, and leave freckles alone? On made-up skin."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import down

PX, SIDE = 12.0, 480  # pixels a millimetre; 40 by 40 mm


def skin(hairs: int = 0, degrees: float = 0.0, long: float = 2.0, light: float = 1.6, freckles: int = 0) -> np.ndarray:
    """Even skin with light hairs (counted from the right, upward) or dark round freckles, drawn four times as fine as it is handed out."""
    k, rng = 4, np.random.default_rng(2)
    n = SIDE * k
    scene = np.full((n, n), 0.2, np.float32)
    for _ in range(hairs):
        a, (x, y) = np.radians(degrees + rng.normal() * 5), rng.uniform(0, n, 2)
        d = 0.5 * long * PX * k * np.array([np.cos(a), -np.sin(a)])
        cv2.line(scene, tuple(int(v) for v in (x - d[0], y - d[1])), tuple(int(v) for v in (x + d[0], y + d[1])), 0.2 * light, 2)
    for x, y in rng.uniform(0, n, (freckles, 2)):
        cv2.circle(scene, (int(x), int(y)), int(rng.uniform(0.2, 0.5) * PX * k), 0.12, -1)
    scene = cv2.resize(cv2.GaussianBlur(scene, (0, 0), k * 0.6), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    table = down.film.scene(down.film.linear(np.arange(256)[:, None])).ravel()  # the page's film, the other way round
    return np.repeat(np.searchsorted(table, scene).clip(0, 255).astype(np.uint8)[:, :, None], 3, 2)


class Reading(unittest.TestCase):
    def test_the_way_of_the_hair(self):
        for degrees in (20, 75, 130):
            r = down.ways_of(down.read_lines(skin(900, degrees), PX))
            k = r["sure"] > 0.5
            self.assertGreater(k.mean(), 0.6)
            off = np.degrees(np.abs(np.angle(r["two"][k] * np.exp(-2j * np.radians(degrees))))) / 2
            self.assertLess(np.median(off), 5)

    def test_freckles_are_no_hair(self):
        r = down.ways_of(down.read_lines(skin(freckles=300), PX))
        self.assertLess((r["sure"] > 0.5).mean(), 0.05)

    def test_length_and_light(self):
        short, long = (down.strokes(skin(150, 40, mm), PX) for mm in (1.0, 3.0))
        # A line reads about a millimetre longer than the hair is, in every picture alike.
        self.assertAlmostEqual(np.median(short["long"]), 2.1, delta=0.4)
        self.assertGreater(np.median(long["long"]) - np.median(short["long"]), 1.2)
        weak, strong = (np.median(down.strokes(skin(150, 40, light=v), PX)["strong"]) for v in (1.4, 2.0))
        self.assertGreater(strong, 1.5 * weak)


class Limits(unittest.TestCase):
    def test_what_leaves_them_is_named(self):
        good = {k: float(np.mean(v)) for k, v in down.LIMITS.items()}
        self.assertEqual(down.outside(good), [])
        self.assertEqual(down.outside({**good, "lines along the hair": 1.2}), ["lines along the hair"])
        self.assertEqual(down.outside({**good, "single lines a cm2": float("nan")}), ["single lines a cm2"])


if __name__ == "__main__":
    unittest.main()
