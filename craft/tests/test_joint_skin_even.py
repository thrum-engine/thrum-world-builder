"""Does the check for smooth skin see what is missing, where, and in which of the three: relief, brown, blood? On made-up skin."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import skin_even as se

MM, SIZE = 0.2, (900, 720)  # height, width: 180 by 144 mm


def finder(size=SIZE) -> np.ndarray:
    """478 points of nobody's face: an oval, two brows, two eyes, a mouth, and the rest strewn between them."""
    (h, w), rng = size, np.random.default_rng(1)
    turn, far = rng.uniform(0, 2 * np.pi, 478), np.sqrt(rng.uniform(0, 0.8, 478))
    q = np.c_[w / 2 + far * np.cos(turn) * 0.36 * w, h / 2 + far * np.sin(turn) * 0.40 * h]
    ring = lambda ids, x, y, a, b: q.__setitem__(list(ids), np.c_[x + a * np.cos(np.linspace(0, 2 * np.pi, len(ids), endpoint=False) - np.pi / 2), y + b * np.sin(np.linspace(0, 2 * np.pi, len(ids), endpoint=False) - np.pi / 2)])
    ring(se.OVAL, w / 2, h / 2, 0.38 * w, 0.42 * h)
    for s, brow, eye in ((-1, se.BROWS[0], se.EYES[0]), (1, se.BROWS[1], se.EYES[1])):
        ring(brow, w / 2 + s * 0.17 * w, 0.36 * h, 55, 12)
        ring(eye, w / 2 + s * 0.17 * w, 0.42 * h, 40, 14)
    ring(se.LIPS, w / 2, 0.68 * h, 70, 30)
    q[se.PLACES["cheek, right"]] = 0.30 * w, 0.58 * h
    return q


def waves(seed: int, mm: float) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=SIZE).astype(np.float32)
    b = cv2.GaussianBlur(a, (0, 0), 0.19 * mm / MM) - cv2.GaussianBlur(a, (0, 0), 0.38 * mm / MM)
    return b / b.std()


def picture(relief=1.0, brown=1.0, blood=1.0, seed=0) -> np.ndarray:
    log = np.log(np.array([0.50, 0.28, 0.20], np.float32))[None, None] + np.zeros((*SIZE, 1), np.float32)
    for k, (share, axis) in enumerate(zip((relief, brown, blood), se.AXES)):
        way = (axis / np.linalg.norm(axis)).astype(np.float32)
        amount = share * np.ones(SIZE, np.float32) if np.isscalar(share) else share.astype(np.float32)
        log = log + (amount * 0.03 * (waves(10 * k + seed, 0.8) + waves(10 * k + 1 + seed, 2.0)))[..., None] * way
    a = np.exp(log)
    return np.clip(np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)


class Even(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q, cls.photo = finder(), picture()

    def shares(self, **kw):
        return se.measure(self.photo, picture(seed=100, **kw), self.q, self.q, MM)[0]

    def test_other_skin_of_the_same_kind_passes(self):
        s = self.shares()
        for kind in se.KINDS:
            np.testing.assert_allclose(s[kind]["whole face"][2:4], 1, atol=0.08, err_msg=kind)
        self.assertEqual([], [t for t in se.judged(s) if ", 0.5 to 1 mm" in t or ", 1 to 2 mm" in t])

    def test_half_the_relief_is_seen_as_relief_and_nothing_else(self):
        s = self.shares(relief=0.5)
        np.testing.assert_allclose(s["relief"]["whole face"][2:4], 0.5, atol=0.07)
        np.testing.assert_allclose(s["brown"]["whole face"][2:4], 1, atol=0.10)
        self.assertTrue(any(t.startswith("relief, whole face") for t in se.judged(s)))

    def test_too_many_freckles_are_seen_as_brown(self):
        s = self.shares(brown=1.6)
        self.assertGreater(min(s["brown"]["whole face"][2:4]), 1.35)
        np.testing.assert_allclose(s["relief"]["whole face"][2:4], 1, atol=0.12)

    def test_one_smooth_place_is_named(self):
        there = np.ones(SIZE)
        x, y = self.q[se.PLACES["cheek, right"]]
        yy, xx = np.mgrid[: SIZE[0], : SIZE[1]]
        there[(xx - x) ** 2 + (yy - y) ** 2 < (14 / MM) ** 2] = 0.1
        said = [t for t in se.judged(self.shares(relief=there)) if t.startswith("relief")]
        self.assertTrue(any("relief, cheek, right" in t for t in said), said)
        self.assertFalse(any("whole face" in t for t in said), said)

    def test_a_few_hard_specks_are_named_as_marks_there_and_nowhere_else(self):
        im = picture(seed=100)
        x, y = self.q[se.PLACES["cheek, right"]]
        for dx, dy in ((-3, -2), (0, 2.5), (3, -1), (-1.5, 3), (2.5, 2), (-3, 1)):
            cv2.circle(im, (int(x + dx / MM), int(y + dy / MM)), int(0.6 / MM), (120, 70, 45), -1)
        said = [t for t in se.judged(se.measure(self.photo, im, self.q, self.q, MM)[0]) if t.startswith("marks")]
        self.assertEqual([t.split(":")[0] for t in said], ["marks, cheek, right"], said)
        self.assertEqual([t for t in se.judged(self.shares()) if t.startswith("marks")], [])

    def test_colour_noise_of_the_photograph_does_not_fool_the_deciding_row(self):
        """Relief at half strength beside a photograph with noise that differs from colour to colour: "relief" is judged by numbers that hold the noise, plain lightness hardly."""
        rng = np.random.default_rng(5)
        noisy = np.clip(self.photo + cv2.GaussianBlur(rng.normal(size=self.photo.shape).astype(np.float32), (0, 0), 0.8) * 9, 0, 255).astype(np.uint8)
        clean = self.shares()
        s = se.measure(noisy, picture(seed=100), self.q, self.q, MM)[0]
        lost = {k: s[k]["whole face"][1] / clean[k]["whole face"][1] for k in ("relief", "lightness")}
        self.assertLess(lost["relief"], lost["lightness"] - 0.1, lost)
        self.assertGreater(se.noise(), 2)

    def test_no_face_in_common_is_an_error(self):
        dark = np.zeros((*SIZE, 3), np.uint8)
        with self.assertRaises(ValueError):
            se.measure(dark, dark, self.q, self.q, MM)


if __name__ == "__main__":
    unittest.main()
