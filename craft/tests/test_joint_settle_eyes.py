"""What settle_face.py reads off an eye: the thread of tears along the lower lid, and the shade of the upper lid."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import settle_face as f

MM, H, W = 0.125, 400, 900
EYES = [("right", 250.0, 200.0, 48.0), ("left", 650.0, 200.0, 48.0)]
GREY = np.array([0.2126, 0.7152, 0.0722])


def points() -> np.ndarray:
    """Corners 120 pixels beside the middle of each eye, lids 42 above and below it."""
    p = np.zeros((478, 2))
    for (who, x, y, _), flip in zip(EYES, (1, -1)):
        ids = f.LIDS[who]  # from the outer corner over the upper lid to the inner one, and back along the lower
        for k, i in enumerate(ids[:9]):
            a = np.pi * (1 - k / 8)
            p[i] = x + flip * 120 * np.cos(a), y - 42 * np.sin(a)
        for k, i in enumerate(ids[9:]):
            a = np.pi * (k + 1) / 8
            p[i] = x + flip * 120 * np.cos(a), y + 42 * np.sin(a)
    return p


def eyes(shade=(0.0, 0.0), thread: float = 0.0, roots: bool = False) -> np.ndarray:
    """Two eyes, in amounts of light."""
    p = points()
    a = np.full((H, W, 3), (0.42, 0.26, 0.19))
    down, across = np.mgrid[:H, :W].astype(float)
    for who, x, y, R in EYES:
        open_ = f.filled(f.LIDS[who], p, (H, W)) > 0
        top = np.where(open_.any(0), open_.argmax(0), H)
        under = np.exp(-(down - top) * MM / f.UNDER)[..., None]
        iris = np.hypot(across - x, down - y)[..., None] < R
        eye = np.where(iris, np.array([0.10, 0.25, 0.08]) * (1 - shade[0] * under), np.array([0.34, 0.35, 0.36]) * (1 - shade[1] * under))
        eye = np.where(np.hypot(across - x, down - y)[..., None] < 15, 0.02, eye)
        a = np.where(open_[..., None], eye, a)
    out = np.clip(f.picture(a), 0, 255).astype(np.uint8)
    for ids in f.LOWER:
        line = np.stack([np.interp(np.linspace(0, 6, 60), range(7), p[list(ids), c]) for c in (0, 1)], 1)
        if thread:
            v = tuple(int(c) for c in np.clip(f.picture(np.full(3, thread)), 0, 255))
            cv2.polylines(out, [np.rint(line).astype(np.int32)], False, v, 1)
        if roots:  # wet roots of lashes, a good millimetre below the edge
            for q in line[6:-6:3]:
                cv2.circle(out, (round(q[0]), round(q[1] + 11)), 1, (250, 240, 235), -1)
    return out


def both(hers: np.ndarray, ours: np.ndarray) -> dict:
    return {"laid": hers, "ours": ours, "points": points(), "mm": MM, "eyes": EYES}


class Tears(unittest.TestCase):
    def test_a_brighter_thread_counts_for_more(self):
        none, faint, hard = (f.threads(eyes(thread=t), points(), MM) for t in (0, 0.45, 0.9))
        self.assertLess(none, 0.01)
        self.assertGreater(faint, none + 0.02)
        self.assertGreater(hard, 2 * faint)
        self.assertLess(f.tears(both(eyes(), eyes(thread=0.9))), 0.1)
        self.assertAlmostEqual(f.tears(both(eyes(thread=0.6), eyes(thread=0.6))), 1.0, places=3)

    def test_wet_roots_of_lashes_are_no_tears(self):
        self.assertLess(abs(f.threads(eyes(roots=True), points(), MM) - f.threads(eyes(), points(), MM)), 0.005)


class UnderTheLid(unittest.TestCase):
    def test_the_shade_of_the_lid_is_found_on_iris_and_white_apart(self):
        iris, white = f.over(both(eyes((0.36, 0.18)), eyes()), [0.0, 0.0])
        self.assertAlmostEqual(iris, 0.36, delta=0.05)
        self.assertAlmostEqual(white, 0.18, delta=0.05)

    def test_a_page_that_has_it_already_is_left_alone(self):
        iris, white = f.over(both(eyes((0.36, 0.18)), eyes((0.36, 0.18))), [0.36, 0.18])
        self.assertAlmostEqual(iris, 0.36, delta=0.03)
        self.assertAlmostEqual(white, 0.18, delta=0.03)

    def test_a_darker_iris_is_no_shade(self):
        hers = eyes()
        ours = np.clip(f.picture(f.light(hers) * 0.7), 0, 255).astype(np.uint8)
        iris, white = f.over(both(hers, ours), [0.0, 0.0])
        self.assertLess(iris, 0.04)
        self.assertLess(white, 0.04)


if __name__ == "__main__":
    unittest.main()
