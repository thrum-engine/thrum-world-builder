"""The pupil in a picture, also with a lamp mirrored in it."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint.eyelids import both_pupils, pupil_circle


def eye(hole=(61.0, 58.0, 14.0), lamp=None, R: float = 48.0) -> np.ndarray:
    y, x = np.mgrid[:120, :120]
    im = np.where(np.hypot(x - 60, y - 60) < R, 130.0, 210.0)
    im[np.hypot(x - hole[0], y - hole[1]) < hole[2]] = 15
    if lamp:
        im[(abs(x - lamp[0]) < lamp[2]) & (abs(y - lamp[1]) < lamp[2])] = 252
    return cv2.GaussianBlur((im + np.random.default_rng(1).normal(0, 4, im.shape)).clip(0, 255).astype(np.uint8), (0, 0), 1.2)


class Pupil(unittest.TestCase):
    def test_it_is_found_where_it_is(self):
        p, sure = pupil_circle(eye(), 60, 60, 48)
        np.testing.assert_allclose(p, [61, 58, 14], atol=1.0)
        self.assertGreater(sure, 0.5)

    def test_a_lamp_mirrored_at_its_top_does_not_push_it_down(self):
        p, sure = pupil_circle(eye(lamp=(64, 49, 8)), 60, 60, 48)
        np.testing.assert_allclose(p, [61, 58, 14], atol=1.3)
        self.assertGreater(sure, 0.3)

    def test_two_pupils_are_as_wide_as_each_other(self):
        """A wide lamp covers most of one pupil: alone, that one is taken for a narrow one in what is left of it."""
        both = np.hstack([eye(), eye(lamp=(61, 64, 11))])
        alone, _ = pupil_circle(both, 180, 60, 48)
        (left, _), (right, _) = both_pupils(both, [(60, 60, 48), (180, 60, 48)])
        self.assertAlmostEqual(left[2], right[2], delta=0.6)
        np.testing.assert_allclose(left, [61, 58, 14], atol=1.3)
        self.assertLess(abs(right[2] - 14), abs(alone[2] - 14) + 1e-6)

    def test_without_a_pupil_it_says_so(self):
        flat = np.full((120, 120), 130, np.uint8)
        self.assertLess(pupil_circle(flat, 60, 60, 48)[1], 0.3)
        self.assertEqual(pupil_circle(flat, 300, 300, 48)[1], 0.0)


if __name__ == "__main__":
    unittest.main()
