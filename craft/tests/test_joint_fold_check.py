"""The judge of folds (thrum_pipeline/sculpt/joint/fold_check.py): a furrow like the photograph's passes; a missing one, a drawn line and an orange one do not."""

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.fold_check import judge, measure

STEP = 0.2
FAR = (np.arange(400) - 200) * STEP  # millimetres from the middle of the fold
HERS = np.array([0.88, 1.0, 1.04])  # how much of each colour goes in a fold of hers
LINES, SEEN = np.tile(np.abs(FAR) < 0.7, (400, 1)), np.ones((400, 400), np.float32)


def fold(deep=0.5, beside=0.12, wide=0.8, colour=HERS, off=0.0):
    """What an expression does to the light across an upright furrow: dark in the valley, brighter where the skin beside it turns to the lamp."""
    x = FAR - off
    across = -deep * np.exp(-((x / wide) ** 2)) + beside * (np.exp(-(((x - 3) / 1.3) ** 2)) + np.exp(-(((x + 3) / 1.3) ** 2)))
    return np.tile(across[None, :, None] * colour, (400, 1, 1)).astype(np.float32)


def said(ours, photo=None):
    return judge(measure(fold() if photo is None else photo, ours, LINES, SEEN, STEP))


class FoldCheck(unittest.TestCase):
    def test_the_same_furrow_passes_even_half_a_millimetre_beside(self):
        for ours in (fold(), fold(off=0.5), fold(deep=0.4, beside=0.09)):
            self.assertIsNone(said(ours))

    def test_what_gives_a_face_away_is_named(self):
        for what, ours in (
            ("missing", fold(deep=0.0, beside=0.0)),
            ("missing", fold(deep=0.12, beside=0.03)),
            ("too deep", fold(deep=1.1, beside=0.25)),
            ("a line", fold(deep=0.5, beside=0.0)),
            ("its colour", fold(colour=np.array([0.5, 1.0, 1.2]))),
        ):
            with self.subTest(what):
                self.assertTrue((said(ours) or "nothing").startswith(what), said(ours))

    def test_what_the_photograph_hardly_shows_may_be_missing(self):
        faint = fold(deep=0.04, beside=0.01)
        self.assertIsNone(said(0 * faint, faint))


if __name__ == "__main__":
    unittest.main()
